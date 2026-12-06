"""Train the movement model of PRD §6.1 (PyTorch on MPS, in its own venv outside the Halo environment).

    python -m halo_sport.train_movement build            # training windows -> $HALO_SPORT_DATA/cache/movement
    python -m halo_sport.train_movement physics          # fit the calibrated-physics fallback
    python -m halo_sport.train_movement train [--tau-obs 0.15] [--out halo_sport/fitted/movement_weights.npz]

Data: the 18 calibration matches (IDSSE J03WR9 and SkillCorner 2006229 held out for inner validation). Anchors
every 0.2 s of in-play time plus every kick; positions every 0.1 s up to 4.0 s; stoppage windows are dropped.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import torch

from halo_sport import tracking_data as td
from halo_sport.kscev import PITCH_X, PITCH_Y, Scene, Team
from halo_sport.movement import (
    BALL_MIRROR,
    DEFAULT_CONFIG,
    DT,
    FITTED,
    GOAL_LEAD,
    HORIZON_END,
    KNOT_ENDS,
    KNOTS,
    MIN_EFFORT,
    MIN_SPREAD,
    N_MODES,
    N_PATH,
    PATH_DT,
    PATH_MIRROR,
    PHYSICS,
    PLAYER_MIRROR,
    POSSESSION_LOOSE,
    POSSESSION_OURS,
    POSSESSION_THEIRS,
    WEIGHTS,
    BallPath,
    SceneContext,
    ball_features,
    knot_visibility,
    path_features,
    player_features,
    weight_shapes,
)

OUT_DIR = td.CACHE / "movement"
CARD = FITTED / "movement_model_card.json"
IDSSE_VAL = "J03WR9"
SC_VAL = td.SC_CALIBRATION[-1]
TRAIN_MATCHES = [m for m in td.IDSSE_MATCHES if m != IDSSE_VAL] + [m for m in td.SC_CALIBRATION if m != SC_VAL]
VAL_MATCHES = [IDSSE_VAL, SC_VAL]

HZ = 10.0
ANCHOR_STEP = 2  # frames at 10 Hz: an anchor every 0.2 s
N_FUTURE = int(round(HORIZON_END * HZ))
VEL_FRAMES = 3  # past 0.3 s, as Tracking.velocity
SLOT_WINDOW = int(60 * HZ)
SLOT_MIN = int(5 * HZ)
MAX_TEAM = 11
N_TOKENS = 2 * MAX_TEAM
OWN_RADIUS = 1.5
SPEED_CLAMP = 11.5
PITCH_SLACK = 1.0
MIN_HORIZON = 0.2


def _say(text: str) -> None:
    sys.stderr.write(f"{time.strftime('%H:%M:%S')} {text}\n")
    sys.stderr.flush()


# --------------------------------------------------------------------------------------------------------------------
# Matches at 10 Hz
# --------------------------------------------------------------------------------------------------------------------


@dataclass
class Match10:
    """One match resampled to 10 Hz. ``owner`` is the team in possession per frame (-1 loose); ``live`` marks frames
    where the ball is in play; ``detected`` is False for SkillCorner's extrapolated players."""

    match_id: str
    source: str
    pos: np.ndarray
    detected: np.ndarray
    ball: np.ndarray
    period: np.ndarray
    live: np.ndarray
    owner: np.ndarray
    team: np.ndarray
    is_gk: np.ndarray
    group: np.ndarray
    kicks: np.ndarray


def _idsse_roster(match: str) -> dict[str, int]:
    """Player ID -> team index (0 home, 1 guest) from the match information; referees are not in it."""
    info = ET.parse(next(td.IDSSE.glob(f"DFL_02_01_*{match}.xml"))).getroot()
    out = {}
    for t in info.iter("Team"):
        side = 0 if t.get("Role") == "home" else 1
        for p in t.iter("Player"):
            out[p.get("PersonId")] = side
    return out


_FRAME = re.compile(rb'N="(\d+)".*?BallPossession="(\d)" BallStatus="(\d)"')


def _idsse_ball_flags(match: str, n_frames: int) -> tuple[np.ndarray, np.ndarray]:
    """Per raw frame: the team in possession (0 home, 1 guest) and whether the ball is in play, from the ball's
    ``BallPossession`` and ``BallStatus`` attributes; cached next to the tracking."""
    cached = td.CACHE / f"idsse_{match}_ball_flags.npz"
    if cached.exists():
        with np.load(cached) as z:
            return z["owner"], z["live"]
    rows = []
    in_ball = False
    with next(td.IDSSE.glob(f"DFL_04_03_*{match}.xml")).open("rb") as f:
        for line in f:
            if line.startswith(b"<FrameSet"):
                in_ball = b'TeamId="BALL"' in line
            elif in_ball and line.startswith(b"<Frame "):
                m = _FRAME.search(line)
                if m:
                    rows.append((int(m.group(1)), int(m.group(2)), int(m.group(3))))
    arr = np.array(rows)
    first = int(arr[:, 0].min())
    owner = np.full(n_frames, -1, np.int8)
    live = np.zeros(n_frames, bool)
    idx = arr[:, 0] - first
    keep = idx < n_frames
    owner[idx[keep]] = arr[keep, 1] - 1
    live[idx[keep]] = arr[keep, 2] == 1
    np.savez_compressed(cached, owner=owner, live=live)
    return owner, live


def _resample(x: np.ndarray, factor: float, n: int) -> np.ndarray:
    """Linear interpolation of the rows of ``x`` at ``i * factor``; NaN stays NaN."""
    r = np.arange(n) * factor
    r0 = np.minimum(np.floor(r).astype(int), len(x) - 2)
    f = (r - r0).reshape((-1,) + (1,) * (x.ndim - 1))
    return x[r0] * (1 - f) + x[r0 + 1] * f


def idsse_match(match: str) -> Match10:
    tr = td.idsse_tracking(match)
    roster = _idsse_roster(match)
    cols = np.array([i for i, p in enumerate(tr.player_ids) if p in roster])
    owner_raw, live_raw = _idsse_ball_flags(match, len(tr.pos))
    factor = tr.fps / HZ
    n = int((len(tr.pos) - 2) / factor)
    pos = _resample(tr.pos[:, cols].astype(float), factor, n)
    ball = _resample(tr.ball.astype(float), factor, n)
    near = np.round(np.arange(n) * factor).astype(int)
    period = np.where(tr.period[near] == tr.period[np.minimum(near + 1, len(tr.pos) - 1)], tr.period[near], 0)
    team = np.array([roster[p] for p in tr.player_ids[cols]], np.int8)
    return Match10(
        match, "idsse", pos, ~np.isnan(pos[..., 0]), ball, period, live_raw[near], owner_raw[near], team,
        tr.is_gk[cols], tr.group[cols], kick_frames_idsse(tr, cols, factor),
    )  # fmt: skip


def skillcorner_match(match: str) -> Match10:
    tr = td.skillcorner_tracking(match)
    cols = np.flatnonzero(tr.team >= 0)
    col = {pid: j for j, pid in enumerate(tr.player_ids[cols])}
    n = len(tr.pos)
    owner = np.full(n, -1, np.int8)
    kicks = []
    with (td._sc_dir(match) / f"{match}_dynamic_events.csv").open() as f:
        for row in csv.DictReader(f):
            if row["event_type"] != "player_possession" or row["player_id"] not in col:
                continue
            lo, hi = int(row["frame_start"]), int(row["frame_end"])
            owner[lo : hi + 1] = tr.team[cols[col[row["player_id"]]]]
            if row["end_type"] in ("pass", "shot", "clearance"):
                kicks.append(hi)
    ball = tr.ball.astype(float)
    in_pitch = (ball[:, 0] > -PITCH_SLACK) & (ball[:, 0] < PITCH_X + PITCH_SLACK)
    in_pitch &= (ball[:, 1] > -PITCH_SLACK) & (ball[:, 1] < PITCH_Y + PITCH_SLACK)
    live = (tr.period > 0) & ~np.isnan(ball[:, 0]) & in_pitch
    return Match10(
        match, "skillcorner", tr.pos[:, cols].astype(float), tr.detected[:, cols], ball, tr.period, live, owner,
        tr.team[cols], tr.is_gk[cols], tr.group[cols], kick_frames_skillcorner(np.array(kicks)),
    )  # fmt: skip


def kick_frames_skillcorner(release_frames: np.ndarray) -> np.ndarray:
    """Kick frames (10 Hz) of a SkillCorner match: the release frames of its passes, shots and clearances.

    This and ``kick_frames_idsse`` are the one place to swap in the ball-track kicks of ``halo_sport/ball_events.py``.
    """
    return np.unique(release_frames.astype(int))


def kick_frames_idsse(tr: td.Tracking, cols: np.ndarray, factor: float) -> np.ndarray:
    """Kick frames (10 Hz) of an IDSSE match from the ball track: the ball speeds up by more than 3 m/s within
    0.08 s with a player within 1.5 m, at least 0.5 s after the previous kick."""
    xy = tr.ball[:, :2].astype(float)
    speed = np.linalg.norm(np.diff(xy, axis=0), axis=1) * tr.fps
    speed = np.concatenate([[0.0], np.nan_to_num(speed)])
    lag = max(1, int(round(0.08 * tr.fps)))
    jump = np.zeros_like(speed)
    jump[:-lag] = speed[lag:] - speed[:-lag]
    dist = np.linalg.norm(tr.pos[:, cols] - xy[:, None], axis=-1)
    near = np.nanmin(np.where(np.isnan(dist), np.inf, dist), axis=1) <= OWN_RADIUS
    cand = np.flatnonzero((jump > 3.0) & near & (speed[np.minimum(np.arange(len(speed)) + lag, len(speed) - 1)] < 40))
    kicks, last = [], -(10**9)
    for c in cand:
        if c - last >= 0.5 * tr.fps:
            kicks.append(c)
            last = c
    return np.unique(np.round(np.array(kicks) / factor).astype(int))


def load_match(match: str) -> Match10:
    return idsse_match(match) if match in td.IDSSE_MATCHES else skillcorner_match(match)


# --------------------------------------------------------------------------------------------------------------------
# Training windows
# --------------------------------------------------------------------------------------------------------------------


def attack_signs(m: Match10) -> dict[tuple[int, int], int]:
    """(team, period) -> +1 when the team attacks towards x = 105 (its goalkeeper stands in the other half)."""
    out = {}
    for period in (1, 2):
        rows = m.period == period
        for team in (0, 1):
            gk = np.flatnonzero(m.is_gk & (m.team == team))
            x = np.nanmean(m.pos[rows][:, gk, 0]) if len(gk) else np.nan
            out[(team, period)] = 1 if (np.isnan(x) or x < PITCH_X / 2) else -1
    for team in (0, 1):
        if out[(team, 1)] == out[(team, 2)]:
            out[(team, 2)] = -out[(team, 1)]
    return out


def last_owner(owner: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The last team in possession per frame (forward-filled) and the seconds since it changed (capped)."""
    idx = np.where(owner >= 0, np.arange(len(owner)), -1)
    idx = np.maximum.accumulate(idx)
    lpt = np.where(idx >= 0, owner[np.maximum(idx, 0)], -1)
    change = np.concatenate([[True], lpt[1:] != lpt[:-1]])
    since = np.arange(len(lpt)) - np.maximum.accumulate(np.where(change, np.arange(len(lpt)), 0))
    return lpt, np.minimum(since / HZ, 10.0)


def slot_offsets(m: Match10, lpt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per frame and player: his mean offset from his team centroid over the previous 60 s of frames in the same
    phase (his team in or out of possession), and the number of frames it averages."""
    n, p = m.pos.shape[:2]
    present = ~np.isnan(m.pos[..., 0])
    off = np.zeros_like(m.pos)
    for team in (0, 1):
        cols = m.team == team
        cnt = np.maximum(present[:, cols].sum(axis=1, keepdims=True), 1)
        centre = np.nansum(m.pos[:, cols], axis=1) / cnt
        off[:, cols] = m.pos[:, cols] - centre[:, None]
    off = np.nan_to_num(off)
    phase = lpt[:, None] == m.team[None, :]
    sums = np.zeros((2, n + 1, p, 2))
    counts = np.zeros((2, n + 1, p))
    for s, mask in ((0, phase & present), (1, ~phase & present)):
        sums[s, 1:] = np.cumsum(off * mask[..., None], axis=0)
        counts[s, 1:] = np.cumsum(mask, axis=0)
    out = np.zeros_like(off)
    used = np.zeros((n, p))
    f = np.arange(n)
    lo = np.maximum(f - SLOT_WINDOW, 0)
    for s in (0, 1):
        sel = phase if s == 0 else ~phase
        tot = sums[s, f] - sums[s, lo]
        c = counts[s, f] - counts[s, lo]
        mean = tot / np.maximum(c, 1)[..., None]
        out = np.where(sel[..., None], mean, out)
        used = np.where(sel, c, used)
    out = np.where((used >= SLOT_MIN)[..., None], out, off)
    return out, used


def group_kinematics() -> dict[str, tuple[float, float, float]]:
    with (FITTED / "constants.json").open() as f:
        return {k: tuple(v) for k, v in json.load(f)["group_kinematics"].items()}


def _team(xy: np.ndarray, vel: np.ndarray, kin: np.ndarray, is_gk: np.ndarray) -> Team:
    team = Team.build(xy, vel)
    team.is_gk = is_gk.copy()
    team.top_speed, team.max_acc, team.max_dec = (kin[:, j].copy() for j in range(3))
    return team


def _pad(x: np.ndarray, extra: int, fill=0.0) -> np.ndarray:
    return np.concatenate([x, np.full((extra,) + x.shape[1:], fill, x.dtype)])


def build_windows(m: Match10) -> dict[str, np.ndarray]:
    """Every training window of one match, in the frame where the team in possession attacks towards x = 105."""
    kin = group_kinematics()
    lpt, clock = last_owner(m.owner)
    slots, _ = slot_offsets(m, lpt)
    signs = attack_signs(m)
    n = len(m.pos)
    present = ~np.isnan(m.pos[..., 0])
    ok_frame = m.live & (m.period > 0) & ~np.isnan(m.ball[:, 0])
    # A window is usable when the ball stays in play and in one period from 0.3 s before to 4.0 s after the anchor.
    bad = np.concatenate([[0], np.cumsum(~ok_frame)])
    f = np.arange(VEL_FRAMES, n - N_FUTURE - 1)
    clean = (bad[f + N_FUTURE + 1] - bad[f - VEL_FRAMES]) == 0
    clean &= m.period[f - VEL_FRAMES] == m.period[f + N_FUTURE]
    clean &= lpt[f] >= 0
    regular = (f % ANCHOR_STEP) == 0
    kick = np.isin(f, m.kicks)
    anchors = f[clean & (regular | kick)]
    is_kick = np.isin(anchors, m.kicks)
    centre = np.array([PITCH_X / 2, PITCH_Y / 2])
    out: dict[str, list] = {k: [] for k in ("feats", "mask", "ball", "path", "pos", "vel", "kin", "target", "tmask",
                                             "is_kick", "frame", "is_gk")}  # fmt: skip
    for a, kicked in zip(anchors, is_kick, strict=True):
        team = int(lpt[a])
        sign = signs[(team, int(m.period[a]))]
        att = np.flatnonzero(present[a] & (m.team == team) & present[a - VEL_FRAMES])
        dfn = np.flatnonzero(present[a] & (m.team != team) & present[a - VEL_FRAMES])
        if not (9 <= len(att) <= MAX_TEAM and 9 <= len(dfn) <= MAX_TEAM):
            continue
        cols = np.concatenate([att, dfn])
        xy = (m.pos[a, cols] - centre) * sign + centre
        vel = (m.pos[a, cols] - m.pos[a - VEL_FRAMES, cols]) * HZ / VEL_FRAMES * sign
        ball_xy = (m.ball[a, :2] - centre) * sign + centre
        holder = np.flatnonzero(np.linalg.norm(xy[: len(att)] - ball_xy, axis=1) <= OWN_RADIUS)
        on_ball = m.owner[a] == team and len(holder) > 0
        passer = int(holder[np.argmin(np.linalg.norm(xy[holder] - ball_xy, axis=1))]) if on_ball else 0
        k = np.array([kin.get(str(g), kin[""]) for g in m.group[cols]])
        ia, idf = np.arange(len(att)), np.arange(len(att), len(cols))
        scene = Scene(
            _team(xy[ia], vel[ia], k[ia], m.is_gk[att]), _team(xy[idf], vel[idf], k[idf], m.is_gk[dfn]), passer
        )
        ball_vel = (m.ball[a] - m.ball[a - VEL_FRAMES]) * HZ / VEL_FRAMES * np.array([sign, sign, 1.0])
        context = SceneContext(slots[a, att] * sign, slots[a, dfn] * sign, float(clock[a]), ball_vel,
                               float(m.ball[a, 2]))  # fmt: skip
        feats = player_features(scene, context)
        if not on_ball:
            feats[:, 6] = 0.0
        b = ball_features(scene, context)
        b[:2] = ball_xy / centre - 1  # the ball itself, not the player nearest to it
        feats[:, 12:14] = (np.concatenate([scene.attackers.pos, scene.defenders.pos]) - ball_xy) / 30.0
        fut = m.ball[a : a + N_FUTURE + 1].astype(float)
        fut_xy = (fut[:, :2] - centre) * sign + centre
        xyz = np.column_stack([fut_xy, fut[:, 2]])
        poss = np.where(m.owner[a : a + N_FUTURE + 1] == team, POSSESSION_OURS,
                        np.where(m.owner[a : a + N_FUTURE + 1] >= 0, POSSESSION_THEIRS, POSSESSION_LOOSE))  # fmt: skip
        path = BallPath(np.arange(N_PATH) * PATH_DT, xyz, np.gradient(xyz, PATH_DT, axis=0), poss.astype(np.int64))
        tgt = (m.pos[a + 1 : a + N_FUTURE + 1, cols] - centre) * sign + centre
        tmask = m.detected[a + 1 : a + N_FUTURE + 1, cols] & ~np.isnan(tgt[..., 0])
        pad = N_TOKENS - len(cols)
        padded = partial(_pad, extra=pad)
        out["feats"].append(padded(feats.astype(np.float32)))
        out["mask"].append(padded(np.ones(len(cols), bool), fill=False))
        out["ball"].append(b.astype(np.float32))
        out["path"].append(path_features(path).astype(np.float32))
        out["pos"].append(padded(xy.astype(np.float32)))
        out["vel"].append(padded(np.concatenate([scene.attackers.vel, scene.defenders.vel]).astype(np.float32)))
        out["kin"].append(padded(k.astype(np.float32), fill=1.0))
        out["target"].append(padded(np.nan_to_num(tgt - xy[None]).swapaxes(0, 1).astype(np.float16)))
        out["tmask"].append(padded(tmask.T.copy(), fill=False))
        out["is_kick"].append(bool(kicked))
        out["frame"].append(int(a))
        out["is_gk"].append(padded(m.is_gk[cols].copy(), fill=False))
    return {k: np.stack(v) if v else np.zeros(0) for k, v in out.items()}


def build_all(matches) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for match in matches:
        path = OUT_DIR / f"{match}.npz"
        if path.exists():
            continue
        m = load_match(match)
        w = build_windows(m)
        np.savez(path, **w)
        _say(f"{match}: {len(w['frame'])} windows, {int(w['is_kick'].sum())} at kicks")


# --------------------------------------------------------------------------------------------------------------------
# PyTorch twin of the NumPy network and kinematics
# --------------------------------------------------------------------------------------------------------------------


def _pname(name: str) -> str:
    return name.replace(".", "__")


class TorchNet(torch.nn.Module):
    """The network of ``movement.Network``, with the same weight names (``.`` written as ``__``)."""

    def __init__(self, config: dict, seed: int = 0):
        super().__init__()
        self.config = dict(config)
        gen = torch.Generator().manual_seed(seed)
        params = {}
        for name, shape in weight_shapes(config).items():
            if name.endswith(".w") and len(shape) == 1:
                init = torch.ones(shape)
            elif name in ("embed.null", "embed.knot"):
                init = 0.02 * torch.randn(shape, generator=gen)
            elif len(shape) == 1:
                init = torch.zeros(shape)
            else:
                init = torch.randn(shape, generator=gen) / math.sqrt(shape[0])
            if name == "head.w":
                init = init * 0.1
            params[_pname(name)] = torch.nn.Parameter(init)
        self.params = torch.nn.ParameterDict(params)
        self.heads = int(config["heads"])

    def p(self, name: str) -> torch.Tensor:
        return self.params[_pname(name)]

    def _ln(self, x, name):
        return torch.nn.functional.layer_norm(x, x.shape[-1:], self.p(f"{name}.w"), self.p(f"{name}.b"), 1e-5)

    def _attn(self, q_in, kv_in, name, mask=None):
        width = q_in.shape[-1]
        dh = width // self.heads

        def split(x):
            return x.reshape(x.shape[:-1] + (self.heads, dh)).transpose(-2, -3)

        q = split(q_in @ self.p(f"{name}.wq") + self.p(f"{name}.bq"))
        k = split(kv_in @ self.p(f"{name}.wk") + self.p(f"{name}.bk"))
        v = split(kv_in @ self.p(f"{name}.wv") + self.p(f"{name}.bv"))
        scores = q @ k.transpose(-1, -2) / math.sqrt(dh)
        if mask is not None:
            scores = scores.masked_fill(~mask.unsqueeze(-3), -1e30)
        out = (torch.softmax(scores, dim=-1) @ v).transpose(-2, -3)
        return out.reshape(out.shape[:-2] + (width,)) @ self.p(f"{name}.wo") + self.p(f"{name}.bo")

    def _ff(self, x, name):
        return torch.relu(x @ self.p(f"{name}.w1") + self.p(f"{name}.b1")) @ self.p(f"{name}.w2") + self.p(
            f"{name}.b2"
        )

    def forward(self, feats, mask, ball, path, vis):
        """``feats (B, N, F)``, ``mask (B, N)``, ``ball (B, 7)``, ``path (B, T, 10)``, ``vis (K, T)``.

        Returns mode logits ``(B, M)`` and raw outputs ``(B, M, K, N, 5)``.
        """
        b, n = mask.shape
        n_knots = len(KNOTS)
        players = feats @ self.p("embed.player.w") + self.p("embed.player.b")
        ball_tok = ball @ self.p("embed.ball.w") + self.p("embed.ball.b")
        x = torch.cat([players, ball_tok[:, None]], dim=1)
        keys = torch.cat([mask, torch.ones(b, 1, dtype=torch.bool, device=mask.device)], dim=1)
        key_mask = keys[:, None, :]
        for i in range(int(self.config["enc_layers"])):
            h = self._ln(x, f"enc.{i}.ln1")
            x = x + self._attn(h, h, f"enc.{i}.attn", key_mask)
            x = x + self._ff(self._ln(x, f"enc.{i}.ln2"), f"enc.{i}.ff")
        x = self._ln(x, "enc.ln")
        w = keys.float()[..., None]
        logits = (x * w).sum(1) / w.sum(1) @ self.p("mode.w") + self.p("mode.b")
        tokens = x[:, :-1]

        mem = path @ self.p("embed.path.w") + self.p("embed.path.b")
        mem = torch.cat([self.p("embed.null").expand(b, 1, -1), mem], dim=1)
        vis = torch.cat([torch.ones(n_knots, 1, dtype=torch.bool, device=vis.device), vis], dim=1)
        cross_mask = vis.repeat_interleave(n, dim=0)[None]
        self_mask = mask[:, None, None, :]
        y = (tokens[:, None] + self.p("embed.knot")[None, :, None]).reshape(b, n_knots * n, -1)
        for i in range(int(self.config["dec_layers"])):
            h = self._ln(y, f"dec.{i}.ln1")
            y = y + self._attn(h, mem, f"dec.{i}.cross", cross_mask)
            h = self._ln(y, f"dec.{i}.ln2").reshape(b, n_knots, n, -1)
            y = y + self._attn(h, h, f"dec.{i}.self", self_mask).reshape(y.shape)
            y = y + self._ff(self._ln(y, f"dec.{i}.ln3"), f"dec.{i}.ff")
        y = self._ln(y, "dec.ln")
        out = (y @ self.p("head.w") + self.p("head.b")).reshape(b, n_knots, n, N_MODES, 5)
        return logits, out.permute(0, 3, 1, 2, 4)

    def export(self) -> dict[str, np.ndarray]:
        return {name: self.p(name).detach().cpu().numpy().astype(np.float32) for name in weight_shapes(self.config)}


def torch_step(p, v, goal, effort, vmax, acc, dec, chase, dt: float = DT):
    """``movement.kinematic_step`` in PyTorch, operation for operation."""
    d = goal - p
    dist = torch.sqrt(d[..., 0] ** 2 + d[..., 1] ** 2 + 1e-24)
    dhat = d / torch.clamp(dist, min=1e-9)[..., None]
    good = torch.clamp(v[..., 0] * dhat[..., 0] + v[..., 1] * dhat[..., 1], min=0.0)
    bad = v - good[..., None] * dhat
    bad_speed = torch.sqrt(bad[..., 0] ** 2 + bad[..., 1] ** 2 + 1e-24)
    cut = torch.minimum(bad_speed, dec * dt)
    bad = bad * (1.0 - cut / torch.clamp(bad_speed, min=1e-9))[..., None]
    cap = effort * vmax
    wanted = torch.where(chase, cap, torch.minimum(cap, torch.sqrt(2.0 * dec * dist + 1e-12)))
    new_good = torch.maximum(torch.minimum(wanted, good + effort * acc * dt), good - dec * dt)
    new_good = torch.clamp(new_good, min=0.0)
    passes = new_good * dt >= dist
    new_good = torch.where(passes, torch.zeros_like(new_good), new_good)
    p_new = torch.where(passes[..., None], goal + bad * dt, p + (new_good[..., None] * dhat + bad) * dt)
    v_new = new_good[..., None] * dhat + bad
    return p_new, v_new


def torch_rollout(pos, vel, goals, effort, vmax, acc, dec, chase, n_steps: int, reaction: float = 0.0):
    """``movement.rollout`` in PyTorch: positions and velocities ``(n_steps + 1, ...)``."""
    knot = np.searchsorted(np.asarray(KNOTS), np.arange(n_steps) * DT + 1e-9, side="right") - 1
    p, v = pos, vel
    ps, vs = [p], [v]
    for s in range(n_steps):
        if s * DT < reaction - 1e-9:
            p = p + v * DT
        else:
            k = int(knot[s])
            p, v = torch_step(p, v, goals[k], effort[k], vmax, acc, dec, chase)
        ps.append(p)
        vs.append(v)
    return torch.stack(ps), torch.stack(vs)


# --------------------------------------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------------------------------------


@dataclass
class Windows:
    """All windows of some matches as tensors on one device; ``source`` 0 IDSSE, 1 SkillCorner."""

    feats: torch.Tensor
    mask: torch.Tensor
    ball: torch.Tensor
    path: torch.Tensor
    pos: torch.Tensor
    vel: torch.Tensor
    kin: torch.Tensor
    target: torch.Tensor
    tmask: torch.Tensor
    source: torch.Tensor

    def __len__(self) -> int:
        return len(self.feats)

    def take(self, idx) -> Windows:
        return Windows(*(getattr(self, k)[idx] for k in self.__dataclass_fields__))


def load_windows(matches, device, n_path: int) -> Windows:
    parts = {k: [] for k in Windows.__dataclass_fields__}
    for match in matches:
        with np.load(OUT_DIR / f"{match}.npz") as z:
            for k in parts:
                if k == "source":
                    parts[k].append(np.full(len(z["frame"]), 0 if match in td.IDSSE_MATCHES else 1))
                elif k == "path":
                    parts[k].append(z[k][:, :n_path])
                else:
                    parts[k].append(z[k])
    out = {}
    for k, v in parts.items():
        arr = np.concatenate(v)
        if arr.dtype == np.float16:
            arr = arr.astype(np.float32)
        out[k] = torch.from_numpy(arr).to(device)
    return Windows(**out)


_FLIP_P = torch.tensor([-1.0 if j in PLAYER_MIRROR else 1.0 for j in range(14)])
_FLIP_B = torch.tensor([-1.0 if j in BALL_MIRROR else 1.0 for j in range(7)])
_FLIP_T = torch.tensor([-1.0 if j in PATH_MIRROR else 1.0 for j in range(10)])
_FLIP_XY = torch.tensor([1.0, -1.0])


def mirror_batch(w: Windows, flip: torch.Tensor) -> Windows:
    """Mirror the windows where ``flip`` is True: ``y -> 68 - y`` and every y feature changes sign."""
    dev = w.feats.device
    f = flip.float()

    def sel(x, sign, dims):
        s = 1.0 - f.view((-1,) + (1,) * dims) * (1.0 - sign.to(dev))
        return x * s

    pos = w.pos.clone()
    pos[..., 1] = torch.where(flip[:, None], PITCH_Y - pos[..., 1], pos[..., 1])
    return Windows(
        sel(w.feats, _FLIP_P, 2), w.mask, sel(w.ball, _FLIP_B, 1), sel(w.path, _FLIP_T, 2), pos,
        sel(w.vel, _FLIP_XY, 2), w.kin, sel(w.target, _FLIP_XY, 3), w.tmask, w.source,
    )  # fmt: skip


def predict(net: TorchNet, w: Windows, vis: torch.Tensor, n_steps: int, reaction: float):
    """Mode log-probabilities ``(B, M)``, rolled-out positions and velocities ``(n_steps + 1, B, M, N, 2)`` and the
    spreads ``(B, M, K, N, 2)``."""
    logits, out = net(w.feats, w.mask, w.ball, w.path, vis)
    scale = float(net.config["goal_scale"])
    pos = w.pos[:, None].expand(-1, N_MODES, -1, -1)
    lead = torch.tensor([t + GOAL_LEAD for t in KNOT_ENDS], device=pos.device)[None, None, :, None, None]
    vel = w.vel[:, None].expand_as(pos)
    goal = pos[:, :, None] + vel[:, :, None] * lead + scale * out[..., :2]
    effort = torch.clamp(torch.sigmoid(out[..., 2]), MIN_EFFORT, 1.0)
    spread = MIN_SPREAD + torch.nn.functional.softplus(out[..., 3:5])
    kin = w.kin[:, None]
    chase = torch.zeros(pos.shape[:-1], dtype=torch.bool, device=pos.device)
    ps, vs = torch_rollout(
        pos, vel, goal.permute(2, 0, 1, 3, 4), effort.permute(2, 0, 1, 3),
        kin[..., 0], kin[..., 1], kin[..., 2], chase, n_steps, reaction,
    )  # fmt: skip
    return torch.log_softmax(logits, dim=-1), ps, vs, spread


def horizon_loss(net, w: Windows, h_idx: torch.Tensor, vis, reaction: float, wta: bool, vel_weight: float):
    """Mixture NLL per valid player at horizon ``(h_idx + 1) * 0.1`` s, plus the L1 velocity term; ``wta`` trains
    only the best mode (winner takes all) and teaches the mode logits to pick it."""
    b = len(h_idx)
    rows = torch.arange(b, device=h_idx.device)
    h = (h_idx + 1).float() / HZ
    n_steps = int(round(float(h.max()) / DT))
    logp, ps, vs, spread = predict(net, w, vis, n_steps, reaction)
    step = torch.round(h / DT).long()
    mu = ps[step, rows]  # (B, M, N, 2)
    v_pred = vs[step, rows]
    knot = torch.as_tensor(np.searchsorted(np.asarray(KNOTS), (h.cpu().numpy() + 1e-9), side="right") - 1,
                           device=h_idx.device)  # fmt: skip
    sig = spread[rows, :, knot]  # (B, M, N, 2)
    real = w.pos + w.target[rows, :, h_idx]
    prev = torch.where((h_idx > 0)[:, None, None], w.pos + w.target[rows, :, torch.clamp(h_idx - 1, min=0)], w.pos)
    v_real = (real - prev) * HZ
    valid = (w.mask & w.tmask[rows, :, h_idx]).float()
    z = (real[:, None] - mu) / sig
    logn = -torch.log(2 * math.pi * sig[..., 0] * sig[..., 1]) - 0.5 * (z**2).sum(-1)
    per_mode = (logn * valid[:, None]).sum(-1)  # (B, M)
    count = valid.sum(-1).clamp(min=1.0)
    best = per_mode.argmax(-1)
    if wta:
        nll = -per_mode[rows, best] / count + torch.nn.functional.nll_loss(logp, best, reduction="none")
    else:
        nll = -torch.logsumexp(logp + per_mode, dim=-1) / count
    v_err = ((v_pred[rows, best] - v_real).abs().sum(-1) * valid).sum(-1) / count
    return (nll + vel_weight * v_err).mean(), nll.detach(), mu.detach(), logp.detach(), real, valid


def evaluate(net, w: Windows, vis, reaction: float, batch: int = 1024, seed: int = 0) -> dict:
    """Inner-validation scores at horizons 1, 2, 3 and 4 s: mixture NLL per player, and the displacement error of
    the most likely mode against static and constant-velocity baselines (detected players only)."""
    net.eval()
    out = {}
    with torch.no_grad():
        for h_s in (1.0, 2.0, 3.0, 4.0):
            idx = int(round(h_s * HZ)) - 1
            nll_sum = fde = fde_cv = fde_static = count = 0.0
            for lo in range(0, len(w), batch):
                part = w.take(slice(lo, lo + batch))
                h_idx = torch.full((len(part),), idx, device=part.pos.device)
                _, nll, mu, logp, real, valid = horizon_loss(net, part, h_idx, vis, reaction, False, 0.0)
                top = mu[torch.arange(len(part)), logp.argmax(-1)]
                err = torch.linalg.norm(top - real, dim=-1)
                cv = torch.linalg.norm(part.pos + part.vel * h_s - real, dim=-1)
                st = torch.linalg.norm(part.pos - real, dim=-1)
                nll_sum += float((nll * valid.sum(-1)).sum())
                fde += float((err * valid).sum())
                fde_cv += float((cv * valid).sum())
                fde_static += float((st * valid).sum())
                count += float(valid.sum())
            out[f"{h_s:.0f}s"] = {
                "nll_per_player": nll_sum / count,
                "fde_model": fde / count,
                "fde_constant_velocity": fde_cv / count,
                "fde_static": fde_static / count,
                "players": int(count),
            }
    net.train()
    return out


def train(args) -> None:
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    config = dict(DEFAULT_CONFIG, tau_obs=args.tau_obs)
    vis_np = knot_visibility(np.arange(N_PATH) * PATH_DT, args.tau_obs)
    n_path = int(np.flatnonzero(vis_np.any(axis=0)).max()) + 1
    vis = torch.from_numpy(vis_np[:, :n_path]).to(device)
    train_m = args.train or TRAIN_MATCHES
    val_m = args.val or VAL_MATCHES
    tr = load_windows(train_m, device, n_path)
    va = load_windows(val_m, device, n_path)
    if args.val_limit and len(va) > args.val_limit:
        g = torch.Generator().manual_seed(1)
        va = va.take(torch.randperm(len(va), generator=g)[: args.val_limit].to(device))
    _say(f"train windows {len(tr)}, inner-validation windows {len(va)}, device {device}")
    net = TorchNet(config, args.seed).to(device)
    n_params = sum(p.numel() for p in net.parameters())
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_epoch = max(1, min(len(tr), args.epoch_size) // args.batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * steps_per_epoch)
    best, best_state, bad_epochs, history = float("inf"), None, 0, []
    start = time.time()
    for epoch in range(args.epochs):
        perm = torch.randperm(len(tr), device=device)[: steps_per_epoch * args.batch]
        losses = []
        for s in range(steps_per_epoch):
            idx = perm[s * args.batch : (s + 1) * args.batch]
            batch = mirror_batch(tr.take(idx), torch.rand(len(idx), device=device) < 0.5)
            h_idx = torch.randint(1, N_FUTURE, (len(idx),), device=device)
            loss, *_ = horizon_loss(net, batch, h_idx, vis, args.reaction, epoch < args.wta_epochs, args.vel_weight)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            losses.append(float(loss.detach()))
        scores = evaluate(net, va, vis, args.reaction)
        val = float(np.mean([v["nll_per_player"] for v in scores.values()]))
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_nll": val,
                        "fde_2s": scores["2s"]["fde_model"], "minutes": (time.time() - start) / 60})  # fmt: skip
        _say(json.dumps(history[-1]))
        if val < best - 1e-4 and epoch >= args.wta_epochs:
            best, best_state, bad_epochs = val, {k: v.detach().clone() for k, v in net.state_dict().items()}, 0
        elif epoch >= args.wta_epochs:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                break
    net.load_state_dict(best_state)
    scores = evaluate(net, va, vis, args.reaction)
    out = Path(args.out)
    np.savez_compressed(out, config=json.dumps(config), **net.export())
    card = {
        "model": "movement set transformer (PRD §6.1)",
        "weights": out.name,
        "parameters": n_params,
        "config": config,
        "reaction": args.reaction,
        "train_matches": train_m,
        "inner_validation_matches": val_m,
        "train_windows": len(tr),
        "inner_validation_windows": len(va),
        "epochs_run": len(history),
        "best_val_nll_per_player": best,
        "inner_validation": scores,
        "history": history,
        "hyperparameters": {
            k: getattr(args, k)
            for k in ("lr", "batch", "epochs", "epoch_size", "wta_epochs", "vel_weight", "patience", "seed")
        },  # fmt: skip
        "minutes": (time.time() - start) / 60,
    }
    Path(args.card).write_text(json.dumps(card, indent=1) + "\n")
    _say(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB) and {args.card}")


# --------------------------------------------------------------------------------------------------------------------
# Calibrated physics fit
# --------------------------------------------------------------------------------------------------------------------

PHYSICS_DELAYS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)


def fit_physics(matches) -> dict:
    """Per team (in possession, out of possession) and axis: the gain and delay (grid) with which the team centroid
    follows the ball, by least squares over every window and horizon 1-4 s."""
    centre = np.array([PITCH_X / 2, PITCH_Y / 2])
    rows = {0: [], 1: []}
    for match in matches:
        with np.load(OUT_DIR / f"{match}.npz") as z:
            mask, tgt, tmask, path = z["mask"], z["target"].astype(float), z["tmask"], z["path"]
            ball = (path[..., :2] + 1) * centre
            att = np.arange(N_TOKENS) < MAX_TEAM
            for side, team in ((0, att), (1, ~att)):
                m = (mask & team[None])[:, :, None] & tmask
                shift = (tgt * m[..., None]).sum(1) / np.maximum(m.sum(1), 1)[..., None]
                rows[side].append((shift, ball))
    gain = np.zeros((2, 2))
    delay = np.zeros((2, 2))
    report = {}
    for side in (0, 1):
        shift = np.concatenate([r[0] for r in rows[side]])
        ball = np.concatenate([r[1] for r in rows[side]])
        for axis in (0, 1):
            best = None
            for d in PHYSICS_DELAYS:
                xs, ys = [], []
                for h in range(10, N_FUTURE + 1, 5):
                    k = max(int(round((h / HZ - d) * HZ)), 0)
                    xs.append(ball[:, k, axis] - ball[:, 0, axis])
                    ys.append(shift[:, h - 1, axis])
                x, y = np.concatenate(xs), np.concatenate(ys)
                g = float(x @ y / max(x @ x, 1e-9))
                sse = float(((y - g * x) ** 2).mean())
                if best is None or sse < best[0]:
                    best = (sse, g, d)
            gain[side, axis], delay[side, axis] = best[1], best[2]
            report[f"side{side}_axis{axis}"] = {"gain": best[1], "delay": best[2], "mse": best[0]}
    return {"gain": gain.tolist(), "delay": delay.tolist(), "fit": report, "matches": list(matches)}


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    sub.add_parser("physics")
    t = sub.add_parser("train")
    t.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    t.add_argument("--tau-obs", type=float, default=DEFAULT_CONFIG["tau_obs"])
    t.add_argument("--reaction", type=float, default=0.0)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--batch", type=int, default=512)
    t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--epoch-size", type=int, default=10**9)
    t.add_argument("--wta-epochs", type=int, default=1)
    t.add_argument("--vel-weight", type=float, default=0.1)
    t.add_argument("--patience", type=int, default=3)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--val-limit", type=int, default=0)
    t.add_argument("--train", nargs="*")
    t.add_argument("--val", nargs="*")
    t.add_argument("--out", default=str(WEIGHTS))
    t.add_argument("--card", default=str(CARD))
    args = ap.parse_args()
    if args.cmd == "build":
        build_all(TRAIN_MATCHES + VAL_MATCHES)
    elif args.cmd == "physics":
        fit = fit_physics(TRAIN_MATCHES)
        PHYSICS.write_text(json.dumps(fit, indent=1) + "\n")
        _say(json.dumps(fit))
    else:
        train(args)


if __name__ == "__main__":
    main()
