"""Training windows of the movement model (PRD §6.1), in NumPy: the 18 calibration matches at 10 Hz with ball
possession, kicks, formation slots and the transition clock; the scene context of a real frame; the
calibrated-physics fit. ``halo_sport/train_movement.py`` trains on these windows.
"""

from __future__ import annotations

import csv
import json
import re
import subprocess
import sys
import time
import warnings
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np

from halo_sport import gate1a
from halo_sport import tracking_data as td
from halo_sport.kscev import PITCH_X, PITCH_Y, EngineConstants, Scene, Team
from halo_sport.movement import (
    FITTED,
    HISTORY_S,
    HORIZON_END,
    N_PATH,
    PATH_DT,
    POSSESSION_LOOSE,
    POSSESSION_OURS,
    POSSESSION_THEIRS,
    SIDE_FEATURE,
    TAU_OBS,
    BallPath,
    CalibratedPhysics,
    SceneContext,
    backward_velocity,
    ball_features,
    history_features,
    path_features,
    player_features,
)

OUT_DIR = td.CACHE / "movement"
IDSSE_VAL = "J03WR9"
SC_VAL = td.SC_CALIBRATION[-1]
TRAIN_MATCHES = [m for m in td.IDSSE_MATCHES if m != IDSSE_VAL] + [m for m in td.SC_CALIBRATION if m != SC_VAL]
# The SkillCorner 2019/20 release (pretraining only, outside all three match sets): the last commit of the opendata
# repository before it was replaced by the 2024/25 release.
SC2019_COMMIT = "741bdb7^"
SC2019_MATCHES = ("2068", "2269", "2417", "2440", "2841", "3442", "3518", "3749", "4039")
SC2019_DIR = td.CACHE / "skillcorner2019"
SC2019_GROUP = {
    "GK": "goalkeeper", "CB": "centre_back", "LCB": "centre_back", "RCB": "centre_back", "LB": "full_back",
    "RB": "full_back", "LWB": "full_back", "RWB": "full_back", "DM": "midfield", "CM": "midfield", "AM": "midfield",
    "LM": "wide", "RM": "wide", "LW": "wide", "RW": "wide", "CF": "forward", "LF": "forward", "RF": "forward",
}  # fmt: skip
VAL_MATCHES = [IDSSE_VAL, SC_VAL]
KINEMATICS = FITTED / "movement_kinematics.json"
ORACLE_SAMPLES = td.CACHE / "oracle" / "samples.json"  # session C's completed passes and clean interceptions

HZ = 10.0
ANCHOR_STEP = 2  # frames at 10 Hz: an anchor every 0.2 s
N_FUTURE = int(round(HORIZON_END * HZ))
VEL_FRAMES = 3  # past 0.3 s, as Tracking.velocity
SLOT_WINDOW = int(60 * HZ)
SLOT_MIN = int(5 * HZ)
MAX_TEAM = 11
MIN_TEAM = 9  # players of each team in a window
MIN_TEAM_SC2019 = 6  # the 2019/20 broadcast view: fewer players are in view
N_TOKENS = 2 * MAX_TEAM
OWN_RADIUS = 1.5
SPEED_CLAMP = 11.5
PITCH_SLACK = 1.0
MIN_HORIZON = 0.2
# The cached windows' layout and labels; a cache of another version is rebuilt and never loaded. 2: backward
# velocities, arrival anchors, anchor detections, involved players and the exact-row resampling.
WINDOWS_VERSION = 2
INVOLVED_M = 5.0  # a player whose real track comes this close to the ball within the horizon is involved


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


def idsse_roster(match: str) -> dict[str, int]:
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


def resample_past(x: np.ndarray, factor: float, n: int) -> np.ndarray:
    """The rows of ``x`` at ``i * factor`` from rows at or before it only: the latest row moved on with the slope from
    the row before it, and the row itself where ``i * factor`` is a whole row (a missing row before it does not hide
    it); NaN stays NaN."""
    r = np.arange(n) * factor
    r0 = np.minimum(np.floor(r + 1e-9).astype(int), len(x) - 1)
    prev = np.maximum(r0 - 1, 0)
    f = (r - r0).reshape((-1,) + (1,) * (x.ndim - 1))
    moved = x[r0] + (x[r0] - x[prev]) * f
    return np.where(np.abs(f) < 1e-9, x[r0], moved)


def idsse_match(match: str) -> Match10:
    tr = td.idsse_tracking(match)
    roster = idsse_roster(match)
    cols = np.array([i for i, p in enumerate(tr.player_ids) if p in roster])
    owner_raw, live_raw = _idsse_ball_flags(match, len(tr.pos))
    factor = tr.fps / HZ
    n = int((len(tr.pos) - 2) / factor)
    pos = resample_past(tr.pos[:, cols].astype(float), factor, n)
    ball = resample_past(tr.ball.astype(float), factor, n)
    # The latest raw frame at or before each 10 Hz time: flags never come from a later frame.
    near = np.floor(np.arange(n) * factor + 1e-9).astype(int)
    period = np.where(tr.period[near] == tr.period[np.maximum(near - 1, 0)], tr.period[near], 0)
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


def _sc2019_json(match: str, name: str) -> list | dict:
    """One file of the 2019/20 release, read once from the pinned commit of the SkillCorner repository clone."""
    cached = SC2019_DIR / f"{match}_{name}"
    if not cached.exists():
        SC2019_DIR.mkdir(parents=True, exist_ok=True)
        blob = subprocess.run(
            [
                "git",
                "-C",
                str(td.SKILLCORNER.parent),
                "cat-file",
                "-p",
                f"{SC2019_COMMIT}:data/matches/{match}/{name}",
            ],
            check=True,
            capture_output=True,
        ).stdout
        cached.write_bytes(blob)
    return json.loads(cached.read_text())


def skillcorner2019_match(match: str) -> Match10:
    """A SkillCorner 2019/20 broadcast match (pretraining only). Players out of the camera view are absent, so they
    are not detected; a kick is the last frame of a player's possession."""
    meta = _sc2019_json(match, "match_data.json")
    frames = _sc2019_json(match, "structured_data.json")
    home = meta["home_team"]["id"]
    players = list(meta["players"])
    col = {p["trackable_object"]: j for j, p in enumerate(players)}
    team_of = {p["trackable_object"]: 0 if p["team_id"] == home else 1 for p in players}
    ball_id = meta["ball"]["trackable_object"]
    half = np.array([meta["pitch_length"] / 2, meta["pitch_width"] / 2])
    n, m = len(frames), len(players)
    pos = np.full((n, m, 2), np.nan)
    ball = np.full((n, 3), np.nan)
    period = np.zeros(n, np.int8)
    owner = np.full(n, -1, np.int8)
    holder = np.full(n, -1)
    for i, fr in enumerate(frames):
        period[i] = fr["period"] or 0
        group = fr["possession"]["group"]
        if group is not None:
            owner[i] = 0 if group == "home team" else 1
        obj = fr["possession"]["trackable_object"]
        if obj in col:
            holder[i] = obj
            owner[i] = team_of[obj]
        for d in fr["data"]:
            obj = d.get("trackable_object")
            if obj == ball_id:
                ball[i] = (d["x"] + half[0], d["y"] + half[1], d.get("z") or 0.0)
            elif obj in col:
                pos[i, col[obj]] = (d["x"] + half[0], d["y"] + half[1])
    ends = np.flatnonzero((holder[:-1] >= 0) & (holder[1:] != holder[:-1]))
    ball_in = (ball[:, 0] > -PITCH_SLACK) & (ball[:, 0] < PITCH_X + PITCH_SLACK)
    live = (period > 0) & ~np.isnan(ball[:, 0]) & ball_in
    acronym = [p["player_role"]["acronym"] for p in players]
    return Match10(
        match, "skillcorner2019", pos, ~np.isnan(pos[..., 0]), ball, period, live, owner,
        np.array([team_of[p["trackable_object"]] for p in players], np.int8), np.array([a == "GK" for a in acronym]),
        np.array([SC2019_GROUP.get(a, "") for a in acronym]), kick_frames_skillcorner(ends),
    )  # fmt: skip


def load_match(match: str) -> Match10:
    if match in td.IDSSE_MATCHES:
        return idsse_match(match)
    return skillcorner2019_match(match) if match in SC2019_MATCHES else skillcorner_match(match)


# --------------------------------------------------------------------------------------------------------------------
# Training windows
# --------------------------------------------------------------------------------------------------------------------


def _running_mean(x: np.ndarray) -> np.ndarray:
    """Mean of the finite values of ``x`` up to and including each index (NaN before the first one)."""
    ok = np.isfinite(x)
    total, count = np.cumsum(np.where(ok, x, 0.0)), np.cumsum(ok)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def attack_signs(m: Match10) -> np.ndarray:
    """``(team, frame) -> +1`` when the team attacks towards x = 105, from the past only: the mean x of its
    goalkeeper over the period up to that frame (he stands in his own half); before he is seen, the opponents'
    goalkeeper read the same way, then the team's first-period side reversed (teams change ends at half time), then
    +1. No later frame changes an earlier frame's sign."""
    n = len(m.period)
    out = np.ones((2, n), np.int8)
    gk_x = np.full((2, n), np.nan)
    for team in (0, 1):
        gk = np.flatnonzero(m.is_gk & (m.team == team))
        if len(gk):
            with np.errstate(invalid="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                gk_x[team] = np.nanmean(m.pos[:, gk, 0], axis=1)
    first_half_end: dict[int, int] = {}
    for period in np.unique(m.period):
        rows = np.flatnonzero(m.period == period)
        own = np.array([_running_mean(gk_x[team, rows]) for team in (0, 1)])
        for team in (0, 1):
            sign = np.where(own[team] < PITCH_X / 2, 1, np.where(own[team] >= PITCH_X / 2, -1, 0))
            other = own[1 - team]
            sign = np.where(sign == 0, np.where(other >= PITCH_X / 2, 1, np.where(other < PITCH_X / 2, -1, 0)), sign)
            if period == 2 and team in first_half_end:
                sign = np.where(sign == 0, -first_half_end[team], sign)
            out[team, rows] = np.where(sign == 0, 1, sign)
            if period == 1 and len(rows):
                first_half_end[team] = int(out[team, rows[-1]])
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


def check_match_lists(train, val) -> None:
    """Raise when a training and a validation list share a match, or when either holds a development or held-out
    match: the movement model never fits or selects on those."""
    shared = set(train) & set(val)
    if shared:
        raise ValueError(f"matches {sorted(shared)} are in both the training and the validation lists")
    banned = (set(train) | set(val)) & (set(td.SC_DEVELOPMENT) | set(td.SC_HELD_OUT))
    if banned:
        raise ValueError(f"matches {sorted(banned)} are development or held-out matches; use calibration matches")


def fit_kinematics(train=TRAIN_MATCHES, val=VAL_MATCHES) -> dict:
    """Position-group kinematic priors from the IDSSE matches of the training list ``train`` only, written to
    ``KINEMATICS`` with the split they were fitted for."""
    check_match_lists(train, val)
    matches = [m for m in td.IDSSE_MATCHES if m in train]
    means, report = gate1a.group_kinematics(matches)
    fit = {
        "matches": matches,
        "val": list(val),
        "group_kinematics": {g: list(v) for g, v in means.items()},
        "groups": report,
    }
    KINEMATICS.write_text(json.dumps(fit, indent=1) + "\n")
    return fit


def kinematics_matches() -> list[str]:
    """The matches the kinematic priors were fitted on."""
    return list(json.loads(KINEMATICS.read_text())["matches"])


def check_priors(prior_matches, train, val) -> None:
    """Raise when the kinematic priors were fitted on a match outside the training list ``train`` or inside the
    validation list ``val``; the remedy is ``train_movement build --rebuild`` with that training list."""
    check_match_lists(prior_matches, val)
    outside = set(prior_matches) - set(train)
    if outside:
        raise ValueError(
            f"the kinematic priors were fitted on {sorted(outside)}, outside the training list; rebuild the windows "
            "with priors from this training list (train_movement build --rebuild --train ...)"
        )


def group_kinematics() -> dict[str, tuple[float, float, float]]:
    """The movement model's kinematic priors (``fit_kinematics``); refuses a file fitted on a match of the
    validation list of its own split (training checks the actual split with ``check_priors``)."""
    fit = json.loads(KINEMATICS.read_text())
    check_match_lists(fit["matches"], fit["val"])
    return {k: tuple(v) for k, v in fit["group_kinematics"].items()}


def _team(xy: np.ndarray, vel: np.ndarray, kin: np.ndarray, is_gk: np.ndarray) -> Team:
    team = Team.build(xy, vel)
    team.is_gk = is_gk.copy()
    team.top_speed, team.max_acc, team.max_dec = (kin[:, j].copy() for j in range(3))
    return team


def _pad(x: np.ndarray, extra: int, fill=0.0) -> np.ndarray:
    return np.concatenate([x, np.full((extra,) + x.shape[1:], fill, x.dtype)])


@dataclass(frozen=True)
class MatchState:
    """What every window of one match reads: the last team in possession, the transition clock, the slots and the
    attack sign per team and period."""

    m: Match10
    kin: dict
    lpt: np.ndarray
    clock: np.ndarray
    slots: np.ndarray
    signs: np.ndarray  # (team, frame) attack sign from the past only (``attack_signs``)
    present: np.ndarray
    arrivals: np.ndarray

    @classmethod
    def build(cls, m: Match10) -> MatchState:
        lpt, clock = last_owner(m.owner)
        slots, _ = slot_offsets(m, lpt)
        present = ~np.isnan(m.pos[..., 0])
        return cls(m, group_kinematics(), lpt, clock, slots, attack_signs(m), present, arrival_frames(m.match_id))


@dataclass(frozen=True)
class Window:
    """One anchor: the scene and context the movement model reads, the real ball path from the anchor, the training
    features, and the real future displacements."""

    scene: Scene
    context: SceneContext
    path: BallPath
    on_ball: bool
    cols: np.ndarray
    kin: np.ndarray  # (players, 3) top speed, acceleration, deceleration
    feats: np.ndarray
    ball_feats: np.ndarray
    target: np.ndarray  # (N_FUTURE, players, 2) displacement from the anchor
    tmask: np.ndarray  # (N_FUTURE, players) detected and present
    history: np.ndarray  # (players, 2) history features
    det0: np.ndarray  # (players,) detected at the anchor
    involved: np.ndarray  # (players,) his real track comes within INVOLVED_M of the ball within the horizon


def anchor_window(ms: MatchState, a: int) -> Window | None:
    m = ms.m
    centre = np.array([PITCH_X / 2, PITCH_Y / 2])
    team = int(ms.lpt[a])
    sign = int(ms.signs[team, a])
    att = np.flatnonzero(ms.present[a] & (m.team == team) & ms.present[a - VEL_FRAMES])
    dfn = np.flatnonzero(ms.present[a] & (m.team != team) & ms.present[a - VEL_FRAMES])
    lo = MIN_TEAM_SC2019 if m.source == "skillcorner2019" else MIN_TEAM
    if not (lo <= len(att) <= MAX_TEAM and lo <= len(dfn) <= MAX_TEAM):
        return None
    cols = np.concatenate([att, dfn])
    xy = (m.pos[a, cols] - centre) * sign + centre
    vel = (m.pos[a, cols] - m.pos[a - VEL_FRAMES, cols]) * HZ / VEL_FRAMES * sign
    ball_xy = (m.ball[a, :2] - centre) * sign + centre
    holder = np.flatnonzero(np.linalg.norm(xy[: len(att)] - ball_xy, axis=1) <= OWN_RADIUS)
    on_ball = bool(m.owner[a] == team and len(holder) > 0)
    passer = int(holder[np.argmin(np.linalg.norm(xy[holder] - ball_xy, axis=1))]) if on_ball else 0
    k = np.array([ms.kin.get(str(g), ms.kin[""]) for g in m.group[cols]])
    ia, idf = np.arange(len(att)), np.arange(len(att), len(cols))
    scene = Scene(_team(xy[ia], vel[ia], k[ia], m.is_gk[att]), _team(xy[idf], vel[idf], k[idf], m.is_gk[dfn]), passer)
    ball_vel = (m.ball[a] - m.ball[a - VEL_FRAMES]) * HZ / VEL_FRAMES * np.array([sign, sign, 1.0])
    back = max(a - int(round(HISTORY_S * HZ)), 0)
    past = (m.pos[a, cols] - m.pos[back, cols]) * sign
    past = np.where(np.isnan(past), vel * HISTORY_S, past)
    context = SceneContext(ms.slots[a, att] * sign, ms.slots[a, dfn] * sign, float(ms.clock[a]), ball_vel,
                           float(m.ball[a, 2]), ball_xy, on_ball, past)  # fmt: skip
    feats = player_features(scene, context)
    b = ball_features(scene, context)
    fut = m.ball[a : a + N_FUTURE + 1].astype(float)
    fut_xy = (fut[:, :2] - centre) * sign + centre
    xyz = np.column_stack([fut_xy, fut[:, 2]])
    poss = np.where(m.owner[a : a + N_FUTURE + 1] == team, POSSESSION_OURS,
                    np.where(m.owner[a : a + N_FUTURE + 1] >= 0, POSSESSION_THEIRS, POSSESSION_LOOSE))  # fmt: skip
    path = BallPath(np.arange(N_PATH) * PATH_DT, xyz, backward_velocity(xyz, PATH_DT), poss.astype(np.int64))
    tgt = (m.pos[a + 1 : a + N_FUTURE + 1, cols] - centre) * sign + centre
    tmask = m.detected[a + 1 : a + N_FUTURE + 1, cols] & ~np.isnan(tgt[..., 0])
    gap = np.linalg.norm(tgt - fut_xy[1:, None], axis=-1)
    involved = (np.where(tmask & np.isfinite(gap), gap, np.inf) <= INVOLVED_M).any(axis=0)
    return Window(
        scene, context, path, on_ball, cols, k, feats, b, np.nan_to_num(tgt - xy[None]), tmask,
        history_features(scene, context), m.detected[a, cols].copy(), involved,
    )  # fmt: skip


def arrival_frames(match: str) -> np.ndarray:
    """The 10 Hz frames (the latest at or before the touch) of the real arrivals and clean interceptions of a
    calibration match, from the oracle samples; none for other matches."""
    if match not in td.IDSSE_MATCHES and match not in td.SC_CALIBRATION:
        return np.zeros(0, int)
    if not ORACLE_SAMPLES.exists():
        raise FileNotFoundError(f"{ORACLE_SAMPLES} is missing: run python -m halo_sport.oracle to write the samples")
    rows = [d["end_row"] for d in json.loads(ORACLE_SAMPLES.read_text()) if d["match_id"] == match]
    factor = (25.0 if match in td.IDSSE_MATCHES else 10.0) / HZ
    return np.unique(np.floor(np.asarray(rows, float) / factor + 1e-9).astype(int))


def anchors(ms: MatchState) -> tuple[np.ndarray, np.ndarray]:
    """The anchor frames (every 0.2 s, kicks, real arrivals and interceptions) whose window keeps the ball in play and
    in one period from 0.3 s before to 4.0 s after, and whether each is a kick."""
    m = ms.m
    n = len(m.pos)
    ok_frame = m.live & (m.period > 0) & ~np.isnan(m.ball[:, 0])
    bad = np.concatenate([[0], np.cumsum(~ok_frame)])
    f = np.arange(VEL_FRAMES, n - N_FUTURE - 1)
    clean = (bad[f + N_FUTURE + 1] - bad[f - VEL_FRAMES]) == 0
    clean &= m.period[f - VEL_FRAMES] == m.period[f + N_FUTURE]
    clean &= ms.lpt[f] >= 0
    regular = (f % ANCHOR_STEP) == 0
    kick = np.isin(f, m.kicks)
    found = f[clean & (regular | kick | np.isin(f, ms.arrivals))]
    return found, np.isin(found, m.kicks)


def build_windows(m: Match10) -> dict[str, np.ndarray]:
    """Every training window of one match, in the frame where the team in possession attacks towards x = 105."""
    ms = MatchState.build(m)
    out: dict[str, list] = {k: [] for k in ("feats", "mask", "ball", "path", "pos", "vel", "kin", "target", "tmask",
                                             "is_kick", "is_arrival", "frame", "is_gk", "hist", "det0",
                                             "involved")}  # fmt: skip
    for a, kicked in zip(*anchors(ms), strict=True):
        w = anchor_window(ms, int(a))
        if w is None:
            continue
        att, dfn = w.scene.attackers, w.scene.defenders
        padded = partial(_pad, extra=N_TOKENS - len(w.cols))
        out["feats"].append(padded(w.feats.astype(np.float32)))
        out["mask"].append(padded(np.ones(len(w.cols), bool), fill=False))
        out["ball"].append(w.ball_feats.astype(np.float32))
        out["path"].append(path_features(w.path).astype(np.float32))
        out["pos"].append(padded(np.concatenate([att.pos, dfn.pos]).astype(np.float32)))
        out["vel"].append(padded(np.concatenate([att.vel, dfn.vel]).astype(np.float32)))
        out["kin"].append(padded(w.kin.astype(np.float32), fill=1.0))
        out["target"].append(padded(w.target.swapaxes(0, 1).astype(np.float16)))
        out["tmask"].append(padded(w.tmask.T.copy(), fill=False))
        out["is_kick"].append(bool(kicked))
        out["is_arrival"].append(bool(a in ms.arrivals))
        out["frame"].append(int(a))
        out["is_gk"].append(padded(ms.m.is_gk[w.cols].copy(), fill=False))
        out["hist"].append(padded(w.history.astype(np.float32)))
        out["det0"].append(padded(w.det0, fill=False))
        out["involved"].append(padded(w.involved, fill=False))
    return {k: np.stack(v) if v else np.zeros(0) for k, v in out.items()}


def cache_version(path: Path) -> int:
    """The windows version of a cached match (0 for a cache written before versions)."""
    with np.load(path) as z:
        return int(z["version"]) if "version" in z.files else 0


def _build_one(job) -> None:
    match, rebuild = job
    path = OUT_DIR / f"{match}.npz"
    if path.exists() and not rebuild and cache_version(path) == WINDOWS_VERSION:
        return
    w = build_windows(load_match(match))
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **w, version=WINDOWS_VERSION, prior_matches=np.array(kinematics_matches()))
    tmp.replace(path)
    _say(f"{match}: {len(w['frame'])} windows, {int(w['is_kick'].sum())} at kicks, {int(w['is_arrival'].sum())} at "
         "arrivals and interceptions")  # fmt: skip


def build_all(matches, rebuild: bool = False, workers: int = 4) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as ex:
        list(ex.map(_build_one, [(m, rebuild) for m in matches]))


# --------------------------------------------------------------------------------------------------------------------
# Calibrated physics fit
# --------------------------------------------------------------------------------------------------------------------

PHYSICS_DELAYS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
PHYSICS_LEADS = (0.25, 0.5, 1.0, 2.0, 4.0)
PHYSICS_PULLS = (0.0, 0.15, 0.3, 0.5)
PHYSICS_SHIFTS = (0.0, 0.5, 1.0)
PHYSICS_ANCHORS = 200  # kick anchors per training match for the blend fit
PHYSICS_TIMES = tuple(np.arange(1, 9) * 0.5)


def fit_physics(matches) -> dict:
    """Per team (in possession, out of possession) and axis: the gain and delay (grid) with which the team centroid
    follows the ball, by least squares over every window and horizon 1-4 s at which the team has a detected player
    (a horizon with none has no centroid and is left out)."""
    centre = np.array([PITCH_X / 2, PITCH_Y / 2])
    rows = {0: [], 1: []}
    for match in matches:
        with np.load(OUT_DIR / f"{match}.npz") as z:
            mask, tgt, tmask, path = z["mask"], z["target"].astype(float), z["tmask"], z["path"]
            ball = (path[..., :2] + 1) * centre
            att = z["feats"][..., SIDE_FEATURE] > 0
            for side, team in ((0, att), (1, ~att)):
                m = (mask & team)[:, :, None] & tmask
                seen = m.sum(1)
                shift = (tgt * m[..., None]).sum(1) / np.maximum(seen, 1)[..., None]
                rows[side].append((shift, ball, seen > 0))
    gain = np.zeros((2, 2))
    delay = np.zeros((2, 2))
    report = {}
    for side in (0, 1):
        shift = np.concatenate([r[0] for r in rows[side]])
        ball = np.concatenate([r[1] for r in rows[side]])
        seen = np.concatenate([r[2] for r in rows[side]])
        for axis in (0, 1):
            best = None
            for d in PHYSICS_DELAYS:
                xs, ys = [], []
                for h in range(10, N_FUTURE + 1, 5):
                    k = max(int(round((h / HZ - d) * HZ)), 0)
                    ok = seen[:, h - 1]
                    xs.append(ball[ok, k, axis] - ball[ok, 0, axis])
                    ys.append(shift[ok, h - 1, axis])
                x, y = np.concatenate(xs), np.concatenate(ys)
                g = float(x @ y / max(x @ x, 1e-9))
                sse = float(((y - g * x) ** 2).mean())
                if best is None or sse < best[0]:
                    best = (sse, g, d)
            gain[side, axis], delay[side, axis] = best[1], best[2]
            report[f"side{side}_axis{axis}"] = {"gain": best[1], "delay": best[2], "mse": best[0]}
    return {"gain": gain.tolist(), "delay": delay.tolist(), "fit": report, "matches": list(matches)}


def _blend_errors(job) -> np.ndarray:
    """Summed error and count ``(leads, pulls, shifts, 2)`` of every blend over the kick anchors of one match."""
    match, gain, delay = job
    ms = MatchState.build(load_match(match))
    frames, is_kick = anchors(ms)
    kicks = frames[is_kick]
    kicks = kicks[np.linspace(0, len(kicks) - 1, min(PHYSICS_ANCHORS, len(kicks))).astype(int)]
    consts = EngineConstants(reaction=0.0)
    out = np.zeros((len(PHYSICS_LEADS), len(PHYSICS_PULLS), len(PHYSICS_SHIFTS), 2))
    steps = [int(round(t * HZ)) - 1 for t in PHYSICS_TIMES]
    for a in kicks:
        w = anchor_window(ms, int(a))
        if w is None or not w.on_ball:
            continue
        pos0 = np.concatenate([w.scene.attackers.pos, w.scene.defenders.pos])
        for i, lead in enumerate(PHYSICS_LEADS):
            for j, pull in enumerate(PHYSICS_PULLS):
                for k, shift in enumerate(PHYSICS_SHIFTS):
                    phys = CalibratedPhysics(np.asarray(gain), np.asarray(delay), TAU_OBS, lead, pull, shift)
                    fut = phys.futures(w.scene, [w.path], w.context, [None], consts)[0]
                    for t, h in zip(PHYSICS_TIMES, steps, strict=True):
                        m = w.tmask[h]
                        p = fut.raw(t)[0]
                        out[i, j, k, 0] += np.linalg.norm(p[m] - pos0[m] - w.target[h][m], axis=1).sum()
                        out[i, j, k, 1] += m.sum()
    return out


def fit_physics_blend(matches, gain, delay, workers: int = 6) -> dict:
    """The lead, slot pull and shift scale of the calibrated physics, by grid search of the mean displacement error
    at 0.5-4 s over kick anchors of the given matches."""
    with ProcessPoolExecutor(workers) as ex:
        total = sum(ex.map(_blend_errors, [(m, gain, delay) for m in matches]))
    err = total[..., 0] / np.maximum(total[..., 1], 1)
    i, j, k = np.unravel_index(np.argmin(err), err.shape)
    return {
        "lead": PHYSICS_LEADS[i],
        "pull": PHYSICS_PULLS[j],
        "shift_scale": PHYSICS_SHIFTS[k],
        "blend_mean_error_m": float(err[i, j, k]),
        "blend_grid": {
            "leads": PHYSICS_LEADS,
            "pulls": PHYSICS_PULLS,
            "shifts": PHYSICS_SHIFTS,
            "mean_error_m": err.round(4).tolist(),
        },  # fmt: skip
    }
