"""Fit the event-tree constants on the calibration matches (PRD §6.1, Validation item 5).

    python -m halo_sport.fit_event_trees [--out DIR]

Fits, all on calibration matches only:

- ``T_up``: after a keeper's dive at a shot, the time until his speed first exceeds 2 m/s again (IDSSE, and
  SkillCorner frames where the keeper is detected). Fewer than ``MIN_SAMPLES`` clean dives keep the DEFAULT.
- The held share: a logistic of shot speed and height on the IDSSE saves (``SaveResult`` held vs cleared).
- Contact constants, layer 1: maximum likelihood on the incoming and outgoing ball velocity of IDSSE tracking contacts
  (blocks and parries matched to ``BlockedShot`` and ``SavedShot``; leg deflections of passes from the ball track).
  Layer 2 (Wyscout landing zones) needs the Wyscout open events, which are not on disk.
- ``q_ctrl``: after a defender's first contact with a failed SkillCorner pass, does his team keep the ball 1 s?

Writes the accepted values under ``event_trees`` in ``halo_sport/fitted/constants.json`` and every number, accepted
or not, to ``DIR/event_trees_fit.json``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from halo_sport import ball_events
from halo_sport import tracking_data as td
from halo_sport.contacts import BODY_CENTRE, BODY_SIDE, LEG_HEIGHT, LEG_SIDE, parry_deflection, plane_deflection
from halo_sport.event_trees import FITTED, TreeConstants, q_ctrl
from halo_sport.kscev import EngineConstants

# A fit replaces its DEFAULT only with at least this many samples (the PRD's rule for T_up, used for every fit here).
MIN_SAMPLES = 15
IDSSE_FIRST_FRAME = 10000
DIVE_PEAK = 3.0
LANDED = 1.0
UP_SPEED = 2.0
# Velocity measurement noise of an outgoing ball (m/s), profiled out of the contact likelihood on this grid.
NOISE_GRID = (1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0)
_NODES = np.linspace(-3.0, 3.0, 25)
_NODE_W = np.exp(-0.5 * _NODES**2) / np.exp(-0.5 * _NODES**2).sum()


def _say(text: str) -> None:
    sys.stderr.write(f"{text}\n")
    sys.stderr.flush()


# --------------------------------------------------------------------------------------------------------------------
# Events
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Shot:
    """One IDSSE shot: tracking row of the event, the shooter, the result tag, the keeper or blocker ID, whether it
    is a header, and the data provider's ``xG``."""

    row: int
    shooter: str
    result: str
    save_result: str
    other: str
    header: bool
    xg: float


def idsse_shots(match: str) -> list[Shot]:
    out = []
    root = ET.parse(next(td.IDSSE.glob(f"DFL_03_02_*{match}.xml"))).getroot()
    for ev in root.iter("Event"):
        shot = ev.find("ShotAtGoal")
        frame = ev.get("CalculatedFrame")
        if shot is None or frame is None:
            continue
        child = next(iter(shot), None)
        tag = child.tag if child is not None else ""
        other = ""
        if tag == "SavedShot":
            other = child.get("GoalKeeper", "")
        elif tag == "BlockedShot":
            other = child.get("Player", "")
        out.append(
            Shot(
                int(frame) - IDSSE_FIRST_FRAME,
                shot.get("Player", ""),
                tag,
                child.get("SaveResult", "") if child is not None else "",
                other,
                shot.get("TypeOfShot") == "head",
                float(shot.get("xG", "nan")),
            )
        )
    return out


def sc_shots(match: str, track: td.Tracking) -> list[tuple[int, int]]:
    """``(frame, shooter column)`` of every SkillCorner shot."""
    col = {pid: i for i, pid in enumerate(track.player_ids)}
    out = []
    with (td.SKILLCORNER / "matches" / match / f"{match}_dynamic_events.csv").open() as f:
        for row in csv.DictReader(f):
            if row["event_type"] == "player_possession" and row["end_type"] == "shot" and row["player_id"] in col:
                out.append((int(row["frame_end"]), col[row["player_id"]]))
    return out


# --------------------------------------------------------------------------------------------------------------------
# Tracking helpers
# --------------------------------------------------------------------------------------------------------------------


def _speed(track: td.Tracking, col: int, lo: int, hi: int) -> np.ndarray:
    """Player speed over frames ``lo..hi`` from a central difference over 0.2 s; NaN off the pitch or undetected."""
    w = max(1, round(0.1 * track.fps))
    idx = np.arange(lo, hi)
    a, b = np.clip(idx - w, 0, len(track.pos) - 1), np.clip(idx + w, 0, len(track.pos) - 1)
    v = (track.pos[b, col] - track.pos[a, col]) * track.fps / (b - a).clip(1)[:, None]
    s = np.linalg.norm(v, axis=1)
    ok = track.detected[a, col] & track.detected[b, col] & (track.period[a] == track.period[b])
    return np.where(ok, s, np.nan)


def kick_row(track: td.Tracking, row: int, search_s: float = 0.6) -> int:
    """The frame near ``row`` where the ball speed rises most (the kick)."""
    k = round(search_s * track.fps)
    lo, hi = max(1, row - k), min(len(track.ball) - 4, row + k)
    v = np.linalg.norm(np.diff(track.ball[lo - 1 : hi + 4], axis=0), axis=1) * track.fps
    rise = v[3:] - v[:-3]
    if not np.isfinite(rise).any():
        return row
    return lo + int(np.nanargmax(rise))


# --------------------------------------------------------------------------------------------------------------------
# T_up
# --------------------------------------------------------------------------------------------------------------------


def dive_get_up(track: td.Tracking, keeper: int, shot_row: int) -> float | None:
    """Seconds from the end of a keeper's dive to his speed first exceeding ``UP_SPEED``; ``None`` if no clean dive:
    peak speed at least ``DIVE_PEAK`` within 1 s of the shot, below ``LANDED`` within 1.5 s, every frame seen."""
    fps = track.fps
    end = min(len(track.pos) - 1, shot_row + round(7 * fps))
    s = _speed(track, keeper, shot_row, end)
    if len(s) < round(3 * fps) or np.isnan(s[: round(1.5 * fps)]).any():
        return None
    peak = int(np.argmax(s[: round(1.0 * fps)]))
    if s[peak] < DIVE_PEAK:
        return None
    down = np.flatnonzero(s[peak:] < LANDED)
    if not len(down) or peak + down[0] > round(1.5 * fps):
        return None
    landed = peak + int(down[0])
    up = np.flatnonzero(s[landed:] > UP_SPEED)
    if not len(up) or np.isnan(s[landed : landed + up[0]]).any():
        return None
    return float(up[0] / fps)


def _defending_keeper(track: td.Tracking, shooter: int) -> int | None:
    cols = np.flatnonzero(track.is_gk & (track.team != track.team[shooter]) & (track.team >= 0))
    return int(cols[0]) if len(cols) == 1 else None


# --------------------------------------------------------------------------------------------------------------------
# Contacts
# --------------------------------------------------------------------------------------------------------------------


# A passive deflection cannot add speed: an outgoing ball faster than this over the incoming one was kicked.
KICKED = 1.0


@dataclass(frozen=True)
class Contact:
    kind: str
    v_in: np.ndarray
    v_out: np.ndarray
    ball: np.ndarray
    body: np.ndarray


def _first_contact(track, row: int, horizon_s: float, cols) -> ball_events.BallContact | None:
    frames = np.arange(row + 2, min(len(track.ball) - 10, row + round(horizon_s * track.fps)))
    for c in ball_events.detect_contacts(track, frames):
        if c.player in cols:
            return c
    return None


def shot_contacts(track: td.Tracking, shots: list[Shot]) -> tuple[list[Contact], list[dict]]:
    """Blocks and parries of one match, and the features of every save (speed, height at the keeper, held)."""
    col = {pid: i for i, pid in enumerate(track.player_ids)}
    contacts, saves = [], []
    for shot in shots:
        if shot.shooter not in col or shot.other not in col:
            continue
        row = kick_row(track, shot.row)
        other = col[shot.other]
        hit = _first_contact(track, row, 2.0, {other})
        if shot.result == "SavedShot":
            if hit is not None and np.isfinite(hit.v_in).all():
                saves.append(
                    {
                        "speed": float(np.linalg.norm(hit.v_in)),
                        "height": float(hit.ball[2]),
                        "held": shot.save_result == "held",
                    }
                )
            if hit is not None and shot.save_result != "held":
                keeper = track.pos[hit.frame, other]
                contacts.append(Contact("parry", hit.v_in, hit.v_out, hit.ball, keeper))
        elif shot.result == "BlockedShot" and hit is not None:
            contacts.append(Contact("block", hit.v_in, hit.v_out, hit.ball, track.pos[hit.frame, other]))
        elif shot.result == "ShotWoodWork":
            contacts.append(Contact("woodwork", np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(2)))
    return contacts, saves


def pass_deflections(track: td.Tracking) -> list[Contact]:
    """Leg deflections of passes from the ball track alone (IDSSE pass events carry no tracking frame): a contact by a
    player of the other team than the kicker, on a ball that flew at least 0.3 s at 8 m/s or more with nobody within
    1.5 m, after which it runs on at least 0.4 s with nobody within 1.5 m (touched, not controlled)."""
    out = []
    fps = track.fps
    flight, loose = round(0.3 * fps), round(0.4 * fps)
    ball = track.ball
    near = np.full(len(ball), np.inf)
    for lo in range(0, len(ball), 20000):
        hi = min(len(ball), lo + 20000)
        d = np.linalg.norm(track.pos[lo:hi] - ball[lo:hi, None, :2], axis=2)
        near[lo:hi] = np.nanmin(np.where(np.isnan(d), np.inf, d), axis=1)
    for c in ball_events.detect_contacts(track):
        f = c.frame
        if f - flight - 5 < 0 or f + loose + 5 >= len(ball) or np.linalg.norm(c.v_in[:2]) < 8.0:
            continue
        if (near[f - flight : f - 1] < 1.5).any() or (near[f + 4 : f + 4 + loose] < 1.5).any():
            continue
        before = np.flatnonzero(near[max(0, f - round(4 * fps)) : f - flight] < 1.0)
        if not len(before):
            continue
        k = max(0, f - round(4 * fps)) + int(before[-1])
        d = np.linalg.norm(track.pos[k] - ball[k, :2], axis=1)
        kicker = int(np.nanargmin(np.where(np.isnan(d), np.inf, d)))
        if track.team[kicker] == track.team[c.player] or track.team[c.player] < 0 or c.ball[2] > LEG_HEIGHT + 0.4:
            continue
        out.append(Contact("leg", c.v_in, c.v_out, c.ball, track.pos[f, c.player]))
    return out


def _log_mix(pred: np.ndarray, obs: np.ndarray, sigma: float) -> np.ndarray:
    """Log-likelihood per contact of ``obs`` under a mix over normal nodes of predictions ``pred`` (nodes, n, 3)."""
    sq = np.sum((pred - obs[None]) ** 2, axis=-1)
    logs = -0.5 * sq / sigma**2 - 3 * math.log(sigma)
    top = logs.max(axis=0)
    return top + np.log(np.sum(_NODE_W[:, None] * np.exp(logs - top), axis=0))


def fit_plane(contacts: list[Contact], centre: float, side: float) -> dict:
    """Maximum likelihood of (restitution, spread) of a plane deflection, the noise profiled out."""
    v_in = np.stack([c.v_in for c in contacts])
    v_out = np.stack([c.v_out for c in contacts])
    ball = np.stack([c.ball for c in contacts])
    body = np.stack([c.body for c in contacts])
    best = (-np.inf, None)
    for e in np.arange(0.0, 1.0001, 0.05):
        for k in np.arange(0.05, 1.5001, 0.05):
            pred = np.stack(
                [plane_deflection(v_in, ball, body, centre, side, e, k, np.full(len(v_in), z)) for z in _NODES]
            )
            for s in NOISE_GRID:
                ll = float(_log_mix(pred, v_out, s).sum())
                if ll > best[0]:
                    best = (ll, (float(e), float(k), s))
    return {
        "n": len(contacts),
        "restitution": best[1][0],
        "spread": best[1][1],
        "noise": best[1][2],
        "loglik": best[0],
    }


def fit_parry(contacts: list[Contact]) -> dict:
    v_in = np.stack([c.v_in for c in contacts])
    v_out = np.stack([c.v_out for c in contacts])
    dive = np.stack([np.zeros(len(contacts)), np.sign(np.stack([c.ball[1] - c.body[1] for c in contacts]))], -1)
    best = (-np.inf, None)
    for lam in np.arange(0.0, 2.0001, 0.1):
        for e in np.arange(0.0, 1.0001, 0.05):
            cc = replace(TreeConstants().contacts, parry_lambda=float(lam), parry_restitution=float(e))
            from_model = parry_deflection(v_in, dive, cc)
            for s in NOISE_GRID:
                ll = float(_log_mix(from_model[None], v_out, s).sum())
                if ll > best[0]:
                    best = (ll, (float(lam), float(e), s))
    return {
        "n": len(contacts),
        "lambda": best[1][0],
        "restitution": best[1][1],
        "noise": best[1][2],
        "loglik": best[0],
    }


# --------------------------------------------------------------------------------------------------------------------
# Held share
# --------------------------------------------------------------------------------------------------------------------


def fit_held(saves: list[dict]) -> dict:
    """``sigmoid(a + b (speed - 20) + c (height - 1))`` by Newton steps on the log-likelihood, with a small ridge on
    ``b`` and ``c`` so a few dozen saves cannot run them off."""
    x = np.stack([np.ones(len(saves)), [s["speed"] - 20 for s in saves], [s["height"] - 1 for s in saves]], 1)
    y = np.array([s["held"] for s in saves], float)
    ridge = np.diag([0.0, 1.0, 1.0])
    w = np.zeros(3)
    for _ in range(50):
        p = 1 / (1 + np.exp(-x @ w))
        grad = x.T @ (y - p) - ridge @ w
        hess = x.T @ (x * (p * (1 - p))[:, None]) + ridge
        w += np.linalg.solve(hess, grad)
    return {"n": len(saves), "held_rate": float(y.mean()), "coef": [float(v) for v in w]}


# --------------------------------------------------------------------------------------------------------------------
# q_ctrl
# --------------------------------------------------------------------------------------------------------------------


def q_ctrl_samples(match: str, track: td.Tracking) -> list[tuple[float, float, bool]]:
    """``(ball speed, ball height, kept)`` at a defender's first contact with each failed pass: the first frame after
    the pass a defender is within 1.5 m of a playable ball. ``kept``: his team holds the ball for 1 s from then."""
    rows = []
    with (td.SKILLCORNER / "matches" / match / f"{match}_dynamic_events.csv").open() as f:
        for row in csv.DictReader(f):
            if row["event_type"] == "player_possession":
                rows.append(row)
    rows.sort(key=lambda r: int(r["frame_start"]))
    team_of = {str(pid): int(t) for pid, t in zip(track.player_ids, track.team, strict=True)}
    out = []
    seen = set()
    for i, row in enumerate(rows):
        if row["end_type"] != "pass" or row["pass_outcome"] != "unsuccessful" or row["event_id"] in seen:
            continue
        seen.add(row["event_id"])
        if row["player_id"] not in team_of or i + 1 >= len(rows):
            continue
        ours = team_of[row["player_id"]]
        start = int(row["frame_end"])
        nxt = int(rows[i + 1]["frame_start"])
        if nxt - start > 5 * track.fps or nxt >= len(track.ball):
            continue
        contact = None
        for f in range(start + 1, nxt + 1):
            b = track.ball[f]
            if np.isnan(b).any() or b[2] > 2.0:
                continue
            d = np.linalg.norm(track.pos[f] - b[:2], axis=1)
            theirs = (track.team != ours) & (track.team >= 0) & track.detected[f] & (d <= 1.5)
            if theirs.any():
                contact = f
                break
        if contact is None or contact < 2 or np.isnan(track.ball[contact - 2 : contact + 1]).any():
            continue
        v = (track.ball[contact] - track.ball[contact - 2]) * track.fps / 2
        kept_until = contact
        for later in rows[i + 1 :]:
            if later["player_id"] not in team_of or team_of[later["player_id"]] == ours:
                break
            kept_until = int(later["frame_end"])
        kept = (kept_until - contact) / track.fps >= 1.0
        out.append((float(np.linalg.norm(v[:2])), float(track.ball[contact, 2]), bool(kept)))
    return out


def fit_q_ctrl(samples: list[tuple[float, float, bool]], consts: EngineConstants) -> dict:
    speed = np.array([s[0] for s in samples])
    height = np.array([s[1] for s in samples])
    y = np.array([s[2] for s in samples], float)
    best = (-np.inf, None)
    for base in np.arange(0.30, 1.0001, 0.01):
        for loss in np.arange(0.0, 0.3001, 0.005):
            tc = TreeConstants(q_ctrl_base=float(base), q_ctrl_speed_loss=float(loss))
            q = np.clip(q_ctrl(speed, height, np.zeros(len(y), bool), tc, consts), 1e-4, 1 - 1e-4)
            ll = float(np.sum(y * np.log(q) + (1 - y) * np.log(1 - q)))
            if ll > best[0]:
                best = (ll, (float(base), float(loss)))
    return {
        "n": len(samples),
        "kept_rate": float(y.mean()),
        "base": round(best[1][0], 3),
        "speed_loss": round(best[1][1], 3),
        "loglik": best[0],
        "mean_speed": float(speed.mean()),
        "mean_height": float(height.mean()),
    }


# --------------------------------------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=td.CACHE / "event_trees")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    consts = EngineConstants()
    report: dict = {"min_samples": MIN_SAMPLES}

    dives, dives_parried = [], []
    contacts: list[Contact] = []
    saves: list[dict] = []
    for m in td.IDSSE_MATCHES:
        track = td.idsse_tracking(m)
        shots = idsse_shots(m)
        col = {pid: i for i, pid in enumerate(track.player_ids)}
        for shot in shots:
            if shot.shooter not in col:
                continue
            keeper = _defending_keeper(track, col[shot.shooter])
            if keeper is None:
                continue
            t = dive_get_up(track, keeper, kick_row(track, shot.row))
            if t is not None:
                dives.append(("idsse", m, t))
                if shot.result == "SavedShot" and shot.save_result != "held":
                    dives_parried.append(t)
        found, match_saves = shot_contacts(track, shots)
        contacts += found + pass_deflections(track)
        saves += match_saves
        _say(f"{m}: {len(shots)} shots, {len(dives)} dives, {len(contacts)} contacts, {len(saves)} saves")

    samples = []
    for m in td.SC_CALIBRATION:
        track = td.skillcorner_tracking(m)
        for frame, shooter in sc_shots(m, track):
            keeper = _defending_keeper(track, shooter)
            if keeper is not None:
                t = dive_get_up(track, keeper, frame)
                if t is not None:
                    dives.append(("skillcorner", m, t))
        samples += q_ctrl_samples(m, track)
        _say(f"{m}: {len(dives)} dives, {len(samples)} q_ctrl samples")

    fitted: dict = {}
    t_up = np.array([d[2] for d in dives])
    report["t_up"] = {
        "n": len(t_up),
        "n_idsse": sum(d[0] == "idsse" for d in dives),
        "median": float(np.median(t_up)) if len(t_up) else None,
        "mean": float(t_up.mean()) if len(t_up) else None,
        "quartiles": [float(q) for q in np.percentile(t_up, [25, 75])] if len(t_up) else None,
        "parried_idsse_median": float(np.median(dives_parried)) if dives_parried else None,
        "parried_idsse_n": len(dives_parried),
    }
    if len(t_up) >= MIN_SAMPLES:
        fitted["t_up"] = round(float(np.median(t_up)), 3)

    report["held"] = fit_held(saves) if saves else {"n": 0}
    if len(saves) >= MIN_SAMPLES:
        fitted["held"] = [round(v, 4) for v in report["held"]["coef"]]

    report["q_ctrl"] = fit_q_ctrl(samples, consts) if samples else {"n": 0}
    if len(samples) >= MIN_SAMPLES:
        fitted["q_ctrl_base"] = report["q_ctrl"]["base"]
        fitted["q_ctrl_speed_loss"] = report["q_ctrl"]["speed_loss"]

    passive = [
        c for c in contacts if c.kind == "woodwork" or np.linalg.norm(c.v_out) <= np.linalg.norm(c.v_in) + KICKED
    ]
    by_kind = {k: [c for c in passive if c.kind == k] for k in ("block", "leg", "parry", "woodwork")}
    report["contacts"] = {
        "counts": {k: len(v) for k, v in by_kind.items()},
        "kicked_dropped": {k: sum(c.kind == k for c in contacts) - len(v) for k, v in by_kind.items()},
    }
    cc_fit: dict = {}
    for kind, centre, side in (("block", BODY_CENTRE, BODY_SIDE), ("leg", LEG_HEIGHT / 2, LEG_SIDE)):
        if len(by_kind[kind]) >= 3:
            report["contacts"][kind] = fit_plane(by_kind[kind], centre, side)
            if len(by_kind[kind]) >= MIN_SAMPLES:
                cc_fit[f"{kind}_restitution"] = report["contacts"][kind]["restitution"]
                cc_fit[f"{kind}_spread"] = report["contacts"][kind]["spread"]
    if len(by_kind["parry"]) >= 3:
        report["contacts"]["parry"] = fit_parry(by_kind["parry"])
        if len(by_kind["parry"]) >= MIN_SAMPLES:
            cc_fit["parry_lambda"] = report["contacts"]["parry"]["lambda"]
            cc_fit["parry_restitution"] = report["contacts"]["parry"]["restitution"]
    report["contacts"]["layer_2"] = "not run: the Wyscout open events are not on disk"
    if cc_fit:
        fitted["contacts"] = cc_fit
    report["fitted"] = fitted
    report["defaults"] = asdict(TreeConstants())

    (args.out / "event_trees_fit.json").write_text(json.dumps(report, indent=1, default=float))
    data = json.loads(FITTED.read_text()) if FITTED.exists() else {}
    data["event_trees"] = fitted
    FITTED.write_text(json.dumps(data, indent=1) + "\n")
    _say(json.dumps(report, indent=1, default=float))


if __name__ == "__main__":
    main()
