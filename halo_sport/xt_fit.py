"""Fit a 12 x 8 expected-threat grid (Singh 2019) on the event files of the 18 calibration matches.

    python -m halo_sport.xt_fit [--out PATH]

This is not the engine's grid. The engine reads ``halo_sport/fitted/xt_grid.json`` (PRD §6.1: socceraction on the
Wyscout open events, ``halo_sport/offline/fit_xt_wyscout.py``). This module gives the calibration-only grids the
oracle and the scene-value checks use, above all ``leave_one_out_grids``: a match held out of a fit never sees its
own goals through the grid. ``main`` writes its grid to ``OUT`` in the cache, never over the shipped grid.

``xT(x) = s(x) g(x) + m(x) sum_z T(x, z) xT(z)``, solved by value iteration. ``s`` and ``m`` are the shares of shots
and moves among the actions that start in cell ``x``; ``T(x, z)`` is the share of moves from ``x`` that reach ``z``
in our possession (a failed move adds nothing). Thin cells borrow from their neighbours: the action counts behind
``s`` and the rows of ``T`` with fewer than ``MIN_MOVES`` moves are smoothed with a Gaussian of one cell, and ``g``
is a logistic of shot distance and angle fitted on all shots, because a cell holds only a few goals.

The fit pools every action with its exact left-right reflection (``y -> PITCH_Y - y``, the reflected cell
``XT_SHAPE[1] - 1 - iy``), so the grid is symmetric by construction: a mirrored scene reads the same threat.

Moves: SkillCorner player possessions give a carry (start to end) and a pass (end to the next possession's start);
IDSSE plays give a pass plus the receiver's carry (play to the next event of the same team).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

from halo_sport import ball_events as be
from halo_sport import tracking_data as td
from halo_sport.calibration import fit_logistic
from halo_sport.kscev import GOAL_HALF_WIDTH, GOAL_Y, PITCH_X, PITCH_Y, XT_GRID_FILE, XT_SHAPE, xt_cell

# The calibration-only grid ``main`` writes; the engine's grid is ``kscev.XT_GRID_FILE``.
OUT = td.CACHE / "xt_fit" / "calibration_xt_grid.json"
MIN_MOVES = 20
SMOOTH_CELLS = 1.0
MIN_CARRY_M = 1.0
CONVERGED = 1e-9


@dataclass(frozen=True)
class Actions:
    """Actions in the attacking frame (towards ``x = PITCH_X``). ``moves``: ``(n, 4)`` start and end, end NaN for a
    failed move. ``shots``: ``(k, 2)`` positions; ``goals``: ``(k,)`` bool."""

    moves: np.ndarray
    shots: np.ndarray
    goals: np.ndarray


def _clip(x: float, y: float) -> tuple[float, float]:
    return min(max(x, 0.0), PITCH_X), min(max(y, 0.0), PITCH_Y)


def skillcorner_actions(match_id: str) -> Actions:
    rows = [r for r in td.skillcorner_possessions(match_id) if r["x_start"] and r["x_end"]]
    moves, shots, goals = [], [], []

    def place(row: dict, end: str) -> tuple[float, float]:
        x, y = td.skillcorner_xy(match_id, float(row[f"x_{end}"]), float(row[f"y_{end}"]))
        return _clip(float(x), float(y))

    for cur, nxt in zip(rows, rows[1:] + [None], strict=True):
        start, end = place(cur, "start"), place(cur, "end")
        if math.dist(start, end) >= MIN_CARRY_M:
            moves.append((*start, *end))
        if cur["end_type"] == "shot":
            shots.append(end)
            goals.append(cur["game_interruption_after"] == "goal_for")
        elif cur["end_type"] == "pass":
            if cur["pass_outcome"] == "successful" and nxt is not None and nxt["team_id"] == cur["team_id"]:
                to = place(nxt, "start")
                moves.append((*end, *to))
            else:
                moves.append((*end, math.nan, math.nan))
        elif cur["end_type"] in ("possession_loss", "clearance"):
            moves.append((*end, math.nan, math.nan))
    return Actions(np.array(moves, float).reshape(-1, 4), np.array(shots, float).reshape(-1, 2), np.array(goals, bool))


def idsse_actions(match_id: str) -> Actions:
    track = td.idsse_tracking(match_id)
    clock = be.idsse_clock(match_id, track)
    signs = td.idsse_signs(track)
    info = ET.parse(td._idsse_file("02_01", match_id)).getroot()
    home = info.find(".//General").get("HomeTeamId")
    events = []
    for ev in ET.parse(td._idsse_file("03_02", match_id)).getroot().iter("Event"):
        if ev.get("X-Position") is None:
            continue
        tags = [el.tag for el in ev.iter()][1:]
        team_id = next((el.get("Team") for el in ev.iter() if el.get("Team")), None)
        if team_id is None:
            continue
        team = 0 if team_id == home else 1
        half = 2 if be._epoch(ev.get("EventTime")) >= clock.half_time[2] - 60 else 1
        sign = signs[(half, team)]
        x = (float(ev.get("X-Position")) - PITCH_X / 2) * sign + PITCH_X / 2
        y = (float(ev.get("Y-Position")) - PITCH_Y / 2) * sign + PITCH_Y / 2
        play = next((el for el in ev.iter("Play")), None)
        events.append((tags, team, half, _clip(x, y), play.get("Evaluation") if play is not None else None))
    moves, shots, goals = [], [], []
    for i, (tags, team, half, here, evaluation) in enumerate(events):
        if "ShotAtGoal" in tags:
            shots.append(here)
            goals.append("SuccessfulShot" in tags)
        elif "Play" in tags and evaluation == "successfullyCompleted":
            nxt = next((e for e in events[i + 1 : i + 4] if e[2] == half), None)
            if nxt is not None and nxt[1] == team:
                moves.append((*here, *nxt[3]))
        elif "Play" in tags and evaluation == "unsuccessful":
            moves.append((*here, math.nan, math.nan))
    return Actions(np.array(moves, float).reshape(-1, 4), np.array(shots, float).reshape(-1, 2), np.array(goals, bool))


def _blur(grid: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smoothing over the first two (cell) axes, renormalized at the pitch edge."""
    out = grid.astype(float)
    for axis, n in ((0, XT_SHAPE[0]), (1, XT_SHAPE[1])):
        k = np.arange(n)
        w = np.exp(-0.5 * ((k[:, None] - k[None]) / sigma) ** 2)
        w /= w.sum(axis=1, keepdims=True)
        out = np.moveaxis(np.tensordot(w, np.moveaxis(out, axis, 0), axes=1), 0, axis)
    return out


def shot_features(pos: np.ndarray) -> np.ndarray:
    """Distance to the goal centre and the angle the goal mouth subtends."""
    dx = PITCH_X - pos[:, 0]
    dy = np.abs(pos[:, 1] - GOAL_Y)
    dist = np.hypot(dx, dy)
    angle = np.arctan2(2 * GOAL_HALF_WIDTH * dx, dx**2 + dy**2 - GOAL_HALF_WIDTH**2)
    return np.stack([dist, np.mod(angle, np.pi)], axis=1)


def mirror_iy(iy: np.ndarray) -> np.ndarray:
    """The column of the reflected cell: ``y -> PITCH_Y - y`` maps column ``iy`` to ``XT_SHAPE[1] - 1 - iy``. Pooling
    reflected cells (not reflected coordinates) keeps a point on a cell edge from landing in a non-mirror cell."""
    return XT_SHAPE[1] - 1 - np.asarray(iy)


def mirror_actions(acts: Actions) -> Actions:
    """The exact left-right reflection of ``acts`` (``y -> PITCH_Y - y``); failed moves keep their NaN end."""
    moves = acts.moves.copy()
    moves[:, [1, 3]] = PITCH_Y - moves[:, [1, 3]]
    shots = acts.shots.copy()
    shots[:, 1] = PITCH_Y - shots[:, 1]
    return Actions(moves, shots, acts.goals.copy())


def fit_grid(acts: Actions) -> tuple[np.ndarray, dict]:
    """The xT grid ``(12, 8)`` and the fit's counts (of ``acts``, before pooling), fitted on ``acts`` pooled with its
    exact reflection, so ``grid == grid[:, ::-1]``."""
    ncell = XT_SHAPE[0] * XT_SHAPE[1]
    n_moves = len(acts.moves)
    sx, sy = xt_cell(acts.shots[:, 0], acts.shots[:, 1])
    mx, my = xt_cell(acts.moves[:, 0], acts.moves[:, 1])
    sx, sy = np.concatenate([sx, sx]), np.concatenate([sy, mirror_iy(sy)])
    mx, my = np.concatenate([mx, mx]), np.concatenate([my, mirror_iy(my)])
    pooled = merge_actions([acts, mirror_actions(acts)])
    shots = np.zeros(XT_SHAPE)
    moves = np.zeros(XT_SHAPE)
    np.add.at(shots, (sx, sy), 1)
    np.add.at(moves, (mx, my), 1)
    s_shots, s_moves = _blur(shots, SMOOTH_CELLS), _blur(moves, SMOOTH_CELLS)
    total = s_shots + s_moves
    s = s_shots / np.maximum(total, 1e-12)
    m = s_moves / np.maximum(total, 1e-12)

    g_model = fit_logistic(shot_features(pooled.shots), pooled.goals.astype(float))
    gx, gy = np.meshgrid((np.arange(XT_SHAPE[0]) + 0.5) * PITCH_X / XT_SHAPE[0],
                         (np.arange(XT_SHAPE[1]) + 0.5) * PITCH_Y / XT_SHAPE[1], indexing="ij")  # fmt: skip
    g = g_model.predict(shot_features(np.stack([gx.ravel(), gy.ravel()], axis=1))).reshape(XT_SHAPE)

    ok = np.isfinite(pooled.moves[:, 2])
    ex, ey = xt_cell(acts.moves[ok[:n_moves], 2], acts.moves[ok[:n_moves], 3])
    ex, ey = np.concatenate([ex, ex]), np.concatenate([ey, mirror_iy(ey)])
    counts = np.zeros(XT_SHAPE + XT_SHAPE)
    np.add.at(counts, (mx[ok], my[ok], ex, ey), 1)
    raw = counts / np.maximum(moves, 1e-12)[..., None, None]
    smooth = _blur(counts, SMOOTH_CELLS) / np.maximum(s_moves, 1e-12)[..., None, None]
    trans = np.where((moves >= MIN_MOVES)[..., None, None], raw, smooth).reshape(ncell, ncell)

    xt = np.zeros(ncell)
    for _ in range(1000):
        new = (s * g).ravel() + m.ravel() * (trans @ xt)
        done = np.abs(new - xt).max() < CONVERGED
        xt = new
        if done:
            break
    grid = xt.reshape(XT_SHAPE)
    # The pooled counts are exactly symmetric; this removes only the last-bit float noise of the sums.
    grid = (grid + grid[:, ::-1]) / 2
    info = {"moves": n_moves, "successful_moves": int(ok[:n_moves].sum()), "shots": int(len(acts.shots)),
            "goals": int(acts.goals.sum()), "thin_cells": int((moves < MIN_MOVES).sum()),
            "pooled_with_reflection": True}  # fmt: skip
    return grid, info


def merge_actions(parts: list[Actions]) -> Actions:
    return Actions(
        np.concatenate([p.moves for p in parts]),
        np.concatenate([p.shots for p in parts]),
        np.concatenate([p.goals for p in parts]),
    )


@cache
def match_actions() -> dict[str, Actions]:
    """The actions of each calibration match, by match id."""
    out = {m: idsse_actions(m) for m in td.IDSSE_MATCHES}
    out |= {m: skillcorner_actions(m) for m in td.SC_CALIBRATION}
    return out


def calibration_actions() -> Actions:
    return merge_actions(list(match_actions().values()))


@cache
def leave_one_out_grids() -> dict[str, np.ndarray]:
    """Per calibration match, the xT grid fitted on the other matches: a match held out of a fit never sees its own
    goals through the grid."""
    acts = match_actions()
    return {m: fit_grid(merge_actions([a for k, a in acts.items() if k != m]))[0] for m in acts}


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def input_files() -> dict[str, Path]:
    """Every file the fit reads, by name: the IDSSE event and match files with the tracking and clock caches, and the
    SkillCorner dynamic events and match files. A cache missing before the fit is written by it."""
    out = {}
    for m in td.IDSSE_MATCHES:
        for kind in ("02_01", "03_02"):
            path = td._idsse_file(kind, m)
            out[path.name] = path
        for path in (td.CACHE / f"idsse_{m}.npz", td.CACHE / f"idsse_{m}_clock.npz"):
            out[path.name] = path
    for m in td.SC_CALIBRATION:
        for name in (f"{m}_dynamic_events.csv", f"{m}_match.json"):
            out[name] = td._sc_dir(m) / name
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT)
    path = ap.parse_args().out
    if path.resolve() == XT_GRID_FILE.resolve():
        raise SystemExit(f"{XT_GRID_FILE} is the PRD Wyscout grid: write the calibration grid elsewhere")
    path.parent.mkdir(parents=True, exist_ok=True)
    grid, info = fit_grid(calibration_actions())
    inputs = {name: file_sha256(p) for name, p in sorted(input_files().items())}
    report = {
        "shape": list(XT_SHAPE),
        "xt": np.round(grid, 6).tolist(),
        "fit": info,
        "matches": [*td.IDSSE_MATCHES, *td.SC_CALIBRATION],
        "input_sha256": inputs,
    }
    path.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
