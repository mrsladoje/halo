"""The PRD shot check and the shot fit (PRD §6.1, Validation): the engine's shot ``P`` against real goals on every real
shot in the 18 calibration matches, and the fit of the shot constants and the shot calibration map.

    python -m halo_sport.fit_shots [--fit] [--workers N] [--out DIR]

Without ``--fit`` it reports the check with ``halo_sport/fitted/constants.json``. With ``--fit`` it fits the spread,
keeper and block constants by maximum likelihood, then a monotone beta map on shot ``P``, writes them under ``shot`` in
that file, and reports the check before and after. The map has a distance term (``shot_p_distance``: the logit moves
by that much per metre to the goal centre); ``--no-distance`` fits the beta map alone. The reported out-of-fold score
repeats the whole fit inside folds by match (``nested_score``) and sets it against the training goal rate on the same
folds.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from halo_sport import tracking_data as td
from halo_sport.calibration import (
    _beta_features,
    _offset_logistic,
    brier,
    fit_logistic,
    fit_monotone_beta_map,
    log_loss,
    match_folds,
    two_fold,
)
from halo_sport.event_shares import KICK_SEARCH_S, attack_sign
from halo_sport.fit_event_trees import idsse_shots, kick_row
from halo_sport.gate1a_movement import FITTED, fitted_kinematics, track
from halo_sport.kscev import (
    GOAL_Y,
    PITCH_X,
    Engine,
    EngineConstants,
    Option,
    OptionLabel,
    Scene,
    Team,
    load_fitted_constants,
)
from halo_sport.validation_stats import paired_bootstrap, safe_auc

SHOT_TYPES = ("shot:placed", "shot:power")
# Distance bands of the check (metres to the goal centre).
BANDS = (0.0, 8.0, 12.0, 16.0, 20.0, 25.0, math.inf)
SANITY_DISTANCES = (8.0, 12.0, 16.0, 20.0, 25.0, 30.0)
# PRD bounds on a central, unblocked shot (DEFAULT): P above this from 8 m and below this from 30 m.
SANITY_CLOSE_P = 0.30
SANITY_FAR_P = 0.10
# "Never 0": the smallest P a central shot from the farthest sanity distance may have, as the engine tests require.
SANITY_MIN_P = 0.01
MAX_DISTANCE = 40.0
# A penalty: the shooter stands on the spot and no other outfield player is this close.
PENALTY_SPOT = (PITCH_X - 11.0, GOAL_Y)
PENALTY_SPOT_M = 1.0
PENALTY_CLEAR_M = 8.0
OUTCOMES = ("goal", "saved", "blocked", "off")
IDSSE_OUTCOME = {
    "SuccessfulShot": "goal",
    "SavedShot": "saved",
    "BlockedShot": "blocked",
    "ShotWide": "off",
    "ShotWoodWork": "off",
}
# The likelihood floor of one outcome.
PROB_FLOOR = 1e-4
# Starts of the coordinate search: the default constants, then seeded random points of ``FIT_GRID``. One search from
# the defaults alone stops in a local optimum (on the goal-parallel save plane it ended at a likelihood the previous
# fit's constants beat).
SEARCH_STARTS = 8
SEARCH_SEED = 0
# The constants of the calibration map: the beta map and its distance term.
MAP_FIELDS = ("shot_p_map", "shot_p_distance")
# Real shots are shots players chose to take: the fit and the check read P without the selection correction.
TAKEN_SHOT = {"shot_select_sigma": 0.0}
IDENTITY_MAP = {"shot_p_map": (1.0, 1.0, 0.0), "shot_p_distance": 0.0, **TAKEN_SHOT}
FIT_GRID = {
    "keeper_timing_scale": (0.25, 0.35, 0.5, 0.65, 0.75),
    "keeper_beyond_speed": (2.5, 3.5, 4.5, 5.5),
    "keeper_dive_reach": (2.0, 2.4, 2.75, 3.1),
    "keeper_dive_time": (0.5, 0.55, 0.7, 0.85),
    "keeper_reaction": (0.15, 0.2, 0.25),
    "shot_spread_base": (0.1, 0.2, 0.3, 0.45, 0.6),
    "shot_spread_per_metre": (0.04, 0.07, 0.10, 0.13, 0.16, 0.20),
    "block_reach": (0.1, 0.2, 0.3, 0.5, 0.7, 0.9),
    "block_reaction": (0.1, 0.15, 0.25),
    "block_timing_scale": (0.1, 0.2, 0.3, 0.45),
}


def _say(text: str) -> None:
    sys.stderr.write(f"{text}\n")
    sys.stderr.flush()


# --------------------------------------------------------------------------------------------------------------------
# Real shots
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RealShot:
    """One real shot at its kick frame. ``outcome`` is one of ``OUTCOMES`` where the event file says it (IDSSE),
    else ``"unknown"``; ``provider_xg`` is NaN where the source has none."""

    source: str
    match_id: str
    frame: int
    shooter: int
    attack_sign: int
    goal: bool
    outcome: str
    header: bool
    provider_xg: float


def idsse_real_shots(match_id: str, tr: td.Tracking) -> list[RealShot]:
    col = {pid: i for i, pid in enumerate(tr.player_ids)}
    out = []
    for shot in idsse_shots(match_id):
        if shot.shooter not in col:
            continue
        shooter = col[shot.shooter]
        row = kick_row(tr, shot.row, KICK_SEARCH_S)
        sign = attack_sign(tr, row, shooter)
        if sign is None:
            continue
        outcome = IDSSE_OUTCOME.get(shot.result, "unknown")
        goal = shot.result == "SuccessfulShot"
        out.append(RealShot("idsse", match_id, row, shooter, sign, goal, outcome, shot.header, shot.xg))
    return out


def skillcorner_real_shots(match_id: str, tr: td.Tracking) -> list[RealShot]:
    """Every possession that ends in a shot; a goal is a ``goal_for`` interruption right after it."""
    col = {pid: i for i, pid in enumerate(tr.player_ids)}
    out = []
    with (td.SKILLCORNER / "matches" / match_id / f"{match_id}_dynamic_events.csv").open() as f:
        for r in csv.DictReader(f):
            if r["event_type"] != "player_possession" or r["end_type"] != "shot" or r["player_id"] not in col:
                continue
            shooter = col[r["player_id"]]
            row = kick_row(tr, int(r["frame_end"]), KICK_SEARCH_S)
            sign = attack_sign(tr, row, shooter)
            if sign is None:
                continue
            goal = r["game_interruption_after"] == "goal_for"
            header = r["is_header"] == "True"
            out.append(RealShot("skillcorner", match_id, row, shooter, sign, goal, "unknown", header, math.nan))
    return out


def shot_scene(shot: RealShot, consts: EngineConstants, kinematics) -> Scene:
    return td.scene_at(track(shot.match_id), shot.frame, shot.shooter, shot.attack_sign, consts, kinematics).scene


def shot_distance(scene: Scene) -> float:
    return float(np.hypot(PITCH_X - scene.ball[0], GOAL_Y - scene.ball[1]))


def is_penalty(scene: Scene) -> bool:
    if np.hypot(*(scene.ball - PENALTY_SPOT)) > PENALTY_SPOT_M:
        return False
    others = np.concatenate(
        [np.delete(scene.attackers.pos, scene.passer, 0), scene.defenders.pos[~scene.defenders.is_gk]]
    )
    return bool((np.linalg.norm(others - scene.ball, axis=1) > PENALTY_CLEAR_M).all())


@dataclass(frozen=True)
class ShotSet:
    """The usable shots, their scenes (in ``shots`` order) and what was left out, per source."""

    shots: list[RealShot]
    scenes: list[Scene]
    dropped: dict[str, dict[str, int]]


def load_shots() -> ShotSet:
    consts = load_fitted_constants()
    kin = fitted_kinematics()
    shots, scenes = [], []
    dropped: dict[str, dict[str, int]] = {}
    sources = [("idsse", m, idsse_real_shots) for m in td.IDSSE_MATCHES]
    sources += [("skillcorner", m, skillcorner_real_shots) for m in td.SC_CALIBRATION]
    for source, m, read in sources:
        tr = track(m)
        for shot in read(m, tr):
            why = None
            if not tr.present(shot.frame)[shot.shooter]:
                why = "shooter_not_tracked"
            else:
                scene = shot_scene(shot, consts, kin)
                if not scene.defenders.is_gk.any():
                    why = "no_keeper"
                elif shot_distance(scene) > MAX_DISTANCE:
                    why = "beyond_40m"
                elif is_penalty(scene):
                    why = "penalty"
            if why is None:
                shots.append(shot)
                scenes.append(scene)
            else:
                counts = dropped.setdefault(source, {})
                counts[why] = counts.get(why, 0) + 1
        _say(f"{source} {m}: {sum(s.match_id == m for s in shots)} shots")
    return ShotSet(shots, scenes, dropped)


# --------------------------------------------------------------------------------------------------------------------
# Engine on real shots
# --------------------------------------------------------------------------------------------------------------------


def best_shot(engine: Engine, scene: Scene) -> OptionLabel:
    """The engine's shot from ``scene``: the shot type with the higher ``P``."""
    labels = [engine.label_option(scene, Option(t)) for t in SHOT_TYPES]
    return max(labels, key=lambda lab: lab.p)


def _outcome_job(args) -> np.ndarray:
    consts, scenes = args
    engine = Engine(consts)
    rows = []
    for scene in scenes:
        lab = best_shot(engine, scene)
        modes = lab.fail_modes or {"off_target": 1.0 - lab.p, "blocked": 0.0, "saved": 0.0}
        rows.append((lab.p, modes["saved"], modes["blocked"], modes["off_target"]))
    return np.array(rows).reshape(-1, len(OUTCOMES))


def outcome_probs(consts: EngineConstants, scenes: list[Scene], pool: ProcessPoolExecutor | None) -> np.ndarray:
    """Per scene, the engine's chance of each of ``OUTCOMES`` for its best shot ``(n, 4)``."""
    chunks = [scenes[i::32] for i in range(32)]
    jobs = [(consts, c) for c in chunks if c]
    parts = list(pool.map(_outcome_job, jobs)) if pool is not None else [_outcome_job(j) for j in jobs]
    out = np.empty((len(scenes), len(OUTCOMES)))
    for i, part in enumerate(parts):
        out[i::32] = part
    return out


def shot_nll(probs: np.ndarray, shots: list[RealShot]) -> float:
    """Mean negative log likelihood: the outcome where the event file gives it, else goal or not."""
    total = 0.0
    for prob, shot in zip(probs, shots, strict=True):
        if shot.outcome in OUTCOMES:
            total -= math.log(max(PROB_FLOOR, float(prob[OUTCOMES.index(shot.outcome)])))
        else:
            p = min(1.0 - PROB_FLOOR, max(PROB_FLOOR, float(prob[0])))
            total -= math.log(p if shot.goal else 1.0 - p)
    return total / len(shots)


def _foot(data: ShotSet) -> tuple[list[Scene], list[RealShot]]:
    foot = [i for i, s in enumerate(data.shots) if not s.header]
    return [data.scenes[i] for i in foot], [data.shots[i] for i in foot]


def fit_objective(consts: EngineConstants, data: ShotSet, pool: ProcessPoolExecutor | None) -> float:
    """What the constant search minimizes: the foot shots' ``shot_nll``; infinite where the dive starts before the
    reaction and side step end, or ``has_sanity_shape`` or ``has_sanity_map`` fails."""
    if consts.keeper_dive_time < consts.keeper_reaction + consts.keeper_step_time:
        return math.inf
    if not has_sanity_shape(consts):
        return math.inf
    scenes, shots = _foot(data)
    probs = outcome_probs(consts, scenes, pool)
    dist = np.array([shot_distance(s) for s in scenes])
    ok = has_sanity_map(consts, probs[:, 0], np.array([s.goal for s in shots], float), dist)
    return shot_nll(probs, shots) if ok else math.inf


def search_starts(base: EngineConstants, n: int, seed: int = SEARCH_SEED) -> list[EngineConstants]:
    """``base``, then ``n - 1`` seeded random points of ``FIT_GRID`` (the other constants from ``base``)."""
    rng = np.random.default_rng(seed)
    out = [base]
    for _ in range(n - 1):
        out.append(replace(base, **{k: v[int(rng.integers(len(v)))] for k, v in FIT_GRID.items()}))
    return out


def fit_constants(
    base: EngineConstants, data: ShotSet, pool: ProcessPoolExecutor | None, sweeps: int
) -> tuple[EngineConstants, list]:
    """Coordinate search over ``FIT_GRID`` on the foot shots, ``sweeps`` sweeps, among constants that keep
    ``has_sanity_shape`` and whose calibration map keeps every sanity bound (``has_sanity_map``); a coordinate with no
    such value keeps its value. Returns the best
    constants and the trace ``(name, value, nll)`` of every point tried."""
    seen: dict[tuple, float] = {}
    trace = []

    def score(consts: EngineConstants) -> float:
        # The dive starts after the reaction and the side step; no fit may break the PRD shape of the sanity curve.
        key = tuple(getattr(consts, k) for k in FIT_GRID)
        if key not in seen:
            seen[key] = fit_objective(consts, data, pool)
        return seen[key]

    best = base
    for sweep in range(sweeps):
        for name, values in FIT_GRID.items():
            scores = {v: score(replace(best, **{name: v})) for v in values}
            trace += [(sweep, name, v, s) for v, s in scores.items()]
            pick = min(scores, key=scores.get)
            if math.isinf(scores[pick]):
                pick = getattr(
                    best, name
                )  # no value is feasible here: stay rather than jump to the grid's first value
            best = replace(best, **{name: pick})
            _say(f"sweep {sweep} {name} = {pick} (nll {score(best):.4f})")
    return best, trace


# --------------------------------------------------------------------------------------------------------------------
# The check
# --------------------------------------------------------------------------------------------------------------------


def band_table(p: np.ndarray, y: np.ndarray, dist: np.ndarray) -> list[dict]:
    rows = []
    for lo, hi in zip(BANDS[:-1], BANDS[1:], strict=True):
        m = (dist >= lo) & (dist < hi)
        rows.append(
            {
                "band": f"{lo:g}-{hi:g}" if math.isfinite(hi) else f"{lo:g}+",
                "n": int(m.sum()),
                "goals": int(y[m].sum()),
                "goal_rate": float(y[m].mean()) if m.any() else None,
                "mean_p": float(p[m].mean()) if m.any() else None,
            }
        )
    return rows


def check(p: np.ndarray, y: np.ndarray, dist: np.ndarray, groups: np.ndarray) -> dict:
    """Brier, AUC and log loss with match-cluster bootstrap intervals, and goal rate by distance band."""
    b = paired_bootstrap(lambda i: brier(p[i], y[i]), len(y), groups)
    a = paired_bootstrap(lambda i: safe_auc(p[i], y[i]), len(y), groups)
    return {
        "n": len(y),
        "goals": int(y.sum()),
        "brier": b.as_list(),
        "auc": a.as_list(),
        "log_loss": log_loss(p, y),
        "mean_p": float(p.mean()),
        "bands": band_table(p, y, dist),
    }


def outcome_shares(probs: np.ndarray, shots: list[RealShot]) -> dict:
    """On the IDSSE shots with a known outcome: the real share of each outcome and the engine's mean chance."""
    known = [i for i, s in enumerate(shots) if s.outcome in OUTCOMES]
    real = {o: float(np.mean([shots[i].outcome == o for i in known])) for o in OUTCOMES}
    sim = {o: float(probs[known, k].mean()) for k, o in enumerate(OUTCOMES)}
    return {"n": len(known), "real": real, "engine": sim}


def _angle(scene: Scene) -> float:
    """The angle the goal mouth subtends from the ball (radians)."""
    dx = PITCH_X - scene.ball[0]
    dy = np.array([GOAL_Y - 3.66, GOAL_Y + 3.66]) - scene.ball[1]
    return float(abs(math.atan2(dy[1], dx) - math.atan2(dy[0], dx)))


def logistic_xg(scenes: list[Scene], y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Out-of-fold ``P`` of a logistic on distance and goal-mouth angle, two folds by match: a reference for the
    engine."""
    x = np.array([[shot_distance(s), _angle(s)] for s in scenes])
    return two_fold(fit_logistic, lambda xt, fit: fit.predict(xt), x, y, groups)


def sanity_curve(consts: EngineConstants) -> list[dict]:
    """Central, unblocked shots against a set keeper 1 m off his line: ``P`` and the failure modes per distance."""
    engine = Engine(consts)
    rows = []
    for d in SANITY_DISTANCES:
        scene = Scene(
            Team.build([(PITCH_X - d, GOAL_Y), (20.0, 10.0)]),
            Team.build([(20.0, 60.0), (PITCH_X - 1.0, GOAL_Y)], gk=1),
            0,
        )
        row = {"distance": d}
        for t in SHOT_TYPES:
            lab = engine.label_option(scene, Option(t))
            row[t] = {"p": lab.p, "spread_off_target": lab.spread_off_target, **(lab.fail_modes or {})}
        rows.append(row)
    return rows


def has_sanity_shape(consts: EngineConstants) -> bool:
    """For every shot type, ``P`` of a central, unblocked shot falls with distance and stays above ``SANITY_MIN_P``.
    The calibration map cannot restore this shape, so the constant search keeps to it."""
    curve = sanity_curve(consts)
    for ball in SHOT_TYPES:
        p = np.array([row[ball]["p"] for row in curve])
        if not (np.all(np.diff(p) < 0) and p[-1] > SANITY_MIN_P):
            return False
    return True


def passes_sanity(consts: EngineConstants) -> bool:
    """The PRD bounds on central, unblocked shots for every shot type: ``has_sanity_shape``, ``P`` above
    ``SANITY_CLOSE_P`` from the nearest distance and below ``SANITY_FAR_P`` from the farthest."""
    if not has_sanity_shape(consts):
        return False
    for ball in SHOT_TYPES:
        p = [row[ball]["p"] for row in sanity_curve(consts)]
        if not (p[0] > SANITY_CLOSE_P and p[-1] < SANITY_FAR_P):
            return False
    return True


def sanity_bounds(consts: EngineConstants) -> list[tuple[float, float, float, float]]:
    """The sanity bounds as bounds on the calibration map ``(raw P, distance, lo, hi)``: per shot type, the raw ``P``
    from the nearest distance maps above ``SANITY_CLOSE_P`` and the raw ``P`` from the farthest maps between
    ``SANITY_MIN_P`` and ``SANITY_FAR_P``."""
    curve = sanity_curve(replace(consts, **IDENTITY_MAP))
    margin = 1e-6  # the bounds are strict
    near, far = SANITY_DISTANCES[0], SANITY_DISTANCES[-1]
    out = []
    for ball in SHOT_TYPES:
        out.append((curve[0][ball]["p"], near, SANITY_CLOSE_P + margin, 1.0))
        out.append((curve[-1][ball]["p"], far, SANITY_MIN_P + margin, SANITY_FAR_P - margin))
    return out


def fit_distance_beta_map(
    p: np.ndarray, dist: np.ndarray, y: np.ndarray, bounds=()
) -> tuple[tuple[float, float, float], float]:
    """The maximum likelihood map ``sigmoid(c + a ln p - b ln(1 - p) + d dist)`` with ``a, b >= 0`` (``P'`` never
    falls as ``p`` rises) and, for each ``(q, distance, lo, hi)`` in ``bounds``, ``lo <= P'(q, distance) <= hi``.
    Returns ``((a, b, c), d)``. Exact, as ``calibration.fit_monotone_beta_map``: the problem is convex and its
    constraints linear in ``(c, a, b, d)``, so every set of at most four active constraints is solved and the best
    feasible kept. Raises when no map meets them."""
    y = np.asarray(y, float)
    x = np.column_stack([np.ones(len(y)), _beta_features(p), np.asarray(dist, float)])
    rows, rhs = [np.array([0.0, 1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0, 0.0])], [0.0, 0.0]
    for q, d, lo, hi in bounds:
        f = np.r_[1.0, _beta_features(np.array([q]))[0], d]
        for bound, sign in ((lo, 1.0), (hi, -1.0)):
            if 0 < bound < 1:
                rows.append(sign * f)
                rhs.append(sign * math.log(bound / (1 - bound)))
    g, h = np.array(rows), np.array(rhs)
    best, best_nll = None, math.inf
    for size in range(5):
        for active in itertools.combinations(range(len(h)), size):
            a = g[list(active)]
            if size and np.linalg.matrix_rank(a) < size:
                continue
            theta0 = np.linalg.lstsq(a, h[list(active)], rcond=None)[0] if size else np.zeros(4)
            null = np.linalg.svd(a)[2][size:].T if size else np.eye(4)
            theta = theta0 + (null @ _offset_logistic(x @ null, x @ theta0, y) if null.shape[1] else 0.0)
            if np.any(g @ theta < h - 1e-9):
                continue
            q = np.clip(1 / (1 + np.exp(-np.clip(x @ theta, -30, 30))), 1e-12, 1 - 1e-12)
            nll = -float(np.sum(y * np.log(q) + (1 - y) * np.log(1 - q)))
            if nll < best_nll:
                best, best_nll = theta, nll
    if best is None:
        raise ValueError("no monotone beta map with a distance term meets the bounds")
    return (float(best[1]), float(best[2]), float(best[0])), float(best[3])


def calibrate(
    raw: np.ndarray, y: np.ndarray, consts: EngineConstants, dist: np.ndarray | None = None
) -> dict[str, object]:
    """The calibration map on shot ``P`` as ``{"shot_p_map": (a, b, c), "shot_p_distance": d}``: the maximum
    likelihood monotone beta map on ``raw`` with a distance term on ``dist`` (``fit_distance_beta_map``) that keeps
    the sanity bounds (``sanity_bounds``); without ``dist`` the beta map alone (``d = 0``). Raises when no map keeps
    them."""
    bounds = sanity_bounds(consts)
    if dist is None:
        found = {"shot_p_map": fit_monotone_beta_map(raw, y, [(q, lo, hi) for q, _, lo, hi in bounds]),
                 "shot_p_distance": 0.0}  # fmt: skip
    else:
        mapping, d = fit_distance_beta_map(raw, dist, y, bounds)
        found = {"shot_p_map": mapping, "shot_p_distance": d}
    if not passes_sanity(replace(consts, **found)):
        raise ValueError(f"the calibration map {found} breaks the sanity bounds: refit the shot constants")
    return found


def has_sanity_map(consts: EngineConstants, raw: np.ndarray, y: np.ndarray, dist: np.ndarray | None = None) -> bool:
    """Whether a calibration map (``calibrate``) keeps every sanity bound with ``consts``."""
    try:
        calibrate(raw, y, consts, dist)
    except ValueError:
        return False
    return True


def report(label: str, consts: EngineConstants, data: ShotSet, pool) -> dict:
    probs = outcome_probs(consts, data.scenes, pool)
    y = np.array([s.goal for s in data.shots], float)
    dist = np.array([shot_distance(s) for s in data.scenes])
    groups = np.array([s.match_id for s in data.shots])
    head = np.array([s.header for s in data.shots])
    out = {
        "constants": {k: getattr(consts, k) for k in (*FIT_GRID, *MAP_FIELDS)},
        "all": check(probs[:, 0], y, dist, groups),
        "foot": check(probs[~head, 0], y[~head], dist[~head], groups[~head]),
        "header": check(probs[head, 0], y[head], dist[head], groups[head]),
        "idsse_outcomes": outcome_shares(probs, data.shots),
        "sanity": sanity_curve(consts),
        "p": probs[:, 0].tolist(),
    }
    _say(
        f"{label}: foot Brier {out['foot']['brier'][0]:.4f} AUC {out['foot']['auc'][0]:.3f} "
        f"mean P {out['foot']['mean_p']:.3f} vs goal rate {y[~head].mean():.3f}"
    )
    return out


def references(data: ShotSet) -> dict:
    y = np.array([s.goal for s in data.shots], float)
    foot = np.array([not s.header for s in data.shots])
    groups = np.array([s.match_id for s in data.shots])
    dist = np.array([shot_distance(s) for s in data.scenes])
    scenes = [s for s, f in zip(data.scenes, foot, strict=True) if f]
    out = {"logistic_xg_foot": check(logistic_xg(scenes, y[foot], groups[foot]), y[foot], dist[foot], groups[foot])}
    xg = np.array([s.provider_xg for s in data.shots])
    m = foot & np.isfinite(xg)
    out["provider_xg_idsse_foot"] = check(xg[m], y[m], dist[m], groups[m])
    return out


def counts(data: ShotSet) -> dict:
    out = {}
    for source in ("idsse", "skillcorner"):
        rows = [s for s in data.shots if s.source == source]
        out[source] = {
            "shots": len(rows),
            "goals": sum(s.goal for s in rows),
            "headers": sum(s.header for s in rows),
            "matches": len({s.match_id for s in rows}),
            "dropped": data.dropped.get(source, {}),
        }
    return out


def _subset(data: ShotSet, rows: np.ndarray) -> ShotSet:
    return ShotSet([data.shots[i] for i in rows], [data.scenes[i] for i in rows], data.dropped)


def fit_shot_model(
    start: EngineConstants, data: ShotSet, pool, sweeps: int, starts: int = SEARCH_STARTS, distance: bool = True
) -> tuple[EngineConstants, list]:
    """The whole shot fit on ``data``: the constants by coordinate search from each of ``search_starts(start,
    starts)`` (identity map), the one with the lowest ``fit_objective`` kept, then the map on its foot shots (with its
    distance term unless ``distance`` is false). Returns the constants with the map and the search trace
    ``(start, sweep, name, value, nll)``."""
    best, best_nll, trace = None, math.inf, []
    for k, s in enumerate(search_starts(replace(start, **IDENTITY_MAP), starts)):
        found, t = fit_constants(s, data, pool, sweeps)
        trace += [(k, *row) for row in t]
        nll = fit_objective(found, data, pool)
        _say(f"start {k}: nll {nll:.4f}")
        if best is None or nll < best_nll:
            best, best_nll = found, nll
    fitted = best
    raw = outcome_probs(fitted, data.scenes, pool)[:, 0]
    y = np.array([s.goal for s in data.shots], float)
    foot = np.array([not s.header for s in data.shots])
    dist = np.array([shot_distance(s) for s in data.scenes])[foot] if distance else None
    return replace(fitted, **calibrate(raw[foot], y[foot], fitted, dist)), trace


def nested_score(
    start: EngineConstants,
    data: ShotSet,
    pool,
    sweeps: int,
    folds: int,
    starts: int = SEARCH_STARTS,
    distance: bool = True,
) -> dict:
    """The out-of-fold check of the whole fit: ``folds`` folds by match; on each, the constants and the map are fitted
    on the other folds' matches only, then score its foot shots. The baseline forecasts the training foot shots' goal
    rate on the same folds; ``brier_minus_baseline`` is the paired match-cluster interval of the Brier difference."""
    groups = np.array([s.match_id for s in data.shots])
    fold = match_folds(groups, folds)
    foot = np.array([not s.header for s in data.shots])
    y = np.array([s.goal for s in data.shots], float)
    oof = np.full(len(data.shots), np.nan)
    base = np.full(len(data.shots), np.nan)
    out = []
    for k in range(folds):
        _say(f"outer fold {k}: fitting on {len(set(groups[fold != k]))} matches")
        consts, _ = fit_shot_model(
            start, _subset(data, np.flatnonzero(fold != k)), pool, sweeps, starts=starts, distance=distance
        )
        test = np.flatnonzero(fold == k)
        oof[test] = outcome_probs(consts, [data.scenes[i] for i in test], pool)[:, 0]
        base[test] = y[(fold != k) & foot].mean()
        out.append({"test_matches": sorted(set(groups[test])),
                    "constants": {n: getattr(consts, n) for n in (*FIT_GRID, *MAP_FIELDS)}})  # fmt: skip
    dist = np.array([shot_distance(s) for s in data.scenes])
    p, b, t, g = oof[foot], base[foot], y[foot], groups[foot]
    diff = paired_bootstrap(lambda i: brier(p[i], t[i]) - brier(b[i], t[i]), len(t), g)
    return {"folds": out, "foot": check(p, t, dist[foot], g), "baseline": check(b, t, dist[foot], g),
            "brier_minus_baseline": diff.as_list()}  # fmt: skip


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _revision() -> str:
    """The checkout's commit, with ``-dirty`` when a file of ``SHOT_CODE`` differs from it."""
    root = Path(__file__).resolve().parent.parent
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True)
        names = [f"halo_sport/{n}" for n in SHOT_CODE]
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", *names], cwd=root,
                               capture_output=True, text=True, check=True)  # fmt: skip
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return head.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")


# The code the shot fit runs: the engine, the shot reader and the scenes.
SHOT_CODE = ("kscev.py", "event_trees.py", "fit_shots.py", "fit_event_trees.py", "event_shares.py",
             "tracking_data.py", "calibration.py")  # fmt: skip


def shot_provenance(data: ShotSet, args: dict) -> dict:
    """What the shot fit read and ran: the matches, the shot counts, the run's arguments, the code revision and the
    SHA-256 of each match's tracking cache, of the rest of ``constants.json`` (pass fit and group kinematics) and of
    the code (``SHOT_CODE``)."""
    here = Path(__file__).parent
    matches = sorted({s.match_id for s in data.shots})
    inputs = {}
    for m in matches:
        name = f"idsse_{m}.npz" if m in td.IDSSE_MATCHES else f"skillcorner_{m}_{PITCH_X:g}x{td.PITCH_Y:g}.npz"
        if (td.CACHE / name).exists():
            inputs[name] = _sha256(td.CACHE / name)
    # The pass fit and group kinematics the scenes use: constants.json without the shot fit this run writes.
    rest = {k: v for k, v in json.loads(FITTED.read_text()).items() if k not in ("shot", "shot_provenance")}
    inputs["constants.json without shot"] = hashlib.sha256(json.dumps(rest, sort_keys=True).encode()).hexdigest()
    return {
        "matches": matches,
        "shots": len(data.shots),
        "foot_shots": sum(not s.header for s in data.shots),
        "args": args,
        "revision": _revision(),
        "sha256": {"inputs": inputs, "code": {n: _sha256(here / n) for n in SHOT_CODE}},
    }


def write_fit(consts: EngineConstants, provenance: dict | None = None) -> None:
    """Write the shot constants under ``shot`` and, given, their ``provenance`` under ``shot_provenance``."""
    fitted = json.loads(FITTED.read_text())
    fitted["shot"] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(consts).items()
                      if k in (*FIT_GRID, *MAP_FIELDS)}  # fmt: skip
    if provenance is not None:
        fitted["shot_provenance"] = provenance
    FITTED.write_text(json.dumps(fitted, indent=1) + "\n")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fit", action="store_true", help="fit the shot constants and map and write them")
    ap.add_argument("--sweeps", type=int, default=2, help="coordinate-search sweeps; 0 refits the map only")
    ap.add_argument("--outer-folds", type=int, default=6, help="match folds of the nested out-of-fold score")
    ap.add_argument("--starts", type=int, default=SEARCH_STARTS, help="starts of the coordinate search")
    ap.add_argument("--no-distance", action="store_true", help="fit the beta map without its distance term")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, default=td.CACHE / "shot_check")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    data = load_shots()
    current = replace(load_fitted_constants(), **TAKEN_SHOT)
    start = replace(current, **{k: getattr(EngineConstants(), k) for k in (*FIT_GRID, *MAP_FIELDS)})
    distance = not args.no_distance
    result = {"counts": counts(data), "references": references(data)}
    with ProcessPoolExecutor(args.workers) as pool:
        result["start_values"] = report("start values", start, data, pool)
        result["current"] = report("current", current, data, pool)
        if args.fit:
            result["match_fold"] = nested_score(
                start, data, pool, args.sweeps, args.outer_folds, starts=args.starts, distance=distance
            )
            f, base = result["match_fold"]["foot"], result["match_fold"]["baseline"]
            _say(f"match-fold check: foot Brier {f['brier'][0]:.4f} AUC {f['auc'][0]:.3f}; "
                 f"base rate Brier {base['brier'][0]:.4f}; difference {result['match_fold']['brier_minus_baseline']}")  # fmt: skip
            final, trace = fit_shot_model(start, data, pool, args.sweeps, starts=args.starts, distance=distance)
            result["trace"] = trace
            result["fitted_no_map"] = report("fitted, no map", replace(final, **IDENTITY_MAP), data, pool)
            result["fitted"] = report("fitted", final, data, pool)
            write_fit(final, shot_provenance(data, {k: str(v) for k, v in vars(args).items()}))
            _say(f"map {final.shot_p_map}, distance term {final.shot_p_distance}; wrote the shot fit to {FITTED}")
    (args.out / "shot_check.json").write_text(json.dumps(result, indent=1, default=float) + "\n")
    _say(f"wrote {args.out / 'shot_check.json'}")


if __name__ == "__main__":
    main()
