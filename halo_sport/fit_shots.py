"""The PRD shot check and the shot fit (PRD §6.1, Validation): the engine's shot ``P`` against real goals on every real
shot in the 18 calibration matches, and the fit of the shot constants and the shot calibration map.

    python -m halo_sport.fit_shots [--fit] [--workers N] [--out DIR]

Without ``--fit`` it reports the check with ``halo_sport/fitted/constants.json``. With ``--fit`` it fits the spread,
keeper and block constants by maximum likelihood, then the map on shot ``P`` (the family with the lowest log loss
over two folds by match), writes them under ``shot`` in that file, and reports the check before and after. The
reported out-of-fold score repeats the whole fit inside two folds by match (``nested_score``).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from halo_sport import tracking_data as td
from halo_sport.calibration import (
    apply_beta_map,
    brier,
    fit_beta_map,
    fit_logistic,
    log_loss,
    logistic_recalibration,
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
FIT_GRID = {
    "shot_spread_base": (0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0, 1.25, 1.6, 2.0, 2.5, 3.2),
    "shot_spread_per_metre": (0.01, 0.02, 0.035, 0.05, 0.07, 0.09, 0.12, 0.16, 0.2),
    "keeper_reaction": (0.1, 0.15, 0.2, 0.25, 0.3),
    "keeper_timing_scale": (0.08, 0.15, 0.25, 0.35, 0.5, 0.7, 0.9, 1.2, 1.6),
    "keeper_dive_reach": (1.6, 2.0, 2.4, 2.75, 3.1, 3.5, 4.0),
    "keeper_dive_time": (0.5, 0.55, 0.7, 0.85, 1.0),
    "block_reach": (0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.2),
    "block_reaction": (0.1, 0.15, 0.25, 0.35, 0.5),
    "block_timing_scale": (0.05, 0.1, 0.2, 0.3, 0.45, 0.6),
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
            if np.isnan(tr.pos[shot.frame, shot.shooter, 0]):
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


def fit_constants(
    base: EngineConstants, data: ShotSet, pool: ProcessPoolExecutor | None, sweeps: int
) -> tuple[EngineConstants, list]:
    """Coordinate search over ``FIT_GRID`` on the foot shots, ``sweeps`` sweeps, among constants that keep
    ``has_sanity_shape`` and for which some map keeps every sanity bound (``has_sanity_map``); returns the best
    constants and the trace ``(name, value, nll)`` of every point tried."""
    foot = [i for i, s in enumerate(data.shots) if not s.header]
    scenes = [data.scenes[i] for i in foot]
    shots = [data.shots[i] for i in foot]
    seen: dict[tuple, float] = {}
    trace = []

    def score(consts: EngineConstants) -> float:
        # The dive starts after the reaction and the side step; no fit may break the PRD shape of the sanity curve.
        if consts.keeper_dive_time < consts.keeper_reaction + consts.keeper_step_time:
            return math.inf
        if not has_sanity_shape(consts):
            return math.inf
        key = tuple(getattr(consts, k) for k in FIT_GRID)
        if key not in seen:
            probs = outcome_probs(consts, scenes, pool)
            ok = has_sanity_map(consts, probs[:, 0], np.array([s.goal for s in shots], float))
            seen[key] = shot_nll(probs, shots) if ok else math.inf
        return seen[key]

    best = base
    for sweep in range(sweeps):
        for name, values in FIT_GRID.items():
            scores = {v: score(replace(best, **{name: v})) for v in values}
            trace += [(sweep, name, v, s) for v, s in scores.items()]
            pick = min(scores, key=scores.get)
            best = replace(best, **{name: pick})
            _say(f"sweep {sweep} {name} = {pick} (nll {scores[pick]:.4f})")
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


def _identity_map(p: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    return 1.0, 1.0, 0.0


def _shift_map(p: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """The intercept-only map ``sigmoid(logit(p) + c)`` (Newton's method on ``c``)."""
    q = np.clip(p, 1e-6, 1 - 1e-6)
    offset = np.log(q / (1 - q))
    c = 0.0
    for _ in range(50):
        m = 1 / (1 + np.exp(-(offset + c)))
        step = float((m - y).sum() / (m * (1 - m)).sum())
        c -= step
        if abs(step) < 1e-12:
            break
    return 1.0, 1.0, c


def _logistic_map(p: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """``sigmoid(s logit(p) + c)``: the beta map with ``a = b``."""
    slope, intercept = logistic_recalibration(p, y)
    return slope, slope, intercept


MAP_FAMILIES = {"identity": _identity_map, "shift": _shift_map, "logistic": _logistic_map, "beta": fit_beta_map}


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


def has_sanity_map(consts: EngineConstants, raw: np.ndarray, y: np.ndarray) -> bool:
    """Whether a ``MAP_FAMILIES`` map fitted on ``raw`` is monotone and keeps every sanity bound with ``consts``."""
    for fit in MAP_FAMILIES.values():
        mapping = fit(raw, y)
        if mapping[0] > 0 and mapping[1] > 0 and passes_sanity(replace(consts, shot_p_map=tuple(mapping))):
            return True
    return False


def calibrate(raw: np.ndarray, y: np.ndarray, groups: np.ndarray, consts: EngineConstants) -> dict:
    """The calibration map on shot ``P``: of the ``MAP_FAMILIES`` fits that are monotone (both beta slopes positive)
    and keep the sanity bounds, the one with the lowest out-of-fold log loss over two folds by match. Raises when
    none does."""
    families = {}
    for name, fit in MAP_FAMILIES.items():
        mapping = fit(raw, y)
        oof = two_fold(fit, apply_beta_map, raw, y, groups)
        monotone = mapping[0] > 0 and mapping[1] > 0
        families[name] = {
            "map": list(mapping),
            "log_loss_two_fold": log_loss(oof, y),
            "brier_two_fold": brier(oof, y),
            "monotone": bool(monotone),
            "sanity": bool(monotone and passes_sanity(replace(consts, shot_p_map=tuple(mapping)))),
            "oof": oof,
        }
    eligible = [n for n, f in families.items() if f["sanity"]]
    if not eligible:
        raise ValueError("no calibration map is monotone and keeps the sanity bounds: refit the shot constants")
    pick = min(eligible, key=lambda n: families[n]["log_loss_two_fold"])
    return {"pick": pick, "map": families[pick]["map"], "oof": families[pick]["oof"], "families": families}


def report(label: str, consts: EngineConstants, data: ShotSet, pool) -> dict:
    probs = outcome_probs(consts, data.scenes, pool)
    y = np.array([s.goal for s in data.shots], float)
    dist = np.array([shot_distance(s) for s in data.scenes])
    groups = np.array([s.match_id for s in data.shots])
    head = np.array([s.header for s in data.shots])
    out = {
        "constants": {k: getattr(consts, k) for k in (*FIT_GRID, "shot_p_map")},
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


def fit_shot_model(start: EngineConstants, data: ShotSet, pool, sweeps: int) -> tuple[EngineConstants, dict, list]:
    """The whole shot fit on ``data``: the constants by coordinate search from ``start`` (identity map), then the
    map on its foot shots. Returns the constants with the map, the map choice and the search trace."""
    fitted, trace = fit_constants(replace(start, shot_p_map=(1.0, 1.0, 0.0)), data, pool, sweeps)
    raw = outcome_probs(fitted, data.scenes, pool)[:, 0]
    y = np.array([s.goal for s in data.shots], float)
    foot = np.array([not s.header for s in data.shots])
    groups = np.array([s.match_id for s in data.shots])
    cal = calibrate(raw[foot], y[foot], groups[foot], fitted)
    return replace(fitted, shot_p_map=tuple(cal["map"])), cal, trace


def nested_score(start: EngineConstants, data: ShotSet, pool, sweeps: int) -> dict:
    """The out-of-fold check of the whole fit: two folds by match; on each, the constants and the map family are
    chosen on the other fold's matches only, then score its foot shots."""
    groups = np.array([s.match_id for s in data.shots])
    fold = match_folds(groups)
    foot = np.array([not s.header for s in data.shots])
    oof = np.full(len(data.shots), np.nan)
    folds = []
    for k in (0, 1):
        _say(f"outer fold {k}: fitting on {len(set(groups[fold != k]))} matches")
        consts, cal, _ = fit_shot_model(start, _subset(data, np.flatnonzero(fold != k)), pool, sweeps)
        test = np.flatnonzero(fold == k)
        oof[test] = outcome_probs(consts, [data.scenes[i] for i in test], pool)[:, 0]
        folds.append({"test_matches": sorted(set(groups[test])), "map": cal["pick"],
                      "constants": {n: getattr(consts, n) for n in (*FIT_GRID, "shot_p_map")}})  # fmt: skip
    y = np.array([s.goal for s in data.shots], float)
    dist = np.array([shot_distance(s) for s in data.scenes])
    return {"folds": folds, "foot": check(oof[foot], y[foot], dist[foot], groups[foot])}


def write_fit(consts: EngineConstants) -> None:
    fitted = json.loads(FITTED.read_text())
    fitted["shot"] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(consts).items()
                      if k in (*FIT_GRID, "shot_p_map")}  # fmt: skip
    FITTED.write_text(json.dumps(fitted, indent=1) + "\n")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fit", action="store_true", help="fit the shot constants and map and write them")
    ap.add_argument("--sweeps", type=int, default=2, help="coordinate-search sweeps; 0 refits the map only")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, default=td.CACHE / "shot_check")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    data = load_shots()
    current = load_fitted_constants()
    start = replace(current, **{k: getattr(EngineConstants(), k) for k in (*FIT_GRID, "shot_p_map")})
    result = {"counts": counts(data), "references": references(data)}
    with ProcessPoolExecutor(args.workers) as pool:
        result["start_values"] = report("start values", start, data, pool)
        result["current"] = report("current", current, data, pool)
        if args.fit:
            result["match_fold"] = nested_score(start, data, pool, args.sweeps)
            f = result["match_fold"]["foot"]
            _say(f"match-fold check: foot Brier {f['brier'][0]:.4f} AUC {f['auc'][0]:.3f}")
            final, cal, trace = fit_shot_model(start, data, pool, args.sweeps)
            result["trace"] = trace
            result["map"] = {
                "pick": cal["pick"],
                "families": {n: {k: v for k, v in f.items() if k != "oof"} for n, f in cal["families"].items()},
            }
            result["fitted_no_map"] = report("fitted, no map", replace(final, shot_p_map=(1.0, 1.0, 0.0)), data, pool)
            result["fitted"] = report("fitted", final, data, pool)
            write_fit(final)
            _say(f"map: {cal['pick']}; wrote the shot fit to {FITTED}")
    (args.out / "shot_check.json").write_text(json.dumps(result, indent=1, default=float) + "\n")
    _say(f"wrote {args.out / 'shot_check.json'}")


if __name__ == "__main__":
    main()
