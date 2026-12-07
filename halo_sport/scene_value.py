"""A fitted scene-value model on top of xT (in the spirit of VAEP and EPV), on the calibration matches.

    python -m halo_sport.scene_value [--workers 8] [--out DIR] [--fit-only]

``V``: ``logit P(own shot within 10 s | completed pass) = ln xT(a) + ridge logistic on scene features at the
arrival point a``. ``C``: the same from the opponent's side at the interception point; the main target is the
opponent's xT gain within 10 s (a ridge regression with ``ln xT_opp(r)`` as one feature), and the shot outcome is
also reported. Each feature is read from the frame at the pass, constant velocity, and the true end frame. Every score is
leave-one-match-out; the gain over xT alone carries a match-cluster bootstrap CI.
"""

from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from halo_sport import oracle
from halo_sport import tracking_data as td
from halo_sport.kscev import (
    GOAL_HALF_WIDTH,
    GOAL_Y,
    PITCH_X,
    PITCH_Y,
    EngineConstants,
    Scene,
    ValueModel,
    defenders_beaten,
    goal_side_targets,
    reach_time,
    xt_at,
    xt_opp_at,
)
from halo_sport.scene_future import ConstantVelocityFuture

SCENE_FEATURES = (
    "db",
    "def_goal_side",
    "nearest_def",
    "closing_speed",
    "space_5m",
    "space_10m",
    "att_ahead",
    "def_bypassed",
    "receiver_to_goal",
    "line_height",
    "def_depth",
    "def_width",
)
POINT_FEATURES = ("goal_distance", "goal_angle")
# Feature sets fitted on top of xT: the point alone, then each scene and the frame plus an end scene.
VARIANTS = {
    "point": (),
    "frame": ("frame",),
    "constant_velocity": ("constant_velocity",),
    "true": ("true",),
    "frame+constant_velocity": ("frame", "constant_velocity"),
    "frame+true": ("frame", "true"),
}
CONE_HALF_ANGLE = math.radians(30.0)
CONE_ANGLES = np.linspace(-CONE_HALF_ANGLE, CONE_HALF_ANGLE, 5)
RIDGE = 10.0
GOAL = np.array([PITCH_X, GOAL_Y])


# --------------------------------------------------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------------------------------------------------


def cone_points(point: np.ndarray, radius: float) -> np.ndarray:
    """Points of the cone from ``point`` toward the goal centre, every 2.5 m out to ``radius``."""
    ahead = GOAL - point
    base = math.atan2(ahead[1], ahead[0])
    dists = np.arange(2.5, radius + 1e-9, 2.5)
    ang = base + CONE_ANGLES
    pts = point + dists[:, None, None] * np.stack([np.cos(ang), np.sin(ang)], axis=-1)[None]
    return np.clip(pts.reshape(-1, 2), (0.0, 0.0), (PITCH_X, PITCH_Y))


def space_ahead(scene: Scene, point: np.ndarray, radius: float, consts: EngineConstants) -> float:
    """The share of the cone toward goal that our fastest player reaches before theirs."""
    pts = cone_points(point, radius)
    t_att = reach_time(scene.attackers, pts, consts.reaction).min(axis=0)
    if len(scene.defenders) == 0:
        return 1.0
    t_def = reach_time(scene.defenders, pts, consts.reaction).min(axis=0)
    return float(np.mean(t_att < t_def))


def point_features(point: np.ndarray) -> dict[str, float]:
    dx, dy = PITCH_X - point[0], abs(point[1] - GOAL_Y)
    angle = math.atan2(2 * GOAL_HALF_WIDTH * dx, dx * dx + dy * dy - GOAL_HALF_WIDTH**2) % math.pi
    return {"goal_distance": float(math.hypot(dx, dy)), "goal_angle": float(angle)}


def scene_features(
    scene: Scene, point: np.ndarray, receiver: int, kick_x: float, budget: float, consts: EngineConstants
) -> dict[str, float]:
    """The scene features at ``point`` for the team attacking towards ``x = PITCH_X``; ``receiver`` is its player
    who gets the ball and ``kick_x`` where the ball was kicked."""
    dfn, att = scene.defenders, scene.attackers
    field = ~dfn.is_gk
    pos, vel = dfn.pos[field], dfn.vel[field]
    gap = point - pos
    dist = np.hypot(gap[:, 0], gap[:, 1])
    k = int(np.argmin(dist)) if len(dist) else -1
    inside, _ = goal_side_targets(pos, point, consts.goal_side_margin)
    to_goal = (GOAL - point) / max(float(np.hypot(*(GOAL - point))), 1e-9)
    deepest = np.sort(pos[:, 0])[-4:] if len(pos) else np.array([PITCH_X])
    return {
        "db": defenders_beaten(scene, point, budget, consts),
        "def_goal_side": int(inside.sum()),
        "nearest_def": float(dist[k]) if k >= 0 else 50.0,
        "closing_speed": float(vel[k] @ (gap[k] / max(dist[k], 1e-9))) if k >= 0 else 0.0,
        "space_5m": space_ahead(scene, point, 5.0, consts),
        "space_10m": space_ahead(scene, point, 10.0, consts),
        "att_ahead": int(np.sum(att.pos[:, 0] > point[0])),
        "def_bypassed": int(np.sum((pos[:, 0] > kick_x) & (pos[:, 0] < point[0]))),
        "receiver_to_goal": float(att.vel[receiver] @ to_goal),
        "line_height": float(PITCH_X - deepest.mean()),
        "def_depth": float(np.ptp(pos[:, 0])) if len(pos) else 0.0,
        "def_width": float(np.std(pos[:, 1])) if len(pos) else 0.0,
    }


def sample_features(s: oracle.Sample, consts: EngineConstants, kin: dict, model: ValueModel) -> dict[str, float]:
    """All features of one pass or turnover, from the side of the team that gets the ball."""
    track = oracle.load_track(s.source, s.match_id)
    point = oracle.end_point(track, s)
    t_end = (s.end_row - s.kick_row) / track.fps
    centre = np.array([PITCH_X / 2, PITCH_Y / 2])
    kick_ball = track.ball[s.kick_row, :2].astype(float)
    if not np.isfinite(kick_ball).all():
        kick_ball = track.pos[s.kick_row, s.passer].astype(float)
    kick_xy = (kick_ball - centre) * s.sign + centre
    out: dict[str, float] = {"x": float(point[0]), "y": float(point[1]), "shot": float(s.shot)}
    if s.kind == "turnover":
        # The opponent gets the ball: turn every scene so they attack towards x = PITCH_X.
        out["xt_gain"] = oracle.opponent_xt_gain(s, track, point, model)
        point, kick_xy, sign, holder = 2 * centre - point, 2 * centre - kick_xy, -s.sign, s.end_col
    else:
        sign, holder = s.sign, s.end_col
    out.update(point_features(point))
    at_kick = td.scene_at(track, s.kick_row, holder, sign, consts, kin)
    at_end = td.scene_at(track, s.end_row, holder, sign, consts, kin)
    receiver = int(np.flatnonzero(at_kick.att_cols == holder)[0])
    scenes = {
        "frame": (at_kick.scene, t_end),
        "constant_velocity": (ConstantVelocityFuture(at_kick.scene).at(t_end), consts.touch_time),
        "true": (at_end.scene, consts.touch_time),
    }
    for name, (scene, budget) in scenes.items():
        idx = receiver if name != "true" else int(np.flatnonzero(at_end.att_cols == holder)[0])
        for key, value in scene_features(scene, point, idx, float(kick_xy[0]), budget, consts).items():
            out[f"{name}:{key}"] = float(value)
    return out


def _job(args) -> dict[str, float] | None:
    s, consts, kin, model = args
    try:
        return sample_features(s, consts, kin, model)
    except (IndexError, ValueError):
        return None


# --------------------------------------------------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------------------------------------------------


def design(table: dict[str, np.ndarray], scenes: tuple[str, ...]) -> np.ndarray:
    cols = [table[f] for f in POINT_FEATURES]
    cols += [table[f"{scene}:{f}"] for scene in scenes for f in SCENE_FEATURES]
    return np.column_stack(cols)


def _standardize(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean, scale = train.mean(axis=0), train.std(axis=0) + 1e-9
    return (train - mean) / scale, (test - mean) / scale


def fit_ridge(x: np.ndarray, y: np.ndarray, l2: float) -> np.ndarray:
    """Ridge regression with an unpenalized intercept; returns ``[a, *coef]``."""
    xx = np.column_stack([np.ones(len(y)), x])
    ridge = np.full(xx.shape[1], l2)
    ridge[0] = 0.0
    return np.linalg.solve(xx.T @ xx + np.diag(ridge), xx.T @ y)


def held_out_scores(
    x: np.ndarray, offset: np.ndarray, target: np.ndarray, groups: np.ndarray, kind: str, l2: float = RIDGE
) -> np.ndarray:
    """Leave-one-match-out scores: ``offset`` plus the fit on the other matches. ``kind`` is ``"logistic"`` (a
    binary target) or ``"ridge"`` (a continuous target measured from the offset)."""
    out = np.empty(len(target))
    for g in np.unique(groups):
        test = groups == g
        tr, te = _standardize(x[~test], x[test])
        if kind == "logistic":
            w = oracle.fit_offset_logistic(tr, offset[~test], target[~test].astype(float), l2=l2)
        else:
            w = fit_ridge(tr, target[~test] - offset[~test], l2)
        out[test] = offset[test] + w[0] + te @ w[1:]
    return out


def evaluate(
    scores: dict[str, np.ndarray], baseline: np.ndarray, outcome: np.ndarray, groups: np.ndarray, draws: int
) -> dict:
    """Per variant: concordance and the gain over the baseline with its match-cluster bootstrap CI."""
    lo_q, hi_q = (1 - oracle.CONFIDENCE) / 2, 1 - (1 - oracle.CONFIDENCE) / 2
    out = {"xt_only": oracle.concordance(baseline, outcome)}
    for name, sc in scores.items():
        diff = oracle.cluster_bootstrap(sc, baseline, outcome, groups, draws, oracle.SEED)
        out[name] = {
            "concordance": oracle.concordance(sc, outcome),
            "gain_over_xt": oracle.concordance(sc, outcome) - out["xt_only"],
            "ci": [float(np.quantile(diff, lo_q)), float(np.quantile(diff, hi_q))],
        }
    return out


def scene_gain(scores: dict[str, np.ndarray], outcome: np.ndarray, groups: np.ndarray, draws: int) -> dict:
    """Does an end scene add to the frame? ``frame+X`` against ``frame`` with the same bootstrap."""
    lo_q, hi_q = (1 - oracle.CONFIDENCE) / 2, 1 - (1 - oracle.CONFIDENCE) / 2
    out = {}
    for end in ("constant_velocity", "true"):
        a, b = scores[f"frame+{end}"], scores["frame"]
        diff = oracle.cluster_bootstrap(a, b, outcome, groups, draws, oracle.SEED)
        out[f"frame+{end}_over_frame"] = {
            "gain": oracle.concordance(a, outcome) - oracle.concordance(b, outcome),
            "ci": [float(np.quantile(diff, lo_q)), float(np.quantile(diff, hi_q))],
        }
    return out


def report(tables: dict[str, dict[str, np.ndarray]], groups: dict[str, np.ndarray], draws: int) -> dict:
    model = ValueModel()
    out = {}
    v = tables["pass"]
    offset = np.log(np.maximum(xt_at(model.xt, v["x"], v["y"]), 1e-9))
    y = v["shot"].astype(bool)
    sc = {n: held_out_scores(design(v, s), offset, y, groups["pass"], "logistic") for n, s in VARIANTS.items()}
    out["V"] = {"events": int(len(y)), "shots": int(y.sum()), "own_shot": evaluate(sc, offset, y, groups["pass"], draws),
                "end_scene": scene_gain(sc, y, groups["pass"], draws)}  # fmt: skip

    c = tables["turnover"]
    offset = np.log(np.maximum(xt_opp_at(model.xt, c["x"], c["y"]), 1e-9))
    gain, g = c["xt_gain"], groups["turnover"]
    zero = np.zeros(len(gain))
    # The gain target is not on the xT scale, so ln xT_opp enters as a feature and xT alone is a fit on it alone.
    gain_base = held_out_scores(offset[:, None], zero, gain, g, "ridge")
    gain_sc = {n: held_out_scores(np.column_stack([offset, design(c, s)]), zero, gain, g, "ridge")
               for n, s in VARIANTS.items()}  # fmt: skip
    y = c["shot"].astype(bool)
    shot_sc = {n: held_out_scores(design(c, s), offset, y, g, "logistic") for n, s in VARIANTS.items()}
    out["C"] = {
        "events": int(len(y)),
        "shots": int(y.sum()),
        "opponent_xt_gain": evaluate(gain_sc, gain_base, gain, g, draws),
        "opponent_xt_gain_end_scene": scene_gain(gain_sc, gain, g, draws),
        "opponent_shot": evaluate(shot_sc, offset, y, g, draws),
    }
    return out


# --------------------------------------------------------------------------------------------------------------------
# Run
# --------------------------------------------------------------------------------------------------------------------


def build_tables(out_dir: Path, workers: int) -> None:
    """Features of every oracle sample, saved per kind as ``scene_value_<kind>.npz``."""
    samples = [oracle.Sample(**d) for d in json.loads((out_dir / "samples.json").read_text())]
    consts, kin = oracle.fitted_engine()
    model = ValueModel()
    with ProcessPoolExecutor(workers) as ex:
        feats = list(ex.map(_job, [(s, consts, kin, model) for s in samples], chunksize=64))
    for kind in ("pass", "turnover"):
        rows = [i for i, f in enumerate(feats) if f is not None and samples[i].kind == kind]
        table = {k: np.array([feats[i][k] for i in rows]) for k in feats[rows[0]]}
        np.savez_compressed(out_dir / f"scene_value_{kind}.npz", match=np.array([samples[i].match_id for i in rows]),
                            **table)  # fmt: skip


def load_tables(out_dir: Path) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, np.ndarray]]:
    tables, groups = {}, {}
    for kind in ("pass", "turnover"):
        with np.load(out_dir / f"scene_value_{kind}.npz") as z:
            tables[kind] = {k: z[k] for k in z.files if k != "match"}
            groups[kind] = z["match"]
    return tables, groups


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, default=td.CACHE / "oracle")
    ap.add_argument("--fit-only", action="store_true", help="fit on the saved feature tables")
    args = ap.parse_args()
    if not args.fit_only:
        build_tables(args.out, args.workers)
    tables, groups = load_tables(args.out)
    result = report(tables, groups, oracle.BOOTSTRAP_DRAWS)
    (args.out / "scene_value.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
