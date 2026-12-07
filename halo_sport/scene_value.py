"""A fitted scene-value model on top of xT (in the spirit of VAEP and EPV), on the calibration matches.

    python -m halo_sport.scene_value [--workers 8] [--out DIR] [--fit-only]

``V``: ``logit P(own shot within 10 s | completed pass) = ln xT(a) + ridge logistic on scene features at a``. ``C``:
from the opponent's side at the interception point, scored on the opponent's xT gain within 10 s. Features come from
the frame, constant velocity, the learned future, the true end frame, and the engine's release estimate (point, time
and receiver); scores are leave-one-match-out (xT grid included) with a match-cluster bootstrap CI.
"""

from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from halo_sport import oracle, xt_fit
from halo_sport import tracking_data as td
from halo_sport.fit_value_shape import engine_constants, scene_context
from halo_sport.kscev import (
    BALL_TYPES,
    CHOICE_SAMPLES,
    PITCH_X,
    PITCH_Y,
    POINT_FEATURES,
    SAMPLE_TIMES,
    SCENE_FEATURES,
    EngineConstants,
    PlacedPaths,
    Scene,
    candidate_launches,
    evaluate_passes,
    handed_over,
    pick_launch,
    place_paths,
    point_features,
    reach_time,
    scene_features,
    spread_launches,
    xt_at,
    xt_opp_at,
)
from halo_sport.movement import (
    N_PATH,
    PATH_DT,
    POSSESSION_OURS,
    POSSESSION_THEIRS,
    BallPath,
    Contest,
    MovementModel,
)
from halo_sport.movement_data import TRAIN_MATCHES, VAL_MATCHES
from halo_sport.scene_future import ConstantVelocityFuture

# Feature sets fitted on top of xT: the point alone, then each scene and the frame plus an end scene. ``learned`` is
# the movement model's most likely future at the end time; ``release`` reads the frame at the point, time and receiver
# the engine predicts from the release (no observed end point, travel time or receiver).
SOURCES = ("frame", "constant_velocity", "learned", "true", "release")
VARIANTS = {
    "point": (),
    "frame": ("frame",),
    "constant_velocity": ("constant_velocity",),
    "learned": ("learned",),
    "true": ("true",),
    "frame+constant_velocity": ("frame", "constant_velocity"),
    "frame+learned": ("frame", "learned"),
    "frame+true": ("frame", "true"),
}
# Launch types a release is matched against: one per height and speed band.
RELEASE_TYPES = ("ground", "driven", "lofted:long", "lofted:chip")
# The calibration matches the movement model never saw, in training or in checkpoint selection: its future is out
# of sample only there.
MOVEMENT_UNSEEN = tuple(m for m in td.IDSSE_MATCHES + td.SC_CALIBRATION if m not in TRAIN_MATCHES + VAL_MATCHES)
RIDGE = 10.0
# The layout of the saved feature tables: raise it whenever a feature is added, removed or computed differently.
TABLE_VERSION = 3


# --------------------------------------------------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------------------------------------------------


_MOVEMENT: list[MovementModel] = []


def past_ball(track: td.Tracking, s: oracle.Sample) -> np.ndarray:
    """The tracked ball ``(x, y, z)`` on every row from the kick to ``oracle.scene_row``, each gap filled from the
    last earlier sample only; the passer's feet stand in for an untracked ball at the kick. Raises ``ValueError``
    when the passer is untracked there too."""
    seg = track.ball[s.kick_row : oracle.scene_row(s) + 1].astype(float)
    if not np.isfinite(seg[0]).all():
        seg[0] = (*track.pos[s.kick_row, s.passer], 0.0)
        if not np.isfinite(seg[0]).all():
            raise ValueError("neither the ball nor the passer is tracked at the kick")
    seen = np.isfinite(seg).all(axis=1)
    return seg[np.maximum.accumulate(np.where(seen, np.arange(len(seg)), 0))]


def learned_scene(
    s: oracle.Sample, track: td.Tracking, consts: EngineConstants, kin: dict, point: np.ndarray
) -> Scene:
    """The movement model's most likely scene at the scene row (``oracle.scene_row``), from the frame at the kick and
    the real ball path, with the player who gets the ball as the contest player, in the passing team's frame."""
    if not _MOVEMENT:
        _MOVEMENT.append(MovementModel.load(consts=engine_constants()[0]))
    sm = td.scene_at(track, s.kick_row, s.passer, s.sign, consts, kin)
    t_end = (s.end_row - s.kick_row) / track.fps
    ball = past_ball(track, s)
    times = np.arange(N_PATH) * PATH_DT
    ball = ball[np.minimum(np.floor(times * track.fps + 1e-9).astype(int), len(ball) - 1)]
    centre = np.array([PITCH_X / 2, PITCH_Y / 2])
    xyz = np.column_stack([(ball[:, :2] - centre) * s.sign + centre, ball[:, 2]])
    owner = POSSESSION_OURS if s.kind == "pass" else POSSESSION_THEIRS
    path = BallPath.from_samples(xyz, PATH_DT, t_end, owner)
    side, cols = (0, sm.att_cols) if s.kind == "pass" else (1, sm.def_cols)
    taker = np.flatnonzero(cols == s.end_col)
    contest = [Contest(side, int(taker[0]), (float(point[0]), float(point[1])))] if len(taker) else None
    context = scene_context(s.match_id, s.kick_row, s.sign, sm.att_cols, sm.def_cols)
    future = _MOVEMENT[0].future(sm.scene, path, context=context, contest=contest)
    scene = future.at((oracle.scene_row(s) - s.kick_row) / track.fps)
    if s.kind == "turnover":
        scene = handed_over(scene, int(taker[0]))
    return scene


def release_path(
    s: oracle.Sample, track: td.Tracking, scene: Scene, consts: EngineConstants
) -> tuple[PlacedPaths, float]:
    """The option the engine proposes at the release, from the frame at the kick only: the lead aim at the intended
    receiver (``td.lead_aim``), played with the ``RELEASE_TYPES`` ball whose engine launch (``pick_launch``) has the
    highest nominal ``P``. Returns the path and its control base. Raises ``ValueError`` when the event names no
    receiver or the aim is under 1 m away."""
    if s.target < 0:
        raise ValueError("the event names no intended receiver")
    origin = scene.ball.astype(float)
    aim = np.array(td.lead_aim(track, s.kick_row, s.passer, s.target, s.sign))
    dist = float(np.hypot(*(aim - origin)))
    if dist < 1.0:
        raise ValueError("the intended receiver stands on the ball")
    best: tuple[float, PlacedPaths | None, float] = (-math.inf, None, 0.0)
    for name in RELEASE_TYPES:
        idx = spread_launches(candidate_launches(name, dist, consts))
        if len(idx) == 0:
            continue
        control = BALL_TYPES[name].control
        placed = place_paths(name, idx, origin, aim, consts)
        p = evaluate_passes(scene, placed, np.full(len(idx), control), consts, CHOICE_SAMPLES).p
        k = pick_launch(placed.pos, p, origin, dist)
        if p[k] > best[0]:
            best = (float(p[k]), place_paths(name, idx[k : k + 1], origin, aim, consts), control)
    if best[1] is None:
        raise ValueError("no launch of any release type reaches the aim")
    return best[1], best[2]


def release_estimate(
    s: oracle.Sample, track: td.Tracking, scene: Scene, consts: EngineConstants
) -> tuple[np.ndarray, float, int]:
    """What the engine predicts at the release, in the passing team's frame: the arrival point, its time and the
    receiver (pass), or the most likely interception point, its time and the defender first to it (turnover)."""
    placed, control = release_path(s, track, scene, consts)
    out = evaluate_passes(scene, placed, np.array([control]), consts)
    k = int(out.arrival[0])
    if s.kind == "turnover" and out.intercept[0].sum() > 1e-9:
        k = int(np.argmax(out.intercept[0]))
    point = np.clip(placed.pos[0, k, :2], (0.0, 0.0), (PITCH_X, PITCH_Y))
    if s.kind == "pass":
        return point, float(SAMPLE_TIMES[k]), int(out.receiver[0])
    return (
        point,
        float(SAMPLE_TIMES[k]),
        int(np.argmin(reach_time(scene.defenders, point[None], consts.reaction)[:, 0])),
    )


def release_features(s: oracle.Sample, track: td.Tracking, consts: EngineConstants, kin: dict) -> dict[str, float]:
    """The ``release`` source: the frame at the kick read at the engine's predicted point, time and receiver, from the
    side of the team that gets the ball; ``x`` and ``y`` are the predicted point in the passing team's frame."""
    sm = td.scene_at(track, s.kick_row, s.passer, s.sign, consts, kin)
    point, time, who = release_estimate(s, track, sm.scene, consts)
    out = {"x": float(point[0]), "y": float(point[1])}
    scene, kick_x = sm.scene, float(sm.scene.ball[0])
    if s.kind == "turnover":
        scene, point, kick_x = handed_over(scene, who), np.array([PITCH_X, PITCH_Y]) - point, PITCH_X - kick_x
    out.update(point_features(point))
    out.update(scene_features(scene, point, who, kick_x, time, consts))
    return out


def sample_features(s: oracle.Sample, consts: EngineConstants, kin: dict) -> dict:
    """All features of one pass or turnover, from the side of the team that gets the ball. The end scenes are read at
    ``oracle.scene_row``; a source the data cannot give is NaN."""
    track = oracle.load_track(s.source, s.match_id)
    point = oracle.end_point(track, s)
    t_end = (s.end_row - s.kick_row) / track.fps
    t_scene = (oracle.scene_row(s) - s.kick_row) / track.fps
    centre = np.array([PITCH_X / 2, PITCH_Y / 2])
    kick_ball = track.ball[s.kick_row, :2].astype(float)
    if not np.isfinite(kick_ball).all():
        kick_ball = track.pos[s.kick_row, s.passer].astype(float)
    kick_xy = (kick_ball - centre) * s.sign + centre
    out: dict = {"x": float(point[0]), "y": float(point[1]), "shot": float(s.shot)}
    if s.kind == "turnover":
        # The opponent gets the ball: turn every scene so they attack towards x = PITCH_X.
        out["cells"] = oracle.opponent_cells(s, track)
        point, kick_xy, sign, holder = 2 * centre - point, 2 * centre - kick_xy, -s.sign, s.end_col
    else:
        sign, holder = s.sign, s.end_col
    out.update(point_features(point))
    at_kick = td.scene_at(track, s.kick_row, holder, sign, consts, kin)
    at_end = td.scene_at(track, oracle.scene_row(s), holder, sign, consts, kin)
    receiver = int(np.flatnonzero(at_kick.att_cols == holder)[0])
    scenes = {
        "frame": (at_kick.scene, t_end),
        "constant_velocity": (ConstantVelocityFuture(at_kick.scene).at(t_scene), consts.touch_time),
        "true": (at_end.scene, consts.touch_time),
    }
    for name, (scene, budget) in scenes.items():
        idx = receiver if name != "true" else int(np.flatnonzero(at_end.att_cols == holder)[0])
        for key, value in scene_features(scene, point, idx, float(kick_xy[0]), budget, consts).items():
            out[f"{name}:{key}"] = float(value)
    try:
        ours = oracle.end_point(track, s)
        learned = learned_scene(s, track, consts, kin, ours)
        idx = receiver if s.kind == "pass" else learned.passer
        got = scene_features(learned, point, idx, float(kick_xy[0]), consts.touch_time, consts)
    except (IndexError, ValueError):
        got = dict.fromkeys(SCENE_FEATURES, math.nan)
    for key, value in got.items():
        out[f"learned:{key}"] = float(value)
    try:
        release = release_features(s, track, consts, kin)
    except (IndexError, ValueError):
        release = dict.fromkeys(("x", "y", *POINT_FEATURES, *SCENE_FEATURES), math.nan)
    for key, value in release.items():
        out[f"release:{key}"] = float(value)
    return out


def _job(args) -> dict[str, float] | None:
    s, consts, kin = args
    try:
        return sample_features(s, consts, kin)
    except (IndexError, ValueError):
        return None


# --------------------------------------------------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------------------------------------------------


def design(table: dict[str, np.ndarray], scenes: tuple[str, ...], point: str = "") -> np.ndarray:
    """The feature matrix: the point features (of the ``point`` prefix: ``""`` the observed point, ``"release:"`` the
    predicted one), then the scene features of each of ``scenes``."""
    cols = [table[f"{point}{f}"] for f in POINT_FEATURES]
    cols += [table[f"{scene}:{f}"] for scene in scenes for f in SCENE_FEATURES]
    return np.column_stack(cols)


def per_fold(make, groups: np.ndarray) -> dict[str, np.ndarray]:
    """``{match: make(grid fitted without that match, match)}``: an offset or a target for every row, per fold."""
    grids = xt_fit.leave_one_out_grids()
    return {g: make(grids[g], g) for g in np.unique(groups)}


def fold_design(
    tables: dict[str, dict[str, np.ndarray]], groups: np.ndarray, scenes: tuple[str, ...], point: str = ""
) -> dict[str, np.ndarray]:
    """``{match: design of every row read with that fold's kinematic prior}`` (``oracle.fold_table``)."""
    return {g: design(oracle.fold_table(tables, g), scenes, point) for g in np.unique(groups)}


def held_out(values: dict[str, np.ndarray], groups: np.ndarray) -> np.ndarray:
    """Each row's value from its own match's fold."""
    out = np.empty(len(groups))
    for g, v in values.items():
        out[groups == g] = v[groups == g]
    return out


def _standardize(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean, scale = train.mean(axis=0), train.std(axis=0) + 1e-9
    return (train - mean) / scale, (test - mean) / scale


def fit_ridge(x: np.ndarray, y: np.ndarray, l2: float) -> np.ndarray:
    """Ridge regression with an unpenalized intercept; returns ``[a, *coef]``."""
    xx = np.column_stack([np.ones(len(y)), x])
    ridge = np.full(xx.shape[1], l2)
    ridge[0] = 0.0
    return np.linalg.solve(xx.T @ xx + np.diag(ridge), xx.T @ y)


def held_out_scores(x: np.ndarray, offset, target, groups: np.ndarray, kind: str, l2: float = RIDGE) -> np.ndarray:
    """Leave-one-match-out scores: ``offset`` plus the fit on the other matches. ``kind`` is ``"logistic"`` (a
    binary target) or ``"ridge"`` (a continuous target measured from the offset). ``x``, ``offset`` and ``target``
    are arrays, or ``{match: array}`` per fold: from an xT grid (``per_fold``) or a kinematic prior
    (``fold_design``)."""
    out = np.empty(len(groups))
    for g in np.unique(groups):
        test = groups == g
        xx = x[g] if isinstance(x, dict) else x
        off = offset[g] if isinstance(offset, dict) else offset
        tgt = target[g] if isinstance(target, dict) else target
        tr, te = _standardize(xx[~test], xx[test])
        if kind == "logistic":
            w = oracle.fit_offset_logistic(tr, off[~test], tgt[~test].astype(float), l2=l2)
        else:
            w = fit_ridge(tr, tgt[~test] - off[~test], l2)
        out[test] = off[test] + w[0] + te @ w[1:]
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
    for end in ("constant_velocity", "learned", "true"):
        a, b = scores[f"frame+{end}"], scores["frame"]
        diff = oracle.cluster_bootstrap(a, b, outcome, groups, draws, oracle.SEED)
        out[f"frame+{end}_over_frame"] = {
            "gain": oracle.concordance(a, outcome) - oracle.concordance(b, outcome),
            "ci": [float(np.quantile(diff, lo_q)), float(np.quantile(diff, hi_q))],
        }
    return out


def recovery(scores: dict[str, np.ndarray], outcome: np.ndarray, groups: np.ndarray, draws: int) -> dict:
    """The share of the oracle's gain the learned future recovers: ``(frame+learned - frame) / (frame+true - frame)``
    in concordance, with the ratio recomputed on each match-cluster resample."""
    a, b, t = scores["frame+learned"], scores["frame"], scores["frame+true"]

    def share(idx: np.ndarray) -> float:
        base = oracle.concordance(b[idx], outcome[idx])
        oracle_gain = oracle.concordance(t[idx], outcome[idx]) - base
        return (oracle.concordance(a[idx], outcome[idx]) - base) / oracle_gain if oracle_gain > 0 else math.nan

    rng = np.random.default_rng(oracle.SEED)
    names = np.unique(groups)
    members = [np.flatnonzero(groups == g) for g in names]
    got = []
    for _ in range(draws):
        idx = np.concatenate([members[k] for k in rng.integers(0, len(names), len(names))])
        if np.unique(outcome[idx]).size > 1:
            got.append(share(idx))
    got = np.array(got)
    got = got[np.isfinite(got)]
    lo_q, hi_q = (1 - oracle.CONFIDENCE) / 2, 1 - (1 - oracle.CONFIDENCE) / 2
    whole = share(np.arange(len(outcome)))
    # Without an oracle gain the share has no denominator: it is reported as undefined, not as a number.
    return {"share": whole if math.isfinite(whole) else None,
            "ci": [float(np.quantile(got, lo_q)), float(np.quantile(got, hi_q))] if len(got) else None,
            "draws_with_oracle_gain": int(len(got))}  # fmt: skip


def unseen_gain(
    scores: dict[str, np.ndarray], outcome: np.ndarray, groups: np.ndarray, draws: int, unseen=MOVEMENT_UNSEEN
) -> dict:
    """``scene_gain`` and ``recovery`` on the matches the movement model never saw (``unseen``), and per match the
    concordance of ``frame``, ``frame+learned`` and ``frame+true``. With fewer than two such matches there is no
    match-cluster interval, so each event is its own cluster; with none, nothing is scored."""
    rows = np.isin(groups, unseen)
    out: dict = {"matches": list(unseen), "events": int(rows.sum())}
    if not rows.any():
        out["undefined"] = "no calibration match is unseen by the movement model (training or checkpoint selection)"
        return out
    by_match = {}
    for m in unseen:
        r = groups == m
        if np.unique(outcome[r]).size > 1:
            by_match[m] = {"events": int(r.sum()),
                           **{n: oracle.concordance(scores[n][r], outcome[r]) for n in ("frame", "frame+learned", "frame+true")}}  # fmt: skip
    sub = {n: sc[rows] for n, sc in scores.items()}
    clusters = groups[rows] if len(unseen) > 1 else np.arange(int(rows.sum())).astype(str)
    out |= {"bootstrap": "matches" if len(unseen) > 1 else "events (one match)", "by_match": by_match,
            "end_scene": scene_gain(sub, outcome[rows], clusters, draws),
            "learned_recovery": recovery(sub, outcome[rows], clusters, draws)}  # fmt: skip
    return out


def release_report(
    v: dict[str, dict[str, np.ndarray]], g: np.ndarray, y: np.ndarray, sc: dict[str, np.ndarray], draws: int
) -> dict:
    """The decision-time ``V``: the frame read at the engine's predicted point, time and receiver, on top of xT at the
    predicted point; against xT there alone, and against the frame model at the observed point (same rows). ``v``
    holds a table per kinematic prior; the predicted point depends on it."""
    rows = np.logical_and.reduce([np.isfinite(t["release:db"]) for t in v.values()])
    t = {key: {k: col[rows] for k, col in table.items()} for key, table in v.items()}
    gr, yr = g[rows], y[rows]

    def log_xt(xt: np.ndarray, m: str) -> np.ndarray:
        fold = oracle.fold_table(t, m)
        return np.log(np.maximum(xt_at(xt, fold["release:x"], fold["release:y"]), 1e-9))

    offset = per_fold(log_xt, gr)
    base = held_out(offset, gr)
    got = {"release": held_out_scores(fold_design(t, gr, ("release",), "release:"), offset, yr, gr, "logistic"),
           "release_point_only": held_out_scores(fold_design(t, gr, (), "release:"), offset, yr, gr, "logistic")}  # fmt: skip
    out = {"events": int(rows.sum()), "over_xt_at_predicted_point": evaluate(got, base, yr, gr, draws)}
    out["release_vs_frame_at_observed_point"] = evaluate({"release": got["release"]}, sc["frame"][rows], yr, gr, draws)
    return out


def report(tables: dict[str, dict[str, dict[str, np.ndarray]]], groups: dict[str, np.ndarray], draws: int) -> dict:
    """Every score is leave-one-match-out, with the xT grid (offsets and the C target) and the kinematic prior (the
    scene features of the training and the scored rows) fitted without the scored match. ``tables`` is
    ``{kind: {prior key: table}}``."""
    out = {}
    # Every variant is scored on the events where the movement model gave a future under every prior.
    keep = {kind: np.logical_and.reduce([np.isfinite(t["learned:db"]) for t in by_prior.values()])
            for kind, by_prior in tables.items()}  # fmt: skip
    out["dropped_without_learned"] = {k: int((~m).sum()) for k, m in keep.items()}
    tables = {kind: {key: {f: col[keep[kind]] for f, col in t.items()} for key, t in by_prior.items()}
              for kind, by_prior in tables.items()}  # fmt: skip
    groups = {k: g[keep[k]] for k, g in groups.items()}

    v, g = tables["pass"], groups["pass"]
    # The outcome, the observed point and the cells the ball visits do not depend on the prior.
    common = v[oracle.ALL_PRIOR]
    y = common["shot"].astype(bool)
    offset = per_fold(lambda xt, _: np.log(np.maximum(xt_at(xt, common["x"], common["y"]), 1e-9)), g)
    base = held_out(offset, g)
    sc = {n: held_out_scores(fold_design(v, g, s), offset, y, g, "logistic") for n, s in VARIANTS.items()}
    out["V"] = {"events": int(len(y)), "shots": int(y.sum()), "own_shot": evaluate(sc, base, y, g, draws),
                "end_scene": scene_gain(sc, y, g, draws), "learned_recovery": recovery(sc, y, g, draws),
                "movement_unseen": unseen_gain(sc, y, g, draws), "release": release_report(v, g, y, sc, draws),
                "learned_scored_on_matches_the_movement_model_saw": sorted(set(g.tolist()) - set(MOVEMENT_UNSEEN))}  # fmt: skip

    c, g = tables["turnover"], groups["turnover"]
    common = c[oracle.ALL_PRIOR]
    gain = per_fold(lambda xt, _: oracle.opponent_xt_gain(xt, common["x"], common["y"], common["cells"]), g)
    log_opp = per_fold(lambda xt, _: np.log(np.maximum(xt_opp_at(xt, common["x"], common["y"]), 1e-9)), g)
    outcome = held_out(gain, g)
    zero = np.zeros(len(g))

    # The gain target is not on the xT scale, so ln xT_opp enters as a feature and xT alone is a fit on it alone. The
    # feature comes from each fold's grid: per fold, one ridge on [ln xT_opp, design].
    def gain_scores(scenes: tuple[str, ...] | None) -> np.ndarray:
        res = np.empty(len(g))
        for m in np.unique(g):
            if scenes is None:
                cols = log_opp[m][:, None]
            else:
                cols = np.column_stack([log_opp[m], design(oracle.fold_table(c, m), scenes)])
            res[g == m] = held_out_scores(cols, zero, gain[m], np.where(g == m, m, "train"), "ridge")[g == m]
        return res

    gain_base = gain_scores(None)
    gain_sc = {n: gain_scores(s) for n, s in VARIANTS.items()}
    y = common["shot"].astype(bool)
    shot_sc = {n: held_out_scores(fold_design(c, g, s), log_opp, y, g, "logistic") for n, s in VARIANTS.items()}
    out["C"] = {
        "events": int(len(y)),
        "shots": int(y.sum()),
        "opponent_xt_gain": evaluate(gain_sc, gain_base, outcome, g, draws),
        "opponent_xt_gain_end_scene": scene_gain(gain_sc, outcome, g, draws),
        "opponent_xt_gain_learned_recovery": recovery(gain_sc, outcome, g, draws),
        "opponent_xt_gain_movement_unseen": unseen_gain(gain_sc, outcome, g, draws),
        "opponent_shot": evaluate(shot_sc, held_out(log_opp, g), y, g, draws),
    }
    return out


# --------------------------------------------------------------------------------------------------------------------
# Run
# --------------------------------------------------------------------------------------------------------------------


def build_tables(out_dir: Path, workers: int) -> None:
    """Features of every oracle sample under every kinematic prior (``oracle.prior_kinematics``), saved per kind as
    ``scene_value_<kind>.npz`` with one column ``<feature>@<prior key>`` each."""
    samples = [oracle.Sample(**d) for d in json.loads((out_dir / "samples.json").read_text())]
    consts, _ = oracle.fitted_engine()
    with ProcessPoolExecutor(workers) as ex:
        feats = {key: list(ex.map(_job, [(s, consts, kin) for s in samples], chunksize=64))
                 for key, kin in oracle.prior_kinematics().items()}  # fmt: skip
    for kind in ("pass", "turnover"):
        rows = [i for i, s in enumerate(samples) if s.kind == kind and all(f[i] is not None for f in feats.values())]
        cols = {f"{k}@{key}": np.array([f[i][k] for i in rows]) for key, f in feats.items() for k in f[rows[0]]}
        np.savez_compressed(out_dir / f"scene_value_{kind}.npz", match=np.array([samples[i].match_id for i in rows]),
                            version=TABLE_VERSION, **cols)  # fmt: skip


def load_tables(out_dir: Path) -> tuple[dict[str, dict[str, dict[str, np.ndarray]]], dict[str, np.ndarray]]:
    """The saved feature tables, ``{kind: {prior key: table}}``, and the match of each row; raises when they were
    built with another ``TABLE_VERSION``."""
    tables, groups = {}, {}
    for kind in ("pass", "turnover"):
        path = out_dir / f"scene_value_{kind}.npz"
        with np.load(path) as z:
            version = int(z["version"]) if "version" in z.files else 1
            if version != TABLE_VERSION:
                raise ValueError(
                    f"{path} holds feature tables of version {version}, this code reads version {TABLE_VERSION}: "
                    "run scene_value without --fit-only to rebuild them"
                )
            by_prior: dict[str, dict[str, np.ndarray]] = {}
            for col in z.files:
                if col not in ("match", "version"):
                    k, key = col.split("@")
                    by_prior.setdefault(key, {})[k] = z[col]
            tables[kind] = by_prior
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
