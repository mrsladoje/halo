"""Pass ``P`` stacked on a scene future (PRD §6.1 check 3): the frame engine's ``P`` logit as an offset plus a ridge
logistic on five features read from one source of ``Ŝ`` along the played pass's nominal path, on the calibration passes.

Features at the engine's arrival time ``T`` and point ``a`` (reach-time margins in seconds, positive = early): the
receiver's margin to ``a``, the best defender's margin to ``a`` and to the path before ``a``, the defenders within 5 m
of ``a``, and the pitch control at ``a``. ``frame`` reads them from the release frame (a control: features without a
future), the other sources from ``Ŝ`` (``true`` is the real tracking, an oracle). Every score is leave-one-match-out;
gains over the offset-only fit carry a match-cluster bootstrap interval.

    python -m halo_sport.pass_p_stack [--workers 6] [--fit-only]
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace

import numpy as np

from halo_sport import gate1a_movement as gm
from halo_sport import oracle
from halo_sport import tracking_data as td
from halo_sport.calibration import GROUND_TYPES, HIGH_TYPES, auc, brier, log_loss
from halo_sport.fit_value_shape import scene_context
from halo_sport.kscev import (
    PITCH_X,
    PITCH_Y,
    SAMPLE_TIMES,
    Engine,
    EngineConstants,
    Option,
    PassPlan,
    Scene,
    pitch_control_disc,
    reach_time,
)
from halo_sport.movement import CalibratedPhysics, MovementModel, PassFutures
from halo_sport.scene_future import ConstantVelocityFuture, FrameFuture, SceneFuture

OUT = td.CACHE / "pass_p_stack"
SOURCES = ("frame", "constant_velocity", "physics", "learned", "true")
FEATURES = ("recv_margin", "def_margin_point", "def_margin_path", "def_5m", "pc")
# A future's margin at time t reads its state this long before t, so a margin can be early as well as late.
LOOK_S = 0.5
PATH_POINTS = 10
NEAR_M = 5.0
RIDGE = 10.0
P_CLIP = 1e-4
VEL_HALF_S = 0.2
_CENTRE = np.array([PITCH_X / 2, PITCH_Y / 2])


# --------------------------------------------------------------------------------------------------------------------
# The played pass's plan and the true future
# --------------------------------------------------------------------------------------------------------------------


class _PlanRecorder:
    """An engine ``futures`` callable that keeps the plans it is given and answers with the frame."""

    def __init__(self):
        self.plans: list[PassPlan] = []

    def __call__(self, scene: Scene, plans: list[PassPlan]) -> list[SceneFuture]:
        self.plans.extend(plans)
        return [FrameFuture(scene)] * len(plans)


def played_plan(consts: EngineConstants, scene: Scene, rp: td.RealPass) -> tuple[float, PassPlan] | None:
    """The engine's ``P`` of the played pass (as ``calibration.scene_pass_p``) and the nominal plan of the label that
    gives it; ``None`` when no ball type reaches the aim."""
    for types in (HIGH_TYPES, GROUND_TYPES) if rp.high else (GROUND_TYPES, HIGH_TYPES):
        rec = _PlanRecorder()
        labels = Engine(consts, futures=rec).label(scene, [Option(t, rp.played_aim) for t in types])
        best = max((lab for lab in labels if lab.feasible), key=lambda lab: lab.p, default=None)
        if best is None:
            continue
        for plan in rec.plans:
            point = plan.path[plan.arrival, :2]
            if plan.receiver == best.receiver and np.allclose(point, best.arrival):
                return best.p, plan
        raise RuntimeError("no recorded plan matches the chosen pass label")
    return None


@dataclass(frozen=True)
class TrueFuture:
    """The real tracking after the release, with the release scene's players and attributes; velocities are
    central differences over ``VEL_HALF_S``. A player with no position keeps his release state."""

    query: gm.MovementQuery

    def at(self, t: float) -> Scene:
        q = self.query
        tr = q.track
        last = int(np.flatnonzero(tr.period == tr.period[q.frame])[-1])
        frame = min(q.frame + int(round(t * tr.fps)), last)
        k = max(1, int(round(VEL_HALF_S * tr.fps)))
        lo, hi = max(frame - k, 0), min(frame + k, last)
        pos = (tr.pos[frame] - _CENTRE) * q.attack_sign + _CENTRE
        vel = (tr.pos[hi] - tr.pos[lo]) * q.attack_sign * tr.fps / max(hi - lo, 1)
        s = q.scene

        def team(t_, cols):
            p, v = pos[cols], vel[cols]
            return replace(
                t_,
                pos=np.where(np.isnan(p), t_.pos, p),
                vel=np.where(np.isnan(v), t_.vel, v),
            )

        return Scene(team(s.attackers, q.att_cols), team(s.defenders, q.def_cols), s.passer)


# --------------------------------------------------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------------------------------------------------


def margins(
    future: SceneFuture | None, frame: Scene, team: str, points: np.ndarray, times: np.ndarray, reaction: float
):
    """``(players, points)`` reach-time margins: ``t - reach``. With no future, reach counts from the frame with the
    engine's reaction; with one, from ``Ŝ(t - LOOK_S)`` (the frame and the reaction below ``LOOK_S``)."""
    out = []
    for p, t in zip(points, times, strict=True):
        start = max(float(t) - LOOK_S, 0.0) if future is not None else 0.0
        scene = frame if start == 0.0 else future.at(start)
        react = reaction if start == 0.0 else 0.0
        out.append(float(t) - start - reach_time(getattr(scene, team), p[None], react)[:, 0])
    return np.stack(out, axis=1)


def stack_features(
    future: SceneFuture | None, frame: Scene, plan: PassPlan, consts: EngineConstants
) -> dict[str, float]:
    """The five features of one source (``future=None`` is the frame)."""
    t_arr = float(SAMPLE_TIMES[plan.arrival])
    point = plan.path[plan.arrival, :2]
    ks = np.unique(np.linspace(1, plan.arrival - 1, PATH_POINTS).astype(int)) if plan.arrival > 1 else np.zeros(0, int)
    at_arrival = frame if future is None else future.at(t_arr)
    recv = margins(future, frame, "attackers", point[None], np.array([t_arr]), consts.reaction)[plan.receiver, 0]
    d_point = margins(future, frame, "defenders", point[None], np.array([t_arr]), consts.reaction)[:, 0]
    if len(ks):
        d_path = margins(future, frame, "defenders", plan.path[ks, :2], SAMPLE_TIMES[ks], consts.reaction).max()
    else:
        d_path = d_point.max()
    gap = np.hypot(*(at_arrival.defenders.pos - point).T)
    return {
        "recv_margin": float(recv),
        "def_margin_point": float(d_point.max()) if len(d_point) else -10.0,
        "def_margin_path": float(d_path) if len(d_point) else -10.0,
        "def_5m": float(np.sum(gap < NEAR_M)),
        "pc": pitch_control_disc(at_arrival, point, consts),
    }


_MODELS: dict = {}


def _source_future(source: str, query: gm.MovementQuery, plan: PassPlan, consts: EngineConstants):
    if source == "frame":
        return None
    if source == "constant_velocity":
        return ConstantVelocityFuture(query.scene)
    if source == "true":
        return TrueFuture(query)
    if source not in _MODELS:
        _MODELS[source] = MovementModel.load(consts=consts) if source == "learned" else CalibratedPhysics.load()
    context = scene_context(query.track.match_id, query.frame, query.attack_sign, query.att_cols, query.def_cols)
    return PassFutures(_MODELS[source], consts, context)(query.scene, [plan])[0]


def pass_row(event: gm.MovementEvent) -> dict | None:
    """Match, outcome, frame ``P`` and every source's features of one calibration pass."""
    consts = gm.fitted_engine().consts
    query = gm.build_query(event)
    found = played_plan(consts, query.scene, event.rp)
    if found is None:
        return None
    p, plan = found
    row = {"match": event.rp.match_id, "completed": float(event.rp.completed), "p": float(p)}
    for source in SOURCES:
        feats = stack_features(_source_future(source, query, plan, consts), query.scene, plan, consts)
        row.update({f"{source}:{k}": v for k, v in feats.items()})
    return row


def _row_job(event) -> dict | None:
    try:
        return pass_row(event)
    except ValueError as err:
        sys.stderr.write(f"skip {event.rp.match_id} {event.rp.frame}: {err}\n")
        return None


# --------------------------------------------------------------------------------------------------------------------
# Fit and scores
# --------------------------------------------------------------------------------------------------------------------


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, float), P_CLIP, 1 - P_CLIP)
    return np.log(p / (1 - p))


def held_out_p(x: np.ndarray, offset: np.ndarray, y: np.ndarray, groups: np.ndarray, l2: float = RIDGE) -> np.ndarray:
    """Leave-one-match-out ``P``: ``sigmoid(offset + a + x @ coef)`` fitted on the other matches (standardized
    columns, ridge on ``coef``)."""
    z = np.empty(len(y))
    for g in np.unique(groups):
        test = groups == g
        mean, scale = x[~test].mean(axis=0), x[~test].std(axis=0) + 1e-9
        w = oracle.fit_offset_logistic((x[~test] - mean) / scale, offset[~test], y[~test], l2=l2)
        z[test] = offset[test] + w[0] + ((x[test] - mean) / scale) @ w[1:]
    return 1.0 / (1.0 + np.exp(-z))


METRICS = {"log_loss": log_loss, "brier": brier, "auc": auc}
# Gain = baseline minus model for a loss, model minus baseline for AUC: positive is better.
SIGN = {"log_loss": 1.0, "brier": 1.0, "auc": -1.0}


def gains(p: np.ndarray, base: np.ndarray, y: np.ndarray, groups: np.ndarray, draws: int, seed: int) -> dict:
    """Each metric of ``p``, its gain over ``base`` and the gain's 95% match-cluster bootstrap interval."""
    rng = np.random.default_rng(seed)
    names = np.unique(groups)
    members = [np.flatnonzero(groups == g) for g in names]
    boot = {m: [] for m in METRICS}
    for _ in range(draws):
        idx = np.concatenate([members[k] for k in rng.integers(0, len(names), len(names))])
        if np.unique(y[idx]).size < 2:
            continue
        for m, f in METRICS.items():
            boot[m].append(SIGN[m] * (f(base[idx], y[idx]) - f(p[idx], y[idx])))
    out = {}
    for m, f in METRICS.items():
        b = np.array(boot[m])
        out[m] = {
            "value": f(p, y),
            "gain": SIGN[m] * (f(base, y) - f(p, y)),
            "ci": [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))],
        }
    return out


def report(table: dict[str, np.ndarray], draws: int = oracle.BOOTSTRAP_DRAWS) -> dict:
    y = table["completed"]
    groups = table["match"]
    offset = logit(table["p"])
    base = held_out_p(np.zeros((len(y), 0)), offset, y, groups)
    out = {
        "passes": int(len(y)),
        "matches": sorted(set(groups.tolist())),
        "frame_p": {m: f(table["p"], y) for m, f in METRICS.items()},
        "frame_p_recalibrated": {m: f(base, y) for m, f in METRICS.items()},
        "sources": {},
    }
    stacked = {}
    for source in SOURCES:
        x = np.column_stack([table[f"{source}:{f}"] for f in FEATURES])
        stacked[source] = held_out_p(x, offset, y, groups)
        out["sources"][source] = gains(stacked[source], base, y, groups, draws, oracle.SEED)
    true_gain = out["sources"]["true"]["log_loss"]["gain"]
    out["learned_share_of_true_log_loss_gain"] = (
        out["sources"]["learned"]["log_loss"]["gain"] / true_gain if true_gain > 0 else None
    )
    out["learned_over_frame_features"] = gains(stacked["learned"], stacked["frame"], y, groups, draws, oracle.SEED)
    return out


def build_table(workers: int) -> dict[str, np.ndarray]:
    events = gm.load_passes(td.SC_CALIBRATION)
    with ProcessPoolExecutor(workers) as ex:
        rows = [r for r in ex.map(_row_job, events, chunksize=16) if r is not None]
    keys = [k for k in rows[0] if k != "match"]
    table = {k: np.array([r[k] for r in rows], float) for k in keys}
    table["match"] = np.array([r["match"] for r in rows])
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "features.npz", **table)
    return table


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--fit-only", action="store_true", help="fit on the saved feature table")
    args = ap.parse_args()
    if args.fit_only:
        with np.load(OUT / "features.npz") as z:
            table = {k: z[k] for k in z.files}
    else:
        table = build_table(args.workers)
    result = report(table)
    (OUT / "report.json").write_text(json.dumps(result, indent=1) + "\n")
    sys.stderr.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
