"""Lookahead value of a pass (PRD §6.1 "Lookahead value"): what this receiver can do next in this scene.

``V_look(a) = min(95, π_hold V(a) + Σ_j π_j P_j V_j)`` over the receiver's options ``j`` on ``Ŝ(t_arr + τ_touch)``
plus a "hold" pseudo-option worth ``V(a)``, with ``π = softmax(P V / T)`` and a hold logit, fitted so ``π`` matches
the options real receivers chose on the calibration passes.

    python -m halo_sport.lookahead [--workers 8]     # fit π, then the go/no-go check on the development passes
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from halo_sport import tracking_data as td
from halo_sport.calibration import auc
from halo_sport.fit_value_shape import (
    engine_constants,
    load_value_shape,
    pass_events,
    real_future,
    real_scene,
)
from halo_sport.kscev import (
    GOAL_Y,
    PITCH_X,
    PITCH_Y,
    Engine,
    EngineConstants,
    Option,
    OptionLabel,
    Scene,
    ValueModel,
    pass_value,
)
from halo_sport.movement import CalibratedPhysics, MovementModel, PassFutures
from halo_sport.validation_stats import auc_gain

FITTED = Path(__file__).parent / "fitted" / "lookahead.json"
SHOT_RANGE = 35.0  # m from the goal centre: SHOOT is an option (PRD §6.2)
GROUND_MAX = 25.0
DRIVEN_MAX = 40.0
LEAD_SPEED = 13.0
TEMPERATURES = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
HOLD_LOGITS = tuple(np.linspace(-4.0, 6.0, 41))


def _say(text: str) -> None:
    sys.stderr.write(f"{text}\n")
    sys.stderr.flush()


@dataclass(frozen=True)
class LookaheadPolicy:
    """``π = softmax(P V / temperature)`` over the options, with ``V(a) / temperature + hold_logit`` for hold."""

    temperature: float
    hold_logit: float

    @classmethod
    def load(cls, path: Path = FITTED) -> LookaheadPolicy:
        d = json.loads(path.read_text())
        return cls(float(d["temperature"]), float(d["hold_logit"]))

    def weights(self, pv: np.ndarray, v_hold: float) -> np.ndarray:
        """``π`` over the options and hold (last)."""
        logits = np.append(np.asarray(pv, float), v_hold) / self.temperature
        logits[-1] += self.hold_logit
        logits -= logits.max()
        e = np.exp(logits)
        return e / e.sum()


def look_value(labels: list[OptionLabel], v_hold: float, policy: LookaheadPolicy, cap: float = 95.0) -> float:
    """``V_look``: gross units, so a lost ball counts 0 and every term is at least 0."""
    pv = np.array([max(lab.p * lab.v, 0.0) for lab in labels if lab.feasible])
    pi = policy.weights(pv, v_hold)
    return float(min(cap, pi[-1] * v_hold + pi[:-1] @ pv))


def receiver_options(scene: Scene) -> tuple[list[Option], list[int]]:
    """The receiver's options (stand-in for the generator's rules of PRD §6.2 until ``generate_dataset.py`` lands):
    one pass to each teammate's lead point (ground up to 25 m, driven up to 40 m, lofted beyond), plus SHOOT within
    35 m of goal. Returns the options and, per option, the teammate index (``-2`` for the shot)."""
    att = scene.attackers
    origin = scene.ball
    options, who = [], []
    for j in range(len(att)):
        if j == scene.passer:
            continue
        dist = float(np.hypot(*(att.pos[j] - origin)))
        aim = att.pos[j] + att.vel[j] * (0.1 + dist / LEAD_SPEED)
        aim = np.clip(aim, (0.5, 0.5), (PITCH_X - 0.5, PITCH_Y - 0.5))
        kind = "ground" if dist <= GROUND_MAX else "driven" if dist <= DRIVEN_MAX else "lofted:long"
        options.append(Option(kind, (float(aim[0]), float(aim[1]))))
        who.append(j)
    if np.hypot(PITCH_X - origin[0], GOAL_Y - origin[1]) <= SHOT_RANGE:
        options.append(Option("shot:placed"))
        who.append(-2)
    return options, who


def receiver_scene(future, t_arr: float, receiver: int, consts: EngineConstants) -> Scene:
    """``Ŝ(t_arr + τ_touch)`` with the receiver on the ball."""
    s = future.at(t_arr + consts.touch_time)
    return Scene(s.attackers, s.defenders, receiver)


# --------------------------------------------------------------------------------------------------------------------
# Real receivers: fit and go/no-go
# --------------------------------------------------------------------------------------------------------------------

_ENGINES: dict = {}


def _engine(consts: EngineConstants, source: str) -> tuple[Engine, ValueModel]:
    if source not in _ENGINES:
        model, betas = load_value_shape(source)
        consts = replace(consts, **betas)
        mover = MovementModel.load(consts=consts) if source == "learned" else CalibratedPhysics.load()
        _ENGINES[source] = (Engine(consts, model, futures=PassFutures(mover, consts)), model)
    return _ENGINES[source]


def receiver_row(job) -> dict | None:
    """For one completed real pass: ``V(a)`` at ``Ŝ(t_arr)``, the receiver's labelled options at
    ``Ŝ(t_arr + τ_touch)`` (``P V`` each), and the option he really chose (``-1`` hold)."""
    ev, consts, kin, source = job
    engine, model = _engine(consts, source)
    consts = engine.consts
    rs = real_scene(ev, consts, kin)
    if rs is None or not rs.contest:
        return None
    future = real_future(source, rs, consts)
    v = pass_value(rs.scene, rs.point, rs.t_end, consts, model, future)
    receiver = rs.contest[0].index
    scene = receiver_scene(future, rs.t_end, receiver, consts)
    options, who = receiver_options(scene)
    labels = engine.label(scene, options)
    sm = td.scene_at(td.skillcorner_tracking(ev.match_id), ev.frame, ev.passer, ev.sign, consts, kin)
    feasible = [k for k, lab in enumerate(labels) if lab.feasible]
    choice = -1
    if ev.choice == -2 and -2 in who:
        choice = who.index(-2)
    elif ev.choice >= 0:
        hit = np.flatnonzero(sm.att_cols == ev.choice)
        if len(hit) and int(hit[0]) in who:
            choice = who.index(int(hit[0]))
    choice = feasible.index(choice) if choice in feasible else -1
    return {
        "v": v,
        "pv": [labels[k].p * labels[k].v for k in feasible],
        "choice": choice,
        "y_for": ev.shot_for,
        "match": ev.match_id,
    }


def fit_policy(rows: list[dict]) -> tuple[LookaheadPolicy, float]:
    """Grid search of the temperature and hold logit by the log-likelihood of the real choices."""
    best = None
    for t in TEMPERATURES:
        for h in HOLD_LOGITS:
            pol = LookaheadPolicy(t, float(h))
            ll = 0.0
            for r in rows:
                pi = pol.weights(np.array(r["pv"]), r["v"])
                ll += np.log(max(pi[r["choice"]] if r["choice"] >= 0 else pi[-1], 1e-12))
            if best is None or ll > best[1]:
                best = (pol, ll)
    return best[0], best[1] / len(rows)


def _rows(matches, consts, kin, source: str, workers: int) -> list[dict]:
    events = [e for m in matches for e in pass_events(m, td.skillcorner_tracking(m)) if e.completed]
    with ProcessPoolExecutor(workers) as ex:
        jobs = [(e, consts, kin, source) for e in events]
        return [r for r in ex.map(receiver_row, jobs, chunksize=16) if r is not None]


def _pv_labels(pv: list[float]) -> list[OptionLabel]:
    return [OptionLabel(1.0, x, 0.0, x, False) for x in pv]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--source", default="learned", choices=("learned", "physics"))
    ap.add_argument("--out", default=str(FITTED))
    args = ap.parse_args()
    consts, kin = engine_constants()
    cal = _rows(td.SC_CALIBRATION, consts, kin, args.source, args.workers)
    policy, ll = fit_policy(cal)
    chosen = np.array([r["choice"] for r in cal])
    _say(f"calibration receivers {len(cal)}, hold share {np.mean(chosen < 0):.3f}, policy {policy}, ll {ll:.4f}")
    dev = _rows(td.SC_DEVELOPMENT, consts, kin, args.source, args.workers)
    v = np.array([r["v"] for r in dev])
    v_look = np.array([look_value(_pv_labels(r["pv"]), r["v"], policy) for r in dev])
    y = np.array([r["y_for"] for r in dev], bool)
    groups = np.array([r["match"] for r in dev])
    gain = auc_gain(v_look, v, y, groups)
    by_match = {
        str(m): {
            "n": int(k.sum()),
            "own_shots_10s": int(y[k].sum()),
            "auc_gain": auc(v_look[k], y[k]) - auc(v[k], y[k]),
        }
        for m in np.unique(groups)
        for k in [groups == m]
    }
    report = {
        "source": args.source,
        "temperature": policy.temperature,
        "hold_logit": policy.hold_logit,
        "calibration_receivers": len(cal),
        "calibration_mean_log_likelihood": ll,
        "development_passes": len(dev),
        "development_own_shots_10s": int(y.sum()),
        "auc_v": auc(v, y),
        "auc_v_look": auc(v_look, y),
        "auc_gain": gain.estimate,
        "auc_gain_ci95": [gain.low, gain.high],
        "ci": "match-cluster bootstrap",
        "by_match": by_match,
        "go": gain.above_zero,
        "note": "receiver options are a stand-in for the generator's option rules (PRD §6.2)",
    }
    Path(args.out).write_text(json.dumps(report, indent=1) + "\n")
    rows = {"v": v.tolist(), "v_look": v_look.tolist(), "own_shot_10s": y.tolist(), "groups": groups.tolist()}
    Path(args.out).with_name(f"{Path(args.out).stem}_rows.json").write_text(json.dumps(rows) + "\n")
    _say(json.dumps(report))


if __name__ == "__main__":
    main()
