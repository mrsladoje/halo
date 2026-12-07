"""Movement-based pass ``P`` (PRD §6.1 check 3): the engine's ``P`` with every defender chasing from his predicted
state at the delay ``tau``, the engine's reaction set to ``tau`` for every player.

At the fitted reaction of 0 s a predicted state is the frame state, so ``P`` would not change. ``tau`` is fitted on a
grid by two-fold log loss (folds by match) on the calibration passes, after the fitted pass ``P`` map. The fit scores
each pass exactly as Check 3 does (``gate1a_movement.movement_pass_ps``): at the aim known at the release
(``RealPass.aim``), never the direction the ball took after it (``played_aim``).

    python -m halo_sport.movement_p [--workers 6] [--step 2]    # fit tau, write fitted/movement_p.json
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from halo_sport import gate1a_movement as gm
from halo_sport import tracking_data as td
from halo_sport.calibration import log_loss, scene_pass_p
from halo_sport.fit_value_shape import QueryFuture
from halo_sport.kscev import Engine, with_constants
from halo_sport.scene_future import SceneFuture

FITTED = Path(__file__).parent / "fitted" / "movement_p.json"
DELAYS = (0.10, 0.15, 0.20, 0.25, 0.30)


def movement_pass_p(engine: Engine, query: gm.MovementQuery, future: SceneFuture, rp, delay: float | None = None):
    """The ``P`` of ``rp.played_aim`` with each defender chasing from his predicted state at ``delay`` (the fitted
    delay when ``None``) and the engine's reaction set to it; as in the gate, the passer's pressure and the offside
    line stay at their release values. The fit and Check 3 score the release aim through
    ``gate1a_movement.movement_pass_ps``."""
    if delay is None:
        delay = float(json.loads(FITTED.read_text())["delay"])
    delayed = with_constants(engine, reaction=delay)
    scene = gm.chase_scene(query.scene, future.at(delay), delay, delayed.consts.speed_clamp)
    return scene_pass_p(gm.pressure_held(delayed, query.scene), scene, rp)


_FACTORY: dict[str, QueryFuture] = {}


def _pass_row(event) -> tuple[str, bool, float, list[float]]:
    """Match, outcome, the pass ``P`` and the movement ``P`` at every delay of ``DELAYS``, all of the release-time
    aim through Check 3's scoring (``gate1a_movement.movement_pass_ps``)."""
    engine = gm.fitted_engine()
    if "learned" not in _FACTORY:
        _FACTORY["learned"] = QueryFuture("learned", engine.consts)
    query = gm.build_query(event)
    future = _FACTORY["learned"](query)
    rows = [gm.movement_pass_ps(engine, query, future, event.rp, d) for d in DELAYS]
    return event.rp.match_id, bool(event.rp.completed), rows[0][0], [r[1] for r in rows]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--step", type=int, default=1, help="use every step-th calibration pass")
    ap.add_argument("--out", default=str(FITTED))
    args = ap.parse_args()
    events = gm.load_passes(td.SC_CALIBRATION)[:: args.step]
    with ProcessPoolExecutor(args.workers) as ex:
        rows = list(ex.map(_pass_row, events, chunksize=16))
    fold = np.array([td.SC_CALIBRATION.index(r[0]) % 2 for r in rows])
    y = np.array([r[1] for r in rows], float)
    p_pass = np.array([r[2] for r in rows])
    p_move = np.array([r[3] for r in rows])
    per_fold = [[log_loss(p_move[fold == k, j], y[fold == k]) for k in (0, 1)] for j in range(len(DELAYS))]
    # One parameter: the delay with the lowest log loss averaged over the two match folds; each fold's own choice
    # is reported, to show whether the halves agree.
    mean = [float(np.mean(f)) for f in per_fold]
    best = DELAYS[int(np.argmin(mean))]
    report = {
        "delay": best,
        "delays": DELAYS,
        "log_loss_per_fold": per_fold,
        "log_loss_mean": mean,
        "pass_p_log_loss_per_fold": [log_loss(p_pass[fold == k], y[fold == k]) for k in (0, 1)],
        "fold_choices": [DELAYS[int(np.argmin([f[k] for f in per_fold]))] for k in (0, 1)],
        "passes": len(rows),
        "matches": list(td.SC_CALIBRATION),
        "future": "learned (fitted/movement_weights.npz, most likely mode)",
    }
    Path(args.out).write_text(json.dumps(report, indent=1) + "\n")
    sys.stderr.write(json.dumps(report) + "\n")


if __name__ == "__main__":
    main()
