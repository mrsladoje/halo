"""Inner validation of the movement model as the engine runs it (NumPy, mirror averaged, most likely mode, real ball
path): displacement error per horizon band against calibrated physics, constant velocity and static, on the
inner-validation matches only.

    python -m halo_sport.validate_movement [--workers 6] [--step 2.0] [--out cache/movement/inner_validation.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from halo_sport.kscev import EngineConstants
from halo_sport.movement import WEIGHTS, CalibratedPhysics, MovementModel, prefetch
from halo_sport.movement_data import HZ, N_FUTURE, OUT_DIR, VAL_MATCHES, MatchState, anchor_window, anchors, load_match

TIMES = np.arange(1, N_FUTURE + 1) / HZ
BANDS = ((0.0, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 4.0), (1.0, 3.0))
SOURCES = ("model", "physics", "constant_velocity", "static")


def _errors(job) -> dict | None:
    """Per source: summed error and count per horizon step, over the detected players of every anchor."""
    match, frames, weights, reaction = job
    consts = EngineConstants(reaction=reaction)
    model = MovementModel.load(Path(weights), consts=consts)
    physics = CalibratedPhysics.load()
    ms = MatchState.build(load_match(match))
    sums = {s: np.zeros(N_FUTURE) for s in SOURCES}
    count = np.zeros(N_FUTURE)
    used = 0
    for a in frames:
        w = anchor_window(ms, int(a))
        if w is None or not w.on_ball:
            continue
        used += 1
        pos0 = np.concatenate([w.scene.attackers.pos, w.scene.defenders.pos])
        vel0 = np.concatenate([w.scene.attackers.vel, w.scene.defenders.vel])
        real = pos0[None] + w.target  # (N_FUTURE, players, 2)
        fut_m = model.future(w.scene, w.path, context=w.context)
        fut_p = physics.futures(w.scene, [w.path], w.context, [None], consts)[0]
        prefetch([fut_m, fut_p], [list(TIMES), list(TIMES)])
        for j, t in enumerate(TIMES):
            pred = {
                "model": _stack(fut_m.at(float(t))),
                "physics": _stack(fut_p.at(float(t))),
                "constant_velocity": pos0 + vel0 * t,
                "static": pos0,
            }
            m = w.tmask[j]
            for s in SOURCES:
                sums[s][j] += float(np.linalg.norm(pred[s][m] - real[j][m], axis=1).sum())
            count[j] += float(m.sum())
    return {"match": match, "anchors": used, "sums": {s: v.tolist() for s, v in sums.items()}, "count": count.tolist()}


def _stack(scene) -> np.ndarray:
    return np.concatenate([scene.attackers.pos, scene.defenders.pos])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--step", type=float, default=2.0, help="s between regular anchors (kicks are always used)")
    ap.add_argument("--weights", default=str(WEIGHTS))
    ap.add_argument("--reaction", type=float, default=0.0)
    ap.add_argument("--out", default=str(OUT_DIR / "inner_validation.json"))
    args = ap.parse_args()
    jobs, kinds = [], []
    for match in VAL_MATCHES:
        frames, is_kick = anchors(MatchState.build(load_match(match)))
        every = frames % int(round(args.step * HZ)) == 0
        for kind, sel in (("kick", is_kick), ("regular", every & ~is_kick)):
            for chunk in np.array_split(frames[sel], max(1, args.workers)):
                jobs.append((match, chunk, args.weights, args.reaction))
                kinds.append(kind)
    with ProcessPoolExecutor(args.workers) as ex:
        parts = list(ex.map(_errors, jobs))
    report = {"matches": list(VAL_MATCHES), "weights": args.weights, "step_s": args.step}
    for kind in ("kick", "regular", "all"):
        chosen = [p for p, k in zip(parts, kinds, strict=True) if kind in ("all", k)]
        count = np.sum([p["count"] for p in chosen], axis=0)
        bands = {}
        for lo, hi in BANDS:
            steps = np.rint(TIMES * HZ)
            sel = (steps > round(lo * HZ)) & (steps <= round(hi * HZ))
            bands[f"{lo:.0f}-{hi:.0f}s"] = {
                s: float(np.sum([np.asarray(p["sums"][s])[sel] for p in chosen]) / count[sel].sum()) for s in SOURCES
            }
        report[kind] = {"anchors": int(sum(p["anchors"] for p in chosen)), "fde_m": bands}
    Path(args.out).write_text(json.dumps(report, indent=1) + "\n")
    sys.stderr.write(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
