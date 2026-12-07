"""Fit the movement model's ``CovarianceScale`` on the inner-validation matches: at each 0.1 s horizon step the factor
that puts the nominal share of detected players inside the 2-sigma ellipse around ``at(t)``. The mean predictions do
not change. A two-fold check fits on one match and reads the coverage on the other.

    python -m halo_sport.fit_movement_spread [--workers 6] [--step 1.0] [--out halo_sport/fitted/movement_spread.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from halo_sport.kscev import EngineConstants
from halo_sport.movement import SPREAD, WEIGHTS, MovementModel, file_sha256, prefetch
from halo_sport.movement_data import HZ, N_FUTURE, VAL_MATCHES, MatchState, anchor_window, load_match
from halo_sport.validate_movement import COVERAGE_NOMINAL, inner_anchor_chunks, mahalanobis_sq

KNOTS = tuple(k / HZ for k in range(1, N_FUTURE + 1))


def fit_scale(m2: np.ndarray, nominal: float = COVERAGE_NOMINAL) -> float:
    """The covariance factor ``c`` with ``mean(m2 / c <= 4) == nominal``."""
    return float(np.quantile(m2, nominal) / 4.0)


def _squared_distances(job) -> tuple[str, list[np.ndarray]]:
    """Mahalanobis² of every detected player at each of ``KNOTS`` under the unscaled covariance."""
    match, frames, weights = job
    model = MovementModel.load(Path(weights), consts=EngineConstants(reaction=0.0), spread=None)
    ms = MatchState.build(load_match(match))
    out = [[] for _ in KNOTS]
    for a in frames:
        w = anchor_window(ms, int(a))
        if w is None:
            continue
        pos0 = np.concatenate([w.scene.attackers.pos, w.scene.defenders.pos])
        future = model.futures(w.scene, [w.path], w.context, covariance=True)[0]
        prefetch([future], [list(KNOTS)])
        for j, t in enumerate(KNOTS):
            m = w.tmask[j]
            at = future.at(t)
            centre = np.concatenate([at.attackers.pos, at.defenders.pos])
            out[j].append(mahalanobis_sq(pos0[m] + w.target[j][m], centre[m], future.covariance(t)[m]))
    return match, [np.concatenate(x) if x else np.zeros(0) for x in out]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--step", type=float, default=1.0, help="s between regular anchors (kicks are always used)")
    ap.add_argument("--weights", default=str(WEIGHTS))
    ap.add_argument("--out", default=str(SPREAD))
    args = ap.parse_args()
    jobs = [(match, chunk, args.weights) for match, _, chunk in inner_anchor_chunks(args.step, 2 * args.workers)]
    with ProcessPoolExecutor(args.workers) as ex:
        parts = list(ex.map(_squared_distances, jobs))
    by_match = {
        mt: [np.concatenate([p[j] for m, p in parts if m == mt]) for j in range(len(KNOTS))] for mt in VAL_MATCHES
    }
    m2 = [np.concatenate([by_match[mt][j] for mt in VAL_MATCHES]) for j in range(len(KNOTS))]
    scale = [fit_scale(x) for x in m2]
    other = dict(zip(VAL_MATCHES, VAL_MATCHES[::-1], strict=True))
    report = {
        "weights_sha256": file_sha256(Path(args.weights)),
        "matches": list(VAL_MATCHES),
        "nominal": float(COVERAGE_NOMINAL),
        "times": list(KNOTS),
        "scale": [round(c, 6) for c in scale],
        "note": "inner-validation anchors (every kick, every 1 s otherwise), detected players, centred on at(t); the "
        "covariance is multiplied by the scale, linear between the 0.1 s steps; two_fold is the coverage on each "
        "match with the scale fitted on the other",
        "check": {
            f"{t:.1f}s": {
                "players": int(len(m2[j])),
                "coverage_unscaled": round(float(np.mean(m2[j] <= 4.0)), 4),
                "coverage_scaled": round(float(np.mean(m2[j] / scale[j] <= 4.0)), 4),
                "two_fold": {
                    mt: round(float(np.mean(by_match[mt][j] / fit_scale(by_match[other[mt]][j]) <= 4.0)), 4)
                    for mt in VAL_MATCHES
                },
            }
            for j, t in enumerate(KNOTS)
        },
    }
    Path(args.out).write_text(json.dumps(report, indent=1) + "\n")
    sys.stderr.write(json.dumps({k: report[k] for k in ("times", "scale", "check")}) + "\n")


if __name__ == "__main__":
    main()
