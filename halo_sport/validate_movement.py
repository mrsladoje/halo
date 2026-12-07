"""Inner validation of the movement model as the engine runs it (NumPy, mirror averaged, real ball path): displacement
error per horizon band and role against calibrated physics, constant velocity and static, on the inner-validation
matches only.

``model`` is the most likely mode (what ``at(t)`` returns); ``model_mean`` the probability-weighted mean of the modes.
FDE averages the error at every 0.1 s horizon inside a band; ADE at ``H`` averages it over 0.1 s to ``H``.
Coverage at 1-4 s (after the fitted ``CovarianceScale`` unless ``--spread none``) is the share of detected players whose real position lies inside the 2-sigma ellipse (nominal
``COVERAGE_NOMINAL``), for the reported covariance and for the covariance of ``N_DRAWS`` simulated draws plus the
tracking noise.

    python -m halo_sport.validate_movement [--workers 6] [--step 1.0] [--spread none] [--out ...]
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from halo_sport.kscev import EngineConstants
from halo_sport.movement import DT, OBS_NOISE, SPREAD, WEIGHTS, CalibratedPhysics, Draw, MovementModel, prefetch
from halo_sport.movement_data import HZ, N_FUTURE, OUT_DIR, VAL_MATCHES, MatchState, anchor_window, anchors, load_match

TIMES = np.arange(1, N_FUTURE + 1) / HZ
BANDS = ((0.0, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 4.0), (1.0, 3.0))
SOURCES = ("model", "model_mean", "physics", "constant_velocity", "static")
ROLES = ("attacker", "defender", "goalkeeper")
COVERAGE_TIMES = (1.0, 2.0, 3.0, 4.0)
COVERAGES = ("reported", "simulated")
COVERAGE_NOMINAL = 1 - np.exp(-2.0)  # P(chi-square with 2 degrees of freedom <= 4)
N_DRAWS = 96


def _stack(scene) -> np.ndarray:
    return np.concatenate([scene.attackers.pos, scene.defenders.pos])


def mahalanobis_sq(real: np.ndarray, centre: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Squared Mahalanobis distance of each ``real (n, 2)`` from ``centre`` under ``cov (n, 2, 2)``."""
    r = real - centre
    return np.einsum("ni,nij,nj->n", r, np.linalg.inv(cov), r)


def inside_two_sigma(real: np.ndarray, centre: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Whether each ``real (n, 2)`` lies within Mahalanobis distance 2 of ``centre`` under ``cov (n, 2, 2)``."""
    return mahalanobis_sq(real, centre, cov) <= 4.0


def simulated_covariance(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean ``(n, 2)`` and covariance ``(n, 2, 2)`` of ``samples (draws, n, 2)``, plus ``OBS_NOISE``."""
    mean = samples.mean(axis=0)
    d = samples - mean
    return mean, np.einsum("dni,dnj->nij", d, d) / (len(samples) - 1) + OBS_NOISE**2 * np.eye(2)


def _errors(job) -> dict:
    """Summed error ``(sources, roles, steps)`` and count ``(roles, steps)`` over the detected players of the anchors."""
    match, frames, weights, reaction, spread = job
    consts = EngineConstants(reaction=reaction)
    model = MovementModel.load(Path(weights), consts=consts, spread=spread and Path(spread))
    physics = CalibratedPhysics.load()
    ms = MatchState.build(load_match(match))
    sums = np.zeros((len(SOURCES), len(ROLES), N_FUTURE))
    count = np.zeros((len(ROLES), N_FUTURE))
    covered = np.zeros((len(COVERAGES), len(COVERAGE_TIMES)))
    cov_count = np.zeros(len(COVERAGE_TIMES))
    rng = np.random.default_rng(int(frames[0]) if len(frames) else 0)
    used = 0
    for a in frames:
        w = anchor_window(ms, int(a))
        if w is None:
            continue
        used += 1
        n_att = len(w.scene.attackers)
        role = np.where(np.arange(len(w.cols)) < n_att, 0, 1)
        role[np.concatenate([w.scene.attackers.is_gk, w.scene.defenders.is_gk])] = 2
        pos0 = _stack(w.scene)
        vel0 = np.concatenate([w.scene.attackers.vel, w.scene.defenders.vel])
        real = pos0[None] + w.target
        fut_m = model.futures(w.scene, [w.path], w.context, covariance=True)[0]
        fut_p = physics.futures(w.scene, [w.path], w.context, [None], consts)[0]
        prefetch([fut_m, fut_p], [list(TIMES), list(TIMES)])
        tracks, prob = fut_m.mixture
        n = len(w.cols)
        draws = [Draw(float(rng.random()), rng.standard_normal((n, 2))) for _ in range(N_DRAWS)]
        sampled = model.sampled_futures(w.scene, w.path, draws, w.context)
        for c, t in enumerate(COVERAGE_TIMES):
            j = int(round(t * HZ)) - 1
            m = w.tmask[j]
            inside_rep = inside_two_sigma(real[j], _stack(fut_m.at(t)), fut_m.covariance(t))
            mean, cov = simulated_covariance(np.stack([f.raw(t)[0] for f in sampled]))
            inside_sim = inside_two_sigma(real[j], mean, cov)
            covered[0, c] += inside_rep[m].sum()
            covered[1, c] += inside_sim[m].sum()
            cov_count[c] += m.sum()
        for j, t in enumerate(TIMES):
            pred = (
                _stack(fut_m.at(float(t))),
                np.einsum("m,mni->ni", prob, tracks[:, 0, int(round(t / DT))]),
                _stack(fut_p.at(float(t))),
                pos0 + vel0 * t,
                pos0,
            )
            m = w.tmask[j]
            for s, p in enumerate(pred):
                err = np.linalg.norm(p - real[j], axis=1)
                np.add.at(sums[s, :, j], role[m], err[m])
            np.add.at(count[:, j], role[m], 1.0)
    return {"match": match, "anchors": used, "sums": sums, "count": count, "covered": covered, "cov_count": cov_count}


def _scores(sums: np.ndarray, count: np.ndarray) -> dict:
    """FDE per band and ADE at 1-4 s, over the role rows given."""
    s, c = sums.sum(axis=1), count.sum(axis=0)
    steps = np.rint(TIMES * HZ)
    out = {}
    for lo, hi in BANDS:
        sel = (steps > round(lo * HZ)) & (steps <= round(hi * HZ))
        out[f"fde_{lo:.0f}-{hi:.0f}s"] = {src: float(s[k, sel].sum() / c[sel].sum()) for k, src in enumerate(SOURCES)}
    per_step = s / np.maximum(c, 1)
    for h in (1.0, 2.0, 3.0, 4.0):
        sel = steps <= round(h * HZ)
        out[f"ade_{h:.0f}s"] = {src: float(per_step[k, sel].mean()) for k, src in enumerate(SOURCES)}
    return out


def inner_anchor_chunks(step: float, n_chunks: int) -> list[tuple[str, str, np.ndarray]]:
    """``(match, kind, frames)`` chunks of the inner-validation anchors: every kick, and every ``step`` s otherwise."""
    out = []
    for match in VAL_MATCHES:
        frames, is_kick = anchors(MatchState.build(load_match(match)))
        every = frames % int(round(step * HZ)) == 0
        for kind, sel in (("kick", is_kick), ("regular", every & ~is_kick)):
            out += [(match, kind, chunk) for chunk in np.array_split(frames[sel], max(1, n_chunks))]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--step", type=float, default=1.0, help="s between regular anchors (kicks are always used)")
    ap.add_argument("--weights", default=str(WEIGHTS))
    ap.add_argument("--reaction", type=float, default=0.0)
    ap.add_argument(
        "--spread", default=str(SPREAD), help="the fitted covariance scale, or none for the raw covariance"
    )
    ap.add_argument("--out", default=str(OUT_DIR / "inner_validation.json"))
    args = ap.parse_args()
    spread = None if args.spread == "none" else args.spread
    chunks = inner_anchor_chunks(args.step, 2 * args.workers)
    jobs = [(match, chunk, args.weights, args.reaction, spread) for match, _, chunk in chunks]
    kinds = [kind for _, kind, _ in chunks]
    with ProcessPoolExecutor(args.workers) as ex:
        parts = list(ex.map(_errors, jobs))
    report = {"matches": list(VAL_MATCHES), "weights": args.weights, "spread": spread, "step_s": args.step}
    for kind in ("kick", "all"):
        chosen = [p for p, k in zip(parts, kinds, strict=True) if kind in ("all", k)]
        sums = np.sum([p["sums"] for p in chosen], axis=0)
        count = np.sum([p["count"] for p in chosen], axis=0)
        entry = {"anchors": int(sum(p["anchors"] for p in chosen)), "all_players": _scores(sums, count)}
        covered = np.sum([p["covered"] for p in chosen], axis=0)
        cov_count = np.sum([p["cov_count"] for p in chosen], axis=0)
        entry["coverage_2sigma"] = {
            "nominal": float(COVERAGE_NOMINAL),
            **{
                name: {f"{t:.0f}s": float(covered[k, c] / cov_count[c]) for c, t in enumerate(COVERAGE_TIMES)}
                for k, name in enumerate(COVERAGES)
            },
        }
        for r, role in enumerate(ROLES):
            entry[role] = _scores(sums[:, r : r + 1], count[r : r + 1])
        report[kind] = entry
    Path(args.out).write_text(json.dumps(report, indent=1) + "\n")
    band = report["all"]["all_players"]["fde_1-3s"]
    sys.stderr.write(f"all anchors {report['all']['anchors']}, FDE 1-3 s: {json.dumps(band)}\n")
    sys.stderr.write(f"2-sigma coverage: {json.dumps(report['all']['coverage_2sigma'])}\n")


if __name__ == "__main__":
    main()
