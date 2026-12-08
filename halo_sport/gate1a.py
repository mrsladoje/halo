"""Run the calibration fits and Gate 1a (PRD §6.1, §8).

    python -m halo_sport.gate1a [--workers 12] [--out DIR]

Steps, all fitted on the calibration passes only: player kinematics on IDSSE; logistic ``xPass``; reaction delay,
timing scale and offside tolerance by grid search on the two-fold (whole matches) log loss of the engine's ``P`` after
a beta calibration map, then the map itself; the same selection nested in outer match folds gives an unbiased
calibration score. Last, the engine and ``xPass`` on every development pass, pooled and per match. Both models score
the release-time lead aim (``aim``). Writes ``gate1a.json`` and ``reliability.svg`` to ``--out`` and the fitted
constants to ``--constants``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from halo_sport import tracking_data as td
from halo_sport.calibration import (
    apply_beta_map,
    auc,
    brier,
    engine_pass_p,
    fit_beta_map,
    fit_logistic,
    gate_1a,
    log_loss,
    logistic_recalibration,
    match_folds,
    reliability,
    two_fold,
    usable,
    xpass_features,
)
from halo_sport.kscev import PLAYER_LIMITS, Engine, EngineConstants, player_limits
from halo_sport.validation_stats import auc_gain, brier_cut

FITTED = Path(__file__).parent / "fitted" / "constants.json"
REACTIONS = (0.0, 0.1, 0.2, 0.3)
TIMING_SCALES = (0.2, 0.3, 0.45, 0.6)
OFFSIDE_TOLERANCES = (0.5, 1.0, 2.0, 3.0)

_TRACKS: dict[str, td.Tracking] = {}


def _say(text: str) -> None:
    sys.stderr.write(f"{text}\n")
    sys.stderr.flush()


def _track(match_id: str) -> td.Tracking:
    if match_id not in _TRACKS:
        _TRACKS[match_id] = td.skillcorner_tracking(match_id)
    return _TRACKS[match_id]


def load_passes(matches) -> list[td.RealPass]:
    out = []
    for m in matches:
        tr = _track(m)
        out += [p for p in td.skillcorner_passes(m, tr) if usable(tr, p)]
    return out


def release_only(passes: list[td.RealPass]) -> list[td.RealPass]:
    """The passes with ``played_aim`` set to the release-time lead aim, so the engine scores the option a passer
    could name at the release, as ``xPass`` does: the ball's direction after the release never enters the gate."""
    return [replace(p, played_aim=p.aim) for p in passes]


def group_kinematics(matches=td.IDSSE_MATCHES) -> tuple[dict[str, tuple[float, float, float]], dict]:
    """Position-group means of the per-player kinematics of the IDSSE ``matches`` (and the overall mean under
    ``""``)."""
    per_group: dict[str, list[tuple[float, float, float]]] = {}
    players = 0
    for m in matches:
        tr = td.idsse_tracking(m)
        group = dict(zip(tr.player_ids.tolist(), tr.group.tolist(), strict=True))
        for pid, k in td.player_kinematics(tr).items():
            per_group.setdefault(group[pid], []).append((k.top_speed, k.max_acc, k.max_dec))
            per_group.setdefault("all", []).append((k.top_speed, k.max_acc, k.max_dec))
            players += 1
    means = {g: tuple(float(x) for x in np.mean(v, axis=0)) for g, v in per_group.items() if g}
    means[""] = means["all"]
    report = {
        g: {"players": len(v), "top_speed_acc_dec": [round(x, 2) for x in means[g]]} for g, v in per_group.items() if g
    }
    return means, report


def _engine_p(args) -> float:
    consts, kin, rp = args
    return engine_pass_p(Engine(consts), _track(rp.match_id), rp, kin)


def engine_ps(passes, consts, kin, workers: int) -> np.ndarray:
    jobs = [(consts, kin, rp) for rp in passes]
    with ProcessPoolExecutor(workers) as ex:
        return np.array(list(ex.map(_engine_p, jobs, chunksize=16)))


def _features(rp) -> np.ndarray:
    return xpass_features(_track(rp.match_id), rp)


GridPoint = tuple[float, float, float | None]


def select_constants(
    p_of: Callable[[GridPoint], np.ndarray], y: np.ndarray, groups: np.ndarray, rows: np.ndarray
) -> tuple[dict, list[dict]]:
    """The grid point with the lowest two-fold (by match, within ``rows``) log loss after the beta map: first reaction
    and timing scale at the default offside tolerance (``None``), then the tolerance at that pair. Returns the best
    entry, with its beta map fitted on ``rows``, and every scored entry."""
    y_r, g_r = y[rows], groups[rows]

    def score(key: GridPoint) -> dict:
        p = p_of(key)[rows]
        oof = two_fold(fit_beta_map, apply_beta_map, p, y_r, g_r)
        reaction, scale, tolerance = key
        return {
            "reaction": reaction,
            "timing_scale": scale,
            "offside_tolerance": tolerance,
            "auc": auc(p, y_r),
            "raw_brier": brier(p, y_r),
            "mapped_log_loss": log_loss(oof, y_r),
            "mapped_brier": brier(oof, y_r),
            "map": fit_beta_map(p, y_r),
        }

    grid = [score((r, s, None)) for r in REACTIONS for s in TIMING_SCALES]
    pair = min(grid, key=lambda g: g["mapped_log_loss"])
    grid += [score((pair["reaction"], pair["timing_scale"], t)) for t in OFFSIDE_TOLERANCES]
    return min(grid, key=lambda g: g["mapped_log_loss"]), grid


def nested_selection(p_of: Callable[[GridPoint], np.ndarray], y: np.ndarray, groups: np.ndarray) -> dict:
    """``select_constants`` inside each of two outer folds by match: each outer half is scored by the point and map
    chosen on the other half only, so the reported calibration score does not reuse the folds of the selection."""
    outer = match_folds(groups)
    p_out = np.zeros(len(y))
    chosen = []
    for k in (0, 1):
        best, _ = select_constants(p_of, y, groups, outer != k)
        key = (best["reaction"], best["timing_scale"], best["offside_tolerance"])
        p_out[outer == k] = apply_beta_map(p_of(key)[outer == k], best["map"])
        chosen.append({k2: best[k2] for k2 in ("reaction", "timing_scale", "offside_tolerance")})
    return {
        "chosen_per_outer_fold": chosen,
        "auc": auc(p_out, y),
        "brier": brier(p_out, y),
        "log_loss": log_loss(p_out, y),
    }


def compare_by_match(engine_p: np.ndarray, xpass_p: np.ndarray, y: np.ndarray, groups: np.ndarray) -> dict:
    """Engine and ``xPass`` AUC and Brier per match and pooled, with the pooled engine-minus-xPass AUC gain and
    Brier cut, each as ``[point, low, high]`` of a match-cluster bootstrap 95% interval."""
    by_match = {}
    for m in sorted(set(groups.tolist())):
        i = groups == m
        by_match[m] = {
            "n": int(i.sum()),
            "engine_auc": auc(engine_p[i], y[i]),
            "xpass_auc": auc(xpass_p[i], y[i]),
            "engine_brier": brier(engine_p[i], y[i]),
            "xpass_brier": brier(xpass_p[i], y[i]),
        }
    return {
        "by_match": by_match,
        "pooled_auc_gain_and_ci95": auc_gain(engine_p, xpass_p, y, groups).as_list(),
        "pooled_brier_cut_and_ci95": brier_cut(engine_p, xpass_p, y, groups).as_list(),
        "clusters": len(by_match),
    }


def svg_reliability(rows_engine, rows_xpass) -> str:
    """A 10-bin reliability diagram: predicted P against real completion, engine and xPass."""
    size, pad = 360, 40
    span = size - 2 * pad

    def pt(px, py):
        return pad + px * span, size - pad - py * span

    def series(rows, colour):
        pts = " ".join(f"{pt(r[1], r[2])[0]:.1f},{pt(r[1], r[2])[1]:.1f}" for r in rows)
        dots = "".join(
            f'<circle cx="{pt(r[1], r[2])[0]:.1f}" cy="{pt(r[1], r[2])[1]:.1f}" r="{2 + min(6, r[3] ** 0.5 / 6):.1f}" '
            f'fill="{colour}"/>'
            for r in rows
        )
        return f'<polyline points="{pts}" fill="none" stroke="{colour}" stroke-width="2"/>{dots}'

    x0, y0 = pt(0, 0)
    x1, y1 = pt(1, 1)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" font-family="sans-serif" '
        f'font-size="11"><rect width="100%" height="100%" fill="white"/>'
        f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y1}" stroke="#bbb" stroke-dasharray="4 3"/>'
        f'<rect x="{pad}" y="{pad}" width="{span}" height="{span}" fill="none" stroke="#888"/>'
        f"{series(rows_xpass, '#d08c2a')}{series(rows_engine, '#2a6fd0')}"
        f'<text x="{size / 2}" y="{size - 8}" text-anchor="middle">predicted P</text>'
        f'<text x="12" y="{size / 2}" transform="rotate(-90 12 {size / 2})" text-anchor="middle">real completion</text>'
        f'<text x="{pad + 6}" y="{pad + 14}" fill="#2a6fd0">engine</text>'
        f'<text x="{pad + 6}" y="{pad + 28}" fill="#d08c2a">logistic xPass</text></svg>'
    )


def _p_of_factory(calib, kin, workers: int, start: float) -> Callable[[GridPoint], np.ndarray]:
    cache: dict[GridPoint, np.ndarray] = {}

    def p_of(key: GridPoint) -> np.ndarray:
        if key not in cache:
            reaction, scale, tolerance = key
            extra = {} if tolerance is None else {"offside_tolerance": tolerance}
            cache[key] = engine_ps(calib, EngineConstants(reaction=reaction, timing_scale=scale, **extra), kin, workers)
            _say(f"engine P at {key} ({time.time() - start:.0f}s)")
        return cache[key]

    return p_of


def refit_calibration_only(args, kin, kin_report: dict, start: float) -> None:
    """The pass-constant selection of ``main`` (grid, beta map, nested score) on the calibration passes only; writes
    ``reaction``, ``timing_scale``, ``offside_tolerance`` and ``pass_p_map`` into ``args.constants`` and keeps every
    other key, with the hash of the player limits the fit used."""
    calib = release_only(load_passes(td.SC_CALIBRATION))
    y_cal = np.array([p.completed for p in calib], float)
    cal_matches = np.array([p.match_id for p in calib])
    _say(f"passes: calibration {len(calib)} ({y_cal.mean():.3f} completed)")
    p_of = _p_of_factory(calib, kin, args.workers, start)
    best, grid = select_constants(p_of, y_cal, cal_matches, np.ones(len(y_cal), bool))
    nested = nested_selection(p_of, y_cal, cal_matches)
    _say(f"best {best}; nested {nested} ({time.time() - start:.0f}s)")
    report = {"fit": {"best": best, "grid": grid, "nested": nested, "calibration_passes": len(calib)},
              "kinematics": kin_report, "seconds": round(time.time() - start)}  # fmt: skip
    (args.out / "gate1a_calibration_refit.json").write_text(json.dumps(report, indent=1))
    fitted = json.loads(args.constants.read_text())
    fitted.update(
        reaction=best["reaction"],
        timing_scale=best["timing_scale"],
        offside_tolerance=EngineConstants().offside_tolerance
        if best["offside_tolerance"] is None
        else best["offside_tolerance"],
        pass_p_map=[round(x, 5) for x in best["map"]],
        pass_fit_player_limits_sha256=hashlib.sha256(PLAYER_LIMITS.read_bytes()).hexdigest(),
    )
    args.constants.write_text(json.dumps(fitted, indent=1) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", type=Path, default=td.CACHE / "gate1a")
    ap.add_argument("--constants", type=Path, default=FITTED, help="where the fitted engine constants are written")
    ap.add_argument("--calibration-only", action="store_true",
                    help="refit the pass constants on the calibration matches only (no development pass is read, no "
                    "gate verdict) and update those keys of --constants, keeping every other key")  # fmt: skip
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    start = time.time()

    # Every player has the IDSSE population limits (``EngineConstants``, ``player_limits``; PRD §4), as in the
    # labels: no position groups. The group means are still written for the movement model's inputs.
    kin = None
    group_kin, kin_report = group_kinematics()
    kin_report = {"population_top_speed_acc_dec": list(player_limits()), "movement_groups": kin_report}
    _say(f"kinematics {kin_report} ({time.time() - start:.0f}s)")
    if args.calibration_only:
        refit_calibration_only(args, kin, kin_report, start)
        return

    calib = release_only(load_passes(td.SC_CALIBRATION))
    dev = release_only(load_passes(td.SC_DEVELOPMENT))
    y_cal = np.array([p.completed for p in calib], float)
    cal_matches = np.array([p.match_id for p in calib])
    y_dev = np.array([p.completed for p in dev], float)
    dev_matches = np.array([p.match_id for p in dev])
    _say(f"passes: calibration {len(calib)} ({y_cal.mean():.3f} completed), development {len(dev)}")

    with ProcessPoolExecutor(args.workers) as ex:
        x_cal = np.array(list(ex.map(_features, calib, chunksize=64)))
        x_dev = np.array(list(ex.map(_features, dev, chunksize=64)))
    oof = two_fold(fit_logistic, lambda x, m: m.predict(x), x_cal, y_cal, cal_matches)
    xpass_cv = {"brier": brier(oof, y_cal), "auc": auc(oof, y_cal)}
    xpass = fit_logistic(x_cal, y_cal)
    xp_dev = xpass.predict(x_dev)
    _say(f"xpass two-fold on calibration {xpass_cv}")

    cache: dict[GridPoint, np.ndarray] = {}

    def p_of(key: GridPoint) -> np.ndarray:
        if key not in cache:
            reaction, scale, tolerance = key
            extra = {} if tolerance is None else {"offside_tolerance": tolerance}
            cache[key] = engine_ps(
                calib, EngineConstants(reaction=reaction, timing_scale=scale, **extra), kin, args.workers
            )
            _say(f"engine P at {key} ({time.time() - start:.0f}s)")
        return cache[key]

    everything = np.ones(len(y_cal), bool)
    best, grid = select_constants(p_of, y_cal, cal_matches, everything)
    nested = nested_selection(p_of, y_cal, cal_matches)
    _say(f"best {best}; nested {nested} ({time.time() - start:.0f}s)")
    tolerance = {} if best["offside_tolerance"] is None else {"offside_tolerance": best["offside_tolerance"]}
    consts = EngineConstants(
        reaction=best["reaction"], timing_scale=best["timing_scale"], pass_p_map=best["map"], **tolerance
    )

    p_dev = engine_ps(dev, consts, kin, args.workers)
    result = gate_1a(p_dev, xp_dev, y_dev)
    slope, intercept = logistic_recalibration(p_dev, y_dev)
    report = {
        "gate_passed": result.passed,
        "result": asdict(result),
        "development": compare_by_match(p_dev, xp_dev, y_dev, dev_matches),
        "engine_recalibration_slope_intercept": [slope, intercept],
        "engine_reliability": reliability(p_dev, y_dev),
        "xpass_reliability": reliability(xp_dev, y_dev),
        "fit": {"best": best, "grid": grid, "nested": nested, "calibration_passes": len(calib)},
        "xpass": {"aim": "lead_aim", "two_fold": xpass_cv, "coef": xpass.coef.tolist()},
        "aim": "release-time lead aim for both models",
        "folds": "two folds of whole calibration matches; the reported calibration score nests the selection",
        "kinematics": kin_report,
        "seconds": round(time.time() - start),
    }
    (args.out / "gate1a.json").write_text(json.dumps(report, indent=1))
    (args.out / "reliability.svg").write_text(
        svg_reliability(report["engine_reliability"], report["xpass_reliability"])
    )
    np.savez(args.out / "development.npz", engine=p_dev, xpass=xp_dev, completed=y_dev, match=dev_matches)
    args.constants.parent.mkdir(parents=True, exist_ok=True)
    args.constants.write_text(
        json.dumps(
            {
                "reaction": consts.reaction,
                "timing_scale": consts.timing_scale,
                "offside_tolerance": consts.offside_tolerance,
                "pass_p_map": [round(x, 5) for x in best["map"]],
                "group_kinematics": {g: [round(x, 3) for x in v] for g, v in group_kin.items()},
            },
            indent=1,
        )
        + "\n"
    )
    _say(json.dumps({k: report[k] for k in ("gate_passed", "result", "development")}))


if __name__ == "__main__":
    main()
