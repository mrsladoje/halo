"""Run the calibration fits and Gate 1a (PRD §6.1, §8).

    python -m halo_sport.gate1a [--workers 12] [--out DIR]

Steps, all fitted on the calibration passes only: player kinematics on IDSSE; logistic ``xPass``; reaction delay and
timing scale by grid search on the two-fold (whole matches) log loss of the engine's ``P`` after a beta calibration
map, then the map itself. Last, the engine and ``xPass`` on every development pass. ``--aim release`` gives the
engine the release-time lead aim that ``xPass`` uses. Writes ``gate1a.json`` and ``reliability.svg`` to ``--out``
and the fitted constants to ``--constants`` (``halo_sport/fitted/constants.json``).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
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
    reliability,
    two_fold,
    usable,
    xpass_features,
)
from halo_sport.kscev import Engine, EngineConstants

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
    could name at the release, as ``xPass`` does with ``lead_aim``."""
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


def _played_features(rp) -> np.ndarray:
    return xpass_features(_track(rp.match_id), rp, played=True)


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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", type=Path, default=td.CACHE / "gate1a")
    ap.add_argument(
        "--aim",
        choices=("played", "release"),
        default="played",
        help="the engine's option: played (direction of the first 0.3 s of flight) or release (the lead aim, as xPass)",
    )
    ap.add_argument("--constants", type=Path, default=FITTED, help="where the fitted engine constants are written")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    start = time.time()

    kin, kin_report = group_kinematics()
    _say(f"kinematics {kin_report} ({time.time() - start:.0f}s)")

    calib = load_passes(td.SC_CALIBRATION)
    dev = load_passes(td.SC_DEVELOPMENT)
    if args.aim == "release":
        calib, dev = release_only(calib), release_only(dev)
    y_cal = np.array([p.completed for p in calib], float)
    cal_matches = np.array([p.match_id for p in calib])
    y_dev = np.array([p.completed for p in dev], float)
    _say(f"passes: calibration {len(calib)} ({y_cal.mean():.3f} completed), development {len(dev)}")

    # xPass: fitted on the calibration passes with the aim that serves it better (two-fold Brier).
    xpass_cv = {}
    feats = {}
    with ProcessPoolExecutor(args.workers) as ex:
        for played in (False, True):
            fn = _played_features if played else _features
            feats[played] = (
                np.array(list(ex.map(fn, calib, chunksize=64))),
                np.array(list(ex.map(fn, dev, chunksize=64))),
            )
            oof = two_fold(fit_logistic, lambda x, m: m.predict(x), feats[played][0], y_cal, cal_matches)
            xpass_cv["played_aim" if played else "lead_aim"] = {"brier": brier(oof, y_cal), "auc": auc(oof, y_cal)}
    xpass_played = xpass_cv["played_aim"]["brier"] < xpass_cv["lead_aim"]["brier"]
    x_cal, x_dev = feats[xpass_played]
    xpass = fit_logistic(x_cal, y_cal)
    xp_dev = xpass.predict(x_dev)
    _say(f"xpass two-fold on calibration {xpass_cv}")

    # Reaction delay and timing scale: grid on every calibration pass, scored by the two-fold log loss after the
    # beta map, which is then fitted on all calibration passes.
    grid = []
    for reaction in REACTIONS:
        for scale in TIMING_SCALES:
            p = engine_ps(calib, EngineConstants(reaction=reaction, timing_scale=scale), kin, args.workers)
            oof = two_fold(fit_beta_map, apply_beta_map, p, y_cal, cal_matches)
            grid.append(
                {
                    "reaction": reaction,
                    "timing_scale": scale,
                    "auc": auc(p, y_cal),
                    "raw_brier": brier(p, y_cal),
                    "mapped_log_loss": log_loss(oof, y_cal),
                    "mapped_brier": brier(oof, y_cal),
                    "map": fit_beta_map(p, y_cal),
                }
            )
            _say(f"fit {grid[-1]} ({time.time() - start:.0f}s)")
    best = min(grid, key=lambda g: g["mapped_log_loss"])
    # Second stage: the offside tolerance, at the chosen reaction delay and timing scale.
    for tolerance in OFFSIDE_TOLERANCES:
        consts = EngineConstants(
            reaction=best["reaction"], timing_scale=best["timing_scale"], offside_tolerance=tolerance
        )
        p = engine_ps(calib, consts, kin, args.workers)
        oof = two_fold(fit_beta_map, apply_beta_map, p, y_cal, cal_matches)
        grid.append(
            {
                **best,
                "offside_tolerance": tolerance,
                "auc": auc(p, y_cal),
                "raw_brier": brier(p, y_cal),
                "mapped_log_loss": log_loss(oof, y_cal),
                "mapped_brier": brier(oof, y_cal),
                "map": fit_beta_map(p, y_cal),
            }
        )
        _say(f"fit {grid[-1]} ({time.time() - start:.0f}s)")
    best = min(grid, key=lambda g: g["mapped_log_loss"])
    consts = EngineConstants(
        reaction=best["reaction"],
        timing_scale=best["timing_scale"],
        offside_tolerance=best.get("offside_tolerance", 0.0),
        pass_p_map=best["map"],
    )

    p_dev = engine_ps(dev, consts, kin, args.workers)
    result = gate_1a(p_dev, xp_dev, y_dev)
    slope, intercept = logistic_recalibration(p_dev, y_dev)
    report = {
        "gate_passed": result.passed,
        "result": asdict(result),
        "engine_recalibration_slope_intercept": [slope, intercept],
        "engine_reliability": reliability(p_dev, y_dev),
        "xpass_reliability": reliability(xp_dev, y_dev),
        "fit": {"best": best, "grid": grid, "calibration_passes": len(calib)},
        "xpass": {
            "aim": "played_aim" if xpass_played else "lead_aim",
            "two_fold": xpass_cv,
            "coef": xpass.coef.tolist(),
        },
        "engine_aim": args.aim,
        "folds": "two folds of whole calibration matches",
        "kinematics": kin_report,
        "seconds": round(time.time() - start),
    }
    (args.out / "gate1a.json").write_text(json.dumps(report, indent=1))
    (args.out / "reliability.svg").write_text(
        svg_reliability(report["engine_reliability"], report["xpass_reliability"])
    )
    np.savez(args.out / "development.npz", engine=p_dev, xpass=xp_dev, completed=y_dev)
    args.constants.parent.mkdir(parents=True, exist_ok=True)
    args.constants.write_text(
        json.dumps(
            {
                "reaction": best["reaction"],
                "timing_scale": best["timing_scale"],
                "offside_tolerance": best.get("offside_tolerance", 0.0),
                "pass_p_map": [round(x, 5) for x in best["map"]],
                "group_kinematics": {g: [round(x, 3) for x in v] for g, v in kin.items()},
            },
            indent=1,
        )
        + "\n"
    )
    _say(json.dumps({k: report[k] for k in ("gate_passed", "result", "engine_recalibration_slope_intercept")}))


if __name__ == "__main__":
    main()
