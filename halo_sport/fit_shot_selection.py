"""Fit the selection correction of the shot ``P`` (``kscev.selection_factor``) on the 18 calibration matches.

    python -m halo_sport.fit_shot_selection [--out DIR]

``shot_select_logit``: logistic regression of "the kick was a shot" on the distance to the goal centre, over the real
kick moments within ``SHOT_RANGE``, at the frame ``LEAD_S`` before the kick. ``shot_select_sigma``: the SD of
ln(provider xG / engine shot ``P``) over the IDSSE foot shots from ``SIGMA_MIN_DISTANCE`` or farther, engine ``P``
without the correction. Writes both under ``shot_selection`` in ``constants.json``, with ``shot_selection_provenance``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from halo_sport import fit_shots as fs
from halo_sport import generate_dataset as gd
from halo_sport import tracking_data as td
from halo_sport.calibration import fit_logistic
from halo_sport.gate1a_movement import FITTED, source_revision
from halo_sport.kscev import GOAL_Y, PITCH_X, Engine, load_fitted_constants, selection_factor
from halo_sport.shot_best_check import SHOT_RANGE

# Provider xG and engine P disagree most on long shots, where the information the engine lacks matters most; the
# investigation that set the model measured sigma there (DEFAULT).
SIGMA_MIN_DISTANCE = 15.0
FIELDS = ("shot_select_logit", "shot_select_sigma")
# The code this fit runs.
CODE = ("fit_shot_selection.py", "fit_shots.py", "kscev.py", "generate_dataset.py", "tracking_data.py",
        "calibration.py")  # fmt: skip
REPORT_DISTANCES = (12.5, 17.5, 22.5, 27.5, 32.5)


def _say(text: str) -> None:
    sys.stderr.write(f"{text}\n")
    sys.stderr.flush()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require_calibration(matches) -> list[str]:
    """``matches`` sorted; raises when one is not a calibration match."""
    bad = sorted(set(matches) - set(gd.CALIBRATION))
    if bad or set(matches) & set(td.SC_DEVELOPMENT + td.SC_HELD_OUT):
        raise ValueError(f"the shot selection fit reads calibration matches only, got {bad}")
    return sorted(matches)


def kick_moments(matches) -> list[dict]:
    """Every real kick moment within ``SHOT_RANGE`` of the goal centre: match, frame, distance, shot or not."""
    out = []
    for match in require_calibration(matches):
        tr = gd.track(match)
        lead = int(round(gd.LEAD_S * tr.fps))
        event = {r.frame - lead: r.event for r in gd.real_releases(match)}
        for m in gd.moments([match], carries=False):
            if m.kind != "kick" or m.frame not in event:
                continue
            frame = gd.true_frame(m)
            x, y = frame.att_pos[frame.passer]
            d = math.hypot(PITCH_X - x, GOAL_Y - y)
            if d <= SHOT_RANGE:
                out.append({"match": match, "frame": int(m.frame), "dist": float(d), "shot": event[m.frame] == "shot"})
        _say(f"{match}: {len(out)} kick moments in range so far")
    return out


def fit_share_logit(dist: np.ndarray, shot: np.ndarray) -> tuple[float, float]:
    """``(a, b)`` of the maximum likelihood ``Pr(shot | d) = sigmoid(a + b d)`` (no ridge)."""
    fit = fit_logistic(np.asarray(dist, float)[:, None], np.asarray(shot, float), l2=0.0)
    b = float(fit.coef[1] / fit.scale[0])
    return float(fit.coef[0] - b * fit.mean[0]), b


def shot_rows(data: fs.ShotSet, engine: Engine) -> list[dict]:
    """Per real foot shot: match, distance, goal, provider xG (NaN without one) and the engine's shot ``P``."""
    return [
        {"match": s.match_id, "dist": fs.shot_distance(sc), "goal": bool(s.goal), "xg": float(s.provider_xg),
         "p": float(engine.shot_p(sc))}
        for s, sc in zip(data.shots, data.scenes, strict=True)
        if not s.header
    ]  # fmt: skip


def fit_sigma(rows: list[dict]) -> tuple[float, int]:
    """The SD of ``ln(xG / P)`` over the shots from ``SIGMA_MIN_DISTANCE`` or farther with xG and ``P`` above 0, and
    their count."""
    use = [r for r in rows if r["dist"] >= SIGMA_MIN_DISTANCE and r["xg"] > 0 and r["p"] > 0]  # NaN xG fails > 0
    if len(use) < 2:
        raise ValueError(f"sigma needs at least 2 shots with provider xG from {SIGMA_MIN_DISTANCE} m, got {len(use)}")
    lr = np.log([r["xg"] for r in use]) - np.log([r["p"] for r in use])
    return float(lr.std(ddof=1)), len(use)


def provenance(kicks: list[dict], shots: list[dict], sigma_n: int, args: dict) -> dict:
    here = Path(__file__).parent
    matches = sorted({k["match"] for k in kicks} | {s["match"] for s in shots})
    inputs = {}
    for m in matches:
        name = f"idsse_{m}.npz" if m in td.IDSSE_MATCHES else f"skillcorner_{m}_{PITCH_X:g}x{td.PITCH_Y:g}.npz"
        if (td.CACHE / name).exists():
            inputs[name] = _sha256(td.CACHE / name)
        if (gd.RELEASES / f"{m}.json").exists():
            inputs[f"releases/{m}.json"] = _sha256(gd.RELEASES / f"{m}.json")
    rest = {k: v for k, v in json.loads(FITTED.read_text()).items()
            if k not in ("shot_selection", "shot_selection_provenance")}  # fmt: skip
    inputs["constants.json without shot_selection"] = hashlib.sha256(
        json.dumps(rest, sort_keys=True).encode()
    ).hexdigest()
    return {
        "rule": "q(d): logistic shot share of real kick moments within SHOT_RANGE; sigma: SD of ln(provider xG / "
        f"engine P) on IDSSE foot shots from {SIGMA_MIN_DISTANCE:g} m, engine P without the correction",
        "command": "python -m halo_sport.fit_shot_selection",
        "matches": matches,
        "kick_moments": len(kicks),
        "kick_shots": int(sum(k["shot"] for k in kicks)),
        "foot_shots": len(shots),
        "sigma_shots": sigma_n,
        "args": args,
        "revision": source_revision(),
        "sha256": {"inputs": inputs, "code": {n: _sha256(here / n) for n in CODE}},
    }


def write_fit(params: dict, prov: dict) -> None:
    fitted = json.loads(FITTED.read_text())
    fitted["shot_selection"] = params
    fitted["shot_selection_provenance"] = prov
    FITTED.write_text(json.dumps(fitted, indent=1) + "\n")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=td.CACHE / "shot_selection")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    kicks = kick_moments(gd.CALIBRATION)
    a, b = fit_share_logit(np.array([k["dist"] for k in kicks]), np.array([k["shot"] for k in kicks]))
    data = fs.load_shots()
    require_calibration({s.match_id for s in data.shots})
    shots = shot_rows(data, Engine(replace(load_fitted_constants(), **fs.TAKEN_SHOT)))
    sigma, sigma_n = fit_sigma(shots)
    params = {"shot_select_logit": [a, b], "shot_select_sigma": sigma}
    x = np.array([k["dist"] for k in kicks])
    y = np.array([k["shot"] for k in kicks], float)
    table = []
    for d in REPORT_DISTANCES:
        near = (x >= d - 2.5) & (x < d + 2.5)
        table.append({"distance": d, "q": 0.5 + 0.5 * math.tanh(0.5 * (a + b * d)),
                      "empirical": float(y[near].mean()) if near.any() else None, "n": int(near.sum()),
                      "rho": selection_factor(d, (a, b), sigma)})  # fmt: skip
        _say(f"d={d}: q {table[-1]['q']:.3f} (empirical {table[-1]['empirical']}, n {table[-1]['n']}); "
             f"rho {table[-1]['rho']:.3f}")  # fmt: skip
    write_fit(params, provenance(kicks, shots, sigma_n, {k: str(v) for k, v in vars(args).items()}))
    (args.out / "shot_selection.json").write_text(
        json.dumps({"params": params, "table": table, "kicks": kicks, "shots": shots}, indent=1) + "\n"
    )
    _say(f"q logit ({a:.4f}, {b:.5f}), sigma {sigma:.4f} on {sigma_n} shots; wrote {FITTED} and {args.out}")


if __name__ == "__main__":
    main()
