"""Label noise of the answer key (Task 1A, check 8 follow-up): how often the best option flips between two
independent answer keys of the same decision, by sample count, with and without antithetic hidden states, before
and after the ``g_min`` filter (PRD §6.4), and what each setting costs.

Every decision draws ``SAMPLES`` hidden states per set: two plain sets and two antithetic sets. A setting with
``k`` samples reads the first ``k`` of each set, so all settings are measured on the same decisions. The label of a
setting is set A; the filter reads set A alone, as the generator does; a flip is a best option that differs from
set B's. The reference column compares set A with all of the other plain and antithetic samples of set B.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from halo_sport import tracking_data as td
from halo_sport.decision import (
    KeyLabel,
    PerceptionConstants,
    decision_gap,
    perceive,
    scene_from_noise,
    scene_noise,
)
from halo_sport.gate1a_movement import (
    build_query,
    decision_frame,
    label_engine,
    load_events,
    sampled_decision_options,
)
from halo_sport.validation_stats import wilson

SAMPLES = 48
SETTINGS = (12, 24, 36, 48)
BOOTSTRAP = 2000


def _evs(engine, scenes, options) -> np.ndarray:
    return np.array([[lab.ev for lab in engine.label(scene, options)] for scene in scenes])


def _job(args) -> dict | None:
    """EV of every option on the four sample sets of one decision, and the wall time of one label."""
    event, seed, anti_only = (*args, False)[:3]
    q = build_query(event)
    consts = PerceptionConstants()
    perception = perceive(decision_frame(q), np.random.default_rng(seed), consts)
    options = sampled_decision_options(event, perception)  # from what he perceives, never the true scene
    if len(options) < 2:
        return None
    engine = label_engine()
    rng = np.random.default_rng(seed + 1)
    sets = {}
    start = time.perf_counter()
    for name in () if anti_only else ("plain_a", "plain_b"):
        sets[name] = _evs(
            engine,
            [scene_from_noise(perception, scene_noise(perception, rng, consts)) for _ in range(SAMPLES)],
            options,
        )
    for name in ("anti_a", "anti_b"):
        scenes = []
        for _ in range(SAMPLES // 2):
            noise = scene_noise(perception, rng, consts)
            scenes += [scene_from_noise(perception, noise), scene_from_noise(perception, -noise)]
        sets[name] = _evs(engine, scenes, options)
    seconds = (time.perf_counter() - start) / ((2 if anti_only else 4) * SAMPLES)
    return {
        "sets": {k: v.tolist() for k, v in sets.items()},
        "options": len(options),
        "speeds_hidden": perception.speeds_hidden,
        "seconds_per_label": seconds,
    }


def _keys(evs: np.ndarray) -> list[KeyLabel]:
    return [KeyLabel(0.0, 0.0, 0.0, float(col.mean()), False, tuple(col)) for col in evs.T]


def flip_table(rows: list[dict], seed: int = 0) -> list[dict]:
    """Per setting: kept share, flip share on all and on kept decisions (95% Wilson CI and decision bootstrap), the
    flip share against the reference, and the label cost."""
    rng = np.random.default_rng(seed)
    out = []
    sec = float(np.mean([r["seconds_per_label"] for r in rows]))
    for antithetic in (False, True):
        a_name, b_name = ("anti_a", "anti_b") if antithetic else ("plain_a", "plain_b")
        for k in SETTINGS:
            kept, flip, flip_ref, hidden = [], [], [], []
            for r in rows:
                a = np.asarray(r["sets"][a_name], float)[:k]
                b = np.asarray(r["sets"][b_name], float)[:k]
                ref = np.concatenate([r["sets"]["plain_b"], r["sets"]["anti_b"]]).mean(axis=0)
                g, g_min = decision_gap(_keys(a), antithetic)
                best = int(np.argmax(a.mean(axis=0)))
                kept.append(g >= g_min)
                flip.append(best != int(np.argmax(b.mean(axis=0))))
                flip_ref.append(best != int(np.argmax(ref)))
                hidden.append(r["speeds_hidden"])
            kept, flip, flip_ref, hidden = (np.array(x) for x in (kept, flip, flip_ref, hidden))
            n, nk = len(flip), int(kept.sum())
            boot = []
            for _ in range(BOOTSTRAP):
                i = rng.integers(0, n, n)
                m = kept[i]
                boot.append(flip[i][m].mean() if m.any() else np.nan)
            out.append(
                {
                    "antithetic": antithetic,
                    "key_samples": k,
                    "decisions": n,
                    "kept": nk,
                    "kept_share": nk / n,
                    "flip_all": float(flip.mean()),
                    "flip_all_ci95": list(wilson(int(flip.sum()), n)),
                    "flip_kept": float(flip[kept].mean()) if nk else None,
                    "flip_kept_ci95_wilson": list(wilson(int(flip[kept].sum()), nk)),
                    "flip_kept_ci95_bootstrap": [
                        float(np.nanpercentile(boot, 2.5)),
                        float(np.nanpercentile(boot, 97.5)),
                    ],
                    "flip_kept_vs_reference": float(flip_ref[kept].mean()) if nk else None,
                    "flip_kept_hidden_speeds": float(flip[kept & hidden].mean()) if (kept & hidden).any() else None,
                    "flip_kept_shown_speeds": float(flip[kept & ~hidden].mean()) if (kept & ~hidden).any() else None,
                    "seconds_per_decision": sec * k,
                    "cpu_hours_per_kept_24000": sec * k * 24000 / max(nk / n, 1e-9) / 3600,
                }
            )
    return out


def confirm_table(rows: list[dict], k: int = 48, mults: tuple[float, ...] = (2.0, 3.0, 4.0)) -> list[dict]:
    """Antithetic ``k``: kept share and flip share on kept decisions (95% Wilson CI) per ``g_min`` multiplier of the
    standard error, for a confirmation run on decisions that the setting was not chosen on."""
    out = []
    for mult in mults:
        kept = flip = 0
        for r in rows:
            a = np.asarray(r["sets"]["anti_a"], float)[:k]
            b = np.asarray(r["sets"]["anti_b"], float)[:k]
            g, g_min = decision_gap(_keys(a), True, mult)
            if g >= g_min:
                kept += 1
                flip += int(np.argmax(a.mean(axis=0)) != np.argmax(b.mean(axis=0)))
        out.append({"se_mult": mult, "key_samples": k, "decisions": len(rows), "kept": kept,
                    "kept_share": kept / len(rows), "flips": flip, "flip_kept": flip / kept if kept else None,
                    "flip_kept_ci95_wilson": list(wilson(flip, kept))})  # fmt: skip
    return out


def run(n: int, workers: int, out: Path, seed: int = 0, skip: int = 0, anti_only: bool = False) -> dict:
    events = load_events(td.SC_CALIBRATION)
    order = np.random.default_rng(seed).permutation(len(events))
    rows: list[dict] = []
    start = 0
    with ProcessPoolExecutor(workers) as ex:
        while len(rows) < n and start < len(order):
            batch = order[skip + start : skip + start + 4 * workers]
            if not len(batch):
                break
            jobs = [(events[int(i)], 1000 * (skip + start + j), anti_only) for j, i in enumerate(batch)]
            rows += [r for r in ex.map(_job, jobs) if r is not None]
            start += len(batch)
            (out / "progress.txt").write_text(f"{len(rows)} decisions\n")
    rows = rows[:n]
    (out / "samples.json").write_text(json.dumps(rows))
    report = {
        "decisions": len(rows),
        "samples_per_set": SAMPLES,
        "label": "label_engine (frame V and C)",
        "matches": "SkillCorner calibration",
        "skipped_events": skip,
    }
    report["table"] = confirm_table(rows) if anti_only else flip_table(rows)
    (out / "label_noise.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--decisions", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--skip", type=int, default=0, help="skip this many events of the shuffled order (disjoint runs)")
    ap.add_argument("--anti-only", action="store_true", help="only the antithetic sets; report the g_min table")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    report = run(args.decisions, args.workers, args.out, skip=args.skip, anti_only=args.anti_only)
    if args.anti_only:
        sys.stdout.write(json.dumps(report["table"], indent=1) + "\n")
        return
    for row in report["table"]:
        lo, hi = row["flip_kept_ci95_wilson"]
        sys.stdout.write(
            f"anti={row['antithetic']!s:5} k={row['key_samples']:2d} kept={row['kept_share']:.3f} "
            f"flip_all={row['flip_all']:.3f} flip_kept={row['flip_kept']} ci={lo:.4f}-{hi:.4f} "
            f"ref={row['flip_kept_vs_reference']} s/dec={row['seconds_per_decision']:.2f}\n"
        )


if __name__ == "__main__":
    main()
