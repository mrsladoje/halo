"""Score the sealed job of ``gepa_frontier.py``: strict and lenient skill / top-1 / coverage per mode, seeds averaged
per item, 95% clustered bootstrap CIs (10,000 draws; M1 clusters = moments, ``group``, so mirrored twins resample
together; M3 clusters = decisions), and paired differences against f303 and the sealed base factored row.

    python -m halo_sport.jobs.gepa_frontier_score --raw GF/sealed/raw --out GF/sealed_summary.json --final-sealed-run
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping
from pathlib import Path

import numpy as np

N_BOOT = 10_000
BOOT_SEED = 20261212
DATA = Path.home() / "Projects/white/data"
SEALED_IN = DATA / "final_sealed_eval/inputs"
FE = DATA / "final_sealed_eval/final_eval"


def _idx(values: Mapping[str, float], groups: Mapping[str, str]) -> tuple[np.ndarray, list[np.ndarray]]:
    keys = sorted(k for k in values if math.isfinite(values[k]))
    v = np.array([values[k] for k in keys], float)
    cl: dict[str, list[int]] = {}
    for j, k in enumerate(keys):
        cl.setdefault(groups.get(k, k), []).append(j)
    return v, [np.array(x) for x in cl.values()]


def cluster_boot(values: Mapping[str, float], groups: Mapping[str, str], b: int = N_BOOT) -> tuple[float, float, float]:
    """``(mean, lo, hi)``: the item mean and its 95% percentile CI, resampling clusters with replacement."""
    v, cls = _idx(values, groups)
    if len(v) == 0:
        return (math.nan,) * 3
    sums = np.array([v[c].sum() for c in cls])
    ns = np.array([len(c) for c in cls], float)
    rng = np.random.default_rng(BOOT_SEED)
    draw = rng.integers(0, len(cls), (b, len(cls)))
    boots = sums[draw].sum(1) / ns[draw].sum(1)
    return float(v.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def paired_cluster(a: Mapping[str, float], ref: Mapping[str, float], groups: Mapping[str, str], b: int = N_BOOT) -> dict:
    """Paired ``mean(a - ref)`` over the shared finite items, clustered bootstrap CI and two-sided p (floored 1/B)."""
    d = {k: a[k] - ref[k] for k in a if k in ref and math.isfinite(a[k]) and math.isfinite(ref[k])}
    if not d:
        return {"diff": math.nan, "lo": math.nan, "hi": math.nan, "p": math.nan, "n": 0}
    v, cls = _idx(d, groups)
    sums = np.array([v[c].sum() for c in cls])
    ns = np.array([len(c) for c in cls], float)
    rng = np.random.default_rng(BOOT_SEED + 1)
    draw = rng.integers(0, len(cls), (b, len(cls)))
    boots = sums[draw].sum(1) / ns[draw].sum(1)
    tail = min(np.mean(boots <= 0), np.mean(boots >= 0))
    return {"diff": float(v.mean()), "lo": float(np.percentile(boots, 2.5)), "hi": float(np.percentile(boots, 97.5)),
            "p": float(min(1.0, max(2 * tail, 1 / b))), "n": len(v), "clusters": len(cls)}  # fmt: skip


def _rows(p: Path) -> list[dict]:
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def score(raw: Path, final_sealed_run: bool) -> dict:
    from halo_sport.eval import sealed  # noqa: PLC0415
    from halo_sport.jobs import gepa_frontier as gf  # noqa: PLC0415

    if not sealed.final_run_allowed(final_sealed_run):
        raise sealed.SealedError("scoring sealed completions: --final-sealed-run with HALO_FINAL_EVAL=1")
    sets = {"m1": _rows(SEALED_IN / "m1.jsonl"), "m3": _rows(SEALED_IN / "sportd/m3.jsonl")}
    groups = {"m1": {r["id"]: r["group"] for r in sets["m1"]}, "m3": {r["id"]: r["id"] for r in sets["m3"]}}
    refs = {}
    for name in ("f303", "base", "sft-v5g", "soup"):
        s = json.loads((FE / name / "summary.json").read_text())
        refs[name] = {"m1": s["m1m2"]["m1"]["per_item"]["skill"], "m3": s["m3"]["per_item"]["skill"]}
    out: dict = {"readouts": {"strict": "prompts.parse_factored (all p/v/c lines + choice; cut = invalid)",
                              "lenient": "transfer_eval.free_choice (last `choice <id>` line)"},
                 "invalid_rule": {"m1": "skill 0 (sealed M1 rule)", "m3": "worst option (SportD rule)"},
                 "bootstrap": {"draws": N_BOOT, "clusters": {"m1": "moment (group)", "m3": "decision"}},
                 "sealed_reference_means": {n: {k: float(np.mean(list(v.values()))) for k, v in r.items()}
                                            for n, r in refs.items()}, "cells": {}}  # fmt: skip
    for name in ("m1", "m3"):
        by_id = {r["id"]: r for r in sets[name]}
        for mode in ("fewshot8", "reasoning", "gepa"):
            files = sorted(raw.glob(f"{name}.{mode}.seed*.jsonl"))
            if not files:
                continue
            per: dict[str, list[dict]] = {}
            for f in files:
                for c in _rows(f):
                    per.setdefault(c["id"], []).append(gf.grade(by_id[c["id"]], c))
            cell: dict = {"seeds": [int(f.name.rsplit("seed", 1)[1].split(".")[0]) for f in files], "n": len(per)}
            for ro in ("strict", "lenient"):
                for m in ("skill", "top1", "valid"):
                    vals = {i: float(np.mean([g[f"{ro}_{m}"] for g in gs])) for i, gs in per.items()}
                    cell[f"{ro}_{m}"] = cluster_boot(vals, groups[name])
                    if m == "skill":
                        cell[f"{ro}_vs_f303"] = paired_cluster(vals, refs["f303"][name], groups[name])
                        cell[f"{ro}_vs_base_factored"] = paired_cluster(vals, refs["base"][name], groups[name])
                        cell[f"{ro}_per_item_skill"] = vals
            cell["cut_rate"] = float(np.mean([g["cut"] for gs in per.values() for g in gs]))
            cell["mean_completion_tokens"] = float(np.mean([g["completion_tokens"] for gs in per.values() for g in gs]))
            if name == "m3":
                for gender in ("men", "women"):
                    sel = {i: v for i, v in cell["lenient_per_item_skill"].items() if by_id[i]["gender"] == gender}
                    cell[f"lenient_skill_{gender}"] = cluster_boot(sel, groups[name])
            out["cells"][f"{name}/{mode}"] = cell
    for name in ("m1", "m3"):  # the reference rows with the same bootstrap, for one table
        for ref in refs:
            out["cells"][f"{name}/{ref}_sealed"] = {"lenient_skill": cluster_boot(refs[ref][name], groups[name]),
                                                    "vs_f303": paired_cluster(refs[ref][name], refs["f303"][name], groups[name])}  # fmt: skip
    return out


def main(argv: list[str] | None = None) -> None:
    from halo_sport.eval import sealed  # noqa: PLC0415

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(sealed.CLI_FLAG, dest="final_sealed_run", action="store_true")
    a = ap.parse_args(argv)
    res = score(a.raw, a.final_sealed_run)
    a.out.write_text(json.dumps(res, indent=1, default=float) + "\n")
    for k, c in res["cells"].items():
        s = c.get("lenient_skill")
        vs = c.get("lenient_vs_f303") or c.get("vs_f303")
        st_ = c.get("strict_skill")
        print(f"{k:<26} lenient {s[0]:+.3f} [{s[1]:+.3f},{s[2]:+.3f}]"  # noqa: T201
              + (f" strict {st_[0]:+.3f}" if st_ else "") + (f" cov {c['lenient_valid'][0]:.3f}" if "lenient_valid" in c else "")
              + (f"  vs f303 {vs['diff']:+.3f} [{vs['lo']:+.3f},{vs['hi']:+.3f}]" if vs and vs["n"] else ""))  # fmt: skip


if __name__ == "__main__":
    main()
