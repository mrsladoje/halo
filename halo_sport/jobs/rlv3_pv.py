"""Pool-validation readout for the RL v3 pilot (phase 4 Step 2): reward by part on the scene-disjoint pool validation
split, per model, from spike.py raw answers (``poolval.seed<k>.jsonl``) and the pv items.

Per model: answers, valid share, mean of each reward part over ALL answers (an invalid answer scores its parts as
``reward.score`` gives them), the mean total reward under the given weights, top-1 and skill. Rows are also split by
type (plain / stakes) and hint (stakes rows). A paired bootstrap over pv scenes gives the change of the total
against the first model (the parent).

    python -m halo_sport.jobs.rlv3_pv --items <pv>/poolval.jsonl --meta data/pool_v4/pool_meta.jsonl \
        --weights c p vc why arith audit --model parent=<dir> --model s30=<dir> ... [--out report.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from halo_sport import evaluate as core
from halo_sport.jobs.build_pool_v4 import PARTS, scene_key


def _rows(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def per_item(items: dict, raw_dir: Path, weights: np.ndarray) -> dict[str, dict]:
    """item id -> mean parts / total / top1 / skill / valid over all its answers (all seeds in raw_dir)."""
    acc: dict[str, list] = {}
    for f in sorted(raw_dir.glob("poolval.seed*.jsonl")):
        for a in _rows(f):
            it = items[a["id"]]
            for ans in a["answers"]:
                g = core.grade(it, ans["text"], ans.get("finish_reason"))
                parts = np.array([float(g[p]) for p in PARTS])
                acc.setdefault(a["id"], []).append((parts, float(parts @ weights), float(g["top1"]), g["skill"], float(g["valid"])))
    out = {}
    for i, xs in acc.items():
        out[i] = {"parts": np.mean([x[0] for x in xs], axis=0), "total": float(np.mean([x[1] for x in xs])),
                  "top1": float(np.mean([x[2] for x in xs])), "skill": float(np.mean([x[3] for x in xs])),
                  "valid": float(np.mean([x[4] for x in xs])), "n": len(xs)}  # fmt: skip
    return out


def summary(res: dict[str, dict], ids: list[str]) -> dict:
    ids = [i for i in ids if i in res]
    if not ids:
        return {"items": 0}
    return {"items": len(ids), "answers": int(sum(res[i]["n"] for i in ids)),
            "valid": round(float(np.mean([res[i]["valid"] for i in ids])), 4),
            "total": round(float(np.mean([res[i]["total"] for i in ids])), 4),
            "top1": round(float(np.mean([res[i]["top1"] for i in ids])), 4),
            "skill": round(float(np.mean([res[i]["skill"] for i in ids])), 4),
            **{p: round(float(np.mean([res[i]["parts"][k] for i in ids])), 4) for k, p in enumerate(PARTS)}}  # fmt: skip


def paired_ci(a: dict, b: dict, ids: list[str], draws: int = 10000, seed: int = 0) -> dict:
    """Mean total of b minus a, bootstrap over scenes (pairs share a scene, so they resample together)."""
    ids = [i for i in ids if i in a and i in b]
    by: dict[str, list[float]] = {}
    for i in ids:
        by.setdefault(scene_key(i), []).append(b[i]["total"] - a[i]["total"])
    keys = list(by)
    sums = np.array([sum(by[k]) for k in keys])
    cnts = np.array([len(by[k]) for k in keys])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), size=(draws, len(keys)))
    boots = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    return {"delta": round(float(sums.sum() / cnts.sum()), 4), "ci95": [round(float(x), 4) for x in np.percentile(boots, [2.5, 97.5])],
            "scenes": len(keys)}  # fmt: skip


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", type=Path, required=True)
    ap.add_argument("--meta", type=Path, required=True, help="pool_meta.jsonl (type, family, hint per row)")
    ap.add_argument("--weights", type=float, nargs=6, required=True)
    ap.add_argument("--model", action="append", required=True, help="label=<raw answers dir>")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    items = {r["id"]: r for r in _rows(a.items)}
    meta = {m["id"]: m for m in _rows(a.meta)}
    w = np.asarray(a.weights, dtype=float)
    ids = sorted(items)
    groups = {"all": ids, "plain": [i for i in ids if meta.get(i, {}).get("type") == "plain"],
              "stakes_hinted": [i for i in ids if meta.get(i, {}).get("type") == "stakes" and meta[i].get("hint")],
              "stakes_unhinted": [i for i in ids if meta.get(i, {}).get("type") == "stakes" and not meta[i].get("hint")]}
    res, rep = {}, {"weights": w.tolist(), "models": {}}
    for spec in a.model:
        lab, d = spec.split("=", 1)
        res[lab] = per_item(items, Path(d), w)
        rep["models"][lab] = {g: summary(res[lab], v) for g, v in groups.items()}
    first = a.model[0].split("=", 1)[0]
    rep["vs_" + first] = {lab: paired_ci(res[first], res[lab], ids) for lab in res if lab != first}
    for lab, m in rep["models"].items():
        s = m["all"]
        sys.stdout.write(f"{lab:10} n={s['items']} valid={s['valid']:.3f} total={s['total']:.4f} top1={s['top1']:.3f} "
                         f"skill={s['skill']:.3f} " + " ".join(f"{p}={s[p]:.3f}" for p in PARTS) +
                         f" | unhinted total={m['stakes_unhinted'].get('total', float('nan'))}\n")  # fmt: skip
    for lab, c in rep["vs_" + first].items():
        sys.stdout.write(f"{lab} - {first}: total {c['delta']:+.4f} {c['ci95']} ({c['scenes']} scenes)\n")
    if a.out:
        a.out.write_text(json.dumps(rep, indent=1) + "\n")


if __name__ == "__main__":
    main()
