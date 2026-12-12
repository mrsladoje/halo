"""Phase 4 Stop 1 side-by-side (development evidence only): sft-v5d, sft-v5f and RL pilot checkpoints on Gate 2 dev
skill (paired vs sft-v5d) and MMLU / IFEval drift, copy5d, copy5e, copy_fresh (paired by scene vs sft-v5d), proxy_dice,
shared-prefix verdict follow-edit and the model's own pool validation (PRD-weight total, choice part, valid).

A model spec: label=key:path[,key:path...] with keys g2 (a gate2 out dir), s2 (spike raw of pairs5d/copy5d/shared
prefix), c5e (copy5e raw), cf (copy_fresh raw), sp (spike suite raw), pv (pool-validation raw dir with poolval.seed*),
pvitems (the pv items jsonl), pvmeta (pool_meta.jsonl). The first model is the reference (sft-v5d).

    python -m halo_sport.jobs.p4_stop1_table --ev data/phase4/ev_p4b --out data/phase4/stop1/table.json \
        --model v5d=g2:...,s2:...,c5e:...,cf:...,sp:... --model s30=...
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from halo_sport import evaluate as core
from halo_sport.eval import schema_suite as ss
from halo_sport.eval import shared_prefix as sp
from halo_sport.jobs import rlv3_pv
from halo_sport.jobs.p4_parent_rule import _rows, dev_grades

PRD = np.array([0.45, 0.20, 0.13, 0.10, 0.08, 0.04])


def scene(item_id: str) -> str:
    return ":".join(item_id.split(":")[:2])


def boot_scene_paired(a: dict, b: dict, n: int = 10000, seed: int = 0) -> dict:
    """Mean of a - b over common items, 95% CI by resampling scenes (copy_fresh has 2 items per scene)."""
    ids = sorted(set(a) & set(b))
    by: dict = {}
    for i in ids:
        by.setdefault(scene(i), []).append(a[i] - b[i])
    groups = list(by.values())
    rng = np.random.default_rng(seed)
    sums, cnts = np.array([sum(g) for g in groups]), np.array([len(g) for g in groups])
    k = rng.integers(0, len(groups), size=(n, len(groups)))
    bs = sums[k].sum(1) / cnts[k].sum(1)
    return {"delta": round(float(sums.sum() / cnts.sum()), 4), "lo": round(float(np.percentile(bs, 2.5)), 4),
            "hi": round(float(np.percentile(bs, 97.5)), 4), "n": len(ids), "scenes": len(groups)}  # fmt: skip


def copy_items(suite: Path, raw: Path) -> dict:
    return {k: float(v["copy_complete"]) for k, v in ss.per_copy(suite, raw).items()}


def dice(ev: Path, raw: Path, tmp: Path) -> dict | None:
    out = tmp / f"dice_{abs(hash(str(raw)))}.json"
    r = subprocess.run([sys.executable, "-m", "halo_sport.jobs.dice_lenient", "--items", str(ev / "spike" / "e.jsonl"),
                        "--raw", str(raw), "--out", str(out)], capture_output=True, text=True)  # fmt: skip
    if r.returncode or not out.exists():
        return None
    d = json.loads(out.read_text())
    return {"top1": d["top1"], "top1_cost_critical": d.get("top1_cost_critical")}


def model_row(spec: dict, ev: Path, ref: dict | None, tmp: Path) -> dict:
    row: dict = {}
    if "g2" in spec:
        g2 = json.loads((spec["g2"] / "gate2_summary.json").read_text())
        ch = g2["verdict"]["checks"]
        rows = {x["id"]: x for x in _rows(ev / "gate2" / "dev_rows.jsonl")}
        grades = dev_grades(rows, spec["g2"] / "sft" / "dev.jsonl")
        row["_grades"] = grades
        row["dev_skill"] = round(float(np.mean([g["skill"] for g in grades])), 4)
        row["dev_top1"] = round(float(np.mean([g["top1"] for g in grades])), 4)
        row["gate2_green"] = all(v["pass"] for v in ch.values() if v.get("pass") is not None)
        row["gate2_fails"] = [k for k, v in ch.items() if v.get("pass") is False]
        row["mmlu_delta"] = ch["mmlu_delta"]["value"]
        row["ifeval_delta"] = ch["ifeval_delta"]["value"]
        row["valid_format"] = ch["valid_format"]["value"]
        if ref and "_grades" in ref:
            d = core.paired_skill_diff(grades, ref["_grades"], n_boot=10000)
            row["dev_skill_vs_ref"] = {"diff": round(d["diff"], 4), "ci95": [round(x, 4) for x in d["ci95"]]}
    for key, suite in (("s2", ev / "s2"), ("c5e", ev / "c5e"), ("cf", ev / "cf")):
        if key in spec:
            items = copy_items(suite, spec[key])
            row[f"_{key}"] = items
            name = {"s2": "copy5d", "c5e": "copy5e", "cf": "copy_fresh"}[key]
            row[name] = round(float(np.mean(list(items.values()))), 4)
            if ref and f"_{key}" in ref:
                row[f"{name}_vs_ref"] = boot_scene_paired(items, ref[f"_{key}"])
    if "cf" in spec:
        cp = ss.per_copy(ev / "cf", spec["cf"])
        man = {m["id"]: m for m in json.loads((ev.parent / "copy_fresh" / "manifest.json").read_text())["items_meta"]} \
            if (ev.parent / "copy_fresh" / "manifest.json").exists() else {}
        cells: dict = {}
        for k, v in cp.items():
            m = man.get(k, {})
            for c in (("permuted" if v["permuted"] else "honest"), ("scaled" if m.get("scale", 1) != 1 else "unscaled"),
                      ("desc" if m.get("descriptors") else "nodesc")):  # fmt: skip
                cells.setdefault(c, []).append(v["copy_complete"])
        row["copy_fresh_cells"] = {k: round(float(np.mean(v)), 3) for k, v in sorted(cells.items())}
    if "s2" in spec:
        spi = _rows(ev / "s2" / "shared_prefix.jsonl")
        r = sp.score(spi, sp.load_comps(spec["s2"]))
        row["verdict_follow_edit"] = r["verdict"]["follow_edit"]["mean"]
        row["pairs5d_both_correct"] = ss.score(ev / "s2", spec["s2"])["pairs5d"]["all"]["both_correct"]["mean"]
    if "sp" in spec:
        row["proxy_dice"] = dice(ev, spec["sp"], tmp)
    if "pv" in spec:
        items = {x["id"]: x for x in _rows(spec["pvitems"])}
        per = rlv3_pv.per_item(items, spec["pv"], PRD)
        meta = {m["id"]: m for m in _rows(spec["pvmeta"])} if "pvmeta" in spec else {}
        vals = list(per.values())
        row["pool_val"] = {"n": len(vals), "total_prd": round(float(np.mean([v["total"] for v in vals])), 4),
                           "choice": round(float(np.mean([v["parts"][0] for v in vals])), 4),
                           "top1": round(float(np.mean([v["top1"] for v in vals])), 4),
                           "valid": round(float(np.mean([v["valid"] for v in vals])), 4)}  # fmt: skip
        st = [per[i] for i in per if meta.get(i, {}).get("type") == "stakes"]
        if st:
            row["pool_val"]["stakes_total_prd"] = round(float(np.mean([v["total"] for v in st])), 4)
            row["pool_val"]["stakes_valid"] = round(float(np.mean([v["valid"] for v in st])), 4)
    return row


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ev", type=Path, required=True)
    ap.add_argument("--model", action="append", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    rows, ref = {}, None
    for m in a.model:
        label, spec = m.split("=", 1)
        spec = {k: Path(v) for k, v in (x.split(":", 1) for x in spec.split(","))}
        r = model_row(spec, a.ev, ref, a.out.parent)
        if ref is None:
            ref = r
        rows[label] = r
        print(label, json.dumps({k: v for k, v in r.items() if not k.startswith("_")}, default=float)[:1500], flush=True)  # noqa: T201
    a.out.write_text(json.dumps({k: {x: y for x, y in v.items() if not x.startswith("_")} for k, v in rows.items()},
                                indent=1, default=float) + "\n")  # fmt: skip


if __name__ == "__main__":
    main()
