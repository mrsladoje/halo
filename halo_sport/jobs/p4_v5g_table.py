"""Phase 4 sft-v5g report table (user targets of Dec 10): sft-v5d (reference), sft-v5f, sft-v5g mid (epoch 1) and
final (epoch 2) on Gate 2, dev skill (paired vs v5d), copy5d / copy5e / copy_fresh / copy_fresh2 (complete copy,
per-column copy and top-1 per cell; paired scene bootstrap and exact McNemar vs v5d), proxy_dice (fixed-field
stake_copy_all, top-1, cost-critical top-1; paired bootstrap and McNemar vs v5d), pairs5d, shared-prefix coherent and
verdict follow-edit, and the error split (p4_fail_taxonomy) on proxy_dice and copy_fresh2.

    python -m halo_sport.jobs.p4_v5g_table --ev data/phase4/ev_p4g --cf-man data/phase4/copy_fresh/manifest.json \
        --cf2-man data/phase4/copy_fresh2/manifest.json --out table.json \
        --model v5d=g2:..,s2:..,c5e:..,cf:..,cf2:..,sp:.. --model v5f=... --model v5g_mid=... --model v5g=...
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from halo_sport import evaluate as core
from halo_sport.eval import schema_suite as ss
from halo_sport.eval import shared_prefix as sp
from halo_sport.jobs import dice_lenient as dl
from halo_sport.jobs import p4_fail_taxonomy as tax
from halo_sport.jobs.p4_parent_rule import _rows, dev_grades
from halo_sport.jobs.p4_stop1_table import boot_scene_paired

TARGETS = {"gate2_green": True, "dev_skill": 0.760, "coherent": 1.00, "verdict_follow_edit": 0.85,
           "dice_stake_copy_all": 0.88, "dice_top1": 0.90, "dice_top1_cost_critical": 0.85,
           "cf_sp_complete": 0.70, "cf_sp_per_col": 0.90, "cf_sp_top1": 0.80,
           "cf2_sp_complete": 0.70, "cf2_sp_per_col": 0.90, "cf2_sp_top1": 0.80,
           "copy5d": 0.90, "copy5e": 0.80}  # fmt: skip


def cells(suite: Path, raw: Path, man: Path) -> tuple[dict, dict]:
    cp = ss.per_copy(suite, raw)
    meta = {m["id"]: m for m in json.loads(man.read_text())["items_meta"]}
    out: dict = {}
    for k, v in cp.items():
        m = meta[k]
        cell = f"{'permuted' if v['permuted'] else 'honest'}:{'scaled' if m['scale'] != 1.0 else 'unscaled'}"
        for c in (cell, "all"):
            out.setdefault(c, []).append(v)
    res = {c: {x: round(float(np.mean([v[x] for v in vs])), 4) for x in ("copy_complete", "copy_per_cell", "top1")}
           | {"n": len(vs)} for c, vs in sorted(out.items())}  # fmt: skip
    return res, cp


def dice_items(ev: Path, raw: Path) -> dict:
    items = {x["id"]: x for x in _rows(ev / "spike" / "e.jsonl")}
    per: dict = {}
    for f in sorted(raw.glob("e.seed*.jsonl")):
        for rec in _rows(f):
            if rec["id"] in items:
                per.setdefault(rec["id"], []).extend(dl.score_fixed(items[rec["id"]], t) for t in dl._answers(rec))
    out = {}
    for i, it in items.items():
        a = per.get(i, [])
        out[i] = {"top1": float(np.mean([x["top1"] for x in a])) if a else 0.0,
                  "stake_copy_all": float(np.mean([x["stake_copy_all"] for x in a])) if a else 0.0,
                  "crit": dl.cost_critical(it)}  # fmt: skip
    return out


def paired_items(a: dict, b: dict, seed: int = 20261210) -> dict:
    keys = sorted(set(a) & set(b))
    d = np.array([a[k] - b[k] for k in keys])
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, len(d), size=(10000, len(d)))].mean(axis=1)
    mc = ss.mcnemar_exact([float(b[k] > 0.5) for k in keys], [float(a[k] > 0.5) for k in keys])
    return {"delta": round(float(d.mean()), 4), "lo": round(float(np.percentile(bs, 2.5)), 4),
            "hi": round(float(np.percentile(bs, 97.5)), 4), "n": len(keys), "mcnemar_p": mc["p_exact"],
            "ref_only": mc["a_only"], "model_only": mc["b_only"]}  # fmt: skip


def mcnemar_items(a: dict, b: dict) -> dict:
    keys = sorted(set(a) & set(b))
    return ss.mcnemar_exact([float(b[k] > 0.5) for k in keys], [float(a[k] > 0.5) for k in keys])


def model_row(spec: dict, a, ref: dict | None) -> dict:
    ev = a.ev
    row: dict = {}
    if "g2" in spec:
        g2 = json.loads((spec["g2"] / "gate2_summary.json").read_text())
        ch = g2["verdict"]["checks"]
        rows = {x["id"]: x for x in _rows(ev / "gate2" / "dev_rows.jsonl")}
        grades = dev_grades(rows, spec["g2"] / "sft" / "dev.jsonl")
        row["_grades"] = grades
        row["dev_skill"] = round(float(np.mean([g["skill"] for g in grades])), 4)
        row["gate2_green"] = all(v["pass"] for v in ch.values() if v.get("pass") is not None)
        row["gate2_fails"] = [k for k, v in ch.items() if v.get("pass") is False]
        for k in ("mmlu_delta", "ifeval_delta", "leak_general", "leak_plain", "rho_near_engine", "valid_format"):
            row[k] = ch[k]["value"]
        if ref and "_grades" in ref:
            d = core.paired_skill_diff(grades, ref["_grades"], n_boot=10000)
            row["dev_skill_vs_v5d"] = {"diff": round(d["diff"], 4), "ci95": [round(x, 4) for x in d["ci95"]]}
    for key, suite, name in (("s2", ev / "s2", "copy5d"), ("c5e", ev / "c5e", "copy5e")):
        if key in spec:
            cp = ss.per_copy(suite, spec[key])
            items = {k: v["copy_complete"] for k, v in cp.items()}
            row[f"_{name}"] = items
            row[name] = round(float(np.mean(list(items.values()))), 4)
            if ref and f"_{name}" in ref:
                row[f"{name}_vs_v5d"] = boot_scene_paired(items, ref[f"_{name}"]) | {
                    "mcnemar": mcnemar_items(items, ref[f"_{name}"])}
    for key, suite, man in (("cf", ev / "cf", a.cf_man), ("cf2", ev / "cf2", a.cf2_man)):
        if key in spec:
            res, cp = cells(suite, spec[key], man)
            row[key] = res
            sp_ids = {k for k, v in cp.items() if v["permuted"]} & {
                m["id"] for m in json.loads(man.read_text())["items_meta"] if m["scale"] != 1.0}
            for x in ("copy_complete", "top1"):
                row[f"_{key}_{x}"] = {k: v[x] for k, v in cp.items()}
                row[f"_{key}_sp_{x}"] = {k: v[x] for k, v in cp.items() if k in sp_ids}
            if ref and f"_{key}_copy_complete" in ref:
                row[f"{key}_vs_v5d"] = {
                    f"{s.strip('_') or 'all'}:{x}": boot_scene_paired(row[f"_{key}{s}_{x}"], ref[f"_{key}{s}_{x}"])
                    | {"mcnemar": mcnemar_items(row[f"_{key}{s}_{x}"], ref[f"_{key}{s}_{x}"])}
                    for s in ("", "_sp") for x in ("copy_complete", "top1")}  # fmt: skip
            if key == "cf2":
                t = tax.run_copy(argparse.Namespace(suite=suite, raw=spec[key], meta=man, cells=None, show=0))
                row["cf2_error_split"] = {k: t[k] for k in ("answers", "wrong", "first_error_on_wrong",
                                                            "any_flag_all_answers", "copy_error_sources")}  # fmt: skip
    if "s2" in spec:
        spi = _rows(ev / "s2" / "shared_prefix.jsonl")
        r = sp.score(spi, sp.load_comps(spec["s2"]))
        row["coherent"] = r["coherent"]["follow_edit"]["mean"]
        row["verdict_follow_edit"] = r["verdict"]["follow_edit"]["mean"]
        row["ev_only_follow_edit"] = r["ev_only"]["follow_edit"]["mean"]
        row["pairs5d_both_correct"] = ss.score(ev / "s2", spec["s2"])["pairs5d"]["all"]["both_correct"]["mean"]
    if "sp" in spec:
        di = dice_items(ev, spec["sp"])
        row["_dice"] = di
        crit = [k for k, v in di.items() if v["crit"]]
        row["dice_top1"] = round(float(np.mean([v["top1"] for v in di.values()])), 4)
        row["dice_stake_copy_all"] = round(float(np.mean([v["stake_copy_all"] for v in di.values()])), 4)
        row["dice_top1_cost_critical"] = round(float(np.mean([di[k]["top1"] for k in crit])), 4)
        row["dice_n"], row["dice_cost_critical_n"] = len(di), len(crit)
        if ref and "_dice" in ref:
            for x in ("top1", "stake_copy_all"):
                row[f"dice_{x}_vs_v5d"] = paired_items({k: v[x] for k, v in di.items()},
                                                       {k: v[x] for k, v in ref["_dice"].items()})  # fmt: skip
            row["dice_top1_cost_critical_vs_v5d"] = paired_items({k: di[k]["top1"] for k in crit},
                                                                 {k: ref["_dice"][k]["top1"] for k in crit})  # fmt: skip
        t = tax.run_dice(argparse.Namespace(items=ev / "spike" / "e.jsonl", raw=spec["sp"], pattern="e.seed*.jsonl",
                                            show=0))  # fmt: skip
        row["dice_error_split"] = {k: t[k] for k in ("answers", "wrong", "first_error_on_wrong", "any_flag_all_answers",
                                                     "copy_error_sources")}  # fmt: skip
    # targets
    flat = {"gate2_green": row.get("gate2_green"), "dev_skill": row.get("dev_skill"), "coherent": row.get("coherent"),
            "verdict_follow_edit": row.get("verdict_follow_edit"), "dice_stake_copy_all": row.get("dice_stake_copy_all"),
            "dice_top1": row.get("dice_top1"), "dice_top1_cost_critical": row.get("dice_top1_cost_critical"),
            "copy5d": row.get("copy5d"), "copy5e": row.get("copy5e")}  # fmt: skip
    for key in ("cf", "cf2"):
        c = (row.get(key) or {}).get("permuted:scaled")
        if c:
            flat |= {f"{key}_sp_complete": c["copy_complete"], f"{key}_sp_per_col": c["copy_per_cell"],
                     f"{key}_sp_top1": c["top1"]}  # fmt: skip
    row["targets"] = {k: {"value": flat.get(k), "bar": b,
                          "pass": None if flat.get(k) is None else (flat[k] is b if isinstance(b, bool) else flat[k] >= b)}
                      for k, b in TARGETS.items()}  # fmt: skip
    return row


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ev", type=Path, required=True)
    ap.add_argument("--cf-man", type=Path, required=True)
    ap.add_argument("--cf2-man", type=Path, required=True)
    ap.add_argument("--model", action="append", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    rows, ref = {}, None
    for m in a.model:
        label, spec = m.split("=", 1)
        spec = {k: Path(v) for k, v in (x.split(":", 1) for x in spec.split(","))}
        r = model_row(spec, a, ref)
        if ref is None:
            ref = r
        rows[label] = r
        print(label, "targets", {k: (v["value"], v["pass"]) for k, v in r["targets"].items()}, flush=True)  # noqa: T201
    a.out.write_text(json.dumps({k: {x: y for x, y in v.items() if not x.startswith("_")} for k, v in rows.items()},
                                indent=1, default=float) + "\n")  # fmt: skip


if __name__ == "__main__":
    main()
