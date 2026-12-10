"""Phase 4 Step 3, Steps 5-6: Promotion Rule, P1 pair contrasts, H1-H4 and the Stop 2 tables (rlv3_design_v5g.md).

Per arm (checkpoint 60, vs the parent sft-v5g, paired on the same items, scene-clustered bootstrap):
  Promotion check = Gate 2 green (rho_below_base is the documented exception) + retention (no drop > 0.03 with the
  paired 95% CI excluding 0 on the kept suites) + paired dev skill diff >= -0.02 + verdict follow-edit > 0.60.
  Candidates: v3-full checkpoint-60 runs + soup-full. Promote the passing candidate with the highest pool_val total.
P1 contrast (v3-full minus v3-choice, same seed): per seed paired CIs; pooled = mean of the 3 per-seed means with a
two-level bootstrap (seeds, then scenes/items inside each seed); sign test over seeds (3/3 gives p = 0.25).
McNemar: exact, on per-item binary outcomes (copy_complete, dicex top-1 > 0.5), Holm over each family.

    python -m halo_sport.jobs.p4_stop2 --ev EV --cf-man .. --cf2-man .. --cf3-man .. --power .. \
        --parent "<spec>" --pv-items <poolval.jsonl> --pv-meta <pool_meta.jsonl> \
        --arm "f101=<spec>;kind=full;seed=101;log=<trainer log>" ... --out stop2.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from halo_sport.eval import schema_suite as ss
from halo_sport.eval import shared_prefix as sp
from halo_sport.jobs import rlv3_pv
from halo_sport.jobs.p4_parent_rule import _rows
from halo_sport.jobs.p4_pool_rule import DEV_FLOOR, DROP, VERDICT_MIN, _spec, extra, train_valid
from halo_sport.jobs.p4_stop1_table import PRD, boot_scene_paired, scene
from halo_sport.jobs.p4_v5g_table import model_row, paired_items

DELTA_EQ = 0.03
SEED = 20261211


def holm(ps: dict[str, float]) -> dict[str, float]:
    keys = sorted((k for k in ps if ps[k] is not None), key=lambda k: ps[k])
    m, out, run = len(keys), {}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (m - i) * ps[k]))
        out[k] = round(run, 5)
    return out


def mcnemar(a: dict, b: dict) -> float | None:
    keys = sorted(set(a) & set(b))
    if not keys:
        return None
    return ss.mcnemar_exact([float(b[k] > 0.5) for k in keys], [float(a[k] > 0.5) for k in keys]).get("p_exact")


def two_level(per_seed: list[dict[str, list[float]]], draws: int = 10000) -> dict:
    """per_seed: one dict cluster -> paired differences per seed. Pooled = mean of the per-seed means."""
    rng = np.random.default_rng(SEED)
    seeds = [[np.array(v, float) for v in d.values()] for d in per_seed]
    point = float(np.mean([np.concatenate(s).mean() for s in seeds]))
    bs = np.empty(draws)
    for t in range(draws):
        ms = []
        for j in rng.integers(0, len(seeds), len(seeds)):
            cl = seeds[j]
            pick = rng.integers(0, len(cl), len(cl))
            ms.append(np.concatenate([cl[i] for i in pick]).mean())
        bs[t] = np.mean(ms)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    signs = [np.concatenate(s).mean() for s in seeds]
    return {"delta": round(point, 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4),
            "per_seed": [round(float(x), 4) for x in signs], "sign_p": round(min(1.0, 2 * 0.5 ** len(signs)), 4)
            if all(x > 0 for x in signs) or all(x < 0 for x in signs) else 1.0}  # fmt: skip


def clusters(a: dict, b: dict) -> dict[str, list[float]]:
    out: dict = {}
    for k in sorted(set(a) & set(b)):
        out.setdefault(scene(k), []).append(float(a[k]) - float(b[k]))
    return out


def verdict_scenes(ev: Path, raw: Path) -> dict:
    items = _rows(ev / "s2" / "shared_prefix.jsonl")
    ps = sp.per_scene(items, sp.load_comps(raw))
    return {s: x["edit"] for s, x in ps.get("verdict", {}).items()}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for k in ("--ev", "--cf-man", "--cf2-man", "--cf3-man", "--power", "--pv-items", "--pv-meta", "--out"):
        ap.add_argument(k, type=Path, required=True)
    ap.add_argument("--parent", required=True)
    ap.add_argument("--arm", action="append", required=True)
    a = ap.parse_args(argv)
    kept = {s for s, v in json.loads(a.power.read_text())["suites"].items() if v["retention"] == "kept"}
    pv_items = {x["id"]: x for x in _rows(a.pv_items)}
    ps = _spec(a.parent)
    parent = model_row(ps, a, None) | extra(ps, a.ev)
    parent["_verdict"] = verdict_scenes(a.ev, ps["s2"])
    res: dict = {"rule": __doc__.split("\n\n")[1], "kept_suites": sorted(kept), "arms": {}}
    res["parent"] = {k: v for k, v in parent.items() if not k.startswith("_")}
    full: dict = {}
    for arg in a.arm:
        label, rest = arg.split("=", 1)
        parts = rest.split(";")
        spec = _spec(parts[0])
        opt = dict(x.split("=", 1) for x in parts[1:])
        row = model_row(spec, a, parent) | extra(spec, a.ev)
        if "s2" in spec:
            row["_verdict"] = verdict_scenes(a.ev, spec["s2"])
        if "pv" in spec:
            per = rlv3_pv.per_item(pv_items, spec["pv"], PRD)
            row["_pv"] = per
            row["pool_val"] = rlv3_pv.summary(per, list(pv_items))
        ret = {"copy5d": row.get("copy5d_vs_v5d"), "copy5e": row.get("copy5e_vs_v5d"),
               "proxy_dice_top1": row.get("dice_top1_vs_v5d")}  # fmt: skip
        if "_cf3" in row:
            ret["copy_fresh3"] = boot_scene_paired(row["_cf3"], parent["_cf3"])
        if "_cf2_copy_complete" in row:
            ret["copy_fresh2"] = row["cf2_vs_v5d"]["all:copy_complete"]
        if "_dicex" in row:
            ret["dicex_top1"] = paired_items(row["_dicex"], parent["_dicex"])
        fails = []
        for s, d in ret.items():
            if d is None:
                if s in kept:
                    fails.append(f"retention:{s}:missing")
                continue
            d["drop_fails"] = bool(d["delta"] < -DROP and d["hi"] < 0)
            d["decides"] = s in kept
            if d["decides"] and d["drop_fails"]:
                fails.append(f"retention:{s}")
        g2f = [f for f in row.get("gate2_fails", []) if f != "rho_below_base"]
        if row.get("gate2_green") is None or g2f:
            fails.append(f"gate2:{g2f}")
        dv = row.get("dev_skill_vs_v5d")
        if dv is None or dv["diff"] < DEV_FLOOR:
            fails.append(f"dev_skill:{dv}")
        if not (row.get("verdict_follow_edit") or 0) > VERDICT_MIN:
            fails.append(f"verdict:{row.get('verdict_follow_edit')}")
        mc = {"copy5d": mcnemar(row.get("_copy5d", {}), parent.get("_copy5d", {})),
              "copy5e": mcnemar(row.get("_copy5e", {}), parent.get("_copy5e", {})),
              "copy_fresh3": mcnemar(row.get("_cf3", {}), parent.get("_cf3", {})),
              "dicex_top1": mcnemar(row.get("_dicex", {}), parent.get("_dicex", {}))}  # fmt: skip
        out = {"kind": opt.get("kind"), "seed": opt.get("seed"), "promotion_pass": not fails, "fails": fails,
               "retention": ret, "mcnemar_vs_parent": {"p": mc, "holm": holm(mc)},
               "train_valid": train_valid(Path(opt["log"])) if opt.get("log") else None}  # fmt: skip
        res["arms"][label] = out | {k: v for k, v in row.items() if not k.startswith("_")}
        full[label] = row
    # P1 pair contrasts (v3-full minus v3-choice, same seed)
    pairs = []
    for lf, rf in full.items():
        if res["arms"][lf]["kind"] == "full":
            for lc, rc in full.items():
                if res["arms"][lc]["kind"] == "choice" and res["arms"][lc]["seed"] == res["arms"][lf]["seed"]:
                    pairs.append((res["arms"][lf]["seed"], lf, lc))
    metrics = {
        "dev_skill": lambda r: {g["id"]: g["skill"] for g in r["_grades"]},
        "verdict_follow_edit": lambda r: {f"{s}:v": v for s, v in r["_verdict"].items()},
        "copy5d": lambda r: r["_copy5d"], "copy5e": lambda r: r["_copy5e"], "copy_fresh3": lambda r: r["_cf3"],
        "proxy_dice_top1": lambda r: {k: v["top1"] for k, v in r["_dice"].items()},
        "dicex_top1": lambda r: r["_dicex"], "pool_val_total": lambda r: {k: v["total"] for k, v in r["_pv"].items()},
    }  # fmt: skip
    con: dict = {"pairs": [list(p) for p in pairs], "per_seed": {}, "pooled": {}, "mcnemar": {}}
    for m, f in metrics.items():
        per_seed = []
        for seed, lf, lc in pairs:
            try:
                cl = clusters(f(full[lf]), f(full[lc]))
            except KeyError:
                continue
            d = np.concatenate([np.array(v) for v in cl.values()])
            con["per_seed"].setdefault(m, {})[seed] = {"full": round(float(np.mean(list(f(full[lf]).values()))), 4),
                                                        "choice": round(float(np.mean(list(f(full[lc]).values()))), 4),
                                                        "delta": round(float(d.mean()), 4)}  # fmt: skip
            per_seed.append(cl)
        if per_seed:
            con["pooled"][m] = two_level(per_seed)
    for seed, lf, lc in pairs:
        for m in ("copy5d", "copy5e", "copy_fresh3", "dicex_top1"):
            con["mcnemar"][f"{m}:{seed}"] = mcnemar(metrics[m](full[lf]), metrics[m](full[lc]))
    con["mcnemar_holm"] = holm(con["mcnemar"])
    res["p1_contrast"] = con
    # full arms vs parent, pooled over seeds (H1)
    fl = [lf for _, lf, _ in pairs]
    h1 = two_level([clusters(metrics["dev_skill"](full[x]), metrics["dev_skill"](parent)) for x in fl]) if fl else None
    p = con["pooled"]
    hyp = {}
    hyp["H1"] = {"test": "v3-full dev skill - v5g, pooled over seeds", "result": h1,
                 "status": None if h1 is None else "consistent" if h1["lo"] > 0 else "not consistent" if h1["hi"] < 0
                 else "unclear"}  # fmt: skip
    d = p.get("dev_skill")
    hyp["H2"] = {"test": f"v3-full - v3-choice dev skill inside +/-{DELTA_EQ} (equivalence)", "result": d,
                 "status": None if d is None else "consistent" if -DELTA_EQ < d["lo"] and d["hi"] < DELTA_EQ
                 else "not consistent" if d["lo"] > DELTA_EQ or d["hi"] < -DELTA_EQ else "unclear"}  # fmt: skip
    v = p.get("verdict_follow_edit")
    hyp["H3"] = {"test": "v3-full verdict follow-edit > v3-choice (Pilot 778 is prior evidence against)", "result": v,
                 "status": None if v is None else "consistent" if v["lo"] > 0 else "not consistent" if v["hi"] < 0
                 else "unclear"}  # fmt: skip
    res["hypotheses"] = hyp
    # Promotion Rule
    cands = [k for k, v in res["arms"].items() if v["kind"] in ("full", "soup") and v["promotion_pass"]]
    cands = [k for k in cands if (res["arms"][k].get("pool_val") or {}).get("total") is not None]
    best = max(cands, key=lambda k: res["arms"][k]["pool_val"]["total"]) if cands else None
    res["promotion"] = {"candidates": {k: {"pass": v["promotion_pass"], "fails": v["fails"],
                                           "pool_val_total": (v.get("pool_val") or {}).get("total")}
                                       for k, v in res["arms"].items() if v["kind"] in ("full", "soup")},
                        "promoted": best, "fallback": None if best else "checkpoint-30 of v3-full, then v5g"}  # fmt: skip
    res["aims"] = {k: {"dev_skill": v.get("dev_skill"), "dev_aim_0.80": (v.get("dev_skill") or 0) >= 0.80,
                       "proxy_dice_top1": v.get("dice_top1"), "dice_aim_0.90": (v.get("dice_top1") or 0) >= 0.90}
                   for k, v in res["arms"].items()}  # fmt: skip
    a.out.write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(json.dumps({"promotion": res["promotion"], "hypotheses": {k: v["status"] for k, v in hyp.items()},
                      "pooled": p}, indent=1, default=float))  # fmt: skip


if __name__ == "__main__":
    main()
