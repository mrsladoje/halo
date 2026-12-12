"""Deterministic scoring of the single sealed final run (analysis_plan, Amendment 1): reads the raw completions of every
core and ladder job, scores them, and writes one JSON summary with every pre-registered comparison and its 95% CI.

    HALO_FINAL_EVAL=1 python -m halo_sport.jobs.final_report --inputs IN --linputs LIN \
        --core-root DATA/final_sealed_eval/final_eval --ladder-root DATA/final_sealed_eval/ladder \
        --specialist WORK/specialist_summary.json --out DATA/final_sealed_eval/report.json --final-sealed-run

Statistics (fixed before unblinding): paired bootstrap over clusters (M1 and M2: scene ``match:frame``; transfer and
ladder sets: the item / hand / question / pair / spot), B = 10,000, 95% percentile CI, two-sided bootstrap p; seeds
averaged per item first; a missing answer stays in the denominator (it scores as the registered miss). Exact McNemar
on per-item majority correctness. Holm within each registered family. P1: per training seed (B = 2,000, scenes) and
pooled two-level (seeds, then scenes; B = 10,000) with the scenes-only CI, TOST 90% CI against ±0.03.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np

from halo_sport.eval import sealed

B = 10_000
B_P1_SEED = 2_000
SEED = 20261211
DELTA_EQ = 0.03
TRAINED = ("sft-v5g", "f101", "f202", "f303", "c101", "c202", "c303", "soup", "na101")
P1_PAIRS = (("f101", "c101"), ("f202", "c202"), ("f303", "c303"))
PROMOTED = "f303"
LADDER_TRAINED = ("sft-v5g", "f303", "c303", "soup")


def scene(item_id: str) -> str:
    """The scene of an M1 / M2 item id (``match:frame[:c][:m]:seed[|layout]`` -> ``match:frame``)."""
    return ":".join(str(item_id).split("|")[0].split(":")[:2])


def ident(item_id: str) -> str:
    return str(item_id)


def _finite(x) -> bool:
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)


def cluster_paired(a: Mapping[str, float], b: Mapping[str, float], cluster: Callable[[str], str] = ident,
                   n_boot: int = B, seed: int = SEED, level: float = 0.95) -> dict:  # fmt: skip
    """mean(a - b) over shared items; clusters resampled with replacement (items of one cluster move together)."""
    keys = sorted(k for k in a if k in b and _finite(a[k]) and _finite(b[k]))
    if not keys:
        return {"diff": None, "lo": None, "hi": None, "p": None, "n": 0, "clusters": 0}
    cl: dict[str, list[float]] = {}
    for k in keys:
        cl.setdefault(cluster(k), []).append(float(a[k]) - float(b[k]))
    sums = np.array([sum(v) for v in cl.values()])
    cnts = np.array([len(v) for v in cl.values()], float)
    est = float(sums.sum() / cnts.sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sums), (n_boot, len(sums)))
    boots = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    q = (1 - level) / 2 * 100
    tail = min(float(np.mean(boots <= 0)), float(np.mean(boots >= 0)))
    return {"diff": round(est, 4), "lo": round(float(np.percentile(boots, q)), 4),
            "hi": round(float(np.percentile(boots, 100 - q)), 4), "p": round(min(1.0, max(2 * tail, 1 / n_boot)), 5),
            "n": len(keys), "clusters": len(sums)}  # fmt: skip


def holm(ps: Mapping[str, float | None]) -> dict[str, float | None]:
    keys = sorted((k for k in ps if _finite(ps[k])), key=lambda k: ps[k])
    out: dict[str, float | None] = dict.fromkeys(ps)
    run = 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (len(keys) - i) * float(ps[k])))
        out[k] = round(run, 5)
    return out


def mcnemar(a: Mapping[str, float], b: Mapping[str, float]) -> dict:
    """Exact two-sided McNemar on per-item majority correctness (value > 0.5)."""
    from math import comb  # noqa: PLC0415

    keys = sorted(k for k in a if k in b and _finite(a[k]) and _finite(b[k]))
    a_only = sum(1 for k in keys if a[k] > 0.5 >= b[k])
    b_only = sum(1 for k in keys if b[k] > 0.5 >= a[k])
    n = a_only + b_only
    p = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(a_only, b_only) + 1)) / 2**n)
    return {"a_only": a_only, "b_only": b_only, "p_exact": round(p, 6)}


def two_level(per_seed: Sequence[Mapping[str, list[float]]], draws: int = B, seed: int = SEED) -> dict:
    """Pooled Δ = mean of the per-seed means; level 1 resamples seeds, level 2 scenes inside each drawn seed (one draw
    for both arms: the differences are already paired). Also the scenes-only CI (all seeds kept) and the 90% CI."""
    rng = np.random.default_rng(seed)
    seeds = [[np.array(v, float) for v in d.values()] for d in per_seed if d]
    if not seeds:
        return {}
    means = [float(np.concatenate(s).mean()) for s in seeds]
    point = float(np.mean(means))

    def draw(cl):
        pick = rng.integers(0, len(cl), len(cl))
        return float(np.concatenate([cl[i] for i in pick]).mean())

    two = np.array([np.mean([draw(seeds[j]) for j in rng.integers(0, len(seeds), len(seeds))]) for _ in range(draws)])
    only = np.array([np.mean([draw(s) for s in seeds]) for _ in range(draws)])
    lo, hi = np.percentile(two, [2.5, 97.5])
    lo90, hi90 = np.percentile(two, [5, 95])
    slo, shi = np.percentile(only, [2.5, 97.5])
    tail = min(float(np.mean(two <= 0)), float(np.mean(two >= 0)))
    if lo > 0:
        verdict = "higher"
    elif hi < 0:
        verdict = "lower"
    elif lo90 >= -DELTA_EQ and hi90 <= DELTA_EQ:
        verdict = "equivalent"
    else:
        verdict = "inconclusive"
    return {"delta": round(point, 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4),
            "lo90": round(float(lo90), 4), "hi90": round(float(hi90), 4),
            "scenes_only_lo": round(float(slo), 4), "scenes_only_hi": round(float(shi), 4),
            "p_two_level": round(min(1.0, max(2 * tail, 1 / draws)), 5),
            "per_seed": [round(m, 4) for m in means], "sign_count_pos": sum(m > 0 for m in means),
            "n_seeds": len(means), "verdict": verdict, "equivalence_margin": DELTA_EQ}  # fmt: skip


def _get(d: Mapping | None, *path):
    cur = d
    for p in path:
        if not isinstance(cur, Mapping) or p not in cur:
            return None
        cur = cur[p]
    return cur


def _per_item(summary: Mapping, *path) -> dict[str, float] | None:
    v = _get(summary, *path)
    if not isinstance(v, Mapping):
        return None
    return {k: float(x) for k, x in v.items() if _finite(x)}


def _sub(per_item: Mapping | None, key: str) -> dict[str, float] | None:
    if not per_item:
        return None
    return {k: float(v[key]) for k, v in per_item.items() if isinstance(v, Mapping) and _finite(v.get(key))}


def brief(x):
    if isinstance(x, Mapping):
        return {k: brief(v) for k, v in x.items() if k not in ("per_item", "per_question", "per_spot", "trace")}
    return x


# ------------------------------------------------------------------------------------------------- core


CORE_METRICS = {  # name -> (summary path to per-item dict, cluster)
    "m1_skill": (("m1m2", "m1", "per_item", "skill"), scene),
    "m1_top1": (("m1m2", "m1", "per_item", "top1"), scene),
    "m1_brier_p": (("m1m2", "m1", "per_item", "brier_p"), scene),
    "m1_layout_skill": (("m1m2", "m1_layout", "per_item", "skill"), scene),
    "m1_plain_skill": (("m1m2", "m1_plain", "per_item", "skill"), scene),
    "m2_sq_err": (("m1m2", "m2", "per_item", "sq_err"), scene),
    "m3_skill": (("m3", "per_item", "skill"), ident),
    "m4_rho": (("m4", "per_item", "rho"), ident),
}


def core_scores(inputs: Path, core_root: Path, models: Sequence[str]) -> dict[str, dict]:
    from halo_sport.jobs import final_eval as fe  # noqa: PLC0415

    out = {}
    for m in models:
        raw = core_root / m / "fe" / "raw"
        if raw.exists():
            out[m] = fe.score_raw(inputs, raw, fe.MODELS[m], True)
    return out


def core_compare(scores: Mapping[str, Mapping], specialist: Mapping | None) -> dict:
    res: dict = {"vs_base": {}, "vs_sft": {}, "mcnemar_m1_top1_vs_base": {}}
    for metric, (path, cl) in CORE_METRICS.items():
        base = _per_item(scores.get("base", {}), *path)
        sft = _per_item(scores.get("sft-v5g", {}), *path)
        fam = {m: cluster_paired(_per_item(s, *path) or {}, base or {}, cl) for m, s in scores.items() if m != "base"}
        adj = holm({k: v["p"] for k, v in fam.items()})
        res["vs_base"][metric] = {k: v | {"p_holm": adj[k]} for k, v in fam.items()}
        res["vs_sft"][metric] = {m: cluster_paired(_per_item(s, *path) or {}, sft or {}, cl)
                                 for m, s in scores.items() if m not in ("base", "sft-v5g")}  # fmt: skip
    b1 = _per_item(scores.get("base", {}), "m1m2", "m1", "per_item", "top1") or {}
    for m, s in scores.items():
        if m != "base":
            res["mcnemar_m1_top1_vs_base"][m] = mcnemar(_per_item(s, "m1m2", "m1", "per_item", "top1") or {}, b1)
    # P1: per seed and pooled; Holm over the P1 family (M1 Δ skill, P3 secondary metrics with a per-pair CI)
    p1: dict = {"per_seed": {}, "pooled": {}}
    per_seed_cl = []
    for f, c in P1_PAIRS:
        a = _per_item(scores.get(f, {}), *CORE_METRICS["m1_skill"][0])
        b = _per_item(scores.get(c, {}), *CORE_METRICS["m1_skill"][0])
        if not a or not b:
            continue
        p1["per_seed"][f"{f}-{c}"] = cluster_paired(a, b, scene, n_boot=B_P1_SEED) | {
            "mcnemar_top1": mcnemar(_per_item(scores[f], *CORE_METRICS["m1_top1"][0]) or {},
                                    _per_item(scores[c], *CORE_METRICS["m1_top1"][0]) or {})}  # fmt: skip
        cl: dict[str, list[float]] = {}
        for k in sorted(set(a) & set(b)):
            cl.setdefault(scene(k), []).append(a[k] - b[k])
        per_seed_cl.append(cl)
    p1["pooled"] = two_level(per_seed_cl)
    p1["p3_side_by_side"] = {m: brief(_get(scores.get(m, {}), "p3")) for pr in P1_PAIRS for m in pr}
    p1["holm_family"] = holm({"m1_skill_pooled": _get(p1, "pooled", "p_two_level")})
    res["p1"] = p1
    # audit ablation: na101 vs f101 (same seed, audit weight 0)
    res["audit_ablation_na101_vs_f101"] = {
        metric: cluster_paired(_per_item(scores.get("na101", {}), *path) or {},
                               _per_item(scores.get("f101", {}), *path) or {}, cl)
        for metric, (path, cl) in CORE_METRICS.items()}  # fmt: skip
    res["audit_ablation_na101_vs_f101"]["p3"] = {m: brief(_get(scores.get(m, {}), "p3")) for m in ("na101", "f101")}
    # P2: each model vs the GBDT specialist (failure 4 check: |Δ skill| CI inside ±0.03 on M1)
    if specialist:
        spec_skill = _per_item(specialist, "m1", "per_item", "skill")
        spec_sq = _per_item(specialist, "m2", "per_item", "sq_err_p")
        p2 = {}
        for m, s in scores.items():
            d1 = cluster_paired(_per_item(s, *CORE_METRICS["m1_skill"][0]) or {}, spec_skill or {}, scene)
            d2 = cluster_paired(_per_item(s, *CORE_METRICS["m2_sq_err"][0]) or {}, spec_sq or {}, scene)
            inside = bool(d1["lo"] is not None and d1["lo"] >= -DELTA_EQ and d1["hi"] <= DELTA_EQ)
            p2[m] = {"m1_skill": d1 | {"failure4_ci_inside_0.03": inside}, "m2_sq_err": d2}
        res["p2_vs_specialist"] = p2
        res["specialist"] = brief(specialist)
    # M10a confirmatory (promoted vs base, factored): strict skill and p_break, Holm over 2; secondary per model
    m10: dict = {"per_model": {}, "confirmatory": {}}
    base_items = _get(scores.get("base", {}), "t_m10a", "per_item") or {}
    for m, s in scores.items():
        it = _get(s, "t_m10a", "per_item") or {}
        row = {"summary": brief(_get(s, "t_m10a")), "pairs": brief(_get(s, "t_m10a_pairs"))}
        if m != "base":
            for key in ("skill", "free_choice_skill", "p_break_hit", "valid"):
                row[f"vs_base_{key}"] = cluster_paired(_sub(it, key) or {}, _sub(base_items, key) or {})
        m10["per_model"][m] = row
    if PROMOTED in scores:
        it = _get(scores[PROMOTED], "t_m10a", "per_item") or {}
        conf = {"strict_skill": cluster_paired(_sub(it, "skill") or {}, _sub(base_items, "skill") or {}),
                "p_break_acc_005": cluster_paired(_sub(it, "p_break_hit") or {}, _sub(base_items, "p_break_hit") or {})}  # fmt: skip
        adj = holm({k: v["p"] for k, v in conf.items()})
        conf = {k: v | {"p_holm": adj[k], "above_base": bool(v["lo"] is not None and v["lo"] > 0)} for k, v in conf.items()}
        conf["failure5_holds"] = not (conf["strict_skill"]["above_base"] and conf["p_break_acc_005"]["above_base"])
        m10["confirmatory"] = conf
    res["m10a"] = m10
    # Tier C (descriptive) M5, M8; M6 general; per-model brief tables
    res["tier_c"] = {m: {"m5": brief(_get(s, "t_m5")), "m5_twins": brief(_get(s, "t_m5_pairs")),
                         "m8": brief(_get(s, "t_m8"))} for m, s in scores.items()}  # fmt: skip
    res["m6"] = {m: brief(_get(s, "m6")) for m, s in scores.items()}
    return res


# ------------------------------------------------------------------------------------------------- ladder


def ladder_scores(linputs: Path, ladder_root: Path, models: Sequence[str]) -> dict:
    from halo_sport import transfer_eval as te  # noqa: PLC0415
    from halo_sport.eval import ladder_common as lc  # noqa: PLC0415
    from halo_sport.eval import ladder_poker as lp  # noqa: PLC0415
    from halo_sport.eval import ladder_r3 as r3  # noqa: PLC0415
    from halo_sport.eval import ladder_score as ls  # noqa: PLC0415
    from halo_sport.eval import shared_prefix  # noqa: PLC0415
    from halo_sport.jobs import ladder_final as lf  # noqa: PLC0415
    from halo_sport.jobs.ladder_gate import letters, texts_of  # noqa: PLC0415

    rd = {k: lc.read_sealed(linputs / v, True) for k, v in lf.FILES.items() if (linputs / v).exists()}
    qs = rd["r3_questions"]
    w = r3.weights(qs)
    shared = rd["r3_s2_shared"]
    out: dict = {"per_model": {}, "n": {k: len(v) for k, v in rd.items()}}
    for m in models:
        raw = ladder_root / m / "fe" / "raw" / m
        if not raw.exists():
            continue
        modes = sorted({f.name.split(".")[1] for f in raw.glob("*.seed*.jsonl")})
        row: dict = {"modes": modes, "times": json.loads((raw / "times.json").read_text()) if (raw / "times.json").exists() else None}
        row["r3_stage1"] = ls.stage1_accuracy(qs, texts_of(raw, "r3_s1", "plain"), w)
        for mode in modes:
            if mode == "plain":
                continue
            r: dict = {}
            tx = texts_of(raw, "r3_s2_shared", mode)
            if tx:
                r["r3_shared"] = ls.r3_score(shared, tx, w)
                r["r3_shared_worse_action"] = {k: v for k, v in ls.r3_score(shared, tx, w, missing="worse").items()
                                               if k in ("skill", "commit_rate")}  # fmt: skip
            tx = texts_of(raw, "r1", mode)
            if tx:
                r["r1"] = ls.r1_score(rd["r1"], tx)
            tx = texts_of(raw, "ladder", mode)
            if tx:
                r["ladder"] = ls.ladder_score(rd["ladder"], tx, lp.LEVELS)
            tx = texts_of(raw, "r2", mode)
            if tx:
                n = max(len(v) for v in tx.values())
                res = [te.evaluate_predictions(rd["r2"], [tx.get(it["id"], [""] * n)[k] if k < len(tx.get(it["id"], []))
                                                          else "" for it in rd["r2"]]) for k in range(n)]  # fmt: skip
                keys = ("valid_rate", "valid_rate_no_echo_rule", "echo_stripped_answers", "strict_skill",
                        "free_choice_skill", "free_choice_top1", "p_break_pos_evs_acc_005", "free_choice_missing")  # fmt: skip
                r["r2_m10a"] = {k: round(float(np.mean([x[k] for x in res if x[k] is not None])), 4) for k in keys}
                pi: dict[str, list[float]] = {}
                for x in res:
                    for rec in x["per_item"]:
                        pi.setdefault(rec["id"], []).append(rec["strict_skill"])
                r["r2_m10a"]["per_item_strict"] = {k: float(np.mean(v)) for k, v in pi.items()}
            tx = texts_of(raw, "prefix", mode)
            if tx:
                r["prefix"] = shared_prefix.score(rd["prefix"], tx)
            tx = texts_of(raw, "r3_s2_own", mode)
            if tx:
                own = r3.stage2_items(qs, letters(raw / "r3_s1.plain.seed42.jsonl", qs), "own")
                r["r3_own"] = ls.r3_score(own, tx, w)
                r["r3_own"]["agreement_with_shared"] = round(float(np.mean(
                    [a["candidate"] == b["candidate"] for a, b in zip(own, shared, strict=True)])), 4)  # fmt: skip
            row[mode] = r
        out["per_model"][m] = row
    # comparisons against base (factored) on identical items
    base = out["per_model"].get("base", {})
    cmp: dict = {}
    for m, row in out["per_model"].items():
        for mode in row["modes"]:
            if mode == "plain" or (m == "base" and mode == "factored"):
                continue
            r = row.get(mode, {})
            c: dict = {}
            if "r3_shared" in r and "r3_shared" in base.get("factored", {}):
                c["r3_skill_vs_base_factored"] = ls.r3_paired(r["r3_shared"], base["factored"]["r3_shared"], w, r3.LEVELS, n_boot=B)
            if "r1" in r and "r1" in base.get("factored", {}):
                c["r1_top1_vs_base_factored"] = cluster_paired(r["r1"]["per_item"], base["factored"]["r1"]["per_item"])
            if "ladder" in r and "ladder" in base.get("factored", {}):
                eq = {it["spot"]: it["equity"] for it in rd["ladder"]}
                ea = {k: -abs(v - eq[k]) for k, v in r["ladder"]["per_spot"].items()}
                eb = {k: -abs(v - eq[k]) for k, v in base["factored"]["ladder"]["per_spot"].items()}
                c["ladder_neg_abs_err_vs_base_factored"] = cluster_paired(ea, eb)
            if "r2_m10a" in r and "r2_m10a" in base.get("C", {}) and mode == "C":
                c["r2_mode_c_strict_vs_base_C"] = cluster_paired(r["r2_m10a"]["per_item_strict"],
                                                                 base["C"]["r2_m10a"]["per_item_strict"])  # fmt: skip
            if mode == "C" and "r3_shared" in r and "r3_shared" in base.get("C", {}):
                c["r3_skill_vs_base_C"] = ls.r3_paired(r["r3_shared"], base["C"]["r3_shared"], w, r3.LEVELS, n_boot=B)
            cmp[f"{m}.{mode}"] = c
        if m != "base" and "r3_stage1" in row and "r3_stage1" in base:
            d = cluster_paired(row["r3_stage1"]["per_question"], base["r3_stage1"]["per_question"], level=0.90)
            cmp[f"{m}.stage1_vs_base_90ci"] = d | {"equivalent_within_0.03": bool(
                d["lo"] is not None and d["lo"] >= -0.03 and d["hi"] <= 0.03)}  # fmt: skip
    # Mode A vs Mode C within each model, and the v3-full vs v3-choice contrast on the ladder (seed 303)
    for m, row in out["per_model"].items():
        a_mode = "factored" if m == "base" else "decision"
        if "r3_shared" in row.get(a_mode, {}) and "r3_shared" in row.get("C", {}):
            cmp[f"{m}.C_vs_{a_mode}_r3"] = ls.r3_paired(row["C"]["r3_shared"], row[a_mode]["r3_shared"], w, r3.LEVELS, n_boot=B)
    for mode in ("decision", "C"):
        f, c = out["per_model"].get("f303", {}).get(mode, {}), out["per_model"].get("c303", {}).get(mode, {})
        if "r3_shared" in f and "r3_shared" in c:
            cmp[f"f303_vs_c303.{mode}.r3"] = ls.r3_paired(f["r3_shared"], c["r3_shared"], w, r3.LEVELS, n_boot=B)
        if "prefix" in f and "prefix" in c:
            cmp[f"f303_vs_c303.{mode}.prefix"] = {"f303": brief(f["prefix"]), "c303": brief(c["prefix"])}
    out["compare"] = cmp
    return out


# ------------------------------------------------------------------------------------------------- figure 1


def figure1_svg(money_f: Mapping, money_b: Mapping, path: Path, title: str) -> None:
    """Winnings per 300 questions at each penalty: promoted model (own answers) vs base (its answers), always answer."""
    levels = sorted(money_f, key=float)
    series = {"f303 (own answers)": [money_f[k]["winnings"] for k in levels],
              "base Gemma 4": [money_b[k]["winnings"] for k in levels],
              "always answer": [money_b[k]["always_answer"] for k in levels]}  # fmt: skip
    vals = [v for s in series.values() for v in s] + [0.0]
    lo, hi = min(vals), max(vals)
    W, H, L, R, T, Bm = 640, 380, 70, 170, 40, 50
    sx = lambda i: L + i * (W - L - R) / max(1, len(levels) - 1)  # noqa: E731
    sy = lambda v: T + (hi - v) * (H - T - Bm) / max(1e-9, hi - lo)  # noqa: E731
    colors = ["#2a6fdb", "#d1495b", "#8a8a8a"]
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="sans-serif" font-size="12">',
             f'<text x="{L}" y="22" font-size="14">{title}</text>',
             f'<line x1="{L}" x2="{W - R}" y1="{sy(0):.1f}" y2="{sy(0):.1f}" stroke="#bbb" stroke-dasharray="4 3"/>',
             f'<text x="{W - R + 6}" y="{sy(0) + 4:.1f}" fill="#777">never answer (0)</text>']  # fmt: skip
    for i, k in enumerate(levels):
        pen = money_f[k]["penalty"]
        parts.append(f'<text x="{sx(i):.1f}" y="{H - Bm + 18}" text-anchor="middle">{pen:g}</text>')
    parts.append(f'<text x="{(L + W - R) / 2}" y="{H - 10}" text-anchor="middle">penalty for a wrong answer (reward 100)</text>')
    for v in np.linspace(lo, hi, 5):
        parts.append(f'<text x="{L - 6}" y="{sy(v) + 4:.1f}" text-anchor="end">{v:,.0f}</text>')
    for (name, ys), col in zip(series.items(), colors, strict=True):
        pts = " ".join(f"{sx(i):.1f},{sy(y):.1f}" for i, y in enumerate(ys))
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.2"/>')
        parts.append(f'<text x="{W - R + 6}" y="{sy(ys[-1]) + 4:.1f}" fill="{col}">{name}</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--linputs", type=Path, required=True)
    ap.add_argument("--core-root", type=Path, required=True)
    ap.add_argument("--ladder-root", type=Path, required=True)
    ap.add_argument("--specialist", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--figure", type=Path, default=None)
    ap.add_argument(sealed.CLI_FLAG, dest="final_sealed_run", action="store_true")
    a = ap.parse_args(argv)
    if not sealed.final_run_allowed(a.final_sealed_run):
        raise sealed.SealedError("final_report reads sealed outputs: pass --final-sealed-run with HALO_FINAL_EVAL=1")
    scores = core_scores(a.inputs, a.core_root, ("base", *TRAINED))
    spec = json.loads(a.specialist.read_text()) if a.specialist and a.specialist.exists() else None
    rep = {"models_scored_core": sorted(scores), "core_summaries": {m: brief(s) for m, s in scores.items()},
           "core": core_compare(scores, spec)}  # fmt: skip
    lad = ladder_scores(a.linputs, a.ladder_root, ("base", *LADDER_TRAINED))
    rep["ladder"] = {"n": lad["n"], "compare": lad["compare"],
                     "per_model": {m: brief(r) for m, r in lad["per_model"].items()}}  # fmt: skip
    if a.figure:
        f = _get(lad, "per_model", PROMOTED, "decision", "r3_own", "money")
        b = _get(lad, "per_model", "base", "factored", "r3_shared", "money")
        if f and b:
            figure1_svg(f, b, a.figure, "R3 (exploratory): winnings per 300 sealed MMLU-Pro questions")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=1, default=float) + "\n")
    print(json.dumps({"core_models": sorted(scores), "ladder_models": sorted(lad["per_model"])}))  # noqa: T201


if __name__ == "__main__":
    main()
