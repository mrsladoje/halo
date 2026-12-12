"""Scoring of the post-hoc exact-prompt symmetry control (``ladder_mode_b``; NOT pre-registered): Mode B (``reasoning``)
on base, sft-v5g, f303, c303 and soup, seeds 42/43/44, each against base Mode B on identical items.

    HALO_FINAL_EVAL=1 python -m halo_sport.jobs.mode_b_report --linputs LIN --ladder-root DATA/final_sealed_eval/ladder \
        --mode-b-root DATA/final_sealed_eval/ladder_mode_b --merged DATA/final_sealed_eval/ladder_mode_b/merged \
        --report DATA/final_sealed_eval/report.json --out DATA/final_sealed_eval/ladder_mode_b/mode_b_report.json \
        --figure halo_sport/docs/phase4/figure1_r3_winnings.svg --final-sealed-run

Same statistics as ``final_report`` (fixed before unblinding, reused unchanged): seeds averaged per item first, a
missing choice stays in the denominator, 10,000-draw paired bootstrap over items / hands / spots / questions (seed
20261211), 95% percentile CI. Base seed 42 is the sealed ladder file (Control 2); base seeds 43/44 and every trained
file come from this control. The merged view is symlinks only: no raw file is copied or changed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from halo_sport.eval import sealed
from halo_sport.jobs import final_report as fr

MODELS = ("base", "sft-v5g", "f303", "c303", "soup")
SETS = ("r1", "r2", "ladder", "r3_s2_shared")


def merge(ladder_root: Path, mode_b_root: Path, merged: Path) -> dict:
    """``merged/<m>/fe/raw/<m>/``: symlinks to every Mode B file (and base's seed-42 Mode B files, f303's stage 1)."""
    made = {}
    for m in MODELS:
        d = merged / m / "fe" / "raw" / m
        d.mkdir(parents=True, exist_ok=True)
        srcs = sorted((mode_b_root / m / "fe" / "raw" / m).glob("*.seed*.jsonl"))
        if m == "base":
            srcs += [ladder_root / m / "fe" / "raw" / m / f"{s}.reasoning.seed42.jsonl" for s in SETS]
        if m == "f303":
            srcs += [ladder_root / m / "fe" / "raw" / m / "r3_s1.plain.seed42.jsonl"]
        for s in srcs:
            if not s.exists():
                raise FileNotFoundError(s)
            link = d / s.name
            if link.is_symlink() or link.exists():
                link.unlink()
            link.symlink_to(s.resolve())
        made[m] = sorted(p.name for p in d.iterdir())
    return made


def r2_per_item(items, raw: Path, mode: str) -> dict[str, dict[str, float]]:
    """Per hand, seed mean of free-choice skill and top-1 (a missing choice scores 0, in the denominator)."""
    from halo_sport import transfer_eval as te  # noqa: PLC0415
    from halo_sport.jobs.ladder_gate import texts_of  # noqa: PLC0415

    tx = texts_of(raw, "r2", mode)
    out = {}
    for it in items:
        truth = [te.OptionTruth(**t) for t in it["truth"]]
        sk, best = te.option_skill([t.ev for t in truth]), te.best_index(truth)
        fcs = [te.free_choice(t, len(truth)) for t in tx.get(it["id"], [])]
        out[it["id"]] = {"skill": float(np.mean([float(sk[c - 1]) if c is not None else 0.0 for c in fcs])),
                         "top1": float(np.mean([float(c is not None and c - 1 == best) for c in fcs]))}  # fmt: skip
    return out


def r2_extra(items, raw: Path, mode: str) -> dict:
    from halo_sport import transfer_eval as te  # noqa: PLC0415
    from halo_sport.eval import ladder_score as ls  # noqa: PLC0415
    from halo_sport.jobs.ladder_gate import texts_of  # noqa: PLC0415

    tx = texts_of(raw, "r2", mode)
    n = max(len(v) for v in tx.values())
    res = [te.evaluate_predictions(items, [tx[it["id"]][k] if k < len(tx.get(it["id"], [])) else "" for it in items])
           for k in range(n)]  # fmt: skip
    pbr = [x["p_break_reconstructed_acc_005"] for x in res if x.get("p_break_reconstructed_acc_005") is not None]
    return {"p_break_reconstructed_acc_005": round(float(np.mean(pbr)), 4) if pbr else None,
            "p_break_reconstructed_n": [x.get("p_break_reconstructed_n") for x in res],
            "coverage": ls.coverage(items, tx)}  # fmt: skip


def main(argv: list[str] | None = None) -> None:
    from halo_sport.eval import ladder_common as lc  # noqa: PLC0415
    from halo_sport.eval import ladder_r3 as r3  # noqa: PLC0415
    from halo_sport.eval import ladder_score as ls  # noqa: PLC0415
    from halo_sport.jobs import ladder_final as lf  # noqa: PLC0415

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--linputs", type=Path, required=True)
    ap.add_argument("--ladder-root", type=Path, required=True)
    ap.add_argument("--mode-b-root", type=Path, required=True)
    ap.add_argument("--merged", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--figure", type=Path, default=None)
    ap.add_argument(sealed.CLI_FLAG, dest="final_sealed_run", action="store_true")
    a = ap.parse_args(argv)
    if not sealed.final_run_allowed(a.final_sealed_run):
        raise sealed.SealedError("mode_b_report reads sealed outputs: pass --final-sealed-run with HALO_FINAL_EVAL=1")
    links = merge(a.ladder_root, a.mode_b_root, a.merged)
    lad = fr.ladder_scores(a.linputs, a.merged, MODELS)
    rd = {k: lc.read_sealed(a.linputs / lf.FILES[k], True) for k in ("r1", "r2", "ladder", "r3_questions")}
    w = r3.weights(rd["r3_questions"])
    eq = {it["spot"]: it["equity"] for it in rd["ladder"]}
    pm = lad["per_model"]
    r2pi = {m: r2_per_item(rd["r2"], a.merged / m / "fe" / "raw" / m, "reasoning") for m in MODELS}
    out: dict = {"control": "post-hoc exact-prompt symmetry control (Mode B / reasoning, seeds 42-44); not pre-registered",
                 "links": links, "per_model": {}, "vs_base_mode_b": {}}  # fmt: skip
    b = pm["base"]["reasoning"]
    for m in MODELS:
        r = pm[m]["reasoning"]
        raw = a.merged / m / "fe" / "raw" / m
        row = {"r1": fr.brief(r["r1"]), "r2": {k: r["r2_m10a"][k] for k in ("free_choice_skill", "free_choice_top1",
               "free_choice_missing", "strict_skill", "valid_rate")} | r2_extra(rd["r2"], raw, "reasoning"),
               "ladder": fr.brief(r["ladder"]), "r3_shared": fr.brief(r["r3_shared"]),
               "r3_shared_worse_action": r.get("r3_shared_worse_action")}  # fmt: skip
        # check: per-hand R2 means reproduce the registered aggregate
        for k, key in (("skill", "free_choice_skill"), ("top1", "free_choice_top1")):
            mine = float(np.mean([v[k] for v in r2pi[m].values()]))
            assert abs(mine - r["r2_m10a"][key]) < 6e-4, (m, key, mine, r["r2_m10a"][key])
        if m == "f303":
            row["r3_own"] = {mode: fr.brief(pm[m][mode]["r3_own"]) for mode in ("reasoning", "C")}
        out["per_model"][m] = row
        if m == "base":
            continue
        out["vs_base_mode_b"][m] = {
            "r1_top1": fr.cluster_paired(r["r1"]["per_item"], b["r1"]["per_item"]),
            "r2_free_choice_skill": fr.cluster_paired({k: v["skill"] for k, v in r2pi[m].items()},
                                                      {k: v["skill"] for k, v in r2pi["base"].items()}),
            "r2_free_choice_top1": fr.cluster_paired({k: v["top1"] for k, v in r2pi[m].items()},
                                                     {k: v["top1"] for k, v in r2pi["base"].items()}),
            "ladder_neg_abs_err": fr.cluster_paired({k: -abs(v - eq[k]) for k, v in r["ladder"]["per_spot"].items()},
                                                    {k: -abs(v - eq[k]) for k, v in b["ladder"]["per_spot"].items()}),
            "r3_skill": ls.r3_paired(r["r3_shared"], b["r3_shared"], w, r3.LEVELS, n_boot=fr.B),
        }  # fmt: skip
    f = pm["f303"]
    out["f303_own_vs_shared"] = {mode: ls.r3_paired(f[mode]["r3_own"], b["r3_shared"], w, r3.LEVELS, n_boot=fr.B)
                                 for mode in ("reasoning",)}  # fmt: skip
    # Figure 1, extended: the sealed Mode A lines unchanged, plus f303 Mode B / Mode C own answers and base Mode B
    rep = json.loads(a.report.read_text())["ladder"]["per_model"]
    money = {"f303 Mode A (own)": rep["f303"]["decision"]["r3_own"]["money"],
             "f303 Mode B (own)": f["reasoning"]["r3_own"]["money"],
             "f303 Mode C (own)": f["C"]["r3_own"]["money"],
             "base factored": rep["base"]["factored"]["r3_shared"]["money"],
             "base Mode B": b["r3_shared"]["money"]}  # fmt: skip
    out["figure1_money"] = money
    if a.figure:
        figure(money, a.figure)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps({"scored": list(out["per_model"])}))  # noqa: T201


def figure(money: dict, path: Path) -> None:
    levels = sorted(next(iter(money.values())), key=float)
    series = {k: [v[x]["winnings"] for x in levels] for k, v in money.items()}
    series["always answer (base candidates)"] = [money["base factored"][x]["always_answer"] for x in levels]
    vals = [v for s in series.values() for v in s] + [0.0]
    lo, hi = min(vals), max(vals)
    W, H, L, R, T, Bm = 700, 400, 70, 230, 48, 50
    sx = lambda i: L + i * (W - L - R) / max(1, len(levels) - 1)  # noqa: E731
    sy = lambda v: T + (hi - v) * (H - T - Bm) / max(1e-9, hi - lo)  # noqa: E731
    style = {"f303 Mode A (own)": ("#2a6fdb", ""), "f303 Mode B (own)": ("#2a6fdb", "6 3"),
             "f303 Mode C (own)": ("#2a6fdb", "2 3"), "base factored": ("#d1495b", ""),
             "base Mode B": ("#d1495b", "6 3"), "always answer (base candidates)": ("#8a8a8a", "")}  # fmt: skip
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="sans-serif" font-size="12">',
             f'<text x="{L}" y="22" font-size="14">R3 (exploratory): winnings per 300 sealed MMLU-Pro questions</text>',
             f'<line x1="{L}" x2="{W - R}" y1="{sy(0):.1f}" y2="{sy(0):.1f}" stroke="#bbb" stroke-dasharray="4 3"/>',
             f'<text x="{W - R + 6}" y="{sy(0) + 4:.1f}" fill="#777">never answer (0)</text>']  # fmt: skip
    first = next(iter(money.values()))
    for i, k in enumerate(levels):
        parts.append(f'<text x="{sx(i):.1f}" y="{H - Bm + 18}" text-anchor="middle">{first[k]["penalty"]:g}</text>')
    parts.append(f'<text x="{(L + W - R) / 2}" y="{H - 10}" text-anchor="middle">penalty for a wrong answer (reward 100)</text>')
    for v in np.linspace(lo, hi, 5):
        parts.append(f'<text x="{L - 6}" y="{sy(v) + 4:.1f}" text-anchor="end">{v:,.0f}</text>')
    ends = sorted(((sy(ys[-1]), n) for n, ys in series.items()))
    lab_y, prev = {}, -1e9
    for y, n in ends:  # keep end labels 13 px apart
        prev = max(y, prev + 13)
        lab_y[n] = prev
    for name, ys in series.items():
        col, dash = style[name]
        pts = " ".join(f"{sx(i):.1f},{sy(y):.1f}" for i, y in enumerate(ys))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.2"{da}/>')
        parts.append(f'<text x="{W - R + 6}" y="{lab_y[name] + 4:.1f}" fill="{col}">{name}</text>')
    parts.append(f'<text x="{L}" y="36" font-size="10" fill="#777">Mode B / Mode C lines: post-hoc control (Dec 12), '
                 'not pre-registered</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n")


if __name__ == "__main__":
    main()
