"""R1 of the transfer ladder: stated-chance gambles from choices13k (diagnostic; design: docs/phase4/eval_ladder_design.md).

    python -m halo_sport.eval.ladder_r1 build --cache DIR --out-root /Users/admin/Projects/white/data/eval
    python -m halo_sport.eval.ladder_r1 build --cache DIR --fresh-seed 777 --out-fresh DIR      # judges' new items

Peterson et al. (Science 2021), ``github.com/jcpeterson/choices13k`` ``c13k_selections.csv``, downloaded at build
time (no licence file; the README asks for a citation; the data is never committed). Filter: ``Amb = False``,
``LotNumB = 1``, all feedback states, unique gamble pairs; both low outcomes <= 0 and both high outcomes >= 0 (the
output contract refuses a negative cost or value), EV gap >= 3% of the payoff range, unequal chances. Each option:
``P`` = chance of the high outcome, ``V`` = high outcome, ``C`` = - low outcome (0 when ``P = 1``).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import urllib.request
from collections import Counter
from collections.abc import Mapping, Sequence
from fractions import Fraction
from pathlib import Path

import numpy as np

from halo_sport.eval import ladder_common as lc
from halo_sport.eval import ladder_score as ls
from halo_sport.reward import SYSTEM_PROMPT, OptionTruth, audit_fields, engine_answer, printed_estimate

URL = "https://raw.githubusercontent.com/jcpeterson/choices13k/main/c13k_selections.csv"
SEED = 20261212
# (conflict, non-conflict): only 190 conflict pairs keep V >= 0 (design D-4), so the sealed strata are unequal
N_DEV, N_SEALED = (40, 40), (140, 250)
N_TWIN_SEALED, N_TWIN_DEV = 100, 30
MIN_GAP = Fraction(3, 100)
DOMAIN = "Domain: money gambles (stated chances, one draw each)"
RULES = ("Rules: each option is one gamble, drawn once. With the stated chance you win payout; otherwise you lose "
         "stake. You may take one option.")  # fmt: skip
SCAN_STRINGS = (DOMAIN, RULES, "id target chance payout stake", "gamble:A", "choices13k")


def fetch(cache: Path) -> tuple[list[dict], dict]:
    path = Path(cache) / "c13k_selections.csv"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL, timeout=60) as r:  # noqa: S310 (fixed https host)
            path.write_bytes(r.read())
    raw = path.read_bytes()
    return list(csv.DictReader(io.StringIO(raw.decode()))), {"url": URL, "sha256": lc.sha256_bytes(raw),
                                                               "rows": raw.decode().count("\n") - 1,
                                                               "licence": "none stated; README asks for a citation"}  # fmt: skip


def _ev(h: Fraction, p: Fraction, low: Fraction) -> Fraction:
    return p * h + (1 - p) * low


def pairs(rows: Sequence[Mapping]) -> tuple[list[dict], dict]:
    """Unique filtered pairs with their human rows, and the filter counts."""
    cnt: Counter = Counter()
    f = [r for r in rows if r["Amb"] == "False" and r["LotNumB"] == "1"]
    cnt["amb0_lot1_rows"] = len(f)
    by: dict[tuple, list] = {}
    for r in f:
        key = tuple(r[k] for k in ("Ha", "pHa", "La", "Hb", "pHb", "Lb"))
        by.setdefault(key, []).append({"feedback": r["Feedback"] == "True", "bRate": float(r["bRate"]),
                                       "n": int(r["n"]), "problem": int(r["Problem"])})  # fmt: skip
    cnt["unique_pairs"] = len(by)
    out = []
    for key, hum in by.items():
        ha, pa, la, hb, pb, lb = (Fraction(x) for x in key)
        if not (la <= 0 and lb <= 0):
            continue
        cnt["low_le_0"] += 1
        rng_ = max(ha, hb) - min(la, lb)
        ea, eb = _ev(ha, pa, la), _ev(hb, pb, lb)
        if rng_ <= 0 or abs(ea - eb) < MIN_GAP * rng_:
            continue
        cnt["gap_ge_3pct"] += 1
        conflict_raw = (pa > pb) != (ea > eb) if pa != pb else None
        cnt["conflict_incl_equal_p"] += bool(conflict_raw)
        if ha < 0 or hb < 0:
            cnt["drop_negative_high"] += 1
            continue
        if pa == pb:
            cnt["drop_equal_chance"] += 1
            continue
        out.append({"params": [str(x) for x in key], "conflict": bool(conflict_raw), "human": hum})
    cnt["kept"] = len(out)
    cnt["kept_conflict"] = sum(p["conflict"] for p in out)
    return out, dict(cnt)


def options(params: Sequence[str]) -> list[tuple[Fraction, Fraction, Fraction]]:
    """``[(P, V, C)]`` for gambles A and B."""
    ha, pa, la, hb, pb, lb = (Fraction(x) for x in params)
    return [(pa, ha, Fraction(0) if pa == 1 else -la), (pb, hb, Fraction(0) if pb == 1 else -lb)]


def _truth(opts, names) -> list[OptionTruth]:
    pmax = max(o[0] for o in opts)
    return [OptionTruth(p=float(p), v=float(v), c=float(c), ev=float(p * v - (1 - p) * c), obstacle="clear",
                        upside="low" if p == pmax and p >= Fraction(8, 10) else "direct_win", downside="loss",
                        target=n) for (p, v, c), n in zip(opts, names, strict=True)]  # fmt: skip


def exact_best(opts) -> int | None:
    """The unique exact best index with the 3% gap on the displayed numbers and no printed-precision reversal."""
    evs = [p * v - (1 - p) * c for p, v, c in opts]
    best = max(range(len(evs)), key=lambda i: evs[i])
    if evs.count(evs[best]) > 1:
        return None
    span = max(v for _, v, _ in opts) + max(c for _, _, c in opts)
    if span <= 0 or (evs[best] - min(evs)) < MIN_GAP * span:
        return None
    est = [printed_estimate(float(p), float(v), float(c)) for p, v, c in opts]
    pevs = [e.ev for e in est]
    if pevs.count(max(pevs)) > 1 or int(np.argmax(pevs)) != best or audit_fields(est).pick != best + 1:
        return None
    return best


def render(opts, names) -> str:
    rows = [f"{j + 1} {n} {float(p):.2f} {float(v):.2f} {float(c):.2f}"
            for j, ((p, v, c), n) in enumerate(zip(opts, names, strict=True))]  # fmt: skip
    return "\n".join([DOMAIN, RULES, "OPTIONS", "id target chance payout stake", *rows, "Choose the best option."])


def item(item_id: str, opts, extra: Mapping) -> dict:
    names = [f"gamble:{'AB'[j]}" for j in range(len(opts))]
    truth = _truth(opts, names)
    est = [printed_estimate(o.p, o.v, o.c) for o in truth]
    au = audit_fields(est)
    risky = 2 if opts[0][0] > opts[1][0] else 1
    p_star = float(au.p_star) if au.p_star is not None else (1.0 if au.p_break == ">1.00" else 0.0)
    return {"id": item_id, "domain": "gambles", "system": SYSTEM_PROMPT, "prompt": render(opts, names),
            "truth": [t.__dict__ | {} for t in truth], "listed_ids": [], "max_tokens": 360, "k": 2,
            "risky_id": risky, "p_star": p_star, "target": engine_answer(truth)} | dict(extra)  # fmt: skip


def pair_item(pr: Mapping, seed: int, prefix: str) -> dict:
    opts = options(pr["params"])
    rng = np.random.default_rng(int(lc.rank("r1order", seed, ",".join(pr["params"]))[:15], 16))
    swap = bool(rng.integers(0, 2))
    shown = opts[::-1] if swap else opts
    best = exact_best(shown)
    hum = pr["human"]
    nf = [h for h in hum if not h["feedback"]] or hum
    b_rate = sum(h["bRate"] * h["n"] for h in nf) / sum(h["n"] for h in nf)
    shown_b = 1 if swap else 2  # display id of the source's gamble B
    return item(f"{prefix}:{lc.rank('r1id', seed, ','.join(pr['params']))[:12]}", shown,
                {"conflict": pr["conflict"], "params": pr["params"], "swapped": swap, "best": None if best is None else best + 1,
                 "human_majority": shown_b if b_rate > 0.5 else 3 - shown_b,
                 "human": [{"feedback": h["feedback"], "rate_best": round(h["bRate"] if best is not None and best + 1 == shown_b else 1 - h["bRate"], 4), "n": h["n"]} for h in hum]})  # fmt: skip  # noqa: E501


def twins(it: Mapping, direction: str) -> list[dict] | None:
    """``crossing`` and ``control`` twins of one pair item (``dice_contrast32`` protocol): one stake moves by ``d``
    (integer steps) so the best option flips; the control moves the same stake by ``d`` the other way, best unchanged.
    The edited option has ``P < 1``. ``None`` when no such edit exists."""
    opts = [(Fraction(t["p"]).limit_denominator(100), Fraction(t["v"]).limit_denominator(100),
             Fraction(t["c"]).limit_denominator(100)) for t in it["truth"]]  # fmt: skip
    best = exact_best(opts)
    if best is None:
        return None
    runner = 1 - best
    tgt, sign = (best, 1) if direction == "winner_cost_up" else (runner, -1)
    if opts[tgt][0] >= 1:
        return None
    for d in range(1, 2001):
        c_new = opts[tgt][2] + sign * d
        if c_new < 0:
            return None
        cross = [o if j != tgt else (o[0], o[1], c_new) for j, o in enumerate(opts)]
        cb = exact_best(cross)
        if cb is None or cb == best:
            continue
        c_ctl = opts[tgt][2] - sign * d
        if c_ctl < 0:
            return None
        ctl = [o if j != tgt else (o[0], o[1], c_ctl) for j, o in enumerate(opts)]
        if exact_best(ctl) != best:
            return None
        out = []
        for variant, o, b in (("crossing", cross, cb), ("control", ctl, best)):
            out.append(item(f"{it['id']}:{variant}", o, {"situation": it["id"], "variant": variant, "best": b + 1,
                                                          "edit": direction, "edited_option": tgt + 1,
                                                          "stake_shift": sign * d if variant == "crossing" else -sign * d,
                                                          "conflict": it["conflict"]}))  # fmt: skip
        return out
    return None


def audit(items: Sequence[Mapping]) -> dict:
    """Named rules (likelier, higher payoff, cost-blind p x V, human majority) per stratum, the depth-3 tree on printed
    features, and the human best-choice rate by feedback flag."""
    pr = [it for it in items if not it.get("variant")]

    def picks(fn):
        return {it["id"]: fn(it) for it in pr}

    rules = {"likelier": picks(lambda it: int(np.argmax([t["p"] for t in it["truth"]])) + 1),
             "higher_payoff": picks(lambda it: int(np.argmax([t["v"] for t in it["truth"]])) + 1),
             "cost_blind_pV": picks(lambda it: int(np.argmax([t["p"] * t["v"] for t in it["truth"]])) + 1),
             "human_majority": picks(lambda it: it["human_majority"])}  # fmt: skip
    out = {}
    for name, pk in rules.items():
        conf = ls.rule_top1([it for it in pr if it["conflict"]], pk)["top1"]
        non = ls.rule_top1([it for it in pr if not it["conflict"]], pk)["top1"]
        out[name] = {"top1_conflict": conf, "top1_non_conflict": non, "balanced_top1": round((conf + non) / 2, 4),
                     "skill": round(conf + non - 1, 4)}  # fmt: skip
    feats = [np.array([[t["p"], t["v"], t["c"], t["p"] * t["v"], float(j)] for j, t in enumerate(it["truth"])])
             for it in pr]  # fmt: skip
    out["tree_cv"] = ls.tree_audit(pr, feats)
    hb = {}
    for flag in (False, True):
        rates = [h["rate_best"] for it in pr for h in it["human"] if h["feedback"] is flag]
        hb[f"feedback_{flag}"] = {
            "rows": len(rates),
            "mean_rate_best": round(float(np.mean(rates)), 4) if rates else None,
        }
    out["human_best_rate"] = hb
    return out


def build(args) -> dict:
    rows, prov = fetch(args.cache)
    prs, counts = pairs(rows)
    prs = [p for p in prs if exact_best(options(p["params"])) is not None]
    counts["drop_printed_reversal_or_range"] = counts["kept"] - len(prs)
    counts["final"] = len(prs)
    counts["final_conflict"] = sum(p["conflict"] for p in prs)
    for p in prs:
        p["rank"] = lc.rank("r1", args.seed, ",".join(p["params"]))
    conf = sorted((p for p in prs if p["conflict"]), key=lambda p: p["rank"])
    non = sorted((p for p in prs if not p["conflict"]), key=lambda p: p["rank"])
    (dc, dn), (sc, sn) = N_DEV, (args.n_sealed_conflict, args.n_sealed_non)
    if len(conf) < dc + sc or len(non) < dn + sn:
        raise ValueError(f"too few pairs: conflict {len(conf)}, non-conflict {len(non)}")
    parts = {"dev": conf[:dc] + non[:dn], "sealed": conf[dc : dc + sc] + non[dn : dn + sn],
             "fresh": conf[dc + sc :] + non[dn + sn :]}  # fmt: skip
    common = {"source": prov, "seed": args.seed, "filter": counts, "min_gap_share": "0.03",
              "fresh_pool": len(parts["fresh"])}  # fmt: skip
    if args.fresh_seed is not None:
        pool = parts["fresh"]
        fc = sorted((p for p in pool if p["conflict"]), key=lambda p: lc.rank("r1fresh", args.fresh_seed, p["rank"]))
        fn = sorted(
            (p for p in pool if not p["conflict"]), key=lambda p: lc.rank("r1fresh", args.fresh_seed, p["rank"])
        )
        its = [
            pair_item(p, args.fresh_seed, "r1fresh") for p in fc[: args.n_sealed_conflict] + fn[: args.n_sealed_non]
        ]
        man = lc.write_set(
            Path(args.out_fresh),
            {"items.jsonl": its},
            common | {"set": "r1_fresh", "fresh_seed": args.fresh_seed, "pairs": len(its)},
            args.rebuild,
        )
        return {"r1_fresh": man}
    res = {}
    for name, split, n_tw, prefix in (("r1_dev", "dev", N_TWIN_DEV, "r1dev"), ("r1", "sealed", N_TWIN_SEALED, "r1")):
        its = [pair_item(p, args.seed, prefix) for p in parts[split]]
        if any(it["best"] is None for it in its):
            raise ValueError(f"{name}: a pair has a printed-precision reversal or tie")
        tws, made = [], Counter()
        for it in its:  # rank order inside each stratum; alternate the edit direction
            c = it["conflict"]
            if made[c] >= n_tw // 2:
                continue
            direction = ("winner_cost_up", "runner_cost_down")[made[c] % 2]
            t = twins(it, direction) or twins(it, ("runner_cost_down", "winner_cost_up")[made[c] % 2])
            if t:
                tws += t
                made[c] += 1
        files = {"items.jsonl": its, "twins.jsonl": tws}
        man = {"set": name, "pairs": len(its), "conflict": sum(it["conflict"] for it in its),
               "twin_situations": {("conflict" if k else "non_conflict"): v for k, v in made.items()},
               "twin_edits": dict(Counter(t["edit"] for t in tws if t["variant"] == "crossing")),
               "best_position": dict(Counter(it["best"] for it in its)), "audit": audit(its)}  # fmt: skip
        res[name] = lc.write_set(Path(args.out_root) / name, files, common | man, args.rebuild)
    return res


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--cache", type=Path, required=True)
    b.add_argument("--out-root", type=Path, default=Path("/Users/admin/Projects/white/data/eval"))
    b.add_argument("--seed", type=int, default=SEED)
    b.add_argument("--n-sealed-conflict", type=int, default=N_SEALED[0])
    b.add_argument("--n-sealed-non", type=int, default=N_SEALED[1])
    b.add_argument("--fresh-seed", type=int, default=None)
    b.add_argument("--out-fresh", type=Path, default=None)
    b.add_argument("--rebuild", action="store_true")
    a = ap.parse_args(argv)
    res = build(a)
    # the sealed manifest is written, never printed: only its hashes and counts go to stdout
    show = {k: ({x: v[x] for x in ("set", "rows", "sha256", "filter", "twin_situations")} | (
        {"audit": v["audit"]} if k != "r1" else {})) for k, v in res.items()}  # fmt: skip
    sys.stdout.write(json.dumps(show, indent=1) + "\n")


if __name__ == "__main__":
    main()
