"""Phase 4 Step 3, Step 0 item 5: frozen dice suites from the unsealed proxy_dice generator (halo_sport.eval.proxy_dice).

dicex: >= 210 NEW cost-critical proxy_dice items (the cost-blind rule argmax p x payout picks a non-best option), same
generator, renderer and answer key as proxy_dice (seed CC_SEED; trap/safe alternation as proxy_dice.build). Scored with
dice_lenient.score_fixed; together with the 21 cost-critical items of the frozen 200-item proxy_dice set.

dc32 (dice_contrast32, diagnostic only, outside model selection): 32 situations x 3 prompts with identical events,
probabilities, payouts and option order; ONLY one failure cost (stake) changes:
  original  unique best;
  crossing  one stake edited so the best option flips (uniquely);
  control   the same option's stake moved by the same amount in the opposite direction; the original best stays.
Half of the crossings raise the original winner's stake (winner_cost_up), half lower the runner-up's stake
(runner_cost_down). Every prompt: exact enumeration of the displayed events (Fraction), payouts and stakes multiples of
0.5 in [0.5, 60], the best is unique with the proxy_dice MIN_GAP on the exact EVs, the printed-precision EVs (p at 2
decimals) and the audit pick give the same best (no rounding reversal). Winning positions of the originals balanced.
A cost-blind rule (any function of p and payout) gives the same pick on all 3 prompts of a situation, so it scores 0.00
on all-3-correct.

  python -m halo_sport.jobs.p4_dice_suites --out data/phase4/dice3
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np

from halo_sport.eval import proxy_dice as pd
from halo_sport.jobs import dice_lenient as dl
from halo_sport.reward import SYSTEM_PROMPT, audit_fields, engine_answer, printed_estimate

CC_SEED = 20261216
DC_SEED = 20261217
N_CC = 210
N_DC = 32


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def item(item_id: str, set_name: str, opts, extra: dict) -> dict:
    truth = pd._truth(opts)
    est = [printed_estimate(o.p, o.v, o.c) for o in truth]
    au = audit_fields(est)
    return {"id": item_id, "set": set_name, "domain": "dice", "system": SYSTEM_PROMPT, "prompt": pd.render(opts),
            "truth": [o.__dict__ | {} for o in truth], "listed_ids": [], "max_tokens": 360,
            "p_break_exact": float(au.p_star) if au.p_star is not None else (2.0 if au.p_break == ">1.00" else 0.0),
            "events": [o[1] for o in opts], "target": engine_answer(truth)} | extra  # fmt: skip


def exact_best(opts) -> tuple[int, float] | None:
    """The unique exact best (index, gap share) from the displayed inputs, or None on a tie / small gap / reversal."""
    evs = [Fraction(o[2]).limit_denominator(10**6) * Fraction(o[3]).limit_denominator(2) - (1 - Fraction(o[2]).limit_denominator(10**6)) * Fraction(o[4]).limit_denominator(2) for o in opts]  # noqa: E501
    best = max(range(len(evs)), key=lambda i: evs[i])
    if sum(e == evs[best] for e in evs) > 1:
        return None
    gap = pd._gap([float(e) for e in evs])
    if gap < pd.MIN_GAP:
        return None
    est = [printed_estimate(o[2], o[3], o[4]) for o in opts]
    pevs = [e.ev for e in est]
    if pevs.count(max(pevs)) > 1 or int(np.argmax(pevs)) != best or audit_fields(est).pick != best + 1:
        return None
    return best, gap


def dicex(out: Path) -> dict:
    rng = np.random.default_rng(CC_SEED)
    pool = [(e, float(pd.chance(e))) for e in pd.events()]
    pool = [(e, p) for e, p in pool if 0.02 <= p < 1.0]
    rows, i, tries = [], 0, 0
    while len(rows) < N_CC:
        trap = i % 2 == 0
        safe_positive = i % 4 in (1, 2)
        i += 1
        opts = pd.decision(rng, trap, safe_positive, pool)
        tries += 1
        if opts is None:
            continue
        it = item(f"dicex:{len(rows):04d}", "dicex", opts, {"kind": "trap" if trap else "safe",
                                                             "safe_positive": safe_positive})  # fmt: skip
        if not dl.cost_critical(it):
            continue
        rows.append(it)
    return {"rows": rows, "drawn": tries}


def dc32() -> dict:
    rng = np.random.default_rng(DC_SEED)
    pool = [(e, float(pd.chance(e))) for e in pd.events()]
    pool = [(e, p) for e, p in pool if 0.05 <= p <= 0.95]
    rows, meta = [], []
    want_dir = ["winner_cost_up", "runner_cost_down"] * (N_DC // 2)
    want_pos = [(s % 4) for s in range(N_DC)]  # original best position 1..4 (index 0..3), balanced
    s = 0
    tries = 0
    while s < N_DC:
        tries += 1
        if tries > 2_000_000:
            raise RuntimeError("dc32: not enough situations")
        direction, pos = want_dir[s], want_pos[s]
        k = int(rng.integers(max(2, pos + 1), 5))
        picks = [pool[int(j)] for j in rng.choice(len(pool), k, replace=False)]
        ps = [p for _, p in picks]
        if len(set(ps)) < k:
            continue
        opts = [(f"bet:{'ABCD'[j]}", e.name, p, float(rng.integers(1, 121)) / 2, float(rng.integers(1, 121)) / 2)
                for j, (e, p) in enumerate(picks)]  # fmt: skip
        eb = exact_best(opts)
        if eb is None or eb[0] != pos:
            continue
        best = eb[0]
        evs = [o[2] * o[3] - (1 - o[2]) * o[4] for o in opts]
        runner = max((j for j in range(k) if j != best), key=lambda j: evs[j])
        tgt = best if direction == "winner_cost_up" else runner
        sign = 1 if direction == "winner_cost_up" else -1
        # smallest stake shift (multiple of 0.5) that makes the runner-up the unique exact best with the full margin
        done = False
        for steps in range(1, 121):
            d = 0.5 * steps
            c_new = opts[tgt][4] + sign * d
            if not 0.5 <= c_new <= 60.0:
                break
            cross = [o if j != tgt else (o[0], o[1], o[2], o[3], c_new) for j, o in enumerate(opts)]
            cb = exact_best(cross)
            if cb is None or cb[0] == best:
                continue
            c_ctl = opts[tgt][4] - sign * d
            if not 0.5 <= c_ctl <= 60.0:
                break
            ctl = [o if j != tgt else (o[0], o[1], o[2], o[3], c_ctl) for j, o in enumerate(opts)]
            kb = exact_best(ctl)
            if kb is None or kb[0] != best:
                break
            # the cost-blind rule picks one option on all three (p and payout unchanged)
            done = True
            break
        if not done:
            continue
        sid = f"dc32:{s:02d}"
        for kind, o in (("original", opts), ("crossing", cross), ("control", ctl)):
            b = exact_best(o)[0]
            rows.append(item(f"{sid}:{kind}", "dc32", o, {"situation": sid, "variant": kind, "edit": direction,
                                                           "edited_option": tgt + 1, "stake_shift": sign * d
                                                           if kind == "crossing" else (-sign * d if kind == "control" else 0.0),
                                                           "best": b + 1}))  # fmt: skip
        meta.append({"situation": sid, "edit": direction, "edited_option": tgt + 1, "shift": d, "options": k,
                     "best_original": best + 1, "best_crossing": cb[0] + 1})  # fmt: skip
        s += 1
    # checks: identical events, probabilities, payouts and order; only one stake differs; cost-blind 0 on all-3
    by = {}
    for r in rows:
        by.setdefault(r["situation"], {})[r["variant"]] = r
    blind_all3 = 0
    for sid, v in by.items():
        o, c, k_ = v["original"], v["crossing"], v["control"]
        for x in (c, k_):
            assert x["events"] == o["events"]
            assert [t["p"] for t in x["truth"]] == [t["p"] for t in o["truth"]]
            assert [t["v"] for t in x["truth"]] == [t["v"] for t in o["truth"]]
            assert sum(a["c"] != b["c"] for a, b in zip(x["truth"], o["truth"], strict=True)) == 1
        assert c["best"] != o["best"] and k_["best"] == o["best"]
        pick = int(np.argmax([t["p"] * t["v"] for t in o["truth"]])) + 1
        blind_all3 += all(pick == x["best"] for x in (o, c, k_))
    assert blind_all3 == 0
    return {"rows": rows, "meta": meta, "tries": tries, "cost_blind_all3": blind_all3}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    x = dicex(a.out)
    d = dc32()
    files = {}
    for name, rows in (("dicex", x["rows"]), ("dc32", d["rows"])):
        p = a.out / f"{name}.jsonl"
        p.write_text("".join(json.dumps(r) + "\n" for r in rows))
        files[f"{name}.jsonl"] = _sha(p.read_bytes())
    crit_old = None
    man = {"sets": ["dicex", "dc32"], "sha256": files, "seeds": {"dicex": CC_SEED, "dc32": DC_SEED},
           "generator": "halo_sport.eval.proxy_dice (decision, render, _truth, chance), unsealed",
           "dicex": {"items": len(x["rows"]), "drawn": x["drawn"], "all_cost_critical": True,
                     "kinds": dict(Counter(r["kind"] for r in x["rows"])),
                     "options": dict(Counter(len(r["truth"]) for r in x["rows"]))},
           "dc32": {"situations": len(d["meta"]), "prompts": len(d["rows"]), "tries": d["tries"],
                    "edits": dict(Counter(m["edit"] for m in d["meta"])),
                    "best_original_position": dict(Counter(m["best_original"] for m in d["meta"])),
                    "best_crossing_position": dict(Counter(m["best_crossing"] for m in d["meta"])),
                    "options": dict(Counter(m["options"] for m in d["meta"])),
                    "cost_blind_all3_correct": d["cost_blind_all3"], "meta": d["meta"]},
           "old_cost_critical": crit_old}  # fmt: skip
    (a.out / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    sys.stdout.write(json.dumps({k: v for k, v in man.items() if k != "dc32"} | {"dc32": {k: v for k, v in man["dc32"].items() if k != "meta"}}, indent=1) + "\n")


if __name__ == "__main__":
    main()
