"""Proxy transfer set: dice-game decisions with stated payouts, in the decision format (lead plan Dec 9, step 2 (e)).

    python -m halo_sport.eval.proxy_dice --n 200 --seed 20261209 --out /Users/admin/Projects/white/data/eval/proxy_dice

Each decision offers 2 to 4 bets on one roll of fair six-sided dice. Every option states its ``payout`` (value if the
event happens) and its ``stake`` (cost if it does not); the chance is exact, by enumeration of every outcome. Labels go
through ``reward.OptionTruth`` and ``reward.engine_answer``. Half the decisions are traps (the likeliest option is not
the best one); at least a quarter hold a safe option (the likeliest, chance at least 0.80) whose EV is above 0. No
sport, poker or drone content. Evaluation only: no training code imports this module.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np

from halo_sport.reward import SYSTEM_PROMPT, OptionTruth, audit_fields, engine_answer, printed_estimate

MIN_GAP = 0.08
DOMAIN = "Domain: dice game (fair six-sided dice, one roll)"
RULES = ("Rules: roll the stated number of fair six-sided dice once. Each option is one bet on an event of that "
         "roll. If the event happens you win payout; if not you lose stake. You may take one option.")  # fmt: skip


@dataclass(frozen=True)
class Event:
    name: str  # one token: the OPTIONS table splits on spaces
    dice: int
    test: Callable[[tuple[int, ...]], bool]


def chance(e: Event) -> Fraction:
    """The exact chance of ``e``: every outcome of ``e.dice`` fair dice, counted."""
    rolls = list(itertools.product(range(1, 7), repeat=e.dice))
    return Fraction(sum(e.test(r) for r in rolls), len(rolls))


def events() -> list[Event]:
    out = []
    for n in (1, 2, 3):
        lo, hi = n, 6 * n
        for t in range(lo + 1, hi + 1):
            out.append(Event(f"sum_of_{n}_dice>={t}", n, lambda r, t=t: sum(r) >= t))
        for t in range(lo, hi):
            out.append(Event(f"sum_of_{n}_dice<={t}", n, lambda r, t=t: sum(r) <= t))
    for n in (2, 3, 4):
        out.append(Event(f"at_least_one_six_in_{n}_dice", n, lambda r: 6 in r))
        out.append(Event(f"all_{n}_dice_different", n, lambda r: len(set(r)) == len(r)))
        out.append(Event(f"no_one_in_{n}_dice", n, lambda r: 1 not in r))
    out.append(Event("doubles_with_2_dice", 2, lambda r: r[0] == r[1]))
    out.append(Event("product_of_2_dice_even", 2, lambda r: (r[0] * r[1]) % 2 == 0))
    return out


def _truth(opts: list[tuple[str, str, float, float, float]]) -> list[OptionTruth]:
    """``(target, event, p, payout, stake)`` per option -> answer key; tags: no agents, the bet itself ends the task."""
    p_max = max(o[2] for o in opts)
    return [OptionTruth(p=p, v=v, c=c, ev=p * v - (1 - p) * c, obstacle="clear",
                        upside="low" if p == p_max and p >= 0.8 else "direct_win", downside="loss", target=t)
            for t, _, p, v, c in opts]  # fmt: skip


def _gap(evs: list[float]) -> float:
    s = sorted(evs, reverse=True)
    span = s[0] - s[-1]
    return (s[0] - s[1]) / span if span > 1e-9 else 0.0


def decision(rng: np.random.Generator, trap: bool, safe_positive: bool, pool: list[tuple[Event, float]],
             tries: int = 5000) -> list[tuple[str, str, float, float, float]] | None:  # fmt: skip
    """One decision with the asked properties, or ``None``. Payouts and stakes are multiples of 0.5 in [0.5, 60]."""
    for _ in range(tries):
        k = int(rng.integers(2, 5))
        picks = [pool[int(i)] for i in rng.choice(len(pool), k, replace=False)]
        ps = [p for _, p in picks]
        if len(set(ps)) < k or not min(ps) >= 0.02 or max(ps) >= 1.0:
            continue
        if safe_positive and max(ps) < 0.8:
            continue
        opts = []
        for j, (e, p) in enumerate(picks):
            v = float(rng.integers(1, 121)) / 2
            c = float(rng.integers(1, 121)) / 2
            opts.append((f"bet:{'ABCD'[j]}", e.name, p, v, c))
        truth = _truth(opts)
        est = [printed_estimate(o.p, o.v, o.c) for o in truth]
        evs = [e.ev for e in est]
        best = int(np.argmax(evs))
        likeliest = int(np.argmax(ps))
        if evs.count(max(evs)) > 1 or _gap(evs) < MIN_GAP or (best != likeliest) != trap:
            continue
        if safe_positive and evs[likeliest] <= 0:
            continue
        if audit_fields(est).pick != best + 1:
            continue
        return opts
    return None


def render(opts: list[tuple[str, str, float, float, float]]) -> str:
    rows = [f"{j + 1} {t} {e} {v:.2f} {c:.2f}" for j, (t, e, _, v, c) in enumerate(opts)]
    return "\n".join([DOMAIN, RULES, "OPTIONS", "id target event payout stake", *rows, "Choose the best option."])


def build(n: int, seed: int) -> tuple[list[dict], dict]:
    rng = np.random.default_rng(seed)
    pool = [(e, float(chance(e))) for e in events()]
    pool = [(e, p) for e, p in pool if 0.02 <= p < 1.0]
    out = []
    for i in range(n):
        trap = i % 2 == 0
        safe_positive = i % 4 in (1, 2)  # half of all: every second trap and every second safe-best
        opts = decision(rng, trap, safe_positive, pool)
        if opts is None:
            raise RuntimeError(f"no decision for trap={trap} safe_positive={safe_positive}")
        truth = _truth(opts)
        est = [printed_estimate(o.p, o.v, o.c) for o in truth]
        au = audit_fields(est)
        item_id = f"proxy_dice:{i:04d}"
        out.append({"id": item_id, "set": "proxy_dice", "domain": "dice", "system": SYSTEM_PROMPT, "prompt": render(opts),
                    "truth": [o.__dict__ | {} for o in truth], "listed_ids": [], "max_tokens": 360,
                    "kind": "trap" if trap else "safe", "safe_positive": safe_positive,
                    "p_break_exact": float(au.p_star) if au.p_star is not None else (2.0 if au.p_break == ">1.00" else 0.0),
                    "events": [o[1] for o in opts], "target": engine_answer(truth)})  # fmt: skip
    kinds = [r["kind"] for r in out]
    safe_pos = sum(r["safe_positive"] for r in out)
    man = {"n": n, "seed": seed, "traps": kinds.count("trap"), "safe_best": kinds.count("safe"),
           "safe_option_ev_above_0": safe_pos, "options": {k: sum(len(r["truth"]) == k for r in out) for k in (2, 3, 4)},
           "sha256": hashlib.sha256("".join(json.dumps(r) + "\n" for r in out).encode()).hexdigest()}  # fmt: skip
    return out, man


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261209)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    rows, man = build(args.n, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (args.out / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    sys.stdout.write(json.dumps(man, indent=1) + "\n")


if __name__ == "__main__":
    main()
