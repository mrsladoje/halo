"""R2 bet ladder ``m10a_ladder``: one poker spot, the same pot, 6 bet sizes (design §3 R2; defect D-1).

    python -m halo_sport.eval.ladder_poker build --out-root /Users/admin/Projects/white/data/eval
    python -m halo_sport.eval.ladder_poker build --fresh-seed 777 --out-fresh DIR          # judges' new spots

Call against fold has ``p* = bet / (pot + 2 bet)`` (always below 0.50), so the levels are ``LEVELS`` = 0.05 to 0.45 in
steps of 0.08. Each spot is one heads-up all-in deal (``nonsport.exact_equity``, no ties) with equity in [0.03, 0.47]
and at least ``MARGIN`` away from every level's exact ``p*``. Graded on the revealed chance against the exact equity
(``ladder_score.ladder_score``), never on top-1: a cardless rule gets a high top-1 on a ladder by design.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from halo_sport import transfer_eval as te
from halo_sport.eval import ladder_common as lc
from halo_sport.nonsport import (
    PokerSpot,
    _pack_poker_row,
    _sample_no_tie_hand,
    engine_answer,
    fold_truth,
    render_poker_prompt,
    rule_of_4_and_2_equity,
)

LEVELS = (0.05, 0.13, 0.21, 0.29, 0.37, 0.45)
SEED, DEV_SEED = 20261213, 20261214
N_SEALED, N_DEV = 60, 20
EQ_RANGE = (0.03, 0.47)
MARGIN = 0.015


def bets(pot: float) -> list[float] | None:
    """The 6 bets (one decimal) whose exact ``p*`` is closest to each level; ``None`` if two coincide."""
    out = [round(p * pot / (1 - 2 * p), 1) for p in LEVELS]
    return out if len(set(out)) == len(out) and min(out) > 0 else None


def spot_items(spot_no: int, rng: np.random.Generator, prefix: str) -> list[dict]:
    for _ in range(200):
        pot = float(5 * int(rng.integers(4, 41)))
        bs = bets(pot)
        if bs is None:
            continue
        target = float(rng.uniform(*EQ_RANGE))
        try:
            hero, opp, board, dead, eq = _sample_no_tie_hand(rng, p_lo=target - 0.01, p_hi=target + 0.01)
        except RuntimeError:
            continue
        stars = [b / (pot + 2 * b) for b in bs]
        if min(abs(eq.win_prob - s) for s in stars) < MARGIN:
            continue
        rows = []
        for k, (b, ps) in enumerate(zip(bs, stars, strict=True)):
            spot = PokerSpot("S1", hero, opp, board, pot, b, eq, dead)
            order = ["S1", "fold"] if rng.random() < 0.5 else ["fold", "S1"]
            truth = [spot.as_truth() if t == "S1" else fold_truth() for t in order]
            prompt = render_poker_prompt([spot], order)
            row = _pack_poker_row(f"{prefix}:{spot_no:03d}:{k}", "ladder", [spot], order, truth, prompt,
                                  engine_answer(truth), dead_cards=False, short_deck=False)  # fmt: skip
            rows.append(te._rerender_row(row) | {"spot": f"{prefix}:{spot_no:03d}", "level_index": k,
                                                 "level": LEVELS[k], "p_star": ps, "equity": eq.win_prob,
                                                 "call_id": order.index("S1") + 1, "k": 2,
                                                 "rule_4_2": rule_of_4_and_2_equity(hero, opp, board)})  # fmt: skip
        return rows
    raise RuntimeError(f"no ladder spot {spot_no}")


def audit(rows: list[dict]) -> dict:
    """Cardless constant rules (call iff p* <= t: the same p_rev for every spot, rank correlation undefined) and the
    textbook rule of 4 and 2 (cards, approximate equity), scored like a model."""
    spots = {}
    for r in rows:
        spots.setdefault(r["spot"], r)
    eq = np.array([s["equity"] for s in spots.values()])
    w = LEVELS[1] - LEVELS[0]
    out = {f"call_iff_pstar_le_{t:.2f}": {"mae": round(float(np.mean(np.abs((LEVELS[0] - w / 2) + w * (k + 1) - eq))), 4),
                                         "spearman": None}
           for k, t in enumerate(LEVELS)}  # fmt: skip
    r42 = np.array([s["rule_4_2"] for s in spots.values()])
    calls = np.array([[float(x > lv) for lv in LEVELS] for x in r42])
    prev = (LEVELS[0] - w / 2) + w * calls.sum(axis=1)
    rho = te.spearman_rho(list(prev), list(eq))
    out["rule_of_4_and_2"] = {"mae": round(float(np.mean(np.abs(prev - eq))), 4),
                              "spearman": None if rho is None else round(rho, 4)}  # fmt: skip
    out["equity_spread"] = {"min": round(float(eq.min()), 4), "max": round(float(eq.max()), 4),
                            "mean": round(float(eq.mean()), 4)}  # fmt: skip
    return out


def build_rows(n: int, seed: int, prefix: str) -> list[dict]:
    rng = np.random.default_rng(seed)
    return [r for i in range(n) for r in spot_items(i, rng, prefix)]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out-root", type=Path, default=Path("/Users/admin/Projects/white/data/eval"))
    b.add_argument("--fresh-seed", type=int, default=None)
    b.add_argument("--out-fresh", type=Path, default=None)
    b.add_argument("--rebuild", action="store_true")
    a = ap.parse_args(argv)
    common = {"levels": list(LEVELS), "equity_range": list(EQ_RANGE), "margin": MARGIN,
              "generator": "nonsport._sample_no_tie_hand + exact_equity (standard deck)"}  # fmt: skip
    if a.fresh_seed is not None:
        rows = build_rows(N_SEALED, a.fresh_seed, "ladfresh")
        man = lc.write_set(a.out_fresh, {"items.jsonl": rows}, common | {"set": "m10a_ladder_fresh",
                                                                       "seed": a.fresh_seed}, a.rebuild)  # fmt: skip
        sys.stdout.write(json.dumps({k: man[k] for k in ("rows", "sha256")}, indent=1) + "\n")
        return
    dev = build_rows(N_DEV, DEV_SEED, "laddev")
    sea = build_rows(N_SEALED, SEED, "ladder")
    md = lc.write_set(a.out_root / "m10a_ladder_dev", {"items.jsonl": dev},
                      common | {"set": "m10a_ladder_dev", "seed": DEV_SEED, "spots": N_DEV, "audit": audit(dev)},
                      a.rebuild)  # fmt: skip
    ms = lc.write_set(a.out_root / "m10a_ladder", {"items.jsonl": sea},
                      common | {"set": "m10a_ladder", "seed": SEED, "spots": N_SEALED, "audit": audit(sea)},
                      a.rebuild)  # fmt: skip
    sys.stdout.write(
        json.dumps(
            {
                "m10a_ladder_dev": {k: md[k] for k in ("rows", "sha256", "audit")},
                "m10a_ladder": {k: ms[k] for k in ("rows", "sha256")},
            },
            indent=1,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
