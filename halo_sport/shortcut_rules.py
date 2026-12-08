"""The simple-rule balance check of PRD §6.2 (Balance) and Gate 1b: every simple rule of §5.2 (rules 1–5) and both
position rules score within ±0.05 of the average-option skill (0) and pick the best option in at most 25% of the
decisions, on the training set and inside each difficulty band.

Skill is the SportD skill of the chosen option: ``(EV_choice - mean EV) / (max EV - mean EV)``, so the average
option scores 0 and the best option 1. Top-1 is the share of decisions where the rule picks the best option. The
choice credit of ``reward.choice_reward`` above the uniform choice (the measure of ``tests/cpu/test_reward_hacks.py``)
must also stay within ±0.05. Every bound is two-sided: a rule far below uniform ("never shoot") is a shortcut too.

The rules read only what a row shows: ``P`` (rules 1 and 2) from its answer key, the aim points and ball types from
its prompt. A shot aims at the goal centre (105, 34): it is the most forward option and has the goal's xT. Ties go to
the first listed option. "Always shoot" counts only the decisions that offer a shot.

``python -m halo_sport.shortcut_rules ROWS.jsonl`` prints the table and the failures; exit status 1 on a failure.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from halo_sport import tag_verifier
from halo_sport.kscev import GOAL_Y, PITCH_X, fitted_xt_grid, xt_at
from halo_sport.reward import OptionTruth, choice_reward

RULES = ("safest", "riskiest", "most_forward", "highest_target_xt", "shoot", "first", "last")
# Rank-k rules: reported, not gated by the balance. Option-set swaps that defeat a rank-1 rule can move the winner to
# rank 2 (Codex review 5b: "second-most-forward target"); these show such a shift.
DIAGNOSTIC_RULES = ("forward_2", "forward_3", "target_xt_2", "safest_2")
ALL_RULES = RULES + DIAGNOSTIC_RULES
BANDS = ("easy", "medium", "hard")
SCOPES = ("all", "pass_only", *BANDS)
GATED_SCOPES = SCOPES  # the PRD gates the training set and each band; pass-only is gated too (round 4 review)
SKILL_TOL = 0.05  # |mean skill| at most this (DEFAULT)
TOP1_CAP = 0.25  # top-1 share at most this (DEFAULT)
GOAL = (PITCH_X, GOAL_Y)


@dataclass(frozen=True)
class RowRules:
    """One decision's rule outcomes: per rule, the skill and whether it picks the best option (``None`` when the rule
    does not apply), and the scopes the decision belongs to."""

    skill: dict[str, float | None]
    top1: dict[str, bool | None]
    credit: dict[str, float | None]
    scopes: tuple[str, ...]


@lru_cache(maxsize=1)
def _grid() -> np.ndarray:
    return fitted_xt_grid()


def rule_picks(p: Sequence[float], aims: Sequence[tuple[float, float] | None], is_shot: Sequence[bool]
               ) -> dict[str, int | None]:  # fmt: skip
    """The 0-based option each rule picks (``None``: the rule does not apply)."""
    k = len(p)
    points = [GOAL if a is None else a for a in aims]
    xt = [float(xt_at(_grid(), *pt)) for pt in points]
    shots = [i for i in range(k) if is_shot[i]]

    def rank(values, r: int) -> int | None:  # the option ranked r-th (1-based) by value, ties to the first listed
        order = sorted(range(k), key=lambda i: -values[i])
        return order[r - 1] if r <= k else None

    xs = [pt[0] for pt in points]
    return {
        "forward_2": rank(xs, 2),
        "forward_3": rank(xs, 3),
        "target_xt_2": rank(xt, 2),
        "safest_2": rank(list(p), 2),
        "safest": int(np.argmax(p)),
        "riskiest": int(np.argmin(p)),
        "most_forward": int(np.argmax([pt[0] for pt in points])),
        "highest_target_xt": int(np.argmax(xt)),
        "shoot": shots[0] if shots else None,
        "first": 0,
        "last": k - 1,
    }


def option_skill(ev: Sequence[float]) -> np.ndarray:
    """SportD skill of every option: ``(EV - mean) / (max - mean)``; 0 for every option when all EVs are equal."""
    ev = np.asarray(ev, float)
    den = ev.max() - ev.mean()
    return np.zeros_like(ev) if den <= 1e-12 else (ev - ev.mean()) / den


def row_rules(row: dict) -> RowRules:
    """The rule outcomes of one written row (its ``truth`` and ``prompt``)."""
    truth = [OptionTruth(**t) for t in row["truth"]]
    shown = tag_verifier.parse_prompt(row["prompt"])
    if len(shown.options) != len(truth):
        raise ValueError(f"row {row.get('id')}: {len(shown.options)} prompt options, {len(truth)} answer-key options")
    ev = [t.ev for t in truth]
    skill = option_skill(ev)
    best = int(np.argmax(ev))
    credit = np.array([choice_reward(i, truth) for i in range(len(truth))])
    picks = rule_picks([t.p for t in truth], [o.aim for o in shown.options], [t.is_shot for t in truth])
    offered = any(t.is_shot for t in truth)
    scopes = ("all",) + (() if offered else ("pass_only",)) + ((row["band"],) if row.get("band") in BANDS else ())
    return RowRules(
        {r: None if i is None else float(skill[i]) for r, i in picks.items()},
        {r: None if i is None else i == best for r, i in picks.items()},
        {r: None if i is None else float(credit[i] - credit.mean()) for r, i in picks.items()},
        scopes,
    )


def table(outcomes: Iterable[RowRules]) -> dict[str, dict[str, dict]]:
    """Per scope and rule: decisions ``n``, mean ``skill``, ``top1`` share, mean choice ``credit`` above uniform."""
    acc = {s: {r: [0, 0.0, 0, 0.0] for r in ALL_RULES} for s in SCOPES}
    for o in outcomes:
        for s in o.scopes:
            for r in ALL_RULES:
                if o.skill.get(r) is None:
                    continue
                a = acc[s][r]
                a[0] += 1
                a[1] += o.skill[r]
                a[2] += bool(o.top1[r])
                a[3] += o.credit[r]
    return {s: {r: {"n": n, "skill": sk / n if n else None, "top1": t / n if n else None,
                    "credit": c / n if n else None} for r, (n, sk, t, c) in by.items()}
            for s, by in acc.items()}  # fmt: skip


def report(rows: Iterable[dict]) -> dict[str, dict[str, dict]]:
    """``table`` of written rows."""
    return table(row_rules(r) for r in rows)


def failures(tab: dict, scopes: Sequence[str] = GATED_SCOPES, tol: float = SKILL_TOL, cap: float = TOP1_CAP
             ) -> list[str]:  # fmt: skip
    """Every (scope, rule) outside the limits, as readable lines."""
    out = []
    for s in scopes:
        for r in RULES:
            x = tab[s][r]
            if not x["n"]:
                continue
            if abs(x["skill"]) > tol:
                out.append(f"{s} {r}: skill {x['skill']:+.3f} outside ±{tol}")
            if x["top1"] > cap:
                out.append(f"{s} {r}: top-1 {x['top1']:.3f} above {cap}")
            if abs(x["credit"]) > tol:
                out.append(f"{s} {r}: choice credit {x['credit']:+.3f} outside ±{tol} of uniform")
    return out


def format_table(tab: dict) -> str:
    lines = [f"{'scope':<10} {'rule':<18} {'n':>5} {'skill':>7} {'top1':>6} {'credit':>7}"]
    for s in SCOPES:
        for r in ALL_RULES:
            x = tab[s].get(r, {"n": 0})
            if x["n"]:
                lines.append(f"{s:<10} {r:<18} {x['n']:>5} {x['skill']:>+7.3f} {x['top1']:>6.3f} {x['credit']:>+7.3f}")
    return "\n".join(lines)


def read_rows(path: Path) -> list[dict]:
    """Rows of a ``rows.jsonl`` (one row per line) or a ``labelled.jsonl`` (job results with ``rows``)."""
    out = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            data = json.loads(line)
            out.extend([data] if "truth" in data else data.get("rows", []))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Gate 1b simple-rule balance check on a corpus file")
    ap.add_argument("rows", type=Path)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    tab = report(read_rows(args.rows))
    bad = failures(tab)
    if args.json:
        sys.stdout.write(json.dumps({"table": tab, "failures": bad}, indent=1) + "\n")
    else:
        sys.stdout.write(format_table(tab) + "\n" + ("\n".join(bad) if bad else "all rules within the limits") + "\n")
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
