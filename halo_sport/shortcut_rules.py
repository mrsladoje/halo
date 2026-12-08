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


# ---------------------------------------------------------------------------------------------------------------------
# Learned shortcut check (PRD §6.6, Gate 1b): a model that sees only printed option features, no players
# ---------------------------------------------------------------------------------------------------------------------

LEARNED_TOL = 0.10  # held-out skill at most this above the average option (DEFAULT, Gate 1b)
LEARNED_FOLDS = 5
BALL_KINDS = ("ground", "driven", "lofted", "shot")
TARGET_KINDS = ("mate", "ahead", "space", "goal")


def _ranks(values: np.ndarray) -> np.ndarray:
    """1-based rank of each value, largest first, ties to the first listed."""
    order = sorted(range(len(values)), key=lambda i: -values[i])
    out = np.empty(len(values))
    out[order] = np.arange(1, len(values) + 1)
    return out


def option_features(row: dict) -> np.ndarray:
    """Per option, the printed features the PRD lists (no player is read): aim x and y (a shot aims at the goal
    centre), distance and forward gain from the passer, ball type, target kind, xT at the aim, the rank of each
    within the decision (as 1/rank and one-hot for ranks 1-3), the option count and the slot."""
    shown = tag_verifier.parse_prompt(row["prompt"])
    k = len(shown.options)
    you = np.array([shown.you.x, shown.you.y])
    aims = np.array([GOAL if o.aim is None else o.aim for o in shown.options], float)
    dist = np.hypot(*(aims - you).T)
    gain = aims[:, 0] - you[0]
    xt = np.array([float(xt_at(_grid(), *a)) for a in aims])
    ball = np.array([[o.ball_type.startswith(b) for b in BALL_KINDS] for o in shown.options], float)
    words = list(shown.targets) or [""] * k
    kind = np.array([[w.startswith("T"), w.startswith("ahead:"), w.startswith("space:"), w == "goal"] for w in words],
                    float)  # TARGET_KINDS order
    cols = [aims[:, 0] / 105, aims[:, 1] / 68, np.abs(aims[:, 1] - 34) / 34, dist / 50, gain / 50, xt * 10]
    for v in (aims[:, 0], xt, -dist, dist):
        r = _ranks(v)
        cols += [1 / r, r == 1, r == 2, r == 3]
    slot = np.arange(k)
    cols += [np.full(k, k / 8), slot / max(1, k - 1), slot == 0, slot == k - 1]
    return np.column_stack([np.asarray(c, float) for c in cols] + [ball, kind])


def _fit(X: list[np.ndarray], best: list[int], l2: float = 1e-2, steps: int = 400, lr: float = 0.3) -> np.ndarray:
    """A conditional logit (softmax over the options of each decision) by gradient descent; returns the weights."""
    w = np.zeros(X[0].shape[1])
    m1 = np.zeros_like(w)
    m2 = np.zeros_like(w)
    for t in range(1, steps + 1):
        g = l2 * w
        for x, b in zip(X, best, strict=True):
            z = x @ w
            q = np.exp(z - z.max())
            q /= q.sum()
            g += (x.T @ q - x[b]) / len(X)
        m1 = 0.9 * m1 + 0.1 * g
        m2 = 0.999 * m2 + 0.001 * g * g
        w -= lr * (m1 / (1 - 0.9**t)) / (np.sqrt(m2 / (1 - 0.999**t)) + 1e-8)
    return w


def learned_check(rows: Sequence[dict], folds: int = LEARNED_FOLDS) -> dict:
    """The learned shortcut check: fit on the printed option features of the training folds, pick the top-scored
    option of each held-out decision, folds grouped by match (each match in one fold). Returns the held-out mean
    skill and top-1, per scope, and the 50 most confident correct held-out picks (the shortcut they show)."""
    feats = [option_features(r) for r in rows]
    ev = [np.array([t["ev"] for t in r["truth"]]) for r in rows]
    best = [int(np.argmax(e)) for e in ev]
    matches = sorted({r["match"] for r in rows})
    fold_of = {m: i % folds for i, m in enumerate(matches)}
    picks: list[tuple[int, int, float]] = []
    for f in range(folds):
        train = [i for i, r in enumerate(rows) if fold_of[r["match"]] != f]
        test = [i for i, r in enumerate(rows) if fold_of[r["match"]] == f]
        if not train or not test:
            continue
        mu = np.concatenate([feats[i] for i in train]).mean(0)
        sd = np.concatenate([feats[i] for i in train]).std(0) + 1e-9
        w = _fit([(feats[i] - mu) / sd for i in train], [best[i] for i in train])
        for i in test:
            z = (feats[i] - mu) / sd @ w
            q = np.exp(z - z.max())
            q /= q.sum()
            j = int(np.argmax(z))
            picks.append((i, j, float(q[j])))
    out: dict = {}
    for s in SCOPES:
        sel = [(i, j) for i, j, _ in picks if s in row_rules_scopes(rows[i])]
        if sel:
            out[s] = {"n": len(sel), "skill": float(np.mean([option_skill(ev[i])[j] for i, j in sel])),
                      "top1": float(np.mean([j == best[i] for i, j in sel]))}  # fmt: skip
    confident = sorted([p for p in picks if p[1] == best[p[0]]], key=lambda p: -p[2])[:50]
    out["confident_correct"] = [{"id": rows[i].get("id"), "pick": j + 1, "prob": round(q, 3)} for i, j, q in confident]
    out["pass"] = all(v["skill"] <= LEARNED_TOL for k, v in out.items() if k in SCOPES)
    return out


def row_rules_scopes(row: dict) -> tuple[str, ...]:
    """The scopes of a row (``row_rules``) without reading its prompt."""
    offered = any(t["is_shot"] for t in row["truth"])
    return ("all",) + (() if offered else ("pass_only",)) + ((row["band"],) if row.get("band") in BANDS else ())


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
    ap.add_argument("--learned", action="store_true", help="also run the learned shortcut check")
    args = ap.parse_args()
    tab = report(read_rows(args.rows))
    bad = failures(tab)
    if args.learned:
        learned = learned_check(read_rows(args.rows))
        sys.stdout.write(json.dumps({k: v for k, v in learned.items() if k != "confident_correct"}) + "\n")
        if not learned["pass"]:
            bad.append(f"learned shortcut check above {LEARNED_TOL} skill")
    if args.json:
        sys.stdout.write(json.dumps({"table": tab, "failures": bad}, indent=1) + "\n")
    else:
        sys.stdout.write(format_table(tab) + "\n" + ("\n".join(bad) if bad else "all rules within the limits") + "\n")
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
