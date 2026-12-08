"""Gate 2 forensics on one model's development completions: line copying, R_why per tag, R_audit per part.

    python -m halo_sport.jobs.gate2_forensics --rows <gate2 inputs>/dev_rows.jsonl --raw <g2>/sft/dev.jsonl

- Invalid answers by reason class (cut, target echo, audit, tag, other).
- Line copy rate: over the option lines of valid answers, the share whose text after ``id target`` (tags and
  numbers) is identical to an earlier line of the same answer; and how often the copied option's true tags or
  numbers differ (a copy that is wrong). An answer that copies a whole line including another option's target is
  invalid under PRD §6.3 and is counted under "target echo".
- R_why split into s_obstacle / s_upside / s_downside (mean over options of valid answers, as R_why).
- R_audit split into its five parts (roles, p, ratio, p_break, verdict + choice), each the share right over valid
  answers; their mean is R_audit.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from halo_sport.evaluate import load_decisions, truth_of
from halo_sport.reward import (
    _P_BREAK_TOL,
    _RATIO_TOL,
    ABOVE_ONE,
    EDGE_ZERO,
    _count_score,
    _downside,
    _obstacle,
    _upside,
    audit_fields,
    parse_answer,
    score,
)


def _reason_class(reason: str) -> str:
    if "length cap" in reason:
        return "cut"
    if " target " in reason:
        return "target_echo"
    if "audit" in reason:
        return "audit"
    if "tag" in reason:
        return "tag"
    return "other"


def _s_obstacle(written: str, true: str) -> float:
    g, t = _obstacle(written, None), _obstacle(true, None)
    if g is None or t is None or g[0] != t[0]:
        return 0.0
    if g[0] != "agent":
        return 1.0
    gap = g[2] - t[2]
    return 0.5 * float(g[1] == t[1]) + 0.5 * math.exp(-(gap * gap) / 0.25)


def forensics(rows_path: Path, raw_path: Path) -> dict:
    rows = {r["id"]: r for r in load_decisions(rows_path)}
    comps = [json.loads(line) for line in raw_path.read_text().splitlines() if line.strip()]
    invalid = Counter()
    lines_total = copies = copies_truth_tags_differ = copies_truth_nums_differ = copies_prev = 0
    why = {"obstacle": [], "upside": [], "downside": []}
    audit = {"roles": [], "p": [], "ratio": [], "p_break": [], "verdict_choice": []}
    valid = 0
    for c in comps:
        row = rows[c["id"]]
        truth, listed = truth_of(row)
        b = score(c["text"], truth, listed, truncated=c.get("finish_reason") == "length")
        if not b.valid:
            invalid[_reason_class(b.reason)] += 1
            continue
        valid += 1
        ans = parse_answer(c["text"], truth, listed)
        for t, o in zip(ans.tags, truth, strict=True):
            why["obstacle"].append(_s_obstacle(t.obstacle, o.obstacle))
            why["upside"].append(_count_score(_upside(t.upside), _upside(o.upside)))
            why["downside"].append(_count_score(_downside(t.downside), _downside(o.downside)))
        body = c["text"].split("<decision>", 1)[1].split("</decision>", 1)[0]
        opt = [ln.strip().split(" ") for ln in body.strip().splitlines() if ln.strip()[:1].isdigit()]
        seen: dict[str, int] = {}
        for fields in opt:
            k = int(fields[0]) - 1
            key = " ".join(fields[2:])
            lines_total += 1
            if key in seen:
                j = seen[key]
                copies += 1
                copies_prev += j == k - 1
                ti, tj = truth[k], truth[j]
                copies_truth_tags_differ += (ti.obstacle, ti.upside, ti.downside) != (tj.obstacle, tj.upside, tj.downside)
                copies_truth_nums_differ += abs(ti.p - tj.p) >= 0.02 or abs(ti.ev - tj.ev) >= 0.05
            else:
                seen[key] = k
        own, w = audit_fields(ans.estimates), ans.audit
        audit["roles"].append(w.safe == own.safe and w.chal == own.chal)
        audit["p"].append(f"{w.p:.2f}" == f"{own.p:.2f}")
        audit["ratio"].append(abs(w.num - own.num) <= _RATIO_TOL and abs(w.den - own.den) <= _RATIO_TOL)
        if own.p_star is not None:
            pb = w.p_star is not None and abs(w.p_star - own.p_star) <= _P_BREAK_TOL
        elif own.p_break == EDGE_ZERO:
            pb = w.p_star is not None and w.p_star == 0
        else:
            pb = w.p_break == ABOVE_ONE
        audit["p_break"].append(pb)
        audit["verdict_choice"].append(w.verdict == own.verdict and ans.choice == own.pick)

    def mean(x):
        return sum(x) / len(x) if x else math.nan

    return {
        "completions": len(comps),
        "valid": valid,
        "invalid_by_reason": dict(invalid),
        "copy": {"option_lines": lines_total, "copied": copies, "rate": copies / lines_total if lines_total else math.nan,
                 "copied_from_previous_line": copies_prev, "true_tags_differ": copies_truth_tags_differ,
                 "true_numbers_differ": copies_truth_nums_differ},  # fmt: skip
        "r_why_parts": {k: mean(v) for k, v in why.items()},
        "r_why": mean([0.5 * a + 0.25 * b + 0.25 * c for a, b, c in zip(*why.values(), strict=True)]),
        "r_audit_parts": {k: mean(v) for k, v in audit.items()},
        "r_audit": mean([sum(x) / 5 for x in zip(*audit.values(), strict=True)]),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--raw", type=Path, required=True)
    args = ap.parse_args(argv)
    print(json.dumps(forensics(args.rows, args.raw), indent=1))  # noqa: T201


if __name__ == "__main__":
    main()
