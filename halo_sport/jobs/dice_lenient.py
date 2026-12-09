"""Lenient diagnostics for the frozen proxy_dice set (phase2_spec Step 4), next to the strict grade.

The strict grader marks nearly every dice answer invalid, because the model echoes the prompt's ``event payout stake``
columns in the three tag slots. This scorer reads what the answer does compute, field by field, without a format:

- ``choice_top1``: the ``choice N`` line names the option with the highest true EV.
- ``p_ok``: per option line, a number in [0, 1] within 0.02 of the exact event probability.
- ``vc_copy``: per option line, the stated payout and stake both appear as numbers after the probability (V, C).
- ``ev_ok``: per option line, a number after the probability within 2% of the EV range of the true EV.
- ``p_break_ok``: the audit line's ``p_break`` within 0.02 of the exact break-even probability.

Rates are means over answers (``choice_top1``, ``p_break_ok``) or option lines (``p_ok``, ``vc_copy``, ``ev_ok``), with
a 95% bootstrap CI over items. The strict grade stays the reported metric; this is a diagnostic.

    python -m halo_sport.jobs.dice_lenient --items e.jsonl --raw <dir with e.seed*.jsonl> [--raw ...] --out x.json
"""

from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path

import numpy as np

NUM = re.compile(r"-?\d+(?:\.\d+)?")


def _answers(rec: dict) -> list[str]:
    a = rec.get("answers")
    if isinstance(a, str):
        a = ast.literal_eval(a)
    return [x["text"] if isinstance(x, dict) else str(x) for x in (a or [])]


def score_answer(item: dict, text: str) -> dict:
    truth = item["truth"]
    evs = [o["ev"] for o in truth]
    span = (max(evs) - min(evs)) or 1.0
    body = text.split("<decision>")[-1].split("</decision>")[0]
    lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
    opt = {}
    for ln in lines:
        m = re.match(r"^(\d+)\s", ln)
        if m and 1 <= int(m.group(1)) <= len(truth) and int(m.group(1)) not in opt:
            opt[int(m.group(1))] = ln
    out = {"choice_top1": 0.0, "p_break_ok": 0.0, "p_ok": [], "vc_copy": [], "ev_ok": []}
    ch = re.search(r"choice\s+(\d+)", body)
    if ch:
        out["choice_top1"] = float(int(ch.group(1)) == 1 + int(np.argmax(evs)))
    au = re.search(r"p_break=\s*(-?\d+(?:\.\d+)?)", body)
    if au and item.get("p_break_exact") is not None:
        out["p_break_ok"] = float(abs(float(au.group(1)) - item["p_break_exact"]) <= 0.02)
    for i, o in enumerate(truth, start=1):
        ln = opt.get(i)
        if ln is None:
            for k in ("p_ok", "vc_copy", "ev_ok"):
                out[k].append(0.0)
            continue
        toks = ln.split()[2:]  # after id and target
        # Skip the echoed event token (it holds digits, e.g. sum_of_3_dice<=11); keep plain numbers.
        nums = [float(t) for t in toks if NUM.fullmatch(t)]
        pi = next((k for k, x in enumerate(nums) if 0.0 <= x <= 1.0 and abs(x - o["p"]) <= 0.02), None)
        out["p_ok"].append(float(pi is not None))
        if pi is not None:
            after = nums[pi + 1:]
        else:  # no matching p: skip an echo of the prompt's payout and stake columns
            echo = len(nums) >= 2 and abs(nums[0] - o["v"]) < 0.01 and abs(nums[1] - o["c"]) < 0.01
            after = nums[2:] if echo else nums
        out["vc_copy"].append(float(any(abs(x - o["v"]) < 0.01 for x in after)
                                    and any(abs(x - o["c"]) < 0.01 for x in after)))  # fmt: skip
        out["ev_ok"].append(float(any(abs(x - o["ev"]) <= 0.02 * span for x in after)))
    return {k: (float(np.mean(v)) if isinstance(v, list) else v) for k, v in out.items()}


def _ci(per_item: list[float], seed: int = 7) -> dict:
    a = np.asarray(per_item, dtype=float)
    rng = np.random.default_rng(seed)
    bs = [a[rng.integers(0, len(a), len(a))].mean() for _ in range(2000)]
    return {"mean": float(a.mean()), "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5)),
            "n": len(a)}  # fmt: skip


def score(items_path: Path, raw_dirs: list[Path]) -> dict:
    items = {json.loads(x)["id"]: json.loads(x) for x in items_path.read_text().splitlines() if x.strip()}
    per: dict[str, dict[str, list[float]]] = {}
    files = 0
    for d in raw_dirs:
        for f in sorted(d.glob("e.seed*.jsonl")):
            files += 1
            for x in f.read_text().splitlines():
                rec = json.loads(x)
                it = items.get(rec["id"])
                if it is None:
                    continue
                for t in _answers(rec):
                    s = score_answer(it, t)
                    for k, v in s.items():
                        per.setdefault(k, {}).setdefault(rec["id"], []).append(v)
    if not files:
        return {}
    return {"files": files, **{k: _ci([np.mean(v) for v in d.values()]) for k, d in per.items()}}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--items", type=Path, required=True)
    ap.add_argument("--raw", type=Path, action="append", required=True)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    res = score(a.items, a.raw)
    txt = json.dumps(res, indent=1)
    if a.out:
        a.out.write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
