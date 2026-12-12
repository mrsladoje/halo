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
from collections import Counter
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


# ---------------------------------------------------------------------------------------------------------------------
# Fixed-field diagnostic parser (Stage 1): one fixed position per field, no number hunting
# ---------------------------------------------------------------------------------------------------------------------

_KV = re.compile(r"\b(p|v|c|ev)\s*=\s*(-?\d+(?:\.\d+)?)", re.IGNORECASE)
_CHOICE_LINE = re.compile(r"^\W*choice\W*(?:option\W*)?#?\s*(\d+)\b", re.IGNORECASE | re.MULTILINE)
_P_BREAK = re.compile(r"\bp_break=(-?\d+(?:\.\d+)?|>1\.00)")


def _num(x: str) -> float | None:
    return float(x) if NUM.fullmatch(x) else None


def fixed_fields(text: str, k: int) -> dict:
    """Per option ``{p, v, c, ev}`` read from FIXED positions only: a decision-format line ``id target obstacle upside
    downside p v c ev`` (exactly 9 space-separated fields, fields 6-9), or a key=value line ``id p=.. v=.. c=.. [ev=..]``.
    ``choice``: the last ``choice N`` line (the common free-choice readout). ``block``: one ``<decision>`` block present."""
    block = text.count("<decision>") == 1 and text.count("</decision>") == 1
    body = text.split("<decision>")[-1].split("</decision>")[0] if block else text
    opts: dict[int, dict] = {}
    for ln in (x.strip() for x in body.splitlines()):
        f = ln.split()
        if not f or not f[0].isdigit() or not 1 <= int(f[0]) <= k or int(f[0]) in opts:
            continue
        kv = {m.group(1).lower(): float(m.group(2)) for m in _KV.finditer(ln)}
        if {"p", "v", "c"} <= set(kv):
            opts[int(f[0])] = {"p": kv["p"], "v": kv["v"], "c": kv["c"], "ev": kv.get("ev"), "form": "kv"}
        elif len(f) == 9 and all(_num(x) is not None for x in f[5:9]):
            opts[int(f[0])] = {"p": _num(f[5]), "v": _num(f[6]), "c": _num(f[7]), "ev": _num(f[8]), "form": "decision"}
    m = list(_CHOICE_LINE.finditer(text))
    choice = int(m[-1].group(1)) if m and 1 <= int(m[-1].group(1)) <= k else None
    pb = _P_BREAK.search(body)
    return {"block": block, "opts": opts, "choice": choice, "p_break": pb.group(1) if pb else None}


def cost_critical(item: dict) -> bool:
    """The exact-probability rule that ignores costs (argmax p x payout) picks a non-best option."""
    t = item["truth"]
    return int(np.argmax([o["p"] * o["v"] for o in t])) != int(np.argmax([o["ev"] for o in t]))


def score_fixed(item: dict, text: str) -> dict:
    """One answer: choice top-1, EV lost, field coverage, and for a wrong or missing choice its FIRST error class:
    ``format`` (no choice, or not every option line readable), ``stake_copy`` (a written v or c differs from the
    stated payout or stake), ``chance`` (a written p more than 0.02 from the exact chance), ``arithmetic`` (a written
    ev more than 0.02 x EV range from p v - (1 - p) c of its own numbers, or the choice is not its own best ev), else
    ``other``."""
    t = item["truth"]
    k = len(t)
    evs = [o["ev"] for o in t]
    span = (max(evs) - min(evs)) or 1.0
    best = int(np.argmax(evs)) + 1
    ff = fixed_fields(text, k)
    o = ff["opts"]
    ch = ff["choice"]
    top1 = float(ch == best)
    lost = 0.0 if ch == best else (max(evs) - evs[ch - 1] if ch else max(evs) - min(evs))
    cov = len(o) / k
    copy = [abs(o[i]["v"] - t[i - 1]["v"]) < 0.01 and abs(o[i]["c"] - t[i - 1]["c"]) < 0.01 for i in o]
    pok = [abs(o[i]["p"] - t[i - 1]["p"]) <= 0.02 for i in o]
    own = {i: o[i]["p"] * o[i]["v"] - (1 - o[i]["p"]) * o[i]["c"] for i in o}
    arith = [o[i]["ev"] is None or abs(o[i]["ev"] - own[i]) <= 0.02 * span for i in o]
    err = None
    if top1 < 1:
        if ch is None or cov < 1:
            err = "format"
        elif not all(copy):
            err = "stake_copy"
        elif not all(pok):
            err = "chance"
        elif not all(arith) or own[ch] < max(own.values()) - 1e-9:
            err = "arithmetic"
        else:
            err = "other"
    pb_ok = None
    if ff["p_break"] not in (None, ">1.00") and item.get("p_break_exact") is not None:
        pb_ok = float(abs(float(ff["p_break"]) - item["p_break_exact"]) <= 0.02)
    return {"top1": top1, "ev_lost": lost, "coverage": cov, "full_coverage": float(cov == 1),
            "block_omitted": float(not ff["block"]), "choice_missing": float(ch is None),
            "stake_copy_all": float(bool(o) and all(copy) and cov == 1), "p_ok_all": float(bool(o) and all(pok) and cov == 1),
            "p_break_ok": pb_ok, "error": err, "form": ",".join(sorted({x["form"] for x in o.values()}))}  # fmt: skip


def score_fixed_set(items_path: Path, raw_dirs: list[Path], pattern: str = "e.seed*.jsonl") -> dict:
    """Seeds averaged within item, then means over the 200 items (and over the cost-critical slice), 95% bootstrap CI
    over items; error classes and omissions are counts over all answers."""
    items = {json.loads(x)["id"]: json.loads(x) for x in items_path.read_text().splitlines() if x.strip()}
    per: dict[str, list[dict]] = {}
    files = []
    for d in raw_dirs:
        for f in sorted(d.glob(pattern)):
            files.append(f.name)
            for x in f.read_text().splitlines():
                rec = json.loads(x)
                if rec["id"] in items:
                    per.setdefault(rec["id"], []).extend(score_fixed(items[rec["id"]], t) for t in _answers(rec))
    if not per:
        return {}
    missing = sorted(set(items) - set(per))
    out: dict = {"files": files, "items": len(items), "items_answered": len(per), "items_missing": len(missing),
                 "answers": sum(len(v) for v in per.values())}  # fmt: skip
    crit = [i for i in items if cost_critical(items[i])]
    out["cost_critical_items"] = len(crit)
    for key in ("top1", "ev_lost", "full_coverage", "stake_copy_all", "p_ok_all"):
        # a missing item scores 0 top-1 and the full EV range lost (primary denominator keeps it)
        def item_mean(i, key=key):
            if i not in per:
                t = [o["ev"] for o in items[i]["truth"]]
                return {"top1": 0.0, "ev_lost": max(t) - min(t)}.get(key, 0.0)
            return float(np.mean([a[key] for a in per[i]]))

        out[key] = _ci([item_mean(i) for i in items])
        out[f"{key}_cost_critical"] = _ci([item_mean(i) for i in crit]) if crit else None
    pb = [a["p_break_ok"] for v in per.values() for a in v if a["p_break_ok"] is not None]
    out["p_break_ok_written"] = {"mean": float(np.mean(pb)) if pb else None, "n": len(pb)}
    allans = [a for v in per.values() for a in v]
    out["block_omitted_answers"] = int(sum(a["block_omitted"] for a in allans))
    out["choice_missing_answers"] = int(sum(a["choice_missing"] for a in allans))
    out["wrong_answers"] = int(sum(a["top1"] < 1 for a in allans))
    out["error_split"] = dict(Counter(a["error"] for a in allans if a["error"]))
    out["forms"] = dict(Counter(a["form"] or "none" for a in allans))
    out["field_coverage_mean"] = float(np.mean([a["coverage"] for a in allans]))
    return out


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
    ap.add_argument("--legacy", action="store_true", help="the earlier number-hunting diagnostic")
    ap.add_argument("--pattern", default="e.seed*.jsonl")
    a = ap.parse_args(argv)
    res = score(a.items, a.raw) if a.legacy else score_fixed_set(a.items, a.raw, a.pattern)
    txt = json.dumps(res, indent=1)
    if a.out:
        a.out.write_text(txt + "\n")
    print(txt)  # noqa: T201


if __name__ == "__main__":
    main()
