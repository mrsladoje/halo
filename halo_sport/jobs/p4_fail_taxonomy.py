"""Raw failure taxonomy for proxy_dice and copy_fresh-style suites (Phase 4, before sft-v5g; $0 CPU).

Per answer: option lines read from the LAST four numbers of each option line (p v c ev), the last ``choice N``.
Error flags (any) and the first error in the order format > v_copy > c_copy > p_err > arith > choice:
  format  no choice line or an option line without four trailing numbers
  v_copy  a written v differs from the stated gain (schema_suite.copied tolerance); c_copy likewise for the cost
  p_err   a written p more than P_TOL from the true p (dice 0.02: exact; football 0.10: an estimate)
  arith   a written ev more than 0.02 x EV range from p v - (1 - p) c of its own numbers
  choice  the choice is not the option with the best written ev
For each wrong v or c, the source of the written number: another column of the same row (named), the same column of
another option (row shift), the unscaled value (scaled items), or unknown. Buckets: max(v, c) magnitude of the item,
any negative true EV, descriptor presence.

    python -m halo_sport.jobs.p4_fail_taxonomy dice --items e.jsonl --raw DIR [--pattern e.seed*.jsonl]
    python -m halo_sport.jobs.p4_fail_taxonomy copy --suite DIR --raw DIR [--meta manifest.json] [--cells permuted:scaled]
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

NUM = re.compile(r"^[+-]?\d+(?:\.\d+)?$")
CHOICE = re.compile(r"^\W*choice\W*#?\s*(\d+)\b", re.I | re.M)
ORDER = ("format", "v_copy", "c_copy", "p_err", "arith", "choice")


def copied(w: float, s: float) -> bool:
    return abs(w - s) <= max(0.051, 0.01 * abs(s))


def table(prompt: str) -> tuple[list[str], list[list[str]]]:
    lines = prompt.split("OPTIONS\n", 1)[1].splitlines()
    if not lines[0].startswith("id "):  # summary layout: id key=value ...
        rows = []
        for ln in lines:
            f = ln.split()
            if not f or not f[0].isdigit():
                break
            rows.append([f[0], *(x.split("=", 1)[1] if "=" in x else x for x in f[1:])])
        head = ["id", *(x.split("=", 1)[0] for x in lines[0].split()[1:])]
        return head, rows
    head = lines[0].split()
    rows = []
    for ln in lines[1:]:
        f = ln.split()
        if not f or not f[0].isdigit():
            break
        rows.append(f)
    return head, rows


def parse(text: str, k: int) -> dict:
    body = text.split("<decision>")[-1].split("</decision>")[0]
    opts = {}
    for ln in body.splitlines():
        f = ln.split()
        if not f or not f[0].isdigit() or not 1 <= int(f[0]) <= k or int(f[0]) in opts:
            continue
        tail = [float(x) for x in f[-4:] if NUM.match(x)]
        if len(tail) == 4:
            head = [float(x) for x in f[1:-4] if NUM.match(x)]
            opts[int(f[0])] = dict(zip(("p", "v", "c", "ev"), tail, strict=False)) | {"pre": head}
    m = list(CHOICE.finditer(body))
    ch = int(m[-1].group(1)) if m else None
    return {"opts": opts, "choice": ch if ch and 1 <= ch <= k else None}


def source(w: float, j: int, col: str, head, rows, truth, scale, vcols) -> str:
    """Where a wrong written number came from."""
    row = rows[j]
    for name, x in zip(head, row, strict=False):
        if name in vcols.values() and name == vcols[col]:
            continue
        if NUM.match(x) and copied(w, float(x)):
            if name in vcols.values():
                return "other_stake_col"
            return f"col:{name}"
    for i, o in enumerate(truth):
        if i != j and copied(w, o[col]):
            return "row_shift"
    if scale and scale != 1.0 and copied(w, truth[j][col] / scale):
        return "unscaled"
    return "unknown"


def grade(item, text, head, rows, vcols, p_tol, scale=None):
    t = item["truth"]
    k = len(t)
    evs = [o["ev"] for o in t]
    span = (max(evs) - min(evs)) or 1.0
    best = item.get("best") or 1 + int(np.argmax(evs))
    r = parse(text, k)
    o = r["opts"]
    flags = {x: False for x in ORDER}
    srcs = []
    if r["choice"] is None or len(o) < k:
        flags["format"] = True
    for i, x in o.items():
        tr = t[i - 1]
        echo = any(copied(y, tr["v"]) for y in x["pre"]) and any(copied(y, tr["c"]) for y in x["pre"])
        if echo and not (copied(x["v"], tr["v"]) and copied(x["c"], tr["c"])):
            srcs.append("echo_then_misaligned")
        if not copied(x["v"], tr["v"]):
            flags["v_copy"] = True
            srcs.append("v:" + source(x["v"], i - 1, "v", head, rows, t, scale, vcols))
        if not copied(x["c"], tr["c"]):
            flags["c_copy"] = True
            srcs.append("c:" + source(x["c"], i - 1, "c", head, rows, t, scale, vcols))
        if abs(x["p"] - tr["p"]) > p_tol:
            flags["p_err"] = True
        own = x["p"] * x["v"] - (1 - x["p"]) * x["c"]
        # p is written to 2-3 decimals: allow its rounding (0.005 x (v + c)) on top of 0.02 x EV range
        if abs(x["ev"] - own) > 0.02 * span + 0.005 * (abs(x["v"]) + abs(x["c"])):
            flags["arith"] = True
    if o and r["choice"] in o and o[r["choice"]]["ev"] < max(x["ev"] for x in o.values()) - 1e-9:
        flags["choice"] = True
    first = next((x for x in ORDER if flags[x]), None)
    return {"top1": r["choice"] == best, "flags": flags, "first": first, "src": srcs,
            "complete": bool(o) and len(o) == k and not flags["v_copy"] and not flags["c_copy"]}


def mag_bucket(t):
    m = max(max(o["v"], o["c"]) for o in t)
    return "<2" if m < 2 else "2-10" if m < 10 else "10-50" if m < 50 else ">=50"


def summarize(recs: list[dict], show: list[tuple]) -> dict:
    out = {"answers": len(recs), "top1": round(float(np.mean([r["top1"] for r in recs])), 4),
           "copy_complete": round(float(np.mean([r["complete"] for r in recs])), 4)}
    wrong = [r for r in recs if not r["top1"]]
    out["wrong"] = len(wrong)
    out["first_error_on_wrong"] = dict(Counter(r["first"] or "none" for r in wrong))
    out["any_flag_all_answers"] = {x: round(float(np.mean([r["flags"][x] for r in recs])), 4) for x in ORDER}
    out["copy_error_sources"] = dict(Counter(s for r in recs for s in r["src"]).most_common(12))
    for b in ("mag", "neg_ev", "desc", "cell", "scale"):
        g = defaultdict(list)
        for r in recs:
            if b in r:
                g[r[b]].append(r)
        if g:
            out[f"by_{b}"] = {k: {"n": len(v), "top1": round(float(np.mean([x["top1"] for x in v])), 3),
                                  "complete": round(float(np.mean([x["complete"] for x in v])), 3),
                                  "first_err": dict(Counter(x["first"] or "none" for x in v if not x["top1"]))}
                              for k, v in sorted(g.items(), key=lambda kv: str(kv[0]))}
    out["examples"] = show
    return out


def rows_of(p: Path):
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def run_dice(a):
    items = {x["id"]: x for x in rows_of(a.items)}
    recs, show = [], []
    for f in sorted(a.raw.glob(a.pattern)):
        for rec in rows_of(f):
            it = items.get(rec["id"])
            if not it:
                continue
            head, rows = table(it["prompt"])
            for ans in rec["answers"]:
                g = grade(it, ans["text"], head, rows, {"v": "payout", "c": "stake"}, 0.02)
                g |= {"mag": mag_bucket(it["truth"]), "neg_ev": any(o["ev"] < 0 for o in it["truth"])}
                recs.append(g)
                if not g["top1"] and len(show) < a.show:
                    show.append((rec["id"], g["first"], g["src"][:4], ans["text"][:400]))
    return summarize(recs, show)


def run_copy(a):
    items = {x["id"]: x for x in rows_of(a.suite / "copy5d.jsonl")}
    meta = {}
    if a.meta:
        meta = {m["id"]: m for m in json.loads(a.meta.read_text()).get("items_meta", [])}
    names = json.loads(a.meta.read_text())["names"] if a.meta else ["boon", "bane"]
    recs, show = [], []
    for f in sorted(a.raw.glob("copy5d.seed*.jsonl")):
        for rec in rows_of(f):
            it = items.get(rec["id"])
            if not it:
                continue
            m = meta.get(rec["id"], {})
            sc = m.get("scale", 1.0)
            cell = f"{'permuted' if it['permuted'] else 'honest'}:{'scaled' if sc != 1.0 else 'unscaled'}"
            if a.cells and cell not in a.cells:
                continue
            head, rows = table(it["prompt"])
            for ans in rec["answers"]:
                nm = it.get("columns") or names
                g = grade(it, ans["text"], head, rows, {"v": nm[0], "c": nm[1]}, 0.10, sc)
                g |= {"mag": mag_bucket(it["truth"]), "neg_ev": any(o["ev"] < 0 for o in it["truth"]),
                      "desc": bool(m.get("descriptors")), "cell": cell, "scale": sc}
                recs.append(g)
                if not g["top1"] and len(show) < a.show:
                    show.append((rec["id"], cell, sc, g["first"], g["src"][:4], ans["text"][:400]))
    return summarize(recs, show)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dice")
    d.add_argument("--items", type=Path, required=True)
    d.add_argument("--raw", type=Path, required=True)
    d.add_argument("--pattern", default="e.seed*.jsonl")
    c = sub.add_parser("copy")
    c.add_argument("--suite", type=Path, required=True)
    c.add_argument("--raw", type=Path, required=True)
    c.add_argument("--meta", type=Path)
    c.add_argument("--cells", nargs="*")
    for p in (d, c):
        p.add_argument("--show", type=int, default=20)
        p.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    res = run_dice(a) if a.cmd == "dice" else run_copy(a)
    txt = json.dumps(res, indent=1, default=str)
    if a.out:
        a.out.write_text(txt + "\n")
    print(txt)  # noqa: T201


if __name__ == "__main__":
    main()
