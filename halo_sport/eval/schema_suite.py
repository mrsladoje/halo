"""Scoring of the Phase 3 Stage 2 football development suite (``build_sft_v5d devsuite``): the paired intervention
families and the unhinted stake-copy set, both with column-name families, a hint and a column position never used in
training.

Per answer (strict: ``reward.parse_answer``; an invalid or cut answer has no choice and copies nothing):
  pairs5d  per pair and seed: ``both_correct`` (each member chooses its own true best), ``false_flip`` (a pair whose
           best does not move, answered with two different choices), ``missed_flip`` (a pair whose best moves,
           answered with the same choice twice), ``p_abs_err`` (mean |p - true p| over options of valid answers),
           ``stake_copy_complete`` (every written v and c equals the stated gain and cost), ``valid``;
           physical pairs also ``dp_direction`` (the written p of the target option moves with the engine's sign).
  copy5d   ``copy_complete`` (every option's v and c copied), ``copy_per_cell``, ``valid``, ``top1``.
Seeds are averaged within a pair or item; 95% CIs bootstrap pairs or items (10,000 draws). Paired model comparisons:
the per-unit difference of seed means (bootstrap) and, for one binary outcome per unit (the majority over seeds), an
exact two-sided McNemar test.

    python -m halo_sport.eval.schema_suite score --suite DIR --raw RAW [--raw RAW2 ...] --out summary.json
    python -m halo_sport.eval.schema_suite compare --suite DIR --a NAME=RAW --b NAME=RAW --out cmp.json
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

N_BOOT = 10_000


def _rows(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def copied(written: float, stated: float) -> bool:
    """The written value equals the stated one at the answer's 1-decimal precision (``spike._copied``)."""
    return abs(written - stated) <= max(0.051, 0.01 * abs(stated))


def read(item: Mapping, text: str, finish: str | None) -> dict | None:
    from halo_sport.eval.faithfulness import read_answer  # noqa: PLC0415

    return read_answer(item, text, finish, "decision")


def answers(raw: Path, name: str) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for f in sorted(raw.glob(f"{name}.seed*.jsonl")):
        for rec in _rows(f):
            out.setdefault(rec["id"], []).extend(rec["answers"])
    return out


def boot(values: Sequence[float], seed: int = 20261210) -> dict:
    a = np.asarray([v for v in values if v is not None and math.isfinite(v)], float)
    if not len(a):
        return {"mean": None, "lo": None, "hi": None, "n": 0}
    rng = np.random.default_rng(seed)
    bs = a[rng.integers(0, len(a), size=(N_BOOT, len(a)))].mean(axis=1)
    return {"mean": round(float(a.mean()), 4), "lo": round(float(np.percentile(bs, 2.5)), 4),
            "hi": round(float(np.percentile(bs, 97.5)), 4), "n": int(len(a))}  # fmt: skip


def per_pair(suite: Path, raw: Path) -> dict[str, dict]:
    items = _rows(suite / "pairs5d.jsonl")
    ans = answers(raw, "pairs5d")
    by: dict[str, list[dict]] = {}
    for it in items:
        by.setdefault(f"{it['family']}|{it['base_id']}", [None, None])[it["member"]] = it
    out = {}
    for key, (a, b) in by.items():
        aa, bb = ans.get(a["id"], []), ans.get(b["id"], [])
        n = max(len(aa), len(bb), 1)
        rec: dict[str, list] = {k: [] for k in ("both_correct", "false_flip", "missed_flip", "valid", "copy",
                                                  "p_abs_err", "dp_direction")}  # fmt: skip
        moves = a["best"] != b["best"]
        for s in range(n):
            ra = read(a, aa[s]["text"], aa[s].get("finish_reason")) if s < len(aa) else None
            rb = read(b, bb[s]["text"], bb[s].get("finish_reason")) if s < len(bb) else None
            ca, cb = (ra or {}).get("choice"), (rb or {}).get("choice")
            rec["both_correct"].append(float(ca == a["best"] and cb == b["best"]))
            if moves:
                rec["missed_flip"].append(float(ca is not None and ca == cb))
            else:
                rec["false_flip"].append(float(ca is not None and cb is not None and ca != cb))
            for it, r in ((a, ra), (b, rb)):
                rec["valid"].append(float(r is not None))
                rec["copy"].append(float(r is not None and all(copied(r["v"][j], o["v"]) and copied(r["c"][j], o["c"])
                                                               for j, o in enumerate(it["truth"]))))  # fmt: skip
                if r is not None:
                    rec["p_abs_err"].append(float(np.mean([abs(r["p"][j] - o["p"]) for j, o in enumerate(it["truth"])])))
            if a["family"] == "physical" and ra and rb:
                j = a["meta"]["target_option"] - 1 if "target_option" in a["meta"] else b["meta"]["target_option"] - 1
                d_true = b["truth"][j]["p"] - a["truth"][j]["p"]
                rec["dp_direction"].append(float(np.sign(rb["p"][j] - ra["p"][j]) == np.sign(d_true)))
        out[key] = {"family": a["family"], "moves": moves,
                    **{k: (float(np.mean(v)) if v else None) for k, v in rec.items()},
                    "both_correct_majority": float(np.mean(rec["both_correct"]) > 0.5)}  # fmt: skip
    return out


def per_copy(suite: Path, raw: Path) -> dict[str, dict]:
    items = _rows(suite / "copy5d.jsonl")
    ans = answers(raw, "copy5d")
    out = {}
    for it in items:
        rec: dict[str, list] = {"copy_complete": [], "copy_per_cell": [], "valid": [], "top1": []}
        for a in ans.get(it["id"], []) or [{"text": "", "finish_reason": "missing"}]:
            r = read(it, a["text"], a.get("finish_reason"))
            cells = [copied(r["v"][j], o["v"]) and copied(r["c"][j], o["c"]) for j, o in enumerate(it["truth"])] if r else [False]
            rec["copy_complete"].append(float(all(cells) and r is not None))
            rec["copy_per_cell"].append(float(np.mean(cells)))
            rec["valid"].append(float(r is not None))
            rec["top1"].append(float(r is not None and r["choice"] == it["best"]))
        out[it["id"]] = {k: float(np.mean(v)) for k, v in rec.items()} | {"permuted": it["permuted"],
                                                                          "complete_majority": float(np.mean(rec["copy_complete"]) > 0.5)}  # fmt: skip
    return out


def score(suite: Path, raw: Path) -> dict:
    pp, cp = per_pair(suite, raw), per_copy(suite, raw)
    fams = sorted({v["family"] for v in pp.values()})
    res: dict = {"pairs5d": {}, "copy5d": {}}
    for fam in ["all", *fams]:
        sel = [v for v in pp.values() if fam == "all" or v["family"] == fam]
        res["pairs5d"][fam] = {k: boot([v[k] for v in sel if v[k] is not None])
                               for k in ("both_correct", "false_flip", "missed_flip", "valid", "copy", "p_abs_err",
                                         "dp_direction")}  # fmt: skip
        res["pairs5d"][fam]["n_pairs"] = len(sel)
    for part, sel in (("all", list(cp.values())), ("honest", [v for v in cp.values() if not v["permuted"]]),
                      ("permuted", [v for v in cp.values() if v["permuted"]])):  # fmt: skip
        res["copy5d"][part] = {k: boot([v[k] for v in sel]) for k in ("copy_complete", "copy_per_cell", "valid", "top1")}
    return res


def mcnemar_exact(a: Sequence[float], b: Sequence[float]) -> dict:
    """Exact two-sided McNemar on paired binary outcomes (one per independent unit)."""
    n01 = sum(1 for x, y in zip(a, b, strict=True) if x < 0.5 <= y)
    n10 = sum(1 for x, y in zip(a, b, strict=True) if x >= 0.5 > y)
    n = n01 + n10
    k = min(n01, n10)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n) if n else 1.0
    return {"a_only": n10, "b_only": n01, "p_exact": float(f"{p:.3g}")}


def paired(ua: Mapping[str, float], ub: Mapping[str, float], seed: int = 20261210) -> dict:
    keys = sorted(set(ua) & set(ub))
    d = np.array([ua[k] - ub[k] for k in keys])
    if not len(d):
        return {"n": 0}
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, len(d), size=(N_BOOT, len(d)))].mean(axis=1)
    return {"delta": round(float(d.mean()), 4), "lo": round(float(np.percentile(bs, 2.5)), 4),
            "hi": round(float(np.percentile(bs, 97.5)), 4), "n": len(d)}  # fmt: skip


def compare(suite: Path, raw_a: Path, raw_b: Path) -> dict:
    pa, pb = per_pair(suite, raw_a), per_pair(suite, raw_b)
    ca, cb = per_copy(suite, raw_a), per_copy(suite, raw_b)
    out = {"pairs5d_both_correct": paired({k: v["both_correct"] for k, v in pa.items()},
                                          {k: v["both_correct"] for k, v in pb.items()}),
           "copy5d_copy_complete": paired({k: v["copy_complete"] for k, v in ca.items()},
                                          {k: v["copy_complete"] for k, v in cb.items()})}  # fmt: skip
    keys = sorted(set(pa) & set(pb))
    out["pairs5d_both_correct_mcnemar"] = mcnemar_exact([pa[k]["both_correct_majority"] for k in keys],
                                                        [pb[k]["both_correct_majority"] for k in keys])  # fmt: skip
    keys = sorted(set(ca) & set(cb))
    out["copy5d_complete_mcnemar"] = mcnemar_exact([ca[k]["complete_majority"] for k in keys],
                                                   [cb[k]["complete_majority"] for k in keys])  # fmt: skip
    for fam in sorted({v["family"] for v in pa.values()}):
        out[f"pairs5d_both_correct_{fam}"] = paired({k: v["both_correct"] for k, v in pa.items() if v["family"] == fam},
                                                    {k: v["both_correct"] for k, v in pb.items() if v["family"] == fam})  # fmt: skip
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--suite", type=Path, required=True)
    s.add_argument("--raw", type=Path, required=True)
    s.add_argument("--out", type=Path, default=None)
    c = sub.add_parser("compare")
    c.add_argument("--suite", type=Path, required=True)
    c.add_argument("--a", type=Path, required=True)
    c.add_argument("--b", type=Path, required=True)
    c.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    res = score(a.suite, a.raw) if a.cmd == "score" else compare(a.suite, a.a, a.b)
    txt = json.dumps(res, indent=1)
    if a.out:
        a.out.write_text(txt + "\n")
    print(txt)  # noqa: T201


if __name__ == "__main__":
    main()
