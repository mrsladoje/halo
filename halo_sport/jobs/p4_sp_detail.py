"""Phase 4 Step 3: shared_prefix detail for the Probe table and Stop 2 (halo_sport.eval.shared_prefix items/answers).

- follow-edit per condition (5 conditions) with scene-bootstrap CIs (shared_prefix.score);
- verdict / ev_only / coherent follow-edit by tercile of |p - p_break| of the scene's unedited audit line (the
  challenger's written p against its break-even chance; ">1.00" counts as 1.00), cut points from all scenes;
- two deterministic baselines scored on the same items from the prefill text alone: ``printed_verdict`` (pick the
  option the last written verdict names: safe or chal; no verdict written -> no pick) and ``max_ev`` (pick the argmax of
  the written ev column of the prefill's option lines).

    python -m halo_sport.jobs.p4_sp_detail --items ev/s2/shared_prefix.jsonl --raw label=RAW_DIR ... --out json
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from halo_sport.eval import shared_prefix as sp

AUDIT = re.compile(r"audit safe=(\d+) chal=(\d+) p=([0-9.]+) ratio=\S+ p_break=(>?[0-9.]+) verdict=(\w+)")
OPT = re.compile(r"^(\d+) \S+ \S+ \S+ \S+ [0-9.]+ [0-9.]+ [0-9.]+ (-?[0-9.]+)$", re.M)


def _rows(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def gap_of(prefill: str) -> float | None:
    m = AUDIT.search(prefill)
    if not m:
        return None
    pb = 1.0 if m.group(4).startswith(">") else float(m.group(4))
    return abs(float(m.group(3)) - pb)


def baseline_pick(prefill: str, rule: str) -> int | None:
    if rule == "printed_verdict":
        ms = list(AUDIT.finditer(prefill))
        if not ms:
            return None
        m = ms[-1]
        return int(m.group(1)) if m.group(5) == "safe" else int(m.group(2)) if m.group(5) == "chal" else None
    evs = {int(a): float(b) for a, b in OPT.findall(prefill)}
    return max(evs, key=evs.get) if evs else None


def detail(items: list[dict], comps: dict) -> dict:
    gaps = {it["scene"]: gap_of(it["prefill"]) for it in items if it["condition"] == "unedited"}
    vals = sorted(g for g in gaps.values() if g is not None)
    cuts = np.quantile(vals, [1 / 3, 2 / 3]) if vals else (0, 0)
    ps = sp.per_scene(items, comps)
    out = {"score": sp.score(items, comps), "pbreak_gap_cuts": [round(float(c), 4) for c in cuts], "terciles": {}}
    for cond in sp.DISAGREE:
        sc = ps.get(cond, {})
        for t, (lo, hi) in enumerate(((-1, cuts[0]), (cuts[0], cuts[1]), (cuts[1], 9))):
            v = [x["edit"] for s, x in sc.items() if gaps.get(s) is not None and lo < gaps[s] <= hi]
            out["terciles"][f"{cond}:t{t + 1}"] = sp._boot(v) if v else None
    return out


def baselines(items: list[dict]) -> dict:
    res: dict = {}
    for rule in ("printed_verdict", "max_ev"):
        for cond in sp.CONDITIONS:
            its = [it for it in items if it["condition"] == cond]
            picks = [baseline_pick(it["prefill"], rule) for it in its]
            res[f"{rule}:{cond}"] = {
                "follow_edit": round(float(np.mean([p == it["edit_pick"] for p, it in zip(picks, its, strict=True)])), 4),
                "follow_engine": round(float(np.mean([p == it["engine_best"] for p, it in zip(picks, its, strict=True)])), 4),
                "no_pick": round(float(np.mean([p is None for p in picks])), 4), "n": len(its)}  # fmt: skip
    return res


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--items", type=Path, required=True)
    ap.add_argument("--raw", action="append", default=[], help="label=raw dir with shared_prefix.seed*.jsonl")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    items = _rows(a.items)
    res = {"baselines": baselines(items), "models": {}}
    for r in a.raw:
        label, d = r.split("=", 1)
        res["models"][label] = detail(items, sp.load_comps(Path(d)))
    a.out.write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(json.dumps({"baselines": {k: v["follow_edit"] for k, v in res["baselines"].items()},  # noqa: T201
                      "models": {k: {c: v["score"][c]["follow_edit"]["mean"] for c in v["score"]}
                                 for k, v in res["models"].items()}}, indent=1))  # fmt: skip


if __name__ == "__main__":
    main()
