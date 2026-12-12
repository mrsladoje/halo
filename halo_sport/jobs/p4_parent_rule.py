"""Phase 4 Step 1 RL-parent decision (phase4_hf_prompt.md, fixed before any v5e result): sft-v5e becomes the RL parent
ONLY if all three hold, else the parent stays sft-v5d:
  1. Gate 2 (gate2-v4) green: every run bar of the gate2 summary passes (rho_below_base is not run, as for sealed v5b/v5d)
  2. football dev skill does not regress vs sft-v5d: paired 95% CI of (v5e - v5d) includes 0 or lies above it, and the
     point estimate is >= -0.015
  3. unhinted complete copy on copy5e (the fourth reserved column pair, not used for the v5e design) is higher than
     v5d's (point estimate of the paired difference > 0)
Also writes the comparison tables (copy5d, pairs5d, shared-prefix probe, proxy_dice fixed-field) as development evidence.

    python -m halo_sport.jobs.p4_parent_rule --ev data/phase4/ev_p4 --v5e <eval out v5e> --v5e-c5e-v5d <eval out v5d> \
        --v5d <phase3 stage2 v5d eval dir> --out data/phase4/step1/parent_rule.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from halo_sport import evaluate as core
from halo_sport.eval import schema_suite as ss
from halo_sport.eval import shared_prefix as sp

SKILL_DROP_MAX = 0.015


def _rows(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def dev_grades(rows: dict, raw: Path) -> list[dict]:
    return [core.grade(rows[c["id"]], c["text"], c.get("finish_reason")) for c in _rows(raw)]


def mcnemar(a: list[bool], b: list[bool]) -> dict:
    return ss.mcnemar_exact([float(x) for x in a], [float(x) for x in b])


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ev", type=Path, required=True)
    ap.add_argument("--v5e", type=Path, required=True, help="v5e eval out (c5e, s2, g2, sp)")
    ap.add_argument("--v5d-c5e", type=Path, required=True, help="v5d eval out of this job (c5e)")
    ap.add_argument("--v5d", type=Path, required=True, help="phase 3 v5d eval out (s2, g2, sp)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    res: dict = {}

    g2 = json.loads((a.v5e / "g2" / "gate2_summary.json").read_text())
    checks = g2["verdict"]["checks"]
    run = {k: v for k, v in checks.items() if v.get("pass") is not None}
    res["gate2"] = {"checks": checks, "overall_reported": g2["verdict"]["overall"],
                    "green": all(v["pass"] for v in run.values()), "not_run": [k for k, v in checks.items() if v.get("pass") is None]}  # fmt: skip

    rows = {r["id"]: r for r in _rows(a.ev / "gate2" / "dev_rows.jsonl")}
    ge, gd = dev_grades(rows, a.v5e / "g2" / "sft" / "dev.jsonl"), dev_grades(rows, a.v5d / "g2" / "sft" / "dev.jsonl")
    sd = core.paired_skill_diff(ge, gd, n_boot=10000)
    be, bd = {g["id"]: bool(g["top1"]) for g in ge}, {g["id"]: bool(g["top1"]) for g in gd}
    ids = sorted(set(be) & set(bd))
    res["skill"] = {"v5e": float(np.mean([g["skill"] for g in ge])), "v5d": float(np.mean([g["skill"] for g in gd])),
                    "diff": sd["diff"], "ci95": sd["ci95"], "n": sd["n"],
                    "best_v5e": sum(be.values()), "best_v5d": sum(bd.values()),
                    "mcnemar_best": mcnemar([be[i] for i in ids], [bd[i] for i in ids]),
                    "pass": bool(sd["ci95"][1] >= 0 and sd["diff"] >= -SKILL_DROP_MAX)}  # fmt: skip

    ce, cd = ss.per_copy(a.ev / "c5e", a.v5e / "c5e"), ss.per_copy(a.ev / "c5e", a.v5d_c5e / "c5e")  # copy5e only

    def csum(cp: dict) -> dict:
        out = {}
        for part, sel in (("all", list(cp.values())), ("honest", [v for v in cp.values() if not v["permuted"]]),
                          ("permuted", [v for v in cp.values() if v["permuted"]])):  # fmt: skip
            out[part] = {k: ss.boot([v[k] for v in sel]) for k in ("copy_complete", "copy_per_cell", "valid", "top1")}
        return out

    keys = sorted(set(ce) & set(cd))
    c5e = {"copy5d_copy_complete": ss.paired({k: v["copy_complete"] for k, v in ce.items()}, {k: v["copy_complete"] for k, v in cd.items()}),
           "copy5d_complete_mcnemar": ss.mcnemar_exact([ce[k]["complete_majority"] for k in keys], [cd[k]["complete_majority"] for k in keys])}  # fmt: skip
    res["copy5e"] = {"v5e": csum(ce), "v5d": csum(cd), "paired_complete": c5e["copy5d_copy_complete"],
                     "paired_per_cell": ss.paired({k: v["copy_per_cell"] for k, v in ce.items()}, {k: v["copy_per_cell"] for k, v in cd.items()}),
                     "mcnemar": c5e["copy5d_complete_mcnemar"]}  # fmt: skip
    res["copy5e"]["pass"] = bool(c5e["copy5d_copy_complete"]["delta"] > 0)

    res["s2_v5e"] = ss.score(a.ev / "s2", a.v5e / "s2")
    res["s2_v5d"] = ss.score(a.ev / "s2", a.v5d / "s2")
    res["s2_compare"] = ss.compare(a.ev / "s2", a.v5e / "s2", a.v5d / "s2")
    items = a.ev / "s2" / "shared_prefix.jsonl"
    sp_items = _rows(items)
    res["shared_prefix_v5e"] = sp.score(sp_items, sp.load_comps(a.v5e / "s2"))
    res["shared_prefix_v5d"] = sp.score(sp_items, sp.load_comps(a.v5d / "s2"))
    res["promote_v5e"] = bool(res["gate2"]["green"] and res["skill"]["pass"] and res["copy5e"]["pass"])
    res["rl_parent"] = "sft-v5e" if res["promote_v5e"] else "sft-v5d"
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(json.dumps({"gate2_green": res["gate2"]["green"], "not_run": res["gate2"]["not_run"],  # noqa: T201
                      "skill": {k: res["skill"][k] for k in ("v5e", "v5d", "diff", "ci95", "mcnemar_best", "pass")},
                      "copy5e": {"v5e": res["copy5e"]["v5e"]["all"]["copy_complete"], "v5d": res["copy5e"]["v5d"]["all"]["copy_complete"],
                                 "paired": res["copy5e"]["paired_complete"], "mcnemar": res["copy5e"]["mcnemar"], "pass": res["copy5e"]["pass"]},
                      "rl_parent": res["rl_parent"]}, indent=1, default=float))  # fmt: skip


if __name__ == "__main__":
    main()
