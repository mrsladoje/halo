"""Phase 4 one-shot sft-v5f promotion rule (user, Dec 10, fixed before the v5f run; no retry if it fails).
sft-v5f becomes the RL parent ONLY if all hold, else the parent is sft-v5d:
  1. Gate 2 green: every run bar passes (valid, R_arith/R_why/R_audit, 0/0 leaks, |dMMLU| <= 1.5, |dIFEval| <= 2.0,
     rho gap); rho_below_base is not run (as for the sealed v5b/v5d/v5e)
  2. dev skill >= 0.750 AND the paired 95% CI of (v5f - v5d) includes 0 or lies above it
  3. complete copy copy5d > 0.836 AND copy5e > 0.444 (v5d point estimates), and cdev unhinted copy/answer >= 0.95

    python -m halo_sport.jobs.p4_v5f_rule --ev data/phase4/ev_p4 --v5f <eval out> --v5d <phase3 v5d eval dir> \
        --v5d-c5e <step1 v5d eval out> --out data/phase4/step1b/v5f_rule.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from halo_sport import evaluate as core
from halo_sport.eval import schema_suite as ss
from halo_sport.eval import shared_prefix as sp
from halo_sport.jobs import spike
from halo_sport.jobs.p4_parent_rule import _rows, dev_grades, mcnemar

BARS = {"skill_min": 0.750, "copy5d_gt": 0.836, "copy5e_gt": 0.444, "cdev_min": 0.95}


def copy_summary(suite: Path, raw: Path) -> dict:
    cp = ss.per_copy(suite, raw)
    return {k: ss.boot([v[k] for v in cp.values()]) for k in ("copy_complete", "copy_per_cell", "valid", "top1")} | {
        "permuted_complete": ss.boot([v["copy_complete"] for v in cp.values() if v["permuted"]])}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ev", type=Path, required=True)
    ap.add_argument("--v5f", type=Path, required=True)
    ap.add_argument("--v5d", type=Path, required=True)
    ap.add_argument("--v5d-c5e", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    r: dict = {"bars": BARS}
    g2 = json.loads((a.v5f / "g2" / "gate2_summary.json").read_text())
    checks = g2["verdict"]["checks"]
    r["gate2"] = {"checks": checks, "green": all(v["pass"] for v in checks.values() if v.get("pass") is not None)}
    rows = {x["id"]: x for x in _rows(a.ev / "gate2" / "dev_rows.jsonl")}
    gf, gd = dev_grades(rows, a.v5f / "g2" / "sft" / "dev.jsonl"), dev_grades(rows, a.v5d / "g2" / "sft" / "dev.jsonl")
    d = core.paired_skill_diff(gf, gd, n_boot=10000)
    bf, bd = {g["id"]: bool(g["top1"]) for g in gf}, {g["id"]: bool(g["top1"]) for g in gd}
    ids = sorted(set(bf) & set(bd))
    skill = float(np.mean([g["skill"] for g in gf]))
    r["skill"] = {"v5f": skill, "v5d": float(np.mean([g["skill"] for g in gd])), "diff": d["diff"], "ci95": d["ci95"],
                  "mcnemar_best": mcnemar([bf[i] for i in ids], [bd[i] for i in ids]),
                  "pass": bool(skill >= BARS["skill_min"] and d["ci95"][1] >= 0)}  # fmt: skip
    c5d, c5e = copy_summary(a.ev / "s2", a.v5f / "s2"), copy_summary(a.ev / "c5e", a.v5f / "c5e")
    sc = spike.score(argparse.Namespace(inputs=str(a.ev / "spike"), raw=str(a.v5f / "sp"), sft="", out=a.out.parent / "sp_v5f.json"))
    cdev = sc["cdev"]["columns"]["copy_per_answer"]["mean"]
    r["copy"] = {"copy5d": c5d, "copy5e": c5e, "cdev_unhinted_copy_per_answer": cdev,
                 "copy5d_vs_v5d": ss.paired({k: v["copy_complete"] for k, v in ss.per_copy(a.ev / "s2", a.v5f / "s2").items()},
                                            {k: v["copy_complete"] for k, v in ss.per_copy(a.ev / "s2", a.v5d / "s2").items()}),
                 "copy5e_vs_v5d": ss.paired({k: v["copy_complete"] for k, v in ss.per_copy(a.ev / "c5e", a.v5f / "c5e").items()},
                                            {k: v["copy_complete"] for k, v in ss.per_copy(a.ev / "c5e", a.v5d_c5e / "c5e").items()}),
                 "pass": bool(c5d["copy_complete"]["mean"] > BARS["copy5d_gt"] and c5e["copy_complete"]["mean"] > BARS["copy5e_gt"]
                              and cdev >= BARS["cdev_min"])}  # fmt: skip
    r["s2_v5f"] = ss.score(a.ev / "s2", a.v5f / "s2")
    r["s2_vs_v5d"] = ss.compare(a.ev / "s2", a.v5f / "s2", a.v5d / "s2")
    r["shared_prefix_v5f"] = sp.score(_rows(a.ev / "s2" / "shared_prefix.jsonl"), sp.load_comps(a.v5f / "s2"))
    r["promote_v5f"] = bool(r["gate2"]["green"] and r["skill"]["pass"] and r["copy"]["pass"])
    r["rl_parent"] = "sft-v5f" if r["promote_v5f"] else "sft-v5d"
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(r, indent=1, default=float) + "\n")
    print(json.dumps({"gate2_green": r["gate2"]["green"], "skill": {k: r["skill"][k] for k in ("v5f", "diff", "ci95", "mcnemar_best", "pass")},  # noqa: T201
                      "copy5d": c5d["copy_complete"], "copy5e": c5e["copy_complete"], "cdev": cdev,
                      "copy5d_vs_v5d": r["copy"]["copy5d_vs_v5d"], "copy5e_vs_v5d": r["copy"]["copy5e_vs_v5d"],
                      "copy_pass": r["copy"]["pass"], "rl_parent": r["rl_parent"]}, indent=1, default=float))  # fmt: skip


if __name__ == "__main__":
    main()
