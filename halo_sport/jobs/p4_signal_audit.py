"""Phase 4 Step 3, Step 0 item 1: the RL signal audit of a GRPO run and the matched gradient clip.

Reads the run's saved rollouts (completions/completions_<step>/rank*.parquet: step, prompt, completion,
environment_reward = Halo grade (R + 1) / 2, advantage) and its trainer_state.json (grad_norm per step). Per step:
pre-clip grad_norm, outcome/valid, answers, invalid answers (grade < 0.5, i.e. R = -1: every valid R lies in [0, 1]),
summed squared advantage and the invalid answers' share of it. Every invalid answer is listed with its row type and
first parser error (evaluate.grade 'reason', re-graded against the pool row the prompt matches).

  uv run --no-project --with pyarrow --with numpy python -m halo_sport.jobs.p4_signal_audit \
      --run 777=<comp dir>:<trainer_state.json>:<pool dir> --run 778=... --out <json>
The clip: max_grad_norm = 4 x median(grad_norm over the pilot steps with outcome/valid == 1).
"""

from __future__ import annotations

import argparse
import glob
import json
from collections import Counter
from pathlib import Path

import numpy as np


def _rows(pool: Path) -> dict[str, dict]:
    out = {}
    for f in ("grpo.jsonl", "val.jsonl"):
        p = pool / f
        if p.exists():
            for line in p.open():
                r = json.loads(line)
                out[r["prompt"].strip()] = r
    meta = {}
    if (pool / "pool_meta.jsonl").exists():
        meta = {json.loads(x)["id"]: json.loads(x) for x in (pool / "pool_meta.jsonl").open()}
    for r in out.values():
        m = meta.get(r["id"], {})
        r.setdefault("type", m.get("type")), r.setdefault("family", m.get("family"))
    return out


def _match(prompt: str, rows: dict[str, dict]) -> dict | None:
    p = prompt.strip()
    if p in rows:
        return rows[p]
    k = p.rfind("<start_of_turn>user")  # chat-rendered prompt: take the user turn
    if k >= 0:
        q = p[k:].split("\n", 1)[-1].split("<end_of_turn>")[0].strip()
        if q in rows:
            return rows[q]
    for key, r in rows.items():  # fallback: the stored prompt ends with the row prompt
        if p.endswith(key):
            return r
    return None


def audit(comp: Path, state: Path, pool: Path) -> dict:
    import pyarrow.parquet as pq  # noqa: PLC0415

    from halo_sport import evaluate as core  # noqa: PLC0415

    rows = _rows(pool)
    hist = {h["step"]: h for h in json.load(state.open())["log_history"] if "grad_norm" in h}
    steps: dict[int, dict] = {}
    invalid, unmatched = [], 0
    for f in sorted(glob.glob(str(comp / "completions_*" / "rank*.parquet"))):
        for r in pq.read_table(f).to_pylist():
            s = steps.setdefault(int(r["step"]), {"answers": 0, "invalid": 0, "sq_adv": 0.0, "sq_adv_invalid": 0.0})
            a2 = float(r["advantage"]) ** 2
            s["answers"] += 1
            s["sq_adv"] += a2
            if float(r["environment_reward"]) < 0.5:
                s["invalid"] += 1
                s["sq_adv_invalid"] += a2
                row = _match(r["prompt"], rows)
                if row is None:
                    unmatched += 1
                    invalid.append({"step": int(r["step"]), "row": None, "reason": "unmatched prompt"})
                    continue
                g = core.grade(row, r["completion"])
                invalid.append({"step": int(r["step"]), "id": row["id"], "type": row.get("type"),
                                "family": row.get("family"), "layout": row.get("layout"), "valid_regrade": g["valid"],
                                "reason": g.get("reason"), "grade": float(r["environment_reward"]),
                                "advantage": float(r["advantage"]), "tail": r["completion"][-160:]})  # fmt: skip
    per_step = []
    for st in sorted(set(steps) | set(hist)):
        s, h = steps.get(st, {}), hist.get(st, {})
        per_step.append({"step": st, "grad_norm": h.get("grad_norm"), "valid": h.get("outcome/valid"),
                         "answers": s.get("answers", 0), "invalid": s.get("invalid", 0),
                         "sq_adv": round(s.get("sq_adv", 0.0), 6),
                         "invalid_share_sq_adv": round(s["sq_adv_invalid"] / s["sq_adv"], 4) if s.get("sq_adv") else None})  # fmt: skip
    tot = sum(s["sq_adv"] for s in steps.values())
    tot_inv = sum(s["sq_adv_invalid"] for s in steps.values())
    gn_valid = [p["grad_norm"] for p in per_step if p["grad_norm"] is not None and p["valid"] == 1.0]
    gn_all = [p["grad_norm"] for p in per_step if p["grad_norm"] is not None]
    return {
        "answers": sum(s["answers"] for s in steps.values()),
        "invalid_answers": len(invalid),
        "invalid_share_sq_adv": round(tot_inv / tot, 4) if tot else None,
        "unmatched_invalid": unmatched,
        "grad_norm_median_valid1": float(np.median(gn_valid)) if gn_valid else None,
        "grad_norm_median_all": float(np.median(gn_all)) if gn_all else None,
        "grad_norm_max": max(gn_all) if gn_all else None,
        "grad_norm_max_step": max(per_step, key=lambda p: p["grad_norm"] or 0)["step"] if gn_all else None,
        "steps_valid1": len(gn_valid),
        "invalid_by_type": dict(Counter(f"{i.get('type')}/{i.get('family')}" for i in invalid)),
        "invalid_by_reason": dict(Counter(str(i.get("reason")) for i in invalid)),
        "per_step": per_step,
        "invalid": invalid,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="name=comp_dir:trainer_state.json:pool_dir")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    res = {}
    for spec in a.run:
        name, rest = spec.split("=", 1)
        comp, state, pool = (Path(x) for x in rest.split(":"))
        res[name] = audit(comp, state, pool)
    gv = [g for r in res.values() for g in (p["grad_norm"] for p in r["per_step"] if p["valid"] == 1.0) if g is not None]
    all_ans = sum(r["answers"] for r in res.values())
    tot_sq = sum(p["sq_adv"] for r in res.values() for p in r["per_step"])
    inv_sq = sum(p["sq_adv"] * (p["invalid_share_sq_adv"] or 0) for r in res.values() for p in r["per_step"])
    res["pooled"] = {"answers": all_ans, "invalid_answers": sum(r["invalid_answers"] for r in res.values()),
                     "invalid_share_sq_adv": round(inv_sq / tot_sq, 4) if tot_sq else None,
                     "grad_norm_median_valid1": float(np.median(gv)), "steps_valid1": len(gv),
                     "max_grad_norm": round(4 * float(np.median(gv)), 6),
                     "rule": "max_grad_norm = 4 x median(pre-clip grad_norm over pilot steps with outcome/valid == 1)"}  # fmt: skip
    a.out.write_text(json.dumps(res, indent=1))
    for k, r in res.items():
        print(k, json.dumps({x: r[x] for x in r if x not in ("per_step", "invalid")}))  # noqa: T201


if __name__ == "__main__":
    main()
