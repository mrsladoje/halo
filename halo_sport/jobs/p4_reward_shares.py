"""Phase 4 Step 3, Stop 2 signal audit add-on: realized reward shares and masked groups per training half.

Every training answer is regraded against its pool row (``evaluate.grade``). Within each group (same step, same
prompt) the reward variance is split by part: share_k = sum cov(w_k * part_k, reward) / sum var(reward), with the
arm's weights w. The shares of the six parts plus ``other`` (validity floor, terms outside the parts) sum to 1.
Masked groups = mean ``degenerate_group_frac`` of the training log. Halves: steps 1-30 and 31-60.

    python -m halo_sport.jobs.p4_reward_shares --run NAME=<completions dir>:<pool dir>:<trainer log>:<weights json> \
        [--run ...] --out shares.json
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from halo_sport import evaluate as core
from halo_sport.jobs.build_pool_v4 import PARTS
from halo_sport.jobs.p4_signal_audit import _match, _rows


def log_halves(log: Path) -> dict:
    out = {"1-30": [], "31-60": []}
    for line in log.read_text(errors="replace").splitlines():
        if not line.startswith("STEP "):
            continue
        f = dict(re.findall(r"(\w+)=([-\d.e+]+)", line))
        s = int(line.split()[1])
        if 1 <= s <= 60:
            out["1-30" if s <= 30 else "31-60"].append(f)
    return {h: {"steps": len(v),
                "masked_groups": round(float(np.mean([float(x.get("degenerate_group_frac", 0)) for x in v])), 4),
                "clipped_steps": int(sum(float(x.get("clipped", 0)) > 0 for x in v)),
                "valid_mean": round(float(np.mean([float(x["valid"]) for x in v])), 4)} for h, v in out.items() if v}  # fmt: skip


def shares(comp: Path, pool: Path, w: dict) -> dict:
    import pyarrow.parquet as pq  # noqa: PLC0415

    rows = _rows(pool)
    wv = np.array([float(w.get(p.removeprefix("r_"), 0.0)) for p in PARTS])
    acc = {"1-30": {}, "31-60": {}}
    for f in sorted(comp.glob("completions_*/rank*.parquet")):
        for r in pq.read_table(f).to_pylist():
            s = int(r["step"])
            if not 1 <= s <= 60:
                continue
            row = _match(r["prompt"], rows)
            if row is None:
                continue
            g = core.grade(row, r["completion"])
            parts = np.array([float(g[p]) for p in PARTS]) if g.get("valid") else np.zeros(len(PARTS))
            acc["1-30" if s <= 30 else "31-60"].setdefault((s, row["id"]), []).append((wv * parts, float(r["environment_reward"])))
    out = {}
    for h, groups in acc.items():
        cov, var = np.zeros(len(PARTS)), 0.0
        for xs in groups.values():
            if len(xs) < 2:
                continue
            c = np.array([x[0] for x in xs])
            rw = np.array([x[1] for x in xs])
            rc = rw - rw.mean()
            cov += ((c - c.mean(axis=0)) * rc[:, None]).sum(axis=0)
            var += float((rc**2).sum())
        sh = {p: round(float(cov[k] / var), 4) if var else None for k, p in enumerate(PARTS)}
        sh["other"] = round(1 - sum(v for v in sh.values() if v is not None), 4) if var else None
        out[h] = {"groups": len(groups), "reward_var_sum": round(var, 4), "shares": sh}
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    res = {}
    for spec in a.run:
        name, rest = spec.split("=", 1)
        comp, pool, log, wj = rest.split(":", 3)
        w = json.loads(wj)
        res[name] = {"weights": w, "log": log_halves(Path(log)), "reward": shares(Path(comp), Path(pool), w)}
        print(name, json.dumps(res[name]["log"]), json.dumps({h: v["shares"] for h, v in res[name]["reward"].items()}))  # noqa: T201
    a.out.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
