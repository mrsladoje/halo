"""Phase 4 HF Jobs spend: every job in the ledger (hf_run.sh / launch_grpo.sh append one line per submit), its stage
and running seconds from `hf jobs inspect`, priced per flavor ($/h from `hf jobs hardware`, Dec 10: h200 5.00,
h200x2 10.00). Running jobs count up to now; the cap check compares the total with --cap.

    /Users/admin/.venvs/hfjobs/bin/python halo_sport/jobs/hf/hf_spend.py [--ledger ...] [--cap 130]
"""
from __future__ import annotations

import argparse
import ast
import json
import subprocess
from pathlib import Path

PRICE = {"h200": 5.00, "h200x2": 10.00, "cpu-basic": 0.0, "cpu-upgrade": 0.03}
HF = "/Users/admin/.venvs/hfjobs/bin/hf"


def inspect(job_id: str) -> dict:
    out = subprocess.run([HF, "jobs", "inspect", job_id], capture_output=True, text=True, check=False).stdout
    lines = [x for x in out.splitlines() if x.strip()]
    if len(lines) < 2:
        return {}
    head, row = lines[0].split("\t"), lines[1].split("\t")
    d = dict(zip(head, row, strict=False))
    res = {"started_at": d.get("started_at", "")}
    for k in ("status", "durations"):
        try:
            res[k] = ast.literal_eval(d.get(k, "{}"))
        except (ValueError, SyntaxError):
            res[k] = {}
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ledger", type=Path, default=Path("/Users/admin/Projects/white/data/phase4/hf/ledger.jsonl"))
    ap.add_argument("--cap", type=float, default=130.0)
    a = ap.parse_args()
    total = 0.0
    live = 0
    for line in a.ledger.read_text().splitlines():
        if not line.strip():
            continue
        j = json.loads(line)
        info = inspect(j["job_id"])
        st = info.get("status", {}).get("stage", "?")
        secs = float(info.get("durations", {}).get("running_secs") or 0)
        if st == "RUNNING" and info.get("started_at"):
            from datetime import datetime, timezone  # noqa: PLC0415
            secs = max(secs, (datetime.now(timezone.utc) - datetime.fromisoformat(info["started_at"])).total_seconds())
        cost = secs / 3600 * PRICE.get(j["flavor"], 5.0)
        total += cost
        live += st in ("RUNNING", "SCHEDULING")
        print(f"{j['run']:40} {j['job_id']} {j['flavor']:6} {st:10} {secs / 60:7.1f} min  ${cost:6.2f}")
    print(f"TOTAL ${total:.2f} of the ${a.cap:.0f} Phase 4 cap (left ${a.cap - total:.2f}); live jobs: {live}")


if __name__ == "__main__":
    main()
