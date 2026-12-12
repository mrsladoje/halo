"""Phase 4 HF Jobs spend: every job in the ledger (hf_run.sh / launch_grpo.sh append one line per submit), its stage
and running seconds from the HF Jobs API, priced per flavor ($/h, Dec 10: h200 5.00, h200x2 10.00). Running jobs count
up to now; the cap check compares the total with --cap.

A cancelled job (the GRPO vLLM servers, which their trainer cancels on exit) has no duration in the API (durations is
None, finished_at is None). Its running time is bounded from above by its paired trainer job (same network group):
server start -> the trainer's end (trainer start + running seconds, or finished_at). The trainer cancels the server at
TRAIN_END, before its own push and seal, so this bound is conservative. Without a pair: start -> start + timeout.
Such rows are marked 'ub' (upper bound).

    /Users/admin/.venvs/hfjobs/bin/python halo_sport/jobs/hf/hf_spend.py [--ledger ...] [--cap 185] [--json out]
"""
from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

PRICE = {"h200": 5.00, "h200x2": 10.00, "cpu-basic": 0.0, "cpu-upgrade": 0.03}


def _running_secs(j) -> float | None:
    d = j.durations
    secs = d.get("running_secs") if isinstance(d, dict) else getattr(d, "running_secs", None)
    return float(secs) if secs else None


def _end(j) -> datetime | None:
    if j.finished_at:
        return j.finished_at
    secs = _running_secs(j)
    if j.started_at and secs:
        return j.started_at + timedelta(seconds=secs)
    return None


def main() -> None:
    from huggingface_hub import HfApi  # noqa: PLC0415

    ap = argparse.ArgumentParser()
    ap.add_argument("--ledger", type=Path, default=Path("/Users/admin/Projects/white/data/phase4/hf/ledger.jsonl"))
    ap.add_argument("--cap", type=float, default=185.0)
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args()
    api = HfApi()
    led = [json.loads(x) for x in a.ledger.read_text().splitlines() if x.strip()]
    info = {e["job_id"]: api.inspect_job(job_id=e["job_id"]) for e in led}
    by_group: dict[str, list] = {}
    for jid, j in info.items():
        g = getattr(j.network, "group", None) if j.network else None
        if g:
            by_group.setdefault(g, []).append(jid)
    now = datetime.now(UTC)
    total = total_api = 0.0
    live = 0
    rows = []
    for e in led:
        j = info[e["job_id"]]
        st = j.status.stage
        secs, how = _running_secs(j), "api"
        if st == "RUNNING" and j.started_at:
            secs, how = (now - j.started_at).total_seconds(), "live"
        elif secs is None and j.started_at:
            g = getattr(j.network, "group", None) if j.network else None
            pair = [info[x] for x in by_group.get(g, []) if x != e["job_id"]]
            ends = [t for t in (_end(p) for p in pair) if t]
            if ends:
                secs, how = (max(ends) - j.started_at).total_seconds(), "ub:pair"
            elif any(p.status.stage == "RUNNING" for p in pair):
                secs, how = (now - j.started_at).total_seconds(), "ub:pair-live"
            else:
                secs, how = e.get("timeout_min", 60) * 60.0, "ub:timeout"
        secs = max(0.0, secs or 0.0)
        cost = secs / 3600 * PRICE.get(e["flavor"], 5.0)
        total += cost
        total_api += cost if how == "api" else 0.0
        live += st in ("RUNNING", "SCHEDULING")
        rows.append({"run": e["run"], "job_id": e["job_id"], "flavor": e["flavor"], "stage": st,
                     "minutes": round(secs / 60, 1), "cost": round(cost, 2), "how": how})  # fmt: skip
        print(f"{e['run']:40} {e['job_id']} {e['flavor']:6} {st:10} {secs / 60:7.1f} min  ${cost:6.2f}  {how}")  # noqa: T201
    print(f"TOTAL ${total:.2f} (API-measured ${total_api:.2f} + upper bounds ${total - total_api:.2f}) of the "  # noqa: T201
          f"${a.cap:.0f} Phase 4 cap (left ${a.cap - total:.2f}); live jobs: {live}")
    if a.json:
        a.json.write_text(json.dumps({"total": round(total, 2), "api": round(total_api, 2), "cap": a.cap,
                                      "live": live, "rows": rows}, indent=1) + "\n")  # fmt: skip


if __name__ == "__main__":
    main()
