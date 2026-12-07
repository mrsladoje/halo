"""Gate 1c smoke data from one ``generate_dataset`` rows.jsonl (calibration matches only): ``sft.jsonl`` (system,
user, assistant conversations), ``grpo.jsonl`` (``env.grpo_record`` rows for ``kscev_decision``) and
``parity20.jsonl`` (20 rows spread over the 3 layouts, for the trainer-vs-vLLM log-prob check).

    python -m halo_sport.jobs.make_gate1c_data --rows <dir>/rows.jsonl --out <data dir>
"""

import argparse
import json
import sys
from pathlib import Path

from halo_sport.env import grpo_record

PARITY_ROWS = 20


def conversation(row: dict) -> dict:
    messages = [
        {"role": "system", "content": row["system"]},
        {"role": "user", "content": row["prompt"]},
        {"role": "assistant", "content": row["target"]},
    ]
    return {"messages": messages, "id": row["id"], "layout": row["layout"]}


def parity_rows(rows: list[dict]) -> list[dict]:
    """20 rows taken round-robin over the layouts, so every layout is scored."""
    by_layout: dict[str, list[dict]] = {}
    for r in rows:
        by_layout.setdefault(r["layout"], []).append(r)
    picked: list[dict] = []
    while len(picked) < PARITY_ROWS and any(by_layout.values()):
        for layout in sorted(by_layout):
            if by_layout[layout] and len(picked) < PARITY_ROWS:
                picked.append(by_layout[layout].pop(0))
    return [{"id": r["id"], "layout": r["layout"], "system": r["system"], "prompt": r["prompt"], "target": r["target"]}
            for r in picked]  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    rows = [json.loads(line) for line in args.rows.read_text().splitlines() if line.strip()]
    args.out.mkdir(parents=True, exist_ok=True)
    outputs = {
        "sft.jsonl": [conversation(r) for r in rows],
        "grpo.jsonl": [grpo_record(r) for r in rows],
        "parity20.jsonl": parity_rows(rows),
    }
    for name, records in outputs.items():
        (args.out / name).write_text("".join(json.dumps(r) + "\n" for r in records))
        sys.stdout.write(f"{len(records)} rows -> {args.out / name}" + "\n")


if __name__ == "__main__":
    main()
