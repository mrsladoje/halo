"""Gate 1c: the episode grades a GRPO smoke run logged equal ``(R + 1) / 2`` of ``reward.score`` on the same
completions. Reads the run's ``completions/completions_<step>/rank*.parquet`` and the ``grpo.jsonl`` it trained on.

    python -m halo_sport.jobs.check_grades --completions <output_dir>/completions --dataset <data>/grpo.jsonl

The column names of Halo's completions record are read, not assumed: the script prints them and stops when it finds
no prompt, completion or objective column.
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from halo_sport.env import answer_key, grade_completion

PROMPT = ("prompt", "prompt_text", "question")
COMPLETION = ("completion", "completion_text", "response", "final_answer")
OBJECTIVE = ("reward/objective", "objective", "reward_objective")
TOL = 1e-6


def _pick(columns, names):
    return next((c for c in names if c in columns), None)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--completions", type=Path, required=True)
    ap.add_argument("--dataset", type=Path, required=True)
    args = ap.parse_args()
    parts = sorted(args.completions.glob("completions_*/rank*.parquet")) or sorted(args.completions.glob("*.parquet"))
    df = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    prompt_col, text_col, grade_col = (_pick(df.columns, n) for n in (PROMPT, COMPLETION, OBJECTIVE))
    sys.stdout.write(f"{len(df)} episodes from {len(parts)} files; columns: {list(df.columns)}" + "\n")
    if None in (prompt_col, text_col, grade_col):
        sys.exit("map the prompt, completion and objective columns above into PROMPT / COMPLETION / OBJECTIVE")
    keys = {}
    for line in args.dataset.read_text().splitlines():
        row = json.loads(line)
        keys[row["prompt"]] = answer_key(row["answer"])
    bad, checked = 0, 0
    for _, ep in df.iterrows():
        prompt = ep[prompt_col] if isinstance(ep[prompt_col], str) else str(ep[prompt_col])
        key = keys.get(prompt) or next((v for k, v in keys.items() if k in prompt), None)
        if key is None:
            continue
        expected, _ = grade_completion(str(ep[text_col]), *key)
        checked += 1
        bad += abs(expected - float(ep[grade_col])) > TOL
    sys.stdout.write(
        json.dumps({"episodes": len(df), "checked": checked, "mismatched": bad, "pass": checked > 0 and bad == 0})
        + "\n"
    )


if __name__ == "__main__":
    main()
