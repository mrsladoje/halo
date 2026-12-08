"""Gate 1c: the episode grades a GRPO smoke run logged equal ``(R + 1) / 2`` of ``reward.score`` on the same
completions. Reads the run's ``completions/completions_<step>/rank*.parquet`` and the ``grpo.jsonl`` it trained on.

    python -m halo_sport.jobs.check_grades --completions <output_dir>/completions --dataset <data>/grpo.jsonl

The column names of Halo's completions record are read, not assumed: the script prints them and stops when it finds
no prompt, completion or objective column.

Pass needs all of: episodes from at least ``MIN_STEPS`` training steps (the 10-step smoke run of Gate 1c), every
episode matched to a dataset prompt, every logged grade finite, and every grade equal to ``(R + 1) / 2`` within
``TOL``. An unmatched episode or a non-finite grade fails the check instead of being skipped.
"""

import argparse
import json
import math
import re
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path

import pandas as pd

from halo_sport.env import answer_key, grade_completion

PROMPT = ("prompt", "prompt_text", "question")
COMPLETION = ("completion", "completion_text", "response", "final_answer")
OBJECTIVE = ("reward/objective", "objective", "reward_objective")
STEP = ("step", "global_step", "training_step")
TOL = 1e-6
MIN_STEPS = 10  # Gate 1c: a 10-step environmental GRPO run


def _pick(columns, names):
    return next((c for c in names if c in columns), None)


def _match(prompt: str, keys: Mapping[str, tuple]) -> tuple | None:
    return keys.get(prompt) or next((v for k, v in keys.items() if k in prompt), None)


def verdict(episodes: Iterable[tuple[str, str, float]], keys: Mapping[str, tuple], steps: int) -> dict:
    """The check over ``(prompt, completion, logged grade)`` episodes from ``steps`` distinct training steps."""
    n = unmatched = nonfinite = checked = bad = 0
    for prompt, text, logged in episodes:
        n += 1
        key = _match(prompt, keys)
        if key is None:
            unmatched += 1
            continue
        if not math.isfinite(logged):
            nonfinite += 1
            continue
        expected, _ = grade_completion(text, *key)
        checked += 1
        bad += abs(expected - logged) > TOL
    ok = steps >= MIN_STEPS and n > 0 and unmatched == 0 and nonfinite == 0 and bad == 0 and checked == n
    return {"episodes": n, "steps": steps, "min_steps": MIN_STEPS, "checked": checked, "unmatched": unmatched,
            "nonfinite": nonfinite, "mismatched": bad, "pass": ok}  # fmt: skip


def _step_of(path: Path) -> str | None:
    match = re.fullmatch(r"completions_(\d+)", path.parent.name)
    return match.group(1) if match else None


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
    step_col = _pick(df.columns, STEP)
    if step_col is not None:
        steps = len({str(v) for _, ep in df.iterrows() for v in [ep[step_col]]})
    else:
        steps = len({s for s in map(_step_of, parts) if s is not None})
    keys = {}
    for line in args.dataset.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            keys[row["prompt"]] = answer_key(row["answer"])

    def episodes():
        for _, ep in df.iterrows():
            prompt = ep[prompt_col] if isinstance(ep[prompt_col], str) else str(ep[prompt_col])
            try:
                logged = float(ep[grade_col])
            except (TypeError, ValueError):
                logged = math.nan
            yield prompt, str(ep[text_col]), logged

    result = verdict(episodes(), keys, steps)
    sys.stdout.write(json.dumps(result) + "\n")
    if not result["pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
