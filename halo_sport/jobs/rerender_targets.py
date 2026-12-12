"""Re-render a frozen corpus to the current output contract (PRD §6.3: the option ``target`` echo and the audit
``ratio``), with no engine or label rerun.

    python -m halo_sport.jobs.rerender_targets --rows <corpus>/rows.jsonl --out <new corpus dir> [--verify-workers 8]

Per row: the option targets are read from the row's own prompt (``reward.option_targets``) and added to its truth;
``target`` is ``reward.engine_answer`` of that truth and ``system`` is ``reward.SYSTEM_PROMPT``. Every other field is
kept byte for byte. Three checks run on every row and any failure stops the run:

1. Only the format changed: the new target with its target column and its ``ratio=`` field removed equals the old
   target exactly (same numbers, tags, audit fields and choice).
2. The new target grades full marks on the exact parts against its own key (``reward.score``: valid, R_why, R_arith
   and R_audit = 1; R_p and R_vc stay just under 1 because the printed numbers are rounded).
3. The independent second calculation (``tag_verifier.verify_written``) agrees with the new target, its own prompt
   parser reading the targets.

Outputs: ``rows.jsonl`` and ``manifest.json`` (input and output SHA-256, row count, commit, and check counts).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path

from halo_sport import tag_verifier
from halo_sport.reward import (
    SYSTEM_PROMPT,
    OptionEstimate,
    OptionTruth,
    audit_fields,
    engine_answer,
    option_targets,
    score,
    signed_two_decimals,
)

_OPTION = re.compile(r"^(\d+) \S+ (.*)$")
_RATIO = re.compile(r" ratio=\S+/\S+ (?=p_break=)")


def old_format(target: str) -> str:
    """``target`` without the target column and the ``ratio=`` field: the contract before the Move 37 upgrade."""
    out = []
    for line in target.split("\n"):
        if line.startswith("audit "):
            out.append(_RATIO.sub(" ", line))
        else:
            m = _OPTION.match(line)
            out.append(f"{m.group(1)} {m.group(2)}" if m and not line.startswith("choice ") else line)
    return "\n".join(out)


def upgrade_text(prompt: str, target: str) -> str:
    """An old-contract decision block in the current contract, as written: each option line gets its option's target
    word from ``prompt`` after the ID, and the audit line gets ``ratio=`` computed exactly from the block's own printed
    numbers (``reward.audit_fields`` roles). Tags, numbers and the other audit fields stay as written, wrong or not,
    so a fixture of deliberately wrong targets keeps its errors."""
    targets = option_targets(prompt)
    lines = target.split("\n")
    estimates = []
    out = []
    for line in lines:
        m = re.match(r"^(\d+) (\S+ \S+ \S+) (\S+) (\S+) (\S+) (\S+)$", line)
        if m:
            k = int(m.group(1))
            estimates.append(OptionEstimate(*(Fraction(m.group(i)) for i in range(3, 7))))
            out.append(f"{k} {targets[k - 1]} {m.group(2)} {' '.join(m.group(i) for i in range(3, 7))}")
        else:
            out.append(line)
    own = audit_fields(estimates)
    ratio = f" ratio={signed_two_decimals(own.num)}/{signed_two_decimals(own.den)} p_break="
    return "\n".join(x.replace(" p_break=", ratio, 1) if x.startswith("audit ") else x for x in out)


def rerender(row: dict) -> dict:
    targets = option_targets(row["prompt"])
    if len(targets) != len(row["truth"]):
        raise ValueError(f"{row['id']}: {len(targets)} prompt options for {len(row['truth'])} key options")
    truth_rows = [{**t, "target": w} for t, w in zip(row["truth"], targets, strict=True)]
    truth = [OptionTruth(**t) for t in truth_rows]
    new = engine_answer(truth)
    if old_format(new) != row["target"]:
        raise ValueError(f"{row['id']}: re-rendered target differs beyond the format:\n{row['target']}\n---\n{new}")
    graded = score(new, truth, frozenset(row["listed_ids"]))
    if not graded.valid or (graded.r_why, graded.r_arith, graded.r_audit) != (1.0, 1.0, 1.0):
        raise ValueError(f"{row['id']}: re-rendered target does not grade full marks: {graded}")
    return {**row, "system": SYSTEM_PROMPT, "truth": truth_rows, "target": new}


def _verify(pair: tuple[str, str, str]) -> tuple[str, list[str]]:
    rid, prompt, target = pair
    return rid, tag_verifier.verify_written(prompt, target)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--verify-workers", type=int, default=8)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    rows = [json.loads(line) for line in args.rows.read_text().splitlines() if line.strip()]
    new_rows = [rerender(r) for r in rows]
    print(f"re-rendered {len(new_rows)} rows; format-only and full-marks checks pass", flush=True)  # noqa: T201
    pairs = [(r["id"], r["prompt"], r["target"]) for r in new_rows]
    disagree = {}
    with ProcessPoolExecutor(args.verify_workers) as pool:
        for n, (rid, out) in enumerate(pool.map(_verify, pairs, chunksize=32), start=1):
            if out:
                disagree[rid] = out
            if n % 1000 == 0:
                print(f"verified {n}/{len(pairs)}, disagreements {len(disagree)}", flush=True)  # noqa: T201
    if disagree:
        sys.exit(f"tag_verifier disagrees on {len(disagree)} rows, first: {next(iter(disagree.items()))}")
    out_rows = args.out / "rows.jsonl"
    with out_rows.open("w") as f:
        for r in new_rows:
            f.write(json.dumps(r) + "\n")
    in_manifest = args.rows.parent / "manifest.json"
    base = json.loads(in_manifest.read_text()) if in_manifest.exists() else {}
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False).stdout.strip()
    manifest = {
        **{k: base[k] for k in ("engine_commit", "approval", "gate1b") if k in base},
        "source": f"re-render of {args.rows} to the PRD §6.3 target echo + ratio contract (no engine rerun)",
        "input": str(args.rows),
        "input_sha256": _sha(args.rows),
        "code": f"halo_sport/jobs/rerender_targets.py at {commit}",
        "rows": len(new_rows),
        "sha256": _sha(out_rows),
        "system_prompt": SYSTEM_PROMPT,
        "checks": {"format_only": len(new_rows), "full_marks": len(new_rows), "tag_verifier_agree": len(new_rows)},
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps(manifest, indent=1))  # noqa: T201


if __name__ == "__main__":
    main()
