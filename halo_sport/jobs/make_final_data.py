"""Final training data (PRD §6.4 Stages 1 and 2): one corpus ``rows.jsonl`` split into the SFT set and the GRPO phase 1
pool, which share no decision and no scene.

    python -m halo_sport.jobs.make_final_data --rows <corpus>/rows.jsonl --steps 200 --seed 7 --out <data dir>

Outputs in ``--out``:

- ``sft.jsonl``: every row of every scene not used by the pool, as conversations (system, user, assistant), the shape
  of Gate 1c's and Gate 1d's ``sft.jsonl`` (1 epoch over unique decisions).
- ``grpo.jsonl``: the phase 1 pool, ``env.grpo_record`` rows (with ``band``), mixed 30/50/20 easy/medium/hard, each
  band half traps and half safe. Pool size = steps x prompts per step / passes (default 16 prompts, 2 passes): the
  trainer makes at most 2 passes over the pool (PRD §6.4 "Pool size").
- ``final_manifest.json``: the input's SHA-256 and engine commit, the seed, the counts per band (and per band and
  kind), the mix facts of each side, and the overlap counts (decision IDs, scenes, counterfactual pairs), which must
  all be 0.

The split unit is the scene of ``gate1d_split.units`` (rows that share a ``group``, i.e. a frame and its mirror, or a
counterfactual ``pair_id``), so a decision, its mirror and its twin never sit on both sides. A pool scene gives one
row; its other rows are used nowhere. Scenes are ordered by SHA-256 of ``seed:scene``.

Refusals (exit 1): a match outside the calibration matches (development, held-out or unknown), a band that cannot fill
its share of the pool, or any overlap.

Not built here (PRD §6.4 Stage 1, gaps): the 1,200 plain football rows without the system prompt and the 3,400 general
Apache-2.0 instruction rows. The repo has no builder for either; this script writes only the football rows. The phase 1
pre-filter (2x candidates answered 16 times by the SFT model, choice spread >= 0.05) also runs later, on GPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from halo_sport.env import grpo_record
from halo_sport.jobs.gate1d_split import calibration_matches, conversation, mix, order, units

PHASE1_MIX = {"easy": 0.30, "medium": 0.50, "hard": 0.20}  # PRD §6.4 difficulty curve, phase 1 (DEFAULT)
PROMPTS_PER_STEP = 16
PASSES = 2
SEED = 2026_1209


def pool_size(steps: int, prompts_per_step: int = PROMPTS_PER_STEP, passes: int = PASSES) -> int:
    return -(-steps * prompts_per_step // passes)  # ceiling: at most `passes` passes over the pool


def pool_quota(n: int, band_mix: dict[str, float] = PHASE1_MIX) -> dict[tuple[str, str], int]:
    """Rows per (band, kind): the band mix by largest remainder, then each band half traps and half safe."""
    raw = {b: n * s for b, s in band_mix.items()}
    per_band = {b: int(v) for b, v in raw.items()}
    for b in sorted(raw, key=lambda b: raw[b] - per_band[b], reverse=True)[: n - sum(per_band.values())]:
        per_band[b] += 1
    quota = {}
    for b, k in per_band.items():
        quota[(b, "trap")] = k // 2 + k % 2
        quota[(b, "safe")] = k // 2
    return quota


def split(rows: list[dict], seed: int, n_pool: int, band_mix: dict[str, float] = PHASE1_MIX):
    """Row indices of the pool and the SFT side, and the split facts. Raises ``ValueError`` when a cell is short."""
    by_unit = units(rows)
    ordered = order(by_unit, seed)
    quota = pool_quota(n_pool, band_mix)
    want = dict(quota)
    pool: list[int] = []
    pool_units: set[str] = set()
    for u in ordered:
        if sum(quota.values()) == 0:
            break
        for i in sorted(by_unit[u], key=lambda i: hashlib.sha256(f"{seed}:{rows[i]['id']}".encode()).hexdigest()):
            cell = (rows[i]["band"], rows[i]["kind"])
            if quota.get(cell, 0) > 0:
                quota[cell] -= 1
                pool.append(i)
                pool_units.add(u)
                break
    if sum(quota.values()) > 0:
        have = Counter((r["band"], r["kind"]) for r in rows)
        short = {f"{b}/{k}": n for (b, k), n in quota.items() if n}
        raise ValueError(
            f"pool of {n_pool} not filled, short {short}; corpus rows per cell "
            f"{ {f'{b}/{k}': have[(b, k)] for (b, k) in want} }: lower --steps or generate more rows"
        )
    sft = [i for u in ordered if u not in pool_units for i in sorted(by_unit[u], key=lambda i: rows[i]["id"])]
    dropped = sum(len(by_unit[u]) for u in pool_units) - len(pool)
    side = {"pool": pool, "sft": sft}
    ids = {s: {rows[i]["id"] for i in idx} for s, idx in side.items()}
    groups = {s: {rows[i]["group"] for i in idx} for s, idx in side.items()}
    pairs = {s: {rows[i]["pair_id"] for i in idx if rows[i].get("pair_id")} for s, idx in side.items()}
    facts = {
        "units": len(by_unit),
        "pool_units": len(pool_units),
        "pool_unit_rows_unused": dropped,
        "overlap": {
            "decision_ids": len(ids["pool"] & ids["sft"]),
            "groups": len(groups["pool"] & groups["sft"]),
            "pairs": len(pairs["pool"] & pairs["sft"]),
        },
        "pool_quota": {f"{b}/{k}": n for (b, k), n in want.items()},
    }
    return pool, sft, facts


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rows", type=Path, required=True, help="corpus rows.jsonl (calibration matches only)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--steps", type=int, required=True, help="planned GRPO phase 1 steps")
    ap.add_argument("--prompts-per-step", type=int, default=PROMPTS_PER_STEP)
    ap.add_argument("--passes", type=int, default=PASSES)
    ap.add_argument("--manifest", type=Path, default=None, help="corpus manifest.json (default: next to --rows)")
    ap.add_argument("--engine-commit", default=None, help="refuse a corpus whose manifest names another commit")
    args = ap.parse_args(argv)

    raw = args.rows.read_bytes()
    lines = [ln for ln in raw.decode().splitlines() if ln.strip()]
    rows = [json.loads(ln) for ln in lines]
    manifest_path = args.manifest or args.rows.with_name("manifest.json")
    corpus_commit = json.loads(manifest_path.read_text()).get("engine_commit") if manifest_path.exists() else None
    if args.engine_commit and corpus_commit and not (
        corpus_commit.startswith(args.engine_commit) or args.engine_commit.startswith(corpus_commit)
    ):
        sys.exit(f"corpus manifest engine_commit {corpus_commit} differs from --engine-commit {args.engine_commit}")
    allowed, forbidden = calibration_matches()
    used = Counter(r["match"] for r in rows)
    bad = sorted(m for m in used if m in forbidden)
    unknown = sorted(m for m in used if m not in allowed and m not in forbidden)
    if bad or unknown:
        sys.exit(f"corpus holds non-calibration matches: development/held-out {bad}, unknown {unknown}")
    if len({r["id"] for r in rows}) != len(rows):
        sys.exit("corpus holds duplicate decision IDs")

    n_pool = pool_size(args.steps, args.prompts_per_step, args.passes)
    try:
        pool, sft, facts = split(rows, args.seed, n_pool)
    except ValueError as e:
        sys.exit(str(e))
    if any(facts["overlap"].values()):
        sys.exit(f"SFT and pool overlap: {facts['overlap']}")

    args.out.mkdir(parents=True, exist_ok=True)
    outputs = {
        "sft.jsonl": [conversation(rows[i]) for i in sft],
        "grpo.jsonl": [grpo_record(rows[i]) for i in pool],
    }
    for name, records in outputs.items():
        (args.out / name).write_text("".join(json.dumps(r) + "\n" for r in records))
    pool_rows = [rows[i] for i in pool]
    manifest = {
        "input": str(args.rows),
        "input_sha256": hashlib.sha256(raw).hexdigest(),
        "input_rows": len(rows),
        "engine_commit": corpus_commit,
        "seed": args.seed,
        "steps": args.steps,
        "prompts_per_step": args.prompts_per_step,
        "passes": args.passes,
        "pool_size": n_pool,
        "phase1_mix": PHASE1_MIX,
        "pool_bands": dict(Counter(r["band"] for r in pool_rows)),
        "pool_band_kind": {f"{b}/{k}": n for (b, k), n in sorted(Counter((r["band"], r["kind"]) for r in pool_rows).items())},
        "sft_rows": len(sft),
        "sft_bands": dict(Counter(rows[i]["band"] for i in sft)),
        "sft_mix": mix([rows[i] for i in sft]),
        "pool_mix": mix(pool_rows),
        **facts,
        "outputs": {n: hashlib.sha256((args.out / n).read_bytes()).hexdigest() for n in outputs},
        "gaps": ["plain football rows without the system prompt (PRD 6.4 Stage 1, 1,200): no builder in the repo",
                 "general Apache-2.0 instruction rows (PRD 6.4 Stage 1, 3,400): no builder in the repo",
                 "phase 1 pre-filter with the SFT model (choice spread >= 0.05): runs after SFT, not here"],
    }  # fmt: skip
    (args.out / "final_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    sys.stdout.write(
        f"sft {len(sft)} rows, pool {len(pool)} rows {manifest['pool_bands']} (size {n_pool} = {args.steps} steps x "
        f"{args.prompts_per_step} / {args.passes}), overlap {facts['overlap']} -> {args.out}\n"
    )


if __name__ == "__main__":
    main()
