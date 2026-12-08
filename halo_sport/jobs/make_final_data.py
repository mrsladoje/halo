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

Replay rows (PRD §6.4 Stage 1, optional): ``--plain`` (plain_answers.py output, or make_replay.py's
plain_template.jsonl as the fallback) and ``--general`` (make_replay.py general.jsonl). With N football SFT rows, the
first round(N x 1200/24000) plain and round(N x 3400/24000) general rows are spliced into ``sft.jsonl`` at even
spacing; every row carries ``source`` (football, plain_football, general). A plain row whose decision or scene is in
the pool, a short file, or a replay row with format syntax is refused. The manifest records each file's path, SHA-256,
rows used, and the hash of the rows used. The phase 1 pre-filter (2x candidates answered 16 times by the SFT model,
choice spread >= 0.05) runs later, on GPU.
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
from halo_sport.jobs.replay_syntax import leaks, scaled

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


def load_replay(path: Path, k: int, source: str, pool_rows: list[dict]) -> tuple[list[dict], dict]:
    """The first ``k`` rows of a replay file, checked: no system message, no format syntax, no pool decision or scene."""
    raw = path.read_bytes()
    recs = [json.loads(ln) for ln in raw.decode().splitlines() if ln.strip()]
    if len(recs) < k:
        raise ValueError(f"{path}: {len(recs)} rows, need {k}")
    used = recs[:k]
    pool_ids = {r["id"] for r in pool_rows}
    pool_groups = {r["group"] for r in pool_rows}
    pool_pairs = {r["pair_id"] for r in pool_rows if r.get("pair_id")}
    for r in used:
        if r.get("source") != source:
            raise ValueError(f"{path}: row {r.get('id')} has source {r.get('source')}, expected {source}")
        if any(m["role"] == "system" for m in r["messages"]):
            raise ValueError(f"{path}: row {r['id']} has a system message")
        if any(leaks(m["content"]) for m in r["messages"]):
            raise ValueError(f"{path}: row {r['id']} carries decision-format syntax")
        if r.get("decision_id") in pool_ids or r.get("group") in pool_groups or (r.get("pair_id") and r["pair_id"] in pool_pairs):
            raise ValueError(f"{path}: row {r['id']} comes from a GRPO pool scene")
    rows = [{"messages": r["messages"], "id": r["id"], "layout": r.get("layout"), "source": source} for r in used]
    facts = {
        "path": str(path),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "rows_in_file": len(recs),
        "rows_used": k,
        "rows_used_sha256": hashlib.sha256("".join(json.dumps(r) + "\n" for r in rows).encode()).hexdigest(),
    }
    if source == "plain_football":
        facts["answer_by"] = dict(Counter(r.get("answer_by", "?") for r in used))
    return rows, facts


def splice(main_rows: list[dict], extra: list[dict], seed: int) -> list[dict]:
    """``extra`` (in a seeded order) inserted into ``main_rows`` at even spacing; the order of each list is kept."""
    extra = sorted(extra, key=lambda r: hashlib.sha256(f"{seed}:replay:{r['id']}".encode()).hexdigest())
    n, m = len(main_rows), len(extra)
    at: dict[int, list[dict]] = {}
    for j, r in enumerate(extra):
        at.setdefault((j + 1) * n // (m + 1), []).append(r)  # before main row (j+1) n / (m+1)
    out = []
    for i, r in enumerate(main_rows):
        out += at.get(i, [])
        out.append(r)
    return out + at.get(n, [])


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
    ap.add_argument("--plain", type=Path, default=None, help="plain football replay rows (plain_answers.py or template)")
    ap.add_argument("--general", type=Path, default=None, help="general instruction replay rows (make_replay.py)")
    ap.add_argument("--general-n", type=int, default=None,
                    help="general rows to take instead of the PRD scaling (SFT v3: all on-policy rows, lead decision)")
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

    football = [conversation(rows[i]) | {"source": "football"} for i in sft]
    k_plain, k_general = scaled(len(sft))
    replay, replay_facts = [], {"N_football_sft": len(sft), "plain_needed": k_plain, "general_needed": k_general}
    if args.general_n is not None:
        replay_facts["general_prd_scaled"], k_general = k_general, args.general_n
        replay_facts["general_needed"] = k_general
        replay_facts["general_override"] = "--general-n (SFT v3 on-policy replay, lead decision Dec 8)"
    for flag, path, k, source in (("plain", args.plain, k_plain, "plain_football"), ("general", args.general, k_general, "general")):
        if path is None:
            replay_facts[flag] = None
            continue
        try:
            got, f = load_replay(path, k, source, [rows[i] for i in pool])
        except ValueError as e:
            sys.exit(str(e))
        replay += got
        replay_facts[flag] = f
    sft_rows_all = splice(football, replay, args.seed) if replay else football
    if len({r["id"] for r in sft_rows_all}) != len(sft_rows_all):
        sys.exit("duplicate IDs in sft.jsonl")

    args.out.mkdir(parents=True, exist_ok=True)
    outputs = {
        "sft.jsonl": sft_rows_all,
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
        "sft_rows_total": len(sft_rows_all),
        "sft_sources": dict(Counter(r["source"] for r in sft_rows_all)),
        "replay": replay_facts,
        "gaps": [g for g in ("plain football replay rows not given (--plain)" if args.plain is None else None,
                             "general instruction replay rows not given (--general)" if args.general is None else None,
                             "phase 1 pre-filter with the SFT model (choice spread >= 0.05): runs after SFT, not here")
                 if g],
    }  # fmt: skip
    (args.out / "final_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    sys.stdout.write(
        f"sft {len(sft_rows_all)} rows ({manifest['sft_sources']}), pool {len(pool)} rows {manifest['pool_bands']} (size {n_pool} = {args.steps} steps x "
        f"{args.prompts_per_step} / {args.passes}), overlap {facts['overlap']} -> {args.out}\n"
    )


if __name__ == "__main__":
    main()
