"""Build the SFT v5 data (lead plan Lever C, Dec 8): views + causal-tag drill + plain football + on-policy replay.

``sft.jsonl`` = the 19,146 symmetry-equivariant views (augment_sft.py views), the 12,000 ``<tags>`` drill rows
(augment_sft.py tags), the 319 plain football rows of SFT v4 unchanged, and 1,200 on-policy general rows: all rows
with an answer of at most 2,500 characters plus a kind- and length-stratified draw from 2,500-4,200 characters
(answers over 4,200 characters are dropped). Rows are shuffled with seed 42. ``grpo.jsonl`` is the v4 pool, copied
byte for byte. Every football row is checked against the pool: no shared decision ID, scene (match:frame) or prompt.

    python -m halo_sport.jobs.build_sft_v5 --views data/sft_v5/football_views.jsonl \
        --tags data/sft_v5/football_tags.jsonl --v4 data/final/bb2bd150-s138-gemma4-v4 \
        --general data/replay/onpolicy_v3/general_onpolicy.jsonl --out data/final/bb2bd150-s138-gemma4-v5
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

from halo_sport.jobs.gate1d_split import calibration_matches, conversation
from halo_sport.jobs.replay_syntax import leaks

SEED = 42
GENERAL_N = 1200
SHORT_MAX, LONG_MAX = 2500, 4200


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _answer(r: dict) -> str:
    return r["messages"][-1]["content"]


def pick_general(rows: list[dict], n: int = GENERAL_N, seed: int = SEED) -> tuple[list[dict], dict]:
    """All answers <= 2,500 chars, then a stratified draw (kind x length half) from 2,500-4,200 chars to reach ``n``."""
    short = [r for r in rows if len(_answer(r)) <= SHORT_MAX]
    mid = [r for r in rows if SHORT_MAX < len(_answer(r)) <= LONG_MAX]
    need = n - len(short)
    if need < 0 or need > len(mid):
        raise ValueError(f"{len(short)} short and {len(mid)} mid rows cannot make {n}")
    half = (SHORT_MAX + LONG_MAX) / 2
    strata: dict[tuple, list[dict]] = defaultdict(list)
    for r in sorted(mid, key=lambda r: r["id"]):
        strata[(r.get("kind"), len(_answer(r)) > half)].append(r)
    rng = random.Random(seed)
    for v in strata.values():
        rng.shuffle(v)
    # largest-remainder allocation of ``need`` over the strata, in proportion to their size
    exact = {k: need * len(v) / len(mid) for k, v in strata.items()}
    quota = {k: int(x) for k, x in exact.items()}
    for k in sorted(exact, key=lambda k: (exact[k] - quota[k], str(k)), reverse=True)[: need - sum(quota.values())]:
        quota[k] += 1
    chosen = short + [r for k, v in sorted(strata.items(), key=lambda kv: str(kv[0])) for r in v[: quota[k]]]
    facts = {
        "short_rows": len(short),
        "mid_rows_available": len(mid),
        "mid_rows_drawn": need,
        "dropped_over_4200": sum(len(_answer(r)) > LONG_MAX for r in rows),
        "strata_quota": {f"{k[0]}/{'upper' if k[1] else 'lower'}": q for k, q in sorted(quota.items(), key=str)},
    }
    return chosen, facts


def _group(row_id: str) -> str:
    parts = row_id.split(":")
    return f"{parts[0]}:{parts[1]}"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--views", type=Path, required=True)
    ap.add_argument("--tags", type=Path, required=True)
    ap.add_argument("--v4", type=Path, required=True, help="the v4 final data dir (plain rows and the GRPO pool)")
    ap.add_argument("--general", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    views, tags = _jsonl(args.views), _jsonl(args.tags)
    v4_sft, pool = _jsonl(args.v4 / "sft.jsonl"), _jsonl(args.v4 / "grpo.jsonl")
    plain = [r for r in v4_sft if r["source"] == "plain_football"]
    v4_manifest = json.loads((args.v4 / "final_manifest.json").read_text())
    general, gfacts = pick_general(_jsonl(args.general))

    rows = (
        [conversation(r) | {"source": "football"} for r in views]
        + [conversation(r) | {"source": "football_tags"} for r in tags]
        + plain
        + [{"messages": r["messages"], "id": r["id"], "layout": None, "source": "general"} for r in general]
    )
    if len({r["id"] for r in rows}) != len(rows):
        sys.exit("duplicate IDs in the v5 mix")

    # nothing from the GRPO pool: decision ID, scene, or prompt text
    pool_ids = {r["id"] for r in pool}
    pool_groups = {_group(r["id"]) for r in pool}
    pool_prompts = {r["prompt"] for r in pool}
    overlap = Counter()
    for r in views + tags:
        base = r["id"].split(":v")[0]
        overlap["id"] += base in pool_ids
        overlap["scene"] += r["group"] in pool_groups
        overlap["prompt"] += r["prompt"] in pool_prompts
    for r in plain:
        overlap["plain_scene"] += _group(r["id"].removeprefix("plain:")) in pool_groups
        overlap["plain_prompt"] += r["messages"][0]["content"] in pool_prompts
    if any(overlap.values()):
        sys.exit(f"overlap with the GRPO pool: {dict(overlap)}")
    _, forbidden = calibration_matches()
    if bad := sorted({r["match"] for r in views + tags} & forbidden):
        sys.exit(f"development or held-out matches in the mix: {bad}")
    for r in plain + general:
        if any(m["role"] == "system" for m in r["messages"]) or any(leaks(m["content"]) for m in r["messages"]):
            sys.exit(f"replay row {r['id']} has a system message or format syntax")

    random.Random(SEED).shuffle(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "sft.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    shutil.copyfile(args.v4 / "grpo.jsonl", args.out / "grpo.jsonl")
    if _sha(args.out / "grpo.jsonl") != _sha(args.v4 / "grpo.jsonl"):
        sys.exit("grpo.jsonl copy differs from v4")

    chars = Counter()
    for r in rows:
        chars[r["source"]] += len(_answer(r))
    total = sum(chars.values())
    manifest = {
        "variant": "SFT v5 data (lead plan Lever C, Dec 8): views + <tags> drill + v4 plain football + 1,200 on-policy general",
        "seed": SEED,
        "inputs": {
            str(p): _sha(p)
            for p in (args.views, args.tags, args.general, args.v4 / "sft.jsonl", args.v4 / "grpo.jsonl")
        },
        "sft_rows_total": len(rows),
        "sft_rows": len(views) + len(tags),  # football decision + drill rows (launch_final.sh reads this key)
        "sft_sources": dict(Counter(r["source"] for r in rows)),
        "general": gfacts,
        "completion_chars": dict(chars),
        "completion_char_share": {k: round(v / total, 4) for k, v in chars.items()},
        "pool_rows": len(pool),
        # the unchanged v4 pool: launch_final.sh grpo reads these keys
        **{k: v4_manifest[k] for k in ("engine_commit", "steps", "prompts_per_step", "passes", "pool_size")},
        "pool_overlap": dict(overlap) or {"id": 0, "scene": 0, "prompt": 0},
        "outputs": {n: _sha(args.out / n) for n in ("sft.jsonl", "grpo.jsonl")},
    }
    (args.out / "final_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    sys.stdout.write(
        json.dumps(
            {
                k: manifest[k]
                for k in ("sft_rows_total", "sft_sources", "general", "completion_char_share", "pool_overlap")
            },
            indent=1,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
