"""Gate 1d fast probe data (PRD §6.4 Stage 0, §8 Gate 1d): one corpus ``rows.jsonl`` split into a short-SFT set and
a probe set that share no scene.

    python -m halo_sport.jobs.gate1d_split --rows <corpus>/rows.jsonl --engine-commit <sha> --out <data dir>

Outputs in ``--out``:

- ``sft.jsonl``: ``--sft-rows`` (1,500) conversations (system, user, assistant), the shape of Gate 1c's ``sft.jsonl``.
- ``probe.jsonl``: ``--probe-rows`` (150) decisions, one row per scene, half traps and half safe, each an
  ``env.grpo_record`` row plus ``system``, ``kind`` and ``speeds_hidden``.
- ``split_manifest.json``: the engine commit, the corpus file hash, the seed, every chosen row ID with the SHA-256 of
  its corpus line, one hash per side, and the checks.

The split unit is the scene: rows that share a ``group`` (``match:frame``: the base, its mirror, and their
counterfactual twins) or a ``pair_id`` are joined into one unit, and a unit goes to one side only. A probe unit gives
one row; its other rows are used nowhere. Units are ordered by SHA-256 of ``seed:unit key``, so the split is
deterministic and does not depend on the row order of the file.

Refusals (exit 1): a row from a match outside the calibration matches (any development or held-out match, or an
unknown match), a corpus manifest whose ``engine_commit`` differs from ``--engine-commit``, or too few units.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from halo_sport import tracking_data as td
from halo_sport.env import grpo_record

SFT_ROWS = 1500
PROBE_ROWS = 150
SEED = 1_2026_1208


def calibration_matches() -> tuple[frozenset[str], frozenset[str]]:
    """The calibration matches the corpus may use, and the development and held-out matches it must never use."""
    allowed = frozenset(td.IDSSE_MATCHES) | frozenset(td.SC_CALIBRATION)
    forbidden = frozenset(td.SC_DEVELOPMENT) | frozenset(td.SC_HELD_OUT)
    return allowed, forbidden


def line_hash(line: str) -> str:
    return hashlib.sha256(line.encode()).hexdigest()


def side_hash(ids_hashes: list[tuple[str, str]]) -> str:
    """One hash of a side: SHA-256 over the sorted ``id<TAB>row hash`` lines."""
    return hashlib.sha256("".join(f"{i}\t{h}\n" for i, h in sorted(ids_hashes)).encode()).hexdigest()


def units(rows: list[dict]) -> dict[str, list[int]]:
    """Row indices per split unit: union of ``group`` and ``pair_id`` links, keyed by the unit's smallest group."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    for r in rows:
        g = "g:" + str(r["group"])
        find(g)
        if r.get("pair_id"):
            union(g, "p:" + str(r["pair_id"]))
    out: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        out.setdefault(find("g:" + str(r["group"])), []).append(i)
    return out


def order(keys, seed: int) -> list[str]:
    return sorted(keys, key=lambda k: hashlib.sha256(f"{seed}:{k}".encode()).hexdigest())


def probe_quota(rows: list[dict], n: int) -> dict[tuple[str, bool], int]:
    """Probe rows per (kind, speeds hidden): half traps and half safe, hidden speeds at the corpus share of each kind."""
    quota = {}
    for j, kind in enumerate(("trap", "safe")):
        half = n // 2 + (j == 0 and n % 2)
        of_kind = [r for r in rows if r["kind"] == kind]
        hidden = round(half * sum(bool(r["speeds_hidden"]) for r in of_kind) / max(1, len(of_kind)))
        if of_kind and any(r["speeds_hidden"] for r in of_kind):
            hidden = max(1, hidden)  # PRD: probe questions with and without hidden speeds
        quota[(kind, True)] = hidden
        quota[(kind, False)] = half - hidden
    return quota


def split(rows: list[dict], seed: int, sft_n: int, probe_n: int) -> tuple[list[int], list[int], dict]:
    """Row indices of the probe and SFT sides, and the split facts. Raises ``ValueError`` when the corpus is short."""
    by_unit = units(rows)
    ordered = order(by_unit, seed)
    quota = probe_quota(rows, probe_n)
    probe, probe_units = [], set()
    for u in ordered:
        if sum(quota.values()) == 0:
            break
        for i in sorted(by_unit[u], key=lambda i: hashlib.sha256(f"{seed}:{rows[i]['id']}".encode()).hexdigest()):
            cell = (rows[i]["kind"], bool(rows[i]["speeds_hidden"]))
            if quota.get(cell, 0) > 0:
                quota[cell] -= 1
                probe.append(i)
                probe_units.add(u)
                break
    if sum(quota.values()) > 0:
        raise ValueError(f"probe quota not filled, missing {quota}")
    sft: list[int] = []
    for u in ordered:
        if len(sft) == sft_n:
            break
        if u in probe_units or len(sft) + len(by_unit[u]) > sft_n:
            continue  # a unit is never cut: a pair or mirror stays whole on one side
        sft.extend(sorted(by_unit[u], key=lambda i: rows[i]["id"]))
    if len(sft) != sft_n:
        raise ValueError(f"only {len(sft)} SFT rows from {len(by_unit) - len(probe_units)} units, need {sft_n}")
    groups = {s: {rows[i]["group"] for i in idx} for s, idx in (("probe", probe), ("sft", sft))}
    pairs = {
        s: {rows[i]["pair_id"] for i in idx if rows[i].get("pair_id")} for s, idx in (("probe", probe), ("sft", sft))
    }
    facts = {
        "units": len(by_unit),
        "probe_units": len(probe_units),
        "shared_groups": len(groups["probe"] & groups["sft"]),
        "shared_pairs": len(pairs["probe"] & pairs["sft"]),
        "shared_ids": len({rows[i]["id"] for i in probe} & {rows[i]["id"] for i in sft}),
    }
    return probe, sft, facts


def split_fixed_probe(rows: list[dict], probe_rows: list[dict]) -> tuple[list[int], dict]:
    """SFT row indices of ``rows`` when the probe is fixed: every unit of ``rows`` (group joined with pair_id) that
    touches a probe row's group, pair_id or ID is left out whole; every other row goes to SFT."""
    groups = {r["group"] for r in probe_rows}
    pairs = {r["pair_id"] for r in probe_rows if r.get("pair_id")}
    ids = {r["id"] for r in probe_rows}
    sft, dropped = [], 0
    for idx in units(rows).values():
        if any(rows[i]["group"] in groups or rows[i].get("pair_id") in pairs or rows[i]["id"] in ids for i in idx):
            dropped += len(idx)
            continue
        sft.extend(idx)
    sft.sort(key=lambda i: rows[i]["id"])
    facts = {
        "units": len(units(rows)),
        "rows_dropped_touching_probe": dropped,
        "shared_groups": len({rows[i]["group"] for i in sft} & groups),
        "shared_pairs": len({rows[i]["pair_id"] for i in sft if rows[i].get("pair_id")} & pairs),
        "shared_ids": len({rows[i]["id"] for i in sft} & ids),
    }
    return sft, facts


def mix(rows: list[dict]) -> dict:
    n = max(1, len(rows))
    return {
        "rows": len(rows),
        "trap_share": sum(r["kind"] == "trap" for r in rows) / n,
        "hidden_speed_share": sum(bool(r["speeds_hidden"]) for r in rows) / n,
        "no_offside_share": sum(not r.get("offside", True) for r in rows) / n,
        "paired_share": sum(bool(r.get("pair_id")) for r in rows) / n,
        "mirrored_share": sum(bool(r.get("mirrored")) for r in rows) / n,
        "layouts": dict(Counter(r["layout"] for r in rows)),
        "bands": dict(Counter(r["band"] for r in rows)),
        "matches": dict(sorted(Counter(r["match"] for r in rows).items())),
    }


def conversation(row: dict) -> dict:
    messages = [
        {"role": "system", "content": row["system"]},
        {"role": "user", "content": row["prompt"]},
        {"role": "assistant", "content": row["target"]},
    ]
    return {"messages": messages, "id": row["id"], "layout": row["layout"]}


def probe_record(row: dict) -> dict:
    return grpo_record(row) | {"system": row["system"], "kind": row["kind"], "speeds_hidden": row["speeds_hidden"]}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rows", type=Path, required=True, help="corpus rows.jsonl (calibration matches only)")
    ap.add_argument("--engine-commit", required=True, help="engine commit the corpus was generated at")
    ap.add_argument("--manifest", type=Path, default=None, help="corpus manifest.json (default: next to --rows)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--sft-rows", type=int, default=SFT_ROWS)
    ap.add_argument("--probe-rows", type=int, default=PROBE_ROWS)
    ap.add_argument("--probe-fixed", type=Path, default=None, help="keep this probe.jsonl; SFT = every disjoint row")
    ap.add_argument(
        "--probe-source-rows", type=Path, default=None, help="the corpus rows.jsonl --probe-fixed came from"
    )
    args = ap.parse_args(argv)

    raw = args.rows.read_bytes()
    lines = [ln for ln in raw.decode().splitlines() if ln.strip()]
    rows = [json.loads(ln) for ln in lines]
    manifest_path = args.manifest or args.rows.with_name("manifest.json")
    corpus_commit = None
    if manifest_path.exists():
        corpus_commit = json.loads(manifest_path.read_text()).get("engine_commit")
        if corpus_commit and not (
            corpus_commit.startswith(args.engine_commit) or args.engine_commit.startswith(corpus_commit)
        ):
            sys.exit(
                f"corpus manifest engine_commit {corpus_commit} differs from --engine-commit {args.engine_commit}"
            )
    allowed, forbidden = calibration_matches()
    used = Counter(r["match"] for r in rows)
    bad = sorted(m for m in used if m in forbidden)
    unknown = sorted(m for m in used if m not in allowed and m not in forbidden)
    if bad or unknown:
        sys.exit(f"corpus holds non-calibration matches: development/held-out {bad}, unknown {unknown}")

    if args.probe_fixed is not None:
        fixed_probe(args, raw, rows, lines, corpus_commit, used, bad + unknown)
        return
    try:
        probe, sft, facts = split(rows, args.seed, args.sft_rows, args.probe_rows)
    except ValueError as error:
        sys.exit(str(error))
    if facts["shared_groups"] or facts["shared_pairs"] or facts["shared_ids"]:
        sys.exit(f"split leaks between sides: {facts}")

    args.out.mkdir(parents=True, exist_ok=True)
    side = {"probe": probe, "sft": sft}
    hashes = {s: [(rows[i]["id"], line_hash(lines[i])) for i in idx] for s, idx in side.items()}
    (args.out / "sft.jsonl").write_text("".join(json.dumps(conversation(rows[i])) + "\n" for i in sft))
    (args.out / "probe.jsonl").write_text("".join(json.dumps(probe_record(rows[i])) + "\n" for i in probe))
    manifest = {
        "engine_commit": args.engine_commit,
        "corpus_engine_commit": corpus_commit,
        "corpus_rows": str(args.rows),
        "corpus_sha256": hashlib.sha256(raw).hexdigest(),
        "corpus_row_count": len(rows),
        "seed": args.seed,
        "split_unit": "group (match:frame) joined with pair_id",
        "checks": facts | {"matches_used": sorted(used), "non_calibration_matches": bad + unknown},
        "sft": {"sha256": side_hash(hashes["sft"]), **mix([rows[i] for i in sft]), "row_hashes": dict(hashes["sft"])},
        "probe": {
            "sha256": side_hash(hashes["probe"]),
            **mix([rows[i] for i in probe]),
            "row_hashes": dict(hashes["probe"]),
        },  # fmt: skip
    }
    (args.out / "split_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    summary = {k: manifest[k] for k in ("engine_commit", "corpus_sha256", "seed", "checks")}
    summary |= {s: {k: v for k, v in manifest[s].items() if k != "row_hashes"} for s in ("sft", "probe")}
    sys.stdout.write(json.dumps(summary, indent=1) + "\n")


def fixed_probe(args, raw: bytes, rows: list[dict], lines: list[str], corpus_commit, used, bad) -> None:
    """The --probe-fixed path: the probe file is copied unchanged; SFT is every row of --rows disjoint from it."""
    if args.probe_source_rows is None:
        sys.exit("--probe-fixed needs --probe-source-rows (the corpus the probe rows came from)")
    probe_raw = args.probe_fixed.read_bytes()
    probe_ids = [json.loads(ln)["id"] for ln in probe_raw.decode().splitlines() if ln.strip()]
    src_lines = {}
    for ln in args.probe_source_rows.read_text().splitlines():
        if ln.strip():
            r = json.loads(ln)
            if r["id"] in probe_ids:
                src_lines[r["id"]] = (r, ln)
    missing = [i for i in probe_ids if i not in src_lines]
    if missing:
        sys.exit(f"{len(missing)} probe IDs not in --probe-source-rows, e.g. {missing[:3]}")
    probe_rows = [src_lines[i][0] for i in probe_ids]
    sft, facts = split_fixed_probe(rows, probe_rows)
    if facts["shared_groups"] or facts["shared_pairs"] or facts["shared_ids"]:
        sys.exit(f"split leaks between sides: {facts}")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "sft.jsonl").write_text("".join(json.dumps(conversation(rows[i])) + "\n" for i in sft))
    (args.out / "probe.jsonl").write_bytes(probe_raw)
    sft_hashes = [(rows[i]["id"], line_hash(lines[i])) for i in sft]
    probe_hashes = [(i, line_hash(src_lines[i][1])) for i in probe_ids]
    manifest = {
        "engine_commit": args.engine_commit,
        "corpus_engine_commit": corpus_commit,
        "corpus_rows": str(args.rows),
        "corpus_sha256": hashlib.sha256(raw).hexdigest(),
        "corpus_row_count": len(rows),
        "split_unit": "group (match:frame) joined with pair_id; probe fixed, SFT = every unit not touching it",
        "probe_fixed": str(args.probe_fixed),
        "probe_file_sha256": hashlib.sha256(probe_raw).hexdigest(),
        "probe_source_rows": str(args.probe_source_rows),
        "checks": facts | {"matches_used": sorted(used), "non_calibration_matches": bad},
        "sft": {"sha256": side_hash(sft_hashes), **mix([rows[i] for i in sft]), "row_hashes": dict(sft_hashes)},
        "probe": {"sha256": side_hash(probe_hashes), **mix(probe_rows), "row_hashes": dict(probe_hashes)},
    }
    (args.out / "split_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    summary = {k: manifest[k] for k in ("engine_commit", "corpus_sha256", "probe_file_sha256", "checks")}
    summary |= {s: {k: v for k, v in manifest[s].items() if k != "row_hashes"} for s in ("sft", "probe")}
    sys.stdout.write(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
