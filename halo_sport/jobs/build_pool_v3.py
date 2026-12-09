"""GRPO phase 2 pool v3 (phase2_spec.md Step 2): 1,200-1,600 rows from calibration scenes no earlier set used.

Source: the scenes of the v5 GRPO pool (option B rows, v4 target contract, calibration matches only; in no SFT set).
The corpus rows outside option B are the rows the learned-balance filter dropped for the Gate 1b shortcut, so they are
no source. Pool v2 drew from the same scenes; phase 2 starts again from sft-v5b, which never trained on them. Types:
plain rows, stated-stakes twins and physical / rule-toggle twins of these scenes. A twin that flips the engine's choice
keeps its base scene in the pool, so both sides of the counterfactual train together. Band mix 20/50/30
(easy/medium/hard; the spec asks for hard and medium first), half traps per band, pre-filter on the choice spread
(≥ 0.05) over 8 answers of sft-v5b at T 0.8.

    python -m halo_sport.jobs.build_pool_v3 source --pool <v5>/grpo.jsonl --out data/pool_v3
    python -m halo_sport.jobs.build_pool_v2 twins --corpus <corpus> --pool data/pool_v3/source.jsonl \
        --max-bases 1104 --out data/pool_v3/twins
    python -m halo_sport.jobs.build_pool_v3 candidates --dir data/pool_v3
    (GPU: sft-v5b answers data/pool_v3/prefilter/prefilter.jsonl 8 times each; launch_spike.sh with a --plan)
    python -m halo_sport.jobs.build_pool_v3 select --dir data/pool_v3 --answers <prefilter answers> \
        --sft <v5>/sft.jsonl --sft <v5b>/sft.jsonl --n 1400
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from halo_sport.jobs import build_pool_v2 as v2

SEED = 20261210
TYPES = {"plain": 0.50, "stakes": 0.30, "physical": 0.20}
BANDS = {"easy": 0.20, "medium": 0.50, "hard": 0.30}
CANDIDATES = {"plain": 2200, "stakes": 900, "physical": 600}
SPREAD = v2.SPREAD
CAP = v2.CAP
_sha = v2._sha  # noqa: SLF001
_rows, _write, scene_of, job_of = v2._rows, v2._write, v2.scene_of, v2.job_of  # noqa: SLF001


def _scene(row_id: str) -> str:
    m, f = scene_of(row_id)
    return f"{m}:{f}"


# ---------------------------------------------------------------------------------------------------------------------
# Source: unused calibration scenes
# ---------------------------------------------------------------------------------------------------------------------


def source(args) -> None:
    """The source scenes: the v5 GRPO pool (option B rows, re-rendered to the v4 target contract; never in SFT v5 or
    sft-v5b). The corpus rows outside option B are the rows the learned-balance filter dropped (Gate 1b shortcut),
    so they are not a source."""
    from halo_sport.eval import sealed  # noqa: PLC0415

    rows = _rows(args.pool)
    forbidden = set(sealed.HELD_OUT) | set(sealed.DEVELOPMENT)
    bad = sorted({scene_of(r["id"])[0] for r in rows} & forbidden)
    if bad:
        raise SystemExit(f"the source pool holds development or held-out matches: {bad}")
    _write(args.out / "source.jsonl", rows)
    rep = {"pool_file": str(args.pool), "pool_sha256": hashlib.sha256(args.pool.read_bytes()).hexdigest(),
           "rows": len(rows), "scenes": len({_scene(r["id"]) for r in rows}),
           "corpus_jobs": sum(job_of(r["id"]) is not None for r in rows),
           "by_band": dict(Counter(r["band"] for r in rows)),
           "matches": dict(sorted(Counter(scene_of(r["id"])[0] for r in rows).items())), "forbidden_matches": bad}
    (args.out / "source_report.json").write_text(json.dumps(rep, indent=1) + "\n")
    sys.stdout.write(json.dumps(rep, indent=1) + "\n")


# ---------------------------------------------------------------------------------------------------------------------
# Candidates
# ---------------------------------------------------------------------------------------------------------------------


def candidates(args) -> None:
    from halo_sport.jobs import build_sft_v5b as v5b  # noqa: PLC0415
    from halo_sport.reward import SYSTEM_PROMPT  # noqa: PLC0415

    d = args.dir
    src = sorted(_rows(d / "source.jsonl"), key=lambda r: _sha(f"{SEED}:p:{r['id']}"))
    rank = {"hard": 0, "medium": 1, "easy": 2}
    out, rep = [], Counter()
    # Plain: every source scene up to the cap, hard and medium first.
    for r in sorted(src, key=lambda r: rank.get(r["band"], 3))[: CANDIDATES["plain"]]:
        a = v2._answer(r)  # noqa: SLF001
        out.append(v2._cand(r, "plain", a, r["band"], v2.kind_of(a["truth"])))  # noqa: SLF001
    # Stated-stakes twins: hard scenes first, alternately aimed at a trap and a safe class.
    st_prompts: set[str] = set()
    st_src = sorted(src, key=lambda r: (rank.get(r["band"], 3), _sha(f"{SEED}:s:{r['id']}")))
    # Two passes: a scene may give a second twin with other stakes (another draw), when the first pass falls short.
    for k, (pass_, r) in enumerate([(0, r) for r in st_src] + [(1, r) for r in st_src]):
        n_st = sum(c["type"] == "stakes" for c in out)
        if n_st == CANDIDATES["stakes"]:
            break
        a = v2._answer(r)  # noqa: SLF001
        row = {"id": r["id"], "system": SYSTEM_PROMPT, "prompt": r["prompt"], "truth": a["truth"],
               "listed_ids": a["listed_ids"], "layout": r.get("layout"), "band": r["band"]}  # fmt: skip
        want = ("trap", "safe")[n_st % 2]

        def accept(ps, evs, want=want) -> bool:
            from halo_sport.generate_dataset import balance_class  # noqa: PLC0415

            return balance_class([SimpleNamespace(p=p, ev=e) for p, e in zip(ps, evs, strict=True)]) == want

        t = v5b.stakes_twin(row, k, seed=v5b.SEED + pass_, accept=accept)
        if t is None or not v5b._graded_ok(t):  # noqa: SLF001
            rep["stakes_refused"] += 1
            continue
        band = v2.band_of([o["ev"] for o in t["truth"]])
        if band is None:
            rep["stakes_below_g_min"] += 1
            continue
        if t["prompt"] in st_prompts:  # a second draw can repeat the first (few options, few reassignments)
            rep["stakes_repeat"] += 1
            continue
        st_prompts.add(t["prompt"])
        ans = {"truth": t["truth"], "listed_ids": t["listed_ids"]}
        out.append(v2._cand(t | {"id": f"{t['id']}{pass_ + 1 if pass_ else ''}"}, "stakes", ans, band, v2.kind_of(t["truth"]),  # noqa: SLF001
                            {"columns": t["columns"]}))  # fmt: skip
    # Physical and rule-toggle twins: rule toggles and choice flips first, one per (scene, kind). A flip twin brings
    # its base row (the same scene as the engine first rendered it) as a pair: pair_id links the two.
    found = [(t, x["base"]) for x in _rows(d / "twins" / "search_results.jsonl") for t in x.get("twins", [])]
    found.sort(key=lambda tb: (not tb[0]["kind"].startswith("offside"), not tb[0]["flips"],
                               _sha(tb[0]["row"]["id"] + tb[0]["kind"])))  # fmt: skip
    seen = set()
    by_prompt = {c["prompt"]: c for c in out}
    for t, base in found:
        if sum(c["type"] == "physical" for c in out) >= CANDIDATES["physical"]:
            break
        row = t["row"]
        key = (scene_of(row["id"]), t["kind"])
        if key in seen or not v5b._graded_ok(row):  # noqa: SLF001
            rep["physical_refused"] += key not in seen
            continue
        seen.add(key)
        band = v2.band_of([o["ev"] for o in row["truth"]])
        if band is None:
            rep["physical_below_g_min"] += 1
            continue
        pair = f"{row['id']}:{t['kind']}" if t["flips"] else None
        ans = {"truth": row["truth"], "listed_ids": row["listed_ids"]}
        out.append(v2._cand(row | {"id": f"{row['id']}:{t['kind']}"}, "physical", ans, band,  # noqa: SLF001
                            v2.kind_of(row["truth"]),
                            {"twin_kind": t["kind"], "flips": t["flips"], "pairs": [pair] if pair else []}))  # fmt: skip
        by_prompt[out[-1]["prompt"]] = out[-1]
        if pair:
            if base["prompt"] in by_prompt:  # the base scene is already a candidate (its plain row): link it
                by_prompt[base["prompt"]].setdefault("pairs", []).append(pair)
                rep["flip_pair_base_reused"] += 1
            else:
                bans = {"truth": base["truth"], "listed_ids": base["listed_ids"]}
                bband = v2.band_of([o["ev"] for o in base["truth"]])
                out.append(v2._cand(base | {"id": f"{base['id']}:{t['kind']}:base"}, "physical", bans, bband,  # noqa: SLF001
                                    v2.kind_of(base["truth"]),
                                    {"twin_kind": f"{t['kind']}:base", "flips": True, "pairs": [pair]}))  # fmt: skip
                by_prompt[out[-1]["prompt"]] = out[-1]
            rep["flip_pairs"] += 1
    ids = [c["id"] for c in out]
    if len({c["prompt"] for c in out}) != len(out):
        dup = Counter(c["prompt"] for c in out)
        raise SystemExit(f"duplicate candidate prompts: {[(c['id'], c['type']) for c in out if dup[c['prompt']] > 1][:8]}")
    if len(set(ids)) != len(ids):
        raise SystemExit(f"duplicate candidate ids: {[i for i, n in Counter(ids).items() if n > 1][:5]}")
    _write(d / "candidates.jsonl", out)
    pre = [{"id": c["id"], "system": SYSTEM_PROMPT, "prompt": c["prompt"], **json.loads(c["answer"]),
            "band": c["band"], "layout": c["layout"], "max_tokens": CAP} for c in out]  # fmt: skip
    _write(d / "prefilter" / "prefilter.jsonl", pre)
    summary = {"candidates": len(out), "by_type": dict(Counter(c["type"] for c in out)),
               "by_type_band_kind": dict(sorted(Counter(f"{c['type']}:{c['band']}:{c['kind']}" for c in out).items())),
               **dict(rep)}  # fmt: skip
    (d / "candidates_report.json").write_text(json.dumps(summary, indent=1) + "\n")
    sys.stdout.write(json.dumps(summary, indent=1) + "\n")


# ---------------------------------------------------------------------------------------------------------------------
# Selection after the pre-filter
# ---------------------------------------------------------------------------------------------------------------------


def quotas(n: int) -> dict[tuple[str, str, str], int]:
    q = {}
    for b, sb in BANDS.items():
        for t, st in TYPES.items():
            k = round(n * sb * st)
            q[b, t, "trap"], q[b, t, "safe"] = (k + 1) // 2, k // 2
    return q


def select(args) -> None:
    from halo_sport.eval import sealed  # noqa: PLC0415

    d = args.dir
    cands = {c["id"]: c for c in _rows(d / "candidates.jsonl")}
    items = {r["id"]: r for r in _rows(d / "prefilter" / "prefilter.jsonl")}
    spread, valid = {}, {}
    for c in _rows(args.answers):
        spread[c["id"]], valid[c["id"]] = v2.choice_spread(items[c["id"]], c["answers"])
    ok = lambda i: bool(spread.get(i, 0.0) >= SPREAD and cands[i]["kind"] in ("trap", "safe") and cands[i]["band"])  # noqa: E731
    # A flip pair counts as useful when either side is useful; both sides then enter together.
    pairs: dict[str, list[str]] = {}
    for i, c in cands.items():
        for pid in c.get("pairs") or []:
            pairs.setdefault(pid, []).append(i)
    useful = [i for i in cands if ok(i)]
    by: dict[tuple, list[str]] = {}
    for i in sorted(useful, key=lambda i: _sha(f"{SEED}:s:{i}")):
        c = cands[i]
        by.setdefault((c["band"], c["type"], c["kind"]), []).append(i)
    q = quotas(args.n)
    pick, short, taken = [], Counter(), set()

    def take(i: str) -> int:
        group = sorted({g for pid in cands[i].get("pairs") or [] for g in pairs[pid]} | {i})
        new = [g for g in group if g not in taken and cands[g]["band"] and cands[g]["kind"] in ("trap", "safe")]
        pick.extend(new)
        taken.update(new)
        return len(new)

    # Flip pairs first (the spec's Failure 1 lever), then the quotas.
    for pid, group in sorted(pairs.items(), key=lambda kv: _sha(f"{SEED}:pair:{kv[0]}")):
        if any(ok(g) for g in group):
            take(group[0])
    for key, k in q.items():
        have = sum(1 for i in pick if (cands[i]["band"], cands[i]["type"], cands[i]["kind"]) == key)
        for i in by.get(key, []):
            if have >= k:
                break
            if i not in taken:
                have += take(i)
        short[key] = max(0, k - have)
    # Refill a shortfall inside its band and class with another type, so each band stays half traps.
    for (b, t, kd), miss in list(short.items()):
        for t2 in [x for x in TYPES if x != t]:
            for i in by.get((b, t2, kd), []):
                if miss <= 0:
                    break
                if i not in taken:
                    miss -= take(i)
        short[b, t, kd] = max(0, miss)
    sft_scenes = set()
    for p in args.sft:
        for x in p.read_text().splitlines():
            r = json.loads(x)
            if r.get("source", "").endswith("general") or r.get("id", "").startswith("general"):
                continue
            try:
                sft_scenes.add(scene_of(r["id"]))
            except (ValueError, IndexError, KeyError):
                continue
    scenes = {scene_of(i) for i in pick}
    bad = sorted({m for m, _ in scenes} & (set(sealed.HELD_OUT) | set(sealed.DEVELOPMENT)))
    old_pools = set()
    for p in args.old_pool:
        old_pools |= {scene_of(r["id"]) for r in _rows(p)}
    overlap = {"sft_scene": len(scenes & sft_scenes), "old_pool_scene": len(scenes & old_pools),
               "development_or_held_out_matches": bad}  # fmt: skip
    if overlap["sft_scene"] or overlap["old_pool_scene"] or bad:
        raise SystemExit(f"pool overlap: {overlap}")
    rows = [{k: cands[i][k] for k in ("prompt", "answer", "id", "layout", "band")} for i in pick]
    rows.sort(key=lambda r: _sha(f"{SEED}:o:{r['id']}"))
    _write(d / "grpo.jsonl", rows)
    _write(d / "pool_meta.jsonl", [cands[i] | {"choice_spread": spread.get(i, 0.0), "valid_answers": valid.get(i, 0)}
                                   for i in pick])  # fmt: skip
    sp = [spread.get(i, 0.0) for i in cands]
    in_pairs = [i for i in pick if cands[i].get("pairs")]
    man = {"variant": "GRPO phase 2 pool v3 (phase2_spec Step 2): unused calibration scenes; plain + stated-stakes "
                      "twins + physical/rule-toggle twins; flip pairs kept together; band mix 20/50/30",
           "seed": SEED, "rows": len(rows), "target": args.n, "candidates": len(cands), "answered": len(spread),
           "prefilter_answers": str(args.answers),
           "useful_share_by_type": {t: float(np.mean([ok(i) for i in cands if cands[i]["type"] == t] or [math.nan]))
                                    for t in TYPES},
           "mean_choice_spread": float(np.mean(sp)) if sp else math.nan,
           "by_type": dict(Counter(cands[i]["type"] for i in pick)),
           "by_band": dict(Counter(cands[i]["band"] for i in pick)),
           "by_band_kind": dict(sorted(Counter(f"{cands[i]['band']}:{cands[i]['kind']}" for i in pick).items())),
           "flip_pair_rows": len(in_pairs), "flip_pairs": len({p for i in in_pairs for p in cands[i]["pairs"]}),
           "flip_pairs_complete": sum(all(g in taken for g in grp) for grp in pairs.values()
                                      if any(g in taken for g in grp)),
           "flip_pair_rows_below_spread": sum(not ok(i) for i in in_pairs),
           "shortfall": {":".join(k): v for k, v in short.items() if v > 0},
           "overlap": overlap | {"sft_files": [str(p) for p in args.sft], "old_pools": [str(p) for p in args.old_pool],
                                 "transfer_rows": 0},
           "sha256": hashlib.sha256((d / "grpo.jsonl").read_bytes()).hexdigest()}  # fmt: skip
    (d / "pool_manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    sys.stdout.write(json.dumps(man, indent=1) + "\n")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("source")
    s.add_argument("--pool", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("candidates")
    c.add_argument("--dir", type=Path, required=True)
    e = sub.add_parser("select")
    e.add_argument("--dir", type=Path, required=True)
    e.add_argument("--answers", type=Path, required=True)
    e.add_argument("--sft", type=Path, action="append", required=True)
    e.add_argument("--old-pool", type=Path, action="append", default=[])
    e.add_argument("--n", type=int, default=1400)
    args = ap.parse_args(argv)
    if args.cmd == "source":
        args.out.mkdir(parents=True, exist_ok=True)
    {"source": source, "candidates": candidates, "select": select}[args.cmd](args)


if __name__ == "__main__":
    main()
