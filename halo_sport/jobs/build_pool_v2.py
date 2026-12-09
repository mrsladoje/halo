"""GRPO phase 1 pool v2 (GRPO phase 1 plan, Step 3; PRD §6.4 "Phase 1 pool mix").

About 50% plain rows, 35% stated-stakes twins, 15% physical and rule-toggle twins at their natural yield; the PRD
phase 1 band mix (30% easy, 50% medium, 20% hard); 50% traps per band; pre-filtered on the choice spread only (the
start model answers each candidate; a group is useful when the SD of ``R_choice`` over valid answers is ≥ 0.05).
Every scene comes from the SFT v5 GRPO pool (calibration matches), so the pool shares no scene with SFT v5 or sft-v5b.

    python -m halo_sport.jobs.build_pool_v2 twins --corpus data/corpus/corpus-bb2bd150 --pool <v5>/grpo.jsonl \
        --max-bases 170 --out data/pool_v2/twins
    python -m halo_sport.jobs.build_pool_v2 candidates --pool <v5>/grpo.jsonl --twins data/pool_v2/twins \
        --out data/pool_v2
    (GPU: the start model answers data/pool_v2/prefilter/prefilter.jsonl 8 times each; spike.py run --plan)
    python -m halo_sport.jobs.build_pool_v2 select --dir data/pool_v2 --answers <prefilter.seed42.jsonl> \
        --sft <v5>/sft.jsonl --sft <v5b>/sft.jsonl --n 1000
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

SEED = 20261209
JOB_MULT = 1_000_003  # row id suffix = corpus seed * JOB_MULT + job
TYPES = {"plain": 0.50, "stakes": 0.35, "physical": 0.15}
BANDS = {"easy": 0.30, "medium": 0.50, "hard": 0.20}  # PRD §6.4 phase 1
CANDIDATES = {"plain": 750, "stakes": 525, "physical": 260}
SPREAD = 0.05
CAP = 360


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def _rows(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def _write(p: Path, rows: Iterable[Mapping]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))


def scene_of(row_id: str) -> tuple[str, int]:
    parts = row_id.removeprefix("tags:").removeprefix("plain:").split(":")
    return parts[0], int(parts[1])


def job_of(row_id: str) -> int | None:
    last = row_id.split(":")[-1]
    return int(last) % JOB_MULT if last.isdigit() else None


# ---------------------------------------------------------------------------------------------------------------------
# Labels of a candidate: band (decision gap) and balance class
# ---------------------------------------------------------------------------------------------------------------------


def gap(evs: Sequence[float]) -> float:
    e = sorted(evs, reverse=True)
    span = e[0] - e[-1]
    return (e[0] - e[1]) / span if span > 1e-12 else 0.0


def band_of(evs: Sequence[float]) -> str | None:
    g = gap(evs)
    return "easy" if g >= 0.40 else "medium" if g >= 0.20 else "hard" if g >= 0.08 else None


def kind_of(truth: Sequence[Mapping]) -> str:
    from halo_sport.generate_dataset import balance_class  # noqa: PLC0415

    return balance_class([SimpleNamespace(p=o["p"], ev=o["ev"]) for o in truth])


def _answer(r: Mapping) -> dict:
    a = json.loads(r["answer"]) if isinstance(r.get("answer"), str) else r["answer"]
    return {"truth": a["truth"], "listed_ids": a["listed_ids"]}


# ---------------------------------------------------------------------------------------------------------------------
# Physical and rule-toggle twins of the pool's own scenes
# ---------------------------------------------------------------------------------------------------------------------


def pool_bases(corpus: Path, pool: Sequence[Mapping], max_bases: int) -> tuple[list[tuple], dict]:
    """``faithfulness.pair_job`` arguments for pool rows (their corpus jobs), hard band first, hash order inside."""
    from dataclasses import replace  # noqa: PLC0415

    from halo_sport import generate_dataset as gd  # noqa: PLC0415
    from halo_sport.decision import PerceptionConstants  # noqa: PLC0415
    from halo_sport.eval import sealed  # noqa: PLC0415

    info = json.loads((corpus / "shard_0" / "shard.json").read_text())
    matches = sealed.check_matches(info["matches"])
    if set(matches) & set(sealed.DEVELOPMENT):
        raise SystemExit("the corpus holds development matches")
    consts = PerceptionConstants(**{k: tuple(v) if isinstance(v, list) else v for k, v in info["perception"].items()})
    found = gd.moments(matches)
    order = np.random.default_rng(info["seed"]).permutation(len(found))[: info["moments_requested"]]
    picked = [found[int(i)] for i in order]
    if info["mirror"]:
        picked = [x for m in picked for x in (m, replace(m, mirrored=True))]
    rank = {"hard": 0, "medium": 1, "easy": 2}
    rows = sorted((r for r in pool if job_of(r["id"]) is not None),
                  key=lambda r: (rank.get(r["band"], 3), _sha(f"{SEED}:b:{r['id']}")))  # fmt: skip
    out, bad = [], 0
    for r in rows[:max_bases]:
        j = job_of(r["id"])
        m = picked[j]
        if (m.match, m.frame, m.mirrored) != (*scene_of(r["id"]), ":m:" in r["id"]):
            bad += 1
            continue
        out.append((m, info["seed"] * JOB_MULT + j, consts, r["band"]))
    if bad:
        raise SystemExit(f"{bad} pool rows do not match their corpus job: wrong corpus dir?")
    return out, {"bases": len(out), "seed": info["seed"]}


def twins(args) -> None:
    from halo_sport.eval import faithfulness as fa  # noqa: PLC0415

    bases, rep = pool_bases(args.corpus, _rows(args.pool), args.max_bases)
    sys.stdout.write(f"pool twins: {json.dumps(rep)}\n")
    sys.stdout.flush()
    args.out.mkdir(parents=True, exist_ok=True)
    t0, results = time.time(), []
    with ProcessPoolExecutor(args.workers) as ex, (args.out / "search_results.jsonl").open("w") as f:
        for k, r in enumerate(ex.map(fa.pair_job, bases, chunksize=1), start=1):
            results.append(r)
            f.write(json.dumps(r) + "\n")
            f.flush()
            if k % 20 == 0:
                n = sum(len(x["twins"]) for x in results)
                sys.stdout.write(f"pool twins: {k}/{len(bases)} bases, {n} twins, {time.time() - t0:.0f} s\n")
                sys.stdout.flush()
    kinds = Counter(f"{t['kind']}:{'flip' if t['flips'] else 'same'}" for r in results for t in r["twins"])
    rep |= {"twins": sum(kinds.values()), "by_kind": dict(sorted(kinds.items())), "wall_seconds": time.time() - t0}
    (args.out / "twins_report.json").write_text(json.dumps(rep, indent=1) + "\n")
    sys.stdout.write(json.dumps(rep, indent=1) + "\n")


# ---------------------------------------------------------------------------------------------------------------------
# Candidates
# ---------------------------------------------------------------------------------------------------------------------


def _cand(r: Mapping, typ: str, answer: Mapping, band: str | None, kind: str, extra: Mapping | None = None) -> dict:
    return {"id": r["id"], "prompt": r["prompt"], "answer": json.dumps(answer), "layout": r.get("layout"),
            "band": band, "kind": kind, "type": typ, **(extra or {})}  # fmt: skip


def candidates(args) -> None:
    from halo_sport.jobs import build_sft_v5b as v5b  # noqa: PLC0415
    from halo_sport.reward import SYSTEM_PROMPT  # noqa: PLC0415

    pool = _rows(args.pool)
    plain_src = sorted((r for r in pool if job_of(r["id"]) is not None), key=lambda r: _sha(f"{SEED}:p:{r['id']}"))
    out, rep = [], Counter()
    for r in plain_src[: CANDIDATES["plain"]]:
        a = _answer(r)
        out.append(_cand(r, "plain", a, r["band"], kind_of(a["truth"])))
    # Stated-stakes twins: other scenes first (hash order from the end), then any pool scene.
    for k, r in enumerate(list(reversed(plain_src)) + [r for r in pool if job_of(r["id"]) is None]):
        if sum(c["type"] == "stakes" for c in out) == CANDIDATES["stakes"]:
            break
        a = _answer(r)
        row = {"id": r["id"], "system": SYSTEM_PROMPT, "prompt": r["prompt"], "truth": a["truth"],
               "listed_ids": a["listed_ids"], "layout": r.get("layout"), "band": r["band"]}  # fmt: skip
        want = ("trap", "safe")[sum(c["type"] == "stakes" for c in out) % 2]  # half traps, half safe

        def accept(ps, evs, want=want) -> bool:
            from halo_sport.generate_dataset import balance_class  # noqa: PLC0415

            return balance_class([SimpleNamespace(p=p, ev=e) for p, e in zip(ps, evs, strict=True)]) == want

        t = v5b.stakes_twin(row, k, accept=accept)
        if t is None or not v5b._graded_ok(t):  # noqa: SLF001
            rep["stakes_refused"] += 1
            continue
        ans = {"truth": t["truth"], "listed_ids": t["listed_ids"]}
        band = band_of([o["ev"] for o in t["truth"]])
        if band is None:
            rep["stakes_below_g_min"] += 1
            continue
        out.append(_cand(t, "stakes", ans, band, kind_of(t["truth"]), {"columns": t["columns"]}))
    # Physical and rule-toggle twins: the old pool's own counterfactual rows, then the new search, rule toggles and
    # choice-flipping twins first, one per (scene, kind).
    phys = [(r, "cf") for r in pool if job_of(r["id"]) is None]
    found = [t for x in _rows(args.twins / "search_results.jsonl") for t in x.get("twins", [])]
    found.sort(key=lambda t: (not t["kind"].startswith("offside"), not t["flips"], _sha(t["row"]["id"] + t["kind"])))
    seen = set()
    for r, kind_name in phys:
        a = _answer(r)
        out.append(_cand(r, "physical", a, r["band"], kind_of(a["truth"]), {"twin_kind": kind_name}))
    for t in found:
        if sum(c["type"] == "physical" for c in out) >= CANDIDATES["physical"]:
            break
        row = t["row"]
        key = (scene_of(row["id"]), t["kind"])
        if key in seen or not v5b._graded_ok(row):  # noqa: SLF001
            rep["physical_refused"] += key not in seen
            continue
        seen.add(key)
        band = band_of([o["ev"] for o in row["truth"]])
        if band is None:
            rep["physical_below_g_min"] += 1
            continue
        ans = {"truth": row["truth"], "listed_ids": row["listed_ids"]}
        out.append(_cand(row | {"id": f"{row['id']}:{t['kind']}"}, "physical", ans, band, kind_of(row["truth"]),
                         {"twin_kind": t["kind"], "flips": t["flips"]}))  # fmt: skip
    ids = [c["id"] for c in out]
    if len(set(ids)) != len(ids):
        raise SystemExit("duplicate candidate ids")
    _write(args.out / "candidates.jsonl", out)
    pre = [{"id": c["id"], "system": SYSTEM_PROMPT, "prompt": c["prompt"], **json.loads(c["answer"]),
            "band": c["band"], "layout": c["layout"], "max_tokens": CAP} for c in out]  # fmt: skip
    _write(args.out / "prefilter" / "prefilter.jsonl", pre)
    summary = {"candidates": len(out), "by_type": dict(Counter(c["type"] for c in out)),
               "by_type_band_kind": dict(Counter(f"{c['type']}:{c['band']}:{c['kind']}" for c in sorted(
                   out, key=lambda c: (c["type"], c["band"] or "", c["kind"])))), **dict(rep)}  # fmt: skip
    (args.out / "candidates_report.json").write_text(json.dumps(summary, indent=1) + "\n")
    sys.stdout.write(json.dumps(summary, indent=1) + "\n")


# ---------------------------------------------------------------------------------------------------------------------
# Selection after the pre-filter
# ---------------------------------------------------------------------------------------------------------------------


def choice_spread(item: Mapping, answers: Sequence[Mapping]) -> tuple[float, int]:
    """SD of ``R_choice`` over the valid answers, and their count."""
    from halo_sport import evaluate as core  # noqa: PLC0415

    rc = []
    for a in answers:
        g = core.grade(item, a["text"], a.get("finish_reason"))
        if g["valid"]:
            rc.append(g["r_choice"])
    return (float(np.std(rc)) if len(rc) >= 2 else 0.0), len(rc)


def quotas(n: int) -> dict[tuple[str, str, str], int]:
    """Per (band, type, kind) target counts: band × type shares of ``n``, half traps, half safe."""
    q = {}
    for b, sb in BANDS.items():
        for t, st in TYPES.items():
            k = round(n * sb * st)
            q[b, t, "trap"], q[b, t, "safe"] = (k + 1) // 2, k // 2
    return q


def select(args) -> None:
    d = args.dir
    cands = {c["id"]: c for c in _rows(d / "candidates.jsonl")}
    items = {r["id"]: r for r in _rows(d / "prefilter" / "prefilter.jsonl")}
    spread, valid = {}, {}
    for c in _rows(args.answers):
        spread[c["id"]], valid[c["id"]] = choice_spread(items[c["id"]], c["answers"])
    useful = [i for i in cands if spread.get(i, 0.0) >= SPREAD and cands[i]["kind"] in ("trap", "safe")]
    by: dict[tuple, list[str]] = {}
    for i in sorted(useful, key=lambda i: _sha(f"{SEED}:s:{i}")):
        c = cands[i]
        by.setdefault((c["band"], c["type"], c["kind"]), []).append(i)
    q = quotas(args.n)
    pick, short = [], Counter()
    for key, k in q.items():
        got = by.get(key, [])[:k]
        pick += got
        short[key] += k - len(got)
    # Refill a shortfall inside its band and class (trap or safe) with another type, so the band stays balanced.
    taken = set(pick)
    for (b, t, kd), miss in list(short.items()):
        for alt in [(b, t2, kd) for t2 in TYPES if t2 != t]:
            if miss <= 0:
                break
            extra = [i for i in by.get(alt, []) if i not in taken][:miss]
            pick += extra
            taken |= set(extra)
            miss -= len(extra)
        short[b, t, kd] = miss
    sft_scenes = set()
    for p in args.sft:
        for x in p.read_text().splitlines():
            r = json.loads(x)
            if r.get("source", "").endswith("general"):
                continue
            with_scene = r["id"]
            try:
                sft_scenes.add(scene_of(with_scene))
            except (ValueError, IndexError):
                continue
    from halo_sport.eval import sealed  # noqa: PLC0415

    scenes = {scene_of(i) for i in pick}
    bad = sorted({m for m, _ in scenes} & (set(sealed.HELD_OUT) | set(sealed.DEVELOPMENT)))
    overlap = {"sft_scene": len(scenes & sft_scenes), "development_or_held_out_matches": bad}
    if overlap["sft_scene"] or bad:
        raise SystemExit(f"pool overlap: {overlap}")
    rows = [{k: cands[i][k] for k in ("prompt", "answer", "id", "layout", "band")} for i in pick]
    rows.sort(key=lambda r: _sha(f"{SEED}:o:{r['id']}"))
    _write(d / "grpo.jsonl", rows)
    meta = [cands[i] | {"choice_spread": spread[i], "valid_answers": valid[i]} for i in pick]
    _write(d / "pool_meta.jsonl", meta)
    sp = [spread.get(i, 0.0) for i in cands]
    man = {"variant": "GRPO phase 1 pool v2 (plan Step 3): plain + stated-stakes twins + physical/rule-toggle twins",
           "seed": SEED, "rows": len(rows), "target": args.n,
           "candidates": len(cands), "answered": len(spread),
           "useful_share_by_type": {t: float(np.mean([spread.get(i, 0.0) >= SPREAD for i in cands
                                                       if cands[i]["type"] == t])) for t in TYPES},
           "mean_choice_spread": float(np.mean(sp)) if sp else math.nan,
           "by_type": dict(Counter(cands[i]["type"] for i in pick)),
           "by_band": dict(Counter(cands[i]["band"] for i in pick)),
           "by_band_kind": dict(Counter(f"{cands[i]['band']}:{cands[i]['kind']}" for i in pick)),
           "shortfall": {":".join(k): v for k, v in short.items() if v > 0},
           "overlap": overlap | {"sft_files": [str(p) for p in args.sft]},
           "sha256": hashlib.sha256((d / "grpo.jsonl").read_bytes()).hexdigest()}  # fmt: skip
    (d / "pool_manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    sys.stdout.write(json.dumps(man, indent=1) + "\n")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("twins")
    t.add_argument("--corpus", type=Path, required=True)
    t.add_argument("--pool", type=Path, required=True)
    t.add_argument("--max-bases", type=int, default=170)
    t.add_argument("--workers", type=int, default=14)
    t.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("candidates")
    c.add_argument("--pool", type=Path, required=True)
    c.add_argument("--twins", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("select")
    s.add_argument("--dir", type=Path, required=True)
    s.add_argument("--answers", type=Path, required=True)
    s.add_argument("--sft", type=Path, action="append", required=True)
    s.add_argument("--n", type=int, default=1000)
    args = ap.parse_args(argv)
    {"twins": twins, "candidates": candidates, "select": select}[args.cmd](args)


if __name__ == "__main__":
    main()
