"""Inputs of the "prompting cannot do it" suite (``halo_sport/jobs/gepa_frontier.py``): development splits for GEPA,
the sealed job inputs, and the stratified 100-item sealed M1 frontier subset. CPU only, deterministic.

    # development (zero leakage): fewshot_8.json, m1_gepa_train.jsonl (60), m1_gepa_val.jsonl (100), manifest.json
    python -m halo_sport.eval.gepa_frontier_inputs dev --m1-dev DEV/m1.jsonl --out GF/inputs
    # sealed job inputs (copies of the sealed M1 and M3 + the few-shot set + gepa_best), and the frontier subset
    python -m halo_sport.eval.gepa_frontier_inputs sealed --gepa-best GF/gepa_best_prompt.json --out GF/sealed_inputs --final-sealed-run
    python -m halo_sport.eval.gepa_frontier_inputs frontier100 --out GF/inputs/m1_frontier_100.jsonl --final-sealed-run
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

from halo_sport.eval import sealed
from halo_sport.eval.ladder_common import largest_remainder, rank

DATA = Path.home() / "Projects/white/data"
SEALED_IN = DATA / "final_sealed_eval/inputs"
TAG = "gepa_frontier"
SEED = 1212
N_TRAIN, N_VAL, N_FRONTIER = 60, 100, 100


def _rows(p: Path) -> list[dict]:
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def _write(p: Path, rows: Sequence[Mapping]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def best_idx(r: Mapping) -> int:
    return max(range(len(r["truth"])), key=lambda i: r["truth"][i]["ev"])


def category(r: Mapping) -> str:
    if r["truth"][best_idx(r)]["is_shot"]:
        return "shot"
    if r["kind"] == "trap":
        return "offside_trap" if r.get("offside") else "pass_trap"
    return "clear_pass" if r["band"] == "easy" else "safe_pass"


def fewshot_answer(r: Mapping) -> str:
    """The factored answer of an engine-labelled example: engine p; engine v and c divided by one common scale
    ``s = max(1, max v, max c)`` (fits the prompt's 0-1 range, keeps the EV order); then ``choice <engine best>``."""
    s = max(1.0, *(t["v"] for t in r["truth"]), *(t["c"] for t in r["truth"]))
    lines = [f"{i} p={t['p']:.2f} v={t['v'] / s:.3f} c={t['c'] / s:.3f}" for i, t in enumerate(r["truth"], 1)]
    return "\n".join([*lines, f"choice {best_idx(r) + 1}"])


def pick_fewshot(pool: Sequence[Mapping]) -> list[dict]:
    """8 examples, 2 per category (shot best, offside trap, pass trap, clear pass), at most 5 options, distinct
    moments (``group``), seeded order; a category short of rows is filled from ``safe_pass``, then any row."""
    order = sorted((r for r in pool if len(r["truth"]) <= 5), key=lambda r: rank(TAG + ":fewshot", SEED, r["id"]))
    chosen: list[dict] = []
    groups: set[str] = set()

    def take(pred, n):
        for r in order:
            if n == 0:
                return 0
            if r["group"] not in groups and r not in chosen and pred(r):
                chosen.append(r)
                groups.add(r["group"])
                n -= 1
        return n

    short = 0
    for cat in ("shot", "offside_trap", "pass_trap", "clear_pass"):
        short += take(lambda r, c=cat: category(r) == c, 2)
    short = take(lambda r: category(r) == "safe_pass", short)
    take(lambda r: True, short)
    return chosen


def stratified(pool: Sequence[Mapping], n: int, tag: str, exclude_groups: set[str]) -> list[dict]:
    """``n`` rows by (kind, band) in proportion to the pool (largest remainder), seeded rank within a stratum, at most
    one row per moment (``group``: a mirrored twin never lands in two splits)."""
    rows = [r for r in pool if r["group"] not in exclude_groups]
    strata = Counter((r["kind"], r["band"]) for r in rows)
    quota = largest_remainder({f"{k}|{b}": v for (k, b), v in strata.items()}, n)
    out, used = [], set()
    for key in sorted(quota):
        k, b = key.split("|")
        cand = sorted((r for r in rows if (r["kind"], r["band"]) == (k, b)), key=lambda r: rank(tag, SEED, r["id"]))
        got = 0
        for r in cand:
            if got == quota[key]:
                break
            if r["group"] in used:
                continue
            out.append(r)
            used.add(r["group"])
            got += 1
    if len(out) < n:  # a stratum short of distinct moments: fill by rank from the rest
        for r in sorted(rows, key=lambda r: rank(tag + ":fill", SEED, r["id"])):
            if len(out) == n:
                break
            if r["group"] not in used:
                out.append(r)
                used.add(r["group"])
    return sorted(out, key=lambda r: r["id"])


def build_dev(m1_dev: Path, out: Path) -> dict:
    dev = _rows(m1_dev)
    held = set(sealed.HELD_OUT)
    sealed_ids = {json.loads(x)["id"] for x in (SEALED_IN / "m1.jsonl").read_text().splitlines() if x.strip()}
    sealed_groups = {json.loads(x)["group"] for x in (SEALED_IN / "m1.jsonl").read_text().splitlines() if x.strip()}
    assert not {r["match"] for r in dev} & held, "development pool names a held-out match"
    assert not {r["id"] for r in dev} & sealed_ids, "development pool shares an item id with sealed m1.jsonl"
    assert not {r["group"] for r in dev} & sealed_groups, "development pool shares a moment with sealed m1.jsonl"
    sealed.check_matches({r["match"] for r in dev})
    fs = pick_fewshot(dev)
    g_fs = {r["group"] for r in fs}
    train = stratified(dev, N_TRAIN, TAG + ":train", g_fs)
    g_tr = {r["group"] for r in train}
    val = stratified(dev, N_VAL, TAG + ":val", g_fs | g_tr)
    g_va = {r["group"] for r in val}
    ids = [{r["id"] for r in s} for s in (fs, train, val)]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]), "splits share an item"
    assert not (g_fs & g_tr or g_fs & g_va or g_tr & g_va), "splits share a moment"
    assert len(train) == N_TRAIN and len(val) == N_VAL and len(fs) == 8
    out.mkdir(parents=True, exist_ok=True)
    fs_doc = {"rule": "2 per category (shot best, offside trap, pass trap, clear pass), <= 5 options, distinct moments, "
              f"seeded rank sha256('{TAG}:fewshot:{SEED}:id'); answers: engine p, engine v and c / max(1, max v, max c), "
              "choice = engine best", "examples": [
                  {"id": r["id"], "match": r["match"], "category": category(r), "prompt": r["prompt"],
                   "answer": fewshot_answer(r)} for r in fs]}  # fmt: skip
    (out / "fewshot_8.json").write_text(json.dumps(fs_doc, indent=1, ensure_ascii=False) + "\n")
    _write(out / "m1_gepa_train.jsonl", train)
    _write(out / "m1_gepa_val.jsonl", val)
    files = ("fewshot_8.json", "m1_gepa_train.jsonl", "m1_gepa_val.jsonl")
    man = {"source": str(m1_dev), "source_sha256": sha(m1_dev), "pool": len(dev), "seed": SEED,
           "sha256": {f: sha(out / f) for f in files},
           "matches": {"pool": sorted({r["match"] for r in dev}), "fewshot": sorted({r["match"] for r in fs}),
                       "train": sorted({r["match"] for r in train}), "val": sorted({r["match"] for r in val})},
           "held_out": sorted(held),
           "leakage_checks": {"held_out_match_overlap": 0, "sealed_m1_item_overlap": 0, "sealed_m1_moment_overlap": 0,
                              "split_item_overlap": 0, "split_moment_overlap": 0},
           "strata": {name: dict(Counter(f"{r['kind']}|{r['band']}" for r in s))
                      for name, s in (("train", train), ("val", val))},
           "fewshot_categories": dict(Counter(category(r) for r in fs))}  # fmt: skip
    (out / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    return man


def build_frontier100(out: Path, final_sealed_run: bool) -> dict:
    """100 sealed M1 items: per held-out match 100/6 by largest remainder (ties by match id), within a match by
    (kind, band, shot-best) strata, distinct moments; seeded rank."""
    if not sealed.final_run_allowed(final_sealed_run):
        raise sealed.SealedError("frontier100 reads sealed m1.jsonl: --final-sealed-run with HALO_FINAL_EVAL=1")
    rows = _rows(SEALED_IN / "m1.jsonl")
    per_match = largest_remainder({m: 1.0 for m in sealed.HELD_OUT}, N_FRONTIER)
    picked = []
    for m in sorted(per_match):
        pool = [r for r in rows if r["match"] == m]
        picked += stratified(pool, per_match[m], f"{TAG}:frontier:{m}", set())
    _write(out, sorted(picked, key=lambda r: r["id"]))
    man = {"n": len(picked), "source_sha256": sha(SEALED_IN / "m1.jsonl"), "sha256": sha(out), "seed": SEED,
           "per_match": dict(Counter(r["match"] for r in picked)),
           "strata": dict(Counter(f"{r['kind']}|{r['band']}" for r in picked)),
           "categories": dict(Counter(category(r) for r in picked)),
           "n_options": dict(Counter(len(r["truth"]) for r in picked)), "ids": [r["id"] for r in picked]}  # fmt: skip
    out.with_suffix(".manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    return {k: v for k, v in man.items() if k != "ids"}


def build_sealed(gepa_best: Path, fewshot: Path, out: Path, final_sealed_run: bool) -> dict:
    if not sealed.final_run_allowed(final_sealed_run):
        raise sealed.SealedError("sealed inputs read sealed sets: --final-sealed-run with HALO_FINAL_EVAL=1")
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(SEALED_IN / "m1.jsonl", out / "m1.jsonl")
    shutil.copyfile(SEALED_IN / "sportd/m3.jsonl", out / "m3.jsonl")
    shutil.copyfile(fewshot, out / "fewshot_8.json")
    shutil.copyfile(gepa_best, out / "gepa_best_prompt.json")
    files = ("m1.jsonl", "m3.jsonl", "fewshot_8.json", "gepa_best_prompt.json")
    man = {"sha256": {f: sha(out / f) for f in files},
           "sealed_source_sha256": {"m1.jsonl": sha(SEALED_IN / "m1.jsonl"), "m3.jsonl": sha(SEALED_IN / "sportd/m3.jsonl")},
           "matches": list(sealed.HELD_OUT)}  # fmt: skip
    assert man["sha256"]["m1.jsonl"] == man["sealed_source_sha256"]["m1.jsonl"]
    (out / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    return man


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dev")
    d.add_argument("--m1-dev", type=Path, required=True)
    d.add_argument("--out", type=Path, required=True)
    f = sub.add_parser("frontier100")
    f.add_argument("--out", type=Path, required=True)
    f.add_argument(sealed.CLI_FLAG, dest="final_sealed_run", action="store_true")
    s = sub.add_parser("sealed")
    s.add_argument("--gepa-best", type=Path, required=True)
    s.add_argument("--fewshot", type=Path, default=DATA / "gepa_frontier/inputs/fewshot_8.json")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument(sealed.CLI_FLAG, dest="final_sealed_run", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "dev":
        res = build_dev(a.m1_dev, a.out)
    elif a.cmd == "frontier100":
        res = build_frontier100(a.out, a.final_sealed_run)
    else:
        res = build_sealed(a.gepa_best, a.fewshot, a.out, a.final_sealed_run)
    print(json.dumps(res, indent=1)[:4000])  # noqa: T201


if __name__ == "__main__":
    main()
