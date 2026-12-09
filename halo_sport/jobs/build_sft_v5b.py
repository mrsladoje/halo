"""sft-v5b data: a short continuation of the sealed SFT v5 (GRPO phase 1 plan, Step 4).

Mix (DEFAULT, ~3,000 rows): 35% stated-stakes twins (columns + stakes line, PRD §6.2), 15% physical and rule-toggle
twins at their natural yield (counterfactual intervention pairs, from the training corpus), 50% replay of SFT v5 rows
(~200 general, ~50 plain football, the rest football decision and <tags> rows).

Every row is an SFT-side scene: no GRPO pool scene, no scene within ``augment_sft.GUARD_S`` of one, no development or
held-out match.

    python -m halo_sport.jobs.build_sft_v5b twins --corpus data/corpus/corpus-bb2bd150 --pool <v5>/grpo.jsonl \
        --max-bases 330 --workers 14 --out data/sft_v5b/twins
    python -m halo_sport.jobs.build_sft_v5b build --views data/sft_v5/football_views.jsonl --twins data/sft_v5b/twins \
        --v5 <v5 dir> --out data/final/bb2bd150-s138-gemma4-v5b
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SEED = 20261209
STAKE_LINE = "Stakes: the options table states each option's value if it works and its cost if it fails."
STAKE_COLUMNS = (("gain", "cost"), ("win_val", "lose_val"), ("reward", "penalty"))
TRANSFER_COLUMNS = {"payout", "stake", "pot_before_bet", "bet", "delivery_val", "crash_loss"}
MIN_GAP = 0.08
MIX = {"stakes": 0.35, "twins": 0.15, "replay": 0.50}
REPLAY = {"general": 200, "plain_football": 50, "football_tags": 450}  # the rest of the replay share: football


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def _rows(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def _write(p: Path, rows: Iterable[Mapping]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))


def scene_of(row_id: str) -> tuple[str, int]:
    """``(match, frame)`` of a row or moment id (``match:frame:...``; a ``tags:`` prefix is dropped)."""
    parts = row_id.removeprefix("tags:").split(":")
    return parts[0], int(parts[1])


# ---------------------------------------------------------------------------------------------------------------------
# GRPO pool guard
# ---------------------------------------------------------------------------------------------------------------------


class PoolGuard:
    """Scenes of a GRPO pool and their guard band (same match and period, within ``GUARD_S`` seconds)."""

    def __init__(self, pool_ids: Iterable[str]) -> None:
        from halo_sport.gate1a_movement import track  # noqa: PLC0415
        from halo_sport.jobs.augment_sft import GUARD_S  # noqa: PLC0415

        self.guard_s = GUARD_S
        self._track = track
        self.scenes = {scene_of(i) for i in pool_ids}
        self.near: dict[tuple[str, int], list[int]] = {}
        for m, f in self.scenes:
            tr = track(m)
            self.near.setdefault((m, int(tr.period[f])), []).append(f)

    def blocks(self, match: str, frame: int) -> bool:
        if (match, frame) in self.scenes:
            return True
        tr = self._track(match)
        near = self.near.get((match, int(tr.period[frame])), [])
        return any(abs(frame - f) <= self.guard_s * tr.fps for f in near)


# ---------------------------------------------------------------------------------------------------------------------
# Physical and rule-toggle twins from the training corpus
# ---------------------------------------------------------------------------------------------------------------------


def training_bases(corpus: Path, guard: PoolGuard, max_bases: int) -> tuple[list[tuple], dict]:
    """Kept training-corpus jobs (``faithfulness.bases_from`` per shard), outside the pool guard, round robin over
    the shards (hard band first inside each shard), at most one base per scene."""
    from halo_sport.eval import faithfulness as fa  # noqa: PLC0415
    from halo_sport.eval import sealed  # noqa: PLC0415

    shards = sorted((p for p in corpus.glob("shard_*") if (p / "labelled.jsonl").exists()),
                    key=lambda p: int(p.name.split("_")[1]))  # fmt: skip
    per_shard, blocked = [], 0
    need_per_shard = max_bases // max(1, min(len(shards), 8)) + 1
    for sh in shards[:8]:
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "shard.json").write_text((sh / "shard.json").read_text())
            (Path(tmp) / "decisions.jsonl").symlink_to(sh / "labelled.jsonl")
            info = json.loads((sh / "shard.json").read_text())
            bad = set(info["matches"]) & (set(sealed.HELD_OUT) | set(sealed.DEVELOPMENT))
            if bad:
                raise SystemExit(f"{sh}: development or held-out matches {sorted(bad)}")
            got = []
            for b in fa.bases_from(Path(tmp)):
                if guard.blocks(b[0].match, b[0].frame):
                    blocked += 1
                    continue
                got.append(b)
                if len(got) >= need_per_shard:
                    break
            per_shard.append(got)
    out, seen = [], set()
    for i in range(max(len(x) for x in per_shard)):
        for got in per_shard:
            if i < len(got) and (got[i][0].match, got[i][0].frame) not in seen and len(out) < max_bases:
                seen.add((got[i][0].match, got[i][0].frame))
                out.append(got[i])
    return out, {"shards": [p.name for p in shards[:8]], "bases": len(out), "blocked_by_pool_guard": blocked}


def twins(args) -> None:
    from halo_sport.eval import faithfulness as fa  # noqa: PLC0415

    guard = PoolGuard(r["id"] for r in _rows(args.pool))
    bases, rep = training_bases(args.corpus, guard, args.max_bases)
    sys.stdout.write(f"twins: {json.dumps(rep)}\n")
    sys.stdout.flush()
    t0, results = time.time(), []
    args.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as ex, (args.out / "search_results.jsonl").open("w") as f:
        for k, r in enumerate(ex.map(fa.pair_job, bases, chunksize=1), start=1):
            results.append(r)
            f.write(json.dumps(r) + "\n")
            f.flush()
            if k % 20 == 0:
                n = sum(len(x["twins"]) for x in results)
                sys.stdout.write(f"twins: {k}/{len(bases)} bases, {n} twins, {time.time() - t0:.0f} s\n")
                sys.stdout.flush()
    kinds = Counter((t["kind"], t["flips"]) for r in results for t in r["twins"])
    rep |= {"twins": sum(kinds.values()), "by_kind_flips": {f"{k}:{'flip' if fl else 'same'}": n
                                                            for (k, fl), n in sorted(kinds.items())},
            "wall_seconds": time.time() - t0}  # fmt: skip
    (args.out / "twins_report.json").write_text(json.dumps(rep, indent=1) + "\n")
    sys.stdout.write(json.dumps(rep, indent=1) + "\n")


# ---------------------------------------------------------------------------------------------------------------------
# Stated-stakes twins (PRD §6.2)
# ---------------------------------------------------------------------------------------------------------------------


def _ev(p: float, v: float, c: float) -> float:
    return p * v - (1 - p) * c


def stakes_values(truth: Sequence[Mapping], rng: np.random.Generator, tries: int = 2000, accept=None
                  ) -> list[tuple[float, float]] | None:  # fmt: skip
    """The decision's own (V, C) pairs at the printed precision (0.1), reassigned across its non-shot options (a shot
    keeps its own pair) so that another option is best by at least ``MIN_GAP`` of the EV range; every cost ≥ 0.
    ``None`` when ``tries`` draws find none."""
    vc = [(round(o["v"], 1), round(o["c"], 1)) for o in truth]
    if any(c < 0 for _, c in vc):
        return None
    free = [i for i, o in enumerate(truth) if not o.get("is_shot")]
    if len(free) < 2:
        return None
    best0 = int(np.argmax([o["ev"] for o in truth]))
    for _ in range(tries):
        order = [free[int(j)] for j in rng.permutation(len(free))]
        new = list(vc)
        for i, src in zip(free, order, strict=True):
            new[i] = vc[src]
        if new == vc:
            continue
        evs = [_ev(round(o["p"], 2), *new[i]) for i, o in enumerate(truth)]
        top = np.argsort(evs)[::-1]
        span = max(evs) - min(evs)
        moved = int(top[0]) != best0 and span > 1e-9 and (evs[top[0]] - evs[top[1]]) / span >= MIN_GAP
        if moved and (accept is None or accept([round(o["p"], 2) for o in truth], evs)):
            return new
    return None


def add_stake_columns(prompt: str, values: Sequence[tuple[float, float]], names: tuple[str, str]) -> str:
    """The prompt with the two stated columns at the end of the OPTIONS table and the stakes line after the sport
    line (the summary layout gets ``name=value`` fields)."""
    if set(names) & TRANSFER_COLUMNS:
        raise ValueError(f"column names {names} belong to a transfer set")
    lines = prompt.splitlines()
    at = lines.index("OPTIONS")
    if lines[at + 1].startswith("id "):
        lines[at + 1] += f" {names[0]} {names[1]}"
        for i, (v, c) in enumerate(values):
            assert lines[at + 2 + i].split()[0] == str(i + 1), lines[at + 2 + i]
            lines[at + 2 + i] += f" {v:.1f} {c:.1f}"
    else:
        for i, (v, c) in enumerate(values):
            assert lines[at + 1 + i].split()[0] == str(i + 1), lines[at + 1 + i]
            lines[at + 1 + i] += f" {names[0]}={v:.1f} {names[1]}={c:.1f}"
    s = next(j for j, x in enumerate(lines) if x.startswith("Sport:"))
    lines.insert(s + 1, STAKE_LINE)
    return "\n".join(lines) + ("\n" if prompt.endswith("\n") else "")


def stakes_twin(r: Mapping, k: int, seed: int = SEED, accept=None) -> dict | None:
    """The stated-stakes twin of a decision row with ``truth`` (engine target with the stated V and C), or ``None``."""
    from halo_sport.reward import OptionTruth, engine_answer, engine_answer_is_exact  # noqa: PLC0415

    truth0 = r["truth"]
    vals = stakes_values(truth0, np.random.default_rng([seed, int(_sha(r["id"])[:8], 16)]), accept=accept)
    if vals is None:
        return None
    truth = [dict(o) | {"v": vals[i][0], "c": vals[i][1], "ev": _ev(o["p"], *vals[i])} for i, o in enumerate(truth0)]
    key = [OptionTruth(**{f: o[f] for f in ("p", "v", "c", "ev", "is_shot", "obstacle", "upside", "downside")},
                       target=o.get("target", "")) for o in truth]  # fmt: skip
    if not engine_answer_is_exact(key):
        return None
    names = STAKE_COLUMNS[k % len(STAKE_COLUMNS)]
    return {"id": f"{r['id']}:stakes", "base_id": r["id"], "group": r.get("group"), "system": r["system"],
            "prompt": add_stake_columns(r["prompt"], vals, names), "target": engine_answer(key), "truth": truth,
            "listed_ids": r["listed_ids"], "layout": r.get("layout"), "band": r.get("band"), "kind": r.get("kind"),
            "columns": list(names), "best_twin": 1 + int(np.argmax([o["ev"] for o in truth])),
            "best_base": 1 + int(np.argmax([o["ev"] for o in truth0]))}  # fmt: skip


def _graded_ok(row: Mapping) -> bool:
    """The target is a valid answer with the true choice, tags, arithmetic and audit against the row's own truth
    (``r_p`` and ``r_vc`` may lose a little to the printed precision)."""
    from halo_sport import evaluate as core  # noqa: PLC0415

    g = core.grade(row, row["target"])
    return bool(g["valid"]) and all(g[p] >= 0.999 for p in ("r_choice", "r_why", "r_arith", "r_audit")) and (
        g["r_p"] >= 0.98 and g["r_vc"] >= 0.95
    )


def _decode(r: dict) -> dict:
    """Row fields the views file stores as Python reprs (``truth``, ``listed_ids``) as objects."""
    import ast  # noqa: PLC0415

    for f in ("truth", "listed_ids"):
        if isinstance(r.get(f), str):
            r[f] = ast.literal_eval(r[f])
    return r


def pick_stakes(views: Sequence[dict], n: int, guard: PoolGuard) -> tuple[list[dict], dict]:
    """``n`` stakes twins from distinct scenes, equal thirds per band (hash order), outside the pool guard."""
    by_band: dict[str, list[dict]] = {}
    for r in sorted(views, key=lambda r: _sha(f"{SEED}:s:{r['id']}")):
        by_band.setdefault(r.get("band") or "none", []).append(r)
    want = {b: n // len(by_band) + (1 if i < n % len(by_band) else 0) for i, b in enumerate(sorted(by_band))}
    out, seen, rep = [], set(), Counter()
    tried: set[str] = set()
    # Equal thirds per band first; a band's shortfall is then filled from the other bands.
    for b in [*sorted(by_band), *(["*"] * 1)]:
        got = 0
        rows = by_band[b] if b != "*" else sorted((r for v in by_band.values() for r in v),
                                                   key=lambda r: _sha(f"{SEED}:f:{r['id']}"))  # fmt: skip
        cap = want[b] if b != "*" else n - len(out)
        for r in rows:
            if got == cap:
                break
            if r["id"] in tried:
                continue
            tried.add(r["id"])
            sc = scene_of(r["id"])
            if sc in seen:
                continue
            if guard.blocks(*sc):
                rep["blocked_by_pool_guard"] += 1
                continue
            t = stakes_twin(_decode(dict(r)), len(out))
            if t is None:
                rep["no_permutation_or_not_exact"] += 1
                continue
            if not _graded_ok(t):
                rep["target_not_full_reward"] += 1
                continue
            seen.add(sc)
            out.append(t)
            got += 1
    rep = dict(rep) | {"twins": len(out), "by_band": dict(Counter(t["band"] for t in out)),
            "by_columns": dict(Counter(" ".join(t["columns"]) for t in out)),
            "best_moved": sum(t["best_twin"] != t["best_base"] for t in out)}  # fmt: skip
    return out, rep


def pick_twins(results: Sequence[Mapping], n: int, guard: PoolGuard) -> tuple[list[dict], dict]:
    """Up to ``n`` physical and rule-toggle twin rows at their natural yield: every rule-toggle twin, then every
    choice-flipping twin, then the rest round robin over the kinds; one twin per (scene, kind)."""
    cands = [t | {"band": r.get("band")} for r in results for t in r.get("twins", [])]
    rule = [t for t in cands if t["kind"].startswith("offside")]
    flip = [t for t in cands if t["flips"] and t not in rule]
    rest: dict[str, list] = {}
    for t in cands:
        if t not in rule and t not in flip:
            rest.setdefault(t["kind"], []).append(t)
    order = rule + flip
    for i in range(max((len(v) for v in rest.values()), default=0)):
        order += [v[i] for k, v in sorted(rest.items()) if i < len(v)]
    out, seen, rep = [], set(), Counter()
    for t in order:
        if len(out) == n:
            break
        row = t["row"]
        key = (scene_of(row["id"]), t["kind"])
        if key in seen:
            continue
        if guard.blocks(*key[0]):
            rep["blocked_by_pool_guard"] += 1
            continue
        if not _graded_ok(row):
            rep["target_not_full_reward"] += 1
            continue
        seen.add(key)
        out.append(row | {"id": f"{row['id']}:{t['kind']}", "twin_kind": t["kind"], "flips": t["flips"]})
    rep = dict(rep) | {"rows": len(out), "candidates": len(cands),
            "by_kind": dict(Counter(f"{r['twin_kind']}:{'flip' if r['flips'] else 'same'}" for r in out))}  # fmt: skip
    return out, rep


def _msg(r: Mapping, source: str) -> dict:
    return {"messages": [{"role": "system", "content": r["system"]}, {"role": "user", "content": r["prompt"]},
                         {"role": "assistant", "content": r["target"]}],
            "id": r["id"], "layout": r.get("layout"), "source": source}  # fmt: skip


def pick_replay(v5_sft: Path, n: int, exclude=None) -> tuple[list[dict], dict]:
    """``exclude(row) -> bool`` drops rows before the seeded order (None: every row, the v5b build)."""
    by: dict[str, list[dict]] = {}
    dropped = 0
    for x in v5_sft.read_text().splitlines():
        r = json.loads(x)
        if exclude is not None and exclude(r):
            dropped += 1
            continue
        by.setdefault(r["source"], []).append(r)
    quota = dict(REPLAY) | {"football": n - sum(REPLAY.values())}
    out = []
    for src, k in quota.items():
        rows = sorted(by[src], key=lambda r: _sha(f"{SEED}:r:{r['id']}"))
        if len(rows) < k:
            raise SystemExit(f"replay: only {len(rows)} {src} rows for {k}")
        out += [r | {"source": f"replay_{src}"} for r in rows[:k]]
    return out, {"replay": len(out), "by_source": quota} | ({"excluded": dropped} if exclude is not None else {})


def build(args) -> None:
    v5 = args.v5
    pool = _rows(v5 / "grpo.jsonl")
    guard = PoolGuard(r["id"] for r in pool)
    n_st, n_tw = round(args.n * MIX["stakes"]), round(args.n * MIX["twins"])
    views = _rows(args.views)
    stakes, st_rep = pick_stakes(views, n_st, guard)
    results = _rows(args.twins / "search_results.jsonl")
    twin_rows, tw_rep = pick_twins(results, n_tw, guard)
    n_rep = args.n - len(stakes) - len(twin_rows)  # a twin shortfall (natural yield) is filled with replay
    replay, rp_rep = pick_replay(v5 / "sft.jsonl", n_rep)
    rows = [_msg(r, "stakes_twin") for r in stakes] + [_msg(r, "physical_twin") for r in twin_rows] + replay
    rows.sort(key=lambda r: _sha(f"{SEED}:o:{r['id']}"))
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise SystemExit("duplicate row ids")
    from halo_sport.eval import sealed  # noqa: PLC0415

    football = [r for r in rows if r["source"] != "replay_general"]
    scenes = {scene_of(r["id"].removeprefix("plain:")) for r in football}
    bad = {m for m, _ in scenes} & (set(sealed.HELD_OUT) | set(sealed.DEVELOPMENT))
    pool_scenes = {scene_of(r["id"]) for r in pool}
    new_scenes = {scene_of(r["id"]) for r in rows if not r["source"].startswith("replay_")}
    overlap = {"scene": len(scenes & pool_scenes),
               "guard": sum(guard.blocks(*sc) for sc in new_scenes if sc not in pool_scenes),
               "replay_in_guard_band_info": sum(guard.blocks(*sc) for sc in scenes - new_scenes),
               "prompt": len({r["messages"][-2]["content"] for r in football} & {r["prompt"] for r in pool}),
               "development_or_held_out_matches": sorted(bad)}  # fmt: skip
    if overlap["scene"] or overlap["guard"] or overlap["prompt"] or bad:
        raise SystemExit(f"overlap with the GRPO pool or sealed matches: {overlap}")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    _write(out / "sft.jsonl", rows)
    _write(out / "stakes_twins.jsonl", stakes)
    _write(out / "physical_twins.jsonl", twin_rows)
    (out / "grpo.jsonl").write_bytes((v5 / "grpo.jsonl").read_bytes())  # the launcher wants one; GRPO uses the new pool

    def sha(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()

    man = {"variant": "sft-v5b: continuation of sealed SFT v5 on stated-stakes twins, physical and rule-toggle twins, "
                      "and SFT v5 replay (GRPO phase 1 plan, Step 4)",
           "seed": SEED, "sft_rows_total": len(rows), "sft_rows": len(rows),
           "sft_sources": dict(Counter(r["source"] for r in rows)),
           "stakes": st_rep, "twins": tw_rep, "replay": rp_rep, "pool_overlap": overlap,
           "inputs": {str(p): sha(p) for p in (args.views, args.twins / "search_results.jsonl", v5 / "sft.jsonl",
                                               v5 / "grpo.jsonl")},
           "outputs": {f: sha(out / f) for f in ("sft.jsonl", "grpo.jsonl")},
           "engine_commit": json.loads((v5 / "final_manifest.json").read_text())["engine_commit"],
           "pool_rows": len(pool), "steps": 0}  # fmt: skip
    (out / "final_manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    (out / "run.json").write_text(json.dumps({"engine_commit": man["engine_commit"], "variant": man["variant"],
                                              "made_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, indent=1) + "\n")  # fmt: skip
    sys.stdout.write(json.dumps({k: man[k] for k in ("sft_rows_total", "sft_sources", "stakes", "twins",
                                                      "pool_overlap")}, indent=1) + "\n")  # fmt: skip


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("twins")
    t.add_argument("--corpus", type=Path, required=True)
    t.add_argument("--pool", type=Path, required=True, help="the GRPO pool whose scenes and guard band are excluded")
    t.add_argument("--max-bases", type=int, default=330)
    t.add_argument("--workers", type=int, default=14)
    t.add_argument("--out", type=Path, required=True)
    b = sub.add_parser("build")
    b.add_argument("--views", type=Path, required=True, help="SFT v5 football_views.jsonl (rows with truth)")
    b.add_argument("--twins", type=Path, required=True, help="the twins command's output dir")
    b.add_argument("--v5", type=Path, required=True, help="the SFT v5 data dir (sft.jsonl, grpo.jsonl, manifest)")
    b.add_argument("--n", type=int, default=3000)
    b.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    {"twins": twins, "build": build}[args.cmd](args)


if __name__ == "__main__":
    main()
