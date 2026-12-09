"""sft-v5e: one SFT continuation from the sealed sft-v5d with the exact v5d recipe, repairing two measured data holes
(``data/phase3/v5d_cause_table.md`` results 1 and 5a), and a second unhinted stake-copy validation set.

Families (one scene -> one family -> one pair; ``build_sft_v5d.make_pair`` renders and checks every row):

  permuted        one scene with honest stakes and with ``build_sft_v5b.stakes_values`` permuted stakes (the stated
                  (v, c) pairs reassigned across options so that the winner moves). Training column families only,
                  50% hinted, positions ``end`` / ``before_target`` / ``after_target`` and two new interior slots
                  (``before_dist``: before ``dist_m``; ``between_aim``: between ``aim_x`` and ``aim_y``). Never the
                  reserved ``after_id`` position.
  physical_large  an engine twin with target-option |dp| >= 0.10, flips first (about 30% wanted), blocker-shift and
                  offside-line-shift twins before closing-speed twins.
  invariance, crossing, noncrossing, physical   the 4 v5d families again, on scenes v5d did not use.

The other half is SFT v5 replay (``build_sft_v5d.REPLAY`` quotas, rows with a transfer column word dropped).
Every v5d filter holds: calibration matches only, no development or held-out match, no pool_v2 / pool_v3 / v5 GRPO
pool scene or guard-band neighbour, no development-suite scene, no v5d family scene, no transfer column name, no
reserved column family, printed precision never reverses the winner, every target grades at full reward.

The second validation set (``copy5e``) uses a FOURTH reserved column pair (``VAL_FAMILY``) that no training family,
no v5d development family and no transfer word contains; it renders unhinted copy items (honest and permuted stakes)
at ``after_id`` and at ``before_dist`` on gate2-v4 development scenes that the v5d development suite does not use.

    python -m halo_sport.jobs.build_sft_v5e twins --corpus data/corpus/corpus-bb2bd150 --pools <grpo.jsonl> ... \
        --exclude-searched data/sft_v5b/twins data/sft_v5d_twins --v5d data/final/<v5d> --max-bases 2000 --out DIR
    python -m halo_sport.jobs.build_sft_v5e build --views data/sft_v5/football_views.jsonl --twins DIR ... \
        --v5 <v5 data dir> --pools <grpo.jsonl> ... --v5d data/final/<v5d> --devsuite <devsuite dir> --out DIR
    python -m halo_sport.jobs.build_sft_v5e valset --dev-rows <gate2-v4>/dev_rows.jsonl --devsuite <devsuite dir> \
        --out DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from halo_sport.jobs import build_sft_v5b as v5b
from halo_sport.jobs import build_sft_v5d as v5d

SEED = 20261211
# The fourth reserved stake column pair: only the copy5e validation set uses it (asserted in ``check_val_family``).
VAL_FAMILY = ("if_won", "if_lost")
NEW_POSITIONS = ("before_dist", "between_aim")  # interior slots v5d never used
TRAIN_POSITIONS = ("end", "before_target", "after_target", "between_aim")  # before_dist: validation only
VAL_POSITIONS = ("after_id", "before_dist")
FAMILIES = ("permuted", "physical_large", "invariance", "crossing", "noncrossing", "physical")
PAIRS = {"permuted": 190, "physical_large": 190, "invariance": 95, "crossing": 95, "noncrossing": 95, "physical": 95}
LARGE_DP = 0.10
FLIP_SHARE = 0.30
KIND_ORDER = {"blocker_shift": 0, "offside_line_shift": 0, "offside_toggle": 1, "closing_speed": 2}


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def _rng(*key) -> np.random.Generator:
    return np.random.default_rng([SEED, *(int(_sha(str(k))[:8], 16) for k in key)])


def _file_sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check_val_family(names: Sequence[str] = VAL_FAMILY) -> None:
    """The validation pair is outside every training family, every v5d development family, the v5b stakes families and
    the transfer words (whole names and ``_``-separated parts)."""
    used = {c for f in (*v5d.TRAIN_FAMILIES, *v5d.DEV_FAMILIES, *v5b.STAKE_COLUMNS) for c in f}
    words = set(v5d.TRANSFER_WORDS) | v5b.TRANSFER_COLUMNS
    for n in names:
        assert n not in used, f"{n}: already a stake column"
        assert n not in words and not set(n.split("_")) & words, f"{n}: a transfer word"
    assert tuple(names) not in {tuple(f) for f in (*v5d.TRAIN_FAMILIES, *v5d.DEV_FAMILIES, *v5b.STAKE_COLUMNS)}


# ---------------------------------------------------------------------------------------------------------------------
# Rendering at the new interior positions
# ---------------------------------------------------------------------------------------------------------------------


def render(prompt: str, vc: Sequence[tuple[float, float]], names: tuple[str, str], *, position: str = "end",
           descriptors: Sequence[tuple[str, str]] = (), hint: str | None = None, key: str = "") -> str:  # fmt: skip
    """``build_sft_v5d.render`` plus two interior positions: ``before_dist`` (just before ``dist_m``) and
    ``between_aim`` (between ``aim_x`` and ``aim_y``). A layout without the anchor column falls back to
    ``after_target`` (``before_dist``) or ``before_target`` (``between_aim``); the v5d positions render unchanged."""
    if position not in NEW_POSITIONS:
        return v5d.render(prompt, vc, names, position=position, descriptors=descriptors, hint=hint, key=key)
    anchor, after, fallback = {"before_dist": ("dist_m", False, "after_target"),
                               "between_aim": ("aim_x", True, "before_target")}[position]  # fmt: skip
    marker = ("__v5e_s0__", "__v5e_s1__")
    base = v5d.render(prompt, vc, marker, position="end", descriptors=descriptors, hint=hint, key=key)
    lines = base.splitlines()
    at = lines.index("OPTIONS")
    k = len(vc)
    if lines[at + 1].startswith("id "):
        head = lines[at + 1].split()
        rows = [lines[at + 2 + i].split() for i in range(k)]
        if anchor not in head:
            return v5d.render(prompt, vc, names, position=fallback, descriptors=descriptors, hint=hint, key=key)
        cut = [head.index(m) for m in marker]
        stake_vals = [[r[j] for j in cut] for r in rows]
        head = [c for j, c in enumerate(head) if j not in cut]
        rows = [[c for j, c in enumerate(r) if j not in cut] for r in rows]
        ins = head.index(anchor) + (1 if after else 0)
        head[ins:ins] = list(names)
        for r, sv in zip(rows, stake_vals, strict=True):
            r[ins:ins] = sv
        lines[at + 1 : at + 2 + k] = [" ".join(head)] + [" ".join(r) for r in rows]
    else:
        out = []
        for i in range(k):
            f = lines[at + 1 + i].split()
            kv = f[1:]
            keys = [x.split("=", 1)[0] for x in kv]
            if anchor not in keys:
                return v5d.render(prompt, vc, names, position=fallback, descriptors=descriptors, hint=hint, key=key)
            sv = [x.split("=", 1)[1] for x in kv if x.split("=", 1)[0] in marker]
            kv = [x for x in kv if x.split("=", 1)[0] not in marker]
            keys = [x.split("=", 1)[0] for x in kv]
            ins = keys.index(anchor) + (1 if after else 0)
            kv[ins:ins] = [f"{n}={v}" for n, v in zip(names, sv, strict=True)]
            out.append(" ".join([f[0], *kv]))
        lines[at + 1 : at + 1 + k] = out
    return "\n".join(lines) + ("\n" if base.endswith("\n") else "")


def option_columns(prompt: str) -> list[str]:
    """The option columns in order (``id`` first): the table header, or the keys of the first summary option line."""
    lines = prompt.splitlines()
    at = lines.index("OPTIONS")
    if lines[at + 1].startswith("id "):
        return lines[at + 1].split()
    return ["id", *(x.split("=", 1)[0] for x in lines[at + 1].split()[1:] if "=" in x)]


def slot(prompt: str, names: Sequence[str]) -> tuple[str, str | None]:
    """The columns left and right of the stake pair (``None`` right of the last column)."""
    cols = option_columns(prompt)
    j = cols.index(names[0])
    assert cols[j + 1] == names[1], (cols, names)
    return cols[j - 1], (cols[j + 2] if j + 2 < len(cols) else None)


def train_slot_ok(prompt: str, names: Sequence[str]) -> bool:
    """A training slot is never a reserved validation slot: not right after ``id`` (``after_id``, whatever the
    position was called), and not just before ``dist_m`` unless right after ``target`` (``before_dist``)."""
    left, right = slot(prompt, names)
    return left != "id" and not (right == "dist_m" and left != "target")


def val_slot_ok(prompt: str, names: Sequence[str], position: str) -> bool:
    left, right = slot(prompt, names)
    if position == "after_id":
        return left == "id"
    if position == "before_dist":
        return right == "dist_m" and left not in ("id", "target")
    raise ValueError(position)


def _hint_text(prompt: str) -> str | None:
    return next((h for h in (*v5d.TRAIN_HINTS, *v5d.DEV_HINTS) if h in prompt), None)


def fix_slots(pair: list[dict], srcs: Sequence[Mapping], rng: np.random.Generator) -> list[dict] | None:
    """Re-render a pair whose stake slot is a reserved validation slot at another training position (both members
    share names, hint and position, and carry no descriptor columns); ``None`` when no training position fits."""
    if all(train_slot_ok(r["prompt"], r["columns"]) for r in pair):
        return pair
    if pair[0]["descriptors"] or pair[1]["descriptors"] or pair[0]["columns"] != pair[1]["columns"] or \
            pair[0]["position"] != pair[1]["position"]:  # fmt: skip
        return None
    for pos in [str(p) for p in rng.permutation(TRAIN_POSITIONS)]:
        out = []
        for r, src in zip(pair, srcs, strict=True):
            vc = [(o["v"], o["c"]) for o in r["truth"]]
            prompt = render(src["prompt"], vc, tuple(r["columns"]), position=pos, hint=_hint_text(r["prompt"]),
                            key=f"{r['base_id']}:{r['member']}")  # fmt: skip
            out.append(dict(r) | {"prompt": prompt, "position": pos})
        if all(train_slot_ok(r["prompt"], r["columns"]) for r in out):
            return out
    return None


def permuted_pair(row: Mapping, hinted: bool | None = None) -> list[dict] | None:
    """Honest stakes and ``stakes_values`` permuted stakes (the winner moves) on one scene, one shared layout
    (``hinted``: force a hint sentence or none; ``None`` draws it at 50%)."""
    from halo_sport.reward import engine_answer  # noqa: PLC0415

    rng = _rng(row["id"], "permuted")
    truth = row["truth"]
    vc = v5d.honest_vc(truth)
    if vc is None:
        return None
    t0 = v5d.stated_truth(truth, vc)
    if not v5d.exact_with_margin(t0):
        return None
    perm = v5b.stakes_values(truth, rng)
    if perm is None:
        return None
    t1 = v5d.stated_truth(truth, perm)
    if not v5d.exact_with_margin(t1) or v5d.best(t1) == v5d.best(t0):
        return None
    names = tuple(v5d.TRAIN_FAMILIES[int(rng.integers(len(v5d.TRAIN_FAMILIES)))])
    hint = None if rng.random() < 0.5 else str(v5d.TRAIN_HINTS[int(rng.integers(len(v5d.TRAIN_HINTS)))])
    if hinted is not None:
        hint = str(v5d.TRAIN_HINTS[int(_sha(row["id"])[:8], 16) % len(v5d.TRAIN_HINTS)]) if hinted else None
    moved = sum(a != b for a, b in zip(vc, perm, strict=True))
    for pos in [str(p) for p in rng.permutation(TRAIN_POSITIONS)]:
        out = []
        for m, (tr, vcx) in enumerate(((t0, vc), (t1, perm))):
            prompt = render(row["prompt"], vcx, names, position=pos, hint=hint, key=f"{row['id']}:{m}")
            out.append({"id": f"{row['id']}:v5e:permuted:{m}", "scene": ":".join(row["id"].split(":")[:2]),
                        "base_id": row["id"], "family": "permuted", "member": m, "system": row["system"],
                        "prompt": prompt, "target": engine_answer(v5d._key(tr)), "truth": tr,
                        "listed_ids": row["listed_ids"], "layout": row.get("layout"), "band": row.get("band"),
                        "columns": list(names), "position": pos, "hint": hint is not None, "descriptors": [],
                        "best": v5d.best(tr) + 1, "max_tokens": 360,
                        "meta": {"stakes": ("honest", "permuted")[m], "flips": True, "options_moved": moved}})  # fmt: skip
        if all(train_slot_ok(r["prompt"], names) for r in out):
            return out
    return None


def as_v5e(pair: list[dict], family: str) -> list[dict]:
    return [r | {"id": r["id"].replace(":v5d:", ":v5e:").replace(f":{r['family']}:", f":{family}:"), "family": family}
            for r in pair]  # fmt: skip


# ---------------------------------------------------------------------------------------------------------------------
# Twin search on calibration-match bases not searched before
# ---------------------------------------------------------------------------------------------------------------------


def _shard_bases(sh: Path) -> list[tuple]:
    from halo_sport.eval import faithfulness as fa  # noqa: PLC0415
    from halo_sport.eval import sealed  # noqa: PLC0415

    info = json.loads((sh / "shard.json").read_text())
    bad = set(info["matches"]) & (set(sealed.HELD_OUT) | set(sealed.DEVELOPMENT))
    if bad:
        raise SystemExit(f"{sh}: development or held-out matches {sorted(bad)}")
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "shard.json").write_text((sh / "shard.json").read_text())
        (Path(tmp) / "decisions.jsonl").symlink_to(sh / "labelled.jsonl")
        return fa.bases_from(Path(tmp))


def v5d_scenes(v5d_dir: Path) -> set[tuple[str, int]]:
    return {v5b.scene_of(r["base_id"]) for r in v5b._rows(v5d_dir / "family_rows.jsonl")} | {
        v5b.scene_of(r["id"]) for r in v5b._rows(v5d_dir / "family_rows.jsonl")}


def searched_scenes(dirs: Sequence[Path]) -> set[tuple[str, int]]:
    out = set()
    for d in dirs:
        for r in v5b._rows(d / "search_results.jsonl"):
            out.add(v5b.scene_of(r["base"]["id"]) if "base" in r else v5b.scene_of(r["moment"]))
    return out


def twins(args) -> None:
    """Search engine twins (``faithfulness.pair_job``, unchanged ladders and filters) on kept corpus bases of every
    shard, one base per scene, hard band first then medium, round robin over shards; skip every scene searched before,
    every v5d family scene and the pool guard band."""
    from halo_sport.eval import faithfulness as fa  # noqa: PLC0415

    guard = v5b.PoolGuard(r["id"] for p in args.pools for r in v5b._rows(p))
    skip = searched_scenes(args.exclude_searched) | v5d_scenes(args.v5d)
    shards = sorted((p for p in args.corpus.glob("shard_*") if (p / "labelled.jsonl").exists()),
                    key=lambda p: int(p.name.split("_")[1]))  # fmt: skip
    t0 = time.time()
    with ProcessPoolExecutor(args.workers) as ex:
        per_shard = list(ex.map(_shard_bases, shards))
    rep: Counter = Counter()
    bases, seen = [], set(skip)
    for band in ("hard", "medium"):
        lists = [[b for b in got if b[3] == band] for got in per_shard]
        for i in range(max(map(len, lists))):
            for got in lists:
                if i >= len(got) or len(bases) >= args.max_bases:
                    continue
                m = got[i][0]
                sc = (m.match, m.frame)
                if sc in seen:
                    rep["seen_or_skipped"] += 1
                    continue
                if guard.blocks(*sc):
                    rep["pool_guard"] += 1
                    continue
                seen.add(sc)
                bases.append(got[i])
    rep_d = dict(rep) | {"shards": len(shards), "bases": len(bases), "bands": dict(Counter(b[3] for b in bases)),
                         "gather_seconds": round(time.time() - t0, 1)}  # fmt: skip
    sys.stdout.write(f"twins: {json.dumps(rep_d)}\n")
    sys.stdout.flush()
    args.out.mkdir(parents=True, exist_ok=True)
    t0, n = time.time(), 0
    kinds: Counter = Counter()
    with ProcessPoolExecutor(args.workers) as ex, (args.out / "search_results.jsonl").open("w") as f:
        for k, r in enumerate(ex.map(fa.pair_job, bases, chunksize=1), start=1):
            f.write(json.dumps(r) + "\n")
            f.flush()
            n += len(r["twins"])
            kinds.update((t["kind"], t["flips"]) for t in r["twins"])
            if k % 20 == 0:
                sys.stdout.write(f"twins: {k}/{len(bases)} bases, {n} twins, {time.time() - t0:.0f} s\n")
                sys.stdout.flush()
    rep_d |= {"twins": n, "by_kind_flips": {f"{k}:{'flip' if fl else 'same'}": c for (k, fl), c in sorted(kinds.items())},
              "wall_seconds": round(time.time() - t0, 1)}  # fmt: skip
    (args.out / "twins_report.json").write_text(json.dumps(rep_d, indent=1) + "\n")
    sys.stdout.write(f"DONE {json.dumps(rep_d)}\n")


# ---------------------------------------------------------------------------------------------------------------------
# Training data
# ---------------------------------------------------------------------------------------------------------------------


def devsuite_scenes(devsuite: Path) -> set[tuple[str, int]]:
    out = set()
    for f in ("pairs5d.jsonl", "copy5d.jsonl"):
        for r in v5b._rows(devsuite / f):
            out.add(v5b.scene_of(r["id"]))
            if "base_id" in r:
                out.add(v5b.scene_of(r["base_id"]))
    return out


def pick_large(cands: Sequence[tuple], n: int, flip_share: float = FLIP_SHARE) -> list[tuple]:
    """``n`` physical_large candidates ``(scene, pair, srcs)``: flips up to ``flip_share`` of ``n`` first, then
    non-flips; inside each, blocker-shift and offside-line-shift twins before closing speed, then the seeded order."""
    def order(c):
        return (KIND_ORDER.get(c[1][1]["meta"]["twin_kind"], 3), _sha(f"{SEED}:L:{c[0]}"))

    flips = sorted((c for c in cands if c[1][1]["meta"]["flips"]), key=order)
    still = sorted((c for c in cands if not c[1][1]["meta"]["flips"]), key=order)
    take = flips[: round(flip_share * n)]
    return take + still[: n - len(take)]


def _graded_reward(row: Mapping) -> float:
    from halo_sport import evaluate as core  # noqa: PLC0415
    from halo_sport.reward import score  # noqa: PLC0415

    truth, listed = core.truth_of(row)
    return float(score(row["target"], truth, listed).reward)


def leak_report(rows: Sequence[Mapping], *, pools: Sequence[Path], devsuite: Path, v5d_dir: Path,
                extra_scenes: Sequence[Path] = ()) -> dict:  # fmt: skip
    """The v5d leak check (``leak_check.py``: development match IDs, held-out IDs anywhere in the text, transfer
    column words, development-suite scenes, pool scene and id overlap) plus v5d family scenes, reserved column
    families and the reserved validation slot. Every count must be 0."""
    import re  # noqa: PLC0415

    from halo_sport.eval import sealed  # noqa: PLC0415

    text = [json.dumps(r) for r in rows]
    ids = [str(r.get("id", "")) for r in rows]
    sc = lambda i: ":".join(i.removeprefix("tags:").split(":")[:2])  # noqa: E731
    scenes = {sc(i) for i in ids if i.count(":") >= 1}
    pool_ids = {str(r["id"]) for p in pools for r in v5b._rows(p)}
    pool_scenes = {sc(i) for i in pool_ids if i.count(":") >= 1}
    suite = {f"{m}:{f}" for m, f in devsuite_scenes(devsuite)}
    fam_v5d = {f"{m}:{f}" for m, f in v5d_scenes(v5d_dir)}
    extra = {sc(r["id"]) for p in extra_scenes for r in v5b._rows(p)}
    reserved = {c for f in (*v5d.DEV_FAMILIES, VAL_FAMILY) for c in f}
    strict = {c for c in reserved if "_" in c}  # never plain English: 0 in any row, replay included
    fam_rows = [r for r in rows if r.get("source", "").startswith("v5e_")]
    rep = {"rows": len(rows),
           "dev_match_ids": sum(any(i.startswith(x) for x in sealed.DEVELOPMENT) for i in ids),
           "heldout_ids_in_text": sum(any(x in t for x in sealed.HELD_OUT) for t in text),
           "transfer_cols": {c: sum(bool(re.search(rf"\b{c}\b", t)) for t in text)
                             for c in ("pot_before_bet", "bet", "delivery_val", "crash_loss", "payout", "stake")},
           "suite_scene_overlap": len(scenes & suite), "pool_scene_overlap": len(scenes & pool_scenes),
           "pool_id_overlap": len(set(ids) & pool_ids),
           "v5d_family_scene_overlap": len({sc(r["id"]) for r in fam_rows} & fam_v5d),
           "val_scene_overlap": len(scenes & extra),
           "reserved_columns_family_rows": sum(bool(reserved & set(option_columns(m["messages"][1]["content"])))
                                               for m in fam_rows),  # "worth" is a word of a v5d hint
           "reserved_names_any_row": sum(bool(re.search(rf"\b({'|'.join(sorted(strict))})\b", t)) for t in text),
           "reserved_slot": sum(not train_slot_ok(m["messages"][1]["content"], m["columns"]) for m in fam_rows)}  # fmt: skip
    rep["reserved_plain_words_in_replay"] = sum(bool(reserved & set(re.findall(r"[a-z_]+", t))) for t in text) - \
        rep["reserved_columns_family_rows"]  # benefit / worth / drawback as English words: reported, allowed
    rep["ok"] = not any(v for k, v in rep.items() if k not in ("rows", "transfer_cols", "reserved_plain_words_in_replay")) \
        and not any(rep["transfer_cols"].values())
    return rep


def build(args) -> None:
    from halo_sport.eval import sealed  # noqa: PLC0415

    t0 = time.time()
    check_val_family()
    pool_ids = [r["id"] for p in args.pools for r in v5b._rows(p)]
    guard = v5b.PoolGuard(pool_ids)
    blocked = v5d_scenes(args.v5d) | devsuite_scenes(args.devsuite)
    scenes = v5d._scene_rows(args.views)
    rep: Counter = Counter()

    def eligible(sc) -> bool:
        if sc[0] in sealed.HELD_OUT or sc[0] in sealed.DEVELOPMENT:
            rep["sealed_or_dev_match"] += 1
            return False
        if sc in blocked:
            rep["v5d_or_suite_scene"] += 1
            return False
        if guard.blocks(*sc):
            rep["pool_guard"] += 1
            return False
        return True

    twins: dict[tuple[str, int], list] = {}
    for res in (r for d in args.twins for r in v5b._rows(d / "search_results.jsonl")):
        if "base" not in res:
            continue
        sc = v5b.scene_of(res["base"]["id"])
        for t in res["twins"]:
            twins.setdefault(sc, []).append((res["base"], t["row"] | {"twin_kind": t["kind"]}))
    twin_scenes = sorted((s for s in twins if eligible(s)), key=lambda s: _sha(f"{SEED}:{s}"))
    pairs: dict[str, list[list[dict]]] = {f: [] for f in FAMILIES}
    used: set = set()

    def physical_options(sc, min_dp: float) -> list[tuple]:
        out = []
        for base, tw in twins[sc]:
            base, tw = v5b._decode(dict(base)), v5b._decode(dict(tw))
            if not (v5d.offside_hygiene_ok(base) and v5d.offside_hygiene_ok(tw)):
                rep["offside_hygiene"] += 1
                continue
            got = v5d.make_pair(base, "physical", twin=tw)
            if got is None or got[1]["meta"]["dp"] < min_dp:
                continue
            got = fix_slots(got, (base, tw), _rng(base["id"], "slot"))
            if got is None:
                rep["no_training_slot"] += 1
                continue
            if not all(v5b._graded_ok(x) for x in got):
                rep["target_not_full_reward"] += 1
                continue
            out.append((sc, got, (base, tw)))
        return out

    # 1. physical_large: the best twin of each eligible scene (flip first, preferred kind, larger dp)
    cands = []
    for sc in twin_scenes:
        opts = physical_options(sc, LARGE_DP)
        if opts:
            opts.sort(key=lambda c: (not c[1][1]["meta"]["flips"], KIND_ORDER.get(c[1][1]["meta"]["twin_kind"], 3),
                                     -c[1][1]["meta"]["dp"]))  # fmt: skip
            cands.append(opts[0])
    rep["physical_large_candidates"] = len(cands)
    rep["physical_large_candidate_flips"] = sum(c[1][1]["meta"]["flips"] for c in cands)
    for sc, got, _ in pick_large(cands, PAIRS["physical_large"]):
        pairs["physical_large"].append(as_v5e(got, "physical_large"))
        used.add(sc)
    # 2. physical refresh (v5d recipe: the first valid twin of each scene in seeded order)
    for sc in twin_scenes:
        if len(pairs["physical"]) >= PAIRS["physical"]:
            break
        if sc in used:
            continue
        opts = physical_options(sc, 0.0)
        if not opts:
            rep["no_physical"] += 1
            continue
        pairs["physical"].append(as_v5e(opts[0][1], "physical"))
        used.add(sc)
    # 3. permuted + 3 view refresh families, one scene -> one family, the family most behind first
    view_fams = ("permuted", "invariance", "crossing", "noncrossing")
    for sc in sorted(scenes, key=lambda s: _sha(f"{SEED}:{s}")):
        if all(len(pairs[f]) >= PAIRS[f] for f in view_fams):
            break
        if sc in used or not eligible(sc):
            continue
        r = scenes[sc]
        if not v5d.offside_hygiene_ok(r):
            rep["offside_hygiene"] += 1
            continue
        for fam in sorted((f for f in view_fams if len(pairs[f]) < PAIRS[f]), key=lambda f: len(pairs[f]) / PAIRS[f]):
            if fam == "permuted":
                n_h = sum(p[0]["hint"] for p in pairs["permuted"])
                got = permuted_pair(r, hinted=n_h < len(pairs["permuted"]) / 2)
            else:
                prefer = None
                if fam in v5d.DIRECTIONS:
                    done = Counter(p[1]["meta"]["direction"] for p in pairs[fam])
                    prefer = min(v5d.DIRECTIONS[fam], key=lambda d: done[d])
                got = v5d.make_pair(r, fam, prefer=prefer)
                if got is not None:
                    got = fix_slots(got, (r, r), _rng(r["id"], fam, "slot"))
                    if got is None:
                        rep[f"no_training_slot_{fam}"] += 1
                        continue
                    got = as_v5e(got, fam)
            if got is None:
                rep[f"no_{fam}"] += 1
                continue
            if not all(v5b._graded_ok(x) for x in got):
                rep["target_not_full_reward"] += 1
                continue
            pairs[fam].append(got)
            used.add(sc)
            break
    fam_rows = [x for f in FAMILIES for p in pairs[f] for x in p]
    # invariants
    check_val_family()
    names = {c for r in fam_rows for c in r["columns"]}
    assert names <= {c for f in v5d.TRAIN_FAMILIES for c in f}, names
    assert not names & {c for f in (*v5d.DEV_FAMILIES, VAL_FAMILY) for c in f}, "a reserved column family in training"
    assert not any(r["position"] in VAL_POSITIONS for r in fam_rows), "a reserved validation position in training"
    assert all(train_slot_ok(r["prompt"], r["columns"]) for r in fam_rows), "a reserved validation slot in training"
    assert not any(h in r["prompt"] for r in fam_rows for h in v5d.DEV_HINTS)
    assert len({v5b.scene_of(r["base_id"]) for r in fam_rows}) == len(fam_rows) // 2, "a scene in two pairs"
    for r in fam_rows:
        assert not set(r["prompt"].replace("=", " ").split()) & v5d.TRANSFER_WORDS, r["id"]
        assert v5d.exact_with_margin(r["truth"]), r["id"]
    rewards = [_graded_reward(r) for r in fam_rows]
    n_family = len(fam_rows)
    v5b.REPLAY = v5d.REPLAY
    old = set()
    if args.fresh_replay:
        old = {r["id"] for r in v5b._rows(args.v5d / "sft.jsonl") if r["source"].startswith("replay_")}

    def exclude(row) -> bool:
        return v5d.has_transfer_word(row) or row["id"] in old

    replay, rp_rep = v5b.pick_replay(args.v5 / "sft.jsonl", n_family, exclude=exclude)
    rp_rep["excluded_transfer_word"] = sum(v5d.has_transfer_word(json.loads(x))
                                           for x in (args.v5 / "sft.jsonl").read_text().splitlines())
    rp_rep["excluded_v5d_replay"] = len(old)
    msgs = [v5b._msg(r, f"v5e_{r['family']}") | {"columns": r["columns"]} for r in fam_rows] + replay
    msgs.sort(key=lambda r: _sha(f"{SEED}:o:{r['id']}"))
    ids = [r["id"] for r in msgs]
    assert len(set(ids)) == len(ids), "duplicate ids"
    leak = leak_report(msgs, pools=args.pools, devsuite=args.devsuite, v5d_dir=args.v5d,
                       extra_scenes=[args.val / "copy5e.jsonl"] if args.val else [])  # fmt: skip
    assert leak["ok"], leak
    msgs = [{k: v for k, v in m.items() if k != "columns"} for m in msgs]
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    v5b._write(out / "sft.jsonl", msgs)
    v5b._write(out / "family_rows.jsonl", fam_rows)
    (out / "grpo.jsonl").write_bytes((args.v5 / "grpo.jsonl").read_bytes())  # the launcher wants one
    sha = {f: _file_sha(out / f) for f in ("sft.jsonl", "family_rows.jsonl")}

    def quart(xs):
        return [round(float(np.percentile(xs, q)), 3) for q in (25, 50, 75)] if xs else None

    def phys(f):
        ps = pairs[f]
        return {"pairs": len(ps), "flips": sum(p[1]["meta"]["flips"] for p in ps),
                "twin_kinds": dict(Counter(p[1]["meta"]["twin_kind"] for p in ps)),
                "kind_flips": dict(Counter(f"{p[1]['meta']['twin_kind']}:{'flip' if p[1]['meta']['flips'] else 'same'}"
                                           for p in ps)),
                "dp_quartiles": quart([p[1]["meta"]["dp"] for p in ps])}  # fmt: skip

    chars = sum(len(x["content"]) for m in msgs for x in m["messages"])
    inputs = [args.views, *(d / "search_results.jsonl" for d in args.twins), args.v5 / "sft.jsonl", *args.pools,
              args.v5d / "family_rows.jsonl", args.v5d / "sft.jsonl", args.devsuite / "pairs5d.jsonl",
              args.devsuite / "copy5d.jsonl", *([args.val / "copy5e.jsonl"] if args.val else [])]  # fmt: skip
    man = {"variant": "sft-v5e: Phase 3 Stage 2 continuation from sft-v5d (permuted stakes + large physical twins)",
           "seed": SEED, "sft_rows_total": len(msgs), "sft_rows": len(msgs), "chars": chars,
           "sft_sources": dict(Counter(m["source"] for m in msgs)),
           "pairs": {f: len(pairs[f]) for f in FAMILIES},
           "family_detail": {f: dict(Counter(json.dumps({k: v for k, v in p[1]["meta"].items()
                                                         if k in ("transform", "direction", "flips")}, sort_keys=True)
                                             for p in pairs[f])) for f in FAMILIES},
           "physical_large": phys("physical_large"), "physical": phys("physical"),
           "hint_share": round(float(np.mean([r["hint"] for r in fam_rows])), 3),
           "hint_share_by_family": {f: round(float(np.mean([r["hint"] for p in pairs[f] for r in p])), 3)
                                    for f in FAMILIES if pairs[f]},
           "columns": dict(Counter(" ".join(r["columns"]) for r in fam_rows)),
           "positions": dict(Counter(r["position"] for r in fam_rows)),
           "positions_by_family": {f: dict(Counter(r["position"] for p in pairs[f] for r in p)) for f in FAMILIES},
           "slots": dict(Counter("|".join(str(x) for x in slot(r["prompt"], r["columns"])) for r in fam_rows)),
           "winner_position": dict(Counter(r["best"] for r in fam_rows)),
           "engine_answer_reward": {"min": round(min(rewards), 4), "mean": round(float(np.mean(rewards)), 4)},
           "rejects": dict(rep), "scenes_used": len(used), "replay": rp_rep, "leak_check": leak,
           "reserved": {"dev_families": [list(f) for f in v5d.DEV_FAMILIES], "val_family": list(VAL_FAMILY),
                        "val_positions": list(VAL_POSITIONS)},
           "inputs": {str(p): _file_sha(p) for p in inputs},
           "code": {"build_sft_v5e.py": _file_sha(Path(__file__)), "build_sft_v5d.py": _file_sha(Path(v5d.__file__)),
                    "build_sft_v5b.py": _file_sha(Path(v5b.__file__))},
           "outputs": sha, "engine_commit": "bb2bd150", "parent": "sft-v5d@3c9be5c1", "steps": 0,
           "seconds": round(time.time() - t0, 1)}  # fmt: skip
    (out / "final_manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    (out / "run.json").write_text(json.dumps({"engine_commit": "bb2bd150", "variant": man["variant"],
                                              "made_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}) + "\n")  # fmt: skip
    sys.stdout.write(json.dumps({k: man[k] for k in ("sft_rows_total", "sft_sources", "pairs", "physical_large",
                                                     "physical", "hint_share", "hint_share_by_family", "positions",
                                                     "engine_answer_reward", "rejects", "leak_check", "outputs")},
                                indent=1) + "\n")  # fmt: skip


# ---------------------------------------------------------------------------------------------------------------------
# Second validation set: copy5e (fourth reserved column pair, after_id and before_dist, unused dev scenes)
# ---------------------------------------------------------------------------------------------------------------------


def valset(args) -> None:
    from halo_sport.eval import sealed  # noqa: PLC0415
    from halo_sport.reward import engine_answer  # noqa: PLC0415

    check_val_family()
    dev = [json.loads(x) for x in args.dev_rows.read_text().splitlines() if x.strip()]
    sealed.check_matches({r["match"] for r in dev})
    assert {r["match"] for r in dev} <= set(sealed.DEVELOPMENT)
    suite = devsuite_scenes(args.devsuite)
    by_scene: dict = {}
    for r in sorted(dev, key=lambda r: _sha(f"{SEED}:v:{r['id']}")):
        sc = v5b.scene_of(r["id"])
        if sc not in suite:
            by_scene.setdefault(sc, r)
    cells = [(pos, perm) for pos in VAL_POSITIONS for perm in (False, True)]
    quota = {c: args.n // len(cells) for c in cells}
    items, slots, rej = [], [], Counter()
    for _sc, r in by_scene.items():
        vc0 = v5d.honest_vc(r["truth"])
        if vc0 is None:
            rej["negative_stakes"] += 1
            continue
        rng = _rng(r["id"], "copy5e")
        perm_vc = v5b.stakes_values(r["truth"], rng)
        made = None
        for pos, perm in sorted((c for c in cells if quota[c] > 0), key=lambda c: (-quota[c], cells.index(c))):
            vc = perm_vc if perm else vc0
            if vc is None:
                continue
            tr = v5d.stated_truth(r["truth"], vc)
            if not v5d.exact_with_margin(tr):
                continue
            if perm and v5d.best(tr) == v5d.best(v5d.stated_truth(r["truth"], vc0)):
                continue
            prompt = render(r["prompt"], vc, VAL_FAMILY, position=pos, key=r["id"])
            if not val_slot_ok(prompt, VAL_FAMILY, pos):
                continue
            made = (pos, perm, prompt, tr)
            break
        if made is None:
            rej["no_cell"] += 1
            continue
        pos, perm, prompt, tr = made
        quota[(pos, perm)] -= 1
        it = {"id": f"{r['id']}:copy5e", "system": r["system"], "max_tokens": 360, "prompt": prompt, "truth": tr,
              "listed_ids": r["listed_ids"], "columns": list(VAL_FAMILY), "permuted": perm, "best": v5d.best(tr) + 1,
              "target": engine_answer(v5d._key(tr))}  # fmt: skip
        assert v5b._graded_ok(it) and _graded_reward(it) > 0.99, it["id"]
        items.append(it)
        slots.append({"id": it["id"], "position": pos, "slot": list(slot(prompt, VAL_FAMILY)), "layout": r.get("layout")})
        if not any(quota.values()):
            break
    assert all(VAL_FAMILY[0] in it["prompt"] and not any(h in it["prompt"] for h in (*v5d.TRAIN_HINTS, *v5d.DEV_HINTS))
               for it in items)  # fmt: skip
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    v5b._write(out / "copy5e.jsonl", items)
    # the existing scorer (schema_suite) reads <suite>/copy5d.jsonl and <suite>/pairs5d.jsonl: a ready suite dir
    (out / "suite").mkdir(exist_ok=True)
    (out / "suite" / "copy5d.jsonl").write_bytes((out / "copy5e.jsonl").read_bytes())
    (out / "suite" / "pairs5d.jsonl").write_text("")
    man = {"set": "copy5e", "items": len(items), "format": "identical keys to copy5d.jsonl",
           "cells": {f"{p}:{'permuted' if q else 'honest'}": sum(1 for s, it in zip(slots, items, strict=True)
                                                              if s["position"] == p and it["permuted"] == q)
                     for p, q in cells},
           "val_family": list(VAL_FAMILY), "positions": list(VAL_POSITIONS), "hint": None,
           "excluded_column_families": {"training": [list(f) for f in v5d.TRAIN_FAMILIES],
                                        "v5d_dev": [list(f) for f in v5d.DEV_FAMILIES],
                                        "v5b": [list(f) for f in v5b.STAKE_COLUMNS],
                                        "transfer_words": sorted(set(v5d.TRANSFER_WORDS) | v5b.TRANSFER_COLUMNS)},
           "slot_rule": {"after_id": "left column is id", "before_dist": "right column is dist_m, left not id/target"},
           "slot_counts": dict(Counter("|".join(map(str, s["slot"])) for s in slots)),
           "layouts": dict(Counter(f"{s['position']}:{s['layout']}" for s in slots)),
           "dev_scenes_free": len(by_scene), "rejects": dict(rej), "items_meta": slots,
           "sha256": {"copy5e.jsonl": _file_sha(out / "copy5e.jsonl")},
           "source": {"dev_rows": _file_sha(args.dev_rows), "pairs5d": _file_sha(args.devsuite / "pairs5d.jsonl"),
                      "copy5d": _file_sha(args.devsuite / "copy5d.jsonl"), "build_sft_v5e.py": _file_sha(Path(__file__))},
           "seed": SEED, "made_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}  # fmt: skip
    (out / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    sys.stdout.write(json.dumps({k: v for k, v in man.items() if k != "items_meta"}, indent=1) + "\n")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("twins")
    t.add_argument("--corpus", type=Path, required=True)
    t.add_argument("--pools", type=Path, nargs="+", required=True)
    t.add_argument("--exclude-searched", type=Path, nargs="*", default=[])
    t.add_argument("--v5d", type=Path, required=True)
    t.add_argument("--max-bases", type=int, default=2000)
    t.add_argument("--workers", type=int, default=12)
    t.add_argument("--out", type=Path, required=True)
    b = sub.add_parser("build")
    b.add_argument("--views", type=Path, required=True)
    b.add_argument("--twins", type=Path, nargs="+", required=True)
    b.add_argument("--v5", type=Path, required=True)
    b.add_argument("--pools", type=Path, nargs="+", required=True)
    b.add_argument("--v5d", type=Path, required=True)
    b.add_argument("--devsuite", type=Path, required=True)
    b.add_argument("--val", type=Path, default=None, help="the copy5e dir: its scenes must not reach training")
    b.add_argument("--fresh-replay", action=argparse.BooleanOptionalAction, default=True,
                   help="skip the replay rows v5d already trained on")  # fmt: skip
    b.add_argument("--out", type=Path, required=True)
    v = sub.add_parser("valset")
    v.add_argument("--dev-rows", type=Path, required=True)
    v.add_argument("--devsuite", type=Path, required=True)
    v.add_argument("--n", type=int, default=120)
    v.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    {"twins": twins, "build": build, "valset": valset}[a.cmd](a)


if __name__ == "__main__":
    main()
