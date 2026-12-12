"""Phase 4 schema-generalization A/B (user plan, Dec 10): ``copy_fresh`` (an untouched development copy proxy) and
``pool_v4b`` (pool_v4_v5d with three upgrades on its stakes rows only).

copyfresh: ~120 items on development scenes that no earlier suite used (not pairs5d / copy5d / copy5e scenes), a NEW
    reserved column pair ``FRESH_NAMES`` at a NEW reserved slot: the pair right after ``aim_y`` with a right neighbour
    other than ``target`` or the table end (no training row of v5d, v5e, v5f, pool v4 or v4b has such a slot); scenes
    of copy5d and copy5e excluded (pairs5d scenes allowed: never rendered with these names, slot, scales or columns), cells honest/permuted x unscaled/scaled (x0.5-x20 on v
    and c, exact engine ranking kept), 1-2 descriptor columns on half the items, no hint. Same keys as copy5d.jsonl.

v4b: the SAME 1711 rows, ids, splits, families, positions and hint flags as pool_v4_v5d; each stakes pair is
    stripped back to its source prompt (checked: re-rendering with the old layout gives the old prompt byte for byte)
    and re-rendered with (a) one of ~100 ordinary gain/cost name pairs (25% of hinted pairs: an opaque pair that only
    the hint defines), (b) 1-2 descriptor columns on ~35% of pairs, (c) one exact positive scale x0.5-x20 on v and c
    (ev follows; p, ranking and margin kept) on ~40% of pairs. Plain rows are unchanged.

    python -m halo_sport.jobs.build_pool_v4b copyfresh --dev-rows data/dev/bb2bd150/gate2-v4/dev_rows.jsonl \
        --devsuite data/phase3/stage2/devsuite --copy5e data/phase3/v5e_val --out data/phase4/copy_fresh
    python -m halo_sport.jobs.build_pool_v4b v4b --src data/pool_v4_v5d --out data/pool_v4b
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from halo_sport.jobs import build_sft_v5b as v5b
from halo_sport.jobs import build_sft_v5d as v5d
from halo_sport.jobs import build_sft_v5e as v5e

SEED = 20261214
FRESH_NAMES = ("boon", "bane")
FRESH_POSITION = "after_aim_y"  # the pair between aim_y and type: no training row (v5d/v5e/v5f/pool v4) has it
TRAINED_AIM_Y_RIGHT = ("target", None)  # aim_y|target and aim_y|<end> occur in training; every other aim_y|x does not


def fresh_slot(sl) -> bool:
    return sl[0] == "aim_y" and sl[1] not in TRAINED_AIM_Y_RIGHT
SCALES = (0.5, 2.0, 3.0, 5.0, 10.0, 20.0)
RESERVED_STEMS = ("if_", "payoff", "benefit", "drawback", "worth", "risk", "won", "lost", "loss", "boon", "bane")
TRANSFER_STEMS = ("payout", "stake", "pot", "bet", "event", "delivery", "crash")
OTHER_COLUMNS = {"id", "type", "target", "aim", "aim_x", "aim_y", "dist_m", "zone", "lane", "foot", "p", "v", "c", "ev"}
POS_STEMS = ("gain", "value", "reward", "upside", "plus", "prize", "yield", "return", "credit", "bonus", "profit",
             "merit", "score", "success", "good", "edge", "boost", "perk", "surplus", "upshot", "win", "ok", "hit",
             "plus_side", "good_case")  # fmt: skip
NEG_STEMS = ("cost", "penalty", "downside", "minus", "toll", "fine", "debit", "charge", "drop", "price", "fee",
             "setback", "harm", "damage", "miss", "fail", "burden", "deficit", "expense", "drain", "hurt", "dent",
             "lose", "bad", "bad_case")  # fmt: skip
SUFFIXES = (("", ""), ("_val", "_val"), ("_amt", "_amt"), ("_pts", "_pts"), ("_on_ok", "_on_fail"))
OPAQUE = (("metric_a", "metric_b"), ("field_x", "field_y"), ("col_m", "col_n"), ("q_one", "q_two"),
          ("attr_a", "attr_b"), ("k_left", "k_right"), ("var_u", "var_w"), ("x_first", "x_second"))  # fmt: skip
OPAQUE_HINTS = ("Column {a} is each option's value if it works; column {b} is its cost if it fails.",
                "In the options table, {a} gives the value on success and {b} gives the cost on failure.",
                "Read {a} as the gain if the option works and {b} as the cost if it fails.")  # fmt: skip
N_NAMES = 100
OPAQUE_SHARE, DESC_SHARE, SCALE_SHARE = 0.25, 0.35, 0.40


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def _u(*key) -> float:
    return int(_sha(":".join(map(str, (SEED, *key))))[:12], 16) / 16**12


def _file_sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def name_ok(n: str) -> bool:
    return (bool(re.fullmatch(r"[a-z][a-z_]*", n)) and n not in OTHER_COLUMNS
            and not any(s in n for s in RESERVED_STEMS + TRANSFER_STEMS))  # fmt: skip


def train_names() -> tuple[tuple[str, str], ...]:
    """The 6 v5d training pairs + ordinary gain/cost pairs up to N_NAMES (deterministic), all asserted clean."""
    out = [tuple(f) for f in v5d.TRAIN_FAMILIES]
    cands = [(p + sp, n + sn) for sp, sn in SUFFIXES for p in POS_STEMS for n in NEG_STEMS]
    cands.sort(key=lambda c: _sha(f"{SEED}:names:{c}"))
    used = {x for f in out for x in f}
    for a, b in cands:
        if len(out) >= N_NAMES:
            break
        if a in used or b in used or not (name_ok(a) and name_ok(b)):
            continue
        out.append((a, b))
        used |= {a, b}
    return tuple(out)


def check_names(names: Sequence[tuple[str, str]], opaque: Sequence[tuple[str, str]] = OPAQUE) -> None:
    reserved = {c for f in (*v5d.DEV_FAMILIES, v5e.VAL_FAMILY, FRESH_NAMES) for c in f}
    allnames = [c for f in (*names, *opaque) for c in f]
    assert len(set(allnames)) == len(allnames), "a name in two pairs"
    for n in allnames:
        assert n not in reserved and (n in {c for f in v5d.TRAIN_FAMILIES for c in f} or name_ok(n)), n
        assert not set(n.split("_")) & set(v5d.TRANSFER_WORDS), n


# ---------------------------------------------------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------------------------------------------------


def strip(prompt: str, names: Sequence[str], hint: str | None) -> str:
    """The source prompt: the two stake columns (and the hint line) removed."""
    lines = prompt.splitlines()
    if hint:
        j = lines.index(hint)
        del lines[j]
    at = lines.index("OPTIONS")
    if lines[at + 1].startswith("id "):
        head = lines[at + 1].split()
        cut = {head.index(n) for n in names}
        k = 0
        while at + 2 + k < len(lines) and re.match(r"^\d+ ", lines[at + 2 + k]):
            k += 1
        lines[at + 1] = " ".join(c for j, c in enumerate(head) if j not in cut)
        for i in range(k):
            r = lines[at + 2 + i].split()
            lines[at + 2 + i] = " ".join(c for j, c in enumerate(r) if j not in cut)
    else:
        i = at + 1
        while i < len(lines) and re.match(r"^\d+ ", lines[i]):
            f = lines[i].split()
            lines[i] = " ".join([f[0], *(x for x in f[1:] if x.split("=", 1)[0] not in names)])
            i += 1
    return "\n".join(lines) + ("\n" if prompt.endswith("\n") else "")


def render_fresh(prompt: str, vc, names, *, descriptors=(), key: str = "") -> str | None:
    """The stake pair right after ``aim_y`` (copy_fresh's reserved position); None without an aim_y column."""
    base = v5e.render(prompt, vc, names, position="end", descriptors=descriptors, key=key)
    lines = base.splitlines()
    at = lines.index("OPTIONS")
    k = len(vc)

    def move(keys: list[str]) -> list[int] | None:
        if "aim_y" not in keys or keys[-2:] != list(names):
            return None
        rest = list(range(len(keys) - 2))
        j = keys.index("aim_y") + 1
        return rest[:j] + [len(keys) - 2, len(keys) - 1] + rest[j:]

    if lines[at + 1].startswith("id "):
        head = lines[at + 1].split()
        order = move(head)
        if order is None:
            return None
        lines[at + 1] = " ".join(head[j] for j in order)
        for i in range(k):
            r = lines[at + 2 + i].split()
            lines[at + 2 + i] = " ".join(r[j] for j in order)
    else:
        for i in range(k):
            f = lines[at + 1 + i].split()
            kv = f[1:]
            order = move([x.split("=", 1)[0] for x in kv])
            if order is None:
                return None
            lines[at + 1 + i] = " ".join([f[0], *(kv[j] for j in order)])
    return "\n".join(lines) + ("\n" if base.endswith("\n") else "")


def scaled(truth: Sequence[Mapping], s: float) -> list[dict] | None:
    """Stated v and c times ``s`` (1 decimal, as printed), ev recomputed; None if the ranking or margin moves."""
    vc = [(round(o["v"] * s, 1), round(o["c"] * s, 1)) for o in truth]
    if any(v < 0 or (c < 0 and not o.get("is_shot")) for (v, c), o in zip(vc, truth, strict=True)):
        return None
    tr = v5d.stated_truth(truth, vc)
    if not v5d.exact_with_margin(tr) or v5d.best(tr) != v5d.best(truth):
        return None
    if [o["ev"] for o in tr].index(max(o["ev"] for o in tr)) != v5d.best(truth):
        return None
    return tr


def descriptors_for(key: str) -> list[tuple[str, str]]:
    n = 1 + int(_u(key, "nd") < 0.5)
    names = sorted(v5d.DESCRIPTORS, key=lambda d: _sha(f"{SEED}:{key}:{d}"))[:n]
    return [(d, "before_target" if _u(key, d, "w") < 0.5 else "after_target") for d in names]


# ---------------------------------------------------------------------------------------------------------------------
# copy_fresh
# ---------------------------------------------------------------------------------------------------------------------


def copyfresh(args) -> None:
    from halo_sport.eval import sealed  # noqa: PLC0415
    from halo_sport.reward import engine_answer  # noqa: PLC0415

    dev = [json.loads(x) for x in args.dev_rows.read_text().splitlines() if x.strip()]
    sealed.check_matches({r["match"] for r in dev})
    assert {r["match"] for r in dev} <= set(sealed.DEVELOPMENT)
    used = {v5b.scene_of(json.loads(x)["id"].removesuffix(":copy5d"))
            for x in (args.devsuite / "copy5d.jsonl").read_text().splitlines() if x.strip()}  # pairs5d scenes allowed
    used |= {v5b.scene_of(json.loads(x)["id"].removesuffix(":copy5e"))
             for x in (args.copy5e / "copy5e.jsonl").read_text().splitlines() if x.strip()}  # fmt: skip
    by_scene: dict = {}
    for r in sorted(dev, key=lambda r: _sha(f"{SEED}:f:{r['id']}")):
        sc = v5b.scene_of(r["id"])
        if sc not in used:
            by_scene.setdefault(sc, r)
    cells = [(perm, sc) for perm in (False, True) for sc in (False, True)]
    quota = {c: args.n // len(cells) for c in cells}
    items, meta, rej = [], [], Counter()
    for (_sc, r), want_perm in [(x, q) for x in by_scene.items() for q in (False, True)]:  # one honest + one permuted
        vc0 = v5d.honest_vc(r["truth"])
        if vc0 is None:
            rej["negative_stakes"] += 1
            continue
        rng = np.random.default_rng(int(_sha(f"{SEED}:{r['id']}:perm")[:8], 16))
        perm_vc = v5b.stakes_values(r["truth"], rng)
        made = None
        for perm, sc in sorted((c for c in cells if quota[c] > 0 and c[0] == want_perm),
                               key=lambda c: (-quota[c], cells.index(c))):
            vc = perm_vc if perm else vc0
            if vc is None:
                continue
            tr = v5d.stated_truth(r["truth"], vc)
            if not v5d.exact_with_margin(tr):
                continue
            if perm and v5d.best(tr) == v5d.best(v5d.stated_truth(r["truth"], vc0)):
                continue
            s = 1.0
            if sc:
                for s in sorted(SCALES, key=lambda x: _sha(f"{SEED}:{r['id']}:{perm}:s:{x}")):
                    t2 = scaled(tr, s)
                    if t2 is not None:
                        tr = t2
                        break
                else:
                    continue
            desc = descriptors_for(f"{r['id']}:{perm}") if _u(r["id"], perm, "desc") < 0.5 else []
            prompt = render_fresh(r["prompt"], [(o["v"], o["c"]) for o in tr], FRESH_NAMES, descriptors=desc,
                                       key=r["id"])  # fmt: skip
            if prompt is None:
                rej["no_aim_y"] += 1
                break
            if not fresh_slot(v5e.slot(prompt, FRESH_NAMES)):
                continue
            made = (perm, sc, s, desc, prompt, tr)
            break
        if made is None:
            rej["no_cell"] += 1
            continue
        perm, sc, s, desc, prompt, tr = made
        quota[(perm, sc)] -= 1
        it = {"id": f"{r['id']}:copyfresh:{'p' if perm else 'h'}", "system": r["system"], "max_tokens": 360, "prompt": prompt, "truth": tr,
              "listed_ids": r["listed_ids"], "columns": list(FRESH_NAMES), "permuted": perm, "best": v5d.best(tr) + 1,
              "target": engine_answer(v5d._key(tr))}  # fmt: skip
        assert v5b._graded_ok(it), it["id"]
        items.append(it)
        meta.append({"id": it["id"], "scene": "|".join(map(str, _sc)), "permuted": perm, "scale": s, "descriptors": [d for d, _ in desc],
                     "slot": list(v5e.slot(prompt, FRESH_NAMES)), "layout": r.get("layout")})  # fmt: skip
        if not any(quota.values()):
            break
    for it in items:
        assert FRESH_NAMES[0] in it["prompt"] and not any(h in it["prompt"] for h in (*v5d.TRAIN_HINTS, *v5d.DEV_HINTS))
        assert not set(it["prompt"].replace("=", " ").split()) & set(v5d.TRANSFER_WORDS), it["id"]
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    v5b._write(out / "copy_fresh.jsonl", items)
    (out / "suite").mkdir(exist_ok=True)
    (out / "suite" / "copy5d.jsonl").write_bytes((out / "copy_fresh.jsonl").read_bytes())
    (out / "suite" / "pairs5d.jsonl").write_text("")
    man = {"set": "copy_fresh", "items": len(items), "format": "identical keys to copy5d.jsonl (suite/copy5d.jsonl)",
           "names": list(FRESH_NAMES), "position": FRESH_POSITION, "hint": None,
           "cells": {f"{'permuted' if p else 'honest'}:{'scaled' if s else 'unscaled'}":
                     sum(1 for m in meta if m["permuted"] == p and (m["scale"] != 1.0) == s) for p, s in cells},
           "descriptor_items": sum(bool(m["descriptors"]) for m in meta),
           "scales": dict(Counter(str(m["scale"]) for m in meta)),
           "slots": dict(Counter("|".join(map(str, m["slot"])) for m in meta)),
           "dev_scenes_free": len(by_scene), "rejects": dict(rej), "items_meta": meta,
           "sha256": {"copy_fresh.jsonl": _file_sha(out / "copy_fresh.jsonl")}, "seed": SEED,
           "made_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}  # fmt: skip
    (out / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    sys.stdout.write(json.dumps({k: v for k, v in man.items() if k != "items_meta"}, indent=1) + "\n")


# ---------------------------------------------------------------------------------------------------------------------
# pool_v4b
# ---------------------------------------------------------------------------------------------------------------------


def v4b(args) -> None:
    names = train_names()
    check_names(names)
    src = args.src
    cands = {json.loads(x)["id"]: json.loads(x) for x in (src / "candidates.jsonl").read_text().splitlines() if x.strip()}
    meta = [json.loads(x) for x in (src / "pool_meta.jsonl").read_text().splitlines() if x.strip()]
    keep = {m["id"]: m for m in meta}
    pf = {json.loads(x)["id"]: json.loads(x) for x in (src / "prefilter" / "prefilter.jsonl").read_text().splitlines()
          if x.strip()}  # fmt: skip
    pairs: dict[str, list[dict]] = {}
    for i in keep:
        c = cands[i]
        if c["type"] == "stakes":
            pairs.setdefault(c["pair_id"], []).append(c)
    rep: Counter = Counter()
    new: dict[str, dict] = {}
    hinted_pairs = sorted((p for p, ms in pairs.items() if ms[0]["hint"]), key=lambda p: _sha(f"{SEED}:o:{p}"))
    opaque = set(hinted_pairs[: round(OPAQUE_SHARE * len(hinted_pairs))])
    for k, (pid, ms) in enumerate(sorted(pairs.items(), key=lambda kv: _sha(f"{SEED}:p:{kv[0]}"))):
        ms = sorted(ms, key=lambda c: c["member"])
        pos, old_names = ms[0]["position"], tuple(ms[0]["columns"])
        olds = []
        for c in ms:
            h = next((x for x in (*v5d.TRAIN_HINTS,) if x in c["prompt"].splitlines()), None)
            assert bool(h) == bool(c["hint"]), c["id"]
            base = strip(c["prompt"], old_names, h)
            tr = json.loads(c["answer"])["truth"]
            again = v5e.render(base, [(o["v"], o["c"]) for o in tr], old_names, position=pos, hint=h,
                               key=f"{c['pair_id'].rsplit(':', 1)[0]}:{c['member']}")  # fmt: skip
            if again != c["prompt"]:
                rep["strip_roundtrip_mismatch"] += 1
            olds.append((c, base, h, tr))
        if rep["strip_roundtrip_mismatch"]:
            raise SystemExit(f"strip round trip failed at {pid}: {rep}")
        if pid in opaque:
            nm = OPAQUE[int(_u(pid, "op") * len(OPAQUE))]
            hint_fn = OPAQUE_HINTS[int(_u(pid, "oh") * len(OPAQUE_HINTS))].format(a=nm[0], b=nm[1])
        else:
            nm = names[k % len(names)]
            hint_fn = None
        desc = descriptors_for(pid) if _u(pid, "desc") < DESC_SHARE else []
        s = 1.0
        if _u(pid, "scale") < SCALE_SHARE:
            for cand_s in sorted(SCALES, key=lambda x: _sha(f"{SEED}:{pid}:s:{x}")):
                if all(scaled(tr, cand_s) is not None for _, _, _, tr in olds):
                    s = cand_s
                    break
            else:
                rep["scale_rejected"] += 1
        out_ms = []
        for c, base, h, tr in olds:
            tr2 = scaled(tr, s) if s != 1.0 else tr
            hint = (hint_fn if h else None) if pid in opaque else h
            prompt = v5e.render(base, [(o["v"], o["c"]) for o in tr2], nm, position=pos, descriptors=desc, hint=hint,
                                key=f"{pid}:{c['member']}:v4b")  # fmt: skip
            sl = v5e.slot(prompt, nm)
            assert v5e.train_slot_ok(prompt, nm) and not fresh_slot(sl), (c["id"], sl)
            assert v5d.best(tr2) == v5d.best(tr) and v5d.exact_with_margin(tr2), c["id"]
            ans = json.loads(c["answer"])
            ans["truth"] = tr2
            out_ms.append((c, prompt, tr2, ans))
        for c, prompt, tr2, ans in out_ms:
            new[c["id"]] = {"prompt": prompt, "truth": tr2, "answer": json.dumps(ans), "columns": list(nm),
                            "descriptors": [d for d, _ in desc], "scale": s, "opaque": pid in opaque}  # fmt: skip
        rep["pairs"] += 1
        rep["opaque_pairs"] += pid in opaque
        rep["desc_pairs"] += bool(desc)
        rep["scaled_pairs"] += s != 1.0
    out = args.out
    if out.exists():
        shutil.rmtree(out)
    (out / "prefilter").mkdir(parents=True)

    def upd(row: dict) -> dict:
        n = new.get(row["id"])
        return row if n is None else row | {"prompt": n["prompt"], "answer": n["answer"]}

    for f in ("grpo.jsonl", "val.jsonl"):
        rows = [upd(json.loads(x)) for x in (src / f).read_text().splitlines() if x.strip()]
        v5b._write(out / f, rows)
    pf_rows = []
    for i in keep:
        r = dict(pf[i])
        if i in new:
            r["prompt"], r["truth"] = new[i]["prompt"], new[i]["truth"]
        pf_rows.append(r)
    v5b._write(out / "prefilter" / "prefilter.jsonl", pf_rows)
    v5b._write(out / "pool_meta.jsonl", [m | ({k: new[m["id"]][k] for k in ("columns", "descriptors", "scale", "opaque")}
                                              if m["id"] in new else {}) for m in meta])  # fmt: skip
    st = [new[i] | {"id": i} for i in new]
    txt = [r["prompt"] for r in pf_rows]
    leak = {"fresh_names": sum(any(n in t.replace("=", " ").split() for n in FRESH_NAMES) for t in txt),
            "reserved_column_names": sum(bool(set(v5e.option_columns(t)) & {c for f in (*v5d.DEV_FAMILIES, v5e.VAL_FAMILY)
                                                                             for c in f}) for t in txt),
            "transfer_words": sum(bool(set(t.replace("=", " ").split()) & set(v5d.TRANSFER_WORDS)) for t in txt),
            "fresh_slot": sum(fresh_slot(v5e.slot(r["prompt"], r["columns"])) for r in st)}  # fmt: skip
    assert not any(leak.values()), leak
    pf_sha = _file_sha(out / "prefilter" / "prefilter.jsonl")
    (out / "prefilter" / "manifest.json").write_text(json.dumps(
        {"sets": ["prefilter"], "items": len(pf_rows), "plan": "prefilter:8:42:0.8", "sha256": pf_sha,
         "note": "pool v4b prefilter on sft-v5d: the 1711 pool_v4_v5d rows, stakes rows re-rendered"}, indent=1) + "\n")
    man = {"variant": "pool v4b: pool_v4_v5d rows with ~100 name pairs, opaque hinted pairs, descriptors, x0.5-x20 scale",
           "seed": SEED, "src": str(src), "rows": len(pf_rows), "stakes_rows": len(st), "report": dict(rep),
           "share": {"opaque_of_hinted_pairs": round(len(opaque) / max(1, len(hinted_pairs)), 3),
                     "desc_pairs": round(rep["desc_pairs"] / rep["pairs"], 3),
                     "scaled_pairs": round(rep["scaled_pairs"] / rep["pairs"], 3)},
           "name_pairs_used": len({tuple(r["columns"]) for r in st}), "train_names": [list(f) for f in names],
           "opaque_names": [list(f) for f in OPAQUE], "scales": dict(Counter(str(r["scale"]) for r in st)),
           "positions": dict(Counter(cands[r["id"]]["position"] for r in st)),
           "reserved_for_copy_fresh": {"names": list(FRESH_NAMES), "position": FRESH_POSITION},
           "leak_check": leak | {"ok": True},
           "outputs": {f: _file_sha(out / f) for f in ("grpo.jsonl", "val.jsonl", "pool_meta.jsonl")} |
                      {"prefilter/prefilter.jsonl": pf_sha},
           "src_sha": {f: _file_sha(src / f) for f in ("grpo.jsonl", "val.jsonl", "candidates.jsonl")}}  # fmt: skip
    (out / "pool_manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    sys.stdout.write(json.dumps({k: v for k, v in man.items() if k not in ("train_names", "outputs", "src_sha")},
                                indent=1) + "\n")  # fmt: skip


def shares(args) -> None:
    """PRD 6.3 variance shares on the FIXED training ids (no re-selection), for this pool and a reference pool."""
    from halo_sport.jobs import build_pool_v4 as v4  # noqa: PLC0415

    out = {}
    for label, d, ans in (("v4b", args.dir, args.answers), ("ref", args.ref_dir, args.ref_answers)):
        items = {json.loads(x)["id"]: json.loads(x) for x in (d / "prefilter" / "prefilter.jsonl").read_text().splitlines()
                 if x.strip()}  # fmt: skip
        meta = [json.loads(x) for x in (d / "pool_meta.jsonl").read_text().splitlines() if x.strip()]
        answers = [json.loads(x) for x in ans.read_text().splitlines() if x.strip()]
        answers = [a for a in answers if a["id"] in items]
        groups = v4.score_groups({}, items, answers)
        rep = {}
        for split in ("train", "val"):
            ids = [m["id"] for m in meta if m["split_selected"] == split]
            gs = [groups[i]["parts"] for i in ids if groups.get(i, {}).get("valid", 0) >= v4.MIN_VALID]
            st = [m["id"] for m in meta if m["split_selected"] == split and m["type"] == "stakes"]
            gst = [groups[i]["parts"] for i in st if groups.get(i, {}).get("valid", 0) >= v4.MIN_VALID]
            rep[split] = {"groups": len(gs), "of": len(ids),
                          "valid_share": round(sum(groups[i]["valid"] for i in ids if i in groups)
                                               / max(1, sum(groups[i]["answers"] for i in ids if i in groups)), 4),
                          "useful_share": round(float(np.mean([v4.useful(groups.get(i)) for i in ids])), 4),
                          "zero_spread_share": round(float(np.mean([groups.get(i, {}).get("choice_spread", 0) == 0
                                                                    for i in ids])), 4),
                          "report": v4.share_report(gs),
                          "stakes_before_diag": dict(zip(v4.PARTS, v4.variance_shares(gst, v4.PRD_WEIGHTS).tolist(),
                                                         strict=True)) if gst else None}  # fmt: skip
            if split == "train":
                v4.print_shares(rep[split]["report"], f"{label} {split}")
        out[label] = rep
    t = out["v4b"]["train"]["report"]["scaled_diag"]
    out["arms"] = {"full": {k: round(v, 4) for k, v in t["effective_weights_normalized"].items()},
                   "choice_w": round(t["choice_only_vs_normalized"]["w_choice_mean_sd"], 4)}
    args.out.write_text(json.dumps(out, indent=1, default=float) + "\n")
    for label in ("ref", "v4b"):
        r = out[label]["train"]
        print(label, {k: r[k] for k in ("groups", "of", "valid_share", "useful_share", "zero_spread_share")},  # noqa: T201
              "raw diag shares", {k: round(v, 4) for k, v in r["report"]["before"]["shares_diag"].items()},
              "stakes-only", {k: round(v, 4) for k, v in (r["stakes_before_diag"] or {}).items()})
    print("arms", out["arms"])  # noqa: T201


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("copyfresh")
    f.add_argument("--dev-rows", type=Path, required=True)
    f.add_argument("--devsuite", type=Path, required=True)
    f.add_argument("--copy5e", type=Path, required=True)
    f.add_argument("--n", type=int, default=120)
    f.add_argument("--out", type=Path, required=True)
    b = sub.add_parser("v4b")
    b.add_argument("--src", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    h = sub.add_parser("shares")
    h.add_argument("--dir", type=Path, required=True)
    h.add_argument("--answers", type=Path, required=True)
    h.add_argument("--ref-dir", type=Path, required=True)
    h.add_argument("--ref-answers", type=Path, required=True)
    h.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    {"copyfresh": copyfresh, "v4b": v4b, "shares": shares}[a.cmd](a)


if __name__ == "__main__":
    main()
