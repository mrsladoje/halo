"""sft-v5g (Phase 4, user request Dec 10): ONE SFT hop from sealed sft-v5@b3f0f31f aimed at four measured
generalization failures of the stake copy, and ``copy_fresh2``, a new untouched development copy suite.

Measured before this build (``p4_fail_taxonomy``, raw answers): on copy_fresh scaled / permuted items sft-v5f writes
its own football prior instead of the stated number (161 written v equal to the UNSCALED value, most other wrong cells
equal to no column at all, 60 row shifts), grabs a neighbour column (other stake column 64, dist_m / aim_y / aim_x /
id 38), and v5f trained before_target on 8% of rows only. On proxy_dice the copy errors are mostly an echo of the
prompt's payout and stake followed by misaligned fields.

Families (``build_sft_v5e.build`` makes and checks the pairs; this module re-renders every stakes row):
  permuted 140, invariance 190, crossing 190, noncrossing 190, physical 190 (small-dp engine twins); 50% hinted.
Every stakes pair is stripped to its source prompt (round trip checked) and re-rendered with:
  (a) names: one of ~100 ordinary gain/cost pairs (``build_pool_v4b.train_names``); on 25% of HINTED pairs an opaque
      pair that only the hint defines;
  (b) scale: one exact positive factor x0.2 - x50 on v and c (p, engine ranking and margin kept, ev follows) on ~50%
      of ALL pairs (every family);
  (c) position: quota-balanced end / before_target / after_target / between_aim (before_target >= 22% asserted), and
      the non-stake football columns shuffled (one order per pair) on ~50% of pairs;
  (d) distractors: 1-2 extra columns on ~45% of pairs, half of them with a harmless numeric football scalar
      (goal_dist_m, wing_m, aim_r_m: read from the option's aim point; the engine label does not use them).
Reserved and asserted absent from training: the names of copy5d / copy5e / copy_fresh / copy_fresh2 (and their stems),
transfer words, the slots of copy5d (after id), copy5e (before dist_m), copy_fresh (after aim_y) and copy_fresh2
(after aim or type, a non-target column to the right), the copy_fresh2 distractor column ``box_dist_m``.
The other ~60% is SFT v5 replay (500 general, 75 plain football, 450 football tags, the rest football decisions).

copy_fresh2: development scenes no earlier suite used (not copy5d / copy5e / copy_fresh), names ``glory``/``grief``,
the reserved slot, cells honest / permuted x unscaled / x0.5-x20, a numeric distractor ``box_dist_m`` on every item
(half next to the stakes) and a descriptor column on half, no hint. Same keys as copy5d.jsonl.

    python -m halo_sport.jobs.build_sft_v5g copyfresh2 --dev-rows data/dev/bb2bd150/gate2-v4/dev_rows.jsonl \
        --devsuite data/phase3/stage2/devsuite --copy5e data/phase3/v5e_val --copy-fresh data/phase4/copy_fresh \
        --out data/phase4/copy_fresh2
    python -m halo_sport.jobs.build_sft_v5g build --views data/sft_v5/football_views.jsonl --twins ... \
        --v5 data/final/bb2bd150-s138-gemma4-v5 --pools ... --devsuite data/phase3/stage2/devsuite \
        --val data/phase3/v5e_val --copy-fresh data/phase4/copy_fresh --copy-fresh2 data/phase4/copy_fresh2 \
        --out data/final/bb2bd150-s138-gemma4-v5g
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from halo_sport.jobs import build_pool_v4b as v4b
from halo_sport.jobs import build_sft_v5b as v5b
from halo_sport.jobs import build_sft_v5d as v5d
from halo_sport.jobs import build_sft_v5e as v5e

SEED = 20261215
PAIRS = {"permuted": 140, "physical_large": 0, "invariance": 190, "crossing": 190, "noncrossing": 190, "physical": 190}
POSITIONS = ("end", "before_target", "after_target", "between_aim")
TRAIN_SCALES = (0.2, 0.25, 0.4, 0.5, 2.0, 2.5, 3.0, 4.0, 5.0, 8.0, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0)
FRESH2_SCALES = (0.5, 2.0, 3.0, 5.0, 10.0, 20.0)
SCALE_SHARE, SHUFFLE_SHARE, EXTRA_SHARE, OPAQUE_SHARE = 0.50, 0.50, 0.45, 0.25
NUMERIC_EXTRAS = ("goal_dist_m", "wing_m", "aim_r_m")
WORD_EXTRAS = tuple(v5d.DESCRIPTORS)  # zone, lane, foot
FRESH2_NAMES = ("glory", "grief")
FRESH2_DISTRACTOR = "box_dist_m"
REPLAY = {"general": 500, "plain_football": 75, "football_tags": 450}  # the rest of the replay: football
REPLAY_SHARE = 0.60
# A hint that names the stake columns' place is false once columns move or numeric extras follow: never used here.
HINTS = tuple(h for h in v5d.TRAIN_HINTS if "last two" not in h)
RESERVED_NAMES = {c for f in (*v5d.DEV_FAMILIES, v5e.VAL_FAMILY, v4b.FRESH_NAMES, FRESH2_NAMES) for c in f}
RESERVED_STEMS = (*v4b.RESERVED_STEMS, "glory", "grief", "box_")
MAX_STATED = 5000.0


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def _u(*key) -> float:
    return int(_sha(":".join(map(str, (SEED, *key))))[:12], 16) / 16**12


def _file_sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---------------------------------------------------------------------------------------------------------------------
# Slots
# ---------------------------------------------------------------------------------------------------------------------


def reserved_slot(left: str, right: str | None) -> str | None:
    """The evaluation suite that owns this stake slot, or None for a training slot."""
    if left == "id":
        return "copy5d/copy5e after_id"
    if right == "dist_m" and left != "target":
        return "copy5e before_dist"
    if left == "aim_y" and right not in ("target", None):
        return "copy_fresh after_aim_y"
    if left in ("aim", "type") and right not in (None, "target", "dist_m"):
        return "copy_fresh2 after_aim_or_type"
    return None


# ---------------------------------------------------------------------------------------------------------------------
# Options-table parsing and rendering
# ---------------------------------------------------------------------------------------------------------------------


def parse_options(prompt: str) -> tuple[list[str], list[str], list[list[str]], bool, int]:
    """(lines, columns, cells, table, OPTIONS line index); summary layouts become columns too (``aim`` = ``x,y``)."""
    lines = prompt.splitlines()
    at = lines.index("OPTIONS")
    table = lines[at + 1].startswith("id ")
    if table:
        head = lines[at + 1].split()
        rows = []
        i = at + 2
        while i < len(lines) and re.match(r"^\d+ ", lines[i]):
            rows.append(lines[i].split())
            i += 1
    else:
        rows, keys = [], None
        i = at + 1
        while i < len(lines) and re.match(r"^\d+ ", lines[i]):
            f = lines[i].split()
            kv = [x.split("=", 1) for x in f[1:]]
            ks = [k for k, _ in kv]
            assert keys is None or ks == keys, (keys, ks)
            keys = ks
            rows.append([f[0], *(v for _, v in kv)])
            i += 1
        head = ["id", *keys]
    assert all(r[0] == str(j + 1) for j, r in enumerate(rows)) and all(len(r) == len(head) for r in rows)
    return lines, head, rows, table, at


def emit(lines: list[str], at: int, table: bool, cols: Sequence[str], cells: Sequence[Sequence[str]], n_old: int) -> list[str]:
    if table:
        new = [" ".join(cols)] + [" ".join(r) for r in cells]
        return lines[: at + 1] + new + lines[at + 2 + n_old:]
    new = [r[0] + " " + " ".join(f"{c}={x}" for c, x in zip(cols[1:], r[1:], strict=True)) for r in cells]
    return lines[: at + 1] + new + lines[at + 1 + n_old:]


def strip_prompt(prompt: str, drop: Sequence[str]) -> str:
    """The prompt without the named option columns and without a stakes hint line."""
    lines, head, rows, table, at = parse_options(prompt)
    keep = [j for j, c in enumerate(head) if c not in set(drop)]
    out = emit(lines, at, table, [head[j] for j in keep], [[r[j] for j in keep] for r in rows], len(rows))
    hint = v5e._hint_text(prompt)
    if hint is None:
        hint = next((h.format(a=a, b=b) for a, b in v4b.OPAQUE for h in v4b.OPAQUE_HINTS
                     if h.format(a=a, b=b) in prompt), None)  # fmt: skip
    if hint is not None:
        out = [x for x in out if x != hint]
    return "\n".join(out) + ("\n" if prompt.endswith("\n") else "")


def _aims(head: Sequence[str], rows: Sequence[Sequence[str]]) -> list[tuple[float, float] | None]:
    out = []
    for r in rows:
        try:
            if "aim_x" in head:
                out.append((float(r[head.index("aim_x")]), float(r[head.index("aim_y")])))
            else:
                x, y = r[head.index("aim")].split(",")
                out.append((float(x), float(y)))
        except (ValueError, IndexError):
            out.append(None)
    return out


def extra_values(name: str, aims, key: str) -> list[str]:
    """Harmless per-option football columns read from the aim point (a shot without aim: the goal centre)."""
    rng = np.random.default_rng(int(_sha(f"{SEED}:{key}:{name}")[:8], 16))
    out = []
    for a in aims:
        x, y = a if a is not None else (105.0, 34.0)
        if name == "goal_dist_m":
            out.append(f"{math.hypot(105.0 - x, 34.0 - y):.1f}")
        elif name == "wing_m":
            out.append(f"{abs(y - 34.0):.1f}")
        elif name == "aim_r_m":
            out.append(f"{math.hypot(52.5 - x, 34.0 - y):.1f}")
        elif name == FRESH2_DISTRACTOR:
            out.append(f"{math.hypot(88.5 - x, 34.0 - y):.1f}")
        elif name == "zone":
            out.append(("own_third", "mid_third", "final_third")[min(2, max(0, int(x // 35)))])
        elif name == "lane":
            out.append(("left", "centre", "right")[min(2, max(0, int(y // 22.67)))])
        elif name == "foot":
            out.append(str(rng.choice(["left_foot", "right_foot"])))
        else:
            raise ValueError(name)
    return out


def shuffled_order(head: Sequence[str], key: str) -> list[str]:
    rest = sorted(head[1:], key=lambda c: _sha(f"{SEED}:shuf:{key}:{c}"))
    if rest == list(head[1:]):
        rest = rest[1:] + rest[:1]
    return ["id", *rest]


def render_g(base: str, vc: Sequence[tuple[float, float]], names: Sequence[str], *, position: str,
             extras: Sequence[tuple[str, float]] = (), shuffle_key: str | None = None, hint: str | None = None,
             key: str = "", fixed_slot: bool = False) -> tuple[str, tuple[str, str | None]] | None:  # fmt: skip
    """``base`` (no stake columns) with the stake pair at ``position`` and ``extras`` ((name, place in [0, 1)) columns,
    the non-stake columns in a per-pair shuffled order when ``shuffle_key``. None when the anchor is missing or the slot
    is reserved (``fixed_slot``: the caller wants a reserved slot and checks it itself)."""
    if set(names) & v5d.TRANSFER_WORDS:
        raise ValueError(names)
    lines, head, rows, table, at = parse_options(base)
    k = len(vc)
    assert len(rows) == k, (len(rows), k)
    aims = _aims(head, rows)
    cols = list(head)
    if shuffle_key is not None:
        cols = shuffled_order(head, shuffle_key)
    idx = [head.index(c) for c in cols]
    cells = [[r[j] for j in idx] for r in rows]
    if position == "end":
        ins = len(cols)
    elif position in ("before_target", "after_target"):
        ins = cols.index("target") + (position == "after_target")
    elif position == "between_aim":
        if "aim_x" not in cols:
            return None
        ins = cols.index("aim_x") + 1
    elif position.startswith("after:"):
        a = position.split(":", 1)[1]
        if a not in cols:
            return None
        ins = cols.index(a) + 1
    else:
        raise ValueError(position)
    cols[ins:ins] = list(names)
    for r, (v, c) in zip(cells, vc, strict=True):
        r[ins:ins] = [f"{v:.1f}", f"{c:.1f}"]
    for name, place in extras:
        if place == "next":  # right after the stake pair
            j = cols.index(names[1]) + 1
        elif place == "end":
            j = len(cols)
        else:
            j = 1 + int(place * len(cols))
        if j == cols.index(names[0]) + 1:  # never between the two stake columns
            j += 1
        vals = extra_values(name, aims, key)
        cols.insert(j, name)
        for r, x in zip(cells, vals, strict=True):
            r.insert(j, x)
    j = cols.index(names[0])
    sl = (cols[j - 1], cols[j + 2] if j + 2 < len(cols) else None)
    if not fixed_slot and reserved_slot(*sl):
        return None
    out = emit(lines, at, table, cols, cells, k)
    if hint:
        s = next(i for i, x in enumerate(out) if x.startswith("Sport:"))
        out.insert(s + 1, hint)
    return "\n".join(out) + ("\n" if base.endswith("\n") else ""), sl


def scaled(truth: Sequence[Mapping], s: float) -> list[dict] | None:
    tr = v4b.scaled(truth, s)
    if tr is None or max(max(o["v"], o["c"]) for o in tr) > MAX_STATED:
        return None
    return tr


# ---------------------------------------------------------------------------------------------------------------------
# Names
# ---------------------------------------------------------------------------------------------------------------------


def train_names() -> tuple[tuple[str, str], ...]:
    names = v4b.train_names()
    check_names(names)
    return names


def check_names(names: Sequence[tuple[str, str]]) -> None:
    allnames = [c for f in (*names, *v4b.OPAQUE) for c in f]
    assert len(names) == v4b.N_NAMES and len(set(allnames)) == len(allnames)
    extras = {*NUMERIC_EXTRAS, *WORD_EXTRAS, FRESH2_DISTRACTOR}
    v5d_names = {c for f in v5d.TRAIN_FAMILIES for c in f}
    for n in allnames:
        assert n not in RESERVED_NAMES and n not in extras and n not in v4b.OTHER_COLUMNS, n
        assert n in v5d_names or not any(s in n for s in RESERVED_STEMS), n
        assert not any(s in n for s in ("glory", "grief", "boon", "bane", "box_")), n
        assert not set(n.split("_")) & (set(v5d.TRANSFER_WORDS) | set(v4b.TRANSFER_STEMS)), n


# ---------------------------------------------------------------------------------------------------------------------
# copy_fresh2
# ---------------------------------------------------------------------------------------------------------------------


def _fresh2_render(r: Mapping, vc, key: str, near: bool, desc: str | None) -> tuple[str, tuple] | None:
    lines, head, rows, table, at = parse_options(r["prompt"])
    anchors = ["aim"] if "aim" in head else ["type"]
    extras = [(FRESH2_DISTRACTOR, "next" if near else "end")]
    if desc:
        extras.append((desc, (head.index("target") + 0.5) / (len(head) + 3)))
    for a in anchors:
        got = render_g(r["prompt"], vc, FRESH2_NAMES, position=f"after:{a}", extras=extras, key=key, fixed_slot=True)
        if got is None:
            continue
        prompt, sl = got
        if reserved_slot(*sl) == "copy_fresh2 after_aim_or_type":
            return prompt, sl
    return None


def copyfresh2(args) -> None:
    from halo_sport.eval import sealed  # noqa: PLC0415
    from halo_sport.reward import engine_answer  # noqa: PLC0415

    dev = [json.loads(x) for x in args.dev_rows.read_text().splitlines() if x.strip()]
    sealed.check_matches({r["match"] for r in dev})
    assert {r["match"] for r in dev} <= set(sealed.DEVELOPMENT)
    used = set()
    for p, sufs in ((args.devsuite / "copy5d.jsonl", (":copy5d",)), (args.copy5e / "copy5e.jsonl", (":copy5e",)),
                    (args.copy_fresh / "copy_fresh.jsonl", (":copyfresh:h", ":copyfresh:p"))):
        for x in p.read_text().splitlines():
            if x.strip():
                i = json.loads(x)["id"]
                for s in sufs:
                    i = i.removesuffix(s)
                used.add(v5b.scene_of(i))
    by_scene: dict = {}
    for r in sorted(dev, key=lambda r: _sha(f"{SEED}:f2:{r['id']}")):
        sc = v5b.scene_of(r["id"])
        if sc not in used:
            by_scene.setdefault(sc, r)
    items, meta, rej = [], [], Counter()
    for sc, r in by_scene.items():
        vc0 = v5d.honest_vc(r["truth"])
        if vc0 is None:
            rej["negative_stakes"] += 1
            continue
        t0 = v5d.stated_truth(r["truth"], vc0)
        rng = np.random.default_rng(int(_sha(f"{SEED}:{r['id']}:perm2")[:8], 16))
        perm_vc = v5b.stakes_values(r["truth"], rng)
        for perm in (False, True):
            for sc_on in (False, True):
                cell = f"{'permuted' if perm else 'honest'}:{'scaled' if sc_on else 'unscaled'}"
                if perm and perm_vc is None:
                    rej[f"no_perm:{cell}"] += 1
                    continue
                tr = v5d.stated_truth(r["truth"], perm_vc if perm else vc0)
                if not v5d.exact_with_margin(tr) or (perm and v5d.best(tr) == v5d.best(t0)):
                    rej[f"not_exact:{cell}"] += 1
                    continue
                s = 1.0
                if sc_on:
                    for s in sorted(FRESH2_SCALES, key=lambda x: _sha(f"{SEED}:{r['id']}:{perm}:s2:{x}")):
                        t2 = scaled(tr, s)
                        if t2 is not None:
                            tr = t2
                            break
                    else:
                        rej[f"no_scale:{cell}"] += 1
                        continue
                iid = f"{r['id']}:copyfresh2:{'p' if perm else 'h'}{'s' if sc_on else 'u'}"
                near = _u(iid, "near") < 0.5
                desc = WORD_EXTRAS[int(_u(iid, "dn") * 3)] if _u(iid, "desc") < 0.5 else None
                got = _fresh2_render(r, [(o["v"], o["c"]) for o in tr], iid, near, desc)
                if got is None:
                    rej["no_reserved_slot"] += 1
                    continue
                prompt, sl = got
                it = {"id": iid, "system": r["system"], "max_tokens": 360, "prompt": prompt, "truth": tr,
                      "listed_ids": r["listed_ids"], "columns": list(FRESH2_NAMES), "permuted": perm,
                      "best": v5d.best(tr) + 1, "target": engine_answer(v5d._key(tr))}  # fmt: skip
                assert v5b._graded_ok(it), iid
                items.append(it)
                meta.append({"id": iid, "scene": f"{sc[0]}|{sc[1]}", "permuted": perm, "scale": s, "cell": cell,
                             "descriptors": [desc] if desc else [], "distractor": FRESH2_DISTRACTOR,
                             "distractor_next_to_stakes": near, "slot": list(sl), "layout": r.get("layout")})  # fmt: skip
    for it in items:
        assert FRESH2_NAMES[0] in it["prompt"] and not any(h in it["prompt"] for h in (*v5d.TRAIN_HINTS, *v5d.DEV_HINTS))
        assert not set(it["prompt"].replace("=", " ").split()) & set(v5d.TRANSFER_WORDS), it["id"]
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    v5b._write(out / "copy_fresh2.jsonl", items)
    (out / "suite").mkdir(exist_ok=True)
    (out / "suite" / "copy5d.jsonl").write_bytes((out / "copy_fresh2.jsonl").read_bytes())
    (out / "suite" / "pairs5d.jsonl").write_text("")
    ev = out / "ev"
    ev.mkdir(exist_ok=True)
    (ev / "copy5d.jsonl").write_bytes((out / "copy_fresh2.jsonl").read_bytes())
    sha = _file_sha(out / "copy_fresh2.jsonl")
    (ev / "manifest.json").write_text(json.dumps({"sets": ["copy5d"], "sha256": {"copy5d.jsonl": sha},
        "note": "copy_fresh2 (glory/grief after aim or type, box_dist_m distractor, x0.5-x20, no hint), stored under "
                "the set name copy5d so the schema scorer reads it unchanged"}, indent=1) + "\n")  # fmt: skip
    man = {"set": "copy_fresh2", "items": len(items), "format": "identical keys to copy5d.jsonl (suite/copy5d.jsonl)",
           "names": list(FRESH2_NAMES), "position": "after aim (summary) or type (table)",
           "slot_rule": "left in (aim, type) and right not in (end, target, dist_m)", "hint": None,
           "distractor": FRESH2_DISTRACTOR, "names_trained": False,
           "cells": dict(Counter(m["cell"] for m in meta)), "scenes": len({m["scene"] for m in meta}),
           "descriptor_items": sum(bool(m["descriptors"]) for m in meta),
           "distractor_next_to_stakes": sum(m["distractor_next_to_stakes"] for m in meta),
           "scales": dict(Counter(str(m["scale"]) for m in meta)),
           "slots": dict(Counter("|".join(map(str, m["slot"])) for m in meta)),
           "dev_scenes_free": len(by_scene), "excluded_scenes": "copy5d, copy5e, copy_fresh", "rejects": dict(rej),
           "items_meta": meta, "sha256": {"copy_fresh2.jsonl": sha}, "seed": SEED,
           "source": {"dev_rows": _file_sha(args.dev_rows), "build_sft_v5g.py": _file_sha(Path(__file__))},
           "made_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}  # fmt: skip
    (out / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    sys.stdout.write(json.dumps({k: v for k, v in man.items() if k != "items_meta"}, indent=1) + "\n")


# ---------------------------------------------------------------------------------------------------------------------
# sft-v5g training data
# ---------------------------------------------------------------------------------------------------------------------


def _stated_vc(tr) -> list[tuple[float, float]]:
    return [(o["v"], o["c"]) for o in tr]


def rerender_pair(pair: list[dict], names_cycle, state: Counter, rep: Counter) -> list[dict] | None:
    """One v5e pair re-rendered with the v5g layout (see the module docstring)."""
    from halo_sport.reward import engine_answer  # noqa: PLC0415

    fam = pair[0]["family"]
    pid = pair[0]["base_id"] + ":" + fam
    kind = pair[1]["meta"].get("transform") if fam == "invariance" else None
    bases = []
    for r in pair:
        hint = v5e._hint_text(r["prompt"])
        base = strip_prompt(r["prompt"], [*r["columns"], *r["descriptors"]])
        if not r["descriptors"]:
            again = v5e.render(base, _stated_vc(r["truth"]), tuple(r["columns"]), position=r["position"], hint=hint,
                               key=f"{r['base_id']}:{r['member']}")  # fmt: skip
            if again != r["prompt"]:
                rep["strip_roundtrip_mismatch"] += 1
                return None
        bases.append(base)
    if fam != "physical" and bases[0] != bases[1]:
        rep["members_differ_after_strip"] += 1
        return None
    hinted = pair[0]["hint"]
    opaque = hinted and _u(pid, "opaque") < OPAQUE_SHARE
    if opaque:
        nm = v4b.OPAQUE[int(_u(pid, "op") * len(v4b.OPAQUE))]
        hint = v4b.OPAQUE_HINTS[int(_u(pid, "oh") * len(v4b.OPAQUE_HINTS))].format(a=nm[0], b=nm[1])
    else:
        nm = names_cycle[state["name_i"] % len(names_cycle)]
        state["name_i"] += 1
        hint = HINTS[int(_u(pid, "h") * len(HINTS))] if hinted else None
    nm1 = nm
    if kind == "rename_reorder":
        others = [f for f in names_cycle if f != nm]
        nm1 = others[int(_u(pid, "n1") * len(others))]
        hint1 = hint if not opaque else None
        if opaque:  # an opaque pair is only defined by its own hint: member 1 gets an ordinary pair and hint
            hint1 = HINTS[int(_u(pid, "h1") * len(HINTS))]
    else:
        hint1 = hint
    # scale (every family), shared by both members
    trs = [r["truth"] for r in pair]
    s = 1.0
    if _u(pid, "scale") < SCALE_SHARE:
        for cand in sorted(TRAIN_SCALES, key=lambda x: _sha(f"{SEED}:{pid}:s:{x}")):
            got = [scaled(t, cand) for t in trs]
            if all(g is not None for g in got) and [v5d.best(g) for g in got] == [v5d.best(t) for t in trs]:
                s, trs = cand, got
                break
        else:
            rep["scale_rejected"] += 1
    # extras
    def draw_extras(tag: str, force: bool = False) -> list[tuple[str, float]]:
        if not force and _u(pid, tag, "x") >= EXTRA_SHARE:
            return []
        n = 1 + int(_u(pid, tag, "n") < 0.5)
        numeric = _u(pid, tag, "num") < 0.5
        out = []
        for j in range(n):
            pool = NUMERIC_EXTRAS if (numeric and j == 0) or (numeric and _u(pid, tag, j, "nn") < 0.5) else WORD_EXTRAS
            name = pool[int(_u(pid, tag, j, "w") * len(pool))]
            if name in [x for x, _ in out]:
                continue
            out.append((name, _u(pid, tag, j, "at")))
        return out

    ex0 = draw_extras("e0")
    ex1 = ex0
    if kind == "descriptors":
        ex0, ex1 = [], draw_extras("e1", force=True)
    shuffle = _u(pid, "shuffle") < SHUFFLE_SHARE
    share = {p: state[f"pos:{p}"] / max(1, state["pos_n"]) for p in POSITIONS}
    order = sorted(POSITIONS, key=lambda p: (share[p], _sha(f"{SEED}:{pid}:p:{p}")))
    made = None
    for sh in ((shuffle, not shuffle) if not shuffle else (True,)):
        for pos in order:
            pos1 = pos
            if kind == "rename_reorder":
                pos1 = next(p for p in order if p != pos)
            rr = []
            for m, (r, base, tr, names, h, ex, ps) in enumerate(zip(pair, bases, trs, (nm, nm1), (hint, hint1),
                                                                    (ex0, ex1), (pos, pos1), strict=False)):  # fmt: skip
                got = None
                for t in range(4):  # extras land elsewhere when a reserved slot results
                    exm = [(x, (a + 0.37 * t) % 1.0) for x, a in ex]
                    got = render_g(base, _stated_vc(tr), names, position=ps, extras=exm,
                                   shuffle_key=pid if sh else None, hint=h, key=f"{pid}:{m}")  # fmt: skip
                    if got is not None:
                        break
                if got is None:
                    break
                prompt, sl = got
                rr.append(dict(r) | {"id": r["id"].replace(":v5e:", ":v5g:"), "prompt": prompt, "truth": tr,
                                     "target": engine_answer(v5d._key(tr)), "columns": list(names), "position": ps,
                                     "hint": h is not None, "descriptors": [x for x, _ in ex], "best": v5d.best(tr) + 1,
                                     "meta": dict(r["meta"]) | {"v5g": {"scale": s, "shuffled": sh, "opaque": opaque and not (kind == "rename_reorder" and m == 1),
                                                                        "extras": [x for x, _ in ex], "slot": list(sl)}}})  # fmt: skip
            if len(rr) == 2:
                made = rr
                break
        if made:
            break
    if made is None:
        rep["no_training_layout"] += 1
        return None
    for r in made:
        state[f"pos:{r['position']}"] += 1
        state["pos_n"] += 1
    return made


def build(args) -> None:
    t0 = time.time()
    names = train_names()
    with tempfile.TemporaryDirectory() as td:
        empty = Path(td) / "empty"
        empty.mkdir()
        (empty / "family_rows.jsonl").write_text("")
        (empty / "sft.jsonl").write_text("")
        base_out = Path(td) / "v5e_pairs"
        v5d.SEED = SEED
        v5e.SEED = SEED
        v5e.PAIRS = PAIRS
        v5e.build(argparse.Namespace(views=args.views, twins=args.twins, v5=args.v5, pools=args.pools, v5d=empty,
                                     devsuite=args.devsuite, val=args.val, fresh_replay=False, out=base_out))  # fmt: skip
        src_rows = [json.loads(x) for x in (base_out / "family_rows.jsonl").read_text().splitlines() if x.strip()]
        src_man = json.loads((base_out / "final_manifest.json").read_text())
    by: dict[str, list[dict]] = {}
    for r in src_rows:
        by.setdefault(f"{r['base_id']}|{r['family']}", [None, None])[r["member"]] = r
    rep: Counter = Counter()
    state: Counter = Counter()
    fam_rows: list[dict] = []
    for key in sorted(by, key=lambda k: _sha(f"{SEED}:pair:{k}")):
        got = rerender_pair(by[key], names, state, rep)
        if got is None:
            continue
        fam_rows += got
    pos_share = Counter(r["position"] for r in fam_rows)
    n = len(fam_rows)
    share = {p: round(pos_share[p] / n, 3) for p in POSITIONS}
    # ---- invariants
    fresh_scenes = set()
    for p, sufs in ((args.copy_fresh / "copy_fresh.jsonl", (":copyfresh:h", ":copyfresh:p")),
                    (args.copy_fresh2 / "copy_fresh2.jsonl", (":copyfresh2:hu", ":copyfresh2:hs", ":copyfresh2:pu",
                                                               ":copyfresh2:ps"))):  # fmt: skip
        for x in p.read_text().splitlines():
            if x.strip():
                i = json.loads(x)["id"]
                for s in sufs:
                    i = i.removesuffix(s)
                fresh_scenes.add(v5b.scene_of(i))
    assert share["before_target"] >= 0.22, share
    for r in fam_rows:
        sl = v5e.slot(r["prompt"], r["columns"])
        assert reserved_slot(*sl) is None, (r["id"], sl)
        cols = v5e.option_columns(r["prompt"])
        assert not set(cols) & (RESERVED_NAMES | {FRESH2_DISTRACTOR}), (r["id"], cols)
        assert not set(r["prompt"].replace("=", " ").replace(",", " ").split()) & set(v5d.TRANSFER_WORDS), r["id"]
        assert not any(h in r["prompt"] for h in v5d.DEV_HINTS), r["id"]
        assert v5d.exact_with_margin(r["truth"]), r["id"]
        assert v5b.scene_of(r["base_id"]) not in fresh_scenes, r["id"]
    rewards = [v5e._graded_reward(r) for r in fam_rows]
    assert min(rewards) >= 0.999, min(rewards)
    graded = [v5b._graded_ok(r) for r in fam_rows]
    assert all(graded), sum(not g for g in graded)
    # ---- replay (~60%)
    n_rep = round(n * REPLAY_SHARE / (1 - REPLAY_SHARE))
    v5b.REPLAY = REPLAY
    fresh_re = re.compile(rf"\b({'|'.join((*v4b.FRESH_NAMES, *FRESH2_NAMES, FRESH2_DISTRACTOR))})\b")

    def exclude(row) -> bool:  # transfer words, and the copy_fresh / copy_fresh2 names even as plain English words
        return v5d.has_transfer_word(row) or bool(fresh_re.search(json.dumps(row)))

    replay, rp_rep = v5b.pick_replay(args.v5 / "sft.jsonl", n_rep, exclude=exclude)
    msgs = [v5b._msg(r, f"v5e_{r['family']}") | {"columns": r["columns"]} for r in fam_rows] + replay
    msgs.sort(key=lambda r: _sha(f"{SEED}:o:{r['id']}"))
    ids = [m["id"] for m in msgs]
    assert len(set(ids)) == len(ids), "duplicate ids"
    with tempfile.TemporaryDirectory() as td:
        empty = Path(td)
        (empty / "family_rows.jsonl").write_text("")
        leak = v5e.leak_report(msgs, pools=args.pools, devsuite=args.devsuite, v5d_dir=empty,
                               extra_scenes=[args.val / "copy5e.jsonl", args.copy_fresh / "copy_fresh.jsonl",
                                             args.copy_fresh2 / "copy_fresh2.jsonl"])  # fmt: skip
    # the v5e slot rule plus the copy_fresh / copy_fresh2 slots, names and distractor in every row
    text = [json.dumps(m) for m in msgs]
    fresh_words = (*v4b.FRESH_NAMES, *FRESH2_NAMES, FRESH2_DISTRACTOR)
    leak |= {"fresh_names_or_distractor_any_row": sum(bool(re.search(rf"\b({'|'.join(fresh_words)})\b", t)) for t in text),
             "fresh_slots_family_rows": sum(reserved_slot(*v5e.slot(m["messages"][1]["content"], m["columns"])) is not None
                                            for m in msgs if m["source"].startswith("v5e_")),
             "fresh_scene_overlap": sum(v5b.scene_of(m["id"].removeprefix("plain:")) in fresh_scenes for m in msgs
                                        if m["id"].count(":") >= 1 and m["id"].removeprefix("plain:").split(":")[1].isdigit())}  # fmt: skip
    leak["ok"] = bool(leak["ok"]) and not any(leak[k] for k in ("fresh_names_or_distractor_any_row",
                                                                 "fresh_slots_family_rows", "fresh_scene_overlap"))  # fmt: skip
    assert leak["ok"], leak
    for m in msgs:
        if m["source"].startswith("v5e_"):
            m["source"] = m["source"].replace("v5e_", "v5g_", 1)
    msgs = [{k: v for k, v in m.items() if k != "columns"} for m in msgs]
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    v5b._write(out / "sft.jsonl", msgs)
    v5b._write(out / "family_rows.jsonl", fam_rows)
    (out / "grpo.jsonl").write_bytes((args.v5 / "grpo.jsonl").read_bytes())
    sha = {f: _file_sha(out / f) for f in ("sft.jsonl", "family_rows.jsonl")}
    g = [r["meta"]["v5g"] for r in fam_rows]
    fams = sorted({r["family"] for r in fam_rows})
    stakes_pairs = len(fam_rows) // 2

    def by_fam(fn):
        return {f: round(float(np.mean([fn(r) for r in fam_rows if r["family"] == f])), 3) for f in fams}

    man = {"variant": "sft-v5g: one hop from sft-v5@b3f0f31f; v5d mix + 100 names / opaque, universal x0.2-x50 scale, "
                      "balanced positions + column shuffle, numeric and word distractors; 60% v5 replay",
           "parent": "sft-v5@b3f0f31f", "seed": SEED, "sft_rows_total": len(msgs), "sft_rows": len(msgs),
           "sft_sources": dict(Counter(m["source"] for m in msgs)),
           "family_rows": n, "replay_share": round(len(replay) / len(msgs), 3),
           "pairs": dict(Counter(r["family"] for r in fam_rows[::2])), "pairs_from_v5e": src_man["pairs"],
           "positions": dict(pos_share), "position_share": share,
           "positions_by_family": {f: dict(Counter(r["position"] for r in fam_rows if r["family"] == f)) for f in fams},
           "scale_share_pairs": round(sum(x["scale"] != 1.0 for x in g[::2]) / stakes_pairs, 3),
           "scale_share_by_family": by_fam(lambda r: r["meta"]["v5g"]["scale"] != 1.0),
           "scales": dict(Counter(str(x["scale"]) for x in g)),
           "shuffle_share_rows": round(float(np.mean([x["shuffled"] for x in g])), 3),
           "extras_share_rows": round(float(np.mean([bool(x["extras"]) for x in g])), 3),
           "numeric_extra_share_rows": round(float(np.mean([bool(set(x["extras"]) & set(NUMERIC_EXTRAS)) for x in g])), 3),
           "extras": dict(Counter(e for x in g for e in x["extras"])),
           "hint_share": round(float(np.mean([r["hint"] for r in fam_rows])), 3),
           "opaque_share_of_hinted_rows": round(sum(x["opaque"] for x, r in zip(g, fam_rows, strict=False) if r["hint"])
                                                / max(1, sum(r["hint"] for r in fam_rows)), 3),
           "name_pairs_used": len({tuple(r["columns"]) for r in fam_rows}),
           "slots": dict(Counter("|".join(map(str, x["slot"])) for x in g).most_common(40)),
           "winner_position": dict(Counter(r["best"] for r in fam_rows)),
           "negative_ev_rows": sum(any(o["ev"] < 0 for o in r["truth"]) for r in fam_rows),
           "engine_answer_reward": {"min": round(min(rewards), 4), "mean": round(float(np.mean(rewards)), 4)},
           "rejects": dict(rep), "v5e_rejects": src_man["rejects"], "replay": rp_rep, "leak_check": leak,
           "reserved": {"names": sorted(RESERVED_NAMES), "distractor": FRESH2_DISTRACTOR,
                        "slots": ["after id", "before dist_m (left not target)", "after aim_y (right not target/end)",
                                  "after aim or type (right not end/target/dist_m)"]},
           "train_names": [list(f) for f in names], "opaque_names": [list(f) for f in v4b.OPAQUE],
           "inputs": src_man["inputs"] | {str(args.copy_fresh2 / "copy_fresh2.jsonl"): _file_sha(args.copy_fresh2 / "copy_fresh2.jsonl"),
                                          str(args.copy_fresh / "copy_fresh.jsonl"): _file_sha(args.copy_fresh / "copy_fresh.jsonl")},
           "code": {"build_sft_v5g.py": _file_sha(Path(__file__)), **src_man["code"]},
           "outputs": sha, "engine_commit": "bb2bd150", "steps": 0, "seconds": round(time.time() - t0, 1)}  # fmt: skip
    (out / "final_manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    (out / "run.json").write_text(json.dumps({"engine_commit": "bb2bd150", "variant": man["variant"],
                                              "made_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}) + "\n")  # fmt: skip
    sys.stdout.write(json.dumps({k: man[k] for k in ("sft_rows_total", "sft_sources", "family_rows", "replay_share",
                                                     "pairs", "pairs_from_v5e", "position_share", "scale_share_pairs",
                                                     "scale_share_by_family", "shuffle_share_rows", "extras_share_rows",
                                                     "numeric_extra_share_rows", "hint_share",
                                                     "opaque_share_of_hinted_rows", "name_pairs_used",
                                                     "negative_ev_rows", "engine_answer_reward", "rejects",
                                                     "leak_check")}, indent=1) + "\n")  # fmt: skip


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("copyfresh2")
    f.add_argument("--dev-rows", type=Path, required=True)
    f.add_argument("--devsuite", type=Path, required=True)
    f.add_argument("--copy5e", type=Path, required=True)
    f.add_argument("--copy-fresh", type=Path, required=True)
    f.add_argument("--out", type=Path, required=True)
    b = sub.add_parser("build")
    b.add_argument("--views", type=Path, required=True)
    b.add_argument("--twins", type=Path, nargs="+", required=True)
    b.add_argument("--v5", type=Path, required=True)
    b.add_argument("--pools", type=Path, nargs="+", required=True)
    b.add_argument("--devsuite", type=Path, required=True)
    b.add_argument("--val", type=Path, required=True)
    b.add_argument("--copy-fresh", type=Path, required=True)
    b.add_argument("--copy-fresh2", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    {"copyfresh2": copyfresh2, "build": build}[a.cmd](a)


if __name__ == "__main__":
    main()
