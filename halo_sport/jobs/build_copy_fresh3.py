"""Phase 4 Step 3, Step 0 item 5: copy_fresh3, a frozen development copy suite on development scenes no earlier suite or
Gate 2 row touched (exact scene and the 5 s guard band), names ``bloom``/``blight`` (reserved: in no training row, pool or
earlier suite), stake slot between ``dist_m`` and ``type`` (dist_m moved right before type; 0 rows of v5d..v5g families
and pools v4/v4b/v4c use it), scales x0.1 and x100 (outside every training range), equal summary and table layouts,
one item per scene, cells honest/permuted x unscaled/scaled balanced. Same answer key, renderer and grader as
copy_fresh2 (build_sft_v5g.render_g, v5d.stated_truth/exact_with_margin, v5b._graded_ok).

    python -m halo_sport.jobs.build_copy_fresh3 --raw data/dev/bb2bd150/cf3_raw/rows.jsonl \
        --used data/dev/bb2bd150/gate2-v4/dev_rows.jsonl data/phase3/devsuite/copy5d.jsonl ... --out data/phase4/copy_fresh3
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from halo_sport.jobs import build_pool_v4c as v4c
from halo_sport.jobs import build_sft_v5b as v5b
from halo_sport.jobs import build_sft_v5d as v5d
from halo_sport.jobs import build_sft_v5g as g
from halo_sport.jobs.rerender_targets import rerender

SEED = 20261218
NAMES = tuple(v4c.CF3_NAMES)
SLOT = tuple(v4c.CF3_SLOT)
SCALES = tuple(v4c.CF3_SCALES)
CELLS = ("honest:unscaled", "honest:scaled", "permuted:unscaled", "permuted:scaled")


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def _rows(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def current_format(r: dict) -> bool:
    """A row generated after the target echo landed: its target is already the current engine answer and its system
    prompt the current one (rerender_targets only upgrades older rows)."""
    from halo_sport.reward import SYSTEM_PROMPT, OptionTruth, engine_answer, option_targets  # noqa: PLC0415

    t = option_targets(r["prompt"])
    if len(t) != len(r["truth"]) or r["system"] != SYSTEM_PROMPT:
        return False
    return engine_answer([OptionTruth(**{**o, "target": w}) for o, w in zip(r["truth"], t, strict=True)]) == r["target"]


def moved_base(prompt: str) -> str | None:
    """The prompt with ``dist_m`` moved right before ``type`` (None when either column is missing)."""
    lines, head, rows, table, at = g.parse_options(prompt)
    if "dist_m" not in head or "type" not in head:
        return None
    cols = [c for c in head if c != "dist_m"]
    cols.insert(cols.index("type"), "dist_m")
    idx = [head.index(c) for c in cols]
    cells = [[r[j] for j in idx] for r in rows]
    out = g.emit(lines, at, table, cols, cells, len(rows))
    return "\n".join(out) + ("\n" if prompt.endswith("\n") else "")


def render(r: dict, vc, iid: str, desc: str | None) -> tuple[str, tuple] | None:
    base = moved_base(r["prompt"])
    if base is None:
        return None
    head = g.parse_options(base)[1]
    for extras in ([(desc, (head.index("target") + 0.5) / (len(head) + 2))] if desc else [], []):
        got = g.render_g(base, vc, NAMES, position="after:dist_m", extras=extras, key=iid, fixed_slot=True)
        if got and tuple(got[1]) == SLOT:
            return got[0], got[1], bool(extras)
    return None


def main(argv: list[str] | None = None) -> None:
    from halo_sport.eval import sealed  # noqa: PLC0415
    from halo_sport.reward import engine_answer  # noqa: PLC0415

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", type=Path, required=True, help="generate_dataset --split development rows.jsonl")
    ap.add_argument("--used", type=Path, nargs="+", required=True, help="jsonl files whose scenes are excluded")
    ap.add_argument("--n", type=int, default=160)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    raw = _rows(a.raw)
    sealed.check_matches({r["match"] for r in raw})
    assert {r["match"] for r in raw} <= set(sealed.DEVELOPMENT)
    used_ids = [json.loads(x)["id"] for p in a.used for x in p.read_text().splitlines() if x.strip()]
    used = {v5b.scene_of(i.split(":copy")[0]) for i in used_ids}
    guard = v5b.PoolGuard([i.split(":copy")[0] for i in used_ids])
    rej = Counter()
    by_scene: dict = {}
    for r in sorted(raw, key=lambda r: _sha(f"{SEED}:cf3:{r['id']}")):
        sc = v5b.scene_of(r["id"])
        if sc in by_scene:
            continue
        if guard.blocks(*sc):
            rej["used_or_guard"] += 1
            continue
        try:
            r = rerender(r)
        except ValueError:
            if not current_format(r):
                rej["rerender"] += 1
                continue
            rej["already_current_format"] += 1
        by_scene[sc] = r
    # one item per scene: layouts summary / table balanced, the four cells balanced, scaled cells x0.1 / x100 balanced
    groups = {"summary": [], "table": []}
    for sc, r in by_scene.items():
        groups["table" if g.parse_options(r["prompt"])[3] else "summary"].append((sc, r))
    want = {"summary": a.n // 2, "table": a.n // 2}
    items, meta = [], []
    for lay, cand in groups.items():
        k = 0
        for sc, r in cand:
            if k >= want[lay]:
                break
            cell = CELLS[k % 4]
            perm, sc_on = cell.startswith("permuted"), cell.endswith(":scaled")
            vc0 = v5d.honest_vc(r["truth"])
            if vc0 is None:
                rej["negative_stakes"] += 1
                continue
            t0 = v5d.stated_truth(r["truth"], vc0)
            vc = vc0
            if perm:
                vc = v5b.stakes_values(r["truth"], np.random.default_rng(int(_sha(f"{SEED}:{r['id']}:perm3")[:8], 16)))
                if vc is None:
                    rej[f"no_perm:{cell}"] += 1
                    continue
            tr = v5d.stated_truth(r["truth"], vc)
            if not v5d.exact_with_margin(tr) or (perm and v5d.best(tr) == v5d.best(t0)):
                rej[f"not_exact:{cell}"] += 1
                continue
            s = 1.0
            if sc_on:
                s = SCALES[(k // 4) % 2]
                tr = g.scaled(tr, s)
                if tr is None:
                    rej[f"no_scale:{cell}:{s}"] += 1
                    continue
            iid = f"{r['id']}:copyfresh3:{'p' if perm else 'h'}{'s' if sc_on else 'u'}"
            desc = g.WORD_EXTRAS[int(g._u(iid, "dn") * 3)] if g._u(iid, "desc") < 0.5 else None
            got = render(r, [(o["v"], o["c"]) for o in tr], iid, desc)
            if got is None:
                rej["no_slot"] += 1
                continue
            prompt, sl, has_desc = got
            it = {"id": iid, "system": r["system"], "max_tokens": 360, "prompt": prompt, "truth": tr,
                  "listed_ids": r["listed_ids"], "columns": list(NAMES), "permuted": perm,
                  "best": v5d.best(tr) + 1, "target": engine_answer(v5d._key(tr))}  # fmt: skip
            if not v5b._graded_ok(it):
                rej["graded"] += 1
                continue
            items.append(it)
            meta.append({"id": iid, "scene": f"{sc[0]}|{sc[1]}", "permuted": perm, "scale": s, "cell": cell,
                         "descriptors": [desc] if has_desc else [], "slot": list(sl), "layout": r.get("layout"),
                         "table": lay == "table"})  # fmt: skip
            k += 1
    for it in items:
        assert NAMES[0] in it["prompt"] and NAMES[1] in it["prompt"]
        assert not any(h in it["prompt"] for h in (*v5d.TRAIN_HINTS, *v5d.DEV_HINTS)), it["id"]
        assert not set(it["prompt"].replace("=", " ").split()) & set(v5d.TRANSFER_WORDS), it["id"]
    out = a.out
    (out / "suite").mkdir(parents=True, exist_ok=True)
    v5b._write(out / "copy_fresh3.jsonl", items)
    (out / "suite" / "copy5d.jsonl").write_bytes((out / "copy_fresh3.jsonl").read_bytes())
    (out / "suite" / "pairs5d.jsonl").write_text("")
    sha = g._file_sha(out / "copy_fresh3.jsonl")
    (out / "suite" / "manifest.json").write_text(json.dumps({"sets": ["copy5d"], "sha256": {"copy5d.jsonl": sha},
        "note": "copy_fresh3 stored under the set name copy5d so the schema scorer reads it unchanged"}, indent=1) + "\n")  # fmt: skip
    man = {"set": "copy_fresh3", "items": len(items), "scenes": len({m["scene"] for m in meta}),
           "names": list(NAMES), "slot": list(SLOT), "scales": dict(Counter(str(m["scale"]) for m in meta)),
           "cells": dict(Counter(m["cell"] for m in meta)), "tables": sum(m["table"] for m in meta),
           "summaries": sum(not m["table"] for m in meta), "layouts": dict(Counter(str(m["layout"]) for m in meta)),
           "descriptor_items": sum(bool(m["descriptors"]) for m in meta), "hint": None, "distractor": None,
           "slots": dict(Counter("|".join(map(str, m["slot"])) for m in meta)),
           "dev_scenes_free": len(by_scene), "excluded": [str(p) for p in a.used], "excluded_scenes": len(used),
           "guard": "same match and period within 5 s of an excluded scene", "rejects": dict(rej),
           "items_meta": meta, "sha256": {"copy_fresh3.jsonl": sha}, "seed": SEED,
           "source": {"raw_rows": g._file_sha(a.raw), "build_copy_fresh3.py": g._file_sha(Path(__file__))},
           "made_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}  # fmt: skip
    (out / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    sys.stdout.write(json.dumps({k: v for k, v in man.items() if k != "items_meta"}, indent=1) + "\n")


if __name__ == "__main__":
    main()
