"""Phase 4 Step 3, Step 0 item 2: full-ancestry normalized leak check of the RL parent's training data.

Every football row the parent ever trained on (sft-v5 and every sft-v5g family and replay row: sft.jsonl,
family_rows.jsonl) is traced to its source scene (match, frame). ``plain:`` and ``tags:`` prefixes are removed; twins
and alternate views (ids ``<match>:<frame>:...:vr|vc|v5g:<family>:<k>``) map to the scene in their first two fields.
IDs that cannot be resolved to a scene are listed separately (general rows carry no scene and are counted apart).

Targets (scenes): RL pools (grpo.jsonl + val.jsonl), the pool v4 candidates, the copy / dev suites, the development and
held-out matches (match level). Pool scenes also get the 5-second guard (same match and period, |dt| <= GUARD_S).
Sealed transfer sets stay closed: only their names (sealed.TRANSFER_SETS), their column names and the path guard are
used. Exit 1 when any overlap or any unresolved football ID exists.

  python -m halo_sport.jobs.p4_ancestry_leak --parent v5=<sft.jsonl> --parent v5g=<sft.jsonl> \
      --parent v5g_families=<family_rows.jsonl> --pool pool_v4b=<dir> --target copy5d=<jsonl> ... --out <json>
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

from halo_sport.eval import sealed
from halo_sport.jobs.augment_sft import GUARD_S as GUARD
from halo_sport.jobs.build_pool_v2 import scene_of

TRANSFER_COLS = ("pot_before_bet", "bet", "delivery_val", "crash_loss", "payout", "stake")


def _rows(p: Path):
    with p.open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def _id_fields(r: dict) -> list[str]:
    out = []
    for k in ("id", "base_id", "src_id", "source_id", "scene"):
        v = r.get(k)
        if isinstance(v, str) and v:
            out.append(v)
    return out


def resolve(i: str) -> tuple[str, int] | None:
    try:
        m, f = scene_of(i)
    except (ValueError, IndexError):
        return None
    return (m, f) if m else None


def trace(paths: dict[str, Path]) -> tuple[dict, dict]:
    scenes: dict[tuple[str, int], set[str]] = {}
    rep = {}
    for name, p in paths.items():
        c = Counter()
        unresolved = []
        text_hits = Counter()
        for r in _rows(p):
            ids = _id_fields(r)
            if not ids:
                c["no_id"] += 1
                continue
            if all(i.startswith("general") for i in ids):
                c["general"] += 1
                continue
            got = False
            for i in ids:
                if i.startswith("general"):
                    continue
                s = resolve(i)
                if s is None:
                    unresolved.append(i)
                    continue
                got = True
                scenes.setdefault(s, set()).add(name)
                c["plain:" if i.startswith("plain:") else "tags:" if i.startswith("tags:") else "scene"] += 1
            c["football_rows"] += got
            blob = json.dumps(r)
            for col in TRANSFER_COLS:
                text_hits[col] += bool(re.search(rf"\b{col}\b", blob))
            text_hits["heldout_id"] += bool(re.search(rf"(?<![\d.])({'|'.join(sealed.HELD_OUT)})(?![\d.])", blob))
        rep[name] = {"path": str(p), "ids": dict(c), "unresolved": len(unresolved), "unresolved_examples": unresolved[:10],
                     "scenes": len({s for s, n in scenes.items() if name in n}),
                     "transfer_cols_in_rows": {k: v for k, v in text_hits.items() if k in TRANSFER_COLS},
                     "heldout_id_strings": text_hits["heldout_id"]}  # fmt: skip
    return scenes, rep


def target_scenes(p: Path) -> set[tuple[str, int]]:
    out = set()
    files = [p] if p.is_file() else [x for x in sorted(p.glob("*.jsonl"))]
    for f in files:
        for r in _rows(f):
            for i in _id_fields(r):
                s = resolve(i)
                if s:
                    out.add(s)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parent", action="append", required=True, help="name=jsonl (parent training rows)")
    ap.add_argument("--pool", action="append", default=[], help="name=dir with grpo.jsonl (+ val.jsonl); guard band")
    ap.add_argument("--target", action="append", default=[], help="name=jsonl or dir (scene overlap only)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    parents = {k: Path(v) for k, v in (x.split("=", 1) for x in a.parent)}
    for p in parents.values():
        if sealed.is_transfer_path(p):
            raise SystemExit(f"refusing a sealed transfer path: {p}")
    scenes, rep = trace(parents)
    pmatches = {m for m, _ in scenes}
    out = {"parents": rep, "parent_scenes": len(scenes), "parent_matches": len(pmatches), "targets": {}}
    from halo_sport.jobs.build_sft_v5b import PoolGuard  # noqa: PLC0415

    for spec in a.pool:
        name, d = spec.split("=", 1)
        d = Path(d)
        ids = [r["id"] for f in ("grpo.jsonl", "val.jsonl") if (d / f).exists() for r in _rows(d / f)]
        val_ids = {r["id"] for r in _rows(d / "val.jsonl")} if (d / "val.jsonl").exists() else set()
        ps = {resolve(i) for i in ids} - {None}
        vs = {resolve(i) for i in val_ids} - {None}
        guard = PoolGuard(ids)
        gval = PoolGuard(val_ids)
        by_src = {n: sum(guard.blocks(m, f) for (m, f), srcs in scenes.items() if n in srcs) for n in parents}
        pguard = PoolGuard(f"{m}:{f}" for m, f in scenes)  # the parent's scenes as a guard: which val scenes it covers
        val_hit = {s for s in vs if pguard.blocks(*s)}
        out["targets"][name] = {"kind": "pool", "scenes": len(ps), "val_scenes": len(vs),
                                "scene_overlap": len(ps & set(scenes)), "val_scene_overlap": len(vs & set(scenes)),
                                "guard_band_parent_scenes": sum(guard.blocks(m, f) for m, f in scenes),
                                "guard_band_parent_scenes_by_source": by_src,
                                "guard_band_parent_scenes_near_val": sum(gval.blocks(m, f) for m, f in scenes),
                                "val_scenes_with_parent_within_guard": len(val_hit),
                                "unresolved_ids": sum(resolve(i) is None for i in ids)}  # fmt: skip
    for spec in a.target:
        name, p = spec.split("=", 1)
        ts = target_scenes(Path(p))
        out["targets"][name] = {"kind": "scenes", "scenes": len(ts), "scene_overlap": len(ts & set(scenes)),
                                "examples": sorted(f"{m}:{f}" for m, f in ts & set(scenes))[:5]}  # fmt: skip
    out["targets"]["development_matches"] = {"kind": "match", "overlap": sorted(pmatches & set(sealed.DEVELOPMENT))}
    out["targets"]["held_out_matches"] = {"kind": "match", "overlap": sorted(pmatches & set(sealed.HELD_OUT))}
    out["targets"]["transfer_sets"] = {"kind": "closed", "sets": list(sealed.TRANSFER_SETS),
                                       "method": "names, column names and path guard only; no sealed file opened",
                                       "transfer_cols_in_parent_rows": {n: r["transfer_cols_in_rows"] for n, r in rep.items()}}  # fmt: skip
    bad = []
    for n, r in rep.items():
        if r["unresolved"]:
            bad.append(f"{n}: {r['unresolved']} unresolved ids")
        if any(r["transfer_cols_in_rows"].values()):
            bad.append(f"{n}: transfer column names")
        if r["heldout_id_strings"]:
            bad.append(f"{n}: held-out id strings")
    for n, t in out["targets"].items():
        if t.get("scene_overlap") or t.get("overlap") or t.get("val_scene_overlap"):
            bad.append(f"{n}: exact scene overlap")
    notes = [f"{n}: {t['guard_band_parent_scenes']} parent scenes within the {GUARD}-s guard of a pool scene "
             f"({t['val_scenes_with_parent_within_guard']} of {t['val_scenes']} val scenes); by source "
             f"{t['guard_band_parent_scenes_by_source']}" for n, t in out["targets"].items() if t.get("guard_band_parent_scenes")]
    out["problems"] = bad
    out["guard_notes"] = notes
    out["ok"] = not bad
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    sys.stdout.write(json.dumps(out, indent=1) + "\n")
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
