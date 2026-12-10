"""Pool v4c (Phase 4 Step 3 on sft-v5g, Step 0 item 3) and the copy_fresh3 reservation.

copy_fresh3 symbols are reserved FIRST (never in any pool or training row): the name pair CF3_NAMES, the slot CF3_SLOT
(stake pair right after dist_m with type to its right) and the out-of-range scales x0.1 and x100.

Pool v4c = the exact 1711 pool v4b rows (ids, splits, families, positions, hint flags, descriptor and opaque and
scaled-pair choices: build_pool_v4b.v4b with its seed), re-rendered from the same pool_v4_v5d sources (byte-exact
strip round trip checked by v4b) with:
  - 100 brand-new ordinary name pairs (new gain/cost stems x new suffixes) and 8 brand-new opaque pairs, with zero
    name or stem (underscore token) overlap with sft-v5g / pool v4b names, the v5d/v5e families, the copy_fresh,
    copy_fresh2 and copy_fresh3 names, the transfer words, the extra columns and the option column names;
  - the scaled pairs (same pairs as v4b) on scales from SCALES_C (inside x0.2-x50, disjoint from v4b's scales).

  python -m halo_sport.jobs.build_pool_v4c --src data/pool_v4_v5d --v4b data/pool_v4b --out data/pool_v4c
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

from halo_sport.jobs import build_pool_v4b as v4b
from halo_sport.jobs import build_sft_v5d as v5d
from halo_sport.jobs import build_sft_v5e as v5e
from halo_sport.jobs import build_sft_v5g as v5g

# copy_fresh3 reservation (made before the pool is built)
CF3_NAMES = ("bloom", "blight")
CF3_SLOT = ("dist_m", "type")
CF3_SCALES = (0.1, 100.0)

POS_C = ("windfall", "upturn", "bounty", "dividend", "harvest", "uplift", "accrual", "increment", "premium", "rebound",
         "haul", "upswing", "asset", "spoils")  # fmt: skip
NEG_C = ("forfeit", "outlay", "shortfall", "liability", "writeoff", "attrition", "slump", "downturn", "recoil",
         "overhead", "levy", "tariff", "arrears", "wastage")  # fmt: skip
SUFFIX_C = ("", "_units", "_qty", "_mark", "_tally", "_sum", "_lvl", "_amount")
OPAQUE_C = (("feat_g", "feat_h"), ("slot_g2", "slot_s"), ("prop_i", "prop_j"), ("item_d", "item_e"),
            ("dim_t1", "dim_t2"), ("trait_l", "trait_o"), ("cell_z1", "cell_z2"), ("aux_f1", "aux_f2"))  # fmt: skip
SCALES_C = (0.25, 0.4, 2.5, 4.0, 8.0, 15.0, 30.0, 40.0)
N_NAMES = 100


def old_names() -> set[str]:
    """Every column name any earlier training set, pool or suite used, or that is reserved."""
    out = {c for f in (*v4b.train_names(), *v4b.OPAQUE, *v5d.TRAIN_FAMILIES, *v5d.DEV_FAMILIES, v5e.VAL_FAMILY,
                       v4b.FRESH_NAMES, v5g.FRESH2_NAMES) for c in f}  # fmt: skip
    out |= {*v5g.NUMERIC_EXTRAS, *v5g.WORD_EXTRAS, v5g.FRESH2_DISTRACTOR, *v4b.OTHER_COLUMNS}
    return out


def old_tokens() -> set[str]:
    toks = {t for n in old_names() for t in n.split("_") if t}
    toks |= set(v5d.TRANSFER_WORDS) | set(v4b.TRANSFER_STEMS)
    toks |= {t for n in CF3_NAMES for t in n.split("_")}
    return toks


def names_c() -> tuple[tuple[str, str], ...]:
    cands = [(p + s, n + s) for s in SUFFIX_C for p in POS_C for n in NEG_C]
    cands.sort(key=lambda c: v4b._sha(f"{v4b.SEED}:v4c-names:{c}"))
    out, used = [], set()
    for a, b in cands:
        if len(out) >= N_NAMES:
            break
        if a in used or b in used:
            continue
        out.append((a, b))
        used |= {a, b}
    return tuple(out)


def check_names_c(names, opaque=OPAQUE_C) -> dict:
    allnames = [c for f in (*names, *opaque) for c in f]
    assert len(names) >= 100 and len(opaque) >= 8
    assert len(set(allnames)) == len(allnames), "a name in two pairs"
    bad_tok = old_tokens()
    bad_sub = (*v4b.RESERVED_STEMS, *v4b.TRANSFER_STEMS, *v5g.RESERVED_STEMS, *CF3_NAMES)
    for n in allnames:
        assert re.fullmatch(r"[a-z][a-z0-9_]*", n), n
        assert n not in old_names(), n
        assert not set(n.split("_")) & bad_tok, (n, set(n.split("_")) & bad_tok)
        assert not any(s in n for s in bad_sub), n
    return {"pairs": len(names), "opaque_pairs": len(opaque), "names": len(allnames),
            "old_names_checked": len(old_names()), "old_tokens_checked": len(bad_tok)}  # fmt: skip


def build(args) -> None:
    names = names_c()
    rep_names = check_names_c(names)
    olds = old_names() - set(v4b.OTHER_COLUMNS) - {*v5g.NUMERIC_EXTRAS, *v5g.WORD_EXTRAS}  # before v4b is patched
    # pool v4b's own code path, with the v4b seed (same opaque / descriptor / scaled-pair choices) and the new symbols
    v4b.train_names = lambda: names
    v4b.check_names = lambda n, opaque=None: None  # checked above (check_names_c)
    v4b.OPAQUE = OPAQUE_C
    v4b.SCALES = SCALES_C
    v4b.v4b(argparse.Namespace(src=args.src, out=args.out))
    out = args.out
    meta = [json.loads(x) for x in (out / "pool_meta.jsonl").read_text().splitlines() if x.strip()]
    ref = {json.loads(x)["id"]: json.loads(x) for x in (args.v4b / "pool_meta.jsonl").read_text().splitlines() if x.strip()}
    rows = {json.loads(x)["id"]: json.loads(x) for f in ("grpo.jsonl", "val.jsonl")
            for x in (out / f).read_text().splitlines() if x.strip()}  # fmt: skip
    ref_rows = {json.loads(x)["id"]: json.loads(x) for f in ("grpo.jsonl", "val.jsonl")
                for x in (args.v4b / f).read_text().splitlines() if x.strip()}  # fmt: skip
    # the same rows, ids, splits, families, positions and hint flags as pool v4b
    assert [m["id"] for m in meta] == list(ref), "row ids or order differ from pool v4b"
    for f in ("grpo.jsonl", "val.jsonl"):
        a = [json.loads(x)["id"] for x in (out / f).read_text().splitlines() if x.strip()]
        b = [json.loads(x)["id"] for x in (args.v4b / f).read_text().splitlines() if x.strip()]
        assert a == b, f
    same = Counter()
    for m in meta:
        r = ref[m["id"]]
        for k in ("split_selected", "type", "family", "position", "hint", "scene", "pair_id", "member", "layout"):
            same[k] += m.get(k) == r.get(k)
        if m["type"] == "stakes":
            same["descriptors"] += m.get("descriptors") == r.get("descriptors")
            same["opaque"] += m.get("opaque") == r.get("opaque")
            same["scaled_same_pairs"] += (m.get("scale", 1.0) != 1.0) == (r.get("scale", 1.0) != 1.0)
    n, ns = len(meta), sum(m["type"] == "stakes" for m in meta)
    assert all(same[k] == n for k in ("split_selected", "type", "family", "position", "hint", "scene", "layout")), same
    plain_same = sum(rows[i]["prompt"] == ref_rows[i]["prompt"] for i in rows if ref[i]["type"] == "plain")
    assert plain_same == n - ns, plain_same
    # symbols: none of v4b's / v5g's names, no copy_fresh3 name, slot or scale
    st = [m for m in meta if m["type"] == "stakes"]
    leak = {"old_name_in_option_columns": 0, "cf3_names": 0, "cf3_slot": 0, "cf3_scales": 0, "v5g_reserved_slot": 0,
            "v4b_scale_values": 0, "transfer_words": 0}  # fmt: skip
    for i, r in rows.items():
        cols = set(v5e.option_columns(r["prompt"]))
        toks = set(r["prompt"].replace("=", " ").split())
        leak["old_name_in_option_columns"] += bool(cols & olds)
        leak["cf3_names"] += bool(toks & set(CF3_NAMES))
        leak["transfer_words"] += bool(toks & set(v5d.TRANSFER_WORDS))
    for m in st:
        sl = v5e.slot(rows[m["id"]]["prompt"], m["columns"])
        leak["cf3_slot"] += tuple(sl) == CF3_SLOT
        leak["v5g_reserved_slot"] += v5g.reserved_slot(*sl) is not None
        leak["cf3_scales"] += m.get("scale", 1.0) in CF3_SCALES
        leak["v4b_scale_values"] += m.get("scale", 1.0) in v4b.__dict__.get("_V4B_SCALES", (0.5, 2.0, 3.0, 5.0, 10.0, 20.0))
    assert not any(leak.values()), leak
    man = json.loads((out / "pool_manifest.json").read_text())
    man.update({"variant": "pool v4c: the pool v4b rows (same ids/splits/families/positions/hints/descriptor, opaque "
                           "and scaled-pair choices) with 100 brand-new name pairs, 8 brand-new opaque pairs and "
                           "scales from SCALES_C (x0.2-x50, disjoint from v4b)",
                "names_check": rep_names, "same_as_v4b": dict(same), "plain_prompts_identical": plain_same,
                "v4c_leak_check": leak | {"ok": True},
                "reserved_for_copy_fresh3": {"names": list(CF3_NAMES), "slot": list(CF3_SLOT), "scales": list(CF3_SCALES)},
                "scales_c": list(SCALES_C), "opaque_names": [list(f) for f in OPAQUE_C]})  # fmt: skip
    (out / "pool_manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    sys.stdout.write(json.dumps({k: man[k] for k in ("rows", "stakes_rows", "report", "share", "name_pairs_used",
                                                     "scales", "names_check", "same_as_v4b", "v4c_leak_check",
                                                     "reserved_for_copy_fresh3")}, indent=1) + "\n")  # fmt: skip


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--v4b", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    build(ap.parse_args(argv))


if __name__ == "__main__":
    main()
