"""sft-v5e builder: the fourth reserved column pair, the new interior positions, the reserved validation slots, the
permuted-stakes pair and the physical_large selection."""

from __future__ import annotations

import numpy as np
import pytest

from halo_sport.jobs import build_sft_v5b as v5b
from halo_sport.jobs import build_sft_v5d as v5d
from halo_sport.jobs import build_sft_v5e as v5e

TABLE = """Sport: football (offside applies)
Pitch 105x68 m. You attack left to right. Coordinates in m, speeds in m/s.
YOU 53.0 11.1 +1.8 -3.6
OPTIONS
id target aim_x aim_y type dist_m
1 T1 77.5 15.0 ground 24.8
2 T3 75.4 18.2 ground 23.5
3 T6 71.9 42.2 driven 36.4
Choose the best option.
"""
REORDERED = TABLE.replace("id target aim_x aim_y type dist_m", "id aim_y dist_m target type aim_x").replace(
    "1 T1 77.5 15.0 ground 24.8", "1 15.0 24.8 T1 ground 77.5").replace(
    "2 T3 75.4 18.2 ground 23.5", "2 18.2 23.5 T3 ground 75.4").replace(
    "3 T6 71.9 42.2 driven 36.4", "3 42.2 36.4 T6 driven 71.9")
SUMMARY = TABLE.replace("id target aim_x aim_y type dist_m\n", "").replace(
    "1 T1 77.5 15.0 ground 24.8", "1 target=T1 aim=77.5,15.0 type=ground dist_m=24.8").replace(
    "2 T3 75.4 18.2 ground 23.5", "2 target=T3 aim=75.4,18.2 type=ground dist_m=23.5").replace(
    "3 T6 71.9 42.2 driven 36.4", "3 target=T6 aim=71.9,42.2 type=driven dist_m=36.4")
VC = [(1.6, 0.4), (1.8, 0.4), (1.5, 1.4)]
NAMES = ("gain", "cost")


def test_val_family_is_fresh():
    v5e.check_val_family()
    for bad in (("benefit", "x_y"), ("gain", "q"), ("pot", "q"), ("q", "stake_back")):
        with pytest.raises(AssertionError):
            v5e.check_val_family(bad)
    train = {c for f in v5d.TRAIN_FAMILIES for c in f}
    assert not set(v5e.VAL_FAMILY) & train


def test_v5d_positions_render_unchanged():
    for p in (TABLE, SUMMARY, REORDERED):
        for pos in ("end", "before_target", "after_target", "after_id"):
            assert v5e.render(p, VC, NAMES, position=pos, key="k") == v5d.render(p, VC, NAMES, position=pos, key="k")


def test_new_interior_positions():
    out = v5e.render(TABLE, VC, NAMES, position="between_aim")
    assert v5e.option_columns(out) == ["id", "target", "aim_x", "gain", "cost", "aim_y", "type", "dist_m"]
    assert "2 T3 75.4 1.8 0.4 18.2 ground 23.5" in out
    out = v5e.render(TABLE, VC, NAMES, position="before_dist")
    assert v5e.option_columns(out) == ["id", "target", "aim_x", "aim_y", "type", "gain", "cost", "dist_m"]
    assert "3 T6 71.9 42.2 driven 1.5 1.4 36.4" in out
    out = v5e.render(SUMMARY, VC, NAMES, position="before_dist")
    assert "1 target=T1 aim=77.5,15.0 type=ground gain=1.6 cost=0.4 dist_m=24.8" in out
    # a summary layout has no aim_x column: between_aim falls back to before_target
    assert v5e.render(SUMMARY, VC, NAMES, position="between_aim") == v5d.render(SUMMARY, VC, NAMES,
                                                                                 position="before_target")


def test_slots():
    at = lambda p, pos: v5e.slot(v5e.render(p, VC, NAMES, position=pos), NAMES)  # noqa: E731
    assert at(TABLE, "after_id") == ("id", "target")
    assert at(TABLE, "end") == ("dist_m", None)
    # before_target in a layout whose first column is target IS the after_id slot: not a training slot
    assert not v5e.train_slot_ok(v5e.render(TABLE, VC, NAMES, position="before_target"), NAMES)
    assert v5e.train_slot_ok(v5e.render(REORDERED, VC, NAMES, position="before_target"), NAMES)
    assert v5e.train_slot_ok(v5e.render(TABLE, VC, NAMES, position="after_target"), NAMES)
    assert v5e.train_slot_ok(v5e.render(TABLE, VC, NAMES, position="between_aim"), NAMES)
    bd = v5e.render(TABLE, VC, NAMES, position="before_dist")
    assert not v5e.train_slot_ok(bd, NAMES) and v5e.val_slot_ok(bd, NAMES, "before_dist")
    # after_target just before dist_m is a training slot, not the validation one
    td = TABLE.replace("type dist_m", "dist_m type").replace("ground 24.8", "24.8 ground").replace(
        "ground 23.5", "23.5 ground").replace("driven 36.4", "36.4 driven").replace(
        "id target aim_x aim_y", "id aim_x aim_y target")
    td = "\n".join(" ".join([f[0], f[2], f[3], f[1], *f[4:]]) if f and f[0] in "123" and len(f) == 6 else ln
                   for ln in td.splitlines() for f in [ln.split()]) + "\n"
    assert v5e.option_columns(td) == ["id", "aim_x", "aim_y", "target", "dist_m", "type"]
    ra = v5e.render(td, VC, NAMES, position="after_target")
    assert v5e.slot(ra, NAMES) == ("target", "dist_m") and v5e.train_slot_ok(ra, NAMES)
    ai = v5e.render(REORDERED, VC, NAMES, position="after_id")
    assert v5e.val_slot_ok(ai, NAMES, "after_id") and not v5e.train_slot_ok(ai, NAMES)


def _row():
    truth = [{"p": 0.55, "v": 1.6, "c": 0.4, "is_shot": False, "obstacle": "clear", "upside": "high:4",
              "downside": "loss", "target": "T1"},
             {"p": 0.80, "v": 0.6, "c": 2.4, "is_shot": False, "obstacle": "clear", "upside": "high:2",
              "downside": "loss", "target": "T3"},
             {"p": 0.35, "v": 2.9, "c": 0.2, "is_shot": False, "obstacle": "clear", "upside": "high:3",
              "downside": "loss", "target": "T6"}]  # fmt: skip
    for o in truth:
        o["ev"] = o["p"] * o["v"] - (1 - o["p"]) * o["c"]
    return {"id": "1953632:20552:m:1", "system": "s", "prompt": REORDERED, "truth": truth, "listed_ids": [],
            "layout": "reordered", "band": "hard"}  # fmt: skip


def test_permuted_pair_moves_the_winner():
    got = v5e.permuted_pair(_row(), hinted=False)
    if got is None:
        pytest.skip("no winner-moving permutation with the margin for this fixture")
    a, b = got
    assert a["meta"]["stakes"] == "honest" and b["meta"]["stakes"] == "permuted"
    assert a["best"] != b["best"]
    assert [round(o["p"], 6) for o in a["truth"]] == [round(o["p"], 6) for o in b["truth"]]
    assert sorted((o["v"], o["c"]) for o in a["truth"]) == sorted((o["v"], o["c"]) for o in b["truth"])
    assert a["position"] in v5e.TRAIN_POSITIONS and a["position"] not in v5e.VAL_POSITIONS
    assert not a["hint"] and not b["hint"]
    assert all(v5e.train_slot_ok(r["prompt"], r["columns"]) for r in got)
    assert tuple(a["columns"]) in v5d.TRAIN_FAMILIES
    assert v5e.permuted_pair(_row(), hinted=True)[0]["hint"]


def test_pick_large_flip_share_and_kind_order():
    def cand(i, kind, flips):
        return ((str(i), i), [{}, {"meta": {"twin_kind": kind, "flips": flips, "dp": 0.2}}], None)

    cands = [cand(i, "closing_speed", True) for i in range(10)] + \
        [cand(100 + i, "blocker_shift", False) for i in range(10)] + \
        [cand(200 + i, "closing_speed", False) for i in range(10)]  # fmt: skip
    got = v5e.pick_large(cands, 10, flip_share=0.3)
    assert sum(c[1][1]["meta"]["flips"] for c in got) == 3
    assert all(c[1][1]["meta"]["twin_kind"] == "blocker_shift" for c in got if not c[1][1]["meta"]["flips"])


def test_as_v5e_renames():
    r = {"id": "1:2:m:3:v5d:physical:1", "family": "physical"}
    assert v5e.as_v5e([r], "physical_large")[0] == {"id": "1:2:m:3:v5e:physical_large:1", "family": "physical_large"}
    assert v5b.scene_of("1:2:m:3:v5e:physical_large:1") == ("1", 2)


def test_rng_is_keyed():
    assert np.array_equal(v5e._rng("a", 1).random(3), v5e._rng("a", 1).random(3))

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
