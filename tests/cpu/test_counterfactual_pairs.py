"""Counterfactual intervention pairs of the decision generator (PRD §6.2): one shown change of the true frame,
relabelled with the same seed, kept in the base's split."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from halo_sport import generate_dataset as gd
from halo_sport import tracking_data as td
from halo_sport.decision import LAYOUTS, PerceptionConstants, render_layout

CONSTS = PerceptionConstants(key_samples=4)
needs_data = pytest.mark.skipif(not td.IDSSE.exists() or not td.SKILLCORNER.exists(),
                                reason="tracking data not available")  # fmt: skip


def test_off_lane_is_the_vector_from_the_segment():
    a, b = np.array([0.0, 0.0]), np.array([10.0, 0.0])
    assert np.allclose(gd._off_lane(np.array([5.0, 3.0]), a, b), [0.0, 3.0])
    assert np.allclose(gd._off_lane(np.array([12.0, 1.0]), a, b), [2.0, 1.0])


@pytest.fixture(scope="module")
def pairs():
    found = gd.moments(gd.CALIBRATION)
    out = []
    for k in np.random.default_rng(9).choice(len(found), 300, replace=False):
        m = found[int(k)]
        if len(out) % 2:
            m = replace(m, mirrored=True)
        d = gd.label(m, int(k), CONSTS)
        if not gd.keep(d):
            continue
        twin = gd.counterfactual(d, int(k), CONSTS, np.random.default_rng(int(k)))
        if twin is not None:
            out.append((d, twin, int(k)))
        if len(out) == 4:
            break
    assert len(out) == 4
    return out


@needs_data
def test_twin_changes_only_one_shown_fact(pairs):
    for d, twin, seed in pairs:
        t = twin.decision
        assert gd.keep(t)
        assert gd.only_shown_change(d, t, twin.player)
        assert [k.ev for k in d.keys] != [k.ev for k in t.keys]
        a = render_layout(d.perception, d.prompt_options, d.ids, "compact", d.offside).splitlines()
        b = render_layout(t.perception, t.prompt_options, t.ids, "compact", t.offside).splitlines()
        assert len(a) == len(b)
        differs = [i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
        if twin.player is None:
            assert differs == [0]  # the sport line: the offside rule
        else:
            name = next(n for n, p in d.ids.items() if (p.team, p.index) == twin.player)
            assert len(differs) == 1 and a[differs[0]].startswith(name + " ")


@needs_data
def test_a_hidden_change_is_not_a_valid_twin(pairs):
    d, twin, _ = pairs[0]
    players = list(twin.decision.perception.players)
    other = next(i for i, p in enumerate(players) if (p.team, p.index) != twin.player)
    players[other] = replace(players[other], x=players[other].x + 1.0)
    broken = replace(twin.decision, perception=replace(twin.decision.perception, players=tuple(players)))
    assert not gd.only_shown_change(d, broken, twin.player)


@needs_data
def test_pair_rows_share_the_split_with_base_and_mirror(pairs):
    for d, twin, seed in pairs:
        layout = LAYOUTS[seed % len(LAYOUTS)]
        rows = [gd.render_row(d, layout, seed), gd.render_row(twin.decision, layout, seed)]
        gd.pair_rows(rows, twin)
        base, other = rows
        assert base["pair_id"] == other["pair_id"] and base["id"] != other["id"]
        assert base["group"] == other["group"] == f"{d.moment.match}:{d.moment.frame}"  # the mirror's group too
        assert (base["pair_role"], other["pair_role"]) == ("base", "twin")
        assert other["choice_flips"] == twin.flips

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
