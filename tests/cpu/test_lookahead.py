"""The lookahead value of PRD §6.1: gross units, never negative, and the hold option keeps ``V`` when nothing is
better."""

import numpy as np
import pytest

from halo_sport.kscev import EngineConstants, OptionLabel, Scene, Team
from halo_sport.lookahead import LookaheadPolicy, look_value, receiver_options


def test_v_look_is_never_negative_on_1000_decisions():
    rng = np.random.default_rng(0)
    for _ in range(1000):
        policy = LookaheadPolicy(float(rng.uniform(0.3, 20.0)), float(rng.uniform(-5.0, 5.0)))
        n = int(rng.integers(0, 11))
        labels = [
            OptionLabel(float(p), float(v), float(c), 0.0, False)
            for p, v, c in zip(rng.uniform(0, 1, n), rng.uniform(0, 95, n), rng.uniform(0, 95, n), strict=True)
        ]
        value = look_value(labels, float(rng.uniform(0, 95)), policy)
        assert 0.0 <= value <= 95.0


def test_v_look_is_a_weighted_mean_of_hold_and_the_options():
    policy = LookaheadPolicy(1.0, 0.0)
    assert look_value([], 12.0, policy) == pytest.approx(12.0)
    better = look_value([OptionLabel(0.9, 60.0, 5.0, 0.0, False)], 12.0, policy)
    assert 12.0 < better < 54.0 + 1e-9


def test_receiver_options_cover_every_teammate_and_the_shot_near_goal():
    consts = EngineConstants()
    att = Team.build([(80.0, 34.0), (90.0, 30.0), (60.0, 20.0), (30.0, 60.0)], consts=consts)
    dfn = Team.build([(95.0, 34.0), (104.0, 34.0)], gk=1, consts=consts)
    options, who = receiver_options(Scene(att, dfn, 0))
    assert who == [1, 2, 3, -2]
    assert [o.ball_type for o in options] == ["ground", "ground", "lofted:long", "shot:placed"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
