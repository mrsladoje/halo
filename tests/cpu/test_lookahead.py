"""The lookahead value of PRD §6.1: gross units, never negative, and the hold option keeps ``V`` when nothing is
better."""

import json

import numpy as np
import pytest

from halo_sport import gate1a_movement as gm
from halo_sport.kscev import EngineConstants, OptionLabel, Scene, Team
from halo_sport.lookahead import (
    SHOT,
    SPACE,
    LookaheadPolicy,
    development_rows,
    fit_policy,
    look_value,
    real_choice,
    receiver_options,
)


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


def test_receiver_options_follow_the_generator_rules():
    consts = EngineConstants()
    att = Team.build(
        [(80.0, 34.0), (90.0, 30.0), (60.0, 20.0), (30.0, 60.0)], [(0, 0), (4.0, 0.0), (0, 0), (0, 0)], consts=consts
    )
    dfn = Team.build([(95.0, 34.0), (104.0, 34.0)], gk=1, consts=consts)
    options, who = receiver_options(Scene(att, dfn, 0))
    # At each teammate, ahead of the running one, the open box from the attacking third, and the shot.
    assert who == [1, 1, 2, 3, SPACE, SHOT]
    assert options[0].aim == (90.0, 30.0) and options[1].aim[0] > 90.0
    assert [o.ball_type for o in options] == ["ground", "ground", "ground", "lofted:long", "ground", "shot:placed"]
    far = Team.build([(40.0, 34.0), (50.0, 30.0)], consts=consts)
    _, who_far = receiver_options(Scene(far, dfn, 0))
    assert who_far == [1]


def test_an_action_no_option_offers_is_unavailable_never_a_hold():
    who, feasible = [1, 1, 2, SHOT], [0, 1, 2]  # the shot is not feasible
    assert real_choice(-1, None, who, feasible) == ("hold", [])
    assert real_choice(1, 1, who, feasible) == ("option", [0, 1])
    assert real_choice(-2, None, who, feasible) == ("unavailable", [])  # a recorded shot with no shot on offer
    assert real_choice(4, 7, who, feasible) == ("unavailable", [])


def test_the_policy_fit_leaves_unavailable_actions_out():
    rows = [{"v": 10.0, "pv": [30.0], "choice": "option", "choice_options": [0]}] * 20
    unavailable = [{"v": 10.0, "pv": [30.0], "choice": "unavailable", "choice_options": []}] * 200
    policy, _ = fit_policy(rows + unavailable)
    assert policy.weights(np.array([30.0]), 10.0)[0] > 0.9  # 200 unavailable rows did not count as holds


def test_policy_rejects_a_zero_temperature_and_non_finite_values():
    with pytest.raises(ValueError):
        LookaheadPolicy(0.0, 0.0)
    with pytest.raises(ValueError):
        LookaheadPolicy(float("nan"), 0.0)
    with pytest.raises(ValueError):
        LookaheadPolicy(1.0, 0.0).weights(np.array([np.inf]), 10.0)


def test_check_9_reads_the_report_the_lookahead_writes(tmp_path):
    rng = np.random.default_rng(3)
    y = rng.random(600) < 0.3
    v = rng.random(600)
    report = {"temperature": 1.0, "development": development_rows(v, v + y * 0.5, y, np.arange(600) % 3)}
    (tmp_path / "lookahead.json").write_text(json.dumps(report))
    assert gm.run_lookahead(tmp_path / "lookahead.json").state == "pass"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
