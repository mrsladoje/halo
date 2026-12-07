"""The PRD shot check: the likelihood, the penalty rule and the distance bands on hand-built inputs, and the sanity
curve of the fitted shot model."""

import math
from dataclasses import replace

import numpy as np
import pytest

from halo_sport import fit_shots as fs
from halo_sport.kscev import GOAL_Y, PITCH_X, Engine, Option, Scene, Team, load_fitted_constants


def _shot(outcome: str, goal: bool) -> fs.RealShot:
    return fs.RealShot("idsse", "m", 0, 0, 1, goal, outcome, False, math.nan)


def test_the_likelihood_reads_the_outcome_where_the_event_file_gives_it():
    probs = np.array([[0.2, 0.3, 0.1, 0.4], [0.2, 0.3, 0.1, 0.4]])
    known = [_shot("saved", False), _shot("off", False)]
    assert fs.shot_nll(probs, known) == pytest.approx(-(math.log(0.3) + math.log(0.4)) / 2)
    unknown = [_shot("unknown", True), _shot("unknown", False)]
    assert fs.shot_nll(probs, unknown) == pytest.approx(-(math.log(0.2) + math.log(0.8)) / 2)


def test_a_penalty_is_a_shot_from_the_spot_with_nobody_near():
    def scene(shooter, others):
        return Scene(Team.build([shooter, *others]), Team.build([(20.0, 60.0), (PITCH_X - 0.5, GOAL_Y)], gk=1), 0)

    spot = fs.PENALTY_SPOT
    assert fs.is_penalty(scene(spot, [(PITCH_X - 25.0, GOAL_Y)]))
    assert not fs.is_penalty(scene(spot, [(spot[0] - 3.0, GOAL_Y)]))
    assert not fs.is_penalty(scene((spot[0] - 3.0, GOAL_Y), [(PITCH_X - 25.0, GOAL_Y)]))


def test_band_table_counts_each_shot_once():
    dist = np.array([5.0, 8.0, 11.9, 30.0])
    rows = fs.band_table(np.array([0.5, 0.2, 0.1, 0.01]), np.array([1.0, 0.0, 1.0, 0.0]), dist)
    assert [r["n"] for r in rows] == [1, 2, 0, 0, 0, 1]
    assert rows[1]["goal_rate"] == pytest.approx(0.5) and rows[1]["mean_p"] == pytest.approx(0.15)
    assert rows[2]["goal_rate"] is None


def test_the_fitted_shot_model_falls_smoothly_with_distance():
    """Central, unblocked shots against a set keeper: ``P`` falls with distance and is never 0 (PRD sanity bounds:
    above 0.30 from 8 m, below 0.10 from 30 m); the share of the spread off target rises."""
    consts = load_fitted_constants()
    for ball in fs.SHOT_TYPES:
        rows = [r[ball] for r in fs.sanity_curve(consts)]
        p = np.array([r["p"] for r in rows])
        geometric = np.array([r["spread_off_target"] for r in rows])
        assert np.all(np.diff(p) < 0) and p[-1] > fs.SANITY_MIN_P
        assert p[0] > 0.30 and p[-1] < 0.10
        assert np.all(np.diff(geometric) > 0)


@pytest.mark.parametrize("ball", fs.SHOT_TYPES)
def test_the_untouched_miss_is_what_the_keeper_leaves_of_the_spread_off_target(ball):
    """The untouched miss is the spread off target less what the keeper and blockers touch: never more than the
    spread off target, and less when a keeper stands in the goal (raw shares, before the calibration map)."""
    engine = Engine(replace(load_fitted_constants(), shot_p_map=(1.0, 1.0, 0.0)))
    for d in fs.SANITY_DISTANCES:
        shooter = Team.build([(PITCH_X - d, GOAL_Y), (20.0, 10.0)])
        keeper = Team.build([(20.0, 60.0), (PITCH_X - 1.0, GOAL_Y)], gk=1)
        label = engine.label_option(Scene(shooter, keeper, 0), Option(ball))
        assert 0.0 < label.fail_modes["off_target"] < label.spread_off_target
