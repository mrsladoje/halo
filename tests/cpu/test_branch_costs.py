"""Branch costs of the event trees (PRD §6.1, Value and cost): opponent possession, restarts, loose-ball races."""

from dataclasses import dataclass, replace

import numpy as np
import pytest

from halo_sport.branch_costs import (
    Race,
    RaceExit,
    clearance_cost,
    corner_cost,
    cost_opp,
    goal_kick_cost,
    race_outcome_cost,
    throw_in_cost,
)
from halo_sport.kscev import (
    PITCH_X,
    EngineConstants,
    Scene,
    ShotOutcomes,
    Team,
    ValueModel,
    turnover_costs,
    xt_at,
    xt_opp_at,
)
from halo_sport.scene_future import FrameFuture

CONSTS = EngineConstants(shot_outcomes=ShotOutcomes(corner_goal_rate=0.04))
MODEL = ValueModel()


def _scene(forward_x: float = 70.0) -> Scene:
    att = Team.build([(40.0, 34.0), (forward_x, 30.0), (forward_x, 40.0), (5.0, 34.0)], gk=3)
    dfn = Team.build([(60.0, 34.0), (100.0, 34.0)], gk=1)
    return Scene(att, dfn, 0)


@dataclass(frozen=True)
class StepFuture:
    """The first scene before ``switch`` seconds, the second after it."""

    before: Scene
    after: Scene
    switch: float

    def at(self, t: float) -> Scene:
        return self.before if t < self.switch else self.after


def test_cost_opp_matches_turnover_costs_on_the_frame():
    scene = _scene()
    pts = np.array([[30.0, 34.0], [50.0, 20.0]])
    got = cost_opp(FrameFuture(scene), pts, np.array([0.5, 1.5]), CONSTS, MODEL)
    np.testing.assert_allclose(got, turnover_costs(scene, pts, CONSTS, MODEL))


def test_cost_opp_reads_each_point_at_its_own_time():
    # Two forwards far upfield are out of position for a loss at x = 30; once they are back, they are not.
    future = StepFuture(_scene(forward_x=95.0), _scene(forward_x=25.0), switch=1.0)
    pts = np.array([[30.0, 34.0], [30.0, 34.0]])
    early, late = cost_opp(future, pts, np.array([0.5, 2.0]), CONSTS, MODEL)
    assert early > late
    assert late == pytest.approx(turnover_costs(future.after, pts[:1], CONSTS, MODEL)[0])


def test_restart_costs():
    assert goal_kick_cost(MODEL) == pytest.approx(100 * xt_opp_at(MODEL.xt, PITCH_X - 5.5, 34.0))
    assert goal_kick_cost(MODEL, (100.0, 30.0)) == pytest.approx(100 * xt_opp_at(MODEL.xt, 100.0, 30.0))
    assert corner_cost(CONSTS) == pytest.approx(-4.0)
    future = FrameFuture(_scene())
    ours = throw_in_cost(future, (60.0, 68.0), 1.0, True, CONSTS, MODEL)
    theirs = throw_in_cost(future, (60.0, 68.0), 1.0, False, CONSTS, MODEL)
    assert ours == pytest.approx(-100 * xt_at(MODEL.xt, 60.0, 68.0))
    assert theirs == pytest.approx(turnover_costs(future.scene, np.array([[60.0, 68.0]]), CONSTS, MODEL)[0])
    assert ours < 0 < theirs


def _race(ours, theirs, exits=(), shot_p=None) -> Race:
    pts = np.array([[90.0, 34.0], [80.0, 20.0]])
    return Race(FrameFuture(_scene()), pts, np.array([0.6, 1.2]), np.array(ours), np.array(theirs), exits, shot_p)


def test_race_pass_outcomes_are_the_mass_weighted_mean():
    gain = 100 * xt_at(MODEL.xt, 90.0, 34.0)
    assert race_outcome_cost(_race([1.0, 0.0], [0.0, 0.0]), "pass", CONSTS, MODEL) == pytest.approx(-gain)
    lost = cost_opp(FrameFuture(_scene()), np.array([[80.0, 20.0]]), np.array([1.2]), CONSTS, MODEL)[0]
    assert race_outcome_cost(_race([0.0, 0.0], [0.0, 0.5]), "pass", CONSTS, MODEL) == pytest.approx(lost)
    mixed = race_outcome_cost(_race([0.3, 0.0], [0.0, 0.1]), "pass", CONSTS, MODEL)
    assert mixed == pytest.approx((0.3 * -gain + 0.1 * lost) / 0.4)


def test_a_recovered_ball_costs_less_than_a_lost_one():
    assert race_outcome_cost(_race([0.8, 0.0], [0.0, 0.2]), "pass", CONSTS, MODEL) < race_outcome_cost(
        _race([0.2, 0.0], [0.0, 0.8]), "pass", CONSTS, MODEL
    )


def test_race_shot_takes_the_better_of_a_shot_and_xt():
    xt = 100 * xt_at(MODEL.xt, 90.0, 34.0)
    high = race_outcome_cost(_race([1.0, 0.0], [0.0, 0.0], shot_p=np.array([0.9, 0.0])), "shot", CONSTS, MODEL)
    low = race_outcome_cost(_race([1.0, 0.0], [0.0, 0.0], shot_p=np.array([0.0, 0.0])), "shot", CONSTS, MODEL)
    assert high == pytest.approx(-90.0)
    assert low == pytest.approx(-xt)


def test_a_ball_deflected_over_the_goal_line_by_a_defender_gives_a_corner():
    corner = RaceExit("goal", (PITCH_X, 50.0), 1.0, 1.0, last_touch_ours=False)
    goal_kick = replace(corner, last_touch_ours=True)
    assert race_outcome_cost(_race([0.0, 0.0], [0.0, 0.0], (corner,)), "pass", CONSTS, MODEL) == pytest.approx(-4.0)
    assert race_outcome_cost(_race([0.0, 0.0], [0.0, 0.0], (goal_kick,)), "pass", CONSTS, MODEL) == pytest.approx(
        goal_kick_cost(MODEL)
    )
    own = RaceExit("own_goal", (0.0, 50.0), 1.0, 1.0, last_touch_ours=True)
    assert race_outcome_cost(_race([0.0, 0.0], [0.0, 0.0], (own,)), "pass", CONSTS, MODEL) == pytest.approx(4.0)


def test_side_line_exit_gives_the_throw_in_to_the_other_team():
    out = RaceExit("side", (60.0, 68.0), 1.0, 1.0, last_touch_ours=False)
    got = race_outcome_cost(_race([0.0, 0.0], [0.0, 0.0], (out,)), "pass", CONSTS, MODEL)
    assert got == pytest.approx(-100 * xt_at(MODEL.xt, 60.0, 68.0))


def test_a_clearance_goes_over_the_nearest_line_the_defender_can_reach():
    future = FrameFuture(_scene())
    # Near his own goal line he clears for our corner; in midfield, out over the nearer side line for our throw-in.
    assert clearance_cost(future, (102.0, 20.0), 1.0, CONSTS, MODEL) == pytest.approx(-4.0)
    got = clearance_cost(future, (60.0, 10.0), 1.0, CONSTS, MODEL)
    assert got == pytest.approx(-100 * xt_at(MODEL.xt, 60.0, 0.0))
    got = clearance_cost(future, (60.0, 60.0), 1.0, CONSTS, MODEL)
    assert got == pytest.approx(-100 * xt_at(MODEL.xt, 60.0, 68.0))


def test_race_rejects_bad_input():
    with pytest.raises(ValueError, match="kind"):
        race_outcome_cost(_race([1.0, 0.0], [0.0, 0.0]), "cross", CONSTS, MODEL)
    with pytest.raises(ValueError, match="shot_p"):
        race_outcome_cost(_race([1.0, 0.0], [0.0, 0.0]), "shot", CONSTS, MODEL)
    with pytest.raises(ValueError, match="no mass"):
        race_outcome_cost(_race([0.0, 0.0], [0.0, 0.0]), "pass", CONSTS, MODEL)
    bad = RaceExit("roof", (50.0, 34.0), 1.0, 1.0, False)
    with pytest.raises(ValueError, match="line"):
        race_outcome_cost(_race([0.0, 0.0], [0.0, 0.0], (bad,)), "pass", CONSTS, MODEL)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


def test_cost_opp_batches_one_scene_bit_equal_to_one_point_at_a_time():
    scene = _scene(forward_x=90.0)
    rng = np.random.default_rng(3)
    pts = rng.uniform((5.0, 5.0), (100.0, 63.0), (40, 2))
    times = rng.choice([0.3, 0.6, 0.9, 1.2, 1.5], 40)
    got = cost_opp(FrameFuture(scene), pts, times, CONSTS, MODEL)
    one = np.array([turnover_costs(scene, p[None], CONSTS, MODEL)[0] for p in pts])
    np.testing.assert_array_equal(got, one)
