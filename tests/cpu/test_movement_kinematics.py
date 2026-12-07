"""Kinematic guarantees of the scene futures: the reach fallback drifts only for the elapsed part of the reaction,
a player held at the pitch margin reports no velocity across it, and only a goalkeeper in his box contests a ball
above the outfield playable height."""

import numpy as np

from halo_sport.kscev import (
    BALL_TYPES,
    PITCH_X,
    EngineConstants,
    Scene,
    Team,
    evaluate_passes,
    in_own_box,
    place_paths,
)
from halo_sport.movement import DT, KNOTS, Contest, _drift_point, contest_players, plan_futures, prefetch
from halo_sport.scene_future import PITCH_MARGIN, ConstantVelocityFuture

CONSTS = EngineConstants()


def _team(pos, vel, gk=None) -> Team:
    return Team.build(np.asarray(pos, float), np.asarray(vel, float), gk=gk, consts=CONSTS)


def test_drift_point_moves_only_for_the_elapsed_time():
    team = _team([[50.0, 30.0]], [[6.0, 0.0]])
    assert CONSTS.reaction > 0.05
    for t in (0.05, 0.1, CONSTS.reaction, CONSTS.reaction + 0.5):
        p = _drift_point(team, np.array([0]), np.array([t]), CONSTS.reaction)[0]
        assert np.linalg.norm(p - team.pos[0]) <= 6.0 * t + 1e-9


def test_a_player_held_at_the_margin_reports_no_velocity_across_it():
    att = _team([[PITCH_X - 1.0, 30.0], [50.0, 30.0]], [[5.0, 1.0], [2.0, -1.0]])
    dfn = _team([[40.0, 20.0]], [[0.0, 0.0]])
    scene = ConstantVelocityFuture(Scene(att, dfn, 1)).at(2.0)
    assert scene.attackers.pos[0, 0] == PITCH_X + PITCH_MARGIN
    np.testing.assert_allclose(scene.attackers.vel[0], [0.0, 1.0])
    np.testing.assert_allclose(scene.attackers.vel[1], [2.0, -1.0])


def test_only_a_keeper_in_his_box_contests_a_ball_above_outfield_height():
    """A ball 2.4 m up passes over an outfielder and a keeper standing on it; only the keeper, in his box, plays it."""
    height = (CONSTS.playable_height + CONSTS.keeper_playable_height) / 2
    n = 41
    xs = np.linspace(80.0, 100.0, n)
    path = np.column_stack([xs, np.full(n, 34.0), np.full(n, height)])
    path[0, 2] = 0.0
    samples = np.arange(n)
    weights = np.full(n, 1.0 / n)
    dfn_pos = [[92.0, 34.0], [99.0, 34.0]]
    assert in_own_box(np.array([99.0]), np.array([34.0]))[0]
    att = _team([[80.0, 34.0], [100.0, 40.0]], [[0.0, 0.0], [0.0, 0.0]])
    for keeper in (None, 1):
        dfn = _team(dfn_pos, [[0.0, 0.0], [0.0, 0.0]], gk=keeper)
        got = contest_players(Scene(att, dfn, 0), path, samples, weights, 1, n - 1, CONSTS)
        defenders = {c.index for c in got if c.side == 1}
        assert 0 not in defenders
        assert (1 in defenders) == (keeper == 1)
    assert isinstance(got[0], Contest)


def test_a_reach_corrected_player_moves_at_the_velocity_of_his_corrected_positions():
    """A goal far out of reach is pulled back by the reach check; the stored velocity is the backward difference of
    the checked positions, not the rollout's."""
    consts = EngineConstants(reaction=0.0)
    att = Team.build([(40.0, 34.0)], [(0.0, 0.0)], consts=consts)
    dfn = Team.build([(70.0, 34.0)], [(0.0, 0.0)], consts=consts)
    scene = Scene(att, dfn, 0)
    goal = np.zeros((1, len(KNOTS), 2, 2))
    goal[..., 0, :] = (40.0, 34.0)
    goal[..., 1, :] = (70.0, 34.0)
    future = plan_futures(scene, goal, np.ones((1, len(KNOTS), 2)), np.zeros((1, 2), bool), consts)[0]
    t = 1.0
    future.track_pos[:, 0] += np.linspace(0.0, 1.0, len(future.track_pos))[:, None] * (60.0, 0.0)
    future.track_vel[:, 0] = (3.0, 0.0)
    prefetch([future], [[t - DT, t]])
    moved = future.at(t).attackers
    before = future.at(t - DT).attackers
    assert moved.pos[0, 0] < future.raw(t)[0][0, 0] - 1.0  # the reach check pulled him back
    assert abs(moved.vel[0, 0] - 3.0) > 0.5
    np.testing.assert_allclose(moved.vel[0], (moved.pos[0] - before.pos[0]) / DT, atol=1e-6)


def test_contest_players_count_interceptions_not_loose_ball_mass():
    """A defender 11 m behind the receiver almost never intercepts; the loose-ball and miscontrol mass at the arrival
    does not make him a contest player, while one 7 m behind with a real interception chance is one."""
    consts = EngineConstants(reaction=0.0)
    ball = BALL_TYPES["ground"]
    found = {}
    for gap in (7.0, 11.0):
        att = Team.build([(30.0, 34.0), (55.0, 34.0)], consts=consts)
        dfn = Team.build([(55.0 + gap, 36.0), (100.0, 34.0)], gk=1, consts=consts)
        scene = Scene(att, dfn, 0)
        placed = place_paths(ball.name, np.array([4]), scene.ball, np.array([55.0, 34.0]), consts)
        out = evaluate_passes(scene, placed, np.array([ball.control]), consts)
        contest = contest_players(
            scene, placed.pos[0], out.samples, out.intercept[0], int(out.receiver[0]), int(out.arrival[0]), consts
        )
        found[gap] = {(c.side, c.index) for c in contest}
    assert (1, 0) in found[7.0]
    assert (1, 0) not in found[11.0]
