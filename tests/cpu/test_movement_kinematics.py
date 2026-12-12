"""Kinematic guarantees of the scene futures: the reach fallback drifts only for the elapsed part of the reaction,
a player held at the pitch margin reports no velocity across it, and only a goalkeeper in his box contests a ball
above the outfield playable height."""

import numpy as np
import pytest

from halo_sport import movement as mv
from halo_sport.kscev import (
    BALL_TYPES,
    PITCH_X,
    SAMPLE_TIMES,
    EngineConstants,
    Scene,
    Team,
    evaluate_passes,
    in_own_box,
    place_paths,
    reach_time,
)
from halo_sport.movement import (
    DT,
    KNOTS,
    OBS_NOISE,
    SIGMA_POINTS,
    Contest,
    _drift_point,
    contest_players,
    plan_futures,
    prefetch,
)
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
    """A goal far out of reach is pulled back by the reach check; the stored velocity is the causal backward
    displacement of the checked positions over ``VEL_WINDOW_S``, not the rollout's."""
    consts = EngineConstants(reaction=0.0)
    att = Team.build([(40.0, 34.0)], [(0.0, 0.0)], consts=consts)
    dfn = Team.build([(70.0, 34.0)], [(0.0, 0.0)], consts=consts)
    scene = Scene(att, dfn, 0)
    goal = np.zeros((1, len(KNOTS), 2, 2))
    goal[..., 0, :] = (40.0, 34.0)
    goal[..., 1, :] = (70.0, 34.0)
    future = plan_futures(scene, goal, np.ones((1, len(KNOTS), 2)), np.zeros((1, 2), bool), consts)[0]
    t, w = 1.0, mv.VEL_WINDOW_S
    future.track_pos[:, 0] += np.linspace(0.0, 1.0, len(future.track_pos))[:, None] * (60.0, 0.0)
    future.track_vel[:, 0] = (3.0, 0.0)
    prefetch([future], [[t - w, t]])
    moved = future.at(t).attackers
    assert moved.pos[0, 0] < future.raw(t)[0][0, 0] - 1.0  # the reach check pulled him back
    assert abs(moved.vel[0, 0] - 3.0) > 0.5
    span = future.at(t).attackers.pos[0] - future.at(t - w).attackers.pos[0]
    np.testing.assert_allclose(moved.vel[0], span / w, atol=1e-6)


def _contest(defenders, ball_name: str, weights: str = "intercept"):
    consts = EngineConstants(reaction=0.0)
    att = Team.build([(30.0, 34.0), (55.0, 34.0)], consts=consts)
    dfn = Team.build(defenders, gk=len(defenders) - 1, consts=consts)
    scene = Scene(att, dfn, 0)
    ball = BALL_TYPES[ball_name]
    placed = place_paths(ball.name, np.array([4]), scene.ball, np.array([55.0, 34.0]), consts)
    out = evaluate_passes(scene, placed, np.array([ball.control]), consts)
    contest = contest_players(
        scene, placed.pos[0], out.samples, getattr(out, weights)[0], int(out.receiver[0]), int(out.arrival[0]), consts
    )
    return {(c.side, c.index) for c in contest}, out


def test_contest_players_split_the_interception_mass_not_the_loose_ball_mass():
    """A defender in the lane takes the interceptions; one 8 m behind the receiver only collects the loose-ball and
    miscontrol mass at the arrival, which the normalized failure weights would hand him. He reaches no path point
    before the ball, so he does not chase under either weights."""
    lane_and_far = [(43.0, 38.0), (63.0, 36.0), (100.0, 34.0)]
    found, _ = _contest(lane_and_far, "driven")
    assert (1, 0) in found and (1, 1) not in found
    assert (1, 1) not in _contest(lane_and_far, "driven", "fail_weights")[0]


def test_a_lone_late_defender_does_not_chase():
    """A lone defender holds the whole (small) interception share but reaches no path point before the ball."""
    found, out = _contest([(66.0, 36.0), (100.0, 34.0)], "ground")
    assert out.intercept[0].sum() < 0.1
    assert (1, 0) not in found


def test_no_defender_targets_a_point_the_ball_has_passed():
    """Every chasing defender reaches his point before the ball does, and stops chasing when the ball gets there."""
    rng = np.random.default_rng(4)
    consts = EngineConstants(reaction=0.0)
    chased = 0
    for _ in range(40):
        att = Team.build(rng.uniform((20, 10), (85, 58), (4, 2)), rng.normal(0, 2, (4, 2)), consts=consts)
        dfn = Team.build(rng.uniform((20, 10), (85, 58), (5, 2)), rng.normal(0, 2, (5, 2)), consts=consts)
        scene = Scene(att, dfn, 0)
        ball = BALL_TYPES[("ground", "driven", "lofted:chip", "lofted:long")[int(rng.integers(4))]]
        aim = att.pos[1 + int(rng.integers(3))]
        placed = place_paths(ball.name, np.array([4]), scene.ball, aim, consts)
        out = evaluate_passes(scene, placed, np.array([ball.control]), consts)
        if out.receiver[0] < 0:
            continue
        contest = contest_players(
            scene, placed.pos[0], out.samples, out.intercept[0], int(out.receiver[0]), int(out.arrival[0]), consts
        )
        t_arrival = float(SAMPLE_TIMES[out.arrival[0]])
        for c in contest:
            assert c.until <= t_arrival + 1e-9
            if c.side == 1:
                chased += 1
                t_reach = reach_time(dfn, np.array([c.point]), consts.reaction)[c.index, 0]
                assert t_reach <= c.until + 1e-9
    assert chased >= 5


def test_a_chaser_follows_his_own_intent_once_the_ball_has_passed_his_point():
    consts = EngineConstants(reaction=0.0)
    scene = Scene(_team([[40.0, 34.0]], [[0.0, 0.0]]), _team([[50.0, 40.0]], [[0.0, 0.0]]), 0)
    goal = np.zeros((1, len(KNOTS), 2, 2))
    goal[..., 0, :] = (40.0, 34.0)
    goal[..., 1, :] = (50.0, 60.0)  # his own intent: 20 m away from the chase point's side
    args = (scene, goal, np.ones((1, len(KNOTS), 2)), np.array([[False, True]]), consts, 4.0)
    point = np.array([[[0.0, 0.0], [50.0, 36.0]]])
    stays = plan_futures(*args, point, np.array([[0.0, np.inf]]))[0]
    leaves = plan_futures(*args, point, np.array([[0.0, 1.0]]))[0]
    np.testing.assert_allclose(stays.raw(3.0)[0][1], (50.0, 36.0), atol=1e-6)  # without an end he parks on it
    np.testing.assert_allclose(leaves.raw(0.9)[0][1], stays.raw(0.9)[0][1])  # the same chase up to the end
    assert leaves.raw(3.0)[0][1, 1] > 40.0  # then he heads for his own goal


def test_the_covariance_holds_the_sigma_points_at_the_pitch_limit():
    """Every sigma-point rollout leaves the pitch across the touchline; all are held at the margin, so the reported
    spread across that line is only the tracking noise."""
    consts = EngineConstants(reaction=0.0)
    att = Team.build([(50.0, 1.0)], [(0.0, -6.0)], consts=consts)
    dfn = Team.build([(70.0, 34.0)], [(0.0, 0.0)], consts=consts)
    scene = Scene(att, dfn, 0)
    goal = np.zeros((1, len(KNOTS), 2, 2))
    goal[..., 0, :] = (50.0, 1.0)
    goal[..., 1, :] = (70.0, 34.0)
    future = plan_futures(scene, goal, np.ones((1, len(KNOTS), 2)), np.zeros((1, 2), bool), consts)[0]
    tracks = np.repeat(future.track_pos[None, None], len(SIGMA_POINTS), axis=1)
    out = np.array([-6.0, -9.0, -4.0, -12.0, -7.0])  # y of each sigma point at every step after the start
    tracks[0, :, 1:, 0, 1] = out[:, None]
    future.track_pos = tracks[0, 0]
    future.mixture = (tracks, np.ones(1))
    cov = future.covariance(1.0)
    assert future.at(1.0).attackers.pos[0, 1] == -PITCH_MARGIN
    np.testing.assert_allclose(cov[0, 1, 1], OBS_NOISE**2, atol=1e-9)


def _moving_scene(consts):
    rng = np.random.default_rng(4)
    att = Team.build(rng.uniform((20, 10), (90, 58), (6, 2)), rng.normal(0, 4, (6, 2)), consts=consts)
    dfn = Team.build(rng.uniform((20, 10), (90, 58), (6, 2)), rng.normal(0, 4, (6, 2)), consts=consts)
    return Scene(att, dfn, 0)


def _far_goals(scene):
    goal = np.zeros((1, len(KNOTS), 12, 2))
    goal[...] = np.concatenate([scene.attackers.pos, scene.defenders.pos]) + (40.0, 0.0)
    return goal


def test_prefetch_checks_futures_with_different_reactions_apart():
    """Batching two futures of one scene with reactions 0 s and 0.5 s gives each the result it gets alone."""
    times = [[0.3, 1.0, 2.0]]
    out = {}
    for together in (False, True):
        made = []
        for reaction in (0.0, 0.5):
            consts = EngineConstants(reaction=reaction)
            scene = made[0][0].scene if made else _moving_scene(consts)
            made.append(plan_futures(scene, _far_goals(scene), np.ones((1, len(KNOTS), 12)), np.zeros((1, 12), bool),
                                     consts))  # fmt: skip
        futures = [m[0] for m in made]
        if together:
            prefetch(futures, times * 2)
        else:
            for f in futures:
                prefetch([f], times)
        out[together] = [
            np.concatenate([f.at(t).attackers.pos, f.at(t).defenders.pos]) for f in futures for t in (1.0, 2.0)
        ]
    for a, b in zip(out[False], out[True], strict=True):
        np.testing.assert_array_equal(a, b)


def test_a_future_extends_its_rollout_from_its_last_state(monkeypatch):
    consts = EngineConstants(reaction=0.3)
    scene = _moving_scene(consts)
    args = (scene, _far_goals(scene), np.full((1, len(KNOTS), 12), 0.7), np.zeros((1, 12), bool), consts)
    short = plan_futures(*args, t_max=1.0)[0]
    full = plan_futures(*args, t_max=3.5)[0]
    starts = []
    real = mv.closed_rollout
    monkeypatch.setattr(mv, "closed_rollout", lambda *a, **k: starts.append(k.get("start", 0)) or real(*a, **k))
    for t in (1.7, 2.4, 3.5):
        np.testing.assert_array_equal(short.raw(t)[0], full.raw(t)[0])
        np.testing.assert_array_equal(short.raw(t)[1], full.raw(t)[1])
    assert starts == [21, 35, 49]  # a 1.0 s plan holds 21 steps; each call extends from the last one


def test_the_reported_velocity_spans_a_brief_stop_in_the_track():
    """A jogger whose rolled-out track pauses for 0.2 s (as the kinematics brake at a knot goal): Ŝ(t) reports his
    causal backward displacement over ``VEL_WINDOW_S``, so the pause does not show as a stop."""
    consts = EngineConstants(reaction=0.0)
    scene = Scene(_team([[40.0, 34.0]], [[2.0, 0.0]]), _team([[80.0, 20.0]], [[0.0, 0.0]]), 0)
    goal = np.zeros((1, len(KNOTS), 2, 2))
    goal[0, :, 0] = (48.0, 34.0)
    goal[0, :, 1] = (80.0, 20.0)
    future = plan_futures(scene, goal, np.ones((1, len(KNOTS), 2)), np.zeros((1, 2), bool), consts, 4.0)[0]
    t_track = np.arange(len(future.track_pos)) * DT
    x = 40.0 + 2.0 * (t_track - np.clip(t_track - 1.0, 0.0, 0.2))  # 2 m/s, paused from 1.0 s to 1.2 s
    future.track_pos[:, 0] = np.column_stack([x, np.full(len(x), 34.0)])
    future.track_vel[:, 0] = np.column_stack([np.gradient(x, DT), np.zeros(len(x))])
    future.track_vel[(t_track > 1.0 + 1e-9) & (t_track < 1.2 - 1e-9), 0] = 0.0
    w = mv.VEL_WINDOW_S
    for t in (0.8, 1.05, 1.1, 1.15, 1.4):
        got = future.at(t).attackers
        np.testing.assert_allclose(got.pos[0], future.raw(t)[0][0])  # the reach check leaves him alone
        want = (future.raw(t)[0][0] - future.raw(t - w)[0][0]) / w
        np.testing.assert_allclose(got.vel[0], want, atol=1e-9)
    assert np.linalg.norm(future.raw(1.1)[1][0]) == 0.0
    np.testing.assert_allclose(future.at(1.1).attackers.vel[0], (1.2, 0.0), atol=1e-9)  # 0.3 m in 0.25 s


def test_velocity_at_horizon_does_not_extend_past_horizon():
    """Reading Ŝ(HORIZON_END) uses the backward window [3.75, 4.0] and never extends the rollout past 4.0 s."""
    consts = EngineConstants(reaction=0.0)
    scene = Scene(_team([[40.0, 34.0]], [[2.0, 0.0]]), _team([[80.0, 20.0]], [[0.0, 0.0]]), 0)
    goal = np.zeros((1, len(KNOTS), 2, 2))
    goal[0, :, 0] = (50.0, 34.0)
    goal[0, :, 1] = (80.0, 20.0)
    future = plan_futures(scene, goal, np.ones((1, len(KNOTS), 2)), np.zeros((1, 2), bool), consts, mv.HORIZON_END)[0]
    n_before = len(future.track_pos)
    got = future.at(mv.HORIZON_END).attackers
    assert len(future.track_pos) == n_before  # no extension past HORIZON_END
    want = (future.at(mv.HORIZON_END).attackers.pos[0] - future.at(mv.HORIZON_END - mv.VEL_WINDOW_S).attackers.pos[0]) / mv.VEL_WINDOW_S
    np.testing.assert_allclose(got.vel[0], want, atol=1e-9)


def test_contest_players_catches_between_sample_interception():
    """A 25 m/s pass crosses a stationary defender at 0.025 s (between sample 0 and sample 1): contest_players
    selects him at the interior crossing point with c.until = 0.025 s."""
    consts = EngineConstants(reaction=0.0, timing_scale=0.3)
    att = Team.build([(40.0, 34.0), (65.0, 34.0)], [(0.0, 0.0), (0.0, 0.0)], consts=consts)
    dfn = Team.build([(40.625, 34.0)], [(0.0, 0.0)], consts=consts)
    scene = Scene(att, dfn, 0)
    n = 21
    samples = np.arange(n)
    t = SAMPLE_TIMES[:n]
    path = np.column_stack([40.0 + 25.0 * t, np.full(n, 34.0), np.zeros(n)])
    intercept = np.zeros(n)
    intercept[1] = 0.143
    got = contest_players(scene, path, samples, intercept, 1, n - 1, consts)
    defenders = [c for c in got if c.side == 1]
    assert len(defenders) == 1
    assert defenders[0].index == 0
    np.testing.assert_allclose(defenders[0].point, (40.625, 34.0), atol=1e-6)
    assert defenders[0].until == pytest.approx(0.025, abs=1e-6)
    assert reach_time(dfn, np.array([defenders[0].point]), consts.reaction)[0, 0] <= defenders[0].until + 1e-9


def test_contest_players_rejects_impossible_sideways_reach():
    """A defender starting on the arrival point moving sideways at 8 m/s has reach_time == 0, but his momentum
    carries him metres away before the ball arrives at 0.5 s: he must not be selected to chase it."""
    consts = EngineConstants(reaction=0.0, timing_scale=0.3)
    att = Team.build([(40.0, 34.0), (50.0, 34.0)], [(0.0, 0.0), (0.0, 0.0)], consts=consts)
    dfn = Team.build([(50.0, 34.0)], [(0.0, 8.0)], consts=consts)
    scene = Scene(att, dfn, 0)
    n = 11  # arrival at t = 0.50 s
    samples = np.arange(n)
    t = SAMPLE_TIMES[:n]
    path = np.column_stack([40.0 + 20.0 * t, np.full(n, 34.0), np.zeros(n)])
    intercept = np.zeros(n)
    intercept[-1] = 0.5
    assert reach_time(dfn, np.array([[50.0, 34.0]]), consts.reaction)[0, 0] == 0.0
    got = contest_players(scene, path, samples, intercept, 1, n - 1, consts)
    assert [c for c in got if c.side == 1] == []

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
