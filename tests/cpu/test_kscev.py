"""The physics engine checks of PRD §6.1 on hand-built scenes."""

import math
import time
from dataclasses import replace
from statistics import NormalDist

import numpy as np
import pytest

from halo_sport.kscev import (
    BALL_TYPES,
    CROSSBAR,
    DT_SAMPLE,
    GOAL_HALF_WIDTH,
    GOAL_INNER_HEIGHT,
    GOAL_Y,
    LAUNCH_P_TIE,
    N_SAMPLES,
    NODE_SPEEDS,
    PASS_SAMPLES,
    PITCH_X,
    SAMPLE_TIMES,
    SHOT_HEIGHT_TOLERANCE,
    SPIN_CAP_RPS,
    XT_SHAPE,
    Engine,
    EngineConstants,
    Option,
    Scene,
    Team,
    ValueModel,
    _reach_lower_bound64,
    _reach_one_capped,
    _spin_vectors,
    candidate_launches,
    defenders_beaten,
    evaluate_passes,
    evaluate_shots,
    fit_cell_normalizer,
    integrate_flight,
    keeper_need_time,
    launch_table,
    load_fitted_constants,
    node_table,
    normal_quantile,
    off_target_nodes,
    offside_mask,
    on_target_share,
    pass_failure_cost,
    pass_value,
    perturbed_launch_paths,
    pick_launch,
    pitch_control,
    pitch_control_disc,
    place_paths,
    reach_time,
    reach_time_lower_bound,
    reach_time_pairs,
    shot_cost,
    shot_node_paths,
    simulate_reach_time,
    simulate_steps,
    solved_launches,
    truncated_nodes,
    turnover_cost,
    turnover_costs,
    with_constants,
    xt_cell,
)

FAR = (5.0, 5.0)
# A goalkeeper and a deep defender far from play, so receivers in these scenes are onside.
DEEP_LINE = [(100.0, 66.0), (104.0, GOAL_Y)]


def _scene(attackers, defenders, *, passer=0, att_vel=None, def_vel=None, att_gk=None, def_gk=None) -> Scene:
    return Scene(
        Team.build(attackers, att_vel, gk=att_gk),
        Team.build(defenders, def_vel, gk=def_gk),
        passer,
    )


def _open_play(attackers, defenders) -> Scene:
    """Standing players; the defence also has ``DEEP_LINE``."""
    dfn = [*defenders, *DEEP_LINE]
    return _scene(attackers, dfn, def_gk=len(dfn) - 1)


def _keeper_scene(shooter, *, attackers=(), defenders=(), keeper=(104.0, GOAL_Y)) -> Scene:
    """A shooter, optional extra players, and a goalkeeper; filler players stand far away near the other goal."""
    att = [shooter, *attackers, FAR]
    dfn = [*defenders, (20.0, 60.0), keeper]
    return _scene(att, dfn, def_gk=len(dfn) - 1)


@pytest.fixture(scope="module")
def engine() -> Engine:
    return Engine()


def test_probability_is_finite_and_bounded(engine):
    rng = np.random.default_rng(0)
    types = [name for name in BALL_TYPES if not name.startswith("shot")]
    for _ in range(20):
        att = rng.uniform((0, 0), (PITCH_X, 68), (11, 2))
        dfn = rng.uniform((0, 0), (PITCH_X, 68), (11, 2))
        scene = _scene(att, dfn, att_vel=rng.normal(0, 2, (11, 2)), def_vel=rng.normal(0, 2, (11, 2)), def_gk=10)
        options = [Option(str(rng.choice(types)), tuple(att[i])) for i in range(1, 6)] + [Option("shot:power")]
        for label in engine.label(scene, options):
            for x in (label.p, label.v, label.c, label.ev):
                assert math.isfinite(x)
            assert 0.0 <= label.p <= 1.0


def test_probability_rises_when_a_defender_leaves_the_lane(engine):
    passer, receiver = (50.0, 34.0), (70.0, 34.0)
    in_lane = engine.label_option(_open_play([passer, receiver], [(60.0, 34.5)]), Option("ground", receiver))
    aside = engine.label_option(_open_play([passer, receiver], [(60.0, 40.0)]), Option("ground", receiver))
    assert aside.p > in_lane.p + 0.2


def test_probability_falls_with_larger_execution_spread(engine):
    scene = _open_play([(50.0, 34.0), (75.0, 40.0)], [(62.0, 30.0), (68.0, 44.0)])
    option = Option("driven", (75.0, 40.0))
    sloppy = with_constants(engine, spread_base=2.0, spread_per_metre=0.15)
    assert sloppy.label_option(scene, option).p < engine.label_option(scene, option).p


def test_defender_running_away_reaches_the_ball_later():
    point = np.array([[10.0, 0.0]])
    standing = Team.build([(0.0, 0.0)])
    running_away = Team.build([(0.0, 0.0)], [(-6.0, 0.0)])
    reaction = EngineConstants().reaction
    assert reach_time(running_away, point, reaction)[0, 0] > reach_time(standing, point, reaction)[0, 0]


def test_reach_time_of_a_pair_does_not_depend_on_its_batch():
    """Each pair's turning rounds use its own state only, so a batch gives every pair the bits it gets alone: the
    batched callers (and the bit-equal label check) rely on it."""
    rng = np.random.default_rng(2)
    team = Team.build(rng.uniform(0, 60, (11, 2)), rng.uniform(-8, 8, (11, 2)))
    who = rng.integers(0, 11, 300)
    targets = rng.uniform(0, 60, (300, 2))
    batch = reach_time_pairs(team, who, targets, 0.2)
    alone = np.array([reach_time_pairs(team, who[i : i + 1], targets[i : i + 1], 0.2)[0] for i in range(300)])
    np.testing.assert_array_equal(batch, alone)


def _step_one_row(pos, vel, top, acc, dec, t_max, handoff, dt=0.05, radius=0.005):
    """Scalar reference of ``simulate_steps`` for one row aimed at the origin: (time, x, y, vx, vy, hand-off time)."""
    x, y, vx, vy, t = *pos, *vel, 0.0
    while t < t_max:
        dist = math.hypot(x, y)
        if dist <= radius:
            return t, x, y, vx, vy, math.nan
        speed = math.hypot(vx, vy)
        if handoff is not None and t > 0.0 and speed * speed / (2 * dec) + speed * handoff < dist:
            return math.nan, x, y, vx, vy, t
        ux, uy = -x / dist, -y / dist
        good = max(vx * ux + vy * uy, 0.0)
        bx, by = vx - good * ux, vy - good * uy
        bad = math.hypot(bx, by)
        if bad > 1e-9:
            cut = min(bad, dec * dt)
            vx, vy = vx - bx / bad * cut, vy - by / bad * cut
        else:
            run = min(top, min(good, top) + acc * dt)
            vx, vy = ux * run, uy * run
        mx, my = vx * dt, vy * dt
        frac = min(max((-x * mx - y * my) / max(mx * mx + my * my, 1e-24), 0.0), 1.0)
        arrived = math.hypot(x + mx * frac, y + my * frac) <= radius
        x, y = x + mx, y + my
        if arrived:
            return t + frac * dt, x, y, vx, vy, math.nan
        t += dt
    return math.inf, x, y, vx, vy, math.nan


def test_each_stepped_row_ends_with_the_state_it_gets_alone():
    """Rows leave the stepped batch at different steps (arrived at the start, arrived in a step, handed off, still
    running at the horizon); each one's time, position and velocity are the bits it gets alone, which the hand-off to
    the closed form relies on."""
    rng = np.random.default_rng(4)
    n = 400
    here = rng.uniform(-3, 3, (n, 2)) * rng.choice([0.001, 1, 5], (n, 1))
    heading = rng.uniform(0, 2 * math.pi, n)
    vel = np.c_[np.cos(heading), np.sin(heading)] * rng.uniform(0, 9, n)[:, None]
    top, acc, dec = rng.uniform(6, 9, n), rng.uniform(2, 7, n), rng.uniform(3, 9, n)
    for handoff, t_max in ((0.5, 60.0), (None, 0.4)):
        batch = simulate_steps(here, vel, np.zeros(2), top, acc, dec, 0.05, 0.005, t_max, handoff)
        alone = [
            simulate_steps(here[i : i + 1], vel[i : i + 1], np.zeros(2), top[i], acc[i], dec[i], 0.05, 0.005, t_max,
                           handoff)
            for i in range(n)
        ]  # fmt: skip
        for got, want in zip(batch, (np.concatenate([a[k] for a in alone]) for k in range(4)), strict=True):
            np.testing.assert_array_equal(got, want)
        for i in range(0, n, 7):
            want = _step_one_row(here[i], vel[i], top[i], acc[i], dec[i], t_max, handoff)
            got = (batch[0][i], *batch[1][i], *batch[2][i], batch[3][i])
            np.testing.assert_allclose(got, want, rtol=0, atol=1e-9)
        assert np.isnan(batch[0]).any() if handoff else np.isinf(batch[0]).any()
        assert (batch[0] == 0.0).any()


def test_the_reach_time_lower_bound_never_exceeds_the_reach_time_on_a_grid_of_points():
    """``_reach_where_relevant`` skips the exact reach time where this bound already rules a player out, so a bound
    above the true time (a wrong axis or shape) would change labels."""
    rng = np.random.default_rng(5)
    team = Team.build(rng.uniform(0, 100, (11, 2)), rng.uniform(-9, 9, (11, 2)))
    points = rng.uniform(0, 100, (6, 9, 2))
    bound = reach_time_lower_bound(team, points, 0.3)
    exact = reach_time(team, points, 0.3)
    assert bound.shape == exact.shape == (11, 6, 9)
    assert (bound <= exact + 1e-9).all()
    assert (bound > 0.3).all()


def test_closed_form_reach_time_matches_the_step_simulation():
    """The reach time agrees with the 0.05 s step simulation on realistic states (99th percentile and mean)."""
    consts = EngineConstants()
    rng = np.random.default_rng(1)
    errors = []
    for _ in range(1000):
        pos = rng.uniform(-30, 30, 2)
        heading = rng.uniform(0, 2 * math.pi)
        vel = rng.uniform(0, consts.top_speed) * np.array([math.cos(heading), math.sin(heading)])
        target = rng.uniform(-30, 30, 2)
        closed = reach_time(Team.build(pos[None], vel[None]), target[None], consts.reaction)[0, 0]
        stepped = simulate_reach_time(
            pos,
            vel,
            target,
            reaction=consts.reaction,
            top_speed=consts.top_speed,
            max_acc=consts.max_acc,
            max_dec=consts.max_dec,
        )
        errors.append(abs(closed - stepped))
    assert np.percentile(errors, 99) < 0.1
    assert np.mean(errors) < 0.03


def test_a_player_who_runs_through_the_target_reaches_it_as_the_step_simulation_does():
    # 2 m short of the target and running past it at 7.7 m/s: the closed form's turning slices carried him through
    # the target and back (2.7 s against 0.26 s stepped).
    consts = EngineConstants()
    pos, vel = np.array([-1.974, 0.059]), np.array([7.613, -1.289])
    closed = reach_time_pairs(Team.build(pos[None], vel[None]), np.array([0]), np.zeros((1, 2)), 0.0)[0]
    stepped = simulate_reach_time(
        pos, vel, (0.0, 0.0), reaction=0.0, top_speed=consts.top_speed, max_acc=consts.max_acc, max_dec=consts.max_dec
    )
    assert stepped < 0.4
    assert closed == pytest.approx(stepped, abs=0.1)


def test_reach_time_near_the_target_stays_within_a_tenth_of_a_second_of_the_step_simulation():
    consts = EngineConstants()
    rng = np.random.default_rng(3)
    n = 1500
    pos = rng.uniform(-3, 3, (n, 2)) * rng.choice([1, 5], (n, 1))
    heading = rng.uniform(0, 2 * math.pi, n)
    vel = np.c_[np.cos(heading), np.sin(heading)] * rng.uniform(0, consts.top_speed, n)[:, None]
    closed = reach_time_pairs(Team.build(pos, vel), np.arange(n), np.zeros((n, 2)), 0.0)
    stepped = np.array([
        simulate_reach_time(
            pos[i], vel[i], (0.0, 0.0), reaction=0.0, top_speed=consts.top_speed, max_acc=consts.max_acc,
            max_dec=consts.max_dec,
        )
        for i in range(n)
    ])  # fmt: skip
    assert np.abs(closed - stepped).max() < 0.1


def test_lofted_ball_is_not_interceptable_mid_flight(engine):
    passer, receiver = (40.0, 34.0), (75.0, 34.0)
    _, traj = launch_table("lofted:long", engine.consts)
    assert (traj.pos[:, :, 2].max(axis=1) > engine.consts.playable_height).all()
    under_flight = engine.label_option(_open_play([passer, receiver], [(57.0, 34.0)]), Option("lofted:long", receiver))
    away = engine.label_option(_open_play([passer, receiver], [(57.0, 60.0)]), Option("lofted:long", receiver))
    assert away.p > 0.5
    assert under_flight.p == pytest.approx(away.p, abs=0.05)


def test_ground_pass_loses_speed_faster_at_first():
    consts = EngineConstants()
    traj = integrate_flight([15.0], [0.0], np.zeros((1, 3)), BALL_TYPES["ground"], consts)
    speed = traj.speed[0]
    second = round(1.0 / (SAMPLE_TIMES[1] - SAMPLE_TIMES[0]))
    assert speed[-1] > 0
    assert speed[0] - speed[second] > speed[-1 - second] - speed[-1]
    # Drag (about 3 m/s per second at 15 m/s) plus rolling friction (0.6 m/s per second).
    assert speed[0] - speed[second] == pytest.approx(3.4, abs=0.6)


def test_lofted_ball_into_space_can_be_received_after_its_second_bounce(engine):
    passer, runner = (30.0, 20.0), (40.0, 20.0)
    label = engine.label_option(_open_play([passer, runner], [(10.0, 60.0)]), Option("lofted:long", (62.0, 20.0)))
    assert label.p > 0
    # The launch is solved between two node speeds; the ball has landed twice on both of them.
    nodes = node_table("lofted:long", label.launch[1], engine.consts)
    hi = int(np.searchsorted(NODE_SPEEDS, label.launch[0]))
    for row in (hi - 1, hi):
        assert nodes.bounces[row].max() >= 2
        assert label.arrival_time > SAMPLE_TIMES[np.argmax(nodes.bounces[row] >= 2)]


def test_shot_at_the_keeper_is_saved_more_often(engine):
    scene = _keeper_scene((90.0, GOAL_Y))
    ball = BALL_TYPES["shot:placed"]
    at_body = engine._shot_paths(ball, scene.ball, [(GOAL_Y, 0.5)])[2][:1]
    aside = engine._shot_paths(ball, scene.ball, [(GOAL_Y + 3.0, 0.5)])[2][:1]
    assert (
        evaluate_shots(scene, at_body, engine.consts).saved[0] > evaluate_shots(scene, aside, engine.consts).saved[0]
    )


def test_normal_quantile_matches_the_standard_library():
    q = np.array([1e-12, 1e-6, 0.0241, 0.0243, 0.3, 0.5, 0.9, 0.999])
    want = [NormalDist().inv_cdf(x) for x in q]
    assert np.allclose(normal_quantile(q), want, rtol=1e-12, atol=1e-12)


def test_truncated_nodes_stay_inside_and_carry_the_mass_inside():
    free, mass = truncated_nodes(0.0, 1.0, -math.inf, math.inf)
    assert np.allclose(free, [-math.sqrt(3.0), 0.0, math.sqrt(3.0)]) and mass == pytest.approx(1.0)
    nodes, mass = truncated_nodes(3.0, 1.5, -3.55, 3.55)
    assert np.all((nodes > -3.55) & (nodes < 3.55)) and np.all(np.diff(nodes) > 0)
    assert mass == pytest.approx(NormalDist(3.0, 1.5).cdf(3.55) - NormalDist(3.0, 1.5).cdf(-3.55))


def test_on_target_share_falls_smoothly_with_the_spread():
    aim = (GOAL_Y + 3.0, 0.4)
    shares = [on_target_share(aim, s) for s in np.linspace(0.2, 3.0, 30)]
    assert np.all(np.diff(shares) < 0) and 0.0 < shares[-1] < shares[0] < 1.0


def test_off_target_nodes_carry_the_mass_beside_and_over_the_goal():
    aim, sigma = (GOAL_Y + 3.0, 2.0), 1.2
    nodes = off_target_nodes(aim, sigma)
    assert sum(w for _, w in nodes) == pytest.approx(1.0 - on_target_share(aim, sigma))
    inner = GOAL_HALF_WIDTH - 0.11
    beside = [(y, z) for (y, z), _ in nodes if abs(y - GOAL_Y) > inner]
    over = [(y, z) for (y, z), _ in nodes if abs(y - GOAL_Y) <= inner]
    assert len(beside) == 6 and all(z == aim[1] for _, z in beside)
    assert len(over) == 3 and all(z > CROSSBAR for _, z in over)


def test_a_blocker_on_the_line_touches_a_shot_going_wide(engine):
    """A shot aimed beside the post through a defender is blocked, though it would miss the goal."""
    scene = _keeper_scene((PITCH_X - 16.0, GOAL_Y))
    wide = np.array([[PITCH_X - 16.0, GOAL_Y], [PITCH_X, GOAL_Y + 6.0]])
    t = np.linspace(0.0, 1.0, N_SAMPLES)[:, None]
    path = np.concatenate([wide[0] + t * (wide[1] - wide[0]) * 1.5, np.full((N_SAMPLES, 1), 0.3)], axis=1)[None]
    blocker = Team.build([(PITCH_X - 8.0, GOAL_Y + 3.0), (PITCH_X - 0.5, GOAL_Y)], gk=1)
    out = evaluate_shots(Scene(scene.attackers, blocker, scene.passer), path, engine.consts)
    assert out.p[0] == 0.0 and out.blocked[0] > 0.5
    assert out.off_target[0] + out.blocked[0] + out.saved[0] == pytest.approx(1.0)


def test_a_ball_that_touches_the_crossbar_is_not_on_target(engine):
    """The whole ball must pass under the bar: a centre 4 cm under the bar's edge still touches it."""
    t = np.linspace(0.0, 1.0, N_SAMPLES)[:, None]
    far = Team.build([(20.0, 60.0), (20.0, 10.0)])

    def at_height(z):
        xy = np.array([PITCH_X - 10.0, GOAL_Y]) + t * np.array([15.0, 0.0])
        path = np.concatenate([xy, np.full((N_SAMPLES, 1), z)], axis=1)[None]
        return evaluate_shots(Scene(Team.build([(PITCH_X - 10.0, GOAL_Y)]), far, 0), path, engine.consts)

    assert at_height(CROSSBAR - 0.04).p[0] == 0.0
    assert at_height(GOAL_INNER_HEIGHT - 0.01).p[0] == pytest.approx(1.0)
    wide_open = on_target_share((GOAL_Y, GOAL_INNER_HEIGHT), 0.1)
    assert wide_open == pytest.approx(0.5, abs=1e-6)


def test_the_keeper_meets_the_ball_where_and_when_it_crosses_his_line(engine):
    """The crossing is interpolated between samples, and the save chance uses that point and time."""
    t = SAMPLE_TIMES[:N_SAMPLES]
    x = 90.0 + 30.0 * t
    path = np.stack([x, GOAL_Y + 0.1 * (x - 90.0), np.full(N_SAMPLES, 0.5)], -1)[None]
    scene = Scene(Team.build([(90.0, GOAL_Y)]), Team.build([(20.0, 60.0), (104.0, GOAL_Y)], gk=1), 0)
    out = evaluate_shots(scene, path, engine.consts)
    assert out.save_t[0] == pytest.approx(14.0 / 30.0)
    np.testing.assert_allclose(out.save_at[0], [104.0, GOAL_Y + 1.4, 0.5], atol=1e-9)
    margin = 14.0 / 30.0 - float(keeper_need_time(np.array([1.4]), engine.consts)[0])
    expected = 1.0 / (1.0 + math.exp(-math.pi / math.sqrt(3) * margin / engine.consts.keeper_timing_scale))
    assert out.saved[0] == pytest.approx(expected * (1 - out.blocked[0]))


def test_keeper_saves_on_the_goal_parallel_plane_through_his_position_on_an_angled_shot(engine):
    """PRD §6.1: on an angled shot the keeper meets the ball where it crosses the line parallel to the goal line
    through his tracked position, not on a plane perpendicular to the shooter-keeper axis."""
    t = SAMPLE_TIMES[:N_SAMPLES]
    origin = np.array([100.0, 44.0])
    target = np.array([PITCH_X, GOAL_Y - 2.0])
    d = target - origin
    u_shot = d / np.hypot(*d)
    xy = origin[None] + (20.0 * t)[:, None] * u_shot[None]
    path = np.column_stack([xy, np.full(N_SAMPLES, 0.5)])[None]
    # Keeper stands cutting down the angle near the shot line.
    gk = np.array([103.5, 36.5])
    scene = Scene(Team.build([origin]), Team.build([(20.0, 60.0), gk], gk=1), 0)
    out = evaluate_shots(scene, path, engine.consts)
    assert out.save_at[0, 0] == pytest.approx(gk[0], abs=1e-9)
    # The crossing point is on the ball path at the time the shot reaches x = gk_x.
    t_cross = (gk[0] - origin[0]) / (20.0 * u_shot[0])
    assert out.save_t[0] == pytest.approx(t_cross, abs=1e-6)
    np.testing.assert_allclose(out.save_at[0, :2], origin + 20.0 * t_cross * u_shot, atol=1e-6)
    assert out.saved[0] > 0.0


def test_a_chip_over_an_off_line_keepers_reach_is_not_saved():
    """PRD §6.1: a ball above the keeper's reach where it crosses his plane, such as a chip, is not saved; he does not
    retreat to the goal line."""
    t = SAMPLE_TIMES[:N_SAMPLES]
    # 25 m shot travelling at 16 m/s: crosses x = 101 at z = 3.0 (> 2.6 m) and drops to z = 1.6 at x = 105 (t ~ 1.56 s).
    x = 80.0 + 16.0 * t
    z = np.maximum(0.0, 3.0 - 0.35 * (x - 101.0))
    path = np.stack([x, np.full(N_SAMPLES, GOAL_Y + 1.0), z], axis=-1)[None]
    scene = Scene(Team.build([(80.0, GOAL_Y)]), Team.build([(20.0, 60.0), (101.0, GOAL_Y)], gk=1), 0)
    out = evaluate_shots(scene, path, load_fitted_constants())
    assert out.saved[0] == 0.0
    assert out.save_at[0, 0] == pytest.approx(101.0)
    assert out.save_at[0, 2] > load_fitted_constants().keeper_reach_height


@pytest.mark.parametrize("aim_z", [0.5, 1.8, 3.5, 6.0])
def test_a_spread_node_crosses_at_the_height_it_asks_for(aim_z):
    """A node above the bar never borrows a low path: its path crosses the line at its own height."""
    consts = EngineConstants()
    origin = np.array([PITCH_X - 20.0, GOAL_Y])
    paths, found = shot_node_paths("shot:placed", 20.0, origin, [(GOAL_Y + 1.0, aim_z)], consts)
    assert found[0]
    path = paths[0]
    k = int(np.argmax(path[:, 0] >= PITCH_X))
    f = (PITCH_X - path[k - 1, 0]) / (path[k, 0] - path[k - 1, 0])
    crossing = path[k - 1] + f * (path[k] - path[k - 1])
    assert abs(crossing[2] - aim_z) <= SHOT_HEIGHT_TOLERANCE + 0.05
    assert crossing[1] == pytest.approx(GOAL_Y + 1.0, abs=0.05)


def test_a_node_no_launch_reaches_is_a_miss_not_a_goal():
    consts = EngineConstants()
    _, found = shot_node_paths("shot:placed", 18.0, np.array([PITCH_X - 30.0, GOAL_Y]), [(GOAL_Y, 40.0)], consts)
    assert not found[0]


def test_the_spread_above_the_bar_never_scores():
    """At 20 m the spread's mass above the bar reaches the tree as paths that cross above the bar, or as misses."""
    seen = []

    class Recorder:
        def shot_cost(self, engine, scene, future, shot):
            seen.append(shot)
            return 0.0

    engine = Engine(load_fitted_constants(), trees=Recorder())
    scene = _keeper_scene((PITCH_X - 20.0, GOAL_Y))
    engine.label_option(scene, Option("shot:placed"))
    shot = seen[0]
    over = sum(w for (y, z), w in off_target_nodes(shot.aim, shot.sigma) if z > CROSSBAR)
    k = np.argmax(shot.paths[:, :, 0] >= PITCH_X, axis=1)
    z_line = shot.paths[np.arange(len(k)), k - 1, 2]
    high = shot.weights[z_line > GOAL_INNER_HEIGHT]
    assert over > 0.01
    assert high.sum() + shot.missed >= over - 1e-9
    assert float(shot.weights[z_line > GOAL_INNER_HEIGHT] @ shot.outcome.p[z_line > GOAL_INNER_HEIGHT]) == 0.0


def test_shot_probability_bounds(engine):
    long_range = engine.label_option(_keeper_scene((PITCH_X - 30.0, GOAL_Y)), Option("shot:placed"))
    close = engine.label_option(_keeper_scene((PITCH_X - 8.0, GOAL_Y)), Option("shot:placed"))
    assert long_range.p < 0.10
    assert close.p > 0.30


def _closed_form_branch_cost(engine, scene) -> float:
    """The unfloored closed-form branch cost of a placed shot (``shot_cost`` on the label's failure modes)."""
    spread = engine._shot_spread(scene, Option("shot:placed"), BALL_TYPES["shot:placed"])
    return shot_cost(scene, spread.modes, engine.consts, engine.model)


def test_attackers_near_goal_lower_the_shot_cost(engine):
    shooter = (PITCH_X - 8.0, GOAL_Y)
    blockers = [(PITCH_X - 6.0, GOAL_Y + 0.5)]
    alone_scene = _keeper_scene(shooter, defenders=blockers)
    helped_scene = _keeper_scene(shooter, defenders=blockers, attackers=[(PITCH_X - 5.0, 30.0), (PITCH_X - 5.0, 38.0)])
    alone = _closed_form_branch_cost(engine, alone_scene)
    helped = _closed_form_branch_cost(engine, helped_scene)
    assert helped < alone
    assert helped < 0


def test_the_shot_label_floors_its_branch_cost_at_zero(engine):
    """The shot ``C`` is ``max(0, branch cost)``: two attackers at the posts make the branch cost a gain, and the
    label's ``C`` is 0 there, with ``EV = P 100 - (1 - P) C``; a lone shot keeps its positive branch cost."""
    shooter = (PITCH_X - 8.0, GOAL_Y)
    blockers = [(PITCH_X - 6.0, GOAL_Y + 0.5)]
    helped_scene = _keeper_scene(shooter, defenders=blockers, attackers=[(PITCH_X - 5.0, 30.0), (PITCH_X - 5.0, 38.0)])
    assert _closed_form_branch_cost(engine, helped_scene) < 0
    helped = engine.label_option(helped_scene, Option("shot:placed"))
    assert helped.c == 0.0
    assert helped.ev == pytest.approx(helped.p * 100.0)
    far_scene = _keeper_scene((PITCH_X - 28.0, GOAL_Y))
    branch = _closed_form_branch_cost(engine, far_scene)
    far = engine.label_option(far_scene, Option("shot:placed"))
    assert far.c == pytest.approx(max(0.0, branch))


def test_pass_cost_is_never_negative_and_values_stay_capped(engine):
    rng = np.random.default_rng(2)
    for _ in range(15):
        att = rng.uniform((0, 0), (PITCH_X, 68), (11, 2))
        dfn = rng.uniform((0, 0), (PITCH_X, 68), (11, 2))
        scene = _scene(att, dfn, def_gk=10)
        for label in engine.label(scene, [Option("ground", tuple(att[i])) for i in range(1, 6)]):
            assert 0.0 <= label.c <= 95.0
            assert 0.0 <= label.v <= 95.0


def test_scenes_with_fewer_than_two_defenders_are_labeled(engine):
    options = [Option("ground", (80.0, 30.0)), Option("shot:placed")]
    for dfn in ([], [(90.0, 30.0)]):
        scene = _scene([(60.0, 34.0), (80.0, 30.0)], np.reshape(dfn, (-1, 2)))
        for label in engine.label(scene, options):
            assert math.isfinite(label.p) and not label.offside


def test_split_interception_mass_gets_the_mean_of_the_lane_costs_not_the_midpoint_cost(engine):
    # Two interception lanes on the flanks in front of our own goal; their midpoint is the centre, where nobody
    # wins the ball and the opponent's threat is highest.
    scene = _scene([(30.0, 34.0), (60.0, 30.0), (62.0, 40.0)], [(25.0, 10.0), (25.0, 58.0), (1.0, GOAL_Y)], def_gk=2)
    lanes = np.array([[20.0, 8.0], [20.0, 60.0]])
    lane_costs = turnover_costs(scene, lanes, engine.consts, engine.model)
    split = pass_failure_cost(scene, lanes, np.array([0.5, 0.5]), engine.consts, engine.model)
    midpoint = turnover_cost(scene, lanes.mean(axis=0), engine.consts, engine.model)
    assert split == pytest.approx(lane_costs.mean(), abs=1e-9)
    assert abs(midpoint - split) > 0.1 * split
    for point, cost in zip(lanes, lane_costs, strict=True):
        assert turnover_cost(scene, point, engine.consts, engine.model) == pytest.approx(cost, abs=1e-9)


def test_value_rises_when_a_goal_side_defender_is_out_of_reach(engine):
    passer, receiver = (60.0, 34.0), (80.0, 34.0)
    covering = _open_play([passer, receiver], [(84.0, 34.0), (55.0, 60.0)])
    beaten = _open_play([passer, receiver], [(70.0, 60.0), (55.0, 60.0)])
    option = Option("ground", receiver)
    assert engine.label_option(beaten, option).v > engine.label_option(covering, option).v


def test_cell_normalizer_makes_each_cell_mean_one():
    """``Z_v`` normalizes ``PC_att exp(beta_v DB)``: its mean over the passes of each cell is 1, so an average pass
    keeps the cell's xT value. Without a weight (``Z_c``) the mean of ``exp(beta count)`` is 1."""
    rng = np.random.default_rng(3)
    x = rng.uniform(0, PITCH_X, 20000)
    y = rng.uniform(0, 68, 20000)
    counts = rng.poisson(3, 20000)
    # PC_att correlated with the count, as in play: a pass that beats more defenders tends to arrive in more control.
    pc = np.clip(0.4 + 0.08 * counts + rng.normal(0, 0.15, 20000), 0.02, 1.0)
    beta = 0.25
    ix, iy = xt_cell(x, y)
    z_c = fit_cell_normalizer(x, y, counts, beta)
    z_v = fit_cell_normalizer(x, y, counts, beta, weight=pc)
    unweighted = np.exp(beta * counts) / z_c[ix, iy]
    weighted = pc * np.exp(beta * counts) / z_v[ix, iy]
    for i in range(XT_SHAPE[0]):
        for j in range(XT_SHAPE[1]):
            cell = (ix == i) & (iy == j)
            assert cell.sum() >= 30
            assert unweighted[cell].mean() == pytest.approx(1.0, abs=1e-6)
            assert weighted[cell].mean() == pytest.approx(1.0, abs=1e-6)
    # The PC_att weight lowers Z_v below the unweighted normalizer (PC_att < 1), so V is not deflated by PC_att.
    assert (z_v < z_c).all()


def test_an_average_pass_keeps_its_xt_value():
    """With the fitted-form ``Z_v``, ``V`` of the passes in a cell averages ``100 xT`` of that cell (below the cap)."""
    rng = np.random.default_rng(8)
    n = 20000
    x = rng.uniform(0, PITCH_X, n)
    y = rng.uniform(0, 68, n)
    beaten = rng.poisson(4, n)
    pc = rng.uniform(0.2, 1.0, n)
    consts = EngineConstants(beta_v=0.03)
    model = ValueModel()
    z_v = fit_cell_normalizer(x, y, beaten, consts.beta_v, weight=pc)
    ix, iy = xt_cell(x, y)
    v = 100 * model.xt[ix, iy] * pc * np.exp(consts.beta_v * beaten) / z_v[ix, iy]
    for i, j in ((3, 2), (8, 4), (11, 3)):
        cell = (ix == i) & (iy == j)
        assert v[cell].mean() == pytest.approx(100 * model.xt[i, j], rel=1e-9)


def test_backspin_lifts_a_chip_and_side_spin_curls_it():
    consts = EngineConstants()
    chip = BALL_TYPES["lofted:chip"]
    plain = integrate_flight([14.0], [50.0], np.zeros((1, 3)), chip, consts)
    back = integrate_flight([14.0], [50.0], _spin_vectors("back", chip.spin_rps, 1), chip, consts)
    assert back.pos[0, :, 2].max() > plain.pos[0, :, 2].max() + 0.1
    assert back.landing[0] > plain.landing[0]
    left = integrate_flight([20.0], [10.0], _spin_vectors("side_left", 5.0, 1), chip, consts)
    assert left.pos[0, -1, 1] > 0.5


def test_spin_never_exceeds_the_cap():
    cap = 2 * math.pi * SPIN_CAP_RPS
    for ball in BALL_TYPES.values():
        assert ball.spin_rps <= SPIN_CAP_RPS
        assert np.linalg.norm(_spin_vectors(ball.spin_kind, 10.0, 1), axis=1).max() <= cap + 1e-9


# PRD §6.1 targets 20 ms. Measured on an Apple M-series CPU: 19.5 ms with standing players, about 43 ms with moving
# players (the braking slices of the reach-time model). This bound guards against regressions until the target is
# met or changed.
DECISION_BUDGET_S = 0.050


def test_ground_execution_nodes_along_the_path_take_their_own_launch_speed():
    consts = EngineConstants()
    origin, aim = np.array([30.0, 34.0]), np.array([50.0, 34.0])
    idx = candidate_launches("ground", 20.0, consts)
    launch = int(idx[len(idx) // 2])
    targets = np.array([[46.54, 34.0], [50.0, 34.0], [53.46, 34.0]])
    paths = perturbed_launch_paths("ground", launch, origin, aim, targets, consts)
    nominal = place_paths("ground", np.array([launch]), origin, aim, consts)
    np.testing.assert_allclose(paths.pos[1], nominal.pos[0])
    assert paths.speed[0, 0] < paths.speed[1, 0] < paths.speed[2, 0]
    # Each node is at its own target when the nominal ball is at the aim.
    t_aim = np.interp(20.0, np.hypot(*(nominal.pos[0, :, :2] - origin).T), SAMPLE_TIMES)
    at = [np.interp(t_aim, SAMPLE_TIMES, np.hypot(*(paths.pos[r, :, :2] - origin).T)) for r in range(3)]
    np.testing.assert_allclose(at, [16.54, 20.0, 23.46], atol=0.1)


def test_a_longer_chip_is_kicked_harder_not_stretched():
    consts = EngineConstants()
    origin, aim = np.array([30.0, 34.0]), np.array([48.0, 34.0])
    grid, _ = launch_table("lofted:chip", consts)
    idx = candidate_launches("lofted:chip", 18.0, consts)
    launch = int(idx[np.argmin(grid[idx, 0])])
    targets = np.array([[46.0, 34.0], [48.0, 34.0], [50.0, 34.0]])
    paths = perturbed_launch_paths("lofted:chip", launch, origin, aim, targets, consts)
    assert paths.speed[0, 0] < paths.speed[1, 0] < paths.speed[2, 0]
    # The centre node lands at the aim at about the launch speed (the choice may stretch a launch by up to 8 %).
    assert paths.speed[1, 0] == pytest.approx(grid[launch, 0], rel=0.05)
    first = np.argmax(paths.bouncing[1])
    assert paths.pos[1, first - 1, 0] <= aim[0] + 0.5 and paths.pos[1, first, 0] >= aim[0] - 0.5


def test_an_offside_receiver_gets_no_completion_from_any_execution_node(engine):
    # A driven ball to a receiver 0.9 m offside; an onside teammate 3.7 m short of him took some execution nodes.
    passer, offside, onside = (52.0, 20.8), (70.4, 40.5), (66.8, 41.4)
    scene = _scene([passer, offside, onside], [(69.5, 14.6), (69.5, 62.9), (104.0, GOAL_Y)], def_gk=2)
    label = engine.label_option(scene, Option("driven", offside))
    assert label.offside and label.receiver == 1
    assert label.p == 0.0 and label.v == 0.0


def test_the_launch_is_the_fastest_to_the_aim_among_those_near_the_best_p(engine):
    # The highest P (0.774) reaches the aim at 1.40 s; a launch with P 0.768 reaches it at 1.20 s.
    scene = _open_play([(30.26, 52.11), (52.4, 50.72)], [(40.14, 50.5), (42.58, 44.65)])
    origin, aim = scene.ball.astype(float), np.array([52.4, 50.72])
    dist = float(np.hypot(*(aim - origin)))
    consts = engine.consts
    idx = candidate_launches("driven", dist, consts)
    placed = place_paths("driven", idx, origin, aim, consts)
    p = evaluate_passes(scene, placed, np.full(len(idx), BALL_TYPES["driven"].control), consts, PASS_SAMPLES).p
    reached = np.hypot(*(placed.pos[..., :2] - origin).transpose(2, 0, 1)) >= dist - 1e-6
    t_aim = np.where(reached.any(axis=1), SAMPLE_TIMES[np.argmax(reached, axis=1)], np.inf)
    eligible = p >= p.max() - LAUNCH_P_TIE
    fastest = t_aim[eligible].min()
    label = engine.label_option(scene, Option("driven", tuple(aim)))
    grid, _ = launch_table("driven", consts)
    chosen = int(np.flatnonzero((grid == label.launch).all(axis=1))[0])
    assert t_aim[list(idx).index(chosen)] == fastest
    assert fastest < t_aim[np.argmax(p)]


def test_fallback_loss_weights_sit_on_the_sample_where_the_defender_gets_to_the_ball():
    # One defender 3 m off the lane: the loss weight of each sample before the arrival is the rise of his chance to
    # have reached the ball by that sample, not the rise of the sample before.
    consts = EngineConstants(reaction=0.0)
    origin = np.array([30.0, 34.0])
    defender = np.array([[42.0, 37.0]])
    scene = _scene([tuple(origin), (60.0, 34.0)], [tuple(defender[0]), (100.0, 10.0), (104.0, GOAL_Y)], def_gk=2)
    idx = candidate_launches("ground", 30.0, consts)[:1]
    placed = place_paths("ground", idx, origin, np.array([60.0, 34.0]), consts)
    out = evaluate_passes(scene, placed, np.array([BALL_TYPES["ground"].control]), consts)
    t_def = reach_time(Team.build(defender), placed.pos[0, :, :2], 0.0)[0]
    reached = 1 / (1 + np.exp(-math.pi / math.sqrt(3) * (SAMPLE_TIMES - t_def) / consts.timing_scale))
    reached[0] = 0.0
    rise = np.diff(np.maximum.accumulate(reached), prepend=0.0)
    arrival = int(out.arrival[0])
    assert rise[:arrival].max() > 0.05
    assert int(np.argmax(out.fail_weights[0, :arrival])) == int(np.argmax(rise[:arrival]))


def test_one_decision_with_eight_options_is_fast(engine):
    rng = np.random.default_rng(5)
    att = [(60, 34), (70, 25), (72, 45), (80, 34), (55, 20), (50, 50), (40, 34), (45, 10), (45, 58), (85, 40), (5, 34)]
    dfn = [
        (66, 32),
        (75, 30),
        (76, 40),
        (82, 25),
        (82, 43),
        (85, 34),
        (70, 20),
        (70, 50),
        (90, 30),
        (90, 38),
        (103, 34),
    ]
    scene = _scene(
        att, dfn, att_vel=rng.normal(0, 3, (11, 2)), def_vel=rng.normal(0, 3, (11, 2)), att_gk=10, def_gk=10
    )
    options = [
        Option("ground", (70, 25)),
        Option("ground", (72, 45)),
        Option("driven", (80, 34)),
        Option("lofted:long", (92, 40)),
        Option("lofted:chip", (78, 34)),
        Option("curved:left", (85, 40)),
        Option("ground", (55, 20)),
        Option("shot:power"),
    ]
    engine.label(scene, options)
    runs = 10
    start = time.perf_counter()
    for _ in range(runs):
        engine.label(scene, options)
    assert (time.perf_counter() - start) / runs <= DECISION_BUDGET_S


def test_fitted_engine_shot_curve_falls_smoothly_with_distance():
    """The bounds are on a taken shot's ``P`` (the shot map), so the selection correction is off."""
    engine = Engine(replace(load_fitted_constants(), shot_select_sigma=0.0))
    ps = []
    for d in (8, 12, 16, 20, 25, 30):
        scene = _scene([(PITCH_X - d, GOAL_Y), FAR], [(20.0, 60.0), (104.0, GOAL_Y)], def_gk=1)
        ps.append(engine.label_option(scene, Option("shot:placed")).p)
    assert all(a > b for a, b in zip(ps, ps[1:], strict=False))
    assert 0.2 < ps[0] < 0.5 and 0.01 < ps[-1] < 0.08


def test_the_decision_shot_curve_is_the_taken_shot_curve_scaled_down():
    """At a decision moment the fitted selection correction scales each ``P`` of the taken-shot curve down by a
    factor that falls with distance; ``P`` stays above 0 and still falls."""
    fitted = load_fitted_constants()
    taken, decision = Engine(replace(fitted, shot_select_sigma=0.0)), Engine(fitted)
    ratios, ps = [], []
    for d in (8, 12, 16, 20, 25, 30):
        scene = _scene([(PITCH_X - d, GOAL_Y), FAR], [(20.0, 60.0), (104.0, GOAL_Y)], def_gk=1)
        p = decision.label_option(scene, Option("shot:placed")).p
        ratios.append(p / taken.label_option(scene, Option("shot:placed")).p)
        ps.append(p)
    assert all(a > b for a, b in zip(ps, ps[1:], strict=False)) and ps[-1] > 0
    assert all(1 >= a > b > 0 for a, b in zip(ratios, ratios[1:], strict=False))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


def test_a_deep_compact_defence_is_not_beaten():
    """Six defenders 7-15 m deeper than the arrival point, centrally, are goal-side: DefendersBeaten is 0."""
    a = np.array([70.0, 34.0])
    deep = [(77.0, 31.0), (79.0, 37.0), (81.0, 34.0), (83.0, 31.0), (85.0, 37.0), (85.0, 34.0)]
    scene = _scene([(60.0, 34.0)], deep)
    consts = EngineConstants()
    assert defenders_beaten(scene, a, consts.touch_time, consts) == 0


def test_defenders_behind_or_wide_of_the_point_are_beaten():
    a = np.array([70.0, 34.0])
    scene = _scene([(60.0, 34.0)], [(60.0, 34.0), (75.0, 5.0), (65.0, 60.0)])
    consts = EngineConstants()
    assert defenders_beaten(scene, a, consts.touch_time, consts) == 3
    # One step inside the widened triangle is goal-side.
    scene = _scene([(60.0, 34.0)], [(80.0, 34.0 + 3.66 * 10 / 35 + 3.5)])
    assert defenders_beaten(scene, a, consts.touch_time, consts) == 0


def test_pass_value_reads_pitch_control_over_the_5_m_disc():
    """With the receiver on the arrival point and a defender 4 m beside it, the point alone is ours (PC near 1)
    while the disc is shared; V uses the disc on the frame path too."""
    point = np.array([80.0, 34.0])
    scene = _scene([(60.0, 34.0), (80.0, 34.0)], [(80.0, 38.0), *DEEP_LINE], def_gk=2)
    consts = EngineConstants()
    model = ValueModel()
    disc = pitch_control_disc(scene, point, consts)
    assert pitch_control(scene, point, consts) - disc > 0.1
    ix, iy = xt_cell(*point)
    beaten = defenders_beaten(scene, point, 1.0, consts)
    want = min(consts.value_cap, 100 * model.xt[ix, iy] * disc * math.exp(consts.beta_v * beaten) / model.z_v[ix, iy])
    assert pass_value(scene, point, 1.0, consts, model) == pytest.approx(want)


def test_an_integer_reaction_gives_the_same_reach_times():
    team = Team.build([(0.0, 0.0), (10.0, 5.0)], [(4.0, 0.0), (0.0, 0.0)])
    points = np.array([(3.0, 0.5), (20.0, 0.0)])
    assert np.allclose(reach_time(team, points, 0), reach_time(team, points, 0.0))


def test_a_very_short_pass_finds_its_receiver_and_never_the_passer():
    # The coarse choice grid holds no playable point near a teammate 1.15 m away; the final grid does.
    scene = _open_play([(50.0, 34.0), (51.15, 34.0)], [(70.0, 20.0)])
    label = Engine().label_option(scene, Option("driven", (51.15, 34.0)))
    assert label.receiver == 1
    assert label.p > 0.05  # 0.0697 before the receiver was fixed on the coarse grid: a fast ball, hard to control


def test_the_passer_is_no_receiver_where_no_teammate_can_play_the_ball():
    scene = _open_play([(50.0, 34.0), (10.0, 60.0)], [(70.0, 20.0)])
    placed = place_paths("driven", np.array([0]), scene.ball.astype(float), np.array([80.0, 34.0]), EngineConstants())
    out = evaluate_passes(scene, placed, np.array([BALL_TYPES["driven"].control]), EngineConstants(), PASS_SAMPLES)
    assert out.receiver[0] != scene.passer


def _crossing_height(path: np.ndarray, origin: np.ndarray, aim_y: float) -> float:
    dist = float(np.hypot(PITCH_X - origin[0], aim_y - origin[1]))
    d = np.hypot(*(path[:, :2] - origin).T)
    k = int(np.argmax(d >= dist))
    return float(np.interp(dist, d[k - 1 : k + 1], path[k - 1 : k + 1, 2]))


@pytest.mark.parametrize("aim_z", [2.30, 2.34, 2.40, 2.526])
@pytest.mark.parametrize(("speed", "x"), [(14.0, PITCH_X - 2.525), (18.0, PITCH_X - 2.525), (22.0, 80.0)])
def test_a_shot_node_crosses_the_bar_line_on_its_aims_side(aim_z, speed, x):
    origin = np.array([x, GOAL_Y])
    paths, found = shot_node_paths("shot:placed", speed, origin, [(GOAL_Y, aim_z)], EngineConstants())
    if found[0]:
        assert (_crossing_height(paths[0], origin, GOAL_Y) <= GOAL_INNER_HEIGHT) == (aim_z <= GOAL_INNER_HEIGHT)


def test_the_launch_choice_searches_every_candidate(engine):
    # Eight launches spread over the 72 candidates missed one with P 0.355 and chose P 0.284.
    passer, receiver = (53.61, 22.28), (79.31, 32.04)
    scene = _scene([passer, receiver], [(58.5, 29.42), (72.09, 29.94), (100.0, 66.0), (104.0, GOAL_Y)], def_gk=3)
    origin, aim = np.array(passer), np.array(receiver)
    dist = float(np.hypot(*(aim - origin)))
    consts = engine.consts
    idx = candidate_launches("driven", dist, consts)
    placed = place_paths("driven", idx, origin, aim, consts)
    p = evaluate_passes(scene, placed, np.full(len(idx), BALL_TYPES["driven"].control), consts, PASS_SAMPLES).p
    best = int(idx[pick_launch(placed.pos, p, origin, dist)])
    label = engine.label_option(scene, Option("driven", receiver))
    grid, _ = launch_table("driven", consts)
    assert tuple(grid[best]) == label.launch


def test_ground_nodes_past_the_fastest_ground_launch_take_their_own_speed():
    # At 18 m/s, the fastest ground launch, targets at 14.00 m and 16.06 m both got the 18 m/s path.
    consts = EngineConstants()
    origin, aim = np.array([30.0, 34.0]), np.array([45.0, 34.0])
    grid, _ = launch_table("ground", consts)
    launch = int(np.flatnonzero(grid[:, 0] == 18.0)[0])
    targets = np.array([[44.0, 34.0], [45.0, 34.0], [46.06, 34.0]])
    paths = perturbed_launch_paths("ground", launch, origin, aim, targets, consts)
    assert paths.speed[0, 0] < paths.speed[1, 0] < paths.speed[2, 0]
    assert paths.speed[1, 0] == pytest.approx(18.0)
    nominal = place_paths("ground", np.array([launch]), origin, aim, consts)
    t_aim = np.interp(15.0, np.hypot(*(nominal.pos[0, :, :2] - origin).T), SAMPLE_TIMES)
    at = [np.interp(t_aim, SAMPLE_TIMES, np.hypot(*(paths.pos[r, :, :2] - origin).T)) for r in range(3)]
    np.testing.assert_allclose(at, [14.0, 15.0, 16.06], atol=0.1)


def test_a_chip_node_past_the_hardest_kick_falls_short_and_keeps_its_own_speeds():
    consts = EngineConstants()
    origin = np.array([10.0, 34.0])
    grid, _ = launch_table("lofted:chip", consts)
    launch = int(np.flatnonzero(grid[:, 0] == grid[:, 0].max())[0])
    reach = float(launch_table("lofted:chip", consts)[1].landing[launch])
    aim = origin + (reach, 0.0)
    targets = np.array([aim, origin + (reach * 1.05, 0.0), origin + (90.0, 0.0)])
    paths = perturbed_launch_paths("lofted:chip", launch, origin, aim, targets, consts)
    hardest = node_table("lofted:chip", float(grid[launch, 1]), consts)
    # The far node is the hardest kick itself, unscaled: it falls short of its target.
    np.testing.assert_allclose(paths.pos[2, :, 0] - origin[0], hardest.pos[-1, :, 0], atol=1e-9)
    np.testing.assert_allclose(paths.speed[2], hardest.speed[-1])
    assert hardest.landing[-1] < 90.0
    # A node within reach is a blend of two integrated launches, and its first step matches its launch speed.
    step = np.linalg.norm(paths.pos[1, 1] - paths.pos[1, 0])
    assert paths.speed[1, 0] > paths.speed[0, 0]
    assert step / DT_SAMPLE == pytest.approx(paths.speed[1, 0], rel=0.1)


def test_a_chip_reports_the_speed_it_is_kicked_at():
    # A 24 m chip reported its grid speed, 16.00 m/s, while its central execution path was kicked at 17.85 m/s.
    scene = _open_play([(40.0, 34.0), (64.0, 34.0)], [(52.0, 30.0), (90.0, 20.0)])
    origin, aim = scene.ball.astype(float), np.array([64.0, 34.0])
    label = Engine().label_option(scene, Option("lofted:chip", tuple(aim)))
    grid, _ = launch_table("lofted:chip", EngineConstants())
    launch = int(np.flatnonzero(grid[:, 1] == label.launch[1])[0])
    central = perturbed_launch_paths("lofted:chip", launch, origin, aim, aim[None], EngineConstants())
    assert label.launch[0] == pytest.approx(central.speed[0, 0])
    assert label.launch[0] > grid[:, 0].max()


@pytest.mark.parametrize("ball", ["ground", "driven", "curved:left"])
@pytest.mark.parametrize("dist", [12.0, 24.0, 40.0])
def test_a_launch_solved_again_at_its_own_aim_is_the_launch_itself(ball, dist):
    consts = EngineConstants()
    origin, aim = np.array([30.0, 34.0]), np.array([30.0 + dist, 34.0])
    for i in candidate_launches(ball, dist, consts):
        nominal = place_paths(ball, np.array([i]), origin, aim, consts)
        kept, solved, speeds = solved_launches(ball, np.array([i]), origin, aim, consts)
        again = perturbed_launch_paths(ball, int(i), origin, aim, aim[None], consts)
        np.testing.assert_allclose(again.pos, nominal.pos, atol=1e-9)
        np.testing.assert_allclose(solved.pos, nominal.pos)
        assert speeds[0] == launch_table(ball, consts)[0][i, 0]


def test_a_pass_with_only_the_passer_visible_has_no_receiver_and_is_infeasible():
    # A space pass chose the passer as its receiver at time 0 and reported feasible=True.
    scene = _open_play([(50.0, 34.0)], [(70.0, 20.0)])
    label = Engine().label_option(scene, Option("ground", (65.0, 30.0)))
    assert not label.feasible
    assert label.receiver is None
    assert label.p == 0.0
    placed = place_paths("ground", np.array([0]), scene.ball.astype(float), np.array([65.0, 30.0]), EngineConstants())
    with pytest.raises(ValueError, match="no teammate"):
        evaluate_passes(scene, placed, np.array([BALL_TYPES["ground"].control]), EngineConstants())


def test_one_reach_call_over_both_teams_gives_each_teams_own_times():
    scene = _scene([(30.0, 34.0), (45.0, 20.0)], [(40.0, 30.0), (60.0, 50.0), (104.0, GOAL_Y)],
                   att_vel=[(3.0, 1.0), (-2.0, 4.0)], def_vel=[(0.0, -5.0), (6.0, 0.0), (0.0, 0.0)], def_gk=2)  # fmt: skip
    points = np.array([[50.0, 34.0], [35.0, 10.0], [70.0, 60.0]])
    both = reach_time(scene.attackers + scene.defenders, points, 0.25)
    np.testing.assert_array_equal(both[:2], reach_time(scene.attackers, points, 0.25))
    np.testing.assert_array_equal(both[2:], reach_time(scene.defenders, points, 0.25))
    assert (scene.attackers + scene.defenders).is_gk.tolist() == [False, False, False, False, True]


def test_a_reception_too_unlikely_for_an_absolute_cutoff_still_takes_the_best_arrival(engine):
    # Nine defenders stand along the lane, so the chance to get the ball past all of them is below 1e-7 everywhere.
    # An absolute 1e-7 cutoff moved the arrival from 54.92 m at 2.70 s back to 40.52 m at 1.35 s.
    defenders = [(21 + 3.5 * i, 34 + (-1) ** i * 0.25) for i in range(9)] + [(96.0, 29.0), (97.0, 38.0)]
    scene = _scene([(20.0, 34.0), (55.0, 34.0)], defenders)
    label = engine.label_option(scene, Option("ground", (55.0, 34.0)))
    assert label.receiver == 1
    assert label.arrival_time == pytest.approx(2.7)
    assert label.arrival[0] == pytest.approx(54.9177, abs=1e-3)


def test_a_nonfinite_coordinate_raises_instead_of_giving_a_nan_label(engine):
    # A defender at (40, NaN) gave V and EV NaN; a NaN aim or velocity must also raise.
    good = _scene([(30.0, 34.0), (50.0, 34.0)], [(45.0, 30.0), (104.0, GOAL_Y)], def_gk=1)
    assert all(math.isfinite(lab.ev) for lab in engine.label(good, [Option("ground", (50.0, 34.0))]))
    bad = _scene([(30.0, 34.0), (50.0, 34.0)], [(40.0, math.nan), (104.0, GOAL_Y)], def_gk=1)
    with pytest.raises(ValueError, match="defender"):
        engine.label(bad, [Option("ground", (50.0, 34.0))])
    with pytest.raises(ValueError, match="aim"):
        engine.label(good, [Option("ground", (50.0, math.inf))])
    moving = _scene([(30.0, 34.0), (50.0, 34.0)], [(45.0, 30.0), (104.0, GOAL_Y)], def_vel=[(math.nan, 0), (0, 0)])
    with pytest.raises(ValueError, match="vel"):
        engine.label(moving, [Option("shot:power")])


def test_an_impossible_option_says_so_on_its_label(engine):
    # A one-centimetre ground pass has no launch: four zeros that are not an outcome, flagged feasible=False.
    scene = _scene([(60.0, 34.0), (90.0, 34.0)], [(65.0, 34.0), (75.0, 34.0)], att_vel=[(2.0, 0.0), (0.0, 0.0)])
    real, impossible = engine.label(scene, [Option("ground", (90.0, 34.0)), Option("ground", (60.01, 34.0))])
    assert real.feasible and not impossible.feasible
    assert (impossible.p, impossible.v, impossible.c, impossible.ev) == (0.0, 0.0, 0.0, 0.0)


def test_the_offside_tolerance_does_not_move_the_halfway_line():
    # Receivers at x 54 and 50 are 9 m and 5 m beyond the second-last defender; the passer stands at x 40.
    # The 3 m tolerance covers tracking error at the defender line; it must not make x 54 an own-half position.
    scene = _scene([(40.0, 34.0), (54.0, 34.0), (50.0, 20.0)], [(45.0, 30.0), (44.0, 40.0)])
    assert offside_mask(scene, 3.0).tolist() == [False, True, False]
    assert offside_mask(scene, 0.0).tolist() == [False, True, False]
    # Within the tolerance of the defender line: onside.
    near = _scene([(40.0, 34.0), (64.0, 34.0)], [(62.0, 30.0), (61.5, 40.0)])
    assert offside_mask(near, 3.0).tolist() == [False, False]
    # The no-offside switch still clears every position.
    scene.offside_line = math.inf
    assert not offside_mask(scene, 3.0).any()


def test_the_capped_reach_predicate_agrees_with_the_reference_reach_time():
    # Two shortcuts accepted these: a calibration defender (reference 0.10169 s, limit 0.100001 s) and a standing
    # player 4 mm from the point (reference 0.04 s, limit 0.01 s).
    cases = [
        (
            (14.699996948242188, 31.099998474121094, 0.0666554793715477, 0.0999959334731102),
            (5.68, 5.517, 6.484),
            (14.694326520531732, 31.095287190030177),
            0.100001,
        ),
        ((50.0, 30.0, 0.0, 0.0), (8.0, 5.0, 7.0), (50.004, 30.0), 0.01),
    ]
    for (hx, hy, vx, vy), (vm, a, d), goal, limit in cases:
        team = Team(
            np.array([[hx, hy]]), np.array([[vx, vy]]), np.array([vm]), np.array([a]), np.array([d]), np.array([False])
        )
        ref = float(reach_time_pairs(team, np.array([0]), np.array([goal]), 0.0)[0])
        assert ref > limit
        assert not _reach_one_capped(hx, hy, vx, vy, vm, a, d, *goal, 0.0, limit)
    # Random pairs: the predicate is the reference comparison.
    rng = np.random.default_rng(3)
    n = 3000
    vel = rng.normal(0, 3, (n, 2)) * (rng.random((n, 1)) < 0.8)
    team = Team(
        np.zeros((n, 2)), vel, rng.uniform(4, 9.5, n), rng.uniform(3, 8, n), rng.uniform(4, 9, n), np.zeros(n, bool)
    )
    goal = rng.normal(0, 1.5, (n, 2)) * rng.choice([0.01, 1.0], (n, 1))
    for reaction in (0.0, 0.25):
        ref = reach_time_pairs(team, np.arange(n), goal, reaction)
        limit = ref + rng.choice([-1, 1], n) * rng.uniform(1e-4, 0.03, n)
        got = [
            _reach_one_capped(
                *(vel[i] * reaction),  # the player's position after the reaction drift
                *vel[i],
                team.top_speed[i],
                team.max_acc[i],
                team.max_dec[i],
                *goal[i],
                reaction,
                limit[i],
            )
            for i in range(n)
        ]
        np.testing.assert_array_equal(got, ref <= limit)


def test_the_float32_reach_prefilter_keeps_the_float64_reach_bound():
    # A defender at 1 m/s behind the passer, 0.5 mm beyond his straight-line reach bound at the first sample in play
    # and farther at every later one: the float32 filter's 1 mm margin admitted him, and his interception chance at
    # that sample moved P.
    consts = EngineConstants(reaction=0.0)
    origin, aim = np.array([30.0, 34.0]), np.array([60.0, 34.0])
    idx = candidate_launches("ground", 30.0, consts)[:1]
    placed = place_paths("ground", idx, origin, aim, consts)
    t1 = SAMPLE_TIMES[PASS_SAMPLES[1]]
    first = placed.pos[0, PASS_SAMPLES[1], :2]
    behind = first - np.array([(t1 + 5.5 * consts.timing_scale) * 1.0 + 0.0005, 0.0])
    att = Team.build([tuple(origin), (60.0, 34.0)])
    far = Team.build([(100.0, 10.0), (104.0, GOAL_Y)], gk=1)
    slow = Team(
        np.array([behind]), np.zeros((1, 2)), np.array([1.0]), np.array([1.0]), np.array([7.0]), np.array([False])
    )
    control = np.array([BALL_TYPES["ground"].control])
    p0 = evaluate_passes(Scene(att, far, 0), placed, control, consts, PASS_SAMPLES).p
    p1 = evaluate_passes(Scene(att, slow + far, 0), placed, control, consts, PASS_SAMPLES).p
    assert p1[0] == p0[0]


def test_the_attack_score_lower_bound_holds_for_slow_players():
    # A player at 1 m/s top speed already touches a point 4 mm away; the old bound said 3 ms.
    rng = np.random.default_rng(5)
    n = 4000
    pos = rng.uniform(20, 80, (n, 2))
    vel = rng.normal(0, 2, (n, 2))
    team = Team(pos, vel, rng.uniform(1, 9, n), rng.uniform(2, 8, n), rng.uniform(3, 9, n), np.zeros(n, bool))
    goal = pos + rng.normal(0, 1, (n, 2)) * rng.choice([0.002, 0.1, 3.0], (n, 1))
    for reaction in (0.0, 0.2):
        start = pos + vel * reaction
        fastest = np.maximum(team.top_speed, np.hypot(*vel.T))
        lb = _reach_lower_bound64(start, fastest, goal, reaction)
        assert (lb <= reach_time_pairs(team, np.arange(n), goal, reaction) + 1e-12).all()
    slow = Team(
        np.array([[50.0, 30.0]]),
        np.array([[1.0, 0.0]]),
        np.array([1.0]),
        np.array([5.0]),
        np.array([7.0]),
        np.array([False]),
    )
    lb = _reach_lower_bound64(slow.pos, np.array([1.0]), np.array([[50.004, 30.0]]), 0.0)
    assert lb[0] <= reach_time_pairs(slow, np.array([0]), np.array([[50.004, 30.0]]), 0.0)[0]

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
