"""Guarantees of the movement model (PRD §6.1 "Tests"): horizon 0, pitch margin, causality, mirror, reachability,
the PyTorch twin of the kinematics, and contest players on their chase paths."""

import warnings
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from halo_sport import movement as mv
from halo_sport import tracking_data as td
from halo_sport.fit_value_shape import QueryFuture, resolve_query_ball
from halo_sport.kscev import (
    _SIM_DT,
    BALL_TYPES,
    PITCH_X,
    PITCH_Y,
    SAMPLE_TIMES,
    Engine,
    EngineConstants,
    Option,
    Scene,
    Team,
    ValueModel,
    evaluate_passes,
    pass_value,
    place_paths,
    reach_time_pairs,
    shot_plan,
)
from halo_sport.movement import (
    _REACH_SLACK,
    DEFAULT_CONFIG,
    DT,
    HORIZON_END,
    KNOT_ENDS,
    KNOTS,
    OBS_NOISE,
    WEIGHTS,
    BallPath,
    CalibratedPhysics,
    Contest,
    Draw,
    MovementModel,
    Network,
    PassFutures,
    SceneContext,
    _checked,
    ball_features,
    closed_rollout,
    contest_players,
    history_features,
    knot_visibility,
    mirror_scene,
    pass_plan,
    path_features,
    player_features,
    prefetch,
    random_weights,
    rollout,
)
from halo_sport.scene_future import PITCH_MARGIN, BatchedFuture, FrameFuture, prefetch_times

CONSTS = EngineConstants(reaction=0.0)
TIMES = (0.05, 0.1, 0.2, 0.3, 0.45, 0.8, 1.3, 2.0, 2.7, 3.5, 4.0)


def _models() -> list[MovementModel]:
    models = [MovementModel(Network(random_weights(DEFAULT_CONFIG, seed=3), DEFAULT_CONFIG), CONSTS)]
    if WEIGHTS.exists():
        models.append(MovementModel.load(consts=CONSTS))
    return models


MODELS = _models()


def _scene(seed: int, edge: bool = False) -> Scene:
    rng = np.random.default_rng(seed)
    lo, hi = ((0.5, 0.5), (PITCH_X - 0.5, PITCH_Y - 0.5)) if edge else ((15.0, 8.0), (95.0, 60.0))
    speeds = 6.0 if edge else 2.5
    att = Team.build(rng.uniform(lo, hi, (11, 2)), rng.normal(0, speeds, (11, 2)), gk=0, consts=CONSTS)
    dfn = Team.build(rng.uniform(lo, hi, (11, 2)), rng.normal(0, speeds, (11, 2)), gk=0, consts=CONSTS)
    for team in (att, dfn):
        speed = np.linalg.norm(team.vel, axis=1, keepdims=True)
        team.vel = np.where(speed > 7.0, team.vel * 7.0 / speed, team.vel)
    return Scene(att, dfn, 5)


def _path(scene: Scene, aim, t_control: float = 1.5) -> BallPath:
    start = scene.ball
    xs = np.linspace(0.0, 1.0, 101)[:, None]
    xy = start + xs * (np.asarray(aim) - start)
    return BallPath.from_samples(np.column_stack([xy, np.zeros(101)]), sample_dt=0.04, control_time=t_control)


@pytest.mark.parametrize("model", MODELS)
def test_horizon_zero_returns_the_frame_exactly(model):
    scene = _scene(0)
    path = _path(scene, (80.0, 20.0))
    assert model.future(scene, path).at(0.0) is scene
    assert CalibratedPhysics().futures(scene, [path], consts=CONSTS)[0].at(0.0) is scene


@pytest.mark.parametrize("model", MODELS)
def test_no_position_lies_beyond_the_pitch_margin(model):
    for seed in range(6):
        scene = _scene(seed, edge=True)
        rng = np.random.default_rng(seed)
        draw = Draw(float(rng.uniform()), rng.normal(0, 3.0, (22, 2)))
        futures = model.futures(scene, [_path(scene, (100.0, 2.0)), _path(scene, (5.0, 66.0))], draw=draw)
        futures += CalibratedPhysics().futures(scene, [_path(scene, (104.0, 67.0))], consts=CONSTS)
        for future in futures:
            for t in TIMES:
                s = future.at(t)
                for team in (s.attackers, s.defenders):
                    assert np.all(team.pos >= -PITCH_MARGIN - 1e-9)
                    assert np.all(team.pos <= (PITCH_X + PITCH_MARGIN + 1e-9, PITCH_Y + PITCH_MARGIN + 1e-9))


@pytest.mark.parametrize("model", MODELS)
def test_every_predicted_position_is_reachable_in_time(model):
    for seed in range(6):
        scene = _scene(seed, edge=seed % 2 == 1)
        rng = np.random.default_rng(seed + 100)
        draw = Draw(float(rng.uniform()), rng.normal(0, 2.0, (22, 2)))
        contest = [Contest(0, 2, (60.0, 30.0)), Contest(1, 4, (55.0, 33.0))]
        futures = model.futures(scene, [_path(scene, (70.0, 30.0))], draw=draw, contests=[contest])
        futures += CalibratedPhysics().futures(scene, [_path(scene, (30.0, 60.0))], consts=CONSTS)
        joint = Team(
            np.concatenate([scene.attackers.pos, scene.defenders.pos]),
            np.concatenate([scene.attackers.vel, scene.defenders.vel]),
            np.concatenate([scene.attackers.top_speed, scene.defenders.top_speed]),
            np.concatenate([scene.attackers.max_acc, scene.defenders.max_acc]),
            np.concatenate([scene.attackers.max_dec, scene.defenders.max_dec]),
            np.concatenate([scene.attackers.is_gk, scene.defenders.is_gk]),
        )
        for future in futures:
            for t in TIMES:
                s = future.at(t)
                pos = np.concatenate([s.attackers.pos, s.defenders.pos])
                times = reach_time_pairs(joint, np.arange(len(pos)), pos, CONSTS.reaction)
                assert np.all(times <= t + 1e-6), (seed, t, times - t)


@pytest.mark.parametrize("model", MODELS)
def test_mirrored_scene_gives_the_mirrored_prediction(model):
    for seed in range(4):
        scene = _scene(seed)
        rng = np.random.default_rng(seed)
        z = rng.normal(0, 1.0, (22, 2))
        draw = Draw(float(rng.uniform()), z)
        draw_m = Draw(draw.u, z * (1.0, -1.0))
        aim = np.array([75.0, 22.0])
        contest = [Contest(0, 3, (70.0, 25.0)), Contest(1, 6, (66.0, 26.0))]
        contest_m = [Contest(c.side, c.index, (c.point[0], PITCH_Y - c.point[1])) for c in contest]
        f = model.futures(scene, [_path(scene, aim)], draw=draw, contests=[contest])[0]
        mirror = mirror_scene(scene)
        fm = model.futures(mirror, [_path(mirror, (aim[0], PITCH_Y - aim[1]))], draw=draw_m, contests=[contest_m])[0]
        for t in TIMES:
            a, b = f.at(t), fm.at(t)
            for ta, tb in ((a.attackers, b.attackers), (a.defenders, b.defenders)):
                np.testing.assert_allclose(ta.pos[:, 0], tb.pos[:, 0], atol=1e-9, rtol=0)
                np.testing.assert_allclose(ta.pos[:, 1], PITCH_Y - tb.pos[:, 1], atol=1e-9, rtol=0)
                np.testing.assert_allclose(ta.vel * (1, -1), tb.vel, atol=1e-9, rtol=0)


@pytest.mark.parametrize("model", MODELS)
def test_players_outside_the_contest_sets_ignore_the_option_up_to_0_3_s(model):
    for seed in range(4):
        scene = _scene(seed)
        rng = np.random.default_rng(seed)
        draw = Draw(float(rng.uniform()), rng.normal(0, 1.0, (22, 2)))
        contests = [[Contest(0, 1, (80.0, 15.0)), Contest(1, 2, (78.0, 17.0))], [Contest(0, 7, (40.0, 55.0))]]
        paths = [_path(scene, (80.0, 15.0), 1.2), _path(scene, (40.0, 55.0), 2.0)]
        f1, f2 = model.futures(scene, paths, draw=draw, contests=contests)
        free_att = np.setdiff1d(np.arange(11), [1, 7])
        free_def = np.setdiff1d(np.arange(11), [2])
        for t in np.arange(1, 7) * DT:
            a, b = f1.at(t), f2.at(t)
            np.testing.assert_array_equal(a.attackers.pos[free_att], b.attackers.pos[free_att])
            np.testing.assert_array_equal(a.defenders.pos[free_def], b.defenders.pos[free_def])
        later = f1.at(1.5).defenders.pos[free_def] - f2.at(1.5).defenders.pos[free_def]
        if model is MODELS[-1] and len(MODELS) > 1:
            assert np.abs(later).max() > 1e-3, "the trained model should react to the ball after the reveal"


@pytest.mark.parametrize("run_through", [False, True])
def test_pytorch_twin_matches_the_numpy_kinematics(run_through):
    torch = pytest.importorskip("torch")
    from halo_sport.train_movement import torch_rollout  # noqa: PLC0415 - torch is optional in this environment

    rng = np.random.default_rng(0)
    n = 1000
    pos = rng.uniform((0, 0), (PITCH_X, PITCH_Y), (n, 2))
    vel = rng.normal(0, 3.0, (n, 2))
    goals = pos[None] + rng.normal(0, 12.0, (6, n, 2))
    effort = rng.uniform(0.05, 1.0, (6, n))
    vmax = rng.uniform(6.0, 9.0, n)
    acc = rng.uniform(4.0, 7.0, n)
    dec = rng.uniform(5.0, 8.0, n)
    chase = rng.uniform(size=n) < 0.3
    p_np, v_np = rollout(pos, vel, goals, effort, vmax, acc, dec, chase, 80, reaction=0.1, run_through=run_through)
    arrays = {"pos": pos, "vel": vel, "goals": goals, "effort": effort, "vmax": vmax, "acc": acc, "dec": dec}
    t = {k: torch.tensor(x, dtype=torch.float64) for k, x in arrays.items()}
    p_t, v_t = torch_rollout(
        t["pos"], t["vel"], t["goals"], t["effort"], t["vmax"], t["acc"], t["dec"], torch.tensor(chase), 80, 0.1,
        run_through,
    )  # fmt: skip
    assert np.abs(p_t.numpy() - p_np).max() <= 1e-4
    assert np.abs(v_t.numpy() - v_np).max() <= 1e-4


def test_a_run_through_player_never_overshoots_an_early_knot_goal():
    """Goals he could reach early: a run-through player paces to reach each one at its knot's end and never passes
    it (an overshoot turns him back, and the turn's 1/distance term blew the training gradients up to inf)."""
    pos = np.array([[30.0, 34.0]])
    goals = np.array([[[30.0 + 3.0 * end, 34.0]] for end in KNOT_ENDS])  # 3 m/s of progress, cap 0.8 * 8 m/s
    args = (pos, np.zeros((1, 2)), goals, np.full((len(KNOTS), 1), 0.8), 8.0, 5.0, 6.0, np.zeros(1, bool), 80)
    x = rollout(*args, run_through=True)[0][:, 0, 0]
    for k in range(len(KNOTS) - 1):
        inside = slice(int(round(KNOTS[k] / DT)) + 1, int(round(KNOT_ENDS[k] / DT)) + 1)
        assert x[inside].max() <= goals[k, 0, 0] + 1e-9
    assert x[int(round(KNOT_ENDS[3] / DT))] > goals[3, 0, 0] - 1.0  # he keeps up with them


def test_a_run_through_player_keeps_his_pace_through_an_early_knot_goal():
    """With ``run_through`` a player brakes only for the last knot's goal: at an earlier knot's end he is still at
    his wanted speed, where the stopping kinematics have slowed him towards that goal."""
    n_steps = 80
    pos = np.array([[30.0, 34.0]])
    goals = np.array([[[30.0 + 4.0 * end, 34.0]] for end in KNOT_ENDS])  # 4 m/s of progress per knot
    args = (pos, np.zeros((1, 2)), goals, np.full((len(KNOTS), 1), 0.7), 8.0, 5.0, 6.0, np.zeros(1, bool), n_steps)
    stopping = np.linalg.norm(rollout(*args)[1][:, 0], axis=1)
    through = np.linalg.norm(rollout(*args, run_through=True)[1][:, 0], axis=1)
    step = int(round(KNOTS[5] / DT))  # the start of the last knot, 2.5 s
    assert stopping[step] < 4.0
    assert through[step] == pytest.approx(0.7 * 8.0)
    last = int(round(HORIZON_END / DT))
    assert through[last] == 0.0  # he still stops for the last goal


@pytest.mark.parametrize("model", MODELS)
def test_contest_players_sit_on_their_chase_paths(model):
    scene = _scene(7)
    receiver, defender = 2, 3
    point = (scene.attackers.pos[receiver] + scene.defenders.pos[defender]) / 2 + (4.0, 0.0)
    contest = [Contest(0, receiver, tuple(point)), Contest(1, defender, tuple(point))]
    future = model.futures(scene, [_path(scene, point)], contests=[contest])[0]
    # Each contest player runs to the point at full effort, as the reach-time model has him, and then stands on it.
    for side, i, team in ((0, receiver, scene.attackers), (1, defender, scene.defenders)):
        t_reach = float(reach_time_pairs(team, np.array([i]), np.array([point]), CONSTS.reaction)[0])
        at = future.at(t_reach + 0.25)
        got = (at.attackers if side == 0 else at.defenders).pos[i]
        np.testing.assert_allclose(got, point, atol=1e-6)
        # On the way he follows the full-effort chase rollout (the default closed form) wherever the reach-time model
        # can reach it in time.
        alone = closed_rollout(
            team.pos[i], team.vel[i], np.broadcast_to(point, (6, 2)), np.ones(6), team.top_speed[i],
            team.max_acc[i], team.max_dec[i], True, 60,
        )[0]  # fmt: skip
        for step in range(2, 60, 3):
            s = future.at(step * DT)
            got = (s.attackers if side == 0 else s.defenders).pos[i]
            t_alone = float(reach_time_pairs(team, np.array([i]), alone[step][None], CONSTS.reaction)[0])
            if t_alone <= step * DT + 1e-6:
                np.testing.assert_allclose(got, alone[step], atol=1e-9)


def test_contest_set_holds_the_receiver_and_the_defender_in_the_lane():
    att = Team.build([(30.0, 34.0), (55.0, 34.0)], consts=CONSTS)
    dfn = Team.build([(43.0, 35.5), (45.0, 60.0), (100.0, 34.0)], gk=2, consts=CONSTS)
    scene = Scene(att, dfn, 0)
    ball = BALL_TYPES["ground"]
    placed = place_paths(ball.name, np.array([4]), scene.ball, np.array([55.0, 34.0]), CONSTS)
    out = evaluate_passes(scene, placed, np.array([ball.control]), CONSTS)
    contest = contest_players(
        scene, placed.pos[0], out.samples, out.intercept[0], int(out.receiver[0]), int(out.arrival[0]), CONSTS
    )
    sides = {(c.side, c.index) for c in contest}
    assert (0, 1) in sides
    assert (1, 0) in sides
    assert (1, 1) not in sides and (1, 2) not in sides
    lane = next(c for c in contest if (c.side, c.index) == (1, 0))
    assert 30.0 < lane.point[0] <= 55.0
    assert SAMPLE_TIMES[out.arrival[0]] > 0


@pytest.mark.parametrize("model", MODELS)
def test_mode_probabilities_replay_bit_for_bit_however_the_scenes_are_encoded(model):
    """A draw picks its mode against the cumulative probabilities: they must not move by a rounding difference."""
    scene = _scene(3)
    context = SceneContext.from_scene(scene)
    own, mirrored = model.encode(scene, context)
    np.testing.assert_array_equal(own.prob, model.network.encode(scene, context).prob)
    np.testing.assert_array_equal(mirrored.prob, model.network.encode(mirror_scene(scene), context.mirrored()).prob)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


def test_value_and_cost_read_the_predicted_scene():
    att = Team.build([(40.0, 34.0), (70.0, 34.0)], consts=CONSTS)
    dfn = Team.build([(80.0, 34.0), (100.0, 34.0)], gk=1, consts=CONSTS)
    scene = Scene(att, dfn, 0)
    point = np.array([70.0, 34.0])
    model = ValueModel()
    legacy = pass_value(scene, point, 1.5, CONSTS, model)
    assert pass_value(scene, point, 1.5, CONSTS, model, None) == legacy
    # A defender goal-side of the arrival point who is far away at the arrival no longer counts as goal-side.
    moved = Scene(att, Team.build([(30.0, 5.0), (100.0, 34.0)], gk=1, consts=CONSTS), 0)
    assert pass_value(scene, point, 1.5, CONSTS, model, FrameFuture(moved)) > pass_value(
        scene, point, 1.5, CONSTS, model, FrameFuture(scene)
    )
    engine = Engine(CONSTS, model, futures=PassFutures(MODELS[-1], CONSTS))
    for label in engine.label(scene, [Option("ground", (70.0, 34.0)), Option("lofted:long", (85.0, 20.0))]):
        assert 0.0 <= label.v <= 95.0 and 0.0 <= label.c <= 95.0


@pytest.mark.parametrize("source", [*MODELS, CalibratedPhysics()])
def test_a_shot_plan_gets_a_future_with_the_ball_loose(source):
    """A shot plan ends where the ball crosses the goal line, and its future builds with no receiver or contest."""
    scene = _scene(3)
    t = SAMPLE_TIMES[:, None]
    path = np.column_stack([scene.ball + t * np.array([25.0, 0.0]), np.full(len(t), 0.3)])
    plan = shot_plan(path)
    assert plan.receiver == -1 and path[plan.arrival, 0] >= PITCH_X > path[plan.arrival - 1, 0]
    future = PassFutures(source, CONSTS)(scene, [plan])[0]
    later = future.at(1.0)
    assert len(later.attackers) == len(scene.attackers) and np.isfinite(later.defenders.pos).all()


@pytest.mark.parametrize("model", MODELS)
def test_a_learned_future_computes_the_times_it_is_given_in_one_batch(model, monkeypatch):
    """``prefetch_times`` reaches the learned future: one batched check fills every time, and reads then hit it."""
    scene = _scene(9)
    future = model.futures(scene, [_path(scene, (70.0, 40.0))])[0]
    assert isinstance(future, BatchedFuture)
    prefetch_times(future, np.array([1.0, 0.3, 1.0, 2.5]))
    assert sorted(future._cache) == [0.3, 1.0, 2.5]
    batched = future.at(2.5)
    monkeypatch.setattr("halo_sport.movement.prefetch", lambda *a: pytest.fail("a prefetched time is checked again"))
    assert future.at(2.5) is batched and future.at(0.3) is not None


@pytest.mark.parametrize("model", MODELS)
def test_covariance_is_a_valid_covariance_that_covers_the_mode_spread(model):
    scene = _scene(9)
    path = _path(scene, (70.0, 40.0))
    future = model.futures(scene, [path], covariance=True)[0]
    for t in (0.3, 1.0, 2.5, 4.0):
        cov = future.covariance(t)
        assert cov.shape == (22, 2, 2)
        np.testing.assert_allclose(cov, cov.transpose(0, 2, 1), atol=1e-12)
        floor = OBS_NOISE**2 * (model.covariance_scale.at(t) if model.covariance_scale else 1.0)
        assert np.linalg.eigvalsh(cov).min() >= floor - 1e-9  # the (scaled) tracking noise is the floor
    with pytest.raises(ValueError):
        model.future(scene, path).covariance(1.0)


def test_query_ball_gaps_are_filled_and_a_nan_path_is_refused():
    scene = _scene(4)
    times = np.arange(41) * 0.1
    xyz = np.column_stack([scene.ball[0] + 10 * times, np.full(41, scene.ball[1]), np.zeros(41)])
    xyz[5:30] = np.nan
    query = SimpleNamespace(scene=scene, ball_times=times, ball_xyz=xyz)
    filled = resolve_query_ball(query, times)
    assert np.isfinite(filled).all()
    np.testing.assert_allclose(filled[:, 0], scene.ball[0] + 10 * times)
    query = SimpleNamespace(scene=scene, ball_times=times, ball_xyz=np.full((41, 3), np.nan))
    np.testing.assert_allclose(resolve_query_ball(query, times)[:, :2], np.tile(scene.ball, (41, 1)))
    with pytest.raises(ValueError):
        BallPath.from_samples(xyz, sample_dt=0.1)


def _assert_finite_future(future) -> None:
    prefetch([future], [list(np.arange(41) * 0.1)])
    for t in np.arange(41) * 0.1:
        scene = future.at(float(t))
        assert np.isfinite(scene.attackers.pos).all() and np.isfinite(scene.defenders.pos).all(), t


def test_calibrated_physics_has_no_nan_on_1000_real_calibration_passes():
    """Session D's queries of real calibration passes, raw ball gaps included: every position at every 0.1 s in
    [0, 4] s is finite. Calibration pass 6823 of the eighth SkillCorner match misses 39 of its 41 ball samples."""
    gm = pytest.importorskip("halo_sport.gate1a_movement")
    try:
        events = gm.load_passes(td.SC_CALIBRATION)
    except FileNotFoundError:
        pytest.skip("SkillCorner calibration data not present")
    factory = QueryFuture("physics", gm.fitted_engine().consts)
    gap = next(e for e in events if e.rp.match_id == td.SC_CALIBRATION[7] and e.rp.frame == 6823)
    query = gm.build_query(gap)
    assert np.isnan(query.ball_xyz).any(axis=1).sum() >= 30
    _assert_finite_future(factory(query))
    for event in events[:: max(1, len(events) // 1000)][:1000]:
        _assert_finite_future(factory(gm.build_query(event)))


@pytest.mark.parametrize("history", [0, 1])
def test_pytorch_twin_matches_the_numpy_network(history):
    """The trained PyTorch network and the NumPy inference network give the same intents and mode probabilities."""
    torch = pytest.importorskip("torch")
    from halo_sport import train_movement as tm  # noqa: PLC0415 - torch is optional in this environment

    config = dict(DEFAULT_CONFIG, history=history)
    net_t = tm.TorchNet(config, seed=2).double()
    with torch.no_grad():
        for p in net_t.parameters():
            p.add_(0.05 * torch.randn_like(p))
    net_n = Network(net_t.export(), config)
    scene = _scene(6)
    rng = np.random.default_rng(6)
    context = SceneContext(
        rng.normal(0, 8, (11, 2)), rng.normal(0, 8, (11, 2)), 3.0, past_disp=rng.normal(0, 3, (22, 2))
    )
    path = _path(scene, (85.0, 15.0), 1.2)
    it = net_n.decode([net_n.encode(scene, context)], [path])[0]

    vis = knot_visibility(path.times, config["tau_obs"])
    feats = player_features(scene, context)
    hist = history_features(scene, context)
    w = tm.Windows(
        *(
            torch.as_tensor(x)[None]
            for x in (
                feats, np.ones(22, bool), ball_features(scene, context), path_features(path),
                np.concatenate([scene.attackers.pos, scene.defenders.pos]),
                np.concatenate([scene.attackers.vel, scene.defenders.vel]),
                np.ones((22, 3)), np.zeros((22, 40, 2)), np.ones((22, 40), bool), hist, np.ones(22, bool),
                np.zeros(22, bool), np.zeros((), bool), np.zeros((), int),
            )
        )
    )  # fmt: skip
    with torch.no_grad():
        logp, *_ = tm.predict(net_t, w, torch.as_tensor(vis), torch.ones(1, dtype=torch.long), 0.0)
        feats_t = torch.cat([w.feats, w.hist], -1) if history else w.feats
        _, out = net_t(feats_t, w.mask, w.ball, w.path, torch.as_tensor(vis))
    scale = config["goal_scale"]
    lead = np.asarray([t + tm.GOAL_LEAD for t in tm.KNOT_ENDS])[None, :, None, None]
    pos = w.pos[0].numpy()[None, None]
    goal_t = pos + w.vel[0].numpy()[None, None] * lead + scale * out[0, ..., :2].numpy()
    np.testing.assert_allclose(it.goal, goal_t, atol=1e-3)
    np.testing.assert_allclose(it.prob, np.exp(logp[0].numpy()), atol=1e-5)


def test_scene_context_handles_empty_defenders_without_warning():
    """A perceived scene with zero visible defenders produces empty finite slots without a Mean-of-empty-slice warning."""
    scene = Scene(Team.build([[50.0, 34.0], [60.0, 30.0]]), Team.build(np.zeros((0, 2))), 0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        ctx = SceneContext.from_scene(scene)
    assert ctx.def_slot.shape == (0, 2) and np.isfinite(ctx.att_slot).all()


def test_v2_network_causality_mirror_and_mlx_parity():
    from halo_sport.movement import V2_DEFAULT_CONFIG  # noqa: PLC0415

    cfg = dict(
        V2_DEFAULT_CONFIG,
        dec_layers=2,
        dec_ff=160,
        dec_no_pre_ff=1,
        dec_act="relu",
        tau_obs=0.21,
        run_through=1,
        goal_lead=0.0,
    )
    w = random_weights(cfg, seed=11)
    model = MovementModel(Network(w, cfg), CONSTS)
    scene = _scene(9)
    rng = np.random.default_rng(9)
    ctx = SceneContext(rng.normal(0, 8, (11, 2)), rng.normal(0, 8, (11, 2)), 2.5, past_disp=rng.normal(0, 3, (22, 2)))
    path = _path(scene, (82.0, 20.0), 1.4)

    # Mirror equivariance
    z = rng.normal(0, 1.0, (22, 2))
    f1 = model.futures(scene, [path], ctx, draw=Draw(0.31, z))[0]
    f2 = model.futures(mirror_scene(scene), [path.mirrored()], ctx.mirrored(), draw=Draw(0.31, z * (1.0, -1.0)))[0]
    for t in (0.3, 1.0, 2.5):
        a, b = f1.at(t), f2.at(t)
        for ta, tb in ((a.attackers, b.attackers), (a.defenders, b.defenders)):
            np.testing.assert_allclose(ta.pos[:, 0], tb.pos[:, 0], atol=1e-9, rtol=0)
            np.testing.assert_allclose(ta.pos[:, 1], PITCH_Y - tb.pos[:, 1], atol=1e-9, rtol=0)

    # Strict knot causality
    enc = model.encode(scene, ctx)
    xyz = np.column_stack([scene.ball + np.linspace(0, 1, 81)[:, None] * np.array([25.0, -10.0]), np.zeros(81)])
    base = model.intents(enc, [BallPath.from_samples(xyz, DT, 1.5)])[0]
    for k, t_k in enumerate(KNOTS):
        moved_xyz = xyz.copy()
        moved_xyz[np.arange(len(xyz)) * DT > max(t_k - cfg["tau_obs"], 0.0) + 1e-9] += np.array([4.0, -4.0, 1.0])
        mv = model.intents(enc, [BallPath.from_samples(moved_xyz, DT, 1.5)])[0]
        for field in ("goal", "effort", "spread"):
            np.testing.assert_allclose(getattr(mv, field)[:, k], getattr(base, field)[:, k], atol=1e-9)

    # NumPy <-> MLX parity (when MLX is installed)
    mx = pytest.importorskip("mlx.core")
    from halo_sport.train_movement_mlx import network_v2  # noqa: PLC0415

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        vis_np = knot_visibility(path.times, cfg["tau_obs"])
        n_path = int(np.flatnonzero(vis_np.any(axis=0)).max()) + 1
        net = model.network
        e0 = net.encode(scene, ctx)
        it0 = net.decode([e0], [path])[0]
        w_mx = {
            "feats": mx.array(player_features(scene, ctx)[None].astype(np.float32)),
            "hist": mx.array(history_features(scene, ctx)[None].astype(np.float32)),
            "mask": mx.ones((1, 22), dtype=mx.bool_),
            "ball": mx.array(ball_features(scene, ctx)[None].astype(np.float32)),
            "path": mx.array(path_features(path)[:n_path][None].astype(np.float32)),
            "pos": mx.array(np.concatenate([scene.attackers.pos, scene.defenders.pos])[None].astype(np.float32)),
            "vel": mx.array(np.concatenate([scene.attackers.vel, scene.defenders.vel])[None].astype(np.float32)),
            "kin": mx.array(
                np.column_stack(
                    [
                        np.concatenate([scene.attackers.top_speed, scene.defenders.top_speed]),
                        np.concatenate([scene.attackers.max_acc, scene.defenders.max_acc]),
                        np.concatenate([scene.attackers.max_dec, scene.defenders.max_dec]),
                    ]
                )[None].astype(np.float32)
            ),
        }
        p_mx = {k: mx.array(v.astype(np.float32)) for k, v in w.items()}
        logits_m, out_m = network_v2(p_mx, cfg, w_mx, mx.array(vis_np[:, :n_path]))
        l_m = np.array(logits_m)[0]
        prob_m = np.exp(l_m - l_m.max())
        prob_m /= prob_m.sum()
        lead = (np.asarray(KNOT_ENDS) + cfg["goal_lead"])[None, :, None, None]
        pos = np.concatenate([scene.attackers.pos, scene.defenders.pos])
        vel = np.concatenate([scene.attackers.vel, scene.defenders.vel])
        goal_m = pos[None, None] + vel[None, None] * lead + cfg["goal_scale"] * np.array(out_m)[0, ..., :2]
        np.testing.assert_allclose(e0.prob, prob_m, atol=1e-5)
        np.testing.assert_allclose(it0.goal, goal_m, atol=1e-4)
    finally:
        mx.set_default_device(prev_dev)


def test_a_ball_path_rejects_nonfinite_or_unordered_tokens_and_cannot_be_changed_later():
    path = BallPath.from_samples(np.column_stack([np.linspace(30, 60, 31), np.full(31, 34.0), np.zeros(31)]), 0.1)
    nan_height = path.xyz.copy()
    nan_height[-1, 2] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        BallPath(path.times, nan_height, path.vel, path.possession)
    order = np.arange(len(path.times))
    order[[0, -1]] = order[[-1, 0]]
    with pytest.raises(ValueError, match="increase"):
        BallPath(*(getattr(path, k)[order] for k in ("times", "xyz", "vel", "possession")))
    with pytest.raises(ValueError):
        path.xyz[-1, 2] = np.nan


def test_a_checked_position_is_reachable_by_the_reference_reach_time():
    # A standing player and a point 4 mm away at 0.01 s: the reference needs 0.04 s, so the point is moved back.
    team = Team.build([(50.0, 30.0)])
    pos = _checked(team, np.array([0]), np.array([[50.004, 30.0]]), np.array([0.01]), 0.0)
    assert reach_time_pairs(team, np.array([0]), pos, 0.0)[0] <= 0.01 + _REACH_SLACK
    # Random players and free positions near the continuous estimate's edge.
    rng = np.random.default_rng(11)
    n = 2000
    team = Team.build(rng.uniform((20, 10), (80, 58), (n, 2)), rng.normal(0, 3, (n, 2)))
    who = np.arange(n)
    t = rng.uniform(0.02, 0.6, n)
    free = team.pos + team.vel * t[:, None] + rng.normal(0, 1, (n, 2)) * t[:, None] * 3
    for reaction in (0.0, 0.25):
        tt = t + reaction
        pos = _checked(team, who, free, tt, reaction)
        assert (reach_time_pairs(team, who, pos, reaction) <= tt + _REACH_SLACK + 1e-9).all()


def test_pass_futures_reuse_an_encoding_only_for_unchanged_inputs_and_roll_out_with_the_callers_constants():
    model = MODELS[0]
    scene = _scene(4)
    plan = pass_plan(CONSTS, scene, scene.attackers.pos[2], ["ground"])[1]

    def positions(f):
        return f(scene, [plan])[0].at(1.0).defenders.pos.copy()

    reused = PassFutures(model, CONSTS, SceneContext.from_scene(scene))
    positions(reused)
    # The same scene object with its defenders moved in place, and the same context object changed in place.
    scene.defenders.pos[:, 1] = PITCH_Y - scene.defenders.pos[:, 1]
    np.testing.assert_array_equal(positions(reused), positions(replace(reused)))
    reused.context.att_slot[:] += 4.0
    np.testing.assert_array_equal(positions(reused), positions(replace(reused)))
    # A model loaded with other constants rolls out with the engine's constants that PassFutures carries.
    late = replace(CONSTS, reaction=0.25)
    other = MovementModel(model.network, CONSTS)
    mine = MovementModel(model.network, late)
    np.testing.assert_array_equal(
        positions(PassFutures(other, late, reused.context)), positions(PassFutures(mine, late, reused.context))
    )


def test_a_defender_who_touches_a_fast_pass_between_samples_after_the_closest_approach_contests_it():
    # A 25 m/s ground pass sampled every 50 ms. At the closest approach (0.525 s) the standing defender needs
    # 0.525071 s, but at 0.5279 s he needs only 0.526518 s: a real contact the two-projection search missed.
    att = Team.build([(40.0, 34.0), (65.0, 34.0)])
    t = SAMPLE_TIMES[:21]
    path = np.column_stack([40 + 25 * t, np.full(21, 34.0), np.zeros(21)])
    intercept = np.zeros(21)
    intercept[11] = 0.25
    scene = Scene(att, Team.build([(53.125, 34.68925)]), 0)
    got = contest_players(scene, path, np.arange(21), intercept, 1, 20, CONSTS)
    chase = [c for c in got if c.side == 1]
    assert len(chase) == 1
    assert 0.525 < chase[0].until < 0.55
    t_hit = chase[0].until
    assert reach_time_pairs(scene.defenders, np.array([0]), np.array([chase[0].point]), 0.0)[0] <= t_hit + 1e-9


def test_a_defender_cannot_be_assigned_a_sideways_point_out_of_his_two_dimensional_reach():
    # Running at 8 m/s along x, he would have to be 1.936 m off his drift line at 0.7 s; braking and turning at
    # 7 m/s^2 in 50 ms steps reaches at most 1.8425 m.
    dfn = Team.build([[40.0, 34.0]], [[8.0, 0.0]])
    end = np.array([43.886, 34.9])
    t = SAMPLE_TIMES[:15]
    path = np.column_stack([end[0] - 20 * (0.7 - t), np.full(15, end[1]), np.zeros(15)])
    scene = Scene(Team.build([path[0, :2], end]), dfn, 0)
    mass = np.zeros(15)
    mass[-1] = 0.99
    got = contest_players(scene, path, np.arange(15), mass, 1, 14, EngineConstants(reaction=0.0))
    for c in got:
        if c.side == 1:
            off = np.asarray(c.point) - (dfn.pos[0] + c.until * dfn.vel[0])
            assert np.hypot(*off) <= 7 * 0.05 * 0.05 * 14 * 15 / 2 + 0.005 + 1e-6


def test_a_legal_discrete_braking_path_can_be_at_its_point():
    """Codex round 2 (physics_edge): 14 steps of full braking from 8 m/s (the step controller brakes before each
    step's move) end at x = 43.7625 at 0.7 s; the occupancy test wanted the continuous 43.885 and refused it."""
    team = Team.build([[40.0, 34.0]], [[8.0, 0.0]])
    dec = float(team.max_dec[0])
    n = 14
    v, x = 8.0, 40.0
    for _ in range(n):
        v -= dec * _SIM_DT
        x += v * _SIM_DT
    t = n * _SIM_DT
    assert mv._can_be_at(team, np.array([0]), np.array([[x, 34.0]]), np.array([t]), 0.0).all()
    # Still a bound: half a metre short of the braking path is out of reach.
    assert not mv._can_be_at(team, np.array([0]), np.array([[x - 0.5, 34.0]]), np.array([t]), 0.0).any()


def test_a_sampled_future_spreads_as_the_scaled_covariance_says():
    """Codex round 2 (movement_edges): the covariance scale changed the reported covariance (x 0.873 at 1 s) but not
    one sampled position. A draw's offset from the reference future now grows by sqrt(scale(t))."""
    rng = np.random.default_rng(3875)
    scene = Scene(
        Team.build(rng.uniform([30, 15], [75, 53], (11, 2)), rng.normal(0, 0.5, (11, 2)), gk=0),
        Team.build(rng.uniform([30, 15], [75, 53], (11, 2)), rng.normal(0, 0.5, (11, 2)), gk=0),
        0,
    )
    t = np.arange(mv.N_PATH) * mv.PATH_DT
    path = BallPath.from_samples(np.column_stack((scene.ball + np.outer(t, [5.0, -3.0]), t * 0.5)), 0.1, 2.0)
    model = MovementModel.load()
    assert model.covariance_scale is not None
    unscaled = MovementModel(model.network, model.consts)
    draw = Draw(0.4, rng.standard_normal((22, 2)))
    for h in (1.0, 4.0):
        ref = unscaled.future(scene, path).at(h)
        free = unscaled.future(scene, path, draw=draw).at(h)
        scaled = model.future(scene, path, draw=draw).at(h)
        k = np.sqrt(model.covariance_scale.at(h))
        assert k != pytest.approx(1.0, abs=0.01)
        for team in ("attackers", "defenders"):
            want = getattr(ref, team).pos + k * (getattr(free, team).pos - getattr(ref, team).pos)
            np.testing.assert_allclose(getattr(scaled, team).pos, want, atol=1e-6)

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
