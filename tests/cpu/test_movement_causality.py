"""No future data before a cutoff: perturbing every sample after a cutoff leaves everything computed at or before it
unchanged, for the 10 Hz resampling, the ball tokens, the query ball, the learned model's intents per knot and the
calibrated physics."""

from types import SimpleNamespace

import numpy as np
import pytest

from halo_sport.fit_value_shape import resolve_query_ball
from halo_sport.kscev import EngineConstants, Scene, Team
from halo_sport.movement import (
    DEFAULT_CONFIG,
    KNOTS,
    PATH_DT,
    TAU_OBS,
    WEIGHTS,
    BallPath,
    CalibratedPhysics,
    MovementModel,
    Network,
    SceneContext,
    backward_velocity,
    past_interp,
    random_weights,
)
from halo_sport.movement_data import resample_past

CONSTS = EngineConstants(reaction=0.0)
SAMPLE_DT = 0.04
N_SAMPLES = 101


def _models() -> list[MovementModel]:
    models = [MovementModel(Network(random_weights(DEFAULT_CONFIG, seed=3), DEFAULT_CONFIG), CONSTS)]
    if WEIGHTS.exists():
        models.append(MovementModel.load(consts=CONSTS))
    return models


def _scene(seed: int) -> Scene:
    rng = np.random.default_rng(seed)
    att = Team.build(rng.uniform((15, 8), (95, 60), (11, 2)), rng.normal(0, 2.5, (11, 2)), gk=0, consts=CONSTS)
    dfn = Team.build(rng.uniform((15, 8), (95, 60), (11, 2)), rng.normal(0, 2.5, (11, 2)), gk=0, consts=CONSTS)
    return Scene(att, dfn, 5)


def _samples(scene: Scene, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    steps = rng.normal(0.0, 0.5, (N_SAMPLES, 3)) * np.array([1.0, 1.0, 0.1])
    steps[0] = np.append(scene.ball, 0.0)
    xyz = np.cumsum(steps, axis=0)
    xyz[:, 2] = np.abs(xyz[:, 2])
    return xyz


def _after(xyz: np.ndarray, cutoff: float) -> np.ndarray:
    """The samples with every one strictly after ``cutoff`` moved by 1 m (and 0.5 m up)."""
    out = xyz.copy()
    late = np.arange(len(xyz)) * SAMPLE_DT > cutoff + 1e-9
    out[late] += np.array([1.0, -1.0, 0.5])
    return out


def test_resampling_to_10hz_reads_no_later_raw_frame():
    rng = np.random.default_rng(0)
    raw = rng.normal(size=(60, 4, 2))
    factor = 2.5
    out = resample_past(raw, factor, 20)
    for i in range(20):
        moved = raw.copy()
        moved[int(np.floor(i * factor + 1e-9)) + 1 :] += 1.0
        np.testing.assert_array_equal(resample_past(moved, factor, 20)[i], out[i])
    np.testing.assert_allclose(out[::2], raw[::5][:10])


def test_past_interpolation_and_backward_velocity_read_no_later_sample():
    rng = np.random.default_rng(1)
    t_src = np.arange(30) * 0.05
    x = rng.normal(size=(30, 3))
    times = np.linspace(0.0, 1.4, 57)
    base = past_interp(times, t_src, x)
    vel = backward_velocity(x, 0.05)
    for j in range(1, 29):
        moved = x.copy()
        moved[j + 1 :] += 1.0
        keep = times <= t_src[j] + 1e-9
        np.testing.assert_array_equal(past_interp(times, t_src, moved)[keep], base[keep])
        np.testing.assert_array_equal(backward_velocity(moved, 0.05)[: j + 1], vel[: j + 1])
    np.testing.assert_allclose(past_interp(t_src, t_src, x), x)


@pytest.mark.parametrize("cutoff", [0.0, 0.15, 0.45, 0.85, 2.35])
def test_ball_tokens_and_query_ball_read_no_later_sample(cutoff):
    scene = _scene(0)
    xyz = _samples(scene, 0)
    moved = _after(xyz, cutoff)
    path, path_moved = (BallPath.from_samples(x, SAMPLE_DT, 3.0) for x in (xyz, moved))
    keep = path.times <= cutoff + 1e-9
    np.testing.assert_array_equal(path_moved.xyz[keep], path.xyz[keep])
    np.testing.assert_array_equal(path_moved.vel[keep], path.vel[keep])

    times = np.arange(N_SAMPLES) * SAMPLE_DT
    xyz_gaps = xyz.copy()
    xyz_gaps[[3, 4, 9, 20]] = np.nan
    moved_gaps = _after(xyz_gaps, cutoff)
    grid = np.arange(41) * PATH_DT
    q = SimpleNamespace(ball_times=times, ball_xyz=xyz_gaps, scene=scene)
    q_moved = SimpleNamespace(ball_times=times, ball_xyz=moved_gaps, scene=scene)
    keep = grid <= cutoff + 1e-9
    np.testing.assert_array_equal(resolve_query_ball(q_moved, grid)[keep], resolve_query_ball(q, grid)[keep])


@pytest.mark.parametrize("model", _models())
def test_each_knot_intent_reads_the_ball_only_up_to_its_reveal_time(model):
    for seed in range(3):
        scene = _scene(seed)
        xyz = _samples(scene, seed)
        enc = model.encode(scene, SceneContext.from_scene(scene))
        base = model.intents(enc, [BallPath.from_samples(xyz, SAMPLE_DT, 3.0)])[0]
        for k, t_k in enumerate(KNOTS):
            reveal = t_k - model.network.tau_obs
            moved = model.intents(enc, [BallPath.from_samples(_after(xyz, max(reveal, 0.0)), SAMPLE_DT, 3.0)])[0]
            for name in ("goal", "effort", "spread"):
                np.testing.assert_allclose(getattr(moved, name)[:, k], getattr(base, name)[:, k], atol=1e-9)


@pytest.mark.parametrize("model", _models())
def test_learned_and_physics_futures_ignore_the_ball_after_the_last_reveal(model):
    last = KNOTS[-1] - TAU_OBS
    physics = CalibratedPhysics(np.ones((2, 2)) * 0.4, np.full((2, 2), 0.2), TAU_OBS, 2.0, 0.15, 1.0)
    for seed in range(3):
        scene = _scene(seed)
        xyz = _samples(scene, seed)
        paths = [BallPath.from_samples(x, SAMPLE_DT, 3.0) for x in (xyz, _after(xyz, last))]
        learned = model.futures(scene, paths)
        phys = physics.futures(scene, paths, None, [None, None], CONSTS)
        for t in (0.3, 1.0, 2.0, 3.0, 4.0):
            for a, b in (learned, phys):
                np.testing.assert_allclose(b.raw(t)[0], a.raw(t)[0], atol=1e-9)


def test_physics_centroid_shift_reads_the_ball_only_up_to_t_seen():
    physics = CalibratedPhysics(np.ones((2, 2)) * 0.4, np.zeros((2, 2)), TAU_OBS, 2.0, 0.0, 1.0)
    scene = _scene(4)
    xyz = _samples(scene, 4)
    for t_seen in (0.15, 0.45, 0.85, 1.35):
        a = BallPath.from_samples(xyz, SAMPLE_DT, 3.0)
        b = BallPath.from_samples(_after(xyz, t_seen), SAMPLE_DT, 3.0)
        for side in (0, 1):
            np.testing.assert_array_equal(
                physics.centroid_shift(b, side, t_seen + 0.6, t_seen),
                physics.centroid_shift(a, side, t_seen + 0.6, t_seen),
            )


@pytest.mark.parametrize("model", _models())
def test_predicted_scene_pos_and_vel_read_no_later_ball_observation(model):
    """Ŝ(t) position and velocity depend only on ball samples at or before max(t - tau_obs, 0): perturbing the ball
    path after max(t - tau_obs, 0) (and in particular at 0.10 s when reading t = 0.08 s or 0.10 s) leaves both pos
    and vel identical."""
    scene = _scene(2)
    xyz = _samples(scene, 2)
    base_path = BallPath.from_samples(xyz, SAMPLE_DT, 3.0)
    for t in (0.08, 0.10, 0.25, 0.35, 0.70, 1.20):
        cutoff = max(t - model.network.tau_obs, 0.0)
        moved_path = BallPath.from_samples(_after(xyz, cutoff), SAMPLE_DT, 3.0)
        f_base, f_moved = model.futures(scene, [base_path, moved_path])
        s_base, s_moved = f_base.at(t), f_moved.at(t)
        for team in ("attackers", "defenders"):
            np.testing.assert_allclose(getattr(s_moved, team).pos, getattr(s_base, team).pos, atol=1e-12)
            np.testing.assert_allclose(getattr(s_moved, team).vel, getattr(s_base, team).vel, atol=1e-12)

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
