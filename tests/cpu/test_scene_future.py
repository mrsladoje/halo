"""The simple scene futures of PRD §6.1: the fallbacks and baselines of the learned movement model."""

import numpy as np
import pytest

from halo_sport.kscev import PITCH_X, Scene, Team
from halo_sport.scene_future import PITCH_MARGIN, ConstantVelocityFuture, FrameFuture, GridFuture


def _scene() -> Scene:
    att = Team.build([(50.0, 34.0), (103.0, 10.0)], [(0.0, 0.0), (8.0, 0.0)])
    dfn = Team.build([(60.0, 30.0), (104.0, 34.0)], [(-2.0, 1.0), (0.0, 0.0)], gk=1)
    return Scene(att, dfn, 0)


def test_horizon_zero_returns_the_frame_exactly():
    scene = _scene()
    for future in (FrameFuture(scene), ConstantVelocityFuture(scene)):
        assert future.at(0.0) is scene


def test_constant_velocity_moves_players_and_stays_near_the_pitch():
    scene = _scene()
    later = ConstantVelocityFuture(scene).at(1.0)
    np.testing.assert_allclose(later.defenders.pos[0], (58.0, 31.0))
    assert later.attackers.pos[1, 0] == pytest.approx(PITCH_X + PITCH_MARGIN)
    np.testing.assert_array_equal(scene.attackers.pos[1], (103.0, 10.0))


def test_a_grid_future_blends_the_two_grid_scenes_around_a_time():
    """Between two grid times the scene is the linear blend of theirs, so a future linear in time is read exactly;
    the inner future is read only at grid times, and a grid time gives its own scene."""
    scene = _scene()
    inner = ConstantVelocityFuture(scene)
    reads = []
    inner_at = inner.at
    object.__setattr__(inner, "at", lambda t: reads.append(t) or inner_at(t))
    grid = GridFuture(inner)
    later = grid.at(0.33)
    np.testing.assert_allclose(later.defenders.pos[0], (60.0 - 0.66, 30.0 + 0.33), atol=1e-12)
    np.testing.assert_allclose(later.defenders.vel[0], (-2.0, 1.0), atol=1e-12)
    assert sorted(set(reads)) == [0.3, 0.4]
    assert grid.at(0.33) is later
    on_grid = grid.at(0.7)
    assert reads[-1] == 0.7 and on_grid.defenders.pos[0] == pytest.approx((58.6, 30.7))


def test_times_that_differ_by_float_error_read_one_scene():
    """A contact time computed two ways (``29 * 0.05`` and its rounding ``1.45``) reads one blended scene, and
    ``3 * 0.1`` reads the grid scene at ``0.3`` itself."""
    reads = []
    inner = ConstantVelocityFuture(_scene())
    inner_at = inner.at
    object.__setattr__(inner, "at", lambda t: reads.append(t) or inner_at(t))
    grid = GridFuture(inner)
    assert 29 * 0.05 != 1.45 and 3 * 0.1 != 0.3
    assert grid.at(29 * 0.05) is grid.at(1.45)
    grid.at(3 * 0.1)
    assert reads[-1] == 0.3 and set(reads) == {1.4, 1.5, 0.3}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
