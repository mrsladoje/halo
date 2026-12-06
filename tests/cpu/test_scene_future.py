"""The simple scene futures of PRD §6.1: the fallbacks and baselines of the learned movement model."""

import numpy as np
import pytest

from halo_sport.kscev import PITCH_X, Scene, Team
from halo_sport.scene_future import PITCH_MARGIN, ConstantVelocityFuture, FrameFuture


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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
