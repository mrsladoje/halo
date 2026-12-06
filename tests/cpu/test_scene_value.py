"""The fitted scene-value model on top of xT: features, leave-one-match-out scores, the gain over xT."""

import numpy as np
import pytest

from halo_sport.kscev import PITCH_X, EngineConstants, Scene, Team
from halo_sport.scene_value import (
    GOAL,
    cone_points,
    held_out_scores,
    point_features,
    scene_features,
    space_ahead,
)

CONSTS = EngineConstants()


def _scene(defender_x: float) -> Scene:
    att = Team.build([(60.0, 34.0), (70.0, 30.0)], [(0.0, 0.0), (3.0, 0.0)])
    dfn = Team.build([(defender_x, 34.0), (104.0, 34.0)], [(-2.0, 0.0), (0.0, 0.0)], gk=1)
    return Scene(att, dfn, 0)


def test_cone_points_lie_toward_goal_within_the_radius():
    point = np.array([80.0, 20.0])
    pts = cone_points(point, 10.0)
    dist = np.hypot(*(pts - point).T)
    assert dist.max() <= 10.0 + 1e-9
    to_goal = (GOAL - point) / np.hypot(*(GOAL - point))
    cos = ((pts - point) @ to_goal) / dist
    assert cos.min() >= np.cos(np.radians(30.0)) - 1e-9


def test_space_ahead_shrinks_when_a_defender_stands_in_the_cone():
    point = np.array([70.0, 30.0])
    open_space = space_ahead(_scene(defender_x=40.0), point, 10.0, CONSTS)
    blocked = space_ahead(_scene(defender_x=76.0), point, 10.0, CONSTS)
    assert open_space > blocked


def test_scene_features_count_defenders_goal_side_and_bypassed():
    near = scene_features(_scene(defender_x=78.0), np.array([70.0, 30.0]), 1, 50.0, 0.4, CONSTS)
    far = scene_features(_scene(defender_x=65.0), np.array([70.0, 30.0]), 1, 50.0, 0.4, CONSTS)
    assert near["def_goal_side"] == 1 and far["def_goal_side"] == 0
    assert far["def_bypassed"] == 1 and near["def_bypassed"] == 0
    assert near["receiver_to_goal"] > 0
    assert near["closing_speed"] > 0 > far["closing_speed"]


def test_point_features_are_larger_angles_nearer_goal():
    close, far = point_features(np.array([PITCH_X - 8.0, 34.0])), point_features(np.array([60.0, 34.0]))
    assert close["goal_distance"] == pytest.approx(8.0)
    assert close["goal_angle"] > far["goal_angle"]


def test_held_out_scores_find_a_planted_feature_and_ignore_noise():
    rng = np.random.default_rng(0)
    n, groups = 4000, np.repeat(np.arange(10), 400).astype(str)
    offset = np.log(rng.uniform(0.01, 0.2, n))
    signal, noise = rng.normal(size=n), rng.normal(size=n)
    y = rng.random(n) < 1 / (1 + np.exp(-(-1.0 + offset + 1.0 * signal)))
    with_signal = held_out_scores(np.column_stack([signal, noise]), offset, y, groups, "logistic")
    noise_only = held_out_scores(noise[:, None], offset, y, groups, "logistic")
    corr = np.corrcoef(with_signal - offset, signal)[0, 1]
    assert corr > 0.9
    assert np.std(noise_only - offset) < 0.2


def test_held_out_ridge_scores_a_match_without_its_own_target():
    rng = np.random.default_rng(1)
    n, groups = 1000, np.repeat(np.arange(5), 200).astype(str)
    x = rng.normal(size=(n, 1))
    y = 2.0 * x[:, 0] + rng.normal(0, 0.1, n)
    y_poisoned = y.copy()
    y_poisoned[groups == "0"] = 100.0
    clean = held_out_scores(x, np.zeros(n), y, groups, "ridge")
    poisoned = held_out_scores(x, np.zeros(n), y_poisoned, groups, "ridge")
    np.testing.assert_allclose(clean[groups == "0"], poisoned[groups == "0"])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
