"""Calibration helpers, kinematics fit and loaders of PRD §6.1 on synthetic data (no tracking files needed)."""

import math

import numpy as np
import pytest

from halo_sport.calibration import (
    apply_beta_map,
    auc,
    brier,
    fit_beta_map,
    fit_logistic,
    fit_monotone_beta_map,
    match_folds,
    reliability,
    two_fold,
)
from halo_sport.kscev import calibrated_p
from halo_sport.tracking_data import Tracking, lead_aim, played_aim, player_kinematics, savgol_coefficients


def _track(pos: np.ndarray, ball: np.ndarray | None = None, fps: float = 25.0) -> Tracking:
    n, m = pos.shape[:2]
    return Tracking(
        source="test",
        match_id="t",
        fps=fps,
        period=np.ones(n, np.int8),
        ball=np.zeros((n, 3), np.float32) if ball is None else ball,
        pos=pos,
        detected=np.ones((n, m), bool),
        player_ids=np.array([str(i) for i in range(m)]),
        team=np.zeros(m, np.int8),
        is_gk=np.zeros(m, bool),
        group=np.array(["midfield"] * m),
    )


def test_auc_and_brier_on_known_cases():
    y = np.array([0, 0, 1, 1])
    assert auc(np.array([0.1, 0.2, 0.8, 0.9]), y) == 1.0
    assert auc(np.array([0.9, 0.8, 0.2, 0.1]), y) == 0.0
    assert auc(np.array([0.5, 0.5, 0.5, 0.5]), y) == 0.5
    assert brier(np.array([1.0, 0.0]), np.array([1, 0])) == 0.0


def test_logistic_fit_recovers_the_slope():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, (20000, 1))
    y = rng.uniform(size=20000) < 1 / (1 + np.exp(-(0.5 + 2.0 * x[:, 0])))
    model = fit_logistic(x, y, l2=0.0)
    assert model.coef[1] / model.scale[0] == pytest.approx(2.0, abs=0.1)
    assert model.coef[0] - model.coef[1] * model.mean[0] / model.scale[0] == pytest.approx(0.5, abs=0.1)


def test_beta_map_fixes_a_biased_probability_and_keeps_the_order():
    rng = np.random.default_rng(1)
    true = rng.uniform(0.05, 0.99, 20000)
    y = (rng.uniform(size=20000) < true).astype(float)
    biased = true**2  # too pessimistic
    mapping = fit_beta_map(biased, y)
    fixed = apply_beta_map(biased, mapping)
    assert brier(fixed, y) < brier(biased, y) - 0.01
    order = np.argsort(biased)
    assert np.all(np.diff(fixed[order]) >= -1e-12)
    for p in (0.0, 0.3, 0.9, 1.0):
        assert calibrated_p(p, mapping) == pytest.approx(float(apply_beta_map(np.array([p]), mapping)[0]))
    assert calibrated_p(0.37, (1.0, 1.0, 0.0)) == 0.37
    out = two_fold(fit_beta_map, apply_beta_map, biased, y, np.arange(len(y)) % 7)
    assert brier(out, y) < brier(biased, y)


def test_the_monotone_beta_map_never_falls_where_the_full_beta_fit_does():
    """Goals that rise slower than ``p`` at the top: the full beta fit turns down there (``b < 0``); the monotone map
    drops that term, keeps the order and stays close in log loss."""
    rng = np.random.default_rng(2)
    p = rng.uniform(0.01, 0.9, 40000)
    q = 1 / (1 + np.exp(-(0.3 + 1.3 * np.log(p) - np.log1p(-p) * -0.9)))
    y = (rng.uniform(size=len(p)) < q).astype(float)
    a, b, _ = fit_beta_map(p, y)
    assert b < 0
    grid = np.linspace(0.01, 0.99, 99)
    assert np.any(np.diff(apply_beta_map(grid, fit_beta_map(p, y))) < 0)
    mapping = fit_monotone_beta_map(p, y)
    assert min(mapping[:2]) >= 0 and mapping[0] > 0
    assert np.all(np.diff(apply_beta_map(grid, mapping)) >= 0)
    full = brier(apply_beta_map(p, fit_beta_map(p, y)), y)
    assert brier(apply_beta_map(p, mapping), y) < full + 0.002


def test_the_monotone_beta_map_is_the_base_rate_when_p_says_nothing_useful():
    rng = np.random.default_rng(3)
    p = rng.uniform(0.05, 0.95, 20000)
    y = (rng.uniform(size=len(p)) < 0.6 - 0.4 * p).astype(float)
    mapping = fit_monotone_beta_map(p, y)
    assert mapping[:2] == (0.0, 0.0)
    assert apply_beta_map(np.array([0.2, 0.8]), mapping) == pytest.approx([y.mean()] * 2)


def _nll(p, y, mapping):
    q = np.clip(apply_beta_map(p, mapping), 1e-12, 1 - 1e-12)
    return -float(np.sum(y * np.log(q) + (1 - y) * np.log(1 - q)))


def test_a_bound_the_free_map_breaks_binds_and_no_feasible_map_does_better():
    rng = np.random.default_rng(4)
    p = rng.uniform(0.01, 0.9, 5000)
    y = (rng.uniform(size=len(p)) < 0.6 * p).astype(float)
    free = fit_monotone_beta_map(p, y)
    assert fit_monotone_beta_map(p, y, [(0.4, 0.05, 0.9)]) == pytest.approx(free)
    assert apply_beta_map(np.array([0.4]), free)[0] < 0.3
    bound = fit_monotone_beta_map(p, y, [(0.4, 0.3, 1.0)])
    assert apply_beta_map(np.array([0.4]), bound)[0] == pytest.approx(0.3, abs=1e-6)
    for step in rng.normal(size=(200, 3)) * 0.05:
        other = tuple(np.add(bound, step))
        if min(other[:2]) >= 0 and apply_beta_map(np.array([0.4]), other)[0] >= 0.3:
            assert _nll(p, y, other) >= _nll(p, y, bound) - 1e-6
    with pytest.raises(ValueError, match="no monotone beta map"):
        fit_monotone_beta_map(p, y, [(0.4, 0.5, 1.0), (0.6, 0.0, 0.4)])


def test_two_fold_never_puts_a_match_on_both_sides():
    groups = np.array(["b", "a", "c", "a", "b", "d", "c"])
    fold = match_folds(groups)
    for g in np.unique(groups):
        assert len(set(fold[groups == g])) == 1
    assert set(fold) == {0, 1}
    # Each fold is predicted only from the other fold's matches: the fit sees the training fold's mean.
    y = np.array([1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0])
    out = two_fold(lambda x, yt: yt.mean(), lambda x, m: np.full(len(x), m), np.zeros(7), y, groups)
    for k in (0, 1):
        assert np.all(out[fold == k] == y[fold != k].mean())
    with pytest.raises(ValueError, match="at least 2 matches"):
        match_folds(["a", "a"])


def test_match_folds_deal_the_matches_in_turn():
    groups = np.repeat(["m1", "m2", "m3", "m4", "m5", "m6", "m7"], 3)
    fold = match_folds(groups, 3)
    for g in np.unique(groups):
        assert len(set(fold[groups == g])) == 1
    assert [int((fold == k).sum()) // 3 for k in range(3)] == [3, 2, 2]
    with pytest.raises(ValueError, match="at least 8 matches"):
        match_folds(groups, 8)


def test_two_fold_keeps_each_match_in_one_fold():
    seen = []

    def fit(x, y):
        seen.append(set(x[:, 0].tolist()))
        return None

    groups = np.repeat(["m1", "m2", "m3", "m4"], 5)
    x = np.column_stack([np.repeat([1.0, 2.0, 3.0, 4.0], 5)])
    two_fold(fit, lambda x, m: np.zeros(len(x)), x, np.zeros(20), groups)
    assert seen[0].isdisjoint(seen[1])
    assert seen[0] | seen[1] == {1.0, 2.0, 3.0, 4.0}
    with pytest.raises(ValueError):
        two_fold(fit, lambda x, m: np.zeros(len(x)), x, np.zeros(20), np.repeat("m1", 20))


def test_reliability_bins_count_every_prediction():
    p = np.linspace(0, 1, 101)
    rows = reliability(p, p > 0.5)
    assert sum(r[3] for r in rows) == 101
    assert len(rows) == 10


def test_savgol_derivative_is_exact_on_a_parabola():
    dt = 0.04
    t = np.arange(-4, 5) * dt
    coef = savgol_coefficients(9, 2, 1, dt)
    x = 3.0 + 2.0 * t + 1.5 * t**2
    assert float(coef @ x) == pytest.approx(2.0, abs=1e-9)


def test_kinematics_of_a_sprint_with_a_tracking_jump():
    fps = 25.0
    # Accelerate at 4 m/s^2 to 8 m/s, run, then brake at 6 m/s^2; repeated for 30 minutes of play.
    one = []
    v = 0.0
    for phase, (acc, steps) in enumerate([(4.0, 50), (0.0, 100), (-6.0, 34), (0.0, 116)]):
        for _ in range(steps):
            v = min(8.0, max(0.0, v + acc / fps))
            one.append(v)
        del phase
    speed = np.tile(one, 150)
    x = np.cumsum(speed) / fps
    pos = np.stack([x % 100, np.zeros_like(x)], axis=1)[:, None, :].astype(np.float32)
    # Wrapping at 100 m makes jumps of 100 m; they must not count as sprints.
    k = player_kinematics(_track(pos), min_minutes=1)["0"]
    assert k.top_speed == pytest.approx(8.0, abs=0.2)
    assert k.max_acc == pytest.approx(4.0, abs=0.6)
    assert k.max_dec == pytest.approx(6.0, abs=1.0)


def test_lead_aim_and_played_aim():
    fps = 10.0
    n = 20
    pos = np.zeros((n, 2, 2), np.float32)
    pos[:, 0] = (40.0, 34.0)
    # The target runs at 5 m/s along +y, 13 m from the passer at frame 10.
    pos[:, 1, 0] = 53.0
    pos[:, 1, 1] = 34.0 + 0.5 * (np.arange(n) - 10)
    ball = np.zeros((n, 3), np.float32)
    ball[:, :2] = (40.0, 34.0)
    ball[13:, 0] = 45.0  # the ball moves straight along +x after the release
    track = _track(pos, ball, fps)
    aim = lead_aim(track, 10, 0, 1, 1)
    assert aim[0] == pytest.approx(53.0)
    assert aim[1] > 34.0 + 5.0 * 1.0  # led by more than one second of running
    played = played_aim(track, 10, 0, 1, aim)
    assert played[1] == pytest.approx(34.0)
    assert played[0] - 40.0 == pytest.approx(math.hypot(aim[0] - 40.0, aim[1] - 34.0))
    # Attacking the other way turns the pitch by a half-turn.
    turned = lead_aim(track, 10, 0, 1, -1)
    assert turned[0] == pytest.approx(105.0 - 53.0)
    assert turned[1] == pytest.approx(68.0 - aim[1])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
