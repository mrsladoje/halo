"""The movement model's training loss and its covariance: an empty horizon and an undetected velocity end add
nothing, event windows and involved players weigh more, and the predicted covariance is the intent noise carried
through the kinematics (after the chase overrides at inference), not the intent spread itself, times the fitted
per-horizon scale."""

import json

import numpy as np
import pytest
import torch

from halo_sport.fit_movement_spread import fit_scale
from halo_sport.kscev import EngineConstants, Scene, Team
from halo_sport.movement import (
    DEFAULT_CONFIG,
    N_PATH,
    OBS_NOISE,
    PATH_DT,
    PATH_FEATURES,
    PLAYER_FEATURES,
    BallPath,
    Contest,
    CovarianceScale,
    MovementModel,
    Network,
    file_sha256,
    knot_visibility,
    random_weights,
)
from halo_sport.movement_data import N_FUTURE, N_TOKENS
from halo_sport.train_movement import (
    EVENT_WEIGHT,
    TorchNet,
    Windows,
    clipped_step,
    epoch_order,
    horizon_loss,
    rollout_gaussian,
    torch_rollout,
    torch_rollout_at,
)
from halo_sport.validate_movement import COVERAGE_NOMINAL, inside_two_sigma, simulated_covariance

CONSTS = EngineConstants(reaction=0.0)
N_PLAYERS = 20


def _net_and_vis():
    torch.manual_seed(0)
    net = TorchNet(DEFAULT_CONFIG, seed=1).eval()
    vis_np = knot_visibility(np.arange(N_PATH) * PATH_DT, DEFAULT_CONFIG["tau_obs"])
    n_path = int(np.flatnonzero(vis_np.any(axis=0)).max()) + 1
    return net, torch.from_numpy(vis_np[:, :n_path]), n_path


def _windows(n: int, n_path: int, seed: int = 0) -> Windows:
    g = torch.Generator().manual_seed(seed)
    mask = torch.zeros(n, N_TOKENS, dtype=torch.bool)
    mask[:, :N_PLAYERS] = True
    step = torch.randn(n, N_TOKENS, N_FUTURE, 2, generator=g) * 0.3
    return Windows(
        feats=torch.randn(n, N_TOKENS, PLAYER_FEATURES, generator=g) * 0.3,
        mask=mask,
        ball=torch.randn(n, 7, generator=g) * 0.3,
        path=torch.randn(n, n_path, PATH_FEATURES, generator=g) * 0.3,
        pos=torch.rand(n, N_TOKENS, 2, generator=g) * torch.tensor([80.0, 50.0]) + torch.tensor([12.0, 9.0]),
        vel=torch.randn(n, N_TOKENS, 2, generator=g) * 2.0,
        kin=torch.tensor([8.0, 4.0, 6.0]).expand(n, N_TOKENS, 3).clone(),
        target=step.cumsum(2),
        tmask=mask[:, :, None].expand(-1, -1, N_FUTURE).clone(),
        hist=torch.randn(n, N_TOKENS, 2, generator=g) * 0.3,
        det0=mask.clone(),
        involved=torch.zeros(n, N_TOKENS, dtype=torch.bool),
        event=torch.zeros(n, dtype=torch.bool),
        source=torch.zeros(n, dtype=torch.long),
    )


def _cat(*ws: Windows) -> Windows:
    return Windows(*(torch.cat([getattr(w, k) for w in ws]) for k in Windows.__dataclass_fields__))


def _loss(net, w, vis, h: int, wta: bool = True, vel: float = 0.1, **kw) -> float:
    with torch.no_grad():
        total, *_ = horizon_loss(net, w, torch.full((len(w),), h), vis, 0.0, wta, vel, **kw)
    return float(total)


@pytest.mark.parametrize(("run_through", "reaction", "shapes"), [(False, 0.0, 0), (True, 0.0, 0), (True, 0.3, 3)])
def test_the_rollout_read_at_each_window_step_is_the_full_rollout_there(run_through, reaction, shapes):
    """Each window's positions, velocities and gradients equal the full rollout's at that window's own step, in any
    batch order, also with the row count rounded to a few sizes."""
    g = torch.Generator().manual_seed(3)
    b, n_knots = 7, 6
    steps = torch.tensor([5, 0, 80, 23, 5, 61, 1])
    pos = torch.rand(b, 3, 4, 2, generator=g, dtype=torch.float64) * 50
    vel = torch.randn(b, 3, 4, 2, generator=g, dtype=torch.float64) * 3
    goals = (pos + torch.randn(n_knots, b, 3, 4, 2, generator=g, dtype=torch.float64) * 8).requires_grad_()
    effort = (0.3 + 0.7 * torch.rand(n_knots, b, 3, 4, generator=g, dtype=torch.float64)).requires_grad_()
    kin = 3.0 + 5.0 * torch.rand(b, 1, 4, 3, generator=g, dtype=torch.float64)
    chase = torch.rand(b, 3, 4, generator=g) < 0.2
    args = (pos, vel, goals, effort, kin[..., 0], kin[..., 1], kin[..., 2], chase)
    ps, vs = torch_rollout(*args, 80, reaction, run_through)
    rows = torch.arange(b)
    want_p, want_v = ps[steps, rows], vs[steps, rows]
    got_p, got_v = torch_rollout_at(*args, steps, reaction, run_through, shapes=shapes)
    torch.testing.assert_close(got_p, want_p, rtol=0, atol=0)
    torch.testing.assert_close(got_v, want_v, rtol=0, atol=0)
    weights = torch.randn(want_p.shape, generator=g, dtype=torch.float64)
    want = torch.autograd.grad((want_p * weights).sum() + want_v.sum(), (goals, effort))
    got = torch.autograd.grad((got_p * weights).sum() + got_v.sum(), (goals, effort))
    for a, c in zip(got, want, strict=True):
        torch.testing.assert_close(a, c, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("bad", [float("inf"), float("nan")])
def test_a_step_with_a_non_finite_gradient_norm_is_skipped(bad):
    """A non-finite gradient leaves the weights and the optimizer state as they were; a finite one is clipped to norm
    1 and applied."""
    w = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    opt = torch.optim.SGD([w], lr=1.0)
    w.grad = torch.tensor([bad, 0.5])
    assert not clipped_step(opt, [w])
    torch.testing.assert_close(w.detach(), torch.tensor([1.0, 2.0]))
    w.grad = torch.tensor([3.0, 4.0])
    assert clipped_step(opt, [w])
    torch.testing.assert_close(w.detach(), torch.tensor([1.0 - 0.6, 2.0 - 0.8]))


def test_stride_epochs_split_the_windows_into_spaced_sweeps():
    """``stride`` consecutive epochs use every window once, each epoch windows ``stride`` apart; stride 1 is the plain
    shuffle."""
    seen = []
    for epoch in range(4):
        order = epoch_order(103, 4, epoch, "cpu")
        assert set(np.diff(np.sort(order.numpy()))) == {4}
        seen.append(order)
    assert sorted(torch.cat(seen).tolist()) == list(range(103))
    torch.manual_seed(7)
    plain = torch.randperm(103)
    torch.manual_seed(7)
    torch.testing.assert_close(epoch_order(103, 1, 5, "cpu"), plain)


@pytest.mark.parametrize("wta", [True, False])
def test_a_window_with_no_player_at_the_horizon_adds_nothing(wta):
    net, vis, n_path = _net_and_vis()
    w = _windows(3, n_path)
    empty = _windows(1, n_path, seed=5)
    empty.tmask[:, :, 14] = False
    both = _cat(w, empty)
    assert _loss(net, both, vis, 14, wta) == pytest.approx(_loss(net, w, vis, 14, wta), rel=1e-5)
    with torch.no_grad():
        _, nll, *_ = horizon_loss(net, both, torch.full((4,), 14), vis, 0.0, wta, 0.1)
    assert float(nll[-1]) == 0.0


def test_the_velocity_target_needs_a_detection_at_both_ends_of_its_step():
    net, vis, n_path = _net_and_vis()
    h = 9
    w = _windows(2, n_path)
    w.tmask[:, 3, h - 1] = False
    moved = _windows(2, n_path)
    moved.tmask[:, 3, h - 1] = False
    moved.target[:, 3, h - 1] += 2.0
    assert _loss(net, w, vis, h) == pytest.approx(_loss(net, moved, vis, h), rel=1e-6)
    seen = _windows(2, n_path)
    seen.target[:, 3, h - 1] += 2.0
    assert _loss(net, seen, vis, h) != pytest.approx(_loss(net, _windows(2, n_path), vis, h), rel=1e-6)


def test_the_first_step_velocity_needs_a_detection_at_the_anchor():
    net, vis, n_path = _net_and_vis()
    w = _windows(2, n_path)
    assert _loss(net, w, vis, 0) != pytest.approx(_loss(net, w, vis, 0, vel=0.0), rel=1e-6)
    w.det0[:] = False
    assert _loss(net, w, vis, 0) == pytest.approx(_loss(net, w, vis, 0, vel=0.0), rel=1e-6)


def test_an_event_window_counts_event_weight_times():
    net, vis, n_path = _net_and_vis()
    a, b = _windows(1, n_path, seed=1), _windows(1, n_path, seed=2)
    a_event = _windows(1, n_path, seed=1)
    a_event.event[:] = True
    repeated = _cat(*([a] * int(EVENT_WEIGHT)), b)
    assert _loss(net, _cat(a_event, b), vis, 19) == pytest.approx(_loss(net, repeated, vis, 19), rel=1e-5)
    assert _loss(net, _cat(a_event, b), vis, 19, weighted=False) == pytest.approx(
        _loss(net, _cat(a, b), vis, 19), rel=1e-5
    )


def test_an_involved_player_weighs_more_only_in_the_weighted_loss():
    net, vis, n_path = _net_and_vis()
    w = _windows(2, n_path)
    inv = _windows(2, n_path)
    inv.involved[:, :4] = True
    assert _loss(net, inv, vis, 19) != pytest.approx(_loss(net, w, vis, 19), rel=1e-6)
    assert _loss(net, inv, vis, 19, weighted=False) == pytest.approx(_loss(net, w, vis, 19, weighted=False))


def test_rollout_gaussian_reads_a_linear_map_exactly():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(5, 2, 2))
    mu = rng.normal(size=(5, 2))
    z = np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]], float)
    pts = mu[None] + np.einsum("nij,pj->pni", a, z)
    m, (xx, xy, yy) = rollout_gaussian(torch.from_numpy(pts))
    cov = a @ a.transpose(0, 2, 1) + OBS_NOISE**2 * np.eye(2)
    np.testing.assert_allclose(m.numpy(), mu)
    np.testing.assert_allclose(np.stack([xx, xy, yy], -1), cov[:, [0, 0, 1], [0, 1, 1]], atol=1e-12)


def _scene(seed: int) -> Scene:
    rng = np.random.default_rng(seed)
    att = Team.build(rng.uniform((15, 8), (95, 60), (11, 2)), rng.normal(0, 2.5, (11, 2)), gk=0, consts=CONSTS)
    dfn = Team.build(rng.uniform((15, 8), (95, 60), (11, 2)), rng.normal(0, 2.5, (11, 2)), gk=0, consts=CONSTS)
    return Scene(att, dfn, 5)


def _path(scene: Scene) -> BallPath:
    xs = np.linspace(0.0, 1.0, 101)[:, None]
    xy = scene.ball + xs * (np.array([70.0, 40.0]) - scene.ball)
    return BallPath.from_samples(np.column_stack([xy, np.zeros(101)]), sample_dt=0.04, control_time=1.5)


def test_the_short_horizon_covariance_is_bounded_by_the_kinematics_not_the_intent_spread():
    model = MovementModel(Network(random_weights(DEFAULT_CONFIG, seed=3), DEFAULT_CONFIG), CONSTS)
    scene = _scene(9)
    future = model.futures(scene, [_path(scene)], covariance=True)[0]
    spread = model.intents(model.encode(scene), [_path(scene)])[0].spread
    assert spread.min() > 0.3  # the intent spread alone would give at least 0.09 m2 on each axis
    cov = future.covariance(0.1)
    # Within 0.1 s a player's acceleration (at most 4 m/s2 here) moves him by at most 0.02 m from his drift.
    assert np.linalg.eigvalsh(cov).max() < OBS_NOISE**2 + 0.02**2 * 2 + 1e-6 + _mode_spread(future, 0.1)


def _mode_spread(future, t: float) -> float:
    tracks, prob = future.mixture
    step = int(round(t / 0.05))
    mu = tracks[:, 0, step] - future.raw(t)[0]
    return float(np.max(np.einsum("m,mn->n", prob, (mu**2).sum(-1))))


def test_a_contest_player_has_only_the_tracking_noise():
    model = MovementModel(Network(random_weights(DEFAULT_CONFIG, seed=3), DEFAULT_CONFIG), CONSTS)
    scene = _scene(9)
    contest = [Contest(1, 4, (60.0, 30.0))]
    future = model.futures(scene, [_path(scene)], contests=[contest], covariance=True)[0]
    i = len(scene.attackers) + 4
    for t in (0.5, 1.5, 3.0):
        np.testing.assert_allclose(future.covariance(t)[i], OBS_NOISE**2 * np.eye(2), atol=1e-9)


def test_two_sigma_coverage_of_gaussian_samples_is_nominal():
    rng = np.random.default_rng(0)
    a = np.array([[2.0, 0.0], [1.0, 0.5]])
    cov = a @ a.T
    samples = rng.normal(size=(20000, 2)) @ a.T
    inside = inside_two_sigma(samples, np.zeros((len(samples), 2)), np.broadcast_to(cov, (len(samples), 2, 2)))
    assert inside.mean() == pytest.approx(COVERAGE_NOMINAL, abs=0.01)
    draws = rng.normal(size=(4000, 3, 2)) @ a.T
    mean, sim = simulated_covariance(draws)
    np.testing.assert_allclose(sim, np.broadcast_to(cov + OBS_NOISE**2 * np.eye(2), sim.shape), atol=0.15)
    np.testing.assert_allclose(mean, 0.0, atol=0.1)


def test_the_covariance_scale_multiplies_the_covariance_and_leaves_the_positions():
    net = Network(random_weights(DEFAULT_CONFIG, seed=3), DEFAULT_CONFIG)
    scale = CovarianceScale(np.array([1.0, 3.0]), np.array([0.5, 2.0]))
    scene = _scene(9)
    plain = MovementModel(net, CONSTS).futures(scene, [_path(scene)], covariance=True)[0]
    scaled = MovementModel(net, CONSTS, scale).futures(scene, [_path(scene)], covariance=True)[0]
    for t, factor in ((0.5, 0.5), (2.0, 1.25), (4.0, 2.0)):  # constant outside the knots, linear between them
        np.testing.assert_allclose(scaled.covariance(t), factor * plain.covariance(t), rtol=1e-12)
        np.testing.assert_array_equal(scaled.at(t).attackers.pos, plain.at(t).attackers.pos)
        np.testing.assert_array_equal(scaled.at(t).defenders.pos, plain.at(t).defenders.pos)


def test_a_spread_fitted_for_other_weights_is_refused(tmp_path):
    weights = tmp_path / "w.npz"
    np.savez(weights, config=json.dumps(DEFAULT_CONFIG), **random_weights(DEFAULT_CONFIG, seed=3))
    spread = tmp_path / "spread.json"
    spread.write_text(json.dumps({"weights_sha256": file_sha256(weights), "times": [1.0, 2.0], "scale": [0.8, 1.1]}))
    model = MovementModel.load(weights, CONSTS, spread)
    assert model.covariance_scale.at(1.5) == pytest.approx(0.95)
    assert MovementModel.load(weights, CONSTS, None).covariance_scale is None
    spread.write_text(json.dumps({"weights_sha256": "0" * 64, "times": [1.0], "scale": [1.0]}))
    with pytest.raises(ValueError, match="fitted for weights"):
        MovementModel.load(weights, CONSTS, spread)


def test_the_fitted_scale_puts_the_nominal_share_inside_two_sigma():
    rng = np.random.default_rng(0)
    a = np.array([[2.0, 0.0], [1.0, 0.5]])
    cov = a @ a.T
    real = rng.normal(size=(40000, 2)) @ a.T * np.sqrt(3.0)  # the real spread is 3 times the reported covariance
    m2 = np.einsum("ni,ij,nj->n", real, np.linalg.inv(cov), real)
    c = fit_scale(m2)
    assert c == pytest.approx(3.0, rel=0.03)
    assert np.mean(m2 / c <= 4.0) == pytest.approx(COVERAGE_NOMINAL, abs=1e-3)

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
