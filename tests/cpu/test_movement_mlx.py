"""The MLX trainer computes the PyTorch trainer's loss and gradient: in float64 on the CPU, on mirrored windows at a
spread of horizons, for the mixture and the winner-takes-all loss; its AdamW step matches ``torch.optim.AdamW`` with the
clip, and a non-finite gradient leaves the weights alone."""

import numpy as np
import pytest
import torch

mx = pytest.importorskip("mlx.core")

from halo_sport.movement import DEFAULT_CONFIG, N_PATH, PATH_DT, knot_visibility, weight_shapes  # noqa: E402
from halo_sport.train_movement import TorchNet, horizon_loss, mirror_batch  # noqa: E402
from halo_sport.train_movement_mlx import (  # noqa: E402
    FIELDS,
    WEIGHT_DECAY,
    clipped_adamw,
    horizon_spread,
    mirror,
)
from halo_sport.train_movement_mlx import horizon_loss as mlx_loss  # noqa: E402
from tests.cpu.test_movement_training import _windows  # noqa: E402

CONFIG = dict(DEFAULT_CONFIG, history=1, run_through=1)


@pytest.fixture(autouse=True)
def _cpu():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(previous)


def _mx(x: torch.Tensor):
    """The tensor as an MLX array of the same dtype (``mx.array`` alone casts float64 to float32)."""
    return mx.array(x.numpy(), dtype=mx.float64) if x.dtype == torch.float64 else mx.array(x.numpy())


def _setup(b: int = 12):
    vis_np = knot_visibility(np.arange(N_PATH) * PATH_DT, CONFIG["tau_obs"])
    n_path = int(np.flatnonzero(vis_np.any(axis=0)).max()) + 1
    w = _windows(b, n_path, seed=4)
    h_idx = horizon_spread(b)
    flip = np.arange(b) % 3 == 0
    net = TorchNet(CONFIG, seed=3).double()
    with torch.no_grad():
        for p in net.parameters():
            p.add_(0.05 * torch.randn_like(p))
    params = {k: _mx(net.p(k).detach()) for k in weight_shapes(CONFIG)}
    w64 = type(w)(
        *(x.double() if x.is_floating_point() else x for x in (getattr(w, k) for k in w.__dataclass_fields__))
    )
    wm = {k: _mx(getattr(w64, k)) for k in FIELDS}
    return (
        net,
        params,
        mirror_batch(w64, torch.from_numpy(flip)),
        mirror(wm, mx.array(flip)),
        h_idx,
        vis_np[:, :n_path],
    )


@pytest.mark.parametrize("wta", [False, True])
def test_the_mlx_loss_and_gradient_are_the_torch_ones(wta):
    net, params, wt, wm, h_idx, vis = _setup()
    loss_t, *_ = horizon_loss(net, wt, torch.from_numpy(h_idx), torch.from_numpy(vis), 0.0, wta, 0.1, 0.05)
    loss_t.backward()
    fn = mx.value_and_grad(lambda p: mlx_loss(p, CONFIG, wm, h_idx, mx.array(vis), 0.0, wta, 0.1, 0.05)[0])
    loss_m, grads = fn(params)
    assert float(loss_m) == pytest.approx(float(loss_t), rel=1e-6)
    assert loss_m.dtype == mx.float64
    got = np.concatenate([np.array(grads[n]).ravel() for n in grads])
    want = np.concatenate([net.p(n).grad.numpy().ravel() for n in grads])
    assert np.linalg.norm(got - want) <= 1e-4 * np.linalg.norm(want), np.linalg.norm(got - want) / np.linalg.norm(want)


def test_the_update_is_torch_adamw_after_the_clip_and_skips_a_non_finite_gradient():
    """Three updates with the same gradients as ``clip_grad_norm_`` and ``torch.optim.AdamW`` (one clipped); then a
    NaN gradient leaves weights, moments and the step count unchanged and counts one skip."""
    rng = np.random.default_rng(0)
    shapes = {"a": (3, 4), "b": (5,)}
    start = {k: rng.normal(size=s) for k, s in shapes.items()}
    torch_p = {k: torch.nn.Parameter(torch.from_numpy(x.copy())) for k, x in start.items()}
    opt = torch.optim.AdamW(torch_p.values(), lr=1e-2, weight_decay=WEIGHT_DECAY)
    params = {k: mx.array(x, dtype=mx.float64) for k, x in start.items()}
    m = {k: mx.zeros_like(x) for k, x in params.items()}
    v = {k: mx.zeros_like(x) for k, x in params.items()}
    t = mx.array(0.0, dtype=mx.float64)
    for scale in (0.05, 3.0, 0.2):
        grads = {k: scale * rng.normal(size=s) for k, s in shapes.items()}
        for k, p in torch_p.items():
            p.grad = torch.from_numpy(grads[k].copy())
        torch.nn.utils.clip_grad_norm_(torch_p.values(), 1.0)
        opt.step()
        g_mx = {k: mx.array(g, dtype=mx.float64) for k, g in grads.items()}
        params, m, v, t, skipped = clipped_adamw(params, g_mx, m, v, t, mx.array(1e-2, dtype=mx.float64))
        assert int(skipped) == 0
        for k, p in torch_p.items():
            np.testing.assert_allclose(np.array(params[k]), p.detach().numpy(), rtol=1e-12, atol=1e-14)
    nan = {k: mx.full(s, float("nan"), dtype=mx.float64) for k, s in shapes.items()}
    after = clipped_adamw(params, nan, m, v, t, mx.array(1e-2, dtype=mx.float64))
    assert int(after[4]) == 1
    assert float(after[3]) == float(t)
    for k in shapes:
        for got, was in zip(after[:3], (params, m, v), strict=True):
            np.testing.assert_array_equal(np.array(got[k]), np.array(was[k]))

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
