"""The closed-form kinematics (``movement.closed_form``): exact against a fine-stepped law on straight runs, one
definition in NumPy, PyTorch and MLX, finite gradients at and near a goal arrival, and a run-through player who keeps
his pace through an intermediate knot goal."""

import numpy as np
import pytest

from halo_sport.movement import DT, KNOT_ENDS, KNOTS, closed_form, closed_rollout, kinematic_step

torch = pytest.importorskip("torch")
from halo_sport.train_movement import TORCH_OPS  # noqa: E402


def _scene(n: int, seed: int, side_speed: float = 3.0):
    rng = np.random.default_rng(seed)
    pos = rng.uniform(20.0, 80.0, (n, 2))
    vel = rng.normal(0.0, side_speed, (n, 2))
    goals = pos[None] + rng.normal(0.0, 12.0, (len(KNOTS), n, 2))
    effort = rng.uniform(0.05, 1.0, (len(KNOTS), n))
    kin = rng.uniform((6.0, 4.0, 5.0), (9.0, 7.0, 8.0), (n, 3))
    return pos, vel, goals, effort, kin[:, 0], kin[:, 1], kin[:, 2]


def _fine_steps(pos, vel, goal, effort, vmax, acc, dec, t_end: float, dt: float):
    p, v = pos.copy(), vel.copy()
    for _ in range(int(round(t_end / dt))):
        p, v = kinematic_step(p, v, goal, effort, vmax, acc, dec, False, dt=dt)
    return p, v


def test_a_straight_run_matches_the_stepped_law_in_the_small_step_limit():
    """One goal, the frame velocity along the line to it: the stepped law at a 0.5 ms step lands on the closed form
    within its own O(step) error, so the closed form is that law's continuous-time solution."""
    pos, _, goals, effort, vmax, acc, dec = _scene(300, 1)
    goal = goals[0]
    line = (goal - pos) / np.linalg.norm(goal - pos, axis=1, keepdims=True)
    vel = line * np.random.default_rng(2).uniform(0.0, 8.0, (len(pos), 1))
    same = np.broadcast_to(goal, goals.shape)
    eff = np.broadcast_to(effort[0], effort.shape)
    for t_end in (0.4, 1.3, 2.9):
        want = _fine_steps(pos, vel, goal, eff[0], vmax, acc, dec, t_end, 5e-4)
        got = closed_form(pos, vel, same, eff, vmax, acc, dec, np.array(t_end))
        assert np.abs(got[0] - want[0]).max() < 5e-3
        assert np.abs(got[1] - want[1]).max() < 5e-2  # a stop lands up to a few steps of braking apart


@pytest.mark.parametrize(("reaction", "run_through"), [(0.0, False), (0.3, True), (0.15, False)])
def test_the_torch_and_mlx_closed_forms_are_the_numpy_one(reaction, run_through):
    pos, vel, goals, effort, vmax, acc, dec = _scene(500, 3)
    times = np.arange(81) * DT
    want = closed_form(pos, vel, goals, effort, vmax, acc, dec, times[:, None], reaction, run_through=run_through)
    t = [torch.tensor(x, dtype=torch.float64) for x in (pos, vel, goals, effort, vmax, acc, dec, times[:, None])]
    got = closed_form(*t, reaction, run_through=run_through, ops=TORCH_OPS)
    for a, b in zip(got, want, strict=True):
        np.testing.assert_allclose(a.numpy(), b, rtol=0, atol=1e-9)
    mx = pytest.importorskip("mlx.core")
    from halo_sport.train_movement_mlx import MLX_OPS  # noqa: PLC0415 - MLX exists only on Apple silicon

    m = [mx.array(x.astype(np.float32)) for x in (pos, vel, goals, effort, vmax, acc, dec, times[:, None])]
    got = closed_form(*m, reaction, run_through=run_through, ops=MLX_OPS)
    for a, b in zip(got, want, strict=True):
        assert np.abs(np.array(a) - b).max() < 2e-3  # float32 on positions up to 100 m


def test_the_engine_rollout_reads_the_closed_form_every_step():
    pos, vel, goals, effort, vmax, acc, dec = _scene(50, 4)
    chase = np.zeros(50, bool)
    p, v = closed_rollout(pos, vel, goals, effort, vmax, acc, dec, chase, 80, 0.2, run_through=True)
    q, w = closed_form(pos, vel, goals, effort, vmax, acc, dec, (np.arange(81) * DT)[:, None], 0.2, run_through=True)
    np.testing.assert_array_equal(p, q)
    np.testing.assert_array_equal(v, w)


@pytest.mark.parametrize("run_through", [False, True])
@pytest.mark.parametrize("gap", [0.0, 1e-7, 1e-4, 1e-2])
def test_gradients_are_finite_and_match_finite_differences_at_a_goal_arrival(run_through, gap):
    """Players who start on or just off their goal, or reach it exactly at the query time: the float32 gradients are
    finite, and the float64 ones match central differences (the stepped law reached 1.9e20 here)."""
    pos, vel, goals, effort, vmax, acc, dec = _scene(64, 5)
    goals[:, :16] = pos[None, :16] + gap  # on or next to the goal from the start
    vel[:16] *= 0.0
    goals[:, 16:32] = goals[:1, 16:32]  # one goal; queried at and after the arrival
    times = np.array([0.0, 0.3, 1.0, 2.0, 3.0, 4.0])[:, None]
    for dtype in (torch.float32, torch.float64):
        g = torch.tensor(goals, dtype=dtype, requires_grad=True)
        e = torch.tensor(effort, dtype=dtype, requires_grad=True)
        rest = [torch.tensor(x, dtype=dtype) for x in (pos, vel)]
        kin = [torch.tensor(x, dtype=dtype) for x in (vmax, acc, dec)]
        tt = torch.tensor(times, dtype=dtype)
        p, v = closed_form(*rest, g, e, *kin, tt, 0.0, run_through=run_through, ops=TORCH_OPS)
        (p.sum() + v.sum()).backward()
        assert torch.isfinite(g.grad).all() and torch.isfinite(e.grad).all()
        assert g.grad.abs().max() < 1e4
    rng = np.random.default_rng(6)
    w = rng.normal(size=(len(times), 64, 2))

    def loss(gx, ex):
        p, v = closed_form(pos, vel, gx, ex, vmax, acc, dec, times, 0.0, run_through=run_through)
        return float((p * w).sum() + (v * w).sum())

    g64 = torch.tensor(goals, dtype=torch.float64, requires_grad=True)
    e64 = torch.tensor(effort, dtype=torch.float64, requires_grad=True)
    t = [torch.tensor(x, dtype=torch.float64) for x in (pos, vel, vmax, acc, dec, times, w)]
    p, v = closed_form(t[0], t[1], g64, e64, t[2], t[3], t[4], t[5], 0.0, run_through=run_through, ops=TORCH_OPS)
    ((p * t[6]).sum() + (v * t[6]).sum()).backward()
    h = 1e-7
    checked = 0
    # inside _AT_GOAL (1 mm) the direction shrinks with the distance, curving the map on a 1 mm scale: only the
    # finiteness above holds there
    players = (3, 20, 40) if gap >= 1e-2 else (20, 24, 40)
    for idx in [(k, i, j) for k in (0, 2, 5) for i in players for j in (0, 1)]:
        up, dn = goals.copy(), goals.copy()
        up[idx] += h
        dn[idx] -= h
        fd = (loss(up, effort) - loss(dn, effort)) / (2 * h)
        # a kink (a phase switch, or the cone of the distance on the goal itself) has no derivative: compare only
        # where both one-sided slopes agree
        one_sided = abs((loss(up, effort) - loss(goals, effort)) / h - (loss(goals, effort) - loss(dn, effort)) / h)
        if one_sided < 1e-3 * max(1.0, abs(fd)):
            assert abs(float(g64.grad[idx]) - fd) <= 1e-3 * max(1.0, abs(fd)), idx
            checked += 1
    assert checked >= 8


def test_a_run_through_player_keeps_his_speed_on_reaching_an_intermediate_goal_exactly():
    """He paces to reach each intermediate goal at its knot's end; there he carries on at his pace (the stepped law
    stopped him dead on an exact arrival) and stops only on the last goal."""
    pos = np.array([[30.0, 34.0]])
    goals = np.array([[[30.0 + 4.0 * end, 34.0]] for end in KNOT_ENDS])  # 4 m/s of progress
    args = (pos, np.array([[4.0, 0.0]]), goals, np.full((len(KNOTS), 1), 0.7), 8.0, 5.0, 6.0)
    for k in range(1, len(KNOTS) - 1):
        p, v = closed_form(*args, np.array(KNOT_ENDS[k]), run_through=True)
        np.testing.assert_allclose(p[0], goals[k, 0], atol=1e-9)
        assert v[0, 0] == pytest.approx(4.0, abs=1e-6)
    p, v = closed_form(*args, np.array(6.0), run_through=True)
    np.testing.assert_allclose(p[0], goals[-1, 0], atol=1e-9)
    assert np.abs(v).max() == 0.0

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
