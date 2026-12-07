"""Train the movement model in MLX: the network, windowed rollout and loss of ``train_movement``, with AdamW, the
cosine schedule and the gradient clip in one ``mx.compile`` step. Weights export to the ``.npz`` the NumPy engine loads.

    python -m halo_sport.train_movement_mlx train --run-through 1 [--batch 2048] [--out ...] [--card ...]

A batch carries a fixed spread of horizons (every horizon about equally often, the windows drawn at random), so each
step has the same shapes and runs one compiled graph. Data and splits are those of ``train_movement``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch

from halo_sport.kscev import PITCH_Y
from halo_sport.movement import (
    BALL_MIRROR,
    DEFAULT_CONFIG,
    DT,
    GOAL_LEAD,
    KINEMATICS_DEFAULT,
    KNOT_ENDS,
    KNOTS,
    MIN_EFFORT,
    MIN_SPREAD,
    N_MODES,
    N_PATH,
    OBS_NOISE,
    PATH_DT,
    PATH_MIRROR,
    PLAYER_MIRROR,
    SIGMA_POINTS,
    WEIGHTS,
    ArrayOps,
    closed_form,
    knot_visibility,
    uses_closed_kinematics,
    weight_shapes,
)
from halo_sport.movement_data import (
    HZ,
    N_FUTURE,
    OUT_DIR,
    SC2019_MATCHES,
    TRAIN_MATCHES,
    VAL_MATCHES,
    check_match_lists,
)
from halo_sport.train_movement import (
    CARD,
    EVENT_WEIGHT,
    INVOLVED_WEIGHT,
    TorchNet,
    Windows,
    load_windows,
    rollout_schedule,
)

FIELDS = tuple(k for k in Windows.__dataclass_fields__ if k != "source")
ADAM_BETAS = (0.9, 0.999)
ADAM_EPS = 1e-8
WEIGHT_DECAY = 1e-4
MAX_GRAD_NORM = 1.0
EVAL_BATCH = 1024


def _say(text: str) -> None:
    sys.stderr.write(f"{time.strftime('%H:%M:%S')} {text}\n")
    sys.stderr.flush()


# --------------------------------------------------------------------------------------------------------------------
# Network
# --------------------------------------------------------------------------------------------------------------------


def initial_params(config: dict, seed: int = 0) -> dict[str, mx.array]:
    """The starting weights of ``TorchNet(config, seed)``, so both trainers start from the same network."""
    return {k: mx.array(v) for k, v in TorchNet(config, seed).export().items()}


def load_params(path: str, config: dict) -> dict[str, mx.array]:
    """Weights from a ``.npz``; its network config must match ``config``."""
    with np.load(path, allow_pickle=False) as z:
        if weight_shapes(json.loads(str(z["config"]))) != weight_shapes(config):
            raise ValueError(f"{path} holds another network shape than this run's config")
        return {name: mx.array(z[name].astype(np.float32)) for name in weight_shapes(config)}


def export_params(params: dict[str, mx.array]) -> dict[str, np.ndarray]:
    return {k: np.array(v, dtype=np.float32) for k, v in params.items()}


def _ln(p, x, name):
    return mx.fast.layer_norm(x, p[f"{name}.w"], p[f"{name}.b"], 1e-5)


def _attn(p, q_in, kv_in, name, heads, mask):
    """Multi-head attention over the last two axes; ``mask (..., Lq or 1, Lk)`` is True where a key is read."""
    width = q_in.shape[-1]
    dh = width // heads
    lead, lq, lk = q_in.shape[:-2], q_in.shape[-2], kv_in.shape[-2]

    def split(x, n):
        return x.reshape(*x.shape[:-1], heads, dh).swapaxes(-2, -3).reshape(-1, heads, n, dh)

    q = split(q_in @ p[f"{name}.wq"] + p[f"{name}.bq"], lq)
    k = split(kv_in @ p[f"{name}.wk"] + p[f"{name}.bk"], lk)
    v = split(kv_in @ p[f"{name}.wv"] + p[f"{name}.bv"], lk)
    m = mx.broadcast_to(mask, (*lead, lq, lk)).reshape(-1, 1, lq, lk)
    out = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0 / math.sqrt(dh), mask=m)
    out = out.reshape(*lead, heads, lq, dh).swapaxes(-2, -3).reshape(*lead, lq, width)
    return out @ p[f"{name}.wo"] + p[f"{name}.bo"]


def _ff(p, x, name):
    return mx.maximum(x @ p[f"{name}.w1"] + p[f"{name}.b1"], 0.0) @ p[f"{name}.w2"] + p[f"{name}.b2"]


def network(p, config: dict, feats, mask, ball, path, vis):
    """``TorchNet.forward``: mode logits ``(B, M)`` and raw outputs ``(B, M, K, N, 5)``."""
    b, n = mask.shape
    heads = int(config["heads"])
    n_knots = len(KNOTS)
    players = feats @ p["embed.player.w"] + p["embed.player.b"]
    ball_tok = ball @ p["embed.ball.w"] + p["embed.ball.b"]
    x = mx.concatenate([players, ball_tok[:, None]], axis=1)
    keys = mx.concatenate([mask, mx.ones((b, 1), dtype=mx.bool_)], axis=1)
    key_mask = keys[:, None, :]
    for i in range(int(config["enc_layers"])):
        h = _ln(p, x, f"enc.{i}.ln1")
        x = x + _attn(p, h, h, f"enc.{i}.attn", heads, key_mask)
        x = x + _ff(p, _ln(p, x, f"enc.{i}.ln2"), f"enc.{i}.ff")
    x = _ln(p, x, "enc.ln")
    w = keys.astype(mx.float32)[..., None]
    logits = (x * w).sum(1) / w.sum(1) @ p["mode.w"] + p["mode.b"]
    tokens = x[:, :-1]

    mem = path @ p["embed.path.w"] + p["embed.path.b"]
    mem = mx.concatenate([mx.broadcast_to(p["embed.null"], (b, 1, mem.shape[-1])), mem], axis=1)
    vis = mx.concatenate([mx.ones((n_knots, 1), dtype=mx.bool_), vis], axis=1)
    cross_mask = mx.repeat(vis, n, axis=0)[None]
    self_mask = mask[:, None, None, :]
    y = (tokens[:, None] + p["embed.knot"][None, :, None]).reshape(b, n_knots * n, -1)
    for i in range(int(config["dec_layers"])):
        h = _ln(p, y, f"dec.{i}.ln1")
        y = y + _attn(p, h, mem, f"dec.{i}.cross", heads, cross_mask)
        h = _ln(p, y, f"dec.{i}.ln2").reshape(b, n_knots, n, -1)
        y = y + _attn(p, h, h, f"dec.{i}.self", heads, self_mask).reshape(y.shape)
        y = y + _ff(p, _ln(p, y, f"dec.{i}.ln3"), f"dec.{i}.ff")
    y = _ln(p, y, "dec.ln")
    out = (y @ p["head.w"] + p["head.b"]).reshape(b, n_knots, n, N_MODES, 5)
    return logits, out.transpose(0, 3, 1, 2, 4)


# --------------------------------------------------------------------------------------------------------------------
# Kinematics and loss
# --------------------------------------------------------------------------------------------------------------------


def kinematic_step(p, v, goal, effort, vmax, acc, dec, time_left=None):
    """``train_movement.torch_step`` with no chase (training never chases)."""
    d = goal - p
    dist = mx.sqrt(d[..., 0] ** 2 + d[..., 1] ** 2 + 1e-24)
    dhat = d / mx.maximum(dist, 1e-9)[..., None]
    good = mx.maximum(v[..., 0] * dhat[..., 0] + v[..., 1] * dhat[..., 1], 0.0)
    bad = v - good[..., None] * dhat
    bad_speed = mx.sqrt(bad[..., 0] ** 2 + bad[..., 1] ** 2 + 1e-24)
    cut = mx.minimum(bad_speed, dec * DT)
    bad = bad * (1.0 - cut / mx.maximum(bad_speed, 1e-9))[..., None]
    cap = effort * vmax
    own = mx.sqrt(2.0 * dec * dist + 1e-12) if time_left is None else dist / time_left
    wanted = mx.minimum(cap, own)
    new_good = mx.maximum(mx.minimum(wanted, good + effort * acc * DT), good - dec * DT)
    new_good = mx.maximum(new_good, 0.0)
    passes = new_good * DT >= dist
    new_good = mx.where(passes, 0.0, new_good)
    p_new = mx.where(passes[..., None], goal + bad * DT, p + (new_good[..., None] * dhat + bad) * DT)
    return p_new, new_good[..., None] * dhat + bad


def rollout_sorted(pos, vel, goals, effort, vmax, acc, dec, steps: np.ndarray, reaction: float, run_through: bool):
    """``torch_rollout_at`` for windows already sorted by ``steps`` (host array, non-increasing): positions and
    velocities ``(B, ...)`` at each window's step."""
    if np.any(np.diff(steps) > 0):
        raise ValueError("rollout_sorted needs the windows sorted by step, longest first")
    n_steps = int(steps[0]) if len(steps) else 0
    active = [int((steps > s).sum()) for s in range(n_steps + 1)]
    p, v = pos, vel
    pieces_p, pieces_v = [p[active[0] :]], [v[active[0] :]]
    for s, (k, time_left) in enumerate(rollout_schedule(n_steps, reaction, run_through)):
        n = active[s]
        p, v = p[:n], v[:n]
        if k is None:
            p = p + v * DT
        else:
            p, v = kinematic_step(p, v, goals[k, :n], effort[k, :n], vmax[:n], acc[:n], dec[:n], time_left)
        pieces_p.append(p[active[s + 1] : n])
        pieces_v.append(v[active[s + 1] : n])
    return mx.concatenate(pieces_p[::-1]), mx.concatenate(pieces_v[::-1])


MLX_OPS = ArrayOps(mx.sqrt, mx.where, mx.minimum, mx.maximum, lambda xs: mx.stack(xs, axis=-1))


def closed_at(pos, vel, goals, effort, vmax, acc, dec, steps: np.ndarray, reaction: float, run_through: bool):
    """``movement.closed_form`` at one step per window (``rollout_sorted``'s arguments; any window order)."""
    times = mx.array(steps.astype(np.float32) * DT).reshape((-1,) + (1,) * (pos.ndim - 2))
    return closed_form(pos, vel, goals, effort, vmax, acc, dec, times, reaction, None, None, None, run_through,
                       MLX_OPS)  # fmt: skip


_FLIP_P = np.array([-1.0 if j in PLAYER_MIRROR else 1.0 for j in range(14)], np.float32)
_FLIP_B = np.array([-1.0 if j in BALL_MIRROR else 1.0 for j in range(7)], np.float32)
_FLIP_T = np.array([-1.0 if j in PATH_MIRROR else 1.0 for j in range(10)], np.float32)
_FLIP_XY = np.array([1.0, -1.0], np.float32)


def mirror(w: dict, flip) -> dict:
    """``train_movement.mirror_batch`` on a dict of arrays: ``y -> 68 - y`` and every y feature changes sign where
    ``flip (B,)`` is True."""
    f = flip.astype(mx.float32)

    def sel(x, sign):
        s = 1.0 - f.reshape((-1,) + (1,) * (x.ndim - 1)) * (1.0 - mx.array(sign))
        return x * s

    pos = w["pos"]
    pos_y = mx.where(flip[:, None], PITCH_Y - pos[..., 1], pos[..., 1])
    out = dict(w)
    out["pos"] = mx.stack([pos[..., 0], pos_y], axis=-1)
    for k, sign in (("feats", _FLIP_P), ("ball", _FLIP_B), ("path", _FLIP_T), ("vel", _FLIP_XY), ("target", _FLIP_XY),
                    ("hist", _FLIP_XY)):  # fmt: skip
        out[k] = sel(w[k], sign)
    return out


def rollout_gaussian(ps_at):
    """``train_movement.rollout_gaussian``."""
    mu = ps_at[..., 0, :, :]
    dx = (ps_at[..., 1, :, :] - ps_at[..., 2, :, :]) / 2
    dy = (ps_at[..., 3, :, :] - ps_at[..., 4, :, :]) / 2
    a = dx[..., 0] ** 2 + dy[..., 0] ** 2 + OBS_NOISE**2
    b = dx[..., 0] * dx[..., 1] + dy[..., 0] * dy[..., 1]
    c = dx[..., 1] ** 2 + dy[..., 1] ** 2 + OBS_NOISE**2
    return mu, (a, b, c)


def horizon_loss(p, config: dict, w: dict, h_idx: np.ndarray, vis, reaction: float, wta: bool, vel_weight: float,
                 mean_weight: float = 0.0, weighted: bool = True):  # fmt: skip
    """``train_movement.horizon_loss`` for windows sorted by horizon (``h_idx``, host array, non-increasing).
    Returns the loss, the per-window NLL, the mode means ``(B, M, N, 2)``, mode log-probabilities, real positions and
    the valid mask."""
    feats = mx.concatenate([w["feats"], w["hist"]], axis=-1) if config.get("history") else w["feats"]
    logits, out = network(p, config, feats, w["mask"], w["ball"], w["path"], vis)
    logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    pos = mx.broadcast_to(w["pos"][:, None], (len(h_idx), N_MODES, *w["pos"].shape[1:]))
    vel = mx.broadcast_to(w["vel"][:, None], pos.shape)
    lead = mx.array([t + GOAL_LEAD for t in KNOT_ENDS], dtype=mx.float32)[None, None, :, None, None]
    goal = pos[:, :, None] + vel[:, :, None] * lead + float(config["goal_scale"]) * out[..., :2]
    effort = mx.clip(mx.sigmoid(out[..., 2]), MIN_EFFORT, 1.0)
    spread = MIN_SPREAD + mx.logaddexp(out[..., 3:5], 0.0)
    n_pts = len(SIGMA_POINTS)
    z = mx.array(SIGMA_POINTS).astype(goal.dtype)[None, None, :, None, None]
    goals = goal[:, :, None] + spread[:, :, None] * z  # (B, M, P, K, N, 2)
    efforts = mx.broadcast_to(effort[:, :, None], (*goal.shape[:2], n_pts, *effort.shape[2:]))
    kin = w["kin"][:, None, None]
    pos_p = mx.broadcast_to(pos[:, :, None], (*pos.shape[:2], n_pts, *pos.shape[2:]))
    vel_p = mx.broadcast_to(vel[:, :, None], pos_p.shape)
    steps = np.rint((h_idx + 1) / HZ / DT).astype(np.int64)
    closed = uses_closed_kinematics(config)
    ps, vs = (closed_at if closed else rollout_sorted)(
        pos_p, vel_p, goals.transpose(3, 0, 1, 2, 4, 5), efforts.transpose(3, 0, 1, 2, 4),
        kin[..., 0], kin[..., 1], kin[..., 2], steps, reaction, bool(config.get("run_through", 0)),
    )  # fmt: skip
    mu, (ca, cb, cc) = rollout_gaussian(ps)
    v_pred = vs[:, :, 0]
    b = len(h_idx)
    rows = mx.arange(b)
    h = mx.array(h_idx)
    prev_h = mx.maximum(h - 1, 0)
    target_h = mx.take_along_axis(w["target"], h[:, None, None, None], axis=2)[:, :, 0]
    target_prev = mx.take_along_axis(w["target"], prev_h[:, None, None, None], axis=2)[:, :, 0]
    tmask_h = mx.take_along_axis(w["tmask"], h[:, None, None], axis=2)[:, :, 0]
    tmask_prev = mx.take_along_axis(w["tmask"], prev_h[:, None, None], axis=2)[:, :, 0]
    real = w["pos"] + target_h
    first = (h > 0)[:, None]
    prev = mx.where(first[..., None], w["pos"] + target_prev, w["pos"])
    prev_seen = mx.where(first, tmask_prev, w["det0"])
    v_real = (real - prev) * HZ
    valid = (w["mask"] & tmask_h).astype(mx.float32)
    weight = valid * (1.0 + (INVOLVED_WEIGHT - 1.0) * w["involved"].astype(mx.float32)) if weighted else valid
    r = real[:, None] - mu
    det = ca * cc - cb**2
    maha = (cc * r[..., 0] ** 2 - 2 * cb * r[..., 0] * r[..., 1] + ca * r[..., 1] ** 2) / det
    logn = -math.log(2 * math.pi) - 0.5 * mx.log(det) - 0.5 * maha
    per_mode = (logn * weight[:, None]).sum(-1)
    count = weight.sum(-1)
    has = count > 0
    count = mx.maximum(count, 1e-9)
    best = mx.stop_gradient(mx.argmax(per_mode, axis=-1))
    mixture = -mx.logsumexp(logp + per_mode, axis=-1) / count
    nll = -per_mode[rows, best] / count - logp[rows, best] if wta else mixture
    v_weight = weight * prev_seen.astype(mx.float32)
    v_err = (mx.abs(v_pred[rows, best] - v_real).sum(-1) * v_weight).sum(-1) / mx.maximum(v_weight.sum(-1), 1e-9)
    loss = nll + vel_weight * v_err
    if mean_weight > 0:
        mean = (mx.exp(logp)[..., None, None] * mu).sum(1)
        loss = loss + mean_weight * (mx.linalg.norm(mean - real, axis=-1) * weight).sum(-1) / count
    win = has.astype(mx.float32)
    if weighted:
        win = win * (1.0 + (EVENT_WEIGHT - 1.0) * w["event"].astype(mx.float32))
    total = (loss * win).sum() / mx.maximum(win.sum(), 1.0)
    return total, nll * has, mu, logp, real, valid


# --------------------------------------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------------------------------------


def horizon_spread(batch: int) -> np.ndarray:
    """The horizon indices (1 to ``N_FUTURE - 1``) of a batch, longest first: each about equally often."""
    h = np.arange(N_FUTURE - 1, 0, -1)
    return np.sort(h[np.arange(batch) % len(h)])[::-1].copy()


def cosine_lr(base: float, step: int, total: int) -> float:
    """``CosineAnnealingLR`` with no floor: the learning rate of optimizer step ``step`` of ``total``."""
    return base * (1.0 + math.cos(math.pi * step / total)) / 2.0


def clipped_adamw(params: dict, grads: dict, m: dict, v: dict, t, lr):
    """``clip_grad_norm_`` to ``MAX_GRAD_NORM`` then ``torch.optim.AdamW`` (``WEIGHT_DECAY``, bias correction):
    ``(params, m, v, t, skipped)``. A non-finite gradient norm leaves all four unchanged and gives ``skipped`` 1."""
    b1, b2 = ADAM_BETAS
    norm = mx.sqrt(sum((g**2).sum() for g in grads.values()))
    ok = mx.isfinite(norm)
    scale = mx.minimum(MAX_GRAD_NORM / (norm + 1e-6), 1.0)
    t_new = t + 1
    step_size = lr / (1 - mx.power(b1, t_new))
    root_bc2 = mx.sqrt(1 - mx.power(b2, t_new))
    new_p, new_m, new_v = {}, {}, {}
    for k, g in grads.items():
        g = g * scale
        mk = b1 * m[k] + (1 - b1) * g
        vk = b2 * v[k] + (1 - b2) * g * g
        pk = params[k] * (1 - lr * WEIGHT_DECAY) - step_size * mk / (mx.sqrt(vk) / root_bc2 + ADAM_EPS)
        new_p[k] = mx.where(ok, pk, params[k])
        new_m[k] = mx.where(ok, mk, m[k])
        new_v[k] = mx.where(ok, vk, v[k])
    return new_p, new_m, new_v, mx.where(ok, t_new, t), 1 - ok.astype(mx.int32)


def build_step(config: dict, h_idx: np.ndarray, vis, args, wta: bool):
    """The compiled train step ``(params, m, v, t, data, idx, flip, lr) -> (params, m, v, t, loss, skipped)``: the
    batch ``idx`` of ``data``, mirrored where ``flip``, its loss and gradient, then ``clipped_adamw``."""

    def loss_fn(p, batch):
        return horizon_loss(p, config, batch, h_idx, vis, args.reaction, wta, args.vel_weight, args.mean_weight)[0]

    grad_fn = mx.value_and_grad(loss_fn)

    def step(params, m, v, t, data, idx, flip, lr):
        loss, grads = grad_fn(params, mirror({k: data[k][idx] for k in FIELDS}, flip))
        params, m, v, t, skipped = clipped_adamw(params, grads, m, v, t, lr)
        return params, m, v, t, loss, skipped

    return mx.compile(step)


def windows_dict(w: Windows) -> dict[str, mx.array]:
    return {k: mx.array(getattr(w, k).numpy()) for k in FIELDS}


def evaluate(params, config: dict, data: dict, vis, reaction: float) -> dict:
    """``train_movement.evaluate``: inner-validation NLL per player and displacement errors at 1, 2, 3 and 4 s."""
    n = int(data["pos"].shape[0])
    out = {}
    for h_s in (1.0, 2.0, 3.0, 4.0):
        h = int(round(h_s * HZ)) - 1
        sums = np.zeros(6)
        for lo in range(0, n, EVAL_BATCH):
            part = {k: v[lo : lo + EVAL_BATCH] for k, v in data.items()}
            b = int(part["pos"].shape[0])
            _, nll, mu, logp, real, valid = horizon_loss(
                params, config, part, np.full(b, h), vis, reaction, False, 0.0, weighted=False
            )
            top = mu[mx.arange(b), mx.argmax(logp, axis=-1)]
            mean = (mx.exp(logp)[..., None, None] * mu).sum(1)
            cv = part["pos"] + part["vel"] * h_s
            terms = mx.stack([
                (nll * valid.sum(-1)).sum(),
                (mx.linalg.norm(top - real, axis=-1) * valid).sum(),
                (mx.linalg.norm(mean - real, axis=-1) * valid).sum(),
                (mx.linalg.norm(cv - real, axis=-1) * valid).sum(),
                (mx.linalg.norm(part["pos"] - real, axis=-1) * valid).sum(),
                valid.sum(),
            ])  # fmt: skip
            sums += np.array(terms, dtype=np.float64)
        c = sums[5]
        out[f"{h_s:.0f}s"] = {
            "nll_per_player": sums[0] / c, "fde_model": sums[1] / c, "fde_model_mean": sums[2] / c,
            "fde_constant_velocity": sums[3] / c, "fde_static": sums[4] / c, "players": int(c),
        }  # fmt: skip
    return out


def train(args) -> None:
    mx.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    config = dict(
        DEFAULT_CONFIG, tau_obs=args.tau_obs, history=args.history, width=args.width, ff=4 * args.width,
        run_through=args.run_through, kinematics=args.kinematics,
    )  # fmt: skip
    vis_np = knot_visibility(np.arange(N_PATH) * PATH_DT, args.tau_obs)
    n_path = int(np.flatnonzero(vis_np.any(axis=0)).max()) + 1
    vis = mx.array(vis_np[:, :n_path])
    train_m = (args.train or TRAIN_MATCHES) + (list(SC2019_MATCHES) if args.with_2019 else [])
    val_m = args.val or VAL_MATCHES
    check_match_lists(train_m, val_m)
    tr_t = load_windows(train_m, "cpu", n_path, train_m, val_m)
    va_t = load_windows(val_m, "cpu", n_path, train_m, val_m)
    ev_t = va_t.take(torch.nonzero(va_t.event).squeeze(1))
    if args.val_limit and len(va_t) > args.val_limit:
        va_t = va_t.take(torch.randperm(len(va_t), generator=torch.Generator().manual_seed(1))[: args.val_limit])
    tr, va, ev = windows_dict(tr_t), windows_dict(va_t), windows_dict(ev_t)
    n_train = len(tr_t)
    del tr_t, va_t, ev_t
    if args.epochs <= args.wta_epochs:
        raise ValueError(f"--epochs {args.epochs} leaves no epoch after the {args.wta_epochs} winner-takes-all epochs")
    _say(f"train windows {n_train}, inner-validation windows {va['pos'].shape[0]} ({ev['pos'].shape[0]} at events)")
    params = load_params(args.init, config) if args.init else initial_params(config, args.seed)
    m = {k: mx.zeros_like(v) for k, v in params.items()}
    v = {k: mx.zeros_like(v) for k, v in params.items()}
    t = mx.array(0.0)
    h_idx = horizon_spread(args.batch)
    steps = {wta: build_step(config, h_idx, vis, args, wta) for wta in (True, False)}
    steps_per_epoch = max(1, min(n_train, args.epoch_size) // args.batch)
    total_steps = args.epochs * steps_per_epoch
    best, best_params, bad_epochs, history, done = float("inf"), None, 0, [], 0
    start = time.time()
    for epoch in range(args.epochs):
        perm = rng.permutation(n_train)
        loss_sum, skipped = mx.array(0.0), mx.array(0)
        step = steps[epoch < args.wta_epochs]
        for s in range(steps_per_epoch):
            idx = mx.array(perm[s * args.batch : (s + 1) * args.batch])
            flip = mx.array(rng.random(args.batch) < 0.5)
            lr = mx.array(cosine_lr(args.lr, done, total_steps), dtype=mx.float32)
            params, m, v, t, loss, bad = step(params, m, v, t, tr, idx, flip, lr)
            loss_sum, skipped = loss_sum + loss, skipped + bad
            done += 1
            mx.async_eval(params, m, v, t, loss_sum, skipped)
        scores = evaluate(params, config, va, vis, args.reaction)
        events = evaluate(params, config, ev, vis, args.reaction)
        nll = float(np.mean([s["nll_per_player"] for s in scores.values()]))
        fde13 = float(np.mean([scores[h]["fde_model_mean"] for h in ("1s", "2s", "3s")]))
        event13 = float(np.mean([events[h]["fde_model"] for h in ("1s", "2s", "3s")]))
        val = {"nll": nll, "fde": fde13, "event": event13}[args.select]
        history.append({
            "epoch": epoch, "train_loss": float(loss_sum) / steps_per_epoch, "val_nll": nll,
            "fde_2s": scores["2s"]["fde_model"], "fde_mean_1_3s": fde13, "event_fde_mode_1_3s": event13,
            "skipped_steps": int(skipped), "minutes": (time.time() - start) / 60,
        })  # fmt: skip
        _say(json.dumps(history[-1]))
        if val < best - 1e-4 and epoch >= args.wta_epochs:
            best, best_params, bad_epochs = val, dict(params), 0
            ckpt = Path(args.checkpoint)
            tmp = ckpt.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, config=json.dumps(config), **export_params(params))
            tmp.replace(ckpt)
        elif epoch >= args.wta_epochs:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                break
    params = best_params
    scores = evaluate(params, config, va, vis, args.reaction)
    events = evaluate(params, config, ev, vis, args.reaction)
    out = Path(args.out)
    np.savez_compressed(out, config=json.dumps(config), **export_params(params))
    card = {
        "model": "movement set transformer (PRD §6.1)",
        "trainer": "MLX (train_movement_mlx)",
        "weights": out.name,
        "parameters": int(sum(int(x.size) for x in params.values())),
        "config": config,
        "reaction": args.reaction,
        "train_matches": train_m,
        "inner_validation_matches": val_m,
        "train_windows": n_train,
        "inner_validation_windows": int(va["pos"].shape[0]),
        "epochs_run": len(history),
        "best_selection_score": best,
        "inner_validation": scores,
        "inner_validation_events": events,
        "history": history,
        "hyperparameters": {
            k: getattr(args, k)
            for k in (
                "lr",
                "batch",
                "epochs",
                "epoch_size",
                "wta_epochs",
                "vel_weight",
                "mean_weight",
                "select",
                "val_limit",
                "init",
                "history",
                "width",
                "with_2019",
                "patience",
                "seed",
                "tau_obs",
            )
        },  # fmt: skip
        "minutes": (time.time() - start) / 60,
    }
    Path(args.card).write_text(json.dumps(card, indent=1) + "\n")
    _say(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB) and {args.card}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--tau-obs", type=float, default=DEFAULT_CONFIG["tau_obs"])
    t.add_argument("--history", type=int, choices=(0, 1), default=1)
    t.add_argument("--width", type=int, default=DEFAULT_CONFIG["width"])
    t.add_argument("--run-through", type=int, choices=(0, 1), default=0)
    t.add_argument("--kinematics", choices=("euler", "closed"), default=KINEMATICS_DEFAULT)
    t.add_argument("--with-2019", action="store_true")
    t.add_argument("--reaction", type=float, default=0.0)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--batch", type=int, default=512)
    t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--epoch-size", type=int, default=10**9)
    t.add_argument("--wta-epochs", type=int, default=1)
    t.add_argument("--vel-weight", type=float, default=0.1)
    t.add_argument("--mean-weight", type=float, default=0.0)
    t.add_argument("--init", help="start from these weights (.npz) instead of a random network")
    t.add_argument("--select", choices=("nll", "fde", "event"), default="event")
    t.add_argument("--patience", type=int, default=3)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--val-limit", type=int, default=0)
    t.add_argument("--train", nargs="*")
    t.add_argument("--val", nargs="*")
    t.add_argument("--out", default=str(WEIGHTS))
    t.add_argument("--card", default=str(CARD))
    t.add_argument("--checkpoint", default=str(OUT_DIR / "movement_mlx_best.npz"))
    args = ap.parse_args()
    train(args)


if __name__ == "__main__":
    main()
