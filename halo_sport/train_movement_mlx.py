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

from halo_sport.kscev import PITCH_X, PITCH_Y
from halo_sport.movement import (
    BALL_MIRROR,
    BIG_TIME,
    DEFAULT_CONFIG,
    DT,
    GOAL_LEAD,
    HORIZON_END,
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
    SIDE_FEATURE,
    SIGMA_POINTS,
    V2_DEFAULT_CONFIG,
    WEIGHTS,
    ArrayOps,
    _segment,
    _state,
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
    """The starting weights of ``TorchNet(config, seed)`` for v1, or clean Xavier/small-head init for v2."""
    if config.get("arch", "v1") != "v2":
        return {k: mx.array(v) for k, v in TorchNet(config, seed).export().items()}
    rng = np.random.default_rng(seed)
    out = {}
    for name, shape in weight_shapes(config).items():
        if name.endswith(".w") and len(shape) == 1:
            arr = np.ones(shape, np.float32)
        elif name in ("embed.null", "embed.knot", "mode.q"):
            arr = (0.02 * rng.standard_normal(shape)).astype(np.float32)
        elif name.endswith("time_mix"):
            arr = np.eye(shape[0], dtype=np.float32) * 0.1
        elif len(shape) == 1:
            arr = np.zeros(shape, np.float32)
        else:
            arr = (rng.standard_normal(shape) / math.sqrt(shape[0])).astype(np.float32)
            if name == "head.w" or name.endswith("time_w"):
                arr *= 0.1
        out[name] = mx.array(arr)
    return out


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


def _silu(x):
    return x * mx.sigmoid(x)


def _attn(p, q_in, kv_in, name, heads, mask=None, bias=None):
    """Multi-head attention over the last two axes; ``mask (..., Lq or 1, Lk)`` is True where a key is read.
    Optional ``bias`` broadcasts to ``(..., heads, Lq, Lk)``."""
    width = q_in.shape[-1]
    dh = width // heads
    lead, lq, lk = q_in.shape[:-2], q_in.shape[-2], kv_in.shape[-2]

    def split(x, n):
        return x.reshape(*x.shape[:-1], heads, dh).swapaxes(-2, -3).reshape(-1, heads, n, dh)

    q = split(q_in @ p[f"{name}.wq"] + p[f"{name}.bq"], lq)
    k = split(kv_in @ p[f"{name}.wk"] + p[f"{name}.bk"], lk)
    v = split(kv_in @ p[f"{name}.wv"] + p[f"{name}.bv"], lk)
    if bias is None:
        m = None if mask is None else mx.broadcast_to(mask, (*lead, lq, lk)).reshape(-1, 1, lq, lk)
    else:
        b_full = mx.broadcast_to(bias, (*lead, heads, lq, lk)).reshape(-1, heads, lq, lk).astype(q.dtype)
        if mask is not None:
            m_bool = mx.broadcast_to(mask, (*lead, lq, lk)).reshape(-1, 1, lq, lk)
            b_full = mx.where(m_bool, b_full, mx.array(-1e9, dtype=q.dtype))
        m = b_full
    out = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0 / math.sqrt(dh), mask=m)
    out = out.reshape(*lead, heads, lq, dh).swapaxes(-2, -3).reshape(*lead, lq, width)
    return out @ p[f"{name}.wo"] + p[f"{name}.bo"]


def _ff(p, x, name, silu: bool = False):
    h = x @ p[f"{name}.w1"] + p[f"{name}.b1"]
    h = _silu(h) if silu else mx.maximum(h, 0.0)
    return h @ p[f"{name}.w2"] + p[f"{name}.b2"]


def v2_derived_player_features_mx(feats, hist, pos, vel, kin, ball, mask):
    """Exact MLX twin of ``movement.v2_derived_player_features_np``: ``(B, N, 40)`` float32."""
    b, n = mask.shape
    side = feats[..., SIDE_FEATURE]
    slot = feats[..., 10:12] * 20.0
    past_disp = hist * 10.0
    ball_xy = mx.stack([(ball[:, 0] + 1.0) * (PITCH_X / 2), (ball[:, 1] + 1.0) * (PITCH_Y / 2)], axis=-1)
    ball_vel_xy = ball[:, 3:5] * 15.0

    # 1. Kinematics & acceleration proxy (5)
    speed = mx.sqrt(vel[..., 0] ** 2 + vel[..., 1] ** 2 + 1e-6)
    speed_ratio = speed / mx.maximum(kin[..., 0], 1.0)
    accel = (vel - past_disp) / 5.0
    accel_mag = mx.sqrt(accel[..., 0] ** 2 + accel[..., 1] ** 2 + 1e-6)

    # 2. Ball-relative geometry at t_0 (5)
    to_ball = ball_xy[:, None, :] - pos
    dist_ball = mx.sqrt(to_ball[..., 0] ** 2 + to_ball[..., 1] ** 2 + 1e-6)
    near_ball = 1.0 / (1.0 + dist_ball / 5.0)
    vel_to_ball = (vel[..., 0] * to_ball[..., 0] + vel[..., 1] * to_ball[..., 1]) / (mx.maximum(dist_ball, 0.5) * 8.0)
    rel_bvel = (vel - ball_vel_xy[:, None, :]) / 10.0

    # 3. Goal, touchline, offside line & formation slot error (7)
    d_att_goal = mx.sqrt((pos[..., 0] - PITCH_X) ** 2 + (pos[..., 1] - PITCH_Y / 2) ** 2 + 1e-6)
    d_def_goal = mx.sqrt(pos[..., 0] ** 2 + (pos[..., 1] - PITCH_Y / 2) ** 2 + 1e-6)
    d_side = mx.minimum(pos[..., 1], PITCH_Y - pos[..., 1]) / (PITCH_Y / 2)
    d_end = mx.minimum(pos[..., 0], PITCH_X - pos[..., 0]) / (PITCH_X / 2)
    def_x = mx.where(mask & (side < 0), pos[..., 0], -1e4)
    sec_def_x = mx.sort(def_x, axis=-1)[:, -2:-1]
    offside_gap = (pos[..., 0] - sec_def_x) / 20.0
    att_m = (mask & (side > 0)).astype(mx.float32)[..., None]
    def_m = (mask & (side < 0)).astype(mx.float32)[..., None]
    att_c = (pos * att_m).sum(axis=1, keepdims=True) / mx.maximum(att_m.sum(axis=1, keepdims=True), 1.0)
    def_c = (pos * def_m).sum(axis=1, keepdims=True) / mx.maximum(def_m.sum(axis=1, keepdims=True), 1.0)
    centroid = mx.where((side > 0)[..., None], att_c, def_c)
    slot_err = ((centroid + slot) - pos) / 15.0

    # 4. Nearest opponent & nearest teammate (7)
    dp = pos[:, None, :, :] - pos[:, :, None, :]  # (B, N, N, 2)
    dmat = mx.sqrt(dp[..., 0] ** 2 + dp[..., 1] ** 2 + 1e-6)
    opp_mask = (side[:, :, None] * side[:, None, :] < 0) & mask[:, None, :]
    opp_d = mx.where(opp_mask, dmat, 1e4)
    opp_j = mx.argmin(opp_d, axis=-1)  # (B, N)
    opp_dp = mx.take_along_axis(dp, opp_j[:, :, None, None], axis=2)[:, :, 0, :]
    opp_dist = mx.take_along_axis(opp_d, opp_j[:, :, None], axis=2)[:, :, 0]
    opp_near = 1.0 / (1.0 + opp_dist / 4.0)
    opp_vel = mx.take_along_axis(vel, opp_j[:, :, None], axis=1)
    opp_dv = (opp_vel - vel) / 8.0

    eye = mx.eye(n, dtype=mx.bool_)[None]
    tm_mask = (side[:, :, None] * side[:, None, :] > 0) & mask[:, None, :] & (~eye)
    tm_d = mx.where(tm_mask, dmat, 1e4)
    tm_dist = mx.minimum(mx.min(tm_d, axis=-1), 50.0) / 15.0
    opp_density = mx.where(opp_mask, mx.exp(-dmat / 6.0), 0.0).sum(axis=-1)
    tm_density = mx.where(tm_mask, mx.exp(-dmat / 10.0), 0.0).sum(axis=-1)

    extra = mx.stack(
        [
            speed / 8.0,
            speed_ratio,
            accel[..., 0],
            accel[..., 1],
            accel_mag,
            dist_ball / 30.0,
            near_ball,
            vel_to_ball,
            rel_bvel[..., 0],
            rel_bvel[..., 1],
            d_att_goal / 50.0,
            d_def_goal / 50.0,
            d_side,
            d_end,
            offside_gap,
            slot_err[..., 0],
            slot_err[..., 1],
            opp_dp[..., 0] / 15.0,
            opp_dp[..., 1] / 15.0,
            mx.minimum(opp_dist, 50.0) / 15.0,
            opp_near,
            opp_dv[..., 0],
            opp_dv[..., 1],
            tm_dist,
            opp_density,
            tm_density,
        ],
        axis=-1,
    )
    return mx.concatenate([feats, hist, extra], axis=-1)


def v2_pair_features_mx(pos, vel, side, ball):
    """Exact MLX twin of ``movement.v2_pair_features_np``: ``(B, N+1, N+1, 8)`` float32."""
    b = pos.shape[0]
    ball_xy = mx.stack([(ball[:, 0] + 1.0) * (PITCH_X / 2), (ball[:, 1] + 1.0) * (PITCH_Y / 2)], axis=-1)
    ball_vel_xy = ball[:, 3:5] * 15.0
    all_p = mx.concatenate([pos, ball_xy[:, None, :]], axis=1)
    all_v = mx.concatenate([vel, ball_vel_xy[:, None, :]], axis=1)
    all_s = mx.concatenate([side, mx.zeros((b, 1), dtype=pos.dtype)], axis=1)
    dp = all_p[:, None, :, :] - all_p[:, :, None, :]
    dv = all_v[:, None, :, :] - all_v[:, :, None, :]
    dist = mx.sqrt(dp[..., 0] ** 2 + dp[..., 1] ** 2 + 1e-6)
    near = 1.0 / (1.0 + dist / 5.0)
    closing = (-dv[..., 0] * dp[..., 0] - dv[..., 1] * dp[..., 1]) / (mx.maximum(dist, 0.5) * 8.0)
    rel_team = all_s[:, :, None] * all_s[:, None, :]
    return mx.stack(
        [dp[..., 0] / 30.0, dp[..., 1] / 30.0, dist / 30.0, near, dv[..., 0] / 8.0, dv[..., 1] / 8.0, closing, rel_team],
        axis=-1,
    )


def v2_path_features_mx(path):
    """Exact MLX twin of ``movement.v2_path_features_np``: ``(B, T, 14)`` float32."""
    bspeed = mx.sqrt(path[..., 3] ** 2 + path[..., 4] ** 2 + 1e-6)
    bx = (path[..., 0] + 1.0) * (PITCH_X / 2)
    by = (path[..., 1] + 1.0) * (PITCH_Y / 2)
    dx0 = (bx - bx[:, :1]) / 30.0
    dy0 = (by - by[:, :1]) / 30.0
    d0 = mx.sqrt(dx0 ** 2 + dy0 ** 2 + 1e-6)
    return mx.concatenate([path, mx.stack([bspeed, dx0, dy0, d0], axis=-1)], axis=-1)


def v2_rel_pb_mx(pos, vel, path, vis):
    """Exact MLX twin of ``movement.v2_rel_pb_np``: ``(B, K, N, 16)`` float32."""
    t_len = path.shape[1]
    has_obs = mx.any(vis, axis=-1).astype(mx.float32)  # (K,)
    idx_t = mx.arange(t_len, dtype=mx.int32)[None, :]
    j_k = mx.argmax(mx.where(vis, idx_t, -1), axis=-1)  # (K,)
    pk = path[:, j_k, :]  # (B, K, 10)
    b_k = mx.stack([(pk[..., 0] + 1.0) * (PITCH_X / 2), (pk[..., 1] + 1.0) * (PITCH_Y / 2)], axis=-1)
    bv_k = pk[..., 3:5] * 15.0
    t_jk = pk[..., 9] * HORIZON_END
    b_0 = mx.stack([(path[:, 0, 0] + 1.0) * (PITCH_X / 2), (path[:, 0, 1] + 1.0) * (PITCH_Y / 2)], axis=-1)[:, None, :]
    k_ends = mx.array(KNOT_ENDS, dtype=mx.float32)[None, :]
    k_starts = mx.array(KNOTS, dtype=mx.float32)[None, :, None, None]
    dt_ext = mx.clip(k_ends - t_jk, 0.0, 1.0)[..., None]
    b_proj = b_k + bv_k * dt_ext

    p0 = pos[:, None, :, :]
    v0 = vel[:, None, :, :]
    p_cv = p0 + v0 * k_starts

    d_start = b_k[:, :, None, :] - p0
    m_start = mx.sqrt(d_start[..., 0] ** 2 + d_start[..., 1] ** 2 + 1e-6)
    d_cv = b_k[:, :, None, :] - p_cv
    m_cv = mx.sqrt(d_cv[..., 0] ** 2 + d_cv[..., 1] ** 2 + 1e-6)
    d_proj = b_proj[:, :, None, :] - p_cv
    m_proj = mx.sqrt(d_proj[..., 0] ** 2 + d_proj[..., 1] ** 2 + 1e-6)

    ball_to_me = (bv_k[:, :, None, 0] * (-d_cv[..., 0]) + bv_k[:, :, None, 1] * (-d_cv[..., 1])) / (
        mx.maximum(m_cv, 0.5) * 15.0
    )
    me_to_proj = (v0[..., 0] * d_proj[..., 0] + v0[..., 1] * d_proj[..., 1]) / (mx.maximum(m_proj, 0.5) * 8.0)
    b_shift = mx.broadcast_to((b_k - b_0)[:, :, None, :] / 30.0, d_start.shape)
    bz = mx.broadcast_to(pk[:, :, None, 2], m_start.shape)
    bvz = mx.broadcast_to(pk[:, :, None, 5], m_start.shape)
    p_ours = mx.broadcast_to(pk[:, :, None, 6], m_start.shape)
    p_theirs = mx.broadcast_to(pk[:, :, None, 7], m_start.shape)
    p_loose = mx.broadcast_to(pk[:, :, None, 8], m_start.shape)

    feats = mx.stack(
        [
            d_start[..., 0] / 30.0,
            d_start[..., 1] / 30.0,
            m_start / 30.0,
            1.0 / (1.0 + m_start / 5.0),
            d_cv[..., 0] / 30.0,
            d_cv[..., 1] / 30.0,
            m_cv / 30.0,
            1.0 / (1.0 + m_cv / 5.0),
            d_proj[..., 0] / 30.0,
            d_proj[..., 1] / 30.0,
            m_proj / 30.0,
            1.0 / (1.0 + m_proj / 5.0),
            ball_to_me,
            me_to_proj,
            b_shift[..., 0],
            b_shift[..., 1],
            bz,
            bvz,
            p_ours,
            p_theirs,
            p_loose,
        ],
        axis=-1,
    )
    return feats * has_obs[None, :, None, None]


def network_v2(p, config: dict, w: dict, vis, bf16: bool = False):
    """Asymmetric Relational Net (``arch='v2'``) in MLX; exact twin of ``movement.Network`` v2."""
    mask = w["mask"]
    b, n = mask.shape
    t_len = w["path"].shape[1]
    n_knots = len(KNOTS)
    heads = int(config["heads"])
    dheads = int(config.get("dec_heads", heads))
    dec_silu = str(config.get("dec_act", "silu")) == "silu"
    dec_no_pre_ff = bool(config.get("dec_no_pre_ff", 0))

    p_feats = v2_derived_player_features_mx(w["feats"], w["hist"], w["pos"], w["vel"], w["kin"], w["ball"], mask)
    ball_s = mx.sqrt(w["ball"][:, 3] ** 2 + w["ball"][:, 4] ** 2 + 1e-6)[:, None]
    bf = mx.concatenate([w["ball"], ball_s], axis=-1)
    pair = v2_pair_features_mx(w["pos"], w["vel"], w["feats"][..., SIDE_FEATURE], w["ball"])
    path_v2 = v2_path_features_mx(w["path"])
    rel = v2_rel_pb_mx(w["pos"], w["vel"], w["path"], vis)

    if bf16:
        p = {k: v.astype(mx.bfloat16) for k, v in p.items()}
        p_feats = p_feats.astype(mx.bfloat16)
        bf = bf.astype(mx.bfloat16)
        pair = pair.astype(mx.bfloat16)
        path_v2 = path_v2.astype(mx.bfloat16)
        rel = rel.astype(mx.bfloat16)

    pair_h = _silu(pair @ p["pair.w1"] + p["pair.b1"])
    enc_bias = (pair_h @ p["pair.w2"] + p["pair.b2"]).transpose(0, 3, 1, 2)  # (B, heads, N+1, N+1)
    dec_bias = (enc_bias[:, :, :n, :n].transpose(0, 2, 3, 1) @ p["pair_dec.w"] + p["pair_dec.b"]).transpose(0, 3, 1, 2)

    players = p_feats @ p["embed.player.w"] + p["embed.player.b"]
    ball_tok = bf @ p["embed.ball.w"] + p["embed.ball.b"]
    x = mx.concatenate([players, ball_tok[:, None]], axis=1)
    keys = mx.concatenate([mask, mx.ones((b, 1), dtype=mx.bool_)], axis=1)
    key_mask = keys[:, None, :]
    for i in range(int(config["enc_layers"])):
        h = _ln(p, x, f"enc.{i}.ln1")
        x = x + _attn(p, h, h, f"enc.{i}.attn", heads, mask=key_mask, bias=enc_bias)
        x = x + _ff(p, _ln(p, x, f"enc.{i}.ln2"), f"enc.{i}.ff", silu=True)
    x = _ln(p, x, "enc.ln")

    att_s = (x @ p["mode.q"]) * (1.0 / math.sqrt(x.shape[-1]))
    att_s = mx.where(keys, att_s.astype(mx.float32), -1e9)
    att_w = mx.softmax(att_s, axis=-1).astype(x.dtype)
    pooled = mx.concatenate([(x * att_w[..., None]).sum(axis=1), x[:, -1]], axis=-1)
    logits = (_silu(pooled @ p["mode.w1"] + p["mode.b1"]) @ p["mode.w2"] + p["mode.b2"]).astype(mx.float32)

    dec_tokens = x[:, :-1] @ p["enc_to_dec.w"] + p["enc_to_dec.b"]

    m = path_v2 @ p["embed.path.w"] + p["embed.path.b"]
    b_causal = mx.tril(mx.ones((t_len, t_len), dtype=mx.bool_))[None]
    mh = _ln(p, m, "path.ln1")
    m = m + _attn(p, mh, mh, "path.attn", dheads, mask=b_causal)
    m = m + _ff(p, _ln(p, m, "path.ln2"), "path.ff", silu=True)
    m = _ln(p, m, "path.ln_out")
    mem = mx.concatenate([mx.broadcast_to(p["embed.null"], (b, 1, m.shape[-1])), m], axis=1)
    k_vis = mx.concatenate([mx.ones((n_knots, 1), dtype=mx.bool_), vis], axis=1)[None]
    kq = mx.broadcast_to(p["embed.knot"], (b, n_knots, m.shape[-1]))
    ball_ctx = kq + _attn(p, _ln(p, kq, "path.k_ln"), mem, "path.cross", dheads, mask=k_vis)

    rel_h = rel @ p["embed.rel.w1"] + p["embed.rel.b1"]
    rel_h = _silu(rel_h) if dec_silu else mx.maximum(rel_h, 0.0)
    rel_emb = rel_h @ p["embed.rel.w2"] + p["embed.rel.b2"]
    y = dec_tokens[:, None, :, :] + ball_ctx[:, :, None, :] + rel_emb
    self_mask = mask[:, None, None, :]
    dec_bias_k = dec_bias[:, None]  # (B, 1, dheads, N, N)
    tril = mx.tril(mx.ones((n_knots, n_knots), dtype=y.dtype))
    for i in range(int(config["dec_layers"])):
        if not dec_no_pre_ff:
            y = y + _ff(p, _ln(p, y, f"dec.{i}.ln_pre"), f"dec.{i}.ff_pre", silu=dec_silu)
        hs = _ln(p, y, f"dec.{i}.ln_self")
        y = y + _attn(p, hs, hs, f"dec.{i}.self", dheads, mask=self_mask, bias=dec_bias_k)
        ht = _ln(p, y, f"dec.{i}.ln_time")
        tmix = p[f"dec.{i}.time_mix"] * tril
        # (B, K, N, dw) -> (B, N, K, dw) -> tmix @ -> (B, K, N, dw)
        yt = (tmix @ ht.swapaxes(1, 2)).swapaxes(1, 2)
        y = y + yt @ p[f"dec.{i}.time_w"] + p[f"dec.{i}.time_b"]
        y = y + _ff(p, _ln(p, y, f"dec.{i}.ln_ff"), f"dec.{i}.ff", silu=dec_silu)
    y = _ln(p, y, "dec.ln")
    out = y @ p["head.w"] + p["head.b"]
    if bf16:
        out = out.astype(mx.float32)
    out = out.reshape(b, n_knots, n, N_MODES, 5)
    return logits, out.transpose(0, 3, 1, 2, 4)


def network(p, config: dict, feats, mask, ball, path, vis, bf16: bool = False):
    """``TorchNet.forward``: mode logits ``(B, M)`` and raw outputs ``(B, M, K, N, 5)``."""
    b, n = mask.shape
    heads = int(config["heads"])
    n_knots = len(KNOTS)
    if bf16:
        p = {k: v.astype(mx.bfloat16) for k, v in p.items()}
        feats, ball, path = feats.astype(mx.bfloat16), ball.astype(mx.bfloat16), path.astype(mx.bfloat16)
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
    w = keys.astype(x.dtype)[..., None]
    logits = (x * w).sum(1) / w.sum(1) @ p["mode.w"] + p["mode.b"]
    if bf16:
        logits = logits.astype(mx.float32)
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
    out = y @ p["head.w"] + p["head.b"]
    if bf16:
        out = out.astype(mx.float32)
    out = out.reshape(b, n_knots, n, N_MODES, 5)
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


def _forward_net(p, config: dict, w: dict, vis, bf16: bool = False):
    if config.get("arch", "v1") == "v2":
        return network_v2(p, config, w, vis, bf16=bf16)
    feats = mx.concatenate([w["feats"], w["hist"]], axis=-1) if config.get("history") else w["feats"]
    return network(p, config, feats, w["mask"], w["ball"], w["path"], vis, bf16=bf16)


def closed_multi(pos, vel, goals, effort, vmax, acc, dec, h_times: tuple[float, ...], reaction: float, run_through: bool):
    """Single-pass closed-form evaluation at fixed horizons ``h_times``: solves each knot segment ONCE and reuses
    segment endpoints when a horizon sits on a knot boundary. Returns ``ps, vs`` of shape ``(H, *batch, 2)``."""
    n_knots = len(KNOTS)
    cuts = sorted({0.0, max(float(reaction), 0.0), *map(float, KNOTS)})
    segs = []
    for s, e in zip(cuts, [*cuts[1:], None], strict=True):
        mid = s + 0.5 if e is None else 0.5 * (s + e)
        k = int(np.searchsorted(np.asarray(KNOTS), mid, side="right") - 1)
        drift = mid < reaction
        paced = bool(run_through) and k < n_knots - 1
        segs.append((s, BIG_TIME if e is None else e - s, drift, goals[k], effort[k], paced))

    px, py = pos[..., 0], pos[..., 1]
    vx, vy = vel[..., 0], vel[..., 1]
    results_p: dict[int, mx.array] = {}
    results_v: dict[int, mx.array] = {}
    for j, (s, span, drift, goal, eff, paced) in enumerate(segs):
        seg = None if drift else _segment(
            MLX_OPS, px, py, vx, vy, goal[..., 0], goal[..., 1], eff, vmax, acc, dec, span, None, paced
        )  # fmt: skip
        end_state = None
        if j + 1 < len(segs):
            end_state = _state(MLX_OPS, seg, span, drift, px, py, vx, vy)
        for hi, t_h in enumerate(h_times):
            if hi in results_p:
                continue
            if j + 1 == len(segs) or t_h <= s + span + 1e-9:
                if end_state is not None and abs(t_h - (s + span)) <= 1e-7:
                    st = end_state
                else:
                    st = _state(MLX_OPS, seg, max(t_h - s, 0.0), drift, px, py, vx, vy)
                results_p[hi] = MLX_OPS.stack([st[0], st[1]])
                results_v[hi] = MLX_OPS.stack([st[2], st[3]])
        if end_state is not None:
            px, py, vx, vy = end_state
    return mx.stack([results_p[i] for i in range(len(h_times))], axis=0), mx.stack(
        [results_v[i] for i in range(len(h_times))], axis=0
    )


# 8 knot-aligned horizons: 0.3, 0.6, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0 s (every knot boundary + 2s/3s/4s!)
MULTI_HORIZON_IDX = (2, 5, 9, 14, 19, 24, 29, 39)
MULTI_HORIZON_TIMES = tuple((h + 1) / HZ for h in MULTI_HORIZON_IDX)
EVAL_HORIZON_IDX = (9, 19, 29, 39)
EVAL_HORIZON_TIMES = (1.0, 2.0, 3.0, 4.0)


def horizon_loss(p, config: dict, w: dict, h_idx: np.ndarray, vis, reaction: float, wta: bool, vel_weight: float,
                 mean_weight: float = 0.0, weighted: bool = True, bf16: bool = False):  # fmt: skip
    """``train_movement.horizon_loss`` for windows sorted by horizon (``h_idx``, host array, non-increasing).
    Returns the loss, the per-window NLL, the mode means ``(B, M, N, 2)``, mode log-probabilities, real positions and
    the valid mask."""
    logits, out = _forward_net(p, config, w, vis, bf16=bf16)
    logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    pos = mx.broadcast_to(w["pos"][:, None], (len(h_idx), N_MODES, *w["pos"].shape[1:]))
    vel = mx.broadcast_to(w["vel"][:, None], pos.shape)
    goal_lead = float(config.get("goal_lead", GOAL_LEAD))
    lead = mx.array([t + goal_lead for t in KNOT_ENDS], dtype=mx.float32)[None, None, :, None, None]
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
    tgt = w["target"].astype(w["pos"].dtype) if w["target"].dtype == mx.float16 else w["target"]
    target_h = mx.take_along_axis(tgt, h[:, None, None, None], axis=2)[:, :, 0]
    target_prev = mx.take_along_axis(tgt, prev_h[:, None, None, None], axis=2)[:, :, 0]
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


def multi_horizon_loss(
    p,
    config: dict,
    w: dict,
    vis,
    reaction: float,
    wta: bool,
    vel_weight: float,
    fde_weight: float = 0.0,
    mean_weight: float = 0.0,
    top1_weight: float = 0.0,
    involved_weight: float = INVOLVED_WEIGHT,
    event_weight: float = EVENT_WEIGHT,
    bf16: bool = False,
):
    """Joint multi-horizon closed-form trajectory supervision across all 8 knot-aligned horizons
    ``MULTI_HORIZON_TIMES`` in ONE forward + closed-form pass."""
    logits, out = _forward_net(p, config, w, vis, bf16=bf16)
    logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)  # (B, M)
    b = int(w["pos"].shape[0])
    pos = mx.broadcast_to(w["pos"][:, None], (b, N_MODES, *w["pos"].shape[1:]))
    vel = mx.broadcast_to(w["vel"][:, None], pos.shape)
    goal_lead = float(config.get("goal_lead", GOAL_LEAD))
    lead = mx.array([t + goal_lead for t in KNOT_ENDS], dtype=mx.float32)[None, None, :, None, None]
    goal = pos[:, :, None] + vel[:, :, None] * lead + float(config["goal_scale"]) * out[..., :2]
    effort = mx.clip(mx.sigmoid(out[..., 2]), MIN_EFFORT, 1.0)
    spread = MIN_SPREAD + mx.logaddexp(out[..., 3:5], 0.0)
    n_pts = len(SIGMA_POINTS)
    z = mx.array(SIGMA_POINTS, dtype=mx.float32)[None, None, :, None, None]
    goals = goal[:, :, None] + spread[:, :, None] * z  # (B, M, P, K, N, 2)
    efforts = mx.broadcast_to(effort[:, :, None], (*goal.shape[:2], n_pts, *effort.shape[2:]))
    kin = w["kin"][:, None, None]
    pos_p = mx.broadcast_to(pos[:, :, None], (*pos.shape[:2], n_pts, *pos.shape[2:]))
    vel_p = mx.broadcast_to(vel[:, :, None], pos_p.shape)
    ps, vs = closed_multi(
        pos_p, vel_p, goals.transpose(3, 0, 1, 2, 4, 5), efforts.transpose(3, 0, 1, 2, 4),
        kin[..., 0], kin[..., 1], kin[..., 2], MULTI_HORIZON_TIMES, reaction, bool(config.get("run_through", 0)),
    )  # (H, B, M, P, N, 2)
    ps = ps.transpose(1, 0, 2, 3, 4, 5)  # (B, H, M, P, N, 2)
    vs = vs.transpose(1, 0, 2, 3, 4, 5)
    mu, (ca, cb, cc) = rollout_gaussian(ps)  # (B, H, M, N, 2)
    v_pred = vs[:, :, :, 0]  # (B, H, M, N, 2)

    h_arr = mx.array(MULTI_HORIZON_IDX, dtype=mx.int32)
    n_h = len(MULTI_HORIZON_IDX)
    # Gather targets at the 8 horizons: w["target"] is (B, N, 40, 2) -> (B, H, N, 2)
    tgt_h = w["target"][:, :, h_arr, :].astype(mx.float32).transpose(0, 2, 1, 3)
    tmask_h = w["tmask"][:, :, h_arr].transpose(0, 2, 1)  # (B, H, N)
    real = w["pos"][:, None, :, :] + tgt_h  # (B, H, N, 2)

    # 0.3 s smooth backward velocity target (matching VEL_FRAMES=3): for h=2 (0.3s) prev is anchor pos (det0)
    prev_idx = mx.array([max(h - 3, 0) for h in MULTI_HORIZON_IDX], dtype=mx.int32)
    tgt_prev = w["target"][:, :, prev_idx, :].astype(mx.float32).transpose(0, 2, 1, 3)
    tmask_prev = w["tmask"][:, :, prev_idx].transpose(0, 2, 1)
    is_first = mx.array([h < 3 for h in MULTI_HORIZON_IDX], dtype=mx.bool_)[None, :, None]
    prev_pos = mx.where(is_first[..., None], w["pos"][:, None, :, :], w["pos"][:, None, :, :] + tgt_prev)
    prev_seen = mx.where(is_first, w["det0"][:, None, :], tmask_prev)
    dt_v = mx.array([(h + 1) / HZ if h < 3 else 0.3 for h in MULTI_HORIZON_IDX], dtype=mx.float32)[None, :, None, None]
    v_real = (real - prev_pos) / dt_v

    valid = (w["mask"][:, None, :] & tmask_h).astype(mx.float32)  # (B, H, N)
    inv_w = 1.0 + (involved_weight - 1.0) * w["involved"].astype(mx.float32)[:, None, :]
    # Slight focus on 1-3s bar band while keeping 0.3/0.6/4.0 strongly supervised
    h_w = mx.array([0.7, 0.85, 1.15, 1.15, 1.2, 1.15, 1.15, 0.85], dtype=mx.float32)[None, :, None]
    weight = valid * inv_w * h_w  # (B, H, N)

    r = real[:, :, None, :, :] - mu  # (B, H, M, N, 2)
    det = ca * cc - cb**2
    maha = (cc * r[..., 0] ** 2 - 2 * cb * r[..., 0] * r[..., 1] + ca * r[..., 1] ** 2) / det
    logn = -math.log(2 * math.pi) - 0.5 * mx.log(det) - 0.5 * maha  # (B, H, M, N)
    # Average scene log-likelihood over horizons so per_mode stays at single-scene scale (~22 players) relative to logp
    per_mode = (logn * weight[:, :, None, :]).sum(axis=(1, 3)) / n_h  # (B, M)
    count = weight.sum(axis=(1, 2))  # (B,)
    has = count > 0
    count_h = mx.maximum(count / n_h, 1e-9)
    count_safe = mx.maximum(count, 1e-9)
    rows = mx.arange(b)
    best = mx.stop_gradient(mx.argmax(per_mode, axis=-1))
    mixture = -mx.logsumexp(logp + per_mode, axis=-1) / count_h
    nll = -per_mode[rows, best] / count_h - logp[rows, best] if wta else mixture

    # Smooth 0.3s velocity L1 on best mode
    v_weight = weight * prev_seen.astype(mx.float32)
    v_best = v_pred[rows, :, best]  # (B, H, N, 2)
    v_err = (mx.abs(v_best - v_real).sum(-1) * v_weight).sum(axis=(1, 2)) / mx.maximum(v_weight.sum(axis=(1, 2)), 1e-9)
    loss = nll + vel_weight * v_err

    # Direct smooth Euclidean displacement losses (prevent spread inflation from attenuating position gradients!)
    if fde_weight > 0:
        mu_best = mu[rows, :, best]  # (B, H, N, 2)
        d_best = mx.sqrt(((mu_best - real) ** 2).sum(-1) + 1e-4)
        loss = loss + fde_weight * (d_best * weight).sum(axis=(1, 2)) / count_safe
    if mean_weight > 0:
        probs = mx.exp(logp)
        mu_mean = (probs[:, None, :, None, None] * mu).sum(axis=2)  # (B, H, N, 2)
        d_mean = mx.sqrt(((mu_mean - real) ** 2).sum(-1) + 1e-4)
        loss = loss + mean_weight * (d_mean * weight).sum(axis=(1, 2)) / count_safe
    if top1_weight > 0:
        top_m = mx.stop_gradient(mx.argmax(logp, axis=-1))
        mu_top = mu[rows, :, top_m]
        d_top = mx.sqrt(((mu_top - real) ** 2).sum(-1) + 1e-4)
        loss = loss + top1_weight * (d_top * weight).sum(axis=(1, 2)) / count_safe

    win = has.astype(mx.float32) * (1.0 + (event_weight - 1.0) * w["event"].astype(mx.float32))
    total = (loss * win).sum() / mx.maximum(win.sum(), 1.0)
    return total


# --------------------------------------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------------------------------------


def horizon_spread(batch: int) -> np.ndarray:
    """The horizon indices (1 to ``N_FUTURE - 1``) of a batch, longest first: each about equally often."""
    h = np.arange(N_FUTURE - 1, 0, -1)
    return np.sort(h[np.arange(batch) % len(h)])[::-1].copy()


def cosine_lr(base: float, step: int, total: int, warmup_steps: int = 0) -> float:
    """Linear warmup then ``CosineAnnealingLR`` to 0."""
    if warmup_steps > 0 and step < warmup_steps:
        return base * (step + 1) / warmup_steps
    rem = max(total - warmup_steps, 1)
    prog = min(max(step - warmup_steps, 0) / rem, 1.0)
    return base * (1.0 + math.cos(math.pi * prog)) / 2.0


def clipped_adamw(params: dict, grads: dict, m: dict, v: dict, t, lr, weight_decay: float = WEIGHT_DECAY):
    """``clip_grad_norm_`` to ``MAX_GRAD_NORM`` then ``torch.optim.AdamW`` (``weight_decay``, bias correction):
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
        pk = params[k] * (1 - lr * weight_decay) - step_size * mk / (mx.sqrt(vk) / root_bc2 + ADAM_EPS)
        new_p[k] = mx.where(ok, pk, params[k])
        new_m[k] = mx.where(ok, mk, m[k])
        new_v[k] = mx.where(ok, vk, v[k])
    return new_p, new_m, new_v, mx.where(ok, t_new, t), 1 - ok.astype(mx.int32)


def build_step(config: dict, h_idx: np.ndarray, vis, args, wta: bool):
    """The compiled train step ``(params, m, v, t, data, idx, flip, lr) -> (params, m, v, t, loss, skipped)``: the
    batch ``idx`` of ``data``, mirrored where ``flip``, its loss and gradient, then ``clipped_adamw``."""
    use_multi = bool(getattr(args, "multi_horizon", False))
    bf16 = bool(getattr(args, "bf16", False))
    wd = float(getattr(args, "weight_decay", WEIGHT_DECAY))

    def loss_fn(p, batch):
        if use_multi:
            return multi_horizon_loss(
                p,
                config,
                batch,
                vis,
                args.reaction,
                wta,
                args.vel_weight,
                fde_weight=getattr(args, "fde_weight", 0.0),
                mean_weight=args.mean_weight,
                top1_weight=getattr(args, "top1_weight", 0.0),
                involved_weight=getattr(args, "involved_weight", INVOLVED_WEIGHT),
                event_weight=getattr(args, "event_weight", EVENT_WEIGHT),
                bf16=bf16,
            )
        return horizon_loss(p, config, batch, h_idx, vis, args.reaction, wta, args.vel_weight, args.mean_weight, bf16=bf16)[0]

    grad_fn = mx.value_and_grad(loss_fn)

    if use_multi and bool(config.get("run_through", 0)):
        # Paced (run-through) closed_multi backward exceeds Metal's 31-buffer fused kernel limit when the whole step
        # is compiled together; compiling the optimizer step while keeping the kinematics un-fused avoids the overflow.
        opt_fn = mx.compile(lambda params, grads, m, v, t, lr: clipped_adamw(params, grads, m, v, t, lr, weight_decay=wd))

        def step_rt(params, m, v, t, data, idx, flip, lr):
            loss, grads = grad_fn(params, mirror({k: data[k][idx] for k in FIELDS}, flip))
            params, m, v, t, skipped = opt_fn(params, grads, m, v, t, lr)
            return params, m, v, t, loss, skipped

        return step_rt

    def step(params, m, v, t, data, idx, flip, lr):
        loss, grads = grad_fn(params, mirror({k: data[k][idx] for k in FIELDS}, flip))
        params, m, v, t, skipped = clipped_adamw(params, grads, m, v, t, lr, weight_decay=wd)
        return params, m, v, t, loss, skipped

    return mx.compile(step)


def windows_dict(w: Windows, target_fp16: bool = False) -> dict[str, mx.array]:
    out = {}
    for k in FIELDS:
        arr = getattr(w, k).numpy()
        if target_fp16 and k == "target":
            out[k] = mx.array(arr.astype(np.float16))
        else:
            out[k] = mx.array(arr)
    return out


def evaluate(params, config: dict, data: dict, vis, reaction: float) -> dict:
    """Fast single-pass inner-validation NLL per player and displacement errors at 1, 2, 3 and 4 s."""
    n = int(data["pos"].shape[0])
    closed = uses_closed_kinematics(config)
    if not closed:
        # Fallback to exact per-horizon path for Euler kinematics
        out = {}
        for h_s in EVAL_HORIZON_TIMES:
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

    sums = np.zeros((len(EVAL_HORIZON_TIMES), 7), dtype=np.float64)
    h_arr = mx.array(EVAL_HORIZON_IDX, dtype=mx.int32)
    goal_lead = float(config.get("goal_lead", GOAL_LEAD))
    lead = mx.array([t + goal_lead for t in KNOT_ENDS], dtype=mx.float32)[None, None, :, None, None]
    z = mx.array(SIGMA_POINTS, dtype=mx.float32)[None, None, :, None, None]
    n_pts = len(SIGMA_POINTS)
    h_times_mx = mx.array(EVAL_HORIZON_TIMES, dtype=mx.float32)[None, :, None, None]

    for lo in range(0, n, EVAL_BATCH):
        part = {k: v[lo : lo + EVAL_BATCH] for k, v in data.items()}
        b = int(part["pos"].shape[0])
        logits, out_raw = _forward_net(params, config, part, vis, bf16=False)
        logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        pos = mx.broadcast_to(part["pos"][:, None], (b, N_MODES, *part["pos"].shape[1:]))
        vel = mx.broadcast_to(part["vel"][:, None], pos.shape)
        goal = pos[:, :, None] + vel[:, :, None] * lead + float(config["goal_scale"]) * out_raw[..., :2]
        effort = mx.clip(mx.sigmoid(out_raw[..., 2]), MIN_EFFORT, 1.0)
        spread = MIN_SPREAD + mx.logaddexp(out_raw[..., 3:5], 0.0)
        goals = goal[:, :, None] + spread[:, :, None] * z
        efforts = mx.broadcast_to(effort[:, :, None], (*goal.shape[:2], n_pts, *effort.shape[2:]))
        kin = part["kin"][:, None, None]
        pos_p = mx.broadcast_to(pos[:, :, None], (*pos.shape[:2], n_pts, *pos.shape[2:]))
        vel_p = mx.broadcast_to(vel[:, :, None], pos_p.shape)
        ps, _ = closed_multi(
            pos_p, vel_p, goals.transpose(3, 0, 1, 2, 4, 5), efforts.transpose(3, 0, 1, 2, 4),
            kin[..., 0], kin[..., 1], kin[..., 2], EVAL_HORIZON_TIMES, reaction, bool(config.get("run_through", 0)),
        )
        ps = ps.transpose(1, 0, 2, 3, 4, 5)  # (B, 4, M, P, N, 2)
        mu, (ca, cb, cc) = rollout_gaussian(ps)  # (B, 4, M, N, 2)
        tgt_h = part["target"][:, :, h_arr, :].astype(mx.float32).transpose(0, 2, 1, 3)
        tmask_h = part["tmask"][:, :, h_arr].transpose(0, 2, 1)
        real = part["pos"][:, None, :, :] + tgt_h
        valid = (part["mask"][:, None, :] & tmask_h).astype(mx.float32)  # (B, 4, N)
        r = real[:, :, None, :, :] - mu
        det = ca * cc - cb**2
        maha = (cc * r[..., 0] ** 2 - 2 * cb * r[..., 0] * r[..., 1] + ca * r[..., 1] ** 2) / det
        logn = -math.log(2 * math.pi) - 0.5 * mx.log(det) - 0.5 * maha
        per_mode = (logn * valid[:, :, None, :]).sum(axis=-1)  # (B, 4, M)
        cnt = valid.sum(axis=-1)  # (B, 4)
        nll = mx.where(cnt > 0, -mx.logsumexp(logp[:, None, :] + per_mode, axis=-1), 0.0)  # sum over players

        rows = mx.arange(b)
        top_m = mx.argmax(logp, axis=-1)
        top = mu[rows, :, top_m]  # (B, 4, N, 2)
        mean = (mx.exp(logp)[:, None, :, None, None] * mu).sum(axis=2)
        cv = part["pos"][:, None, :, :] + part["vel"][:, None, :, :] * h_times_mx
        inv_valid = valid * part["involved"].astype(mx.float32)[:, None, :]
        top_err = mx.linalg.norm(top - real, axis=-1)
        batch_terms = mx.stack(
            [
                nll.sum(axis=0),
                (top_err * valid).sum(axis=(0, 2)),
                (mx.linalg.norm(mean - real, axis=-1) * valid).sum(axis=(0, 2)),
                (mx.linalg.norm(cv - real, axis=-1) * valid).sum(axis=(0, 2)),
                (mx.linalg.norm(part["pos"][:, None, :, :] - real, axis=-1) * valid).sum(axis=(0, 2)),
                valid.sum(axis=(0, 2)),
                (top_err * inv_valid).sum(axis=(0, 2)),
            ],
            axis=-1,
        )
        inv_cnt = inv_valid.sum(axis=(0, 2))
        mx.eval(batch_terms, inv_cnt)
        sums += np.array(batch_terms, dtype=np.float64)
        if lo == 0:
            inv_sums = np.array(inv_cnt, dtype=np.float64)
        else:
            inv_sums += np.array(inv_cnt, dtype=np.float64)
    out = {}
    for j, h_s in enumerate(EVAL_HORIZON_TIMES):
        c = sums[j, 5]
        out[f"{h_s:.0f}s"] = {
            "nll_per_player": sums[j, 0] / c,
            "fde_model": sums[j, 1] / c,
            "fde_model_mean": sums[j, 2] / c,
            "fde_involved": sums[j, 6] / max(inv_sums[j], 1.0),
            "fde_constant_velocity": sums[j, 3] / c,
            "fde_static": sums[j, 4] / c,
            "players": int(c),
        }
    return out


def train(args) -> None:
    mx.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    if args.arch == "v2":
        config = dict(
            V2_DEFAULT_CONFIG,
            tau_obs=args.tau_obs,
            history=1,
            width=args.width,
            ff=args.ff or 2 * args.width,
            enc_layers=args.enc_layers,
            dec_width=args.dec_width,
            dec_ff=args.dec_ff,
            dec_layers=args.dec_layers,
            dec_act=args.dec_act,
            dec_no_pre_ff=args.dec_no_pre_ff,
            goal_lead=args.goal_lead,
            run_through=args.run_through,
            kinematics=args.kinematics,
        )
    else:
        config = dict(
            DEFAULT_CONFIG,
            tau_obs=args.tau_obs,
            history=args.history,
            width=args.width,
            ff=args.ff or 4 * args.width,
            enc_layers=args.enc_layers,
            dec_layers=args.dec_layers,
            goal_lead=args.goal_lead,
            run_through=args.run_through,
            kinematics=args.kinematics,
        )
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
    tr = windows_dict(tr_t, target_fp16=True)
    va, ev = windows_dict(va_t, target_fp16=True), windows_dict(ev_t, target_fp16=True)
    n_train = len(tr_t)
    del tr_t, va_t, ev_t
    if args.epochs <= args.wta_epochs:
        raise ValueError(f"--epochs {args.epochs} leaves no epoch after the {args.wta_epochs} winner-takes-all epochs")
    _say(
        f"arch={config.get('arch','v1')} params={sum(int(np.prod(s)) for s in weight_shapes(config).values())} "
        f"train={n_train} val={va['pos'].shape[0]} events={ev['pos'].shape[0]} "
        f"multi={args.multi_horizon} bf16={args.bf16} rt={args.run_through} lead={args.goal_lead}"
    )
    params = load_params(args.init, config) if args.init else initial_params(config, args.seed)
    ema_params = dict(params) if args.ema > 0 else None
    m = {k: mx.zeros_like(v) for k, v in params.items()}
    v = {k: mx.zeros_like(v) for k, v in params.items()}
    t = mx.array(0.0)
    h_idx = horizon_spread(args.batch)
    steps = {wta: build_step(config, h_idx, vis, args, wta) for wta in (True, False)}
    steps_per_epoch = max(1, min(n_train, args.epoch_size) // args.batch)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = int(round(args.warmup_epochs * steps_per_epoch))
    best, best_params, bad_epochs, history, done = float("inf"), None, 0, [], 0
    start = time.time()
    for epoch in range(args.epochs):
        ep_t0 = time.time()
        perm = rng.permutation(n_train)
        loss_sum, skipped = mx.array(0.0), mx.array(0)
        step = steps[epoch < args.wta_epochs]
        for s in range(steps_per_epoch):
            idx = mx.array(perm[s * args.batch : (s + 1) * args.batch])
            flip = mx.array(rng.random(args.batch) < 0.5)
            lr = mx.array(cosine_lr(args.lr, done, total_steps, warmup_steps), dtype=mx.float32)
            params, m, v, t, loss, bad = step(params, m, v, t, tr, idx, flip, lr)
            loss_sum, skipped = loss_sum + loss, skipped + bad
            done += 1
            if (s + 1) % 16 == 0 or s + 1 == steps_per_epoch:
                if ema_params is not None:
                    d = args.ema ** 16
                    ema_params = {k: d * ema_params[k] + (1.0 - d) * params[k] for k in params}
                    mx.eval(params, ema_params, m, v, t, loss_sum, skipped)
                else:
                    mx.eval(params, m, v, t, loss_sum, skipped)
            else:
                mx.async_eval(params, m, v, t, loss_sum, skipped)
        win_s = (steps_per_epoch * args.batch) / max(time.time() - ep_t0, 1e-6)
        mx.clear_cache()
        eval_p = ema_params if (ema_params is not None and epoch >= max(args.wta_epochs, 2)) else params
        scores = evaluate(eval_p, config, va, vis, args.reaction)
        events = evaluate(eval_p, config, ev, vis, args.reaction)
        nll = float(np.mean([s["nll_per_player"] for s in scores.values()]))
        fde13 = float(np.mean([scores[h]["fde_model_mean"] for h in ("1s", "2s", "3s")]))
        event13 = float(np.mean([events[h]["fde_model"] for h in ("1s", "2s", "3s")]))
        event_inv13 = float(np.mean([events[h]["fde_involved"] for h in ("1s", "2s", "3s")]))
        val = {"nll": nll, "fde": fde13, "event": event13}[args.select]
        history.append({
            "epoch": epoch,
            "train_loss": float(loss_sum) / steps_per_epoch,
            "val_nll": round(nll, 4),
            "fde_2s": round(scores["2s"]["fde_model"], 4),
            "fde_mean_1_3s": round(fde13, 4),
            "event_fde_mode_1_3s": round(event13, 4),
            "event_inv_1_3s": round(event_inv13, 4),
            "win_s": round(win_s, 0),
            "skipped_steps": int(skipped),
            "minutes": round((time.time() - start) / 60, 2),
        })
        _say(json.dumps(history[-1]))
        if val < best - 1e-4 and epoch >= args.wta_epochs:
            best, best_params, bad_epochs = val, dict(eval_p), 0
            ckpt = Path(args.checkpoint)
            tmp = ckpt.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, config=json.dumps(config), **export_params(eval_p))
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
        "model": f"movement set transformer {config.get('arch','v1')} (PRD §6.1)",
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
                "arch",
                "lr",
                "batch",
                "epochs",
                "epoch_size",
                "wta_epochs",
                "warmup_epochs",
                "vel_weight",
                "fde_weight",
                "mean_weight",
                "top1_weight",
                "involved_weight",
                "event_weight",
                "weight_decay",
                "ema",
                "multi_horizon",
                "bf16",
                "select",
                "val_limit",
                "init",
                "history",
                "width",
                "ff",
                "enc_layers",
                "dec_width",
                "dec_ff",
                "dec_layers",
                "dec_act",
                "goal_lead",
                "run_through",
                "with_2019",
                "patience",
                "seed",
                "tau_obs",
            )
        },
        "minutes": (time.time() - start) / 60,
    }
    Path(args.card).write_text(json.dumps(card, indent=1) + "\n")
    _say(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB) and {args.card}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--arch", choices=("v1", "v2"), default="v1")
    t.add_argument("--tau-obs", type=float, default=DEFAULT_CONFIG["tau_obs"])
    t.add_argument("--history", type=int, choices=(0, 1), default=1)
    t.add_argument("--width", type=int, default=DEFAULT_CONFIG["width"])
    t.add_argument("--ff", type=int, default=0)
    t.add_argument("--enc-layers", type=int, default=DEFAULT_CONFIG["enc_layers"])
    t.add_argument("--dec-width", type=int, default=64)
    t.add_argument("--dec-ff", type=int, default=192)
    t.add_argument("--dec-layers", type=int, default=DEFAULT_CONFIG["dec_layers"])
    t.add_argument("--dec-act", choices=("silu", "relu"), default="silu")
    t.add_argument("--dec-no-pre-ff", type=int, choices=(0, 1), default=0)
    t.add_argument("--goal-lead", type=float, default=GOAL_LEAD)
    t.add_argument("--run-through", type=int, choices=(0, 1), default=0)
    t.add_argument("--kinematics", choices=("euler", "closed"), default=KINEMATICS_DEFAULT)
    t.add_argument("--with-2019", action="store_true")
    t.add_argument("--reaction", type=float, default=0.0)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--batch", type=int, default=512)
    t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--epoch-size", type=int, default=10**9)
    t.add_argument("--wta-epochs", type=int, default=1)
    t.add_argument("--warmup-epochs", type=float, default=0.0)
    t.add_argument("--vel-weight", type=float, default=0.1)
    t.add_argument("--fde-weight", type=float, default=0.0)
    t.add_argument("--mean-weight", type=float, default=0.0)
    t.add_argument("--top1-weight", type=float, default=0.0)
    t.add_argument("--involved-weight", type=float, default=INVOLVED_WEIGHT)
    t.add_argument("--event-weight", type=float, default=EVENT_WEIGHT)
    t.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    t.add_argument("--ema", type=float, default=0.0)
    t.add_argument("--multi-horizon", action="store_true")
    t.add_argument("--bf16", action="store_true")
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
