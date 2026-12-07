"""Train the movement model of PRD §6.1 (PyTorch on MPS, in its own venv outside the Halo environment).

    python -m halo_sport.train_movement build            # training windows -> $HALO_SPORT_DATA/cache/movement
    python -m halo_sport.train_movement physics          # fit the calibrated-physics fallback
    python -m halo_sport.train_movement train [--tau-obs 0.15] [--out halo_sport/fitted/movement_weights.npz]

Data: the 18 calibration matches (IDSSE J03WR9 and SkillCorner 2006229 held out for inner validation). Anchors
every 0.2 s of in-play time plus every kick; positions every 0.1 s up to 4.0 s; stoppage windows are dropped.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from halo_sport import tracking_data as td
from halo_sport.kscev import PITCH_Y
from halo_sport.movement import (
    BALL_MIRROR,
    DEFAULT_CONFIG,
    DT,
    FITTED,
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
    PHYSICS,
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
    KINEMATICS,
    N_FUTURE,
    OUT_DIR,
    SC2019_MATCHES,
    TRAIN_MATCHES,
    VAL_MATCHES,
    WINDOWS_VERSION,
    build_all,
    check_match_lists,
    check_priors,
    fit_kinematics,
    fit_physics,
    fit_physics_blend,
)

CARD = FITTED / "movement_model_card.json"
EVENT_WEIGHT = 3.0  # loss weight of a window anchored at a real kick, arrival or interception (DEFAULT)
INVOLVED_WEIGHT = 3.0  # loss weight of a player whose real track comes near the ball (DEFAULT)
ROLLOUT_SHAPES = 8  # row counts a compiled rollout step is built for; each costs one compile


def _say(text: str) -> None:
    sys.stderr.write(f"{time.strftime('%H:%M:%S')} {text}\n")
    sys.stderr.flush()


# --------------------------------------------------------------------------------------------------------------------
# PyTorch twin of the NumPy network and kinematics
# --------------------------------------------------------------------------------------------------------------------


def _pname(name: str) -> str:
    return name.replace(".", "__")


class TorchNet(torch.nn.Module):
    """The network of ``movement.Network``, with the same weight names (``.`` written as ``__``)."""

    def __init__(self, config: dict, seed: int = 0):
        super().__init__()
        self.config = dict(config)
        gen = torch.Generator().manual_seed(seed)
        params = {}
        for name, shape in weight_shapes(config).items():
            if name.endswith(".w") and len(shape) == 1:
                init = torch.ones(shape)
            elif name in ("embed.null", "embed.knot"):
                init = 0.02 * torch.randn(shape, generator=gen)
            elif len(shape) == 1:
                init = torch.zeros(shape)
            else:
                init = torch.randn(shape, generator=gen) / math.sqrt(shape[0])
            if name == "head.w":
                init = init * 0.1
            params[_pname(name)] = torch.nn.Parameter(init)
        self.params = torch.nn.ParameterDict(params)
        self.heads = int(config["heads"])

    def p(self, name: str) -> torch.Tensor:
        return self.params[_pname(name)]

    def _ln(self, x, name):
        return torch.nn.functional.layer_norm(x, x.shape[-1:], self.p(f"{name}.w"), self.p(f"{name}.b"), 1e-5)

    def _attn(self, q_in, kv_in, name, mask=None):
        width = q_in.shape[-1]
        dh = width // self.heads

        def split(x):
            return x.reshape(x.shape[:-1] + (self.heads, dh)).transpose(-2, -3)

        q = split(q_in @ self.p(f"{name}.wq") + self.p(f"{name}.bq"))
        k = split(kv_in @ self.p(f"{name}.wk") + self.p(f"{name}.bk"))
        v = split(kv_in @ self.p(f"{name}.wv") + self.p(f"{name}.bv"))
        out = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=None if mask is None else mask.unsqueeze(-3)
        ).transpose(-2, -3)
        return out.reshape(out.shape[:-2] + (width,)) @ self.p(f"{name}.wo") + self.p(f"{name}.bo")

    def _ff(self, x, name):
        return torch.relu(x @ self.p(f"{name}.w1") + self.p(f"{name}.b1")) @ self.p(f"{name}.w2") + self.p(
            f"{name}.b2"
        )

    def forward(self, feats, mask, ball, path, vis):
        """``feats (B, N, F)``, ``mask (B, N)``, ``ball (B, 7)``, ``path (B, T, 10)``, ``vis (K, T)``.

        Returns mode logits ``(B, M)`` and raw outputs ``(B, M, K, N, 5)``.
        """
        b, n = mask.shape
        n_knots = len(KNOTS)
        players = feats @ self.p("embed.player.w") + self.p("embed.player.b")
        ball_tok = ball @ self.p("embed.ball.w") + self.p("embed.ball.b")
        x = torch.cat([players, ball_tok[:, None]], dim=1)
        keys = torch.cat([mask, torch.ones(b, 1, dtype=torch.bool, device=mask.device)], dim=1)
        key_mask = keys[:, None, :]
        for i in range(int(self.config["enc_layers"])):
            h = self._ln(x, f"enc.{i}.ln1")
            x = x + self._attn(h, h, f"enc.{i}.attn", key_mask)
            x = x + self._ff(self._ln(x, f"enc.{i}.ln2"), f"enc.{i}.ff")
        x = self._ln(x, "enc.ln")
        w = keys.float()[..., None]
        logits = (x * w).sum(1) / w.sum(1) @ self.p("mode.w") + self.p("mode.b")
        tokens = x[:, :-1]

        mem = path @ self.p("embed.path.w") + self.p("embed.path.b")
        mem = torch.cat([self.p("embed.null").expand(b, 1, -1), mem], dim=1)
        vis = torch.cat([torch.ones(n_knots, 1, dtype=torch.bool, device=vis.device), vis], dim=1)
        cross_mask = vis.repeat_interleave(n, dim=0)[None]
        self_mask = mask[:, None, None, :]
        y = (tokens[:, None] + self.p("embed.knot")[None, :, None]).reshape(b, n_knots * n, -1)
        for i in range(int(self.config["dec_layers"])):
            h = self._ln(y, f"dec.{i}.ln1")
            y = y + self._attn(h, mem, f"dec.{i}.cross", cross_mask)
            h = self._ln(y, f"dec.{i}.ln2").reshape(b, n_knots, n, -1)
            y = y + self._attn(h, h, f"dec.{i}.self", self_mask).reshape(y.shape)
            y = y + self._ff(self._ln(y, f"dec.{i}.ln3"), f"dec.{i}.ff")
        y = self._ln(y, "dec.ln")
        out = (y @ self.p("head.w") + self.p("head.b")).reshape(b, n_knots, n, N_MODES, 5)
        return logits, out.permute(0, 3, 1, 2, 4)

    def load_weights(self, path: str) -> None:
        """Start from saved weights; their network config must match this one's."""
        with np.load(path, allow_pickle=False) as z:
            if weight_shapes(json.loads(str(z["config"]))) != weight_shapes(self.config):
                raise ValueError(f"{path} holds another network shape than this run's config")
            with torch.no_grad():
                for name in weight_shapes(self.config):
                    self.p(name).copy_(torch.from_numpy(z[name]))

    def export(self) -> dict[str, np.ndarray]:
        return {name: self.p(name).detach().cpu().numpy().astype(np.float32) for name in weight_shapes(self.config)}


def torch_step(p, v, goal, effort, vmax, acc, dec, chase, dt: float = DT, time_left: float | None = None):
    """``movement.kinematic_step`` in PyTorch, operation for operation."""
    d = goal - p
    dist = torch.sqrt(d[..., 0] ** 2 + d[..., 1] ** 2 + 1e-24)
    dhat = d / torch.clamp(dist, min=1e-9)[..., None]
    good = torch.clamp(v[..., 0] * dhat[..., 0] + v[..., 1] * dhat[..., 1], min=0.0)
    bad = v - good[..., None] * dhat
    bad_speed = torch.sqrt(bad[..., 0] ** 2 + bad[..., 1] ** 2 + 1e-24)
    cut = torch.minimum(bad_speed, dec * dt)
    bad = bad * (1.0 - cut / torch.clamp(bad_speed, min=1e-9))[..., None]
    cap = effort * vmax
    own = torch.sqrt(2.0 * dec * dist + 1e-12) if time_left is None else dist / time_left
    wanted = torch.where(chase, cap, torch.minimum(cap, own))
    new_good = torch.maximum(torch.minimum(wanted, good + effort * acc * dt), good - dec * dt)
    new_good = torch.clamp(new_good, min=0.0)
    passes = new_good * dt >= dist
    new_good = torch.where(passes, torch.zeros_like(new_good), new_good)
    p_new = torch.where(passes[..., None], goal + bad * dt, p + (new_good[..., None] * dhat + bad) * dt)
    v_new = new_good[..., None] * dhat + bad
    return p_new, v_new


def rollout_schedule(n_steps: int, reaction: float, run_through: bool) -> list[tuple[int | None, float | None]]:
    """Per step: the knot whose goal the step drives to (``None`` while the player still drifts in the reaction time)
    and the time left to that knot's end for a paced run-through step."""
    knot = np.searchsorted(np.asarray(KNOTS), np.arange(n_steps) * DT + 1e-9, side="right") - 1
    out = []
    for s in range(n_steps):
        k = int(knot[s])
        paced = run_through and k < len(KNOTS) - 1
        out.append((None, None) if s * DT < reaction - 1e-9 else (k, KNOT_ENDS[k] - s * DT if paced else None))
    return out


def torch_rollout(
    pos, vel, goals, effort, vmax, acc, dec, chase, n_steps: int, reaction: float = 0.0, run_through: bool = False
):
    """``movement.rollout`` in PyTorch: positions and velocities ``(n_steps + 1, ...)``."""
    p, v = pos, vel
    ps, vs = [p], [v]
    for k, time_left in rollout_schedule(n_steps, reaction, run_through):
        if k is None:
            p = p + v * DT
        else:
            p, v = torch_step(p, v, goals[k], effort[k], vmax, acc, dec, chase, time_left=time_left)
        ps.append(p)
        vs.append(v)
    return torch.stack(ps), torch.stack(vs)


def torch_rollout_at(
    pos, vel, goals, effort, vmax, acc, dec, chase, steps: torch.Tensor, reaction: float = 0.0, run_through=False,
    step_fn=torch_step, shapes: int = 0,
):  # fmt: skip
    """``torch_rollout`` read at one step per window: positions and velocities ``(B, ...)`` at ``steps (B,)``.
    Window ``b`` is the leading axis of ``pos``, ``vel``, ``vmax``, ``acc``, ``dec`` and ``chase`` and the second of
    ``goals`` and ``effort`` ``(K, B, ...)``. A window leaves the loop at its own step, so each is rolled only as far
    as it is read. ``shapes > 0`` rounds the rolled row count up to one of ``shapes`` sizes, for a compiled
    ``step_fn``; the rows rolled past their step are not read."""
    order = torch.argsort(steps, descending=True)
    sorted_steps = steps[order].cpu().numpy()
    p, v, vmax, acc, dec, chase = (x[order] for x in (pos, vel, vmax, acc, dec, chase))
    goals, effort = goals[:, order], effort[:, order]
    n_steps = int(sorted_steps[0]) if len(sorted_steps) else 0
    active = [int((sorted_steps > s).sum()) for s in range(n_steps + 1)]
    quantum = max(1, -(-len(steps) // shapes)) if shapes else 1
    pieces_p, pieces_v = [p[active[0] :]], [v[active[0] :]]
    for s, (k, time_left) in enumerate(rollout_schedule(n_steps, reaction, run_through)):
        n = min(len(steps), -(-active[s] // quantum) * quantum)
        p, v = p[:n], v[:n]
        if k is None:
            p = p + v * DT
        else:
            p, v = step_fn(
                p, v, goals[k, :n], effort[k, :n], vmax[:n], acc[:n], dec[:n], chase[:n], time_left=time_left
            )
        pieces_p.append(p[active[s + 1] : active[s]])
        pieces_v.append(v[active[s + 1] : active[s]])
    back = torch.argsort(order)
    return torch.cat(pieces_p[::-1])[back], torch.cat(pieces_v[::-1])[back]


def _binary(fn, py):
    """A torch elementwise function that also takes Python numbers."""

    def run(a, b):
        if isinstance(a, torch.Tensor):
            return fn(a, b if isinstance(b, torch.Tensor) else torch.as_tensor(b, dtype=a.dtype, device=a.device))
        if isinstance(b, torch.Tensor):
            return fn(torch.as_tensor(a, dtype=b.dtype, device=b.device), b)
        return py(a, b)

    return run


TORCH_OPS = ArrayOps(
    torch.sqrt, torch.where, _binary(torch.minimum, min), _binary(torch.maximum, max),
    lambda xs: torch.stack(xs, dim=-1),
)  # fmt: skip


def torch_closed_at(pos, vel, goals, effort, vmax, acc, dec, steps: torch.Tensor, reaction: float = 0.0,
                    run_through=False):  # fmt: skip
    """``movement.closed_form`` in PyTorch at one step per window: positions and velocities ``(B, ...)`` at
    ``steps (B,)``, argument layout of ``torch_rollout_at`` (no chase: training never chases)."""
    times = (steps.to(pos.dtype) * DT).reshape((-1,) + (1,) * (pos.dim() - 2))
    return closed_form(pos, vel, goals, effort, vmax, acc, dec, times, reaction, None, None, None, run_through,
                       TORCH_OPS)  # fmt: skip


def compiled_step(shapes: int = ROLLOUT_SHAPES):
    """``torch_step`` compiled for fixed shapes, with ``time_left`` passed as a tensor so its value does not
    recompile; the arguments of ``torch_rollout_at`` that use it."""
    # one graph per row count, batch size and pacing; the default limit of 8 falls back to eager mid-run
    torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 128)
    step = torch.compile(torch_step, dynamic=False)

    def run(p, v, goal, effort, vmax, acc, dec, chase, dt: float = DT, time_left: float | None = None):
        tl = None if time_left is None else torch.tensor(time_left, dtype=p.dtype, device=p.device)
        return step(p, v, goal, effort, vmax, acc, dec, chase, dt, tl)

    # small fused kernels: one kernel of the whole closed form needs more Metal buffers than MPS allows (31)
    closed_fn = torch.compile(torch_closed_at, dynamic=False, options={"max_fusion_size": 8})
    return {"step_fn": run, "shapes": shapes, "closed_fn": closed_fn}


# --------------------------------------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------------------------------------


@dataclass
class Windows:
    """All windows of some matches as tensors on one device; ``source`` 0 IDSSE, 1 SkillCorner."""

    feats: torch.Tensor
    mask: torch.Tensor
    ball: torch.Tensor
    path: torch.Tensor
    pos: torch.Tensor
    vel: torch.Tensor
    kin: torch.Tensor
    target: torch.Tensor
    tmask: torch.Tensor
    hist: torch.Tensor
    det0: torch.Tensor
    involved: torch.Tensor
    event: torch.Tensor
    source: torch.Tensor

    def __len__(self) -> int:
        return len(self.feats)

    def take(self, idx) -> Windows:
        return Windows(*(getattr(self, k)[idx] for k in self.__dataclass_fields__))


def load_windows(matches, device, n_path: int, train=None, val=None) -> Windows:
    """The windows of ``matches``; refuses a cache of another ``WINDOWS_VERSION``, and with ``train`` and ``val`` a
    cache whose kinematic priors came from outside ``train`` or from ``val``."""
    parts = {k: [] for k in Windows.__dataclass_fields__}
    for match in matches:
        with np.load(OUT_DIR / f"{match}.npz") as z:
            version = int(z["version"]) if "version" in z.files else 0
            if version != WINDOWS_VERSION:
                raise ValueError(f"{match}: cached windows version {version}, expected {WINDOWS_VERSION}; run "
                                 "train_movement build --rebuild")  # fmt: skip
            if train is not None:
                check_priors([str(m) for m in z["prior_matches"]], train, val)
            for k in parts:
                if k == "source":
                    parts[k].append(np.full(len(z["frame"]), 0 if match in td.IDSSE_MATCHES else 1))
                elif k == "event":
                    parts[k].append(z["is_kick"] | z["is_arrival"])
                elif k == "path":
                    parts[k].append(z[k][:, :n_path])
                else:
                    parts[k].append(z[k])
    out = {}
    for k, v in parts.items():
        arr = np.concatenate(v)
        if arr.dtype == np.float16:
            arr = arr.astype(np.float32)
        out[k] = torch.from_numpy(arr).to(device)
    return Windows(**out)


_FLIP_P = torch.tensor([-1.0 if j in PLAYER_MIRROR else 1.0 for j in range(14)])
_FLIP_B = torch.tensor([-1.0 if j in BALL_MIRROR else 1.0 for j in range(7)])
_FLIP_T = torch.tensor([-1.0 if j in PATH_MIRROR else 1.0 for j in range(10)])
_FLIP_XY = torch.tensor([1.0, -1.0])


def mirror_batch(w: Windows, flip: torch.Tensor) -> Windows:
    """Mirror the windows where ``flip`` is True: ``y -> 68 - y`` and every y feature changes sign."""
    dev = w.feats.device
    f = flip.float()

    def sel(x, sign, dims):
        s = 1.0 - f.view((-1,) + (1,) * dims) * (1.0 - sign.to(dev))
        return x * s

    pos = w.pos.clone()
    pos[..., 1] = torch.where(flip[:, None], PITCH_Y - pos[..., 1], pos[..., 1])
    return Windows(
        sel(w.feats, _FLIP_P, 2), w.mask, sel(w.ball, _FLIP_B, 1), sel(w.path, _FLIP_T, 2), pos,
        sel(w.vel, _FLIP_XY, 2), w.kin, sel(w.target, _FLIP_XY, 3), w.tmask, sel(w.hist, _FLIP_XY, 2), w.det0,
        w.involved, w.event, w.source,
    )  # fmt: skip


def predict(net: TorchNet, w: Windows, vis: torch.Tensor, steps: torch.Tensor, reaction: float, rollout=None):
    """Mode log-probabilities ``(B, M)``, rolled-out positions and velocities ``(B, M, P, N, 2)`` at each window's
    ``steps (B,)`` with the intent noise at each of the ``P`` sigma points (``SIGMA_POINTS``; the first is no noise),
    and the intent spreads ``(B, M, K, N, 2)``. ``rollout`` holds extra arguments of ``torch_rollout_at``
    (``compiled_step``)."""
    feats = torch.cat([w.feats, w.hist], dim=-1) if net.config.get("history") else w.feats
    logits, out = net(feats, w.mask, w.ball, w.path, vis)
    scale = float(net.config["goal_scale"])
    pos = w.pos[:, None].expand(-1, N_MODES, -1, -1)
    lead = torch.tensor([t + GOAL_LEAD for t in KNOT_ENDS], device=pos.device)[None, None, :, None, None]
    vel = w.vel[:, None].expand_as(pos)
    goal = pos[:, :, None] + vel[:, :, None] * lead + scale * out[..., :2]
    effort = torch.clamp(torch.sigmoid(out[..., 2]), MIN_EFFORT, 1.0)
    spread = MIN_SPREAD + torch.nn.functional.softplus(out[..., 3:5])
    n_pts = len(SIGMA_POINTS)
    z = torch.as_tensor(SIGMA_POINTS, dtype=goal.dtype, device=goal.device)[None, None, :, None, None]
    goals = goal[:, :, None] + spread[:, :, None] * z  # (B, M, P, K, N, 2)
    efforts = effort[:, :, None].expand(-1, -1, n_pts, -1, -1)
    kin = w.kin[:, None, None]
    pos_p = pos[:, :, None].expand(-1, -1, n_pts, -1, -1)
    vel_p = vel[:, :, None].expand(-1, -1, n_pts, -1, -1)
    if uses_closed_kinematics(net.config):
        ps, vs = (rollout or {}).get("closed_fn", torch_closed_at)(
            pos_p, vel_p, goals.permute(3, 0, 1, 2, 4, 5), efforts.permute(3, 0, 1, 2, 4),
            kin[..., 0], kin[..., 1], kin[..., 2], steps, reaction, bool(net.config.get("run_through", 0)),
        )  # fmt: skip
        return torch.log_softmax(logits, dim=-1), ps, vs, spread
    chase = torch.zeros(pos_p.shape[:-1], dtype=torch.bool, device=pos.device)
    ps, vs = torch_rollout_at(
        pos_p, vel_p, goals.permute(3, 0, 1, 2, 4, 5), efforts.permute(3, 0, 1, 2, 4),
        kin[..., 0], kin[..., 1], kin[..., 2], chase, steps, reaction, bool(net.config.get("run_through", 0)),
        **{k: x for k, x in (rollout or {}).items() if k != "closed_fn"},
    )  # fmt: skip
    return torch.log_softmax(logits, dim=-1), ps, vs, spread


def rollout_gaussian(ps_at: torch.Tensor):
    """Mean ``(..., N, 2)`` and covariance entries ``(a, b, c)`` (xx, xy, yy) of the positions at the sigma points
    ``ps_at (..., P, N, 2)``: the noise-free rollout and the central differences per axis, plus ``OBS_NOISE``."""
    mu = ps_at[..., 0, :, :]
    dx = (ps_at[..., 1, :, :] - ps_at[..., 2, :, :]) / 2
    dy = (ps_at[..., 3, :, :] - ps_at[..., 4, :, :]) / 2
    a = dx[..., 0] ** 2 + dy[..., 0] ** 2 + OBS_NOISE**2
    b = dx[..., 0] * dx[..., 1] + dy[..., 0] * dy[..., 1]
    c = dx[..., 1] ** 2 + dy[..., 1] ** 2 + OBS_NOISE**2
    return mu, (a, b, c)


def horizon_loss(
    net,
    w: Windows,
    h_idx: torch.Tensor,
    vis,
    reaction: float,
    wta: bool,
    vel_weight: float,
    mean_weight: float = 0.0,
    weighted: bool = True,
    rollout=None,
):
    """Mixture NLL per player at horizon ``(h_idx + 1) * 0.1`` s under each mode's rolled-out Gaussian (the intent
    noise carried through the kinematics), plus the L1 velocity term and the distance of the probability-weighted
    mode mean (m). ``wta`` trains only the best mode and teaches the mode logits to pick it. A window with no valid
    player at the horizon adds nothing; a velocity target needs detections at both ends of its step. ``weighted``
    applies ``EVENT_WEIGHT`` to event windows and ``INVOLVED_WEIGHT`` to involved players."""
    b = len(h_idx)
    rows = torch.arange(b, device=h_idx.device)
    step = torch.round((h_idx + 1).float() / HZ / DT).long()
    logp, ps, vs, _ = predict(net, w, vis, step, reaction, rollout)
    mu, (ca, cb, cc) = rollout_gaussian(ps)  # (B, M, N, 2), (B, M, N) each
    v_pred = vs[:, :, 0]
    real = w.pos + w.target[rows, :, h_idx]
    prev_h = torch.clamp(h_idx - 1, min=0)
    prev = torch.where((h_idx > 0)[:, None, None], w.pos + w.target[rows, :, prev_h], w.pos)
    prev_seen = torch.where((h_idx > 0)[:, None], w.tmask[rows, :, prev_h], w.det0)
    v_real = (real - prev) * HZ
    valid = (w.mask & w.tmask[rows, :, h_idx]).float()
    weight = valid * (1.0 + (INVOLVED_WEIGHT - 1.0) * w.involved.float()) if weighted else valid
    r = real[:, None] - mu
    det = ca * cc - cb**2
    maha = (cc * r[..., 0] ** 2 - 2 * cb * r[..., 0] * r[..., 1] + ca * r[..., 1] ** 2) / det
    logn = -math.log(2 * math.pi) - 0.5 * torch.log(det) - 0.5 * maha
    per_mode = (logn * weight[:, None]).sum(-1)  # (B, M)
    count = weight.sum(-1)
    has = count > 0
    count = count.clamp(min=1e-9)
    best = per_mode.argmax(-1)
    if wta:
        nll = -per_mode[rows, best] / count + torch.nn.functional.nll_loss(logp, best, reduction="none")
    else:
        nll = -torch.logsumexp(logp + per_mode, dim=-1) / count
    v_weight = weight * prev_seen.float()
    v_err = ((v_pred[rows, best] - v_real).abs().sum(-1) * v_weight).sum(-1) / v_weight.sum(-1).clamp(min=1e-9)
    loss = nll + vel_weight * v_err
    if mean_weight > 0:
        mean = (logp.exp()[..., None, None] * mu).sum(1)
        loss = loss + mean_weight * (torch.linalg.norm(mean - real, dim=-1) * weight).sum(-1) / count
    win = has.float() * ((1.0 + (EVENT_WEIGHT - 1.0) * w.event.float()) if weighted else 1.0)
    total = (loss * win).sum() / win.sum().clamp(min=1.0)
    return total, nll.detach() * has, mu.detach(), logp.detach(), real, valid


def evaluate(net, w: Windows, vis, reaction: float, batch: int = 1024, seed: int = 0, rollout=None) -> dict:
    """Inner-validation scores at horizons 1, 2, 3 and 4 s: mixture NLL per player, and the displacement error of
    the most likely mode against static and constant-velocity baselines (detected players only)."""
    net.eval()
    out = {}
    with torch.no_grad():
        for h_s in (1.0, 2.0, 3.0, 4.0):
            idx = int(round(h_s * HZ)) - 1
            nll_sum = fde = fde_mean = fde_cv = fde_static = count = 0.0
            for lo in range(0, len(w), batch):
                part = w.take(slice(lo, lo + batch))
                h_idx = torch.full((len(part),), idx, device=part.pos.device)
                _, nll, mu, logp, real, valid = horizon_loss(
                    net, part, h_idx, vis, reaction, False, 0.0, weighted=False, rollout=rollout
                )
                top = mu[torch.arange(len(part)), logp.argmax(-1)]
                err = torch.linalg.norm(top - real, dim=-1)
                mean = (logp.exp()[..., None, None] * mu).sum(1)
                fde_mean += float((torch.linalg.norm(mean - real, dim=-1) * valid).sum())
                cv = torch.linalg.norm(part.pos + part.vel * h_s - real, dim=-1)
                st = torch.linalg.norm(part.pos - real, dim=-1)
                nll_sum += float((nll * valid.sum(-1)).sum())
                fde += float((err * valid).sum())
                fde_cv += float((cv * valid).sum())
                fde_static += float((st * valid).sum())
                count += float(valid.sum())
            out[f"{h_s:.0f}s"] = {
                "nll_per_player": nll_sum / count,
                "fde_model": fde / count,
                "fde_model_mean": fde_mean / count,
                "fde_constant_velocity": fde_cv / count,
                "fde_static": fde_static / count,
                "players": int(count),
            }
    net.train()
    return out


def clipped_step(opt: torch.optim.Optimizer, params, max_norm: float = 1.0) -> bool:
    """Clip the gradients to total norm ``max_norm`` and step, unless the norm is not finite: then the step is
    skipped (clipping by an infinite norm would zero every gradient, and a NaN would reach the weights). Whether it
    stepped; reading the norm waits for the device."""
    params = list(params)
    norm = torch.nn.utils.clip_grad_norm_(params, max_norm)
    if not torch.isfinite(norm):
        return False
    opt.step()
    return True


def epoch_order(n_windows: int, stride: int, epoch: int, device) -> torch.Tensor:
    """The shuffled windows of one epoch: every ``stride``-th window (frame order within a match) from offset
    ``epoch % stride``, so ``stride`` epochs together use each window once."""
    sweep = torch.arange(epoch % stride, n_windows, stride, device=device)
    return sweep[torch.randperm(len(sweep), device=device)]


def train(args) -> None:
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    config = dict(
        DEFAULT_CONFIG, tau_obs=args.tau_obs, history=args.history, width=args.width, ff=4 * args.width,
        run_through=args.run_through, kinematics=args.kinematics,
    )  # fmt: skip
    vis_np = knot_visibility(np.arange(N_PATH) * PATH_DT, args.tau_obs)
    n_path = int(np.flatnonzero(vis_np.any(axis=0)).max()) + 1
    vis = torch.from_numpy(vis_np[:, :n_path]).to(device)
    train_m = (args.train or TRAIN_MATCHES) + (list(SC2019_MATCHES) if args.with_2019 else [])
    val_m = args.val or VAL_MATCHES
    check_match_lists(train_m, val_m)
    tr = load_windows(train_m, device, n_path, train_m, val_m)
    va = load_windows(val_m, device, n_path, train_m, val_m)
    va_event = va.take(torch.nonzero(va.event).squeeze(1))
    if args.val_limit and len(va) > args.val_limit:
        g = torch.Generator().manual_seed(1)
        va = va.take(torch.randperm(len(va), generator=g)[: args.val_limit].to(device))
    if args.epochs <= args.wta_epochs:
        raise ValueError(f"--epochs {args.epochs} leaves no epoch after the {args.wta_epochs} winner-takes-all epochs")
    _say(f"train windows {len(tr)}, inner-validation windows {len(va)} ({len(va_event)} at events), device {device}")
    net = TorchNet(config, args.seed)
    if args.init:
        net.load_weights(args.init)
    net = net.to(device)
    n_params = sum(p.numel() for p in net.parameters())
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_epoch = max(1, min(-(-len(tr) // args.stride), args.epoch_size) // args.batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * steps_per_epoch)
    rollout = compiled_step() if args.compile in ("step", "all") else None
    fwd = torch.compile(net, dynamic=False) if args.compile == "all" else net
    best, best_state, bad_epochs, history = float("inf"), None, 0, []
    start = time.time()
    for epoch in range(args.epochs):
        perm = epoch_order(len(tr), args.stride, epoch, device)[: steps_per_epoch * args.batch]
        loss_sum, skipped = torch.zeros((), device=device), 0
        for s in range(steps_per_epoch):
            idx = perm[s * args.batch : (s + 1) * args.batch]
            batch = mirror_batch(tr.take(idx), torch.rand(len(idx), device=device) < 0.5)
            h_idx = torch.randint(1, N_FUTURE, (len(idx),), device=device)
            loss, *_ = horizon_loss(
                fwd, batch, h_idx, vis, args.reaction, epoch < args.wta_epochs, args.vel_weight, args.mean_weight,
                rollout=rollout,
            )  # fmt: skip
            opt.zero_grad()
            loss.backward()
            skipped += not clipped_step(opt, net.parameters())
            sched.step()
            loss_sum += loss.detach()
        scores = evaluate(net, va, vis, args.reaction, rollout=rollout)
        events = evaluate(net, va_event, vis, args.reaction, rollout=rollout)
        nll = float(np.mean([v["nll_per_player"] for v in scores.values()]))
        fde13 = float(np.mean([scores[h]["fde_model_mean"] for h in ("1s", "2s", "3s")]))
        event13 = float(np.mean([events[h]["fde_model"] for h in ("1s", "2s", "3s")]))
        val = {"nll": nll, "fde": fde13, "event": event13}[args.select]
        history.append({
            "epoch": epoch, "train_loss": float(loss_sum) / steps_per_epoch, "val_nll": nll, "fde_2s": scores["2s"]["fde_model"],
            "fde_mean_1_3s": fde13, "event_fde_mode_1_3s": event13, "skipped_steps": skipped,
            "minutes": (time.time() - start) / 60,
        })  # fmt: skip
        _say(json.dumps(history[-1]))
        if val < best - 1e-4 and epoch >= args.wta_epochs:
            best, best_state, bad_epochs = val, {k: v.detach().clone() for k, v in net.state_dict().items()}, 0
            ckpt = Path(args.checkpoint)
            tmp = ckpt.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, config=json.dumps(config), **net.export())
            tmp.replace(ckpt)
        elif epoch >= args.wta_epochs:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                break
    net.load_state_dict(best_state)
    scores = evaluate(net, va, vis, args.reaction)
    events = evaluate(net, va_event, vis, args.reaction)
    out = Path(args.out)
    np.savez_compressed(out, config=json.dumps(config), **net.export())
    card = {
        "model": "movement set transformer (PRD §6.1)",
        "weights": out.name,
        "parameters": n_params,
        "config": config,
        "reaction": args.reaction,
        "train_matches": train_m,
        "inner_validation_matches": val_m,
        "train_windows": len(tr),
        "inner_validation_windows": len(va),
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
                "stride",
                "compile",
            )
        },  # fmt: skip
        "minutes": (time.time() - start) / 60,
    }
    Path(args.card).write_text(json.dumps(card, indent=1) + "\n")
    _say(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB) and {args.card}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--rebuild", action="store_true", help="rebuild windows already cached")
    b.add_argument("--pretrain", action="store_true", help="also the SkillCorner 2019/20 matches")
    b.add_argument("--train", nargs="*", help="the training list the kinematic priors come from")
    b.add_argument("--val", nargs="*", help="the validation list of that split")
    p = sub.add_parser("physics")
    p.add_argument("--train", nargs="*", help="the training list the physics is fitted on")
    t = sub.add_parser("train")
    t.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    t.add_argument("--tau-obs", type=float, default=DEFAULT_CONFIG["tau_obs"])
    t.add_argument("--history", type=int, choices=(0, 1), default=1, help="add each player's last-second displacement")
    t.add_argument("--width", type=int, default=DEFAULT_CONFIG["width"])
    t.add_argument(
        "--run-through", type=int, choices=(0, 1), default=0, help="run through the knot goals before the last one"
    )
    t.add_argument(
        "--kinematics",
        choices=("euler", "closed"),
        default=KINEMATICS_DEFAULT,
        help="the stepped law or its closed form (movement.closed_form, no 80-step loop)",
    )
    t.add_argument("--with-2019", action="store_true", help="train on the SkillCorner 2019/20 matches too")
    t.add_argument("--reaction", type=float, default=0.0)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--batch", type=int, default=512)
    t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--epoch-size", type=int, default=10**9)
    t.add_argument("--wta-epochs", type=int, default=1)
    t.add_argument("--vel-weight", type=float, default=0.1)
    t.add_argument("--mean-weight", type=float, default=0.0)
    t.add_argument("--init", help="start from these weights (.npz) instead of a random network")
    t.add_argument(
        "--select",
        choices=("event", "nll", "fde"),
        default="event",
        help="checkpoint score: the most likely mode's 1-3 s error on every event window of the inner matches (event), "
        "the mixture NLL or the mixture-mean error on the inner-validation windows",
    )
    t.add_argument("--patience", type=int, default=3)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument(
        "--compile", choices=("none", "step", "all"), default="none",
        help="compile the rollout step (the same numbers) or also the network (fp32 rounding differs)",
    )  # fmt: skip
    t.add_argument("--stride", type=int, default=1, help="epoch e trains on every stride-th window from e % stride")
    t.add_argument("--val-limit", type=int, default=0)
    t.add_argument("--train", nargs="*")
    t.add_argument("--val", nargs="*")
    t.add_argument("--out", default=str(WEIGHTS))
    t.add_argument("--card", default=str(CARD))
    t.add_argument(
        "--checkpoint",
        default=str(OUT_DIR / "movement_best.npz"),
        help="the best weights so far, rewritten on each gain",
    )
    args = ap.parse_args()
    if args.cmd == "build":
        train_m, val_m = args.train or TRAIN_MATCHES, args.val or VAL_MATCHES
        if args.rebuild or not KINEMATICS.exists():
            fit_kinematics(train_m, val_m)
        build_all(train_m + val_m + (list(SC2019_MATCHES) if args.pretrain else []), args.rebuild)
    elif args.cmd == "physics":
        train_m = args.train or TRAIN_MATCHES
        fit = fit_physics(train_m)
        fit |= fit_physics_blend(train_m, fit["gain"], fit["delay"])
        PHYSICS.write_text(json.dumps(fit, indent=1) + "\n")
        _say(json.dumps(fit))
    else:
        train(args)


if __name__ == "__main__":
    main()
