"""Player movement after the kick (PRD §6.1): a learned set transformer picks where each player heads and how hard,
and the player kinematics execute it. Pure NumPy inference from ``halo_sport/fitted/movement_weights.npz``.

``MovementModel.future`` and ``CalibratedPhysics.future`` return a ``SceneFuture``; ``halo_sport/train_movement.py``
trains the weights and holds the PyTorch twin of ``rollout``.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from halo_sport.kscev import (
    PITCH_X,
    PITCH_Y,
    SAMPLE_TIMES,
    Engine,
    EngineConstants,
    Option,
    PassPlan,
    Scene,
    Team,
    _logistic,
    defender_can_play,
    loss_query_times,
    reach_time,
    reach_time_pairs,
)
from halo_sport.scene_future import PITCH_MARGIN

FITTED = Path(__file__).parent / "fitted"
WEIGHTS = FITTED / "movement_weights.npz"
PHYSICS = FITTED / "movement_physics.json"
SPREAD = FITTED / "movement_spread.json"

# Knot start times (s); the last knot runs to HORIZON_END (DEFAULT).
KNOTS = (0.0, 0.3, 0.6, 1.0, 1.5, 2.5)
HORIZON_END = 4.0
DT = 0.05
N_MODES = 6
# Observation delay: the intent of a knot starting at t_k sees ball-path tokens at times <= t_k - TAU_OBS (DEFAULT).
TAU_OBS = 0.15
PATH_DT = 0.1
N_PATH = int(round(HORIZON_END / PATH_DT)) + 1
# Share of the interception mass or of the "arrives first" contest that puts a defender in the contest set (DEFAULT).
CONTEST_SHARE = 0.10
POSSESSION_OURS, POSSESSION_THEIRS, POSSESSION_LOOSE = 0, 1, 2
# Each knot's intent is a learned offset from where the player's frame velocity would carry him by the knot's end
# plus GOAL_LEAD seconds, so an untrained network plays constant velocity.
KNOT_ENDS = KNOTS[1:] + (HORIZON_END,)
GOAL_LEAD = 0.5
CLOCK_CAP = 10.0
MIN_EFFORT = 0.05
MIN_SPREAD = 0.1
# The intent noise is one standard normal draw per player, shared by every knot (``Draw.z``). Its effect on positions
# is read from rollouts at these sigma points (no noise, then +-1 on each axis).
SIGMA_POINTS = np.array([[0.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
OBS_NOISE = 0.15  # m, the tracking error added to every predicted position's covariance (DEFAULT)
# Ŝ(t) reports a player's velocity as his predicted displacement from t - VEL_HALF_S (the frame at most) to
# t + VEL_HALF_S over that time, so the kinematics' braking at a knot goal does not show as a stop (DEFAULT).
VEL_HALF_S = 0.25
_REACH_SLACK = 1e-6
_BISECT_ROUNDS = 12

# Feature columns that change sign under the left-right mirror (y -> 68 - y).
PLAYER_FEATURES = 14
PLAYER_MIRROR = (1, 3, 11, 13)
SIDE_FEATURE = 4  # the player-token column that is +1 for an attacker and -1 for a defender
HISTORY_S = 1.0  # each player's displacement over the last second, an optional feature (config "history")
HISTORY_MIRROR = (1,)
BALL_FEATURES = 7
BALL_MIRROR = (1, 4)
PATH_FEATURES = 10
PATH_MIRROR = (1, 4)


# --------------------------------------------------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------------------------------------------------


def past_interp(times: np.ndarray, t_src: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Rows of ``x`` (sampled at increasing ``t_src``) at ``times``, from samples at or before each time only: the
    latest such sample, moved on with the slope from the one before it. Exact on the sample times."""
    times = np.asarray(times, float)
    j = np.clip(np.searchsorted(t_src, times + 1e-9, side="right") - 1, 0, len(t_src) - 1)
    i = np.maximum(j - 1, 0)
    span = np.where(j > i, t_src[j] - t_src[i], 1.0)
    slope = np.where((j > i)[:, None], (x[j] - x[i]) / span[:, None], 0.0)
    return x[j] + slope * (times - t_src[j])[:, None]


def backward_velocity(pos: np.ndarray, dt: float) -> np.ndarray:
    """Per row, ``(pos[k] - pos[k - 1]) / dt``; zero at the first row, which has no past."""
    vel = np.zeros_like(pos)
    vel[1:] = np.diff(pos, axis=0) / dt
    return vel


@dataclass(frozen=True)
class BallPath:
    """Ball tokens from the kick: ``times`` ``(T,)``, ``xyz`` ``(T, 3)``, ``vel`` ``(T, 3)``, ``possession`` ``(T,)``
    (0 our team, 1 the opponent, 2 in flight or loose)."""

    times: np.ndarray
    xyz: np.ndarray
    vel: np.ndarray
    possession: np.ndarray

    @classmethod
    def from_samples(
        cls, xyz: np.ndarray, sample_dt: float = DT, control_time: float | None = None, owner: int = POSSESSION_OURS
    ) -> BallPath:
        """Tokens every ``PATH_DT`` from a ball path sampled every ``sample_dt``; the ball is loose until
        ``control_time`` and belongs to ``owner`` from then on (the ball stays where it was controlled)."""
        xyz = np.asarray(xyz, float)
        if not np.isfinite(xyz).all():
            raise ValueError("a ball path sample is NaN or infinite: fill tracking gaps before building the path")
        t_src = np.arange(len(xyz)) * sample_dt
        times = np.arange(N_PATH) * PATH_DT
        pos = past_interp(times, t_src, xyz)
        possession = np.full(N_PATH, POSSESSION_LOOSE, np.int64)
        if control_time is not None:
            held = times >= control_time - 1e-9
            k = int(np.argmax(held)) if held.any() else N_PATH
            pos[k:] = past_interp(np.array([control_time]), t_src, xyz)[0]
            possession[held] = owner
        return cls(times, pos, backward_velocity(pos, PATH_DT), possession)

    def mirrored(self) -> BallPath:
        return BallPath(self.times, _flip_xyz(self.xyz, PITCH_Y), _flip_xyz(self.vel, 0.0), self.possession)


@dataclass(frozen=True)
class SceneContext:
    """What the scene does not hold: formation slots (each player's offset from his team centroid, averaged over the
    last 60 s of the same phase), the transition clock (s since the last possession change), the pre-kick ball
    velocity ``(3,)`` and ball height; and, away from a decision, where the ball is (``ball_xy``, the passer's
    position when ``None``) and whether an attacker holds it (``on_ball``)."""

    att_slot: np.ndarray
    def_slot: np.ndarray
    clock: float = CLOCK_CAP
    ball_vel: np.ndarray = field(default_factory=lambda: np.zeros(3))
    ball_z: float = 0.0
    ball_xy: np.ndarray | None = None
    on_ball: bool = True
    past_disp: np.ndarray | None = None  # (n_att + n_def, 2) displacement over the last HISTORY_S

    @classmethod
    def from_scene(cls, scene: Scene) -> SceneContext:
        """Slots from the frame itself, when the caller has no history."""
        return cls(_centred(scene.attackers.pos), _centred(scene.defenders.pos))

    def mirrored(self) -> SceneContext:
        flip = np.array([1.0, -1.0])
        return replace(
            self,
            att_slot=self.att_slot * flip,
            def_slot=self.def_slot * flip,
            ball_vel=self.ball_vel * np.array([1.0, -1.0, 1.0]),
            ball_xy=None if self.ball_xy is None else _flip_xyz(self.ball_xy, PITCH_Y),
            past_disp=None if self.past_disp is None else _flip_xyz(self.past_disp, 0.0),
        )


def _centred(pos: np.ndarray) -> np.ndarray:
    return pos - pos.mean(axis=0)


def _flip_xyz(a: np.ndarray, centre_total: float) -> np.ndarray:
    out = np.array(a, float)
    out[..., 1] = centre_total - out[..., 1]
    return out


def mirror_scene(scene: Scene) -> Scene:
    """The left-right mirror ``y -> 68 - y``, ``vy -> -vy``."""
    return Scene(_mirror_team(scene.attackers), _mirror_team(scene.defenders), scene.passer)


def _mirror_team(team: Team) -> Team:
    return replace(team, pos=_flip_xyz(team.pos, PITCH_Y), vel=_flip_xyz(team.vel, 0.0))


def player_features(scene: Scene, context: SceneContext) -> np.ndarray:
    """Player tokens ``(n_att + n_def, PLAYER_FEATURES)``, attackers first."""
    rows = []
    ball = scene.ball if context.ball_xy is None else context.ball_xy
    for side, team, slot in ((1.0, scene.attackers, context.att_slot), (-1.0, scene.defenders, context.def_slot)):
        n = len(team)
        passer = np.zeros(n)
        if side > 0 and context.on_ball:
            passer[scene.passer] = 1.0
        rows.append(
            np.column_stack(
                [
                    team.pos[:, 0] / (PITCH_X / 2) - 1,
                    team.pos[:, 1] / (PITCH_Y / 2) - 1,
                    team.vel / 8.0,
                    np.full(n, side),
                    team.is_gk.astype(float),
                    passer,
                    team.top_speed / 8.0 - 1,
                    team.max_acc / 6.0 - 1,
                    team.max_dec / 7.0 - 1,
                    slot / 20.0,
                    (team.pos - ball) / 30.0,
                ]
            )
        )
    return np.concatenate(rows)


def history_features(scene: Scene, context: SceneContext) -> np.ndarray:
    """Each player's displacement over the last ``HISTORY_S`` (``(n_att + n_def, 2)``, scaled), or his velocity
    carried back over it when the context has no history."""
    if context.past_disp is not None:
        return np.asarray(context.past_disp, float) / 10.0
    return np.concatenate([scene.attackers.vel, scene.defenders.vel]) * HISTORY_S / 10.0


def ball_features(scene: Scene, context: SceneContext) -> np.ndarray:
    b = scene.ball if context.ball_xy is None else context.ball_xy
    v = context.ball_vel
    return np.array(
        [
            b[0] / (PITCH_X / 2) - 1,
            b[1] / (PITCH_Y / 2) - 1,
            context.ball_z / 3.0,
            v[0] / 15.0,
            v[1] / 15.0,
            v[2] / 5.0,
            min(context.clock, CLOCK_CAP) / CLOCK_CAP,
        ]
    )


def path_features(path: BallPath) -> np.ndarray:
    onehot = np.eye(3)[path.possession]
    return np.column_stack(
        [
            path.xyz[:, 0] / (PITCH_X / 2) - 1,
            path.xyz[:, 1] / (PITCH_Y / 2) - 1,
            path.xyz[:, 2] / 3.0,
            path.vel[:, 0] / 15.0,
            path.vel[:, 1] / 15.0,
            path.vel[:, 2] / 5.0,
            onehot,
            path.times / HORIZON_END,
        ]
    )


def knot_visibility(times: np.ndarray, tau_obs: float) -> np.ndarray:
    """``(n_knots, T)``: knot ``k`` sees the path token at ``times[j]`` only when ``times[j] <= t_k - tau_obs``."""
    return np.asarray(times)[None, :] <= np.asarray(KNOTS)[:, None] - tau_obs + 1e-9


# --------------------------------------------------------------------------------------------------------------------
# Kinematics: the PyTorch twin in ``train_movement.torch_rollout`` repeats these operations one to one
# --------------------------------------------------------------------------------------------------------------------


def knot_of_step(n_steps: int) -> np.ndarray:
    """The knot whose intent steers step ``s`` (time ``s * DT`` to ``(s + 1) * DT``)."""
    t = np.arange(n_steps) * DT + 1e-9
    return np.searchsorted(np.asarray(KNOTS), t, side="right") - 1


def kinematic_step(p, v, goal, effort, vmax, acc, dec, chase, dt: float = DT, stop=True):
    """One step towards ``goal``: brake the velocity part that does not point at the goal (at most ``dec``), move the
    part that does towards the wanted speed (up ``effort * acc``, down ``dec``), capped at ``effort * vmax``. A
    player who stops at his goal (``stop`` and not chasing) slows so he can stop on it; a chaser runs at full speed
    and stops on his goal if he would pass it; any other player runs through his goal at his wanted speed."""
    d = goal - p
    dist = np.sqrt(d[..., 0] ** 2 + d[..., 1] ** 2 + 1e-24)
    dhat = d / np.maximum(dist, 1e-9)[..., None]
    good = np.maximum(v[..., 0] * dhat[..., 0] + v[..., 1] * dhat[..., 1], 0.0)
    bad = v - good[..., None] * dhat
    bad_speed = np.sqrt(bad[..., 0] ** 2 + bad[..., 1] ** 2 + 1e-24)
    cut = np.minimum(bad_speed, dec * dt)
    bad = bad * (1.0 - cut / np.maximum(bad_speed, 1e-9))[..., None]
    cap = effort * vmax
    brakes = np.logical_and(stop, np.logical_not(chase))
    wanted = np.where(brakes, np.minimum(cap, np.sqrt(2.0 * dec * dist + 1e-12)), cap)
    new_good = np.maximum(np.minimum(wanted, good + effort * acc * dt), good - dec * dt)
    new_good = np.maximum(new_good, 0.0)
    passes = (new_good * dt >= dist) & np.logical_or(stop, chase)
    new_good = np.where(passes, 0.0, new_good)
    p_new = np.where(passes[..., None], goal + bad * dt, p + (new_good[..., None] * dhat + bad) * dt)
    v_new = new_good[..., None] * dhat + bad
    return p_new, v_new


def rollout(
    pos, vel, goals, effort, vmax, acc, dec, chase, n_steps: int, reaction: float = 0.0, start: int = 0,
    chase_goal=None, chase_until=None, run_through: bool = False,
):  # fmt: skip
    """Positions and velocities ``(n_steps + 1, *pos.shape)`` every ``DT`` from the state ``pos``, ``vel`` at step
    ``start`` (0: the frame), so a rollout extends from its last state.

    ``goals`` ``(n_knots, ..., 2)`` and ``effort`` ``(n_knots, ...)`` per knot. For ``reaction`` seconds every player
    drifts with his frame velocity. Without ``chase_until`` a ``chase`` player runs through ``goals`` for the whole
    rollout; with it he runs at full effort to ``chase_goal`` while the time is below his ``chase_until`` and follows
    ``goals`` and ``effort`` from then on. With ``run_through`` a player stops only at the last knot's goal and runs
    through the earlier ones.
    """
    p = np.array(pos, float)
    v = np.array(vel, float)
    ps, vs = [p], [v]
    knot = knot_of_step(start + n_steps)
    for s in range(start, start + n_steps):
        if s * DT < reaction - 1e-9:
            p = p + v * DT
        else:
            k = knot[s]
            goal, eff, chasing = goals[k], effort[k], chase
            if chase_until is not None:
                chasing = chase & (s * DT < chase_until)
                goal = np.where(chasing[..., None], chase_goal, goal)
                eff = np.where(chasing, 1.0, eff)
            p, v = kinematic_step(
                p, v, goal, eff, vmax, acc, dec, chasing, stop=not run_through or k == len(KNOTS) - 1
            )
        ps.append(p)
        vs.append(v)
    return np.stack(ps), np.stack(vs)


def _interp_steps(track: np.ndarray, t: float) -> np.ndarray:
    x = t / DT
    i = min(int(np.floor(x)), len(track) - 2)
    f = x - i
    return track[i] * (1 - f) + track[i + 1] * f


# --------------------------------------------------------------------------------------------------------------------
# Network (NumPy inference)
# --------------------------------------------------------------------------------------------------------------------


def _layer_norm(x, w, b):
    mu = x.mean(axis=-1, keepdims=True)
    var = ((x - mu) ** 2).mean(axis=-1, keepdims=True)
    return (x - mu) / np.sqrt(var + 1e-5) * w + b


def _attention(q_in, kv_in, w, prefix: str, heads: int, mask=None):
    """Multi-head attention; ``mask`` broadcasts to ``(..., Lq, Lk)``, True where a key is visible."""
    width = q_in.shape[-1]
    dh = width // heads

    def split(x, transpose=False):
        x = x.reshape(x.shape[:-1] + (heads, dh))
        return np.ascontiguousarray(np.moveaxis(x, -3, -1) if transpose else x.swapaxes(-2, -3))

    q = split((q_in @ w[f"{prefix}.wq"] + w[f"{prefix}.bq"]) / np.sqrt(dh))
    k = split(kv_in @ w[f"{prefix}.wk"] + w[f"{prefix}.bk"], transpose=True)
    v = split(kv_in @ w[f"{prefix}.wv"] + w[f"{prefix}.bv"])
    scores = q @ k
    if mask is not None:
        scores = np.where(np.expand_dims(mask, -3), scores, np.float32(-1e30))
    scores -= scores.max(axis=-1, keepdims=True)
    att = np.exp(scores, out=scores)
    att /= att.sum(axis=-1, keepdims=True)
    out = np.ascontiguousarray((att @ v).swapaxes(-2, -3))
    out = out.reshape(out.shape[:-2] + (width,))
    return out @ w[f"{prefix}.wo"] + w[f"{prefix}.bo"]


def _feed_forward(x, w, prefix: str):
    h = np.maximum(x @ w[f"{prefix}.w1"] + w[f"{prefix}.b1"], 0.0)
    return h @ w[f"{prefix}.w2"] + w[f"{prefix}.b2"]


def _softplus(x):
    return np.logaddexp(0.0, x)


def _sigmoid(x):
    return 0.5 + 0.5 * np.tanh(0.5 * x)


def weight_shapes(config: dict) -> dict[str, tuple[int, ...]]:
    """Name and shape of every weight; the PyTorch model in ``train_movement`` is built from this table."""
    w, ff, k = int(config["width"]), int(config["ff"]), len(KNOTS)
    shapes: dict[str, tuple[int, ...]] = {
        "embed.player.w": (PLAYER_FEATURES + 2 * int(config.get("history", 0)), w),
        "embed.player.b": (w,),
        "embed.ball.w": (BALL_FEATURES, w),
        "embed.ball.b": (w,),
        "embed.path.w": (PATH_FEATURES, w),
        "embed.path.b": (w,),
        "embed.null": (w,),
        "embed.knot": (k, w),
    }

    def norm(name):
        shapes[f"{name}.w"] = (w,)
        shapes[f"{name}.b"] = (w,)

    def attention(name):
        for x in "qkvo":
            shapes[f"{name}.w{x}"] = (w, w)
            shapes[f"{name}.b{x}"] = (w,)

    def feed_forward(name):
        shapes.update({f"{name}.w1": (w, ff), f"{name}.b1": (ff,), f"{name}.w2": (ff, w), f"{name}.b2": (w,)})

    for i in range(int(config["enc_layers"])):
        norm(f"enc.{i}.ln1")
        attention(f"enc.{i}.attn")
        norm(f"enc.{i}.ln2")
        feed_forward(f"enc.{i}.ff")
    norm("enc.ln")
    shapes["mode.w"] = (w, N_MODES)
    shapes["mode.b"] = (N_MODES,)
    for i in range(int(config["dec_layers"])):
        norm(f"dec.{i}.ln1")
        attention(f"dec.{i}.cross")
        norm(f"dec.{i}.ln2")
        attention(f"dec.{i}.self")
        norm(f"dec.{i}.ln3")
        feed_forward(f"dec.{i}.ff")
    norm("dec.ln")
    shapes["head.w"] = (w, N_MODES * 5)
    shapes["head.b"] = (N_MODES * 5,)
    return shapes


DEFAULT_CONFIG = {"width": 64, "ff": 256, "heads": 4, "enc_layers": 3, "dec_layers": 2, "tau_obs": TAU_OBS,
                  "goal_scale": 10.0}  # fmt: skip


def random_weights(config: dict, seed: int = 0, scale: float = 0.3) -> dict[str, np.ndarray]:
    """Random weights of the right shapes (norm gains 1): an untrained network for tests."""
    rng = np.random.default_rng(seed)
    out = {}
    for name, shape in weight_shapes(config).items():
        is_gain = name.endswith(".w") and len(shape) == 1
        out[name] = np.ones(shape) if is_gain else rng.normal(0.0, scale / np.sqrt(shape[0]), shape)
    return out


@dataclass(frozen=True)
class Intents:
    """Per mode ``m``, knot ``k`` and player ``i``: intent target ``goal (M, K, n, 2)``, effort ``(M, K, n)``, spread
    ``(M, K, n, 2)``; mode probabilities ``(M,)``."""

    goal: np.ndarray
    effort: np.ndarray
    spread: np.ndarray
    prob: np.ndarray


@dataclass(frozen=True)
class Encoded:
    tokens: np.ndarray
    prob: np.ndarray
    scene: Scene


class Network:
    """The set transformer: an encoder over the player tokens and one ball token, a decoder per knot in which the
    player tokens cross-attend to the causally visible ball-path tokens and then to each other."""

    def __init__(self, weights: dict[str, np.ndarray], config: dict):
        self.w = {k: np.asarray(v, np.float32) for k, v in weights.items()}
        self.heads = int(config["heads"])
        self.enc_layers = int(config["enc_layers"])
        self.dec_layers = int(config["dec_layers"])
        self.tau_obs = float(config["tau_obs"])
        self.goal_scale = float(config["goal_scale"])
        self.history = bool(config.get("history", 0))
        # The kinematics the weights were trained with: run through the knot goals before the last one.
        self.run_through = bool(config.get("run_through", 0))

    def encode(self, scene: Scene, context: SceneContext) -> Encoded:
        """The encoder over one scene. One scene per call keeps the mode probabilities bit-identical however many
        scenes a caller encodes, so a draw replays to the same mode."""
        w = self.w
        feats = player_features(scene, context)
        if self.history:
            feats = np.hstack([feats, history_features(scene, context)])
        players = feats.astype(np.float32) @ w["embed.player.w"] + w["embed.player.b"]
        ball = ball_features(scene, context).astype(np.float32) @ w["embed.ball.w"] + w["embed.ball.b"]
        x = np.concatenate([players, ball[None]])
        for i in range(self.enc_layers):
            h = _layer_norm(x, w[f"enc.{i}.ln1.w"], w[f"enc.{i}.ln1.b"])
            x = x + _attention(h, h, w, f"enc.{i}.attn", self.heads)
            x = x + _feed_forward(_layer_norm(x, w[f"enc.{i}.ln2.w"], w[f"enc.{i}.ln2.b"]), w, f"enc.{i}.ff")
        x = _layer_norm(x, w["enc.ln.w"], w["enc.ln.b"])
        logits = (x.mean(axis=0) @ w["mode.w"] + w["mode.b"]).astype(float)
        logits = logits - logits.max()
        prob = np.exp(logits) / np.exp(logits).sum()
        return Encoded(x[:-1], prob, scene)

    def decode(self, encs: list[Encoded], paths: list[BallPath]) -> list[Intents]:
        """Intents for each ball path ``paths[j]`` of scene ``encs[j]`` (all with the same players), in one batch.

        Cross-attention reads the knots and players as one token axis and masks each knot's path tokens;
        self-attention runs per knot, so each knot's players attend only to each other.
        """
        w = self.w
        n = len(encs[0].tokens)
        n_knots = len(KNOTS)
        n_paths = len(paths)
        # Tokens after the last knot's reveal time are never visible: leave them out.
        vis = np.stack([knot_visibility(p.times, self.tau_obs) for p in paths])
        used = vis.any(axis=(0, 1))
        vis = vis[:, :, used]
        feats = np.stack([path_features(p)[used] for p in paths]).astype(np.float32)
        tokens = feats @ w["embed.path.w"] + w["embed.path.b"]
        null = np.broadcast_to(w["embed.null"], (n_paths, 1, tokens.shape[-1]))
        mem = np.concatenate([null, tokens], axis=1)
        vis = np.concatenate([np.ones((n_paths, n_knots, 1), bool), vis], axis=2)
        cross_mask = np.repeat(vis, n, axis=1)
        enc_tokens = np.stack([e.tokens for e in encs])
        x = (enc_tokens[:, None] + w["embed.knot"][None, :, None]).reshape(n_paths, n_knots * n, -1)
        for i in range(self.dec_layers):
            h = _layer_norm(x, w[f"dec.{i}.ln1.w"], w[f"dec.{i}.ln1.b"])
            x = x + _attention(h, mem, w, f"dec.{i}.cross", self.heads, cross_mask)
            h = _layer_norm(x, w[f"dec.{i}.ln2.w"], w[f"dec.{i}.ln2.b"]).reshape(n_paths, n_knots, n, -1)
            x = x + _attention(h, h, w, f"dec.{i}.self", self.heads).reshape(x.shape)
            x = x + _feed_forward(_layer_norm(x, w[f"dec.{i}.ln3.w"], w[f"dec.{i}.ln3.b"]), w, f"dec.{i}.ff")
        x = _layer_norm(x, w["dec.ln.w"], w["dec.ln.b"])
        out = (x @ w["head.w"] + w["head.b"]).astype(float).reshape(n_paths, n_knots, n, N_MODES, 5)
        out = np.moveaxis(out, 3, 1)  # (paths, M, K, n, 5)
        pos = np.stack([np.concatenate([e.scene.attackers.pos, e.scene.defenders.pos]) for e in encs])
        vel = np.stack([np.concatenate([e.scene.attackers.vel, e.scene.defenders.vel]) for e in encs])
        lead = (np.asarray(KNOT_ENDS) + GOAL_LEAD)[None, None, :, None, None]
        goal = pos[:, None, None] + vel[:, None, None] * lead + self.goal_scale * out[..., :2]
        effort = np.clip(_sigmoid(out[..., 2]), MIN_EFFORT, 1.0)
        spread = MIN_SPREAD + _softplus(out[..., 3:5])
        return [Intents(goal[j], effort[j], spread[j], encs[j].prob) for j in range(n_paths)]


# --------------------------------------------------------------------------------------------------------------------
# Mirror averaging
# --------------------------------------------------------------------------------------------------------------------

_PERMS = np.array(list(itertools.permutations(range(N_MODES))))


def _mirror_intents(it: Intents) -> Intents:
    return Intents(_flip_xyz(it.goal, PITCH_Y), it.effort, it.spread, it.prob)


def merge_mirror(own: Intents, back: Intents) -> Intents:
    """Average the scene's modes with the mirrored-back modes of its mirror.

    Modes are paired by the best assignment on the first knot's intents and ordered by probability, the first knot's
    mean intent breaking ties. Both use only the first knot, which sees no ball motion, so the pairing and order are
    the same for every option of a decision; the scene and its mirror get mirrored results.
    """
    a, b = own.goal[:, 0], back.goal[:, 0]
    cost = ((a[:, None] - b[None]) ** 2).sum(axis=(-1, -2))
    perm = _PERMS[int(np.argmin(cost[np.arange(N_MODES)[None], _PERMS].sum(axis=1)))]
    goal = (own.goal + back.goal[perm]) / 2
    effort = (own.effort + back.effort[perm]) / 2
    spread = (own.spread + back.spread[perm]) / 2
    prob = (own.prob + back.prob[perm]) / 2
    tie = np.abs(goal[:, 0, :, 1] - PITCH_Y / 2).mean(axis=1) + goal[:, 0, :, 0].mean(axis=1)
    order = np.lexsort((tie, -np.round(prob, 12)))
    return Intents(goal[order], effort[order], spread[order], prob[order])


# --------------------------------------------------------------------------------------------------------------------
# Futures
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Draw:
    """One hidden-state sample's draws, shared by every option (common random numbers): ``u`` picks the scene mode,
    ``z`` ``(n_att + n_def, 2)`` is the per-player standard normal noise on the intents."""

    u: float
    z: np.ndarray | None = None


@dataclass(frozen=True)
class CovarianceScale:
    """A factor on the predictive covariance per horizon: linear between the knot ``times`` (s), constant outside
    them. Fitted on the inner-validation matches for the weights whose SHA-256 is ``weights_sha256``."""

    times: np.ndarray
    scale: np.ndarray
    weights_sha256: str = ""

    def at(self, t: float) -> float:
        return float(np.interp(t, self.times, self.scale))

    @classmethod
    def load(cls, path: Path, weights: Path) -> CovarianceScale:
        """Raises when ``path`` was fitted for other weights than ``weights``."""
        d = json.loads(path.read_text())
        digest = file_sha256(weights)
        if d["weights_sha256"] != digest:
            raise ValueError(
                f"{path.name} was fitted for weights {d['weights_sha256'][:12]}, not {weights.name} ({digest[:12]}): "
                "refit it with `python -m halo_sport.fit_movement_spread`, or load the model with spread=None"
            )
        return cls(np.array(d["times"], float), np.array(d["scale"], float), digest)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class Contest:
    """A contest player: ``side`` 0 attackers, 1 defenders; he chases ``point`` at full effort until ``until`` s (the
    ball's time there), then follows his own intents."""

    side: int
    index: int
    point: tuple[float, float]
    until: float = math.inf


class PlannedFuture:
    """One option's future: the players' rolled-out tracks every ``DT``; ``at(t)`` gives ``Ŝ(t)``.

    Every returned position lies within ``PITCH_MARGIN`` of the pitch and is reachable from the frame within ``t``
    by the reach-time model: a position out of reach is moved back towards the player's drift point until it is in
    reach. ``prefetch`` runs that check for many futures and times in one batch.
    """

    def __init__(
        self, scene: Scene, pos: np.ndarray, vel: np.ndarray, plan: tuple, consts: EngineConstants,
        run_through: bool = False,
    ):  # fmt: skip
        self.scene = scene
        self.run_through = run_through
        self.consts = consts
        self.track_pos = pos
        self.track_vel = vel
        self.plan = plan  # (goal, effort, chase, chase_goal, chase_until) of one future: rolls the tracks on
        self.mixture: tuple | None = None  # (mode tracks (M, P, S + 1, n, 2) at the sigma points, prob (M,))
        self.covariance_scale: CovarianceScale | None = None
        self._cache: dict[float, Scene] = {}

    def at(self, t: float) -> Scene:
        if t <= 0.0:
            return self.scene
        if t not in self._cache:
            prefetch([self], [[t]])
        return self._cache[t]

    @classmethod
    def prefetch_batch(cls, futures: list[PlannedFuture], times: list[np.ndarray]) -> None:
        """``prefetch`` of each future at its ``times``, one batch per scene (``scene_future.BatchedFuture``)."""
        by_scene: dict[int, tuple[list, list]] = {}
        for f, ts in zip(futures, times, strict=True):
            fs, tss = by_scene.setdefault(id(f.scene), ([], []))
            fs.append(f)
            tss.append(sorted({float(t) for t in np.ravel(ts)}))
        for fs, tss in by_scene.values():
            prefetch(fs, tss)

    def covariance(self, t: float) -> np.ndarray:
        """The predictive position covariance ``(n_att + n_def, 2, 2)`` around this future's positions at ``t``: per
        scene mode, the intent noise carried through the kinematics (rollouts at ``SIGMA_POINTS``, after the contest
        overrides, held by the same pitch and reach checks as ``at``) plus ``OBS_NOISE``, and the spread of the mode
        positions, weighted by the mode probabilities, times ``covariance_scale`` at ``t`` when it is set. Only for
        futures built with ``covariance=True``."""
        if self.mixture is None:
            raise ValueError("build the future with MovementModel.futures(..., covariance=True)")
        tracks, prob = self.mixture
        tt = min(t, (tracks.shape[2] - 1) * DT)
        at = np.stack([[_interp_steps(tr, tt) for tr in mode] for mode in tracks])  # (M, P, n, 2)
        n = at.shape[2]
        team = _joint_team(self.scene)
        who = np.tile(np.arange(n), at.shape[0] * at.shape[1])
        at = _checked(team, who, at.reshape(-1, 2), np.full(len(who), t), self.consts.reaction).reshape(at.shape)
        dx = (at[:, 1] - at[:, 2]) / 2
        dy = (at[:, 3] - at[:, 4]) / 2
        mu = at[:, 0] - _checked(team, np.arange(n), self.raw(t)[0], np.full(n, t), self.consts.reaction)
        cov = np.einsum("m,mni,mnj->nij", prob, mu, mu)
        cov += np.einsum("m,mni,mnj->nij", prob, dx, dx) + np.einsum("m,mni,mnj->nij", prob, dy, dy)
        cov[:, 0, 0] += OBS_NOISE**2
        cov[:, 1, 1] += OBS_NOISE**2
        if self.covariance_scale is not None:
            cov *= self.covariance_scale.at(t)
        return cov

    def raw(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Positions and velocities ``(n_att + n_def, 2)`` at ``t``, before the pitch and reach checks."""
        have = len(self.track_pos) - 1
        if t > have * DT + 1e-9:
            team = _joint_team(self.scene)
            goal, effort, chase, chase_goal, chase_until = self.plan
            p, v = rollout(
                self.track_pos[-1], self.track_vel[-1], goal, effort, team.top_speed, team.max_acc, team.max_dec,
                chase, int(np.ceil(t / DT - 1e-9)) + 1 - have, self.consts.reaction, start=have,
                chase_goal=chase_goal, chase_until=chase_until, run_through=self.run_through,
            )  # fmt: skip
            self.track_pos = np.concatenate([self.track_pos, p[1:]])
            self.track_vel = np.concatenate([self.track_vel, v[1:]])
        return _interp_steps(self.track_pos, t), _interp_steps(self.track_vel, t)

    def _store(self, t: float, p: np.ndarray, v: np.ndarray) -> None:
        att, dfn = self.scene.attackers, self.scene.defenders
        n = len(att)
        self._cache[t] = Scene(
            replace(att, pos=p[:n], vel=v[:n]), replace(dfn, pos=p[n:], vel=v[n:]), self.scene.passer
        )


def plan_futures(
    scene: Scene,
    goal: np.ndarray,
    effort: np.ndarray,
    chase: np.ndarray,
    consts: EngineConstants,
    t_max: float = HORIZON_END,
    chase_goal: np.ndarray | None = None,
    chase_until: np.ndarray | None = None,
    run_through: bool = False,
) -> list[PlannedFuture]:
    """Roll out ``B`` futures of one scene in one batch: ``goal (B, K, n, 2)``, ``effort (B, K, n)``, ``chase
    (B, n)``, and optionally ``chase_goal (B, n, 2)``, ``chase_until (B, n)`` and ``run_through`` (``rollout``)."""
    team = _joint_team(scene)
    n_steps = max(int(np.ceil(t_max / DT - 1e-9)), 1) + 1
    p, v = rollout(
        np.broadcast_to(team.pos, chase.shape + (2,)),
        np.broadcast_to(team.vel, chase.shape + (2,)),
        np.moveaxis(goal, 1, 0),
        np.moveaxis(effort, 1, 0),
        team.top_speed,
        team.max_acc,
        team.max_dec,
        chase,
        n_steps,
        consts.reaction,
        chase_goal=chase_goal,
        chase_until=chase_until,
        run_through=run_through,
    )
    return [
        PlannedFuture(
            scene, p[:, b], v[:, b],
            (goal[b], effort[b], chase[b], *(None if x is None else x[b] for x in (chase_goal, chase_until))), consts,
            run_through,
        )
        for b in range(len(goal))
    ]  # fmt: skip


def prefetch(futures: list[PlannedFuture], times: list[list[float]]) -> None:
    """Compute and cache ``Ŝ(t)`` for every future and each of its ``times``, with one batched reach check per group
    of futures that share a scene and engine constants (a reaction time changes the reach model). A player the pitch
    or reach check moves at ``t`` or at ``t - DT`` gets the velocity of his checked positions: the backward difference
    over ``DT`` (from the frame when ``t <= DT``); every other player the velocity over ``VEL_HALF_S`` either side of
    ``t``."""
    groups: dict[tuple[int, int], list[tuple[PlannedFuture, float]]] = {}
    for f, ts in zip(futures, times, strict=True):
        for t in ts:
            if t > 0.0 and t not in f._cache:
                groups.setdefault((id(f.scene), id(f.consts)), []).append((f, t))
    for rows in groups.values():
        _prefetch_group(rows)


def _prefetch_group(rows: list[tuple[PlannedFuture, float]]) -> None:
    scene = rows[0][0].scene
    consts = rows[0][0].consts
    team = _joint_team(scene)
    n = len(team)
    raw = [f.raw(t) for f, t in rows]
    free = np.stack([r[0] for r in raw]).reshape(-1, 2)
    t_of = np.repeat([t for _, t in rows], n)
    who = np.tile(np.arange(n), len(rows))
    lo = [max(t - VEL_HALF_S, 0.0) for _, t in rows]
    span = np.repeat([t + VEL_HALF_S - a for (_, t), a in zip(rows, lo, strict=True)], n)
    ahead = np.concatenate([f.raw(t + VEL_HALF_S)[0] for f, t in rows])
    behind = np.concatenate([f.raw(a)[0] for (f, _), a in zip(rows, lo, strict=True)])
    vel = (ahead - behind) / span[:, None]
    t_prev = np.maximum(t_of - DT, 0.0)
    prev_free = np.concatenate([f.raw(max(t - DT, 0.0))[0] for f, t in rows])
    prev_free = np.where((t_prev > 0.0)[:, None], prev_free, team.pos[who])
    both = _checked(
        team, np.concatenate([who, who]), np.concatenate([free, prev_free]), np.concatenate([t_of, t_prev]),
        consts.reaction,
    )  # fmt: skip
    pos, prev = both[: len(free)], both[len(free) :]
    moved = np.flatnonzero((pos != free).any(axis=1) | (prev != prev_free).any(axis=1))
    vel[moved] = (pos[moved] - prev[moved]) / (t_of[moved] - t_prev[moved])[:, None]
    pos = pos.reshape(len(rows), n, 2)
    vel = vel.reshape(len(rows), n, 2)
    for j, (f, t) in enumerate(rows):
        f._store(t, pos[j], vel[j])


def _checked(team: Team, who: np.ndarray, free: np.ndarray, t: np.ndarray, reaction: float) -> np.ndarray:
    """Positions ``free`` of players ``who`` at times ``t`` held within ``PITCH_MARGIN`` of the pitch, and a position
    out of reach moved back towards the player's drift point until it is in reach."""
    pos = _clip_pitch(free)
    late = (t > 0.0) & (reach_time_pairs(team, who, pos, reaction) > t + _REACH_SLACK)
    if late.any():
        idx = np.flatnonzero(late)
        anchor = _drift_point(team, who[idx], t[idx], reaction)
        lo = np.zeros(len(idx))
        hi = np.ones(len(idx))
        for _ in range(_BISECT_ROUNDS):
            mid = (lo + hi) / 2
            pts = anchor + mid[:, None] * (pos[idx] - anchor)
            ok = reach_time_pairs(team, who[idx], pts, reaction) <= t[idx] + _REACH_SLACK
            lo = np.where(ok, mid, lo)
            hi = np.where(ok, hi, mid)
        pos[idx] = anchor + lo[:, None] * (pos[idx] - anchor)
    return pos


def _clip_pitch(p: np.ndarray) -> np.ndarray:
    return np.clip(p, (-PITCH_MARGIN, -PITCH_MARGIN), (PITCH_X + PITCH_MARGIN, PITCH_Y + PITCH_MARGIN))


def _joint_team(scene: Scene) -> Team:
    a, d = scene.attackers, scene.defenders
    return Team(
        np.concatenate([a.pos, d.pos]),
        np.concatenate([a.vel, d.vel]),
        np.concatenate([a.top_speed, d.top_speed]),
        np.concatenate([a.max_acc, d.max_acc]),
        np.concatenate([a.max_dec, d.max_dec]),
        np.concatenate([a.is_gk, d.is_gk]),
    )


def _drift_point(team: Team, who: np.ndarray, t: np.ndarray, reaction: float) -> np.ndarray:
    """A point each player surely reaches by ``t``: straight on along his velocity, at most at his top speed after
    the reaction delay, cut where that line leaves the pitch margin (the margin box is convex)."""
    p0, v0 = team.pos[who], team.vel[who]
    speed = np.hypot(v0[:, 0], v0[:, 1])
    scale = np.minimum(1.0, team.top_speed[who] / np.maximum(speed, 1e-9))
    t = np.asarray(t, float)
    start = p0 + v0 * np.minimum(t, reaction)[:, None]
    step = v0 * (scale * np.maximum(t - reaction, 0.0))[:, None]
    lo = np.array([-PITCH_MARGIN, -PITCH_MARGIN])
    hi = np.array([PITCH_X + PITCH_MARGIN, PITCH_Y + PITCH_MARGIN])
    frac = np.ones(len(who))
    for j in range(2):
        end = start[:, j] + step[:, j]
        safe = np.where(np.abs(step[:, j]) > 1e-12, step[:, j], 1.0)
        frac = np.where(end > hi[j], np.minimum(frac, (hi[j] - start[:, j]) / safe), frac)
        frac = np.where(end < lo[j], np.minimum(frac, (lo[j] - start[:, j]) / safe), frac)
    return _clip_pitch(start + step * np.clip(frac, 0.0, 1.0)[:, None])


def _contest_arrays(scene: Scene, goal, effort, contest: list[Contest] | None):
    """The plan of one future: the intents, and each contest player's chase point and end time."""
    n = np.shape(goal)[1]
    chase = np.zeros(n, bool)
    chase_goal = np.zeros((n, 2))
    chase_until = np.zeros(n)
    for c in contest or []:
        i = c.index + (len(scene.attackers) if c.side == 1 else 0)
        chase[i] = True
        chase_goal[i] = c.point
        chase_until[i] = c.until
    return np.asarray(goal, float), np.asarray(effort, float), chase, chase_goal, chase_until


def _plan_batch(
    scene: Scene, plans: list[tuple], consts: EngineConstants, t_max: float, run_through: bool = False
) -> list[PlannedFuture]:
    """``plan_futures`` of the ``_contest_arrays`` plans of one scene."""
    goal, effort, chase, chase_goal, chase_until = (np.stack([x[j] for x in plans]) for j in range(5))
    return plan_futures(scene, goal, effort, chase, consts, t_max, chase_goal, chase_until, run_through)


class MovementModel:
    """The learned movement model with mirror averaging. One encoder pass per scene; one decoder batch and one
    rollout batch for all options of a decision."""

    def __init__(
        self,
        network: Network,
        consts: EngineConstants | None = None,
        covariance_scale: CovarianceScale | None = None,
    ):
        self.network = network
        self.consts = consts or EngineConstants()
        self.covariance_scale = covariance_scale

    @classmethod
    def load(
        cls, path: Path = WEIGHTS, consts: EngineConstants | None = None, spread: Path | None = SPREAD
    ) -> MovementModel:
        """``spread`` is the fitted ``CovarianceScale`` of these weights; ``None`` reports the unscaled covariance."""
        with np.load(path, allow_pickle=False) as z:
            config = json.loads(str(z["config"]))
            weights = {k: z[k] for k in z.files if k != "config"}
        scale = CovarianceScale.load(spread, path) if spread is not None else None
        return cls(Network(weights, config), consts, scale)

    def encode(self, scene: Scene, context: SceneContext | None = None) -> tuple[Encoded, Encoded]:
        context = context or SceneContext.from_scene(scene)
        return self.network.encode(scene, context), self.network.encode(mirror_scene(scene), context.mirrored())

    def intents(self, encoded: tuple[Encoded, Encoded], paths: list[BallPath]) -> list[Intents]:
        """Mirror-averaged intents for each ball path of one scene."""
        k = len(paths)
        both = self.network.decode([encoded[0]] * k + [encoded[1]] * k, paths + [p.mirrored() for p in paths])
        return [merge_mirror(a, _mirror_intents(b)) for a, b in zip(both[:k], both[k:], strict=True)]

    def futures(
        self,
        scene: Scene,
        paths: list[BallPath],
        context: SceneContext | None = None,
        draw: Draw | None = None,
        contests: list[list[Contest] | None] | None = None,
        t_max: float = HORIZON_END,
        encoded: tuple[Encoded, Encoded] | None = None,
        covariance: bool = False,
    ) -> list[PlannedFuture]:
        """One future per ball path, all with the same draw (common random numbers): ``draw.u`` picks the scene
        mode (the most likely without a draw), and ``draw.z`` times the spread moves every knot's intent.
        ``covariance=True`` also rolls out every mode at every sigma point, for ``PlannedFuture.covariance``."""
        encoded = encoded or self.encode(scene, context)
        contests = contests or [None] * len(paths)
        intents = self.intents(encoded, paths)
        plans = [_contest_arrays(scene, *_pick(it, draw), c) for it, c in zip(intents, contests, strict=True)]
        futures = _plan_batch(scene, plans, self.consts, t_max, self.network.run_through)
        if covariance:
            for f, it, contest in zip(futures, intents, contests, strict=True):
                runs = [
                    _contest_arrays(scene, it.goal[m] + it.spread[m] * z, it.effort[m], contest)
                    for m in range(N_MODES)
                    for z in SIGMA_POINTS
                ]
                rolled = _plan_batch(scene, runs, self.consts, max(t_max, HORIZON_END), self.network.run_through)
                tracks = np.stack([r.track_pos for r in rolled])
                f.mixture = (tracks.reshape(N_MODES, len(SIGMA_POINTS), *tracks.shape[1:]), it.prob)
                f.covariance_scale = self.covariance_scale
        return futures

    def sampled_futures(
        self,
        scene: Scene,
        path: BallPath,
        draws: list[Draw],
        context: SceneContext | None = None,
        contest: list[Contest] | None = None,
        t_max: float = HORIZON_END,
    ) -> list[PlannedFuture]:
        """One future of one ball path per draw, rolled out in one batch: the futures ``futures`` gives for each
        draw."""
        it = self.intents(self.encode(scene, context), [path])[0]
        runs = [_contest_arrays(scene, *_pick(it, d), contest) for d in draws]
        return _plan_batch(scene, runs, self.consts, t_max, self.network.run_through)

    def future(self, scene: Scene, path: BallPath, **kwargs) -> PlannedFuture:
        contest = kwargs.pop("contest", None)
        return self.futures(scene, [path], contests=[contest], **kwargs)[0]


def _pick(it: Intents, draw: Draw | None) -> tuple[np.ndarray, np.ndarray]:
    m = 0 if draw is None else int(min(np.searchsorted(np.cumsum(it.prob), draw.u, side="right"), N_MODES - 1))
    goal = it.goal[m]
    if draw is not None and draw.z is not None:
        goal = goal + it.spread[m] * np.asarray(draw.z)[None]
    return goal, it.effort[m]


# --------------------------------------------------------------------------------------------------------------------
# Calibrated physics: the baseline and fallback
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class CalibratedPhysics:
    """Each team's centroid follows the ball with a gain and a delay per axis (index 0 our team, 1 the opponent).
    At each knot's end ``t`` a player aims at ``pos + vel min(t, lead) + shift_scale shift(t) + pull (slot - offset)``
    (his own velocity carried for up to ``lead`` s, the team's ball-driven shift, and a pull towards his slot offset
    from the centroid), at the effort that covers that distance in ``t``, executed by the same kinematics. The ball is
    read causally: knot ``k`` sees it only up to ``t_k - tau_obs``."""

    gain: np.ndarray = field(default_factory=lambda: np.array([[0.5, 0.3], [0.5, 0.3]]))
    delay: np.ndarray = field(default_factory=lambda: np.array([[0.5, 0.5], [0.5, 0.5]]))
    tau_obs: float = TAU_OBS
    lead: float = 1.0
    pull: float = 0.0
    shift_scale: float = 1.0

    @classmethod
    def load(cls, path: Path = PHYSICS) -> CalibratedPhysics:
        d = json.loads(path.read_text())
        return cls(
            np.array(d["gain"]),
            np.array(d["delay"]),
            float(d.get("tau_obs", TAU_OBS)),
            float(d["lead"]),
            float(d["pull"]),
            float(d["shift_scale"]),
        )

    def centroid_shift(self, path: BallPath, side: int, t_target: float, t_seen: float) -> np.ndarray:
        """The centroid's displacement at ``t_target`` from the ball seen up to ``t_seen``."""
        out = np.zeros(2)
        seen = path.times <= max(t_seen, 0.0) + 1e-9
        for j in range(2):
            t_ball = float(np.clip(min(t_target - self.delay[side, j], t_seen), 0.0, path.times[-1]))
            ball = np.interp(t_ball, path.times[seen], path.xyz[seen, j])
            out[j] = self.gain[side, j] * (ball - path.xyz[0, j])
        return out

    def futures(
        self,
        scene: Scene,
        paths: list[BallPath],
        context: SceneContext | None = None,
        contests: list[list[Contest] | None] | None = None,
        consts: EngineConstants | None = None,
        t_max: float = HORIZON_END,
    ) -> list[PlannedFuture]:
        context = context or SceneContext.from_scene(scene)
        contests = contests or [None] * len(paths)
        ends = list(KNOTS[1:]) + [HORIZON_END]
        team = _joint_team(scene)
        pull = np.concatenate([
            (t.pos.mean(axis=0) + slot - t.pos) * self.pull
            for t, slot in ((scene.attackers, context.att_slot), (scene.defenders, context.def_slot))
        ])  # fmt: skip
        n_att = len(scene.attackers)
        plans = []
        for path, contest in zip(paths, contests, strict=True):
            per_knot, effort = [], []
            for t_k, t_end in zip(KNOTS, ends, strict=True):
                shift = np.concatenate([
                    np.repeat(self.centroid_shift(path, side, t_end, t_k - self.tau_obs)[None], n, axis=0)
                    for side, n in ((0, n_att), (1, len(scene.defenders)))
                ])  # fmt: skip
                g = _clip_pitch(team.pos + team.vel * min(t_end, self.lead) + self.shift_scale * shift + pull)
                per_knot.append(g)
                need = np.linalg.norm(g - team.pos, axis=1) / (t_end * team.top_speed)
                effort.append(np.clip(need, 0.05, 1.0))
            plans.append(_contest_arrays(scene, np.stack(per_knot), np.stack(effort), contest))
        return _plan_batch(scene, plans, consts or EngineConstants(), t_max)


# --------------------------------------------------------------------------------------------------------------------
# Contest players of a pass option
# --------------------------------------------------------------------------------------------------------------------


def contest_players(
    scene: Scene,
    path: np.ndarray,
    samples: np.ndarray,
    intercept: np.ndarray,
    receiver: int,
    arrival_sample: int,
    consts: EngineConstants,
    share: float = CONTEST_SHARE,
) -> list[Contest]:
    """The receiver plus every defender with at least ``share`` of the interception mass or of the "arrives first"
    contest at the arrival point, each with the point he chases and the ball's time there, after which he follows his
    own intents (the receiver: the arrival point; a defender: of the path points up to the arrival he reaches before
    the ball, the arrival point when his contest there is larger, else the one that carries most of his interception
    mass). A defender who reaches no path point before the ball does not chase.

    ``path`` ``(N_SAMPLES, 3)`` and ``samples`` are the ones ``evaluate_passes`` used, and ``intercept`` its chance
    that a defender is first to the ball at each sample (``PassOutcome.intercept``): a defender's interception share is
    his part of that mass up to the arrival over the whole of it, so the loose-ball and miscontrol mass at the arrival
    is nobody's interception, and a lone interceptor is chased however small the pass's interception chance.
    """
    xy = path[samples, :2]
    z = path[samples, 2]
    t_ball = SAMPLE_TIMES[samples]
    dfn = scene.defenders
    k_arr = int(np.searchsorted(samples, arrival_sample))
    arr_xy = path[arrival_sample, :2]
    on_pitch = (xy[:, 0] >= 0) & (xy[:, 0] <= PITCH_X) & (xy[:, 1] >= 0) & (xy[:, 1] <= PITCH_Y)
    in_play = np.logical_and.accumulate(on_pitch)
    in_play[0] = False  # the passer's own foot, as in evaluate_passes
    playable = defender_can_play(dfn, xy, z, in_play, consts)
    t_def = reach_time(dfn, xy, consts.reaction)
    chance = np.where(playable, _logistic(t_ball[None] - t_def, consts.timing_scale), 0.0)
    total = chance.sum(axis=0)
    owned = np.where(total > 1e-12, chance / np.maximum(total, 1e-12), 0.0) * intercept[None]
    owned[:, k_arr + 1 :] = 0.0
    total_int = float(intercept[: k_arr + 1].sum())
    inter_share = owned.sum(axis=1) / total_int if total_int > 1e-12 else np.zeros(len(dfn))
    t_rec = float(reach_time(_single(scene.attackers, receiver), arr_xy[None], consts.reaction)[0, 0])
    first_share = (1.0 - _logistic(t_def[:, k_arr] - t_rec, consts.timing_scale)) * playable[:, k_arr]
    ahead = playable & (t_def <= t_ball[None])
    ahead[:, k_arr + 1 :] = False
    out = [Contest(0, receiver, (float(arr_xy[0]), float(arr_xy[1])), float(t_ball[k_arr]))]
    for d in np.flatnonzero(((inter_share >= share) | (first_share >= share)) & ahead.any(axis=1)):
        if first_share[d] >= inter_share[d] and ahead[d, k_arr]:
            k = k_arr
        else:
            k = int(np.argmax(np.where(ahead[d], owned[d] + 1e-12 * chance[d], -1.0)))
        out.append(Contest(1, int(d), (float(xy[k, 0]), float(xy[k, 1])), float(t_ball[k])))
    return out


def _single(team: Team, i: int) -> Team:
    s = slice(i, i + 1)
    return Team(team.pos[s], team.vel[s], team.top_speed[s], team.max_acc[s], team.max_dec[s], team.is_gk[s])


# --------------------------------------------------------------------------------------------------------------------
# Futures of the pass options of one decision (``Engine(futures=...)``)
# --------------------------------------------------------------------------------------------------------------------


@dataclass
class PassFutures:
    """Builds ``Ŝ`` for every pass option of a decision from one movement source (the learned model or calibrated
    physics) and one hidden-state draw shared by all options: the ball follows the option's nominal path to the
    receiver, the contest players chase their points, and the times ``V`` and ``C`` query are computed in one batch.
    """

    source: MovementModel | CalibratedPhysics
    consts: EngineConstants
    context: SceneContext | None = None
    draw: Draw | None = None

    def __call__(self, scene: Scene, plans: list[PassPlan]) -> list[PlannedFuture]:
        arrivals = [float(SAMPLE_TIMES[p.arrival]) for p in plans]
        # A shot (receiver -1) has no receiver to control the ball and no contest.
        paths = [
            BallPath.from_samples(p.path, DT, t if p.receiver >= 0 else None, POSSESSION_OURS)
            for p, t in zip(plans, arrivals, strict=True)
        ]
        contests = [
            contest_players(scene, p.path, p.samples, p.intercept, p.receiver, p.arrival, self.consts)
            if p.receiver >= 0
            else None
            for p in plans
        ]
        t_max = max(arrivals + [DT])
        if isinstance(self.source, MovementModel):
            futures = self.source.futures(scene, paths, self.context, self.draw, contests, t_max)
        else:
            futures = self.source.futures(scene, paths, self.context, contests, self.consts, t_max)
        prefetch(futures, [_query_times(p, t) for p, t in zip(plans, arrivals, strict=True)])
        return futures


class _PlanRecorder:
    """An engine ``futures`` callable that keeps the plans it is given and answers with no future."""

    def __init__(self):
        self.plans: list[PassPlan] = []

    def __call__(self, scene: Scene, plans: list[PassPlan]) -> list[None]:
        self.plans.extend(plans)
        return [None] * len(plans)


def pass_plan(consts: EngineConstants, scene: Scene, aim, ball_types) -> tuple[float, PassPlan] | None:
    """The engine's ``P`` of the best feasible pass to ``aim`` over ``ball_types`` and its nominal plan (the path and
    contest inputs ``PassFutures`` reads live); ``None`` when no ball type reaches the aim."""
    rec = _PlanRecorder()
    labels = Engine(consts, futures=rec).label(scene, [Option(t, tuple(aim)) for t in ball_types])
    best = max((lab for lab in labels if lab.feasible), key=lambda lab: lab.p, default=None)
    if best is None:
        return None
    for plan in rec.plans:
        if plan.receiver == best.receiver and np.allclose(plan.path[plan.arrival, :2], best.arrival):
            return best.p, plan
    raise RuntimeError("no recorded plan matches the chosen pass label")


def _query_times(plan: PassPlan, arrival: float) -> list[float]:
    """The arrival time and the loss-quantile times at which ``V`` and ``C`` read ``Ŝ``."""
    w = np.asarray(plan.fail_weights, float)
    keep = w > 1e-9
    times = [arrival]
    if keep.any():
        t = SAMPLE_TIMES[np.asarray(plan.samples)[keep]]
        times += np.unique(loss_query_times(t, w[keep] / w[keep].sum())).tolist()
    return times
