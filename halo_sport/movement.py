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
    in_own_box,
    loss_query_times,
    playable_heights,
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
# Ŝ(t) reports a player's velocity as his predicted displacement from max(t - VEL_WINDOW_S, 0) to t over that time
# (causal backward difference, so it reads no future ball observation and does not extend past the horizon, while still
# spanning a brief pause at a knot goal; DEFAULT).
VEL_WINDOW_S = 0.25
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
# Kinematics: one closed form for the engine (NumPy), training (PyTorch) and the MLX trainer (``ops`` picks the array
# library). Each player's time line splits into segments at the knot starts, the reaction time and his chase end; in a
# segment he steers to one goal under one rule, solved exactly in continuous time.
# --------------------------------------------------------------------------------------------------------------------

BIG_TIME = 1e4  # s, the length of the open last segment and of a phase that never ends
_AT_GOAL = 1e-3  # m
_ROOT_FLOOR = 1e-8  # (m/s)^2 or s^2: a square root reads at least this, so its gradient stays finite at a tangency


class ArrayOps:
    """The array functions the closed form uses, over one array library."""

    def __init__(self, sqrt, where, minimum, maximum, stack, sort=None):
        self.sqrt, self.where, self.minimum, self.maximum, self.stack, self.sort = (
            sqrt, where, minimum, maximum, stack, sort
        )  # fmt: skip


NUMPY_OPS = ArrayOps(np.sqrt, np.where, np.minimum, np.maximum, lambda xs: np.stack(xs, axis=-1),
                     lambda x: np.sort(x, axis=-1))  # fmt: skip


def _choose(ops, cond, a, b):
    """``where`` that also takes a Python bool."""
    if cond is True:
        return a
    if cond is False or cond is None:
        return b
    return ops.where(cond, a, b)


def _length(ops, x, y):
    """``hypot`` with a zero gradient (not NaN) at the origin."""
    sq = x * x + y * y
    on = sq > 1e-18
    return ops.where(on, ops.sqrt(ops.where(on, sq, 1.0)), 0.0)


def _root(ops, x):
    return ops.sqrt(ops.maximum(x, _ROOT_FLOOR))


def _unit(ops, x, y):
    """Direction and length of ``(x, y)``; within ``_AT_GOAL`` of the origin the direction shrinks with the length,
    so its gradient stays bounded on arrival."""
    n = _length(ops, x, y)
    inv = 1.0 / ops.maximum(n, _AT_GOAL)
    return x * inv, y * inv, n


def _side_drift(ops, bx, by, dec, tau):
    """Displacement and velocity after ``tau`` of the velocity part ``b`` that does not point at the goal, braked to
    zero at ``dec``."""
    speed = _length(ops, bx, by)
    inv = 1.0 / ops.where(speed > 0.0, speed, 1.0)
    tb = ops.minimum(tau, speed / dec)
    move = tb - 0.5 * dec * tb * tb * inv
    # braked away: exactly zero, also below the length cut, where ``keep`` would read 1 and pass on b's gradient
    keep = ops.where(tau * dec > speed, 0.0, 1.0 - dec * tb * inv)
    return bx * move, by * move, bx * keep, by * keep


def _segment(ops, px, py, vx, vy, gx, gy, eff, vmax, acc, dec, span, chase, paced):
    """The profile of one segment of length ``span`` from the state ``p``, ``v`` towards the goal ``g``. The part of
    ``v`` that points at the goal follows an exact speed profile along the line (phase 1 at rate ``r1`` for ``t1``,
    phase 2 at ``vp`` for ``t2``, phase 3 braking at ``dec`` for ``t3``; he stands on the goal from ``t_stop``); the
    rest brakes at ``dec``. The line aims at the goal less that side drift, so the two end on the goal together."""
    cap = eff * vmax
    a = eff * acc
    aim_x, aim_y = gx, gy
    for _ in range(3):
        ex, ey, dist = _unit(ops, aim_x - px, aim_y - py)
        u0 = ops.maximum(vx * ex + vy * ey, 0.0)
        bx, by = vx - u0 * ex, vy - u0 * ey
        sx, sy, _, _ = _side_drift(ops, bx, by, dec, span)
        aim_x, aim_y = gx - sx, gy - sy
    ex, ey, dist = _unit(ops, aim_x - px, aim_y - py)
    u0 = ops.maximum(vx * ex + vy * ey, 0.0)
    bx, by = vx - u0 * ex, vy - u0 * ey
    hit_brake = 2.0 * dist / (u0 + _root(ops, u0 * u0 - 2.0 * dec * dist))  # braking from u0, he reaches the goal

    if paced is not True:
        # Stop on the goal: up to min(cap, the peak speed from which he can still brake), cruise, brake at dec.
        over = u0 * u0 > 2.0 * dec * dist
        vp = ops.minimum(cap, _root(ops, (2.0 * a * dec * dist + dec * u0 * u0) / (a + dec)))
        up = vp >= u0
        r1 = ops.where(up, a, -dec)
        t1 = ops.where(up, vp - u0, u0 - vp) / ops.where(up, a, dec)
        t3 = vp / dec
        t2 = ops.maximum(dist - 0.5 * (u0 + vp) * t1 - 0.5 * vp * t3, 0.0) / ops.maximum(vp, 1e-6)
        r1 = ops.where(over, -dec, r1)
        t1 = ops.where(over, hit_brake, t1)
        vp = ops.where(over, u0 - dec * hit_brake, vp)
        t2 = ops.where(over, 0.0, t2)
        t3 = ops.where(over, 0.0, t3)
        t_stop = ops.where(over, hit_brake, BIG_TIME)
    else:
        r1 = t1 = vp = t2 = t3 = t_stop = None

    if paced is not False:
        # Paced (run-through): wanted speed min(cap, distance / time left); he catches it at rate a or dec, holds it
        # and reaches the goal at the segment's end with that speed. Too fast to slow in time, he stops on the goal.
        t_left = ops.maximum(span, 1e-6)
        need = dist / t_left
        lag = need - u0
        speeding = u0 > ops.minimum(cap, need)
        disc_a = t_left * t_left - 2.0 * lag * t_left / a
        catch_a = ops.where(disc_a >= 0.0, 2.0 * lag * t_left / a / (t_left + _root(ops, disc_a)), BIG_TIME)
        end_a = ops.minimum(ops.minimum((cap - u0) / a, catch_a), t_left)
        disc_d = t_left * t_left + 2.0 * lag * t_left / dec
        catch_d = ops.maximum(-2.0 * lag * t_left / dec / (t_left + _root(ops, disc_d)), 0.0)
        end_d = ops.minimum(ops.maximum(ops.maximum((u0 - cap) / dec, 0.0), catch_d), t_left)
        past = speeding & (disc_d < 0.0)
        p_t1 = ops.where(speeding, ops.where(past, hit_brake, end_d), end_a)
        p_r1 = ops.where(speeding, -dec, a)
        r1 = _choose(ops, paced, p_r1, r1)
        t1 = _choose(ops, paced, p_t1, t1)
        vp = _choose(ops, paced, u0 + p_r1 * p_t1, vp)
        t2 = _choose(ops, paced, BIG_TIME, t2)
        t3 = _choose(ops, paced, 0.0, t3)
        t_stop = _choose(ops, paced, ops.where(past, hit_brake, BIG_TIME), t_stop)

    if chase is not False and chase is not None:
        # Chase: full speed (cap) through the goal, and he stands on it from his arrival.
        up = cap >= u0
        c_r1 = ops.where(up, a, -dec)
        c_t1 = ops.where(up, cap - u0, u0 - cap) / ops.where(up, a, dec)
        reach1 = 0.5 * (u0 + cap) * c_t1
        early = 2.0 * dist / (u0 + _root(ops, u0 * u0 + 2.0 * c_r1 * dist))
        c_stop = ops.where(reach1 >= dist, early, c_t1 + ops.maximum(dist - reach1, 0.0) / cap)
        r1 = _choose(ops, chase, c_r1, r1)
        t1 = _choose(ops, chase, c_t1, t1)
        vp = _choose(ops, chase, cap, vp)
        t2 = _choose(ops, chase, BIG_TIME, t2)
        t3 = _choose(ops, chase, 0.0, t3)
        t_stop = _choose(ops, chase, c_stop, t_stop)
    return (px, py, ex, ey, dist, u0, bx, by, dec, r1, t1, vp, t2, t3, t_stop)


def _state(ops, seg, tau, drift, x0, y0, vx0, vy0):
    """Position and velocity components ``tau`` (s, >= 0) into a segment; a drifting segment keeps ``v``."""
    moved = (x0 + vx0 * tau, y0 + vy0 * tau, vx0 + 0.0 * tau, vy0 + 0.0 * tau)
    if drift is True:
        return moved
    px, py, ex, ey, dist, u0, bx, by, dec, r1, t1, vp, t2, t3, t_stop = seg
    tau1 = ops.minimum(tau, t1)
    tau2 = ops.minimum(ops.maximum(tau - t1, 0.0), t2)
    tau3 = ops.minimum(ops.maximum(tau - t1 - t2, 0.0), t3)
    s = u0 * tau1 + 0.5 * r1 * tau1 * tau1 + vp * (tau2 + tau3) - 0.5 * dec * tau3 * tau3
    u = u0 + r1 * tau1 - dec * tau3
    stopped = tau >= t_stop
    s = ops.where(stopped, dist, s)
    u = ops.where(stopped, 0.0, u)
    sx, sy, wx, wy = _side_drift(ops, bx, by, dec, tau)
    out = (px + s * ex + sx, py + s * ey + sy, u * ex + wx, u * ey + wy)
    if drift is False:
        return out
    return tuple(_choose(ops, drift, m, o) for m, o in zip(moved, out, strict=True))


def closed_form(
    pos, vel, goals, effort, vmax, acc, dec, times, reaction: float = 0.0, chase=None, chase_goal=None,
    chase_until=None, run_through: bool = False, ops: ArrayOps = NUMPY_OPS, grid: bool = False,
):  # fmt: skip
    """Positions and velocities ``(*times.shape ⊕ batch, 2)`` at ``times`` (s from the frame, any shape that
    broadcasts with the batch shape ``pos.shape[:-1]``) from the frame state ``pos``, ``vel``. ``grid``: ``times``
    is an increasing NumPy vector and the result ``(len(times), *batch, 2)``; each segment then reads only its own
    times (without ``chase_until``).

    ``goals`` ``(n_knots, ..., 2)`` and ``effort`` ``(n_knots, ...)`` per knot. Until ``reaction`` (s) every player
    drifts with his frame velocity. In a knot he steers to its goal: up to ``effort * vmax`` at ``effort * acc``,
    braking at ``dec`` so he stops on the goal; with ``run_through`` he paces to reach each knot's goal at the knot's
    end and stops only on the last one. Without ``chase_until`` a ``chase`` player runs at full speed through his knot
    goals and stands on each one he reaches; with it he chases ``chase_goal`` at full effort while the time is below
    his ``chase_until`` and follows the knots from then on."""
    n_knots = len(KNOTS)
    vx0, vy0 = vel[..., 0], vel[..., 1]
    px, py = pos[..., 0], pos[..., 1]
    tq = times
    if chase_until is None:
        cuts = sorted({0.0, max(float(reaction), 0.0), *map(float, KNOTS)})
        segs = []
        for s, e in zip(cuts, [*cuts[1:], None], strict=True):
            mid = s + 0.5 if e is None else 0.5 * (s + e)
            k = int(np.searchsorted(np.asarray(KNOTS), mid, side="right") - 1)
            drift = mid < reaction
            paced = bool(run_through) and k < n_knots - 1
            segs.append((s, BIG_TIME if e is None else e - s, drift, goals[k], effort[k], chase, paced))
    else:
        chase = np.asarray(chase, bool)
        base = np.broadcast_to(np.array([*KNOTS[1:], reaction], float), chase.shape + (n_knots,))
        cuts = ops.sort(np.concatenate([np.zeros(chase.shape + (1,)), base, np.clip(chase_until, 0.0, BIG_TIME)[..., None]],
                                       axis=-1))  # fmt: skip
        segs = []
        for j in range(cuts.shape[-1]):
            s = cuts[..., j]
            span = cuts[..., j + 1] - s if j + 1 < cuts.shape[-1] else np.full_like(s, BIG_TIME)
            mid = s + np.minimum(0.5 * span, 0.5)
            k = np.searchsorted(np.asarray(KNOTS), mid, side="right") - 1
            drift = mid < reaction
            chasing = chase & (mid < chase_until) & ~drift
            goal = np.where(chasing[..., None], chase_goal, np.take_along_axis(goals, k[None, ..., None], 0)[0])
            eff = np.where(chasing, 1.0, np.take_along_axis(effort, k[None], 0)[0])
            paced = bool(run_through) & (k < n_knots - 1) & ~chasing
            segs.append((s, span, drift, goal, eff, chasing, paced))
    sliced = grid and chase_until is None
    if grid:
        tq = np.asarray(times, float).reshape((-1,) + (1,) * (np.ndim(pos) - 1))
    out, pieces = None, []
    vx, vy = vx0, vy0
    for j, (s, span, drift, goal, eff, chasing, paced) in enumerate(segs):
        seg = None if drift is True else _segment(
            ops, px, py, vx, vy, goal[..., 0], goal[..., 1], eff, vmax, acc, dec, span, chasing, paced
        )  # fmt: skip
        if sliced:
            t_row = tq.reshape(-1)
            own = tq[(t_row >= (s if j else -np.inf)) & ((t_row < s + span) | (j + 1 == len(segs)))]
            pieces.append(_state(ops, seg, own - s, drift, px, py, vx, vy))
        else:
            here = _state(ops, seg, ops.maximum(tq - s, 0.0), drift, px, py, vx, vy)
            out = here if out is None else tuple(ops.where(tq >= s, h, o) for h, o in zip(here, out, strict=True))
        if j + 1 < len(segs):
            px, py, vx, vy = _state(ops, seg, span, drift, px, py, vx, vy)
    if sliced:
        shape = (-1, *np.shape(pos)[:-1])
        out = [np.concatenate([np.broadcast_to(p[c], (len(p[c]), *shape[1:])).reshape(shape) for p in pieces])
               for c in range(4)]  # fmt: skip
    return ops.stack([out[0], out[1]]), ops.stack([out[2], out[3]])


KINEMATICS_DEFAULT = "closed"  # a weights config without "kinematics" runs the closed form; "euler" the stepped law


def uses_closed_kinematics(config: dict) -> bool:
    """Whether a network config runs ``closed_form`` (the default) rather than the stepped law (``"euler"``)."""
    kinematics = config.get("kinematics", KINEMATICS_DEFAULT)
    if kinematics not in ("closed", "euler"):
        raise ValueError(f"kinematics {kinematics!r}: expected 'closed' or 'euler'")
    return kinematics == "closed"


def closed_rollout(
    pos, vel, goals, effort, vmax, acc, dec, chase, n_steps: int, reaction: float = 0.0, start: int = 0,
    chase_goal=None, chase_until=None, run_through: bool = False,
):  # fmt: skip
    """``closed_form`` every ``DT`` at steps ``start`` to ``start + n_steps``: positions and velocities
    ``(n_steps + 1, *pos.shape)`` from the frame state ``pos``, ``vel``."""
    shape = np.broadcast_shapes(np.shape(pos)[:-1], np.shape(chase))
    pos = np.broadcast_to(np.asarray(pos, float), shape + (2,))
    vel = np.broadcast_to(np.asarray(vel, float), shape + (2,))
    times = (start + np.arange(n_steps + 1)) * DT
    chase = np.broadcast_to(np.asarray(chase, bool), shape)
    goals, effort = np.asarray(goals, float), np.asarray(effort, float)
    kin = [np.broadcast_to(np.asarray(x, float), shape) for x in (vmax, acc, dec)]
    if chase_until is None:
        return closed_form(pos, vel, goals, effort, *kin, times, reaction, chase if chase.any() else None,
                           run_through=run_through, grid=True)  # fmt: skip
    p, v = closed_form(pos, vel, goals, effort, *kin, times, reaction, run_through=run_through, grid=True)
    if chase.any():  # the few chasers on their own time lines
        cp, cv = closed_form(
            pos[chase], vel[chase], goals[:, chase], effort[:, chase], *(x[chase] for x in kin), times[:, None],
            reaction, np.ones(int(chase.sum()), bool), np.broadcast_to(chase_goal, shape + (2,))[chase],
            np.broadcast_to(chase_until, shape)[chase], run_through,
        )  # fmt: skip
        p[:, chase], v[:, chase] = cp, cv
    return p, v


# --------------------------------------------------------------------------------------------------------------------
# Stepped (Euler) kinematics, kept as a reference: ``kinematics: euler`` in the network config. The PyTorch twin in
# ``train_movement.torch_rollout`` repeats these operations one to one
# --------------------------------------------------------------------------------------------------------------------


def knot_of_step(n_steps: int) -> np.ndarray:
    """The knot whose intent steers step ``s`` (time ``s * DT`` to ``(s + 1) * DT``)."""
    t = np.arange(n_steps) * DT + 1e-9
    return np.searchsorted(np.asarray(KNOTS), t, side="right") - 1


def kinematic_step(p, v, goal, effort, vmax, acc, dec, chase, dt: float = DT, time_left=None):
    """One step towards ``goal``: brake the velocity part that does not point at the goal (at most ``dec``), move the
    part that does towards the wanted speed (up ``effort * acc``, down ``dec``), capped at ``effort * vmax``. A
    chaser wants full speed; with ``time_left`` (s) any other player wants the pace that reaches his goal in that
    time, and without it he slows so he can stop on his goal. A player who would pass his goal stops on it."""
    d = goal - p
    dist = np.sqrt(d[..., 0] ** 2 + d[..., 1] ** 2 + 1e-24)
    dhat = d / np.maximum(dist, 1e-9)[..., None]
    good = np.maximum(v[..., 0] * dhat[..., 0] + v[..., 1] * dhat[..., 1], 0.0)
    bad = v - good[..., None] * dhat
    bad_speed = np.sqrt(bad[..., 0] ** 2 + bad[..., 1] ** 2 + 1e-24)
    cut = np.minimum(bad_speed, dec * dt)
    bad = bad * (1.0 - cut / np.maximum(bad_speed, 1e-9))[..., None]
    cap = effort * vmax
    own = np.sqrt(2.0 * dec * dist + 1e-12) if time_left is None else dist / time_left
    wanted = np.where(chase, cap, np.minimum(cap, own))
    new_good = np.maximum(np.minimum(wanted, good + effort * acc * dt), good - dec * dt)
    new_good = np.maximum(new_good, 0.0)
    passes = new_good * dt >= dist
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
    ``goals`` and ``effort`` from then on. With ``run_through`` a player paces himself to reach each knot's goal at
    the knot's end and slows to stop only on the last knot's goal.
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
            paced = run_through and k < len(KNOTS) - 1
            time_left = KNOT_ENDS[k] - s * DT if paced else None
            p, v = kinematic_step(p, v, goal, eff, vmax, acc, dec, chasing, time_left=time_left)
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
    d = x - mu
    var = (d * d).mean(axis=-1, keepdims=True)
    return d * (w / np.sqrt(var + np.float32(1e-5))) + b


def _silu(x):
    return x * (np.float32(0.5) + np.float32(0.5) * np.tanh(np.float32(0.5) * x))


def _attention(q_in, kv_in, w, prefix: str, heads: int, mask=None, bias=None):
    """Multi-head attention; ``mask`` broadcasts to ``(..., Lq, Lk)``, True where a key is visible.
    Optional ``bias`` broadcasts to ``(..., heads, Lq, Lk)``."""
    width = q_in.shape[-1]
    dh = width // heads
    lead = q_in.shape[:-2]
    lq, lk = q_in.shape[-2], kv_in.shape[-2]
    if q_in is kv_in and f"{prefix}.wqkv" in w:
        qkv = (q_in.reshape(-1, width) @ w[f"{prefix}.wqkv"] + w[f"{prefix}.bqkv"]).reshape(*lead, lq, 3, heads, dh)
        q = qkv[..., 0, :, :].swapaxes(-2, -3)
        k = qkv[..., 1, :, :].swapaxes(-2, -3)
        v = qkv[..., 2, :, :].swapaxes(-2, -3)
    else:
        scale = np.float32(1.0 / math.sqrt(dh))
        q = ((q_in.reshape(-1, width) @ w[f"{prefix}.wq"] + w[f"{prefix}.bq"]) * scale).reshape(*lead, lq, heads, dh).swapaxes(-2, -3)
        kv2 = kv_in.reshape(-1, width)
        k = (kv2 @ w[f"{prefix}.wk"] + w[f"{prefix}.bk"]).reshape(*lead, lk, heads, dh).swapaxes(-2, -3)
        v = (kv2 @ w[f"{prefix}.wv"] + w[f"{prefix}.bv"]).reshape(*lead, lk, heads, dh).swapaxes(-2, -3)
    scores = q @ k.swapaxes(-1, -2)
    if bias is not None:
        scores = scores + bias
    if mask is not None:
        scores = np.where(np.expand_dims(mask, -3), scores, np.float32(-1e30))
    scores -= scores.max(axis=-1, keepdims=True)
    att = np.exp(scores, out=scores)
    att /= att.sum(axis=-1, keepdims=True)
    out = (att @ v).swapaxes(-2, -3).reshape(-1, width)
    return (out @ w[f"{prefix}.wo"] + w[f"{prefix}.bo"]).reshape(*lead, lq, width)


def _feed_forward(x, w, prefix: str, silu: bool = False):
    orig = x.shape
    h = x.reshape(-1, orig[-1]) @ w[f"{prefix}.w1"] + w[f"{prefix}.b1"]
    if silu:
        h = _silu(h)
    else:
        np.maximum(h, np.float32(0.0), out=h)
    return (h @ w[f"{prefix}.w2"] + w[f"{prefix}.b2"]).reshape(orig)


def _softplus(x):
    return np.logaddexp(0.0, x)


def _sigmoid(x):
    return 0.5 + 0.5 * np.tanh(0.5 * x)


V2_PLAYER_FEATURES = 42
V2_BALL_FEATURES = 8
V2_PATH_FEATURES = 14
V2_PAIR_FEATURES = 8
V2_REL_PB_FEATURES = 21


def v2_derived_player_features_np(
    feats: np.ndarray,
    hist: np.ndarray,
    pos: np.ndarray,
    vel: np.ndarray,
    kin: np.ndarray,
    ball_xy: np.ndarray,
    ball_vel_xy: np.ndarray,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Strictly causal 40-dim player features at t_0 for ``arch='v2'``: base 14 + history 2 + 24 geometric/kinematic
    derived features (acceleration proxy, ball proximity/closing, goal/touchline/offside-line/slot-error geometry,
    nearest opponent & teammate). Shape ``(N, 40)`` float32."""
    n = len(pos)
    pos = np.asarray(pos, np.float32)
    vel = np.asarray(vel, np.float32)
    kin = np.asarray(kin, np.float32)
    hist = np.asarray(hist, np.float32)
    feats = np.asarray(feats, np.float32)
    ball_xy = np.asarray(ball_xy, np.float32)
    ball_vel_xy = np.asarray(ball_vel_xy, np.float32)
    valid = np.ones(n, bool) if mask is None else np.asarray(mask, bool)
    side = feats[:, SIDE_FEATURE]
    slot = feats[:, 10:12] * np.float32(20.0)
    past_disp = hist * np.float32(10.0)

    # 1. Kinematics & acceleration proxy (5)
    speed = np.sqrt(vel[:, 0] ** 2 + vel[:, 1] ** 2 + np.float32(1e-6))
    speed_ratio = speed / np.maximum(kin[:, 0], np.float32(1.0))
    accel = (vel - past_disp) / np.float32(5.0)
    accel_mag = np.sqrt(accel[:, 0] ** 2 + accel[:, 1] ** 2 + np.float32(1e-6))

    # 2. Ball-relative geometry at t_0 (5)
    to_ball = ball_xy[None] - pos
    dist_ball = np.sqrt(to_ball[:, 0] ** 2 + to_ball[:, 1] ** 2 + np.float32(1e-6))
    near_ball = np.float32(1.0) / (np.float32(1.0) + dist_ball / np.float32(5.0))
    vel_to_ball = (vel[:, 0] * to_ball[:, 0] + vel[:, 1] * to_ball[:, 1]) / (
        np.maximum(dist_ball, np.float32(0.5)) * np.float32(8.0)
    )
    rel_bvel = (vel - ball_vel_xy[None]) / np.float32(10.0)

    # 3. Goal, touchline, offside line & formation slot error (7)
    d_att_goal = np.sqrt((pos[:, 0] - np.float32(PITCH_X)) ** 2 + (pos[:, 1] - np.float32(PITCH_Y / 2)) ** 2 + np.float32(1e-6))
    d_def_goal = np.sqrt(pos[:, 0] ** 2 + (pos[:, 1] - np.float32(PITCH_Y / 2)) ** 2 + np.float32(1e-6))
    d_side = np.minimum(pos[:, 1], np.float32(PITCH_Y) - pos[:, 1]) / np.float32(PITCH_Y / 2)
    d_end = np.minimum(pos[:, 0], np.float32(PITCH_X) - pos[:, 0]) / np.float32(PITCH_X / 2)
    # Second-last defender x (2nd largest x among valid defenders)
    def_x = np.where(valid & (side < 0), pos[:, 0], np.float32(-1e4))
    sorted_def_x = np.sort(def_x)
    sec_def_x = sorted_def_x[-2] if n >= 2 else np.float32(PITCH_X / 2)
    offside_gap = (pos[:, 0] - sec_def_x) / np.float32(20.0)
    # Team centroids and formation slot error
    att_m = (valid & (side > 0)).astype(np.float32)[:, None]
    def_m = (valid & (side < 0)).astype(np.float32)[:, None]
    att_c = (pos * att_m).sum(0) / np.maximum(att_m.sum(0), np.float32(1.0))
    def_c = (pos * def_m).sum(0) / np.maximum(def_m.sum(0), np.float32(1.0))
    centroid = np.where((side > 0)[:, None], att_c[None], def_c[None])
    slot_err = ((centroid + slot) - pos) / np.float32(15.0)

    # 4. Nearest opponent & nearest teammate (7)
    dp = pos[None, :, :] - pos[:, None, :]  # (N, N, 2)
    dmat = np.sqrt(dp[..., 0] ** 2 + dp[..., 1] ** 2 + np.float32(1e-6))
    opp_mask = (side[:, None] * side[None, :] < 0) & valid[None, :]
    opp_d = np.where(opp_mask, dmat, np.float32(1e4))
    opp_j = np.argmin(opp_d, axis=1)
    opp_dp = dp[np.arange(n), opp_j]
    opp_dist = opp_d[np.arange(n), opp_j]
    opp_near = np.float32(1.0) / (np.float32(1.0) + opp_dist / np.float32(4.0))
    opp_dv = (vel[opp_j] - vel) / np.float32(8.0)

    eye = np.eye(n, dtype=bool)
    tm_mask = (side[:, None] * side[None, :] > 0) & valid[None, :] & ~eye
    tm_d = np.where(tm_mask, dmat, np.float32(1e4))
    tm_dist = np.minimum(tm_d.min(axis=1), np.float32(50.0)) / np.float32(15.0)
    # Local opponent pressure density & teammate support density
    opp_density = np.where(opp_mask, np.exp(-dmat / np.float32(6.0)), np.float32(0.0)).sum(axis=1)
    tm_density = np.where(tm_mask, np.exp(-dmat / np.float32(10.0)), np.float32(0.0)).sum(axis=1)

    extra = np.column_stack(
        [
            speed / np.float32(8.0),
            speed_ratio,
            accel[:, 0],
            accel[:, 1],
            accel_mag,
            dist_ball / np.float32(30.0),
            near_ball,
            vel_to_ball,
            rel_bvel[:, 0],
            rel_bvel[:, 1],
            d_att_goal / np.float32(50.0),
            d_def_goal / np.float32(50.0),
            d_side,
            d_end,
            offside_gap,
            slot_err[:, 0],
            slot_err[:, 1],
            opp_dp[:, 0] / np.float32(15.0),
            opp_dp[:, 1] / np.float32(15.0),
            np.minimum(opp_dist, np.float32(50.0)) / np.float32(15.0),
            opp_near,
            opp_dv[:, 0],
            opp_dv[:, 1],
            tm_dist,
            opp_density,
            tm_density,
        ]
    ).astype(np.float32)
    return np.hstack([feats, hist, extra])


def v2_pair_features_np(
    pos: np.ndarray, vel: np.ndarray, side: np.ndarray, ball_xy: np.ndarray, ball_vel_xy: np.ndarray
) -> np.ndarray:
    """Pairwise spatial/velocity features ``(N+1, N+1, 8)`` float32 over players + ball token."""
    all_p = np.concatenate([np.asarray(pos, np.float32), np.asarray(ball_xy, np.float32)[None]], axis=0)
    all_v = np.concatenate([np.asarray(vel, np.float32), np.asarray(ball_vel_xy, np.float32)[None]], axis=0)
    all_s = np.concatenate([np.asarray(side, np.float32), np.zeros(1, np.float32)], axis=0)
    dp = all_p[None, :, :] - all_p[:, None, :]
    dv = all_v[None, :, :] - all_v[:, None, :]
    dist = np.sqrt(dp[..., 0] ** 2 + dp[..., 1] ** 2 + np.float32(1e-6))
    near = np.float32(1.0) / (np.float32(1.0) + dist / np.float32(5.0))
    closing = (-dv[..., 0] * dp[..., 0] - dv[..., 1] * dp[..., 1]) / (
        np.maximum(dist, np.float32(0.5)) * np.float32(8.0)
    )
    rel_team = all_s[:, None] * all_s[None, :]
    return np.stack(
        [
            dp[..., 0] / np.float32(30.0),
            dp[..., 1] / np.float32(30.0),
            dist / np.float32(30.0),
            near,
            dv[..., 0] / np.float32(8.0),
            dv[..., 1] / np.float32(8.0),
            closing,
            rel_team,
        ],
        axis=-1,
    ).astype(np.float32)


def v2_path_features_np(path_f: np.ndarray) -> np.ndarray:
    """Extend ``(B, T, 10)`` ball-path features to ``(B, T, 14)`` with ball speed and displacement from t_0."""
    path_f = np.asarray(path_f, np.float32)
    bspeed = np.sqrt(path_f[..., 3] ** 2 + path_f[..., 4] ** 2 + np.float32(1e-6))
    bx = (path_f[..., 0] + np.float32(1.0)) * np.float32(PITCH_X / 2)
    by = (path_f[..., 1] + np.float32(1.0)) * np.float32(PITCH_Y / 2)
    dx0 = (bx - bx[..., :1]) / np.float32(30.0)
    dy0 = (by - by[..., :1]) / np.float32(30.0)
    d0 = np.sqrt(dx0 ** 2 + dy0 ** 2 + np.float32(1e-6))
    return np.concatenate([path_f, np.stack([bspeed, dx0, dy0, d0], axis=-1)], axis=-1).astype(np.float32)


def v2_rel_pb_np(pos: np.ndarray, vel: np.ndarray, path_f: np.ndarray, vis_raw: np.ndarray) -> np.ndarray:
    """Strictly causal player-to-ball-path relative geometry ``(B, K, N, 16)`` float32.
    For knot ``k``, reads ONLY the latest visible ball token ``j_k`` with ``vis_raw[..., k, j_k] == True`` (and zeros
    the entire knot when ``vis_raw[..., k]`` is all False, e.g. knot 0)."""
    pos = np.asarray(pos, np.float32)  # (B, N, 2)
    vel = np.asarray(vel, np.float32)  # (B, N, 2)
    path_f = np.asarray(path_f, np.float32)  # (B, T, 10)
    b, t_len = path_f.shape[:2]
    n_knots = len(KNOTS)
    vis_b = np.broadcast_to(np.asarray(vis_raw, bool), (b, n_knots, t_len))
    has_obs = vis_b.any(axis=-1).astype(np.float32)  # (B, K)
    idx_t = np.arange(t_len, dtype=np.int32)[None, None, :]
    j_k = np.argmax(np.where(vis_b, idx_t, -1), axis=-1)  # (B, K)
    rows = np.arange(b)[:, None]
    pk = path_f[rows, j_k]  # (B, K, 10)
    b_k = np.stack(
        [(pk[..., 0] + np.float32(1.0)) * np.float32(PITCH_X / 2), (pk[..., 1] + np.float32(1.0)) * np.float32(PITCH_Y / 2)],
        axis=-1,
    )
    bv_k = pk[..., 3:5] * np.float32(15.0)
    t_jk = pk[..., 9] * np.float32(HORIZON_END)
    b_0 = np.stack(
        [
            (path_f[:, 0, 0] + np.float32(1.0)) * np.float32(PITCH_X / 2),
            (path_f[:, 0, 1] + np.float32(1.0)) * np.float32(PITCH_Y / 2),
        ],
        axis=-1,
    )[:, None, :]
    k_ends = np.asarray(KNOT_ENDS, np.float32)[None, :]
    k_starts = np.asarray(KNOTS, np.float32)[None, :, None, None]
    dt_ext = np.clip(k_ends - t_jk, np.float32(0.0), np.float32(1.0))[..., None]
    b_proj = b_k + bv_k * dt_ext  # (B, K, 2)

    p0 = pos[:, None, :, :]  # (B, 1, N, 2)
    v0 = vel[:, None, :, :]
    p_cv = p0 + v0 * k_starts  # (B, K, N, 2)

    d_start = b_k[:, :, None, :] - p0
    m_start = np.sqrt(d_start[..., 0] ** 2 + d_start[..., 1] ** 2 + np.float32(1e-6))
    d_cv = b_k[:, :, None, :] - p_cv
    m_cv = np.sqrt(d_cv[..., 0] ** 2 + d_cv[..., 1] ** 2 + np.float32(1e-6))
    d_proj = b_proj[:, :, None, :] - p_cv
    m_proj = np.sqrt(d_proj[..., 0] ** 2 + d_proj[..., 1] ** 2 + np.float32(1e-6))

    ball_to_me = (
        bv_k[:, :, None, 0] * (-d_cv[..., 0]) + bv_k[:, :, None, 1] * (-d_cv[..., 1])
    ) / (np.maximum(m_cv, np.float32(0.5)) * np.float32(15.0))
    me_to_proj = (
        v0[..., 0] * d_proj[..., 0] + v0[..., 1] * d_proj[..., 1]
    ) / (np.maximum(m_proj, np.float32(0.5)) * np.float32(8.0))
    b_shift = np.broadcast_to((b_k - b_0)[:, :, None, :] / np.float32(30.0), d_start.shape)
    bz = np.broadcast_to(pk[:, :, None, 2], m_start.shape)
    bvz = np.broadcast_to(pk[:, :, None, 5], m_start.shape)
    p_ours = np.broadcast_to(pk[:, :, None, 6], m_start.shape)
    p_theirs = np.broadcast_to(pk[:, :, None, 7], m_start.shape)
    p_loose = np.broadcast_to(pk[:, :, None, 8], m_start.shape)

    feats = np.stack(
        [
            d_start[..., 0] / np.float32(30.0),
            d_start[..., 1] / np.float32(30.0),
            m_start / np.float32(30.0),
            np.float32(1.0) / (np.float32(1.0) + m_start / np.float32(5.0)),
            d_cv[..., 0] / np.float32(30.0),
            d_cv[..., 1] / np.float32(30.0),
            m_cv / np.float32(30.0),
            np.float32(1.0) / (np.float32(1.0) + m_cv / np.float32(5.0)),
            d_proj[..., 0] / np.float32(30.0),
            d_proj[..., 1] / np.float32(30.0),
            m_proj / np.float32(30.0),
            np.float32(1.0) / (np.float32(1.0) + m_proj / np.float32(5.0)),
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
    return (feats * has_obs[:, :, None, None]).astype(np.float32)


def weight_shapes(config: dict) -> dict[str, tuple[int, ...]]:
    """Name and shape of every weight; the PyTorch model in ``train_movement`` is built from this table."""
    if config.get("arch", "v1") == "v2":
        w, ff, k = int(config["width"]), int(config["ff"]), len(KNOTS)
        dw = int(config.get("dec_width", 64))
        dff = int(config.get("dec_ff", 192))
        heads = int(config["heads"])
        dheads = int(config.get("dec_heads", heads))
        shapes: dict[str, tuple[int, ...]] = {
            "embed.player.w": (V2_PLAYER_FEATURES, w),
            "embed.player.b": (w,),
            "embed.ball.w": (V2_BALL_FEATURES, w),
            "embed.ball.b": (w,),
            "pair.w1": (V2_PAIR_FEATURES, 16),
            "pair.b1": (16,),
            "pair.w2": (16, heads),
            "pair.b2": (heads,),
            "pair_dec.w": (heads, dheads),
            "pair_dec.b": (dheads,),
            "embed.path.w": (V2_PATH_FEATURES, dw),
            "embed.path.b": (dw,),
            "embed.null": (dw,),
            "embed.knot": (k, dw),
            "enc_to_dec.w": (w, dw),
            "enc_to_dec.b": (dw,),
            "embed.rel.w1": (V2_REL_PB_FEATURES, dw),
            "embed.rel.b1": (dw,),
            "embed.rel.w2": (dw, dw),
            "embed.rel.b2": (dw,),
        }

        def norm(name, dim):
            shapes[f"{name}.w"] = (dim,)
            shapes[f"{name}.b"] = (dim,)

        def attention(name, dim):
            for x in "qkvo":
                shapes[f"{name}.w{x}"] = (dim, dim)
                shapes[f"{name}.b{x}"] = (dim,)

        def feed_forward(name, dim, hid):
            shapes.update({f"{name}.w1": (dim, hid), f"{name}.b1": (hid,), f"{name}.w2": (hid, dim), f"{name}.b2": (dim,)})

        for i in range(int(config["enc_layers"])):
            norm(f"enc.{i}.ln1", w)
            attention(f"enc.{i}.attn", w)
            norm(f"enc.{i}.ln2", w)
            feed_forward(f"enc.{i}.ff", w, ff)
        norm("enc.ln", w)
        shapes["mode.q"] = (w,)
        shapes["mode.w1"] = (2 * w, 64)
        shapes["mode.b1"] = (64,)
        shapes["mode.w2"] = (64, N_MODES)
        shapes["mode.b2"] = (N_MODES,)

        norm("path.ln1", dw)
        attention("path.attn", dw)
        norm("path.ln2", dw)
        feed_forward("path.ff", dw, 2 * dw)
        norm("path.ln_out", dw)
        norm("path.k_ln", dw)
        attention("path.cross", dw)

        for i in range(int(config["dec_layers"])):
            if not config.get("dec_no_pre_ff", 0):
                norm(f"dec.{i}.ln_pre", dw)
                feed_forward(f"dec.{i}.ff_pre", dw, dff)
            norm(f"dec.{i}.ln_self", dw)
            attention(f"dec.{i}.self", dw)
            norm(f"dec.{i}.ln_time", dw)
            shapes[f"dec.{i}.time_mix"] = (k, k)
            shapes[f"dec.{i}.time_w"] = (dw, dw)
            shapes[f"dec.{i}.time_b"] = (dw,)
            norm(f"dec.{i}.ln_ff", dw)
            feed_forward(f"dec.{i}.ff", dw, dff)
        norm("dec.ln", dw)
        shapes["head.w"] = (dw, N_MODES * 5)
        shapes["head.b"] = (N_MODES * 5,)
        return shapes

    w, ff, k = int(config["width"]), int(config["ff"]), len(KNOTS)
    shapes = {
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

V2_DEFAULT_CONFIG = {
    "arch": "v2",
    "width": 128,
    "ff": 256,
    "heads": 4,
    "enc_layers": 4,
    "dec_width": 64,
    "dec_ff": 192,
    "dec_heads": 4,
    "dec_layers": 1,
    "tau_obs": TAU_OBS,
    "goal_scale": 10.0,
    "goal_lead": GOAL_LEAD,
    "history": 1,
}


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
    pair_bias: np.ndarray | None = None


class Network:
    """The set transformer: an encoder over the player tokens and one ball token, a decoder per knot in which the
    player tokens cross-attend to the causally visible ball-path tokens and then to each other."""

    def __init__(self, weights: dict[str, np.ndarray], config: dict):
        self.w = {k: np.asarray(v, np.float32) for k, v in weights.items()}
        self.arch = str(config.get("arch", "v1"))
        self.heads = int(config["heads"])
        self.dec_heads = int(config.get("dec_heads", self.heads))
        # Decoder-side activation (per-option tokens dominate inference cost: ReLU is ~10x cheaper than SiLU in NumPy)
        self.dec_silu = str(config.get("dec_act", "silu")) == "silu"
        self.dec_no_pre_ff = bool(config.get("dec_no_pre_ff", 0))
        self.enc_layers = int(config["enc_layers"])
        self.dec_layers = int(config["dec_layers"])
        self.tau_obs = float(config["tau_obs"])
        self.goal_scale = float(config["goal_scale"])
        self.goal_lead = float(config.get("goal_lead", GOAL_LEAD))
        self.history = bool(config.get("history", 0))
        # The kinematics the weights were trained with: run through the knot goals before the last one.
        self.run_through = bool(config.get("run_through", 0))
        self.closed = uses_closed_kinematics(config)
        # Pre-fuse QKV projections (with pre-scaled Q) for fast single-SGEMM self-attention in pure NumPy.
        for k in list(self.w):
            if k.endswith(".wq"):
                pref = k[:-3]
                if f"{pref}.wk" in self.w and f"{pref}.wv" in self.w:
                    h_cnt = self.heads if pref.startswith("enc.") else self.dec_heads
                    scale = np.float32(1.0 / math.sqrt(self.w[k].shape[-1] // h_cnt))
                    self.w[f"{pref}.wqkv"] = np.ascontiguousarray(
                        np.concatenate([self.w[k] * scale, self.w[f"{pref}.wk"], self.w[f"{pref}.wv"]], axis=1)
                    )
                    self.w[f"{pref}.bqkv"] = np.ascontiguousarray(
                        np.concatenate([self.w[f"{pref}.bq"] * scale, self.w[f"{pref}.bk"], self.w[f"{pref}.bv"]])
                    )

    @property
    def kinematics(self) -> tuple[bool, bool]:
        """``(run_through, closed)``, the kinematics arguments of ``plan_futures``."""
        return self.run_through, self.closed

    def encode(self, scene: Scene, context: SceneContext) -> Encoded:
        """The encoder over one scene. One scene per call keeps the mode probabilities bit-identical however many
        scenes a caller encodes, so a draw replays to the same mode."""
        w = self.w
        if self.arch == "v2":
            feats = player_features(scene, context)
            hist = history_features(scene, context)
            pos = np.concatenate([scene.attackers.pos, scene.defenders.pos]).astype(np.float32)
            vel = np.concatenate([scene.attackers.vel, scene.defenders.vel]).astype(np.float32)
            kin = np.column_stack(
                [
                    np.concatenate([scene.attackers.top_speed, scene.defenders.top_speed]),
                    np.concatenate([scene.attackers.max_acc, scene.defenders.max_acc]),
                    np.concatenate([scene.attackers.max_dec, scene.defenders.max_dec]),
                ]
            ).astype(np.float32)
            ball_xy = (scene.ball if context.ball_xy is None else context.ball_xy).astype(np.float32)
            ball_vel_xy = np.asarray(context.ball_vel[:2], np.float32)
            p_feats = v2_derived_player_features_np(feats, hist, pos, vel, kin, ball_xy, ball_vel_xy)
            bf = ball_features(scene, context).astype(np.float32)
            bf = np.append(bf, np.sqrt(bf[3] ** 2 + bf[4] ** 2 + np.float32(1e-6)))
            pair = v2_pair_features_np(pos, vel, feats[:, SIDE_FEATURE], ball_xy, ball_vel_xy)
            pair_h = _silu(pair @ w["pair.w1"] + w["pair.b1"])
            enc_bias = np.moveaxis(pair_h @ w["pair.w2"] + w["pair.b2"], -1, 0)  # (heads, N+1, N+1)
            n = len(pos)
            dec_bias = np.moveaxis(
                (np.moveaxis(enc_bias[:, :n, :n], 0, -1) @ w["pair_dec.w"] + w["pair_dec.b"]), -1, 0
            )
            players = p_feats @ w["embed.player.w"] + w["embed.player.b"]
            ball = bf @ w["embed.ball.w"] + w["embed.ball.b"]
            x = np.concatenate([players, ball[None]])
            for i in range(self.enc_layers):
                h = _layer_norm(x, w[f"enc.{i}.ln1.w"], w[f"enc.{i}.ln1.b"])
                x = x + _attention(h, h, w, f"enc.{i}.attn", self.heads, bias=enc_bias)
                x = x + _feed_forward(
                    _layer_norm(x, w[f"enc.{i}.ln2.w"], w[f"enc.{i}.ln2.b"]), w, f"enc.{i}.ff", silu=True
                )
            x = _layer_norm(x, w["enc.ln.w"], w["enc.ln.b"])
            att_s = (x @ w["mode.q"]) * np.float32(1.0 / math.sqrt(x.shape[-1]))
            att_s = att_s - att_s.max()
            att_w = np.exp(att_s)
            att_w /= att_w.sum()
            pooled = np.concatenate([att_w @ x, x[-1]])
            logits = (_silu(pooled @ w["mode.w1"] + w["mode.b1"]) @ w["mode.w2"] + w["mode.b2"]).astype(float)
            logits = logits - logits.max()
            prob = np.exp(logits) / np.exp(logits).sum()
            dec_tokens = x[:-1] @ w["enc_to_dec.w"] + w["enc_to_dec.b"]
            return Encoded(dec_tokens, prob, scene, pair_bias=dec_bias)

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
        pos = np.stack([np.concatenate([e.scene.attackers.pos, e.scene.defenders.pos]) for e in encs])
        vel = np.stack([np.concatenate([e.scene.attackers.vel, e.scene.defenders.vel]) for e in encs])
        if self.arch == "v2":
            t_len = feats.shape[1]
            p_v2 = v2_path_features_np(feats)
            m = p_v2 @ w["embed.path.w"] + w["embed.path.b"]  # (B, T, dw)
            b_causal = np.tril(np.ones((t_len, t_len), bool))[None, :, :]
            mh = _layer_norm(m, w["path.ln1.w"], w["path.ln1.b"])
            m = m + _attention(mh, mh, w, "path.attn", self.dec_heads, mask=b_causal)
            m = m + _feed_forward(_layer_norm(m, w["path.ln2.w"], w["path.ln2.b"]), w, "path.ff", silu=True)
            m = _layer_norm(m, w["path.ln_out.w"], w["path.ln_out.b"])
            null = np.broadcast_to(w["embed.null"], (n_paths, 1, m.shape[-1]))
            mem = np.concatenate([null, m], axis=1)
            k_vis = np.concatenate([np.ones((n_paths, n_knots, 1), bool), vis], axis=2)
            kq = np.broadcast_to(w["embed.knot"], (n_paths, n_knots, m.shape[-1]))
            ball_ctx = kq + _attention(
                _layer_norm(kq, w["path.k_ln.w"], w["path.k_ln.b"]), mem, w, "path.cross", self.dec_heads, mask=k_vis
            )
            rel = v2_rel_pb_np(pos, vel, feats, vis)
            rel_h = rel @ w["embed.rel.w1"] + w["embed.rel.b1"]
            rel_h = _silu(rel_h) if self.dec_silu else np.maximum(rel_h, np.float32(0.0))
            rel_emb = rel_h @ w["embed.rel.w2"] + w["embed.rel.b2"]
            enc_tokens = np.stack([e.tokens for e in encs])
            dec_bias = np.stack([e.pair_bias for e in encs])[:, None]  # (B, 1, dec_heads, N, N)
            y = enc_tokens[:, None, :, :] + ball_ctx[:, :, None, :] + rel_emb  # (B, K, N, dw)
            tril = np.tril(np.ones((n_knots, n_knots), np.float32))
            for i in range(self.dec_layers):
                if not self.dec_no_pre_ff:
                    y = y + _feed_forward(
                        _layer_norm(y, w[f"dec.{i}.ln_pre.w"], w[f"dec.{i}.ln_pre.b"]),
                        w,
                        f"dec.{i}.ff_pre",
                        silu=self.dec_silu,
                    )
                hs = _layer_norm(y, w[f"dec.{i}.ln_self.w"], w[f"dec.{i}.ln_self.b"])
                y = y + _attention(hs, hs, w, f"dec.{i}.self", self.dec_heads, bias=dec_bias)
                ht = _layer_norm(y, w[f"dec.{i}.ln_time.w"], w[f"dec.{i}.ln_time.b"])
                tmix = w[f"dec.{i}.time_mix"] * tril
                y = y + np.einsum("kl,blnw->bknw", tmix, ht) @ w[f"dec.{i}.time_w"] + w[f"dec.{i}.time_b"]
                y = y + _feed_forward(
                    _layer_norm(y, w[f"dec.{i}.ln_ff.w"], w[f"dec.{i}.ln_ff.b"]), w, f"dec.{i}.ff", silu=self.dec_silu
                )
            y = _layer_norm(y, w["dec.ln.w"], w["dec.ln.b"])
            out = (y @ w["head.w"] + w["head.b"]).astype(float).reshape(n_paths, n_knots, n, N_MODES, 5)
            out = np.moveaxis(out, 3, 1)  # (paths, M, K, n, 5)
            lead = (np.asarray(KNOT_ENDS) + self.goal_lead)[None, None, :, None, None]
            goal = pos[:, None, None] + vel[:, None, None] * lead + self.goal_scale * out[..., :2]
            effort = np.clip(_sigmoid(out[..., 2]), MIN_EFFORT, 1.0)
            spread = MIN_SPREAD + _softplus(out[..., 3:5])
            return [Intents(goal[j], effort[j], spread[j], encs[j].prob) for j in range(n_paths)]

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
        lead = (np.asarray(KNOT_ENDS) + self.goal_lead)[None, None, :, None, None]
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
        run_through: bool = False, closed: bool = True,
    ):  # fmt: skip
        self.scene = scene
        self.run_through = run_through
        self.closed = closed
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
            # the closed form reads every time from the frame state, the stepped law steps on from the last one
            pos, vel = (team.pos, team.vel) if self.closed else (self.track_pos[-1], self.track_vel[-1])
            p, v = (closed_rollout if self.closed else rollout)(
                pos, vel, goal, effort, team.top_speed, team.max_acc, team.max_dec,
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
    closed: bool = True,
) -> list[PlannedFuture]:
    """Roll out ``B`` futures of one scene in one batch: ``goal (B, K, n, 2)``, ``effort (B, K, n)``, ``chase
    (B, n)``, and optionally ``chase_goal (B, n, 2)``, ``chase_until (B, n)`` and ``run_through`` (``rollout``);
    ``closed=False`` uses the stepped ``rollout``."""
    team = _joint_team(scene)
    n_steps = max(int(np.ceil(t_max / DT - 1e-9)), 1) + 1
    p, v = (closed_rollout if closed else rollout)(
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
            run_through, closed,
        )
        for b in range(len(goal))
    ]  # fmt: skip


def prefetch(futures: list[PlannedFuture], times: list[list[float]]) -> None:
    """Compute and cache ``Ŝ(t)`` for every future and each of its ``times``, with one batched reach check per group
    of futures that share a scene and engine constants (a reaction time changes the reach model). Each player's
    velocity is the causal backward displacement of his checked positions from ``max(t - VEL_WINDOW_S, 0)`` to ``t``
    over that time."""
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
    t_lo = np.maximum(t_of - VEL_WINDOW_S, 0.0)
    behind = np.concatenate([f.raw(max(t - VEL_WINDOW_S, 0.0))[0] for f, t in rows])
    behind = np.where((t_lo > 0.0)[:, None], behind, team.pos[who])
    checked = _checked(
        team, np.tile(who, 2), np.concatenate([free, behind]), np.concatenate([t_of, t_lo]),
        consts.reaction,
    )  # fmt: skip
    pos, behind = np.split(checked, 2)
    vel = (pos - behind) / (t_of - t_lo)[:, None]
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
    scene: Scene,
    plans: list[tuple],
    consts: EngineConstants,
    t_max: float,
    run_through: bool = False,
    closed: bool = True,
) -> list[PlannedFuture]:
    """``plan_futures`` of the ``_contest_arrays`` plans of one scene."""
    goal, effort, chase, chase_goal, chase_until = (np.stack([x[j] for x in plans]) for j in range(5))
    return plan_futures(scene, goal, effort, chase, consts, t_max, chase_goal, chase_until, run_through, closed)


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
        futures = _plan_batch(scene, plans, self.consts, t_max, *self.network.kinematics)
        if covariance:
            for f, it, contest in zip(futures, intents, contests, strict=True):
                runs = [
                    _contest_arrays(scene, it.goal[m] + it.spread[m] * z, it.effort[m], contest)
                    for m in range(N_MODES)
                    for z in SIGMA_POINTS
                ]
                rolled = _plan_batch(scene, runs, self.consts, max(t_max, HORIZON_END), *self.network.kinematics)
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
        return _plan_batch(scene, runs, self.consts, t_max, *self.network.kinematics)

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


def _can_be_at(team: Team, who: np.ndarray, pts: np.ndarray, t: np.ndarray, reaction: float) -> np.ndarray:
    """Whether player ``who[i]`` can physically occupy ``pts[i]`` at time ``t[i]`` without being carried past it by his
    initial momentum (after ``reaction`` drift, braking at most ``max_dec`` and accelerating back at ``max_acc`` up to
    ``top_speed``)."""
    p0, v0 = team.pos[who], team.vel[who]
    vmax, acc, dec = team.top_speed[who], team.max_acc[who], team.max_dec[who]
    t = np.asarray(t, float)
    p_r = p0 + v0 * np.minimum(t, reaction)[:, None]
    tau = np.maximum(t - reaction, 0.0)
    disp = pts - p_r
    speed = np.hypot(v0[:, 0], v0[:, 1])
    moving = speed > 1e-9
    inv = np.where(moving, 1.0 / np.where(moving, speed, 1.0), 0.0)
    along = (disp[:, 0] * v0[:, 0] + disp[:, 1] * v0[:, 1]) * inv
    t_b = speed / dec
    tau_rem = np.maximum(tau - t_b, 0.0)
    t_acc = vmax / acc
    d_back = np.where(tau_rem <= t_acc, 0.5 * acc * tau_rem * tau_rem, vmax * tau_rem - 0.5 * vmax * vmax / acc)
    min_along = np.where(tau <= t_b, speed * tau - 0.5 * dec * tau * tau, 0.5 * speed * speed / dec - d_back)
    at_drift = np.hypot(disp[:, 0], disp[:, 1]) <= 0.005 + 1e-6
    return np.where(tau <= 0.0, at_drift, (~moving) | (along >= min_along - 0.005 - 1e-6))


def _best_between_sample_chase(
    dfn: Team,
    d: int,
    xy: np.ndarray,
    z: np.ndarray,
    t_ball: np.ndarray,
    seg_ks: np.ndarray,
    score_of_k: np.ndarray,
    consts: EngineConstants,
) -> tuple[float, tuple[float, float], float] | None:
    """Best strictly-interior chase point ``(score, (x, y), t)`` for defender ``d`` on ball segments ``(k - 1, k)``
    with ``k in seg_ks`` (both endpoints on pitch, ``k >= 1``), or ``None`` when none is playable and reachable."""
    if len(seg_ks) == 0:
        return None
    a, b = xy[seg_ks - 1], xy[seg_ks]
    dp = b - a
    dt = t_ball[seg_ks] - t_ball[seg_ks - 1]
    dp2 = dp[:, 0] * dp[:, 0] + dp[:, 1] * dp[:, 1]
    moving = (dt > 1e-12) & (dp2 > 1e-12)
    if not moving.any():
        return None
    ks = seg_ks[moving]
    a, dp, dt, dp2 = a[moving], dp[moving], dt[moving], dp2[moving]
    t0 = t_ball[ks - 1]
    za, dz = z[ks - 1], z[ks] - z[ks - 1]
    p_def, v_def = dfn.pos[d], dfn.vel[d]
    # Two interior candidates per segment: closest approach to defender drift, and perpendicular projection from
    # post-reaction position. Both coincide for a stationary defender.
    r_drift = a - (p_def + v_def * t0[:, None])
    dr = dp - v_def * dt[:, None]
    dr2 = dr[:, 0] * dr[:, 0] + dr[:, 1] * dr[:, 1]
    u_drift = -(r_drift[:, 0] * dr[:, 0] + r_drift[:, 1] * dr[:, 1]) / np.maximum(dr2, 1e-12)
    r_perp = a - (p_def + v_def * np.minimum(t0, consts.reaction)[:, None])
    u_perp = -(r_perp[:, 0] * dp[:, 0] + r_perp[:, 1] * dp[:, 1]) / dp2
    us = np.concatenate([u_drift, u_perp])
    idx = np.tile(np.arange(len(ks)), 2)
    inside = (us > 1e-6) & (us < 1.0 - 1e-6)
    if not inside.any():
        return None
    us, idx = us[inside], idx[inside]
    pts = a[idx] + us[:, None] * dp[idx]
    z_pts = za[idx] + us * dz[idx]
    t_pts = t0[idx] + us * dt[idx]
    who = np.full(len(us), d, int)
    heights = playable_heights(np.full(len(us), bool(dfn.is_gk[d])), in_own_box(pts[:, 0], pts[:, 1]), consts)
    ok = (z_pts <= heights) & (reach_time_pairs(dfn, who, pts, consts.reaction) <= t_pts + 1e-9)
    ok &= _can_be_at(dfn, who, pts, t_pts, consts.reaction)
    if not ok.any():
        return None
    scores = score_of_k[ks[idx]]
    best = int(np.argmax(np.where(ok, scores, -1.0)))
    return float(scores[best]), (float(pts[best, 0]), float(pts[best, 1])), float(t_pts[best])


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
    own intents (the receiver: the arrival point; a defender: of the path points up to the arrival he can physically
    reach and occupy when the ball arrives — including strictly interior points between consecutive samples for fast
    passes — the arrival point when his contest there is larger, else the one that carries most of his interception
    mass). A defender who cannot occupy any playable path point at the ball's time does not chase.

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
    n_def, n_s = len(dfn), len(samples)
    can_at = (
        _can_be_at(
            dfn, np.repeat(np.arange(n_def), n_s), np.tile(xy, (n_def, 1)), np.tile(t_ball, n_def), consts.reaction
        ).reshape(n_def, n_s)
        if n_def
        else np.zeros((0, n_s), bool)
    )
    ahead = playable & (t_def <= t_ball[None] + 1e-9) & can_at
    ahead[:, k_arr + 1 :] = False
    out = [Contest(0, receiver, (float(arr_xy[0]), float(arr_xy[1])), float(t_ball[k_arr]))]
    for d in np.flatnonzero((inter_share >= share) | (first_share >= share)):
        if first_share[d] >= inter_share[d] and ahead[d, k_arr]:
            out.append(Contest(1, int(d), (float(arr_xy[0]), float(arr_xy[1])), float(t_ball[k_arr])))
            continue
        scores = owned[d] + 1e-12 * chance[d]
        best_sample = None
        if ahead[d].any():
            k = int(np.argmax(np.where(ahead[d], scores, -1.0)))
            best_sample = (float(scores[k]), (float(xy[k, 0]), float(xy[k, 1])), float(t_ball[k]))
        seg_ks = np.flatnonzero(in_play[: k_arr + 1] & ~ahead[d, : k_arr + 1])
        best_mid = _best_between_sample_chase(dfn, int(d), xy, z, t_ball, seg_ks, scores, consts)
        pick = best_sample if (best_mid is None or (best_sample is not None and best_sample[0] >= best_mid[0])) else best_mid
        if pick is not None:
            out.append(Contest(1, int(d), pick[1], pick[2]))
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
