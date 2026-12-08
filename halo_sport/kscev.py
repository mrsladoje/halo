"""KSCEV: the physics engine that labels one football decision with ``P``, ``V``, ``C`` and ``EV`` (PRD §6.1).

Pure Python and NumPy. Coordinates in metres on a 105 x 68 pitch, attacking towards ``x = 105``; times in seconds.
Every constant lives in ``EngineConstants``; the values here are the PRD start values (DEFAULT) until the
calibration fit replaces them.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import numpy as np

if TYPE_CHECKING:
    from halo_sport.scene_future import SceneFuture

PITCH_X = 105.0
PITCH_Y = 68.0
GOAL_Y = PITCH_Y / 2
GOAL_HALF_WIDTH = 3.66
CROSSBAR = 2.44
BOX_DEPTH = 16.5
BOX_HALF_WIDTH = 20.16
GOAL_VALUE = 100.0

BALL_MASS = 0.43
BALL_RADIUS = 0.11
BALL_AREA = math.pi * BALL_RADIUS**2
# The whole ball crosses between the posts and under the bar when its centre is inside these bounds.
GOAL_INNER_HALF_WIDTH = GOAL_HALF_WIDTH - BALL_RADIUS
GOAL_INNER_HEIGHT = CROSSBAR - BALL_RADIUS
AIR_DENSITY = 1.2
GRAVITY = 9.81

DT_FLIGHT = 0.01
DT_SAMPLE = 0.05
HORIZON = 5.0
N_SAMPLES = int(round(HORIZON / DT_SAMPLE)) + 1
SAMPLE_TIMES = np.arange(N_SAMPLES) * DT_SAMPLE
# A shot path serves an aim only if it crosses the goal line within this height of the aim (m); the spread's nodes
# are solved on this angle grid (degrees).
SHOT_HEIGHT_TOLERANCE = 0.25
SHOT_NODE_ANGLES = np.arange(0.0, 45.0 + 1e-9, 0.25)

_LOGISTIC_K = math.pi / math.sqrt(3.0)
_SIM_RADIUS = 0.005
_SIM_DT = 0.05
_SIM_T_MAX = 60.0
# A player within his stopping distance plus this many seconds at his speed of the target can run through it, where
# the turning slices of the closed form err: he is stepped instead.
_SIM_HORIZON = 0.5
# Spare time on the continuous stop-and-run reach estimate before it may stand in for the reference controller: two
# controller steps. Over 1.2 million random player-target pairs the reference ran at most 0.045 s past the estimate.
REACH_BOUND_MARGIN = 2 * _SIM_DT
_NEVER = 1e6
# Prune a player where his lower-bound reach time is this many timing scales after the ball (chance < 1e-4).
_PRUNE_MARGIN = 5.5
LAUNCH_P_TIE = 0.01
# An execution node can need any launch speed up to the hardest kick (m/s): its path blends two launches of this grid,
# each integrated, so it is never a stretched or clamped copy of the chosen launch.
NODE_SPEEDS = np.arange(2.0, 36.0 + 1e-9, 1.0)


# --------------------------------------------------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class BallType:
    """One ball type: launch speed and angle ranges (start values, refit on the IDSSE ball tracks) and its spin."""

    name: str
    speeds: tuple[float, float]
    angles: tuple[float, float]
    angle_step: float
    spin_rps: float
    spin_kind: str
    control: float
    spread_scale: float
    bounce_restitution: float = 0.6
    bounce_keep: float = 0.75
    aim_is_landing: bool = False
    is_shot: bool = False


BALL_TYPES: dict[str, BallType] = {
    t.name: t
    for t in (
        BallType("ground", (8, 18), (0, 0), 1, 0.0, "none", 0.97, 1.0),
        BallType("driven", (18, 26), (3, 10), 1, 0.0, "none", 0.92, 1.2),
        BallType("lofted:chip", (10, 16), (45, 60), 3, 4.0, "back", 0.85, 1.5, 0.55, 0.65, aim_is_landing=True),
        BallType("lofted:long", (20, 28), (25, 40), 3, 4.0, "back", 0.85, 1.5, 0.55, 0.65, aim_is_landing=True),
        BallType("lofted:cross:left", (18, 25), (15, 30), 3, 3.0, "side_left", 0.85, 1.5, aim_is_landing=True),
        BallType("lofted:cross:right", (18, 25), (15, 30), 3, 3.0, "side_right", 0.85, 1.5, aim_is_landing=True),
        BallType("curved:left", (15, 25), (2, 12), 2, 5.0, "side_left", 0.92, 1.4),
        BallType("curved:right", (15, 25), (2, 12), 2, 5.0, "side_right", 0.92, 1.4),
        BallType("shot:placed", (18, 24), (2, 15), 1, 0.0, "none", 1.0, 1.0, is_shot=True),
        BallType("shot:power", (25, 32), (2, 12), 1, 0.0, "none", 1.0, 1.3, is_shot=True),
    )
}
SPIN_CAP_RPS = 5.0


@dataclass(frozen=True)
class ShotOutcomes:
    """Shares of each failure outcome per failure mode and the goal rates behind the negative costs (DEFAULT)."""

    off_target_corner: float = 0.15
    blocked_corner: float = 0.35
    blocked_to_attacker: tuple[float, float, float] = (0.20, 0.30, 0.40)
    saved_held: float = 0.45
    saved_corner: float = 0.25
    saved_to_attacker: tuple[float, float, float] = (0.05, 0.12, 0.20)
    corner_goal_rate: float = 0.03
    rebound_goal_rate: float = 0.12
    attacker_radius: float = 11.0


@dataclass(frozen=True)
class EngineConstants:
    """Every engine constant. Start values from the PRD (DEFAULT or ASSUMPTION); the calibration fit replaces them."""

    # Player kinematics (position-group defaults until the IDSSE fit gives per-player values).
    reaction: float = 0.25
    top_speed: float = 8.0
    max_acc: float = 5.0
    max_dec: float = 7.0
    speed_clamp: float = 11.5
    playable_height: float = 2.0
    # A receiver is offside only when he is this far beyond the line; tracked positions near the line carry errors.
    offside_tolerance: float = 0.0
    keeper_playable_height: float = 2.6
    timing_scale: float = 0.45
    # Ball flight.
    cd_slow: float = 0.45
    cd_fast: float = 0.25
    cd_switch_speed: float = 12.0
    cd_switch_width: float = 1.0
    mu_roll: float = 0.06
    # Execution error.
    spread_base: float = 0.3
    spread_per_metre: float = 0.04
    # Shots have their own spread over the goal mouth, fitted on the calibration shots.
    shot_spread_base: float = 0.3
    shot_spread_per_metre: float = 0.04
    spread_speed_gain: float = 1.0
    pressure_radius: float = 3.0
    pressure_scale: float = 1.3
    # Control.
    control_speed_free: float = 12.0
    control_speed_loss: float = 0.04
    control_height_free: float = 1.0
    control_height_loss: float = 0.08
    control_bounce_factor: float = 0.92
    control_runner_free: float = 5.0
    control_runner_loss: float = 0.02
    control_floor: float = 0.3
    # Shots: blocks and saves.
    block_reach: float = 0.9
    block_body: float = 0.35
    block_body_chance: float = 0.95
    block_reaction: float = 0.15
    block_lunge_speed: float = 3.0
    block_timing_scale: float = 0.10
    keeper_reaction: float = 0.2
    keeper_step: float = 0.5
    keeper_step_time: float = 0.25
    keeper_dive_reach: float = 2.75
    keeper_dive_time: float = 0.55
    keeper_beyond_speed: float = 1.0
    keeper_reach_height: float = 2.6
    keeper_timing_scale: float = 0.08
    # Value and cost.
    beta_v: float = 0.25
    beta_c: float = 0.25
    value_cap: float = 95.0
    # The receiver's first touch: with a predicted scene, DefendersBeaten counts defenders who cannot get goal-side
    # within this time from where they are at the arrival (DEFAULT).
    touch_time: float = 0.4
    # Goal-side region of DefendersBeaten: the triangle from the point to the two posts, widened by this much on each
    # side (DEFAULT).
    goal_side_margin: float = 4.0
    # Beta calibration of a pass P (Kull et al. 2017): sigmoid(c + a ln p - b ln(1 - p)), fitted on the calibration
    # passes. (1, 1, 0) is the identity.
    pass_p_map: tuple[float, float, float] = (1.0, 1.0, 0.0)
    # The same map for a shot P, fitted on the calibration shots, with a distance term: the logit of the mapped P
    # moves by ``shot_p_distance`` per metre from the ball to the goal centre (0 is no distance term).
    shot_p_map: tuple[float, float, float] = (1.0, 1.0, 0.0)
    shot_p_distance: float = 0.0
    # Selection correction of the mapped shot P (``selection_factor``): the map is fitted on shots players chose to
    # take, so a shot at any decision moment gets ``P q / Phi(sigma + Phi^-1(q))``, with ``q = sigmoid(a + b d)`` the
    # real shot share of kick moments at distance ``d`` (``shot_select_logit``) and ``sigma`` the SD of the shot
    # quality the engine does not see (``shot_select_sigma``; 0 is no correction).
    shot_select_logit: tuple[float, float] = (0.0, 0.0)
    shot_select_sigma: float = 0.0
    recover_window: float = 3.0
    shot_outcomes: ShotOutcomes = field(default_factory=ShotOutcomes)


def fitted_constants(fitted: dict) -> EngineConstants:
    """``EngineConstants`` with the values of ``halo_sport/fitted/constants.json`` (already parsed): the pass fit, the
    shot fit under ``shot`` and the shot selection correction under ``shot_selection`` when they are there."""
    return EngineConstants(
        reaction=fitted["reaction"],
        timing_scale=fitted["timing_scale"],
        offside_tolerance=fitted["offside_tolerance"],
        pass_p_map=tuple(fitted["pass_p_map"]),
        **{k: tuple(v) if isinstance(v, list) else v for k, v in fitted.get("shot", {}).items()},
        **{k: tuple(v) if isinstance(v, list) else v for k, v in fitted.get("shot_selection", {}).items()},
    )


FITTED_CONSTANTS = Path(__file__).parent / "fitted" / "constants.json"


def load_fitted_constants(path: Path = FITTED_CONSTANTS) -> EngineConstants:
    """The fitted ``EngineConstants`` from ``halo_sport/fitted/constants.json``. Labels must use these, not the start
    values of ``EngineConstants()``."""
    return fitted_constants(json.loads(Path(path).read_text()))


# --------------------------------------------------------------------------------------------------------------------
# Expected threat grid and the defence-shape normalizers
# --------------------------------------------------------------------------------------------------------------------

XT_SHAPE = (12, 8)


XT_GRID_FILE = Path(__file__).parent / "fitted" / "xt_grid.json"


@cache
def _fitted_xt_values() -> tuple[float, ...]:
    data = json.loads(XT_GRID_FILE.read_text())
    grid = np.asarray(data["xt"], float)
    if grid.shape != XT_SHAPE:
        raise ValueError(
            f"{XT_GRID_FILE.name} holds a {grid.shape} grid, expected {XT_SHAPE}; rerun halo_sport/offline/fit_xt_wyscout.py"
        )
    return tuple(grid.ravel())


def fitted_xt_grid() -> np.ndarray:
    """The xT grid (12 x 8, attacking +x) of PRD §6.1: fitted with socceraction ``ExpectedThreat`` on the Wyscout
    open events of the five 2017/18 leagues (World Cup 2018 and Euro 2016 excluded), pooled with its left-right
    reflection (``halo_sport/offline/fit_xt_wyscout.py``; the file names its sources and their SHA-256)."""
    return np.array(_fitted_xt_values()).reshape(XT_SHAPE)


SCENE_FEATURES = (
    "db",
    "def_goal_side",
    "nearest_def",
    "closing_speed",
    "space_5m",
    "space_10m",
    "att_ahead",
    "def_bypassed",
    "receiver_to_goal",
    "line_height",
    "def_depth",
    "def_width",
)
POINT_FEATURES = ("goal_distance", "goal_angle")


@dataclass(frozen=True)
class ValueModel:
    """xT grid and the per-cell normalizers: ``Z_v`` of ``PC_att exp(beta_v DefendersBeaten)`` and ``Z_c`` of
    ``exp(beta_c DefendersOutOfPosition)`` (``fit_cell_normalizer``)."""

    xt: np.ndarray = field(default_factory=fitted_xt_grid)
    z_v: np.ndarray = field(default_factory=lambda: np.full(XT_SHAPE, 2.34))
    z_c: np.ndarray = field(default_factory=lambda: np.full(XT_SHAPE, 2.34))


def xt_cell(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Grid indices of points (attacking +x), clipped to the pitch."""
    ix = np.clip((np.asarray(x) / PITCH_X * XT_SHAPE[0]).astype(int), 0, XT_SHAPE[0] - 1)
    iy = np.clip((np.asarray(y) / PITCH_Y * XT_SHAPE[1]).astype(int), 0, XT_SHAPE[1] - 1)
    return ix, iy


def xt_at(grid: np.ndarray, x, y) -> np.ndarray:
    ix, iy = xt_cell(x, y)
    return grid[ix, iy]


def xt_opp_at(grid: np.ndarray, x, y) -> np.ndarray:
    """The opponent's xT at our coordinates: the same grid seen from their side."""
    return xt_at(grid, PITCH_X - np.asarray(x), PITCH_Y - np.asarray(y))


def fit_cell_normalizer(x, y, counts, beta: float, min_count: int = 30, weight=None) -> np.ndarray:
    """``Z(cell)`` = mean of ``weight * exp(beta * count)`` over the events in each xT cell (``weight`` 1 when not
    given); sparse cells use the global mean.

    Dividing by this keeps the mean of the term at exactly 1 in each cell that has its own value. ``Z_v`` takes
    ``PC_att`` as the weight (``V = 100 xT PC_att exp(beta_v DefendersBeaten) / Z_v``), so an average completed pass
    into a cell keeps that cell's xT value; ``Z_c`` takes none.
    """
    ix, iy = xt_cell(np.asarray(x, float), np.asarray(y, float))
    term = np.exp(beta * np.asarray(counts, float))
    if weight is not None:
        term = term * np.asarray(weight, float)
    total = np.zeros(XT_SHAPE)
    n = np.zeros(XT_SHAPE)
    np.add.at(total, (ix, iy), term)
    np.add.at(n, (ix, iy), 1)
    out = np.full(XT_SHAPE, term.mean())
    dense = n >= min_count
    out[dense] = total[dense] / n[dense]
    return out


# --------------------------------------------------------------------------------------------------------------------
# Scene
# --------------------------------------------------------------------------------------------------------------------


@dataclass
class Team:
    """Positions ``(n, 2)``, velocities ``(n, 2)``, per-player kinematics ``(n,)`` and the goalkeeper mask."""

    pos: np.ndarray
    vel: np.ndarray
    top_speed: np.ndarray
    max_acc: np.ndarray
    max_dec: np.ndarray
    is_gk: np.ndarray

    @classmethod
    def build(cls, pos, vel=None, *, gk: int | None = None, consts: EngineConstants | None = None) -> Team:
        """A team with the default kinematics; velocities are clamped to the speed clamp."""
        consts = consts or EngineConstants()
        pos = np.asarray(pos, float).reshape(-1, 2)
        vel = np.zeros_like(pos) if vel is None else np.asarray(vel, float).reshape(-1, 2)
        speed = np.linalg.norm(vel, axis=1, keepdims=True)
        vel = np.where(speed > consts.speed_clamp, vel * consts.speed_clamp / np.maximum(speed, 1e-9), vel)
        n = len(pos)
        is_gk = np.zeros(n, bool)
        if gk is not None:
            is_gk[gk] = True
        return cls(
            pos,
            vel,
            np.full(n, consts.top_speed),
            np.full(n, consts.max_acc),
            np.full(n, consts.max_dec),
            is_gk,
        )

    def __len__(self) -> int:
        return len(self.pos)

    def __add__(self, other: Team) -> Team:
        """Both teams' players in one, ``self`` first: one batched reach-time call covers them."""
        return Team(*(np.concatenate([getattr(self, f), getattr(other, f)]) for f in Team.__dataclass_fields__))


def check_finite_scene(scene: Scene) -> None:
    """Raise ``ValueError`` when a position, velocity or kinematic limit of the scene is NaN or infinite, or the
    offside line is NaN (``math.inf`` switches offside off)."""
    for name, team in (("attacker", scene.attackers), ("defender", scene.defenders)):
        for f in ("pos", "vel", "top_speed", "max_acc", "max_dec"):
            arr = getattr(team, f)
            if not np.isfinite(arr).all():
                bad = np.flatnonzero(~np.isfinite(arr.reshape(len(team), -1)).all(axis=1))
                raise ValueError(f"{name} {bad.tolist()} has a nonfinite {f}")
    if scene.offside_line is not None and math.isnan(scene.offside_line):
        raise ValueError("the offside line is NaN")


@dataclass
class Scene:
    """One decision moment: ``attackers[passer]`` has the ball at its feet. ``offside_line`` fixes the offside line
    (a scene whose defenders were moved after the release keeps the release's line); ``None`` reads it from the
    defenders."""

    attackers: Team
    defenders: Team
    passer: int
    offside_line: float | None = None

    @property
    def ball(self) -> np.ndarray:
        return self.attackers.pos[self.passer]


@dataclass(frozen=True)
class Option:
    """An aim point plus a ball type. For a shot the aim is a point in the goal mouth ``(y, z)`` or ``None``."""

    ball_type: str
    aim: tuple[float, float] | None = None


@dataclass(frozen=True)
class OptionLabel:
    """Engine labels of one option; ``launch`` is ``(speed, angle)`` of the chosen launch values. A shot's
    ``spread_off_target`` is the share of its execution spread outside the goal mouth, touched or not; its
    ``fail_modes["off_target"]`` is only the miss nobody touches."""

    p: float
    v: float
    c: float
    ev: float
    is_shot: bool
    feasible: bool = True
    receiver: int | None = None
    arrival: tuple[float, float] | None = None
    arrival_time: float | None = None
    offside: bool = False
    launch: tuple[float, float] | None = None
    fail_modes: dict[str, float] | None = None
    spread_off_target: float | None = None


# --------------------------------------------------------------------------------------------------------------------
# Player kinematics
# --------------------------------------------------------------------------------------------------------------------


def _logistic(dt: np.ndarray, scale: float) -> np.ndarray:
    """``1 / (1 + exp(-pi / sqrt(3) * dt / scale))``: the arrival chance for a time margin ``dt``."""
    return 0.5 + 0.5 * np.tanh((0.5 * _LOGISTIC_K / scale) * dt)


def _norm(x: np.ndarray) -> np.ndarray:
    """Length of 2-vectors along the last axis."""
    return np.sqrt(x[..., 0] * x[..., 0] + x[..., 1] * x[..., 1])


def _simulate_steps_scalar(
    here: np.ndarray, v: np.ndarray, target: np.ndarray, top_speed: np.ndarray, max_acc: np.ndarray,
    max_dec: np.ndarray, dt: float, radius: float, t_max: float, handoff: float | None,
    t_cap: np.ndarray | None = None, t0: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Scalar fast path of ``simulate_steps`` for small batches (avoids NumPy per-step dispatch overhead)."""
    n = len(here)
    out = np.full(n, np.inf)
    left_at = np.full(n, np.nan)
    h_out = here.copy()
    v_out = v.copy()
    r2 = radius * radius
    sqrt = math.sqrt
    has_cap = t_cap is not None
    for i in range(n):
        px = float(here[i, 0])
        py = float(here[i, 1])
        vx = float(v[i, 0])
        vy = float(v[i, 1])
        tx = float(target[i, 0])
        ty = float(target[i, 1])
        top = float(top_speed[i])
        acc = float(max_acc[i])
        dec = float(max_dec[i])
        lim = t_max
        if has_cap:
            ci = float(t_cap[i])
            if ci < lim:
                lim = ci
        dec_dt = dec * dt
        acc_dt = acc * dt
        two_dec = 2.0 * dec
        t = t0
        while t < lim:
            dx = tx - px
            dy = ty - py
            dist2 = dx * dx + dy * dy
            if dist2 <= r2:
                out[i] = t
                break
            if handoff is not None and t > 0.0:
                sp2 = vx * vx + vy * vy
                sp = sqrt(sp2)
                thr = sp2 / two_dec + sp * handoff
                if thr * thr < dist2:
                    out[i] = math.nan
                    left_at[i] = t
                    break
            inv_d = 1.0 / sqrt(dist2)
            ux = dx * inv_d
            uy = dy * inv_d
            good = vx * ux + vy * uy
            if good < 0.0:
                good = 0.0
            bx = vx - good * ux
            by = vy - good * uy
            bad2 = bx * bx + by * by
            if bad2 > 1e-18:
                bs = sqrt(bad2)
                cut = dec_dt if dec_dt < bs else bs
                s = cut / (bs if bs > 1e-12 else 1e-12)
                vx -= bx * s
                vy -= by * s
            else:
                run = (good if good < top else top) + acc_dt
                if run > top:
                    run = top
                vx = ux * run
                vy = uy * run
            mx = vx * dt
            my = vy * dt
            m2 = mx * mx + my * my
            frac = (dx * mx + dy * my) / (m2 if m2 > 1e-24 else 1e-24)
            if frac < 0.0:
                frac = 0.0
            elif frac > 1.0:
                frac = 1.0
            ex = dx - mx * frac
            ey = dy - my * frac
            px += mx
            py += my
            if ex * ex + ey * ey <= r2:
                out[i] = t + frac * dt
                break
            t += dt
        h_out[i, 0] = px
        h_out[i, 1] = py
        v_out[i, 0] = vx
        v_out[i, 1] = vy
    return out, h_out, v_out, left_at


def simulate_steps(
    here, v, target, top_speed, max_acc, max_dec, dt: float, radius: float, t_max: float, handoff: float | None = None,
    t_cap: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Step the kinematic model for a batch of players (per-row limits): each one's time to come within ``radius`` of
    its target, and the position, velocity and time of the rows handed off.

    Each step brakes the velocity component that does not point at the target (at most ``max_dec``); once none is
    left it accelerates towards the target (at most ``max_acc``) up to ``top_speed``. Contact is checked along the
    whole step, so a player who runs through the target while braking reaches it. With ``handoff``, a row that can
    stop short of its target (stopping distance plus ``handoff`` seconds at its speed) leaves with time ``nan``.
    """
    here = np.array(here, float)
    v = np.array(v, float)
    n = len(here)
    if n == 0:
        return np.empty(0, float), here, v, np.empty(0, float)
    target = np.broadcast_to(np.asarray(target, float), here.shape)
    top = np.broadcast_to(np.asarray(top_speed, float), (n,))
    acc = np.broadcast_to(np.asarray(max_acc, float), (n,))
    dec = np.broadcast_to(np.asarray(max_dec, float), (n,))
    if n <= 64:
        return _simulate_steps_scalar(here, v, target, top, acc, dec, dt, radius, t_max, handoff, t_cap)
    out = np.full(n, np.inf)
    left_at = np.full(n, np.nan)
    active = np.arange(n)
    px, py = here[:, 0].copy(), here[:, 1].copy()
    vx, vy = v[:, 0].copy(), v[:, 1].copy()
    tx, ty = target[:, 0].copy(), target[:, 1].copy()
    top, acc, dec = top.copy(), acc.copy(), dec.copy()
    cap = None if t_cap is None else np.asarray(t_cap, float).copy()
    r2 = radius * radius
    t = 0.0
    while len(active) and t < t_max:
        # Once the active set shrinks to <= 64 stragglers, finish in the fast scalar loop!
        if len(active) <= 64:
            s_out, s_h, s_v, s_left = _simulate_steps_scalar(
                np.column_stack([px, py]),
                np.column_stack([vx, vy]),
                np.column_stack([tx, ty]),
                top,
                acc,
                dec,
                dt,
                radius,
                t_max,
                handoff,
                cap,
                t0=t,
            )
            fin = np.isfinite(s_out)
            if fin.any():
                out[active[fin]] = s_out[fin]
            hl = np.isnan(s_out)
            if hl.any():
                out[active[hl]] = np.nan
                left_at[active[hl]] = s_left[hl]
            here[active] = s_h
            v[active] = s_v
            return out, here, v, left_at
        if cap is not None:
            expired = t >= cap
            if expired.any():
                if expired.all():
                    here[active, 0] = px
                    here[active, 1] = py
                    v[active, 0] = vx
                    v[active, 1] = vy
                    return out, here, v, left_at
                keep = ~expired
                active = active[keep]
                px, py = px[keep], py[keep]
                vx, vy = vx[keep], vy[keep]
                tx, ty = tx[keep], ty[keep]
                top, acc, dec, cap = top[keep], acc[keep], dec[keep], cap[keep]
        dx = tx - px
        dy = ty - py
        dist2 = dx * dx + dy * dy
        stop = dist2 <= r2
        if stop.any():
            out[active[stop]] = t
        if handoff is not None and t > 0.0:
            speed2 = vx * vx + vy * vy
            speed = np.sqrt(speed2)
            thresh = speed2 / (2.0 * dec) + speed * handoff
            leave = (~stop) & (thresh * thresh < dist2)
            if leave.any():
                gone_l = active[leave]
                out[gone_l] = np.nan
                left_at[gone_l] = t
                stop = stop | leave
        if stop.any():
            gone = active[stop]
            here[gone, 0] = px[stop]
            here[gone, 1] = py[stop]
            v[gone, 0] = vx[stop]
            v[gone, 1] = vy[stop]
            if stop.all():
                return out, here, v, left_at
            keep = ~stop
            active = active[keep]
            px = px[keep]
            py = py[keep]
            vx = vx[keep]
            vy = vy[keep]
            tx = tx[keep]
            ty = ty[keep]
            top = top[keep]
            acc = acc[keep]
            dec = dec[keep]
            if cap is not None:
                cap = cap[keep]
            dx = dx[keep]
            dy = dy[keep]
            dist2 = dist2[keep]
        inv_dist = 1.0 / np.sqrt(dist2)
        ux = dx * inv_dist
        uy = dy * inv_dist
        good = np.maximum(vx * ux + vy * uy, 0.0)
        bx = vx - good * ux
        by = vy - good * uy
        bad2 = bx * bx + by * by
        braking = bad2 > 1e-18
        if braking.any():
            bad_speed = np.sqrt(bad2)
            cut = np.minimum(bad_speed, dec * dt)
            scale = cut / np.maximum(bad_speed, 1e-12)
            if braking.all():
                vx = vx - bx * scale
                vy = vy - by * scale
            else:
                run = np.minimum(top, np.minimum(good, top) + acc * dt)
                vx = np.where(braking, vx - bx * scale, ux * run)
                vy = np.where(braking, vy - by * scale, uy * run)
        else:
            run = np.minimum(top, np.minimum(good, top) + acc * dt)
            vx = ux * run
            vy = uy * run
        mx = vx * dt
        my = vy * dt
        m2 = mx * mx + my * my
        frac = np.minimum(np.maximum((dx * mx + dy * my) / np.maximum(m2, 1e-24), 0.0), 1.0)
        ex = dx - mx * frac
        ey = dy - my * frac
        arrive = (ex * ex + ey * ey) <= r2
        px = px + mx
        py = py + my
        if arrive.any():
            gone = active[arrive]
            out[gone] = t + frac[arrive] * dt
            here[gone, 0] = px[arrive]
            here[gone, 1] = py[arrive]
            v[gone, 0] = vx[arrive]
            v[gone, 1] = vy[arrive]
            if arrive.all():
                return out, here, v, left_at
            keep = ~arrive
            active = active[keep]
            px = px[keep]
            py = py[keep]
            vx = vx[keep]
            vy = vy[keep]
            tx = tx[keep]
            ty = ty[keep]
            top = top[keep]
            acc = acc[keep]
            dec = dec[keep]
            if cap is not None:
                cap = cap[keep]
        t += dt
    if len(active):
        here[active, 0] = px
        here[active, 1] = py
        v[active, 0] = vx
        v[active, 1] = vy
    return out, here, v, left_at


_TURN_SLICE = 0.15
_FAR_DRIFT = 0.1
_TURN_ROUNDS = 12


def reach_time(team: Team, points: np.ndarray, reaction: float) -> np.ndarray:
    """Time for each player to reach each point: ``(n_players, *points.shape[:-1])`` (see ``reach_time_pairs``)."""
    pts = np.asarray(points, float)
    shape = pts.shape[:-1]
    flat = pts.reshape(-1, 2)
    who = np.repeat(np.arange(len(team)), len(flat))
    targets = np.tile(flat, (len(team), 1))
    return reach_time_pairs(team, who, targets, reaction).reshape((len(team),) + shape)


def _closed_form_reach_scalar_dxy(dx, dy, vx, vy, vmax, acc, dec, start) -> np.ndarray:
    """Scalar fast path of 3-scalar rotationally-invariant ``_closed_form_reach`` (bit-identical to vector path)."""
    n = len(dx)
    out = np.empty(n, float)
    is_scalar_start = np.ndim(start) == 0
    s_val = float(start) if is_scalar_start else 0.0
    is_scalar_kin = np.ndim(vmax) == 0
    vm_s = float(vmax) if is_scalar_kin else 0.0
    a_s = float(acc) if is_scalar_kin else 0.0
    d_s = float(dec) if is_scalar_kin else 0.0
    sqrt = math.sqrt
    for i in range(n):
        dxi = float(dx[i])
        dyi = float(dy[i])
        vxi = float(vx[i])
        vyi = float(vy[i])
        if is_scalar_kin:
            vm, a, d = vm_s, a_s, d_s
        else:
            vm = float(vmax[i])
            a = float(acc[i])
            d = float(dec[i])
        el = s_val if is_scalar_start else float(start[i])
        dist = sqrt(dxi * dxi + dyi * dyi)
        inv = 1.0 / (dist if dist > 1e-9 else 1e-9)
        ux = dxi * inv
        uy = dyi * inv
        v_par = vxi * ux + vyi * uy
        v_perp = abs(vxi * uy - vyi * ux)
        good = v_par if v_par > 0.0 else 0.0
        b_par = v_par if v_par < 0.0 else 0.0
        bad = sqrt(b_par * b_par + v_perp * v_perp)
        for _ in range(_TURN_ROUNDS):
            if bad <= 1e-6:
                break
            full = bad / d
            if (good + 0.5 * bad) * full <= _FAR_DRIFT * dist:
                tb = full
            else:
                tb = full if full < _TURN_SLICE else _TURN_SLICE
            kept = 1.0 - tb * d / bad
            side = 0.5 * (1.0 + kept) * tb
            d_par = dist - (good * tb + side * b_par)
            d_perp = -side * v_perp
            dist = sqrt(d_par * d_par + d_perp * d_perp)
            inv_n = 1.0 / (dist if dist > 1e-9 else 1e-9)
            nvp = good + kept * b_par
            nvq = kept * v_perp
            v_par = (nvp * d_par + nvq * d_perp) * inv_n
            v_perp = abs(nvq * d_par - nvp * d_perp) * inv_n
            el += tb
            good = v_par if v_par > 0.0 else 0.0
            b_par = v_par if v_par < 0.0 else 0.0
            bad = sqrt(b_par * b_par + v_perp * v_perp)
        s0 = good if good < vm else vm
        d_acc = (vm * vm - s0 * s0) / (2.0 * a)
        if dist <= d_acc:
            out[i] = el + (-s0 + sqrt(s0 * s0 + 2.0 * a * dist)) / a
        else:
            out[i] = el + ((vm - s0) / a + (dist - d_acc) / vm)
    return out


def _closed_form_reach_dxy(dx, dy, vx, vy, vmax, acc, dec, start) -> np.ndarray:
    """3-scalar rotationally-invariant turning slices + straight run from precomputed ``dx, dy, vx, vy``."""
    n = len(dx)
    if n == 0:
        return np.empty(0, float)
    if n <= 32:
        return _closed_form_reach_scalar_dxy(dx, dy, vx, vy, vmax, acc, dec, start)
    scalar_kin = np.ndim(vmax) == 0
    dist = np.sqrt(dx * dx + dy * dy)
    inv = 1.0 / np.maximum(dist, 1e-9)
    ux = dx * inv
    uy = dy * inv
    v_par = vx * ux + vy * uy
    v_perp = np.abs(vx * uy - vy * ux)
    good = np.maximum(v_par, 0.0)
    b_par = np.minimum(v_par, 0.0)
    bad = np.sqrt(b_par * b_par + v_perp * v_perp)
    turn0 = bad > 1e-6

    if not turn0.any():
        s0 = np.minimum(good, vmax)
        t_acc = (vmax - s0) / acc
        d_acc = (vmax * vmax - s0 * s0) / (2.0 * acc)
        t_short = (-s0 + np.sqrt(s0 * s0 + 2.0 * acc * dist)) / acc
        t_long = t_acc + (dist - d_acc) / vmax
        return np.asarray(start, float) + np.where(dist <= d_acc, t_short, t_long)

    el = np.broadcast_to(np.asarray(start, float), (n,)).copy()
    # Round 0 in-place in 3 scalars (dist, v_par, v_perp) — zero 2D vector arrays!
    full = bad / dec
    far = (good + 0.5 * bad) * full <= _FAR_DRIFT * dist
    tb = np.where(turn0, np.where(far, full, np.minimum(full, _TURN_SLICE)), 0.0)
    safe_b = np.where(turn0, bad, 1.0)
    kept = np.where(turn0, 1.0 - tb * dec / safe_b, 0.0)
    side = 0.5 * (1.0 + kept) * tb
    d_par = dist - (good * tb + side * b_par)
    d_perp = -side * v_perp
    nd = np.sqrt(d_par * d_par + d_perp * d_perp)
    inv_n = 1.0 / np.maximum(nd, 1e-9)
    nvp = good + kept * b_par
    nvq = kept * v_perp
    vp2 = (nvp * d_par + nvq * d_perp) * inv_n
    vq2 = np.abs(nvq * d_par - nvp * d_perp) * inv_n
    dist = np.where(turn0, nd, dist)
    v_par = np.where(turn0, vp2, v_par)
    v_perp = np.where(turn0, vq2, v_perp)
    el += tb
    good = np.maximum(v_par, 0.0)
    b_par = np.minimum(v_par, 0.0)
    bad = np.sqrt(b_par * b_par + v_perp * v_perp)

    need1 = turn0 & (bad > 1e-6)
    if need1.any():
        active = np.flatnonzero(need1)
        da = dist[active]
        ga = good[active]
        bpa = b_par[active]
        vqa = v_perp[active]
        ba = bad[active]
        ea = el[active]
        d = dec if scalar_kin else dec[active]
        for _ in range(1, _TURN_ROUNDS):
            full = ba / d
            far = (ga + 0.5 * ba) * full <= _FAR_DRIFT * da
            tb = np.where(far, full, np.minimum(full, _TURN_SLICE))
            kept = 1.0 - tb * d / ba
            side = 0.5 * (1.0 + kept) * tb
            d_par = da - (ga * tb + side * bpa)
            d_perp = -side * vqa
            nd = np.sqrt(d_par * d_par + d_perp * d_perp)
            inv_n = 1.0 / np.maximum(nd, 1e-9)
            nvp = ga + kept * bpa
            nvq = kept * vqa
            vp2 = (nvp * d_par + nvq * d_perp) * inv_n
            vq2 = np.abs(nvq * d_par - nvp * d_perp) * inv_n
            da = nd
            ea += tb
            ga = np.maximum(vp2, 0.0)
            bpa = np.minimum(vp2, 0.0)
            vqa = vq2
            ba = np.sqrt(bpa * bpa + vqa * vqa)
            still = ba > 1e-6
            if not still.all():
                done = ~still
                rows = active[done]
                dist[rows] = da[done]
                good[rows] = ga[done]
                el[rows] = ea[done]
                if not still.any():
                    active = active[:0]
                    break
                active = active[still]
                da = da[still]
                ga = ga[still]
                bpa = bpa[still]
                vqa = vqa[still]
                ba = ba[still]
                ea = ea[still]
                if not scalar_kin:
                    d = d[still]
        if len(active):
            dist[active] = da
            good[active] = ga
            el[active] = ea

    s0 = np.minimum(good, vmax)
    t_acc = (vmax - s0) / acc
    d_acc = (vmax * vmax - s0 * s0) / (2.0 * acc)
    t_short = (-s0 + np.sqrt(s0 * s0 + 2.0 * acc * dist)) / acc
    t_long = t_acc + (dist - d_acc) / vmax
    return el + np.where(dist <= d_acc, t_short, t_long)


def _closed_form_reach(goal, here, v, vmax, acc, dec, start) -> np.ndarray:
    """The turning slices, then the straight run, of ``reach_time_pairs`` for rows whose clock reads ``start``."""
    return _closed_form_reach_dxy(
        goal[:, 0] - here[:, 0], goal[:, 1] - here[:, 1], v[:, 0], v[:, 1], vmax, acc, dec, start
    )


def _reach_one_capped(
    hx: float, hy: float, vx: float, vy: float, vm: float, a: float, d: float,
    gx: float, gy: float, reaction: float, t_limit: float,
) -> bool:
    """Exact scalar predicate ``reach_time <= t_limit`` for one player-target pair, aborting ``simulate_steps``
    early as soon as ``t > t_limit - reaction``."""
    sqrt = math.sqrt
    lim = t_limit - reaction
    if lim < 0.0:
        return False
    dx = gx - hx
    dy = gy - hy
    dist2 = dx * dx + dy * dy
    r2 = _SIM_RADIUS * _SIM_RADIUS
    sp2 = vx * vx + vy * vy
    sp = sqrt(sp2)
    dist = sqrt(dist2)
    fastest = vm if vm > sp else sp
    if dist - _SIM_RADIUS > fastest * lim:
        return False
    # The continuous stop-and-run time is no bound for the discrete controller by itself (it ran up to 0.045 s
    # short); accept on it only with REACH_BOUND_MARGIN to spare, and run the reference steps otherwise.
    d_ub = dist + sp2 / d
    d_acc_0 = vm * vm / (2.0 * a)
    t_run = sqrt(2.0 * d_ub / a) if d_ub <= d_acc_0 else vm / a + (d_ub - d_acc_0) / vm
    if 2.0 * sp / d + t_run + REACH_BOUND_MARGIN <= lim:
        return True
    thr = sp2 / (2.0 * d) + sp * _SIM_HORIZON
    el = reaction
    if thr * thr >= dist2:
        dec_dt = d * _SIM_DT
        acc_dt = a * _SIM_DT
        inv_2dec = 0.5 / d
        t = 0.0
        handed_off = False
        while t <= lim + 1e-12:
            dx = gx - hx
            dy = gy - hy
            dist2 = dx * dx + dy * dy
            if dist2 <= r2:
                return (reaction + t) <= t_limit
            if t > 0.0:
                sp2 = vx * vx + vy * vy
                sp = sqrt(sp2)
                thr = sp2 * inv_2dec + sp * _SIM_HORIZON
                if thr * thr < dist2:
                    el = reaction + t
                    handed_off = True
                    break
            inv_d = 1.0 / sqrt(dist2)
            ux = dx * inv_d
            uy = dy * inv_d
            good = vx * ux + vy * uy
            if good < 0.0:
                good = 0.0
            bx = vx - good * ux
            by = vy - good * uy
            bad2 = bx * bx + by * by
            if bad2 > 1e-18:
                bs = sqrt(bad2)
                cut = dec_dt if dec_dt < bs else bs
                s = cut / (bs if bs > 1e-12 else 1e-12)
                vx -= bx * s
                vy -= by * s
            else:
                run = (good if good < vm else vm) + acc_dt
                if run > vm:
                    run = vm
                vx = ux * run
                vy = uy * run
            mx = vx * _SIM_DT
            my = vy * _SIM_DT
            m2 = mx * mx + my * my
            frac = (dx * mx + dy * my) / (m2 if m2 > 1e-24 else 1e-24)
            if frac < 0.0:
                frac = 0.0
            elif frac > 1.0:
                frac = 1.0
            ex = dx - mx * frac
            ey = dy - my * frac
            hx += mx
            hy += my
            if ex * ex + ey * ey <= r2:
                return (reaction + t + frac * _SIM_DT) <= t_limit
            t += _SIM_DT
        if not handed_off:
            return False
    # 3-scalar rotationally-invariant closed-form turning slices + straight run
    dx = gx - hx
    dy = gy - hy
    dist = sqrt(dx * dx + dy * dy)
    inv = 1.0 / (dist if dist > 1e-9 else 1e-9)
    ux = dx * inv
    uy = dy * inv
    v_par = vx * ux + vy * uy
    v_perp = abs(vx * uy - vy * ux)
    good = v_par if v_par > 0.0 else 0.0
    b_par = v_par if v_par < 0.0 else 0.0
    bad = sqrt(b_par * b_par + v_perp * v_perp)
    for _ in range(_TURN_ROUNDS):
        if bad <= 1e-6:
            break
        full = bad / d
        if (good + 0.5 * bad) * full <= _FAR_DRIFT * dist:
            tb = full
        else:
            tb = full if full < _TURN_SLICE else _TURN_SLICE
        kept = 1.0 - tb * d / bad
        side = 0.5 * (1.0 + kept) * tb
        d_par = dist - (good * tb + side * b_par)
        d_perp = -side * v_perp
        dist = sqrt(d_par * d_par + d_perp * d_perp)
        inv_n = 1.0 / (dist if dist > 1e-9 else 1e-9)
        nvp = good + kept * b_par
        nvq = kept * v_perp
        v_par = (nvp * d_par + nvq * d_perp) * inv_n
        v_perp = abs(nvq * d_par - nvp * d_perp) * inv_n
        el += tb
        if el > t_limit:
            return False
        good = v_par if v_par > 0.0 else 0.0
        b_par = v_par if v_par < 0.0 else 0.0
        bad = sqrt(b_par * b_par + v_perp * v_perp)
    s0 = good if good < vm else vm
    d_acc = (vm * vm - s0 * s0) / (2.0 * a)
    if dist <= d_acc:
        return (el + (-s0 + sqrt(s0 * s0 + 2.0 * a * dist)) / a) <= t_limit
    return (el + ((vm - s0) / a + (dist - d_acc) / vm)) <= t_limit


def reach_time_pairs(
    team: Team, who: np.ndarray, targets: np.ndarray, reaction: float, t_cap: np.ndarray | None = None
) -> np.ndarray:
    """Time for player ``who[i]`` to reach ``targets[i]``.

    After ``reaction`` the player has drifted with his velocity. He then brakes the velocity component that does not
    point at the target (at most ``max_dec``) while keeping the part that does, in slices of ``_TURN_SLICE`` seconds
    that aim again at the target after each slice (the drift can carry him past it). Last he accelerates towards the
    point with ``max_acc`` up to ``top_speed``. A player who can run through the target before he stops
    (``_SIM_HORIZON``) is stepped by ``simulate_steps``, which checks contact along every step; the rest use the
    closed form, and ``tests/cpu/test_kscev.py`` bounds both against ``simulate_reach_time``.
    """
    goal = np.asarray(targets, float)
    n = len(goal)
    if n == 0:
        return np.empty(0, float)
    # Precompute per-player start & near threshold ONCE on len(team) (~22) instead of n (~200k)!
    p_vel = team.vel
    p_here = team.pos if reaction == 0.0 else team.pos + p_vel * reaction
    p_sp2 = p_vel[:, 0] * p_vel[:, 0] + p_vel[:, 1] * p_vel[:, 1]
    p_thr = p_sp2 / (2.0 * team.max_dec) + np.sqrt(p_sp2) * _SIM_HORIZON
    p_thr2 = p_thr * p_thr
    same_kin = (
        len(team) > 0
        and bool((team.top_speed == team.top_speed[0]).all())
        and bool((team.max_acc == team.max_acc[0]).all())
        and bool((team.max_dec == team.max_dec[0]).all())
    )
    vm0 = float(team.top_speed[0]) if same_kin else 0.0
    a0 = float(team.max_acc[0]) if same_kin else 0.0
    d0 = float(team.max_dec[0]) if same_kin else 0.0

    dx = goal[:, 0] - p_here[who, 0]
    dy = goal[:, 1] - p_here[who, 1]
    near = p_thr2[who] >= dx * dx + dy * dy
    if not near.any():
        if same_kin:
            return _closed_form_reach_dxy(dx, dy, p_vel[who, 0], p_vel[who, 1], vm0, a0, d0, reaction)
        return _closed_form_reach_dxy(
            dx, dy, p_vel[who, 0], p_vel[who, 1], team.top_speed[who], team.max_acc[who], team.max_dec[who], reaction
        )
    rows = np.flatnonzero(near)
    w_near = who[rows]
    sim_cap = None if t_cap is None else np.maximum(np.asarray(t_cap, float)[rows] - reaction + 1e-9, 0.0)
    stepped, h, vel, left_at = simulate_steps(
        p_here[w_near],
        p_vel[w_near],
        goal[rows],
        team.top_speed[w_near],
        team.max_acc[w_near],
        team.max_dec[w_near],
        _SIM_DT,
        _SIM_RADIUS,
        _SIM_T_MAX,
        _SIM_HORIZON,
        t_cap=sim_cap,
    )
    left = np.isnan(stepped)
    # Zero-copy fast path when near is small (< 15% of n): run closed form on full arrays directly
    # (no rest/concatenate copies of 98% of data!) and overwrite the small near subset.
    if len(rows) * 7 < n:
        if same_kin:
            out = _closed_form_reach_dxy(dx, dy, p_vel[who, 0], p_vel[who, 1], vm0, a0, d0, reaction)
        else:
            out = _closed_form_reach_dxy(
                dx, dy, p_vel[who, 0], p_vel[who, 1], team.top_speed[who], team.max_acc[who], team.max_dec[who], reaction
            )
        not_left = ~left
        if not_left.any():
            out[rows[not_left]] = reaction + stepped[not_left]
        if left.any():
            rl = rows[left]
            if same_kin:
                out[rl] = _closed_form_reach(goal[rl], h[left], vel[left], vm0, a0, d0, reaction + left_at[left])
            else:
                wl = who[rl]
                out[rl] = _closed_form_reach(
                    goal[rl], h[left], vel[left], team.top_speed[wl], team.max_acc[wl], team.max_dec[wl], reaction + left_at[left]
                )
        return out

    out = np.full(n, reaction, dtype=float)
    not_left = ~left
    if not_left.any():
        out[rows[not_left]] += stepped[not_left]
    if left.any():
        out[rows[left]] += left_at[left]
    rest = np.flatnonzero(~near)
    if not left.any():
        if len(rest):
            wr = who[rest]
            if same_kin:
                out[rest] = _closed_form_reach_dxy(dx[rest], dy[rest], p_vel[wr, 0], p_vel[wr, 1], vm0, a0, d0, reaction)
            else:
                out[rest] = _closed_form_reach_dxy(
                    dx[rest],
                    dy[rest],
                    p_vel[wr, 0],
                    p_vel[wr, 1],
                    team.top_speed[wr],
                    team.max_acc[wr],
                    team.max_dec[wr],
                    reaction,
                )
    elif not len(rest):
        rl = rows[left]
        if same_kin:
            out[rl] = _closed_form_reach(goal[rl], h[left], vel[left], vm0, a0, d0, out[rl])
        else:
            wl = who[rl]
            out[rl] = _closed_form_reach(
                goal[rl], h[left], vel[left], team.top_speed[wl], team.max_acc[wl], team.max_dec[wl], out[rl]
            )
    else:
        rl = rows[left]
        cols = np.concatenate([rl, rest])
        wr = who[rest]
        if same_kin:
            out[cols] = _closed_form_reach(
                np.concatenate([goal[rl], goal[rest]]),
                np.concatenate([h[left], p_here[wr]]),
                np.concatenate([vel[left], p_vel[wr]]),
                vm0,
                a0,
                d0,
                out[cols],
            )
        else:
            wc = who[cols]
            out[cols] = _closed_form_reach(
                np.concatenate([goal[rl], goal[rest]]),
                np.concatenate([h[left], p_here[wr]]),
                np.concatenate([vel[left], p_vel[wr]]),
                team.top_speed[wc],
                team.max_acc[wc],
                team.max_dec[wc],
                out[cols],
            )
    return out


def reach_time_lower_bound(team: Team, points: np.ndarray, reaction: float) -> np.ndarray:
    """A cheap lower bound of ``reach_time``: straight-line distance after the reaction drift at the faster of the
    player's top speed and his current speed."""
    start = team.pos + team.vel * reaction
    dist = _norm(np.asarray(points)[None] - start.reshape((len(team),) + (1,) * (points.ndim - 1) + (2,)))
    fastest = np.maximum(team.top_speed, _norm(team.vel))
    return reaction + dist / fastest.reshape((len(team),) + (1,) * (points.ndim - 1))


def simulate_reach_time(
    pos, vel, target, *, reaction: float, top_speed: float, max_acc: float, max_dec: float, dt: float = _SIM_DT
) -> float:
    """Reference reach time of one player to one point, stepped at ``dt`` seconds (``reach_time`` is checked on it)."""
    here = np.asarray(pos, float) + np.asarray(vel, float) * reaction
    t, *_ = simulate_steps(
        here[None], np.asarray(vel, float)[None], np.asarray(target, float)[None], top_speed, max_acc, max_dec, dt,
        _SIM_RADIUS, _SIM_T_MAX,
    )  # fmt: skip
    return float(reaction + t[0])


# --------------------------------------------------------------------------------------------------------------------
# Ball flight
# --------------------------------------------------------------------------------------------------------------------


def drag_coefficient(speed: np.ndarray, consts: EngineConstants) -> np.ndarray:
    """``C_d(v)``: about ``cd_slow`` below the switch speed, falling smoothly to ``cd_fast`` above it."""
    w = 1.0 / (1.0 + np.exp(-(speed - consts.cd_switch_speed) / consts.cd_switch_width))
    return consts.cd_slow + (consts.cd_fast - consts.cd_slow) * w


@dataclass(frozen=True)
class Trajectories:
    """Ball paths in the local frame (``x`` along the launch direction, ``y`` to its left), sampled every 0.05 s.

    ``pos``: ``(n, S, 3)``; ``speed``: ``(n, S)``; ``bouncing``: the ball has bounced and is not yet rolling;
    ``landing``: horizontal distance of the first landing (``nan`` for a ball launched along the ground);
    ``bounces``: landings so far ``(n, S)``.
    """

    pos: np.ndarray
    speed: np.ndarray
    bouncing: np.ndarray
    landing: np.ndarray
    bounces: np.ndarray


def _spin_vectors(kind: str, rps: float, n: int) -> np.ndarray:
    omega = 2 * math.pi * min(rps, SPIN_CAP_RPS)
    vec = np.zeros((n, 3))
    if kind == "back":
        vec[:, 1] = -omega  # about -y: with velocity +x, omega x v points +z (lift)
    elif kind == "side_left":
        vec[:, 2] = omega  # about +z: omega x v points +y (curls left)
    elif kind == "side_right":
        vec[:, 2] = -omega
    return vec


def integrate_flight(
    speeds, angles_deg, spin: np.ndarray, ball: BallType, consts: EngineConstants, height=0.0
) -> Trajectories:
    """Integrate a batch of launches at 0.01 s steps (gravity, speed-dependent drag, Magnus, bounces, rolling).

    ``height`` is the launch height: 0 for a kick, the contact height for a deflected ball.
    """
    speeds = np.asarray(speeds, float)
    angles = np.radians(np.asarray(angles_deg, float))
    n = len(speeds)
    pos = np.zeros((n, 3))
    pos[:, 2] = height
    vel = np.stack([speeds * np.cos(angles), np.zeros(n), speeds * np.sin(angles)], axis=1)
    airborne = (vel[:, 2] > 0) | (pos[:, 2] > 0)
    bounced = np.zeros(n, bool)
    rolling = ~airborne
    landing = np.full(n, np.nan)
    k_air = 0.5 * AIR_DENSITY * BALL_AREA / BALL_MASS
    omega_norm = np.linalg.norm(spin, axis=1)

    out_pos = np.zeros((n, N_SAMPLES, 3))
    out_speed = np.zeros((n, N_SAMPLES))
    out_bounce = np.zeros((n, N_SAMPLES), bool)
    out_count = np.zeros((n, N_SAMPLES), int)
    count = np.zeros(n, int)
    steps_per_sample = int(round(DT_SAMPLE / DT_FLIGHT))
    total_steps = (N_SAMPLES - 1) * steps_per_sample
    for step in range(total_steps + 1):
        if step % steps_per_sample == 0:
            s = step // steps_per_sample
            out_pos[:, s] = pos
            out_speed[:, s] = np.linalg.norm(vel, axis=1)
            out_bounce[:, s] = bounced & ~rolling
            out_count[:, s] = count
        if step == total_steps:
            break
        speed = np.linalg.norm(vel, axis=1)
        safe = np.maximum(speed, 1e-9)
        cd = drag_coefficient(speed, consts)
        acc = -(k_air * cd * speed)[:, None] * vel
        with np.errstate(divide="ignore", invalid="ignore"):
            cl = np.where(omega_norm > 0, 1.0 / (2.0 + speed / (BALL_RADIUS * np.maximum(omega_norm, 1e-9))), 0.0)
        # Explicit 3D cross product avoids np.cross's per-step moveaxis/normalize_axis overhead
        if (omega_norm > 0).any():
            inv_os = (k_air * cl * speed * speed) / (np.maximum(omega_norm, 1e-9) * safe)
            mag = np.where(airborne, inv_os, 0.0)
            acc[:, 0] += mag * (spin[:, 1] * vel[:, 2] - spin[:, 2] * vel[:, 1])
            acc[:, 1] += mag * (spin[:, 2] * vel[:, 0] - spin[:, 0] * vel[:, 2])
            acc[:, 2] += mag * (spin[:, 0] * vel[:, 1] - spin[:, 1] * vel[:, 0])
        acc[:, 2] -= np.where(airborne, GRAVITY, 0.0)
        roll = rolling & (speed > 1e-6)
        acc -= np.where(roll[:, None], (consts.mu_roll * GRAVITY / safe)[:, None] * vel, 0.0)
        new_vel = vel + acc * DT_FLIGHT
        # A rolling ball stops instead of reversing.
        reversed_roll = rolling & (np.sum(new_vel * vel, axis=1) <= 0)
        new_vel[reversed_roll] = 0.0
        new_vel[rolling, 2] = 0.0
        pos = pos + new_vel * DT_FLIGHT
        vel = new_vel
        hit = airborne & (pos[:, 2] <= 0.0) & (vel[:, 2] < 0)
        if hit.any():
            first = hit & np.isnan(landing)
            landing[first] = np.hypot(pos[first, 0], pos[first, 1])
            pos[hit, 2] = 0.0
            vel[hit, 2] = -ball.bounce_restitution * vel[hit, 2]
            vel[hit, :2] *= ball.bounce_keep
            bounced |= hit
            count += hit
            settle = hit & (vel[:, 2] < 1.0)
            vel[settle, 2] = 0.0
            airborne &= ~settle
            rolling |= settle
    return Trajectories(out_pos, out_speed, out_bounce, landing, out_count)


def _flight_key(consts: EngineConstants) -> tuple[float, float, float, float, float]:
    """The subset of ``EngineConstants`` that ball-flight integration reads."""
    return (consts.cd_slow, consts.cd_fast, consts.cd_switch_speed, consts.cd_switch_width, consts.mu_roll)


@cache
def _launch_table_cached(ball_name: str, fkey: tuple[float, float, float, float, float]) -> tuple[np.ndarray, Trajectories]:
    ball = BALL_TYPES[ball_name]
    consts = EngineConstants(cd_slow=fkey[0], cd_fast=fkey[1], cd_switch_speed=fkey[2], cd_switch_width=fkey[3], mu_roll=fkey[4])
    speeds = np.arange(ball.speeds[0], ball.speeds[1] + 1e-9, 1.0)
    angles = np.arange(ball.angles[0], ball.angles[1] + 1e-9, ball.angle_step)
    grid = np.array([(s, a) for s in speeds for a in angles], float)
    spin = _spin_vectors(ball.spin_kind, ball.spin_rps, len(grid))
    return grid, integrate_flight(grid[:, 0], grid[:, 1], spin, ball, consts)


def launch_table(ball_name: str, consts: EngineConstants) -> tuple[np.ndarray, Trajectories]:
    """Every launch of one ball type on its 1 m/s speed grid and its angle grid: ``(speed, angle)`` rows and paths.

    Cached per ball type and flight constants, so a decision only rotates and scales paths that are already integrated.
    """
    return _launch_table_cached(ball_name, _flight_key(consts))


def same_side_of_bar(z: np.ndarray, aim_z) -> np.ndarray:
    """Whether each crossing height ``z`` is on the side of ``GOAL_INNER_HEIGHT`` its aim is: a path solved for a
    node over the bar must not score, and one under it must not go over."""
    return (np.asarray(z) <= GOAL_INNER_HEIGHT) == (aim_z <= GOAL_INNER_HEIGHT)


@cache
def _shot_angle_table_cached(ball_name: str, speed: float, fkey: tuple[float, float, float, float, float]) -> Trajectories:
    ball = BALL_TYPES[ball_name]
    consts = EngineConstants(cd_slow=fkey[0], cd_fast=fkey[1], cd_switch_speed=fkey[2], cd_switch_width=fkey[3], mu_roll=fkey[4])
    spin = _spin_vectors(ball.spin_kind, ball.spin_rps, len(SHOT_NODE_ANGLES))
    return integrate_flight(np.full(len(SHOT_NODE_ANGLES), speed), SHOT_NODE_ANGLES, spin, ball, consts)


def shot_angle_table(ball_name: str, speed: float, consts: EngineConstants) -> Trajectories:
    """Launches of a shot type at one speed on a fine angle grid (``SHOT_NODE_ANGLES``): an execution error can send
    the ball steeper than the type's own angles."""
    return _shot_angle_table_cached(ball_name, speed, _flight_key(consts))


def _distance_along(path: np.ndarray) -> np.ndarray:
    return np.hypot(path[..., 0], path[..., 1])


@cache
def _shot_launch_meta_cached(ball_name: str, fkey: tuple[float, float, float, float, float]):
    """Cached monotone-distance lookup + speed groups for ``Engine._shot_paths``."""
    grid, traj = _launch_table_cached(ball_name, fkey)
    pos = traj.pos
    n_grid, n_samples = pos.shape[:2]
    d = np.maximum.accumulate(_distance_along(pos), axis=1)
    stride = float(d.max()) + 1.0
    flat_d = (d + stride * np.arange(n_grid)[:, None]).ravel()
    flat_z = np.ascontiguousarray(pos[..., 2]).ravel()
    _, group = np.unique(grid[:, 0], return_inverse=True)
    n_groups = int(group.max()) + 1
    rows_list = [np.flatnonzero(group == g) for g in range(n_groups)]
    if n_groups > 0 and all(len(r) == len(rows_list[0]) for r in rows_list):
        speed_groups: np.ndarray | list[np.ndarray] = np.stack(rows_list)
    else:
        speed_groups = rows_list
    return flat_d, flat_z, stride, n_grid, n_samples, speed_groups


def _shot_launch_meta(ball_name: str, consts: EngineConstants):
    return _shot_launch_meta_cached(ball_name, _flight_key(consts))


@cache
def _shot_angle_lookup_cached(
    ball_name: str, speed: float, fkey: tuple[float, float, float, float, float]
) -> tuple[np.ndarray, np.ndarray, float]:
    pos = _shot_angle_table_cached(ball_name, speed, fkey).pos
    d = _distance_along(pos)
    stride = float(d.max()) + 1.0
    return (d + stride * np.arange(len(d))[:, None]).ravel(), np.ascontiguousarray(pos[..., 2]).ravel(), stride


def _shot_angle_lookup(ball_name: str, speed: float, consts: EngineConstants) -> tuple[np.ndarray, np.ndarray, float]:
    """``shot_angle_table`` flattened for a search of all angles at once: horizontal distance along each launch,
    offset per launch by ``stride`` so the flat array stays sorted (every distance is non-decreasing along a
    launch), the heights, and the stride."""
    return _shot_angle_lookup_cached(ball_name, speed, _flight_key(consts))


def shot_node_paths(
    ball_name: str, speed: float, origin: np.ndarray, aims: np.ndarray, consts: EngineConstants
) -> tuple[np.ndarray, np.ndarray]:
    """For each aim ``(y, z)`` of ``aims`` ``(n, 2)``, the path ``(S, 3)`` at ``speed`` whose centre crosses the goal
    line there: the angle of ``shot_angle_table`` whose height at the line (interpolated) is nearest. Returns the
    paths ``(n, S, 3)`` and whether each was found; an aim with no angle within ``SHOT_HEIGHT_TOLERANCE`` on its side
    of the bar (``same_side_of_bar``) is not."""
    traj = shot_angle_table(ball_name, float(speed), consts)
    aims = np.asarray(aims, float).reshape(-1, 2)
    delta = np.stack([np.full(len(aims), PITCH_X), aims[:, 0]], -1) - origin
    dist = np.hypot(delta[:, 0], delta[:, 1])
    flat_d, flat_z, stride = _shot_angle_lookup(ball_name, float(speed), consts)
    n_angles, n_samples = traj.pos.shape[:2]
    base = n_samples * np.arange(n_angles)[None]
    # The first sample of each launch at or past ``dist``: one search of the sorted flat distances.
    k1 = np.searchsorted(flat_d, dist[:, None] + stride * np.arange(n_angles)[None]) - base
    reached = k1 < n_samples
    i1 = base + np.clip(k1, 1, n_samples - 1)
    d0, d1 = flat_d[i1 - 1], flat_d[i1]
    frac = np.clip((dist[:, None] + stride * np.arange(n_angles)[None] - d0) / np.maximum(d1 - d0, 1e-9), 0, 1)
    z0, z1 = flat_z[i1 - 1], flat_z[i1]
    z_at = z0 + frac * (z1 - z0)
    err = np.where(reached & same_side_of_bar(z_at, aims[:, 1:]), np.abs(z_at - aims[:, 1:]), np.inf)
    best = np.argmin(err, axis=1)
    found = err[np.arange(len(aims)), best] <= SHOT_HEIGHT_TOLERANCE
    rot = np.arctan2(delta[:, 1], delta[:, 0])
    c, s = np.cos(rot)[:, None], np.sin(rot)[:, None]
    local = traj.pos[best]
    world = np.empty_like(local)
    world[..., 0] = origin[0] + c * local[..., 0] - s * local[..., 1]
    world[..., 1] = origin[1] + s * local[..., 0] + c * local[..., 1]
    world[..., 2] = local[..., 2]
    return world, found


# --------------------------------------------------------------------------------------------------------------------
# Placing a launch on the pitch
# --------------------------------------------------------------------------------------------------------------------


def _time_at_distance(traj: Trajectories, idx: np.ndarray, dist: float) -> np.ndarray:
    """First sample time at which each path ``idx`` has reached horizontal distance ``dist`` (``inf`` if never)."""
    d = _distance_along(traj.pos[idx])
    reached = d >= dist
    first = np.argmax(reached, axis=1)
    t = SAMPLE_TIMES[first].astype(float)
    t[~reached.any(axis=1)] = np.inf
    return t


def candidate_launches(ball_name: str, distance: float, consts: EngineConstants) -> np.ndarray:
    """Indices into ``launch_table(ball_name)`` that can bring the ball to an aim point ``distance`` metres away."""
    ball = BALL_TYPES[ball_name]
    grid, traj = launch_table(ball_name, consts)
    if ball.aim_is_landing:
        err = np.abs(traj.landing - distance)
        ok = np.where(np.isfinite(err) & (err <= max(1.5, 0.08 * distance)))[0]
        if len(ok) == 0:
            finite = np.where(np.isfinite(err))[0]
            if len(finite) == 0:
                return ok
            best = finite[np.argsort(err[finite])[:3]]
            ok = best[err[best] <= 0.25 * distance]
        return ok
    t = _time_at_distance(traj, np.arange(len(grid)), distance)
    return np.where(np.isfinite(t))[0]


@dataclass(frozen=True)
class PlacedPaths:
    """Launches placed on the pitch: positions ``(n, S, 3)``, ball speed and the bouncing flag ``(n, S)``."""

    pos: np.ndarray
    speed: np.ndarray
    bouncing: np.ndarray

    def __len__(self) -> int:
        return len(self.pos)

    def take(self, rows) -> PlacedPaths:
        return PlacedPaths(self.pos[rows], self.speed[rows], self.bouncing[rows])


def _concat_paths(parts: list[PlacedPaths]) -> PlacedPaths:
    return PlacedPaths(*(np.concatenate([getattr(p, f) for p in parts]) for f in ("pos", "speed", "bouncing")))


def place_paths(
    ball_name: str, idx: np.ndarray, origin: np.ndarray, aim: np.ndarray, consts: EngineConstants
) -> PlacedPaths:
    """Launches ``idx`` placed so they pass through (or first land at) ``aim``, one aim point or one per launch.

    A landing-aimed ball is scaled horizontally so its first landing is exactly at the aim distance; a curved ball is
    rotated so the point of its path at the aim distance lies on the aim direction.
    """
    _, traj = launch_table(ball_name, consts)
    return _place(
        BALL_TYPES[ball_name], traj.pos[idx], traj.speed[idx], traj.bouncing[idx], traj.landing[idx], origin, aim
    )


def _place(ball: BallType, path, speed, bouncing, landing, origin: np.ndarray, aim: np.ndarray) -> PlacedPaths:
    """``place_paths`` for local paths given directly."""
    local = path.copy()
    delta = np.broadcast_to(np.asarray(aim, float) - origin, (len(local), 2))
    dist = np.hypot(delta[:, 0], delta[:, 1])
    rot = np.arctan2(delta[:, 1], delta[:, 0])
    if ball.aim_is_landing:
        local[..., :2] *= (dist / landing)[:, None, None]
    if ball.spin_kind.startswith("side") and not ball.aim_is_landing:
        d = _distance_along(local)
        k = np.argmax(d >= dist[:, None], axis=1)
        pt = local[np.arange(len(local)), k]
        rot -= np.arctan2(pt[:, 1], pt[:, 0])
    elif ball.aim_is_landing and ball.spin_kind.startswith("side"):
        d = _distance_along(path)
        k = np.argmax(d >= landing[:, None] - 1e-6, axis=1)
        pt = local[np.arange(len(local)), k]
        rot -= np.arctan2(pt[:, 1], pt[:, 0])
    c, s = np.cos(rot)[:, None], np.sin(rot)[:, None]
    world = np.empty_like(local)
    world[..., 0] = origin[0] + c * local[..., 0] - s * local[..., 1]
    world[..., 1] = origin[1] + s * local[..., 0] + c * local[..., 1]
    world[..., 2] = local[..., 2]
    return PlacedPaths(world, speed, bouncing)


@cache
def node_table(ball_name: str, angle: float, consts: EngineConstants) -> Trajectories:
    """Launches of one ball type at one angle on ``NODE_SPEEDS``, integrated once per type, angle and constants."""
    ball = BALL_TYPES[ball_name]
    spin = _spin_vectors(ball.spin_kind, ball.spin_rps, len(NODE_SPEEDS))
    return integrate_flight(NODE_SPEEDS, np.full(len(NODE_SPEEDS), angle), spin, ball, consts)


def _bracket_out(reach: np.ndarray, here: int, ratio: np.ndarray) -> np.ndarray:
    """Fractional node index whose reach is ``ratio * reach[here]``, searched outward from ``here``: the first node
    pair past ``here`` (``ratio >= 1``) or below it (``ratio < 1``) that brackets it, clamped to the end nodes.
    ``ratio == 1`` gives ``here`` exactly."""
    want = reach[here] * np.asarray(ratio, float)
    n = len(reach)
    out = np.empty(len(want))
    for j, w in enumerate(want):
        if w == reach[here]:
            out[j] = here
        elif w > reach[here]:
            up = here + 1 + np.flatnonzero(reach[here + 1 :] >= w)
            i = int(up[0]) if len(up) else n
            out[j] = n - 1 if i == n else i - (reach[i] - w) / max(reach[i] - reach[i - 1], 1e-12)
        else:
            down = np.flatnonzero(reach[:here] <= w)
            i = int(down[-1]) if len(down) else -1
            out[j] = 0.0 if i < 0 else i + (w - reach[i]) / max(reach[i + 1] - reach[i], 1e-12)
    return np.clip(out, 0.0, n - 1)


def solved_launches(
    ball_name: str, idx: np.ndarray, origin: np.ndarray, aim: np.ndarray, consts: EngineConstants
) -> tuple[np.ndarray, PlacedPaths, np.ndarray]:
    """The launches ``idx`` as they are kicked at ``aim``: the rows kept, their placed paths and launch speeds. A
    landing-aimed launch is solved again at its angle to land at the aim (``perturbed_launch_paths``), so launches of
    one angle give one path and the first of them is kept; any other launch is its own path at its own speed."""
    grid, _ = launch_table(ball_name, consts)
    if not BALL_TYPES[ball_name].aim_is_landing:
        return idx, place_paths(ball_name, idx, origin, aim, consts), grid[idx, 0].astype(float)
    _, first = np.unique(grid[idx, 1], return_index=True)
    kept = idx[np.sort(first)]
    target = np.asarray(aim, float)[None]
    placed = _concat_paths([perturbed_launch_paths(ball_name, int(i), origin, aim, target, consts) for i in kept])
    return kept, placed, placed.speed[:, 0].copy()


def perturbed_launch_paths(
    ball_name: str, launch: int, origin: np.ndarray, aim: np.ndarray, targets: np.ndarray, consts: EngineConstants
) -> PlacedPaths:
    """Launch ``launch`` (aimed at ``aim``) solved again for each of ``targets`` at the same launch angle, and placed.

    The launch speed is solved so that a landing-aimed ball lands at the target, and any other ball is at the target
    when the chosen launch is at ``aim``: a longer target takes a faster ball. The path blends the two integrated
    launches of ``node_table`` that bracket that speed; a target past the hardest kick gets the hardest kick, which
    falls short. No node path is stretched. A ball that is not landing-aimed is bracketed outward from the chosen
    launch's own speed (its reach at the aim time can fall with speed once it bounces), so a target at the aim gives
    the launch itself; a landing-aimed ball at the aim gives ``solved_launches``.
    """
    ball = BALL_TYPES[ball_name]
    grid, traj = launch_table(ball_name, consts)
    table = node_table(ball_name, float(grid[launch, 1]), consts)
    dist = float(np.hypot(*(np.asarray(aim, float) - origin)))
    span = np.asarray(targets, float) - origin
    if ball.aim_is_landing:
        reach = np.maximum.accumulate(np.nan_to_num(table.landing, nan=0.0))
        at = np.interp(np.hypot(*span.T), reach, np.arange(len(NODE_SPEEDS), dtype=float))
    else:
        t_aim = float(np.interp(dist, _distance_along(traj.pos[launch]), SAMPLE_TIMES))
        k = min(int(t_aim / DT_SAMPLE), N_SAMPLES - 2)
        frac = t_aim / DT_SAMPLE - k
        along = _distance_along(table.pos)
        here = int(np.flatnonzero(grid[launch, 0] == NODE_SPEEDS)[0])
        at = _bracket_out((1 - frac) * along[:, k] + frac * along[:, k + 1], here, np.hypot(*span.T) / max(dist, 1e-9))
    lo = np.minimum(np.floor(at).astype(int), len(NODE_SPEEDS) - 2)
    w = (at - lo)[:, None]
    a, b = lo, lo + 1
    landing = (1 - w[:, 0]) * table.landing[a] + w[:, 0] * table.landing[b]
    if ball.aim_is_landing:
        # Placed at its own landing along the target's direction: rotated, never scaled.
        direction = span / np.maximum(np.hypot(*span.T), 1e-9)[:, None]
        targets = origin + direction * landing[:, None]
    return _place(
        ball,
        (1 - w)[..., None] * table.pos[a] + w[..., None] * table.pos[b],
        (1 - w) * table.speed[a] + w * table.speed[b],
        np.where(w < 0.5, table.bouncing[a], table.bouncing[b]),
        landing,
        origin,
        targets,
    )


# --------------------------------------------------------------------------------------------------------------------
# Execution error
# --------------------------------------------------------------------------------------------------------------------

GH_NODES = np.array([-math.sqrt(3.0), 0.0, math.sqrt(3.0)])
GH_WEIGHTS = np.array([1 / 6, 2 / 3, 1 / 6])
QUAD_OFFSETS = np.array([(a, b) for a in GH_NODES for b in GH_NODES])
QUAD_WEIGHTS = np.array([wa * wb for wa in GH_WEIGHTS for wb in GH_WEIGHTS])
QUAD_INDEX = [(i, j) for i in range(3) for j in range(3)]
_QUAD_CENTRE = 4
_ERFC = np.frompyfunc(math.erfc, 1, 1)
# Acklam's rational approximation of the normal quantile (relative error 1.2e-9 before the Halley step).
_ACKLAM_A = (-39.69683028665376, 220.9460984245205, -275.9285104469687, 138.3577518672690, -30.66479806614716,
             2.506628277459239)  # fmt: skip
_ACKLAM_B = (-54.47609879822406, 161.5858368580409, -155.6989798598866, 66.80131188771972, -13.28068155288572)
_ACKLAM_C = (-0.007784894002430293, -0.3223964580411365, -2.400758277161838, -2.549732539343734, 4.374664141464968,
             2.938163982698783)  # fmt: skip
_ACKLAM_D = (0.007784695709041462, 0.3224671290700398, 2.445134137142996, 3.754408661907416)
_ACKLAM_LOW = 0.02425


def pick_launch(paths: np.ndarray, p: np.ndarray, origin: np.ndarray, dist: float) -> int:
    """The engine's launch for one aim ``dist`` metres from ``origin``: among the nominal ``paths`` whose ``P`` is
    within ``LAUNCH_P_TIE`` of the highest, the one that reaches the aim's distance first, then the higher ``P``."""
    reached = np.hypot(*(paths[..., :2] - origin).transpose(2, 0, 1)) >= dist - 1e-6
    t_aim = np.where(reached.any(axis=1), SAMPLE_TIMES[np.argmax(reached, axis=1)], np.inf)
    t_aim = np.where(p >= p.max() - LAUNCH_P_TIE, t_aim, np.inf)
    return int(np.lexsort((-p, t_aim))[0])


def normal_cdf(x) -> np.ndarray:
    """The standard normal CDF, elementwise (by ``erfc``, so the lower tail keeps its relative precision)."""
    return 0.5 * np.asarray(_ERFC(-np.asarray(x, float) / math.sqrt(2.0)), float)


def normal_quantile(q) -> np.ndarray:
    """The inverse standard normal CDF, elementwise, for ``0 < q < 1``: Acklam's approximation and one Halley step
    (accurate to about 1e-15)."""
    q = np.asarray(q, float)
    a, b, c, d = _ACKLAM_A, _ACKLAM_B, _ACKLAM_C, _ACKLAM_D
    tail = np.minimum(q, 1.0 - q)
    r = np.sqrt(-2.0 * np.log(np.maximum(tail, 1e-300)))
    x_tail = (((((c[0] * r + c[1]) * r + c[2]) * r + c[3]) * r + c[4]) * r + c[5]) / (
        (((d[0] * r + d[1]) * r + d[2]) * r + d[3]) * r + 1.0
    )
    x_tail = np.where(q < 0.5, x_tail, -x_tail)
    u = q - 0.5
    t = u * u
    x_mid = (
        (((((a[0] * t + a[1]) * t + a[2]) * t + a[3]) * t + a[4]) * t + a[5])
        * u
        / (((((b[0] * t + b[1]) * t + b[2]) * t + b[3]) * t + b[4]) * t + 1.0)
    )
    x = np.where(tail < _ACKLAM_LOW, x_tail, x_mid)
    e = normal_cdf(x) - q
    step = e * math.sqrt(2.0 * math.pi) * np.exp(0.5 * x * x)
    return x - step / (1.0 + 0.5 * x * step)


# The quantiles of the Gauss-Hermite nodes; ``truncated_nodes`` keeps them inside the interval.
_GH_QUANTILES = normal_cdf(GH_NODES)


def truncated_nodes(centre, sigma, lo, hi) -> tuple[np.ndarray, np.ndarray]:
    """The three-node quadrature of ``N(centre, sigma^2)`` restricted to ``[lo, hi]``: node positions ``(..., 3)`` at
    the ``GH_NODES`` quantiles of the truncated normal (they carry ``GH_WEIGHTS``), and the normal's mass inside the
    interval. Without truncation the nodes are ``centre + GH_NODES * sigma``."""
    centre = np.asarray(centre, float)
    sigma = np.asarray(sigma, float)
    a = normal_cdf((lo - centre) / sigma)
    b = normal_cdf((hi - centre) / sigma)
    q = np.clip(a[..., None] + (b - a)[..., None] * _GH_QUANTILES, 1e-15, 1.0 - 1e-15)
    return centre[..., None] + sigma[..., None] * normal_quantile(q), b - a


# Samples a pass is read at: every 0.05 s for the first 2 s of flight, every 0.1 s after (the ball is slower then).
PASS_SAMPLES = np.concatenate([np.arange(0, 41), np.arange(42, N_SAMPLES, 2)])


def execution_spread(
    ball_name: str, distance: float, speed: float, under_pressure: bool, consts: EngineConstants
) -> float:
    """``sigma = (sigma_0 + k d)(1 + a (v - v_med) / v_med)``, scaled by ball type and by pressure."""
    ball = BALL_TYPES[ball_name]
    v_med = 0.5 * (ball.speeds[0] + ball.speeds[1])
    base, per_metre = (
        (consts.shot_spread_base, consts.shot_spread_per_metre)
        if ball.is_shot
        else (consts.spread_base, consts.spread_per_metre)
    )
    sigma = (base + per_metre * distance) * (1 + consts.spread_speed_gain * (speed - v_med) / v_med)
    sigma *= ball.spread_scale
    if under_pressure:
        sigma *= consts.pressure_scale
    return max(sigma, 0.05)


def under_pressure(scene: Scene, consts: EngineConstants) -> bool:
    d = np.linalg.norm(scene.defenders.pos - scene.ball, axis=1)
    return bool((d <= consts.pressure_radius).any())


# --------------------------------------------------------------------------------------------------------------------
# Passes
# --------------------------------------------------------------------------------------------------------------------


def in_own_box(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Points inside the penalty area the defenders protect (at ``x = 105``)."""
    return (x >= PITCH_X - BOX_DEPTH) & (np.abs(y - GOAL_Y) <= BOX_HALF_WIDTH)


def playable_heights(is_gk: np.ndarray, in_box: np.ndarray, consts: EngineConstants) -> np.ndarray:
    """The highest ball a player can play: the defending keeper inside his own box ``keeper_playable_height``, every
    other player ``playable_height``. A ball above it passes the player untouched, so a contested aerial ball is a
    loose ball. One rule for the engine's interceptions and races and for the measured reaches of check 5."""
    return np.where(is_gk & in_box, consts.keeper_playable_height, consts.playable_height)


def second_last_defender_x(scene: Scene) -> float:
    """The offside line. With fewer than 2 defenders in the scene (a perceived scene can hide them) no line is known,
    so the line is the goal line and no receiver is offside."""
    xs = np.sort(scene.defenders.pos[:, 0])[::-1]
    return float(xs[1]) if len(xs) > 1 else PITCH_X


def offside_mask(scene: Scene, tolerance: float = 0.0) -> np.ndarray:
    """Attackers in an offside position at the moment of the pass: in the opponent half, and more than ``tolerance``
    metres ahead of the ball and of the second-last defender. The tolerance covers tracking error near those lines;
    the halfway line is a fixed pitch marking, so no attacker in his own half is offside. ``scene.offside_line =
    math.inf`` switches offside off."""
    x = scene.attackers.pos[:, 0]
    line = second_last_defender_x(scene) if scene.offside_line is None else scene.offside_line
    mask = (x > PITCH_X / 2) & (x - tolerance > scene.ball[0]) & (x - tolerance > line)
    mask[scene.passer] = False
    return mask


def control_chance(base, arrival_speed, arrival_height, bouncing, runner_speed, consts: EngineConstants) -> np.ndarray:
    """Chance the receiver controls the ball: the ball type's ``base``, falling with arrival speed, arrival height, a
    bouncing ball, and his own speed."""
    c = np.broadcast_to(np.asarray(base, float), np.shape(arrival_speed)).copy()
    c = c * np.exp(-consts.control_speed_loss * np.maximum(0.0, arrival_speed - consts.control_speed_free))
    c = c * (1 - consts.control_height_loss * np.maximum(0.0, arrival_height - consts.control_height_free))
    c = c * np.where(bouncing, consts.control_bounce_factor, 1.0)
    c = c * (1 - consts.control_runner_loss * np.maximum(0.0, runner_speed - consts.control_runner_free))
    return np.clip(c, consts.control_floor, 1.0)


@dataclass(frozen=True)
class PassOutcome:
    """Per path: success chance, receiver, arrival sample, and the failure location weights over samples.

    The pass event tree reads the split of the whole path mass: ``intercept[k]`` is the chance a defender is first to
    the ball at sample ``k`` (the arrival sample included), ``reach`` the chance the receiver is first at the arrival,
    ``control`` his control chance, and ``unclaimed`` the chance nobody plays the ball at the arrival.
    ``intercept.sum(1) + reach + unclaimed == 1``.
    """

    p: np.ndarray
    receiver: np.ndarray
    arrival: np.ndarray
    fail_weights: np.ndarray
    offside: np.ndarray
    samples: np.ndarray
    intercept: np.ndarray
    reach: np.ndarray
    control: np.ndarray
    unclaimed: np.ndarray


def _reach_where_relevant(team: Team, xy: np.ndarray, needed: np.ndarray, t_ball: np.ndarray, consts) -> np.ndarray:
    """Reach times ``(n_players, n, S)`` at the needed samples a player might reach in time, ``_NEVER`` elsewhere."""
    out = np.full((len(team),) + needed.shape, _NEVER)
    bound = reach_time_lower_bound(team, xy, consts.reaction)
    relevant = needed[None] & (bound <= t_ball[None] + _PRUNE_MARGIN * consts.timing_scale)
    who, rows, cols = np.nonzero(relevant)
    out[who, rows, cols] = reach_time_pairs(team, who, xy[rows, cols], consts.reaction)
    return out


def defender_can_play(dfn: Team, xy: np.ndarray, z: np.ndarray, in_play: np.ndarray, consts: EngineConstants):
    """``(n_def, *xy.shape[:-1])``: whether each defender may play the ball at each path point: in play and no
    higher than ``playable_height``, or ``keeper_playable_height`` for a goalkeeper in his own box."""
    box = in_own_box(xy[..., 0], xy[..., 1])
    gk = dfn.is_gk.reshape((-1,) + (1,) * box.ndim)
    height = np.where(gk & box[None], consts.keeper_playable_height, consts.playable_height)
    return (z[None] <= height) & in_play[None]


def _within_reach64(start: np.ndarray, fastest: np.ndarray, xy: np.ndarray, max_t: np.ndarray, reaction: float):
    """The float64 test of the float32 reach prefilter on its admitted entries: ``reaction + |xy - start| / fastest
    <= max_t``, the straight-line lower bound of ``reach_time_lower_bound``."""
    d = np.hypot(xy[:, 0] - start[:, 0], xy[:, 1] - start[:, 1])
    return reaction + d / fastest <= max_t


def _border2(lim: np.ndarray) -> np.ndarray:
    """The squared float32 distance beyond which an entry the prefilter (limit ``lim``, which carries a 1 mm margin)
    admits is less than 1 mm inside the true limit and goes to the float64 test; -1 where every entry does."""
    inner = lim - np.float32(2e-3)
    return np.where(inner > 0, inner * inner, np.float32(-1.0))


def _reach_lower_bound64(start, fastest, xy, reaction: float) -> np.ndarray:
    """A lower bound of ``reach_time_pairs``: the straight run at the faster of top and current speed to within the
    contact radius of the point, in float64."""
    d = np.hypot(xy[:, 0] - start[:, 0], xy[:, 1] - start[:, 1])
    return reaction + np.maximum(d - _SIM_RADIUS, 0.0) / fastest


def evaluate_passes(
    scene: Scene,
    placed: PlacedPaths,
    control_base,
    consts: EngineConstants,
    samples: np.ndarray | None = None,
    receivers: np.ndarray | None = None,
    score_floor: np.ndarray | None = None,
) -> PassOutcome:
    """Success chance of each placed ball path: no interception, the receiver arrives first, he controls it.

    ``P = P(no interception before the arrival point) x P(receiver first at the arrival point) x P(control)``. The
    receiver and arrival point are the attacker and playable point where the product of the first two terms is
    highest, or the point for the given ``receivers`` (one per path); a receiver in an offside position gives
    ``P = 0``. Raises ``ValueError`` when no receiver is given and the passer has no teammate in the scene.
    """
    if receivers is None and len(scene.attackers) < 2:
        raise ValueError("the passer has no teammate in the scene to receive the pass")
    samples = np.arange(placed.pos.shape[1]) if samples is None else samples
    placed = PlacedPaths(placed.pos[:, samples], placed.speed[:, samples], placed.bouncing[:, samples])
    paths = placed.pos
    n, s = paths.shape[:2]
    xy = paths[..., :2]
    z = paths[..., 2]
    on_pitch = (xy[..., 0] >= 0) & (xy[..., 0] <= PITCH_X) & (xy[..., 1] >= 0) & (xy[..., 1] <= PITCH_Y)
    in_play = np.logical_and.accumulate(on_pitch, axis=1)
    in_play[:, 0] = False  # the passer's own foot

    att = scene.attackers
    dfn = scene.defenders
    n_att = len(att)
    n_def = len(dfn)
    t_ball = SAMPLE_TIMES[None, samples]
    att_ok_grid = (z <= consts.playable_height) & in_play
    def_play = np.broadcast_to(att_ok_grid, (n_def, n, s)).copy()
    if dfn.is_gk.any():
        box = in_own_box(xy[..., 0], xy[..., 1])
        def_play[dfn.is_gk] = (z <= np.where(box, consts.keeper_playable_height, consts.playable_height)) & in_play
    max_t = t_ball + _PRUNE_MARGIN * consts.timing_scale
    rows = np.arange(n)

    # Exact reach times ONLY for playable (player, path, sample) entries that pass the lower bound!
    # Compute defenders first so clear_before prunes unreachable attacker samples with zero approximation.
    xy32 = xy.astype(np.float32)
    max_t32 = np.maximum(max_t - consts.reaction, 0.0).astype(np.float32)
    d_start = (dfn.pos if consts.reaction == 0.0 else dfn.pos + dfn.vel * consts.reaction).astype(np.float32)
    d_fastest = np.maximum(dfn.top_speed, _norm(dfn.vel)).astype(np.float32)
    d_lim = max_t32[None] * d_fastest[:, None, None] + np.float32(1e-3)
    d_dx = xy32[None, :, :, 0] - d_start[:, None, None, 0]
    d_dy = xy32[None, :, :, 1] - d_start[:, None, None, 1]
    d_d2 = d_dx * d_dx + d_dy * d_dy
    def_rel = def_play & (d_d2 <= d_lim * d_lim)
    # The float32 test with its 1 mm margin admits a superset; the float64 test decides each admitted entry within
    # 2 mm of the float32 limit (float32 distances here are good to about 0.01 mm).
    d_start64 = dfn.pos + dfn.vel * consts.reaction
    d_fast64 = np.maximum(dfn.top_speed, _norm(dfn.vel))
    w_, r_, c_ = np.nonzero(def_rel & (d_d2 > _border2(d_lim)))
    if len(w_):
        def_rel[w_, r_, c_] = _within_reach64(
            d_start64[w_], d_fast64[w_], xy[r_, c_], max_t[0, c_], consts.reaction
        )

    t_def = np.full((n_def, n, s), _NEVER)
    pi_def = np.zeros((n_def, n, s))
    # Pruning uses only a proven bound: the caller's ``score_floor`` (a lower bound on the score of an evaluated
    # launch of the same option) or, without one, a clear chance of exactly zero. A later sample's score is at most
    # ``clear_before``, so a sample below the floor cannot hold the best arrival. Ties keep the first sample.
    cut_thr = np.zeros(n) if score_floor is None else np.asarray(score_floor, float)
    # Multi-stage defender evaluation on long paths: once clear_before is below cut_thr (or exactly zero), skip
    # evaluating defenders on its dead tail.
    if s > 24 and n >= 8:
        stages = (0, 12, 24, 38, s)
        max_pi = np.zeros((n_def, n))
        for st_i in range(len(stages) - 1):
            k0, k1 = stages[st_i], stages[st_i + 1]
            if k0 >= s:
                break
            k1 = min(k1, s)
            dw_s, dr_s, dc_s = np.nonzero(def_rel[:, :, k0:k1])
            if len(dw_s):
                dc_g = dc_s + k0
                td_s = reach_time_pairs(dfn, dw_s, xy[dr_s, dc_g], consts.reaction, t_cap=max_t[0, dc_g] + 1.0)
                t_def[dw_s, dr_s, dc_g] = td_s
                pi_def[dw_s, dr_s, dc_g] = _logistic(t_ball[0, dc_g] - td_s, consts.timing_scale)
            if k1 < s:
                np.maximum(max_pi, pi_def[:, :, k0:k1].max(axis=2), out=max_pi)
                clear_late = np.prod(1.0 - max_pi, axis=0)
                dead_late = (clear_late < cut_thr) | (clear_late <= 0.0)
                if dead_late.any():
                    def_rel[:, dead_late, k1:] = False
    else:
        d_who, d_rows, d_cols = np.nonzero(def_rel)
        if len(d_who):
            td_vals = reach_time_pairs(dfn, d_who, xy[d_rows, d_cols], consts.reaction, t_cap=max_t[0, d_cols] + 1.0)
            t_def[d_who, d_rows, d_cols] = td_vals
            pi_def[d_who, d_rows, d_cols] = _logistic(t_ball[0, d_cols] - td_vals, consts.timing_scale)

    reach_before = np.maximum.accumulate(pi_def, axis=2)
    clear_before = np.empty((n, s))
    clear_before[:, 0] = 1.0
    clear_before[:, 1:] = np.prod(1.0 - reach_before[:, :, :-1], axis=0)
    clear_ok = (clear_before >= cut_thr[:, None]) & (clear_before > 0.0)
    def_has = def_rel.any(axis=0)
    def_in = np.nonzero(def_rel.any(axis=(1, 2)))[0]
    log_cap = 15.0 * consts.timing_scale

    def _eval_beaten(rows_i, cols_i, t_arr):
        m_i = len(t_arr)
        beaten = np.ones(m_i)
        has_d = np.flatnonzero(def_has[rows_i, cols_i])
        if len(has_d):
            hr, hc = rows_i[has_d], cols_i[has_d]
            th = t_arr[has_d]
            for d in def_in:
                td_d = t_def[d, hr, hc]
                ok_d = td_d < _NEVER
                if ok_d.any():
                    dt_d = td_d[ok_d] - th[ok_d]
                    need_l = dt_d < log_cap
                    if need_l.any():
                        beaten[has_d[ok_d][need_l]] *= _logistic(dt_d[need_l], consts.timing_scale)
        return beaten

    if receivers is None:
        a_start = (att.pos if consts.reaction == 0.0 else att.pos + att.vel * consts.reaction).astype(np.float32)
        a_fastest = np.maximum(att.top_speed, _norm(att.vel)).astype(np.float32)
        a_lim = max_t32[None] * a_fastest[:, None, None] + np.float32(1e-3)
        a_dx = xy32[None, :, :, 0] - a_start[:, None, None, 0]
        a_dy = xy32[None, :, :, 1] - a_start[:, None, None, 1]
        a_d2 = a_dx * a_dx + a_dy * a_dy
        att_rel = (att_ok_grid & clear_ok)[None] & (a_d2 <= a_lim * a_lim)
        a_start64 = att.pos + att.vel * consts.reaction
        a_fast64 = np.maximum(att.top_speed, _norm(att.vel))
        w_, r_, c_ = np.nonzero(att_rel & (a_d2 > _border2(a_lim)))
        if len(w_):
            att_rel[w_, r_, c_] = _within_reach64(
                a_start64[w_], a_fast64[w_], xy[r_, c_], max_t[0, c_], consts.reaction
            )
        att_rel[scene.passer] = False
        a_who, a_rows, a_cols = np.nonzero(att_rel)
        na = len(a_who)

        score = np.zeros((n_att, n, s))
        if na > 256:
            # Exact 2-pass branch-and-bound: ub_act = clear_before * pi_a_ub is a strict upper bound on score!
            # Evaluate 1 high-scoring seed per path first -> prune every (a, p, k) with ub_act < score_lb[p]!
            t_lb = _reach_lower_bound64(a_start64[a_who], a_fast64[a_who], xy[a_rows, a_cols], consts.reaction)
            ub_act = clear_before[a_rows, a_cols] * _logistic(t_ball[0, a_cols] - t_lb, consts.timing_scale)
            def_at = np.prod(1.0 - pi_def, axis=0)
            heur = np.full((n_att, n, s), -1.0)
            heur[a_who, a_rows, a_cols] = ub_act * def_at[a_rows, a_cols]
            flat_h = heur.transpose(1, 0, 2).reshape(n, -1)
            seed_best = np.argmax(flat_h, axis=1)
            has_seed = flat_h[rows, seed_best] >= 0.0
            score_lb = np.zeros(n) if score_floor is None else score_floor.copy()
            if has_seed.any():
                sr = rows[has_seed]
                sb = seed_best[has_seed]
                sw = sb // s
                sc = sb % s
                t_s = reach_time_pairs(att, sw, xy[sr, sc], consts.reaction, t_cap=max_t[0, sc] + 1.0)
                sc_s = clear_before[sr, sc] * (_logistic(t_ball[0, sc] - t_s, consts.timing_scale) * _eval_beaten(sr, sc, t_s))
                score[sw, sr, sc] = sc_s
                score_lb[sr] = np.maximum(score_lb[sr], sc_s)
            keep = ub_act >= score_lb[a_rows] - 1e-12
            if keep.any():
                a_who, a_rows, a_cols = a_who[keep], a_rows[keep], a_cols[keep]
                t_a = reach_time_pairs(att, a_who, xy[a_rows, a_cols], consts.reaction, t_cap=max_t[0, a_cols] + 1.0)
                pi_a_act = _logistic(t_ball[0, a_cols] - t_a, consts.timing_scale)
                score[a_who, a_rows, a_cols] = clear_before[a_rows, a_cols] * (pi_a_act * _eval_beaten(a_rows, a_cols, t_a))
        elif na:
            t_a = reach_time_pairs(att, a_who, xy[a_rows, a_cols], consts.reaction, t_cap=max_t[0, a_cols] + 1.0)
            pi_a_act = _logistic(t_ball[0, a_cols] - t_a, consts.timing_scale)
            score[a_who, a_rows, a_cols] = clear_before[a_rows, a_cols] * (pi_a_act * _eval_beaten(a_rows, a_cols, t_a))

        # The passer is never his own receiver, even where no teammate can play the ball (every score 0).
        score[scene.passer] = -1.0
        flat = score.transpose(1, 0, 2).reshape(n, -1)
        best = np.argmax(flat, axis=1)
        receiver, arrival = best // s, best % s
        reach_p = score[receiver, rows, arrival]
        clear_at = clear_before[rows, arrival]
        first_at = np.where(clear_at > 1e-300, reach_p / np.maximum(clear_at, 1e-300), 0.0)
    else:
        receiver = np.asarray(receivers, int)
        a_start = (
            att.pos[receiver] if consts.reaction == 0.0 else att.pos[receiver] + att.vel[receiver] * consts.reaction
        ).astype(np.float32)
        a_fastest = np.maximum(att.top_speed[receiver], _norm(att.vel[receiver])).astype(np.float32)
        a_lim = max_t32 * a_fastest[:, None] + np.float32(1e-3)
        a_dx = xy32[:, :, 0] - a_start[:, None, 0]
        a_dy = xy32[:, :, 1] - a_start[:, None, 1]
        a_d2 = a_dx * a_dx + a_dy * a_dy
        rec_rel = att_ok_grid & clear_ok & (receiver[:, None] != scene.passer) & (a_d2 <= a_lim * a_lim)
        r_start64 = att.pos[receiver] + att.vel[receiver] * consts.reaction
        r_fast64 = np.maximum(att.top_speed[receiver], _norm(att.vel[receiver]))
        r_, c_ = np.nonzero(rec_rel & (a_d2 > _border2(a_lim)))
        if len(r_):
            rec_rel[r_, c_] = _within_reach64(r_start64[r_], r_fast64[r_], xy[r_, c_], max_t[0, c_], consts.reaction)
        r_rows, r_cols = np.nonzero(rec_rel)
        r_who = receiver[r_rows]
        nr = len(r_who)

        first_rec = np.zeros((n, s))
        if nr > 128:
            t_lb = _reach_lower_bound64(r_start64[r_rows], r_fast64[r_rows], xy[r_rows, r_cols], consts.reaction)
            ub_act = clear_before[r_rows, r_cols] * _logistic(t_ball[0, r_cols] - t_lb, consts.timing_scale)
            def_at = np.prod(1.0 - pi_def, axis=0)
            heur = np.full((n, s), -1.0)
            heur[r_rows, r_cols] = ub_act * def_at[r_rows, r_cols]
            seed_c = np.argmax(heur, axis=1)
            has_seed = heur[rows, seed_c] >= 0.0
            score_lb = np.zeros(n) if score_floor is None else score_floor.copy()
            if has_seed.any():
                sr = rows[has_seed]
                sc = seed_c[has_seed]
                sw = receiver[sr]
                t_s = reach_time_pairs(att, sw, xy[sr, sc], consts.reaction, t_cap=max_t[0, sc] + 1.0)
                fr_s = _logistic(t_ball[0, sc] - t_s, consts.timing_scale) * _eval_beaten(sr, sc, t_s)
                first_rec[sr, sc] = fr_s
                score_lb[sr] = np.maximum(score_lb[sr], clear_before[sr, sc] * fr_s)
            keep = ub_act >= score_lb[r_rows] - 1e-12
            if keep.any():
                r_rows, r_cols, r_who = r_rows[keep], r_cols[keep], r_who[keep]
                t_r = reach_time_pairs(att, r_who, xy[r_rows, r_cols], consts.reaction, t_cap=max_t[0, r_cols] + 1.0)
                pi_r_act = _logistic(t_ball[0, r_cols] - t_r, consts.timing_scale)
                first_rec[r_rows, r_cols] = pi_r_act * _eval_beaten(r_rows, r_cols, t_r)
        elif nr:
            t_r = reach_time_pairs(att, r_who, xy[r_rows, r_cols], consts.reaction, t_cap=max_t[0, r_cols] + 1.0)
            pi_r_act = _logistic(t_ball[0, r_cols] - t_r, consts.timing_scale)
            first_rec[r_rows, r_cols] = pi_r_act * _eval_beaten(r_rows, r_cols, t_r)

        score_rec = clear_before * first_rec
        arrival = np.argmax(score_rec, axis=1)
        reach_p = score_rec[rows, arrival]
        clear_at = clear_before[rows, arrival]
        first_at = first_rec[rows, arrival]

    arr_speed = placed.speed[rows, arrival]
    arr_height = z[rows, arrival]
    bounce_now = placed.bouncing[rows, arrival]
    runner_speed = _norm(att.vel[receiver])
    ctrl = control_chance(control_base, arr_speed, arr_height, bounce_now, runner_speed, consts)

    offside = offside_mask(scene, consts.offside_tolerance)[receiver]
    p = np.where(offside, 0.0, reach_p * ctrl)

    k = np.arange(s)[None]
    defender_at = 1 - np.prod(1 - pi_def[:, rows, arrival], axis=0)
    after = np.concatenate([clear_before[:, 1:], clear_before[:, -1:]], axis=1)
    intercept = np.where(k < arrival[:, None], clear_before - after, 0.0)

    # Where the ball is lost: the interception mass at each sample before the arrival point, the rest at the arrival.
    weights = intercept.copy()
    weights[rows, arrival] = np.maximum(0.0, 1 - weights.sum(axis=1) - p)
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)

    intercept[rows, arrival] = clear_at * (1 - first_at) * defender_at
    unclaimed = clear_at * (1 - first_at) * (1 - defender_at)
    return PassOutcome(p, receiver, samples[arrival], weights, offside, samples, intercept, reach_p, ctrl, unclaimed)


def calibrated_p(p: float, mapping: tuple[float, float, float], distance_term: float = 0.0) -> float:
    """The beta calibration map, ``sigmoid(c + a ln p - b ln(1 - p) + distance_term)``; 0 and 1 stay 0 and 1, and the
    identity map with no distance term changes nothing. ``distance_term`` is the shot map's ``shot_p_distance`` times
    the shot distance (0 for a pass)."""
    a, b, c = mapping
    if ((a, b, c) == (1.0, 1.0, 0.0) and distance_term == 0.0) or p <= 0.0 or p >= 1.0:
        return p
    z = c + a * math.log(p) - b * math.log1p(-p) + distance_term
    return 0.5 + 0.5 * math.tanh(0.5 * z)


# --------------------------------------------------------------------------------------------------------------------
# Shots
# --------------------------------------------------------------------------------------------------------------------


def selection_factor(distance: float, logit: tuple[float, float], sigma: float) -> float:
    """``rho(d) = q / Phi(sigma + Phi^-1(q))`` in (0, 1], ``q = sigmoid(a + b d)``: the share of the mapped shot ``P``
    a shot keeps when it is not chosen. Taken shots are the ones whose unseen quality ``eps ~ N(0, sigma^2)`` cleared
    the share ``q``; ``E[e^eps | taken] / E[e^eps]`` is the inverse of ``rho``. ``sigma = 0`` gives 1."""
    if sigma < 0.0:
        raise ValueError(f"shot_select_sigma must be >= 0, got {sigma}")
    if sigma == 0.0:
        return 1.0
    z = logit[0] + logit[1] * distance
    q = min(1.0 - 1e-12, max(1e-12, 0.5 + 0.5 * math.tanh(0.5 * z)))
    return min(1.0, q / float(normal_cdf(sigma + float(normal_quantile(q)))))


def keeper_need_time(lateral: np.ndarray, consts: EngineConstants) -> np.ndarray:
    """Time after the shot the goalkeeper needs to cover ``lateral`` metres: reaction, one side step, then a dive."""
    lateral = np.abs(lateral)
    step = (
        consts.keeper_reaction + consts.keeper_step_time * np.minimum(lateral, consts.keeper_step) / consts.keeper_step
    )
    dive_span = consts.keeper_dive_reach - consts.keeper_step
    dive_t = consts.keeper_dive_time - consts.keeper_reaction - consts.keeper_step_time
    dive = consts.keeper_reaction + consts.keeper_step_time + dive_t * (lateral - consts.keeper_step) / dive_span
    beyond = consts.keeper_dive_time + (lateral - consts.keeper_dive_reach) / consts.keeper_beyond_speed
    return np.where(lateral <= consts.keeper_step, step, np.where(lateral <= consts.keeper_dive_reach, dive, beyond))


@dataclass(frozen=True)
class ShotOutcome:
    """Per path: ``P`` and the chance of each failure mode, plus where they happen. ``blocker`` is the defender
    most likely to block and ``block_k`` the sample of his best chance; ``save_k`` is the first sample past the
    goalkeeper's line (``-1`` when the ball never crosses it), and ``save_at`` and ``save_t`` the crossing point and
    time, interpolated between the samples around it."""

    p: np.ndarray
    off_target: np.ndarray
    blocked: np.ndarray
    saved: np.ndarray
    blocker: np.ndarray
    block_k: np.ndarray
    save_k: np.ndarray
    save_at: np.ndarray
    save_t: np.ndarray


def evaluate_shots(scene: Scene, paths: np.ndarray, consts: EngineConstants, keeper_delay=0.0) -> ShotOutcome:
    """Per path ``(n, S, 3)``: on target, not blocked, not saved; also the chance of each failure mode. A path off
    target is blocked and reached by the keeper by the same tests; only what nobody touches stays off target.

    ``keeper_delay`` (scalar or per path) is added to the goalkeeper's need time: a keeper still on the ground.
    """
    n = len(paths)
    xy = paths[..., :2]
    z = paths[..., 2]
    d_line = PITCH_X - xy[..., 0]
    cross = np.argmax(d_line <= 0, axis=1)
    crosses = (d_line <= 0).any(axis=1)
    rows = np.arange(n)
    # Interpolate the goal-line crossing between the samples around it.
    k1 = np.maximum(cross, 1)
    k0 = k1 - 1
    x0, x1 = xy[rows, k0, 0], xy[rows, k1, 0]
    frac_goal = np.clip((PITCH_X - x0) / np.maximum(x1 - x0, 1e-9), 0, 1)
    y_goal = xy[rows, k0, 1] + frac_goal * (xy[rows, k1, 1] - xy[rows, k0, 1])
    z_goal = z[rows, k0] + frac_goal * (z[rows, k1] - z[rows, k0])
    on_target = crosses & (np.abs(y_goal - GOAL_Y) <= GOAL_INNER_HALF_WIDTH) & (z_goal <= GOAL_INNER_HEIGHT)

    # A block needs a sample before the goal line: read only up to the latest crossing.
    s_end = max(int(cross.max()), 1) if crosses.all() else paths.shape[1]
    t = SAMPLE_TIMES[None, :s_end]
    before_goal = (np.arange(s_end)[None] < cross[:, None]) | ~crosses[:, None]
    before_goal[:, 0] = False
    dfn = scene.defenders
    outfield_idx = np.flatnonzero(~dfn.is_gk)
    block = np.zeros(n)
    blocker = np.zeros(n, int)
    block_k = np.zeros(n, int)
    if len(outfield_idx):
        xy_s = xy[:, :s_end]
        near_z = z[:, :s_end] <= consts.playable_height
        # Fast bounding-box prune of defenders far from all shot paths (100% exact!)
        max_reach = (
            consts.block_reach
            + max(float(SAMPLE_TIMES[s_end - 1]) + 12.0 * consts.block_timing_scale - consts.block_reaction, 0.0)
            * consts.block_lunge_speed
        )
        max_reach = max(max_reach, consts.block_body)
        dpos = dfn.pos[outfield_idx]
        x_lo, x_hi = float(xy_s[..., 0].min()) - max_reach, float(xy_s[..., 0].max()) + max_reach
        y_lo, y_hi = float(xy_s[..., 1].min()) - max_reach, float(xy_s[..., 1].max()) + max_reach
        in_box_d = (dpos[:, 0] >= x_lo) & (dpos[:, 0] <= x_hi) & (dpos[:, 1] >= y_lo) & (dpos[:, 1] <= y_hi)
        if in_box_d.any():
            act_d = outfield_idx[in_box_d]
            apos = dpos[in_box_d]
            dx_b = apos[:, None, None, 0] - xy_s[None, :, :, 0]
            dy_b = apos[:, None, None, 1] - xy_s[None, :, :, 1]
            d_perp = np.sqrt(dx_b * dx_b + dy_b * dy_b)
            move = np.maximum(0.0, d_perp - consts.block_reach)
            t_need = consts.block_reaction + move / consts.block_lunge_speed
            in_way = (d_perp <= consts.block_body) & near_z[None]
            timed = _logistic(t[None] - t_need, consts.block_timing_scale) * near_z[None]
            chance = np.where(before_goal[None], np.maximum(np.where(in_way, consts.block_body_chance, 0.0), timed), 0.0)
            ch_max = chance.max(axis=2)
            block = 1.0 - np.prod(1.0 - ch_max, axis=0)
            best = np.argmax(ch_max, axis=0)
            block_k = np.argmax(chance[best, rows], axis=1)
            blocker = act_d[best]
        else:
            blocker[:] = outfield_idx[0]

    save = np.zeros(n)
    save_k = np.full(n, -1)
    save_at = np.zeros((n, 3))
    save_t = np.zeros(n)
    if dfn.is_gk.any():
        gk = dfn.pos[np.argmax(dfn.is_gk)]
        # PRD §6.1: the keeper's save plane is parallel to the goal line through his tracked position.
        d_gk = gk[0] - xy[..., 0]
        g = np.argmax(d_gk <= 0, axis=1)
        reaches = (d_gk <= 0).any(axis=1) & (d_gk[:, 0] > 0)
        # The crossing of the keeper's plane, between the last sample before it and the first past it.
        g0 = np.maximum(g - 1, 0)
        before, after = d_gk[rows, g0], d_gk[rows, g]
        frac = np.clip(before / np.maximum(before - after, 1e-9), 0, 1)[:, None]
        save_at = paths[rows, g0] + frac * (paths[rows, g] - paths[rows, g0])
        save_t = SAMPLE_TIMES[g0] + frac[:, 0] * (SAMPLE_TIMES[g] - SAMPLE_TIMES[g0])
        reaches = reaches & (save_at[:, 0] <= PITCH_X + 1e-6)
        lat = np.hypot(save_at[:, 0] - gk[0], save_at[:, 1] - gk[1])
        need = keeper_need_time(lat, consts) + keeper_delay
        save = np.where(
            reaches & (save_at[:, 2] <= consts.keeper_reach_height),
            _logistic(save_t - need, consts.keeper_timing_scale),
            0.0,
        )
        save_k = np.where(reaches, g, -1)
        # A ball above his reach where it crosses his plane, such as a chip over an off-line keeper, is not saved.
    # A shot going wide meets the same blockers and the same keeper: a touch deflects it, on target or not.
    p = on_target * (1 - block) * (1 - save)
    return ShotOutcome(
        p, ~on_target * (1 - block) * (1 - save), block, (1 - block) * save, blocker, block_k, save_k, save_at, save_t
    )


def on_target_share(aim, sigma) -> np.ndarray:
    """The share of a normal spread ``sigma`` around ``aim`` ``(y, z)`` that crosses between the posts and under the
    bar, elementwise over aims ``(..., 2)`` and spreads ``(...)``."""
    aim = np.asarray(aim, float)
    sigma = np.asarray(sigma, float)
    lateral = normal_cdf((GOAL_Y + GOAL_INNER_HALF_WIDTH - aim[..., 0]) / sigma) - normal_cdf(
        (GOAL_Y - GOAL_INNER_HALF_WIDTH - aim[..., 0]) / sigma
    )
    return lateral * normal_cdf((GOAL_INNER_HEIGHT - aim[..., 1]) / sigma)


def off_target_nodes(aim: tuple[float, float], sigma: float) -> list[tuple[tuple[float, float], float]]:
    """The off-target share of a normal spread ``sigma`` around ``aim`` ``(y, z)`` on nodes ``((y, z), mass)``:
    three lateral nodes in each tail beside the posts (at the aim's height) and three under the posts above the bar
    (at the median height of that part). The masses sum to ``1 - on_target_share``."""
    lo, hi = GOAL_Y - GOAL_INNER_HALF_WIDTH, GOAL_Y + GOAL_INNER_HALF_WIDTH
    out = []
    for a, b in ((-math.inf, lo), (hi, math.inf)):
        ys, mass = truncated_nodes(aim[0], sigma, a, b)
        out += [((float(y), aim[1]), float(w * mass)) for y, w in zip(ys, GH_WEIGHTS, strict=True)]
    ys, inside = truncated_nodes(aim[0], sigma, lo, hi)
    zs, over = truncated_nodes(aim[1], sigma, GOAL_INNER_HEIGHT, math.inf)
    out += [((float(y), float(zs[1])), float(w * inside * over)) for y, w in zip(ys, GH_WEIGHTS, strict=True)]
    return out


def _mirror_fair_pick(score: np.ndarray, aims: np.ndarray, origin: np.ndarray, scene: Scene) -> int:
    """The best ``score``; exact ties (such as every aim blocked) go to the aim farthest across from the goalkeeper,
    then the one on the shooter's side, then the lowest, so a reflected scene picks the reflected aim."""
    tied = np.flatnonzero(score == score.max())
    if len(tied) == 1:
        return int(tied[0])
    dfn = scene.defenders
    gk_y = float(dfn.pos[np.argmax(dfn.is_gk), 1]) if dfn.is_gk.any() else GOAL_Y
    y, z = aims[tied, 0], aims[tied, 1]
    order = np.lexsort((tied, z, np.abs(y - origin[1]), -np.abs(y - gk_y)))
    return int(tied[order[0]])


def default_shot_aims() -> list[tuple[float, float]]:
    """Candidate aim points ``(y, z)`` in the goal mouth: both low corners and both high corners, 0.6 m inside."""
    inner = GOAL_HALF_WIDTH - 0.6
    return [(GOAL_Y - inner, 0.4), (GOAL_Y + inner, 0.4), (GOAL_Y - inner, 1.8), (GOAL_Y + inner, 1.8)]


# --------------------------------------------------------------------------------------------------------------------
# Value and cost
# --------------------------------------------------------------------------------------------------------------------


def _closest_on_segment(q: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    u = np.clip((q - a) @ ab / max(float(ab @ ab), 1e-12), 0.0, 1.0)
    return a + u[:, None] * ab


def goal_side_targets(points: np.ndarray, point: np.ndarray, margin: float) -> tuple[np.ndarray, np.ndarray]:
    """For each of ``points`` ``(n, 2)``: whether it lies goal-side of ``point`` (in the triangle from ``point`` to the
    two posts, widened by ``margin``, and not behind ``point``), and the nearest goal-side position to it."""
    q = np.asarray(points, float).reshape(-1, 2)
    a = np.asarray(point, float)
    posts = (np.array([PITCH_X, GOAL_Y - GOAL_HALF_WIDTH]), np.array([PITCH_X, GOAL_Y + GOAL_HALF_WIDTH]))
    corners = (a, *posts)
    edges = [_closest_on_segment(q, corners[i], corners[(i + 1) % 3]) for i in range(3)]
    sides = [
        (corners[(i + 1) % 3] - corners[i])[0] * (q - corners[i])[:, 1]
        - (corners[(i + 1) % 3] - corners[i])[1] * (q - corners[i])[:, 0]
        for i in range(3)
    ]
    inside = np.all([sd >= 0 for sd in sides], axis=0) | np.all([sd <= 0 for sd in sides], axis=0)
    d = np.stack([np.hypot(*(q - e).T) for e in edges])
    near = np.stack(edges)[np.argmin(d, axis=0), np.arange(len(q))]
    dist = np.where(inside, 0.0, d.min(axis=0))
    toward = (q - near) / np.maximum(dist, 1e-9)[:, None]
    target = np.where((dist <= margin)[:, None], q, near + toward * margin)
    # Not behind the point: project onto the line through it, across the direction of the goal centre.
    ahead = np.array([PITCH_X, GOAL_Y]) - a
    ahead /= max(float(np.hypot(*ahead)), 1e-9)
    behind = np.minimum((target - a) @ ahead, 0.0)
    target = target - behind[:, None] * ahead
    return (dist <= margin) & (behind == 0.0), target


def defenders_beaten(scene: Scene, point: np.ndarray, time: float, consts: EngineConstants) -> int:
    """Opponent outfield players who are not goal-side of ``point`` and cannot get there within ``time`` seconds."""
    dfn = scene.defenders
    inside, targets = goal_side_targets(dfn.pos, point, consts.goal_side_margin)
    times = np.where(inside, 0.0, reach_time_pairs(dfn, np.arange(len(dfn)), targets, consts.reaction))
    return int(np.sum(~dfn.is_gk & (times > time)))


def attackers_out_of_position(scene: Scene, point: np.ndarray, consts: EngineConstants) -> int:
    """Our outfield players ahead of ``point`` who cannot get back goal-side of it within the recovery window."""
    return int(attackers_out_of_position_many(scene, np.asarray(point, float)[None], consts)[0])


def attackers_out_of_position_many(scene: Scene, points: np.ndarray, consts: EngineConstants) -> np.ndarray:
    """``attackers_out_of_position`` for each of ``points`` ``(m, 2)``, in one batched reach-time call."""
    att = scene.attackers
    pts = np.asarray(points, float).reshape(-1, 2)
    seg = np.array([0.0, GOAL_Y]) - pts
    targets = pts + seg / np.maximum(np.hypot(seg[:, 0], seg[:, 1]), 1e-9)[:, None] * 2.0
    ahead = (att.pos[:, 0][:, None] > pts[:, 0][None]) & ~att.is_gk[:, None]
    out = np.zeros(len(pts), int)
    who, cols = np.nonzero(ahead)
    if len(who):
        times = reach_time_pairs(att, who, targets[cols], consts.reaction)
        late = times > consts.recover_window
        if late.any():
            np.add.at(out, cols[late], 1)
    return out


def attackers_out_of_position_scenes(
    scenes: list[Scene], scene_idx: np.ndarray, points: np.ndarray, consts: EngineConstants
) -> np.ndarray:
    """``attackers_out_of_position`` for each ``(scenes[scene_idx[j]], points[j])`` in ONE batched reach-time call."""
    pts = np.asarray(points, float).reshape(-1, 2)
    m = len(pts)
    if m == 0:
        return np.zeros(0, int)
    seg = np.array([0.0, GOAL_Y]) - pts
    targets = pts + seg / np.maximum(np.hypot(seg[:, 0], seg[:, 1]), 1e-9)[:, None] * 2.0
    # Stack all scenes' attacking teams into one Team so all (player, point) pairs run in one reach_time_pairs call
    atts = [s.attackers for s in scenes]
    n_att = len(atts[0])
    stacked = Team(
        np.concatenate([t.pos for t in atts]),
        np.concatenate([t.vel for t in atts]),
        np.concatenate([t.top_speed for t in atts]),
        np.concatenate([t.max_acc for t in atts]),
        np.concatenate([t.max_dec for t in atts]),
        np.concatenate([t.is_gk for t in atts]),
    )
    all_x = stacked.pos[:, 0].reshape(len(scenes), n_att)
    all_gk = stacked.is_gk.reshape(len(scenes), n_att)
    ahead = (all_x[scene_idx] > pts[:, 0:1]) & ~all_gk[scene_idx]  # (m, n_att)
    pt_i, pl_i = np.nonzero(ahead)
    out = np.zeros(m, int)
    if len(pt_i):
        who = scene_idx[pt_i] * n_att + pl_i
        times = reach_time_pairs(stacked, who, targets[pt_i], consts.reaction)
        late = times > consts.recover_window
        if late.any():
            np.add.at(out, pt_i[late], 1)
    return out


def pass_values_batch(
    scene: Scene, points: np.ndarray, times: np.ndarray, futures: list, consts: EngineConstants, model: ValueModel
) -> np.ndarray:
    """``pass_value`` for ``m`` pass options in ONE batched ``reach_time_pairs`` call."""
    pts = np.asarray(points, float).reshape(-1, 2)
    m = len(pts)
    if m == 0:
        return np.zeros(0, float)
    shapes = [scene if f is None else f.at(float(t)) for f, t in zip(futures, times, strict=True)]
    budgets = np.array([float(t) if f is None else consts.touch_time for f, t in zip(futures, times, strict=True)])
    n_att = len(shapes[0].attackers)
    n_def = len(shapes[0].defenders)
    n_tot = n_att + n_def
    n_disc = len(_PC_DISC)

    # Stack all m arrival scenes into one joint Team (m * n_tot players)
    joint_pos = np.concatenate([np.concatenate([s.attackers.pos, s.defenders.pos]) for s in shapes])
    joint_vel = np.concatenate([np.concatenate([s.attackers.vel, s.defenders.vel]) for s in shapes])
    joint_top = np.concatenate([np.concatenate([s.attackers.top_speed, s.defenders.top_speed]) for s in shapes])
    joint_acc = np.concatenate([np.concatenate([s.attackers.max_acc, s.defenders.max_acc]) for s in shapes])
    joint_dec = np.concatenate([np.concatenate([s.attackers.max_dec, s.defenders.max_dec]) for s in shapes])
    joint_gk = np.concatenate([np.concatenate([s.attackers.is_gk, s.defenders.is_gk]) for s in shapes])
    stacked = Team(joint_pos, joint_vel, joint_top, joint_acc, joint_dec, joint_gk)

    # 1) Defenders beaten targets (only defenders not already inside and not GK)
    db_who_parts, db_tgt_parts, db_opt_parts = [], [], []
    for k, (sh, pt) in enumerate(zip(shapes, pts, strict=True)):
        if n_def == 0:
            continue
        inside, targets = goal_side_targets(sh.defenders.pos, pt, consts.goal_side_margin)
        need = ~inside & ~sh.defenders.is_gk
        if need.any():
            d_idx = np.flatnonzero(need)
            db_who_parts.append(k * n_tot + n_att + d_idx)
            db_tgt_parts.append(targets[d_idx])
            db_opt_parts.append(np.full(len(d_idx), k, int))
    db_who = np.concatenate(db_who_parts) if db_who_parts else np.zeros(0, int)
    db_tgt = np.concatenate(db_tgt_parts) if db_tgt_parts else np.zeros((0, 2))
    db_opt = np.concatenate(db_opt_parts) if db_opt_parts else np.zeros(0, int)

    # 2) Pitch control disc points (all m options * n_tot players * 19 disc points)
    if n_def > 0:
        disc_pts = np.clip(pts[:, None, :] + _PC_DISC[None, :, :], (0.0, 0.0), (PITCH_X, PITCH_Y))  # (m, 19, 2)
        base_k = np.arange(m)[:, None, None] * n_tot
        pc_who = (base_k + np.arange(n_tot)[None, :, None] + np.zeros((1, 1, n_disc), int)).ravel()
        pc_tgt = np.broadcast_to(disc_pts[:, None, :, :], (m, n_tot, n_disc, 2)).reshape(-1, 2)
        all_who = np.concatenate([db_who, pc_who])
        all_tgt = np.concatenate([db_tgt, pc_tgt])
    else:
        all_who = db_who
        all_tgt = db_tgt

    all_t = reach_time_pairs(stacked, all_who, all_tgt, consts.reaction)
    n_db = len(db_who)
    beaten = np.zeros(m, int)
    if n_db:
        late = all_t[:n_db] > budgets[db_opt]
        if late.any():
            np.add.at(beaten, db_opt[late], 1)

    if n_def > 0:
        pc_t = all_t[n_db:].reshape(m, n_tot, n_disc)
        t_att = pc_t[:, :n_att, :].min(axis=1)
        t_def = pc_t[:, n_att:, :].min(axis=1)
        control = _logistic(t_def - t_att, consts.timing_scale) @ _PC_DISC_WEIGHTS
    else:
        control = np.ones(m)

    ix, iy = xt_cell(pts[:, 0], pts[:, 1])
    v = 100.0 * model.xt[ix, iy] * control * np.exp(consts.beta_v * beaten)
    return np.minimum(consts.value_cap, v / model.z_v[ix, iy])


def pitch_control(scene: Scene, point: np.ndarray, consts: EngineConstants) -> float:
    """Attacking pitch control at ``point``: the logistic of the fastest defender's minus the fastest attacker's time."""
    t_att = reach_time(scene.attackers, point[None], consts.reaction)[:, 0]
    t_def = reach_time(scene.defenders, point[None], consts.reaction)[:, 0]
    if len(t_def) == 0:
        return 1.0
    return float(_logistic(np.array(t_def.min() - t_att.min()), consts.timing_scale))


def _disc_offsets(radius: float) -> tuple[np.ndarray, np.ndarray]:
    """Points of a disc (centre, a ring of 6 at half the radius, a ring of 12 at the radius) and their area weights."""
    rings = [(0.0, 1, 0.25 * radius), (0.5 * radius, 6, 0.75 * radius), (radius, 12, radius)]
    pts, w = [], []
    prev = 0.0
    for r, n, outer in rings:
        ang = np.arange(n) * 2 * math.pi / n
        pts.append(np.column_stack([r * np.cos(ang), r * np.sin(ang)]))
        w.append(np.full(n, (outer**2 - prev**2) / n))
        prev = outer
    w = np.concatenate(w)
    return np.concatenate(pts), w / w.sum()


PC_DISC_RADIUS = 5.0
_PC_DISC, _PC_DISC_WEIGHTS = _disc_offsets(PC_DISC_RADIUS)


def pitch_control_disc(scene: Scene, point: np.ndarray, consts: EngineConstants) -> float:
    """Mean attacking pitch control over the 5 m disc around ``point`` (DEFAULT): the space after the reception."""
    if len(scene.defenders) == 0:
        return 1.0
    pts = np.clip(np.asarray(point, float) + _PC_DISC, (0.0, 0.0), (PITCH_X, PITCH_Y))
    times = reach_time(scene.attackers + scene.defenders, pts, consts.reaction)
    n_att = len(scene.attackers)
    t_att, t_def = times[:n_att].min(axis=0), times[n_att:].min(axis=0)
    return float(_PC_DISC_WEIGHTS @ _logistic(t_def - t_att, consts.timing_scale))


# --------------------------------------------------------------------------------------------------------------------
# Scene features (the scene-value model reads these)
# --------------------------------------------------------------------------------------------------------------------

CONE_HALF_ANGLE = math.radians(30.0)
CONE_ANGLES = np.linspace(-CONE_HALF_ANGLE, CONE_HALF_ANGLE, 5)
GOAL_CENTRE = np.array([PITCH_X, GOAL_Y])


def cone_points(point: np.ndarray, radius: float) -> np.ndarray:
    """Points of the cone from ``point`` toward the goal centre, every 2.5 m out to ``radius``."""
    ahead = GOAL_CENTRE - point
    base = math.atan2(ahead[1], ahead[0])
    dists = np.arange(2.5, radius + 1e-9, 2.5)
    ang = base + CONE_ANGLES
    pts = point + dists[:, None, None] * np.stack([np.cos(ang), np.sin(ang)], axis=-1)[None]
    return np.clip(pts.reshape(-1, 2), (0.0, 0.0), (PITCH_X, PITCH_Y))


def space_ahead(scene: Scene, point: np.ndarray, radius: float, consts: EngineConstants) -> float:
    """The share of the cone toward goal that our fastest player reaches before theirs."""
    pts = cone_points(point, radius)
    t_att = reach_time(scene.attackers, pts, consts.reaction).min(axis=0)
    if len(scene.defenders) == 0:
        return 1.0
    t_def = reach_time(scene.defenders, pts, consts.reaction).min(axis=0)
    return float(np.mean(t_att < t_def))


def point_features(point: np.ndarray) -> dict[str, float]:
    dx, dy = PITCH_X - point[0], abs(point[1] - GOAL_Y)
    angle = math.atan2(2 * GOAL_HALF_WIDTH * dx, dx * dx + dy * dy - GOAL_HALF_WIDTH**2) % math.pi
    return {"goal_distance": float(math.hypot(dx, dy)), "goal_angle": float(angle)}


def scene_features_many(
    scene: Scene, points: np.ndarray, receivers: np.ndarray, kick_x: float, budget, consts: EngineConstants
) -> np.ndarray:
    """The ``SCENE_FEATURES`` columns ``(m, 12)`` at each of ``points`` ``(m, 2)`` for the team attacking towards
    ``x = PITCH_X``: ``receivers[j]`` is its player who gets the ball at point ``j``, ``kick_x`` where the ball was
    kicked, and ``budget`` (scalar or ``(m,)``) the DefendersBeaten time. Reach times run in one batch per team."""
    pts = np.asarray(points, float).reshape(-1, 2)
    m = len(pts)
    dfn, att = scene.defenders, scene.attackers
    field_rows = np.flatnonzero(~dfn.is_gk)
    pos, vel = dfn.pos[field_rows], dfn.vel[field_rows]
    k = len(pos)
    out = np.zeros((m, len(SCENE_FEATURES)))
    col = {name: j for j, name in enumerate(SCENE_FEATURES)}
    to_goal = GOAL_CENTRE - pts
    to_goal /= np.maximum(np.hypot(to_goal[:, 0], to_goal[:, 1]), 1e-9)[:, None]
    out[:, col["receiver_to_goal"]] = np.sum(att.vel[np.asarray(receivers, int)] * to_goal, axis=1)
    out[:, col["att_ahead"]] = np.sum(att.pos[:, 0][None] > pts[:, :1], axis=1)
    cones = np.stack([cone_points(p, 10.0) for p in pts])  # the first 10 points of each are its 5 m cone
    t_att = reach_time(att, cones, consts.reaction).min(axis=0)
    t_def = reach_time(dfn, cones, consts.reaction).min(axis=0) if len(dfn) else np.full_like(t_att, np.inf)
    ours = t_att < t_def
    out[:, col["space_5m"]] = ours[:, : len(CONE_ANGLES) * 2].mean(axis=1)
    out[:, col["space_10m"]] = ours.mean(axis=1)
    if k == 0:
        out[:, col["nearest_def"]] = 50.0
        out[:, col["line_height"]] = 0.0
        return out
    gap = pts[:, None] - pos[None]
    dist = np.hypot(gap[..., 0], gap[..., 1])
    near = np.argmin(dist, axis=1)
    rows = np.arange(m)
    out[:, col["nearest_def"]] = dist[rows, near]
    out[:, col["closing_speed"]] = np.sum(vel[near] * gap[rows, near], axis=1) / np.maximum(dist[rows, near], 1e-9)
    sides = [goal_side_targets(pos, p, consts.goal_side_margin) for p in pts]
    inside = np.stack([a for a, _ in sides])
    targets = np.stack([t for _, t in sides])
    out[:, col["def_goal_side"]] = inside.sum(axis=1)
    who = np.tile(field_rows, m)
    times = reach_time_pairs(dfn, who, targets.reshape(-1, 2), consts.reaction).reshape(m, k)
    out[:, col["db"]] = np.sum(~inside & (times > np.asarray(budget, float).reshape(-1, 1)), axis=1)
    out[:, col["def_bypassed"]] = np.sum((pos[:, 0][None] > kick_x) & (pos[:, 0][None] < pts[:, :1]), axis=1)
    out[:, col["line_height"]] = PITCH_X - np.sort(pos[:, 0])[-4:].mean()
    out[:, col["def_depth"]] = np.ptp(pos[:, 0])
    out[:, col["def_width"]] = np.std(pos[:, 1])
    return out


def scene_features(
    scene: Scene, point: np.ndarray, receiver: int, kick_x: float, budget: float, consts: EngineConstants
) -> dict[str, float]:
    """``scene_features_many`` at one point, by name."""
    row = scene_features_many(scene, np.asarray(point, float)[None], np.array([receiver]), kick_x, budget, consts)
    return dict(zip(SCENE_FEATURES, row[0].tolist(), strict=True))


def handed_over(scene: Scene, holder: int) -> Scene:
    """The scene seen by the defending team: teams swapped and turned by a half-turn; ``holder`` indexes the new
    attackers."""

    def turn(team: Team) -> Team:
        return replace(team, pos=np.array([PITCH_X, PITCH_Y]) - team.pos, vel=-team.vel)

    return Scene(turn(scene.defenders), turn(scene.attackers), holder)


def pass_value(
    scene: Scene, point: np.ndarray, time: float, consts: EngineConstants, model: ValueModel, future=None
) -> float:
    """``V = min(cap, 100 xT PC exp(beta_v DefendersBeaten) / Z_v(cell))`` at the arrival point.

    ``future`` (a ``SceneFuture``) gives ``Ŝ(time)``: DefendersBeaten reads it with the first-touch window, and
    PC_att is the mean over the 5 m disc around the arrival point. Without it both read the frame, with reach times
    counted from the frame up to the arrival.
    """
    if future is None:
        beaten = defenders_beaten(scene, point, time, consts)
        control = pitch_control_disc(scene, point, consts)
    else:
        shape = future.at(time)
        beaten = defenders_beaten(shape, point, consts.touch_time, consts)
        control = pitch_control_disc(shape, point, consts)
    ix, iy = xt_cell(point[0], point[1])
    v = 100 * model.xt[ix, iy] * control * math.exp(consts.beta_v * beaten)
    return float(min(consts.value_cap, v / model.z_v[ix, iy]))


def turnover_cost(scene: Scene, point: np.ndarray, consts: EngineConstants, model: ValueModel) -> float:
    """The opponent's threat after winning the ball at ``point``, with our players caught out of position."""
    return float(turnover_costs(scene, np.asarray(point, float)[None], consts, model)[0])


def turnover_costs(
    scene: Scene, points: np.ndarray, consts: EngineConstants, model: ValueModel, future=None, times=None
) -> np.ndarray:
    """``cost_opp(r, t) = min(cap, 100 xT_opp(r) exp(beta_c OOP(r; Ŝ(t))) / Z_c(cell))`` at each of ``points``
    ``(m, 2)``. With a ``future`` our players start from ``future.at(times[j])``; without one, from the frame."""
    pts = np.asarray(points, float).reshape(-1, 2)
    if future is None:
        out = attackers_out_of_position_many(scene, pts, consts)
    else:
        times = np.broadcast_to(np.asarray(times, float), len(pts))
        out = np.zeros(len(pts), int)
        for t in np.unique(times):
            rows = times == t
            out[rows] = attackers_out_of_position_many(future.at(float(t)), pts[rows], consts)
    ix, iy = xt_cell(PITCH_X - pts[:, 0], PITCH_Y - pts[:, 1])
    c = 100 * model.xt[ix, iy] * np.exp(consts.beta_c * out) / model.z_c[ix, iy]
    return np.minimum(consts.value_cap, c)


LOSS_QUANTILES = (0.125, 0.375, 0.625, 0.875)


def pass_failure_cost(
    scene: Scene,
    points: np.ndarray,
    weights: np.ndarray,
    consts: EngineConstants,
    model: ValueModel,
    future=None,
    times=None,
) -> float:
    """``C`` of a pass: the weighted mean of the turnover cost at each point where the ball can be lost.

    Every loss point keeps its own cost. The weighted mean of the points is never costed: the mean of two
    interception lanes can be a point where nobody wins the ball. With a ``future`` each loss point at time
    ``times[j]`` reads ``Ŝ`` at the nearest of the 4 quantiles of the loss mass over time (PRD §6.1 queries).
    """
    w = np.asarray(weights, float)
    keep = w > 1e-9
    if not keep.any():
        return 0.0
    w = w[keep] / w[keep].sum()
    pts = np.asarray(points, float)[keep]
    if future is None:
        return float(max(0.0, w @ turnover_costs(scene, pts, consts, model)))
    snapped = loss_query_times(np.asarray(times, float)[keep], w)
    return float(max(0.0, w @ turnover_costs(scene, pts, consts, model, future, snapped)))


def loss_query_times(times: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Each loss time snapped to the nearest of the ``LOSS_QUANTILES`` of the loss mass over time (times ascending)."""
    q = times[np.minimum(np.searchsorted(np.cumsum(weights), LOSS_QUANTILES), len(times) - 1)]
    return q[np.argmin(np.abs(times[:, None] - q[None]), axis=1)]


def shot_cost(scene: Scene, modes: dict[str, float], consts: EngineConstants, model: ValueModel) -> float:
    """The closed-form branch cost of a shot: the expected result over goal kicks, corners, and rebounds to either
    side; it can be negative (the label floors it at 0, ``Engine._label_shot``)."""
    q = consts.shot_outcomes
    att = scene.attackers
    near = np.hypot(att.pos[:, 0] - PITCH_X, att.pos[:, 1] - GOAL_Y) <= q.attacker_radius
    near[scene.passer] = False
    n_near = min(int(near.sum()), 2)
    gk_pos = scene.defenders.pos[np.argmax(scene.defenders.is_gk)] if scene.defenders.is_gk.any() else None
    keeper_x, keeper_y = gk_pos if gk_pos is not None else (PITCH_X - 1.0, GOAL_Y)
    goal_kick = 100 * float(xt_opp_at(model.xt, keeper_x, keeper_y))
    # A blocked shot breaks loose near the shooter; a parried save breaks loose in the box.
    blocked_opp = turnover_cost(scene, scene.ball.astype(float), consts, model)
    parried_opp = turnover_cost(scene, np.array([PITCH_X - 11.0, GOAL_Y]), consts, model)
    corner = -100 * q.corner_goal_rate
    rebound_att = -100 * q.rebound_goal_rate

    total = sum(modes.values())
    if total <= 1e-12:
        return goal_kick
    off, blk, sav = (modes[k] / total for k in ("off_target", "blocked", "saved"))
    b_att = q.blocked_to_attacker[n_near]
    s_att = q.saved_to_attacker[n_near]
    cost_off = q.off_target_corner * corner + (1 - q.off_target_corner) * goal_kick
    cost_blk = q.blocked_corner * corner + b_att * rebound_att + (1 - q.blocked_corner - b_att) * blocked_opp
    cost_sav = (
        q.saved_held * goal_kick
        + q.saved_corner * corner
        + s_att * rebound_att
        + (1 - q.saved_held - q.saved_corner - s_att) * parried_opp
    )
    return float(off * cost_off + blk * cost_blk + sav * cost_sav)


# --------------------------------------------------------------------------------------------------------------------
# Labels
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PassPlan:
    """What a scene future needs from one labelled pass: its nominal path ``(N_SAMPLES, 3)``, the samples and loss
    weights ``P`` used, the receiver, the arrival sample and the interception mass over the samples
    (``PassOutcome.intercept``). A shot has receiver ``-1``: the ball stays loose."""

    path: np.ndarray
    samples: np.ndarray
    fail_weights: np.ndarray
    receiver: int
    arrival: int
    intercept: np.ndarray


def shot_plan(path: np.ndarray) -> PassPlan:
    """The plan of one shot path for ``Engine.futures``: no receiver and no loss weights; it ends where the
    ball crosses the goal line."""
    over = path[:, 0] >= PITCH_X
    arrival = int(np.argmax(over)) if over.any() else len(path) - 1
    return PassPlan(path, np.zeros(0, int), np.zeros(0), -1, arrival, np.zeros(0))


@dataclass(frozen=True)
class ShotContext:
    """One shot option after its launch choice: the quadrature paths, their weights and outcomes, the off-target
    weight of quadrature points with no path, and the aim ``(y, z)`` and execution spread they came from."""

    paths: np.ndarray
    weights: np.ndarray
    outcome: ShotOutcome | None
    missed: float
    aim: tuple[float, float]
    sigma: float


@dataclass(frozen=True)
class _ShotSpread:
    """A shot's launch choice and its spread: the context the event trees read, the calibrated ``P``, the failure
    modes, the launch ``(speed, angle)`` and the share of the spread on target."""

    shot: ShotContext
    p: float
    modes: dict[str, float]
    launch: tuple[float, float]
    on_target: float


class FailureTrees(Protocol):
    """The event trees that give ``C`` (PRD §6.1); ``halo_sport.event_trees.EventTrees`` implements them."""

    def pass_costs(
        self,
        engine: Engine,
        scene: Scene,
        futures: Sequence[SceneFuture | None],
        placed: PlacedPaths,
        outcome: PassOutcome,
        rows,
    ) -> np.ndarray: ...

    def shot_cost(self, engine: Engine, scene: Scene, future: SceneFuture | None, shot: ShotContext) -> float: ...


class Engine:
    """Labels options of a scene; holds the constants, the value model, the event trees that give ``C``, and
    optionally ``futures``: a callable ``futures(scene, plans: list[PassPlan]) -> list[SceneFuture]`` whose ``Ŝ(t)``
    each pass option's ``V``, ``C`` and event trees read, and each shot execution path's failure branches.

    Without ``trees``, ``C`` comes from the closed-form loss points and shot outcome shares.
    """

    def __init__(
        self,
        consts: EngineConstants | None = None,
        model: ValueModel | None = None,
        trees: FailureTrees | None = None,
        futures=None,
    ):
        self.consts = consts or EngineConstants()
        self.model = model or ValueModel()
        self.trees = trees
        self.futures = futures

    def label(self, scene: Scene, options: list[Option], future: SceneFuture | None = None) -> list[OptionLabel]:
        """Labels of every option. Pass options share one batched evaluation per stage. The event trees read the
        players at each branch end from ``future`` (the frame at the pass when it is ``None``).

        Raises ``ValueError`` on a nonfinite scene or aim, and on a nonfinite label. An option that cannot be
        played has ``feasible=False`` (its four numbers are zero and are not an outcome)."""
        check_finite_scene(scene)
        for option in options:
            if option.aim is not None and not np.isfinite(np.asarray(option.aim, float)).all():
                raise ValueError(f"option {option} has a nonfinite aim")
        labels = self._label(scene, options, future)
        for option, lab in zip(options, labels, strict=True):
            if not all(math.isfinite(x) for x in (lab.p, lab.v, lab.c, lab.ev)):
                raise ValueError(f"option {option} got a nonfinite label {lab}")
        return labels

    def _label(self, scene: Scene, options: list[Option], future: SceneFuture | None) -> list[OptionLabel]:
        labels: list[OptionLabel | None] = [None] * len(options)
        passes = []
        for i, option in enumerate(options):
            ball = BALL_TYPES[option.ball_type]
            if ball.is_shot:
                labels[i] = self._label_shot(scene, option, ball, future)
            else:
                passes.append(i)
        for i, label in zip(passes, self._label_passes(scene, [options[i] for i in passes], future), strict=True):
            labels[i] = label
        return labels

    def label_option(self, scene: Scene, option: Option, future: SceneFuture | None = None) -> OptionLabel:
        return self.label(scene, [option], future)[0]

    def _quadrature_paths(self, ball_name, launch_idx, origin, aim, sigma) -> PlacedPaths:
        """One launch re-solved for the 9 quadrature points around ``aim`` (lateral by along-path offsets)."""
        delta = aim - origin
        dist = float(np.hypot(*delta))
        along = delta / max(dist, 1e-9)
        lateral = np.array([-along[1], along[0]])
        targets = aim + QUAD_OFFSETS[:, :1] * sigma * lateral + QUAD_OFFSETS[:, 1:] * sigma * along
        too_close = np.hypot(*(targets - origin).T) < 1.0
        targets[too_close] = origin + along
        return perturbed_launch_paths(ball_name, launch_idx, origin, aim, targets, self.consts)

    def _label_passes(self, scene: Scene, options: list[Option], future: SceneFuture | None) -> list[OptionLabel]:
        """Pass labels: choose each option's launch among the paths it is kicked on (``solved_launches``) on the final
        sample grid, then average ``P`` over execution error."""
        consts = self.consts
        origin = scene.ball.astype(float)
        if len(scene.attackers) < 2:
            # The passer alone: no pass has a receiver.
            return [OptionLabel(0.0, 0.0, 0.0, 0.0, False, feasible=False) for _ in options]
        labels: list[OptionLabel | None] = [None] * len(options)
        live, parts, bases, spans = [], [], [], []
        for i, option in enumerate(options):
            ball = BALL_TYPES[option.ball_type]
            aim = np.asarray(option.aim, float)
            dist = float(np.hypot(*(aim - origin)))
            idx = candidate_launches(ball.name, dist, consts) if dist >= 1.0 else np.array([], int)
            if len(idx) == 0:
                labels[i] = OptionLabel(0.0, 0.0, 0.0, 0.0, False, feasible=False)
                continue
            idx, solved, speeds = solved_launches(ball.name, idx, origin, aim, consts)
            start = sum(len(p) for p in parts)
            parts.append(solved)
            bases.append(np.full(len(idx), ball.control))
            spans.append((start, start + len(idx)))
            live.append((i, ball, aim, dist, idx, speeds))
        if not live:
            return labels
        placed = _concat_paths(parts)
        all_bases = np.concatenate(bases)
        # Exact branch-and-bound seed pass for eval_nominal: evaluate 1 fast launch per option (<= 8 paths)
        # to obtain an exact per-option score_floor = (p_seed - LAUNCH_P_TIE) / max_ctrl, which prunes dead
        # defender & attacker tails across the remaining ~130 candidate launches with zero approximation!
        if len(placed) >= 24 and len(live) < len(placed):
            seed_rows = np.array([lo + int(0.75 * (hi - lo - 1)) for lo, hi in spans], int)
            seed_mask = np.zeros(len(placed), bool)
            seed_mask[seed_rows] = True
            rest_rows = np.flatnonzero(~seed_mask)
            seed_out = evaluate_passes(scene, placed.take(seed_rows), all_bases[seed_rows], consts, PASS_SAMPLES)
            s_floor = np.zeros(len(placed))
            for k_opt, ((_, ball, *_), (lo, hi)) in enumerate(zip(live, spans, strict=True)):
                p_lb = float(seed_out.p[k_opt])
                if p_lb > LAUNCH_P_TIE + 1e-5:
                    s_floor[lo:hi] = (p_lb - LAUNCH_P_TIE - 1e-5) / max(float(ball.control), consts.control_floor)
            rest_out = evaluate_passes(
                scene, placed.take(rest_rows), all_bases[rest_rows], consts, PASS_SAMPLES, score_floor=s_floor[rest_rows]
            )
            n_tot = len(placed)
            n_s = len(PASS_SAMPLES)
            nom_p = np.empty(n_tot)
            nom_rec = np.empty(n_tot, int)
            nom_arr = np.empty(n_tot, int)
            nom_fw = np.empty((n_tot, n_s))
            nom_off = np.empty(n_tot, bool)
            nom_int = np.empty((n_tot, n_s))
            nom_rp = np.empty(n_tot)
            nom_ct = np.empty(n_tot)
            nom_un = np.empty(n_tot)
            for idx_s, out_s in ((seed_rows, seed_out), (rest_rows, rest_out)):
                nom_p[idx_s] = out_s.p
                nom_rec[idx_s] = out_s.receiver
                nom_arr[idx_s] = out_s.arrival
                nom_fw[idx_s] = out_s.fail_weights
                nom_off[idx_s] = out_s.offside
                nom_int[idx_s] = out_s.intercept
                nom_rp[idx_s] = out_s.reach
                nom_ct[idx_s] = out_s.control
                nom_un[idx_s] = out_s.unclaimed
            nominal = PassOutcome(nom_p, nom_rec, nom_arr, nom_fw, nom_off, PASS_SAMPLES, nom_int, nom_rp, nom_ct, nom_un)
        else:
            nominal = evaluate_passes(scene, placed, all_bases, consts, PASS_SAMPLES)

        picks, q_parts, q_bases = [], [], []
        pressure = under_pressure(scene, consts)
        off_idx = np.array([j for j in range(len(QUAD_WEIGHTS)) if j != _QUAD_CENTRE], int)
        off_w = QUAD_WEIGHTS[off_idx]
        centre_w = float(QUAD_WEIGHTS[_QUAD_CENTRE])
        for (_, ball, aim, dist, idx, speeds), (lo, hi) in zip(live, spans, strict=True):
            pick = lo + pick_launch(placed.pos[lo:hi], nominal.p[lo:hi], origin, dist)
            launch = (float(speeds[pick - lo]), float(launch_table(ball.name, consts)[0][idx[pick - lo], 1]))
            sigma = execution_spread(ball.name, dist, launch[0], pressure, consts)
            qp = self._quadrature_paths(ball.name, int(idx[pick - lo]), origin, aim, sigma)
            q_parts.append(qp.take(off_idx))
            q_bases.append(np.full(len(off_idx), ball.control))
            picks.append((pick, launch))
        q_placed = _concat_paths(q_parts)
        q_base = np.concatenate(q_bases)
        # The centre quadrature node is the chosen launch itself (already evaluated in ``nominal`` at ``pick_rows``),
        # so evaluate only the 8 off-centre nodes and reuse ``nominal`` for the centre node, V and C!
        pick_rows = np.array([pick for pick, _ in picks], int)
        receivers = nominal.receiver[pick_rows]
        quad_off = evaluate_passes(scene, q_placed, q_base, consts, PASS_SAMPLES, np.repeat(receivers, len(off_idx)))
        q_p = quad_off.p.reshape(len(live), len(off_idx)) @ off_w + nominal.p[pick_rows] * centre_w
        futures = [future] * len(live)
        if future is None and self.futures is not None:
            plans = [
                PassPlan(
                    placed.pos[r],
                    nominal.samples,
                    nominal.fail_weights[r],
                    int(nominal.receiver[r]),
                    int(nominal.arrival[r]),
                    nominal.intercept[r],
                )  # fmt: skip
                for r in pick_rows
            ]
            futures = self.futures(scene, plans)
        tree_c = None if self.trees is None else self.trees.pass_costs(self, scene, futures, placed, nominal, pick_rows)
        # Batch pass_value across all non-offside options in ONE reach_time_pairs call
        live_rows = [int(r) for r in pick_rows]
        off_flags = [bool(nominal.offside[r]) for r in live_rows]
        on_ks = [k for k, off in enumerate(off_flags) if not off]
        if on_ks:
            arr_ks = [int(nominal.arrival[live_rows[k]]) for k in on_ks]
            arr_pts = np.stack([placed.pos[live_rows[k], ak, :2] for k, ak in zip(on_ks, arr_ks, strict=True)])
            arr_ts = np.array([float(SAMPLE_TIMES[ak]) for ak in arr_ks])
            on_vs = pass_values_batch(scene, arr_pts, arr_ts, [futures[k] for k in on_ks], consts, self.model)
            v_by_k = dict(zip(on_ks, on_vs.tolist(), strict=True))
        else:
            v_by_k = {}
        for k, ((i, *_), (_, launch), p) in enumerate(zip(live, picks, q_p, strict=True)):
            row = live_rows[k]
            c = None if tree_c is None else float(tree_c[k])
            labels[i] = self._pass_label(
                scene, placed.pos[row], nominal, row, float(p), launch, c, futures[k], v_by_k.get(k)
            )
        return labels

    def _pass_label(
        self, scene, path, nominal: PassOutcome, pick: int, p: float, launch, tree_c: float | None = None, future=None,
        precomputed_v: float | None = None,
    ) -> OptionLabel:
        """``V`` at the arrival point and ``C`` over the places the ball can be lost, for the chosen launch."""
        consts = self.consts
        receiver = int(nominal.receiver[pick])
        arrival_k = int(nominal.arrival[pick])
        arrival = path[arrival_k, :2]
        t_arr = float(SAMPLE_TIMES[arrival_k])
        offside = bool(nominal.offside[pick])
        p = calibrated_p(p, consts.pass_p_map)
        if offside:
            v = 0.0
            c = float(min(consts.value_cap, 100 * xt_opp_at(self.model.xt, *scene.attackers.pos[receiver])))
        else:
            v = pass_value(scene, arrival, t_arr, consts, self.model, future) if precomputed_v is None else precomputed_v
            c = (
                pass_failure_cost(
                    scene,
                    path[nominal.samples, :2],
                    nominal.fail_weights[pick],
                    consts,
                    self.model,
                    future,
                    SAMPLE_TIMES[nominal.samples],
                )  # fmt: skip
                if tree_c is None
                else max(0.0, tree_c)
            )
        return OptionLabel(
            p,
            v,
            c,
            p * v - (1 - p) * c,
            False,
            receiver=receiver,
            arrival=(float(arrival[0]), float(arrival[1])),
            arrival_time=t_arr,
            offside=offside,
            launch=(float(launch[0]), float(launch[1])),
        )

    def _shot_paths(self, ball: BallType, origin: np.ndarray, aims) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """For each aim ``(y, z)`` of ``aims`` and each speed of the ball type, the launch angle whose path crosses
        the goal line nearest to the aim on its side of the bar: the aim's index, the launch row and the placed path of each, by aim and then
        by speed. These nominal paths pick the aim and the launch; ``P`` comes from the spread's nodes
        (``shot_node_paths``)."""
        flat_d, flat_z, stride, n_grid, n_samples, speed_groups = _shot_launch_meta(ball.name, self.consts)
        aims = np.asarray(aims, float).reshape(-1, 2)
        n_aims = len(aims)
        targets = np.stack([np.full(n_aims, PITCH_X), aims[:, 0]], -1)
        dist = np.hypot(targets[:, 0] - origin[0], targets[:, 1] - origin[1])
        base = n_samples * np.arange(n_grid)[None]
        k = np.searchsorted(flat_d, dist[:, None] + stride * np.arange(n_grid)[None]) - base
        reached = k < n_samples
        z_at = flat_z[base + np.minimum(k, n_samples - 1)]
        err = np.where(reached & same_side_of_bar(z_at, aims[:, 1:]), np.abs(z_at - aims[:, 1:]), np.inf)
        aim_at, idx = [], []
        if isinstance(speed_groups, np.ndarray):
            # Rectangular (n_speeds, n_angles): vectorized argmin across ALL speeds in one shot!
            n_sp, n_ang = speed_groups.shape
            err_3d = err[:, speed_groups]  # (n_aims, n_sp, n_ang)
            b_ang = np.argmin(err_3d, axis=2)  # (n_aims, n_sp)
            best_row = speed_groups[np.arange(n_sp)[None], b_ang]
            best_err = err_3d[np.arange(n_aims)[:, None], np.arange(n_sp)[None], b_ang]
            ok_a, ok_s = np.nonzero(np.isfinite(best_err))
            if len(ok_a) == 0:
                return np.zeros(0, int), np.zeros(0, int), np.zeros((0, N_SAMPLES, 3))
            aim_at = ok_a
            idx = best_row[ok_a, ok_s]
            return aim_at, idx, place_paths(ball.name, idx, origin, targets[aim_at], self.consts).pos
        for rows in speed_groups:
            best = rows[np.argmin(err[:, rows], axis=1)]
            ok = np.isfinite(err[np.arange(n_aims), best])
            aim_at.append(np.flatnonzero(ok))
            idx.append(best[ok])
        aim_at, idx = np.concatenate(aim_at), np.concatenate(idx)
        order = np.argsort(aim_at, kind="stable")
        aim_at, idx = aim_at[order], idx[order]
        if len(idx) == 0:
            return aim_at, idx, np.zeros((0, N_SAMPLES, 3))
        return aim_at, idx, place_paths(ball.name, idx, origin, targets[aim_at], self.consts).pos

    def shot_p(self, scene: Scene, keeper_delay: float = 0.0) -> float:
        """``P`` of a placed shot from ``scene.ball`` at its best aim, as ``label`` gives it, with the goalkeeper
        ``keeper_delay`` seconds late (a keeper still on the ground)."""
        spread = self._shot_spread(scene, Option("shot:placed"), BALL_TYPES["shot:placed"], keeper_delay)
        return 0.0 if spread is None else spread.p

    def _label_shot(self, scene: Scene, option: Option, ball: BallType, future: SceneFuture | None) -> OptionLabel:
        """Shot label: ``P`` and the failure modes of ``_shot_spread``, and ``C = max(0, branch cost)``: the
        mass-weighted branch cost from the event trees or the closed-form outcome shares, floored at 0 like a pass
        ``C``. A failed shot is never worth more than not shooting, so a rebound chance cannot make a miss a gain."""
        spread = self._shot_spread(scene, option, ball)
        if spread is None:
            return OptionLabel(0.0, 0.0, 0.0, 0.0, True, feasible=False)
        p, modes = spread.p, spread.modes
        if self.trees is None:
            branch = shot_cost(scene, modes, self.consts, self.model)
        else:
            branch = self.trees.shot_cost(self, scene, future, spread.shot)
        c = max(0.0, branch)
        return OptionLabel(
            p,
            GOAL_VALUE,
            c,
            p * GOAL_VALUE - (1 - p) * c,
            True,
            launch=spread.launch,
            fail_modes=modes,
            spread_off_target=1.0 - spread.on_target,
        )

    def _shot_spread(
        self, scene: Scene, option: Option, ball: BallType, keeper_delay: float = 0.0
    ) -> _ShotSpread | None:
        """The aim and speed with the highest nominal ``P`` times the share of the spread on target, then ``P`` and
        the failure modes averaged over execution error in the goal plane; ``None`` when no launch reaches an aim.
        ``keeper_delay`` makes the goalkeeper that many seconds late."""
        consts = self.consts
        origin = scene.ball.astype(float)
        aims = [option.aim] if option.aim is not None else default_shot_aims()
        aim_at, rows, candidates = self._shot_paths(ball, origin, aims)
        if not len(rows):
            return None
        nominal = evaluate_shots(scene, candidates, consts, keeper_delay=keeper_delay)
        grid, _ = launch_table(ball.name, consts)
        pressed = under_pressure(scene, consts)
        aim_of = [aims[i] for i in aim_at]
        spread = [
            execution_spread(ball.name, float(np.hypot(PITCH_X - origin[0], aim[0] - origin[1])), grid[r, 0], pressed,
                             consts)
            for aim, r in zip(aim_of, rows, strict=True)
        ]  # fmt: skip
        share = on_target_share(np.array(aim_of, float), np.array(spread))
        pick = _mirror_fair_pick(nominal.p * share, np.array(aim_of, float), origin, scene)
        aim, launch, sigma, on_target = aim_of[pick], grid[int(rows[pick])], spread[pick], share[pick]

        # The spread over the goal plane: nodes inside the goal mouth, and nodes on the share off target.
        lo, hi = GOAL_Y - GOAL_INNER_HALF_WIDTH, GOAL_Y + GOAL_INNER_HALF_WIDTH
        # The five truncated quadratures in one call: inside, under the bar, left, right, over the bar.
        nodes, masses = truncated_nodes(
            np.array([aim[0], aim[1], aim[0], aim[0], aim[1]], float),
            sigma,
            np.array([lo, -math.inf, -math.inf, hi, GOAL_INNER_HEIGHT]),
            np.array([hi, GOAL_INNER_HEIGHT, lo, math.inf, math.inf]),
        )
        ys, zs, ys_l, ys_r, zs_o = nodes
        inside, _, mass_l, mass_r, over = (float(x) for x in masses)
        # 9 on-target nodes + 6 beside-post nodes + 3 over-bar nodes = 18 nodes (exact match to off_target_nodes).
        node_aims = np.empty((18, 2), float)
        node_w = np.empty(18, float)
        node_aims[:9, 0] = np.repeat(ys, 3)
        node_aims[:9, 1] = np.tile(np.maximum(0.05, zs), 3)
        node_w[:9] = QUAD_WEIGHTS * on_target
        aim_z_clamped = max(0.05, float(aim[1]))
        node_aims[9:12, 0] = ys_l
        node_aims[9:12, 1] = aim_z_clamped
        node_w[9:12] = GH_WEIGHTS * mass_l
        node_aims[12:15, 0] = ys_r
        node_aims[12:15, 1] = aim_z_clamped
        node_w[12:15] = GH_WEIGHTS * mass_r
        node_aims[15:18, 0] = ys
        node_aims[15:18, 1] = max(0.05, float(zs_o[1]))
        node_w[15:18] = GH_WEIGHTS * (float(inside) * float(over))
        paths, found = shot_node_paths(ball.name, launch[0], origin, node_aims, consts)
        missed = float(node_w[~found].sum())
        kept_paths = paths[found]
        kept_w = node_w[found]
        modes = {"off_target": missed, "blocked": 0.0, "saved": 0.0}
        p = 0.0
        out = None
        if len(kept_paths):
            out = evaluate_shots(scene, kept_paths, consts, keeper_delay=keeper_delay)
            p = float(kept_w @ out.p)
            modes["off_target"] += float(kept_w @ out.off_target)
            modes["blocked"] = float(kept_w @ out.blocked)
            modes["saved"] = float(kept_w @ out.saved)
        # The calibration map moves P (with its distance term), the selection correction scales it; the failure modes
        # keep their shares of what is left.
        raw = p
        distance = math.hypot(PITCH_X - float(origin[0]), GOAL_Y - float(origin[1]))
        p = calibrated_p(raw, consts.shot_p_map, consts.shot_p_distance * distance)
        p *= selection_factor(distance, consts.shot_select_logit, consts.shot_select_sigma)
        if raw < 1.0:
            modes = {k: v * (1.0 - p) / (1.0 - raw) for k, v in modes.items()}
        shot = ShotContext(
            kept_paths if len(kept_paths) else np.zeros((0, N_SAMPLES, 3)),
            kept_w,
            out,
            missed,
            (float(aim[0]), float(aim[1])),
            sigma,
        )
        return _ShotSpread(shot, p, modes, (float(launch[0]), float(launch[1])), float(on_target))


def with_constants(engine: Engine, **changes) -> Engine:
    """A copy of ``engine`` with some constants changed (fits and tests use it)."""
    return Engine(replace(engine.consts, **changes), engine.model, engine.trees, engine.futures)
