"""The pass and shot event trees of PRD §6.1, the loose-ball race, and the goalkeeper state machine.

Only the failure mass ``1 - P`` splits. Each branch ends at its own point and time, with the players of a
``SceneFuture`` at that time; a branch that ends in a loose ball deflects it (``contacts``) and races both teams to
it. ``EventTrees`` plugs into ``kscev.Engine`` and gives ``C``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from halo_sport import branch_costs
from halo_sport.contacts import (
    BAR_Z,
    POST_RADIUS,
    POST_Y,
    ContactConstants,
    DeflectedPaths,
    block_deflection,
    deflected_paths,
    heavy_touch,
    leg_deflection,
    normal_nodes,
    parry_deflection,
    run_on,
    stratified_rows,
    woodwork_hit,
)
from halo_sport.kscev import (
    BALL_RADIUS,
    DT_SAMPLE,
    GOAL_INNER_HALF_WIDTH,
    GOAL_INNER_HEIGHT,
    GOAL_VALUE,
    GOAL_Y,
    N_SAMPLES,
    PITCH_X,
    PITCH_Y,
    SAMPLE_TIMES,
    Engine,
    EngineConstants,
    PassOutcome,
    PlacedPaths,
    Scene,
    ShotContext,
    Team,
    ValueModel,
    _logistic,
    in_own_box,
    keeper_need_time,
    playable_heights,
    reach_time_pairs,
    shot_plan,
    xt_opp_at,
)
from halo_sport.scene_future import FrameFuture, GridFuture, SceneFuture, prefetch_each

FITTED = Path(__file__).parent / "fitted" / "constants.json"
# PRD §6.1 fallback for Gate 1a check 5: the event shares still outside the measured CI after the contact refit,
# with their calibration counts. The trees take these measured shares as inputs in place of the simulated ones.
MEASURED_SHARES = Path(__file__).parent / "fitted" / "measured_shares.json"
# Attackers other than the shooter this close to the goal centre make a shot "near" (PRD §6.1; the same rule as
# ``event_shares.NEAR_GOAL_M``, which a test keeps equal).
NEAR_GOAL_M = 11.0
# The race reads a loose ball every 0.15 s for 2.4 s after the contact, then every 0.5 s to 5 s and every 1 s to
# 15 s; a ball nobody has reached by its last point goes to the team first there.
RACE_SAMPLES = np.concatenate([np.arange(0, 48, 3), np.arange(48, 100, 10), np.arange(100, 301, 20)])
_NEVER = 1e6
# A player is raced to a point only if his lower-bound reach time is within this many timing scales of the ball
# (an arrival chance above about 1e-3).
_PRUNE_MARGIN = 4.0
RACE_POINTS = 2
# A rebound shot: the speed of a placed shot and the height it crosses the goal line, aimed 0.6 m inside a post.
REBOUND_RANGE = 35.0
# The shot branches that start with a defending touch: a loose ball from them into the goal is a goal after a
# defending touch (PRD §6.1 ``goal_deflection``). The woodwork is no touch.
DEFENDING_TOUCH = ("blocked", "parried")
_erf = np.vectorize(math.erf)


@dataclass(frozen=True)
class MeasuredShares:
    """Measured event shares the trees take as inputs in place of the simulated ones (PRD §6.1 fallback): our
    recovery among in-play loose balls after a failed pass; the attackers' recovery after a block or a parried save,
    by whether an attacker other than the shooter stands near the goal (``NEAR_GOAL_M``); the goal rate of the
    rebound shots after the attackers recover a block or a parry; a goal after a defending touch (a loose ball of the
    blocked or parried branch into the net) per unit of that branch's mass: the measured goals after a touch among
    the shots blocked or parried into play (``touch_k / touch_n`` in ``measured_shares.json``). ``None``: the trees
    simulate that share."""

    loose_recovery_own: float | None = None
    attacker_recovery_block_near: float | None = None
    attacker_recovery_block_far: float | None = None
    attacker_recovery_save_near: float | None = None
    attacker_recovery_save_far: float | None = None
    rebound_goal: float | None = None
    goal_deflection: float | None = None

    @classmethod
    def load(cls, path: Path = MEASURED_SHARES) -> MeasuredShares | None:
        """The shares of ``measured_shares.json``, each its count ``k / n`` (``touch_k / touch_n`` where given);
        ``None`` without the file."""
        if not path.exists():
            return None
        shares = json.loads(path.read_text())["shares"]
        # The goal after a defending touch is an input per blocked or parried branch: its rate per such shot.
        return cls(
            **{name: s["touch_k"] / s["touch_n"] if "touch_n" in s else s["k"] / s["n"] for name, s in shares.items()}
        )


@dataclass(frozen=True)
class TreeConstants:
    """Event-tree constants. ``q_ctrl`` is ``sigmoid(a + b (speed - 10) + c (height - 1))`` (start: 0.75 everywhere);
    the held share is ``sigmoid(a + b (speed - 20) + c (height - 1))`` (start: 0.45 everywhere). Start values are
    DEFAULT until ``fit_event_trees`` replaces them."""

    q_ctrl: tuple[float, float, float] = (math.log(0.75 / 0.25), 0.0, 0.0)
    held: tuple[float, float, float] = (math.log(0.45 / 0.55), 0.0, 0.0)
    t_up: float = 0.9
    # PRD DEFAULT is 8 samples and 4 quantiles; one 8-option decision breaks the 20 ms target, so the §6.1 cut order
    # applies: 4 deflection samples, then 2 interception quantiles.
    deflection_samples: int = 4
    interception_quantiles: int = 2
    contacts: ContactConstants = field(default_factory=ContactConstants)
    # The clearance logit over ``clearance_features`` (intercept first); ``None``: no clearance branch.
    clearance: tuple[float, float, float, float] | None = None
    # The fitted race share ``(a, b, c)`` of ``race_share``; ``None``: the arrival logistic.
    race: tuple[float, float, float] | None = None
    # Measured shares that replace the simulated ones as inputs; ``None``: every share is simulated.
    measured: MeasuredShares | None = None

    @classmethod
    def fitted(cls, path: Path = FITTED, measured: Path | None = MEASURED_SHARES) -> TreeConstants:
        """The fitted values under ``event_trees`` in ``constants.json``; the start values where none is fitted. The
        measured shares of ``measured`` (none when ``None``) replace the simulated ones."""
        data = json.loads(path.read_text()).get("event_trees", {}) if path.exists() else {}
        contacts = ContactConstants(**data.pop("contacts", {}))
        for key in ("q_ctrl", "held", "clearance", "race"):
            if key in data:
                data[key] = tuple(data[key])
        return cls(contacts=contacts, measured=MeasuredShares.load(measured) if measured else None, **data)


def q_ctrl(speed, height, tc: TreeConstants) -> np.ndarray:
    """The chance a defender who touches the ball first controls it: his team keeps it ``KEPT_S`` (PRD §6.1)."""
    a, b, c = tc.q_ctrl
    z = a + b * (np.asarray(speed, float) - 10.0) + c * (np.asarray(height, float) - 1.0)
    return 1.0 / (1.0 + np.exp(-z))


# A clearance reads the nearest attacker up to this distance; farther away he exerts no more pressure.
CLEARANCE_PRESSURE_CAP = 10.0


def clearance_features(x, y, height, nearest_attacker) -> np.ndarray:
    """``(n, 3)``: per defender's reach at ``(x, y)`` (scene frame, he defends ``x = PITCH_X``), the distance to his
    own goal, the ball height, and the distance of the nearest attacker capped at ``CLEARANCE_PRESSURE_CAP``."""
    goal = np.hypot(PITCH_X - np.asarray(x, float), np.asarray(y, float) - GOAL_Y)
    pressure = np.minimum(np.asarray(nearest_attacker, float), CLEARANCE_PRESSURE_CAP)
    return np.stack([goal, np.asarray(height, float), pressure], -1)


def clearance_chance(features: np.ndarray, tc: TreeConstants) -> np.ndarray:
    """The chance a defender who reaches the ball first clears it out of play: ``sigmoid(b0 + b . features)``; 0
    without a fitted clearance."""
    if tc.clearance is None:
        return np.zeros(len(features))
    b = np.asarray(tc.clearance, float)
    return 1.0 / (1.0 + np.exp(-(b[0] + features @ b[1:])))


def held_share(speed, height, tc: TreeConstants) -> np.ndarray:
    a, b, c = tc.held
    z = a + b * (np.asarray(speed, float) - 20.0) + c * (np.asarray(height, float) - 1.0)
    return 1.0 / (1.0 + np.exp(-z))


# --------------------------------------------------------------------------------------------------------------------
# Mirror-paired strata
# --------------------------------------------------------------------------------------------------------------------


def mirror_strata(mass: np.ndarray, n: int, lateral, ties=()) -> tuple[np.ndarray, np.ndarray]:
    """``n`` equal-mass strata of the rows of ``mass`` that a reflection across the pitch's long axis maps onto the
    reflected strata, and each stratum's index into its half (for its angle node).

    The rows are walked by ``lateral`` (a signed offset that flips under the reflection) ascending for the strata in
    the lower half of the mass, and by ``-lateral`` ascending for the upper half, so a reflected scene, whose order is
    the other way round, picks the same physical rows. ``ties`` are reflection-invariant keys (most significant last)
    for rows with equal ``lateral``; the array order breaks what remains."""
    mass = np.asarray(mass, float)
    lat = np.asarray(lateral, float)
    index = np.arange(len(mass))
    low, high = (n + 1) // 2, n // 2
    up = np.lexsort((index, *ties, lat))
    down = np.lexsort((index, *ties, -lat))
    total = mass.sum()
    if total <= 0:
        return np.zeros(n, int), np.concatenate([np.arange(low), np.arange(high)])
    u = (np.arange(n) + 0.5) / n * total

    def walk(order, k):
        cum = np.cumsum(mass[order])
        return order[np.minimum(np.searchsorted(cum, u[:k], side="right"), len(mass) - 1)]

    rows = np.concatenate([walk(up, low), walk(down, high)])
    return rows, np.concatenate([np.arange(low), np.arange(high)])


# A body within this cross product (m^2/s) of the ball's line is on the line: float rounding of a reflected scene
# stays far below it.
_ON_LINE = 1e-9


def scene_chirality(scene: Scene) -> float:
    """``+1`` or ``-1``, and the opposite for the scene reflected across the pitch's long axis (``y -> 68 - y``);
    ``+1`` only for a scene that is its own reflection.

    The players (team, position, velocity, lateral parts measured from the long axis) are sorted, the same for the
    reflected copy, and the sign is the first lateral entry where the two differ. Reflection swaps the two lists, so
    the sign flips; it is zero only when they are the same set, i.e. the scene is symmetric."""
    rows = []
    for team_id, team in ((0.0, scene.attackers), (1.0, scene.defenders)):
        pos, vel = np.asarray(team.pos, float), np.asarray(team.vel, float)
        rows.append(np.column_stack([np.full(len(pos), team_id), pos[:, 0], pos[:, 1] - GOAL_Y, vel[:, 0], vel[:, 1]]))
    a = np.concatenate(rows) if rows else np.zeros((0, 5))
    b = a * np.array([1.0, 1.0, -1.0, 1.0, -1.0])

    def ordered(m: np.ndarray) -> np.ndarray:
        return m[np.lexsort(m.T[::-1])]

    d = (ordered(a) - ordered(b)).ravel()
    nz = np.flatnonzero(np.abs(d) > 1e-9)
    return 1.0 if len(nz) == 0 or d[nz[0]] > 0 else -1.0


def side_sign(v_in: np.ndarray, ball: np.ndarray, body: np.ndarray, on_line=1.0) -> np.ndarray:
    """``+1`` when the body is to the right of the ball's heading (seen from above), ``-1`` when to the left: the
    sign a contact angle node takes, so a reflected contact turns the other way. A body on the line takes
    ``on_line`` (per contact or one value, or a callable giving them, called only when a body is on the line): pass
    ``scene_chirality`` of the scene at the contact, which flips under the reflection, so an on-line contact also
    turns the other way in the reflected scene."""
    v, b, c = np.asarray(v_in, float), np.asarray(ball, float), np.asarray(body, float)
    cross = v[..., 0] * (b[..., 1] - c[..., 1]) - v[..., 1] * (b[..., 0] - c[..., 0])
    sign = np.where(cross > _ON_LINE, 1.0, -1.0)
    tied = np.abs(cross) <= _ON_LINE
    if tied.any():
        tie = np.broadcast_to(np.asarray(on_line() if callable(on_line) else on_line, float), cross.shape)
        sign = np.where(tied, tie, sign)
    return sign


# --------------------------------------------------------------------------------------------------------------------
# Goalkeeper state machine
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class KeeperState:
    """The goalkeeper after a shot (times from the kick): set, reacting, side step and dive, airborne until the dive
    ends, on the ground, the get-up delay ``T_up``, then normal kinematics.

    ``lateral`` is the signed distance along the goal line from his position to where the ball crosses his line. A
    ball within one side step needs no dive, and he stays on his feet. ``save_point`` ``(x, y)`` and ``save_time``
    are where and when he touched the ball (the crossing of his goal-parallel save plane): he is still in his dive at
    the touch, and he lands on that plane.
    """

    position: tuple[float, float]
    lateral: float
    consts: EngineConstants
    t_up: float
    save_point: tuple[float, float] | None = None
    save_time: float | None = None

    @property
    def dives(self) -> bool:
        return abs(self.lateral) > self.consts.keeper_step

    @property
    def dive_end(self) -> float:
        if not self.dives:
            end = float(keeper_need_time(np.array(self.lateral), self.consts))
        else:
            end = float(max(self.consts.keeper_dive_time, keeper_need_time(np.array(self.lateral), self.consts)))
        return end if self.save_time is None else max(end, float(self.save_time))

    @property
    def free_time(self) -> float:
        """When normal kinematics start again."""
        return self.dive_end + (self.t_up if self.dives else 0.0)

    @property
    def landing(self) -> np.ndarray:
        """Where he is when the dive ends: at his save point when he touched the ball (a wide save, past his dive
        reach, is still where his hands were), otherwise at most one dive reach along his line."""
        if self.save_point is not None:
            return np.array([float(self.save_point[0]), float(self.save_point[1])])
        reach = min(abs(self.lateral), self.consts.keeper_dive_reach)
        return np.array([self.position[0], self.position[1] + math.copysign(reach, self.lateral)])

    def phase(self, t: float) -> str:
        c = self.consts
        if t < 0:
            return "set"
        if t < c.keeper_reaction:
            return "reacting"
        if not self.dives:
            return "side step" if t < self.dive_end else "normal"
        if t < c.keeper_reaction + c.keeper_step_time:
            return "side step"
        if t < self.dive_end:
            return "airborne"
        if t < self.free_time:
            return "on the ground"
        return "normal"


def keeper_reach_times(keeper: KeeperState, top_speed, max_acc, max_dec, points, t_from: float, consts) -> np.ndarray:
    """Time after ``t_from`` for the keeper to reach each point: from where he lands, after he is free again."""
    pts = np.atleast_2d(np.asarray(points, float))
    team = Team(
        keeper.landing[None].repeat(1, 0),
        np.zeros((1, 2)),
        np.array([top_speed]),
        np.array([max_acc]),
        np.array([max_dec]),
        np.array([True]),
    )
    run = reach_time_pairs(team, np.zeros(len(pts), int), pts, consts.reaction)
    return max(0.0, keeper.free_time - t_from) + run


# --------------------------------------------------------------------------------------------------------------------
# Loose-ball race
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class LooseBallRace:
    """Where a loose ball ends, for one or more deflected paths (PRD §6.1, loose-ball race).

    Per playable point: its position and time, the chance our team (``p_us``) or the opponent (``p_them``) wins the
    ball there first, and for a shot the engine's rebound shot ``P`` from it (``shot_p``). Per path that leaves the
    pitch first: the exit point and time, its mass, the line it crosses (``goal_for``, ``goal_against``,
    ``far_line`` (the opponent's goal line), ``own_line``, ``side_line``), and whether our team touched it last.
    ``point_row`` and ``exit_row`` name the path of each entry. All masses together sum to the paths' mass.
    ``path_futures`` holds each path's own future where the paths read different ones; empty, all read ``future``.
    """

    future: SceneFuture
    points: np.ndarray
    times: np.ndarray
    p_us: np.ndarray
    p_them: np.ndarray
    shot_p: np.ndarray
    point_row: np.ndarray
    exit_points: np.ndarray
    exit_times: np.ndarray
    exit_mass: np.ndarray
    exit_line: np.ndarray
    exit_last_us: np.ndarray
    exit_row: np.ndarray
    path_futures: tuple[SceneFuture, ...] = ()

    def rows(self, lo: int, hi: int) -> LooseBallRace:
        """The race of paths ``lo`` to ``hi - 1`` only."""
        return self._of((self.point_row >= lo) & (self.point_row < hi), (self.exit_row >= lo) & (self.exit_row < hi))

    def by_future(self) -> list[LooseBallRace]:
        """The race split by the future its paths read, each part with that future as its ``future``."""
        if not self.path_futures:
            return [self]
        groups: dict[int, list[int]] = {}
        for row, f in enumerate(self.path_futures):
            groups.setdefault(id(f), []).append(row)
        parts = []
        for rows in groups.values():
            part = self._of(np.isin(self.point_row, rows), np.isin(self.exit_row, rows))
            parts.append(replace(part, future=self.path_futures[rows[0]], path_futures=()))
        return parts

    def _of(self, p: np.ndarray, e: np.ndarray) -> LooseBallRace:
        return replace(
            self,
            points=self.points[p],
            times=self.times[p],
            p_us=self.p_us[p],
            p_them=self.p_them[p],
            shot_p=self.shot_p[p],
            point_row=self.point_row[p],
            exit_points=self.exit_points[e],
            exit_times=self.exit_times[e],
            exit_mass=self.exit_mass[e],
            exit_line=self.exit_line[e],
            exit_last_us=self.exit_last_us[e],
            exit_row=self.exit_row[e],
        )


# Exit lines of a ``LooseBallRace`` and the matching ``branch_costs.RaceExit`` line; a ball into a net is a goal.
_EXIT_LINE = {"far_line": "goal", "own_line": "own_goal", "side_line": "side"}
_NET_COST = {"goal_for": -100.0, "goal_against": 100.0}


def race_cost(race: LooseBallRace, kind: str, consts, model) -> float:
    """``branch_costs.race_outcome_cost`` of a ``LooseBallRace``: the same masses, with a ball into either net
    costed as a goal (``-100`` for us, ``+100`` against us). Paths that read different futures are costed each
    against its own."""
    parts = race.by_future()
    if len(parts) > 1:
        mass = [float(r.p_us.sum() + r.p_them.sum() + r.exit_mass.sum()) for r in parts]
        if sum(mass) <= 1e-12:
            return 0.0
        return sum(m * race_cost(r, kind, consts, model) for m, r in zip(mass, parts, strict=True)) / sum(mass)
    race = parts[0]
    exits, net_mass, net_cost = [], 0.0, 0.0
    for line, point, time, mass, last_us in zip(
        race.exit_line, race.exit_points, race.exit_times, race.exit_mass, race.exit_last_us, strict=True
    ):
        if line in _NET_COST:
            net_mass += float(mass)
            net_cost += float(mass) * _NET_COST[line]
        else:
            exits.append(
                branch_costs.RaceExit(
                    _EXIT_LINE[str(line)], (float(point[0]), float(point[1])), float(time), float(mass), bool(last_us)
                )
            )
    rest = branch_costs.Race(
        race.future,
        race.points,
        race.times,
        race.p_us,
        race.p_them,
        tuple(exits),
        race.shot_p if kind == "shot" else None,
    )
    rest_mass = float(race.p_us.sum() + race.p_them.sum() + sum(ex.mass for ex in exits))
    if rest_mass + net_mass <= 1e-12:
        return 0.0
    rest_cost = branch_costs.race_outcome_cost(rest, kind, consts, model) * rest_mass if rest_mass > 1e-12 else 0.0
    return (rest_cost + net_cost) / (rest_mass + net_mass)


@dataclass(frozen=True)
class LooseBalls:
    """A batch of loose-ball paths to race: positions ``(m, R, 3)`` at absolute times ``(m, R)``, the start time of
    each, its mass, whether our team touched it last, an optional goalkeeper state per path, and optionally the
    future each path reads (``None`` for the race's own)."""

    pos: np.ndarray
    times: np.ndarray
    start: np.ndarray
    mass: np.ndarray
    last_us: np.ndarray
    keeper: list[KeeperState | None]
    futures: list[SceneFuture | None] | None = None

    @classmethod
    def from_deflection(
        cls, paths: DeflectedPaths, start, mass, last_us: bool, keeper=None, futures=None
    ) -> LooseBalls:
        start = np.asarray(start, float)
        m, length = paths.pos.shape[:2]
        # A path shorter than the race holds its last point (every batch has the same race columns).
        return cls(
            paths.pos[:, np.minimum(RACE_SAMPLES, length - 1)],
            start[:, None] + RACE_SAMPLES[None] * DT_SAMPLE,
            start,
            np.asarray(mass, float),
            np.full(m, last_us),
            [keeper] * m if not isinstance(keeper, list) else keeper,
            futures,
        )

    def take(self, rows: np.ndarray) -> LooseBalls:
        return LooseBalls(
            self.pos[rows],
            self.times[rows],
            self.start[rows],
            self.mass[rows],
            self.last_us[rows],
            [self.keeper[i] for i in rows],
            None if self.futures is None else [self.futures[i] for i in rows],
        )

    @classmethod
    def concat(cls, parts: list[LooseBalls]) -> LooseBalls:
        return cls(
            np.concatenate([p.pos for p in parts]),
            np.concatenate([p.times for p in parts]),
            np.concatenate([p.start for p in parts]),
            np.concatenate([p.mass for p in parts]),
            np.concatenate([p.last_us for p in parts]),
            [k for p in parts for k in p.keeper],
            None
            if all(p.futures is None for p in parts)
            else [f for p in parts for f in (p.futures or [None] * len(p.mass))],
        )


def _exits(pos: np.ndarray, times: np.ndarray):
    """First sample off the pitch per path, and where and when the ball crosses the line, and which line."""
    x, y = pos[..., 0], pos[..., 1]
    off = (x < 0) | (x > PITCH_X) | (y < 0) | (y > PITCH_Y)
    off[:, 0] = False
    leaves = off.any(axis=1)
    k1 = np.argmax(off, axis=1)
    k0 = np.maximum(k1 - 1, 0)
    rows = np.arange(len(pos))
    p0, p1 = pos[rows, k0], pos[rows, k1]
    d = p1 - p0
    # Fraction of the step to each crossed line; the earliest one is the exit.
    fr = np.full((len(pos), 4), np.inf)
    with np.errstate(divide="ignore", invalid="ignore"):
        fr[:, 0] = np.where(p1[:, 0] > PITCH_X, (PITCH_X - p0[:, 0]) / d[:, 0], np.inf)
        fr[:, 1] = np.where(p1[:, 0] < 0, -p0[:, 0] / d[:, 0], np.inf)
        fr[:, 2] = np.where(p1[:, 1] < 0, -p0[:, 1] / d[:, 1], np.inf)
        fr[:, 3] = np.where(p1[:, 1] > PITCH_Y, (PITCH_Y - p0[:, 1]) / d[:, 1], np.inf)
    side = np.argmin(fr, axis=1)
    f = np.clip(np.nan_to_num(fr[rows, side], posinf=1.0), 0, 1)
    at = p0 + f[:, None] * d
    t = times[rows, k0] + f * (times[rows, k1] - times[rows, k0])
    in_mouth = (np.abs(at[:, 1] - GOAL_Y) <= GOAL_INNER_HALF_WIDTH) & (at[:, 2] <= GOAL_INNER_HEIGHT)
    line = np.where(
        side == 0,
        np.where(in_mouth, "goal_for", "far_line"),
        np.where(side == 1, np.where(in_mouth, "goal_against", "own_line"), "side_line"),
    )
    return leaves, k1, at, t, line


def _stacked(scenes: list[Scene], attack: bool) -> tuple[Team, int]:
    teams = [s.attackers if attack else s.defenders for s in scenes]
    return (
        Team(*(np.concatenate([getattr(t, f) for t in teams]) for f in Team.__dataclass_fields__)),
        len(teams[0]),
    )


def _quantile_columns(mass: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Per row of ``mass`` ``(m, r)``: ``n`` equal-mass bins along the row, each with its heaviest column and its mass
    (``quantile_points`` for many rows at once)."""
    cum = np.cumsum(mass, axis=1)
    total = np.maximum(cum[:, -1:], 1e-300)
    bins = np.minimum(((cum - 0.5 * mass) / total * n).astype(int), n - 1)
    cols = np.zeros((len(mass), n), int)
    out = np.zeros((len(mass), n))
    for b in range(n):
        inside = (bins == b) & (mass > 0)
        cols[:, b] = np.argmax(np.where(inside, mass, -1.0), axis=1)
        out[:, b] = np.where(inside, mass, 0.0).sum(axis=1)
    return cols, out


@dataclass(frozen=True)
class RaceClaims:
    """The claims of a race over paths ``(m, r)`` at the race samples: ``new``, the mass first claimed at each sample
    (a ball that stops on the pitch gives its unclaimed ``rest`` to its last sample), and ``margin``, the time by
    which the best defender trails the best attacker there (s). Per path: the ball speed at the start (m/s), the
    unclaimed ``rest``, and where and when it leaves the pitch (``leaves``, ``exit_at``, ``exit_t``, ``exit_line``)."""

    new: np.ndarray
    margin: np.ndarray
    speed: np.ndarray
    rest: np.ndarray
    leaves: np.ndarray
    exit_at: np.ndarray
    exit_t: np.ndarray
    exit_line: np.ndarray


def race_share(margin, speed, consts: EngineConstants, race: tuple[float, float, float] | None) -> np.ndarray:
    """The chance our team wins a claim with time ``margin`` (best defender minus best attacker, s) on a ball that
    starts at ``speed`` (m/s): the arrival logistic of the pass ``P`` without ``race``; with fitted ``race``
    ``(a, b, c)``, ``sigmoid(a + b margin + c (speed - 10))``."""
    margin = np.asarray(margin, float)
    if race is None:
        return _logistic(margin, consts.timing_scale)
    a, b, c = race
    return 0.5 + 0.5 * np.tanh(0.5 * (a + b * margin + c * (np.asarray(speed, float) - 10.0)))


def race_claims(future: SceneFuture, balls: LooseBalls, consts: EngineConstants) -> RaceClaims:
    """The claims of ``loose_ball_race`` on every path of ``balls`` (with or without mass)."""
    path_futures = () if balls.futures is None else tuple(f if f is not None else future for f in balls.futures)
    m, r = balls.pos.shape[:2]
    leaves, k_exit, exit_at, exit_t, exit_line = _exits(balls.pos, balls.times)
    alive = np.where(leaves[:, None], np.arange(r)[None] < k_exit[:, None], True)
    xy, z = balls.pos[..., :2], balls.pos[..., 2]
    # One scene per (future, start time): paths that read the same future at the same time share it.
    own = path_futures or (future,)
    index = {id(f): j for j, f in reversed(list(enumerate(own)))}
    source = [index[id(f)] for f in path_futures] if path_futures else [0] * m
    key_map: dict[tuple[int, float], int] = {}
    key_list: list[tuple[int, float]] = []
    group = np.empty(m, int)
    by_own: dict[int, list[float]] = {}
    for i in range(m):
        s_i = source[i]
        t_i = round(float(balls.start[i]), 3)
        k_pair = (s_i, t_i)
        g_idx = key_map.get(k_pair)
        if g_idx is None:
            g_idx = len(key_list)
            key_map[k_pair] = g_idx
            key_list.append(k_pair)
            by_own.setdefault(s_i, []).append(t_i)
        group[i] = g_idx
    if by_own:
        prefetch_each([own[j] for j in by_own], list(by_own.values()))
    scenes = [own[j].at(t_s) for j, t_s in key_list]
    ref = scenes[0]
    t_rel = balls.times - balls.start[:, None]
    n_att = len(ref.attackers)
    n_def = len(ref.defenders)

    # Compute playability masks BEFORE reach_time_pairs so unplayable high-ball points are skipped!
    box = in_own_box(xy[..., 0], xy[..., 1])
    def_ok = alive[None] & (z[None] <= playable_heights(ref.defenders.is_gk[:, None, None], box[None], consts))
    att_ok = alive[None] & (z[None] <= consts.playable_height)
    gk = np.flatnonzero(ref.defenders.is_gk)
    grounded = np.zeros((m, r), bool)
    gk_rows: list[tuple[int, object]] = []
    if len(gk):
        g0 = int(gk[0])
        for i, keeper in enumerate(balls.keeper):
            if keeper is None:
                continue
            grounded[i] = balls.times[i] < keeper.free_time
            gk_rows.append((i, keeper))
        if gk_rows:
            def_ok[g0] &= ~grounded

    # Combine attackers and defenders across all unique scenes into ONE batched reach_time_pairs call!
    att_team, _ = _stacked(scenes, True)
    def_team, _ = _stacked(scenes, False)
    n_sc = len(scenes)
    margin_t = _PRUNE_MARGIN * consts.timing_scale
    max_t = np.maximum(t_rel + margin_t - consts.reaction, 0.0)  # (m, r)

    # Prune attackers with squared distance (only playable points!)
    a_start = att_team.pos if consts.reaction == 0.0 else att_team.pos + att_team.vel * consts.reaction
    a_fast = np.maximum(att_team.top_speed, np.sqrt(att_team.vel[:, 0] ** 2 + att_team.vel[:, 1] ** 2))
    a_sx = a_start[:, 0].reshape(n_sc, n_att)[group].T  # (n_att, m)
    a_sy = a_start[:, 1].reshape(n_sc, n_att)[group].T
    a_f = a_fast.reshape(n_sc, n_att)[group].T
    a_lim = a_f[:, :, None] * max_t[None]
    a_dx = xy[None, :, :, 0] - a_sx[:, :, None]
    a_dy = xy[None, :, :, 1] - a_sy[:, :, None]
    a_need = att_ok & (a_dx * a_dx + a_dy * a_dy <= a_lim * a_lim)

    # Prune defenders with squared distance (only playable points; skip keeper rows overridden below!)
    d_start = def_team.pos if consts.reaction == 0.0 else def_team.pos + def_team.vel * consts.reaction
    d_fast = np.maximum(def_team.top_speed, np.sqrt(def_team.vel[:, 0] ** 2 + def_team.vel[:, 1] ** 2))
    d_sx = d_start[:, 0].reshape(n_sc, n_def)[group].T  # (n_def, m)
    d_sy = d_start[:, 1].reshape(n_sc, n_def)[group].T
    d_f = d_fast.reshape(n_sc, n_def)[group].T
    d_lim = d_f[:, :, None] * max_t[None]
    d_dx = xy[None, :, :, 0] - d_sx[:, :, None]
    d_dy = xy[None, :, :, 1] - d_sy[:, :, None]
    d_need = def_ok & (d_dx * d_dx + d_dy * d_dy <= d_lim * d_lim)
    if gk_rows:
        g0 = int(gk[0])
        for i, _ in gk_rows:
            d_need[g0, i] = False

    both_team = att_team + def_team
    n_att_all = len(att_team)
    t_att = np.full((n_att, m, r), _NEVER)
    t_def = np.full((n_def, m, r), _NEVER)
    pi_att = np.zeros((n_att, m, r))
    pi_def = np.zeros((n_def, m, r))

    if gk_rows:
        g0 = int(gk[0])
        for i, keeper in gk_rows:
            sc = scenes[group[i]].defenders
            tk = keeper_reach_times(
                keeper, sc.top_speed[g0], sc.max_acc[g0], sc.max_dec[g0], xy[i], balls.start[i], consts
            )
            ok_g = def_ok[g0, i]
            if ok_g.any():
                t_def[g0, i, ok_g] = tk[ok_g]
                pi_def[g0, i, ok_g] = _logistic(t_rel[i, ok_g] - tk[ok_g], consts.timing_scale)

    # Multi-stage race evaluation: once a loose ball is already claimed (>= 1 - 1e-7) at an early sample,
    # skip evaluating reach_time_pairs on its dead tail (t = 2..15 s)!
    if r > 14 and m >= 8:
        stages = (0, 10, 20, r)
        max_pa = np.zeros((n_att, m))
        max_pd = np.zeros((n_def, m))
        for st_i in range(len(stages) - 1):
            k0, k1 = stages[st_i], min(stages[st_i + 1], r)
            if k0 >= r:
                break
            aw, ar, ac = np.nonzero(a_need[:, :, k0:k1])
            dw, dr, dc = np.nonzero(d_need[:, :, k0:k1])
            na = len(aw)
            nd = len(dw)
            if na or nd:
                ac_g = ac + k0
                dc_g = dc + k0
                all_who = np.concatenate([group[ar] * n_att + aw, n_att_all + group[dr] * n_def + dw])
                all_rows = np.concatenate([ar, dr])
                all_cols = np.concatenate([ac_g, dc_g])
                t_cap_st = t_rel[all_rows, all_cols] + margin_t + 1.0
                all_t = reach_time_pairs(both_team, all_who, xy[all_rows, all_cols], consts.reaction, t_cap=t_cap_st)
                if na:
                    ta_vals = all_t[:na]
                    t_att[aw, ar, ac_g] = ta_vals
                    pi_att[aw, ar, ac_g] = _logistic(t_rel[ar, ac_g] - ta_vals, consts.timing_scale)
                if nd:
                    td_vals = all_t[na:]
                    t_def[dw, dr, dc_g] = td_vals
                    pi_def[dw, dr, dc_g] = _logistic(t_rel[dr, dc_g] - td_vals, consts.timing_scale)
            if k1 < r:
                np.maximum(max_pa, pi_att[:, :, k0:k1].max(axis=2), out=max_pa)
                np.maximum(max_pd, pi_def[:, :, k0:k1].max(axis=2), out=max_pd)
                unclaimed_s = np.prod(1.0 - max_pa, axis=0) * np.prod(1.0 - max_pd, axis=0)
                dead_late = unclaimed_s <= 1e-7
                if dead_late.any():
                    a_need[:, dead_late, k1:] = False
                    d_need[:, dead_late, k1:] = False
    else:
        aw, ar, ac = np.nonzero(a_need)
        dw, dr, dc = np.nonzero(d_need)
        na = len(aw)
        nd = len(dw)
        if na or nd:
            all_who = np.concatenate([group[ar] * n_att + aw, n_att_all + group[dr] * n_def + dw])
            all_rows = np.concatenate([ar, dr])
            all_cols = np.concatenate([ac, dc])
            t_cap_all = t_rel[all_rows, all_cols] + margin_t + 1.0
            all_t = reach_time_pairs(both_team, all_who, xy[all_rows, all_cols], consts.reaction, t_cap=t_cap_all)
            if na:
                ta_vals = all_t[:na]
                t_att[aw, ar, ac] = ta_vals
                pi_att[aw, ar, ac] = _logistic(t_rel[ar, ac] - ta_vals, consts.timing_scale)
            if nd:
                td_vals = all_t[na:]
                t_def[dw, dr, dc] = td_vals
                pi_def[dw, dr, dc] = _logistic(t_rel[dr, dc] - td_vals, consts.timing_scale)

    has_att = 1 - np.prod(1 - np.maximum.accumulate(pi_att, axis=2), axis=0)
    has_def = 1 - np.prod(1 - np.maximum.accumulate(pi_def, axis=2), axis=0)
    claimed = 1 - (1 - has_att) * (1 - has_def)
    new = np.diff(np.concatenate([np.zeros((m, 1)), claimed], axis=1), axis=1).clip(0, None)
    best_att = t_att.min(axis=0, initial=_NEVER)
    best_def = t_def.min(axis=0, initial=_NEVER)

    rest = 1 - claimed[np.arange(m), np.where(leaves, np.maximum(k_exit - 1, 0), r - 1)]
    stops = ~leaves
    new[stops, r - 1] += rest[stops]
    dt = np.maximum(balls.times[:, 1] - balls.times[:, 0], 1e-9) if r > 1 else np.ones(m)
    speed = np.linalg.norm(xy[:, min(1, r - 1)] - xy[:, 0], axis=1) / dt
    return RaceClaims(new, best_def - best_att, speed, rest, leaves, exit_at, exit_t, exit_line)


def loose_ball_race(
    future: SceneFuture, balls: LooseBalls, consts: EngineConstants, race: tuple[float, float, float] | None = None
) -> LooseBallRace:
    """Race both teams to each loose ball: every player runs from where ``future`` has him at the path's start.

    The "receiver arrives first" logistic of the pass ``P`` runs for each team: a team has reached the ball by a
    sample once one of its players has (the largest arrival chance so far). The newly reached mass at a sample goes to
    our team by ``race_share`` of the time margin there (the arrival logistic, or the fitted ``race``). What nobody
    reaches before the ball leaves the pitch exits; a ball that stops on the pitch goes to the team first at its last
    point. Paths without mass are not raced. Each team's mass on a path is kept at ``RACE_POINTS`` equal-mass points
    of the path (each its own heaviest sample, never a mean point), so a branch costs a few points, not every sample.
    """
    path_futures = () if balls.futures is None else tuple(f if f is not None else future for f in balls.futures)
    live = np.flatnonzero(balls.mass > 1e-9)
    if len(live) < len(balls.mass):
        out = loose_ball_race(future, balls.take(live), consts, race)
        return replace(out, point_row=live[out.point_row], exit_row=live[out.exit_row], path_futures=path_futures)
    m = len(balls.mass)
    if m == 0:
        none, flat = np.zeros(0), np.zeros((0, 2))
        rows = np.zeros(0, int)
        return LooseBallRace(
            future, flat, none, none, none, none, rows, flat, none, none, np.zeros(0, str), np.zeros(0, bool), rows
        )
    claims = race_claims(future, balls, consts)
    share = race_share(claims.margin, claims.speed[:, None], consts, race)
    xy = balls.pos[..., :2]
    mass = balls.mass[:, None]
    us_col, us_mass = _quantile_columns(mass * claims.new * share, RACE_POINTS)
    them_col, them_mass = _quantile_columns(mass * claims.new * (1 - share), RACE_POINTS)
    rows = np.repeat(np.arange(m), RACE_POINTS)
    cols = np.concatenate([us_col.ravel(), them_col.ravel()])
    p_us = np.concatenate([us_mass.ravel(), np.zeros(m * RACE_POINTS)])
    p_them = np.concatenate([np.zeros(m * RACE_POINTS), them_mass.ravel()])
    rows = np.concatenate([rows, rows])
    keep = (p_us + p_them) > 1e-12
    rows, cols, p_us, p_them = rows[keep], cols[keep], p_us[keep], p_them[keep]
    exit_rows = np.flatnonzero(claims.leaves & (claims.rest > 0))
    return LooseBallRace(
        future=future,
        points=xy[rows, cols],
        times=balls.times[rows, cols],
        p_us=p_us,
        p_them=p_them,
        shot_p=np.zeros(len(rows)),
        point_row=rows,
        exit_points=claims.exit_at[exit_rows, :2],
        exit_times=claims.exit_t[exit_rows],
        exit_mass=balls.mass[exit_rows] * claims.rest[exit_rows],
        exit_line=claims.exit_line[exit_rows],
        exit_last_us=balls.last_us[exit_rows],
        exit_row=exit_rows,
        path_futures=path_futures,
    )


def with_recovery_share(race: LooseBallRace, rows: np.ndarray, share: float) -> LooseBallRace:
    """``race`` with our share of the in-play mass on the points of ``rows`` set to the measured ``share``. The race
    still decides where the ball is won and what leaves the pitch: the in-play mass of those points keeps its total,
    our points scale to ``share`` of it and theirs to the rest. Where one team wins none of it, each point splits by
    ``share``."""
    p = rows
    us, them = float(race.p_us[p].sum()), float(race.p_them[p].sum())
    if us + them <= 1e-12:
        return race
    p_us, p_them = race.p_us.copy(), race.p_them.copy()
    if us > 1e-12 and them > 1e-12:
        p_us[p] *= share * (us + them) / us
        p_them[p] *= (1 - share) * (us + them) / them
    else:
        total = p_us[p] + p_them[p]
        p_us[p], p_them[p] = share * total, (1 - share) * total
    return replace(race, p_us=p_us, p_them=p_them)


def rebound_goal_rate(p_us: np.ndarray, shot_p: np.ndarray, rate: float) -> np.ndarray:
    """``shot_p`` scaled so its mean over our won mass ``p_us`` is the measured ``rate``: the engine still decides
    which rebound shot is better. Where every ``P`` is 0, each point our team wins gets ``rate``."""
    us = float(p_us.sum())
    if us <= 1e-12:
        return shot_p
    now = float(p_us @ shot_p) / us
    if now > 1e-12:
        return np.minimum(1.0, shot_p * (rate / now))
    return np.where(p_us > 1e-6, rate, 0.0)


def with_goal_mass(race: LooseBallRace, rows: np.ndarray, exits: np.ndarray, goal: float) -> LooseBallRace:
    """``race`` with the mass of its exits into the goal (``goal_for``) on ``exits`` set to ``goal``, and every other
    entry of those paths (points ``rows`` and the rest of ``exits``) scaled so the paths keep their total mass. The
    race still decides where the ball goes in and where the rest ends. Without a path into the goal, or with less
    mass on the paths than ``goal``, the goal mass is as near ``goal`` as the paths allow."""
    into = exits & (race.exit_line == "goal_for")
    now = float(race.exit_mass[into].sum())
    total = float(race.p_us[rows].sum() + race.p_them[rows].sum() + race.exit_mass[exits].sum())
    rest = total - now
    if now <= 1e-12 or total <= 1e-12 or rest <= 1e-12:
        return race  # no path into the goal, or no other entry to take the rest: the branch keeps its total
    goal = min(goal, total)
    keep = (total - goal) / rest if rest > 1e-12 else 1.0
    p_us, p_them, mass = race.p_us.copy(), race.p_them.copy(), race.exit_mass.copy()
    p_us[rows] *= keep
    p_them[rows] *= keep
    mass[exits & ~into] *= keep
    mass[into] *= goal / now
    return replace(race, p_us=p_us, p_them=p_them, exit_mass=mass)


def with_touch_goal(race: LooseBallRace, lo: int, hi: int, start: np.ndarray, rate: float) -> LooseBallRace:
    """``race`` with ``rate`` of the mass of the loose-ball branch of paths ``lo`` to ``hi - 1`` going into the goal
    (``goal_for``), the measured goal after a defending touch. The branch keeps its total: every other entry of it
    gives up the same share. Where the branch has paths into the goal, their goal mass scales to it
    (``with_goal_mass``), so the race still decides where the ball goes in. Where none has, each path gets a goal
    exit at the goal centre, at its start time ``start[row - lo]``, with ``rate`` of the path's own mass."""
    points = (race.point_row >= lo) & (race.point_row < hi)
    exits = (race.exit_row >= lo) & (race.exit_row < hi)
    total = float(race.p_us[points].sum() + race.p_them[points].sum() + race.exit_mass[exits].sum())
    if total <= 1e-12:
        return race
    goal = rate * total
    if float(race.exit_mass[exits & (race.exit_line == "goal_for")].sum()) > 1e-12:
        return with_goal_mass(race, points, exits, goal)
    rows = np.arange(lo, hi)
    # bincount of an empty selection returns int64 even with weights: force float before adding exit mass.
    own = np.bincount(race.point_row[points] - lo, race.p_us[points] + race.p_them[points], minlength=hi - lo).astype(float)
    own += np.bincount(race.exit_row[exits] - lo, race.exit_mass[exits], minlength=hi - lo)
    keep = 1.0 - rate
    p_us, p_them, mass = race.p_us.copy(), race.p_them.copy(), race.exit_mass.copy()
    p_us[points] *= keep
    p_them[points] *= keep
    mass[exits] *= keep
    live = own > 0
    n = int(live.sum())
    return replace(
        race,
        p_us=p_us,
        p_them=p_them,
        exit_points=np.concatenate([race.exit_points, np.tile([PITCH_X, GOAL_Y], (n, 1))]),
        exit_times=np.concatenate([race.exit_times, np.asarray(start, float)[live]]),
        exit_mass=np.concatenate([mass, rate * own[live]]),
        exit_line=np.concatenate([race.exit_line.astype(str), np.full(n, "goal_for")]),
        exit_last_us=np.concatenate([race.exit_last_us, np.zeros(n, bool)]),
        exit_row=np.concatenate([race.exit_row, rows[live]]),
    )


def near_goal(scene: Scene) -> bool:
    """An attacker other than the shooter (``scene.passer``) within ``NEAR_GOAL_M`` of the goal centre."""
    mates = np.arange(len(scene.attackers.pos)) != scene.passer
    pos = scene.attackers.pos[mates]
    pos = pos[np.isfinite(pos).all(axis=1)]
    return bool((np.linalg.norm(pos - (PITCH_X, GOAL_Y), axis=1) <= NEAR_GOAL_M).any())


# --------------------------------------------------------------------------------------------------------------------
# Rebound shots
# --------------------------------------------------------------------------------------------------------------------


def rebound_shot_p(engine: Engine, scene: Scene, point, time: float, keeper: KeeperState | None) -> float:
    """The engine's shot ``P`` (``Engine.shot_p``) from ``point`` against ``scene`` at ``time``: our player nearest
    to the point shoots from it, and a keeper still down from a dive lies where he landed and comes late by the time
    he needs to get up. A point beyond ``REBOUND_RANGE`` of the goal, or on the line, gets 0."""
    point = np.asarray(point, float)
    if np.hypot(PITCH_X - point[0], GOAL_Y - point[1]) > REBOUND_RANGE or point[0] >= PITCH_X - 0.5:
        return 0.0
    att = scene.attackers
    shooter = int(np.argmin(np.linalg.norm(att.pos - point, axis=1)))
    pos = att.pos.copy()
    pos[shooter] = point
    dfn = scene.defenders
    delay = 0.0
    if keeper is not None and dfn.is_gk.any():
        if keeper.phase(time) != "normal":
            gk_pos = dfn.pos.copy()
            gk_pos[np.argmax(dfn.is_gk)] = keeper.landing
            dfn = replace(dfn, pos=gk_pos)
        delay = max(0.0, keeper.free_time - time) if keeper.dives else 0.0
    return engine.shot_p(Scene(replace(att, pos=pos), dfn, shooter), keeper_delay=delay)


# --------------------------------------------------------------------------------------------------------------------
# Trees
# --------------------------------------------------------------------------------------------------------------------


def _velocity(path: np.ndarray, k) -> np.ndarray:
    """Ball velocity on a full-grid path at samples ``k`` (central difference; one-sided at the ends)."""
    k = np.asarray(k)
    lo = np.clip(k - 1, 0, N_SAMPLES - 1)
    hi = np.clip(k + 1, 0, N_SAMPLES - 1)
    return (path[hi] - path[lo]) / ((hi - lo).clip(1) * DT_SAMPLE)[..., None]


def quantile_points(mass: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Split ``mass`` along a path into ``n`` equal-mass bins; each bin keeps its own heaviest point and its mass. A
    bin's cost is the cost at that real path point, never at a mean of points."""
    cum = np.cumsum(mass)
    total = cum[-1] if len(cum) else 0.0
    if total <= 1e-12:
        return np.zeros(0, int), np.zeros(0)
    bins = np.minimum(((cum - 0.5 * mass) / total * n).astype(int), n - 1)
    idx, out = [], []
    for b in range(n):
        inside = np.flatnonzero((bins == b) & (mass > 0))
        if len(inside):
            idx.append(inside[np.argmax(mass[inside])])
            out.append(mass[inside].sum())
    return np.array(idx, int), np.array(out)


def _nearest(team: Team, points: np.ndarray) -> np.ndarray:
    d = np.linalg.norm(team.pos[None] - np.atleast_2d(points)[:, None, :2], axis=-1)
    return team.pos[np.argmin(d, axis=1)]


def _nearest_distance(team: Team, point: np.ndarray) -> float:
    """The distance from ``point`` to the nearest player of ``team`` (infinite without players)."""
    return float(np.linalg.norm(team.pos - point, axis=1).min()) if len(team.pos) else math.inf


@dataclass(frozen=True)
class PassTrees:
    """The failure branches of the options of one ``pass_costs`` call.

    Clean interceptions: equal-mass points with their times, masses and option (``clean_owner``). Clearances out of
    play: where each deflected path of a defender's uncontrolled touch leaves the pitch, with its time, line, the mass
    the clearance takes from that path and option (``clear_owner``); ``clearable[j]``, option ``j``'s uncontrolled
    mass on paths that leave the pitch, before the clearance takes its share. Per option, the loose-ball masses
    (touched, miscontrolled, unclaimed) and its paths ``spans[j]`` in the shared ``race``: the first
    ``deflection_samples`` paths are touched balls, the next as many heavy touches, the last the unclaimed ball.
    """

    clean_points: np.ndarray
    clean_times: np.ndarray
    clean_mass: np.ndarray
    clean_owner: np.ndarray
    clear_points: np.ndarray
    clear_times: np.ndarray
    clear_mass: np.ndarray
    clear_line: np.ndarray
    clear_owner: np.ndarray
    clearable: list[float]
    loose_mass: list[tuple[float, float, float]]
    spans: list[tuple[int, int]]
    race: LooseBallRace


@dataclass(frozen=True)
class ShotTree:
    """The failure branches of one shot. ``settled``: ``(name, mass, cost)`` of the branches that end without a race
    (``wide``, ``held``). ``loose``: ``(name, first path, end path, mass)`` of the branches that race in ``race``
    (``woodwork``, ``blocked``, ``parried``); ``race`` carries the rebound shot ``P`` and is ``None`` without them."""

    settled: list[tuple[str, float, float]]
    loose: list[tuple[str, int, int, float]]
    race: LooseBallRace | None


def conditional_cost(cost: float, mass: float, cap: float) -> float:
    """``C`` of a pass: its branches' mass-weighted cost over their mass (the failure mass), held to ``[0, cap]``;
    zero without failure mass."""
    return min(cap, max(0.0, cost / mass)) if mass > 1e-12 else 0.0


@dataclass
class EventTrees:
    """``C`` of passes and shots from their event trees (``kscev.FailureTrees``)."""

    tc: TreeConstants = field(default_factory=TreeConstants)

    # ---------------------------------------------------------------- passes

    def pass_costs(
        self,
        engine: Engine,
        scene: Scene,
        futures: Sequence[SceneFuture | None],
        placed: PlacedPaths,
        outcome: PassOutcome,
        rows,
    ) -> np.ndarray:
        """``C`` of each placed path ``rows`` (the nominal path of each option), read against ``futures[j]`` (the
        frame where ``None``): the mass-weighted mean of its branch costs over the failure mass ``1 - P``. The trees
        read every future through the tree grid (``GridFuture``); each stage prefetches the times of all paths at
        once."""
        grid: dict[int, GridFuture] = {}
        futures = [grid.setdefault(id(f), GridFuture(f if f is not None else FrameFuture(scene))) for f in futures]
        trees = self.pass_trees(engine, futures, placed, outcome, rows)
        consts, model = engine.consts, engine.model
        n_opts = len(rows)
        race = trees.race
        them = race.p_them > 1e-12
        # Opponent throw-ins on side_line exits occur ONLY when our team touched the ball last (exit_last_us=True)
        race_opp_throw = (race.exit_line == "side_line") & race.exit_last_us
        clear_side = trees.clear_line == "side_line"
        prefetch_each(
            [*futures, *race.path_futures, *race.path_futures, *futures],
            [
                *(trees.clean_times[trees.clean_owner == j] for j in range(n_opts)),
                *(race.times[them & (race.point_row == p)] for p in range(len(race.path_futures))),
                *(race.exit_times[race_opp_throw & (race.exit_row == p)] for p in range(len(race.path_futures))),
                *(trees.clear_times[clear_side & (trees.clear_owner == j)] for j in range(n_opts)),
            ],
        )

        # Single batched cost_opp across ALL options' clean interceptions, opponent-won race points, and opp throw-ins!
        n_clean = len(trees.clean_mass)
        them_idx = np.flatnonzero(them)
        n_them = len(them_idx)
        throw_idx = np.flatnonzero(race_opp_throw)
        n_throw = len(throw_idx)
        opp_futures: list[SceneFuture] = []
        opp_pts_parts, opp_t_parts = [], []
        if n_clean:
            opp_futures.extend(futures[int(o)] for o in trees.clean_owner)
            opp_pts_parts.append(trees.clean_points)
            opp_t_parts.append(trees.clean_times)
        if n_them:
            if race.path_futures:
                opp_futures.extend(race.path_futures[int(r)] for r in race.point_row[them_idx])
            else:
                opp_futures.extend([race.future] * n_them)
            opp_pts_parts.append(race.points[them_idx])
            opp_t_parts.append(race.times[them_idx])
        if n_throw:
            if race.path_futures:
                opp_futures.extend(race.path_futures[int(r)] for r in race.exit_row[throw_idx])
            else:
                opp_futures.extend([race.future] * n_throw)
            opp_pts_parts.append(np.clip(race.exit_points[throw_idx], (0.0, 0.0), (PITCH_X, PITCH_Y)))
            opp_t_parts.append(race.exit_times[throw_idx])

        if opp_pts_parts:
            all_opp = branch_costs.cost_opp_multi(
                opp_futures, np.concatenate(opp_pts_parts), np.concatenate(opp_t_parts), consts, model
            )
            cost_clean = all_opp[:n_clean]
            cost_them = all_opp[n_clean : n_clean + n_them]
            cost_throw = all_opp[n_clean + n_them :]
        else:
            cost_clean = np.zeros(0)
            cost_them = np.zeros(0)
            cost_throw = np.zeros(0)

        # Precompute static restart costs once
        gk_cost = branch_costs.goal_kick_cost(model)
        own_gk_cost = branch_costs.own_goal_kick_cost(model)
        c_cost = branch_costs.corner_cost(consts)

        # Map each race point and exit to its option index j via spans
        row_to_opt = np.empty(trees.spans[-1][1] if trees.spans else 0, int)
        for j, (lo, hi) in enumerate(trees.spans):
            row_to_opt[lo:hi] = j

        # Accumulate race weighted cost & mass per option in one vectorized pass
        race_val = np.zeros(n_opts)
        race_mass = np.zeros(n_opts)
        if len(race.points):
            p_opts = row_to_opt[race.point_row]
            gain_us = 100.0 * branch_costs.xt_at(model.xt, race.points[:, 0], race.points[:, 1])
            np.add.at(race_val, p_opts, -race.p_us * gain_us)
            np.add.at(race_mass, p_opts, race.p_us + race.p_them)
            if n_them:
                np.add.at(race_val, p_opts[them_idx], race.p_them[them_idx] * cost_them)
        if len(race.exit_mass):
            e_opts = row_to_opt[race.exit_row]
            e_cost = np.empty(len(race.exit_mass))
            # Clip side-line points for xt_at when our team gets the throw-in
            clipped_e = np.clip(race.exit_points, (0.0, 0.0), (PITCH_X, PITCH_Y))
            our_throw_xt = -100.0 * branch_costs.xt_at(model.xt, clipped_e[:, 0], clipped_e[:, 1])
            el = race.exit_line
            lu = race.exit_last_us
            e_cost = np.where(
                el == "goal_for",
                -100.0,
                np.where(
                    el == "goal_against",
                    100.0,
                    np.where(
                        el == "far_line",
                        np.where(lu, gk_cost, c_cost),
                        np.where(el == "own_line", np.where(lu, -c_cost, own_gk_cost), our_throw_xt),
                    ),
                ),
            )
            if n_throw:
                e_cost[throw_idx] = cost_throw
            np.add.at(race_val, e_opts, race.exit_mass * e_cost)
            np.add.at(race_mass, e_opts, race.exit_mass)

        # Accumulate clearance exit weighted cost & mass per option (clearances always have last_us=False)
        clear_val = np.zeros(n_opts)
        clear_mass_tot = np.zeros(n_opts)
        if len(trees.clear_mass):
            clipped_c = np.clip(trees.clear_points, (0.0, 0.0), (PITCH_X, PITCH_Y))
            our_c_xt = -100.0 * branch_costs.xt_at(model.xt, clipped_c[:, 0], clipped_c[:, 1])
            cl = trees.clear_line
            c_e_cost = np.where(
                cl == "goal_for",
                -100.0,
                np.where(
                    cl == "goal_against",
                    100.0,
                    np.where(cl == "far_line", c_cost, np.where(cl == "own_line", own_gk_cost, our_c_xt)),
                ),
            )
            np.add.at(clear_val, trees.clear_owner, trees.clear_mass * c_e_cost)
            np.add.at(clear_mass_tot, trees.clear_owner, trees.clear_mass)

        # Accumulate clean weighted cost & mass per option
        clean_val = np.zeros(n_opts)
        clean_mass_tot = np.zeros(n_opts)
        if n_clean:
            np.add.at(clean_val, trees.clean_owner, trees.clean_mass * cost_clean)
            np.add.at(clean_mass_tot, trees.clean_owner, trees.clean_mass)

        out = np.zeros(n_opts)
        for j in range(n_opts):
            total = clean_mass_tot[j]
            cost = clean_val[j]
            m_clear = clear_mass_tot[j]
            if m_clear > 1e-9:
                cost += clear_val[j]
                total += m_clear
            loose = sum(trees.loose_mass[j])
            if loose > 1e-9:
                r_m = race_mass[j]
                if r_m > 1e-12:
                    cost += loose * (race_val[j] / r_m)
                total += loose
            out[j] = conditional_cost(cost, total, consts.value_cap)
        return out

    def pass_trees(
        self, engine: Engine, futures: Sequence[SceneFuture], placed: PlacedPaths, outcome: PassOutcome, rows
    ) -> PassTrees:
        """The failure branches of each placed path ``rows``, read against ``futures[j]``, all loose balls in one
        race."""
        consts, tc = engine.consts, self.tc
        cc = tc.contacts
        n_def = tc.deflection_samples
        nodes = normal_nodes(n_def)
        samples = outcome.samples
        clean_pts, clean_t, clean_m, clean_owner = [], [], [], []
        clear_pts, clear_t, clear_m, clear_owner = [np.zeros((0, 2))], [np.zeros(0)], [np.zeros(0)], [np.zeros(0, int)]
        clear_line, clearable = [np.zeros(0, str)], []
        balls, spans, branch_mass = [], [], []
        start_row = 0
        k_full = samples
        rows_arr = np.asarray(rows)
        # A defender who reaches the ball first controls it (clean), or it comes off him loose.
        q = q_ctrl(placed.speed[rows_arr][:, k_full], placed.pos[rows_arr][:, k_full, 2], tc)
        touches = [
            stratified_rows(outcome.intercept[row] * (1 - q[j]), n_def)
            if float((outcome.intercept[row] * (1 - q[j])).sum()) / n_def > 1e-12
            else None
            for j, row in enumerate(rows)
        ]
        prefetch_each(futures, [SAMPLE_TIMES[k_full[i]] if i is not None else [] for i in touches])

        # Batch ALL leg deflections and heavy touches across all options into ONE single deflected_paths call!
        def_contacts, def_v_out = [], []
        leg_slots: list[tuple[int, int] | None] = []
        heavy_slots: list[tuple[int, int]] = []
        touch_ks: list[np.ndarray | None] = []
        touch_tk: list[np.ndarray | None] = []
        offset = 0
        for j, row in enumerate(rows):
            path = placed.pos[row]
            if touches[j] is not None:
                ks = k_full[touches[j]]
                t_k = SAMPLE_TIMES[ks]
                future = futures[j]
                at_touch = [future.at(float(t)) for t in t_k]
                legs = np.stack([_nearest(sc.defenders, path[k, :2])[0] for sc, k in zip(at_touch, ks, strict=True)])
                v_in = _velocity(path, ks)
                # The angle node turns relative to the side the leg is on, so a reflected touch turns the other way;
                # a leg on the ball's line turns by the scene's chirality, which the reflection also flips.
                sides = side_sign(
                    v_in, path[ks], legs, lambda at_touch=at_touch: [scene_chirality(sc) for sc in at_touch]
                )
                v_out = leg_deflection(v_in, path[ks], legs, cc, nodes * sides)
                def_contacts.append(path[ks])
                def_v_out.append(v_out)
                leg_slots.append((offset, offset + n_def))
                offset += n_def
                touch_ks.append(ks)
                touch_tk.append(t_k)
            else:
                leg_slots.append(None)
                touch_ks.append(None)
                touch_tk.append(None)
            arrival = int(outcome.arrival[row])
            v_heavy = heavy_touch(np.repeat(_velocity(path, arrival)[None], n_def, 0), cc, nodes)
            def_contacts.append(np.repeat(path[arrival][None], n_def, 0))
            def_v_out.append(v_heavy)
            heavy_slots.append((offset, offset + n_def))
            offset += n_def

        all_deflected = (
            deflected_paths(np.concatenate(def_contacts), np.concatenate(def_v_out), consts, cc)
            if def_contacts
            else DeflectedPaths(np.zeros((0, N_SAMPLES, 3)), np.zeros((0, N_SAMPLES)))
        )

        for j, row in enumerate(rows):
            future = futures[j]
            path = placed.pos[row]
            w = outcome.intercept[row]
            clean = w * q[j]
            uncontrolled = w * (1 - q[j])
            idx, m = quantile_points(clean, tc.interception_quantiles)
            clean_pts.append(path[k_full[idx], :2])
            clean_t.append(SAMPLE_TIMES[k_full[idx]])
            clean_m.append(m)
            clean_owner.append(np.full(len(idx), j))

            per_path = float(uncontrolled.sum()) / n_def
            if leg_slots[j] is not None:
                lo_d, hi_d = leg_slots[j]
                deflected = DeflectedPaths(all_deflected.pos[lo_d:hi_d], all_deflected.speed[lo_d:hi_d])
                t_touch = touch_tk[j]
                idx_t = touches[j]
            else:
                idx_t = np.zeros(n_def, int)
                deflected = DeflectedPaths(np.repeat(path[:1], n_def, 0)[:, None, :], np.zeros((n_def, 1)))
                t_touch = np.zeros(n_def)
            fan = LooseBalls.from_deflection(deflected, t_touch, np.zeros(n_def), False, futures=[future] * n_def)
            leaves, _, exit_at, exit_t, exit_line = _exits(fan.pos, fan.times)
            out = np.flatnonzero(leaves) if touches[j] is not None else np.zeros(0, int)
            c = np.zeros(n_def)
            if tc.clearance is not None and len(out):
                ko = k_full[idx_t[out]]
                t_out = SAMPLE_TIMES[ko]
                nearest = np.array(
                    [
                        _nearest_distance(future.at(float(t)).attackers, path[k, :2])
                        for t, k in zip(t_out, ko, strict=True)
                    ]
                )
                c[out] = clearance_chance(clearance_features(path[ko, 0], path[ko, 1], path[ko, 2], nearest), tc)
            clear_pts.append(exit_at[out, :2])
            clear_t.append(exit_t[out])
            clear_m.append(c[out] * per_path)
            clear_line.append(exit_line[out])
            clear_owner.append(np.full(len(out), j))
            clearable.append(len(out) * per_path)
            fan_mass = per_path * (1 - c)

            arrival = int(outcome.arrival[row])
            miscontrol = float(outcome.reach[row] * (1 - outcome.control[row]))
            unclaimed = float(outcome.unclaimed[row])
            masses = (float(fan_mass.sum()), miscontrol, unclaimed)
            branch_mass.append(masses)
            parts = [replace(fan, mass=fan_mass)]
            lo_h, hi_h = heavy_slots[j]
            heavy_def = DeflectedPaths(all_deflected.pos[lo_h:hi_h], all_deflected.speed[lo_h:hi_h])
            parts.append(
                LooseBalls.from_deflection(
                    heavy_def,
                    np.full(n_def, SAMPLE_TIMES[arrival]),
                    np.full(n_def, masses[1] / n_def),
                    True,
                    futures=[future] * n_def,
                )
            )
            # Nobody plays it at the arrival: skip run_on when unclaimed mass is zero (race drops it anyway).
            if masses[2] > 1e-9:
                own = run_on(
                    DeflectedPaths(path[arrival:][None], placed.speed[row, arrival:][None]),
                    consts,
                    _velocity(path, N_SAMPLES - 1)[None],
                )
            else:
                own = DeflectedPaths(path[arrival : arrival + 1][None], placed.speed[row, arrival : arrival + 1][None])
            parts.append(LooseBalls.from_deflection(own, [SAMPLE_TIMES[arrival]], [masses[2]], True, futures=[future]))
            balls += parts
            spans.append((start_row, start_row + 2 * n_def + 1))
            start_row += 2 * n_def + 1

        race = loose_ball_race(futures[0], LooseBalls.concat(balls), consts, tc.race)
        share = tc.measured.loose_recovery_own if tc.measured is not None else None
        if share is not None:
            # The measured share splits the in-play mass inside each loose branch (touched, miscontrolled,
            # unclaimed), so every branch keeps the total the tree gives it.
            for lo, hi in spans:
                n = (hi - lo - 1) // 2
                for a, b in ((lo, lo + n), (lo + n, lo + 2 * n), (lo + 2 * n, hi)):
                    race = with_recovery_share(race, (race.point_row >= a) & (race.point_row < b), share)
        return PassTrees(
            np.concatenate(clean_pts),
            np.concatenate(clean_t),
            np.concatenate(clean_m),
            np.concatenate(clean_owner),
            np.concatenate(clear_pts),
            np.concatenate(clear_t),
            np.concatenate(clear_m),
            np.concatenate(clear_line),
            np.concatenate(clear_owner),
            clearable,
            branch_mass,
            spans,
            race,
        )

    # ---------------------------------------------------------------- shots

    def shot_cost(self, engine: Engine, scene: Scene, future: SceneFuture | None, shot: ShotContext) -> float:
        """The branch cost of a shot: the mass-weighted mean over wide, woodwork, blocked, saved and held, saved and
        parried. It can be negative; the shot label's ``C`` floors it at 0 (``Engine._label_shot``)."""
        tree = self.shot_tree(engine, scene, future, shot)
        cost = sum(m * c for _, m, c in tree.settled)
        total = sum(m for _, m, _ in tree.settled)
        if tree.race is not None:
            # The loose-ball branches race in one: each path carries its branch's mass.
            loose = sum(m for *_, m in tree.loose)
            cost += loose * race_cost(tree.race, "shot", engine.consts, engine.model)
            total += loose
        return float(cost / total) if total > 1e-12 else _keeper_kick_cost(scene, engine.model)

    def shot_tree(self, engine: Engine, scene: Scene, future: SceneFuture | None, shot: ShotContext) -> ShotTree:
        """The failure branches of one shot, all loose balls in one race with the rebound shot ``P`` of each point
        our team wins. Without ``future``, each branch reads the future ``engine.futures`` gives the execution path
        it comes off (the frame without ``engine.futures``), through the tree grid (``GridFuture``)."""
        consts, tc = engine.consts, self.tc
        frame = GridFuture(future if future is not None else FrameFuture(scene))
        own: dict[int, SceneFuture] = {}

        def futures_of(rows) -> list[SceneFuture]:
            if future is not None or engine.futures is None:
                return [frame] * len(rows)
            need = sorted({int(r) for r in rows} - own.keys())
            if need:
                plans = [shot_plan(shot.paths[r]) for r in need]
                own.update(zip(need, map(GridFuture, engine.futures(scene, plans)), strict=True))
            return [own[int(r)] for r in rows]

        dfn = scene.defenders
        gk = dfn.pos[np.argmax(dfn.is_gk)] if dfn.is_gk.any() else np.array([PITCH_X - 1.0, GOAL_Y])
        keeper_kick = _keeper_kick_cost(scene, engine.model)
        out = shot.outcome
        w = shot.weights
        off = shot.missed + (float(w @ out.off_target) if out is not None else 0.0)
        if out is None:
            return ShotTree([("wide", off, keeper_kick)], [], None)

        settled: list[tuple[str, float, float]] = []
        balls: list[LooseBalls] = []
        loose: list[tuple[str, int, int, float]] = []

        def add(name: str, b: LooseBalls, m: float) -> None:
            lo = sum(len(x.mass) for x in balls)
            balls.append(b)
            loose.append((name, lo, lo + len(b.mass), m))

        n = tc.deflection_samples
        # Strata walk the shot paths by lateral offset (``mirror_strata``), so a reflected shot picks the reflected
        # paths; a block's angle node is shared by the strata of both halves and turns relative to the blocker's side.
        half_nodes = normal_nodes((n + 1) // 2)
        end = shot.paths[:, -1]
        path_keys = {"lateral": end[:, 1] - GOAL_Y, "ties": (end[:, 0], end[:, 2])}

        # Pre-collect all shot path indices that need futures across woodwork/blocked/parried so engine.futures runs ONCE!
        wood_y, wood_z, wood_m = woodwork_bands(shot.aim, shot.sigma)
        share, source = _surviving_share(shot, wood_y, wood_z)
        wood_m = wood_m * share
        fed = source >= 0
        carried = np.bincount(source[fed], weights=wood_m[fed], minlength=len(w)).astype(float)
        cap = w * out.off_target
        scale = np.where(carried > cap, cap / np.maximum(carried, 1e-300), 1.0)
        wood_m = np.where(fed, wood_m * scale[np.maximum(source, 0)], wood_m)
        wood = min(float(wood_m.sum()), off)
        wood_pick = mirror_strata(wood_m, n, wood_y - GOAL_Y, (wood_z,))[0] if wood > 1e-6 else None

        blocked = w * out.blocked
        blk_pick, blk_half = mirror_strata(blocked, n, **path_keys) if blocked.sum() > 1e-6 else (None, None)

        saved = w * out.saved
        parried = np.zeros_like(saved)
        parry_pick = None
        if saved.sum() > 1e-6:
            rows = np.flatnonzero((saved > 0) & (out.save_k >= 0))
            ks = out.save_k[rows]
            speed = np.linalg.norm(
                np.stack([_velocity(shot.paths[i], k) for i, k in zip(rows, ks, strict=True)]), axis=1
            )
            held = held_share(speed, out.save_at[rows, 2], tc)
            settled.append(("held", float(saved[rows] @ held), keeper_kick))
            parried[rows] = saved[rows] * (1 - held)
            if parried.sum() > 1e-6:
                parry_pick = mirror_strata(parried, n, **path_keys)[0]

        all_shot_rows = []
        if wood_pick is not None:
            all_shot_rows.extend(int(r) for r in source[wood_pick])
        if blk_pick is not None:
            all_shot_rows.extend(int(r) for r in blk_pick)
        if parry_pick is not None:
            all_shot_rows.extend(int(r) for r in parry_pick)
        if all_shot_rows:
            futures_of(all_shot_rows)

        if wood_pick is not None:
            pick = wood_pick
            _, _, t_line, v_line = _line_crossings(shot.paths[source[pick]])
            hit = woodwork_hit(wood_y[pick], wood_z[pick], v_line, tc.contacts)
            cross = np.column_stack([np.full(n, PITCH_X), wood_y[pick], wood_z[pick]])
            run = np.linalg.norm(hit.contact - cross, axis=1) / np.maximum(np.linalg.norm(v_line, axis=1), 1e-9)
            t_hit = t_line - run
            add(
                "woodwork",
                LooseBalls.from_deflection(
                    deflected_paths(hit.contact, hit.v_out, consts),
                    t_hit,
                    np.full(n, wood / n),
                    True,
                    futures=futures_of(source[pick]),
                ),
                wood,
            )
        settled.append(("wide", off - wood, keeper_kick))

        if blk_pick is not None:
            pick = blk_pick
            ks = out.block_k[pick]
            ball = shot.paths[pick, ks]
            t_k = SAMPLE_TIMES[ks]
            fut = futures_of(pick)
            prefetch_each(fut, t_k)
            at_block = [f.at(float(t)) for f, t in zip(fut, t_k, strict=True)]
            bodies = np.stack([sc.defenders.pos[b] for sc, b in zip(at_block, out.blocker[pick], strict=True)])
            v_in = np.stack([_velocity(shot.paths[i], k) for i, k in zip(pick, ks, strict=True)])
            angles = half_nodes[blk_half] * side_sign(
                v_in, ball, bodies, lambda at_block=at_block: [scene_chirality(sc) for sc in at_block]
            )
            v_out = block_deflection(v_in, ball, bodies, tc.contacts, angles)
            mass = float(blocked.sum())
            add(
                "blocked",
                LooseBalls.from_deflection(
                    deflected_paths(ball, v_out, consts, tc.contacts),
                    t_k,
                    np.full(n, mass / n),
                    False,
                    futures=fut,
                ),
                mass,
            )

        if parry_pick is not None:
            pick = parry_pick
            ks = out.save_k[pick]
            ball = out.save_at[pick]
            lateral = ball[:, 1] - gk[1]
            v_in = np.stack([_velocity(shot.paths[i], k) for i, k in zip(pick, ks, strict=True)])
            dive = np.stack([np.zeros(n), np.sign(lateral)], -1)
            v_out = parry_deflection(v_in, dive, tc.contacts)
            keepers = [
                KeeperState(
                    (float(gk[0]), float(gk[1])),
                    float(lat),
                    consts,
                    tc.t_up,
                    (float(at[0]), float(at[1])),
                    float(t_save),
                )
                for lat, at, t_save in zip(lateral, ball, out.save_t[pick], strict=True)
            ]
            mass = float(parried.sum())
            b = LooseBalls.from_deflection(
                deflected_paths(ball, v_out, consts, tc.contacts),
                out.save_t[pick],
                np.full(n, mass / n),
                False,
                keepers,
                futures_of(pick),
            )
            add("parried", b, mass)

        if not balls:
            return ShotTree(settled, loose, None)
        every = LooseBalls.concat(balls)
        race = loose_ball_race(frame, every, consts, tc.race)
        # Measured shares replace the simulated ones (PRD §6.1 fallback): the attackers' recovery per rebound branch
        # and side, the rebound goal rate after a recovery, and the goal after a defending touch.
        measured = tc.measured or MeasuredShares()
        if measured.goal_deflection is not None:
            # A goal after a defending touch: the measured rate per blocked or parried shot, of each of those branches
            # (the woodwork is no touch); each branch keeps its total.
            for name, lo, hi, _ in loose:
                if name in DEFENDING_TOUCH:
                    race = with_touch_goal(race, lo, hi, every.start[lo:hi], measured.goal_deflection)
        side = "near" if near_goal(scene) else "far"
        rebound_rows = {}
        for name, lo, hi, _ in loose:
            if name not in ("blocked", "parried"):
                continue
            rows = (race.point_row >= lo) & (race.point_row < hi)
            rebound_rows[name] = rows
            share = getattr(measured, f"attacker_recovery_{'block' if name == 'blocked' else 'save'}_{side}")
            if share is not None:
                race = with_recovery_share(race, rows, share)
        goal_rate = measured.rebound_goal
        # Each point our team wins is a rebound shot against the scene at its recovery time and its own path's keeper.
        shot_p = np.zeros(len(race.p_us))
        won = race.p_us > 1e-6
        if goal_rate == 0.0:
            # A measured rate of 0: no rebound shot of these branches scores, so none needs its P.
            for rows in rebound_rows.values():
                won &= ~rows
        won = np.flatnonzero(won)
        prefetch_each(
            [race.path_futures[r] if race.path_futures else frame for r in race.point_row[won]], race.times[won]
        )
        for i in won:
            t = float(race.times[i])
            keeper = every.keeper[race.point_row[i]]
            fut = race.path_futures[race.point_row[i]] if race.path_futures else frame
            shot_p[i] = rebound_shot_p(engine, fut.at(t), race.points[i], t, keeper)
        if goal_rate is not None:
            for rows in rebound_rows.values():
                shot_p[rows] = rebound_goal_rate(race.p_us[rows], shot_p[rows], goal_rate)
        return ShotTree(settled, loose, replace(race, shot_p=shot_p))


def _line_crossings(paths: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Where each shot path first crosses the far goal line: whether it does, the crossing point, its time and the
    velocity on the step that crosses (the last step where it never does)."""
    beyond = paths[..., 0] >= PITCH_X
    k1 = np.maximum(np.argmax(beyond, axis=1), 1)
    k1 = np.where(beyond.any(axis=1), k1, paths.shape[1] - 1)
    rows = np.arange(len(paths))
    p0, p1 = paths[rows, k1 - 1], paths[rows, k1]
    f = np.clip((PITCH_X - p0[:, 0]) / np.maximum(p1[:, 0] - p0[:, 0], 1e-9), 0, 1)
    return beyond.any(axis=1), p0 + f[:, None] * (p1 - p0), SAMPLE_TIMES[k1 - 1] + f * DT_SAMPLE, (p1 - p0) / DT_SAMPLE


def _surviving_share(shot: ShotContext, ys: np.ndarray, zs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each goal-line point ``(y, z)`` by the woodwork: the untouched share (``off_target``) of the shot's
    off-target path whose crossing is nearest to it, when one crosses within the woodwork's reach plus the spread
    ``sigma`` of it, and that path's row; 0 and row -1 where none does, so mass no path can carry there never hits
    the woodwork."""
    paths = shot.paths
    none = (np.zeros(len(ys)), np.full(len(ys), -1))
    if shot.outcome is None or not len(paths):
        return none
    over, cross, _, _ = _line_crossings(paths)
    wide = over & ((np.abs(cross[:, 1] - GOAL_Y) > GOAL_INNER_HALF_WIDTH) | (cross[:, 2] > GOAL_INNER_HEIGHT))
    if not wide.any():
        return none
    gap = np.hypot(cross[wide, 1][None] - np.asarray(ys)[:, None], cross[wide, 2][None] - np.asarray(zs)[:, None])
    near = gap.min(axis=1) <= POST_RADIUS + BALL_RADIUS + shot.sigma
    nearest = np.flatnonzero(wide)[np.argmin(gap, axis=1)]
    return np.where(near, shot.outcome.off_target[nearest], 0.0), np.where(near, nearest, -1)


def _keeper_kick_cost(scene: Scene, model: ValueModel) -> float:
    """The opponent's goal kick after a wide or held shot, taken from where their keeper stands."""
    dfn = scene.defenders
    gk = dfn.pos[np.argmax(dfn.is_gk)] if dfn.is_gk.any() else np.array([PITCH_X - 1.0, GOAL_Y])
    return GOAL_VALUE * float(xt_opp_at(model.xt, *gk))


def woodwork_bands(aim: tuple[float, float], sigma: float, cells: int = 8):
    """Where the off-target spread crosses within reach of the woodwork: cell centres ``(y, z)`` across each post
    and the bar, and the Gaussian mass of the shot's spread (centred on ``aim``) in each cell."""
    reach = POST_RADIUS + BALL_RADIUS
    edges = np.linspace(-reach, reach, cells + 1)
    mid = 0.5 * (edges[1:] + edges[:-1])

    def mass(lo, hi, mu):
        scale = sigma * math.sqrt(2)
        return 0.5 * (_erf((np.asarray(hi) - mu) / scale) - _erf((np.asarray(lo) - mu) / scale))

    ys, zs, ms = [], [], []
    under_bar = float(mass(0.0, GOAL_INNER_HEIGHT, aim[1]))
    for post in POST_Y:
        ys.append(post + mid)
        zs.append(np.full(cells, min(max(aim[1], 0.2), GOAL_INNER_HEIGHT - 0.1)))
        ms.append(mass(post + edges[:-1], post + edges[1:], aim[0]) * under_bar)
    # The bar: its reach starts where the on-target mouth ends, so the bands do not overlap.
    lo_z = BAR_Z + edges[:-1]
    hi_z = BAR_Z + edges[1:]
    across = float(mass(POST_Y[0], POST_Y[1], aim[0]))
    ys.append(np.full(cells, min(max(aim[0], POST_Y[0] + 0.5), POST_Y[1] - 0.5)))
    zs.append(0.5 * (lo_z + hi_z))
    ms.append(mass(lo_z, hi_z, aim[1]) * across)
    return np.concatenate(ys), np.concatenate(zs), np.concatenate(ms)


def tree_engine(
    consts: EngineConstants | None = None, model: ValueModel | None = None, tc: TreeConstants | None = None
) -> Engine:
    """An engine whose ``C`` comes from the event trees."""
    return Engine(consts, model, EventTrees(tc or TreeConstants()))
