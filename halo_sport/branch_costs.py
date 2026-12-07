"""The costs at the end of each event-tree branch (PRD §6.1, Value and cost): opponent possession, goal kick, corner,
throw-in, and the loose-ball race outcomes. Unit: goals per 100 possessions; positive is bad for the passing team.

Every point is in the scene frame: our team attacks towards ``x = PITCH_X``. ``cost_opp`` reads the players from the
sampled future at each loss time, so our players who are out of position count from where they are when the ball is
lost.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from halo_sport.kscev import (
    GOAL_Y,
    PITCH_X,
    PITCH_Y,
    EngineConstants,
    Scene,
    ValueModel,
    attackers_out_of_position_scenes,
    turnover_costs,
    xt_at,
    xt_cell,
    xt_opp_at,
)
from halo_sport.scene_future import SceneFuture, prefetch_each, prefetch_times

# A goal kick is taken from the goal area; 5.5 m is its depth.
GOAL_AREA_DEPTH = 5.5
RACE_KINDS = ("pass", "shot")
EXIT_LINES = ("goal", "own_goal", "side")


def cost_opp_multi(
    futures: list[SceneFuture], points: np.ndarray, times: np.ndarray, consts: EngineConstants, model: ValueModel
) -> np.ndarray:
    """Batched ``cost_opp`` across ``m`` points, each with its own ``futures[j]`` and ``times[j]``, in ONE
    ``reach_time_pairs`` call across all unique resolved scenes."""
    pts = np.asarray(points, float).reshape(-1, 2)
    m = len(pts)
    if m == 0:
        return np.zeros(0, float)
    ts = np.asarray(times, float)
    # Deduplicate (future, t) -> resolved Scene object (and further deduplicate identical Scene objects by id)
    ft_to_scene: dict[tuple[int, float], Scene] = {}
    scene_map: dict[int, int] = {}
    scenes: list[Scene] = []
    scene_idx = np.empty(m, int)
    for j in range(m):
        f = futures[j]
        t = float(ts[j])
        ft_key = (id(f), t)
        sc = ft_to_scene.get(ft_key)
        if sc is None:
            sc = f.at(t)
            ft_to_scene[ft_key] = sc
        sid = id(sc)
        idx = scene_map.get(sid)
        if idx is None:
            idx = len(scenes)
            scene_map[sid] = idx
            scenes.append(sc)
        scene_idx[j] = idx
    out = attackers_out_of_position_scenes(scenes, scene_idx, pts, consts)
    ix, iy = xt_cell(PITCH_X - pts[:, 0], PITCH_Y - pts[:, 1])
    c = 100.0 * model.xt[ix, iy] * np.exp(consts.beta_c * out) / model.z_c[ix, iy]
    return np.minimum(consts.value_cap, c)


def cost_opp(
    future: SceneFuture, points: np.ndarray, times: np.ndarray, consts: EngineConstants, model: ValueModel
) -> np.ndarray:
    """``cost_opp(r, t) = min(cap, 100 xT_opp(r) exp(beta_c OOP(r; S(t))) / Z_c(cell))`` for each point ``(m, 2)`` at
    its own time ``(m,)``, with the players of ``future.at(t)``. Points whose times give the same scene object are
    costed in one batch (each point's cost depends on its own point and scene only)."""
    pts = np.asarray(points, float).reshape(-1, 2)
    m = len(pts)
    if m == 0:
        return np.zeros(0, float)
    ts = np.broadcast_to(np.asarray(times, float), (m,))
    prefetch_times(future, np.unique(ts))
    return cost_opp_multi([future] * m, pts, ts, consts, model)


def goal_kick_cost(model: ValueModel, spot: tuple[float, float] | None = None) -> float:
    """The opponent's goal kick: ``100 xT_opp(spot)``; by default the spot is the edge of their goal area."""
    x, y = spot if spot is not None else (PITCH_X - GOAL_AREA_DEPTH, GOAL_Y)
    return float(100 * xt_opp_at(model.xt, x, y))


def own_goal_kick_cost(model: ValueModel) -> float:
    """Our goal kick: ``-100 xT`` at the edge of our goal area."""
    return float(-100 * xt_at(model.xt, GOAL_AREA_DEPTH, GOAL_Y))


def corner_cost(consts: EngineConstants) -> float:
    """Our corner: ``-100 corner_goal_rate``."""
    return -100 * consts.shot_outcomes.corner_goal_rate


def throw_in_cost(
    future: SceneFuture, point, time: float, ours: bool, consts: EngineConstants, model: ValueModel
) -> float:
    """A throw-in at ``point``: ``-100 xT(r)`` for us, ``cost_opp(r, t)`` for the opponent."""
    r = np.clip(np.asarray(point, float), (0.0, 0.0), (PITCH_X, PITCH_Y))
    if ours:
        return float(-100 * xt_at(model.xt, r[0], r[1]))
    return float(cost_opp(future, r[None], np.array([time]), consts, model)[0])


@dataclass(frozen=True)
class RaceExit:
    """The share of a race where the ball leaves the pitch first.

    ``line`` is ``"goal"`` (the opponent's goal line, ``x = PITCH_X``), ``"own_goal"`` (ours, ``x = 0``), or
    ``"side"``. ``last_touch_ours`` is True when our team touched the ball last.
    """

    line: str
    point: tuple[float, float]
    time: float
    mass: float
    last_touch_ours: bool


@dataclass(frozen=True)
class Race:
    """The result of one loose-ball race on a deflected path, from the scenes of ``future``.

    Per playable point ``r`` ``(m, 2)`` at ball time ``times``: ``ours`` and ``theirs`` are the chances that each team
    wins the ball there. ``shot_p`` is the engine's shot ``P`` from each point (needed for a shot race only). ``exits``
    hold the mass where the ball leaves the pitch first. The masses need not sum to 1; the cost is their weighted mean.
    """

    future: SceneFuture
    points: np.ndarray
    times: np.ndarray
    ours: np.ndarray
    theirs: np.ndarray
    exits: tuple[RaceExit, ...] = ()
    shot_p: np.ndarray | None = None


def exit_cost(race: Race, ex: RaceExit, consts: EngineConstants, model: ValueModel) -> float:
    """The restart after the ball leaves the pitch: a corner or goal kick on either goal line, a throw-in on a side."""
    if ex.line == "goal":
        return goal_kick_cost(model) if ex.last_touch_ours else corner_cost(consts)
    if ex.line == "own_goal":
        return -corner_cost(consts) if ex.last_touch_ours else own_goal_kick_cost(model)
    if ex.line == "side":
        return throw_in_cost(race.future, ex.point, ex.time, not ex.last_touch_ours, consts, model)
    raise ValueError(f"RaceExit.line must be one of {EXIT_LINES}, got {ex.line!r}")


def race_outcome_cost(race: Race, kind: str, consts: EngineConstants, model: ValueModel) -> float:
    """The mass-weighted mean cost of a loose-ball race (PRD §6.1, Loose-ball race).

    Our team wins at ``r``: a pass gets ``-100 xT(r)``, a shot ``-max(100 P_shot(r), 100 xT(r))``. The opponent wins at
    ``r`` at ``t_r``: ``cost_opp(r, t_r)``. The ball leaves the pitch: ``exit_cost``. Raises on an unknown ``kind``,
    on a shot race without ``shot_p``, and on a race with no mass.
    """
    if kind not in RACE_KINDS:
        raise ValueError(f"kind must be one of {RACE_KINDS}, got {kind!r}")
    pts = np.asarray(race.points, float).reshape(-1, 2)
    ours = np.asarray(race.ours, float)
    theirs = np.asarray(race.theirs, float)
    total = float(ours.sum() + theirs.sum() + sum(ex.mass for ex in race.exits))
    if total <= 1e-12:
        raise ValueError("a race with no mass has no outcome; the caller drops the branch instead")
    gain = 100 * xt_at(model.xt, pts[:, 0], pts[:, 1]) if len(pts) else np.zeros(0)
    if kind == "shot":
        if race.shot_p is None:
            raise ValueError("a shot race needs shot_p, the engine's shot P from each race point")
        gain = np.maximum(100 * np.asarray(race.shot_p, float), gain)
    value = -float(ours @ gain)
    live = theirs > 1e-12
    if live.any():
        value += float(theirs[live] @ cost_opp(race.future, pts[live], np.asarray(race.times)[live], consts, model))
    value += sum(ex.mass * exit_cost(race, ex, consts, model) for ex in race.exits)
    return value / total
