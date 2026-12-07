"""Predicted scenes after the kick (PRD §6.1): the one interface that ``V``, ``C``, the event trees and the Gate 1a
checks read.

``Ŝ(t)`` is one sampled future of one hidden-state sample. The learned movement model (``halo_sport/movement.py``)
implements ``SceneFuture``; the two simple futures here are the fallbacks and baselines of the Gate 1a checks:

- ``FrameFuture``: the frame at the pass, unchanged at every time. Reach times count from it.
- ``ConstantVelocityFuture``: every player keeps his frame velocity, at most ``PITCH_MARGIN`` outside the pitch.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Protocol, runtime_checkable

import numpy as np

from halo_sport.kscev import PITCH_X, PITCH_Y, Scene, Team

# No predicted position lies more than this far outside the pitch (PRD §6.1, DEFAULT).
PITCH_MARGIN = 2.0
# The event trees read their futures through a grid of this many times per second: the 0.1 s step of the ball
# path (PRD §6.1).
TREE_TIMES_PER_S = 10


class SceneFuture(Protocol):
    """One sampled future of a scene: the players' positions and velocities at ``t`` seconds after the kick."""

    def at(self, t: float) -> Scene: ...


@runtime_checkable
class BatchedFuture(Protocol):
    """A ``SceneFuture`` whose scenes cost a check each: its class runs the checks of many of its futures, each at
    its own times, at once."""

    def at(self, t: float) -> Scene: ...

    @classmethod
    def prefetch_batch(cls, futures: list, times: list[np.ndarray]) -> None: ...


def prefetch_each(futures, times) -> None:
    """Compute ``futures[i].at(t)`` for every ``t`` of ``times[i]`` (a time or an array), one batch per class of
    ``BatchedFuture``; any other future computes each scene when it is read."""
    pairs: dict[int, tuple[BatchedFuture, list[np.ndarray]]] = {}
    for f, ts in zip(futures, times, strict=True):
        if isinstance(f, BatchedFuture):
            arr = np.ravel(np.asarray(ts, float))
            if len(arr):
                pairs.setdefault(id(f), (f, []))[1].append(arr)
    if not pairs:
        return
    by_class: dict[type, tuple[list, list]] = {}
    for f, ts in pairs.values():
        fs, tss = by_class.setdefault(type(f), ([], []))
        fs.append(f)
        tss.append(ts[0] if len(ts) == 1 else np.concatenate(ts))
    for cls, (fs, tss) in by_class.items():
        cls.prefetch_batch(fs, tss)


def prefetch_times(future: SceneFuture, times) -> None:
    """``prefetch_each`` of one future."""
    prefetch_each([future], [times])


def tree_grid_bracket(t) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each time of ``t``, the tree-grid times below and above it and its weight on the one above; a time on the
    grid has weight 0 and is its own lower time. One grid time is always the same float, and times that differ only
    by float error (``0.3`` and ``3 * 0.1``) get the same bracket and weight."""
    x = np.round(np.maximum(np.asarray(t, float), 0.0) * TREE_TIMES_PER_S, 6)
    k = np.floor(x)
    w = x - k
    return k / TREE_TIMES_PER_S, (k + 1) / TREE_TIMES_PER_S, w


def _blend(a: Team, b: Team, w: float) -> Team:
    omw = 1.0 - w
    return Team(omw * a.pos + w * b.pos, omw * a.vel + w * b.vel, a.top_speed, a.max_acc, a.max_dec, a.is_gk)


@dataclass(frozen=True, eq=False)
class GridFuture:
    """``future`` read through the tree grid: the scene at a time between two grid times is the linear blend of
    their scenes, so the branches share the scenes of the grid times and each keeps its own time."""

    future: SceneFuture
    blends: dict[tuple[float, float], Scene] = field(default_factory=dict, repr=False)

    def at(self, t: float) -> Scene:
        x = round((t if t > 0.0 else 0.0) * TREE_TIMES_PER_S, 6)
        k = math.floor(x)
        w = x - k
        lo = k / TREE_TIMES_PER_S
        if w == 0.0:
            return self.future.at(lo)
        key = (lo, w)
        hit = self.blends.get(key)
        if hit is None:
            a = self.future.at(lo)
            b = self.future.at((k + 1) / TREE_TIMES_PER_S)
            hit = Scene(_blend(a.attackers, b.attackers, w), _blend(a.defenders, b.defenders, w), a.passer, a.offside_line)
            self.blends[key] = hit
        return hit

    @classmethod
    def prefetch_batch(cls, futures: list[GridFuture], times: list[np.ndarray]) -> None:
        grid = []
        for ts in times:
            lo, hi, w = tree_grid_bracket(ts)
            grid.append(np.concatenate([lo, hi[w > 0.0]]))
        prefetch_each([g.future for g in futures], grid)


def clip_to_pitch(pos: np.ndarray, margin: float = PITCH_MARGIN) -> np.ndarray:
    return np.clip(pos, (-margin, -margin), (PITCH_X + margin, PITCH_Y + margin))


@dataclass(frozen=True)
class FrameFuture:
    """The frame at the pass at every time."""

    scene: Scene

    def at(self, t: float) -> Scene:
        return self.scene


@dataclass(frozen=True)
class ConstantVelocityFuture:
    """Every player moves on with his frame velocity; horizon 0 returns the frame itself."""

    scene: Scene

    def at(self, t: float) -> Scene:
        if t <= 0.0:
            return self.scene
        return Scene(_moved(self.scene.attackers, t), _moved(self.scene.defenders, t), self.scene.passer)


def _moved(team: Team, t: float) -> Team:
    """The team at ``t``: a player held at the pitch margin on an axis has no velocity along it."""
    free = team.pos + team.vel * t
    pos = clip_to_pitch(free)
    return Team(pos, np.where(pos == free, team.vel, 0.0), team.top_speed, team.max_acc, team.max_dec, team.is_gk)
