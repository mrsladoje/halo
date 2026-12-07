"""Predicted scenes after the kick (PRD §6.1): the one interface that ``V``, ``C``, the event trees and the Gate 1a
checks read.

``Ŝ(t)`` is one sampled future of one hidden-state sample. The learned movement model (``halo_sport/movement.py``)
implements ``SceneFuture``; the two simple futures here are the fallbacks and baselines of the Gate 1a checks:

- ``FrameFuture``: the frame at the pass, unchanged at every time. Reach times count from it.
- ``ConstantVelocityFuture``: every player keeps his frame velocity, at most ``PITCH_MARGIN`` outside the pitch.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Protocol, runtime_checkable

import numpy as np

from halo_sport.kscev import PITCH_X, PITCH_Y, Scene, Team

# No predicted position lies more than this far outside the pitch (PRD §6.1, DEFAULT).
PITCH_MARGIN = 2.0
# The event trees read their futures on a grid of this many times per second: the 0.1 s step of the ball path
# (PRD §6.1).
TREE_TIMES_PER_S = 10


class SceneFuture(Protocol):
    """One sampled future of a scene: the players' positions and velocities at ``t`` seconds after the kick."""

    def at(self, t: float) -> Scene: ...


@runtime_checkable
class BatchedFuture(Protocol):
    """A ``SceneFuture`` whose scenes cost a check each, which it runs for many times at once."""

    def at(self, t: float) -> Scene: ...

    def prefetch_times(self, times) -> None: ...


def prefetch_times(future: SceneFuture, times) -> None:
    """Compute ``future.at(t)`` for every ``t`` of ``times`` in one batch where ``future`` batches; any other future
    computes each scene when it is read."""
    if isinstance(future, BatchedFuture):
        future.prefetch_times(times)


def on_tree_grid(t):
    """``t`` rounded to the nearest time of the tree grid; one grid time is always the same float."""
    return np.round(np.asarray(t, float) * TREE_TIMES_PER_S) / TREE_TIMES_PER_S


@dataclass(frozen=True)
class GridFuture:
    """``future`` read at the nearest time of the tree grid (``on_tree_grid``), so branches whose times round alike
    share one scene and one cached check."""

    future: SceneFuture

    def at(self, t: float) -> Scene:
        return self.future.at(float(on_tree_grid(t)))

    def prefetch_times(self, times) -> None:
        prefetch_times(self.future, np.unique(on_tree_grid(times)))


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
    return replace(team, pos=pos, vel=np.where(pos == free, team.vel, 0.0))
