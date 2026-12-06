"""Thin stand-ins for session C's ``halo_sport.branch_costs`` and ``halo_sport.ball_events`` (PRD §7.3).

They keep the agreed call shapes, so the swap is one import in ``event_trees`` and ``fit_event_trees``:

- ``cost_opp(future, points, times, consts, model) -> np.ndarray``
- ``race_outcome_cost(race, kind, consts, model) -> float`` with ``kind`` in ``{"pass", "shot"}``
- ``detect_contacts(track) -> list[BallContact]``

Delete this module when C's modules land.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from halo_sport.kscev import (
    GOAL_VALUE,
    GOAL_Y,
    PITCH_X,
    EngineConstants,
    ValueModel,
    turnover_costs,
    xt_at,
    xt_opp_at,
)

GOAL_KICK_X = 5.5
SPEED_JUMP = 3.0
JUMP_WINDOW = 0.08
CONTACT_RADIUS = 1.5


def cost_opp(future, points, times, consts: EngineConstants, model: ValueModel) -> np.ndarray:
    """The opponent's threat after winning the ball at each point, with our players where ``future`` has them at
    each time. Points that share a scene are costed in one batch."""
    pts = np.asarray(points, float).reshape(-1, 2)
    times = np.broadcast_to(np.asarray(times, float), len(pts))
    out = np.zeros(len(pts))
    groups: dict[int, tuple[object, list[int]]] = {}
    for i, t in enumerate(times):
        scene = future.at(float(t))
        groups.setdefault(id(scene), (scene, []))[1].append(i)
    for scene, rows in groups.values():
        out[rows] = turnover_costs(scene, pts[rows], consts, model)
    return out


def race_outcome_cost(race, kind: str, consts: EngineConstants, model: ValueModel) -> float:
    """The expected cost of a loose-ball race (PRD §6.1, loose-ball race outcomes), its masses taken as one whole."""
    corner = GOAL_VALUE * consts.shot_outcomes.corner_goal_rate
    total = race.p_us.sum() + race.p_them.sum() + race.exit_mass.sum()
    if total <= 1e-12:
        return 0.0
    ours = GOAL_VALUE * xt_at(model.xt, race.points[:, 0], race.points[:, 1])
    if kind == "shot":
        ours = np.maximum(ours, GOAL_VALUE * race.shot_p)
    cost = -(race.p_us @ ours)

    line, last_us, m = race.exit_line, race.exit_last_us, race.exit_mass
    goal_kick_them = float(GOAL_VALUE * xt_opp_at(model.xt, PITCH_X - GOAL_KICK_X, GOAL_Y))
    goal_kick_us = float(GOAL_VALUE * xt_at(model.xt, GOAL_KICK_X, GOAL_Y))
    throw_us = GOAL_VALUE * xt_at(model.xt, race.exit_points[:, 0], race.exit_points[:, 1])
    fixed = np.select(
        [line == "goal_for", line == "goal_against", line == "far_line", line == "own_line"],
        [
            np.full(len(m), -GOAL_VALUE),
            np.full(len(m), GOAL_VALUE),
            np.where(last_us, goal_kick_them, -corner),
            np.where(last_us, corner, -goal_kick_us),
        ],
        -throw_us,
    )
    # The opponent's ball in play: every point they win, and every throw-in they get, costed in one batch.
    their_throw = (line == "side_line") & last_us
    fixed = np.where(their_throw, 0.0, fixed)
    cost += m @ fixed
    them = race.p_them > 0
    pts = np.concatenate([race.points[them], race.exit_points[their_throw]])
    if len(pts):
        times = np.concatenate([race.times[them], race.exit_times[their_throw]])
        weights = np.concatenate([race.p_them[them], m[their_throw]])
        cost += weights @ cost_opp(race.future, pts, times, consts, model)
    return float(cost / total)


@dataclass(frozen=True)
class BallContact:
    """A contact on the ball track: the frame, the nearest player column, the ball position, and the ball velocity
    before and after (m/s, 3D)."""

    frame: int
    player: int
    ball: np.ndarray
    v_in: np.ndarray
    v_out: np.ndarray


def detect_contacts(track, frames=None) -> list[BallContact]:
    """Contacts on the ball track: a ball speed or velocity change over 3 m/s within 0.08 s with a player within
    1.5 m (a deflection can turn the ball without slowing it).

    ``frames`` limits the search to those frames. Velocities are mean differences over 0.12 s before the first and
    after the last frame of the jump, so the jump frames themselves do not blur them.
    """
    ball = np.asarray(track.ball, float)
    fps = track.fps
    step = max(1, round(JUMP_WINDOW * fps))
    span = max(1, round(0.12 * fps))
    vel = np.full_like(ball, np.nan)
    vel[1:] = (ball[1:] - ball[:-1]) * fps
    same = np.r_[False, track.period[1:] == track.period[:-1]]
    vel[~same] = np.nan
    candidates = np.arange(span + 1, len(ball) - step - span - 1) if frames is None else np.asarray(frames)
    out: list[BallContact] = []
    last = -(10**9)
    for f in candidates:
        if f - last < step + span or f < span + 1 or f + step + span >= len(ball):
            continue
        before = vel[f - span + 1 : f + 1]
        after = vel[f + step + 1 : f + step + span + 1]
        if np.isnan(before).any() or np.isnan(after).any():
            continue
        v_in, v_out = before.mean(axis=0), after.mean(axis=0)
        if np.linalg.norm(v_out - v_in) < SPEED_JUMP:
            continue
        here = ball[f + step // 2, :2]
        d = np.linalg.norm(track.pos[f + step // 2] - here, axis=1)
        if not np.isfinite(d).any() or np.nanmin(d) > CONTACT_RADIUS:
            continue
        out.append(BallContact(int(f), int(np.nanargmin(d)), ball[f + step // 2].copy(), v_in, v_out))
        last = f
    return out
