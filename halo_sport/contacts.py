"""Contact physics of PRD §6.1: the five contact models and the precomputed table of deflected ball paths.

Each model maps the incoming ball velocity to the outgoing one with at most two fitted constants. The deflected path is
a table lookup (by outgoing speed, elevation and contact height), rotated to the outgoing heading and moved to the
contact point, so a deflection costs no integration.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import numpy as np

from halo_sport.kscev import (
    BALL_RADIUS,
    BALL_TYPES,
    CROSSBAR,
    DT_SAMPLE,
    GOAL_HALF_WIDTH,
    GOAL_Y,
    N_SAMPLES,
    PITCH_X,
    EngineConstants,
    integrate_flight,
    normal_quantile,
)

POST_RADIUS = 0.06
POST_Y = (GOAL_Y - GOAL_HALF_WIDTH - POST_RADIUS, GOAL_Y + GOAL_HALF_WIDTH + POST_RADIUS)
BAR_Z = CROSSBAR + POST_RADIUS
# Height of the body plane's centre in a block, and the highest leg contact.
BODY_CENTRE = 1.0
LEG_HEIGHT = 0.6
# A player who reaches the ball path puts his body or leg into it: the centre of the contact plane sits this deep
# ahead of the ball, and at most this far to the side the player came from. The fitted spread carries the rest.
CONTACT_DEPTH = 0.25
BODY_SIDE = 0.1
LEG_SIDE = 0.25

# Deflection table grid: outgoing speed (m/s), elevation (degrees), contact height (m).
TABLE_SPEEDS = np.arange(0.0, 37.0, 1.0)
TABLE_ELEVATIONS = np.arange(-90.0, 91.0, 5.0)
TABLE_HEIGHTS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
# A loose ball runs on past the table's horizon until it is slower than REST_SPEED (m/s), for at most ROLL_ON more
# horizons.
REST_SPEED = 0.3
ROLL_ON = 2


@dataclass(frozen=True)
class ContactConstants:
    """At most two fitted constants per contact type (PRD §6.1). Spreads are the standard deviation, in radians, of
    the contact normal (block, leg) or of the outgoing heading (heavy touch).

    Restitutions, ``parry_lambda`` and ``heavy_share`` are PRD start values; the spreads have no PRD start value and
    are DEFAULT until the fit.
    """

    block_restitution: float = 0.4
    block_spread: float = 0.5
    leg_restitution: float = 0.4
    leg_spread: float = 0.4
    parry_lambda: float = 0.6
    parry_restitution: float = 0.3
    post_restitution: float = 0.6
    heavy_share: float = 0.35
    heavy_spread: float = 0.35


# --------------------------------------------------------------------------------------------------------------------
# Samples
# --------------------------------------------------------------------------------------------------------------------


@cache
def normal_nodes(n: int) -> np.ndarray:
    """``n`` equal-mass standard normal nodes (the quantiles at ``(j + 0.5) / n``) in a fixed shuffled order, so a
    stratified sample ``j`` of a branch and its angle node are not tied together. The same for every option (common
    random numbers)."""
    q = normal_quantile((np.arange(n) + 0.5) / n)
    return q[np.random.default_rng(0).permutation(n)]


def stratified_rows(mass: np.ndarray, n: int) -> np.ndarray:
    """``n`` rows drawn from ``mass`` by its inverse cumulative distribution at ``(j + 0.5) / n``: equal-mass strata."""
    cum = np.cumsum(mass)
    total = cum[-1]
    if total <= 0:
        return np.zeros(n, int)
    u = (np.arange(n) + 0.5) / n * total
    return np.minimum(np.searchsorted(cum, u, side="right"), len(mass) - 1)


# --------------------------------------------------------------------------------------------------------------------
# Contact models
# --------------------------------------------------------------------------------------------------------------------


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def reflect(v_in: np.ndarray, normal: np.ndarray, restitution: float) -> np.ndarray:
    """Impulse off a plane: the normal component reverses and keeps ``restitution`` of its size, the rest is kept."""
    vn = np.minimum(np.sum(v_in * normal, axis=-1), 0.0)
    return v_in - ((1 + restitution) * vn)[..., None] * normal


def _rotate_z(v: np.ndarray, angle: np.ndarray) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    out = v.copy()
    out[..., 0] = c * v[..., 0] - s * v[..., 1]
    out[..., 1] = s * v[..., 0] + c * v[..., 1]
    return out


def contact_centre(v_in, ball, body, side: float) -> np.ndarray:
    """Where the body centre is when it meets the ball: on the ball path ``CONTACT_DEPTH`` ahead of the ball, moved
    to the side the player came from by at most ``side`` metres. ``body`` is the player's position ``(..., 2)``."""
    heading = np.asarray(v_in, float)[..., :2]
    flat = np.hypot(heading[..., 0], heading[..., 1])[..., None]
    along = np.where(flat > 1e-6, heading / np.maximum(flat, 1e-9), np.array([1.0, 0.0]))
    across = np.stack([-along[..., 1], along[..., 0]], -1)
    lateral = np.sum((np.asarray(body, float)[..., :2] - ball[..., :2]) * across, axis=-1)
    return ball[..., :2] + across * np.clip(lateral, -side, side)[..., None] + along * CONTACT_DEPTH


def plane_deflection(
    v_in, ball, body, centre_height: float, side: float, restitution: float, spread: float, nodes
) -> np.ndarray:
    """Body block and leg deflection: an impulse off a plane whose normal points from the body centre (at
    ``centre_height``, placed by ``contact_centre``) to the ball, turned about the vertical by ``spread * nodes``.

    A normal that faces away from the incoming ball is mirrored to face it.
    """
    v_in, ball = np.asarray(v_in, float), np.asarray(ball, float)
    body = contact_centre(v_in, ball, body, side)
    # The body part that meets the ball is at the ball's height, up to the plane's centre height.
    height = np.minimum(ball[..., 2:3], centre_height)
    centre = np.concatenate([body, np.broadcast_to(height, body.shape[:-1] + (1,))], axis=-1)
    offset = ball - centre
    v_hat = _unit(v_in)
    # The horizontal part keeps at least 0.3 m, so a ball straight above the body centre still has a side normal.
    flat = np.hypot(offset[..., 0], offset[..., 1])
    side = np.where(
        (flat > 1e-6)[..., None], offset[..., :2] / np.maximum(flat, 1e-9)[..., None], -_unit(v_hat[..., :2])
    )
    normal = _unit(np.concatenate([side * np.maximum(flat, 0.3)[..., None], offset[..., 2:3]], axis=-1))
    facing = np.sum(normal * v_hat, axis=-1)
    normal = np.where((facing > 0)[..., None], _unit(normal - 2 * facing[..., None] * v_hat), normal)
    normal = _unit(_rotate_z(normal, spread * np.asarray(nodes, float)))
    return reflect(v_in, normal, restitution)


def block_deflection(v_in, ball, body, cc: ContactConstants, nodes) -> np.ndarray:
    """A shot off a blocker's body plane (restitution ``e_b``, spread ``kappa_b``)."""
    return plane_deflection(v_in, ball, body, BODY_CENTRE, BODY_SIDE, cc.block_restitution, cc.block_spread, nodes)


def leg_deflection(v_in, ball, body, cc: ContactConstants, nodes) -> np.ndarray:
    """A pass off a defender's leg, contact at most ``LEG_HEIGHT`` high (restitution ``e_l``, spread ``kappa_l``)."""
    ball = np.array(ball, float)
    ball[..., 2] = np.minimum(ball[..., 2], LEG_HEIGHT)
    return plane_deflection(v_in, ball, body, LEG_HEIGHT / 2, LEG_SIDE, cc.leg_restitution, cc.leg_spread, nodes)


def parry_deflection(v_in, dive_dir, cc: ContactConstants) -> np.ndarray:
    """A keeper's palm: normal ``normalize(-v_in_hat + lambda * dive_dir)``, restitution ``e_k``. Keepers push the
    ball wide, along their dive."""
    v_in = np.asarray(v_in, float)
    dive = np.zeros_like(v_in)
    dive[..., :2] = _unit(np.asarray(dive_dir, float))
    normal = _unit(-_unit(v_in) + cc.parry_lambda * dive)
    return reflect(v_in, normal, cc.parry_restitution)


def heavy_touch(v_in, cc: ContactConstants, nodes) -> np.ndarray:
    """A miscontrolled ball leaves at ``r_h`` of its arrival speed, its heading turned by ``kappa_h * nodes``."""
    v_in = np.asarray(v_in, float)
    out = _rotate_z(v_in * cc.heavy_share, cc.heavy_spread * np.asarray(nodes, float))
    out[..., 2] = cc.heavy_share * np.maximum(v_in[..., 2], 0.0)
    return out


@dataclass(frozen=True)
class WoodworkHit:
    """Balls that hit a post or the bar: the ball centre at contact ``(m, 3)``, the outgoing velocity, and the mask."""

    contact: np.ndarray
    v_out: np.ndarray
    hit: np.ndarray


def woodwork_hit(y_line, z_line, v_in, cc: ContactConstants) -> WoodworkHit:
    """Exact cylinder geometry on the swept path: a ball whose centre would cross the goal line at ``(y_line,
    z_line)`` on a straight path with velocity ``v_in`` hits a post (vertical cylinder) or the bar (horizontal
    cylinder) when that path enters ``POST_RADIUS + BALL_RADIUS`` of the axis at or before the crossing, within the
    cylinder's length; an oblique path can meet a post well away from where it crosses. The first cylinder met wins.
    It reflects off the cylinder normal at the contact point with ``e_w``.
    """
    y = np.atleast_1d(np.asarray(y_line, float))
    z = np.atleast_1d(np.asarray(z_line, float))
    v = np.atleast_2d(np.asarray(v_in, float))
    v_hat = _unit(v)
    reach = POST_RADIUS + BALL_RADIUS
    cross = np.stack([np.full_like(y, PITCH_X), y, z], -1)
    contact = cross.copy()
    normal = np.zeros_like(v)
    first = np.full(len(y), np.inf)
    # Each cylinder: the coordinate across its axis besides x (y for a post, z for the bar), its centre there, and
    # whether a contact point lies along its length.
    cylinders = [(1, p, lambda at: np.abs(at[:, 2]) <= BAR_Z) for p in POST_Y]
    cylinders.append((2, BAR_Z, lambda at: np.abs(at[:, 1] - GOAL_Y) <= GOAL_HALF_WIDTH + POST_RADIUS))
    for axis, centre, along in cylinders:
        rel = np.stack([cross[:, 0] - PITCH_X, cross[:, axis] - centre], -1)
        d = np.stack([v_hat[:, 0], v_hat[:, axis]], -1)
        a = np.maximum(np.sum(d * d, -1), 1e-12)
        b = np.sum(rel * d, -1)
        c = np.sum(rel * rel, -1) - reach**2
        disc = b * b - a * c
        s = (-b - np.sqrt(np.maximum(disc, 0))) / a
        at = cross + s[:, None] * v_hat
        new = (disc >= 0) & (s <= 1e-9) & along(at) & (s < first)
        n2 = np.stack([at[:, 0] - PITCH_X, at[:, axis] - centre], -1) / reach
        n = np.zeros_like(v)
        n[:, 0], n[:, axis] = n2[:, 0], n2[:, 1]
        contact[new], normal[new], first[new] = at[new], n[new], s[new]
    hit = np.isfinite(first)
    v_out = np.where(hit[:, None], reflect(v, normal, cc.post_restitution), v)
    return WoodworkHit(contact, v_out, hit)


# --------------------------------------------------------------------------------------------------------------------
# Deflected paths
# --------------------------------------------------------------------------------------------------------------------


@cache
def deflection_table(consts: EngineConstants) -> tuple[np.ndarray, np.ndarray]:
    """Spin-free ball paths for every (speed, elevation, height) of the table grid, in the frame of their heading:
    positions ``(speeds, elevations, heights, S, 3)`` and speeds ``(..., S)``. Cached per constants."""
    s, e, h = np.meshgrid(TABLE_SPEEDS, TABLE_ELEVATIONS, TABLE_HEIGHTS, indexing="ij")
    flat = s.ravel(), e.ravel(), h.ravel()
    traj = integrate_flight(flat[0], flat[1], np.zeros((len(flat[0]), 3)), BALL_TYPES["ground"], consts, flat[2])
    shape = s.shape
    return traj.pos.reshape(shape + (N_SAMPLES, 3)), traj.speed.reshape(shape + (N_SAMPLES,))


@dataclass(frozen=True)
class DeflectedPaths:
    """Ball paths after a contact, sampled every 0.05 s from the contact: positions ``(m, S, 3)``, speeds ``(m, S)``."""

    pos: np.ndarray
    speed: np.ndarray


def _table_paths(contact, v_out, consts: EngineConstants) -> DeflectedPaths:
    """Table paths over the flight horizon: linear in speed, elevation and contact height, then rotated to the
    outgoing heading and moved to the contact point."""
    contact = np.atleast_2d(np.asarray(contact, float))
    v = np.atleast_2d(np.asarray(v_out, float))
    pos_table, speed_table = deflection_table(consts)
    flat = np.hypot(v[:, 0], v[:, 1])
    speed = np.clip(np.linalg.norm(v, axis=1), TABLE_SPEEDS[0], TABLE_SPEEDS[-1])
    lo = np.minimum((speed - TABLE_SPEEDS[0]).astype(int), len(TABLE_SPEEDS) - 2)
    fs = (speed - TABLE_SPEEDS[lo])[:, None]
    elev = np.degrees(np.arctan2(v[:, 2], flat))
    step = TABLE_ELEVATIONS[1] - TABLE_ELEVATIONS[0]
    ei = np.minimum(((elev - TABLE_ELEVATIONS[0]) / step).astype(int), len(TABLE_ELEVATIONS) - 2)
    fe = ((elev - TABLE_ELEVATIONS[ei]) / step)[:, None]
    height = np.clip(contact[:, 2], TABLE_HEIGHTS[0], TABLE_HEIGHTS[-1])
    hi = np.clip(np.searchsorted(TABLE_HEIGHTS, height, side="right") - 1, 0, len(TABLE_HEIGHTS) - 2)
    fh = ((height - TABLE_HEIGHTS[hi]) / (TABLE_HEIGHTS[hi + 1] - TABLE_HEIGHTS[hi]))[:, None]
    corners = [
        (ws * we * wh, lo + i, ei + j, hi + k)
        for i, ws in enumerate((1 - fs, fs))
        for j, we in enumerate((1 - fe, fe))
        for k, wh in enumerate((1 - fh, fh))
    ]
    local = sum(w[..., None] * pos_table[a, b, c] for w, a, b, c in corners)
    run = sum(w * speed_table[a, b, c] for w, a, b, c in corners)
    heading = np.arctan2(v[:, 1], v[:, 0])[:, None]
    c, s = np.cos(heading), np.sin(heading)
    out = np.empty_like(local)
    out[..., 0] = contact[:, 0:1] + c * local[..., 0] - s * local[..., 1]
    out[..., 1] = contact[:, 1:2] + s * local[..., 0] + c * local[..., 1]
    out[..., 2] = local[..., 2]
    return DeflectedPaths(out, run)


def run_on(paths: DeflectedPaths, consts: EngineConstants, v_end: np.ndarray | None = None) -> DeflectedPaths:
    """``paths`` continued until the ball rests: a path still faster than ``REST_SPEED`` at its end goes on by a
    table lookup from its last position and velocity, ``ROLL_ON`` times; a ball at rest stays where it is. ``v_end``
    is each path's velocity at its last sample; without it the heading is read from the last step, which a path of
    one sample does not have."""
    pos, speed = [paths.pos], [paths.speed]
    for i in range(ROLL_ON):
        last = pos[-1][:, -1]
        moving = speed[-1][:, -1] > REST_SPEED
        if i == 0 and v_end is not None:
            v = np.asarray(v_end, float)
        else:
            step = last - pos[-1][:, max(-2, -pos[-1].shape[1])]
            v = step / np.maximum(np.linalg.norm(step, axis=1), 1e-9)[:, None] * speed[-1][:, -1:]
        nxt = _table_paths(last, v, consts)
        pos.append(np.where(moving[:, None, None], nxt.pos, last[:, None])[:, 1:])
        speed.append(np.where(moving[:, None], nxt.speed, 0.0)[:, 1:])
    return DeflectedPaths(np.concatenate(pos, axis=1), np.concatenate(speed, axis=1))


def off_woodwork(paths: DeflectedPaths, cc: ContactConstants, consts: EngineConstants) -> DeflectedPaths:
    """``paths`` with their first goal-line crossing within reach of a post or the bar turned into a bounce: from the
    contact time on, each such path follows the reflected ball (``woodwork_hit``) by a fresh lookup. Either goal; one
    bounce per path."""
    pos, speed = paths.pos.copy(), paths.speed.copy()
    length = pos.shape[1]
    x = pos[..., 0]
    over = (x > PITCH_X) | (x < 0)
    over[:, 0] = False
    rows = np.flatnonzero(over.any(axis=1))
    if not len(rows):
        return paths
    k1 = np.argmax(over[rows], axis=1)
    p0, p1 = pos[rows, k1 - 1], pos[rows, k1]
    # Mirror the own goal end onto the far one, where woodwork_hit has its goal.
    far = p1[:, 0] > PITCH_X
    sign = np.where(far, 1.0, -1.0)
    m0, m1 = p0.copy(), p1.copy()
    m0[:, 0] = np.where(far, p0[:, 0], PITCH_X - p0[:, 0])
    m1[:, 0] = np.where(far, p1[:, 0], PITCH_X - p1[:, 0])
    frac = np.clip((PITCH_X - m0[:, 0]) / np.maximum(m1[:, 0] - m0[:, 0], 1e-9), 0, 1)
    cross = m0 + frac[:, None] * (m1 - m0)
    v = (m1 - m0) / DT_SAMPLE
    hit = woodwork_hit(cross[:, 1], cross[:, 2], v, cc)
    t_cross = (k1 - 1 + frac) * DT_SAMPLE
    t_hit = t_cross - np.linalg.norm(cross - hit.contact, axis=1) / np.maximum(np.linalg.norm(v, axis=1), 1e-9)
    for i in np.flatnonzero(hit.hit):
        contact, v_out = hit.contact[i].copy(), hit.v_out[i].copy()
        contact[0] = contact[0] if far[i] else PITCH_X - contact[0]
        v_out[0] *= sign[i]
        after = run_on(_table_paths(contact, v_out, consts), consts)
        # The bounce starts between samples: sample k onwards reads the new path f of a sample after its start.
        t = max(float(t_hit[i]), 0.0) / DT_SAMPLE
        k = max(int(np.ceil(t - 1e-9)), 1)
        f = k - t
        j = np.arange(length - k)
        j1 = np.minimum(j + 1, after.pos.shape[1] - 1)
        pos[rows[i], k:] = (1 - f) * after.pos[0, j] + f * after.pos[0, j1]
        speed[rows[i], k:] = (1 - f) * after.speed[0, j] + f * after.speed[0, j1]
    return DeflectedPaths(pos, speed)


def deflected_paths(contact, v_out, consts: EngineConstants, cc: ContactConstants | None = None) -> DeflectedPaths:
    """Deflected paths by table lookup (``_table_paths``), run on until the ball rests (``run_on``); with ``cc``, a
    path that meets a post or the bar bounces off it (``off_woodwork``)."""
    paths = run_on(_table_paths(contact, v_out, consts), consts)
    return off_woodwork(paths, cc, consts) if cc is not None else paths
