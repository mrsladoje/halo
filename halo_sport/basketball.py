"""M5 Basketball zero-shot transfer benchmark (PRD §6.5 "Basketball set").

Pure Python + NumPy, reusing ``halo_sport.kscev.reach_time`` unchanged (zero edits to ``kscev.py``).
Zero rows of this module ever enter training; generated datasets live only under ``data/eval/m5/``.

Data-source license check (PRD §6.5 & M5 brief):
- NBA SportVU 2015-16 tracking archives on GitHub (e.g. ``linouk23/NBA-Player-Movements``,
  ``sealneaward/nba-movement-data``) license their wrapper scripts under MIT, but the underlying raw NBA SportVU
  coordinate logs carry NO open-source redistribution license granted by the NBA (the league retains IP over its
  optical tracking feeds and restricted public endpoint access). Therefore SportVU raw data is NOT clearly usable for
  an Apache-2.0 benchmark, and we use the PRD §6.5 fallback: jittered 5v5 half-court sets (horns, 1-4 high,
  pick-and-roll, post entry) on a 28 x 15 m FIBA court with exact player states.

Published physics, kinematics, and shot-rate citations:
- Court geometry: FIBA Official Basketball Rules (2024), Art. 2.1 & 2.4 (28 x 15 m court, hoop 1.575 m from baseline
  rounded to 26.4 m for 0.1 m prompt display, 6.75 m 3-point arc, 6.60 m corner 3, 1.25 m restricted area,
  5.8 x 4.9 m paint).
- Basketball physical properties: FIBA Equipment Appendix (size 7 mass 0.625 kg, radius 0.1194 m); Okubo & Hubbard
  (2006) / Goff (2013) aerodynamic drag C_d = 0.54; FIBA floor bounce restitution e = 0.78, horizontal keep 0.80.
- Thrown pass speeds: Rojas et al. (2000), Malone et al. (2002), Okazaki & Rodacki (2012) — chest pass 9-15 m/s
  (catch height 0.90-1.65 m, zero floor bounces), bounce pass 7-14 m/s (single hardwood bounce rising into catch
  window), overhead lob 6.5-13.5 m/s at 34-56 deg (exact unstretched arc clearing 2.55 m deflection reach).
- Player kinematics: Abdelkrim et al. (2007), Scanlan et al. (2011) — half-court top speed 7.2 m/s, max_acc 4.8 m/s^2,
  max_dec 6.5 m/s^2, defender reaction 0.18 s (ASSUMPTION), receiver arm catch radius 0.85 m with 0.0 s anticipation
  delay (ASSUMPTION), defender deflection arm radius 0.50 m and vertical reach 2.55 m (ASSUMPTION).
- Shot make rates by zone & closest defender distance: NBA.com Second Spectrum Player Tracking Dashboards (2022-24
  league averages across Restricted Area, Paint Non-RA, Mid-Range, Corner 3, Above-the-Break 3 and closest-defender
  ratios ~0.68 at 0-2 ft, ~0.77 at 2-4 ft, ~0.92 at 4-6 ft, 1.00 at 6+ ft).
- Unified shot & pass accounting (Opus D6):
  - Steal cost C_pass = 1.1 transition PPP (PRD §6.5 / Cleaning the Glass).
  - Missed-shot cost C_shot = 0.5 net points (76% opponent half-court 1.00 PPP minus 24% NBA offensive rebound
    credit at 1.10 PPP = 0.496 -> 0.5 exact at 1-decimal print precision).
  - Shot value V_shot = 2.0 or 3.0; EV_shot = P_make * V_shot - (1 - P_make) * C_shot.
  - Pass value V_pass = max(possession_floor=0.7, recv_shot_ev) under the exact same shot convention so reset passes
    retain live half-court possession value instead of 0.0.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from functools import cache
from pathlib import Path

import numpy as np

from halo_sport import kscev
from halo_sport.causal_tags import OPEN_CONTROL, format_dt
from halo_sport.nonsport import MIN_EV_GAP, ev_gap_share, git_commit_hash, prompt_leaks, sha256_file
from halo_sport.reward import (
    SYSTEM_PROMPT,
    OptionTruth,
    best_index,
    choice_reward,
    engine_answer,
    engine_answer_is_exact,
    score,
)
from halo_sport.shortcut_rules import option_skill

# ---------------------------------------------------------------------------------------------------------------------
# Court geometry & basketball constants
# ---------------------------------------------------------------------------------------------------------------------

SPORT_LINE = "Sport: basketball (no offside)"
COURT_X = 28.0
COURT_Y = 15.0
HOOP_X = 26.4  # FIBA 28.0 - 1.575 = 26.425 m, rounded to 0.1 m prompt precision
HOOP_Y = 7.5
THREE_PT_RADIUS = 6.75  # FIBA 3-point arc radius (m)
CORNER_THREE_DY = 6.60  # FIBA corner 3 lateral distance from hoop centre (m)
RESTRICTED_RADIUS = 1.25  # FIBA restricted area radius (m)
PAINT_X_MIN = 22.2  # FIBA 28.0 - 5.8 m
PAINT_HALF_W = 2.45  # FIBA 4.9 / 2 m
TRAP_MARGIN = 0.25  # matches generate_dataset.py TRAP_MARGIN = 0.25 (PRD §6.2 / Opus §3.5 D5)
BBALL_CLEAR_MARGIN = 0.35  # s: scaled clear margin for half-court basketball (Opus §3.2 Medium)
MIN_PLAYER_SPACING = 0.70  # m: minimum pairwise separation across all 10 players

# Size 7 basketball physical properties (FIBA Equipment Appendix; Okubo & Hubbard 2006)
BBALL_MASS = 0.625  # kg
BBALL_RADIUS = 0.1194  # m
BBALL_AREA = math.pi * BBALL_RADIUS**2
BBALL_CD = 0.54
BBALL_BOUNCE_RESTITUTION = 0.78
BBALL_BOUNCE_KEEP = 0.80


@dataclass(frozen=True)
class BasketballConstants:
    """Kinematics, arm-reach, ball-flight, and unified value/cost constants for M5 basketball."""

    # Player kinematics (Abdelkrim et al. 2007; Scanlan et al. 2011; reaction, arm reach & timing ASSUMPTION)
    reaction: float = 0.18
    recv_reaction: float = 0.0  # intended receiver anticipates pass release (ASSUMPTION)
    recv_reach: float = 0.85  # extended arm catch radius of intended receiver (m, ASSUMPTION)
    def_reach: float = 0.50  # defender arm deflection/steal reach radius (m, ASSUMPTION)
    top_speed: float = 7.2
    max_acc: float = 4.8
    max_dec: float = 6.5
    speed_clamp: float = 9.5
    playable_height: float = 2.55  # standing + outstretched vertical deflection reach (m, ASSUMPTION)
    timing_scale: float = 0.12  # logistic timing scale for 0.4-1.1 s half-court passes (ASSUMPTION)
    # Execution error (compact hand-thrown basketball passes, ASSUMPTION)
    spread_base: float = 0.05
    spread_per_metre: float = 0.012
    spread_speed_gain: float = 0.35
    pressure_radius: float = 1.4
    pressure_scale: float = 1.20
    # Shot contest timing for causal obstacle tag (ASSUMPTION)
    shot_release_time: float = 0.45
    shot_contest_reach: float = 0.90
    # Unified value / cost convention (Opus D6 / PRD §6.5)
    steal_transition_cost: float = 1.1  # opponent transition PPP after a steal (PRD §6.5)
    missed_shot_cost: float = 0.5  # 0.76 * 1.00 opp half-court - 0.24 * 1.10 OREB credit (exact 1-dec)
    possession_floor: float = 0.5  # net value of keeping a late-clock reset possession (ASSUMPTION, never 0.0)
    # Tag thresholds (matching causal_tags.py spirit scaled to 28 x 15 m court)
    hoop_side_margin: float = 1.5
    pc_disc_radius: float = 2.2
    recover_window: float = 2.0
    threat_x: float = 23.0

    def to_engine_constants(self) -> kscev.EngineConstants:
        """Map basketball kinematics to ``kscev.EngineConstants`` for unchanged ``kscev.reach_time`` calls."""
        return kscev.EngineConstants(
            reaction=self.reaction,
            top_speed=self.top_speed,
            max_acc=self.max_acc,
            max_dec=self.max_dec,
            speed_clamp=self.speed_clamp,
            playable_height=self.playable_height,
            keeper_playable_height=self.playable_height,
            offside_tolerance=0.0,
            timing_scale=self.timing_scale,
            spread_base=self.spread_base,
            spread_per_metre=self.spread_per_metre,
            spread_speed_gain=self.spread_speed_gain,
            pressure_radius=self.pressure_radius,
            pressure_scale=self.pressure_scale,
            control_speed_free=14.0,
            control_speed_loss=0.005,
            control_height_free=2.0,
            control_height_loss=0.02,
            control_bounce_factor=0.99,
            control_runner_free=6.0,
            control_runner_loss=0.005,
            control_floor=0.80,
            pass_p_map=(1.0, 1.0, 0.0),
        )


@dataclass(frozen=True)
class BasketballPassType:
    """Additive thrown-ball specification for basketball (``chest``, ``bounce``, ``lob``)."""

    name: str
    speeds: tuple[float, float]
    speed_step: float
    angles: tuple[float, float]
    angle_step: float
    release_height: float
    catch_height: float
    control: float
    spread_scale: float
    aim_is_landing: bool = False
    require_bounce: bool = False


PASS_TYPES: dict[str, BasketballPassType] = {
    t.name: t
    for t in (
        # Rojas et al. (2000), Malone et al. (2002), Okazaki & Rodacki (2012):
        # Chest pass: direct trajectory from 1.35 m arriving in catch window [0.90, 1.65] m with 0 bounces.
        BasketballPassType("chest", (9.0, 15.0), 1.0, (1.5, 15.0), 1.5, 1.35, 1.30, 0.995, 0.85),
        # Bounce pass: downward launch from 1.15 m, single hardwood bounce rising into [0.75, 1.55] m.
        BasketballPassType(
            "bounce", (7.0, 14.0), 1.0, (-26.0, -8.0), 2.0, 1.15, 1.05, 0.990, 1.00, require_bounce=True
        ),
        # Lob pass: fine unstretched overhead grid (release 2.05 m, descending through 1.80 m catch height).
        BasketballPassType("lob", (6.5, 13.5), 0.35, (34.0, 56.0), 2.0, 2.05, 1.80, 0.975, 1.20, aim_is_landing=True),
    )
}


# ---------------------------------------------------------------------------------------------------------------------
# Additive basketball flight integration & unstretched launch tables (zero edits to kscev.py)
# ---------------------------------------------------------------------------------------------------------------------


def integrate_basketball_flight(
    speeds: np.ndarray,
    angles_deg: np.ndarray,
    pass_type: BasketballPassType,
) -> kscev.Trajectories:
    """Integrate basketball pass launches on the exact ``kscev`` sample grid (0.01 s steps, sampled every 0.05 s)."""
    speeds = np.asarray(speeds, float)
    angles = np.radians(np.asarray(angles_deg, float))
    n = len(speeds)
    pos = np.zeros((n, 3))
    pos[:, 2] = pass_type.release_height
    vel = np.stack([speeds * np.cos(angles), np.zeros(n), speeds * np.sin(angles)], axis=1)
    airborne = np.ones(n, bool)
    bounced = np.zeros(n, bool)
    rolling = np.zeros(n, bool)
    count = np.zeros(n, int)
    landing = np.full(n, np.nan)
    k_air = 0.5 * kscev.AIR_DENSITY * BBALL_AREA / BBALL_MASS

    out_pos = np.zeros((n, kscev.N_SAMPLES, 3))
    out_speed = np.zeros((n, kscev.N_SAMPLES))
    out_bounce = np.zeros((n, kscev.N_SAMPLES), bool)
    out_count = np.zeros((n, kscev.N_SAMPLES), int)
    steps_per_sample = int(round(kscev.DT_SAMPLE / kscev.DT_FLIGHT))
    total_steps = (kscev.N_SAMPLES - 1) * steps_per_sample

    for step in range(total_steps + 1):
        if step % steps_per_sample == 0:
            s = step // steps_per_sample
            out_pos[:, s] = pos
            out_speed[:, s] = np.linalg.norm(vel, axis=1)
            out_bounce[:, s] = bounced & ~rolling
            out_count[:, s] = count
        if step == total_steps:
            break
        prev_z = pos[:, 2].copy()
        speed = np.linalg.norm(vel, axis=1)
        safe = np.maximum(speed, 1e-9)
        acc = -(k_air * BBALL_CD * speed)[:, None] * vel
        acc[:, 2] -= np.where(airborne, kscev.GRAVITY, 0.0)
        roll = rolling & (speed > 1e-6)
        acc -= np.where(roll[:, None], (0.02 * kscev.GRAVITY / safe)[:, None] * vel, 0.0)
        new_vel = vel + acc * kscev.DT_FLIGHT
        rev = rolling & (np.sum(new_vel * vel, axis=1) <= 0)
        new_vel[rev] = 0.0
        new_vel[rolling, 2] = 0.0
        pos = pos + new_vel * kscev.DT_FLIGHT
        vel = new_vel

        if pass_type.aim_is_landing:
            desc = (
                airborne
                & np.isnan(landing)
                & (vel[:, 2] < 0)
                & (prev_z >= pass_type.catch_height)
                & (pos[:, 2] <= pass_type.catch_height)
            )
            if desc.any():
                frac = (prev_z[desc] - pass_type.catch_height) / np.maximum(prev_z[desc] - pos[desc, 2], 1e-9)
                x_prev = pos[desc, 0] - new_vel[desc, 0] * kscev.DT_FLIGHT
                landing[desc] = x_prev + frac * new_vel[desc, 0] * kscev.DT_FLIGHT

        hit = airborne & (pos[:, 2] <= 0.0) & (vel[:, 2] < 0)
        if hit.any():
            if not pass_type.aim_is_landing:
                first = hit & np.isnan(landing)
                landing[first] = np.hypot(pos[first, 0], pos[first, 1])
            pos[hit, 2] = 0.0
            vel[hit, 2] = -BBALL_BOUNCE_RESTITUTION * vel[hit, 2]
            vel[hit, :2] *= BBALL_BOUNCE_KEEP
            bounced |= hit
            count += hit
            settle = hit & (vel[:, 2] < 0.8)
            vel[settle, 2] = 0.0
            airborne &= ~settle
            rolling |= settle
    return kscev.Trajectories(out_pos, out_speed, out_bounce, landing, out_count)


@cache
def basketball_launch_table(pass_name: str) -> tuple[np.ndarray, kscev.Trajectories]:
    """Cached launch table ``(grid, Trajectories)`` for ``chest``, ``bounce``, or ``lob``."""
    pt = PASS_TYPES[pass_name]
    speeds = np.arange(pt.speeds[0], pt.speeds[1] + 1e-9, pt.speed_step)
    angles = np.arange(pt.angles[0], pt.angles[1] + 1e-9, pt.angle_step)
    grid = np.array([(s, a) for s in speeds for a in angles], float)
    return grid, integrate_basketball_flight(grid[:, 0], grid[:, 1], pt)


def _place_basketball_paths(
    pass_name: str,
    idx: np.ndarray,
    origin: np.ndarray,
    aims: np.ndarray,
) -> kscev.PlacedPaths:
    """Place exact, unstretched basketball launches ``idx`` from ``origin`` aimed toward ``aims``."""
    _, traj = basketball_launch_table(pass_name)
    local = traj.pos[idx].copy()
    speed = traj.speed[idx].copy()
    bouncing = traj.bouncing[idx].copy()
    delta = np.broadcast_to(np.asarray(aims, float) - origin, (len(local), 2))
    rot = np.arctan2(delta[:, 1], delta[:, 0])
    c, s = np.cos(rot)[:, None], np.sin(rot)[:, None]
    world = np.empty_like(local)
    world[..., 0] = origin[0] + c * local[..., 0] - s * local[..., 1]
    world[..., 1] = origin[1] + s * local[..., 0] + c * local[..., 1]
    world[..., 2] = local[..., 2]
    return kscev.PlacedPaths(world, speed, bouncing)


def candidate_basketball_launches(pass_name: str, distance: float) -> np.ndarray:
    """Launch indices in ``basketball_launch_table(pass_name)`` reaching ``distance`` cleanly without stretching."""
    pt = PASS_TYPES[pass_name]
    grid, traj = basketball_launch_table(pass_name)
    if distance < 1.5:
        return np.array([], int)
    if pt.aim_is_landing:
        # Exact unstretched lob launches whose descending catch_height lands within 0.45 m of distance
        err = np.abs(traj.landing - distance)
        peak_z = traj.pos[..., 2].max(axis=1)
        ok = np.where(np.isfinite(err) & (err <= 0.45) & (peak_z >= 2.60))[0]
        if len(ok) > 12:
            ok = ok[np.argsort(err[ok])[:12]]
        return ok
    d_along = np.hypot(traj.pos[..., 0], traj.pos[..., 1])
    reached = d_along >= distance
    has_reach = reached.any(axis=1)
    first_k = np.argmax(reached, axis=1)
    rows = np.arange(len(grid))
    z_arr = traj.pos[rows, first_k, 2]
    if pt.require_bounce:
        bounced_before = traj.bounces[rows, first_k] == 1
        good_bounce = np.isfinite(traj.landing) & (traj.landing >= 0.45 * distance) & (traj.landing <= 0.88 * distance)
        good_z = (z_arr >= 0.65) & (z_arr <= 1.65)
        return np.where(has_reach & bounced_before & good_bounce & good_z)[0]
    # Chest pass: zero bounces before arrival, arrives cleanly in chest catch height [0.90, 1.65] m
    no_bounce = traj.bounces[rows, first_k] == 0
    good_z = (z_arr >= 0.90) & (z_arr <= 1.65)
    return np.where(has_reach & no_bounce & good_z)[0]


# ---------------------------------------------------------------------------------------------------------------------
# Shot probability, V, C, and football-offside diagnostic
# ---------------------------------------------------------------------------------------------------------------------


def is_three_pointer(x: float, y: float) -> bool:
    """True when ``(x, y)`` is behind the FIBA 3-point line (6.75 m arc or 6.60 m corner line)."""
    dx = HOOP_X - x
    dy = abs(y - HOOP_Y)
    if x >= HOOP_X - 1.4:
        return dy >= CORNER_THREE_DY
    return math.hypot(dx, dy) >= THREE_PT_RADIUS


def shot_zone_and_base_rate(x: float, y: float) -> tuple[str, float, float]:
    """Return ``(zone_name, wide_open_make_rate, points_value)`` from NBA Second Spectrum tracking averages."""
    d_hoop = math.hypot(HOOP_X - x, y - HOOP_Y)
    if is_three_pointer(x, y):
        if x >= HOOP_X - 2.0 and abs(y - HOOP_Y) >= CORNER_THREE_DY:
            return "corner_3", 0.41, 3.0
        if d_hoop <= 8.5:
            return "above_break_3", 0.38, 3.0
        return "deep_3", float(0.38 * math.exp(-0.28 * (d_hoop - 8.5))), 3.0
    if d_hoop <= RESTRICTED_RADIUS:
        return "restricted_area", 0.69, 2.0
    if x >= PAINT_X_MIN and abs(y - HOOP_Y) <= PAINT_HALF_W:
        return "paint_non_ra", 0.49, 2.0
    return "mid_range", 0.46, 2.0


def closest_defender_discount(d_def: float) -> float:
    """Closest-defender FG% multiplier matching NBA Second Spectrum ratios (~0.68 at 0-2 ft, ~0.77 at 2-4 ft, ~0.92 at 4-6 ft)."""
    return float(0.60 + 0.40 * (1.0 - math.exp(-0.95 * max(0.0, d_def))))


def shot_make_prob(shooter_xy: np.ndarray, def_pos: np.ndarray) -> tuple[float, float, str]:
    """Return ``(make_prob, point_value, zone)`` for a shot from ``shooter_xy`` against ``def_pos``."""
    zone, base_rate, pts = shot_zone_and_base_rate(float(shooter_xy[0]), float(shooter_xy[1]))
    d_def = 10.0 if len(def_pos) == 0 else float(np.hypot(*(def_pos - shooter_xy).T).min())
    p = float(np.clip(base_rate * closest_defender_discount(d_def), 0.01, 0.95))
    return p, pts, zone


def football_offside_forbidden(scene: kscev.Scene, receiver_idx: int) -> bool:
    """Paper diagnostic (PRD §9): would football's offside law forbid a pass to ``receiver_idx``?"""
    if receiver_idx == scene.passer or len(scene.defenders) < 2:
        return False
    rx = float(scene.attackers.pos[receiver_idx, 0])
    bx = float(scene.ball[0])
    second_last_x = float(np.sort(scene.defenders.pos[:, 0])[::-1][1])
    return rx > COURT_X / 2.0 and rx > bx and rx > second_last_x


# ---------------------------------------------------------------------------------------------------------------------
# Reach-time with arm radius (reusing kscev.reach_time unchanged) & pass evaluation
# ---------------------------------------------------------------------------------------------------------------------


def _single_player_team(team: kscev.Team, idx: int) -> kscev.Team:
    return kscev.Team(
        team.pos[idx : idx + 1],
        team.vel[idx : idx + 1],
        team.top_speed[idx : idx + 1],
        team.max_acc[idx : idx + 1],
        team.max_dec[idx : idx + 1],
        team.is_gk[idx : idx + 1],
    )


def _reach_time_with_radius(team: kscev.Team, xy: np.ndarray, reaction: float, radius: float) -> np.ndarray:
    """Vectorized ``kscev.reach_time_pairs`` crediting a player's arm-reach disc (``radius``).

    Geometrically exact: if post-reaction position ``p_r = pos + vel * reaction`` is within ``radius`` of ``q``,
    the player touches ``q`` at ``t = reaction``; otherwise they run to ``q_eff = q + radius * (p_r - q) / ||p_r - q||``.
    """
    pts = np.asarray(xy, float)
    orig_shape = pts.shape[:-1]
    flat = pts.reshape(-1, 2)
    n_players = len(team)
    m = len(flat)
    if n_players == 0 or m == 0:
        return np.empty((n_players, *orig_shape), float)
    p_r = team.pos + team.vel * reaction  # (n_players, 2)
    delta = p_r[:, None, :] - flat[None, :, :]  # (n_players, m, 2)
    dist = np.hypot(delta[..., 0], delta[..., 1])  # (n_players, m)
    unit = delta / np.maximum(dist, 1e-9)[..., None]
    q_eff = flat[None, :, :] + radius * unit  # (n_players, m, 2)
    who = np.repeat(np.arange(n_players, dtype=int), m)
    t_run = kscev.reach_time_pairs(team, who, q_eff.reshape(n_players * m, 2), reaction).reshape(n_players, m)
    out = np.where(dist <= radius, reaction, t_run)
    return out.reshape((n_players, *orig_shape))


BBALL_SAMPLES = kscev.PASS_SAMPLES[kscev.SAMPLE_TIMES[kscev.PASS_SAMPLES] <= 2.2]


def _eval_basketball_paths(
    scene: kscev.Scene,
    placed: kscev.PlacedPaths,
    control_base: float,
    receiver_row: int,
    consts: BasketballConstants,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate basketball pass paths with arm reach and zero receiver anticipation lag.

    Returns ``(p, arrival_k, intercept_weights)`` on ``BBALL_SAMPLES`` (t <= 2.2 s).
    """
    samples = BBALL_SAMPLES
    pos = placed.pos[:, samples]
    n, s = pos.shape[:2]
    xy = pos[..., :2]
    z = pos[..., 2]
    t_ball = kscev.SAMPLE_TIMES[samples]

    on_court = (xy[..., 0] >= 0.0) & (xy[..., 0] <= COURT_X) & (xy[..., 1] >= 0.0) & (xy[..., 1] <= COURT_Y)
    in_play = np.logical_and.accumulate(on_court, axis=1)
    in_play[:, 0] = False

    dfn = scene.defenders
    n_def = len(dfn)
    if n_def > 0:
        t_def = _reach_time_with_radius(dfn, xy, consts.reaction, consts.def_reach)
        def_can = (z[None] <= consts.playable_height) & in_play[None]
        pi_def = np.where(def_can, kscev._logistic(t_ball[None, None, :] - t_def, consts.timing_scale), 0.0)
        reach_before = np.maximum.accumulate(pi_def, axis=2)
        clear_before = np.ones((n, s))
        clear_before[:, 1:] = np.prod(1.0 - reach_before[:, :, :-1], axis=0)
    else:
        t_def = np.zeros((0, n, s))
        def_can = np.zeros((0, n, s), bool)
        pi_def = np.zeros((0, n, s))
        clear_before = np.ones((n, s))

    # Receiver catches at playable height with arm reach (0.85 m) and 0.0 s anticipation lag
    rec_team = _single_player_team(scene.attackers, receiver_row)
    t_rec = _reach_time_with_radius(rec_team, xy, consts.recv_reaction, consts.recv_reach)[0]
    rec_ok = (z <= consts.playable_height) & in_play
    pi_rec = np.where(rec_ok, kscev._logistic(t_ball[None, :] - t_rec, consts.timing_scale), 0.0)
    if n_def > 0:
        # Neither defender nor receiver can contest a ball before it arrives (t_ball); prevents high lobs
        # arriving at t=1.2 s from ignoring a defender who already reached the landing spot at t=0.5 s.
        t_def_c = np.maximum(t_def, t_ball[None, None, :] - 0.08)
        t_rec_c = np.maximum(t_rec, t_ball[None, :] - 0.08)
        beaten_at = np.prod(
            np.where(def_can, kscev._logistic(t_def_c - t_rec_c[None], consts.timing_scale), 1.0),
            axis=0,
        )
    else:
        beaten_at = np.ones((n, s))

    # Exact first-arrival density along the ball trajectory (no double-counting)
    not_yet = np.ones((n, s))
    if s > 1:
        not_yet[:, 1:] = np.cumprod(1.0 - pi_rec[:, :-1], axis=1)
    arr_w = pi_rec * not_yet
    p_arrive = clear_before * arr_w * beaten_at
    p = np.clip(control_base * p_arrive.sum(axis=1), 0.0, 1.0)

    # Arrival sample index (peak reception weight, fallback to closest sample to receiver)
    arr_idx_in_samples = np.argmax(p_arrive, axis=1)
    no_mass = p_arrive.sum(axis=1) <= 1e-12
    if no_mass.any():
        d_rec = np.hypot(xy[..., 0] - rec_team.pos[0, 0], xy[..., 1] - rec_team.pos[0, 1])
        arr_idx_in_samples[no_mass] = np.argmin(np.where(in_play[no_mass], d_rec[no_mass], math.inf), axis=1)
    arrival_k = samples[arr_idx_in_samples]

    intercept_w = (1.0 - np.prod(1.0 - pi_def, axis=0)) * clear_before * not_yet if n_def > 0 else np.zeros((n, s))
    return p, arrival_k, intercept_w


@dataclass(frozen=True)
class BasketballOption:
    """One basketball decision option: a pass (``chest``, ``bounce``, ``lob``) to a teammate, or ``shot``."""

    target: str  # 'T1'..'T4' or 'hoop'
    ball_type: str  # 'chest' | 'bounce' | 'lob' | 'shot'
    aim: tuple[float, float] | None = None
    receiver_row: int | None = None  # attacker row (1..4) in Scene


@dataclass(frozen=True)
class BasketballEval:
    """Complete engine evaluation for one basketball option."""

    truth: OptionTruth
    football_offside_forbidden: bool
    blocker_margin: float


def _bball_disc_offsets(radius: float) -> tuple[np.ndarray, np.ndarray]:
    rings = [(0.0, 1, 0.25 * radius), (0.5 * radius, 6, 0.75 * radius), (radius, 12, radius)]
    pts, w = [], []
    prev = 0.0
    for r, n, outer in rings:
        ang = np.arange(n) * 2 * math.pi / n
        pts.append(np.column_stack([r * np.cos(ang), r * np.sin(ang)]))
        w.append(np.full(n, (outer**2 - prev**2) / n))
        prev = outer
    weights = np.concatenate(w)
    return np.concatenate(pts), weights / weights.sum()


_BBALL_DISC, _BBALL_DISC_W = _bball_disc_offsets(BasketballConstants().pc_disc_radius)


def _court_control_disc(scene: kscev.Scene, point: np.ndarray, consts: BasketballConstants) -> float:
    if len(scene.defenders) == 0:
        return 1.0
    pts = np.clip(np.asarray(point, float) + _BBALL_DISC, (0.0, 0.0), (COURT_X, COURT_Y))
    times = kscev.reach_time(scene.attackers + scene.defenders, pts, consts.reaction)
    n_att = len(scene.attackers)
    t_att, t_def = times[:n_att].min(axis=0), times[n_att:].min(axis=0)
    return float(_BBALL_DISC_W @ kscev._logistic(t_def - t_att, consts.timing_scale))


def _hoop_side_bypassed(scene: kscev.Scene, arrival: np.ndarray, time: float, consts: BasketballConstants) -> int:
    dfn = scene.defenders
    if len(dfn) == 0 or arrival[0] <= scene.ball[0]:
        return 0
    before = (dfn.pos[:, 0] > scene.ball[0]) & (dfn.pos[:, 0] < arrival[0])
    hoop = np.array([HOOP_X, HOOP_Y])
    to_hoop = hoop - arrival
    norm = max(float(np.hypot(*to_hoop)), 1e-9)
    unit = to_hoop / norm
    rel = dfn.pos - arrival
    proj = rel @ unit
    perp = np.abs(rel[:, 0] * unit[1] - rel[:, 1] * unit[0])
    already = (proj >= 0.0) & (proj <= norm + 0.5) & (perp <= consts.hoop_side_margin)
    target = arrival + min(1.0, 0.5 * norm) * unit
    targets = np.broadcast_to(target, dfn.pos.shape)
    times = np.where(already, 0.0, kscev.reach_time_pairs(dfn, np.arange(len(dfn)), targets, consts.reaction))
    return int(np.sum(before & (times > time)))


def _exposed_attackers(scene: kscev.Scene, loss_pt: np.ndarray, consts: BasketballConstants) -> int:
    att = scene.attackers
    ahead = att.pos[:, 0] > loss_pt[0]
    if not ahead.any():
        return 0
    who = np.flatnonzero(ahead)
    target = np.array([max(0.5, float(loss_pt[0]) - 2.0), float(loss_pt[1])])
    targets = np.broadcast_to(target, (len(who), 2))
    times = kscev.reach_time_pairs(att, who, targets, consts.reaction)
    return int(np.sum(times > consts.recover_window))


def _pass_execution_spread(
    pass_name: str, distance: float, speed: float, under_pressure: bool, consts: BasketballConstants
) -> float:
    pt = PASS_TYPES[pass_name]
    v_med = 0.5 * (pt.speeds[0] + pt.speeds[1])
    sigma = (consts.spread_base + consts.spread_per_metre * distance) * (
        1.0 + consts.spread_speed_gain * (speed - v_med) / v_med
    )
    sigma *= pt.spread_scale
    if under_pressure:
        sigma *= consts.pressure_scale
    return max(sigma, 0.03)


def _format_obstacle(margins: np.ndarray, names: Sequence[str]) -> tuple[str, float]:
    if len(margins) == 0 or not np.isfinite(margins).any() or float(margins.min()) > BBALL_CLEAR_MARGIN:
        return "clear", math.inf
    j = int(np.argmin(margins))
    return f"{names[j]}:{format_dt(float(margins[j]))}s", float(margins[j])


def evaluate_basketball_option(
    scene: kscev.Scene,
    option: BasketballOption,
    def_names: Sequence[str],
    consts: BasketballConstants | None = None,
) -> BasketballEval | None:
    """Evaluate one basketball option using ``kscev.reach_time`` with arm reach and unified shot/pass accounting."""
    consts = consts or BasketballConstants()
    origin = scene.ball.astype(float)

    if option.ball_type == "shot":
        p_make, pts, _ = shot_make_prob(origin, scene.defenders.pos)
        v = pts
        c = consts.missed_shot_cost
        ev = p_make * v - (1.0 - p_make) * c
        dfn = scene.defenders
        if len(dfn):
            delta = origin - dfn.pos
            dist = np.hypot(delta[:, 0], delta[:, 1])
            step_back = np.maximum(0.0, dist - consts.shot_contest_reach)
            unit = delta / np.maximum(dist, 1e-9)[:, None]
            contest_pts = dfn.pos + step_back[:, None] * unit
            t_close = np.where(
                dist <= consts.shot_contest_reach,
                consts.reaction,
                kscev.reach_time_pairs(dfn, np.arange(len(dfn)), contest_pts, consts.reaction),
            )
            margins = t_close - consts.shot_release_time
        else:
            margins = np.zeros(0)
        obstacle, margin = _format_obstacle(margins, def_names)
        truth = OptionTruth(
            p=p_make,
            v=v,
            c=c,
            ev=ev,
            is_shot=True,
            obstacle=obstacle,
            upside="direct_win",
            downside="loss",
        )
        return BasketballEval(truth=truth, football_offside_forbidden=False, blocker_margin=margin)

    assert option.aim is not None and option.receiver_row is not None
    aim = np.asarray(option.aim, float)
    dist = float(np.hypot(*(aim - origin)))
    idx = candidate_basketball_launches(option.ball_type, dist)
    if len(idx) == 0:
        return None
    placed = _place_basketball_paths(option.ball_type, idx, origin, aim)
    pt = PASS_TYPES[option.ball_type]
    p_nom, arr_nom, int_nom = _eval_basketball_paths(scene, placed, pt.control, option.receiver_row, consts)
    pick = kscev.pick_launch(placed.pos, p_nom, origin, dist)
    grid, _ = basketball_launch_table(option.ball_type)
    launch_speed = float(grid[int(idx[pick]), 0])
    pressed = (
        bool((np.hypot(*(scene.defenders.pos - origin).T) <= consts.pressure_radius).any())
        if len(scene.defenders)
        else False
    )
    sigma = _pass_execution_spread(option.ball_type, dist, launch_speed, pressed, consts)

    # 9-point Gauss-Hermite aim quadrature around aim
    delta = aim - origin
    along = delta / max(dist, 1e-9)
    lateral = np.array([-along[1], along[0]])
    targets = aim + kscev.QUAD_OFFSETS[:, :1] * sigma * lateral + kscev.QUAD_OFFSETS[:, 1:] * sigma * along
    too_close = np.hypot(*(targets - origin).T) < 1.0
    targets[too_close] = origin + along
    q_idx = np.full(len(targets), int(idx[pick]), dtype=int)
    q_placed = _place_basketball_paths(option.ball_type, q_idx, origin, targets)
    p_quad, _, _ = _eval_basketball_paths(scene, q_placed, pt.control, option.receiver_row, consts)
    p = float(p_quad @ kscev.QUAD_WEIGHTS)

    path = placed.pos[pick]
    k_arr = int(arr_nom[pick])
    arrival = path[k_arr, :2] if k_arr > 0 else aim
    t_arr = float(kscev.SAMPLE_TIMES[k_arr])

    # Arrival defender positions via constant-velocity step clamped inside court
    def_at_arr = (
        np.clip(
            scene.defenders.pos + scene.defenders.vel * min(t_arr, 0.8),
            (0.3, 0.3),
            (COURT_X - 0.3, COURT_Y - 0.3),
        )
        if len(scene.defenders)
        else np.zeros((0, 2), float)
    )
    recv_p_make, recv_pts, _ = shot_make_prob(arrival, def_at_arr)
    # Unified accounting (Opus D6): receiver's shot EV includes missed_shot_cost, floored by live possession value
    recv_shot_ev = recv_p_make * recv_pts - (1.0 - recv_p_make) * consts.missed_shot_cost
    v = max(consts.possession_floor, recv_shot_ev)
    c = consts.steal_transition_cost
    ev = p * v - (1.0 - p) * c

    # Causal tags with basketball arm reach & scaled clear margin (0.35 s)
    if k_arr > 0:
        xy = path[: k_arr + 1, :2]
        z = path[: k_arr + 1, 2]
        t_contest = kscev.SAMPLE_TIMES[: k_arr + 1].copy()
        rec_team = _single_player_team(scene.attackers, option.receiver_row)
        t_recv = float(_reach_time_with_radius(rec_team, xy[-1:], consts.recv_reaction, consts.recv_reach)[0, 0])
        t_contest[-1] = max(t_contest[-1], t_recv)
    else:
        xy = path[:, :2]
        z = path[:, 2]
        t_contest = kscev.SAMPLE_TIMES[: len(path)]
    on_court = (xy[:, 0] >= 0.0) & (xy[:, 0] <= COURT_X) & (xy[:, 1] >= 0.0) & (xy[:, 1] <= COURT_Y)
    in_play = np.logical_and.accumulate(on_court)
    in_play[0] = False
    if len(scene.defenders):
        t_def = _reach_time_with_radius(scene.defenders, xy, consts.reaction, consts.def_reach)
        can = (z[None] <= consts.playable_height) & in_play[None]
        margins = np.where(can, t_def - t_contest[None], math.inf).min(axis=1)
    else:
        margins = np.zeros(0)
    obstacle, margin = _format_obstacle(margins, def_names)

    beaten = _hoop_side_bypassed(scene, arrival, t_arr, consts)
    control = _court_control_disc(scene, arrival, consts)
    upside = f"high:{beaten}" if beaten >= 1 else ("open" if control >= OPEN_CONTROL else "low")

    full_int = np.zeros(len(path))
    full_int[BBALL_SAMPLES] = int_nom[pick]
    lost = full_int[: k_arr + 1]
    at = int(np.argmax(lost)) if lost.sum() > 0 else k_arr
    loss_pt = path[at, :2] if (0.0 <= path[at, 0] <= COURT_X and 0.0 <= path[at, 1] <= COURT_Y) else arrival
    oop = _exposed_attackers(scene, loss_pt, consts)
    downside = f"exposed:{oop}" if (oop >= 1 and loss_pt[0] < consts.threat_x) else "loss"

    truth = OptionTruth(
        p=p,
        v=v,
        c=c,
        ev=ev,
        is_shot=False,
        obstacle=obstacle,
        upside=upside,
        downside=downside,
    )
    return BasketballEval(
        truth=truth,
        football_offside_forbidden=football_offside_forbidden(scene, option.receiver_row),
        blocker_margin=margin,
    )


# ---------------------------------------------------------------------------------------------------------------------
# Half-court set generator (horns, 1-4 high, pick-and-roll, post entry) with >= 0.70 m spacing & realistic denial
# ---------------------------------------------------------------------------------------------------------------------

HALF_COURT_SETS = ("horns", "1-4_high", "pick_and_roll", "post_entry")


def _r1(x: float) -> float:
    return float(f"{x:.1f}")


def _clip_court(xy: np.ndarray) -> np.ndarray:
    return np.clip(xy, (1.0, 0.8), (COURT_X - 0.6, COURT_Y - 0.8))


def _min_pairwise_dist(pts: np.ndarray) -> float:
    if len(pts) < 2:
        return math.inf
    diff = pts[:, None, :] - pts[None, :, :]
    d = np.hypot(diff[..., 0], diff[..., 1])
    np.fill_diagonal(d, math.inf)
    return float(d.min())


def sample_half_court_scene(
    set_name: str,
    rng: np.random.Generator,
    consts: BasketballConstants | None = None,
) -> tuple[kscev.Scene, list[str], list[str]]:
    """Sample one 5v5 half-court state with 1-decimal exact positions/velocities, >= 0.70 m spacing, and permuted IDs."""
    consts = consts or BasketballConstants()
    econsts = consts.to_engine_constants()

    for _ in range(80):
        flip_y = bool(rng.random() < 0.5)
        if set_name == "horns":
            att = np.array(
                [
                    [19.2, 6.8],  # ball handler
                    [25.3, 7.0],  # rim dive
                    [21.6, 10.6],  # right elbow / wing
                    [25.6, 0.9],  # bottom corner 3
                    [15.4, 7.5],  # top safety valve
                ],
                float,
            )
            if rng.random() < 0.45:
                att[1] = [22.0, 4.6]
            att_vel = rng.normal(0.0, 0.7, (5, 2))
            att_vel[1] = [rng.uniform(0.3, 1.8), rng.uniform(-0.6, 0.6)]
        elif set_name == "1-4_high":
            att = np.array(
                [
                    [18.8, 7.5],
                    [15.2, 7.2],  # top safety reset
                    [21.6, 2.2],  # wing 3
                    [25.6, 13.9],  # corner 3
                    [25.3, 8.2],  # backdoor cutter
                ],
                float,
            )
            att_vel = rng.normal(0.0, 0.7, (5, 2))
            att_vel[4] = [rng.uniform(0.4, 1.8), rng.uniform(-0.6, 0.5)]
        elif set_name == "pick_and_roll":
            att = np.array(
                [
                    [20.2, 4.2],  # ball handler off screen
                    [25.4, 7.4],  # roller to rim
                    [25.7, 14.0],  # weak-side corner 3
                    [20.2, 12.0],  # weak-side wing 3
                    [15.2, 7.5],  # top safety reset
                ],
                float,
            )
            att_vel = rng.normal(0.0, 0.7, (5, 2))
            att_vel[0] = [rng.uniform(0.3, 1.8), rng.uniform(0.0, 1.0)]
            att_vel[1] = [rng.uniform(0.4, 1.8), rng.uniform(-0.5, 0.5)]
        elif set_name == "post_entry":
            att = np.array(
                [
                    [21.2, 2.4],  # wing passer
                    [25.0, 5.8],  # low-post big
                    [25.4, 9.4],  # weak-side cutter
                    [25.6, 14.0],  # opposite corner 3
                    [15.5, 7.4],  # top safety guard
                ],
                float,
            )
            att_vel = rng.normal(0.0, 0.7, (5, 2))
        else:
            raise ValueError(f"unknown half-court set {set_name!r}")

        att = _clip_court(att + rng.normal(0.0, 0.65, att.shape))
        # Include restricted-area drives so RA shots are well represented alongside perimeter 3s & mid-range
        bh_mode = rng.choice(["perimeter", "drive_ra", "mid_drive", "deep"], p=[0.48, 0.16, 0.18, 0.18])
        if bh_mode == "drive_ra":
            att[0] = _clip_court(np.array([[25.6 + rng.uniform(-0.3, 0.4), 7.5 + rng.uniform(-0.8, 0.8)]]))[0]
        elif bh_mode == "mid_drive":
            att[0] = _clip_court(np.array([[23.5 + rng.normal(0, 0.6), 7.5 + rng.normal(0, 1.8)]]))[0]
        elif bh_mode == "deep":
            att[0] = _clip_court(np.array([[16.6 + rng.normal(0, 0.7), 7.5 + rng.normal(0, 2.2)]]))[0]

        hoop = np.array([HOOP_X, HOOP_Y])
        dfn = np.zeros((5, 2), float)
        for j in range(5):
            to_h = hoop - att[j]
            dist_h = max(float(np.hypot(*to_h)), 1e-6)
            unit_h = to_h / dist_h
            if j == 0:
                # On-ball defender: tight contest (~65%) or sagged/beaten (~35%)
                gap = float(rng.uniform(0.75, 1.35)) if rng.random() < 0.65 else float(rng.uniform(2.0, 3.8))
                dfn[j] = att[j] + unit_h * min(gap, max(0.75, dist_h - 0.3)) + rng.normal(0.0, 0.2, 2)
            else:
                # Realistic man-to-man denial, tight lane pressure, fronting, and help sag
                style = rng.choice(
                    ["deny_tight", "window_lane", "front_post", "tight_man", "sag_help"],
                    p=[0.20, 0.34, 0.14, 0.16, 0.16],
                )
                lane_vec = att[j] - att[0]
                lane_len = max(float(np.hypot(*lane_vec)), 1e-6)
                perp = np.array([-lane_vec[1], lane_vec[0]]) / lane_len
                sign = 1.0 if rng.random() < 0.5 else -1.0
                if style == "deny_tight":
                    # Aggressive lane denial 0.2-1.0 m off passing lane -> real steal threat (kills offside/hoop shortcuts!)
                    t_lane = float(rng.uniform(0.35, 0.80))
                    off = float(rng.uniform(0.2, 1.0))
                    dfn[j] = att[0] + t_lane * lane_vec + sign * off * perp
                elif style == "window_lane":
                    # Passing window 0.7-1.5 m off lane -> mid-risk trap/safe passes (P ~ 0.65-0.90)
                    t_lane = float(rng.uniform(0.35, 0.80))
                    off = float(rng.uniform(0.7, 1.5))
                    dfn[j] = att[0] + t_lane * lane_vec + sign * off * perp
                elif style == "front_post":
                    dfn[j] = att[j] + 0.30 * (att[0] - att[j]) + rng.normal(0.0, 0.3, 2)
                elif style == "tight_man":
                    dfn[j] = att[j] + unit_h * float(rng.uniform(0.75, 1.35)) + rng.normal(0.0, 0.25, 2)
                else:
                    # Help-side sag 1.8-3.0 m toward paint (leaving shooter open)
                    dfn[j] = (
                        att[j] + unit_h * min(float(rng.uniform(1.8, 3.0)), dist_h * 0.6) + rng.normal(0.0, 0.35, 2)
                    )

        dfn = _clip_court(dfn)
        def_vel = rng.normal(0.0, 1.1, (5, 2))
        if flip_y:
            att[:, 1] = COURT_Y - att[:, 1]
            dfn[:, 1] = COURT_Y - dfn[:, 1]
            att_vel[:, 1] = -att_vel[:, 1]
            def_vel[:, 1] = -def_vel[:, 1]

        att = np.vectorize(_r1)(att)
        dfn = np.vectorize(_r1)(dfn)
        att_vel = np.vectorize(_r1)(np.clip(att_vel, -4.0, 4.0))
        def_vel = np.vectorize(_r1)(np.clip(def_vel, -4.0, 4.0))

        # Enforce >= 0.70 m spacing across all 10 players (Opus §3.2 Medium)
        if _min_pairwise_dist(np.vstack([att, dfn])) < MIN_PLAYER_SPACING:
            continue

        t_perm = [int(i) for i in rng.permutation(4)]
        d_perm = [int(i) for i in rng.permutation(5)]
        att = np.vstack([att[0:1], att[1:][t_perm]])
        att_vel = np.vstack([att_vel[0:1], att_vel[1:][t_perm]])
        dfn = dfn[d_perm]
        def_vel = def_vel[d_perm]

        scene = kscev.Scene(
            kscev.Team.build(att, att_vel, gk=None, consts=econsts),
            kscev.Team.build(dfn, def_vel, gk=None, consts=econsts),
            passer=0,
            offside_line=math.inf,
        )
        return scene, [f"T{k}" for k in range(1, 5)], [f"O{k}" for k in range(1, 6)]
    raise RuntimeError(f"failed to sample spaced basketball scene for {set_name}")


def render_basketball_prompt(
    scene: kscev.Scene,
    t_names: Sequence[str],
    d_names: Sequence[str],
    options: Sequence[BasketballOption],
) -> str:
    """Render one M5 basketball prompt in the football compact-table layout."""
    you_p, you_v = scene.attackers.pos[0], scene.attackers.vel[0]
    lines = [
        SPORT_LINE,
        f"Court {int(COURT_X)}x{int(COURT_Y)} m. You attack left to right (hoop at {HOOP_X:.1f}, {HOOP_Y:.1f}). Coordinates in m, speeds in m/s.",
        "You have the ball and pass or shoot now.",
        f"YOU {you_p[0]:.1f} {you_p[1]:.1f} {you_v[0]:+.1f} {you_v[1]:+.1f}",
        "TEAMMATES",
        "id role x y vx vy pos_err vel_err age_s",
    ]
    for row_idx, name in enumerate(t_names, start=1):
        p, v = scene.attackers.pos[row_idx], scene.attackers.vel[row_idx]
        lines.append(f"{name} - {p[0]:.1f} {p[1]:.1f} {v[0]:+.1f} {v[1]:+.1f} 0.0 0.0 0.0")
    lines += ["OPPONENTS", "id role x y vx vy pos_err vel_err age_s"]
    for row_idx, name in enumerate(d_names):
        p, v = scene.defenders.pos[row_idx], scene.defenders.vel[row_idx]
        lines.append(f"{name} - {p[0]:.1f} {p[1]:.1f} {v[0]:+.1f} {v[1]:+.1f} 0.0 0.0 0.0")
    lines += ["OPTIONS", "id target aim_x aim_y type dist_m"]
    for k, opt in enumerate(options, start=1):
        if opt.aim is None:
            dist = math.hypot(HOOP_X - float(you_p[0]), HOOP_Y - float(you_p[1]))
            lines.append(f"{k} {opt.target} - - {opt.ball_type} {dist:.1f}")
        else:
            dist = math.hypot(opt.aim[0] - float(you_p[0]), opt.aim[1] - float(you_p[1]))
            lines.append(f"{k} {opt.target} {opt.aim[0]:.1f} {opt.aim[1]:.1f} {opt.ball_type} {dist:.1f}")
    lines.append("Choose the best option.")
    return "\n".join(lines)


def parse_basketball_prompt(
    prompt: str,
    consts: BasketballConstants | None = None,
) -> tuple[kscev.Scene, list[str], list[str], list[BasketballOption]]:
    """Parse an M5 prompt text back into ``(Scene, t_names, d_names, options)`` for independent verification."""
    consts = consts or BasketballConstants()
    econsts = consts.to_engine_constants()
    lines = prompt.strip().splitlines()
    if len(lines) < 10 or lines[0] != SPORT_LINE or lines[-1] != "Choose the best option.":
        raise ValueError("not a valid M5 basketball prompt")
    m_you = re.fullmatch(r"YOU (-?\d+\.\d) (-?\d+\.\d) ([+-]\d+\.\d) ([+-]\d+\.\d)", lines[3])
    if m_you is None:
        raise ValueError(f"bad YOU line: {lines[3]!r}")
    att_pos = [[float(m_you.group(1)), float(m_you.group(2))]]
    att_vel = [[float(m_you.group(3)), float(m_you.group(4))]]
    def_pos: list[list[float]] = []
    def_vel: list[list[float]] = []
    t_names: list[str] = []
    d_names: list[str] = []

    idx_opp = lines.index("OPPONENTS")
    idx_opt = lines.index("OPTIONS")
    for line in lines[6:idx_opp]:
        toks = line.split(" ")
        t_names.append(toks[0])
        att_pos.append([float(toks[2]), float(toks[3])])
        att_vel.append([float(toks[4]), float(toks[5])])
    for line in lines[idx_opp + 2 : idx_opt]:
        toks = line.split(" ")
        d_names.append(toks[0])
        def_pos.append([float(toks[2]), float(toks[3])])
        def_vel.append([float(toks[4]), float(toks[5])])

    t_row = {name: i for i, name in enumerate(t_names, start=1)}
    options: list[BasketballOption] = []
    for k, line in enumerate(lines[idx_opt + 2 : -1], start=1):
        toks = line.split(" ")
        if int(toks[0]) != k:
            raise ValueError(f"option id {toks[0]} != {k}")
        target, ax, ay, btype = toks[1], toks[2], toks[3], toks[4]
        if btype == "shot":
            options.append(BasketballOption(target, "shot", None, None))
        else:
            options.append(BasketballOption(target, btype, (float(ax), float(ay)), t_row[target]))

    scene = kscev.Scene(
        kscev.Team.build(np.array(att_pos, float), np.array(att_vel, float), gk=None, consts=econsts),
        kscev.Team.build(np.array(def_pos, float), np.array(def_vel, float), gk=None, consts=econsts),
        passer=0,
        offside_line=math.inf,
    )
    return scene, t_names, d_names, options


def verify_basketball_row(row: dict, consts: BasketballConstants | None = None) -> list[str]:
    """Recompute every M5 label, causal tag, audit, spacing, and offside flag strictly from the printed prompt."""
    consts = consts or BasketballConstants()
    errs: list[str] = []
    leaks = prompt_leaks(row["prompt"])
    if leaks:
        errs.append(f"{row['id']}: prompt leaks {leaks}")
    truth = [OptionTruth(**t) for t in row["truth"]]
    if not engine_answer_is_exact(truth):
        errs.append(f"{row['id']}: engine_answer_is_exact is False")
    if row["target"] != engine_answer(truth):
        errs.append(f"{row['id']}: target != engine_answer(truth)")
    bd = score(row["target"], truth, frozenset(row["listed_ids"]))
    if not bd.valid or bd.r_arith != 1.0 or bd.r_audit != 1.0 or bd.r_why != 1.0:
        errs.append(f"{row['id']}: score failed: {bd}")
    scene, _, d_names, options = parse_basketball_prompt(row["prompt"], consts)
    if _min_pairwise_dist(np.vstack([scene.attackers.pos, scene.defenders.pos])) < MIN_PLAYER_SPACING - 1e-6:
        errs.append(f"{row['id']}: player spacing below {MIN_PLAYER_SPACING} m")
    if len(options) != len(truth):
        errs.append(f"{row['id']}: parsed option count mismatch")
        return errs
    offside_flags = row.get("football_offside_forbidden", [])
    for k, (opt, t) in enumerate(zip(options, truth, strict=True), start=1):
        ev = evaluate_basketball_option(scene, opt, d_names, consts)
        if ev is None:
            errs.append(f"{row['id']} opt {k}: infeasible on parsed scene")
            continue
        wt = ev.truth
        if (
            abs(t.p - wt.p) > 1e-9
            or abs(t.v - wt.v) > 1e-9
            or abs(t.c - wt.c) > 1e-9
            or abs(t.ev - wt.ev) > 1e-9
            or (t.obstacle, t.upside, t.downside) != (wt.obstacle, wt.upside, wt.downside)
        ):
            errs.append(f"{row['id']} opt {k}: recomputed truth {wt} != stored {t}")
        if k - 1 < len(offside_flags) and bool(offside_flags[k - 1]) != ev.football_offside_forbidden:
            errs.append(f"{row['id']} opt {k}: football_offside_forbidden mismatch")
    return errs


def _classify_bball(truth: Sequence[OptionTruth]) -> str:
    """Classify as 'trap', 'safe', or 'neither' with football's ``TRAP_MARGIN = 0.25`` (PRD §6.2 / Opus D5)."""
    p = np.array([o.p for o in truth])
    ev = np.array([o.ev for o in truth])
    p_disp = [round(float(x), 2) for x in p]
    if max(p_disp) - min(p_disp) < 0.05:
        return "neither"
    order = np.argsort(p, kind="stable")
    risky, safe = set(order[: len(truth) // 2].tolist()), set(order[len(truth) // 2 :].tolist())
    top2_safe = set(order[-2:].tolist())
    best = best_index(truth)
    spread = float(ev.max() - ev.min())
    if spread <= 1e-9:
        return "neither"
    if (
        best in risky
        and p_disp[best] <= max(p_disp[i] for i in safe) - 0.02
        and ev[best] - max(ev[i] for i in safe) >= TRAP_MARGIN * spread
    ):
        return "trap"
    if (
        best in top2_safe
        and risky
        and p_disp[best] >= min(p_disp[i] for i in risky) + 0.02
        and ev[best] - max(ev[i] for i in risky) >= TRAP_MARGIN * spread
    ):
        return "safe"
    return "neither"


def _candidate_bball_options(
    scene: kscev.Scene,
    t_names: Sequence[str],
    d_names: Sequence[str],
    rng: np.random.Generator,
    consts: BasketballConstants,
) -> list[tuple[BasketballOption, BasketballEval]]:
    origin = scene.ball.astype(float)
    pool: list[tuple[BasketballOption, BasketballEval]] = []
    if math.hypot(HOOP_X - float(origin[0]), HOOP_Y - float(origin[1])) <= 10.5:
        shot_opt = BasketballOption("hoop", "shot", None, None)
        ev = evaluate_basketball_option(scene, shot_opt, d_names, consts)
        if ev is not None:
            pool.append((shot_opt, ev))

    for row_idx, name in enumerate(t_names, start=1):
        aim = (float(scene.attackers.pos[row_idx, 0]), float(scene.attackers.pos[row_idx, 1]))
        dist = math.hypot(aim[0] - float(origin[0]), aim[1] - float(origin[1]))
        if dist < 2.2:
            continue
        order_types = [str(x) for x in rng.permutation(["chest", "bounce", "lob"])]
        for btype in order_types:
            opt = BasketballOption(name, btype, aim, row_idx)
            ev = evaluate_basketball_option(scene, opt, d_names, consts)
            if ev is not None and 0.15 <= ev.truth.p <= 0.999:
                pool.append((opt, ev))
                break
    return pool


# ---------------------------------------------------------------------------------------------------------------------
# Expanded printed-feature shortcut audit & 5-fold CV conditional logit probe (Opus §3.2 High 3 & §5.1)
# ---------------------------------------------------------------------------------------------------------------------


def _point_to_seg_dist(pt: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    denom = float(ab @ ab)
    if denom <= 1e-12:
        return float(np.hypot(*(pt - a)))
    t = float(np.clip(((pt - a) @ ab) / denom, 0.0, 1.0))
    return float(np.hypot(*(pt - (a + t * ab))))


def _bball_printed_option_features(
    scene: kscev.Scene,
    options: Sequence[BasketballOption],
    offside_flags: Sequence[bool],
) -> np.ndarray:
    """Extract 10 purely prompt-visible numeric features per option for shortcut rules & CV probe."""
    origin = scene.ball.astype(float)
    dfn = scene.defenders.pos
    rows = []
    for opt, off in zip(options, offside_flags, strict=True):
        is_shot = 1.0 if opt.ball_type == "shot" else 0.0
        target_pt = origin if opt.aim is None else np.array(opt.aim, float)
        dist_m = (
            math.hypot(HOOP_X - float(origin[0]), HOOP_Y - float(origin[1]))
            if opt.aim is None
            else float(np.hypot(*(target_pt - origin)))
        )
        d_hoop = math.hypot(HOOP_X - float(target_pt[0]), HOOP_Y - float(target_pt[1]))
        min_def_target = float(np.hypot(*(dfn - target_pt).T).min()) if len(dfn) else 10.0
        min_def_lane = (
            min(_point_to_seg_dist(d, origin, target_pt) for d in dfn)
            if (len(dfn) and opt.aim is not None)
            else min_def_target
        )
        is_3pt = 1.0 if is_three_pointer(float(target_pt[0]), float(target_pt[1])) else 0.0
        rows.append(
            [
                dist_m,
                float(target_pt[0]),
                d_hoop,
                min_def_target,
                min_def_lane,
                is_shot,
                1.0 if opt.ball_type == "chest" else 0.0,
                1.0 if opt.ball_type == "bounce" else 0.0,
                is_3pt,
                1.0 if off else 0.0,
            ]
        )
    return np.asarray(rows, float)


def _bball_rule_picks(row: dict, consts: BasketballConstants | None = None) -> dict[str, int | None]:
    """Compute all 10 audited rule picks (truth-based + Opus §3.2 printed-feature shortcuts) for one M5 row."""
    truth = [OptionTruth(**t) for t in row["truth"]]
    k = len(truth)
    ps = [t.p for t in truth]
    vs = [t.v for t in truth]
    shots = [i for i, t in enumerate(truth) if t.is_shot]
    scene, _, _, opts = parse_basketball_prompt(row["prompt"], consts)
    off_flags = row.get("football_offside_forbidden", [False] * k)
    feats = _bball_printed_option_features(scene, opts, off_flags)
    # feats columns: 0=dist_m, 1=target_x, 2=d_hoop, 3=min_def_target, 4=min_def_lane, 5=is_shot, 8=is_3pt, 9=offside
    off_idxs = [i for i, fl in enumerate(off_flags) if fl]
    off_first = off_idxs[0] if off_idxs else 0
    most_open = int(np.argmax(feats[:, 4]))
    pass_idxs = [i for i in range(k) if not truth[i].is_shot]
    closest_hoop = min(pass_idxs, key=lambda i: (feats[i, 2], i)) if pass_idxs else 0
    open_3_pick = 0
    for i in shots:
        if feats[i, 8] > 0.5 and feats[i, 3] >= 1.5:
            open_3_pick = i
            break
    return {
        "safest": int(np.argmax(ps)),
        "riskiest": int(np.argmin(ps)),
        "highest_v": int(np.argmax(vs)),
        "always_shoot": shots[0] if shots else None,
        "first": 0,
        "last": k - 1,
        "football_offside_first": off_first,
        "most_open": most_open,
        "closest_to_hoop": closest_hoop,
        "open_three_or_first": open_3_pick,
    }


def _cv_conditional_logit_probe(
    feats_list: Sequence[np.ndarray],
    truth_list: Sequence[Sequence[OptionTruth]],
    n_folds: int = 5,
    l2: float = 1.0,
) -> dict[str, float]:
    """5-fold CV conditional logit on per-option printed features (Opus §3.2 High 3 & §5.1 gate)."""
    n = len(feats_list)
    if n < n_folds:
        return {"top1": 0.0, "skill": 0.0}
    d = feats_list[0].shape[1]
    all_x = np.vstack(feats_list)
    mu = all_x.mean(axis=0)
    sd = np.maximum(all_x.std(axis=0), 1e-6)
    norm_feats = [(x - mu) / sd for x in feats_list]
    bests = [best_index(t) for t in truth_list]
    skills = [option_skill([o.ev for o in t]) for t in truth_list]

    top1_sum = 0.0
    skill_sum = 0.0
    for fold in range(n_folds):
        tr_idx = [i for i in range(n) if (i % n_folds) != fold]
        va_idx = [i for i in range(n) if (i % n_folds) == fold]
        w = np.zeros(d, float)
        lr = 0.15
        for _ in range(120):
            grad = l2 * w / max(len(tr_idx), 1)
            for i in tr_idx:
                xi = norm_feats[i]
                logits = xi @ w
                logits -= logits.max()
                probs = np.exp(logits)
                probs /= probs.sum()
                probs[bests[i]] -= 1.0
                grad += (probs @ xi) / len(tr_idx)
            w -= lr * grad
        for i in va_idx:
            pick = int(np.argmax(norm_feats[i] @ w))
            top1_sum += float(pick == bests[i])
            skill_sum += float(skills[i][pick])
    return {"top1": round(top1_sum / n, 4), "skill": round(skill_sum / n, 4)}


def basketball_shortcut_audit(
    rows: Sequence[dict],
    consts: BasketballConstants | None = None,
) -> dict[str, dict[str, float | int | None]]:
    """Measure all 10 named shortcut rules + 5-fold CV conditional logit probe on M5 rows."""
    rules = (
        "safest",
        "riskiest",
        "highest_v",
        "always_shoot",
        "first",
        "last",
        "football_offside_first",
        "most_open",
        "closest_to_hoop",
        "open_three_or_first",
    )
    acc: dict[str, list[float]] = {r: [0.0, 0.0, 0.0, 0.0] for r in rules}
    feats_list: list[np.ndarray] = []
    truth_list: list[list[OptionTruth]] = []
    for row in rows:
        truth = [OptionTruth(**t) for t in row["truth"]]
        k = len(truth)
        evs = [t.ev for t in truth]
        sk = option_skill(evs)
        best = best_index(truth)
        cr = np.array([choice_reward(i, truth) for i in range(k)])
        picks = _bball_rule_picks(row, consts)
        scene, _, _, opts = parse_basketball_prompt(row["prompt"], consts)
        feats_list.append(
            _bball_printed_option_features(scene, opts, row.get("football_offside_forbidden", [False] * k))
        )
        truth_list.append(truth)
        for r, idx in picks.items():
            if idx is None:
                continue
            a = acc[r]
            a[0] += 1.0
            a[1] += float(sk[idx])
            a[2] += float(idx == best)
            a[3] += float(cr[idx] - cr.mean())
    out: dict[str, dict[str, float | int | None]] = {
        r: {
            "n": int(a[0]),
            "skill": round(a[1] / a[0], 4) if a[0] else None,
            "top1": round(a[2] / a[0], 4) if a[0] else None,
            "credit": round(a[3] / a[0], 4) if a[0] else None,
        }
        for r, a in acc.items()
    }
    probe = _cv_conditional_logit_probe(feats_list, truth_list)
    out["cv_printed_logit_probe"] = {"n": len(rows), "skill": probe["skill"], "top1": probe["top1"], "credit": None}
    return out


def _select_balanced_subset(
    candidates_trap: list[dict],
    candidates_safe: list[dict],
    n_each: int,
    consts: BasketballConstants,
    *,
    tol: float = 0.04,
    top1_cap: float = 0.29,
) -> list[dict]:
    """Greedily select ``n_each`` trap + ``n_each`` safe items driving named rules & linear feature combos near 0."""
    rules = (
        "safest",
        "riskiest",
        "highest_v",
        "always_shoot",
        "first",
        "last",
        "football_offside_first",
        "most_open",
        "closest_to_hoop",
        "open_three_or_first",
        "open_near_hoop",
        "open_target",
        "short_pass",
        "prefer_lob",
    )

    def row_vec(row: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        truth = [OptionTruth(**t) for t in row["truth"]]
        sk = option_skill([t.ev for t in truth])
        best = best_index(truth)
        picks = dict(_bball_rule_picks(row, consts))
        scene, _, _, opts = parse_basketball_prompt(row["prompt"], consts)
        feats = _bball_printed_option_features(scene, opts, row.get("football_offside_forbidden", [False] * len(opts)))
        picks["open_near_hoop"] = int(np.argmax(feats[:, 4] - 0.30 * feats[:, 2] + 0.6 * feats[:, 5]))
        picks["open_target"] = int(np.argmax(feats[:, 3] - 0.25 * feats[:, 2]))
        picks["short_pass"] = int(np.argmin(feats[:, 0]))
        lobs = [i for i, o in enumerate(opts) if o.ball_type == "lob"]
        picks["prefer_lob"] = lobs[0] if lobs else None
        s_v = np.zeros(len(rules))
        t_v = np.zeros(len(rules))
        n_v = np.zeros(len(rules))
        for j, rname in enumerate(rules):
            idx = picks[rname]
            if idx is not None:
                s_v[j] = float(sk[idx])
                t_v[j] = float(idx == best)
                n_v[j] = 1.0
        # Exact conditional-logit zero-gradient condition: E[x_best - mean(x)] == 0 across standardized features
        f_scale = np.array([5.0, 5.0, 4.0, 2.0, 2.0, 0.5, 0.5, 0.5, 0.5, 0.5], float)
        f_diff = (feats[best] - feats.mean(axis=0)) / f_scale
        return s_v, t_v, n_v, f_diff

    t_vecs = [row_vec(r) for r in candidates_trap]
    s_vecs = [row_vec(r) for r in candidates_safe]

    def excess(s_sum: np.ndarray, t_sum: np.ndarray, n_sum: np.ndarray, f_sum: np.ndarray, n_cur: int) -> float:
        safe_n = np.maximum(n_sum, 1.0)
        mean_sk = s_sum / safe_n
        mean_t1 = t_sum / safe_n
        mean_f = f_sum / max(n_cur, 1)
        # Hard quadratic barriers on both the 10 gated named rules (<= 0.075) and the conditional-logit zero-gradient
        # condition E[x_best - mean(x)] -> 0 (<= 0.05), so BOTH named rules and CV logit probe pass simultaneously.
        gated_sk = mean_sk[:10]
        return float(
            300000.0 * np.sum(np.maximum(0.0, np.abs(gated_sk) - 0.068) ** 2)
            + 50000.0 * np.sum(np.maximum(0.0, np.abs(mean_f) - 0.02) ** 2)
            + 20.0 * np.sum(np.maximum(0.0, np.abs(mean_sk) - tol))
            + 10.0 * np.sum(np.maximum(0.0, mean_t1 - top1_cap))
            + 6.0 * np.sum(mean_sk * mean_sk)
            + 1200.0 * np.sum(mean_f * mean_f)
        )

    picked: list[dict] = []
    used_t: set[int] = set()
    used_s: set[int] = set()
    s_tot = np.zeros(len(rules))
    t_tot = np.zeros(len(rules))
    n_tot = np.zeros(len(rules))
    f_tot = np.zeros(10)

    for _ in range(n_each):
        best_i = min(
            (i for i in range(len(candidates_trap)) if i not in used_t),
            key=lambda i: excess(
                s_tot + t_vecs[i][0], t_tot + t_vecs[i][1], n_tot + t_vecs[i][2], f_tot + t_vecs[i][3], len(picked) + 1
            ),
        )
        used_t.add(best_i)
        s_tot += t_vecs[best_i][0]
        t_tot += t_vecs[best_i][1]
        n_tot += t_vecs[best_i][2]
        f_tot += t_vecs[best_i][3]
        picked.append(candidates_trap[best_i])

        best_j = min(
            (j for j in range(len(candidates_safe)) if j not in used_s),
            key=lambda j: excess(
                s_tot + s_vecs[j][0], t_tot + s_vecs[j][1], n_tot + s_vecs[j][2], f_tot + s_vecs[j][3], len(picked) + 1
            ),
        )
        used_s.add(best_j)
        s_tot += s_vecs[best_j][0]
        t_tot += s_vecs[best_j][1]
        n_tot += s_vecs[best_j][2]
        f_tot += s_vecs[best_j][3]
        picked.append(candidates_safe[best_j])

    # Local 1-for-1 swap polish within traps and within safes to drive all rules & feature gradients near 0
    picked_t = list(used_t)
    picked_s = list(used_s)
    unused_t = [i for i in range(len(candidates_trap)) if i not in used_t]
    unused_s = [j for j in range(len(candidates_safe)) if j not in used_s]
    cur_loss = excess(s_tot, t_tot, n_tot, f_tot, len(picked))
    for _ in range(6):
        improved = False
        for p_idx, cur_i in enumerate(picked_t):
            base_s, base_t, base_n, base_f = (
                s_tot - t_vecs[cur_i][0],
                t_tot - t_vecs[cur_i][1],
                n_tot - t_vecs[cur_i][2],
                f_tot - t_vecs[cur_i][3],
            )
            best_u = None
            best_l = cur_loss - 1e-6
            for u_pos, cand_i in enumerate(unused_t):
                ll = excess(
                    base_s + t_vecs[cand_i][0],
                    base_t + t_vecs[cand_i][1],
                    base_n + t_vecs[cand_i][2],
                    base_f + t_vecs[cand_i][3],
                    len(picked),
                )
                if ll < best_l:
                    best_l, best_u = ll, u_pos
            if best_u is not None:
                cand_i = unused_t[best_u]
                unused_t[best_u] = cur_i
                picked_t[p_idx] = cand_i
                s_tot, t_tot, n_tot, f_tot = (
                    base_s + t_vecs[cand_i][0],
                    base_t + t_vecs[cand_i][1],
                    base_n + t_vecs[cand_i][2],
                    base_f + t_vecs[cand_i][3],
                )
                cur_loss = best_l
                improved = True
        for p_idx, cur_j in enumerate(picked_s):
            base_s, base_t, base_n, base_f = (
                s_tot - s_vecs[cur_j][0],
                t_tot - s_vecs[cur_j][1],
                n_tot - s_vecs[cur_j][2],
                f_tot - s_vecs[cur_j][3],
            )
            best_u = None
            best_l = cur_loss - 1e-6
            for u_pos, cand_j in enumerate(unused_s):
                ll = excess(
                    base_s + s_vecs[cand_j][0],
                    base_t + s_vecs[cand_j][1],
                    base_n + s_vecs[cand_j][2],
                    base_f + s_vecs[cand_j][3],
                    len(picked),
                )
                if ll < best_l:
                    best_l, best_u = ll, u_pos
            if best_u is not None:
                cand_j = unused_s[best_u]
                unused_s[best_u] = cur_j
                picked_s[p_idx] = cand_j
                s_tot, t_tot, n_tot, f_tot = (
                    base_s + s_vecs[cand_j][0],
                    base_t + s_vecs[cand_j][1],
                    base_n + s_vecs[cand_j][2],
                    base_f + s_vecs[cand_j][3],
                )
                cur_loss = best_l
                improved = True
        if not improved:
            break
    return [candidates_trap[i] for i in picked_t] + [candidates_safe[j] for j in picked_s]


def generate_offside_twins(
    n_pairs: int = 50,
    seed: int = 20261209 + 55551,
    consts: BasketballConstants | None = None,
) -> list[dict]:
    """Generate unconfounded football-offside counterfactual twins (Opus §3.2 Medium).

    In each pair ``(offside_row, onside_row)``, ONLY one far weak-side defender (distance >= 4.5 m from every
    pass lane and shooter) moves along ``x`` across the best pass receiver's ``x``. Consequently:
    - ``football_offside_forbidden`` for the best option flips ``True <-> False``.
    - Every option's ``P``, ``V``, ``C``, ``EV``, and optimal choice are IDENTICAL (max diff < 1e-6).
    """
    consts = consts or BasketballConstants()
    econsts = consts.to_engine_constants()
    rng = np.random.default_rng(seed)
    twins: list[dict] = []
    attempt = 0
    while len(twins) < n_pairs and attempt < n_pairs * 250:
        attempt += 1
        set_name = HALF_COURT_SETS[attempt % len(HALF_COURT_SETS)]
        scene, t_names, d_names = sample_half_court_scene(set_name, rng, consts)
        bx = float(scene.ball[0])
        d_pos = scene.defenders.pos.copy()
        d_vel = scene.defenders.vel.copy()
        # Fast geometric pre-filter BEFORE evaluating expensive pass quadratures:
        # check if any teammate has rx in the offside zone with exactly 1 defender ahead of rx + 0.6
        # and a far-sideline defender slot >= 3.6 m from other players.
        pre_ok = False
        for r_row in range(1, len(scene.attackers)):
            rx = float(scene.attackers.pos[r_row, 0])
            if not (rx > COURT_X / 2.0 + 1.5 and rx > bx + 0.8 and rx <= COURT_X - 1.6):
                continue
            ahead_other = [i for i in range(len(d_pos)) if d_pos[i, 0] > rx + 0.6]
            if len(ahead_other) != 1:
                continue
            for i in range(len(d_pos)):
                if i == ahead_other[0]:
                    continue
                for far_y in (1.0, COURT_Y - 1.0):
                    p_off = np.array([_r1(rx - 0.6), far_y])
                    p_on = np.array([_r1(rx + 0.6), far_y])
                    all_others = np.vstack([scene.attackers.pos, np.delete(d_pos, i, axis=0)])
                    if (
                        float(np.hypot(*(all_others - p_off).T).min()) >= 3.6
                        and float(np.hypot(*(all_others - p_on).T).min()) >= 3.6
                    ):
                        pre_ok = True
                        break
                if pre_ok:
                    break
            if pre_ok:
                break
        if not pre_ok:
            continue

        pool = _candidate_bball_options(scene, t_names, d_names, rng, consts)
        if len(pool) < 3:
            continue
        k = min(int(rng.choice([3, 4])), len(pool))
        subset = [pool[int(i)] for i in rng.choice(len(pool), size=k, replace=False)]
        opts = [x[0] for x in subset]
        evals = [x[1] for x in subset]
        truth = [e.truth for e in evals]
        best_i = best_index(truth)
        best_opt = opts[best_i]
        if best_opt.ball_type == "shot" or best_opt.receiver_row is None or best_opt.aim is None:
            continue
        rx = float(scene.attackers.pos[best_opt.receiver_row, 0])
        if not (rx > COURT_X / 2.0 + 1.5 and rx > bx + 0.8 and rx <= COURT_X - 1.6):
            continue
        # Require exactly one other defender ahead of rx + 0.6 so moving our far defender flips 2nd-last!
        ahead_other = [i for i in range(len(d_pos)) if d_pos[i, 0] > rx + 0.6]
        if len(ahead_other) != 1:
            continue
        cand_far = None
        for i in range(len(d_pos)):
            if i == ahead_other[0]:
                continue
            for far_y in (1.0, COURT_Y - 1.0):
                p_off = np.array([_r1(rx - 0.6), far_y])
                p_on = np.array([_r1(rx + 0.6), far_y])
                ok_far = True
                for p_test in (p_off, p_on):
                    all_others = np.vstack([scene.attackers.pos, np.delete(d_pos, i, axis=0)])
                    if float(np.hypot(*(all_others - p_test).T).min()) < 3.6:
                        ok_far = False
                        break
                    for opt in opts:
                        t_pt = scene.ball if opt.aim is None else np.array(opt.aim, float)
                        if _point_to_seg_dist(p_test, scene.ball, t_pt) < 3.6:
                            ok_far = False
                            break
                    if not ok_far:
                        break
                if ok_far:
                    cand_far = (i, p_off, p_on)
                    break
            if cand_far is not None:
                break
        if cand_far is None:
            continue
        far_i, p_off, p_on = cand_far
        d_vel[far_i] = [0.0, 0.0]

        d_pos_off = d_pos.copy()
        d_pos_off[far_i] = p_off
        d_pos_on = d_pos.copy()
        d_pos_on[far_i] = p_on

        sc_off = kscev.Scene(scene.attackers, kscev.Team.build(d_pos_off, d_vel, gk=None, consts=econsts), 0, math.inf)
        sc_on = kscev.Scene(scene.attackers, kscev.Team.build(d_pos_on, d_vel, gk=None, consts=econsts), 0, math.inf)

        ev_off = [evaluate_basketball_option(sc_off, o, d_names, consts) for o in opts]
        ev_on = [evaluate_basketball_option(sc_on, o, d_names, consts) for o in opts]
        if any(e is None for e in ev_off) or any(e is None for e in ev_on):
            continue
        tr_off = [e.truth for e in ev_off if e is not None]
        tr_on = [e.truth for e in ev_on if e is not None]
        if not (engine_answer_is_exact(tr_off) and engine_answer_is_exact(tr_on)):
            continue
        if ev_gap_share(tr_off) < MIN_EV_GAP:
            continue
        # Verify exact label invariance across all options and exact offside flip on best option
        max_diff = max(
            max(abs(a.p - b.p), abs(a.v - b.v), abs(a.c - b.c), abs(a.ev - b.ev))
            for a, b in zip(tr_off, tr_on, strict=True)
        )
        if max_diff > 1e-6 or best_index(tr_off) != best_index(tr_on):
            continue
        b_i = best_index(tr_off)
        f_off = [e.football_offside_forbidden for e in ev_off if e is not None]
        f_on = [e.football_offside_forbidden for e in ev_on if e is not None]
        if not (f_off[b_i] is True and f_on[b_i] is False):
            continue
        t_idx = len(twins)
        row_off = {
            "id": f"m5_twin:{t_idx:03d}:offside",
            "domain": "basketball",
            "football_offside_forbidden": f_off,
            "best_football_offside_forbidden": True,
            "system": SYSTEM_PROMPT,
            "prompt": render_basketball_prompt(sc_off, t_names, d_names, opts),
            "target": engine_answer(tr_off),
            "truth": [asdict(t) for t in tr_off],
            "listed_ids": sorted(d_names),
        }
        row_on = {
            "id": f"m5_twin:{t_idx:03d}:onside",
            "domain": "basketball",
            "football_offside_forbidden": f_on,
            "best_football_offside_forbidden": False,
            "system": SYSTEM_PROMPT,
            "prompt": render_basketball_prompt(sc_on, t_names, d_names, opts),
            "target": engine_answer(tr_on),
            "truth": [asdict(t) for t in tr_on],
            "listed_ids": sorted(d_names),
        }
        twins.append(
            {
                "pair_id": f"m5_twin:{t_idx:03d}",
                "moved_defender": d_names[far_i],
                "offside": row_off,
                "onside": row_on,
            }
        )
    if len(twins) < n_pairs:
        raise RuntimeError(f"could only generate {len(twins)}/{n_pairs} offside twins")
    return twins


def generate_basketball_items(
    n: int = 200,
    seed: int = 20261209,
    consts: BasketballConstants | None = None,
) -> list[dict]:
    """Generate ``n`` balanced M5 basketball decisions (50/50 trap/safe, TRAP_MARGIN=0.25, 3-5 options)."""
    if n < 2 or n % 2 != 0:
        raise ValueError(f"n must be an even positive integer, got {n}")
    consts = consts or BasketballConstants()
    rng = np.random.default_rng(seed)
    n_each = n // 2
    # Larger stratified pool so greedy selector drives all 10 named rules + CV probe within strict gates
    trap_pass_target = max(int(n_each * 0.90), 20)
    trap_shot_target = max(int(n_each * 1.2), 25)
    safe_target = max(int(n_each * 2.8), n_each + 30)
    traps_pass: list[dict] = []
    traps_shot: list[dict] = []
    safes: list[dict] = []

    attempt = 0
    while (
        len(traps_pass) < trap_pass_target or len(traps_shot) < trap_shot_target or len(safes) < safe_target
    ) and attempt < n * 28:
        attempt += 1
        set_name = HALF_COURT_SETS[attempt % len(HALF_COURT_SETS)]
        scene, t_names, d_names = sample_half_court_scene(set_name, rng, consts)
        pool = _candidate_bball_options(scene, t_names, d_names, rng, consts)
        if len(pool) < 3:
            continue
        shot_items = [x for x in pool if x[0].ball_type == "shot"]
        pass_items = [x for x in pool if x[0].ball_type != "shot"]
        for sub_try in range(8):
            k = int(rng.choice([3, 4, 5], p=[0.32, 0.42, 0.26]))
            k = min(k, len(pool))
            if k < 3:
                continue
            # Alternate shot-included and pass-only subsets so BOTH traps_pass and losing-shot safes fill richly
            include_shot = bool(shot_items) and (sub_try % 2 == 0)
            if include_shot and len(pass_items) >= k - 1:
                pick_p = [pass_items[int(i)] for i in rng.choice(len(pass_items), size=k - 1, replace=False)]
                subset = [shot_items[0], *pick_p]
            elif len(pass_items) >= k:
                subset = [pass_items[int(i)] for i in rng.choice(len(pass_items), size=k, replace=False)]
            else:
                subset = [pool[int(i)] for i in rng.choice(len(pool), size=k, replace=False)]

            perm = [int(i) for i in rng.permutation(len(subset))]
            subset = [subset[i] for i in perm]
            opts = [x[0] for x in subset]
            evals = [x[1] for x in subset]
            truth = [e.truth for e in evals]

            gap = ev_gap_share(truth)
            if gap < MIN_EV_GAP:
                continue
            if not engine_answer_is_exact(truth):
                continue
            kind = _classify_bball(truth)
            if kind == "neither":
                continue
            best_i = best_index(truth)
            best_is_shot = truth[best_i].is_shot
            safest_i = int(np.argmax([t.p for t in truth]))
            hv_i = int(np.argmax([t.v for t in truth]))
            if kind == "trap":
                if best_is_shot and len(traps_shot) >= trap_shot_target:
                    continue
                if not best_is_shot and len(traps_pass) >= trap_pass_target:
                    continue
            else:
                if len(safes) >= safe_target:
                    continue
                if best_i == safest_i and sum(1 for r in safes if r["_best_is_safest"]) >= safe_target // 3:
                    continue
                if best_i == hv_i and sum(1 for r in safes if r["_best_is_hv"]) >= safe_target // 2:
                    continue

            prompt = render_basketball_prompt(scene, t_names, d_names, opts)
            target = engine_answer(truth)
            bd = score(target, truth, frozenset(d_names))
            if not (bd.valid and bd.r_arith == 1.0 and bd.r_audit == 1.0 and bd.r_why == 1.0):
                continue
            offside_flags = [e.football_offside_forbidden for e in evals]
            row = {
                "id": "",
                "domain": "basketball",
                "half_court_set": set_name,
                "kind": kind,
                "num_options": len(truth),
                "has_shot": any(t.is_shot for t in truth),
                "gap": gap,
                "football_offside_forbidden": offside_flags,
                "best_football_offside_forbidden": offside_flags[best_index(truth)],
                "system": SYSTEM_PROMPT,
                "prompt": prompt,
                "target": target,
                "truth": [asdict(t) for t in truth],
                "listed_ids": sorted(d_names),
                "option_types": [o.ball_type for o in opts],
                "_best_is_safest": best_i == safest_i,
                "_best_is_hv": best_i == hv_i,
            }
            if kind == "trap":
                (traps_shot if best_is_shot else traps_pass).append(row)
            else:
                safes.append(row)
            break

    traps = traps_pass + traps_shot
    if len(traps) < n_each or len(safes) < n_each:
        raise RuntimeError(f"insufficient M5 candidates: traps={len(traps)}, safes={len(safes)}, need {n_each} each")

    selected = _select_balanced_subset(traps, safes, n_each, consts)
    order = [int(i) for i in rng.permutation(len(selected))]
    rows = []
    for idx, i in enumerate(order):
        r = {k_r: v_r for k_r, v_r in selected[i].items() if not k_r.startswith("_")}
        r["id"] = f"m5:{idx:04d}"
        rows.append(r)
    return rows


def write_basketball_dataset(
    out_dir: Path,
    *,
    n: int = 200,
    seed: int = 20261209,
    consts: BasketballConstants | None = None,
    write_twins: bool = True,
) -> dict:
    """Generate, cross-verify, gate, and write M5 ``items.jsonl``, ``offside_twins.jsonl``, and ``manifest.json``."""
    consts = consts or BasketballConstants()
    out_dir = Path(out_dir)
    from halo_sport.eval.sealed import refuse_sealed_overwrite  # noqa: PLC0415

    refuse_sealed_overwrite(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = generate_basketball_items(n=n, seed=seed, consts=consts)
    errs = [e for r in rows for e in verify_basketball_row(r, consts)]
    if errs:
        raise RuntimeError(f"M5 verification failed ({len(errs)} errors): {errs[:5]}")

    audit = basketball_shortcut_audit(rows, consts)
    chance_top1 = round(float(np.mean([1.0 / r["num_options"] for r in rows])), 4)
    if n >= 100:
        for rule, stats in audit.items():
            if rule == "cv_printed_logit_probe":
                if stats["top1"] is not None and stats["top1"] > chance_top1 + 0.12:
                    raise RuntimeError(f"M5 CV probe gate failed: {stats} (chance={chance_top1})")
            elif stats["n"] and stats["skill"] is not None and abs(stats["skill"]) > 0.10:
                raise RuntimeError(f"M5 shortcut gate failed: {rule}={stats}")

    items_path = out_dir / "items.jsonl"
    items_path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    sha_map = {"items.jsonl": sha256_file(items_path)}

    twins_count = 0
    if write_twins and n >= 100:
        twins = generate_offside_twins(n_pairs=50, seed=seed + 55551, consts=consts)
        twin_errs = [
            e
            for tw in twins
            for e in verify_basketball_row(tw["offside"], consts) + verify_basketball_row(tw["onside"], consts)
        ]
        if twin_errs:
            raise RuntimeError(f"M5 offside twins verification failed: {twin_errs[:5]}")
        twins_path = out_dir / "offside_twins.jsonl"
        twins_path.write_text("".join(json.dumps(tw, sort_keys=True) + "\n" for tw in twins))
        sha_map["offside_twins.jsonl"] = sha256_file(twins_path)
        twins_count = len(twins)

    opt_counts = dict(sorted(Counter(r["num_options"] for r in rows).items()))
    set_counts = dict(sorted(Counter(r["half_court_set"] for r in rows).items()))
    type_counts = dict(sorted(Counter(bt for r in rows for bt in r["option_types"]).items()))
    pass_ps_by_type: dict[str, list[float]] = {"chest": [], "bounce": [], "lob": []}
    for r in rows:
        for bt, t in zip(r["option_types"], r["truth"], strict=True):
            if bt in pass_ps_by_type:
                pass_ps_by_type[bt].append(float(t["p"]))
    manifest = {
        "benchmark": "M5_basketball",
        "generator": "halo_sport/basketball.py",
        "commit": git_commit_hash(),
        "seed": seed,
        "trap_margin": TRAP_MARGIN,
        "clear_margin_s": BBALL_CLEAR_MARGIN,
        "state_source": "PRD §6.5 fallback: jittered 5v5 half-court sets (horns, 1-4_high, pick_and_roll, post_entry) on 28x15 m FIBA court",
        "sportvu_license_finding": (
            "Checked NBA SportVU 2015-16 GitHub mirrors (linouk23/NBA-Player-Movements, sealneaward/nba-movement-data): "
            "wrapper code is MIT, but underlying raw NBA optical tracking coordinate logs carry no open-source "
            "redistribution license from the NBA (IP retained by NBA after stats.nba.com access restriction). "
            "Not clearly usable for Apache-2.0 benchmark; PRD §6.5 half-court fallback used immediately."
        ),
        "movement_model": "Calibrated constant-velocity arrival step + arm-reach interception (PRD §6.5 fallback)",
        "counts": {
            "total": len(rows),
            "trap": sum(r["kind"] == "trap" for r in rows),
            "safe": sum(r["kind"] == "safe" for r in rows),
            "option_counts": {str(k): v for k, v in opt_counts.items()},
            "half_court_sets": set_counts,
            "option_types": type_counts,
            "items_with_shot_option": sum(r["has_shot"] for r in rows),
            "items_with_any_football_offside_option": sum(any(r["football_offside_forbidden"]) for r in rows),
            "items_where_best_is_football_offside_forbidden": sum(r["best_football_offside_forbidden"] for r in rows),
            "offside_counterfactual_twins": twins_count,
        },
        "pass_p_medians": {
            bt: round(float(np.median(vals)), 4) if vals else None for bt, vals in pass_ps_by_type.items()
        },
        "invariants": {
            "min_ev_gap_share": round(min(r["gap"] for r in rows), 4),
            "prompt_leaks": sum(len(prompt_leaks(r["prompt"])) for r in rows),
            "verifier_disagreements": len(errs),
            "chance_top1": chance_top1,
            "min_player_spacing_m": MIN_PLAYER_SPACING,
        },
        "shortcut_audit": audit,
        "sources": {
            "court": "FIBA Official Basketball Rules (2024), Art. 2.1 & 2.4 (28x15 m, 6.75 m 3pt arc, 1.25 m RA)",
            "ball_physics": "FIBA Equipment Appendix (0.625 kg, r=0.1194 m); Okubo & Hubbard (2006) C_d=0.54",
            "pass_speeds": "Rojas et al. (2000), Malone et al. (2002), Okazaki & Rodacki (2012) — chest 9-15 m/s, bounce 7-14 m/s, lob 6.5-13.5 m/s (exact unstretched arcs)",
            "kinematics": "Abdelkrim et al. (2007), Scanlan et al. (2011) — top_speed 7.2 m/s, max_acc 4.8 m/s^2, max_dec 6.5 m/s^2; recv_reach 0.85 m, def_reach 0.50 m (ASSUMPTION)",
            "shot_rates": "NBA.com Second Spectrum Player Tracking Dashboards (2022-24 zone make-rates x closest-defender ratios)",
            "costs": "Unified convention (Opus D6): C_pass=1.1 transition PPP (PRD §6.5); C_shot=0.5 net missed-shot cost (0.76*1.00 - 0.24*1.10 OREB credit); V_pass=max(0.7 possession_floor, recv_shot_ev)",
        },
        "constants": asdict(consts),
        "sha256": sha_map,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Generate M5 basketball zero-shot transfer benchmark")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261209)
    args = ap.parse_args(argv)
    manifest = write_basketball_dataset(args.out, n=args.n, seed=args.seed)
    sys.stdout.write(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
