"""Gate 1a check 5, event shares (PRD §6.1): what follows each real failed pass and failed shot of the calibration
matches, measured on the tracking and the dynamic events, against the share the event trees simulate from the real
release frame.

    python -m halo_sport.event_shares [--future SPEC] [--shot-future SPEC] [--refit] [--fit-clearance] [--fit-race]
        [--workers N] [--out DIR]

Each share is conditional on a measured branch (an interception, a loose ball, a blocked shot, ...): a real event
counts toward a share only when it took that branch, and its simulated value is the tree's chance of the outcome
inside the same branch. The output is ``event_shares.json`` in the shape ``gate1a_movement.run_event_shares`` reads.
A future spec is one ``gate1a_movement.resolve`` takes; the frame by default. Session A's movement futures read the
SkillCorner context, so the IDSSE shots take their own spec (``--shot-future``).
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

from halo_sport import gate1a_movement as gm
from halo_sport import tracking_data as td
from halo_sport.ball_events import column_of, idsse_clock, idsse_events
from halo_sport.calibration import GROUND_TYPES, HIGH_TYPES, match_folds, usable
from halo_sport.contacts import deflected_paths
from halo_sport.event_trees import (
    DEFENDING_TOUCH,
    FITTED,
    EventTrees,
    LooseBallRace,
    LooseBalls,
    PassTrees,
    ShotTree,
    TreeConstants,
    clearance_features,
    race_claims,
    race_share,
)
from halo_sport.fit_event_trees import IDSSE_FIRST_FRAME, first_touch, idsse_shots, is_kept, kick_row, touch_threshold
from halo_sport.kscev import (
    GOAL_Y,
    GRAVITY,
    PITCH_X,
    PITCH_Y,
    Engine,
    EngineConstants,
    Option,
    load_fitted_constants,
)
from halo_sport.pass_p_stack import TrueFuture
from halo_sport.scene_future import FrameFuture, SceneFuture
from halo_sport.validation_stats import paired_bootstrap, wilson

# The next possession must start this soon after the kick, in the same period.
NEXT_WITHIN_S = 5.0
# A keeper possession that starts this soon after his save held the ball.
HELD_WITHIN_S = 1.0
# Attackers other than the shooter this close to the goal centre make a shot "near" (PRD §6.1).
NEAR_GOAL_M = 11.0
# Restart events: the first after a shot says whether it ended in a corner.
RESTARTS = frozenset(("CornerKick", "GoalKick", "ThrowIn", "FreeKick", "KickOff", "Penalty"))
# The IDSSE event clock runs at most this late against the tracking; the kick lies this close to the tagged frame.
SHOT_MATCH_S = 3.0
KICK_SEARCH_S = 0.3
# The blocker or keeper reaches the ball within this time of the kick; the ball leaves him within LEAVE_S, and his
# own reach counts as a recovery only after CONTACT_ACTION_S.
CONTACT_SEARCH_S = 2.0
LEAVE_S = 0.2
CONTACT_ACTION_S = 1.0
# A rebound scores when the attacking team scores before the opponent has the ball, within this time.
REBOUND_GOAL_S = 10.0
# A real shot leaves at this speed or faster: the power shot type.
POWER_SPEED = 25.0
# A step whose velocity differs from the launch's by more than this share of its speed, or whose unit direction
# differs from the step before by more than this, can be a contact: a shot's launch is read before it.
LAUNCH_TURN = 0.5
# The strike lies within this many steps after the kick frame; a step at least KICK_JUMP m/s and KICK_RATIO times
# faster than the first is the strike, and the steps before it the roll (a deflection of the struck ball is neither).
STRIKE_STEPS = 4
KICK_JUMP = 5.0
KICK_RATIO = 1.5
OUT_OF_PLAY = frozenset(
    ("throw_in_for", "throw_in_against", "corner_for", "corner_against", "goal_kick_for", "goal_kick_against")
)
# A branch the tree gives less mass than this has no simulated share for that event.
MIN_BRANCH = 1e-4


# --------------------------------------------------------------------------------------------------------------------
# Real events
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Possession:
    """One SkillCorner ``player_possession`` row, the fields check 5 reads."""

    frame_start: int
    frame_end: int
    player: int
    team: int
    end_type: str
    pass_outcome: str
    interruption_after: str
    attack_sign: int


def possessions(match_id: str, track: td.Tracking) -> list[Possession]:
    col = {pid: i for i, pid in enumerate(track.player_ids)}
    seen: set[str] = set()
    out = []
    with (td.SKILLCORNER / "matches" / match_id / f"{match_id}_dynamic_events.csv").open() as f:
        for row in csv.DictReader(f):
            if row["event_type"] != "player_possession" or row["event_id"] in seen or row["player_id"] not in col:
                continue
            seen.add(row["event_id"])
            p = col[row["player_id"]]
            out.append(
                Possession(
                    int(row["frame_start"]),
                    int(row["frame_end"]),
                    p,
                    int(track.team[p]),
                    row["end_type"],
                    row["pass_outcome"],
                    row["game_interruption_after"],
                    1 if row["attacking_side"] == "left_to_right" else -1,
                )
            )
    return sorted(out, key=lambda r: r.frame_start)


@dataclass(frozen=True)
class FailedPass:
    """A real unsuccessful pass and what followed it. ``intercepted``: a defender reached the playable ball first and
    it stayed in play; ``clean``: his team then kept it (``is_kept``). ``loose``: the ball stayed in play and nobody
    controlled it at once; ``recovered_own``: our team had the next possession. ``cleared``: after a defender's first
    reach, whether the ball went out of play; ``contact``: the clearance features of that reach
    (``clearance_features``). ``None`` where the event does not take that branch."""

    match_id: str
    frame: int
    passer: int
    out_of_play: bool
    intercepted: bool
    clean: bool | None
    loose: bool
    recovered_own: bool | None
    cleared: bool | None = None
    contact: tuple[float, float, float] | None = None


def _turned(xy: np.ndarray, sign: int) -> np.ndarray:
    centre = np.array([PITCH_X / 2, GOAL_Y])
    return (np.asarray(xy, float) - centre) * sign + centre


def first_reach(track: td.Tracking, start: int, end: int, team: int, sign: int, consts: EngineConstants) -> int | None:
    """The first frame in ``start..end`` where a detected player of ``team`` reaches the ball (``td.reaching``);
    the opponents of ``team`` attack with ``sign``."""
    for f in range(start, min(end, len(track.ball) - 1) + 1):
        if ((track.team == team) & track.detected[f] & td.reaching(track, f, team, sign, consts)).any():
            return f
    return None


def _on_pitch_until(track: td.Tracking, start: int, end: int) -> int:
    """The last frame in ``start..end`` before the ball first leaves the pitch (``end`` when it stays on)."""
    for f in range(start, min(end, len(track.ball) - 1) + 1):
        x, y = track.ball[f, :2]
        if x < 0 or x > PITCH_X or y < 0 or y > PITCH_Y:
            return f - 1
    return end


def measured_contact(track: td.Tracking, f: int, team: int, sign: int) -> tuple[float, float, float]:
    """``clearance_features`` of a reach by ``team`` at frame ``f``, its opponents attacking with ``sign``."""
    ball = track.ball[f]
    x, y = _turned(ball[:2], sign)
    them = (track.team != team) & (track.team >= 0) & np.isfinite(track.pos[f, :, 0])
    nearest = float(np.linalg.norm(track.pos[f, them] - ball[:2], axis=1).min()) if them.any() else np.inf
    row = clearance_features(np.array([x]), np.array([y]), np.array([ball[2]]), np.array([nearest]))[0]
    return tuple(float(v) for v in row)


def failed_passes(match_id: str, track: td.Tracking, touch_threshold: float | None) -> list[FailedPass]:
    """The real passes that take the engine's failure tree, and what followed each.

    With ``touch_threshold`` (the check): a contact is a defender's verified touch (``fit_event_trees.first_touch``),
    the event the engine's interception models. Without it (the earlier rule, reported for reference): a contact is a
    defender within reach (``first_reach``). Only unsuccessful passes take the failure tree, so only they count. A pass whose possession ends in a restart went out of play;
    the others count only when the next possession starts within ``NEXT_WITHIN_S`` in the same period."""
    consts = load_fitted_constants()
    poss = possessions(match_id, track)

    def contact_in(p: Possession, start: int, end: int) -> int | None:
        them = 1 - p.team
        if touch_threshold is None:
            return first_reach(track, start, end, them, p.attack_sign, consts)
        return first_touch(track, start, end, them, p.attack_sign, consts, touch_threshold)

    out = []
    for i, p in enumerate(poss):
        if p.end_type != "pass" or p.pass_outcome != "unsuccessful" or i + 1 >= len(poss):
            continue
        nxt = poss[i + 1]
        them = 1 - p.team
        if p.pass_outcome == "unsuccessful" and p.interruption_after in OUT_OF_PLAY:
            contact = contact_in(p, p.frame_end + 1, _on_pitch_until(track, p.frame_end + 1, nxt.frame_start))
            features = measured_contact(track, contact, them, p.attack_sign) if contact is not None else None
            cleared = True if contact is not None else None
            out.append(FailedPass(match_id, p.frame_end, p.player, True, False, None, False, None, cleared, features))
            continue
        if p.interruption_after or (nxt.frame_start - p.frame_end) / track.fps > NEXT_WITHIN_S:
            continue
        if track.period[nxt.frame_start] != track.period[p.frame_end]:
            continue
        contact = contact_in(p, p.frame_end + 1, nxt.frame_start)
        clean = None
        if contact is not None:
            spans = [(q.frame_start, q.frame_end, q.team) for q in poss[i + 1 : i + 6]]
            clean = is_kept(spans, contact, them, track.fps)
        loose = not clean
        out.append(
            FailedPass(
                match_id,
                p.frame_end,
                p.player,
                False,
                contact is not None,
                clean,
                loose,
                (nxt.team == p.team) if loose else None,
                False if contact is not None else None,
                measured_contact(track, contact, them, p.attack_sign) if contact is not None else None,
            )
        )
    return out


@dataclass(frozen=True)
class FailedShot:
    """A real shot without a goal and what followed it. ``branch``: ``blocked`` (first contact an outfield
    defender), ``saved`` (the keeper) or ``missed`` (no defender contact). ``held``: the keeper's possession starts
    at once. ``corner``: the shot or its deflection went out for a corner. ``attacker_recovery``: after a block or
    a parry that stayed in play, the attackers had the next possession; ``rebound_goal``: they then scored.
    ``deflected_goal``: a goal after a defender's or the keeper's touch (``deflected_goals``), the event the trees
    give to a loose ball that crosses the goal line in the mouth (``goal_for``); its branch is ``blocked`` (an
    outfield defender's touch) or ``saved`` (the keeper's), and it takes no recovery."""

    match_id: str
    frame: int
    shooter: int
    attack_sign: int
    speed: float
    aim: tuple[float, float]
    branch: str
    held: bool | None
    near: bool
    corner: bool
    attacker_recovery: bool | None
    rebound_goal: bool | None
    deflected_goal: bool = False


def deflected_goals(match_id: str) -> dict[int, str]:
    """The IDSSE goals scored after a defending touch, by tracking row of the shot event (as ``idsse_shots``): a
    ``SuccessfulShot`` with ``DeflectionPlayer`` (an outfield defender touched it: ``blocked``) or ``DeflectionKeeper``
    (the keeper touched it: ``saved``). The other goals beat every defender and take no failure tree."""
    out = {}
    root = ET.parse(next(td.IDSSE.glob(f"DFL_03_02_*{match_id}.xml"))).getroot()
    for ev in root.iter("Event"):
        shot, frame = ev.find("ShotAtGoal"), ev.get("CalculatedFrame")
        goal = shot.find("SuccessfulShot") if shot is not None else None
        if goal is None or frame is None:
            continue
        if goal.get("DeflectionPlayer"):
            out[int(frame) - IDSSE_FIRST_FRAME] = "blocked"
        elif goal.get("DeflectionKeeper"):
            out[int(frame) - IDSSE_FIRST_FRAME] = "saved"
    return out


def _turns(step: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per step: whether its unit direction differs from the step before by more than ``LAUNCH_TURN`` (``turn``), and
    whether the step after it keeps its direction within ``LAUNCH_TURN`` (``keeps``; false on the last step)."""
    norm = np.linalg.norm(step, axis=1)
    unit = step / np.where(norm > 1e-9, norm, np.nan)[:, None]
    change = np.linalg.norm(np.diff(unit, axis=0), axis=1)
    turn = np.r_[False, ~(change <= LAUNCH_TURN)]
    keeps = np.r_[change <= LAUNCH_TURN, False]
    return turn, keeps


def _deflection(start: int, finite: np.ndarray, turn: np.ndarray, keeps: np.ndarray, speed: np.ndarray) -> int:
    """The first step after ``start`` that is a contact (a turn that keeps the new direction, or leaves the ball
    slower than the strike step ``start``) or missing; the number of steps when there is none. One tracking jump,
    which turns and turns back no slower than the strike, is no contact."""
    for j in range(start + 1, len(finite)):
        if not finite[j] or (turn[j] and (keeps[j] or j + 1 == len(finite) or speed[j] < speed[start])):
            return j
    return len(finite)


def shot_aim(track: td.Tracking, frame: int, sign: int) -> tuple[float, tuple[float, float]] | None:
    """The speed and the goal-line crossing ``(y, z)`` of the real shot, from its flight under gravity over at most
    its first 0.3 s after the kick frame ``frame``.

    The kick frame can lie a few frames before the strike (``fit_event_trees.kick_row`` reads a rise over 3 frames),
    so the launch starts at the first of the first ``STRIKE_STEPS`` steps at least ``KICK_JUMP`` faster than the first
    step and ``KICK_RATIO`` times it (the roll before the strike), else at the first step. The launch window stops at
    the first contact after the strike (``_deflection``): a step that turns by more than ``LAUNCH_TURN`` (unit
    directions, gravity removed, in 3D) and either keeps the new direction on the next step or is slower than the
    strike. A turn straight after the first launch step that keeps its direction and speeds the ball up is the strike
    itself (the first step held part of the roll), and the launch starts there. The launch is the run of steps in that
    window within ``LAUNCH_TURN`` of the median of its first three steps, so one tracking jump does not set it: a block
    or a vertical deflection 0.04 s or more after the strike leaves the launch, not the rebound. ``None`` when the ball
    does not move towards the goal."""
    end = min(frame + max(1, round(0.3 * track.fps)), len(track.ball) - 1)
    step = np.diff(track.ball[frame : end + 1].astype(float), axis=0)
    if not len(step) or not np.isfinite(step[0]).all():
        return None
    # In free flight each step falls GRAVITY dt^2 further than the one before; what remains is a contact.
    step[:, 2] += GRAVITY * np.arange(len(step)) / track.fps**2
    speed = np.linalg.norm(step, axis=1) * track.fps
    jump = np.flatnonzero(speed[:STRIKE_STEPS] >= max(speed[0] + KICK_JUMP, KICK_RATIO * speed[0]))
    start = int(jump[0]) if len(jump) else 0
    finite = np.isfinite(step).all(axis=1)
    turn, keeps = _turns(step)
    # The first launch step held part of the roll: the strike's own direction starts on the next step.
    if (
        start + 1 < len(step)
        and finite[start]
        and turn[start + 1]
        and keeps[start + 1]
        and speed[start + 1] > speed[start]
    ):
        start += 1
    end_window = _deflection(start, finite, turn, keeps, speed)
    head = step[start : min(start + 3, end_window)]
    head = head[np.isfinite(head).all(axis=1)]
    if not len(head):
        return None
    ref = np.median(head, axis=0)
    ok = finite & (np.linalg.norm(step - ref, axis=1) <= LAUNCH_TURN * np.linalg.norm(ref))
    ok[:start] = False
    ok[end_window:] = False
    first = np.flatnonzero(ok[: min(start + 3, end_window)])
    if not len(first):
        return None
    s0 = int(first[0])
    turned = np.flatnonzero(~ok[s0:])
    stop = s0 + (int(turned[0]) if len(turned) else len(step) - s0)
    later = frame + stop
    frame = frame + s0
    if track.period[later] != track.period[frame] or np.isnan(track.ball[[frame, later]]).any():
        return None
    a, b = track.ball[frame].astype(float), track.ball[later].astype(float)
    dt = (later - frame) / track.fps
    xy0, xy1 = _turned(a[:2], sign), _turned(b[:2], sign)
    v = np.r_[(xy1 - xy0) / dt, (b[2] - a[2]) / dt + 0.5 * GRAVITY * dt]
    if v[0] <= 1.0:
        return None
    t = (PITCH_X - xy0[0]) / v[0]
    y = xy0[1] + v[1] * t
    z = a[2] + v[2] * t - 0.5 * GRAVITY * t**2
    if abs(y - GOAL_Y) > 20.0:
        return None
    return float(np.linalg.norm(v)), (float(y), float(np.clip(z, 0.05, 4.0)))


def attack_sign(track: td.Tracking, row: int, shooter: int) -> int | None:
    """+1 when the shooter attacks towards ``x = PITCH_X`` (the defending keeper stands in that half)."""
    gk = np.flatnonzero(track.is_gk & (track.team != track.team[shooter]) & np.isfinite(track.pos[row, :, 0]))
    if len(gk) != 1:
        return None
    return 1 if track.pos[row, gk[0], 0] > PITCH_X / 2 else -1


def _contact_frame(track: td.Tracking, kick: int, player: int) -> int | None:
    """The first frame within ``CONTACT_SEARCH_S`` after the kick where ``player`` is within ``REACH_RADIUS`` of the
    ball."""
    end = min(kick + round(CONTACT_SEARCH_S * track.fps), len(track.ball) - 1)
    d = np.linalg.norm(track.pos[kick + 2 : end, player] - track.ball[kick + 2 : end, :2], axis=1)
    hit = np.flatnonzero(d <= td.REACH_RADIUS)
    return kick + 2 + int(hit[0]) if len(hit) else None


def _recovery(
    track: td.Tracking,
    alive: np.ndarray,
    contact: int,
    player: int,
    defending: int,
    sign: int,
    consts: EngineConstants,
) -> int | None:
    """The team of the nearest player who first reaches the ball (``td.reaching``) after a contact (the contact player
    only after ``CONTACT_ACTION_S``); ``None`` when the ball goes dead first or nobody reaches it in
    ``NEXT_WITHIN_S``."""
    start = contact + round(LEAVE_S * track.fps)
    own_until = contact + round(CONTACT_ACTION_S * track.fps)
    for f in range(start, min(contact + round(NEXT_WITHIN_S * track.fps), len(track.ball))):
        if not alive[f]:
            return None
        d = np.linalg.norm(track.pos[f] - track.ball[f, :2], axis=1)
        d[~td.reaching(track, f, defending, sign, consts)] = np.inf
        if f < own_until:
            d[player] = np.inf
        if np.isfinite(d).any():
            return int(track.team[int(np.argmin(d))])
    return None


def failed_shots(match_id: str, track: td.Tracking) -> list[FailedShot]:
    """Every IDSSE shot that takes the failure tree: the shots without a goal, and the goals after a defending touch
    (``deflected_goals``). The branch comes from the tags (``BlockedShot``, ``SavedShot`` and its
    ``SaveResult``, else missed); the shot frame from ``CalculatedFrame``, since the event clock runs late. After a
    block or a parry, the tracking gives who reaches the ball first while it is alive; the first restart event gives
    a corner, and a goal event of the attackers before the next restart within ``REBOUND_GOAL_S`` a rebound goal."""
    consts = load_fitted_constants()
    clock = idsse_clock(match_id, track)
    events = idsse_events(match_id, track, clock)
    col = column_of(track)
    deflected = deflected_goals(match_id)
    out = []
    for shot in idsse_shots(match_id):
        if shot.shooter not in col or shot.result == "OtherShot":
            continue
        if shot.result == "SuccessfulShot" and shot.row not in deflected:
            continue
        shooter = col[shot.shooter]
        row = kick_row(track, shot.row, KICK_SEARCH_S)
        sign = attack_sign(track, row, shooter)
        aim = shot_aim(track, row, sign) if sign is not None else None
        if aim is None:
            continue
        team = int(track.team[shooter])
        goal_after_touch = shot.result == "SuccessfulShot"
        branch = deflected.get(shot.row) or {"BlockedShot": "blocked", "SavedShot": "saved"}.get(shot.result, "missed")
        held = (shot.save_result == "held" and not goal_after_touch) if branch == "saved" else None
        rebound = not goal_after_touch and (branch == "blocked" or (branch == "saved" and not held))
        recovery, goal = None, None
        if rebound and shot.other in col:
            contact = _contact_frame(track, row, col[shot.other])
            got = (
                _recovery(track, clock.alive, contact, col[shot.other], 1 - team, sign, consts)
                if contact is not None
                else None
            )
            recovery = None if got is None else got == team
        # A restart event carries the time it is taken; a goal counts on the event clock, at most SHOT_MATCH_S late.
        restart = next((e for e in events if e.row > row and e.tags[0] in RESTARTS), None)
        if recovery:
            horizon = row + (REBOUND_GOAL_S + SHOT_MATCH_S) * track.fps
            goal = any(
                "SuccessfulShot" in e.tags and e.team == team
                for e in events
                if row < e.row <= horizon and (restart is None or e.row < restart.row)
            )
        xy = _turned(track.pos[row], sign)
        mates = (track.team == team) & (np.arange(len(xy)) != shooter) & np.isfinite(xy[:, 0])
        out.append(
            FailedShot(
                match_id,
                row,
                shooter,
                sign,
                aim[0],
                aim[1],
                branch,
                held,
                bool((np.linalg.norm(xy[mates] - (PITCH_X, GOAL_Y), axis=1) <= NEAR_GOAL_M).any()),
                not goal_after_touch
                and restart is not None
                and restart.tags[0] == "CornerKick"
                and restart.team == team
                and not recovery,
                recovery,
                goal,
                goal_after_touch,
            )
        )
    return out


# --------------------------------------------------------------------------------------------------------------------
# Simulated shares
# --------------------------------------------------------------------------------------------------------------------


@dataclass
class RecordedTrees(EventTrees):
    """``EventTrees`` that keep the inputs of every tree they build, so the trees can be rebuilt with other
    constants without labelling again."""

    pass_inputs: list[tuple] = field(default_factory=list)
    shot_inputs: list[tuple] = field(default_factory=list)

    def pass_trees(self, engine, future, placed, outcome, rows) -> PassTrees:
        self.pass_inputs.append((engine, future, placed, outcome, rows))
        return super().pass_trees(engine, future, placed, outcome, rows)

    def shot_tree(self, engine, scene, future, shot) -> ShotTree:
        self.shot_inputs.append((engine, scene, future, shot))
        return super().shot_tree(engine, scene, future, shot)


def _race_split(race: LooseBallRace) -> tuple[float, float, float, float]:
    """Mass won by us, by them, out of play over the far goal line with their last touch (a corner), and out of play
    (nets excluded)."""
    out = np.isin(race.exit_line, ("far_line", "own_line", "side_line"))
    corner = (race.exit_line == "far_line") & ~race.exit_last_us
    return (
        float(race.p_us.sum()),
        float(race.p_them.sum()),
        float(race.exit_mass[corner].sum()),
        float(race.exit_mass[out].sum()),
    )


def pass_shares(trees: PassTrees, j: int = 0) -> dict[str, float | None]:
    """Option ``j``'s simulated shares: clean among interceptions, our recovery among loose balls in play, and out of
    play (clearances included) among all failures. ``touched_exit`` is the chance a defender's reach ends out of play
    through a touched ball, not a clearance, and ``clearable`` the share of it whose deflected paths can leave the
    pitch (``None`` when none can); the clearance fit reads both. ``defender_touch``: the share of all failures that a
    defender reaches first (a diagnostic). Per loose branch (``touched``, ``heavy``,
    ``unclaimed``), our recovery share and its in-play mass are diagnostics."""
    mine = trees.clean_owner == j
    clean = float(trees.clean_mass[mine].sum())
    cleared = float(trees.clear_mass[trees.clear_owner == j].sum())
    touched, *_ = trees.loose_mass[j]
    loose = sum(trees.loose_mass[j])
    lo, hi = trees.spans[j]
    us, them, _, out = _race_split(trees.race.rows(lo, hi))
    *_, touched_out = _race_split(trees.race.rows(lo, lo + (hi - lo - 1) // 2))
    total = clean + cleared + loose
    reached = clean + cleared + touched
    n = (hi - lo - 1) // 2
    parts = {"touched": (lo, lo + n), "heavy": (lo + n, lo + 2 * n), "unclaimed": (lo + 2 * n, hi)}
    branch = {}
    for name, (a, b) in parts.items():
        b_us, b_them, _, _ = _race_split(trees.race.rows(a, b))
        branch[f"loose_us_{name}"] = b_us / (b_us + b_them) if b_us + b_them > MIN_BRANCH else None
        branch[f"loose_mass_{name}"] = b_us + b_them
    return branch | {
        "clean_interception": clean / (clean + touched) if clean + touched > MIN_BRANCH else None,
        "loose_recovery_own": us / (us + them) if us + them > MIN_BRANCH else None,
        "out_of_play_pass": (out + cleared) / total if total > MIN_BRANCH else None,
        "touched_exit": touched_out / reached if reached > MIN_BRANCH else None,
        "clearable": trees.clearable[j] / reached if reached > MIN_BRANCH and trees.clearable[j] > 0 else None,
        "defender_touch": reached / total if total > MIN_BRANCH else None,
    }


def shot_shares(tree: ShotTree) -> dict[str, float | None]:
    """Simulated shares of one shot: a corner among all failures; a goal after a defending touch (a loose ball of the
    blocked or parried branch into the mouth, ``goal_for``; a woodwork rebound into the net is no touch, as in the
    measured ``deflected_goals``) among all failures; per rebound branch (``blocked``, ``parried``) the attackers' recovery
    and the rebound goal rate among their recoveries; ``branch_<name>``, each branch's share of the failures (a
    diagnostic)."""
    total = sum(m for _, m, _ in tree.settled) + sum(m for *_, m in tree.loose)
    corner = goal = 0.0
    out: dict[str, float | None] = {}
    for name, mass, _ in tree.settled:
        out[f"branch_{name}"] = mass / total if total > MIN_BRANCH else None
    for name, lo, hi, mass in tree.loose:
        out[f"branch_{name}"] = mass / total if total > MIN_BRANCH else None
        race = tree.race.rows(lo, hi)
        us, them, c, _ = _race_split(race)
        corner += c
        if name in DEFENDING_TOUCH:
            goal += float(race.exit_mass[race.exit_line == "goal_for"].sum())
        if name in ("blocked", "parried") and mass > MIN_BRANCH and us + them > MIN_BRANCH:
            out[f"recovery_{name}"] = us / (us + them)
            out[f"rebound_goal_{name}"] = float(race.p_us @ race.shot_p) / us if us > MIN_BRANCH else None
    out["corner_after_shot"] = corner / total if total > MIN_BRANCH else None
    out["goal_deflection"] = goal / total if total > MIN_BRANCH else None
    return out


def _engine() -> tuple[Engine, RecordedTrees]:
    base = gm.fitted_engine()
    trees = RecordedTrees(TreeConstants.fitted())
    return Engine(base.consts, base.model, trees), trees


def _future(query: gm.MovementQuery, spec: str | None) -> SceneFuture:
    return FrameFuture(query.scene) if spec is None else gm.resolve(spec)(query)


def simulate_pass(fp: FailedPass, rp: td.RealPass, tcs: list[TreeConstants], spec: str | None) -> list[dict] | None:
    """The shares under each of ``tcs``, for the ball type the engine gives the highest ``P`` for the played pass (as
    ``engine_pass_p``). ``P`` does not depend on the tree constants, so the engine labels each type once."""
    engine, trees = _engine()
    q = gm.query_at(fp.match_id, fp.frame, fp.passer, rp.attack_sign)
    future = _future(q, spec)
    for types in (HIGH_TYPES, GROUND_TYPES) if rp.high else (GROUND_TYPES, HIGH_TYPES):
        best = None
        for t in types:
            trees.pass_inputs.clear()
            label = engine.label_option(q.scene, Option(t, rp.played_aim), future)
            if label.feasible and (best is None or label.p > best[0]):
                best = (label.p, trees.pass_inputs[0])
        if best is not None:
            return [pass_shares(EventTrees(tc).pass_trees(*best[1])) for tc in tcs]
    return None


def simulate_shot(fs: FailedShot, tcs: list[TreeConstants], spec: str | None) -> list[dict] | None:
    """The shares under each of ``tcs`` of the real shot: its speed picks the shot type, its line the aim. Every shot
    takes the fitted execution spread around its measured line, whatever its recorded outcome, so the simulation never
    reads the outcome it is checked against."""
    engine, trees = _engine()
    q = gm.query_at(fs.match_id, fs.frame, fs.shooter, fs.attack_sign)
    ball = "shot:power" if fs.speed >= POWER_SPEED else "shot:placed"
    label = engine.label_option(q.scene, Option(ball, fs.aim), _future(q, spec))
    if not label.feasible or not trees.shot_inputs:
        return None
    _, scene, future, shot = trees.shot_inputs[0]
    return [shot_shares(EventTrees(tc).shot_tree(engine, scene, future, shot)) for tc in tcs]


# --------------------------------------------------------------------------------------------------------------------
# Shares
# --------------------------------------------------------------------------------------------------------------------

PASS_SHARES = ("clean_interception", "loose_recovery_own", "out_of_play_pass")
SHOT_SHARES = (
    "attacker_recovery_block_near",
    "attacker_recovery_block_far",
    "attacker_recovery_save_near",
    "attacker_recovery_save_far",
    "corner_after_shot",
    "rebound_goal",
    "goal_deflection",
)
# The shot shares a refit of the contact constants scores: the rebound goal rate reads the engine's shot P, not them.
SHOT_REFIT_SHARES = tuple(name for name in SHOT_SHARES if name != "rebound_goal")
# The contact constants each refit searches (PRD §6.1: a share outside its CI refits the contact constants).
PASS_GRID = {
    "leg_restitution": (0.2, 0.4, 0.6, 0.8),
    "leg_spread": (0.2, 0.4, 0.8),
    "heavy_share": (0.2, 0.35, 0.5, 0.7),
    "heavy_spread": (0.2, 0.35, 0.7),
}
SHOT_GRID = {
    "block_restitution": (0.2, 0.4, 0.6, 0.8),
    "block_spread": (0.25, 0.5, 1.0),
    "parry_restitution": (0.1, 0.3, 0.5),
}


def _pass_job(args) -> tuple[list[tuple[dict, list[dict]]], list[tuple[dict, list[dict]]]]:
    """One match: the passes and their shares under the touch rule (the check) and under the earlier nearness rule;
    each pass is simulated once."""
    match_id, tcs, spec, threshold = args
    track = gm.track(match_id)
    rps = {(rp.frame, rp.passer): rp for rp in td.skillcorner_passes(match_id, track) if usable(track, rp)}
    sims: dict[tuple[int, int], list[dict] | None] = {}

    def rows(fps: list[FailedPass]) -> list[tuple[dict, list[dict]]]:
        out = []
        for fp in fps:
            key = (fp.frame, fp.passer)
            if key not in sims:
                rp = rps.get(key)
                sims[key] = simulate_pass(fp, rp, tcs, spec) if rp is not None else None
            if sims[key] is not None:
                out.append((asdict(fp), sims[key]))
        return out

    return rows(failed_passes(match_id, track, threshold)), rows(failed_passes(match_id, track, None))


def _shot_job(args) -> list[tuple[dict, list[dict]]]:
    match_id, tcs, spec = args
    rows = []
    for fs in failed_shots(match_id, gm.track(match_id)):
        sims = simulate_shot(fs, tcs, spec)
        if sims is not None:
            rows.append((asdict(fs), sims))
    return rows


def _share(rows: list[tuple[bool, float, str]]) -> dict:
    """The measured share with a match-cluster bootstrap 95% CI (the Wilson interval, which treats events as
    independent, is reported beside it), the simulated mean, and each match's count."""
    n = len(rows)
    if not n:
        return {"simulated": None, "measured_k": 0, "measured_n": 0, "ci": [None, None], "inside": False}
    real = np.array([r for r, _, _ in rows], float)
    matches = np.array([m for _, _, m in rows])
    k = int(real.sum())
    sim = float(np.mean([s for _, s, _ in rows]))
    ci = paired_bootstrap(lambda i: float(real[i].mean()), n, matches)
    return {
        "simulated": sim,
        "measured_k": k,
        "measured_n": n,
        "ci": [ci.low, ci.high],
        "ci_wilson": list(wilson(k, n)),
        "by_match": {str(m): [int(real[matches == m].sum()), int((matches == m).sum())] for m in np.unique(matches)},
        "inside": ci.low <= sim <= ci.high,
    }


def summarize(passes: list[tuple[dict, dict]], shots: list[tuple[dict, dict]]) -> dict[str, dict]:
    """Each named share over the real events in its branch that also have a simulated value."""
    pick: dict[str, list[tuple[bool, float, str]]] = {name: [] for name in PASS_SHARES + SHOT_SHARES}
    for real, sim in passes:
        if real["intercepted"] and sim["clean_interception"] is not None:
            pick["clean_interception"].append((real["clean"], sim["clean_interception"], real["match_id"]))
        if real["loose"] and real["recovered_own"] is not None and sim["loose_recovery_own"] is not None:
            pick["loose_recovery_own"].append((real["recovered_own"], sim["loose_recovery_own"], real["match_id"]))
        if sim["out_of_play_pass"] is not None:
            pick["out_of_play_pass"].append((real["out_of_play"], sim["out_of_play_pass"], real["match_id"]))
    for real, sim in shots:
        if sim.get("corner_after_shot") is not None:
            pick["corner_after_shot"].append((real["corner"], sim["corner_after_shot"], real["match_id"]))
        if sim.get("goal_deflection") is not None:
            pick["goal_deflection"].append(
                (real.get("deflected_goal", False), sim["goal_deflection"], real["match_id"])
            )
        if real["attacker_recovery"] is None:
            continue
        tree_branch = "blocked" if real["branch"] == "blocked" else "parried"
        name = "block" if real["branch"] == "blocked" else "save"
        side = "near" if real["near"] else "far"
        if f"recovery_{tree_branch}" in sim:
            pick[f"attacker_recovery_{name}_{side}"].append(
                (real["attacker_recovery"], sim[f"recovery_{tree_branch}"], real["match_id"])
            )
        if real["attacker_recovery"] and sim.get(f"rebound_goal_{tree_branch}") is not None:
            pick["rebound_goal"].append((real["rebound_goal"], sim[f"rebound_goal_{tree_branch}"], real["match_id"]))
    return {name: _share(rows) for name, rows in pick.items()}


def branch_diagnostics(shots: list[tuple[dict, dict]]) -> dict:
    """Per real shot branch, the tree's mean share of each failure branch (shots the tree labels only)."""
    out: dict[str, dict] = {}
    for branch in ("missed", "blocked", "saved"):
        sims = [sim for real, sim in shots if real["branch"] == branch]
        keys = sorted({k for s in sims for k in s if k.startswith("branch_")})
        out[branch] = {"n": len(sims)} | {k: float(np.mean([s.get(k) or 0.0 for s in sims])) for k in keys}
    return out


def _fit_score(shares: dict[str, dict], names) -> float:
    """Binomial log-likelihood of the measured counts at the mean simulated shares of ``names``."""
    score = 0.0
    for name in names:
        s = shares[name]
        if not s["measured_n"]:
            continue
        p = min(max(s["simulated"], 1e-4), 1 - 1e-4)
        score += s["measured_k"] * np.log(p) + (s["measured_n"] - s["measured_k"]) * np.log(1 - p)
    return float(score)


def simulate(
    pass_tcs: list[TreeConstants],
    shot_tcs: list[TreeConstants],
    pass_spec: str | None,
    shot_spec: str | None,
    workers: int,
) -> tuple[list, list, list]:
    """Every calibration pass (SkillCorner) that takes the failure tree under the touch rule, the same under the
    earlier nearness rule, each with its shares under each of ``pass_tcs``, and every failed shot (IDSSE) under each
    of ``shot_tcs``."""
    threshold = touch_threshold()
    with ProcessPoolExecutor(workers) as ex:
        pass_jobs = [(m, pass_tcs, pass_spec, threshold) for m in td.SC_CALIBRATION]
        shot_jobs = [(m, shot_tcs, shot_spec) for m in td.IDSSE_MATCHES]
        both = list(ex.map(_pass_job, pass_jobs))
        shots = [r for rows in ex.map(_shot_job, shot_jobs) for r in rows]
    return [r for touch, _ in both for r in touch], [r for _, near in both for r in near], shots


def _grid(base: TreeConstants, grid: dict[str, tuple]) -> list[TreeConstants]:
    combos = itertools.product(*grid.values())
    return [replace(base, contacts=replace(base.contacts, **dict(zip(grid, c, strict=True)))) for c in combos]


def refit(pass_spec: str | None, shot_spec: str | None, workers: int) -> tuple[dict, dict]:
    """The contact constants of ``PASS_GRID`` and ``SHOT_GRID`` with the best likelihood of the shares they move
    (the pass shares after clean interceptions; the shot shares but the rebound goal rate), on the calibration
    matches. Returns them and the score of every grid point. The trees simulate every share here: the measured
    shares (``event_trees.MeasuredShares``) replace only the shares still outside after this refit (PRD §6.1)."""
    base = replace(TreeConstants.fitted(), measured=None)
    pass_tcs, shot_tcs = _grid(base, PASS_GRID), _grid(base, SHOT_GRID)
    passes, _, shots = simulate(pass_tcs, shot_tcs, pass_spec, shot_spec, workers)
    fitted: dict = {}
    report: dict = {}
    for kind, grid, tcs, names in (
        ("pass", PASS_GRID, pass_tcs, PASS_SHARES[1:]),
        ("shot", SHOT_GRID, shot_tcs, SHOT_REFIT_SHARES),
    ):
        scores = []
        for i, tc in enumerate(tcs):
            pick = [(r, s[i]) for r, s in passes] if kind == "pass" else []
            shares = summarize(pick, [(r, s[i]) for r, s in shots] if kind == "shot" else [])
            scores.append((_fit_score(shares, names), {k: getattr(tc.contacts, k) for k in grid}))
        best = max(scores, key=lambda s: s[0])
        fitted |= best[1]
        report[kind] = {"best": best[1], "score": best[0], "grid": [{"score": sc, **c} for sc, c in scores]}
    return fitted, report


# Nested feature sets of the clearance logit, by column of ``clearance_features``: the two-fold log loss picks one.
CLEARANCE_MODELS = {
    "constant": (),
    "goal": (0,),
    "goal+height": (0, 1),
    "goal+height+pressure": (0, 1, 2),
}


def _clearance_nll(beta: np.ndarray, x: np.ndarray, y: np.ndarray, u: np.ndarray, v: np.ndarray) -> float:
    c = 1.0 / (1.0 + np.exp(-(x @ beta)))
    p = np.clip(u + c * (v - u), 1e-9, 1 - 1e-9)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p)))


def _fit_clearance_logit(x: np.ndarray, y: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """The maximum-likelihood logit of ``P(out) = u + c (v - u)`` on standardized columns ``x`` (first column 1),
    by damped Newton steps on a finite-difference Hessian."""
    beta = np.zeros(x.shape[1])
    beta[0] = np.log(max(y.mean(), 1e-3) / max(1 - y.mean(), 1e-3))

    def grad(b: np.ndarray) -> np.ndarray:
        c = 1.0 / (1.0 + np.exp(-(x @ b)))
        p = np.clip(u + c * (v - u), 1e-9, 1 - 1e-9)
        return -((y / p - (1 - y) / (1 - p)) * (v - u) * c * (1 - c)) @ x / len(y)

    for _ in range(100):
        g = grad(beta)
        h = np.stack([(grad(beta + 1e-5 * e) - g) / 1e-5 for e in np.eye(len(beta))])
        step = np.linalg.solve(0.5 * (h + h.T) + 1e-6 * np.eye(len(beta)), g)
        now = _clearance_nll(beta, x, y, u, v)
        for scale in (1.0, 0.5, 0.25, 0.1, 0.01):
            if _clearance_nll(beta - scale * step, x, y, u, v) <= now:
                beta = beta - scale * step
                break
        if np.abs(step).max() < 1e-6:
            break
    return beta


def fit_clearance(passes: list[tuple[dict, dict]]) -> tuple[tuple[float, float, float, float], dict]:
    """The clearance logit of ``TreeConstants.clearance`` on the calibration contacts: every real failed pass a
    defender reached first, out of play or not. The clearance takes ``c`` of the uncontrolled share whose deflected
    paths can leave the pitch (``clearable``); the rest of that share leaves the pitch only as often as the touched
    ball does (``touched_exit``, from trees without a clearance), so ``P(out) = u + c (v - u)``. The feature set with the lowest two-fold log loss (folds by match) is refitted on all
    contacts. Returns the logit over raw ``clearance_features`` and the report."""
    rows = [(r, s) for r, s in passes if r["cleared"] is not None and s["touched_exit"] is not None]
    feats = np.array([r["contact"] for r, _ in rows], float)
    y = np.array([r["cleared"] for r, _ in rows], float)
    u = np.array([s["touched_exit"] for _, s in rows], float)
    # Only the uncontrolled share whose deflections can leave the pitch can be cleared; elsewhere ``c`` changes nothing.
    v = np.array([u[i] if s["clearable"] is None else s["clearable"] for i, (_, s) in enumerate(rows)], float)
    matches = sorted({r["match_id"] for r, _ in rows})
    fold = np.array([matches.index(r["match_id"]) % 2 for r, _ in rows])
    mean, std = feats.mean(axis=0), feats.std(axis=0)

    def design(cols: tuple[int, ...], idx: np.ndarray) -> np.ndarray:
        return np.column_stack([np.ones(idx.sum()), ((feats[idx] - mean) / std)[:, list(cols)]])

    scores = {}
    for name, cols in CLEARANCE_MODELS.items():
        loss = 0.0
        for k in (0, 1):
            train, test = fold != k, fold == k
            beta = _fit_clearance_logit(design(cols, train), y[train], u[train], v[train])
            loss += _clearance_nll(beta, design(cols, test), y[test], u[test], v[test]) * test.sum()
        scores[name] = loss / len(y)
    best = min(scores, key=scores.get)
    cols = CLEARANCE_MODELS[best]
    every = np.ones(len(y), bool)
    beta = _fit_clearance_logit(design(cols, every), y, u, v)
    raw = np.zeros(4)
    raw[[1 + c for c in cols]] = beta[1:] / std[list(cols)]
    raw[0] = beta[0] - float(raw[1:] @ mean)
    c = 1.0 / (1.0 + np.exp(-(raw[0] + feats @ raw[1:])))
    report = {
        "contacts": len(y),
        "cleared": int(y.sum()),
        "matches": len(matches),
        "two_fold_log_loss": scores,
        "model": best,
        "logit": raw.tolist(),
        "mean_clearance": float(c.mean()),
        "mean_touched_exit": float(u.mean()),
        "mean_clearable": float(v.mean()),
        "fitted_out_share": float((u + c * (v - u)).mean()),
        "measured_out_share": float(y.mean()),
    }
    return tuple(float(v) for v in raw), report


# The outgoing ball of a race contact: its mean velocity over this window after the reach (s).
RACE_OUT_WINDOW_S = (0.2, 0.5)
# Nested feature sets of the fitted race share (``race_share``), by position in ``(a, b, c)``: the two-fold log loss
# picks one.
RACE_MODELS = {
    "intercept": (0,),
    "margin": (0, 1),
    "margin+speed": (0, 1, 2),
}
RACE_WINNERS = ("us", "them", "exit")


@dataclass(frozen=True)
class RaceContact:
    """A loose ball after a real failed pass: the first reach by either team (``first_reach``) that the reaching
    team did not keep (``is_kept``). ``winner``: ``us`` (the passing team had the next possession), ``them`` or
    ``exit`` (out of play). ``new``, ``margin``, ``speed`` and ``exit``: the race's claims (``race_claims``) with the
    measured players from the reach on, on the measured outgoing path; ``exit`` is the race's unclaimed mass that
    leaves the pitch."""

    match_id: str
    frame: int
    winner: str
    new: tuple[float, ...]
    margin: tuple[float, ...]
    speed: float
    exit: float


def race_contacts(match_id: str, track: td.Tracking) -> list[RaceContact]:
    """The loose balls of ``RaceContact`` on one match. The outgoing path flies the mean measured velocity over
    ``RACE_OUT_WINDOW_S`` after the reach with the engine's ball physics; the players are the tracked ones
    (``TrueFuture`` of the pass) at and after the reach, so only the race itself is under test."""
    consts = load_fitted_constants()
    cc = TreeConstants.fitted().contacts
    a, b = (int(round(s * track.fps)) for s in RACE_OUT_WINDOW_S)
    poss = possessions(match_id, track)
    out = []
    for i, p in enumerate(poss):
        if p.end_type != "pass" or p.pass_outcome != "unsuccessful" or i + 1 >= len(poss):
            continue
        nxt, them = poss[i + 1], 1 - p.team
        out_of_play = p.interruption_after in OUT_OF_PLAY
        if out_of_play:
            end = _on_pitch_until(track, p.frame_end + 1, nxt.frame_start)
        else:
            if p.interruption_after or (nxt.frame_start - p.frame_end) / track.fps > NEXT_WITHIN_S:
                continue
            if track.period[nxt.frame_start] != track.period[p.frame_end]:
                continue
            end = nxt.frame_start
        reaches = [
            (c, team)
            for team, sign in ((them, p.attack_sign), (p.team, -p.attack_sign))
            if (c := first_reach(track, p.frame_end + 1, end, team, sign, consts)) is not None
        ]
        if not reaches:
            continue
        c, toucher = min(reaches)
        spans = [(q.frame_start, q.frame_end, q.team) for q in poss[i + 1 : i + 6]]
        if not out_of_play and is_kept(spans, c, toucher, track.fps):
            continue
        if c + b >= len(track.ball) or not np.isfinite(track.ball[[c, c + a, c + b]]).all():
            continue
        try:
            query = gm.query_at(match_id, p.frame_end, p.player, p.attack_sign)
        except (IndexError, ValueError):
            continue
        v = (track.ball[c + b] - track.ball[c + a]).astype(float) * track.fps / (b - a)
        v_out = np.array([v[0] * p.attack_sign, v[1] * p.attack_sign, v[2]])
        b0 = np.r_[_turned(track.ball[c, :2], p.attack_sign), float(track.ball[c, 2])]
        path = deflected_paths(b0[None], v_out[None], consts, cc)
        balls = LooseBalls.from_deflection(path, [(c - p.frame_end) / track.fps], [1.0], toucher == p.team)
        claims = race_claims(TrueFuture(query), balls, consts)
        winner = "exit" if out_of_play else ("us" if nxt.team == p.team else "them")
        out.append(
            RaceContact(
                match_id,
                int(c),
                winner,
                tuple(float(x) for x in claims.new[0]),
                tuple(float(x) for x in claims.margin[0]),
                float(claims.speed[0]),
                float(claims.rest[0]) if bool(claims.leaves[0]) else 0.0,
            )
        )
    return out


def _race_job(match_id: str) -> list[RaceContact]:
    return race_contacts(match_id, gm.track(match_id))


def _race_p_us(new: np.ndarray, share: np.ndarray) -> np.ndarray:
    """``P(us | no exit)`` per contact: the share of each claim, weighted by the mass first claimed there."""
    w = new.sum(axis=1)
    return np.where(w > 1e-12, (new * share).sum(axis=1) / np.maximum(w, 1e-12), 0.5)


def _fit_race_share(new: np.ndarray, margin: np.ndarray, speed: np.ndarray, y: np.ndarray, cols) -> np.ndarray:
    """The maximum-likelihood ``(a, b, c)`` of ``race_share`` (zero outside ``cols``) on the contacts' winners
    ``y`` (1: us), by Fisher scoring on the event likelihood of ``_race_p_us``; a small ridge keeps a column with
    no signal finite."""
    x = np.stack([np.ones_like(margin), margin, np.broadcast_to((speed - 10.0)[:, None], margin.shape)], -1)
    x = x[..., list(cols)]
    w = new / np.maximum(new.sum(axis=1, keepdims=True), 1e-12)
    theta = np.zeros(len(cols))
    for _ in range(100):
        s = 0.5 + 0.5 * np.tanh(0.5 * (x @ theta))
        p = np.clip((w * s).sum(axis=1), 1e-6, 1 - 1e-6)
        dp = np.einsum("er,erk->ek", w * s * (1 - s), x)
        grad = ((y - p) / (p * (1 - p))) @ dp - 1e-3 * theta
        info = np.einsum("e,ek,el->kl", 1 / (p * (1 - p)), dp, dp) + 1e-3 * np.eye(len(cols))
        step = np.linalg.solve(info, grad)
        theta = theta + step
        if np.abs(step).max() < 1e-8:
            break
    full = np.zeros(3)
    full[list(cols)] = theta
    return full


def fit_race(contacts: list[RaceContact], consts: EngineConstants) -> tuple[tuple[float, float, float], dict]:
    """The fitted race share ``TreeConstants.race`` on the calibration loose balls (``RaceContact``): the feature set
    of ``RACE_MODELS`` with the lowest two-fold log loss of ``P(us | no exit)`` (folds by match), refitted on every
    contact without an exit. The report holds the arrival logistic's ``P(us | no exit)`` against the real winner by
    race-time margin, and the out-of-fold Brier of each forecast with match-cluster intervals: three-class on every
    contact (the race's own exit mass), binary on contacts without an exit; the constant forecast is the training
    fold's winner rates."""
    # A margin past a minute changes no share; capping it keeps the Fisher information well scaled.
    margin = np.clip(np.array([c.margin for c in contacts], float), -60.0, 60.0)
    new = np.array([c.new for c in contacts], float)
    speed = np.array([c.speed for c in contacts], float)
    exit_ = np.array([c.exit for c in contacts], float)
    winner = np.array([c.winner for c in contacts])
    matches = np.array([c.match_id for c in contacts])
    live, y = winner != "exit", (winner == "us").astype(float)
    fold = match_folds(matches)
    arrival = _race_p_us(new, race_share(margin, speed[:, None], consts, None))

    # Out of fold: P(us | no exit) of every forecast, and the constant forecast's three rates.
    oof = {name: np.zeros(len(contacts)) for name in ("constant", "arrival_logistic", *RACE_MODELS)}
    rates = np.zeros((len(contacts), 3))
    loss = dict.fromkeys(RACE_MODELS, 0.0)
    for k in (0, 1):
        train, test = fold != k, fold == k
        rates[test] = [np.mean(winner[train] == w) for w in RACE_WINNERS]
        oof["constant"][test] = rates[test, 0] / (rates[test, 0] + rates[test, 1])
        oof["arrival_logistic"][test] = arrival[test]
        for name, cols in RACE_MODELS.items():
            abc = _fit_race_share(new[train & live], margin[train & live], speed[train & live], y[train & live], cols)
            p = _race_p_us(new[test], race_share(margin[test], speed[test, None], consts, tuple(abc)))
            oof[name][test] = p
            q = np.clip(p[live[test]], 1e-6, 1 - 1e-6)
            yt = y[test][live[test]]
            loss[name] -= float(np.sum(yt * np.log(q) + (1 - yt) * np.log1p(-q)))
    loss = {name: v / live.sum() for name, v in loss.items()}
    best = min(loss, key=loss.get)
    abc = _fit_race_share(new[live], margin[live], speed[live], y[live], RACE_MODELS[best])

    onehot = np.stack([winner == w for w in RACE_WINNERS], -1).astype(float)
    brier: dict[str, dict] = {}
    for name, pu in oof.items():
        three = rates if name == "constant" else np.stack([(1 - exit_) * pu, (1 - exit_) * (1 - pu), exit_], -1)
        b3 = ((three - onehot) ** 2).sum(axis=1)
        b2 = (pu[live] - y[live]) ** 2
        i3 = paired_bootstrap(lambda idx, b=b3: float(b[idx].mean()), len(b3), matches)
        i2 = paired_bootstrap(lambda idx, b=b2: float(b[idx].mean()), len(b2), matches[live])
        brier[name] = {
            "three_class": [i3.estimate, i3.low, i3.high],
            "binary_no_exit": [i2.estimate, i2.low, i2.high],
            "mean_p_us_no_exit": float(pu[live].mean()),
        }
    # The arrival logistic against the real winner, by the claim-weighted margin (positive: our best player first).
    w = new / np.maximum(new.sum(axis=1, keepdims=True), 1e-12)
    event_margin = (w * np.clip(margin, -5.0, 5.0)).sum(axis=1)
    edges = (-np.inf, -1.0, -0.5, -0.2, 0.0, 0.2, 0.5, 1.0, np.inf)
    bins = []
    for lo, hi in itertools.pairwise(edges):
        sel = live & (event_margin >= lo) & (event_margin < hi)
        if sel.any():
            bins.append({"margin_s": [lo, hi], "n": int(sel.sum()), "arrival_p_us": float(arrival[sel].mean()),
                         "real_us": float(y[sel].mean())})  # fmt: skip
    fitted_p = _race_p_us(new, race_share(margin, speed[:, None], consts, tuple(abc)))
    report = {
        "contacts": len(contacts),
        "winners": {w: int((winner == w).sum()) for w in RACE_WINNERS},
        "matches": len(set(matches.tolist())),
        "arrival_by_margin": bins,
        "race_exit_mean": float(exit_.mean()),
        "real_exit_share": float((winner == "exit").mean()),
        "two_fold_log_loss": loss,
        "model": best,
        "race": abc.tolist(),
        "brier_out_of_fold": brier,
        "fitted_p_us_no_exit": float(fitted_p[live].mean()),
        "real_us_no_exit": float(y[live].mean()),
    }
    return tuple(float(v) for v in abc), report


def share_line(name: str, share: dict) -> str:
    """One share of ``_share`` for the log; a share with no real event in its branch is unavailable."""
    if not share["measured_n"]:
        return f"  {name}: unavailable (no real event in its branch)"
    lo, hi = share["ci"]
    state = "inside" if share["inside"] else "OUTSIDE"
    return (
        f"  {name}: simulated {share['simulated']:.3f}, measured {share['measured_k']}/{share['measured_n']} "
        f"CI [{lo:.3f}, {hi:.3f}] {state}"
    )


def _say(text: str) -> None:
    sys.stderr.write(f"{text}\n")
    sys.stderr.flush()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--future", help="future of the passes (learned, physics, constant_velocity, module:callable)")
    ap.add_argument("--shot-future", help="future of the IDSSE shots (constant_velocity, module:callable)")
    ap.add_argument("--refit", action="store_true", help="refit the contact constants on the shares first")
    ap.add_argument(
        "--fit-clearance", action="store_true", help="fit the clearance branch on the calibration contacts first"
    )
    ap.add_argument(
        "--fit-race", action="store_true", help="fit the loose-ball race on the calibration loose balls first"
    )
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, default=gm.OUT)
    args = ap.parse_args(argv)
    start = time.time()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.refit:
        fitted, report = refit(args.future, args.shot_future, args.workers)
        (args.out / "event_shares_refit.json").write_text(json.dumps(report, indent=1, default=float))
        data = json.loads(FITTED.read_text())
        data["event_trees"]["contacts"] = data["event_trees"].get("contacts", {}) | fitted
        FITTED.write_text(json.dumps(data, indent=1) + "\n")
        _say(f"refit contacts: {fitted} ({time.time() - start:.0f}s)")
    if args.fit_clearance:
        bare = replace(TreeConstants.fitted(), clearance=None)
        with ProcessPoolExecutor(args.workers) as ex:
            jobs = [(m, [bare], args.future, touch_threshold()) for m in td.SC_CALIBRATION]
            contacts = [(r, s[0]) for touch, _ in ex.map(_pass_job, jobs) for r, s in touch]
        logit, report = fit_clearance(contacts)
        (args.out / "clearance_fit.json").write_text(json.dumps(report, indent=1))
        data = json.loads(FITTED.read_text())
        data["event_trees"]["clearance"] = list(logit)
        FITTED.write_text(json.dumps(data, indent=1) + "\n")
        _say(f"clearance fit: {json.dumps(report)} ({time.time() - start:.0f}s)")
    if args.fit_race:
        with ProcessPoolExecutor(args.workers) as ex:
            contacts = [c for part in ex.map(_race_job, td.SC_CALIBRATION) for c in part]
        race, report = fit_race(contacts, load_fitted_constants())
        (args.out / "race_fit.json").write_text(json.dumps(report, indent=1))
        data = json.loads(FITTED.read_text())
        data["event_trees"]["race"] = list(race)
        FITTED.write_text(json.dumps(data, indent=1) + "\n")
        _say(f"race fit: {json.dumps(report)} ({time.time() - start:.0f}s)")
    tc = TreeConstants.fitted()
    passes, near, shots = simulate([tc], [tc], args.future, args.shot_future, args.workers)
    passes, near, shots = [(r, s[0]) for r, s in passes], [(r, s[0]) for r, s in near], [(r, s[0]) for r, s in shots]
    shares = summarize(passes, shots)
    nearness = {k: v for k, v in summarize(near, []).items() if k in PASS_SHARES}
    path = args.out / "event_shares.json"
    path.write_text(
        json.dumps(
            {
                "future": args.future or "frame",
                "shot_future": args.shot_future or "frame",
                "tree_constants": asdict(tc),
                "shares": shares,
                "pass_contact_rule": "a defender's verified touch on every pass (fit_event_trees.first_touch); chosen "
                "after both rules' shares were seen, as the event the engine's interception models",
                "pass_shares_nearness_on_failed_passes": nearness,
                "shot_branches": branch_diagnostics(shots),
                "passes": passes,
                "shots": shots,
            },
            indent=1,
            default=float,
        )
    )
    _say(f"wrote {path} ({len(passes)} passes, {len(shots)} shots, {time.time() - start:.0f}s)")
    for name, s in shares.items():
        _say(share_line(name, s))
    for name, s in nearness.items():
        _say(
            f"  {name} (nearness on failed passes): measured {s['measured_k']}/{s['measured_n']}, simulated {s['simulated']}"
        )


if __name__ == "__main__":
    main()
