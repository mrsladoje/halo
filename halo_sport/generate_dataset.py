"""The decision generator of PRD §6.2: real tracking frames 0.2 s before a kick, perceived by the passer, labelled by
the frozen label engine over hidden states, tagged (``causal_tags``), audited, filtered by ``g_min`` and balanced into
traps and safe cases, and rendered as prompt and target rows.

``python -m halo_sport.generate_dataset --out DIR`` writes ``rows.jsonl``, ``decisions.jsonl`` and ``manifest.json``.
``--shard i --shards n`` labels one shard (rows before balancing); ``--merge DIR... --out OUT`` balances and writes
the corpus from all shards, the same corpus one unsharded run writes. Each kept single row also carries up to
``RESAMPLES`` re-sampled option sets of its moment (``resampled_rows``); the merge uses them for the Gate 1b
simple-rule balance (``rule_balance``, ``shortcut_rules``).

Implementation choices beyond the PRD (release search, ``real_releases``): throw-ins are not kicks and give no
moment; a kick is the frame within ``KICK_SEARCH_S`` = 2.0 s of the event time stamp where the ball speed rises by
``KICK_RISE`` = 2.0 m/s or more over 3 frames with the kicker within 1.5 m of the ball. A mirrored job draws its own
perception and offside rule (a valid second state, PRD §6.2), not the base's draws.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from pathlib import Path

import numpy as np

from halo_sport import ball_events as be
from halo_sport import shortcut_rules, tag_verifier
from halo_sport import tracking_data as td
from halo_sport.causal_tags import OptionTags, option_tags, perceived_scene
from halo_sport.decision import (
    ATTACKERS,
    DEFENDERS,
    LAYOUTS,
    OUTSIDE_STATED_DISC,
    Frame,
    KeyLabel,
    Perception,
    PerceptionConstants,
    PromptOption,
    SeenPlayer,
    answer_key,
    assign_ids,
    decision_gap,
    perceive,
    render_layout,
)
from halo_sport.gate1a_movement import decision_frame, label_engine, metres_per_unit, query_at, track
from halo_sport.kscev import Option, offside_mask
from halo_sport.options import SHOT, SPACE, candidate_options, decision_options, leads, pass_option
from halo_sport.reward import SYSTEM_PROMPT, OptionTruth, engine_answer, engine_answer_is_exact

CORPUS_KEY_SAMPLES = 48  # Task 1A: antithetic 48 meets the label-noise target (flip rate <= 1.7%, 95% CI)
SE_MULT = 3.0  # g_min = max(0.08, SE_MULT x the Monte Carlo standard error of the gap) (Task 1A)
LEAD_S = 0.2  # s before the kick (DEFAULT)
CARRY_RADIUS = 1.5  # m: the ball this close to a player is under his control (DEFAULT)
CARRY_MIN_S = 0.4  # s of control before a carry gives decision frames (DEFAULT)
CARRY_STEP_S = 0.25  # s between the ball-carry frames of one carry (DEFAULT)
CARRY_END_S = 0.6  # s before the kick: the last ball-carry frame (DEFAULT)
NO_OFFSIDE_SHARE = 0.15
TRAP_MARGIN = 0.25  # share of the EV range between the classes (DEFAULT)
BANDS = (("easy", 0.40), ("medium", 0.20), ("hard", 0.0))
CALIBRATION = td.IDSSE_MATCHES + td.SC_CALIBRATION
DEVELOPMENT = td.SC_DEVELOPMENT  # the Gate 2 development set (PRD §6.5); never trained on
SPLITS = {"calibration": CALIBRATION, "development": DEVELOPMENT}


def split_matches(split: str) -> tuple[str, ...]:
    """The matches of ``split``; the held-out matches are never a split here (PRD §6.5: sealed until the final run)."""
    matches = tuple(SPLITS[split])
    assert not set(matches) & set(td.SC_HELD_OUT), f"held-out matches refused: {sorted(set(matches) & set(td.SC_HELD_OUT))}"
    return matches
# Every module on the label path: the moments, the perception, the options, the label engine and its factory, the
# tags and their verifier, the reward's engine answer, and the fitted constants (``engine_commit`` marks a dirty one).
ENGINE_FILES = ("halo_sport/generate_dataset.py", "halo_sport/tracking_data.py", "halo_sport/ball_events.py",
                "halo_sport/gate1a_movement.py", "halo_sport/decision.py", "halo_sport/options.py",
                "halo_sport/kscev.py", "halo_sport/movement.py", "halo_sport/event_trees.py", "halo_sport/causal_tags.py",
                "halo_sport/tag_verifier.py", "halo_sport/reward.py", "halo_sport/fitted")  # fmt: skip


@dataclass(frozen=True)
class Moment:
    """A decision moment, optionally mirrored: the kicker's frame ``LEAD_S`` before a real kick (``kind="kick"``), or
    a frame of his ball carry before that kick (``kind="carry"``)."""

    match: str
    frame: int
    kicker: int
    sign: int
    mirrored: bool = False
    kind: str = "kick"

    @property
    def key(self) -> str:
        return f"{self.match}:{self.frame}{':c' if self.kind == 'carry' else ''}{':m' if self.mirrored else ''}"


@dataclass(frozen=True)
class Decision:
    """One labelled decision: what the prompt shows, the answer key, the tags and the balance class."""

    moment: Moment
    perception: Perception
    ids: dict[str, SeenPlayer]
    prompt_options: list[PromptOption]
    options: list[Option]
    keys: list[KeyLabel]
    tags: list[OptionTags]
    offside: bool
    g: float
    g_min: float
    kind: str  # trap | safe | neither
    band: str

    def truth(self) -> list[OptionTruth]:
        return [OptionTruth(k.p, k.v, k.c, k.ev, k.is_shot, t.obstacle, t.upside, t.downside, o.target)
                for k, t, o in zip(self.keys, self.tags, self.prompt_options, strict=True)]  # fmt: skip

    @property
    def listed_ids(self) -> frozenset[str]:
        return frozenset(self.ids)


def carry_frames(controlled: np.ndarray, period: np.ndarray, kick: int, fps: float) -> list[int]:
    """The ball-carry frames before the kick at frame ``kick`` (PRD §6.2): the carry is the run of frames up to the
    kick in which the ball is under the kicker's control (``controlled``, same period); if it lasts at least
    ``CARRY_MIN_S``, one frame every ``CARRY_STEP_S`` from its first touch to ``CARRY_END_S`` before the kick."""
    start = kick
    while start > 0 and controlled[start - 1] and period[start - 1] == period[kick]:
        start -= 1
    if (kick - start) / fps < CARRY_MIN_S:
        return []
    last = kick - int(round(CARRY_END_S * fps))
    step = max(1, int(round(CARRY_STEP_S * fps)))
    return list(range(start, last + 1, step))


def ball_control(tr: td.Tracking, player: int) -> np.ndarray:
    """Per frame, whether the ball is within ``CARRY_RADIUS`` metres of ``player`` (False where either is unknown)."""
    gap = (tr.ball[:, :2] - tr.pos[:, player]) * metres_per_unit(tr)
    dist = np.hypot(gap[:, 0], gap[:, 1])
    return np.where(np.isfinite(dist), dist, np.inf) <= CARRY_RADIUS


DETECT_RADIUS = 20.0  # m: every player this close to the ball must be detected at a SkillCorner moment (DEFAULT)


def detected_scene(tr: td.Tracking, frame: int, kicker: int) -> bool:
    """PRD §6.2 detection rule: the kicker and every player within ``DETECT_RADIUS`` of the ball are detected at
    ``frame`` (SkillCorner extrapolates off-camera players, ``is_detected = false``; IDSSE detects every player).
    With no ball position the kicker stands in for the ball."""
    if not tr.detected[frame, kicker]:
        return False
    ball = tr.ball[frame, :2].astype(float)
    if not np.isfinite(ball).all():
        ball = tr.pos[frame, kicker].astype(float)
    gap = (tr.pos[frame] - ball) * metres_per_unit(tr)
    dist = np.hypot(gap[:, 0], gap[:, 1])
    near = (tr.team >= 0) & np.isfinite(dist) & (dist <= DETECT_RADIUS)
    return bool(tr.detected[frame, near].all())


def eligible(tr: td.Tracking, frame: int, kicker: int) -> bool:
    """A usable decision frame: the kicker is present (``Tracking.present``) and the detection rule holds."""
    return bool(tr.present(frame)[kicker]) and detected_scene(tr, frame, kicker)


@dataclass(frozen=True)
class Release:
    """A real pass or shot at its ball-track kick frame: the kicker's column and the side his team attacks."""

    match: str
    frame: int
    kicker: int
    sign: int
    event: str  # pass | shot


RELEASES = td.CACHE / "generate_dataset" / "releases_v1"


KICK_RISE = 2.0  # m/s: the ball speed rise over 3 frames that marks a kick (DEFAULT)
KICK_SEARCH_S = 2.0  # s: event time stamps can be off by this much (be.LABEL_WINDOW)


def ball_rise(tr: td.Tracking) -> np.ndarray:
    """Per frame ``f``, the ball speed (m/s) over the 3 frames after ``f`` minus that over the 3 frames before it;
    NaN where the ball is not tracked."""
    step = np.diff(tr.ball[:, :2].astype(float), axis=0) * metres_per_unit(tr)
    speed = np.concatenate([[np.nan], np.hypot(step[:, 0], step[:, 1]) * tr.fps])  # into frame f
    rise = np.full(len(speed), np.nan)
    rise[3:-3] = speed[6:] - speed[3:-3]
    return rise


def _kick_near(tr: td.Tracking, rise: np.ndarray, row: int, kicker: int) -> int | None:
    """The kick of the event at ``row`` (PRD §6.2: a ball speed jump with the kicker within ``CARRY_RADIUS`` m): of
    the frames within ``KICK_SEARCH_S`` whose ball speed rises by ``KICK_RISE`` or more with the kicker that close
    to the ball, the run nearest to ``row``, at its largest rise; ``None`` when there is none."""
    k = int(round(KICK_SEARCH_S * tr.fps))
    frames = np.arange(max(0, row - k), min(len(rise), row + k + 1))
    gap = (tr.ball[frames, :2] - tr.pos[frames, kicker]) * metres_per_unit(tr)
    close = np.nan_to_num(np.hypot(gap[:, 0], gap[:, 1]), nan=np.inf) <= CARRY_RADIUS
    ok = frames[close & (np.nan_to_num(rise[frames], nan=-np.inf) >= KICK_RISE)]
    if len(ok) == 0:
        return None
    runs = np.split(ok, np.flatnonzero(np.diff(ok) > 1) + 1)
    run = min(runs, key=lambda r: (min(abs(int(r[0]) - row), abs(int(r[-1]) - row)), int(r[0])))
    return int(run[np.argmax(rise[run])])


def _event_releases(match: str) -> list[tuple[int, int, int, str]]:
    """``(event row, kicker column, attack sign, pass | shot)`` of every pass and shot in the match's event data,
    whatever follows it. Throw-ins are not kicks; an IDSSE sign comes from the kick-off sides."""
    tr = track(match)
    out = []
    if match in td.IDSSE_MATCHES:
        clock = be.idsse_clock(match, tr)
        col, signs = be.column_of(tr), td.idsse_signs(tr)
        for e in be.idsse_events(match, tr, clock):
            kind = "shot" if "ShotAtGoal" in e.tags else "pass" if "Play" in e.tags else None
            if kind is None or "ThrowIn" in e.tags or e.attrs.get("Player") not in col:
                continue
            kicker = col[e.attrs["Player"]]
            sign = signs.get((int(tr.period[e.row]), int(tr.team[kicker])))
            if sign is not None:
                out.append((e.row, kicker, sign, kind))
        return out
    col = {pid: i for i, pid in enumerate(tr.player_ids)}
    for r in td.skillcorner_possessions(match):
        if r["end_type"] not in ("pass", "shot") or r["game_interruption_before"].startswith("throw_in"):
            continue
        if r["player_id"] in col and int(r["frame_end"]) < len(tr.pos):
            sign = 1 if r["attacking_side"] == "left_to_right" else -1
            out.append((int(r["frame_end"]), col[r["player_id"]], sign, r["end_type"]))
    return out


def real_releases(match: str) -> list[Release]:
    """Every real pass and shot of ``match`` (PRD §6.2 Decision moments) at the frame where the ball speed jumps
    with the kicker within ``CARRY_RADIUS`` (``_kick_near``), not at the event time stamp; one per kick frame. Selection reads no outcome: incomplete passes and shots count. Cached under ``RELEASES``."""
    cached = RELEASES / f"{match}.json"
    if cached.exists():
        return [Release(match, *r) for r in json.loads(cached.read_text())]
    tr = track(match)
    rise = ball_rise(tr)
    out, seen = [], set()
    for row, kicker, sign, kind in _event_releases(match):
        kick = _kick_near(tr, rise, row, kicker)
        if kick is not None and kick not in seen:
            seen.add(kick)
            out.append(Release(match, kick, kicker, int(sign), kind))
    out.sort(key=lambda r: r.frame)
    cached.parent.mkdir(parents=True, exist_ok=True)
    tmp = cached.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps([[r.frame, r.kicker, r.sign, r.event] for r in out]) + "\n")
    os.replace(tmp, cached)
    return out


def moments(matches, carries: bool = True) -> list[Moment]:
    """Every real release (``real_releases``: passes and shots, whatever follows them) whose frame ``LEAD_S``
    earlier is in the same period and ``eligible`` (the kicker present, the detection rule met), and (``carries``)
    the ball-carry frames before each such kick that are ``eligible`` too."""
    out = []
    for match in matches:
        tr = track(match)
        for r in real_releases(match):
            f = r.frame - int(round(LEAD_S * tr.fps))
            if f < 0 or tr.period[f] != tr.period[r.frame] or not eligible(tr, f, r.kicker):
                continue
            out.append(Moment(match, int(f), r.kicker, r.sign))
            if carries:
                control = ball_control(tr, r.kicker)
                out += [Moment(match, int(c), r.kicker, r.sign, kind="carry")
                        for c in carry_frames(control, tr.period, r.frame, tr.fps)
                        if eligible(tr, int(c), r.kicker)]  # fmt: skip
    return unique_moments(out)


def unique_moments(found: list[Moment]) -> list[Moment]:
    """One moment per physical scene ``(match, frame)``: two kicks or a kick and a carry frame of another kick can
    fall on one frame, and two labels of one scene would repeat it in the corpus. A kick moment wins over a carry
    frame, else the first one found; the kept moments stay in their found order."""
    best: dict[tuple[str, int], int] = {}
    for i, m in enumerate(found):
        k = (m.match, m.frame)
        if k not in best or (found[best[k]].kind == "carry" and m.kind == "kick"):
            best[k] = i
    return [found[i] for i in sorted(best.values())]


def source_of(match: str) -> str:
    return "idsse" if match in td.IDSSE_MATCHES else "skillcorner"


def moment_counts(found: list[Moment]) -> dict[str, dict[str, int]]:
    """Moments per source and per moment kind."""
    out: dict[str, dict[str, int]] = {}
    for m in found:
        by_kind = out.setdefault(source_of(m.match), {"kick": 0, "carry": 0})
        by_kind[m.kind] += 1
    return out


def scan_velocity(tr: td.Tracking, frame: int, window_s: float = 0.3) -> np.ndarray:
    """Velocities ``(players, 2)`` at ``frame`` as ``Tracking.velocity`` measures them (past ``window_s``, same
    period), but NaN where a player is missing at either end, so a remembered player with no measured scan velocity
    gets the still prior of ``perceive``."""
    k = max(1, round(window_s * tr.fps))
    lo = max(0, frame - k)
    while tr.period[lo] != tr.period[frame]:
        lo += 1
    if lo == frame:
        return np.full(tr.pos.shape[1:], np.nan)
    return (tr.pos[frame] - tr.pos[lo]) * tr.fps / (frame - lo)


def past_frame(m: Moment, frame: Frame) -> int | None:
    """The tracking frame of the passer's last scan behind him (``decision_frame``'s ``past_*_pos``)."""
    if frame.past_att_pos is None:
        return None
    return m.frame - int(round(frame.past_age * track(m.match).fps))


def true_frame(m: Moment) -> Frame:
    """The true state at moment ``m``; the remembered players carry the positions and the velocities of the same
    past scan (NaN where the tracking has none)."""
    query = query_at(m.match, m.frame, m.kicker, m.sign)
    frame = decision_frame(query)
    pf = past_frame(m, frame)
    if pf is not None:
        vel = scan_velocity(query.track, pf) * m.sign
        frame = replace(frame, past_att_vel=vel[query.att_cols], past_def_vel=vel[query.def_cols])
    return frame.mirrored() if m.mirrored else frame


def extrapolated_share(d: Decision) -> float:
    """The share of the prompt's players (the passer and every listed player) whose shown state the provider
    extrapolated (off camera, SkillCorner ``is_detected = false``) at the frame it shows: the decision frame, or the
    scan frame for a remembered player (PRD §6.2: logged per row)."""
    m = d.moment
    tr = track(m.match)
    query = query_at(m.match, m.frame, m.kicker, m.sign)
    pf = past_frame(m, true_frame(m))
    shown = [(m.frame, m.kicker)]
    for p in d.perception.players:
        col = int((query.att_cols if p.team == ATTACKERS else query.def_cols)[p.index])
        shown.append((m.frame if p.age_s == 0 or pf is None else pf, col))
    return sum(not tr.detected[f, c] for f, c in shown) / len(shown)


def prompt_options(perception: Perception, ids: dict[str, SeenPlayer], options: list[Option], who: list[int]
                   ) -> list[PromptOption]:  # fmt: skip
    """Each option's target word: ``T<k>`` at a listed teammate (his position clipped into the pitch), ``ahead:T<k>``
    into his printed run (``options.leads``), ``space:box`` or ``goal``. Row ``r`` of the perceived scene's attackers
    is the passer (0) or the ``r``-th listed teammate."""
    mates = [p for p in perception.players if p.team == ATTACKERS]
    name_of = {id(p): n for n, p in ids.items()}
    out = []
    for opt, w in zip(options, who, strict=True):
        if w == SHOT:
            out.append(PromptOption("goal", None, opt.ball_type))
        elif w == SPACE:
            out.append(PromptOption("space:box", opt.aim, opt.ball_type))
        else:
            mate = mates[w - 1]
            name = name_of[id(mate)]
            if opt.aim == pass_option(np.zeros(2), np.array([mate.x, mate.y])).aim:
                out.append(PromptOption(name, opt.aim, opt.ball_type))  # at him, clipped into the pitch
            elif leads(opt.aim, (mate.x, mate.y), (mate.vx, mate.vy)) and not perception.speeds_hidden:
                out.append(PromptOption(f"ahead:{name}", opt.aim, opt.ball_type))
            else:
                raise ValueError(f"option {opt} is neither at {name} nor ahead of his printed run")
    return out


def balance_class(keys: list[KeyLabel]) -> str:
    """``trap`` (the best option is in the riskier half by ``P`` and beats the best safer-half option by
    ``TRAP_MARGIN`` of the EV range), ``safe`` (the best is the safest or second-safest and beats the best riskier
    option by the same margin), else ``neither``."""
    p = np.array([k.p for k in keys])
    ev = np.array([k.ev for k in keys])
    order = np.argsort(p, kind="stable")  # riskiest first
    risky, safe = order[: len(keys) // 2], order[len(keys) // 2 :]
    best = int(np.argmax(ev))
    margin = TRAP_MARGIN * (ev.max() - ev.min())
    if best in risky and ev[best] - ev[safe].max() >= margin:
        return "trap"
    if best in order[-2:] and len(risky) and ev[best] - ev[risky].max() >= margin:
        return "safe"
    return "neither"


def band_of(g: float) -> str:
    return next(name for name, lo in BANDS if g >= lo)


def label(m: Moment, seed: int, consts: PerceptionConstants, offside: bool | None = None) -> Decision | None:
    """Label one moment; ``None`` when it has fewer than 2 options. ``offside=None`` draws the rule (15% none)."""
    return label_frame(m, true_frame(m), seed, consts, offside)


def label_frame(m: Moment, frame: Frame, seed: int, consts: PerceptionConstants, offside: bool | None = None,
                fixed: tuple[list[Option], list[PromptOption]] | None = None) -> Decision | None:  # fmt: skip
    """``label`` of a given true ``frame`` at moment ``m`` (counterfactual twins and the hidden-fact sweep).
    ``fixed`` gives the options and their prompt lines instead of sampling them (a twin with a moved receiver keeps
    its base's options, PRD §6.2)."""
    rng = np.random.default_rng(seed)
    rule = rng.random()  # drawn even when ``offside`` is given, so a rule toggle keeps every other draw
    if offside is None:
        offside = bool(rule >= NO_OFFSIDE_SHARE)
    perception = perceive(frame, rng, consts)
    ids = assign_ids(perception, rng)
    scene = perceived_scene(perception, offside)
    # The prompt shows the options in a uniform random order (seeded by the match and frame, shared with Check 8), so
    # no slot (the shot first, the nearest pass next) tells the answer; the option IDs 1..K follow this order.
    if fixed is None:
        options, who = decision_options(scene, m.match, m.frame)
        if len(options) < 2:
            return None
        shown = prompt_options(perception, ids, options, who)
    else:
        options, shown = fixed
    engine = label_engine()
    keys = answer_key(perception, options, engine, rng, consts, offside)
    tags = option_tags(perception, ids, options, keys, engine, offside)
    g, g_min = decision_gap(keys, consts.antithetic, SE_MULT)
    return Decision(m, perception, ids, shown, options, keys, tags, offside, g, g_min, balance_class(keys), band_of(g))


# ``OUTSIDE_STATED_DISC``: a printed uncertainty disc misses the tracked state (``Perception.disc_misses``).
FILTERS = ("fewer_than_2_options", OUTSIDE_STATED_DISC, "infeasible_option", "g_below_g_min", "class_neither",
           "engine_answer_not_exact")  # fmt: skip
TAG_C_SIGN = "tag_c_sign_mismatch"  # a downside tag disagrees with the sign of the printed C (``tag_c_sign_ok``)
VERIFIER = "verifier_disagreement"  # the written row fails tag_verifier.verify_written (``_job``)
MOMENT_FILTERS = (*FILTERS, TAG_C_SIGN, VERIFIER)


def tag_c_sign_ok(d: Decision) -> bool:
    """Every option's downside tag agrees with the sign of its printed ``c`` (one decimal): ``net_pos`` (a failed
    shot still gains, ``C < 0``) needs a printed ``c`` below 0, and a shot tagged ``loss`` needs one of 0 or more.
    The tag reads ``C`` of the displayed scene, the printed ``c`` is the mean over the hidden samples, so the two
    can disagree; such a row would teach a tag its own numbers contradict."""
    for k, t in zip(d.keys, d.tags, strict=True):
        c = Fraction(f"{k.c:.1f}")
        if (t.downside == "net_pos" and c >= 0) or (k.is_shot and t.downside == "loss" and c < 0):
            return False
    return True


BALANCE_CAP = "balance_cap"


def drop_reason(d: Decision | None) -> str | None:
    """The first generator filter (``FILTERS``, then ``TAG_C_SIGN``) that drops ``d``, or ``None`` when ``d`` passes them all:
    at least 2 options, every option playable in every hidden-state sample, ``g >= g_min``, a trap or a safe case, and an engine answer whose printed numbers choose the
    true best option."""
    if d is None:
        return FILTERS[0]
    if d.perception.disc_misses:
        return OUTSIDE_STATED_DISC
    if not all(k.feasible for k in d.keys):
        return "infeasible_option"
    if d.g < d.g_min:
        return "g_below_g_min"
    if d.kind == "neither":
        return "class_neither"
    if not engine_answer_is_exact(d.truth()):
        return "engine_answer_not_exact"
    if not tag_c_sign_ok(d):
        return TAG_C_SIGN
    return None


def keep(d: Decision | None) -> bool:
    """``d`` passes every generator filter (``drop_reason``)."""
    return drop_reason(d) is None


def drop_counts(reasons: list[str | None], balance_dropped: int = 0, rows: int | None = None,
                row_drops: dict[str, int] | None = None) -> dict[str, dict]:  # fmt: skip
    """The drops of each filter, each labelled with its unit and its share of the total of that unit.

    The generator filters (``FILTERS``, ``TAG_C_SIGN``, then ``VERIFIER``) drop moments: one entry of ``reasons`` per labelled moment (``None`` = passed
    every filter), each moment counted at its first failing filter, the share over ``len(reasons)``. The balance cap
    and the ``row_drops`` filters drop rows (a counterfactual pair is two rows of one moment): their share is over the
    ``rows`` written before those filters (``None`` when ``rows`` is not given)."""
    n = max(1, len(reasons))
    out: dict[str, dict] = {f: {"unit": "moment", "count": c, "share": c / n}
                            for f in MOMENT_FILTERS for c in [sum(r == f for r in reasons)]}  # fmt: skip
    for f, c in {BALANCE_CAP: balance_dropped, **(row_drops or {})}.items():
        out[f] = {"unit": "row", "count": c, "share": None if rows is None else c / max(1, rows)}
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Counterfactual intervention pairs (PRD §6.2)
# ---------------------------------------------------------------------------------------------------------------------

PAIR_ATTEMPT_SHARE = 0.09  # kept base rows that try a counterfactual twin (DEFAULT: about 15% of rows in pairs)
BLOCKER_SHIFT_M = 3.0  # (DEFAULT)
OFFSIDE_SHIFT_M = 4.0  # clears the 3.0 m tolerance (DEFAULT)
# Size ladders searched per base for a twin that flips the best option, smallest first (PRD §6.2: ~3 m and ~4 m are
# DEFAULTs; at least 50% of pairs flip). The closing speed stays doubled or halved, as PRD §6.2 states.
BLOCKER_LADDER_M = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
RECEIVER_LADDER_M = (4.0, 6.0, 8.0)
SCREEN_SAMPLES = 8  # answer-key samples (4 antithetic pairs) of the cheap screen of each candidate twin
SCREEN_TRIES = 24  # screened candidates per base
CONFIRM_TRIES = 3  # full relabellings of screened flips per base
CLOSING_FACTORS = (2.0, 0.5)
MIN_CLOSING_SPEED = 0.5  # m/s: a slower closing speed is not doubled or halved
MIN_EV_CHANGE = 1e-3  # a twin whose labels do not move teaches nothing
INTERVENTIONS = ("blocker_shift", "closing_speed", "offside_line_shift", "offside_toggle")
GOAL_CENTRE = (105.0, 34.0)


# (new true frame, offside rule, moved player or None, the twin keeps the base's options, the change's size relative
# to its DEFAULT: 1.0 for the DEFAULT shift, the speed factor and the toggle)
Change = tuple[Frame, bool, "tuple[str, int] | None", bool, float]


@dataclass(frozen=True)
class Twin:
    """A counterfactual twin of a base decision: one physical change of the true frame, relabelled."""

    decision: Decision
    intervention: str
    player: tuple[str, int] | None  # the moved player (team, true index), None for the rule toggle
    flips: bool  # the engine's best option changes
    size: float = 1.0  # the change over its DEFAULT size (``Change``)


def _lane(d: Decision, j: int) -> tuple[np.ndarray, np.ndarray]:
    """Ball origin and aim of option ``j`` (the goal centre for a shot)."""
    you = d.perception.you
    aim = d.options[j].aim
    return np.array([you.x, you.y]), np.array(GOAL_CENTRE if aim is None else aim, float)


def _off_lane(point: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The vector from the nearest point of segment ``a``-``b`` to ``point``."""
    ab = b - a
    t = float(np.clip((point - a) @ ab / max(ab @ ab, 1e-9), 0.0, 1.0))
    return point - (a + t * ab)


def _seen_defenders(d: Decision) -> list:
    """Currently seen opponents (focus or peripheral; a remembered one shows his scan, not his true state)."""
    return [p for p in d.perception.players if p.team == DEFENDERS and p.age_s == 0]


def _move_defender(frame: Frame, i: int, pos=None, vel=None) -> Frame:
    def_pos, def_vel = frame.def_pos.copy(), frame.def_vel.copy()
    if pos is not None:
        def_pos[i] = np.clip(pos, 0.5, (104.5, 67.5))
    if vel is not None:
        def_vel[i] = vel
    return replace(frame, def_pos=def_pos, def_vel=def_vel)


def _move_attacker(frame: Frame, i: int, pos) -> Frame:
    att_pos = frame.att_pos.copy()
    att_pos[i] = np.clip(pos, 0.5, (104.5, 67.5))
    return replace(frame, att_pos=att_pos)


def _receivers(d: Decision) -> list[SeenPlayer]:
    """The listed teammates the options aim at (``T<k>`` or ``ahead:T<k>``), the best option's first."""
    order = np.argsort([-k.ev for k in d.keys], kind="stable")
    out = []
    for j in order:
        name = d.prompt_options[int(j)].target.removeprefix("ahead:")
        p = d.ids.get(name)
        if p is not None and p.team == ATTACKERS and all(p is not q for q in out):
            out.append(p)
    return out


def _lane_defender(d: Decision, j: int, into: bool):
    """The currently seen defender to move for option ``j``: its obstacle (moved out of the lane), or the nearest
    other seen defender (moved into it). Returns the defender and the vector from the lane to him, or ``None``."""
    a, b = _lane(d, j)
    defenders = [p for p in d.perception.players if p.team == DEFENDERS]
    row = d.tags[j].blocker
    blocker = None if row is None else defenders[row]
    if not into:
        if blocker is None or blocker.age_s > 0:
            return None
        return blocker, _off_lane(np.array([blocker.x, blocker.y]), a, b)
    seen = [p for p in _seen_defenders(d) if p is not blocker]
    if not seen:
        return None
    gaps = [_off_lane(np.array([p.x, p.y]), a, b) for p in seen]
    k = int(np.argmin([np.hypot(*g) for g in gaps]))
    return seen[k], gaps[k]


def _lane_plan(d: Decision, rng: np.random.Generator) -> list[tuple[int, bool]]:
    """(option, into) in the order to try: first the changes most likely to flip the choice (a defender into the
    best option's lane, the runner-up's obstacle out of its lane), then the rest in a random order."""
    order = list(np.argsort([-k.ev for k in d.keys]))
    first = [(int(order[0]), True), (int(order[1]), False)]
    rest = [(int(j), bool(x)) for j in rng.permutation(len(d.options)) for x in (False, True)]
    return first + [r for r in rest if r not in first]


def interventions(d: Decision, frame: Frame, kind: str, rng: np.random.Generator) -> Iterator[Change]:
    """The single-variable interventions of one ``kind`` on the true ``frame`` of decision ``d``, most promising
    player first and, per player, the smallest change first: each is the new frame, the offside rule, the moved
    player (none for the toggle), whether the twin keeps the base's options, and the size over its DEFAULT.
    ``blocker_shift`` moves an option's obstacle defender out of its lane, or the nearest other defender into it (no
    farther than onto the lane), by each step of ``BLOCKER_LADDER_M``; ``closing_speed`` doubles (into) or halves
    (out) such a defender's closing speed towards the lane; ``offside_line_shift`` moves a receiver (a teammate an
    option aims at) along x by each step of ``RECEIVER_LADDER_M`` that takes him across the offside line and its
    tolerance (back when he is offside, else forward), keeping the base's options (PRD §6.2); ``offside_toggle``
    switches the rule on a frame with an offside receiver."""
    if kind in ("blocker_shift", "closing_speed"):
        if kind == "closing_speed" and d.perception.speeds_hidden:
            return  # the prompt shows no speed, so a speed change is not a shown fact
        for j, into in _lane_plan(d, rng):
            found = _lane_defender(d, j, into)
            if found is None:
                continue
            player, gap = found
            dist = float(np.hypot(*gap))
            if dist < 1e-6:
                continue
            normal = gap / dist  # from the lane to the defender
            i = player.index
            if kind == "blocker_shift":
                done = set()
                for size in BLOCKER_LADDER_M:
                    step = -min(size, dist) if into else size
                    if abs(step) < 0.5 or round(step, 3) in done:
                        continue
                    done.add(round(step, 3))
                    yield (_move_defender(frame, i, pos=frame.def_pos[i] + step * normal), d.offside, (DEFENDERS, i),
                           False, abs(step) / BLOCKER_SHIFT_M)  # fmt: skip
                continue
            vel = frame.def_vel[i]
            closing = -float(vel @ normal)
            if closing < MIN_CLOSING_SPEED:
                continue
            factor = CLOSING_FACTORS[0] if into else CLOSING_FACTORS[1]
            new_vel = vel - (factor - 1) * closing * normal
            yield _move_defender(frame, i, vel=new_vel), d.offside, (DEFENDERS, i), False, 1.0
        return
    scene = perceived_scene(d.perception, True)
    tolerance = label_engine().consts.offside_tolerance
    offside_now = offside_mask(scene, tolerance)
    mates = [p for p in d.perception.players if p.team == ATTACKERS]
    receivers = _receivers(d)
    if kind == "offside_toggle":
        if any(offside_now[1 + mates.index(p)] for p in receivers):
            yield frame, not d.offside, None, False, 1.0
        return
    if kind == "offside_line_shift":
        if not d.offside:
            return
        for p in receivers:
            if p.age_s > 0:
                continue  # a remembered receiver shows his scan, not where he is
            row = 1 + mates.index(p)
            for size in RECEIVER_LADDER_M:
                step = -size if offside_now[row] else size
                pos = scene.attackers.pos.copy()
                pos[row, 0] += step
                moved = replace(scene, attackers=replace(scene.attackers, pos=pos))
                if offside_mask(moved, tolerance)[row] == offside_now[row]:
                    continue  # the shift must cross the line and its tolerance
                yield (_move_attacker(frame, p.index, frame.att_pos[p.index] + np.array([step, 0.0])), True,
                       (ATTACKERS, p.index), True, size / OFFSIDE_SHIFT_M)  # fmt: skip
        return
    raise ValueError(f"unknown intervention {kind!r}")


POSITION_FIELDS, SPEED_FIELDS = ("x", "y"), ("vx", "vy")


def only_shown_change(base: Decision, twin: Decision, player: tuple | None) -> bool:
    """The twin shows the same options and the same players under the same IDs, and its prompt differs from the base
    only in the rule line (the toggle, ``player`` None) or only in the moved player's shown position or only in his
    shown velocity: his uncertainty columns, his zone and his other values stay as they were."""
    if twin.prompt_options != base.prompt_options:
        return False
    a, b = base.perception, twin.perception
    if (a.you, a.view_deg, a.speeds_hidden) != (b.you, b.view_deg, b.speeds_hidden) or len(a.players) != len(
        b.players
    ):
        return False
    if [(p.team, p.index) for p in a.players] != [(q.team, q.index) for q in b.players]:
        return False
    if {n: (p.team, p.index) for n, p in base.ids.items()} != {n: (p.team, p.index) for n, p in twin.ids.items()}:
        return False
    changed = [(p, q) for p, q in zip(a.players, b.players, strict=True) if p != q]
    if player is None:
        return not changed and twin.offside != base.offside
    if [(p.team, p.index) for p, _ in changed] != [player] or twin.offside != base.offside:
        return False
    p, q = changed[0]
    moved = {
        f for f in ("x", "y", "vx", "vy", "pos_err", "vel_err", "age_s", "is_gk") if getattr(p, f) != getattr(q, f)
    }
    return p.age_s == 0 and (moved <= set(POSITION_FIELDS) or moved <= set(SPEED_FIELDS))


def _best(d: Decision) -> int:
    return int(np.argmax([k.ev for k in d.keys]))


def counterfactual(d: Decision, seed: int, consts: PerceptionConstants, rng: np.random.Generator) -> Twin | None:
    """A kept twin of the kept base ``d``, searched for one that flips the engine's best option (PRD §6.2: at least
    half the pairs flip).

    Screen: the candidates (``interventions``: kinds in a random order, players most promising first, sizes smallest
    first; at most ``SCREEN_TRIES``) are labelled cheaply (``SCREEN_SAMPLES`` answer-key samples, the same seed, so
    the same perception and IDs); a candidate must change only the shown facts. Confirm: the screened flips, smallest
    size first (ties in screen order), are relabelled at the corpus setting (at most ``CONFIRM_TRIES``); the first
    that passes every filter, moves some label and flips wins. Without a confirmed flip, the smallest valid non-flip
    (confirmed among the screened non-flips) is the twin. All draws come from ``seed`` and ``rng``."""
    frame = true_frame(d.moment)
    best = _best(d)
    screen = replace(consts, key_samples=SCREEN_SAMPLES, antithetic=True)
    flips, still = [], []
    n = 0
    for kind in rng.permutation(INTERVENTIONS):
        for change in interventions(d, frame, str(kind), rng):
            if n >= SCREEN_TRIES:
                break
            n += 1
            new_frame, offside, player, keep_options, size = change
            fixed = (d.options, d.prompt_options) if keep_options else None
            cheap = label_frame(d.moment, new_frame, seed, screen, offside, fixed)
            if cheap is None or not only_shown_change(d, cheap, player):
                continue
            (flips if _best(cheap) != best else still).append((size, n, str(kind), change))
    for pool, want_flip in ((sorted(flips, key=lambda c: c[:2]), True), (sorted(still, key=lambda c: c[:2]), False)):
        for size, _, kind, (new_frame, offside, player, keep_options, _) in pool[:CONFIRM_TRIES]:
            fixed = (d.options, d.prompt_options) if keep_options else None
            twin = label_frame(d.moment, new_frame, seed, consts, offside, fixed)
            if twin is None or not only_shown_change(d, twin, player) or not keep(twin):
                continue
            if max(abs(x.ev - y.ev) for x, y in zip(d.keys, twin.keys, strict=True)) < MIN_EV_CHANGE:
                continue  # the change reaches no label (an offside teammate no option aims at)
            out = Twin(twin, kind, player, _best(twin) != best, size)
            if out.flips or not want_flip:
                return out
    return None


HIDDEN_SHARE = 0.15  # rows with hidden speeds (PerceptionConstants.hidden_speed_share)


def _cell_score(cell: tuple[bool, bool], kept: dict[tuple[bool, bool], int]) -> float:
    """How much dropping a row of ``cell`` (hidden speeds, no offside) moves the kept shares towards 15% and 15%."""
    n = max(1, sum(kept.values()))
    hidden = sum(c for (h, _), c in kept.items() if h) / n
    no_off = sum(c for (_, o), c in kept.items() if o) / n
    return (hidden - HIDDEN_SHARE if cell[0] else HIDDEN_SHARE - hidden) + (
        no_off - NO_OFFSIDE_SHARE if cell[1] else NO_OFFSIDE_SHARE - no_off
    )


def balance(rows: list[dict]) -> tuple[list[dict], int]:
    """The corpus writer's balance cap (PRD §6.2 Balance, §6.4 "Same balance in every band"): drop rows until every
    difficulty band holds exactly as many traps as safe cases, so the corpus is 50/50 overall too.

    A counterfactual pair (rows sharing ``pair_id``) is kept or dropped whole; every other row is a single. First the
    pairs: starting from all of them, drop the pair whose loss most raises the rows the corpus keeps (or, while the
    kept pairs cannot be balanced by dropping singles, most lowers that shortfall), until no drop helps. Then, per
    band, drop singles of the larger class, each time from the (hidden speeds, no offside) cell most over its 15%
    share in that band. Every tie goes to the later row in input order, so the result depends on the rows and their
    order only (not on the hash seed of the process). Returns the kept rows in input order and the number dropped."""
    bands = [b for b, _ in BANDS]
    units: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        units.setdefault(r.get("pair_id") or r["id"], []).append(i)
    pairs = [k for k, idx in units.items() if len(idx) > 1]
    single = {b: {"trap": [], "safe": []} for b in bands}
    for idx in units.values():
        if len(idx) == 1:
            single[rows[idx[0]]["band"]][rows[idx[0]]["kind"]].append(idx[0])
    contrib = {k: [(rows[i]["band"], rows[i]["kind"]) for i in units[k]] for k in pairs}
    in_pairs = {(b, c): 0 for b in bands for c in ("trap", "safe")}
    for k in pairs:
        for bc in contrib[k]:
            in_pairs[bc] += 1

    def score(counts: dict) -> tuple[int, int]:
        """(minus the shortfall the singles cannot fix, the rows kept) for the pair rows ``counts``."""
        short = kept = 0
        for b in bands:
            t, s = counts[b, "trap"] + len(single[b]["trap"]), counts[b, "safe"] + len(single[b]["safe"])
            short += max(0, counts[b, "trap"] - s) + max(0, counts[b, "safe"] - t)
            kept += 2 * min(t, s)
        return -short, kept

    def without(counts: dict, k: str) -> dict:
        out = dict(counts)
        for bc in contrib[k]:
            out[bc] -= 1
        return out

    kept_pairs = list(pairs)
    while kept_pairs:
        now = score(in_pairs)
        options = [(score(without(in_pairs, k)), j) for j, k in enumerate(kept_pairs)]
        best, j = max(options)  # ties: the later pair
        if best <= now and now[0] == 0:
            break
        in_pairs = without(in_pairs, kept_pairs.pop(j))
    alive = {i for k in kept_pairs for i in units[k]}
    for b in bands:
        cells = {(h, o): 0 for h in (False, True) for o in (False, True)}
        for i in [*alive, *single[b]["trap"], *single[b]["safe"]]:
            if rows[i]["band"] == b:
                cells[bool(rows[i]["speeds_hidden"]), not rows[i]["offside"]] += 1
        t, s = in_pairs[b, "trap"], in_pairs[b, "safe"]
        n_keep = min(t + len(single[b]["trap"]), s + len(single[b]["safe"]))
        for cls, n_pairs in (("trap", t), ("safe", s)):
            left = list(single[b][cls])
            for _ in range(n_pairs + len(left) - n_keep):
                by_cell = {}
                for pos, i in enumerate(left):
                    by_cell[bool(rows[i]["speeds_hidden"]), not rows[i]["offside"]] = pos  # the last row of each cell
                cell = max(sorted(by_cell), key=lambda c: _cell_score(c, cells))
                cells[cell] -= 1
                left.pop(by_cell[cell])
            alive.update(left)
    kept = sorted(alive)
    return [rows[i] for i in kept], len(rows) - len(kept)


def balance_report(rows: list[dict]) -> dict:
    """Traps, safe cases and the hidden-speed and no-offside shares, per band and overall."""

    def summary(part: list[dict]) -> dict:
        n = max(1, len(part))
        return {"rows": len(part), "trap": sum(r["kind"] == "trap" for r in part),
                "safe": sum(r["kind"] == "safe" for r in part),
                "hidden_speed_share": sum(r["speeds_hidden"] for r in part) / n,
                "no_offside_share": sum(not r["offside"] for r in part) / n}  # fmt: skip

    return {"all": summary(rows)} | {b: summary([r for r in rows if r["band"] == b]) for b, _ in BANDS}


def render_row(d: Decision, layout: str, seed: int) -> dict:
    """One SFT row: system prompt, prompt in ``layout``, the engine answer as target, and the labels."""
    prompt = render_layout(d.perception, d.prompt_options, d.ids, layout, d.offside, np.random.default_rng(seed))
    return {
        "id": f"{d.moment.key}:{seed}",
        "group": f"{d.moment.match}:{d.moment.frame}",
        "match": d.moment.match,
        "frame": d.moment.frame,
        "mirrored": d.moment.mirrored,
        "moment_kind": d.moment.kind,
        "layout": layout,
        "offside": d.offside,
        "speeds_hidden": d.perception.speeds_hidden,
        "extrapolated_share": extrapolated_share(d),
        "kind": d.kind,
        "band": d.band,
        "g": d.g,
        "g_min": d.g_min,
        "system": SYSTEM_PROMPT,
        "prompt": prompt,
        "target": engine_answer(d.truth()),
        "truth": [asdict(t) for t in d.truth()],
        "listed_ids": sorted(d.ids),
    }


# ---------------------------------------------------------------------------------------------------------------------
# Gate 1b balance fallback: re-sampled option sets (PRD §6.2 Balance, §8 Gate 1b "Re-sample options")
# ---------------------------------------------------------------------------------------------------------------------

RESAMPLES = 8  # re-sampled option sets written per kept single row (DEFAULT)
RESAMPLE_DRAWS = 64  # option sets drawn per kept single row, to pick the written ones from (DEFAULT)
RULE_BALANCE = "rule_balance"  # rows dropped by the Gate 1b fallback when no re-sampled option set fixes a rule


def resampled_decisions(d: Decision, seed: int, consts: PerceptionConstants, n: int = RESAMPLES
                        ) -> list[tuple[int, Decision]]:  # fmt: skip
    """Up to ``n`` variants of decision ``d`` with another option set drawn from the same candidate pool
    (``options.candidate_options`` on the perceived scene): the same option count, the shot kept when the pool has
    it, a uniform random draw of the other options and a uniform random order, seeded by ``(seed, 13, a)`` for the
    ``a``-th variant (1-based). The perception, the IDs, the rule and the hidden states stay those of ``d``: the extra
    pool options are labelled on the hidden states ``d`` drew (the rng replayed to the state ``label_frame`` hands to
    ``answer_key``). An option's label does not depend on the other options of its set, so every variant's labels
    are the labels the engine gives that option set. ``g``, ``g_min``, the class and the band are those of the new
    set. The filters are not applied here. Variants with ``d``'s option set (in any order) are left out."""
    pool, who = candidate_options(perceived_scene(d.perception, d.offside))
    primary = [pool.index(o) for o in d.options]
    extra = [i for i in range(len(pool)) if i not in primary]
    if not extra or n <= 0:
        return []
    rng = np.random.default_rng(seed)
    rng.random()
    perceive(true_frame(d.moment), rng, consts)
    assign_ids(d.perception, rng)
    engine = label_engine()
    opts = [pool[i] for i in extra]
    keys = dict(zip(primary, d.keys, strict=True)) | dict(
        zip(extra, answer_key(d.perception, opts, engine, rng, consts, d.offside), strict=True))
    tags = dict(zip(primary, d.tags, strict=True)) | dict(
        zip(extra, option_tags(d.perception, d.ids, opts, None, engine, d.offside), strict=True))
    shown = prompt_options(d.perception, d.ids, pool, who)
    must = [i for i in range(len(pool)) if who[i] == SHOT]
    rest = [i for i in range(len(pool)) if who[i] != SHOT]
    k = len(d.options)
    seen = {frozenset(primary)}
    out = []
    for a in range(1, n + 1):
        r = np.random.default_rng([seed, 13, a])
        pick = must + [rest[int(i)] for i in r.choice(len(rest), k - len(must), replace=False)]
        if frozenset(pick) in seen:
            continue
        seen.add(frozenset(pick))
        pick = [pick[int(i)] for i in r.permutation(k)]
        ks = [keys[i] for i in pick]
        g, g_min = decision_gap(ks, consts.antithetic, SE_MULT)
        out.append((a, replace(d, prompt_options=[shown[i] for i in pick], options=[pool[i] for i in pick], keys=ks,
                               tags=[tags[i] for i in pick], g=g, g_min=g_min, kind=balance_class(ks),
                               band=band_of(g))))  # fmt: skip
    return out


def rule_wins(d: Decision) -> int:
    """How many simple and position rules (``shortcut_rules.RULES``) pick the best option of ``d``."""
    picks = shortcut_rules.rule_picks([k.p for k in d.keys], [o.aim for o in d.options], [k.is_shot for k in d.keys])
    best = int(np.argmax([k.ev for k in d.keys]))
    return sum(picks[r] == best for r in shortcut_rules.RULES)


def resampled_rows(d: Decision, layout: str, seed: int, consts: PerceptionConstants, n: int = RESAMPLES,
                   draws: int = RESAMPLE_DRAWS) -> list[dict]:  # fmt: skip
    """Up to ``n`` written rows of ``resampled_decisions`` (``draws`` drawn) that pass every generator filter, keep
    ``d``'s class and band (so the corpus balance can swap them in without moving a band's 50/50 or its quotas) and
    pass the verifier. The pick is non-directional, so the merge can move a rule up as well as down: in turn, the
    variant where the fewest rules pick the best option (``rule_wins``) and the variant where the most do, among
    equals the earlier draw. ``d``'s own row stays a candidate at merge. Each row is marked with its
    ``options_variant``; the rows share the row id of ``d``'s row, and the corpus writes at most one of them."""
    fit = sorted(((rule_wins(v), a, v) for a, v in resampled_decisions(d, seed, consts, draws)
                  if v.kind == d.kind and v.band == d.band and drop_reason(v) is None), key=lambda x: x[:2])  # fmt: skip
    most = sorted(fit, key=lambda x: (-x[0], x[1]))
    order, seen = [], set()
    for pair in zip(fit, most, strict=True):
        for x in pair:
            if x[1] not in seen:
                seen.add(x[1])
                order.append(x)
    out = []
    for _, a, v in order:
        if len(out) >= n:
            break
        row = render_row(v, layout, seed)
        if tag_verifier.verify_written(row["prompt"], row["target"]):
            continue
        out.append(row | {"options_variant": a})
    return out


def _rule_vectors(rows: list[dict], scopes=shortcut_rules.GATED_SCOPES, rules=shortcut_rules.RULES
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:  # fmt: skip
    """Per row: its contribution to every (scope, rule) total of the two-sided measures (the SportD skill, then the
    choice credit above uniform of ``tests/cpu/test_reward_hacks.py``), of top-1 (0 for the credit cells), and of the
    count. A rule far below uniform is as exploitable ("never X") as one far above, so both sides count."""
    cells = [(s, r) for s in scopes for r in rules]
    skill = np.zeros((len(rows), 2 * len(cells)))
    top1 = np.zeros((len(rows), 2 * len(cells)))
    count = np.zeros((len(rows), 2 * len(cells)))
    n = len(cells)
    for j, row in enumerate(rows):
        o = shortcut_rules.row_rules(row)
        for c, (s, r) in enumerate(cells):
            if s in o.scopes and o.skill[r] is not None:
                skill[j, c], top1[j, c], count[j, c] = o.skill[r], float(o.top1[r]), 1.0
                skill[j, n + c], count[j, n + c] = o.credit[r], 1.0
    return skill, top1, count


def _excess(skill, top1, count, tol: float, cap: float) -> np.ndarray:
    """The rows by which the totals miss the limits (last axis: the (scope, rule) cells), summed over the cells."""
    return (np.maximum(0.0, np.abs(skill) - tol * count) + np.maximum(0.0, top1 - cap * count)).sum(axis=-1)


def rule_balance(rows: list[dict], variants: dict[str, list[dict]] | None = None, tol: float = 0.045,
                 cap: float = 0.24, rules=shortcut_rules.RULES) -> tuple[list[dict], dict]:  # fmt: skip
    """The Gate 1b fallback (PRD §8): bring every simple rule and position rule within the limits of
    ``shortcut_rules`` (``tol`` and ``cap``: the PRD's 0.05 and 25% less a small margin) on the corpus, the pass-only
    decisions and each band, by changing only which option set a decision shows and which rows the corpus keeps.

    1. Re-sample: a single row (no counterfactual pair) may swap to one of its ``variants`` (``resampled_rows``) of the
       same class and band, so the 50/50 balance per band, the hidden-speed and no-offside cells and the option-count
       distribution stay as they were. Each step takes the swap that most lowers the total excess (``_excess``, in
       rows); ties go to the earlier row and variant. It stops when no swap lowers it.
    2. Select rows: while the excess stays above 0, drop the single row whose loss lowers it most, with the single row
       of the other class in the same band whose loss then lowers it most (or raises it least), so every band keeps
       as many traps as safe cases. It stops when no such pair lowers the excess.

    Deterministic: the result depends on the rows, their order and their variants only. Labels are never changed.
    Returns the rows in input order and a report (before and after tables, swaps, drops, remaining failures)."""
    variants = variants or {}
    before = shortcut_rules.report(rows)
    single = [r.get("pair_id") is None for r in rows]
    cand = [(j, None) for j in range(len(rows))]  # (row, variant index); None is the row as written
    for j, r in enumerate(rows):
        if single[j]:
            cand += [(j, v) for v, alt in enumerate(variants.get(r["id"], []))
                     if alt["kind"] == r["kind"] and alt["band"] == r["band"]]  # fmt: skip
    rows_of = [rows[j] if v is None else variants[rows[j]["id"]][v] for j, v in cand]
    sk, t1, cn = _rule_vectors(rows_of, rules=rules)
    owner = np.array([j for j, _ in cand])
    cur = np.arange(len(rows))  # the candidate each row shows (its own row first)
    total_s, total_t, total_n = sk[cur].sum(0), t1[cur].sum(0), cn[cur].sum(0)
    swaps = 0
    alt_idx = np.arange(len(rows), len(cand))
    while len(alt_idx):
        now = _excess(total_s, total_t, total_n, tol, cap)
        if now <= 1e-9:
            break
        ds = sk[alt_idx] - sk[cur[owner[alt_idx]]]
        dt = t1[alt_idx] - t1[cur[owner[alt_idx]]]
        new = _excess(total_s + ds, total_t + dt, total_n, tol, cap)
        new[cur[owner[alt_idx]] == alt_idx] = np.inf
        b = int(np.argmin(new))
        if new[b] >= now - 1e-9:
            break
        c = int(alt_idx[b])
        total_s, total_t = total_s + ds[b], total_t + dt[b]
        # swapping back to the written row is a candidate too
        back = owner[c]
        alt_idx = np.append(alt_idx, back) if back not in alt_idx and cur[back] == back else alt_idx
        cur[back] = c
        swaps += 1
    alive = np.ones(len(rows), bool)
    drops = 0
    kinds = np.array([r["kind"] for r in rows])
    bands = np.array([r["band"] for r in rows])
    singles = np.array(single)
    while True:
        now = _excess(total_s, total_t, total_n, tol, cap)
        if now <= 1e-9:
            break
        idx = np.flatnonzero(alive & singles)
        if len(idx) < 2:
            break
        c = cur[idx]
        first = _excess(total_s - sk[c], total_t - t1[c], total_n - cn[c], tol, cap)
        best = None
        for pos in np.argsort(first, kind="stable")[:5]:  # the 5 best first drops, each with its best partner
            j = idx[pos]
            mates = idx[(kinds[idx] != kinds[j]) & (bands[idx] == bands[j])]
            if not len(mates):
                continue
            cj, cm = cur[j], cur[mates]
            pair = _excess(total_s - sk[cj] - sk[cm], total_t - t1[cj] - t1[cm], total_n - cn[cj] - cn[cm], tol, cap)
            m = int(np.argmin(pair))
            if best is None or pair[m] < best[0] - 1e-12:
                best = (float(pair[m]), j, int(mates[m]))
        if best is None or best[0] >= now - 1e-9:
            break
        for j in best[1:]:
            alive[j] = False
            total_s, total_t, total_n = total_s - sk[cur[j]], total_t - t1[cur[j]], total_n - cn[cur[j]]
        drops += 2
    out = [rows_of[cur[j]] for j in range(len(rows)) if alive[j]]
    after = shortcut_rules.report(out)
    info = {
        "rows_in": len(rows),
        "rows_with_variants": sum(bool(variants.get(r["id"])) for r in rows),
        "swaps": int(sum(cur[j] != j for j in range(len(rows)) if alive[j])),
        "swap_steps": swaps,
        "dropped": drops,
        "rows_out": len(out),
        "before": before,
        "after": after,
        "failures_before": shortcut_rules.failures(before),
        "failures_after": shortcut_rules.failures(after),
    }
    return out, info


def _job(args) -> dict:
    """Label one moment and render its rows. Every written row passes ``tag_verifier.verify_written`` (an independent
    second calculation from the printed prompt and target): a base row that disagrees drops the moment
    (``verifier_disagreement``), a twin row that disagrees is no twin."""
    m, seed, consts = args
    start = time.perf_counter()
    d = label(m, seed, consts)
    reason = drop_reason(d)
    out = {"moment": m.key, "seconds": time.perf_counter() - start, "kept": reason is None, "dropped": reason}
    if d is not None:
        out |= {"kind": d.kind, "band": d.band, "g": d.g, "g_min": d.g_min, "hidden": d.perception.speeds_hidden,
                "offside": d.offside, "options": len(d.options)}  # fmt: skip
    if out["kept"]:
        layout = LAYOUTS[seed % len(LAYOUTS)]
        row = render_row(d, layout, seed)
        disagree = tag_verifier.verify_written(row["prompt"], row["target"])
        if disagree:
            out |= {"kept": False, "dropped": VERIFIER, "verifier": disagree[:5]}
            out["seconds"] = time.perf_counter() - start
            return out
        out["rows"] = [row]
        pair_rng = np.random.default_rng([seed, 7])
        if pair_rng.random() < PAIR_ATTEMPT_SHARE:
            twin = counterfactual(d, seed, consts, pair_rng)
            twin_row = None if twin is None else render_row(twin.decision, layout, seed)
            if twin_row is not None and tag_verifier.verify_written(twin_row["prompt"], twin_row["target"]):
                out["twin_verifier_disagreement"] = True
                twin = twin_row = None
            out["pair"] = None if twin is None else {"intervention": twin.intervention, "flips": twin.flips,
                                                     "size": twin.size}  # fmt: skip
            if twin is not None:
                out["rows"].append(twin_row)
                pair_rows(out["rows"], twin)
        if len(out["rows"]) == 1 and RESAMPLES:
            out["variants"] = resampled_rows(d, layout, seed, consts)
        out["seconds"] = time.perf_counter() - start
    return out


PAIR_FLIP_SHARE = 0.5  # at least this share of the written pairs flip the best option (PRD §6.2, DEFAULT)
PAIR_FIELDS = ("pair_id", "pair_role", "intervention", "intervention_size", "moved_player", "choice_flips")
FLIP_QUOTA = "pair_flip_quota"


def flip_quota(rows: list[dict]) -> tuple[list[dict], int]:
    """PRD §6.2: at least ``PAIR_FLIP_SHARE`` of the counterfactual pairs change the engine's best option. While the
    pairs fall short, the last pair (input order) whose choice does not flip loses its twin row; its base stays as a
    single row. Returns the rows in input order and the twin rows dropped."""
    pairs: dict[str, bool] = {}
    for r in rows:
        if r.get("pair_role") == "twin":
            pairs[r["pair_id"]] = bool(r["choice_flips"])
    flips = sum(pairs.values())
    still = [k for k, f in pairs.items() if not f]
    allowed = int(flips * (1 - PAIR_FLIP_SHARE) / PAIR_FLIP_SHARE + 1e-9)  # non-flipping pairs the share allows
    unpair = set(still[allowed:])
    out = []
    for r in rows:
        if r.get("pair_id") not in unpair:
            out.append(r)
        elif r["pair_role"] == "base":
            out.append({k: v for k, v in r.items() if k not in PAIR_FIELDS})
    return out, len(rows) - len(out)


def pair_rows(rows: list[dict], twin: Twin) -> None:
    """Mark a base row and its twin row as one counterfactual pair: a shared ``pair_id`` and the base's ``group``
    (the split key, shared with the mirror), so the pair always goes to the base's split."""
    base, other = rows
    pair_id = f"{base['id']}:pair"
    other["id"] = f"{base['id']}:cf"
    other["group"] = base["group"]
    moved = None if twin.player is None else list(twin.player)
    for row, role in ((base, "base"), (other, "twin")):
        row |= {"pair_id": pair_id, "pair_role": role, "intervention": twin.intervention,
                "intervention_size": twin.size, "moved_player": moved,
                "choice_flips": twin.flips}  # fmt: skip


def pair_report(results: list[dict], rows: list[dict]) -> dict:
    """Counterfactual pairs: attempts, twins built per intervention, the written pairs, their share of the written
    rows and the share whose best option flips."""
    tried = [r["pair"] for r in results if "pair" in r]
    built = [t for t in tried if t is not None]
    twins = [r for r in rows if r.get("pair_role") == "twin"]
    return {
        "attempted": len(tried),
        "built": len(built),
        "twin_verifier_disagreement": sum(bool(r.get("twin_verifier_disagreement")) for r in results),
        "built_by_intervention": {k: sum(t["intervention"] == k for t in built) for k in INTERVENTIONS},
        "written": len(twins),
        "paired_row_share": 2 * len(twins) / max(1, len(rows)),
        "choice_flip_share": sum(r["choice_flips"] for r in twins) / max(1, len(twins)),
    }


def engine_commit() -> str:
    root = Path(__file__).resolve().parent.parent
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True)
    dirty = subprocess.run(["git", "status", "--porcelain", "--", *ENGINE_FILES], cwd=root, capture_output=True,
                           text=True, check=True)  # fmt: skip
    return head.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")


def corpus_jobs(matches, n: int, consts: PerceptionConstants, seed: int, mirror: bool
                ) -> tuple[list[Moment], list[tuple[Moment, int, PerceptionConstants]]]:  # fmt: skip
    """Every found moment, and the labelling jobs: ``n`` moments drawn in a fixed random order (each followed by its
    mirror when ``mirror``), job ``k`` seeded ``seed * 1_000_003 + k``."""
    assert not set(matches) & set(td.SC_HELD_OUT), "held-out matches refused (PRD §6.5)"
    found = moments(matches)
    order = np.random.default_rng(seed).permutation(len(found))[:n]
    picked = [found[int(i)] for i in order]
    if mirror:
        picked = [x for m in picked for x in (m, replace(m, mirrored=True))]
    return found, [(m, seed * 1_000_003 + k, consts) for k, m in enumerate(picked)]


def shard_of(m: Moment, shards: int) -> int:
    """The shard of moment ``m``: a fixed hash of its physical group ``(match, frame)``, so every job of one scene
    (the base, its mirror, and their counterfactual twins, built inside the base's job) shares one shard, whatever
    the job order."""
    digest = hashlib.sha256(f"{m.match}:{m.frame}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % shards


def _label_all(jobs: list[tuple[int, tuple]], workers: int, out: Path) -> list[dict]:
    """``_job`` of each ``(index, job)``, in input order, each result tagged with its job index ``job``."""
    results = []
    calls = [j for _, j in jobs]
    if workers <= 1:
        labelled = map(_job, calls)
        ex = None
    else:
        ex = ProcessPoolExecutor(workers)
        labelled = ex.map(_job, calls, chunksize=4)
    try:
        for (k, _), r in zip(jobs, labelled, strict=True):
            results.append({"job": k} | r)
            if len(results) % 50 == 0:
                (out / "progress.txt").write_text(f"{len(results)} of {len(jobs)}\n")
    finally:
        if ex is not None:
            ex.shutdown()
    return results


SHARD_FILE = "shard.json"
LABELLED_FILE = "labelled.jsonl"


def run_shard(matches, n: int, workers: int, out: Path, consts: PerceptionConstants, seed: int, mirror: bool,
              shard: int = 0, shards: int = 1, commit: str | None = None) -> dict:  # fmt: skip
    """Label this shard's share of the ``n`` moments (``shard_of``) and write, before any balancing,
    ``labelled.jsonl`` (one line per job: its filter result and its rendered rows) and ``shard.json``."""
    if not 0 <= shard < shards:
        raise ValueError(f"shard {shard} is not in 0..{shards - 1}")
    start = time.perf_counter()
    found, jobs = corpus_jobs(matches, n, consts, seed, mirror)
    mine = [(k, j) for k, j in enumerate(jobs) if shard_of(j[0], shards) == shard]
    results = _label_all(mine, workers, out)
    with (out / LABELLED_FILE).open("w") as f:
        f.writelines(json.dumps(r) + "\n" for r in results)
    info = {
        "shard": shard,
        "shards": shards,
        "engine_commit": commit or engine_commit(),
        "key_samples": consts.key_samples,
        "antithetic": consts.antithetic,
        "perception": asdict(consts),
        "se_mult": SE_MULT,
        "seed": seed,
        "mirror": mirror,
        "matches": list(matches),
        "moments_requested": n,
        "jobs_total": len(jobs),
        "jobs": len(mine),
        "moments_by_source": moment_counts([j[0] for _, j in mine]),
        "moments_found_by_source": moment_counts(found),
        "labelled": sum("kind" in r for r in results),
        "rows_before_balance": sum(len(r.get("rows", [])) for r in results),
        "drops": drop_counts([r["dropped"] for r in results]),
        "workers": workers,
        "wall_seconds": time.perf_counter() - start,
    }
    (out / SHARD_FILE).write_text(json.dumps(info, indent=1) + "\n")
    return info


SHARED_KEYS = ("engine_commit", "key_samples", "antithetic", "perception", "se_mult", "seed", "mirror", "matches",
               "moments_requested", "jobs_total", "shards", "moments_found_by_source")  # fmt: skip


def _sum_counts(parts: list[dict]) -> dict:
    out: dict = {}
    for part in parts:
        for src, by_kind in part.items():
            for kind, c in by_kind.items():
                out.setdefault(src, {}).setdefault(kind, 0)
                out[src][kind] += c
    return out


BALANCE_MODES = ("rows-only", "swap")  # rows-only: original option sets, row selection only (DEFAULT)


class UnbalancedCorpus(ValueError):
    """The merged rows fail the Gate 1b simple-rule limits; the writer saves nothing."""


def merge(dirs: list[Path], out: Path, balance_mode: str = "rows-only", allow_unbalanced: bool = False,
          rule_select: bool = True) -> dict:
    """Merge the shard outputs in ``dirs`` into one corpus at ``out``: check that the shards come from one run
    (``SHARED_KEYS``), cover every shard and every job exactly once and repeat no row id; apply the 50/50 balance
    per band (``balance``) to the rows in job order, as one unsharded run does, then the Gate 1b simple-rule fallback
    (``rule_balance``): with ``balance_mode="rows-only"`` on the original option sets only (row selection), with
    ``"swap"`` also with the re-sampled option sets the jobs wrote under ``variants``. When the result still fails
    the limits (``shortcut_rules.failures``), raise ``UnbalancedCorpus`` and write nothing, unless
    ``allow_unbalanced`` (recorded in the manifest). Writes ``rows.jsonl``, ``decisions.jsonl`` and
    ``manifest.json``."""
    if balance_mode not in BALANCE_MODES:
        raise ValueError(f"balance mode {balance_mode!r} is not one of {BALANCE_MODES}")
    infos = [json.loads((Path(d) / SHARD_FILE).read_text()) for d in dirs]
    if not infos:
        raise ValueError("no shard directories")
    for key in SHARED_KEYS:
        values = {json.dumps(i.get(key), sort_keys=True) for i in infos}
        if len(values) > 1:
            raise ValueError(f"the shards differ in {key}: {sorted(values)}")
    first = infos[0]
    got = sorted(i["shard"] for i in infos)
    if got != list(range(first["shards"])):
        raise ValueError(f"shards {got} are not exactly 0..{first['shards'] - 1}")
    results = []
    for d in dirs:
        with (Path(d) / LABELLED_FILE).open() as f:
            results += [json.loads(line) for line in f]
    results.sort(key=lambda r: r["job"])
    if [r["job"] for r in results] != list(range(first["jobs_total"])):
        raise ValueError("the shards do not hold every job exactly once")
    rows = [row for r in results for row in r.pop("rows", [])]
    variants: dict[str, list[dict]] = {}
    for r in results:
        for v in r.pop("variants", []):
            variants.setdefault(v["id"], []).append(v)
    ids = [row["id"] for row in rows]
    if len(set(ids)) != len(ids):
        dup = sorted({i for i in ids if ids.count(i) > 1})
        raise ValueError(f"duplicate row ids: {dup[:5]}")
    paired, unpaired = flip_quota(rows)
    capped_rows, capped = balance(paired)
    if rule_select:
        balanced, rule_info = rule_balance(capped_rows, variants if balance_mode == "swap" else {})
    else:  # an evaluation set (Gate 2): the g_min filter and the 50/50 cap per band, no Gate 1b row selection
        report = shortcut_rules.report(capped_rows)
        balanced, rule_info = capped_rows, {"rows_in": len(capped_rows), "dropped": 0, "rows_out": len(capped_rows),
                                            "skipped": True, "before": report, "after": report,
                                            "failures_before": [], "failures_after": []}  # fmt: skip
    if rule_info["failures_after"] and not allow_unbalanced:
        raise UnbalancedCorpus("the balanced rows fail Gate 1b (nothing written): "
                               + "; ".join(rule_info["failures_after"][:10]))  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    with (out / "rows.jsonl").open("w") as f:
        f.writelines(json.dumps(row) + "\n" for row in balanced)
    (out / "decisions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))
    labelled = [r for r in results if "kind" in r]
    manifest = {
        "engine_commit": first["engine_commit"],
        "key_samples": first["key_samples"],
        "antithetic": first["antithetic"],
        "perception": first.get("perception"),
        "se_mult": first["se_mult"],
        "seed": first["seed"],
        "mirror": first["mirror"],
        "matches": first["matches"],
        "moments": len(results),
        "moments_by_source": _sum_counts([i["moments_by_source"] for i in infos]),
        "moments_found_by_source": first["moments_found_by_source"],
        "labelled": len(labelled),
        "kept": sum(r["kept"] for r in results),
        "kinds": {k: sum(r.get("kind") == k for r in results) for k in ("trap", "safe", "neither")},
        "passed_g_min": sum(r["g"] >= r["g_min"] for r in labelled),
        "bands_kept": {b: sum(r["kept"] and r.get("band") == b for r in results) for b, _ in BANDS},
        "drops": drop_counts([r["dropped"] for r in results], capped, len(rows),
                             {FLIP_QUOTA: unpaired, RULE_BALANCE: rule_info["dropped"]}),
        "rows_before_balance": len(rows),
        "rows_written": len(balanced),
        "pairs": pair_report(results, balanced),
        "balance": balance_report(balanced),
        "shortcut_rules": rule_info,
        "balance_mode": balance_mode,
        "rule_select": rule_select,
        "allow_unbalanced": allow_unbalanced,
        "gate1b_rules_pass": not rule_info["failures_after"],
        "cpu_seconds_per_moment": float(np.mean([r["seconds"] for r in results])) if results else 0.0,
        "shards": [{k: i[k] for k in ("shard", "jobs", "labelled", "rows_before_balance", "workers", "wall_seconds")}
                   | {"dir": str(d)} for d, i in sorted(zip(dirs, infos, strict=True), key=lambda x: x[1]["shard"])],
    }  # fmt: skip
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def run(matches, n: int, workers: int, out: Path, consts: PerceptionConstants, seed: int, mirror: bool,
        commit: str | None = None, balance_mode: str = "rows-only", allow_unbalanced: bool = False,
        rule_select: bool = True) -> dict:  # fmt: skip
    """Label ``n`` moments drawn in a fixed random order (each with its mirror when ``mirror``) and write the kept
    rows and the yield: one shard of one, merged in place."""
    run_shard(matches, n, workers, out, consts, seed, mirror, 0, 1, commit)
    return merge([out], out, balance_mode, allow_unbalanced, rule_select)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--moments", type=int, default=200)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1)
    # The corpus setting (Task 1A): 48 samples in 24 antithetic pairs, 0.30% label flips on kept rows.
    ap.add_argument("--key-samples", type=int, default=CORPUS_KEY_SAMPLES)
    ap.add_argument("--antithetic", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--no-mirror", action="store_true")
    ap.add_argument("--shard", type=int, default=None, help="label only shard i of --shards (rows before balancing)")
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--merge", type=Path, nargs="+", default=None, metavar="DIR",
                    help="merge these shard outputs into --out (balance, checks, manifest); labels nothing")  # fmt: skip
    ap.add_argument("--engine-commit", default=None,
                    help="the engine commit to record where the checkout has no git (a Hugging Face job)")  # fmt: skip
    ap.add_argument("--balance", choices=BALANCE_MODES, default="rows-only",
                    help="Gate 1b fallback: rows-only (original option sets) or swap (re-sampled option sets too)")
    ap.add_argument("--split", choices=tuple(SPLITS), default="calibration",
                    help="the matches to label: calibration (training) or development (Gate 2); held-out is refused")
    ap.add_argument("--no-rule-select", action="store_true",
                    help="skip the Gate 1b row selection at the merge (an evaluation set: g_min and 50/50 only)")
    ap.add_argument("--allow-unbalanced", action="store_true",
                    help="write the corpus even when it fails the Gate 1b rule limits (recorded in the manifest)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    try:
        report = _main(args)
    except UnbalancedCorpus as e:
        sys.stderr.write(f"{e}\n")
        raise SystemExit(3) from e
    sys.stdout.write(json.dumps(report, indent=1) + "\n")


def _main(args) -> dict:
    matches = split_matches(args.split)
    if args.merge:
        report = merge(args.merge, args.out, args.balance, args.allow_unbalanced, not args.no_rule_select)
    else:
        consts = PerceptionConstants(key_samples=args.key_samples, antithetic=args.antithetic)
        mirror = not args.no_mirror
        if args.shard is None:
            report = run(matches, args.moments, args.workers, args.out, consts, args.seed, mirror,
                         args.engine_commit, args.balance, args.allow_unbalanced, not args.no_rule_select)  # fmt: skip
        else:
            report = run_shard(matches, args.moments, args.workers, args.out, consts, args.seed, mirror,
                               args.shard, args.shards, args.engine_commit)  # fmt: skip
    return report


if __name__ == "__main__":
    main()
