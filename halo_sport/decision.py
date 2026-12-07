"""One decision as the model sees it and as the engine labels it (PRD §6.2): perception, answer key, prompt, mirror.

A ``Frame`` is the true state at the decision moment. ``perceive`` turns it into what the passer sees (exact in the
focus zone, uncertain in peripheral vision, remembered behind him). ``answer_key`` labels the options over hidden
states drawn inside the stated uncertainty, so the labels are what a player who sees only the prompt can know.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from halo_sport.kscev import PITCH_Y, Engine, Option, OptionLabel, Scene, Team
from halo_sport.movement import Draw, MovementModel, PassFutures

ATTACKERS = "attackers"
DEFENDERS = "defenders"
MIRRORED_TYPES = {
    "curved:left": "curved:right",
    "curved:right": "curved:left",
    "lofted:cross:left": "lofted:cross:right",
    "lofted:cross:right": "lofted:cross:left",
}


@dataclass(frozen=True)
class PerceptionConstants:
    """Perception radii and the answer-key sample count (all DEFAULT)."""

    focus_half_angle: float = 20.0
    peripheral_half_angle: float = 100.0
    pos_err_focus_edge: float = 0.5
    pos_err_peripheral_edge: float = 3.0
    pos_err_per_metre: float = 0.05
    vel_err_focus_edge: float = 0.3
    vel_err_peripheral_edge: float = 2.0
    memory_age: tuple[float, float] = (1.0, 2.0)
    memory_top_speed: float = 8.0
    memory_vel_err: float = 2.0
    still_speed: float = 1.0
    hidden_speed_share: float = 0.15
    hidden_speed_sigma: float = 2.5
    key_samples: int = 12


@dataclass(frozen=True)
class Frame:
    """The true state at a decision moment: both teams, the passer's index, goalkeepers, and where the ball came from.

    ``past_*_pos`` are the same players ``past_age`` seconds earlier, for players behind the passer; ``None`` means
    nobody behind him is remembered.
    """

    att_pos: np.ndarray
    att_vel: np.ndarray
    def_pos: np.ndarray
    def_vel: np.ndarray
    passer: int
    att_gk: int | None = None
    def_gk: int | None = None
    ball_from: tuple[float, float] | None = None
    past_att_pos: np.ndarray | None = None
    past_def_pos: np.ndarray | None = None
    past_age: float = 1.5

    def mirrored(self) -> Frame:
        """The left-right mirror ``y -> 68 - y``: a valid second state, because the physics is symmetric."""

        def flip(a):
            if a is None:
                return None
            out = np.array(a, float)
            out[..., 1] = PITCH_Y - out[..., 1]
            return out

        def flip_vel(a):
            out = np.array(a, float)
            out[..., 1] = -out[..., 1]
            return out

        return replace(
            self,
            att_pos=flip(self.att_pos),
            att_vel=flip_vel(self.att_vel),
            def_pos=flip(self.def_pos),
            def_vel=flip_vel(self.def_vel),
            ball_from=None if self.ball_from is None else (self.ball_from[0], PITCH_Y - self.ball_from[1]),
            past_att_pos=flip(self.past_att_pos),
            past_def_pos=flip(self.past_def_pos),
        )


@dataclass(frozen=True)
class SeenPlayer:
    """One listed player: shown position and velocity, and the three uncertainty columns of the prompt."""

    team: str
    index: int
    is_gk: bool
    x: float
    y: float
    vx: float
    vy: float
    pos_err: float
    vel_err: float
    age_s: float


@dataclass(frozen=True)
class Perception:
    """What the passer sees: his own state, the listed players, his view direction, and whether speeds are shown."""

    you: SeenPlayer
    players: tuple[SeenPlayer, ...]
    view_deg: float
    speeds_hidden: bool


def view_direction(frame: Frame, consts: PerceptionConstants) -> np.ndarray:
    """Unit view vector: the passer's direction of motion, blended towards where the ball came from when he is still.

    Tracking data has no head direction (ASSUMPTION); with no ball origin the still passer looks at the goal (+x).
    """
    pos = frame.att_pos[frame.passer]
    vel = frame.att_vel[frame.passer]
    speed = float(np.hypot(*vel))
    toward = np.array([1.0, 0.0])
    if frame.ball_from is not None:
        d = np.asarray(frame.ball_from, float) - pos
        if np.hypot(*d) > 1e-6:
            toward = d / np.hypot(*d)
    moving = vel / speed if speed > 1e-6 else toward
    w = min(1.0, speed / consts.still_speed)
    v = w * moving + (1 - w) * toward
    norm = np.hypot(*v)
    return v / norm if norm > 1e-9 else np.array([1.0, 0.0])


def _uniform_in_disk(rng: np.random.Generator, radius: float) -> np.ndarray:
    r = radius * math.sqrt(rng.random())
    a = rng.uniform(0, 2 * math.pi)
    return np.array([r * math.cos(a), r * math.sin(a)])


def perceive(frame: Frame, rng: np.random.Generator, consts: PerceptionConstants | None = None) -> Perception:
    """The passer's perception of ``frame``. Every shown value is the true one plus an error inside its radius."""
    consts = consts or PerceptionConstants()
    me = frame.att_pos[frame.passer]
    view = view_direction(frame, consts)
    view_deg = math.degrees(math.atan2(view[1], view[0]))
    speeds_hidden = bool(rng.random() < consts.hidden_speed_share)
    you = SeenPlayer(ATTACKERS, frame.passer, False, *me, *frame.att_vel[frame.passer], 0.0, 0.0, 0.0)

    seen = []
    teams = (
        (ATTACKERS, frame.att_pos, frame.att_vel, frame.past_att_pos, frame.att_gk),
        (DEFENDERS, frame.def_pos, frame.def_vel, frame.past_def_pos, frame.def_gk),
    )
    for team, pos, vel, past, gk in teams:
        for i in range(len(pos)):
            if team == ATTACKERS and i == frame.passer:
                continue
            rel = pos[i] - me
            dist = float(np.hypot(*rel))
            angle = abs(math.degrees(math.atan2(view[0] * rel[1] - view[1] * rel[0], view @ rel))) if dist > 0 else 0
            if angle <= consts.focus_half_angle:
                p_err, v_err, age = 0.0, 0.0, 0.0
                shown_pos, shown_vel = pos[i], vel[i]
            elif angle <= consts.peripheral_half_angle:
                share = (angle - consts.focus_half_angle) / (consts.peripheral_half_angle - consts.focus_half_angle)
                p_err = (
                    consts.pos_err_focus_edge
                    + share * (consts.pos_err_peripheral_edge - consts.pos_err_focus_edge)
                    + consts.pos_err_per_metre * dist
                )
                v_err = consts.vel_err_focus_edge + share * (
                    consts.vel_err_peripheral_edge - consts.vel_err_focus_edge
                )
                age = 0.0
                shown_pos = pos[i] + _uniform_in_disk(rng, p_err)
                shown_vel = vel[i] + _uniform_in_disk(rng, v_err)
            else:
                if past is None or not consts.memory_age[0] <= frame.past_age <= consts.memory_age[1]:
                    continue
                age = frame.past_age
                p_err = age * consts.memory_top_speed / 2
                v_err = consts.memory_vel_err
                # The remembered position, kept inside the stated radius of the true one so the radius is honest.
                shown_pos = np.asarray(past[i], float)
                if not np.isfinite(shown_pos).all():
                    continue
                off = shown_pos - pos[i]
                if np.hypot(*off) > p_err:
                    shown_pos = pos[i] + off * (p_err / np.hypot(*off))
                shown_vel = vel[i] + _uniform_in_disk(rng, v_err)
            seen.append(
                SeenPlayer(
                    team,
                    i,
                    gk == i,
                    round(float(shown_pos[0]), 1),
                    round(float(shown_pos[1]), 1),
                    round(float(shown_vel[0]), 1),
                    round(float(shown_vel[1]), 1),
                    round(p_err, 1),
                    round(v_err, 1),
                    round(age, 1),
                )
            )
    return Perception(you, tuple(seen), view_deg, speeds_hidden)


# ---------------------------------------------------------------------------------------------------------------------
# Answer key
# ---------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class KeyLabel:
    """The answer key of one option: expectations over the hidden-state samples, and the per-sample spread of EV."""

    p: float
    v: float
    c: float
    ev: float
    is_shot: bool
    ev_samples: tuple[float, ...] = field(default=(), repr=False)


def aggregate_samples(p_i, v_i, c_i, is_shot: bool) -> KeyLabel:
    """``P`` = mean ``P_i``; ``V`` weighted by ``P_i``; ``C`` weighted by ``1 - P_i``; ``EV`` = mean ``EV_i``.

    With these weights ``EV = P V - (1 - P) C`` holds exactly. A weight sum below 1e-9 falls back to the plain mean,
    whose weight in ``EV`` is then 0.
    """
    p_i, v_i, c_i = (np.asarray(x, float) for x in (p_i, v_i, c_i))
    ev_i = p_i * v_i - (1 - p_i) * c_i
    w_ok, w_fail = p_i.sum(), (1 - p_i).sum()
    v = float((p_i * v_i).sum() / w_ok) if w_ok >= 1e-9 else float(v_i.mean())
    c = float(((1 - p_i) * c_i).sum() / w_fail) if w_fail >= 1e-9 else float(c_i.mean())
    return KeyLabel(float(p_i.mean()), v, c, float(ev_i.mean()), is_shot, tuple(float(x) for x in ev_i))


def sample_scene(perception: Perception, rng: np.random.Generator, consts: PerceptionConstants) -> Scene:
    """One plausible true state given the perception: positions and speeds drawn inside the stated radii.

    Unlisted players are unknown to the passer and are not in the sample. With hidden speeds, every speed (his own
    too) is drawn from a broad prior, since the prompt shows none.
    """
    att, dfn = [perception.you], []
    for player in perception.players:
        (att if player.team == ATTACKERS else dfn).append(player)

    def build(players) -> Team:
        pos, vel, gk = [], [], None
        for k, pl in enumerate(players):
            pos.append(np.array([pl.x, pl.y]) + (_uniform_in_disk(rng, pl.pos_err) if pl.pos_err else 0.0))
            if perception.speeds_hidden:
                vel.append(rng.normal(0.0, consts.hidden_speed_sigma, 2))
            else:
                vel.append(np.array([pl.vx, pl.vy]) + (_uniform_in_disk(rng, pl.vel_err) if pl.vel_err else 0.0))
            if pl.is_gk:
                gk = k
        return Team.build(np.array(pos).reshape(-1, 2), np.array(vel).reshape(-1, 2), gk=gk)

    return Scene(build(att), build(dfn), passer=0)


def movement_draw(scene: Scene, rng: np.random.Generator) -> Draw:
    """One hidden-state draw of the learned movement model for ``scene``: the scene mode ``u`` and the per-player
    noise ``z``."""
    n = len(scene.attackers.pos) + len(scene.defenders.pos)
    return Draw(float(rng.random()), rng.standard_normal((n, 2)))


def with_draw(engine: Engine, draw: Draw) -> Engine:
    """``engine`` with ``draw`` in its learned-model pass futures, shared by every option it labels; an engine
    without learned-model futures has nothing to draw and comes back unchanged."""
    futures = engine.futures
    if not (isinstance(futures, PassFutures) and isinstance(futures.source, MovementModel)):
        return engine
    return Engine(engine.consts, engine.model, engine.trees, replace(futures, draw=draw))


def answer_key(
    perception: Perception,
    options: list[Option],
    engine: Engine,
    rng: np.random.Generator,
    consts: PerceptionConstants | None = None,
) -> list[KeyLabel]:
    """Labels of ``options``: true physics on ``key_samples`` hidden states drawn from the perception. Each hidden
    state draws its own scene and movement draw; the options of one hidden state share both."""
    consts = consts or PerceptionConstants()
    per_sample: list[list[OptionLabel]] = []
    for _ in range(consts.key_samples):
        scene = sample_scene(perception, rng, consts)
        per_sample.append(with_draw(engine, movement_draw(scene, rng)).label(scene, options))
    keys = []
    for j in range(len(options)):
        labels = [s[j] for s in per_sample]
        keys.append(
            aggregate_samples(
                [lab.p for lab in labels],
                [lab.v for lab in labels],
                [lab.c for lab in labels],
                labels[0].is_shot,
            )
        )
    return keys


def decision_gap(keys: list[KeyLabel]) -> tuple[float, float]:
    """``g = (EV_best - EV_second) / (max EV - min EV)`` and its label-noise floor ``g_min`` (PRD §6.4).

    ``g_min`` is the larger of 0.08 and 2 x the Monte Carlo standard error of ``EV_best - EV_second`` over the
    hidden-state samples, as a share of the EV range.
    """
    evs = np.array([k.ev for k in keys])
    order = np.argsort(evs)[::-1]
    spread = evs.max() - evs.min()
    if spread <= 1e-12:
        return 0.0, 1.0
    diff = np.array(keys[order[0]].ev_samples) - np.array(keys[order[1]].ev_samples)
    se = diff.std(ddof=1) / math.sqrt(len(diff)) if len(diff) > 1 else 0.0
    return float((evs[order[0]] - evs[order[1]]) / spread), float(max(0.08, 2 * se / spread))


# ---------------------------------------------------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PromptOption:
    """One option row of the prompt: target word, aim point, ball type and distance."""

    target: str
    aim: tuple[float, float] | None
    ball_type: str


SPORT_LINE = "Sport: football (offside applies)"


def _num(x: float, signed: bool = False) -> str:
    return f"{x:+.1f}" if signed else f"{x:.1f}"


def render_prompt(perception: Perception, options: list[PromptOption], rng: np.random.Generator) -> tuple[str, dict]:
    """The decision prompt, and the map from prompt player IDs (``T1``, ``O1``...) to perception entries.

    Player IDs follow a random order, so an ID says nothing about the player. The prompt never holds ``P``, ``V``,
    ``C``, ``EV`` or their definitions.
    """
    hidden = perception.speeds_hidden
    you = perception.you

    def speeds(p: SeenPlayer) -> str:
        return "? ?" if hidden else f"{_num(p.vx, True)} {_num(p.vy, True)}"

    lines = [
        SPORT_LINE,
        "Pitch 105x68 m. You attack left to right. Coordinates in m, speeds in m/s.",
        f"You have the ball and pass or shoot now. View direction {round(perception.view_deg):d} deg.",
        f"YOU {_num(you.x)} {_num(you.y)} {speeds(you)}",
    ]
    ids: dict[str, SeenPlayer] = {}
    for title, team, prefix in (("TEAMMATES", ATTACKERS, "T"), ("OPPONENTS", DEFENDERS, "O")):
        members = [p for p in perception.players if p.team == team]
        order = rng.permutation(len(members))
        lines += [title, "id role x y vx vy pos_err vel_err age_s"]
        for k, m in enumerate(order, start=1):
            p = members[m]
            ids[f"{prefix}{k}"] = p
            vel_err = "?" if hidden else _num(p.vel_err)
            lines.append(
                f"{prefix}{k} {'GK' if p.is_gk else '-'} {_num(p.x)} {_num(p.y)} {speeds(p)} "
                f"{_num(p.pos_err)} {vel_err} {_num(p.age_s)}"
            )
    lines += ["OPTIONS", "id target aim_x aim_y type dist_m"]
    for k, opt in enumerate(options, start=1):
        if opt.aim is None:
            lines.append(f"{k} {opt.target} - - {opt.ball_type} {_shot_distance(you):.1f}")
        else:
            dist = math.hypot(opt.aim[0] - you.x, opt.aim[1] - you.y)
            lines.append(f"{k} {opt.target} {_num(opt.aim[0])} {_num(opt.aim[1])} {opt.ball_type} {dist:.1f}")
    lines.append("Choose the best option.")
    return "\n".join(lines), ids


def _shot_distance(you: SeenPlayer) -> float:
    return math.hypot(105.0 - you.x, 34.0 - you.y)


def mirror_option(option: PromptOption) -> PromptOption:
    """The option in the mirrored frame: ``y -> 68 - y`` and every sidespin flipped."""
    aim = None if option.aim is None else (option.aim[0], round(PITCH_Y - option.aim[1], 1))
    return PromptOption(option.target, aim, MIRRORED_TYPES.get(option.ball_type, option.ball_type))
