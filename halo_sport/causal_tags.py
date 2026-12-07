"""The causal tags of each option (PRD §6.3): ``obstacle``, ``upside`` and ``downside``, read only from the perceived
scene, the scene the prompt shows (shown positions and speeds; a player stands still when speeds are hidden).

The tags name the engine's own drivers: ``obstacle`` the tightest opponent on the ball's path (the time margin behind
``P``), ``upside`` the goal-side defenders the pass bypasses and pitch control at the arrival (the terms of ``V``), ``downside`` the players
out of position where the ball is most likely lost (the term of ``C``), or a restart.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from halo_sport.decision import DEFENDERS, KeyLabel, Perception, SeenPlayer, scene_from_noise
from halo_sport.kscev import (
    BALL_TYPES,
    GOAL_Y,
    PASS_SAMPLES,
    PITCH_X,
    SAMPLE_TIMES,
    EngineConstants,
    Option,
    Scene,
    attackers_out_of_position,
    candidate_launches,
    defender_can_play,
    evaluate_passes,
    goal_side_targets,
    pick_launch,
    pitch_control_disc,
    reach_time,
    reach_time_pairs,
    solved_launches,
)

CLEAR_MARGIN = 1.0  # s: no listed opponent reaches the path within this margin (DEFAULT)
OPEN_CONTROL = 0.70  # pitch control at the arrival for ``open`` (DEFAULT)
THREAT_X = 70.0  # m: a loss short of the final third exposes the players out of position (DEFAULT)
SHOT_AIM = np.array([PITCH_X, GOAL_Y])
SHOT_SPEED = 25.0  # m/s: lane speed of a shot the engine finds no launch for (DEFAULT)


@dataclass(frozen=True)
class OptionTags:
    """The three tags of one option, and the numbers behind them (for the verifier and the error analysis)."""

    obstacle: str
    upside: str
    downside: str
    blocker: int | None = None  # perceived-scene defender row named by ``obstacle``
    margin: float = math.inf  # s, ``t_agent - t_ball`` of that defender before rounding
    beaten: int = 0
    control: float = 0.0
    out_of_position: int = 0
    loss_point: tuple[float, float] | None = None


@dataclass(frozen=True)
class NominalPass:
    """A pass on the perceived scene as the engine kicks it: the path, receiver, arrival sample, offside flag and the
    interception mass at each sample (``evaluate_passes``)."""

    path: np.ndarray  # (S, 3)
    receiver: int
    arrival: int
    offside: bool
    intercept: np.ndarray  # (S,)


def perceived_scene(perception: Perception, offside: bool = True) -> Scene:
    """The scene the prompt shows: every listed player at his shown position and velocity (standing still when the
    speeds are hidden), nothing else. Without ``offside`` no receiver is offside."""
    scene = scene_from_noise(perception, np.zeros((1 + len(perception.players), 4)))
    return scene if offside else replace(scene, offside_line=math.inf)


def defender_ids(perception: Perception, ids: dict[str, SeenPlayer]) -> list[str]:
    """The prompt ID of each perceived-scene defender row (perception order, as ``scene_from_noise`` builds it)."""
    by_player = {id(p): name for name, p in ids.items()}
    return [by_player[id(p)] for p in perception.players if p.team == DEFENDERS]


def nominal_pass(scene: Scene, option: Option, consts: EngineConstants) -> NominalPass | None:
    """The launch the engine kicks for ``option`` (``Engine._label_passes``: highest nominal ``P`` among the launches
    that reach the aim, ``pick_launch``), evaluated in full on ``scene``; ``None`` when no launch reaches the aim."""
    ball = BALL_TYPES[option.ball_type]
    origin = scene.ball.astype(float)
    aim = np.asarray(option.aim, float)
    dist = float(np.hypot(*(aim - origin)))
    idx = candidate_launches(ball.name, dist, consts) if dist >= 1.0 else np.array([], int)
    if len(idx) == 0 or len(scene.attackers) < 2:
        return None
    idx, placed, _ = solved_launches(ball.name, idx, origin, aim, consts)
    out = evaluate_passes(scene, placed, np.full(len(idx), ball.control), consts, PASS_SAMPLES)
    k = pick_launch(placed.pos, out.p, origin, dist)
    full = np.zeros(placed.pos.shape[1])
    full[out.samples] = out.intercept[k]
    return NominalPass(placed.pos[k], int(out.receiver[k]), int(out.arrival[k]), bool(out.offside[k]), full)


def _margins(
    scene: Scene, xy: np.ndarray, z: np.ndarray, t_contest: np.ndarray, consts: EngineConstants
) -> np.ndarray:
    """Per defender, the smallest ``t_defender - t_contest`` over the path points he may play (``inf`` when none)."""
    dfn = scene.defenders
    if len(dfn) == 0:
        return np.zeros(0)
    t_def = reach_time(dfn, xy, consts.reaction)
    can = defender_can_play(dfn, xy, z, np.ones(len(xy), bool), consts)
    return np.where(can, t_def - t_contest[None], math.inf).min(axis=1)


def format_dt(margin: float) -> str:
    """``margin`` rounded to 0.1 s with a sign (``+0.0`` for a tie)."""
    tenths = math.floor(abs(margin) * 10 + 0.5)  # half away from zero
    return f"{'-' if margin < 0 and tenths else '+'}{tenths // 10}.{tenths % 10}"


def _obstacle(margins: np.ndarray, names: list[str]) -> tuple[str, int | None, float]:
    if len(margins) == 0 or not np.isfinite(margins).any() or margins.min() > CLEAR_MARGIN:
        return "clear", None, math.inf
    j = int(np.argmin(margins))
    return f"{names[j]}:{format_dt(float(margins[j]))}s", j, float(margins[j])


def bypassed(scene: Scene, arrival: np.ndarray, time: float, consts: EngineConstants) -> int:
    """Perceived outfield opponents the pass takes out of the game (packing): between the ball and the arrival along
    the pitch at the kick, and unable to get goal-side of ``arrival`` within ``time`` seconds (PRD §6.3 ``high:<n>``).
    A back or square pass bypasses nobody, however many opponents stand wide of its arrival."""
    dfn = scene.defenders
    before = (dfn.pos[:, 0] > scene.ball[0]) & (dfn.pos[:, 0] < arrival[0])
    after, targets = goal_side_targets(dfn.pos, arrival, consts.goal_side_margin)
    times = np.where(after, 0.0, reach_time_pairs(dfn, np.arange(len(dfn)), targets, consts.reaction))
    return int(np.sum(~dfn.is_gk & before & (times > time)))


def pass_tags(scene: Scene, option: Option, names: list[str], consts: EngineConstants) -> OptionTags:
    """Tags of a pass on the perceived ``scene``. ``rule_block`` when the engine's receiver is offside (the scene
    carries the rule: no offside line, no offside); the failure is then a free kick, ``dead``."""
    nominal = nominal_pass(scene, option, consts)
    if nominal is None:
        return OptionTags("clear", "low", "loss")
    k = nominal.arrival
    xy, z = nominal.path[: k + 1, :2], nominal.path[: k + 1, 2]
    t_contest = SAMPLE_TIMES[: k + 1].copy()
    receiver = scene.attackers.pos[nominal.receiver]
    t_receiver = float(reach_time(scene.attackers, xy[-1:], consts.reaction)[nominal.receiver, 0])
    t_contest[-1] = max(t_contest[-1], t_receiver)
    obstacle, blocker, margin = _obstacle(_margins(scene, xy, z, t_contest, consts), names)
    arrival = xy[-1]
    beaten = bypassed(scene, arrival, float(SAMPLE_TIMES[k]), consts)
    control = pitch_control_disc(scene, arrival, consts)
    upside = f"high:{beaten}" if beaten >= 1 else ("open" if control >= OPEN_CONTROL else "low")
    if nominal.offside:
        return OptionTags("rule_block", upside, "dead", beaten=beaten, control=control,
                          loss_point=(float(receiver[0]), float(receiver[1])))  # fmt: skip
    lost = nominal.intercept[: k + 1]
    at = int(np.argmax(lost)) if lost.sum() > 0 else k
    loss = nominal.path[at, :2]
    oop = attackers_out_of_position(scene, loss, consts)
    downside = f"exposed:{oop}" if oop >= 1 and loss[0] < THREAT_X else "loss"
    return OptionTags(obstacle, upside, downside, blocker, margin, beaten, control, oop,
                      (float(loss[0]), float(loss[1])))  # fmt: skip


def shot_lane(scene: Scene, speed: float) -> tuple[np.ndarray, np.ndarray]:
    """The shot lane: the straight line from the ball to the goal centre, sampled every ``DT_SAMPLE``, and the time
    the ball reaches each point at ``speed``."""
    origin = scene.ball.astype(float)
    dist = float(np.hypot(*(SHOT_AIM - origin)))
    t = SAMPLE_TIMES[dist / speed >= SAMPLE_TIMES]
    t = np.append(t, dist / speed) if t[-1] < dist / speed else t
    xy = origin + (SHOT_AIM - origin) * (t * speed / max(dist, 1e-9))[:, None]
    return xy, t


def shot_tags(scene: Scene, key: KeyLabel, speed: float | None, fail_modes: dict | None, names: list[str],
              consts: EngineConstants) -> OptionTags:  # fmt: skip
    """Tags of a shot: the tightest blocker or the goalkeeper on the lane; ``net_pos`` when the printed ``C`` is
    below 0; ``dead`` when at least half the failure is a miss off target (a goal kick or a corner)."""
    xy, t = shot_lane(scene, speed or SHOT_SPEED)
    obstacle, blocker, margin = _obstacle(_margins(scene, xy, np.zeros(len(xy)), t, consts), names)
    fail = sum(fail_modes.values()) if fail_modes else 0.0
    if round(key.c, 1) < 0:
        downside = "net_pos"
    elif fail_modes and fail > 0 and fail_modes["off_target"] >= 0.5 * fail:
        downside = "dead"
    else:
        downside = "loss"
    return OptionTags(obstacle, "direct_win", downside, blocker, margin)


def option_tags(
    perception: Perception,
    ids: dict[str, SeenPlayer],
    options: list[Option],
    keys: list[KeyLabel],
    engine,
    offside: bool = True,
) -> list[OptionTags]:
    """The tags of every option, from the perceived scene only; ``keys`` (the answer key) give the printed ``C``."""
    scene = perceived_scene(perception, offside)
    names = defender_ids(perception, ids)
    consts = engine.consts
    labels = engine.label(scene, options)
    out = []
    for option, key, label in zip(options, keys, labels, strict=True):
        if BALL_TYPES[option.ball_type].is_shot:
            speed = None if label.launch is None else label.launch[0]
            out.append(shot_tags(scene, key, speed, label.fail_modes, names, consts))
        else:
            out.append(pass_tags(scene, option, names, consts))
    return out
