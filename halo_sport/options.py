"""The option generator of PRD §6.2: candidate aim points and ball types for the player on the ball, cut to at most
``MAX_OPTIONS``. Decisions (Gate 1a checks 8 and 10) and the lookahead receiver use it alike; a decision keeps a
count drawn from ``OPTION_COUNT_SHARES`` (4 to 8 options), the 8-option speed check excepted.

A labelled decision builds its options with ``decision_options`` from the scene the passer perceives (never the true
scene) and lists them in a shuffled order seeded by the match and the frame, so no slot says what its option is."""

from __future__ import annotations

import zlib

import numpy as np

from halo_sport.kscev import GOAL_Y, PITCH_X, PITCH_Y, Option, Scene

SHOT_RANGE = 35.0  # m from the goal centre: SHOOT is an option
SHOT, SPACE = -2, -3  # ``who`` of the shot and of the open-space option
AHEAD_MIN_SPEED = 2.0  # m/s: a teammate this fast gets a pass ahead of him along his run
BOX_SPACE = np.array([PITCH_X - 9.0, GOAL_Y])  # open space in the box, aimed at no player
BOX_SPACE_FROM_X = 70.0  # the player on the ball is in the attacking third
BOX_SPACE_MIN_DIST = 10.0
GROUND_MAX = 25.0
DRIVEN_MAX = 40.0
LEAD_SPEED = 13.0
MIN_OPTIONS = 4
MAX_OPTIONS = 8
# Shares of 4, 5, 6, 7 and 8 options per decision: uniform until SportD's option-count distribution is measured.
OPTION_COUNT_SHARES = (0.2, 0.2, 0.2, 0.2, 0.2)


def pass_option(origin: np.ndarray, aim: np.ndarray) -> Option:
    """A pass at ``aim`` (kept 0.5 m inside the pitch, rounded to the prompt's 0.1 m) with a ball type by distance:
    ground to 25 m, driven to 40 m, lofted beyond. The engine labels the aim the prompt shows, digit for digit."""
    aim = np.round(np.clip(aim, (0.5, 0.5), (PITCH_X - 0.5, PITCH_Y - 0.5)), 1)
    dist = float(np.hypot(*(aim - origin)))
    kind = "ground" if dist <= GROUND_MAX else "driven" if dist <= DRIVEN_MAX else "lofted:long"
    return Option(kind, (float(aim[0]), float(aim[1])))


def _shown(x: float) -> float:
    """``x`` as the prompt prints it (one decimal)."""
    return float(f"{x:.1f}")


def leads(aim, pos, vel) -> bool:
    """Whether ``aim`` is a lead pass for a teammate at ``pos`` running at ``vel``, as the prompt prints them: his
    shown speed is at least ``AHEAD_MIN_SPEED`` and the aim (after clipping) lies ahead of him along his shown run."""
    p = np.array([_shown(float(v)) for v in pos])
    v = np.array([_shown(float(u)) for u in vel])
    return bool(np.hypot(*v) >= AHEAD_MIN_SPEED and float((np.asarray(aim, float) - p) @ v) > 0.0)


def candidate_options(scene: Scene) -> tuple[list[Option], list[int]]:
    """Every candidate by the generator rules: a pass at each teammate (``T``), ahead of each running teammate along
    his run (``ahead:T``, only when ``leads`` holds for the clipped aim at the printed precision), into the open box
    (``space:box``) from the attacking third, and SHOOT within 35 m of goal.
    Returns the options and, per option, the teammate index (``SHOT`` for the shot, ``SPACE`` for open space)."""
    att = scene.attackers
    origin = scene.ball
    options, who = [], []
    for j in range(len(att)):
        if j == scene.passer:
            continue
        options.append(pass_option(origin, att.pos[j]))
        who.append(j)
        dist = float(np.hypot(*(att.pos[j] - origin)))
        lead = pass_option(origin, att.pos[j] + att.vel[j] * (0.1 + dist / LEAD_SPEED))
        if leads(lead.aim, att.pos[j], att.vel[j]):
            options.append(lead)
            who.append(j)
    if origin[0] >= BOX_SPACE_FROM_X and float(np.hypot(*(BOX_SPACE - origin))) >= BOX_SPACE_MIN_DIST:
        options.append(pass_option(origin, BOX_SPACE))
        who.append(SPACE)
    if np.hypot(PITCH_X - origin[0], GOAL_Y - origin[1]) <= SHOT_RANGE:
        options.append(Option("shot:placed"))
        who.append(SHOT)
    return options, who


def generate_options(scene: Scene, k: int = MAX_OPTIONS) -> tuple[list[Option], list[int]]:
    """``candidate_options`` cut to at most ``k``: the shot first, then the passes by aim distance from the ball,
    nearest first."""
    options, who = candidate_options(scene)
    origin = scene.ball

    def rank(i: int) -> float:
        aim = options[i].aim
        return -1.0 if aim is None else float(np.hypot(aim[0] - origin[0], aim[1] - origin[1]))

    keep = sorted(range(len(options)), key=rank)[:k]
    return [options[i] for i in keep], [who[i] for i in keep]


def option_count(match_id: str, frame: int) -> int:
    """The number of options one decision keeps, drawn from ``OPTION_COUNT_SHARES`` with a seed of the match and the
    frame, so every check and rerun cuts that decision alike."""
    rng = np.random.default_rng([zlib.crc32(match_id.encode()), frame])
    return int(rng.choice(np.arange(MIN_OPTIONS, MAX_OPTIONS + 1), p=OPTION_COUNT_SHARES))


def shuffle_options(
    options: list[Option], who: list[int], match_id: str, frame: int
) -> tuple[list[Option], list[int]]:
    """``options`` and ``who`` in one shared random order seeded by the match and the frame, so every check, the
    generator and every rerun list that decision's options alike, and the shot is not always first."""
    order = np.random.default_rng([zlib.crc32(match_id.encode()), frame, 1]).permutation(len(options))
    return [options[i] for i in order], [who[i] for i in order]


def decision_options(perceived: Scene, match_id: str, frame: int) -> tuple[list[Option], list[int]]:
    """The options of one decision: ``generate_options`` on the ``perceived`` scene (the listed players at their shown
    states, ``causal_tags.perceived_scene``), cut to ``option_count`` and shuffled by ``shuffle_options``."""
    options, who = generate_options(perceived, option_count(match_id, frame))
    return shuffle_options(options, who, match_id, frame)
