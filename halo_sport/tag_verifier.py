"""An independent second calculation of every row's causal tags and audit line (PRD §6.3), from the printed text
alone, for the generator to run on every row it writes.

``verify_written(prompt_text, target_text)`` parses the prompt (any ``decision.render_layout`` layout) into the scene
it shows, recomputes every tag on that scene, and redoes the audit in exact rational arithmetic on the printed
numbers. It never sees the decision object, so a prompt that does not show the facts behind the target disagrees.

It shares no code with ``causal_tags`` or ``reward`` beyond the engine primitives that define the physics: the
engine's own label (``Engine.label``) and shot choice (``Engine._shot_spread``) say which action is scored; this module
re-places that launch itself (``place_paths``), recomputes reach margins (a pass) or block and save margins (a shot)
one defender and one point at a time, and parses the target with its own grammar.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from halo_sport.causal_tags import CLEAR_MARGIN, DEAD_SHARE, OPEN_CONTROL, THREAT_X
from halo_sport.gate1a_movement import label_engine
from halo_sport.kscev import (
    BALL_TYPES,
    BOX_DEPTH,
    BOX_HALF_WIDTH,
    GOAL_VALUE,
    GOAL_Y,
    PASS_SAMPLES,
    PITCH_X,
    PITCH_Y,
    SAMPLE_TIMES,
    Engine,
    Option,
    Scene,
    Team,
    attackers_out_of_position,
    candidate_launches,
    evaluate_passes,
    goal_side_targets,
    keeper_need_time,
    launch_table,
    pitch_control_disc,
    place_paths,
    reach_time_pairs,
    solved_launches,
)
from halo_sport.options import AHEAD_MIN_SPEED

_LINE = re.compile(r"^(\d+) (\S+) (\S+) (\S+) (\S+) (-?\d+\.\d\d) (-?\d+\.\d) (-?\d+\.\d) (-?\d+\.\d\d)$")
_AUDIT = re.compile(
    r"^audit safe=(\d+) chal=(\d+) p=(\d\.\d\d) ratio=(-?\d+\.\d\d)/(-?\d+\.\d\d) "
    r"p_break=(>1\.00|\d+\.\d\d) verdict=(chal|safe)$"
)
_NUM = r"-?\d+\.\d"
_SPEED = r"(?:[+-]\d+\.\d|\?)"
_YOU = re.compile(rf"^YOU ({_NUM}) ({_NUM}) ({_SPEED}) ({_SPEED})( GK)?$")
_ZONES = ("FOCUS (exact)", "PERIPHERAL", "REMEMBERED")


@dataclass(frozen=True)
class ShownPlayer:
    x: float
    y: float
    vx: float
    vy: float
    is_gk: bool


@dataclass(frozen=True)
class ShownDecision:
    """What a prompt prints: the rule, the passer, the listed players by ID and the options in order."""

    offside: bool
    speeds_hidden: bool
    you: ShownPlayer
    players: dict[str, ShownPlayer]
    options: list[Option]
    targets: list[str] = ()


def _speed(text: str) -> float:
    return 0.0 if text == "?" else float(text)


def parse_prompt(text: str) -> ShownDecision:
    """The facts of a ``render_layout`` prompt in any layout; ``ValueError`` when it is not one."""
    lines = text.strip().splitlines()
    if len(lines) < 6 or lines[-1] != "Choose the best option.":
        raise ValueError("the prompt is not a decision prompt")
    rule = {"Sport: football (offside applies)": True, "Sport: football (no offside)": False}
    if lines[0] not in rule:
        raise ValueError(f"unknown sport line {lines[0]!r}")
    you = _YOU.match(lines[3])
    if you is None:
        raise ValueError(f"no passer line: {lines[3]!r}")
    hidden = you.group(3) == "?"
    me = ShownPlayer(float(you.group(1)), float(you.group(2)), _speed(you.group(3)), _speed(you.group(4)),
                     you.group(5) is not None)  # fmt: skip
    body = lines[4:-1]
    at = body.index("OPTIONS")
    players: dict[str, ShownPlayer] = {}
    options: list[Option] = []
    targets: list[str] = []
    if body[0] in _ZONES:
        for line in body[:at]:
            if line in _ZONES:
                continue
            head, *pairs = line.split(" ")
            gk = bool(pairs) and pairs[0] == "GK"
            f = dict(p.split("=", 1) for p in pairs[1 if gk else 0 :])
            players[head] = ShownPlayer(float(f["x"]), float(f["y"]), _speed(f["vx"]), _speed(f["vy"]), gk)
        for k, line in enumerate(body[at + 1 :], start=1):
            num, *pairs = line.split(" ")
            f = dict(p.split("=", 1) for p in pairs)
            if int(num) != k:
                raise ValueError(f"option {num} out of order")
            aim = None if f["aim"] == "-" else tuple(float(v) for v in f["aim"].split(","))
            options.append(Option(f["type"], aim))
            targets.append(f["target"])
    else:
        cols: list[str] = []
        for line in body[:at]:
            if line in ("TEAMMATES", "OPPONENTS"):
                continue
            tokens = line.split(" ")
            if tokens[0] == "id":
                cols = tokens[1:]
                continue
            f = dict(zip(cols, tokens[1:], strict=True))
            players[tokens[0]] = ShownPlayer(float(f["x"]), float(f["y"]), _speed(f["vx"]), _speed(f["vy"]),
                                             f["role"] == "GK")  # fmt: skip
        cols = body[at + 1].split(" ")[1:]
        for k, line in enumerate(body[at + 2 :], start=1):
            tokens = line.split(" ")
            f = dict(zip(cols, tokens[1:], strict=True))
            if int(tokens[0]) != k:
                raise ValueError(f"option {tokens[0]} out of order")
            aim = None if f["aim_x"] == "-" else (float(f["aim_x"]), float(f["aim_y"]))
            options.append(Option(f["type"], aim))
            targets.append(f["target"])
    for name in players:
        if not re.fullmatch(r"[TO]\d+", name):
            raise ValueError(f"unknown player ID {name!r}")
    if not options:
        raise ValueError("the prompt lists no options")
    return ShownDecision(rule[lines[0]], hidden, me, players, options, targets)


def shown_scene(shown: ShownDecision) -> tuple[Scene, list[str]]:
    """The scene the prompt shows (the passer first, then teammates and opponents by ID number), and the prompt ID
    of each defender row."""

    def team(prefix: str, first: tuple[ShownPlayer, ...] = ()) -> tuple[Team, list[str]]:
        names = sorted((n for n in shown.players if n[0] == prefix), key=lambda n: int(n[1:]))
        members = [*first, *(shown.players[n] for n in names)]
        pos = np.array([[q.x, q.y] for q in members], float).reshape(-1, 2)
        vel = np.array([[q.vx, q.vy] for q in members], float).reshape(-1, 2)
        gk = next((k for k, q in enumerate(members) if q.is_gk), None)
        return Team.build(pos, vel, gk=gk), names

    att, _ = team("T", (shown.you,))
    dfn, names = team("O")
    return Scene(att, dfn, 0, None if shown.offside else math.inf), names


def _bypassed(scene: Scene, arrival: np.ndarray, time: float, consts) -> int:
    """One defender at a time: between the ball and ``arrival`` along the pitch at the kick, and not goal-side of
    ``arrival`` by ``time``."""
    n = 0
    for i in range(len(scene.defenders.pos)):
        if scene.defenders.is_gk[i]:
            continue
        q = scene.defenders.pos[i : i + 1]
        after, target = goal_side_targets(q, arrival, consts.goal_side_margin)
        if not scene.ball[0] < q[0, 0] < arrival[0] or after[0]:
            continue
        t = float(reach_time_pairs(scene.defenders, np.array([i]), target, consts.reaction)[0])
        n += t > time
    return n


def _parse_target(target: str) -> tuple[list[tuple], tuple, int]:
    lines = target.strip().splitlines()
    if len(lines) < 4 or lines[0] != "<decision>" or lines[-1] != "</decision>":
        raise ValueError("target is not one decision block")
    body = lines[1:-1]
    opts = [_LINE.match(x) for x in body[:-2]]
    audit = _AUDIT.match(body[-2])
    choice = re.fullmatch(r"choice (\d+)", body[-1])
    if not all(opts) or audit is None or choice is None:
        raise ValueError(f"target does not parse: {target!r}")
    return [m.groups() for m in opts], audit.groups(), int(choice.group(1))


def _can_play(is_gk: bool, x: float, y: float, z: float, consts) -> bool:
    in_box = x >= PITCH_X - BOX_DEPTH and abs(y - GOAL_Y) <= BOX_HALF_WIDTH
    return z <= (consts.keeper_playable_height if is_gk and in_box else consts.playable_height)


def _tightest(scene, points: np.ndarray, heights: np.ndarray, t_contest: np.ndarray, consts) -> tuple[int, float]:
    """Defender row and margin of the smallest ``t_defender - t_contest``, one reach call per defender and point."""
    best_j, best = -1, math.inf
    dfn = scene.defenders
    for j in range(len(dfn)):
        for (x, y), z, t in zip(points, heights, t_contest, strict=True):
            if not _can_play(bool(dfn.is_gk[j]), x, y, z, consts):
                continue
            r = float(reach_time_pairs(dfn, np.array([j]), np.array([[x, y]]), consts.reaction)[0])
            if r - t < best:
                best_j, best = j, r - t
    return best_j, best


def _dt(margin: float) -> str:
    tenths = int(math.floor(abs(margin) * 10 + 0.5)) * (1 if margin >= 0 else -1)
    if tenths == 0:
        return "+0.0"
    return f"{'+' if tenths > 0 else '-'}{abs(tenths) / 10:.1f}"


def _obstacle(j: int, margin: float, names: list[str]) -> str:
    if j < 0 or margin > CLEAR_MARGIN:
        return "clear"
    return f"{names[j]}:{_dt(margin)}s"


def _keeper_crossing(keeper: np.ndarray, path: np.ndarray) -> tuple[np.ndarray, float] | None:
    """Where and when ``path`` first crosses the line through ``keeper`` parallel to the goal line, interpolated
    between the samples around it; ``None`` when the kick starts on or past that line or never reaches it."""
    if path[0, 0] >= keeper[0]:
        return None
    for s in range(1, len(path)):
        if path[s, 0] >= keeper[0]:
            u = min(max((keeper[0] - path[s - 1, 0]) / max(path[s, 0] - path[s - 1, 0], 1e-9), 0.0), 1.0)
            at = path[s - 1] + u * (path[s] - path[s - 1])
            t = float(SAMPLE_TIMES[s - 1]) + u * float(SAMPLE_TIMES[s] - SAMPLE_TIMES[s - 1])
            return at, t
    return None


def _shot_contester(scene: Scene, path: np.ndarray, consts) -> tuple[int, float]:
    """Defender row and ``t_agent - t_ball`` of the tightest contester of the shot ``path``, one defender and one
    sample at a time. An outfield player lunges to block at a sample after the kick and before the goal line with the
    ball at a playable height: ``block_reaction`` plus the distance beyond ``block_reach`` at ``block_lunge_speed``,
    against the sample time. The goalkeeper saves where the ball crosses his plane (the line through him parallel to
    the goal line) inside the goal line and within his reach height: his dive time over the lateral distance there
    (``keeper_need_time``) against the crossing time. A keeper who cannot save is no contester."""
    best_j, best = -1, math.inf
    dfn = scene.defenders
    for j in range(len(dfn)):
        q = dfn.pos[j]
        if dfn.is_gk[j]:
            crossing = _keeper_crossing(q, path)
            if crossing is None:
                continue
            at, t = crossing
            if at[0] > PITCH_X + 1e-6 or at[2] > consts.keeper_reach_height:
                continue
            lateral = math.hypot(at[0] - q[0], at[1] - q[1])
            margin = float(keeper_need_time(np.array([lateral]), consts)[0]) - t
            if margin < best:
                best_j, best = j, margin
            continue
        for s in range(1, len(path)):
            if path[s, 0] >= PITCH_X:
                break
            if path[s, 2] > consts.playable_height:
                continue
            gap = math.hypot(path[s, 0] - q[0], path[s, 1] - q[1])
            margin = consts.block_reaction + max(0.0, gap - consts.block_reach) / consts.block_lunge_speed
            margin -= float(SAMPLE_TIMES[s])
            if margin < best:
                best_j, best = j, margin
    return best_j, best


def _shot_tags(scene: Scene, option: Option, label, names: list[str], engine, tree=None) -> tuple[str, str, str]:
    """A shot: the launch the engine scores, re-placed through its aim; its contester by the engine's shot contest
    (``_shot_contester``); ``dead`` when the restarts in its event ``tree`` (``_shot_restart``; without trees, the
    untouched miss) reach ``DEAD_SHARE`` of its failure mass."""
    consts = engine.consts
    ball = BALL_TYPES[option.ball_type]
    spread = engine._shot_spread(scene, option, ball)
    if spread is None or not label.feasible:
        return "clear", "direct_win", "loss"
    if label.launch != spread.launch:
        raise ValueError(f"the label's launch {label.launch} is not the scored launch {spread.launch}")
    grid, _ = launch_table(ball.name, consts)
    row = [r for r in range(len(grid)) if (float(grid[r, 0]), float(grid[r, 1])) == spread.launch]
    if len(row) != 1:
        raise ValueError(f"{len(row)} launch-table rows match {spread.launch}")
    origin = scene.ball.astype(float)
    goal_point = np.array([[PITCH_X, spread.shot.aim[0]]])
    path = place_paths(ball.name, np.array(row), origin, goal_point, consts).pos[0]
    j, margin = _shot_contester(scene, path, consts)
    if tree is None:
        modes = label.fail_modes or {}
        ended, failed = modes["off_target"], sum(modes.values())
    else:
        ended, failed = _shot_restart(tree)
    if label.c < 0:
        down = "net_pos"
    elif failed > 0 and ended >= DEAD_SHARE * failed:
        down = "dead"
    else:
        down = "loss"
    return _obstacle(j, margin, names), "direct_win", down


def _pass_tags(scene: Scene, option: Option, label, names: list[str], consts, restart: tuple[float, float] = (0.0, 0.0)
               ) -> tuple[str, str, str]:  # fmt: skip
    """A pass: the engine's chosen launch (the solved launch whose arrival and speed match the label). ``restart`` is
    ``(restart mass, failure mass)`` from its event tree (``_pass_restart``): ``dead`` from ``DEAD_SHARE`` up."""
    ball = BALL_TYPES[option.ball_type]
    if not label.feasible:
        return "clear", "low", "loss"
    origin = scene.ball.astype(float)
    aim = np.asarray(option.aim, float)
    idx = candidate_launches(ball.name, float(np.hypot(*(aim - origin))), consts)
    idx, placed, speeds = solved_launches(ball.name, idx, origin, aim, consts)
    arrival = np.array(label.arrival)
    k_arr = int(round(label.arrival_time / 0.05))
    angles = launch_table(ball.name, consts)[0][idx, 1]
    # Speed and angle name the launch: a pass nobody reaches arrives at the kick (sample 0) on every launch.
    rows = [r for r in range(len(idx)) if abs(speeds[r] - label.launch[0]) < 1e-9
            and abs(float(angles[r]) - label.launch[1]) < 1e-9
            and np.allclose(placed.pos[r, k_arr, :2], arrival, atol=1e-9)]  # fmt: skip
    if len(rows) != 1:
        raise ValueError(f"{len(rows)} launches match the engine's label of {option}")
    path = placed.pos[rows[0]]
    receiver = int(label.receiver)
    # Arrival at the kick means nobody reaches the ball: the path is contested with no receiver to wait for. A
    # defender plays the ball only while it is in play: after the kick, and before its first sample off the pitch,
    # where the event tree's restart ends the play.
    end = k_arr + 1 if k_arr > 0 else len(path)
    t_contest = np.array([float(SAMPLE_TIMES[s]) for s in range(end)])
    if k_arr > 0:
        t_recv = float(reach_time_pairs(scene.attackers, np.array([receiver]), arrival[None], consts.reaction)[0])
        t_contest[-1] = max(t_contest[-1], t_recv)
    last = 0
    while last + 1 < end and 0 <= path[last + 1, 0] <= PITCH_X and 0 <= path[last + 1, 1] <= PITCH_Y:
        last += 1
    j, margin = _tightest(scene, path[1 : last + 1, :2], path[1 : last + 1, 2], t_contest[1 : last + 1], consts)
    beaten = _bypassed(scene, arrival, label.arrival_time, consts)
    control = pitch_control_disc(scene, arrival, consts)
    upside = f"high:{beaten}" if beaten >= 1 else ("open" if control >= OPEN_CONTROL else "low")
    if label.offside:
        return "rule_block", upside, "dead"
    out = evaluate_passes(scene, placed.take([rows[0]]), np.array([ball.control]), consts, PASS_SAMPLES,
                          np.array([receiver]))  # fmt: skip
    mass = {int(s): float(m) for s, m in zip(out.samples, out.intercept[0], strict=True) if s <= k_arr}
    at = max(mass, key=lambda s: (mass[s], -s)) if sum(mass.values()) > 0 else k_arr
    loss = path[at, :2]
    oop = attackers_out_of_position(scene, loss, consts)
    down = f"exposed:{oop}" if oop >= 1 and loss[0] < THREAT_X else "loss"
    if restart[1] > 1e-12 and restart[0] >= DEAD_SHARE * restart[1]:
        down = "dead"
    return _obstacle(j, margin, names), upside, down


def expected_targets(shown: ShownDecision) -> list[str]:
    """Per option, the disagreement of its printed target word with the printed facts (empty when it agrees).
    ``T<k>``: a pass naming a listed teammate (a counterfactual twin keeps its base's option lines while the receiver
    moves, PRD §6.2, so the aim is not held to his printed position). ``ahead:T<k>``: a pass into his printed run:
    speeds shown, his printed speed at least ``AHEAD_MIN_SPEED`` and the aim ahead of his printed position along his
    printed velocity. ``space:box``: a pass at the open box point.
    ``goal``: a shot."""
    out = []
    for option, word in zip(shown.options, shown.targets, strict=True):
        shot = BALL_TYPES[option.ball_type].is_shot
        name = word.removeprefix("ahead:")
        mate = shown.players.get(name) if name.startswith("T") else None
        why = ""
        if word == "goal" or shot:
            why = "" if word == "goal" and shot and option.aim is None else "is not a shot at goal"
        elif word == "space:box":
            box = (PITCH_X - 9.0, GOAL_Y)
            why = "" if all(abs(a - b) <= 1e-9 for a, b in zip(option.aim, box, strict=True)) else "misses the box"
        elif mate is None:
            why = "names no listed teammate"
        elif word != name:
            speed = math.hypot(mate.vx, mate.vy)
            ahead = (option.aim[0] - mate.x) * mate.vx + (option.aim[1] - mate.y) * mate.vy
            if shown.speeds_hidden:
                why = "has no printed run (speeds hidden)"
            elif speed < AHEAD_MIN_SPEED:
                why = f"runs at {speed:.2f} m/s, below the {AHEAD_MIN_SPEED} m/s of a lead pass"
            elif ahead <= 0:
                why = f"aim {option.aim} is not ahead of {name}'s printed run"
        out.append(f"target {word} {why}" if why else "")
    return out


def expected_tags(shown: ShownDecision, engine) -> list[tuple[str, str, str]]:
    """``(obstacle, upside, downside)`` of every option, recomputed on the scene the prompt shows."""
    scene, names = shown_scene(shown)
    kept: dict[str, list] = {"pass": [], "shot": []}
    labels = _keeping_trees(engine, kept).label(scene, shown.options)
    passes = [k for k, (o, lab) in enumerate(zip(shown.options, labels, strict=True))
              if not BALL_TYPES[o.ball_type].is_shot and lab.feasible]  # fmt: skip
    shots = [k for k, (o, lab) in enumerate(zip(shown.options, labels, strict=True))
             if BALL_TYPES[o.ball_type].is_shot and lab.feasible]  # fmt: skip
    if engine.trees is not None and (len(kept["shot"]) != len(shots) or len(kept["pass"]) != (1 if passes else 0)):
        raise ValueError(f"{len(kept['pass'])} pass and {len(kept['shot'])} shot trees for {len(passes)} passes and "
                         f"{len(shots)} shots")  # fmt: skip
    out = []
    for k, (option, label) in enumerate(zip(shown.options, labels, strict=True)):
        if BALL_TYPES[option.ball_type].is_shot:
            tree = kept["shot"][shots.index(k)] if kept["shot"] and k in shots else None
            out.append(_shot_tags(scene, option, label, names, engine, tree))
        else:
            restart = _pass_restart(kept["pass"][0], passes.index(k)) if kept["pass"] and k in passes else (0.0, 0.0)
            out.append(_pass_tags(scene, option, label, names, engine.consts, restart))
    return out


def _keeping_trees(engine, kept: dict[str, list]):
    """A copy of ``engine`` whose event trees append each pass tree and shot tree they build to ``kept``."""
    if engine.trees is None:
        return engine
    trees = engine.trees

    class Keeping(type(trees)):
        def pass_trees(self, *args, **kwargs):
            tree = super().pass_trees(*args, **kwargs)
            kept["pass"].append(tree)
            return tree

        def shot_tree(self, *args, **kwargs):
            tree = super().shot_tree(*args, **kwargs)
            kept["shot"].append(tree)
            return tree

    copy = Keeping(**{name: getattr(trees, name) for name in trees.__dataclass_fields__})
    return Engine(engine.consts, engine.model, copy, engine.futures)


def _race_split(race, rows: range | None) -> tuple[float, float]:
    """``(restart mass, all mass)`` of a loose-ball race, entry by entry, over the paths ``rows`` (``None``: all)."""
    ended = every = 0.0
    for r, us, them in zip(race.point_row, race.p_us, race.p_them, strict=True):
        if rows is None or int(r) in rows:
            every += float(us) + float(them)
    for r, m, line in zip(race.exit_row, race.exit_mass, race.exit_line, strict=True):
        if rows is None or int(r) in rows:
            every += float(m)
            ended += float(m) if str(line) in ("side_line", "far_line", "own_line") else 0.0
    return ended, every


def _pass_restart(trees, j: int) -> tuple[float, float]:
    """``(restart mass, failure mass)`` of feasible pass ``j`` in a pass tree, weighted as its cost is: clean
    interceptions (no restart), clearances out of play (a restart unless into a net) and the loose balls, which end
    as the race over their paths ends."""
    failed = sum(float(m) for m, o in zip(trees.clean_mass, trees.clean_owner, strict=True) if int(o) == j)
    ended = 0.0
    cleared = [(float(m), str(line)) for m, line, o in zip(trees.clear_mass, trees.clear_line, trees.clear_owner,
                                                           strict=True) if int(o) == j]  # fmt: skip
    if sum(m for m, _ in cleared) > 1e-9:
        failed += sum(m for m, _ in cleared)
        ended += sum(m for m, line in cleared if line in ("side_line", "far_line", "own_line"))
    loose = float(sum(trees.loose_mass[j]))
    if loose > 1e-9:
        r_end, r_all = _race_split(trees.race, range(*trees.spans[j]))
        failed += loose
        if r_all > 1e-12:
            ended += loose * r_end / r_all
    return ended, failed


def _shot_restart(tree) -> tuple[float, float]:
    """``(restart mass, failure mass)`` of a shot tree, weighted as its cost is: wide (a goal kick) and held, then the
    loose balls after the woodwork, a block or a parry, which end as their race ends."""
    failed = ended = 0.0
    for name, m, _ in tree.settled:
        failed += m
        ended += m if name == "wide" else 0.0
    if tree.race is not None:
        loose = sum(m for *_, m in tree.loose)
        r_end, r_all = _race_split(tree.race, None)
        failed += loose
        if r_all > 1e-12:
            ended += loose * r_end / r_all
    return ended, failed


def expected_audit(p, v, c, ev) -> tuple[str, str, str, str, str, str, str]:
    """``safe chal p num den p_break verdict`` from the printed numbers, in exact rational arithmetic; ``num/den`` is
    the pot-odds ratio ``(ev_S + c_R) / (v_R + c_R)``, written on every row (edge cases too)."""
    p, v, c, ev = ([Fraction(x) for x in col] for col in (p, v, c, ev))
    ids = range(len(p))
    s = min(ids, key=lambda a: (-p[a], -ev[a], a))
    r = min((a for a in ids if a != s), key=lambda a: (-ev[a], -v[a], a))
    ev_s, v_r, c_r, ev_r = ev[s], v[r], c[r], ev[r]
    if v_r + c_r <= Fraction(1, 10**6):
        brk, verdict = (">1.00" if ev_s + c_r > 0 else "0.00"), ("chal" if ev_r > ev_s else "safe")
    elif v_r <= ev_s:
        brk, verdict = ">1.00", "safe"
    elif ev_s + c_r <= 0:
        brk, verdict = "0.00", "chal"
    else:
        brk, verdict = _fmt2((ev_s + c_r) / (v_r + c_r)), ("chal" if ev_r > ev_s else "safe")
    return str(s + 1), str(r + 1), _fmt2(p[r]), _fmt2s(ev_s + c_r), _fmt2s(v_r + c_r), brk, verdict


def _fmt2(x: Fraction) -> str:
    """A non-negative rational at 2 decimals, half to even (the printed-number convention)."""
    cents = round(x * 100)
    return f"{cents // 100}.{cents % 100:02d}"


def _fmt2s(x: Fraction) -> str:
    """Signed, two decimals; a value that rounds to zero prints ``0.00``, never ``-0.00``."""
    body = _fmt2(abs(x))
    return ("-" if x < 0 and body != "0.00" else "") + body


def _number_checks(k: int, line: tuple, is_shot: bool) -> list[str]:
    """The printed numbers of one option line: ``ev`` from ``p v c`` exactly, ``p`` in [0, 1], ``v`` and a pass's
    ``c`` not negative, and a shot's ``v`` the goal value."""
    p, v, c, ev = (Fraction(x) for x in line[5:9])
    out = []
    if _fmt2s(p * v - (1 - p) * c) != line[8]:
        out.append(f"option {k}: ev expected {_fmt2s(p * v - (1 - p) * c)} written {line[8]}")
    if not 0 <= p <= 1:
        out.append(f"option {k}: p {line[5]} outside [0, 1]")
    if v < 0 or (c < 0 and not is_shot):
        out.append(f"option {k}: negative v or pass c ({line[6]}, {line[7]})")
    if is_shot and v != Fraction(f"{GOAL_VALUE:.1f}"):
        out.append(f"option {k}: shot v expected {GOAL_VALUE:.1f} written {line[6]}")
    return out


_TAG_LINE = re.compile(r"^(\d+) (\S+) (\S+) (\S+) (\S+)$")


def verify_tags(prompt_text: str, target_text: str, engine=None) -> list[str]:
    """``verify_written`` for a causal-tag drill row (PRD §6.4 Stage 1): the target is one ``<tags>`` block of
    ``id target obstacle upside downside`` lines, checked against the targets and tags recomputed from the printed
    prompt. An empty list is a pass."""
    if engine is None:
        engine = label_engine()
    try:
        shown = parse_prompt(prompt_text)
        lines = target_text.strip().splitlines()
        if len(lines) < 3 or lines[0] != "<tags>" or lines[-1] != "</tags>":
            raise ValueError("target is not one tags block")
        rows = [_TAG_LINE.match(x) for x in lines[1:-1]]
        if not all(rows):
            raise ValueError(f"tags block does not parse: {target_text!r}")
    except (ValueError, KeyError, IndexError) as exc:
        return [f"unparseable: {exc}"]
    got = [m.groups() for m in rows]
    if [int(x[0]) for x in got] != list(range(1, len(shown.options) + 1)):
        return [f"option IDs {' '.join(x[0] for x in got)} are not 1..{len(shown.options)}"]
    out: list[str] = [f"option {k}: {e}" for k, e in enumerate(expected_targets(shown), start=1) if e]
    try:
        want = expected_tags(shown, engine)
    except ValueError as exc:
        return [*out, f"unverifiable: {exc}"]
    for k, (line, tags) in enumerate(zip(got, want, strict=True), start=1):
        if line[1] != shown.targets[k - 1]:
            out.append(f"option {k}: target expected {shown.targets[k - 1]} written {line[1]}")
        for field, w, g in zip(("obstacle", "upside", "downside"), tags, line[2:5], strict=True):
            if w != g:
                out.append(f"option {k}: {field} expected {w} written {g}")
    return out


def verify_written(prompt_text: str, target_text: str, engine=None) -> list[str]:
    """Every disagreement between the target and a second calculation from the printed prompt; an empty list is a
    pass. A prompt or target that does not parse is a disagreement, and so is a prompt whose scored action the second
    calculation cannot place (``expected_tags`` raises). ``engine`` defaults to the label engine."""
    if engine is None:
        engine = label_engine()
    try:
        shown = parse_prompt(prompt_text)
        lines, audit, choice = _parse_target(target_text)
    except (ValueError, KeyError, IndexError) as exc:
        return [f"unparseable: {exc}"]
    if [int(x[0]) for x in lines] != list(range(1, len(shown.options) + 1)):
        return [f"option IDs {' '.join(x[0] for x in lines)} are not 1..{len(shown.options)}"]
    out: list[str] = [f"option {k}: {e}" for k, e in enumerate(expected_targets(shown), start=1) if e]
    try:
        want = expected_tags(shown, engine)
    except ValueError as exc:  # the second calculation cannot place the scored action: a disagreement, not a crash
        return [*out, f"unverifiable: {exc}"]
    for k, (line, option, tags) in enumerate(zip(lines, shown.options, want, strict=True), start=1):
        if line[1] != shown.targets[k - 1]:
            out.append(f"option {k}: target expected {shown.targets[k - 1]} written {line[1]}")
        for field, w, got in zip(("obstacle", "upside", "downside"), tags, line[2:5], strict=True):
            if w != got:
                out.append(f"option {k}: {field} expected {w} written {got}")
        out += _number_checks(k, line, BALL_TYPES[option.ball_type].is_shot)
    cols = list(zip(*[(x[5], x[6], x[7], x[8]) for x in lines], strict=True))
    want_audit = expected_audit(*cols)
    fields = ("safe", "chal", "p", "ratio_num", "ratio_den", "p_break", "verdict")
    for field, w, got in zip(fields, want_audit, audit, strict=True):
        if w != got:
            out.append(f"audit {field} expected {w} written {got}")
    picked = int(want_audit[1] if want_audit[6] == "chal" else want_audit[0])
    evs = [Fraction(x[8]) for x in lines]
    best = [k for k, e in enumerate(evs, start=1) if e == max(evs)]
    if choice != picked or best != [choice]:
        out.append(f"choice expected verdict {picked} and the one best ev {best} written {choice}")
    return out
