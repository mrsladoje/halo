"""An independent second calculation of every row's causal tags and audit line (PRD §6.3), for the generator to run
on every row it writes.

It shares no code with ``causal_tags`` or ``reward`` beyond the engine primitives that define the physics: it reads
the receiver, arrival and offside flag from ``Engine.label`` (the engine's own launch search, not the tagger's
replica), recomputes reach margins one defender and one point at a time, parses the target text with its own
grammar, and redoes the audit in exact rational arithmetic on the printed numbers.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from halo_sport.causal_tags import CLEAR_MARGIN, OPEN_CONTROL, SHOT_SPEED, THREAT_X
from halo_sport.kscev import (
    BALL_TYPES,
    BOX_DEPTH,
    BOX_HALF_WIDTH,
    GOAL_Y,
    PASS_SAMPLES,
    PITCH_X,
    SAMPLE_TIMES,
    Scene,
    Team,
    attackers_out_of_position,
    candidate_launches,
    evaluate_passes,
    goal_side_targets,
    pitch_control_disc,
    reach_time_pairs,
    solved_launches,
)

_LINE = re.compile(r"^(\d+) (\S+) (\S+) (\S+) (-?\d+\.\d\d) (-?\d+\.\d) (-?\d+\.\d) (-?\d+\.\d\d)$")
_AUDIT = re.compile(r"^audit safe=(\d+) chal=(\d+) p=(\d\.\d\d) p_break=(>1\.00|\d+\.\d\d) verdict=(chal|safe)$")


@dataclass(frozen=True)
class Disagreement:
    option: int | None  # 1-based option ID, ``None`` for the audit and choice lines
    field: str
    expected: str
    written: str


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


def _parse(target: str) -> tuple[list[tuple], tuple, int]:
    lines = target.strip().splitlines()
    if lines[0] != "<decision>" or lines[-1] != "</decision>":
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


def shown_scene(decision) -> tuple[Scene, list[str]]:
    """The scene the prompt shows, rebuilt from the prompt IDs (the passer first, then teammates and opponents by
    ID), and the prompt ID of each defender row."""
    you = decision.perception.you
    hidden = decision.perception.speeds_hidden

    def team(prefix: str, first=()):
        names = sorted((n for n in decision.ids if n.startswith(prefix)), key=lambda n: int(n[1:]))
        players = [*first, *(decision.ids[n] for n in names)]
        pos = [[q.x, q.y] for q in players]
        vel = [[0.0, 0.0] if hidden else [q.vx, q.vy] for q in players]
        gk = next((k for k, q in enumerate(players) if q.is_gk), None)
        return Team.build(np.array(pos, float).reshape(-1, 2), np.array(vel, float).reshape(-1, 2), gk=gk), names

    att, _ = team("T", (you,))
    dfn, names = team("O")
    return Scene(att, dfn, 0, None if decision.offside else math.inf), names


def expected_tags(scene, option, label, key_c: float, names: list[str], consts) -> tuple[str, str, str]:
    """The tags of one option recomputed from the engine's own label on the perceived scene."""
    ball = BALL_TYPES[option.ball_type]
    if ball.is_shot:
        speed = label.launch[0] if label.launch is not None else SHOT_SPEED
        origin = scene.ball.astype(float)
        goal = np.array([PITCH_X, GOAL_Y])
        dist = float(np.linalg.norm(goal - origin))
        t_end = dist / speed
        n = int(math.floor(t_end / 0.05 + 1e-9)) + 1
        ts = [k * 0.05 for k in range(n)]
        if ts[-1] < t_end - 1e-12:
            ts.append(t_end)
        pts = np.array([origin + (goal - origin) * min(1.0, t * speed / dist) for t in ts])
        j, margin = _tightest(scene, pts, np.zeros(len(ts)), np.array(ts), consts)
        modes = label.fail_modes or {}
        fail = sum(modes.values())
        if Fraction(f"{key_c:.1f}") < 0:
            down = "net_pos"
        elif fail > 0 and modes["off_target"] >= 0.5 * fail:
            down = "dead"
        else:
            down = "loss"
        return _obstacle(j, margin, names), "direct_win", down
    if not label.feasible:
        return "clear", "low", "loss"
    # The engine's chosen launch: the solved launch whose arrival point and receiver match the label.
    origin = scene.ball.astype(float)
    aim = np.asarray(option.aim, float)
    idx = candidate_launches(ball.name, float(np.hypot(*(aim - origin))), consts)
    idx, placed, speeds = solved_launches(ball.name, idx, origin, aim, consts)
    arrival = np.array(label.arrival)
    k_arr = int(round(label.arrival_time / 0.05))
    rows = [r for r in range(len(idx)) if abs(speeds[r] - label.launch[0]) < 1e-9
            and np.allclose(placed.pos[r, k_arr, :2], arrival, atol=1e-9)]  # fmt: skip
    if len(rows) != 1:
        raise ValueError(f"{len(rows)} launches match the engine's label of {option}")
    path = placed.pos[rows[0]]
    receiver = int(label.receiver)
    t_contest = np.array([float(SAMPLE_TIMES[s]) for s in range(k_arr + 1)])
    t_recv = float(reach_time_pairs(scene.attackers, np.array([receiver]), arrival[None], consts.reaction)[0])
    t_contest[-1] = max(t_contest[-1], t_recv)
    j, margin = _tightest(scene, path[: k_arr + 1, :2], path[: k_arr + 1, 2], t_contest, consts)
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
    return _obstacle(j, margin, names), upside, down


def expected_audit(p, v, c, ev) -> tuple[str, str, str, str, str]:
    """``safe chal p p_break verdict`` from the printed numbers, in exact rational arithmetic."""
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
    return str(s + 1), str(r + 1), _fmt2(p[r]), brk, verdict


def _fmt2(x: Fraction) -> str:
    """A non-negative rational at 2 decimals, half to even (the printed-number convention)."""
    cents = round(x * 100)
    return f"{cents // 100}.{cents % 100:02d}"


def verify(decision, row: dict, engine) -> list[Disagreement]:
    """Every disagreement between ``row``'s target and the second calculation; an empty list is a pass."""
    from_scene, names = shown_scene(decision)
    labels = engine.label(from_scene, decision.options)
    consts = engine.consts
    lines, audit, choice = _parse(row["target"])
    out: list[Disagreement] = []
    if [int(x[0]) for x in lines] != list(range(1, len(decision.options) + 1)):
        out.append(Disagreement(None, "ids", "1..K", " ".join(x[0] for x in lines)))
    for k, (line, option, label, key) in enumerate(zip(lines, decision.options, labels, decision.keys, strict=True)):
        want = expected_tags(from_scene, option, label, key.c, names, consts)
        for field, w, got in zip(("obstacle", "upside", "downside"), want, line[1:4], strict=True):
            if w != got:
                out.append(Disagreement(k + 1, field, w, got))
        agent = line[1].split(":")[0]
        if ":" in line[1] and agent not in decision.ids:
            out.append(Disagreement(k + 1, "obstacle agent listed", "listed", agent))
        p, v, c = (f"{x:.{d}f}".replace("-0.0", "0.0") if f"{x:.{d}f}" in ("-0.0", "-0.00") else f"{x:.{d}f}"
                   for x, d in ((key.p, 2), (key.v, 1), (key.c, 1)))  # fmt: skip
        ev = Fraction(p) * Fraction(v) - (1 - Fraction(p)) * Fraction(c)
        for field, w, got in (("p", p, line[4]), ("v", v, line[5]), ("c", c, line[6]), ("ev", _fmt2s(ev), line[7])):
            if w != got:
                out.append(Disagreement(k + 1, field, w, got))
    cols = list(zip(*[(x[4], x[5], x[6], x[7]) for x in lines], strict=True))
    want = expected_audit(*cols)
    for field, w, got in zip(("safe", "chal", "p", "p_break", "verdict"), want, audit, strict=True):
        if w != got:
            out.append(Disagreement(None, f"audit {field}", w, got))
    picked = int(want[1] if want[4] == "chal" else want[0])
    best = int(np.argmax([key.ev for key in decision.keys])) + 1
    if choice != picked or choice != best:
        out.append(Disagreement(None, "choice", f"verdict {picked}, best {best}", str(choice)))
    return out


def _fmt2s(x: Fraction) -> str:
    """Signed, two decimals; a value that rounds to zero prints ``0.00``, never ``-0.00``."""
    body = _fmt2(abs(x))
    return ("-" if x < 0 and body != "0.00" else "") + body
