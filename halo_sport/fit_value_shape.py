"""Fit the defence-shape terms of ``V`` and ``C`` on the calibration matches with ``Ŝ`` (PRD §6.1 "Value and cost").

    python -m halo_sport.fit_value_shape [--workers 8]

For each source of the scene (the frame at the pass with reach times counted from it, calibrated physics, the
learned movement model): ``β_v`` by logistic regression of an own shot within 10 s on ``DefendersBeaten`` minus its
xT-cell mean, with ``ln(xT × PC_att)`` as a fixed offset, on completed passes; ``β_c`` the same way on turnovers
(opponent shot within 10 s, ``DefendersOutOfPosition``, offset ``ln xT_opp``); then ``Z_v`` (the cell mean of
``PC_att × exp(β_v DefendersBeaten)`` over the completed passes, so an average pass keeps its xT value) and ``Z_c``
(the cell mean of ``exp(β_c DefendersOutOfPosition)`` over the turnovers). Writes ``halo_sport/fitted/value_shape.json``.

A completed pass is featured where label generation values it: at the plan's reception point, time and xT cell
(``kscev`` ``_pass_label``), not at the observed endpoint; its observed shot outcome stays the supervision. A turnover
needs the pass's intended target: without one (or with no plan to it) the turnover is excluded and counted. Every fit
pools its rows with their exact left-right reflection (cell column ``iy -> XT_SHAPE[1] - 1 - iy``), so ``Z_v`` and
``Z_c`` are symmetric by construction. The artifact records the SHA-256 of its inputs, weights and code.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from halo_sport import oracle
from halo_sport import tracking_data as td
from halo_sport.calibration import GROUND_TYPES, HIGH_TYPES
from halo_sport.decision import movement_draw
from halo_sport.kscev import (
    PITCH_X,
    PITCH_Y,
    SAMPLE_TIMES,
    XT_SHAPE,
    EngineConstants,
    ValueModel,
    attackers_out_of_position,
    defenders_beaten,
    fitted_constants,
    pitch_control_disc,
    xt_cell,
)
from halo_sport.movement import (
    HISTORY_S,
    N_PATH,
    PATH_DT,
    PHYSICS,
    POSSESSION_OURS,
    POSSESSION_THEIRS,
    SPREAD,
    WEIGHTS,
    BallPath,
    CalibratedPhysics,
    Contest,
    MovementModel,
    PassFutures,
    SceneContext,
    contest_players,
    pass_plan,
    past_interp,
)
from halo_sport.movement_data import HZ, VEL_FRAMES, idsse_roster, last_owner, load_match, slot_offsets

OUT = Path(__file__).parent / "fitted" / "value_shape.json"
SAMPLES = td.CACHE / "oracle" / "samples.json"
MIN_CELL = 30
SOURCES = ("frame", "physics", "learned")


def _say(text: str) -> None:
    sys.stderr.write(f"{text}\n")
    sys.stderr.flush()


# --------------------------------------------------------------------------------------------------------------------
# Real passes, turnovers and the receiver's next choice from the SkillCorner dynamic events
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Possession:
    frame_start: int
    frame_end: int
    player: int
    team: int
    end_type: str
    outcome: str
    target: int
    sign: int


@dataclass(frozen=True)
class PassEvent:
    """A real pass and what came of it. ``end`` is the frame where the next player takes the ball (``taker``, on our
    team when ``completed``); ``shot_for`` and ``shot_against`` are shots within ``oracle.SHOT_WINDOW_S`` of ``end``;
    ``choice`` is the receiver's next action: a teammate's column, ``-2`` for a shot, or ``-1`` for anything else (he
    kept the ball or lost it)."""

    match_id: str
    frame: int
    passer: int
    sign: int
    completed: bool
    end: int
    taker: int
    shot_for: bool
    shot_against: bool
    choice: int
    target: int = -1


def possessions(match_id: str, track: td.Tracking) -> list[Possession]:
    col = {pid: i for i, pid in enumerate(track.player_ids)}
    out, seen = [], set()
    with (td._sc_dir(match_id) / f"{match_id}_dynamic_events.csv").open() as f:
        for row in csv.DictReader(f):
            if row["event_type"] != "player_possession" or row["event_id"] in seen or row["player_id"] not in col:
                continue
            seen.add(row["event_id"])
            player = col[row["player_id"]]
            out.append(
                Possession(
                    int(row["frame_start"]),
                    int(row["frame_end"]),
                    player,
                    int(track.team[player]),
                    row["end_type"],
                    row["pass_outcome"],
                    col.get(row["player_targeted_id"], -1),
                    1 if row["attacking_side"] == "left_to_right" else -1,
                )
            )
    return sorted(out, key=lambda p: p.frame_start)


def pass_events(match_id: str, track: td.Tracking) -> list[PassEvent]:
    poss = possessions(match_id, track)
    shots = [(p.frame_end, p.team) for p in poss if p.end_type == "shot"]
    window = round(oracle.SHOT_WINDOW_S * track.fps)
    out = []
    for i, p in enumerate(poss[:-1]):
        if p.end_type != "pass" or p.outcome not in ("successful", "unsuccessful"):
            continue
        nxt = next((q for q in poss[i + 1 :] if q.frame_start > p.frame_end), None)
        if nxt is None or track.period[nxt.frame_start] != track.period[p.frame_end]:
            continue
        completed = nxt.team == p.team
        if completed != (p.outcome == "successful"):
            continue
        if not 0 < nxt.frame_start - p.frame_end <= (N_PATH - 1):
            continue
        choice = -1
        if completed and nxt.end_type == "shot":
            choice = -2
        elif completed and nxt.end_type == "pass" and nxt.target >= 0:
            choice = nxt.target
        out.append(
            PassEvent(
                match_id,
                p.frame_end,
                p.player,
                p.sign,
                completed,
                nxt.frame_start,
                nxt.player,
                oracle.shot_within(shots, p.team, nxt.frame_start, window, track.period),
                oracle.shot_within(shots, 1 - p.team, nxt.frame_start, window, track.period),
                choice,
                p.target,
            )
        )
    return out


# --------------------------------------------------------------------------------------------------------------------
# Scenes and futures of real passes
# --------------------------------------------------------------------------------------------------------------------

_CACHE: dict = {}


def match_state(match_id: str):
    """Tracking, the 10 Hz match's slots and transition clock, and the tracking column of each 10 Hz player column
    (``-1`` for referees and the ball's own rows), cached per process. SkillCorner or IDSSE."""
    if match_id not in _CACHE:
        idsse = match_id in td.IDSSE_MATCHES
        track = td.idsse_tracking(match_id) if idsse else td.skillcorner_tracking(match_id)
        m = load_match(match_id)
        lpt, clock = last_owner(m.owner)
        slots, _ = slot_offsets(m, lpt)
        if idsse:
            roster = idsse_roster(match_id)
            cols = np.array([i for i, p in enumerate(track.player_ids) if p in roster])
        else:
            cols = np.flatnonzero(track.team >= 0)
        to_m = np.full(len(track.team), -1)
        to_m[cols] = np.arange(len(cols))
        _CACHE[match_id] = (track, slots, clock, to_m)
    return _CACHE[match_id]


def engine_constants() -> tuple[EngineConstants, dict]:
    fitted = json.loads((Path(__file__).parent / "fitted" / "constants.json").read_text())
    # No position groups: every player has the IDSSE population limits of ``EngineConstants`` (``player_limits``),
    # as in the labels (PRD §4).
    return fitted_constants(fitted), {}


@dataclass(frozen=True)
class RealScene:
    """A real pass as the engine sees it: the scene at the release, its context, the real ball path from the
    release, the end point (reception or interception) in the turned frame, the contest players the engine picks
    live for a pass to that point, the real taker's scene index (``-1`` when not in the scene), and the engine's
    plan of that pass (``PassPlan``)."""

    scene: object
    context: SceneContext
    path: BallPath
    point: np.ndarray
    t_end: float
    contest: list[Contest]
    taker: int
    plan: object
    aim: np.ndarray | None = None


def scene_context(match_id: str, frame: int, sign: float, att_cols, def_cols) -> SceneContext:
    """The movement model's context of a tracking frame (SkillCorner or IDSSE, any frame rate), turned by ``sign``;
    columns are tracking columns in scene order."""
    track, slots, clock, to_m = match_state(match_id)
    factor = track.fps / HZ
    f10 = min(int(np.floor(frame / factor + 1e-9)), len(slots) - 1)
    prev = max(frame - int(round(VEL_FRAMES * factor)), 0)
    ball_vel = (track.ball[frame] - track.ball[prev]).astype(float) * track.fps / max(frame - prev, 1)
    ball_vel = np.nan_to_num(ball_vel) * np.array([sign, sign, 1.0])
    att_m, def_m = to_m[np.asarray(att_cols)], to_m[np.asarray(def_cols)]
    if (att_m < 0).any() or (def_m < 0).any():
        raise ValueError(f"{match_id} frame {frame}: a scene column is not a rostered player")
    cols = np.concatenate([np.asarray(att_cols), np.asarray(def_cols)])
    back = max(frame - int(round(HISTORY_S * track.fps)), 0)
    past = (track.pos[frame, cols] - track.pos[back, cols]).astype(float) * sign
    vel = (track.pos[frame, cols] - track.pos[prev, cols]).astype(float) * sign * track.fps / max(frame - prev, 1)
    past = np.where(np.isnan(past), np.nan_to_num(vel) * HISTORY_S, past)
    return SceneContext(
        slots[f10, att_m] * sign,
        slots[f10, def_m] * sign,
        float(clock[f10]),
        ball_vel,
        float(np.nan_to_num(track.ball[frame, 2])),
        past_disp=past,
    )


# Why ``real_scene_or_reason`` gives no scene.
MISSING_TRACKING = "missing_tracking"
NO_TARGET = "turnover_without_intended_target"
NO_PLAN_TO_TARGET = "turnover_without_plan_to_target"
NO_PLAN = "no_plan_to_endpoint"
# The passer has no finite position and velocity at the release (``Tracking.present``): ``tracking_data.scene_at``
# has no passer to build the scene around, so the pass is excluded and counted, never raised on.
PASSER_ABSENT = "passer_not_tracked_at_release"


def real_scene(ev: PassEvent, consts: EngineConstants, kin: dict) -> RealScene | None:
    """``real_scene_or_reason``, with ``None`` for every reason a pass has no scene."""
    found = real_scene_or_reason(ev, consts, kin)
    return None if isinstance(found, str) else found


def real_scene_or_reason(ev: PassEvent, consts: EngineConstants, kin: dict) -> RealScene | str:
    """The engine's view of a real pass (any frame rate), or why there is none: the passer or the ball is missing up
    to the end, the passer has no finite position and velocity at the release (``PASSER_ABSENT``), a turnover has no usable intended target or no ball type reaches it, or no ball type reaches a
    completed pass's end point. A turnover's plan aims only at the intended target, never at the observed
    interception. The ball path reads only detected samples at or before each token."""
    track, slots, clock, to_m = match_state(ev.match_id)
    f = ev.frame
    if np.isnan(track.pos[[f, ev.end], ev.passer, 0]).any() or np.isnan(track.ball[f : ev.end + 1, 0]).any():
        return MISSING_TRACKING
    # ``Tracking.present`` for the passer alone: a finite position and a finite velocity (no fill) at the release.
    if not np.isfinite(td.Tracking.velocity(track, f, fill=False)[ev.passer]).all():
        return PASSER_ABSENT
    sm = td.scene_at(track, f, ev.passer, ev.sign, consts, kin)
    centre = np.array([PITCH_X / 2, PITCH_Y / 2])
    last = int(np.flatnonzero(track.period == track.period[f])[-1])
    rows = np.arange(f, min(f + int(np.ceil((N_PATH - 1) * PATH_DT * track.fps)), last) + 1)
    ball = track.ball[rows].astype(float)
    xyz = np.column_stack([(ball[:, :2] - centre) * ev.sign + centre, ball[:, 2]])
    seen = np.isfinite(xyz).all(axis=1)
    grid = np.arange(N_PATH) * PATH_DT
    xyz = past_interp(grid, (rows[seen] - f) / track.fps, xyz[seen])
    t_end = (ev.end - f) / track.fps
    owner = POSSESSION_OURS if ev.completed else POSSESSION_THEIRS
    path = BallPath.from_samples(xyz, PATH_DT, t_end, owner)
    end_ball = track.ball[ev.end, :2].astype(float)
    point = np.clip((end_ball - centre) * ev.sign + centre, (0.0, 0.0), (PITCH_X, PITCH_Y))
    aim = point
    if not ev.completed:
        if not (ev.target >= 0 and ev.target != ev.passer and np.isfinite(track.pos[f, ev.target]).all()):
            return NO_TARGET
        aim = np.clip((track.pos[f, ev.target] - centre) * ev.sign + centre, (0.0, 0.0), (PITCH_X, PITCH_Y))
    found = pass_plan(consts, sm.scene, aim, GROUND_TYPES + HIGH_TYPES)
    if found is None:
        return NO_PLAN if ev.completed else NO_PLAN_TO_TARGET
    plan = found[1]
    contest = contest_players(sm.scene, plan.path, plan.samples, plan.intercept, plan.receiver, plan.arrival, consts)
    context = scene_context(ev.match_id, f, ev.sign, sm.att_cols, sm.def_cols)
    taker = np.flatnonzero((sm.att_cols if ev.completed else sm.def_cols) == ev.taker)
    return RealScene(sm.scene, context, path, point, t_end, contest, int(taker[0]) if len(taker) else -1, plan, aim)


def sample_event(s: oracle.Sample) -> PassEvent:
    """An oracle sample as a ``PassEvent``: its shot outcome is the oracle's (from the reception or interception)."""
    done = s.kind == "pass"
    return PassEvent(s.match_id, s.kick_row, s.passer, s.sign, done, s.end_row, s.end_col, done and s.shot,
                     not done and s.shot, -1, s.target)  # fmt: skip


_MODELS: dict = {}


def real_future(source: str, rs: RealScene, consts: EngineConstants):
    """``Ŝ`` of a real pass from one source (``None`` for the frame), cached models per process."""
    if source == "frame":
        return None
    if source not in _MODELS:
        _MODELS[source] = MovementModel.load(consts=consts) if source == "learned" else CalibratedPhysics.load()
    model = _MODELS[source]
    if source == "learned":
        return model.future(rs.scene, rs.path, context=rs.context, contest=rs.contest)
    return model.futures(rs.scene, [rs.path], rs.context, [rs.contest], consts)[0]


def label_future(source: str, rs: RealScene, consts: EngineConstants, seed: int):
    """``Ŝ`` of a real pass as label generation builds it (``None`` for the frame): ``PassFutures`` over the engine's
    plan of the pass, and for the learned model one hidden-state draw (``decision.movement_draw``) from ``seed``."""
    if source == "frame":
        return None
    if source not in _MODELS:
        _MODELS[source] = MovementModel.load(consts=consts) if source == "learned" else CalibratedPhysics.load()
    draw = movement_draw(rs.scene, np.random.default_rng(seed)) if source == "learned" else None
    return PassFutures(_MODELS[source], consts, rs.context, draw)(rs.scene, [rs.plan])[0]


def event_seed(ev: PassEvent) -> int:
    """A fixed seed per real pass, so a refit draws the same hidden states."""
    return zlib.crc32(f"{ev.match_id}:{ev.frame}".encode())


def resolve_query_ball(query, grid: np.ndarray) -> np.ndarray:
    """The query's ball on ``grid`` from the detected samples at or before each grid time only (``past_interp``);
    before the first detected sample, and with none, the ball is at the scene's ball."""
    times = np.asarray(query.ball_times, float)
    xyz = np.asarray(query.ball_xyz, float)
    seen = np.isfinite(xyz).all(axis=1)
    start = np.append(query.scene.ball, 0.0)
    if not seen.any():
        return np.tile(start, (len(grid), 1))
    out = past_interp(grid, times[seen], xyz[seen])
    out[grid < times[seen][0] - 1e-9] = start
    return out


class QueryFuture:
    """A ``factory(query) -> SceneFuture`` over a ``MovementQuery`` (``scene``, ``track``, ``frame``,
    ``attack_sign``, ``att_cols``, ``def_cols``, ``ball_times``, ``ball_xyz``): ``"learned"`` gives futures with
    ``covariance(t)``, ``"physics"`` the calibrated-physics fallback. The attackers control the ball at the last sample; no contest players."""

    def __init__(self, source: str, consts: EngineConstants):
        self.source = source
        self.consts = consts
        self.model = MovementModel.load(consts=consts) if source == "learned" else CalibratedPhysics.load()

    def __call__(self, query):
        grid = np.arange(N_PATH) * PATH_DT
        xyz = resolve_query_ball(query, grid)
        path = BallPath.from_samples(xyz, PATH_DT, float(grid[-1]), POSSESSION_OURS)
        context = scene_context(query.track.match_id, query.frame, query.attack_sign, query.att_cols, query.def_cols)
        if self.source == "learned":
            return self.model.futures(query.scene, [path], context, covariance=True)[0]
        return self.model.futures(query.scene, [path], context, [None], self.consts)[0]


def reception(rs: RealScene) -> tuple[np.ndarray, float]:
    """The point and time where label generation values a completed pass: the plan's path at its arrival sample
    (``kscev`` ``_pass_label``: ``path[arrival]``, ``SAMPLE_TIMES[arrival]``)."""
    k = int(rs.plan.arrival)
    return np.asarray(rs.plan.path[k, :2], float), float(SAMPLE_TIMES[k])


def shape_counts(job) -> dict:
    """``DefendersBeaten`` and ``PC_att`` (completed passes, at the plan's reception point and time, as label
    generation reads them) or ``DefendersOutOfPosition`` (turnovers, at the real interception point and time
    ``rs.t_end``, per PRD §6.1) for each source of the scene, from the futures label generation builds
    (``label_future``). ``x`` and ``y`` are the point read (its xT cell). A pass without a scene gives
    ``{"excluded": reason}``."""
    ev, consts, kin = job
    rs = real_scene_or_reason(ev, consts, kin)
    if isinstance(rs, str):
        return {"excluded": rs, "completed": ev.completed}
    point, t_read = reception(rs) if ev.completed else (np.asarray(rs.point, float), rs.t_end)
    out = {"x": float(point[0]), "y": float(point[1]), "completed": ev.completed}
    for source in SOURCES:
        future = label_future(source, rs, consts, event_seed(ev))
        scene = rs.scene if future is None else future.at(t_read)
        if ev.completed:
            window = t_read if future is None else consts.touch_time
            out[f"db_{source}"] = defenders_beaten(scene, point, window, consts)
            out[f"pc_{source}"] = pitch_control_disc(scene, point, consts)
        else:
            out[f"oop_{source}"] = attackers_out_of_position(scene, point, consts)
    out["y_for"] = ev.shot_for
    out["y_against"] = ev.shot_against
    return out


# --------------------------------------------------------------------------------------------------------------------
# Fits
# --------------------------------------------------------------------------------------------------------------------


def pooled_cells(x, y) -> tuple[np.ndarray, np.ndarray]:
    """The xT cells of ``n`` points followed by the cells of their exact left-right reflections (``2n``). The
    reflected cell is the mirror column ``XT_SHAPE[1] - 1 - iy``, so a point on a cell edge still pools with its mirror
    cell."""
    ix, iy = xt_cell(np.asarray(x, float), np.asarray(y, float))
    return np.concatenate([ix, ix]), np.concatenate([iy, XT_SHAPE[1] - 1 - iy])


def cell_normalizer(ix, iy, counts, beta: float, min_count: int = MIN_CELL, weight=None) -> np.ndarray:
    """``kscev.fit_cell_normalizer`` on given cells: ``Z(cell)`` = mean of ``weight * exp(beta * count)`` over the
    events in each cell (``weight`` 1 when not given); cells with fewer than ``min_count`` events use the mean of
    all."""
    ix, iy = np.asarray(ix), np.asarray(iy)
    term = np.exp(beta * np.asarray(counts, float))
    if weight is not None:
        term = term * np.asarray(weight, float)
    total = np.zeros(XT_SHAPE)
    n = np.zeros(XT_SHAPE)
    np.add.at(total, (ix, iy), term)
    np.add.at(n, (ix, iy), 1)
    out = np.full(XT_SHAPE, term.mean())
    dense = n >= min_count
    out[dense] = total[dense] / n[dense]
    return out


def cell_centred(ix, iy, counts) -> np.ndarray:
    """Each count minus the mean count of its xT cell (cells with fewer than ``MIN_CELL`` events use the mean of all)."""
    ix, iy = np.asarray(ix), np.asarray(iy)
    counts = np.asarray(counts, float)
    total = np.zeros(XT_SHAPE)
    n = np.zeros(XT_SHAPE)
    np.add.at(total, (ix, iy), counts)
    np.add.at(n, (ix, iy), 1)
    mean = np.where(n >= MIN_CELL, total / np.maximum(n, 1), counts.mean())
    return counts - mean[ix, iy]


def fit_shape(counts: np.ndarray, offset: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """``(intercept, beta)`` of ``logit P(y) = a + beta counts + offset`` (session C's damped Newton fit), after
    refusing inputs that do not identify ``beta``."""
    if not np.isfinite(offset).all():
        raise ValueError(f"{int((~np.isfinite(offset)).sum())} offsets are not finite (log of a zero xT or PC)")
    if np.std(counts) < 1e-9 or y.min() == y.max():
        raise ValueError("beta is not identified: the centred counts or the outcomes are constant")
    return oracle.fit_beta(counts, offset, y)


def fit_source(rows: list[dict], source: str, xt: np.ndarray) -> dict:
    """``beta``, intercept and ``Z`` of one source for ``V`` (completed passes) and ``C`` (turnovers, in the
    opponent's frame), each fitted on its rows pooled with their exact left-right reflections."""
    done = [r for r in rows if r["completed"]]
    lost = [r for r in rows if not r["completed"]]
    xv, yv = np.array([r["x"] for r in done]), np.array([r["y"] for r in done])
    db = np.array([r[f"db_{source}"] for r in done], float)
    pc_read = np.array([r[f"pc_{source}"] for r in done], float)
    pc = np.clip(pc_read, 1e-6, 1.0)
    iv, jv = pooled_cells(xv, yv)
    db2 = np.tile(db, 2)
    c_v, beta_v = fit_shape(
        cell_centred(iv, jv, db2),
        np.log(xt[iv, jv] * np.tile(pc, 2)),
        np.tile(np.array([r["y_for"] for r in done], float), 2),
    )
    xc, yc = np.array([r["x"] for r in lost]), np.array([r["y"] for r in lost])
    oop = np.array([r[f"oop_{source}"] for r in lost], float)
    ic, jc = pooled_cells(PITCH_X - xc, PITCH_Y - yc)
    oop2 = np.tile(oop, 2)
    c_c, beta_c = fit_shape(
        cell_centred(ic, jc, oop2),
        np.log(xt[ic, jc]),
        np.tile(np.array([r["y_against"] for r in lost], float), 2),
    )
    # Z_v normalizes PC_att with the shape term (the PC_att label generation reads, unclipped), so the mean of
    # PC_att exp(beta_v DB) / Z_v is 1 in each dense cell: an average completed pass there keeps the cell's xT value.
    z_v = cell_normalizer(iv, jv, db2, beta_v, weight=np.tile(pc_read, 2))
    z_c = cell_normalizer(ic, jc, oop2, beta_c)
    # The pooled sums are exactly symmetric; this removes only the last-bit float noise of the cell means.
    z_v, z_c = (z_v + z_v[:, ::-1]) / 2, (z_c + z_c[:, ::-1]) / 2
    return {
        "beta_v": beta_v,
        "beta_c": beta_c,
        "intercept_v": c_v,
        "intercept_c": c_c,
        "z_v": z_v.round(6).tolist(),
        "z_c": z_c.round(6).tolist(),
        "completed_passes": len(done),
        "turnovers": len(lost),
        "mean_defenders_beaten": float(db.mean()),
        "mean_pc_att": float(pc_read.mean()),
        "mean_out_of_position": float(oop.mean()),
    }


def load_value_shape(source: str = "learned", path: Path = OUT) -> tuple[ValueModel, dict[str, float]]:
    """The ``ValueModel`` with the fitted ``Z_v`` and ``Z_c`` of one scene source, and its ``beta_v``/``beta_c``
    (pass them to ``EngineConstants``)."""
    fit = json.loads(path.read_text())["sources"][source]
    model = ValueModel(z_v=np.array(fit["z_v"]), z_c=np.array(fit["z_c"]))
    return model, {"beta_v": fit["beta_v"], "beta_c": fit["beta_c"]}


def load_samples() -> list[oracle.Sample]:
    """The oracle's completed passes and turnovers of the 18 calibration matches (``SAMPLES``), without any a
    referee passed or took; raises when the cache is missing or covers other matches."""
    if not SAMPLES.exists():
        raise FileNotFoundError(f"{SAMPLES} is missing: run python -m halo_sport.oracle to write the oracle samples")
    samples = oracle.load_samples(SAMPLES)
    matches = {s.match_id for s in samples}
    calibration = set(td.IDSSE_MATCHES) | set(td.SC_CALIBRATION)
    if matches != calibration:
        raise ValueError(f"the oracle samples cover {sorted(matches)}, not the {len(calibration)} calibration matches")
    # The cache may predate referees getting team -1: a referee is never a passer or a taker.
    team = {s.match_id: oracle.load_track(s.source, s.match_id).team for s in samples}
    kept = [s for s in samples if team[s.match_id][s.passer] >= 0 and team[s.match_id][s.end_col] >= 0]
    _say(f"{len(samples) - len(kept)} oracle samples dropped: a referee passed or took the ball")
    return kept


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


FITTED = Path(__file__).parent / "fitted"


def provenance(matches: list[str]) -> dict[str, dict[str, str]]:
    """SHA-256 of what the fit reads: the oracle samples, the fitted constants and xT grid, each match's tracking
    cache (``inputs``); the movement weights, physics and spread (``weights``); and the code that computes the
    features (``code``)."""
    inputs = {
        "samples.json": SAMPLES,
        "constants.json": FITTED / "constants.json",
        "player_limits.json": FITTED / "player_limits.json",
        "xt_grid.json": FITTED / "xt_grid.json",
    }
    for m in matches:
        name = f"idsse_{m}.npz" if m in td.IDSSE_MATCHES else f"skillcorner_{m}_{PITCH_X:g}x{PITCH_Y:g}.npz"
        if (td.CACHE / name).exists():
            inputs[name] = td.CACHE / name
    here = Path(__file__).parent
    code = {
        name: here / name
        for name in (
            "kscev.py",
            "movement.py",
            "decision.py",
            "fit_value_shape.py",
            "tracking_data.py",
            "movement_data.py",
            "oracle.py",
            "scene_future.py",
        )
    }
    weights = {p.name: p for p in (WEIGHTS, PHYSICS, SPREAD)}
    return {kind: {name: file_sha256(p) for name, p in group.items()}
            for kind, group in (("inputs", inputs), ("weights", weights), ("code", code))}  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    consts, kin = engine_constants()
    samples = load_samples()
    matches = sorted({s.match_id for s in samples})
    events = [sample_event(s) for s in samples]
    _say(f"{len(events)} passes, {sum(not e.completed for e in events)} turnovers")
    with ProcessPoolExecutor(args.workers) as ex:
        found = list(ex.map(shape_counts, [(e, consts, kin) for e in events], chunksize=32))
    rows = [r for r in found if "excluded" not in r]
    excluded: dict[str, int] = {}
    for r in found:
        if "excluded" in r:
            key = f"{'completed' if r['completed'] else 'turnover'}:{r['excluded']}"
            excluded[key] = excluded.get(key, 0) + 1
    _say(f"excluded {json.dumps(excluded, sort_keys=True)}")
    xt = ValueModel().xt
    report = {
        "matches": matches,
        "note": "oracle samples of the 18 calibration matches; shots within 10 s of the reception or interception; "
        "Ŝ as label generation builds it: PassFutures over the engine's plan, read at its arrival, with one seeded "
        "hidden-state draw (scene mode and per-player noise) of the learned model per pass; completed passes "
        "featured at the plan's reception point, time and cell; turnovers without an intended target excluded; "
        "every fit pooled with its exact left-right reflection; Z_v is the cell mean of PC_att exp(beta_v DB)",
        "touch_time": consts.touch_time,
        "events": len(events),
        "excluded": dict(sorted(excluded.items())),
        "sha256": provenance(matches),
        "sources": {s: fit_source(rows, s, xt) for s in SOURCES},
    }
    Path(args.out).write_text(json.dumps(report, indent=1) + "\n")
    _say(json.dumps({s: {k: v for k, v in f.items() if not k.startswith("z_")} for s, f in report["sources"].items()}))


if __name__ == "__main__":
    main()
