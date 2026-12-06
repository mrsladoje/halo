"""Fit the defence-shape terms of ``V`` and ``C`` on the calibration matches with ``Ŝ`` (PRD §6.1 "Value and cost").

    python -m halo_sport.fit_value_shape [--workers 8]

For each source of the scene (the frame at the pass with reach times counted from it, calibrated physics, the
learned movement model): ``β_v`` by logistic regression of an own shot within 10 s on ``DefendersBeaten`` minus its
xT-cell mean, with ``ln(xT × PC_att)`` as a fixed offset, on completed passes; ``β_c`` the same way on turnovers
(opponent shot within 10 s, ``DefendersOutOfPosition``, offset ``ln xT_opp``); then ``Z_v`` and ``Z_c``. Writes
``halo_sport/fitted/value_shape.json``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from halo_sport import tracking_data as td
from halo_sport.kscev import (
    PITCH_X,
    PITCH_Y,
    XT_SHAPE,
    EngineConstants,
    ValueModel,
    attackers_out_of_position,
    defenders_beaten,
    fit_cell_normalizer,
    pitch_control_disc,
    xt_at,
    xt_cell,
    xt_opp_at,
)
from halo_sport.movement import (
    HISTORY_S,
    N_PATH,
    PATH_DT,
    POSSESSION_OURS,
    POSSESSION_THEIRS,
    BallPath,
    CalibratedPhysics,
    Contest,
    MovementModel,
    SceneContext,
)
from halo_sport.movement_data import HZ, VEL_FRAMES, idsse_roster, last_owner, load_match, slot_offsets

OUT = Path(__file__).parent / "fitted" / "value_shape.json"
SHOT_WINDOW = 100  # frames at 10 Hz: 10 s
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
    team when ``completed``); ``choice`` is the receiver's next action: a teammate's column, ``-2`` for a shot, or
    ``-1`` for anything else (he kept the ball or lost it)."""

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
                any(t == p.team and p.frame_end < f <= p.frame_end + SHOT_WINDOW for f, t in shots),
                any(t != p.team and nxt.frame_start < f <= nxt.frame_start + SHOT_WINDOW for f, t in shots),
                choice,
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
    consts = EngineConstants(
        reaction=fitted["reaction"],
        timing_scale=fitted["timing_scale"],
        offside_tolerance=fitted["offside_tolerance"],
        pass_p_map=tuple(fitted["pass_p_map"]),
    )
    return consts, {k: tuple(v) for k, v in fitted["group_kinematics"].items()}


@dataclass(frozen=True)
class RealScene:
    """A real pass as the engine sees it: the scene at the release, its context, the real ball path from the
    release, and the end point (reception or interception) in the turned frame."""

    scene: object
    context: SceneContext
    path: BallPath
    point: np.ndarray
    t_end: float
    contest: list[Contest]


def scene_context(match_id: str, frame: int, sign: float, att_cols, def_cols) -> SceneContext:
    """The movement model's context of a tracking frame (SkillCorner or IDSSE, any frame rate), turned by ``sign``;
    columns are tracking columns in scene order."""
    track, slots, clock, to_m = match_state(match_id)
    factor = track.fps / HZ
    f10 = min(int(round(frame / factor)), len(slots) - 1)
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


def real_scene(ev: PassEvent, consts: EngineConstants, kin: dict) -> RealScene | None:
    track, slots, clock, to_m = match_state(ev.match_id)
    f = ev.frame
    if np.isnan(track.pos[[f, ev.end], ev.passer, 0]).any() or np.isnan(track.ball[f : ev.end + 1, 0]).any():
        return None
    sm = td.scene_at(track, f, ev.passer, ev.sign, consts, kin)
    centre = np.array([PITCH_X / 2, PITCH_Y / 2])
    ball = track.ball[f : f + N_PATH].astype(float)
    ball = np.concatenate([ball, np.repeat(ball[-1:], N_PATH - len(ball), axis=0)])
    ball = np.where(np.isnan(ball), ball[ev.end - f], ball)
    xyz = np.column_stack([(ball[:, :2] - centre) * ev.sign + centre, ball[:, 2]])
    t_end = (ev.end - f) * PATH_DT
    owner = POSSESSION_OURS if ev.completed else POSSESSION_THEIRS
    path = BallPath.from_samples(xyz, PATH_DT, t_end, owner)
    point = path.xyz[int(round(t_end / PATH_DT)), :2].copy()
    point = np.clip(point, (0.0, 0.0), (PITCH_X, PITCH_Y))
    context = scene_context(ev.match_id, f, ev.sign, sm.att_cols, sm.def_cols)
    side, cols = (0, sm.att_cols) if ev.completed else (1, sm.def_cols)
    taker = np.flatnonzero(cols == ev.taker)
    contest = [Contest(side, int(taker[0]), (float(point[0]), float(point[1])))] if len(taker) else []
    return RealScene(sm.scene, context, path, point, t_end, contest)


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


def resolve_query_ball(query, grid: np.ndarray) -> np.ndarray:
    """The query's ball on ``grid``, interpolated over the detected samples only (held flat past them); with no
    detected sample, the ball stays at the scene's ball."""
    times = np.asarray(query.ball_times, float)
    xyz = np.asarray(query.ball_xyz, float)
    seen = np.isfinite(xyz).all(axis=1)
    if not seen.any():
        return np.tile(np.append(query.scene.ball, 0.0), (len(grid), 1))
    return np.column_stack([np.interp(grid, times[seen], xyz[seen, k]) for k in range(3)])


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


def shape_counts(job) -> dict | None:
    """``DefendersBeaten`` and ``PC_att`` (completed passes) or ``DefendersOutOfPosition`` (turnovers) for each
    source of the scene."""
    ev, consts, kin = job
    rs = real_scene(ev, consts, kin)
    if rs is None:
        return None
    out = {"x": float(rs.point[0]), "y": float(rs.point[1]), "completed": ev.completed}
    for source in SOURCES:
        future = real_future(source, rs, consts)
        scene = rs.scene if future is None else future.at(rs.t_end)
        if ev.completed:
            window = rs.t_end if future is None else consts.touch_time
            out[f"db_{source}"] = defenders_beaten(scene, rs.point, window, consts)
            out[f"pc_{source}"] = pitch_control_disc(scene, rs.point, consts)
        else:
            out[f"oop_{source}"] = attackers_out_of_position(scene, rs.point, consts)
    out["y_for"] = ev.shot_for
    out["y_against"] = ev.shot_against
    return out


# --------------------------------------------------------------------------------------------------------------------
# Fits
# --------------------------------------------------------------------------------------------------------------------


def cell_centred(x, y, counts) -> np.ndarray:
    """Each count minus the mean count of its xT cell (cells with fewer than ``MIN_CELL`` events use the mean of all)."""
    ix, iy = xt_cell(np.asarray(x, float), np.asarray(y, float))
    counts = np.asarray(counts, float)
    total = np.zeros(XT_SHAPE)
    n = np.zeros(XT_SHAPE)
    np.add.at(total, (ix, iy), counts)
    np.add.at(n, (ix, iy), 1)
    mean = np.where(n >= MIN_CELL, total / np.maximum(n, 1), counts.mean())
    return counts - mean[ix, iy]


def fit_offset_logistic(x: np.ndarray, offset: np.ndarray, y: np.ndarray, iters: int = 100) -> tuple[float, float]:
    """Intercept and slope of ``P(y) = sigmoid(c + offset + beta x)`` by maximum likelihood: Newton steps, each halved
    until the log-likelihood rises. Raises on a non-finite offset or an input that does not identify the slope."""
    x, offset, y = (np.asarray(a, float) for a in (x, offset, y))
    if not np.isfinite(offset).all():
        raise ValueError(f"{int((~np.isfinite(offset)).sum())} offsets are not finite (log of a zero xT or PC)")
    if np.std(x) < 1e-9 or y.min() == y.max():
        raise ValueError("the slope is not identified: the counts or the outcomes are constant")
    z = np.column_stack([np.ones(len(x)), x])

    def nll(w):
        eta = z @ w + offset
        return float(np.sum(np.logaddexp(0.0, eta) - y * eta))

    w = np.zeros(2)
    current = nll(w)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(z @ w + offset, -500, 500)))
        grad = z.T @ (p - y)
        hess = (z * (p * (1 - p))[:, None]).T @ z
        step = np.linalg.solve(hess + 1e-9 * np.trace(hess) * np.eye(2), grad)
        scale = 1.0
        while scale > 1e-6 and nll(w - scale * step) > current:
            scale /= 2
        w = w - scale * step
        new = nll(w)
        if current - new < 1e-10 * max(1.0, abs(current)):
            break
        current = new
    return float(w[0]), float(w[1])


def fit_source(rows: list[dict], source: str, xt: np.ndarray) -> dict:
    done = [r for r in rows if r["completed"]]
    lost = [r for r in rows if not r["completed"]]
    xv, yv = np.array([r["x"] for r in done]), np.array([r["y"] for r in done])
    db = np.array([r[f"db_{source}"] for r in done], float)
    pc = np.clip(np.array([r[f"pc_{source}"] for r in done]), 1e-6, 1.0)
    c_v, beta_v = fit_offset_logistic(
        cell_centred(xv, yv, db), np.log(xt_at(xt, xv, yv) * pc), np.array([r["y_for"] for r in done], float)
    )
    xc, yc = np.array([r["x"] for r in lost]), np.array([r["y"] for r in lost])
    oop = np.array([r[f"oop_{source}"] for r in lost], float)
    c_c, beta_c = fit_offset_logistic(
        cell_centred(PITCH_X - xc, PITCH_Y - yc, oop),
        np.log(xt_opp_at(xt, xc, yc)),
        np.array([r["y_against"] for r in lost], float),
    )
    z_v = fit_cell_normalizer(xv, yv, db, beta_v, MIN_CELL)
    z_c = fit_cell_normalizer(PITCH_X - xc, PITCH_Y - yc, oop, beta_c, MIN_CELL)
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
        "mean_out_of_position": float(oop.mean()),
    }


def load_value_shape(source: str = "learned", path: Path = OUT) -> tuple[ValueModel, dict[str, float]]:
    """The ``ValueModel`` with the fitted ``Z_v`` and ``Z_c`` of one scene source, and its ``beta_v``/``beta_c``
    (pass them to ``EngineConstants``)."""
    fit = json.loads(path.read_text())["sources"][source]
    model = ValueModel(z_v=np.array(fit["z_v"]), z_c=np.array(fit["z_c"]))
    return model, {"beta_v": fit["beta_v"], "beta_c": fit["beta_c"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    consts, kin = engine_constants()
    events = []
    for m in td.SC_CALIBRATION:
        events += pass_events(m, td.skillcorner_tracking(m))
    _say(f"{len(events)} passes, {sum(not e.completed for e in events)} turnovers")
    with ProcessPoolExecutor(args.workers) as ex:
        rows = [r for r in ex.map(shape_counts, [(e, consts, kin) for e in events], chunksize=32) if r is not None]
    xt = ValueModel().xt
    report = {
        "matches": list(td.SC_CALIBRATION),
        "note": "SkillCorner calibration matches only; Ŝ is the most likely mode with no per-player noise",
        "touch_time": consts.touch_time,
        "sources": {s: fit_source(rows, s, xt) for s in SOURCES},
    }
    Path(args.out).write_text(json.dumps(report, indent=1) + "\n")
    _say(json.dumps({s: {k: v for k, v in f.items() if not k.startswith("z_")} for s, f in report["sources"].items()}))


if __name__ == "__main__":
    main()
