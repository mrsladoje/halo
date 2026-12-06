"""Gate 1a movement and event-tree checks (PRD §6.1 "Movement and event-tree checks", items 2 to 10).

    python -m halo_sport.gate1a_movement <check> [--model MODULE:FACTORY] [--calibrated MODULE:FACTORY] [--out DIR]

Each check has a pure decision function (``decide_*``, unit-tested on planted cases) and a runner (``run_*``) that
builds its inputs from the calibration and development matches, never the held-out ones. Every runner writes
``check_<n>.json`` with its state (``pass``, ``fail``, ``waits`` or ``not_applicable``), its bar, its numbers, its log
and, on a failure, the fallback of PRD §6.1. Bars live in ``halo_sport.gate1a_bars``.

A movement model plugs in as a factory ``MovementQuery -> SceneFuture`` named ``module:callable``; the baselines
``static`` (``FrameFuture``) and ``constant_velocity`` (``ConstantVelocityFuture``) are built in.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import sys
import time
from bisect import bisect_right
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from halo_sport import gate1a_bars as bars
from halo_sport import tracking_data as td
from halo_sport.calibration import auc, engine_pass_p, usable
from halo_sport.decision import DEFENDERS, Frame, PerceptionConstants, perceive, sample_scene
from halo_sport.fit_value_shape import QueryFuture
from halo_sport.kscev import GOAL_Y, PITCH_X, PITCH_Y, Engine, EngineConstants, Option, OptionLabel, Scene
from halo_sport.scene_future import ConstantVelocityFuture, FrameFuture, SceneFuture
from halo_sport.validation_stats import Interval, auc_gain, brier_cut, paired_bootstrap, wilson

OUT = td.CACHE / "gate1a_movement"
FITTED = Path(__file__).parent / "fitted" / "constants.json"
ROLES = {
    "goalkeeper": "keeper",
    "centre_back": "defenders",
    "full_back": "defenders",
    "midfield": "midfield",
    "wide": "forwards",
    "forward": "forwards",
}
BALL_STEP_S = 0.1

_TRACKS: dict[str, td.Tracking] = {}
_ENGINE: list[Engine] = []


# --------------------------------------------------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------------------------------------------------


@dataclass
class CheckResult:
    """The outcome of one check, as written to ``check_<n>.json``."""

    check: int
    name: str
    state: str
    bar: str
    numbers: dict = field(default_factory=dict)
    log: list[str] = field(default_factory=list)
    fallback: str | None = None

    def __post_init__(self) -> None:
        if self.state == "fail":
            self.fallback = bars.FALLBACKS[self.check] or "The PRD names no fallback: report to the project lead."

    def write(self, out: Path) -> Path:
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"check_{self.check}.json"
        path.write_text(json.dumps(asdict(self), indent=1, default=_json_default) + "\n")
        return path


def _json_default(x):
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, Interval):
        return x.as_list()
    raise TypeError(type(x))


def _state(ok: bool) -> str:
    return "pass" if ok else "fail"


# --------------------------------------------------------------------------------------------------------------------
# Data: real passes, their arrival or interception time, shots
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Possession:
    """One SkillCorner ``player_possession``: frames, the team column value of ``Tracking.team``, how it ended."""

    frame_start: int
    frame_end: int
    team: int
    end_type: str


@dataclass(frozen=True)
class MovementEvent:
    """A real pass and its end: ``end_frame`` is the next possession's first frame (an arrival or an interception)."""

    rp: td.RealPass
    end_frame: int
    kind: str

    @property
    def match_id(self) -> str:
        return self.rp.match_id


def possessions(match_id: str, track: td.Tracking) -> list[Possession]:
    col = {pid: i for i, pid in enumerate(track.player_ids)}
    seen: set[str] = set()
    out = []
    path = td.SKILLCORNER / "matches" / match_id / f"{match_id}_dynamic_events.csv"
    with path.open() as f:
        for row in csv.DictReader(f):
            if row["event_type"] != "player_possession" or row["event_id"] in seen or row["player_id"] not in col:
                continue
            seen.add(row["event_id"])
            team = int(track.team[col[row["player_id"]]])
            out.append(Possession(int(row["frame_start"]), int(row["frame_end"]), team, row["end_type"]))
    return sorted(out, key=lambda p: p.frame_start)


def movement_events(match_id: str, track: td.Tracking, max_horizon: float = bars.MAX_HORIZON_S) -> list[MovementEvent]:
    """Every usable real pass whose next possession starts in the same period within ``max_horizon`` seconds."""
    poss = possessions(match_id, track)
    starts = [p.frame_start for p in poss]
    out = []
    for rp in td.skillcorner_passes(match_id, track):
        if not usable(track, rp):
            continue
        k = bisect_right(starts, rp.frame)
        if k == len(poss):
            continue
        nxt = poss[k]
        horizon = (nxt.frame_start - rp.frame) / track.fps
        if not 0.0 < horizon <= max_horizon or track.period[nxt.frame_start] != track.period[rp.frame]:
            continue
        own = nxt.team == track.team[rp.passer]
        out.append(MovementEvent(rp, nxt.frame_start, "arrival" if own else "interception"))
    return out


def shot_frames(match_id: str, track: td.Tracking) -> dict[int, np.ndarray]:
    """Frames of every shot, per ``Tracking.team`` value."""
    shots: dict[int, list[int]] = {0: [], 1: []}
    for p in possessions(match_id, track):
        if p.end_type == "shot" and p.team in shots:
            shots[p.team].append(p.frame_end)
    return {t: np.array(sorted(v), int) for t, v in shots.items()}


def shot_within(shots: np.ndarray, frame: int, fps: float, window: float = bars.SHOT_WINDOW_S) -> bool:
    k = np.searchsorted(shots, frame, side="right")
    return bool(k < len(shots) and shots[k] - frame <= window * fps)


def track(match_id: str) -> td.Tracking:
    if match_id not in _TRACKS:
        idsse = match_id in td.IDSSE_MATCHES
        _TRACKS[match_id] = td.idsse_tracking(match_id) if idsse else td.skillcorner_tracking(match_id)
    return _TRACKS[match_id]


def load_events(matches: Sequence[str]) -> list[MovementEvent]:
    return [e for m in matches for e in movement_events(m, track(m))]


def load_passes(matches: Sequence[str]) -> list[MovementEvent]:
    """Every usable real pass, whatever follows it (``end_frame`` is the release frame)."""
    return [
        MovementEvent(rp, rp.frame, "pass")
        for m in matches
        for rp in td.skillcorner_passes(m, track(m))
        if usable(track(m), rp)
    ]


# --------------------------------------------------------------------------------------------------------------------
# Engine and scenes with the fitted constants
# --------------------------------------------------------------------------------------------------------------------


def fitted_kinematics() -> dict[str, tuple[float, float, float]] | None:
    if not FITTED.exists():
        return None
    return {g: tuple(v) for g, v in json.loads(FITTED.read_text())["group_kinematics"].items()}


def fitted_engine() -> Engine:
    if not _ENGINE:
        consts = EngineConstants()
        if FITTED.exists():
            f = json.loads(FITTED.read_text())
            consts = EngineConstants(
                reaction=f["reaction"],
                timing_scale=f["timing_scale"],
                offside_tolerance=f["offside_tolerance"],
                pass_p_map=tuple(f["pass_p_map"]),
            )
        _ENGINE.append(Engine(consts))
    return _ENGINE[0]


def _turn(xy: np.ndarray, attack_sign: int) -> np.ndarray:
    centre = np.array([PITCH_X / 2, PITCH_Y / 2])
    return (np.asarray(xy, float) - centre) * attack_sign + centre


@dataclass(frozen=True)
class MovementQuery:
    """Everything a movement model may read for one pass: the release scene (passer's team attacks to x = 105), the
    tracking before the release (``track`` up to ``frame``), the scene's track columns, and the ball path from the
    kick, every ``BALL_STEP_S`` seconds, turned like the scene."""

    scene: Scene
    track: td.Tracking
    frame: int
    attack_sign: int
    att_cols: np.ndarray
    def_cols: np.ndarray
    ball_times: np.ndarray
    ball_xyz: np.ndarray

    def mirrored_ball(self) -> MovementQuery:
        """The same query with the ball path mirrored across the line ``y = y_passer``: an unplayed destination at
        the same distance and the mirrored angle."""
        xyz = self.ball_xyz.copy()
        xyz[:, 1] = 2 * self.scene.ball[1] - xyz[:, 1]
        return MovementQuery(**{**self.__dict__, "ball_xyz": xyz})


def build_query(event: MovementEvent) -> MovementQuery:
    rp = event.rp
    return query_at(rp.match_id, rp.frame, rp.passer, rp.attack_sign)


def query_at(match_id: str, frame: int, kicker: int, attack_sign: int) -> MovementQuery:
    """The query of a ball kicked by player column ``kicker`` at ``frame`` (a pass or a shot)."""
    tr = track(match_id)
    sm = td.scene_at(tr, frame, kicker, attack_sign, fitted_engine().consts, fitted_kinematics())
    step = max(1, round(BALL_STEP_S * tr.fps))
    frames = np.arange(frame, min(len(tr.ball), frame + int(bars.MAX_HORIZON_S * tr.fps) + 1), step)
    frames = frames[tr.period[frames] == tr.period[frame]]
    ball = tr.ball[frames].astype(float)
    xyz = np.column_stack([_turn(ball[:, :2], attack_sign), ball[:, 2]])
    return MovementQuery(sm.scene, tr, frame, attack_sign, sm.att_cols, sm.def_cols, (frames - frame) / tr.fps, xyz)


Factory = Callable[[MovementQuery], SceneFuture]


def static_factory(query: MovementQuery) -> SceneFuture:
    return FrameFuture(query.scene)


def constant_velocity_factory(query: MovementQuery) -> SceneFuture:
    return ConstantVelocityFuture(query.scene)


BUILT_IN = {"static": static_factory, "constant_velocity": constant_velocity_factory}
# Session A's movement futures by source, loaded once per process (SkillCorner queries only).
MOVEMENT_SOURCES = ("learned", "physics")
_QUERY_FUTURES: dict[str, QueryFuture] = {}


def resolve(spec: str | None):
    """A built-in factory by name, a movement source (``learned``, ``physics``), or ``module:callable``; ``None``
    stays ``None``."""
    if spec is None:
        return None
    if spec in BUILT_IN:
        return BUILT_IN[spec]
    if spec in MOVEMENT_SOURCES:
        if spec not in _QUERY_FUTURES:
            _QUERY_FUTURES[spec] = QueryFuture(spec, fitted_engine().consts)
        return _QUERY_FUTURES[spec]
    module, _, name = spec.partition(":")
    return getattr(importlib.import_module(module), name)


def _scene_positions(scene: Scene) -> np.ndarray:
    return np.concatenate([scene.attackers.pos, scene.defenders.pos])


# --------------------------------------------------------------------------------------------------------------------
# Check 2: movement accuracy
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PlayerError:
    """One detected player at the end of one event: final and average displacement error, Mahalanobis² (NaN without
    a covariance)."""

    event: int
    horizon: float
    role: str
    fde: float
    ade: float
    mahalanobis_sq: float


def player_errors(event_id: int, event: MovementEvent, factory: Factory) -> list[PlayerError]:
    """Errors of ``factory``'s future against the real positions, detected players only.

    FDE is at the event's end; ADE is the mean over the frames from the kick to the end where the player is detected.
    """
    q = build_query(event)
    tr = q.track
    cols = np.concatenate([q.att_cols, q.def_cols])
    future = factory(q)
    last = event.end_frame
    frames = np.arange(q.frame + 1, last + 1)
    errors = np.full((len(frames), len(cols)), np.nan)
    for k, f in enumerate(frames):
        real = _turn(tr.pos[f, cols], q.attack_sign)
        pred = _scene_positions(future.at((f - q.frame) / tr.fps))
        err = np.linalg.norm(pred - real, axis=1)
        errors[k] = np.where(tr.detected[f, cols], err, np.nan)
    horizon = (last - q.frame) / tr.fps
    cov = future.covariance(horizon) if hasattr(future, "covariance") else None
    real_end = _turn(tr.pos[last, cols], q.attack_sign)
    pred_end = _scene_positions(future.at(horizon))
    out = []
    for j, c in enumerate(cols):
        if not tr.detected[last, c] or not np.isfinite(errors[-1, j]):
            continue
        m2 = math.nan
        if cov is not None:
            d = real_end[j] - pred_end[j]
            m2 = float(d @ np.linalg.solve(cov[j], d))
        out.append(
            PlayerError(
                event_id,
                horizon,
                ROLES.get(str(tr.group[c]), "unknown"),
                float(errors[-1, j]),
                float(np.nanmean(errors[:, j])),
                m2,
            )
        )
    return out


def summarize_errors(rows: Sequence[PlayerError]) -> dict:
    """Mean ADE and FDE per horizon band and role, FDE in the bar band, and the 2-sigma coverage."""
    h = np.array([r.horizon for r in rows])
    role = np.array([r.role for r in rows])
    fde = np.array([r.fde for r in rows])
    ade = np.array([r.ade for r in rows])
    m2 = np.array([r.mahalanobis_sq for r in rows])
    table = {}
    for lo, hi in bars.HORIZON_BANDS:
        band = (h > lo) & (h <= hi)
        cell = {"all": _cell(band, fde, ade)}
        for name in sorted(set(ROLES.values())):
            cell[name] = _cell(band & (role == name), fde, ade)
        table[f"{lo:g}-{hi:g}s"] = cell
    lo, hi = bars.FDE_BAR_BAND
    in_bar = (h > lo) & (h <= hi)
    measured = np.isfinite(m2)
    return {
        "bands": table,
        "fde_bar_band": float(fde[in_bar].mean()) if in_bar.any() else math.nan,
        "players_in_bar_band": int(in_bar.sum()),
        "coverage": float(np.mean(m2[measured] <= bars.ELLIPSE_MAHALANOBIS_SQ)) if measured.any() else None,
    }


def _cell(mask: np.ndarray, fde: np.ndarray, ade: np.ndarray) -> dict:
    if not mask.any():
        return {"n": 0}
    return {"n": int(mask.sum()), "fde": round(float(fde[mask].mean()), 3), "ade": round(float(ade[mask].mean()), 3)}


def decide_movement_accuracy(
    fde_model: float | None, fde_cv: float, fde_calibrated: float | None, coverage: float | None
) -> tuple[str, list[str]]:
    """Pass when the model's FDE at 1-3 s is at least 40% below constant velocity's and 20% below calibrated
    physics', and its 2-sigma coverage lies within 86% ± 4 points."""
    if fde_model is None or fde_calibrated is None or coverage is None:
        missing = [n for n, v in (("model", fde_model), ("calibrated physics", fde_calibrated)) if v is None]
        if fde_model is not None and coverage is None:
            missing.append("model covariance")
        return "waits", [f"missing: {', '.join(missing)}"]
    cut_cv = 1 - fde_model / fde_cv
    cut_cal = 1 - fde_model / fde_calibrated
    lines = [
        f"FDE cut vs constant velocity {cut_cv:.3f} (bar >= {bars.FDE_CUT_VS_CONSTANT_VELOCITY})",
        f"FDE cut vs calibrated physics {cut_cal:.3f} (bar >= {bars.FDE_CUT_VS_CALIBRATED_PHYSICS})",
        f"2-sigma coverage {coverage:.3f} (bar {bars.COVERAGE_TARGET} ± {bars.COVERAGE_TOLERANCE})",
    ]
    ok = (
        cut_cv >= bars.FDE_CUT_VS_CONSTANT_VELOCITY
        and cut_cal >= bars.FDE_CUT_VS_CALIBRATED_PHYSICS
        and abs(coverage - bars.COVERAGE_TARGET) <= bars.COVERAGE_TOLERANCE + 1e-12
    )
    return _state(ok), lines


def _errors_job(args) -> list[PlayerError]:
    event_id, event, spec = args
    return player_errors(event_id, event, resolve(spec))


def run_movement_accuracy(events, specs: dict[str, str | None], workers: int) -> CheckResult:
    summaries = {}
    with ProcessPoolExecutor(workers) as ex:
        for name, spec in specs.items():
            if spec is None:
                continue
            jobs = [(i, e, spec) for i, e in enumerate(events)]
            rows = [r for part in ex.map(_errors_job, jobs, chunksize=16) for r in part]
            summaries[name] = summarize_errors(rows)
    fde = {n: s["fde_bar_band"] for n, s in summaries.items()}
    state, lines = decide_movement_accuracy(
        fde.get("model"),
        fde["constant_velocity"],
        fde.get("calibrated_physics"),
        summaries["model"]["coverage"] if "model" in summaries else None,
    )
    return CheckResult(
        2,
        "movement accuracy",
        state,
        "FDE at 1-3 s >= 40% below constant velocity and >= 20% below calibrated physics; 2-sigma coverage 86% ± 4",
        {"events": len(events), "by_future": summaries},
        lines,
    )


# --------------------------------------------------------------------------------------------------------------------
# Check 3: P with the movement model; check 9: lookahead
# --------------------------------------------------------------------------------------------------------------------


def decide_movement_p(p_pass, p_move, y, groups=None) -> tuple[str, dict, list[str]]:
    """The movement-based ``P`` replaces the pass ``P`` only if its AUC gain and its Brier cut each have a paired
    bootstrap 95% CI above 0."""
    gain = auc_gain(p_move, p_pass, y, groups)
    cut = brier_cut(p_move, p_pass, y, groups)
    numbers = {"auc_gain": gain, "brier_cut": cut, "n": len(y)}
    lines = [f"AUC gain {gain.as_list()}", f"Brier cut {cut.as_list()}"]
    return _state(gain.above_zero and cut.above_zero), numbers, lines


def decide_lookahead(v, v_look, own_shot, groups=None) -> tuple[str, dict, list[str]]:
    """Go when ``V_look`` beats ``V`` on AUC for an own shot within 10 s with a paired bootstrap 95% CI above 0."""
    gain = auc_gain(v_look, v, own_shot, groups)
    return _state(gain.above_zero), {"auc_gain": gain, "n": len(own_shot)}, [f"AUC gain {gain.as_list()}"]


def _movement_p_job(args) -> tuple[float, float]:
    event, factory_spec, p_spec = args
    q = build_query(event)
    engine = fitted_engine()
    p_pass = engine_pass_p(engine, q.track, event.rp, fitted_kinematics())
    p_move = resolve(p_spec)(engine, q, resolve(factory_spec)(q), event.rp)
    return p_pass, p_move


def run_movement_p(events, model: str | None, movement_p: str | None, workers: int) -> CheckResult:
    bar = "movement P beats pass P on AUC and on Brier, each with a paired bootstrap 95% CI above 0"
    if model is None or movement_p is None:
        return CheckResult(
            3, "P with the movement model", "waits", bar, log=["waits for session A: --model, --movement-p"]
        )
    with ProcessPoolExecutor(workers) as ex:
        pairs = np.array(list(ex.map(_movement_p_job, [(e, model, movement_p) for e in events], chunksize=16)))
    y = np.array([e.rp.completed for e in events], float)
    state, numbers, lines = decide_movement_p(pairs[:, 0], pairs[:, 1], y)
    return CheckResult(3, "P with the movement model", state, bar, numbers, lines)


def run_lookahead(path: Path) -> CheckResult:
    bar = "V_look beats V on AUC for an own shot within 10 s, paired bootstrap 95% CI above 0"
    if not path.exists():
        return CheckResult(
            9, "lookahead go/no-go", "waits", bar, log=[f"waits for {path.name} (V_look is unassigned)"]
        )
    d = json.loads(path.read_text())
    state, numbers, lines = decide_lookahead(d["v"], d["v_look"], d["own_shot_10s"], d.get("groups"))
    return CheckResult(9, "lookahead go/no-go", state, bar, numbers, lines)


# --------------------------------------------------------------------------------------------------------------------
# Check 4: value gain
# --------------------------------------------------------------------------------------------------------------------


def decide_value_gain(frame, true, model, y, oracle_go: bool = True) -> tuple[str, dict, list[str]]:
    """Pass when ``AUC(model) - AUC(frame)`` is at least half of ``AUC(true) - AUC(frame)``.

    With the oracle a no-go (or no oracle gain), ``V`` uses the frame at the pass and the check does not apply.
    """
    y = np.asarray(y, bool)
    a_frame, a_true, a_model = (auc(np.asarray(x, float), y) for x in (frame, true, model))
    gain = a_true - a_frame
    numbers = {"auc_frame": a_frame, "auc_true": a_true, "auc_model": a_model, "oracle_gain": gain, "n": len(y)}
    if not oracle_go or gain <= 0:
        return "not_applicable", numbers, ["oracle no-go or no oracle gain: V uses the frame at the pass"]
    share = (a_model - a_frame) / gain
    numbers["recovered_share"] = share
    return _state(share >= bars.VALUE_GAIN_SHARE), numbers, [f"recovered {share:.3f} of the oracle gain"]


def run_value_gain(path: Path) -> CheckResult:
    bar = "the new V recovers >= 50% of the oracle's AUC gain (own shot within 10 s, development passes)"
    if not path.exists():
        return CheckResult(4, "value gain", "waits", bar, log=[f"waits for session C: {path.name}"])
    d = json.loads(path.read_text())
    v = d["development"]["v"]
    state, numbers, lines = decide_value_gain(
        v["frame"], v["true"], v["model"], v["own_shot_10s"], d["oracle"]["v_go"]
    )
    if "c" in d["development"]:
        c = d["development"]["c"]
        _, c_numbers, c_lines = decide_value_gain(
            c["frame"], c["true"], c["model"], c["opp_shot_10s"], d["oracle"]["c_go"]
        )
        numbers["c_reported_only"] = c_numbers
        lines += [f"C (reported, no bar): {line}" for line in c_lines]
    return CheckResult(4, "value gain", state, bar, numbers, lines)


# --------------------------------------------------------------------------------------------------------------------
# Check 5: event shares
# --------------------------------------------------------------------------------------------------------------------


def decide_event_shares(shares: dict[str, dict]) -> tuple[str, dict, list[str]]:
    """Pass when every simulated share lies inside the Wilson 95% CI of its measured share."""
    numbers, lines, ok = {}, [], True
    for name, s in sorted(shares.items()):
        lo, hi = wilson(int(s["measured_k"]), int(s["measured_n"]))
        inside = lo <= s["simulated"] <= hi
        ok &= inside
        numbers[name] = {
            "simulated": s["simulated"],
            "measured": s["measured_k"] / max(1, s["measured_n"]),
            "ci": [lo, hi],
            "n": s["measured_n"],
            "inside": inside,
        }
        lines.append(
            f"{name}: simulated {s['simulated']:.3f}, measured CI [{lo:.3f}, {hi:.3f}] {'ok' if inside else 'OUT'}"
        )
    return _state(ok and bool(shares)), numbers, lines


def run_event_shares(path: Path) -> CheckResult:
    bar = "every simulated event share inside the measured 95% CI (calibration matches)"
    if not path.exists():
        return CheckResult(5, "event shares", "waits", bar, log=[f"waits for session B: {path.name}"])
    state, numbers, lines = decide_event_shares(json.loads(path.read_text())["shares"])
    return CheckResult(5, "event shares", state, bar, numbers, lines)


# --------------------------------------------------------------------------------------------------------------------
# Check 6: realism classifier and ghost test
# --------------------------------------------------------------------------------------------------------------------

SHAPE_FEATURES = (
    "att_back_line_x",
    "att_front_line_x",
    "att_width",
    "att_depth",
    "att_centroid_dx",
    "att_centroid_dy",
    "def_back_line_x",
    "def_front_line_x",
    "def_width",
    "def_depth",
    "def_centroid_dx",
    "def_centroid_dy",
    "att_nearest_opponent_mean",
    "att_nearest_opponent_min",
    "def_nearest_opponent_mean",
)


def shape_features(scene: Scene, ball_xy: np.ndarray) -> np.ndarray:
    """Line heights, width, depth and centroid offset to the ball per team, and nearest-opponent distances.

    The attackers defend x = 0 and the defenders x = 105, so each back line is the mean x of the 4 outfield
    players nearest their own goal and each front line the mean of the 2 farthest from it.
    """
    out = []
    for team, own_goal_x in ((scene.attackers, 0.0), (scene.defenders, PITCH_X)):
        pos = team.pos[~team.is_gk]
        depth_from_goal = np.abs(pos[:, 0] - own_goal_x)
        order = np.argsort(depth_from_goal)
        back = pos[order[: min(4, len(pos))], 0].mean()
        front = pos[order[-min(2, len(pos)) :], 0].mean()
        centroid = pos.mean(axis=0)
        out += [
            back,
            front,
            np.ptp(pos[:, 1]),
            np.ptp(pos[:, 0]),
            centroid[0] - ball_xy[0],
            abs(centroid[1] - ball_xy[1]),
        ]
    att = scene.attackers.pos[~scene.attackers.is_gk]
    dfn = scene.defenders.pos[~scene.defenders.is_gk]
    dist = np.linalg.norm(att[:, None] - dfn[None], axis=2)
    out += [dist.min(axis=1).mean(), dist.min(), dist.min(axis=0).mean()]
    return np.array(out, float)


def real_scene_at(query: MovementQuery, frame: int) -> Scene:
    """The real scene at ``frame`` with the release scene's players (a player gone from the pitch keeps his last
    known position, which is rare within 4 s)."""
    tr = query.track
    real = _turn(tr.pos[frame], query.attack_sign)
    s = query.scene

    def team(t, cols):
        pos = np.where(np.isnan(real[cols]), t.pos, real[cols])
        return type(t)(pos, t.vel, t.top_speed, t.max_acc, t.max_dec, t.is_gk)

    return Scene(team(s.attackers, query.att_cols), team(s.defenders, query.def_cols), s.passer)


def _ball_at(query: MovementQuery, frame: int) -> np.ndarray:
    xy = _turn(query.track.ball[frame, :2], query.attack_sign)
    return xy if np.isfinite(xy).all() else query.scene.ball.astype(float)


def _realism_job(args) -> tuple[np.ndarray, np.ndarray]:
    event, spec = args
    q = build_query(event)
    horizon = (event.end_frame - q.frame) / q.track.fps
    ball = _ball_at(q, event.end_frame)
    real = shape_features(real_scene_at(q, event.end_frame), ball)
    pred = shape_features(resolve(spec)(q).at(horizon), ball)
    return real, pred


def realism_features(events, spec: str, workers: int) -> dict[str, np.ndarray]:
    """Shape features of the real arrival frame (label 1) and the predicted one (label 0) of every event."""
    with ProcessPoolExecutor(workers) as ex:
        pairs = list(ex.map(_realism_job, [(e, spec) for e in events], chunksize=16))
    real = np.array([p[0] for p in pairs])
    pred = np.array([p[1] for p in pairs])
    groups = np.array([e.match_id for e in events])
    return {
        "x": np.concatenate([real, pred]),
        "y": np.concatenate([np.ones(len(real)), np.zeros(len(pred))]),
        "groups": np.concatenate([groups, groups]),
        "names": np.array(SHAPE_FEATURES),
    }


def decide_realism(oof_scores, labels) -> tuple[str, dict, list[str]]:
    """Pass when the pooled out-of-fold AUC of the real-vs-predicted classifier is at most 0.65."""
    a = auc(np.asarray(oof_scores, float), np.asarray(labels, bool))
    return _state(a <= bars.REALISM_MAX_AUC), {"auc": a, "n": len(labels)}, [f"classifier AUC {a:.3f}"]


def run_realism(path: Path) -> CheckResult:
    bar = "gradient-boosted classifier, 5-fold grouped by match, AUC <= 0.65"
    if not path.exists():
        return CheckResult(6, "realism", "waits", bar, log=[f"run halo_sport/realism_probe.py first: {path.name}"])
    d = json.loads(path.read_text())
    state, numbers, lines = decide_realism(d["oof"], d["y"])
    numbers.update({"future": d.get("future"), "fold_aucs": d.get("fold_aucs")})
    return CheckResult(6, "realism", state, bar, numbers, lines)


def scene_json(scene: Scene, ball_xy: np.ndarray) -> dict:
    def team(t):
        return [
            {"x": round(float(x), 2), "y": round(float(y), 2), "gk": bool(g)}
            for (x, y), g in zip(t.pos, t.is_gk, strict=True)
        ]

    return {
        "attackers": team(scene.attackers),
        "defenders": team(scene.defenders),
        "ball": [round(float(ball_xy[0]), 2), round(float(ball_xy[1]), 2)],
        "passer": int(scene.passer),
    }


def export_ghost_test(events, factory: Factory, out: Path, seed: int = 0) -> tuple[Path, Path]:
    """``GHOST_SCENES`` calibration scenes: the frame at the pass and two arrival frames (real and predicted) in
    random order. The key (which one is real) goes to a separate file the raters never open."""
    rng = np.random.default_rng(seed)
    scenes, key = [], []
    for k in rng.choice(len(events), size=min(bars.GHOST_SCENES, len(events)), replace=False):
        e = events[int(k)]
        q = build_query(e)
        horizon = (e.end_frame - q.frame) / q.track.fps
        ball = _ball_at(q, e.end_frame)
        real = scene_json(real_scene_at(q, e.end_frame), ball)
        pred = scene_json(factory(q).at(horizon), ball)
        real_first = bool(rng.random() < 0.5)
        sid = f"ghost-{len(scenes) + 1:02d}"
        scenes.append(
            {
                "id": sid,
                "match": e.match_id,
                "frame": e.rp.frame,
                "horizon_s": horizon,
                "at_pass": scene_json(q.scene, q.scene.ball),
                "arrival_a": real if real_first else pred,
                "arrival_b": pred if real_first else real,
            }
        )
        key.append({"id": sid, "real": "a" if real_first else "b"})
    return _write_pair(out / "ghost_test.json", scenes, out / "ghost_test_key.json", key)


def score_ghost_test(picks: dict[str, str], key: list[dict]) -> dict:
    """Share of scenes where a rater picked the real arrival frame, with its Wilson 95% CI (reported, no bar)."""
    truth = {k["id"]: k["real"] for k in key}
    hits = sum(picks[s] == truth[s] for s in picks)
    return {"accuracy": hits / max(1, len(picks)), "ci": wilson(hits, len(picks)), "n": len(picks)}


def _write_pair(path_a: Path, a, path_b: Path, b) -> tuple[Path, Path]:
    path_a.parent.mkdir(parents=True, exist_ok=True)
    path_a.write_text(json.dumps(a, indent=1) + "\n")
    path_b.write_text(json.dumps(b, indent=1) + "\n")
    return path_a, path_b


# --------------------------------------------------------------------------------------------------------------------
# Check 7: anticipation probe and plausibility review
# --------------------------------------------------------------------------------------------------------------------


def anticipation_gap(event: MovementEvent, factory: Factory) -> float | None:
    """Mean over defenders of (displacement toward the real destination) minus (displacement toward the mirrored,
    unplayed destination) in the first ``ANTICIPATION_WINDOW_S``, each under its own option's future."""
    q = build_query(event)
    dest = _ball_at(q, event.end_frame)
    mirrored = np.array([dest[0], 2 * q.scene.ball[1] - dest[1]])
    if not (0 <= mirrored[1] <= PITCH_Y) or not np.isfinite(dest).all():
        return None
    t = bars.ANTICIPATION_WINDOW_S
    start = q.scene.defenders.pos
    toward = []
    for query, target in ((q, dest), (q.mirrored_ball(), mirrored)):
        moved = factory(query).at(t).defenders.pos - start
        u = target - start
        u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9)
        toward.append(np.sum(moved * u, axis=1))
    return float(np.mean(toward[0] - toward[1]))


def decide_anticipation(gaps, groups=None) -> tuple[str, dict, list[str]]:
    """Pass when the 95% CI of the mean gap (played minus unplayed destination) contains 0."""
    gaps = np.asarray(gaps, float)
    ci = paired_bootstrap(lambda i: float(gaps[i].mean()), len(gaps), groups)
    return _state(ci.contains_zero), {"mean_gap_m": ci, "n": len(gaps)}, [f"mean gap {ci.as_list()} m"]


def _anticipation_job(args) -> float | None:
    event, spec = args
    return anticipation_gap(event, resolve(spec))


def run_anticipation(events, spec: str, workers: int) -> CheckResult:
    with ProcessPoolExecutor(workers) as ex:
        gaps = list(ex.map(_anticipation_job, [(e, spec) for e in events], chunksize=16))
    keep = [i for i, g in enumerate(gaps) if g is not None]
    state, numbers, lines = decide_anticipation([gaps[i] for i in keep])
    numbers["future"] = spec
    return CheckResult(
        7,
        "anticipation probe",
        state,
        "defenders' predicted displacement in 0.6 s toward the real and the mirrored unplayed destination equal "
        "within the 95% CI (development passes)",
        numbers,
        lines,
    )


def export_plausibility(events, factory: Factory, out: Path, seed: int = 0) -> tuple[Path, Path]:
    """``PLAUSIBILITY_SCENES`` calibration scenes, half with the played option and half with the mirrored unplayed
    one, each with the predicted response every 0.5 s to the arrival. The key goes to a separate file."""
    rng = np.random.default_rng(seed)
    n = min(bars.PLAUSIBILITY_SCENES, len(events))
    played = rng.permutation(np.arange(n) < n // 2)
    scenes, key = [], []
    for k, idx in enumerate(rng.choice(len(events), size=n, replace=False)):
        e = events[int(idx)]
        q = build_query(e) if played[k] else build_query(e).mirrored_ball()
        future = factory(q)
        horizon = (e.end_frame - q.frame) / q.track.fps
        times = [*np.arange(0.5, horizon, 0.5), horizon]
        path = q.ball_xyz[:, :2]
        sid = f"plaus-{k + 1:02d}"
        scenes.append(
            {
                "id": sid,
                "at_pass": scene_json(q.scene, q.scene.ball),
                "ball_path": [[round(float(x), 2), round(float(y), 2)] for x, y in path if np.isfinite(x)],
                "response": [
                    {"t": round(float(t), 2), **scene_json(future.at(float(t)), q.scene.ball)} for t in times
                ],
            }
        )
        key.append({"id": sid, "played": bool(played[k]), "match": e.match_id, "frame": e.rp.frame})
    return _write_pair(out / "plausibility_review.json", scenes, out / "plausibility_review_key.json", key)


def decide_plausibility(scores: dict[str, float], key: list[dict]) -> tuple[str, dict, list[str]]:
    """Pass when the mean score of the unplayed responses lies within 0.5 points of the played mean."""
    played = {k["id"]: k["played"] for k in key}
    a = np.array([s for i, s in scores.items() if played[i]], float)
    b = np.array([s for i, s in scores.items() if not played[i]], float)
    gap = float(b.mean() - a.mean())
    numbers = {"played_mean": float(a.mean()), "unplayed_mean": float(b.mean()), "gap": gap}
    return _state(abs(gap) <= bars.PLAUSIBILITY_MAX_GAP), numbers, [f"unplayed minus played {gap:+.2f} points"]


# --------------------------------------------------------------------------------------------------------------------
# Check 8: common random numbers; check 10: speed
# --------------------------------------------------------------------------------------------------------------------

LabelFn = Callable[[Engine, Scene, list[Option], int], list[OptionLabel]]


def engine_label(engine: Engine, scene: Scene, options: list[Option], seed: int) -> list[OptionLabel]:
    """The engine's labels on one hidden-state sample; ``seed`` drives the sample's movement future and deflections
    once the engine draws them (it draws nothing today)."""
    return engine.label(scene, options)


def decision_options(scene: Scene, k: int = bars.SPEED_OPTIONS) -> list[Option]:
    """Up to ``k`` options: a shot within 35 m of goal, then passes to the nearest outfield teammates, with a ball type
    by distance (ground to 25 m, driven to 40 m, lofted beyond)."""
    origin = scene.ball
    options = []
    if math.hypot(PITCH_X - origin[0], GOAL_Y - origin[1]) <= 35.0:
        options.append(Option("shot:power"))
    att = scene.attackers
    mates = [i for i in range(len(att)) if i != scene.passer and not att.is_gk[i]]
    for i in sorted(mates, key=lambda i: float(np.hypot(*(att.pos[i] - origin)))):
        if len(options) == k:
            break
        d = float(np.hypot(*(att.pos[i] - origin)))
        ball = "ground" if d <= 25 else "driven" if d <= 40 else "lofted:long"
        options.append(Option(ball, (float(att.pos[i, 0]), float(att.pos[i, 1]))))
    return options


def _gk_index(team) -> int | None:
    return int(np.argmax(team.is_gk)) if team.is_gk.any() else None


def decision_frame(query: MovementQuery) -> Frame:
    """The true state at a real release as a decision ``Frame``; the ball came from where it was 1 s before."""
    s = query.scene
    tr = query.track
    before = max(0, query.frame - int(tr.fps))
    ball_from = _turn(tr.ball[before, :2], query.attack_sign) if tr.period[before] == tr.period[query.frame] else None
    return Frame(
        s.attackers.pos,
        s.attackers.vel,
        s.defenders.pos,
        s.defenders.vel,
        s.passer,
        _gk_index(s.attackers),
        _gk_index(s.defenders),
        None if ball_from is None or not np.isfinite(ball_from).all() else tuple(ball_from),
    )


def ev_samples(engine, perception, options, label: LabelFn, seed: int, consts: PerceptionConstants) -> np.ndarray:
    """``EV_i`` of every option on ``key_samples`` hidden states, all options sharing each sample's draws:
    ``(samples, options)``."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(consts.key_samples):
        scene = sample_scene(perception, rng, consts)
        rows.append([lab.ev for lab in label(engine, scene, options, int(rng.integers(2**31)))])
    return np.array(rows)


def crn_standard_errors(shared: np.ndarray, independent: np.ndarray) -> tuple[float, float]:
    """Monte Carlo standard errors of ``EV_best - EV_second`` with common random numbers (both options from the
    ``shared`` draws) and without (the second option from the ``independent`` draws). Best and second come from the
    shared means."""
    order = np.argsort(shared.mean(axis=0))[::-1]
    b, s = order[0], order[1]
    n = len(shared)
    se_crn = float(np.std(shared[:, b] - shared[:, s], ddof=1) / math.sqrt(n))
    se_ind = float(math.sqrt((np.var(shared[:, b], ddof=1) + np.var(independent[:, s], ddof=1)) / n))
    return se_crn, se_ind


def decide_crn(se_crn, se_ind) -> tuple[str, dict, list[str]]:
    """Pass when the root-mean-square standard error over decisions falls by at least 30% with common random
    numbers."""
    se_crn, se_ind = np.asarray(se_crn, float), np.asarray(se_ind, float)
    rms_crn, rms_ind = math.sqrt(np.mean(se_crn**2)), math.sqrt(np.mean(se_ind**2))
    cut = 1 - rms_crn / rms_ind if rms_ind > 0 else 0.0
    per = 1 - se_crn[se_ind > 0] / se_ind[se_ind > 0]
    numbers = {
        "rms_se_crn": rms_crn,
        "rms_se_independent": rms_ind,
        "cut": cut,
        "median_per_decision_cut": float(np.median(per)) if len(per) else None,
        "decisions": len(se_crn),
    }
    return _state(cut >= bars.CRN_MIN_CUT), numbers, [f"RMS standard error cut {cut:.3f} (bar >= {bars.CRN_MIN_CUT})"]


def _crn_job(args) -> tuple[float, float] | None:
    event, seed, label_spec = args
    q = build_query(event)
    engine = fitted_engine()
    label = resolve(label_spec) or engine_label
    options = decision_options(q.scene)
    if len(options) < 2:
        return None
    consts = PerceptionConstants()
    perception = perceive(decision_frame(q), np.random.default_rng(seed), consts)
    # The engine needs two defenders for the offside line; a passer who sees fewer is left out (and counted).
    if sum(p.team == DEFENDERS for p in perception.players) < 2:
        return None
    shared = ev_samples(engine, perception, options, label, seed + 1, consts)
    independent = ev_samples(engine, perception, options, label, seed + 2, consts)
    return crn_standard_errors(shared, independent)


def run_crn(events, label_spec: str | None, workers: int, seed: int = 0) -> CheckResult:
    rng = np.random.default_rng(seed)
    picks = rng.choice(len(events), size=min(bars.CRN_DECISIONS, len(events)), replace=False)
    jobs = [(events[int(i)], 1000 * k, label_spec) for k, i in enumerate(picks)]
    with ProcessPoolExecutor(workers) as ex:
        every = list(ex.map(_crn_job, jobs, chunksize=4))
    got = [g for g in every if g is not None]
    state, numbers, lines = decide_crn([g[0] for g in got], [g[1] for g in got])
    numbers["skipped_fewer_than_two_seen_defenders_or_options"] = len(every) - len(got)
    numbers["label"] = label_spec or "engine (frame scene, no movement future yet)"
    return CheckResult(
        8,
        "label noise (common random numbers)",
        state,
        "CRN cut the MC standard error of EV_best - EV_second by >= 30% on 1,000 decisions",
        numbers,
        lines,
    )


def decide_speed(seconds) -> tuple[str, dict, list[str]]:
    """Pass when the mean wall time of one 8-option evaluation is at most 20 ms; on a failure, the cuts apply in
    order."""
    s = np.asarray(seconds, float) * 1000
    numbers = {
        "mean_ms": float(s.mean()),
        "median_ms": float(np.median(s)),
        "p95_ms": float(np.percentile(s, 95)),
        "decisions": len(s),
    }
    return _state(s.mean() <= bars.SPEED_BUDGET_S * 1000), numbers, [f"mean {s.mean():.1f} ms (bar <= 20 ms)"]


def run_speed(events, label_spec: str | None, decisions: int = 200, seed: int = 0) -> CheckResult:
    engine = fitted_engine()
    label = resolve(label_spec) or engine_label
    rng = np.random.default_rng(seed)
    times = []
    for i in rng.choice(len(events), size=min(decisions, len(events)), replace=False):
        q = build_query(events[int(i)])
        options = decision_options(q.scene)
        if len(options) < bars.SPEED_OPTIONS:
            continue
        label(engine, q.scene, options, 0)
        start = time.perf_counter()
        label(engine, q.scene, options, 0)
        times.append(time.perf_counter() - start)
    state, numbers, lines = decide_speed(times)
    return CheckResult(10, "8-option speed", state, "one 8-option evaluation <= 20 ms on CPU (mean)", numbers, lines)


# --------------------------------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------------------------------


def _say(text: str) -> None:
    sys.stderr.write(f"{text}\n")
    sys.stderr.flush()


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("check", choices=["2", "3", "4", "5", "6", "7", "8", "9", "10", "realism-features", "exports"])
    ap.add_argument("--model", help="movement factory, module:callable (session A)")
    ap.add_argument("--calibrated", help="calibrated-physics factory, module:callable (session A)")
    ap.add_argument("--movement-p", help="movement-based pass P, module:callable(engine, query, future, rp)")
    ap.add_argument(
        "--label", help="label function for checks 8 and 10, module:callable(engine, scene, options, seed)"
    )
    ap.add_argument("--future", default="constant_velocity", help="future for checks 6, 7 and the exports")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, help="first N events only (smoke runs)")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    start = time.time()

    def events(matches):
        got = load_events(matches)
        return got[: args.limit] if args.limit else got

    c = args.check
    if c == "2":
        specs = {
            "static": "static",
            "constant_velocity": "constant_velocity",
            "calibrated_physics": args.calibrated,
            "model": args.model,
        }
        result = run_movement_accuracy(events(td.SC_DEVELOPMENT), specs, args.workers)
    elif c == "3":
        result = run_movement_p(load_passes(td.SC_DEVELOPMENT), args.model, args.movement_p, args.workers)
    elif c == "4":
        result = run_value_gain(args.out / "value_gain.json")
    elif c == "5":
        result = run_event_shares(args.out / "event_shares.json")
    elif c == "6":
        result = run_realism(args.out / f"realism_{args.future.replace(':', '_')}.json")
    elif c == "7":
        result = run_anticipation(events(td.SC_DEVELOPMENT), args.future, args.workers)
    elif c == "8":
        result = run_crn(events(td.SC_CALIBRATION), args.label, args.workers)
    elif c == "9":
        result = run_lookahead(args.out / "lookahead.json")
    elif c == "10":
        result = run_speed(events(td.SC_DEVELOPMENT), args.label)
    elif c == "realism-features":
        feats = realism_features(events(td.SC_CALIBRATION + td.SC_DEVELOPMENT), args.future, args.workers)
        path = args.out / f"realism_features_{args.future.replace(':', '_')}.npz"
        args.out.mkdir(parents=True, exist_ok=True)
        np.savez(path, future=args.future, **feats)
        _say(f"wrote {path} ({len(feats['y'])} rows, {time.time() - start:.0f}s)")
        return
    else:
        factory = resolve(args.future)
        calib = events(td.SC_CALIBRATION)
        for p in (*export_ghost_test(calib, factory, args.out), *export_plausibility(calib, factory, args.out)):
            _say(f"wrote {p}")
        return
    path = result.write(args.out)
    _say(f"check {result.check} {result.name}: {result.state} ({time.time() - start:.0f}s) -> {path}")
    for line in result.log:
        _say(f"  {line}")


if __name__ == "__main__":
    main()
