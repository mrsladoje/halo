"""Gate 1a movement and event-tree checks (PRD §6.1 "Movement and event-tree checks", items 2 to 10).

    python -m halo_sport.gate1a_movement <check> [--model NAME] [--future NAME] [--out DIR]
    python -m halo_sport.gate1a_movement scoreboard --future learned --scope inner|dev

Each check has a pure decision function (``decide_*``, unit-tested on planted cases) and a runner (``run_*``) that
builds its inputs from the calibration and development matches, never the held-out ones. Every runner writes
``check_<n>.json`` with its state (``pass``, ``fail``, ``waits`` or ``not_applicable``), its bar, its numbers, its log
and, on a failure, the fallback of PRD §6.1. Bars live in ``halo_sport.gate1a_bars``.

A future is a factory ``MovementQuery -> SceneFuture``: ``static`` and ``constant_velocity`` are built in,
``calibrated_physics`` and ``learned`` come from session A's movement module, and ``module:callable`` names any other.
The scoreboard puts every movement metric of the baselines and one model side by side on one scope.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import math
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

from halo_sport import gate1a_bars as bars
from halo_sport import oracle
from halo_sport import tracking_data as td
from halo_sport.calibration import auc, brier, scene_pass_p, usable
from halo_sport.causal_tags import perceived_scene
from halo_sport.decision import (
    DEFENDERS,
    Frame,
    Perception,
    PerceptionConstants,
    answer_key,
    movement_draw,
    perceive,
    sample_scene,
    with_draw,
)
from halo_sport.event_trees import TreeConstants, tree_engine
from halo_sport.fit_value_shape import QueryFuture, load_value_shape
from halo_sport.kscev import (
    PITCH_X,
    PITCH_Y,
    Engine,
    EngineConstants,
    Option,
    OptionLabel,
    Scene,
    load_fitted_constants,
    offside_mask,
    second_last_defender_x,
    under_pressure,
    with_constants,
)
from halo_sport.lookahead import FITTED as LOOKAHEAD
from halo_sport.movement import Draw, MovementModel, PassFutures
from halo_sport.options import decision_options as perceived_decision_options
from halo_sport.options import generate_options
from halo_sport.scene_future import ConstantVelocityFuture, FrameFuture, SceneFuture
from halo_sport.validation_stats import (
    Interval,
    auc_gain,
    brier_cut,
    input_problems,
    paired_bootstrap,
    safe_auc,
    wilson,
)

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
    # What the result is evidence for: ``revision`` (source), ``model``, ``scope`` (matches), ``smoke`` and inputs.
    provenance: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.state == "fail":
            self.fallback = bars.FALLBACKS.get(self.check) or "The PRD names no fallback: report to the project lead."

    def write(self, out: Path, smoke: bool = False) -> Path:
        """``check_<n>.json``; a smoke run (``--limit``) writes ``check_<n>_smoke.json``, which no verdict reads."""
        out.mkdir(parents=True, exist_ok=True)
        self.provenance = {"revision": source_revision(), **self.provenance, "smoke": smoke}
        path = out / f"check_{self.check}{'_smoke' if smoke else ''}.json"
        path.write_text(json.dumps(asdict(self), indent=1, default=_json_default) + "\n")
        return path


INVALID = "invalid"  # the inputs cannot decide the check: never a pass
SOURCE_FILES = ("halo_sport",)


def source_revision() -> str:
    """The checkout's commit, with ``-dirty`` when files under ``SOURCE_FILES`` differ from it."""
    root = Path(__file__).resolve().parent.parent
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True)
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no", "--", *SOURCE_FILES],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return head.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")


def _invalid(numbers: dict, problems: Sequence[str]) -> tuple[str, dict, list[str]]:
    numbers = {**numbers, "invalid_input": list(problems)}
    return INVALID, numbers, [f"invalid input: {p}" for p in problems]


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
class MovementEvent:
    """A real pass and its end: ``end_frame`` is the first touch after the kick, by the receiver (``arrival``) or by
    an opponent (``interception``)."""

    rp: td.RealPass
    end_frame: int
    kind: str

    @property
    def match_id(self) -> str:
        return self.rp.match_id


def track(match_id: str) -> td.Tracking:
    if match_id not in _TRACKS:
        idsse = match_id in td.IDSSE_MATCHES
        _TRACKS[match_id] = td.idsse_tracking(match_id) if idsse else td.skillcorner_tracking(match_id)
    return _TRACKS[match_id]


def _samples(match_id: str) -> list[oracle.Sample]:
    """The oracle's completed passes and clean interceptions of one match, cached as JSON (IDSSE parses its XML)."""
    cached = OUT / "events" / f"{match_id}.json"
    if cached.exists():
        return oracle.load_samples(cached)
    tr = track(match_id)
    found = (
        oracle.idsse_samples(match_id, tr)
        if match_id in td.IDSSE_MATCHES
        else oracle.skillcorner_samples(match_id, tr)
    )
    cached.parent.mkdir(parents=True, exist_ok=True)
    cached.write_text(json.dumps([asdict(x) for x in found[0]]) + "\n")
    return found[0]


def movement_events(match_id: str, max_horizon: float = bars.MAX_HORIZON_S) -> list[MovementEvent]:
    """Every completed pass and clean interception of the match (oracle samples) that ends within ``max_horizon``."""
    tr = track(match_id)
    out = []
    for s in _samples(match_id):
        if not 0 < (s.end_row - s.kick_row) / tr.fps <= max_horizon:
            continue
        end = tuple(float(x) for x in oracle.end_point(tr, s))
        rp = td.RealPass(match_id, s.kick_row, s.passer, s.end_col, s.kind == "pass", False, s.sign, end, end)
        out.append(MovementEvent(rp, s.end_row, "arrival" if s.kind == "pass" else "interception"))
    return out


def oracle_exclusions(matches: Sequence[str]) -> dict[str, int]:
    """SkillCorner passes the oracle samples leave out, so outside every movement event, whatever their flight time:
    passes after a throw-in, and completed passes received by a teammate other than the target. IDSSE samples come
    from tracked kicks and have no such rule."""
    out = {"pass after a throw-in": 0, "reception by a teammate other than the target": 0}
    for m in matches:
        if m in td.IDSSE_MATCHES:
            continue
        rows = td.skillcorner_possessions(m)
        for cur, nxt in zip(rows, [*rows[1:], None], strict=True):
            if cur["end_type"] != "pass":
                continue
            if cur["game_interruption_before"].startswith("throw_in"):
                out["pass after a throw-in"] += 1
            elif (
                nxt is not None
                and cur["pass_outcome"] == "successful"
                and nxt["start_type"] == "pass_reception"
                and nxt["player_id"] != cur["player_targeted_id"]
            ):
                out["reception by a teammate other than the target"] += 1
    return out


def kicker_on_pitch(event: MovementEvent) -> bool:
    """The kicker is present at the kick frame (``Tracking.present``: a finite position and a finite velocity), so
    ``build_query`` (``tracking_data.scene_at``) can place him."""
    return bool(track(event.rp.match_id).present(event.rp.frame)[event.rp.passer])


def load_events(matches: Sequence[str]) -> list[MovementEvent]:
    """``movement_events`` of every match, without the events whose kicker is off the pitch at the kick frame."""
    found = [e for m in matches for e in movement_events(m)]
    kept = [e for e in found if kicker_on_pitch(e)]
    if len(kept) < len(found):
        _say(f"skipped {len(found) - len(kept)} of {len(found)} events: the kicker is off the pitch at the kick frame")
    return kept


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
            consts = load_fitted_constants()
        _ENGINE.append(Engine(consts))
    return _ENGINE[0]


_LABEL_ENGINE: list[Engine] = []


# The label engine has no ``futures`` provider: its ``V`` and ``C`` read the frame at the pass, so its value shape is
# the one fitted on that scene source (PRD: normalize with the same scene source as the labels).
LABEL_SCENE_SOURCE = "frame"


def label_engine() -> Engine:
    """The full label engine: fitted constants, the ``LABEL_SCENE_SOURCE`` value shape (coefficients and both
    normalization grids), the event trees with their fitted constants."""
    if not _LABEL_ENGINE:
        model, betas = load_value_shape(LABEL_SCENE_SOURCE)
        consts = replace(load_fitted_constants(), **betas)
        _LABEL_ENGINE.append(tree_engine(consts, model, TreeConstants.fitted()))
    return _LABEL_ENGINE[0]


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

    @property
    def mirror_y(self) -> float:
        """The mirror line of the unplayed option: the tracked ball at the release (the passer when it is missing),
        so the mirrored path starts where the played one does."""
        y = float(self.ball_xyz[0, 1]) if len(self.ball_xyz) else math.nan
        return y if math.isfinite(y) else float(self.scene.ball[1])

    def mirrored_ball(self) -> MovementQuery:
        """The same query with the ball path mirrored across ``y = mirror_y``: an unplayed destination at the same
        distance and the mirrored angle."""
        xyz = self.ball_xyz.copy()
        xyz[:, 1] = 2 * self.mirror_y - xyz[:, 1]
        return MovementQuery(**{**self.__dict__, "ball_xyz": xyz})


def build_query(event: MovementEvent) -> MovementQuery:
    rp = event.rp
    return query_at(rp.match_id, rp.frame, rp.passer, rp.attack_sign)


def query_at(match_id: str, frame: int, kicker: int, attack_sign: int) -> MovementQuery:
    """The query of a ball kicked by player column ``kicker`` at ``frame`` (a pass or a shot)."""
    tr = track(match_id)
    sm = td.scene_at(tr, frame, kicker, attack_sign, fitted_engine().consts, fitted_kinematics())
    offsets = np.unique(np.rint(np.arange(0.0, bars.MAX_HORIZON_S + 1e-9, BALL_STEP_S) * tr.fps).astype(int))
    frames = frame + offsets[frame + offsets < len(tr.ball)]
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
# Session A's movement sources, through its ``QueryFuture(source, consts)`` adapter over ``MovementQuery``.
MOVEMENT_SOURCES = {"calibrated_physics": "physics", "physics": "physics", "learned": "learned"}
MOVEMENT_FILES = {
    "calibrated_physics": "PHYSICS",
    "physics": "PHYSICS",
    "learned": "WEIGHTS",
}  # path constants of halo_sport.movement
_RESOLVED: dict[str, Callable] = {}


def available(spec: str) -> bool:
    """Whether ``spec`` resolves here: A's sources need its module and their fitted files."""
    if spec in BUILT_IN:
        return True
    if spec in MOVEMENT_SOURCES:
        return Path(getattr(importlib.import_module("halo_sport.movement"), MOVEMENT_FILES[spec])).exists()
    return importlib.util.find_spec(spec.partition(":")[0]) is not None


def resolve(spec: str | None):
    """A built-in factory by name, one of A's movement sources by name, or ``module:callable``; ``None`` stays
    ``None``. Resolved factories are cached per process, so a model loads once per worker."""
    if spec is None:
        return None
    if spec in BUILT_IN:
        return BUILT_IN[spec]
    if spec not in _RESOLVED:
        if spec in MOVEMENT_SOURCES:
            _RESOLVED[spec] = QueryFuture(MOVEMENT_SOURCES[spec], fitted_engine().consts)
        else:
            module, _, name = spec.partition(":")
            _RESOLVED[spec] = getattr(importlib.import_module(module), name)
    return _RESOLVED[spec]


def _scene_positions(scene: Scene) -> np.ndarray:
    return np.concatenate([scene.attackers.pos, scene.defenders.pos])


def metres_per_unit(track: td.Tracking) -> np.ndarray:
    """Physical metres per pitch unit along x and y: SkillCorner positions are stretched to ``PITCH_X`` by
    ``PITCH_Y`` (``skillcorner_xy``), IDSSE positions are already in metres."""
    if track.source == "idsse":
        return np.ones(2)
    length, width = td.skillcorner_pitch(track.match_id)
    return np.array([length / PITCH_X, width / PITCH_Y])


# --------------------------------------------------------------------------------------------------------------------
# Check 2: movement accuracy
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PlayerError:
    """One detected player at the end of one event: final and average displacement error, Mahalanobis² (NaN without
    a covariance). A future with no finite prediction for an observed player gets NaN errors, never a dropped row,
    so every future is scored on the same players (``population_problems``). ``player`` is the track column."""

    event: int
    horizon: float
    role: str
    fde: float
    ade: float
    mahalanobis_sq: float
    player: int = -1


def player_errors(event_id: int, event: MovementEvent, factory: Factory, coverage: bool = True) -> list[PlayerError]:
    """Errors of ``factory``'s future against the real positions, detected players only.

    FDE is at the event's end; ADE is the mean over the frames from the kick to the end where the player is detected;
    both in physical metres (``metres_per_unit``). With ``coverage``, a future that has ``covariance(t)`` also gives
    each player's Mahalanobis² in the pitch units of the covariance; the coverage bar is the model's, so the baselines
    are not asked.
    """
    q = build_query(event)
    tr = q.track
    scale = metres_per_unit(tr)
    cols = np.concatenate([q.att_cols, q.def_cols])
    future = factory(q)
    last = event.end_frame
    frames = np.arange(q.frame + 1, last + 1)
    errors = np.full((len(frames), len(cols)), np.nan)
    observed = np.zeros((len(frames), len(cols)), bool)
    for k, f in enumerate(frames):
        real = _turn(tr.pos[f, cols], q.attack_sign)
        pred = _scene_positions(future.at((f - q.frame) / tr.fps))
        observed[k] = tr.detected[f, cols] & np.isfinite(real).all(axis=1)
        errors[k] = np.linalg.norm((pred - real) * scale, axis=1)  # NaN where the prediction is not finite
    horizon = (last - q.frame) / tr.fps
    cov = future.covariance(horizon) if coverage and hasattr(future, "covariance") else None
    real_end = _turn(tr.pos[last, cols], q.attack_sign)
    pred_end = _scene_positions(future.at(horizon))
    out = []
    for j, c in enumerate(cols):
        if not observed[-1, j]:
            continue  # the observation is missing: no future is scored on this player
        m2 = math.nan
        if cov is not None:
            d = real_end[j] - pred_end[j]
            m2 = (
                float(d @ np.linalg.solve(cov[j], d))
                if np.isfinite(d).all() and np.isfinite(cov[j]).all()
                else math.nan
            )
        seen = errors[observed[:, j], j]
        out.append(
            PlayerError(
                event_id,
                horizon,
                ROLES.get(str(tr.group[c]), "unknown"),
                float(errors[-1, j]),
                float(seen.mean()),  # NaN when any observed frame has no finite prediction
                m2,
                int(c),
            )
        )
    return out


def population(rows: Sequence[PlayerError]) -> str:
    """A digest of the scored (event, player) pairs: equal digests mean the same eligible population."""
    keys = sorted((r.event, r.player) for r in rows)
    return hashlib.sha256(json.dumps(keys).encode()).hexdigest()[:16]


def population_problems(
    rows_by_future: dict[str, Sequence[PlayerError]], with_coverage: Sequence[str] = ()
) -> list[str]:
    """Why Check 2 cannot compare these futures: unequal (event, player) populations, non-finite errors, or some
    players without a Mahalanobis² for a future in ``with_coverage``."""
    out = []
    digests = {name: population(rows) for name, rows in rows_by_future.items()}
    if len(set(digests.values())) > 1:
        out.append(f"futures scored on different players: {digests}")
    for name, rows in rows_by_future.items():
        if not rows:
            out.append(f"{name}: no scored players")
        bad = sum(not (math.isfinite(r.fde) and math.isfinite(r.ade)) for r in rows)
        if bad:
            out.append(f"{name}: {bad} of {len(rows)} observed players without a finite prediction")
        if name in with_coverage:
            missing = sum(not math.isfinite(r.mahalanobis_sq) for r in rows)
            if 0 < missing < len(rows):  # none at all: the future has no covariance and the check waits
                out.append(f"{name}: {missing} of {len(rows)} players without a finite Mahalanobis²")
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
    fde_model: float | None,
    fde_cv: float,
    fde_calibrated: float | None,
    coverage: float | None,
    problems: Sequence[str] = (),
) -> tuple[str, list[str]]:
    """Pass when the model's FDE at 1-3 s is at least 40% below constant velocity's and 20% below calibrated
    physics', and its 2-sigma coverage lies within 86% ± 4 points. ``problems`` (``population_problems``) or a
    non-finite number make the inputs invalid."""
    nonfinite = [
        n
        for n, v in (("model", fde_model), ("constant velocity", fde_cv), ("calibrated physics", fde_calibrated))
        if v is not None and not math.isfinite(v)
    ]
    if coverage is not None and not math.isfinite(coverage):
        nonfinite.append("coverage")
    problems = [*problems, *(f"{n}: FDE or coverage not finite" for n in nonfinite)]
    if problems:
        return INVALID, [f"invalid input: {p}" for p in problems]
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
    event_id, event, spec, coverage = args
    return player_errors(event_id, event, resolve(spec), coverage)


def run_movement_accuracy(events, specs: dict[str, str | None], workers: int) -> CheckResult:
    summaries, rows_by_future = {}, {}
    with ProcessPoolExecutor(workers) as ex:
        for name, spec in specs.items():
            if spec is None:
                continue
            jobs = [(i, e, spec, name == "model") for i, e in enumerate(events)]
            rows = [r for part in ex.map(_errors_job, jobs, chunksize=16) for r in part]
            rows_by_future[name] = rows
            summaries[name] = summarize_errors(rows)
            summaries[name]["population"] = population(rows)
    fde = {n: s["fde_bar_band"] for n, s in summaries.items()}
    state, lines = decide_movement_accuracy(
        fde.get("model"),
        fde["constant_velocity"],
        fde.get("calibrated_physics"),
        summaries["model"]["coverage"] if "model" in summaries else None,
        population_problems(rows_by_future, ("model",)),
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


def decide_movement_p(p_pass, p_move, y, groups, expected_groups=None) -> tuple[str, dict, list[str]]:
    """The movement-based ``P`` replaces the pass ``P`` only if its AUC gain and its Brier cut each have a paired
    match-cluster bootstrap 95% CI above 0. Both ``P`` must be finite probabilities on every row, ``y`` must hold
    both outcomes, and every row needs a match identity (covering ``expected_groups``)."""
    n = len(y)
    problems = input_problems(
        n,
        probabilities={"pass P": p_pass, "movement P": p_move},
        binary={"completed": y},
        groups=groups,
        expected_groups=expected_groups,
    )
    if problems:
        return _invalid({"n": n}, problems)
    gain = auc_gain(p_move, p_pass, y, groups)
    cut = brier_cut(p_move, p_pass, y, groups)
    numbers = {"auc_gain": gain, "brier_cut": cut, "n": len(y)}
    lines = [f"AUC gain {gain.as_list()}", f"Brier cut {cut.as_list()}"]
    return _state(gain.above_zero and cut.above_zero), numbers, lines


def decide_lookahead(v, v_look, own_shot, groups) -> tuple[str, dict, list[str]]:
    """Go when ``V_look`` beats ``V`` on AUC for an own shot within 10 s with a paired match-cluster bootstrap 95% CI
    above 0."""
    n = len(own_shot)
    problems = input_problems(n, finite={"V": v, "V_look": v_look}, binary={"own shot": own_shot}, groups=groups)
    if problems:
        return _invalid({"n": n}, problems)
    gain = auc_gain(v_look, v, own_shot, groups)
    return _state(gain.above_zero), {"auc_gain": gain, "n": len(own_shot)}, [f"AUC gain {gain.as_list()}"]


def chase_scene(scene: Scene, predicted: Scene, reaction: float, clamp: float) -> Scene:
    """``scene`` with each defender put where the reach model's reaction drift lands him on his predicted state at
    ``reaction``: velocity ``v̂(τ)``, position ``x̂(τ) - τ v̂(τ)``, so his chase starts from ``(x̂(τ), v̂(τ))``. The
    offside line stays the one of ``scene``: offside is judged at the release."""
    d = predicted.defenders
    speed = np.hypot(*d.vel.T)[:, None]
    vel = d.vel * np.minimum(1.0, clamp / np.maximum(speed, 1e-9))
    line = second_last_defender_x(scene) if scene.offside_line is None else scene.offside_line
    return replace(scene, defenders=replace(scene.defenders, pos=d.pos - reaction * vel, vel=vel), offside_line=line)


def pressure_held(engine: Engine, scene: Scene) -> Engine:
    """``engine`` with the passer's pressure fixed at its value in ``scene``, whatever scene it later labels."""
    radius = math.inf if under_pressure(scene, engine.consts) else -math.inf
    return with_constants(engine, pressure_radius=radius)


def movement_pass_ps(
    engine: Engine, query: MovementQuery, future: SceneFuture, rp, delay: float
) -> tuple[float, float, bool]:
    """Pass ``P`` and movement ``P`` (PRD check 3) of the release-time aim ``rp.aim``. The pass ``P`` is the deployed
    engine's from the release scene (its fitted reaction); the movement ``P`` has every defender chase, after
    ``delay``, from his predicted state at ``delay``, with the passer's pressure and the offside line at their release
    values. The flag (a diagnostic only) says whether some attacker's offside position would change if the chase
    moved the line."""
    rp = replace(rp, played_aim=rp.aim)
    delayed = with_constants(engine, reaction=delay)
    chase = chase_scene(query.scene, future.at(delay), delay, delayed.consts.speed_clamp)
    tolerance = delayed.consts.offside_tolerance
    unfrozen = replace(chase, offside_line=None)
    moved = bool(not np.array_equal(offside_mask(query.scene, tolerance), offside_mask(unfrozen, tolerance)))
    p_pass = scene_pass_p(engine, query.scene, rp)
    return p_pass, scene_pass_p(pressure_held(delayed, query.scene), chase, rp), moved


def fitted_movement_delay() -> float:
    """The delay of the movement ``P`` fitted on the calibration passes (``fitted/movement_p.json``)."""
    return float(json.loads((Path(__file__).parent / "fitted" / "movement_p.json").read_text())["delay"])


def _movement_p_job(args) -> tuple[float, float, bool]:
    event, factory_spec, delay = args
    q = build_query(event)
    return movement_pass_ps(fitted_engine(), q, resolve(factory_spec)(q), event.rp, delay)


def run_movement_p(
    events, model: str | None, delay: float | None, workers: int, matches: Sequence[str] | None = None
) -> CheckResult:
    """Check 3 on ``events``; ``matches`` (when given) must each supply passes."""
    bar = "movement P beats pass P on AUC and on Brier, each with a paired bootstrap 95% CI above 0"
    if model is None:
        return CheckResult(3, "P with the movement model", "waits", bar, log=["waits for a movement future: --model"])
    delay = fitted_movement_delay() if delay is None else delay
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(_movement_p_job, [(e, model, delay) for e in events], chunksize=16))
    pairs = np.array([r[:2] for r in rows])
    moved = np.array([r[2] for r in rows], bool)
    y = np.array([e.rp.completed for e in events], float)
    groups = np.array([e.match_id for e in events])
    ids = [(e.match_id, e.rp.frame, e.rp.passer) for e in events]
    if len(set(ids)) < len(ids):
        state, numbers, lines = _invalid({"n": len(ids)}, [f"{len(ids) - len(set(ids))} duplicate pass identities"])
        return CheckResult(3, "P with the movement model", state, bar, numbers, lines)
    state, numbers, lines = decide_movement_p(pairs[:, 0], pairs[:, 1], y, groups, matches)
    if state == INVALID:
        return CheckResult(3, "P with the movement model", state, bar, numbers, lines)
    numbers["offside_would_move_without_the_freeze"] = int(moved.sum())
    lines += [f"diagnostic: on {int(moved.sum())} passes the chase would change an offside position (line frozen)"]
    numbers["by_match"] = {
        str(m): {
            "n": int(k.sum()),
            "auc_gain": safe_auc(pairs[k, 1], y[k]) - safe_auc(pairs[k, 0], y[k]),
            "brier_cut": brier(pairs[k, 0], y[k]) - brier(pairs[k, 1], y[k]),
        }
        for m in np.unique(groups)
        for k in [groups == m]
    }
    numbers["model"] = model
    numbers["delay_s"] = delay
    numbers["auc"] = {"pass": safe_auc(pairs[:, 0], y), "movement": safe_auc(pairs[:, 1], y)}
    numbers["brier"] = {"pass": brier(pairs[:, 0], y), "movement": brier(pairs[:, 1], y)}
    return CheckResult(3, "P with the movement model", state, bar, numbers, lines)


def run_lookahead(path: Path) -> CheckResult:
    bar = "V_look beats V on AUC for an own shot within 10 s, paired bootstrap 95% CI above 0"
    if not path.exists():
        return CheckResult(
            9, "lookahead go/no-go", "waits", bar, log=[f"waits for {path.name} (V_look is unassigned)"]
        )
    d = json.loads(path.read_text())["development"]
    state, numbers, lines = decide_lookahead(d["v"], d["v_look"], d["own_shot_10s"], d["groups"])
    return CheckResult(9, "lookahead go/no-go", state, bar, numbers, lines)


# --------------------------------------------------------------------------------------------------------------------
# Check 4: value gain
# --------------------------------------------------------------------------------------------------------------------


def decide_value_gain(
    frame, true, model, y, oracle_go: bool = True, groups=None, expected_groups=None
) -> tuple[str, dict, list[str]]:
    """Pass when ``AUC(model) - AUC(frame)`` is at least half of ``AUC(true) - AUC(frame)``.

    With the oracle a no-go (or no oracle gain), ``V`` uses the frame at the pass and the check does not apply.
    Every score must be finite and ``y`` must hold both outcomes; ``groups``, when given, must name a match on
    every row and cover ``expected_groups``.
    """
    n = len(y)
    problems = input_problems(
        n,
        finite={"frame": frame, "true": true, "model": model},
        binary={"outcome": y},
        groups=groups,
        expected_groups=expected_groups,
        need_groups=expected_groups is not None,
    )
    if problems:
        return _invalid({"n": n}, problems)
    y = np.asarray(y, bool)
    a_frame, a_true, a_model = (auc(np.asarray(x, float), y) for x in (frame, true, model))
    gain = a_true - a_frame
    numbers = {"auc_frame": a_frame, "auc_true": a_true, "auc_model": a_model, "oracle_gain": gain, "n": len(y)}
    if not oracle_go or gain <= 0:
        return "not_applicable", numbers, ["oracle no-go or no oracle gain: V uses the frame at the pass"]
    share = (a_model - a_frame) / gain
    numbers["recovered_share"] = share
    return _state(share >= bars.VALUE_GAIN_SHARE), numbers, [f"recovered {share:.3f} of the oracle gain"]


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_value_gain(path: Path, matches: Sequence[str] | None = None) -> CheckResult:
    bar = "the new V recovers >= 50% of the oracle's AUC gain (own shot within 10 s, development passes)"
    if not path.exists():
        return CheckResult(4, "value gain", "waits", bar, log=[f"waits for session C: {path.name}"])
    d = json.loads(path.read_text())
    dev = d["development"]
    v = dev["v"]
    groups = v.get("groups", dev.get("groups"))  # match identity of every development pass
    state, numbers, lines = decide_value_gain(
        v["frame"], v["true"], v["model"], v["own_shot_10s"], d["oracle"]["v_go"], groups, matches
    )
    if groups is None:
        state, numbers, lines = _invalid(numbers, ["groups: missing (no match identities)"])
    elif matches is not None and set(map(str, groups)) - set(map(str, matches)):
        state, numbers, lines = _invalid(
            numbers, [f"groups: passes from {sorted(set(map(str, groups)) - set(matches))}"]
        )
    if d["oracle"].get("c_go") and "c" not in dev:
        state, numbers, lines = _invalid(numbers, ["c: the cost oracle is a go but no turnover rows are given"])
    if "c" in dev:
        c = dev["c"]
        c_groups = c.get("groups")
        c_state, c_numbers, c_lines = decide_value_gain(
            c["frame"], c["true"], c["model"], c["opp_shot_10s"], d["oracle"]["c_go"], c_groups, matches
        )
        # The turnovers must come from the same population as the passes: the same matches, no others.
        if c_groups is None:
            c_state, c_lines = INVALID, [*c_lines, "c groups: missing (no match identities)"]
        else:
            outside = sorted(set(map(str, c_groups)) - set(map(str, matches if matches is not None else groups)))
            if outside:
                c_state, c_lines = INVALID, [*c_lines, f"c groups: turnovers from {outside}, not the passes' matches"]
        numbers["c_reported_only"] = c_numbers
        lines += [f"C (reported, no bar): {line}" for line in c_lines]
        if c_state == INVALID:
            state = INVALID
    return CheckResult(
        4, "value gain", state, bar, numbers, lines, provenance={"inputs": {path.name: file_hash(path)}}
    )


# --------------------------------------------------------------------------------------------------------------------
# Check 5: event shares
# --------------------------------------------------------------------------------------------------------------------


# The PRD's event shares (``event_shares.PASS_SHARES + SHOT_SHARES``; a test keeps the two lists equal).
REQUIRED_EVENT_SHARES = (
    "clean_interception",
    "loose_recovery_own",
    "out_of_play_pass",
    "attacker_recovery_block_near",
    "attacker_recovery_block_far",
    "attacker_recovery_save_near",
    "attacker_recovery_save_far",
    "corner_after_shot",
    "rebound_goal",
    "goal_deflection",
)


def event_share_problems(shares: dict[str, dict], matches: Sequence[str] | None = None) -> list[str]:
    """Why ``shares`` cannot decide Check 5: a required share missing, a simulated share that is not a finite
    probability, an empty or inconsistent denominator, a malformed CI, or per-match counts (the stratification) that
    do not add up to the totals or name other matches than ``matches``."""
    out = []
    for name in REQUIRED_EVENT_SHARES:
        s = shares.get(name)
        if s is None:
            out.append(f"{name}: missing")
            continue
        before = len(out)
        sim, k, n, ci = s.get("simulated"), s.get("measured_k"), s.get("measured_n"), s.get("ci")
        if not isinstance(sim, (int, float)) or not math.isfinite(sim) or not 0 <= sim <= 1:
            out.append(f"{name}: simulated share {sim!r} is not a probability")
        if not isinstance(n, int) or not isinstance(k, int) or n <= 0 or not 0 <= k <= n:
            out.append(f"{name}: measured {k!r} of {n!r} is not a share of a positive count")
        ends = list(ci) if isinstance(ci, (list, tuple)) else []
        if len(ends) != 2 or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in ends):
            out.append(f"{name}: CI {ci!r} is not two finite numbers")
        elif not 0 <= ends[0] <= ends[1] <= 1:
            out.append(f"{name}: CI {ci!r} is not an interval in [0, 1]")
        by_match = s.get("by_match")
        if not by_match:
            out.append(f"{name}: no per-match counts")
        else:
            if [sum(c[0] for c in by_match.values()), sum(c[1] for c in by_match.values())] != [k, n]:
                out.append(f"{name}: per-match counts do not add up to {k} of {n}")
            if matches is not None and not set(by_match) <= set(matches):
                out.append(f"{name}: counts from {sorted(set(by_match) - set(matches))}, outside the scope")
            if len(out) == before:  # well formed: the CI must be the one its per-match counts give
                want = measured_share_ci(by_match)
                if not np.allclose(ends, want, atol=1e-9):
                    out.append(f"{name}: CI {list(ends)} is not the match-cluster CI {want} of its per-match counts")
    if matches is not None:
        seen = {m for s in shares.values() if isinstance(s, dict) for m in (s.get("by_match") or {})}
        missing = sorted(set(map(str, matches)) - seen)
        if missing:
            out.append(f"no share has counts from {missing}: every match's failed passes and shots are simulated")
    return out


def measured_share_ci(by_match: dict[str, list[int]]) -> list[float]:
    """The match-cluster bootstrap 95% CI of a measured share from its per-match counts ``{match: [k, n]}``: the
    interval ``event_shares`` computes from the events themselves (``paired_bootstrap`` of the mean, seed 0)."""
    names = sorted(by_match)
    hits = np.concatenate([np.arange(by_match[m][1]) < by_match[m][0] for m in names]).astype(float)
    groups = np.concatenate([np.full(by_match[m][1], m) for m in names])
    ci = paired_bootstrap(lambda i: float(hits[i].mean()), len(hits), groups)
    return [ci.low, ci.high]


def decide_event_shares(shares: dict[str, dict], matches: Sequence[str] | None = None) -> tuple[str, dict, list[str]]:
    """Pass when every simulated share lies inside the match-cluster bootstrap 95% CI of its measured share (the
    ``ci`` that ``event_shares`` writes). Every share of ``REQUIRED_EVENT_SHARES`` must be present and well formed
    (``event_share_problems``)."""
    problems = event_share_problems(shares, matches)
    if problems:
        return _invalid({"shares": sorted(shares)}, problems)
    numbers, lines, ok = {}, [], True
    for name, s in sorted(shares.items()):
        lo, hi = s["ci"]
        inside = lo is not None and lo <= s["simulated"] <= hi
        ok &= inside
        numbers[name] = {
            "simulated": s["simulated"],
            "measured": s["measured_k"] / max(1, s["measured_n"]),
            "ci": [lo, hi],
            "n": s["measured_n"],
            "inside": inside,
            "by_match": s.get("by_match"),
        }
        lines.append(
            f"{name}: simulated {s['simulated']:.3f}, measured CI [{lo:.3f}, {hi:.3f}] {'ok' if inside else 'OUT'}"
        )
    return _state(ok and bool(shares)), numbers, lines


def run_event_shares(path: Path, matches: Sequence[str] | None = None) -> CheckResult:
    bar = "every simulated event share inside the measured 95% CI (calibration matches)"
    if not path.exists():
        return CheckResult(5, "event shares", "waits", bar, log=[f"waits for session B: {path.name}"])
    state, numbers, lines = decide_event_shares(json.loads(path.read_text())["shares"], matches)
    return CheckResult(
        5, "event shares", state, bar, numbers, lines, provenance={"inputs": {path.name: file_hash(path)}}
    )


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
    """Shape features of the real arrival frame (label 1) and the predicted one (label 0) of every event. Folds group
    by whole match, so a scope of ``k < 5`` matches runs ``k`` folds."""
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


PROBE = Path(__file__).with_name("realism_probe.py")


def run_probe(features: dict[str, np.ndarray], future: str, out_json: Path) -> Path | None:
    """Runs the offline classifier in a child process (scikit-learn never enters this module); ``None`` when the
    interpreter has no scikit-learn."""
    if importlib.util.find_spec("sklearn") is None:
        return None
    out_json.parent.mkdir(parents=True, exist_ok=True)
    npz = out_json.with_suffix(".npz")
    np.savez(npz, future=future, **features)
    cmd = [sys.executable, str(PROBE), str(npz), "--out", str(out_json)]
    done = subprocess.run(cmd, capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f"realism probe failed on {npz.name}: {done.stderr.strip().splitlines()[-1]}")
    return out_json


def decide_realism(oof_scores, labels, cv_auc: float | None) -> tuple[str, dict, list[str]]:
    """Pass when the pooled out-of-fold AUC of the real-vs-predicted classifier is at most 0.65 (PRD). The margin
    below constant velocity's AUC is reported, never decides."""
    a = auc(np.asarray(oof_scores, float), np.asarray(labels, bool))
    numbers = {"auc": a, "constant_velocity_auc": cv_auc, "n": len(labels)}
    lines = [f"classifier AUC {a:.3f} (bar <= {bars.REALISM_MAX_AUC})"]
    if cv_auc is not None:
        numbers["exploratory_margin_vs_constant_velocity"] = cv_auc - a
        lines.append(f"exploratory: {cv_auc - a:.3f} below constant velocity's {cv_auc:.3f} (no bar)")
    return _state(a <= bars.REALISM_MAX_AUC), numbers, lines


def realism_path(out: Path, future: str, tag: str = "gate") -> Path:
    return out / f"realism_{tag}_{future.replace(':', '_')}.json"


def realism_auc(path: Path) -> float | None:
    if not path.exists():
        return None
    d = json.loads(path.read_text())
    return auc(np.asarray(d["oof"], float), np.asarray(d["y"], bool))


def run_realism(out: Path, future: str) -> CheckResult:
    bar = "gradient-boosted classifier on the 5 non-training matches, 5-fold grouped by match: AUC <= 0.65"
    path = realism_path(out, future)
    if not path.exists():
        return CheckResult(6, "realism", "waits", bar, log=[f"run realism-features and the probe first: {path.name}"])
    d = json.loads(path.read_text())
    state, numbers, lines = decide_realism(d["oof"], d["y"], realism_auc(realism_path(out, "constant_velocity")))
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


def anticipation_gaps(event: MovementEvent, factory: Factory) -> tuple[float, float] | None:
    """``anticipation_responses`` averaged over the release's defenders; ``None`` when the mirrored destination is off
    the pitch."""
    got = anticipation_responses(event, factory)
    return None if got is None else (float(np.mean(got[0])), float(np.mean(got[1])))


def anticipation_responses(event: MovementEvent, factory: Factory) -> tuple[np.ndarray, np.ndarray] | None:
    """The PRD ball-path response and the old gap of each defender (the PRD's unit: each defender's displacement);
    ``None`` when the mirrored destination is off the pitch.

    From the same frame, each defender's predicted displacement over ``ANTICIPATION_WINDOW_S`` under the played ball
    path and under the path mirrored across ``y = mirror_y``. PRD: for each destination, the displacement toward it
    when the ball goes there minus toward it when the ball goes to the other one, averaged over both destinations; the
    release velocities both runs share cancel. Old gap (exploratory): toward the real destination minus toward the
    mirrored one, each under its own option's future. Both in physical metres (``metres_per_unit``).
    """
    q = build_query(event)
    dest = _ball_at(q, event.end_frame)
    mirrored = np.array([dest[0], 2 * q.mirror_y - dest[1]])
    if not (0 <= mirrored[1] <= PITCH_Y) or not np.isfinite(dest).all():
        return None
    t = bars.ANTICIPATION_WINDOW_S
    start = q.scene.defenders.pos
    scale = metres_per_unit(q.track)
    moved = [(factory(query).at(t).defenders.pos - start) * scale for query in (q, q.mirrored_ball())]
    units = []
    for target in (dest, mirrored):
        u = (target - start) * scale
        units.append(u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9))
    response = 0.5 * np.sum((moved[0] - moved[1]) * (units[0] - units[1]), axis=1)
    old_gap = np.sum(moved[0] * units[0], axis=1) - np.sum(moved[1] * units[1], axis=1)
    return response, old_gap


# Positive control (DEFAULT; the project lead sets the bar before the next development checkpoint): the same paired
# response, read ``CONTROL_DELAY_S`` after the first ball token that tells the played path from the mirrored one, so a
# model that reacts to the ball has had time to move. Its match-cluster CI must lie above 0: an inert future (constant
# velocity) passes the prefix test but fails here. Real defenders' response at the same time is reported beside it.
CONTROL_DELAY_S = 1.0
INFORMATIVE_M = 0.01  # m: the played and mirrored ball paths differ by more than this from the first such token


def first_informative_time(query: MovementQuery) -> float | None:
    """The time of the first ball token where the played path and the mirrored one differ (``None`` if never)."""
    m = query.mirrored_ball()
    gap = np.linalg.norm((query.ball_xyz[:, :2] - m.ball_xyz[:, :2]) * metres_per_unit(query.track), axis=1)
    hit = np.flatnonzero(np.isfinite(gap) & (gap > INFORMATIVE_M))
    return float(query.ball_times[hit[0]]) if len(hit) else None


def control_response(event: MovementEvent, factory: Factory) -> tuple[float, float, float, float] | None:
    """The positive control of one event: the paired ball-path response (as ``anticipation_gaps``) at
    ``t = first informative token + CONTROL_DELAY_S``, the model's played-path displacement toward the destination
    beyond constant velocity's, and the real defenders' displacement toward it beyond constant velocity's, each a
    mean over the tracked defenders in metres; with ``t``. ``None`` when the mirrored destination is off the pitch,
    the paths never differ, or ``t`` falls after the event's end (the ball has arrived)."""
    q = build_query(event)
    dest = _ball_at(q, event.end_frame)
    mirrored = np.array([dest[0], 2 * q.mirror_y - dest[1]])
    t0 = first_informative_time(q)
    if t0 is None or not (0 <= mirrored[1] <= PITCH_Y) or not np.isfinite(dest).all():
        return None
    t = t0 + CONTROL_DELAY_S
    frame = q.frame + int(round(t * q.track.fps))
    if frame > event.end_frame:
        return None
    start = q.scene.defenders.pos
    scale = metres_per_unit(q.track)
    moved = [(factory(query).at(t).defenders.pos - start) * scale for query in (q, q.mirrored_ball())]
    units = []
    for target in (dest, mirrored):
        u = (target - start) * scale
        units.append(u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9))
    response = 0.5 * np.sum((moved[0] - moved[1]) * (units[0] - units[1]), axis=1)
    inert = (ConstantVelocityFuture(q.scene).at(t).defenders.pos - start) * scale
    real_pos = _turn(q.track.pos[frame, q.def_cols], q.attack_sign)
    seen = q.track.detected[frame, q.def_cols] & np.isfinite(real_pos).all(axis=1)
    if not seen.any():
        return None
    model_extra = np.sum((moved[0] - inert) * units[0], axis=1)
    real_extra = np.sum(((real_pos - start) * scale - inert) * units[0], axis=1)
    return float(np.mean(response[seen])), float(np.mean(model_extra[seen])), float(np.mean(real_extra[seen])), t


def decide_control(responses, groups, expected_groups=None) -> tuple[str, dict, list[str]]:
    """Pass when the lower end of the match-cluster bootstrap 95% CI of the control response lies above 0."""
    n = len(responses)
    problems = input_problems(
        n, finite={"control response": responses}, groups=groups, expected_groups=expected_groups
    )
    if problems:
        return _invalid({"n": n}, problems)
    responses = np.asarray(responses, float)
    ci = paired_bootstrap(lambda i: float(responses[i].mean()), n, groups)
    numbers = {"control_response_m": ci, "by_match": by_match_means(responses, groups), "n": n}
    line = f"positive control {ci.as_list()} m at {CONTROL_DELAY_S} s after the first informative token (CI > 0)"
    return _state(ci.above_zero), numbers, [line]


def _control_job(args) -> tuple[float, float, float, float] | None:
    event, spec = args
    return control_response(event, resolve(spec))


def control_rows(events, spec: str, ex: ProcessPoolExecutor) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Control responses, model and real displacement beyond constant velocity, and match ids of the usable events."""
    got = list(ex.map(_control_job, [(e, spec) for e in events], chunksize=16))
    keep = [i for i, g in enumerate(got) if g is not None]
    rows = np.array([got[i] for i in keep]).reshape(-1, 4)
    return rows[:, 0], rows[:, 1], rows[:, 2], np.array([events[i].match_id for i in keep])


def by_match_means(values, groups) -> dict[str, float]:
    values, groups = np.asarray(values, float), np.asarray(groups)
    return {str(m): float(values[groups == m].mean()) for m in np.unique(groups)}


def decide_anticipation(responses, groups, old_gaps=None, expected_groups=None) -> tuple[str, dict, list[str]]:
    """Pass when the upper end of the match-cluster bootstrap 95% CI of the mean ball-path response is below
    ``ANTICIPATION_MAX_M``. The old gap is reported, never decides. Every response (and old gap) must be finite,
    every row needs a match, and every match of ``expected_groups`` must supply rows."""
    n = len(responses)
    finite = {"response": responses} | ({} if old_gaps is None else {"old gap": old_gaps})
    problems = input_problems(n, finite=finite, groups=groups, expected_groups=expected_groups)
    if problems:
        return _invalid({"n": n}, problems)
    responses = np.asarray(responses, float)
    ci = paired_bootstrap(lambda i: float(responses[i].mean()), len(responses), groups)
    numbers = {"mean_response_m": ci, "by_match": by_match_means(responses, groups), "n": len(responses)}
    lines = [f"ball-path response {ci.as_list()} m (match-cluster CI, upper end < {bars.ANTICIPATION_MAX_M})"]
    if old_gaps is not None:
        old_gaps = np.asarray(old_gaps, float)
        exp = paired_bootstrap(lambda i: float(old_gaps[i].mean()), len(old_gaps), groups)
        numbers["exploratory_old_gap_m"] = exp
        numbers["exploratory_old_gap_by_match"] = by_match_means(old_gaps, groups)
        lines.append(f"exploratory old gap {exp.as_list()} m (no bar)")
    return _state(ci.high_below(bars.ANTICIPATION_MAX_M)), numbers, lines


def _anticipation_job(args) -> tuple[np.ndarray, np.ndarray] | None:
    event, spec = args
    return anticipation_responses(event, resolve(spec))


def anticipation_rows(events, spec: str, ex: ProcessPoolExecutor) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """PRD responses, old gaps and match ids, one row per defender (the PRD's unit, so every defender weighs the
    same whatever his release's defender count), of the events with an on-pitch mirrored destination. The CI
    resamples whole matches, so the defenders of one release never count as independent."""
    got = list(ex.map(_anticipation_job, [(e, spec) for e in events], chunksize=16))
    keep = [i for i, g in enumerate(got) if g is not None]
    if not keep:
        return np.zeros(0), np.zeros(0), np.zeros(0, str)
    return (
        np.concatenate([got[i][0] for i in keep]),
        np.concatenate([got[i][1] for i in keep]),
        np.concatenate([np.full(len(got[i][0]), events[i].match_id) for i in keep]),
    )


PLAUSIBILITY_SCORES = "plausibility_scores.json"  # the blind raters' {scene id: score}, beside the review key


def combine_check_7(numerical: str, blind: str | None, control: str = "pass") -> str:
    """Check 7's verdict: a pass needs the numerical (prefix) probe, the positive control and the complete blind
    review; invalid input in any is invalid; a failure in any fails; without the blind review it waits for it."""
    states = [numerical, control] + ([] if blind is None else [blind])
    if INVALID in states:
        return INVALID
    if "fail" in states:
        return "fail"
    return "pass" if blind == "pass" else "waits"


def run_anticipation(
    events, spec: str, workers: int, out: Path | None = None, matches: Sequence[str] | None = None
) -> CheckResult:
    """Check 7: the numerical probe on ``events`` (every match of ``matches`` must supply rows) and the blind review
    (``PLAUSIBILITY_SCORES`` and the review key under ``out``); a pass needs both (``combine_check_7``)."""
    with ProcessPoolExecutor(workers) as ex:
        responses, old_gaps, groups = anticipation_rows(events, spec, ex)
        control, model_extra, real_extra, control_groups = control_rows(events, spec, ex)
    state, numbers, lines = decide_anticipation(responses, groups, old_gaps, matches)
    numbers["future"] = spec
    numbers["numerical_state"] = state
    control_state, numbers["positive_control"], control_lines = decide_control(control, control_groups, matches)
    numbers["positive_control"]["model_beyond_constant_velocity_m"] = (
        float(np.mean(model_extra)) if len(control) else None
    )
    numbers["positive_control"]["real_beyond_constant_velocity_m"] = (
        float(np.mean(real_extra)) if len(control) else None
    )
    numbers["control_state"] = control_state
    lines += control_lines
    blind = None
    scores_path = None if out is None else out / PLAUSIBILITY_SCORES
    if scores_path is not None and scores_path.exists():
        key = json.loads((out / "plausibility_review_key.json").read_text())
        blind, numbers["blind_review"], blind_lines = decide_plausibility(json.loads(scores_path.read_text()), key)
        lines += [f"blind review: {line}" for line in blind_lines]
    else:
        lines.append("blind review: no ratings yet")
    numbers["blind_state"] = blind
    return CheckResult(
        7,
        "anticipation probe and blind review",
        combine_check_7(state, blind, control_state),
        "defenders' displacement in 0.6 s toward a destination when the ball goes there minus when it goes to the "
        "mirrored one: upper end of the 95% CI below 0.05 m (development passes); positive control "
        f"{CONTROL_DELAY_S} s after the first informative ball token: CI above 0; blind review of all "
        f"{bars.PLAUSIBILITY_SCENES} scenes within {bars.PLAUSIBILITY_MAX_GAP} points",
        numbers,
        lines,
    )


def ball_on_path(query: MovementQuery, t: float) -> np.ndarray:
    """The ball of ``query``'s path at ``t`` (linear between its tokens; the release ball before the first finite
    token, the last finite token after it)."""
    ok = np.isfinite(query.ball_xyz[:, :2]).all(axis=1)
    if not ok.any():
        return query.scene.ball.astype(float)
    times, xy = query.ball_times[ok], query.ball_xyz[ok, :2]
    return np.array([np.interp(t, times, xy[:, 0]), np.interp(t, times, xy[:, 1])])


def export_plausibility(events, factory: Factory, out: Path, seed: int = 0) -> tuple[Path, Path]:
    """``PLAUSIBILITY_SCENES`` calibration scenes, half with the played option and half with the mirrored unplayed
    one, each with the predicted response every 0.5 s to the arrival and the ball where its path puts it at each of
    those times; the shown path stops at the arrival. The key goes to a separate file."""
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
        flight = (q.ball_times <= horizon + 1e-9) & np.isfinite(q.ball_xyz[:, :2]).all(axis=1)
        path = q.ball_xyz[flight, :2]
        sid = f"plaus-{k + 1:02d}"
        scenes.append(
            {
                "id": sid,
                "at_pass": scene_json(q.scene, q.scene.ball),
                "ball_path": [[round(float(x), 2), round(float(y), 2)] for x, y in path],
                "response": [
                    {"t": round(float(t), 2), **scene_json(future.at(float(t)), ball_on_path(q, float(t)))}
                    for t in times
                ],
            }
        )
        key.append({"id": sid, "played": bool(played[k]), "match": e.match_id, "frame": e.rp.frame})
    return _write_pair(out / "plausibility_review.json", scenes, out / "plausibility_review_key.json", key)


PLAUSIBILITY_RANGE = (1.0, 5.0)  # the raters' score scale


PLAUSIBILITY_MATCHES = td.IDSSE_MATCHES + td.SC_CALIBRATION  # PRD: the review scenes are calibration scenes


def plausibility_key_problems(key: list[dict]) -> list[str]:
    """Why a review key is not the PRD's: not ``PLAUSIBILITY_SCENES`` (20) distinct scenes, not half played and half
    unplayed (10 and 10), or a scene without its calibration match and frame (``export_plausibility`` writes both)."""
    out = []
    n, played = len(key), sum(bool(k.get("played")) for k in key)
    if n != bars.PLAUSIBILITY_SCENES or len({k.get("id") for k in key}) != n:
        out.append(
            f"the key holds {n} scenes ({len({k.get('id') for k in key})} distinct), not {bars.PLAUSIBILITY_SCENES}"
        )
    if played * 2 != bars.PLAUSIBILITY_SCENES or (n - played) * 2 != bars.PLAUSIBILITY_SCENES:
        out.append(f"{played} played and {n - played} unplayed scenes, not {bars.PLAUSIBILITY_SCENES // 2} of each")
    foreign = [
        k.get("id")
        for k in key
        if str(k.get("match")) not in PLAUSIBILITY_MATCHES or not isinstance(k.get("frame"), int)
    ]
    if foreign:
        out.append(f"scenes without a calibration match and frame: {foreign}")
    return out


def plausibility_problems(scores: dict[str, float], key: list[dict]) -> list[str]:
    """Why the blind ratings cannot decide: a key that is not the PRD's (``plausibility_key_problems``), a scene of
    the key without a score, a score for no scene of the key, a score that is not a finite number on
    ``PLAUSIBILITY_RANGE``, or a key without both played and unplayed scenes."""
    ids = {k["id"] for k in key}
    out = plausibility_key_problems(key)
    missing, extra = sorted(ids - set(scores)), sorted(set(scores) - ids)
    if missing:
        out.append(f"{len(missing)} of {len(ids)} scenes not rated: {missing}")
    if extra:
        out.append(f"ratings for scenes outside the key: {extra}")
    lo, hi = PLAUSIBILITY_RANGE
    bad = sorted(i for i, v in scores.items() if not isinstance(v, (int, float)) or not lo <= float(v) <= hi)
    if bad:
        out.append(f"scores outside {lo:g} to {hi:g} or not numbers: {bad}")
    if {k["played"] for k in key} != {True, False}:
        out.append("the key needs both played and unplayed scenes")
    return out


def decide_plausibility(scores: dict[str, float], key: list[dict]) -> tuple[str, dict, list[str]]:
    """Pass when the mean score of the unplayed responses lies within 0.5 points of the played mean. Every scene of
    the key needs one valid score (``plausibility_problems``)."""
    problems = plausibility_problems(scores, key)
    if problems:
        return _invalid({"rated": len(scores), "scenes": len(key)}, problems)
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


_MOVERS: list[MovementModel] = []


def learned_label(engine: Engine, scene: Scene, options: list[Option], seed: int) -> list[OptionLabel]:
    """The engine's labels with the learned movement future: ``seed`` draws one hidden state (scene mode ``u`` and
    per-player noise ``z``) that every option of this call shares."""
    if not _MOVERS:
        _MOVERS.append(MovementModel.load(consts=engine.consts))
    return labels_with_draw(engine, scene, options, movement_draw(scene, np.random.default_rng(seed)))


def labels_with_draw(engine: Engine, scene: Scene, options: list[Option], draw: Draw) -> list[OptionLabel]:
    """The engine's labels with the learned movement future of one hidden-state draw, shared by every option."""
    if not _MOVERS:
        _MOVERS.append(MovementModel.load(consts=engine.consts))
    learned = Engine(engine.consts, engine.model, engine.trees, PassFutures(_MOVERS[0], engine.consts))
    return with_draw(learned, draw).label(scene, options)


def decision_options(scene: Scene, k: int = bars.SPEED_OPTIONS) -> list[Option]:
    """Up to ``k`` options of the PRD §6.2 generator (``options.generate_options``)."""
    return generate_options(scene, k)[0]


def sampled_decision_options(event: MovementEvent, perception: Perception) -> list[Option]:
    """The options of a labelled decision, as the dataset generator builds them: from the scene the passer perceives
    (``causal_tags.perceived_scene``), never the true one, cut to the sampled count (``options.option_count``, 4 to
    8) and in the shared seeded order (``options.shuffle_options``)."""
    if not isinstance(perception, Perception):
        raise TypeError("options come from the perception only: pass the decision's Perception, not a true Scene")
    match_id, frame = event.rp.match_id, event.rp.frame
    return perceived_decision_options(perceived_scene(perception), match_id, frame)[0]


def _gk_index(team) -> int | None:
    return int(np.argmax(team.is_gk)) if team.is_gk.any() else None


def decision_frame(query: MovementQuery) -> Frame:
    """The true state at a real release as a decision ``Frame``; the ball came from where it was 1 s before, and
    players behind the passer are remembered from where they were 1.5 s before."""
    s = query.scene
    tr = query.track
    before = max(0, query.frame - int(tr.fps))
    ball_from = _turn(tr.ball[before, :2], query.attack_sign) if tr.period[before] == tr.period[query.frame] else None
    past_age = Frame.past_age
    past_frame = query.frame - int(round(past_age * tr.fps))
    if past_frame >= 0 and tr.period[past_frame] == tr.period[query.frame]:
        past_att = _turn(tr.pos[past_frame, query.att_cols], query.attack_sign)
        past_def = _turn(tr.pos[past_frame, query.def_cols], query.attack_sign)
    else:
        past_att = past_def = None
    return Frame(
        s.attackers.pos,
        s.attackers.vel,
        s.defenders.pos,
        s.defenders.vel,
        s.passer,
        _gk_index(s.attackers),
        _gk_index(s.defenders),
        None if ball_from is None or not np.isfinite(ball_from).all() else tuple(ball_from),
        past_att,
        past_def,
        past_age,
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


def crn_standard_errors(shared: np.ndarray, independent: np.ndarray, select: np.ndarray) -> tuple[float, float]:
    """Monte Carlo standard errors of ``EV_best - EV_second`` with common random numbers (both options from the
    ``shared`` draws) and without (the second option from the ``independent`` draws). Best and second come from the
    means of a third, separate set of draws, ``select``, so the choice does not favour either estimate."""
    order = np.argsort(select.mean(axis=0))[::-1]
    b, s = order[0], order[1]
    n = len(shared)
    se_crn = float(np.std(shared[:, b] - shared[:, s], ddof=1) / math.sqrt(n))
    se_ind = float(math.sqrt((np.var(shared[:, b], ddof=1) + np.var(independent[:, s], ddof=1)) / n))
    return se_crn, se_ind


def decide_crn(se_crn, se_ind, flips=None) -> tuple[str, dict, list[str]]:
    """Pass when the root-mean-square standard error over decisions falls by at least 30% with common random
    numbers. ``flips`` (the best option differs between two independent labels of a decision) is reported."""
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
    lines = [f"RMS standard error cut {cut:.3f} (bar >= {bars.CRN_MIN_CUT})"]
    if flips is not None:
        k = int(np.sum(flips))
        numbers["best_option_flip_share"] = k / len(flips)
        numbers["flip_ci95"] = list(wilson(k, len(flips)))
        lines.append(f"best option flips in {k} of {len(flips)} decisions")
    return _state(cut >= bars.CRN_MIN_CUT), numbers, lines


LABEL_INPUTS = ("constants.json", "value_shape.json", "xt_grid.json")  # fitted files the frame label engine reads


def label_input_hashes(label_spec: str | None = None) -> dict[str, str]:
    """SHA-256 of every fitted file the label engine reads (the learned labeller also reads the movement weights)."""
    names = LABEL_INPUTS + (() if label_spec is None else ("movement_weights.npz", "movement_spread.json"))
    fitted = Path(__file__).parent / "fitted"
    return {n: file_hash(fitted / n) for n in names if (fitted / n).exists()}


def corpus_key_constants() -> PerceptionConstants:
    """The answer-key setting of the corpus generator (``generate_dataset``): ``CORPUS_KEY_SAMPLES`` (48) hidden-state
    samples in antithetic pairs."""
    from halo_sport import generate_dataset as gd  # noqa: PLC0415 (the generator imports this module)

    return PerceptionConstants(key_samples=gd.CORPUS_KEY_SAMPLES, antithetic=True)


def pair_means(keys, antithetic: bool = True) -> np.ndarray:
    """``EV_i`` of every option of an answer key ``(samples, options)``; with antithetic samples, the means of each
    pair (a draw and its negated draw are adjacent), the units the corpus's standard error uses (PRD §6.4)."""
    ev = np.column_stack([np.asarray(k.ev_samples, float) for k in keys])
    return ev.reshape(-1, 2, ev.shape[1]).mean(axis=1) if antithetic else ev


def _crn_job(args) -> tuple[float, float, bool, dict] | str:
    """One generated decision of the corpus (``generate_dataset.label`` of a calibration moment, 48 antithetic
    hidden-state samples, the generator's filters with ``g_min`` from 3 x SE): standard errors of
    ``EV_best - EV_second`` with and without common random numbers, whether the best option of two independent keys
    differs, and the decision's record. A moment the generator does not keep gives its filter's name instead.

    Best and second are the generator's own key's. The two standard errors come from two further independent answer
    keys on the same perception and options, so the key that passed the ``g_min`` filter never measures its own
    noise: ``shared`` takes both options from one key (common random numbers), ``independent`` takes the second
    option from the other key."""
    from halo_sport import generate_dataset as gd  # noqa: PLC0415 (the generator imports this module)

    moment, seed = args
    cfg = corpus_key_constants()
    gen = gd.label(moment, seed, cfg)
    reason = gd.drop_reason(gen)
    if reason is not None:
        return reason
    engine = label_engine()
    shared, independent = (
        pair_means(answer_key(gen.perception, gen.options, engine, np.random.default_rng([seed, j]), cfg, gen.offside))
        for j in (1, 2)
    )
    se_crn, se_ind = crn_standard_errors(shared, independent, pair_means(gen.keys))
    flip = bool(np.argmax(shared.mean(axis=0)) != np.argmax(independent.mean(axis=0)))
    record = {
        "moment": moment.key,
        "match": moment.match,
        "frame": int(moment.frame),
        "kind": moment.kind,
        "seed": int(seed),
        "offside": bool(gen.offside),
        "options": [[o.ball_type, None if o.aim is None else [float(o.aim[0]), float(o.aim[1])]] for o in gen.options],
    }
    return se_crn, se_ind, flip, record


def run_crn(moments, label_spec: str | None, workers: int, seed: int = 0) -> CheckResult:
    """Check 8 (PRD §6.1) on exactly ``CRN_DECISIONS`` generated decisions: corpus moments in a fixed random order,
    labelled by the corpus generator, kept only when it keeps them. The bar compares the root-mean-square standard
    error of ``EV_best - EV_second`` with and without common random numbers (``decide_crn``)."""
    if label_spec is not None:
        raise ValueError("check 8 measures the corpus generator's label engine; --label does not apply")
    order = np.random.default_rng(seed).permutation(len(moments))
    got, dropped, start = [], {}, 0
    with ProcessPoolExecutor(workers) as ex:
        while len(got) < bars.CRN_DECISIONS and start < len(order):
            batch = order[start : start + 4 * workers]
            jobs = [(moments[int(i)], 1_000_003 * seed + start + k) for k, i in enumerate(batch)]
            for r in ex.map(_crn_job, jobs):
                if isinstance(r, str):
                    dropped[r] = dropped.get(r, 0) + 1
                elif len(got) < bars.CRN_DECISIONS:
                    got.append(r)
            start += len(batch)
            _say(f"check 8: {len(got)} generated decisions from {start} moments")
    if len(got) < bars.CRN_DECISIONS:
        raise ValueError(
            f"only {len(got)} generated decisions from {start} moments; check 8 needs {bars.CRN_DECISIONS}"
        )
    state, numbers, lines = decide_crn([g[0] for g in got], [g[1] for g in got], [g[2] for g in got])
    numbers["moments_labelled"] = start
    numbers["moments_not_generated"] = dict(sorted(dropped.items()))
    numbers["label"] = "label_engine"
    numbers["decisions_detail"] = [{**g[3], "se_crn": g[0], "se_independent": g[1], "flip": g[2]} for g in got]
    identities = json.dumps([[g[3]["moment"], g[3]["seed"], g[3]["options"]] for g in got]).encode()
    cfg = corpus_key_constants()
    provenance = {
        "model": "label_engine",
        "scene_source": "generated decisions (generate_dataset.label): options from the perceived scene; labels "
        f"from {cfg.key_samples} hidden-state samples of the perception in antithetic pairs, standard errors from "
        "the pair means",
        "value_shape_source": LABEL_SCENE_SOURCE,
        "inputs": {**label_input_hashes(None), "decisions_and_options": hashlib.sha256(identities).hexdigest()},
        "seed": seed,
    }
    return CheckResult(
        8,
        "label noise (common random numbers)",
        state,
        "CRN cut the MC standard error of EV_best - EV_second by >= 30% on 1,000 generated decisions",
        numbers,
        lines,
        provenance=provenance,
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
    engine = label_engine()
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
    provenance = {"model": label_spec or "label_engine", "inputs": label_input_hashes(label_spec), "seed": seed}
    return CheckResult(
        10,
        "8-option speed",
        state,
        "one 8-option evaluation <= 20 ms on CPU (mean)",
        numbers,
        lines,
        provenance=provenance,
    )


# --------------------------------------------------------------------------------------------------------------------
# Check 8 follow-up: where the label noise comes from
# --------------------------------------------------------------------------------------------------------------------


def _noise_job(args) -> dict | None:
    """For one decision, ``EV`` of every option on ``key_samples`` samples in four sets: the movement draw alone
    varies (one perceived scene), the perceived scene alone varies (one draw), and two independent sets where both
    vary."""
    event, seed = args
    q = build_query(event)
    engine = label_engine()
    consts = PerceptionConstants()
    perception = perceive(decision_frame(q), np.random.default_rng(seed), consts)
    options = sampled_decision_options(event, perception)
    if len(options) < 2:
        return None
    if sum(p.team == DEFENDERS for p in perception.players) < 2:
        return None
    rng = np.random.default_rng(seed + 1)
    k = consts.key_samples

    def ev(scene, draw):
        return [lab.ev for lab in labels_with_draw(engine, scene, options, draw)]

    scene0 = sample_scene(perception, rng, consts)
    draw0 = movement_draw(scene0, rng)
    start = time.perf_counter()
    sets = {
        "movement": [ev(scene0, movement_draw(scene0, rng)) for _ in range(k)],
        "scene": [ev(sample_scene(perception, rng, consts), draw0) for _ in range(k)],
    }
    for name in ("both_1", "both_2"):
        rows = []
        for _ in range(k):
            scene = sample_scene(perception, rng, consts)
            rows.append(ev(scene, movement_draw(scene, rng)))
        sets[name] = rows
    seconds = (time.perf_counter() - start) / (4 * k)
    return {"sets": {n: np.array(v).tolist() for n, v in sets.items()}, "seconds_per_label": seconds}


def decompose_noise(rows: list[dict]) -> dict:
    """Per decision, the variance of ``EV_best - EV_second`` (best and second from the mean of both full sets) in
    each set; the shares of the movement draw and the perceived scene; how often the best option of one full set
    differs from the other's; the RMS standard error of a ``key_samples`` label over the median gap."""
    var = {n: [] for n in ("movement", "scene", "both")}
    flips, gaps = [], []
    for r in rows:
        s = {n: np.asarray(v, float) for n, v in r["sets"].items()}
        both = np.concatenate([s["both_1"], s["both_2"]])
        order = np.argsort(both.mean(axis=0))[::-1]
        b, c = order[0], order[1]
        for n, x in (("movement", s["movement"]), ("scene", s["scene"]), ("both", both)):
            var[n].append(float(np.var(x[:, b] - x[:, c], ddof=1)))
        flips.append(int(np.argmax(s["both_1"].mean(axis=0)) != np.argmax(s["both_2"].mean(axis=0))))
        gaps.append(float(both[:, b].mean() - both[:, c].mean()))
    k = len(rows[0]["sets"]["both_1"])
    mean_var = {n: float(np.mean(v)) for n, v in var.items()}
    parts = mean_var["movement"] + mean_var["scene"]
    rms_se = math.sqrt(mean_var["both"] / k)
    return {
        "decisions": len(rows),
        "key_samples": k,
        "mean_variance": mean_var,
        "share_movement_draw": mean_var["movement"] / parts if parts > 0 else None,
        "share_perceived_scene": mean_var["scene"] / parts if parts > 0 else None,
        "share_event_tree_draws": 0.0,
        "additivity_both_over_sum": mean_var["both"] / parts if parts > 0 else None,
        "best_option_flip_share": float(np.mean(flips)),
        "flip_ci95": list(wilson(int(np.sum(flips)), len(flips))),
        "rms_se_of_label": rms_se,
        "median_gap": float(np.median(gaps)),
        "rms_se_over_median_gap": rms_se / float(np.median(gaps)) if np.median(gaps) > 0 else None,
        "seconds_per_label_mean": float(np.mean([r["seconds_per_label"] for r in rows])),
    }


def run_noise(events, n: int, workers: int, out: Path, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    picks = rng.choice(len(events), size=min(n, len(events)), replace=False)
    with ProcessPoolExecutor(workers) as ex:
        rows = [r for r in ex.map(_noise_job, [(events[int(i)], 1000 * j) for j, i in enumerate(picks)]) if r]
    report = decompose_noise(rows)
    report["note"] = "event trees draw nothing (fixed quantile points), so their share is 0 by construction"
    (out / "noise_decomposition.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


# --------------------------------------------------------------------------------------------------------------------
# Scoreboard: every movement metric for every future, on one scope
# --------------------------------------------------------------------------------------------------------------------

# The inner-validation matches equal ``movement_data.VAL_MATCHES`` (session A); ``scoreboard`` refuses a mismatch.
INNER_MATCHES = ("J03WR9", "2006229")
SCOPES = {"inner": INNER_MATCHES, "dev": td.SC_DEVELOPMENT}
REALISM_MATCHES = INNER_MATCHES + td.SC_DEVELOPMENT  # no movement model trains on these
SCOREBOARD_BASELINES = ("static", "constant_velocity", "calibrated_physics")
GATE_FILES = (3, 4, 5, 8, 9, 10, 11)  # 11: shot_best_check writes its record


def _verify_inner_matches() -> None:
    if importlib.util.find_spec("halo_sport.movement_data") is None:
        return
    val = tuple(importlib.import_module("halo_sport.movement_data").VAL_MATCHES)
    if set(val) != set(INNER_MATCHES):
        raise ValueError(f"INNER_MATCHES {INNER_MATCHES} differ from movement_data.VAL_MATCHES {val}: align them")


def future_row(events, spec: str, ex: ProcessPoolExecutor, workers: int, realism_json: Path | None) -> dict:
    """Check 2, 6 and 7 metrics of one future on ``events``."""
    rows = [
        r
        for part in ex.map(
            _errors_job, [(i, e, spec, spec not in SCOREBOARD_BASELINES) for i, e in enumerate(events)], chunksize=16
        )
        for r in part
    ]
    summary = summarize_errors(rows)
    lo, hi = bars.FDE_BAR_BAND
    band = [r for r in rows if lo < r.horizon <= hi]
    responses, old_gaps, groups = anticipation_rows(events, spec, ex)
    a_state, anticipation, _ = decide_anticipation(responses, groups, old_gaps)
    if a_state == INVALID:
        anticipation = {
            "mean_response_m": Interval(math.nan, math.nan, math.nan),
            "by_match": {},
            "exploratory_old_gap_m": Interval(math.nan, math.nan, math.nan),
        }
    row = {
        "population": population(rows),
        "problems": population_problems({spec: rows}, () if spec in SCOREBOARD_BASELINES else (spec,))
        + anticipation.get("invalid_input", [])
        + ([] if a_state != INVALID else ["anticipation: invalid input"]),
        "fde_1_3s": summary["fde_bar_band"],
        "ade_1_3s": float(np.mean([r.ade for r in band])) if band else math.nan,
        "fde_by_band": {k: v["all"].get("fde") for k, v in summary["bands"].items()},
        "fde_by_role_1_3s": _role_fde(band),
        "coverage_2_sigma": summary["coverage"],
        "anticipation_response_m": anticipation["mean_response_m"].as_list(),
        "anticipation_by_match": anticipation["by_match"],
        "exploratory_old_gap_m": anticipation["exploratory_old_gap_m"].as_list(),
        "players_1_3s": summary["players_in_bar_band"],
    }
    if realism_json is not None:
        feats = realism_features(events, spec, workers)
        got = run_probe(feats, spec, realism_json)
        row["realism_auc"] = realism_auc(got) if got else None
    return row


def _role_fde(rows: Sequence[PlayerError]) -> dict:
    roles = sorted({r.role for r in rows})
    return {k: round(float(np.mean([r.fde for r in rows if r.role == k])), 3) for k in roles}


def scoreboard_verdicts(table: dict, model: str) -> dict:
    """The model's state on each movement bar, with the baselines of the same table."""
    m = table.get(model)
    cv = table["constant_velocity"]
    physics = table.get("calibrated_physics")
    if m is None:
        return {}
    compared = {n: r for n, r in table.items() if n in (model, "constant_velocity", "calibrated_physics")}
    problems = [f"{n}: {p}" for n, r in compared.items() for p in r.get("problems", [])]
    digests = {n: r.get("population") for n, r in compared.items()}
    if len(set(digests.values())) > 1:
        problems.append(f"futures scored on different players: {digests}")
    acc, acc_lines = decide_movement_accuracy(
        m["fde_1_3s"], cv["fde_1_3s"], physics["fde_1_3s"] if physics else None, m["coverage_2_sigma"], problems
    )
    out = {"2_movement_accuracy": {"state": acc, "log": acc_lines}}
    ci = Interval(*m["anticipation_response_m"])
    out["7_anticipation"] = {
        "state": INVALID if not ci.finite else _state(ci.high_below(bars.ANTICIPATION_MAX_M)),
        "log": [
            f"response CI [{ci.low:.3f}, {ci.high:.3f}] m (upper end < {bars.ANTICIPATION_MAX_M}); numerical "
            "probe only, the blind review is Check 7's other half"
        ],  # fmt: skip
    }
    if m.get("realism_auc") is not None:
        a, c = m["realism_auc"], cv.get("realism_auc")
        log = [f"AUC {a:.3f} (bar <= {bars.REALISM_MAX_AUC})"]
        if c is not None:
            log.append(f"exploratory: constant velocity {c:.3f}")
        out["6_realism"] = {"state": _state(a <= bars.REALISM_MAX_AUC), "log": log}
    return out


# The matches each recorded check must cover, and whether its model must be the scoreboard's movement model.
GATE_SCOPES = {
    3: td.SC_DEVELOPMENT,
    4: td.SC_DEVELOPMENT,
    5: td.IDSSE_MATCHES + td.SC_CALIBRATION,
    8: td.IDSSE_MATCHES + td.SC_CALIBRATION,
    9: td.SC_DEVELOPMENT,
    10: td.SC_DEVELOPMENT,
    11: td.IDSSE_MATCHES + td.SC_CALIBRATION,
}
MOVEMENT_MODEL_CHECKS = (3,)
LABEL_ENGINE_CHECKS = (8, 10, 11)  # checks of the corpus label engine: its name and the digests of its fitted files
INPUT_FILE_CHECKS = (4, 5, 11)  # checks read from another session's file: its digest


def record_problems(n: int, d: dict, model: str, revision: str) -> list[str]:
    """Why a ``check_<n>.json`` record is not evidence for this scoreboard: no provenance, another source
    revision, a smoke run, another scope than ``GATE_SCOPES[n]``, or (checks using the movement model) another
    model."""
    prov = d.get("provenance") or {}
    if not prov:
        return ["no provenance (model, source revision, scope)"]
    out = []
    if prov.get("revision") != revision or str(revision).endswith("-dirty") or revision == "unknown":
        out.append(f"source revision {prov.get('revision')!r}, this checkout is {revision!r}")
    if prov.get("smoke"):
        out.append("a smoke run")
    if sorted(prov.get("scope") or []) != sorted(GATE_SCOPES[n]):
        out.append(f"scope {prov.get('scope')!r}, expected {list(GATE_SCOPES[n])}")
    if not prov.get("model"):
        out.append("no model")
    elif n in MOVEMENT_MODEL_CHECKS and prov["model"] != model:
        out.append(f"model {prov['model']!r}, the scoreboard's is {model!r}")
    elif n in LABEL_ENGINE_CHECKS and prov["model"] != "label_engine":
        out.append(f"label engine {prov['model']!r}, the corpus's is 'label_engine'")
    inputs = prov.get("inputs") or {}
    if n in INPUT_FILE_CHECKS and not inputs:
        out.append("no input digest")
    if n in LABEL_ENGINE_CHECKS:
        now = label_input_hashes(None)
        stale = sorted(k for k, v in now.items() if inputs.get(k) != v)
        if stale:
            out.append(f"label inputs {stale} missing or not the fitted files of this checkout")
    return out


def gate_files(out: Path, model: str | None = None, revision: str | None = None) -> dict:
    """State and log of the latest ``check_<n>.json`` of the checks the scoreboard does not recompute. A record that
    fails ``record_problems`` shows as ``stale`` with its reasons, never with its own state."""
    revision = source_revision() if revision is None else revision
    got = {}
    for n in GATE_FILES:
        path = out / f"check_{n}.json"
        if path.exists():
            d = json.loads(path.read_text())
            problems = record_problems(n, d, model or "", revision)
            if problems:
                got[str(n)] = {
                    "name": d.get("name", "?"),
                    "state": "stale",
                    "log": problems,
                    "recorded": d.get("state"),
                }
            else:
                got[str(n)] = {"name": d["name"], "state": d["state"], "log": d["log"], "provenance": d["provenance"]}
    return got


def scoreboard_markdown(board: dict) -> str:
    futures = list(board["futures"])
    t = board["futures"]

    def cell(name, key, fmt="{:.3f}"):
        v = t[name].get(key)
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return "–"
        if isinstance(v, list):
            return f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
        return fmt.format(v)

    lines = [
        f"# Gate 1a movement scoreboard: {board['scope']} ({', '.join(board['matches'])})",
        "",
        f"{board['events']} passes and interceptions within 4 s; detected players only. Bars: `halo_sport/gate1a_bars.py`.",
        "",
        "Not scored (outside the oracle samples, whatever their flight time): "
        + "; ".join(f"{n} {why}" for why, n in board["oracle_exclusions"].items())
        + ".",
        "",
        "| Metric | " + " | ".join(futures) + " | Bar (model) |",
        "|---|" + "---|" * len(futures) + "---|",
    ]
    bar_text = {
        "fde_1_3s": "≤ 0.60 × constant velocity and ≤ 0.80 × calibrated physics",
        "ade_1_3s": "reported",
        "coverage_2_sigma": "0.86 ± 0.04",
        "realism_auc": "≤ 0.65",
        "anticipation_response_m": "upper end of the 95% CI < 0.05 (match clusters)",
        "exploratory_old_gap_m": "exploratory, no bar",
    }
    names = {
        "fde_1_3s": "FDE 1–3 s (m)",
        "ade_1_3s": "ADE 1–3 s (m)",
        "coverage_2_sigma": "2-σ coverage",
        "realism_auc": "Realism AUC",
        "anticipation_response_m": "Anticipation, ball-path response (m)",
        "exploratory_old_gap_m": "Anticipation, old gap (m)",
    }
    rows = (
        "fde_1_3s",
        "ade_1_3s",
        "coverage_2_sigma",
        "realism_auc",
        "anticipation_response_m",
        "exploratory_old_gap_m",
    )
    for key in rows:
        lines.append(f"| {names[key]} | " + " | ".join(cell(f, key) for f in futures) + f" | {bar_text[key]} |")
    for b in board["futures"][futures[0]]["fde_by_band"]:
        values = " | ".join(f"{t[f]['fde_by_band'][b]:.3f}" if t[f]["fde_by_band"][b] else "–" for f in futures)
        lines.append(f"| FDE {b} (m) | {values} | reported |")
    if board["verdicts"]:
        lines += ["", f"Model `{board['model']}`:", ""]
        lines += [
            f"- Check {k.replace('_', ' ', 1)}: **{v['state']}** ({'; '.join(v['log'])})"
            for k, v in board["verdicts"].items()
        ]
    if board["gate_files"]:
        lines += ["", "Latest gate runs of the other checks (not recomputed here):", ""]
        lines += [
            f"- Check {n} {d['name']}: {d['state']} ({'; '.join(d['log'])})" for n, d in board["gate_files"].items()
        ]
    return "\n".join(lines) + "\n"


def run_scoreboard(scope: str, model: str, workers: int, out: Path, limit: int | None = None) -> dict:
    """Every movement metric of the baselines and ``model`` on one scope (never the held-out matches)."""
    _verify_inner_matches()
    matches = SCOPES[scope]
    events = load_events(matches)[:limit] if limit else load_events(matches)
    futures = [f for f in (*SCOREBOARD_BASELINES, model) if available(f)]
    table = {}
    with ProcessPoolExecutor(workers) as ex:
        for f in dict.fromkeys(futures):
            start = time.time()
            table[f] = future_row(events, f, ex, workers, realism_path(out, f, f"scoreboard_{scope}"))
            _say(f"scoreboard {scope} {f}: FDE 1-3 s {table[f]['fde_1_3s']:.3f} m ({time.time() - start:.0f}s)")
    board = {
        "scope": scope,
        "matches": list(matches),
        "events": len(events),
        "oracle_exclusions": oracle_exclusions(matches),
        "model": model,
        "futures": table,
        "verdicts": scoreboard_verdicts(table, model) if model not in SCOREBOARD_BASELINES else {},
        "gate_files": gate_files(out, model),
        "missing": [f for f in (*SCOREBOARD_BASELINES, model) if f not in table],
        "revision": source_revision(),
        "smoke": limit is not None,
    }
    out.mkdir(parents=True, exist_ok=True)
    stem = out / f"scoreboard_{scope}_{model.replace(':', '_')}{'_smoke' if limit else ''}"
    stem.with_suffix(".json").write_text(json.dumps(board, indent=1, default=_json_default) + "\n")
    stem.with_suffix(".md").write_text(scoreboard_markdown(board))
    return board


# --------------------------------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------------------------------


# What each check's record names as its model (``CheckResult.provenance``) and the matches it covers.
CHECK_MODEL = {
    2: lambda a: a.model,
    3: lambda a: a.model,
    4: lambda a: "value_gain.json",
    5: lambda a: "event_shares.json",
    6: lambda a: a.future,
    7: lambda a: a.future,
    8: lambda a: a.label or "label_engine",
    9: lambda a: str(a.lookahead),
    10: lambda a: a.label or "label_engine",
}
CHECK_SCOPE = {
    2: td.SC_DEVELOPMENT,
    3: td.SC_DEVELOPMENT,
    4: td.SC_DEVELOPMENT,
    5: td.IDSSE_MATCHES + td.SC_CALIBRATION,
    6: REALISM_MATCHES,
    7: td.SC_DEVELOPMENT,
    8: td.IDSSE_MATCHES + td.SC_CALIBRATION,
    9: td.SC_DEVELOPMENT,
    10: td.SC_DEVELOPMENT,
}


def _say(text: str) -> None:
    sys.stderr.write(f"{text}\n")
    sys.stderr.flush()


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "check",
        choices=["2", "3", "4", "5", "6", "7", "8", "9", "10", "realism-features", "exports", "scoreboard", "noise"],
    )
    ap.add_argument("--model", help="movement future for checks 2 and 3: a name (learned) or module:callable")
    ap.add_argument("--calibrated", default="calibrated_physics", help="calibrated-physics future for check 2")
    ap.add_argument("--lookahead", type=Path, default=LOOKAHEAD, help="check 9 report of halo_sport.lookahead")
    ap.add_argument("--delay", type=float, help="check 3 reaction delay in s (default: fitted/movement_p.json)")
    ap.add_argument(
        "--label", help="label function for checks 8 and 10, module:callable(engine, scene, options, seed)"
    )
    ap.add_argument("--future", default="constant_velocity", help="future of checks 6, 7, the exports, the scoreboard")
    ap.add_argument("--scope", choices=sorted(SCOPES), default="inner", help="scoreboard matches")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, help="first N events only (smoke runs)")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    start = time.time()
    smoke = args.limit is not None

    def events(matches):
        got = load_events(matches)
        return got[: args.limit] if args.limit else got

    c = args.check
    if c == "scoreboard":
        board = run_scoreboard(args.scope, args.future, args.workers, args.out, args.limit)
        sys.stdout.write(scoreboard_markdown(board))
        _say(f"scoreboard written to {args.out} ({time.time() - start:.0f}s)")
        return
    if c == "noise":
        report = run_noise(load_events(td.SC_CALIBRATION), args.limit or bars.CRN_DECISIONS, args.workers, args.out)
        _say(json.dumps(report, indent=1))
        return
    if c == "2":
        specs = {
            "static": "static",
            "constant_velocity": "constant_velocity",
            "calibrated_physics": args.calibrated if available(args.calibrated) else None,
            "model": args.model,
        }
        result = run_movement_accuracy(events(td.SC_DEVELOPMENT), specs, args.workers)
    elif c == "3":
        passes = load_passes(td.SC_DEVELOPMENT)
        passes = passes[: args.limit] if args.limit else passes
        result = run_movement_p(passes, args.model, args.delay, args.workers, None if smoke else td.SC_DEVELOPMENT)
    elif c == "4":
        result = run_value_gain(args.out / "value_gain.json", td.SC_DEVELOPMENT)
    elif c == "5":
        result = run_event_shares(args.out / "event_shares.json", td.IDSSE_MATCHES + td.SC_CALIBRATION)
    elif c == "6":
        result = run_realism(args.out, args.future)
    elif c == "7":
        if args.future in BUILT_IN:
            ap.error(f"check 7 needs a movement --future: {args.future} ignores the ball path and passes trivially")
        dev = None if smoke else td.SC_DEVELOPMENT
        result = run_anticipation(events(td.SC_DEVELOPMENT), args.future, args.workers, args.out, dev)
    elif c == "8":
        from halo_sport import generate_dataset as gd  # noqa: PLC0415 (the generator imports this module)

        found = gd.moments(gd.CALIBRATION)
        result = run_crn(found[: args.limit] if args.limit else found, args.label, args.workers)
    elif c == "9":
        result = run_lookahead(args.lookahead)
    elif c == "10":
        result = run_speed(events(td.SC_DEVELOPMENT), args.label)
    elif c == "realism-features":
        feats = realism_features(events(REALISM_MATCHES), args.future, args.workers)
        got = run_probe(feats, args.future, realism_path(args.out, args.future))
        _say(f"realism {args.future}: {got or 'needs scikit-learn'} ({time.time() - start:.0f}s)")
        return
    else:
        factory = resolve(args.future)
        calib = events(td.SC_CALIBRATION)
        for p in (*export_ghost_test(calib, factory, args.out), *export_plausibility(calib, factory, args.out)):
            _say(f"wrote {p}")
        return
    result.provenance = {
        "model": CHECK_MODEL.get(int(c), lambda a: None)(args),
        "scope": list(CHECK_SCOPE[int(c)]),
        **result.provenance,
    }
    path = result.write(args.out, smoke)
    _say(f"check {result.check} {result.name}: {result.state} ({time.time() - start:.0f}s) -> {path}")
    for line in result.log:
        _say(f"  {line}")


if __name__ == "__main__":
    main()
