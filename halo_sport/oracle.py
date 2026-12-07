"""The oracle test of Gate 1a (PRD §6.1, Validation, movement and event-tree check 1): the first go/no-go.

    python -m halo_sport.oracle [--workers 8] [--out DIR]

On every completed calibration pass, ``DB`` and ``PC_att`` from three scenes: the frame at the pass (reach times
counted from it, as the engine does today), constant velocity at the arrival time, and the true arrival frame. On
every real turnover, ``OOP`` from the same three scenes at the true interception time and point. ``beta_v`` and
``beta_c`` are fitted per scene, then ``V`` and ``C`` are scored by AUC for an own (``V``) or opponent (``C``) shot
within 10 s. **Go** for a term when the true-frame AUC beats the frame-at-the-pass AUC with a paired bootstrap 95% CI
above 0; the bootstrap resamples whole matches. The two terms are decided separately. ``C`` also reports a secondary
outcome, the opponent's xT gain within 10 s, by Harrell's C; it does not decide.

Passes and turnovers: SkillCorner from its dynamic events (release ``frame_end``, reception or interception
``frame_start``); IDSSE from its event file, with the kick, arrival, and interception rows from the ball track
(``halo_sport.ball_events``), because its event clock is off by -0.37 ± 1.82 s.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, fields
from functools import cache
from pathlib import Path

import numpy as np

from halo_sport import ball_events as be
from halo_sport import tracking_data as td
from halo_sport import xt_fit
from halo_sport.gate1a import group_kinematics
from halo_sport.kscev import (
    PITCH_X,
    PITCH_Y,
    XT_SHAPE,
    EngineConstants,
    attackers_out_of_position,
    defenders_beaten,
    fit_cell_normalizer,
    fitted_constants,
    fitted_xt_grid,
    pitch_control_disc,
    xt_at,
    xt_cell,
    xt_opp_at,
)
from halo_sport.scene_future import ConstantVelocityFuture

FITTED = Path(__file__).parent / "fitted" / "constants.json"

# The decision rule (PRD §6.1, check 1). Fixed before any result.
BOOTSTRAP_DRAWS = 2000
CONFIDENCE = 0.95
SHOT_WINDOW_S = 10.0
SEED = 20261206

SCENES = ("frame", "constant_velocity", "true")
# IDSSE: a kick is searched within this window of the event time; the ball then reaches a player within this time.
KICK_SEARCH_S = be.LABEL_WINDOW
MIN_FLIGHT_S = 0.12
MAX_FLIGHT_S = 6.0
FIELD_PLAYABLE_Z = 2.0


def _say(text: str) -> None:
    sys.stderr.write(f"{text}\n")
    sys.stderr.flush()


@dataclass(frozen=True)
class Sample:
    """One completed pass (``kind = "pass"``) or turnover (``"turnover"``) on the tracking rows of its match.

    ``end_row`` is the true arrival (pass) or interception (turnover); ``end_col`` the player who gets the ball;
    ``sign`` turns the passing team to attack towards ``x = 105``; ``shot`` is the outcome: an own shot (pass) or an
    opponent shot (turnover) within ``SHOT_WINDOW_S`` of ``end_row``; ``target`` is the player the event data names
    as the intended receiver, -1 when it names none on the tracking.
    """

    source: str
    match_id: str
    kind: str
    kick_row: int
    end_row: int
    passer: int
    end_col: int
    sign: int
    shot: bool
    target: int = -1


# --------------------------------------------------------------------------------------------------------------------
# Samples
# --------------------------------------------------------------------------------------------------------------------


def load_samples(path: Path) -> list[Sample]:
    """The samples ``main`` wrote to ``path``; raises when a row lacks a ``Sample`` field (a file an older oracle wrote,
    whose rows would silently take the field's default)."""
    rows = json.loads(Path(path).read_text())
    need = {f.name for f in fields(Sample)}
    stale = [i for i, d in enumerate(rows) if need - d.keys()]
    if stale:
        missing = sorted(need - rows[stale[0]].keys())
        raise ValueError(
            f"{path}: {len(stale)} of {len(rows)} rows lack the Sample fields {missing}; an older oracle wrote them, "
            "so rerun python -m halo_sport.oracle with this --out to rewrite the samples"
        )
    return [Sample(**d) for d in rows]


def shot_within(shots: list[tuple[int, int]], team: int, row: int, rows: int, period: np.ndarray) -> bool:
    """Whether ``team`` shot (``shots`` holds ``(row, team)``) within ``rows`` tracking rows from ``row``, in its period:
    the one shot window of every value fit, started at the reception or interception row."""
    return any(t == team and row <= r <= row + rows and period[r] == period[row] for r, t in shots)


def skillcorner_samples(match_id: str, track: td.Tracking) -> tuple[list[Sample], Counter]:
    col = {pid: i for i, pid in enumerate(track.player_ids)}
    team_of = {}
    rows = td.skillcorner_possessions(match_id)
    for r in rows:
        team_of[r["team_id"]] = int(track.team[col[r["player_id"]]]) if r["player_id"] in col else -1
    shots = [(int(r["frame_end"]), team_of[r["team_id"]]) for r in rows if r["end_type"] == "shot"]
    window = round(SHOT_WINDOW_S * track.fps)
    out, why = [], Counter()
    for cur, nxt in zip(rows, rows[1:], strict=False):
        if cur["end_type"] != "pass" or cur["game_interruption_before"].startswith("throw_in"):
            continue
        if {cur["player_id"], nxt["player_id"]} - col.keys():
            why["unknown player"] += 1
            continue
        kick, end = int(cur["frame_end"]), int(nxt["frame_start"])
        if not (0 < end - kick <= MAX_FLIGHT_S * track.fps) or track.period[kick] != track.period[end]:
            why["flight time"] += 1
            continue
        team = int(track.team[col[cur["player_id"]]])
        sign = 1 if cur["attacking_side"] == "left_to_right" else -1
        if cur["pass_outcome"] == "successful" and nxt["start_type"] == "pass_reception":
            if nxt["player_id"] != cur["player_targeted_id"]:
                why["other receiver"] += 1
                continue
            kind, shot_team = "pass", team
        elif cur["pass_outcome"] == "unsuccessful" and nxt["start_type"] == "pass_interception":
            kind, shot_team = "turnover", 1 - team
        else:
            continue
        shot = shot_within(shots, shot_team, end, window, track.period)
        out.append(Sample("skillcorner", match_id, kind, kick, end, col[cur["player_id"]], col[nxt["player_id"]],
                          sign, shot, col.get(cur["player_targeted_id"], -1)))  # fmt: skip
    return out, why


def _first_touch(track: td.Tracking, alive: np.ndarray, kick: int, cols: np.ndarray) -> tuple[int, int] | None:
    """The first row after ``kick + MIN_FLIGHT_S`` where any player is within the contact radius of a playable ball,
    and that player's column; ``None`` if the ball dies or no player gets there within ``MAX_FLIGHT_S``."""
    lo = kick + round(MIN_FLIGHT_S * track.fps)
    hi = min(kick + round(MAX_FLIGHT_S * track.fps), len(track.ball) - 1)
    for r in range(lo, hi + 1):
        if not alive[r] or track.period[r] != track.period[kick]:
            return None
        b = track.ball[r]
        if not np.isfinite(b[0]) or b[2] > FIELD_PLAYABLE_Z:
            continue
        d = np.hypot(track.pos[r, cols, 0] - b[0], track.pos[r, cols, 1] - b[1])
        d = np.nan_to_num(d, nan=np.inf)
        j = int(np.argmin(d))
        if d[j] <= be.CONTACT_RADIUS:
            return r, int(cols[j])
    return None


def idsse_samples(match_id: str, track: td.Tracking) -> tuple[list[Sample], Counter]:
    clock = be.idsse_clock(match_id, track)
    events = be.idsse_events(match_id, track, clock)
    # A pass leaves the passer's foot faster than it came: a kick, or a redirect that speeds the ball up.
    kicks = [k for k in be.detect(track, clock.alive) if k.speed_out > k.speed_in]
    kick_rows = np.array([k.frame for k in kicks])
    col = be.column_of(track)
    signs = td.idsse_signs(track)
    shots = [(e.row, e.team) for e in events if "ShotAtGoal" in e.tags]
    window = round(SHOT_WINDOW_S * track.fps)
    every = np.flatnonzero(track.team >= 0)
    out, why = [], Counter()
    for e in events:
        if "Play" not in e.tags or "ThrowIn" in e.tags or e.attrs.get("Player") not in col:
            continue
        evaluation = e.attrs.get("Evaluation")
        if evaluation not in ("successfullyCompleted", "unsuccessful"):
            continue
        passer = col[e.attrs["Player"]]
        near = np.flatnonzero(np.abs(kick_rows - e.row) <= KICK_SEARCH_S * track.fps)
        gap = np.hypot(*(track.pos[kick_rows[near], passer] - track.ball[kick_rows[near], :2]).T)
        near = near[np.nan_to_num(gap, nan=np.inf) <= be.CONTACT_RADIUS]
        if len(near) == 0:
            why["no kick by the passer"] += 1
            continue
        kick = int(kick_rows[near[np.argmin(np.abs(kick_rows[near] - e.row))]])
        touch = _first_touch(track, clock.alive, kick, every[every != passer])
        if touch is None:
            why["no first touch"] += 1
            continue
        end, who = touch
        team = int(track.team[passer])
        period = int(track.period[kick])
        if evaluation == "successfullyCompleted":
            if e.attrs.get("Recipient") not in col or who != col[e.attrs["Recipient"]]:
                why["first touch not the recipient"] += 1
                continue
            kind, shot_team = "pass", team
        else:
            later = min(end + round(1.0 * track.fps), len(track.ball) - 1)
            if track.team[who] == team or clock.possession[later] != 2 - team:
                why["not a clean interception"] += 1
                continue
            kind, shot_team = "turnover", 1 - team
        shot = shot_within(shots, shot_team, end, window, track.period)
        target = col.get(e.attrs.get("Recipient"), -1)
        out.append(Sample("idsse", match_id, kind, kick, end, passer, who, signs[(period, team)], shot, target))
    return out, why


# --------------------------------------------------------------------------------------------------------------------
# Scene features
# --------------------------------------------------------------------------------------------------------------------

_TRACKS: dict[str, td.Tracking] = {}


def load_track(source: str, match_id: str) -> td.Tracking:
    if match_id not in _TRACKS:
        _TRACKS[match_id] = td.idsse_tracking(match_id) if source == "idsse" else td.skillcorner_tracking(match_id)
    return _TRACKS[match_id]


def scene_row(s: Sample) -> int:
    """The row the end scenes read: the last one before the arrival. The outcome window starts at the arrival, so a
    shot on the arrival row (a first-time shot) is never in the scene the features see."""
    return max(s.end_row - 1, s.kick_row)


def end_point(track: td.Tracking, s: Sample) -> np.ndarray:
    """The ball at ``scene_row`` in the scene frame; the player who gets it where the ball track is missing. Read
    before the contact, so a first-time shot does not move the point."""
    row = scene_row(s)
    xy = track.ball[row, :2].astype(float)
    if not np.isfinite(xy).all():
        xy = track.pos[row, s.end_col].astype(float)
    centre = np.array([PITCH_X / 2, PITCH_Y / 2])
    return np.clip((xy - centre) * s.sign + centre, (0.0, 0.0), (PITCH_X, PITCH_Y))


_POSSESSION: dict[str, np.ndarray] = {}


def possession_rows(s: Sample, track: td.Tracking) -> np.ndarray:
    """Per tracking row, the team in possession: 0 home, 1 away, -1 none or unknown."""
    if s.match_id not in _POSSESSION:
        owner = np.full(len(track.period), -1, np.int8)
        if s.source == "idsse":
            poss = be.idsse_clock(s.match_id, track).possession
            owner[poss == 1], owner[poss == 2] = 0, 1
        else:
            col = {pid: i for i, pid in enumerate(track.player_ids)}
            for r in td.skillcorner_possessions(s.match_id):
                if r["player_id"] in col:
                    owner[int(r["frame_start"]) : int(r["frame_end"]) + 1] = track.team[col[r["player_id"]]]
        _POSSESSION[s.match_id] = owner
    return _POSSESSION[s.match_id]


def opponent_cells(s: Sample, track: td.Tracking) -> np.ndarray:
    """The xT cells (flat indices into the grid as the opponent reads it) the ball visits while the opponent holds it
    within ``SHOT_WINDOW_S`` after the interception: the secondary ``C`` outcome is the best of them, per fold grid."""
    them = 1 - int(track.team[s.passer])
    hi = min(s.end_row + round(SHOT_WINDOW_S * track.fps), len(track.period) - 1)
    rows = np.arange(s.end_row, hi + 1)
    rows = rows[(track.period[rows] == track.period[s.end_row]) & (possession_rows(s, track)[rows] == them)]
    ball = track.ball[rows, :2].astype(float)
    ball = ball[np.isfinite(ball).all(axis=1)]
    out = np.zeros(XT_SHAPE[0] * XT_SHAPE[1], bool)
    if len(ball):
        centre = np.array([PITCH_X / 2, PITCH_Y / 2])
        turned = (ball - centre) * s.sign + centre
        ix, iy = xt_cell(PITCH_X - turned[:, 0], PITCH_Y - turned[:, 1])
        out[ix * XT_SHAPE[1] + iy] = True
    return out


def opponent_xt_gain(xt: np.ndarray, x: np.ndarray, y: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """The secondary ``C`` outcome on grid ``xt``: the opponent's best xT over the visited ``cells`` ``(n, 96)`` minus
    their xT at the interception point ``(x, y)``, at least 0."""
    best = np.where(cells, np.asarray(xt).ravel()[None], -np.inf).max(axis=1)
    return np.maximum(best - xt_opp_at(xt, x, y), 0.0)


def features(s: Sample, consts: EngineConstants, kin: dict) -> dict:
    """The count (``DB`` or ``OOP``) and, for a pass, ``PC_att`` from each of the three scenes; for a turnover also
    the cells of the opponent's xT gain. The end scenes are read at ``scene_row``."""
    track = load_track(s.source, s.match_id)
    point = end_point(track, s)
    t_end = (s.end_row - s.kick_row) / track.fps
    t_scene = (scene_row(s) - s.kick_row) / track.fps
    at_kick = td.scene_at(track, s.kick_row, s.passer, s.sign, consts, kin).scene
    # The true scene keeps the passing team as attackers: ``scene_at`` takes its team from the column it is given.
    holder = s.end_col if s.kind == "pass" else s.passer
    scenes = {
        "frame": at_kick,
        "constant_velocity": ConstantVelocityFuture(at_kick).at(t_scene),
        "true": td.scene_at(track, scene_row(s), holder, s.sign, consts, kin).scene,
    }
    out = {"x": float(point[0]), "y": float(point[1]), "t_end": t_end}
    for name, scene in scenes.items():
        if s.kind == "pass":
            budget = t_end if name == "frame" else consts.touch_time
            out[f"count_{name}"] = defenders_beaten(scene, point, budget, consts)
            out[f"pc_{name}"] = pitch_control_disc(scene, point, consts)
        else:
            out[f"count_{name}"] = attackers_out_of_position(scene, point, consts)
    if s.kind == "turnover":
        out["cells"] = opponent_cells(s, track)
    return out


def _features_job(args) -> dict[str, float] | None:
    s, consts, kin = args
    try:
        return features(s, consts, kin)
    except (IndexError, ValueError):
        return None


# --------------------------------------------------------------------------------------------------------------------
# Fit and decision
# --------------------------------------------------------------------------------------------------------------------


def cell_mean(x: np.ndarray, y: np.ndarray, count: np.ndarray, fit=None, min_count: int = 30) -> np.ndarray:
    """Per event, the mean count of its xT cell over the ``fit`` rows (all by default; the overall mean of those rows
    in a cell with fewer than ``min_count`` of them)."""
    fit = np.ones(len(count), bool) if fit is None else fit
    ix, iy = xt_cell(x, y)
    total = np.zeros(XT_SHAPE)
    n = np.zeros(XT_SHAPE)
    np.add.at(total, (ix[fit], iy[fit]), count[fit])
    np.add.at(n, (ix[fit], iy[fit]), 1)
    means = np.where(n >= min_count, total / np.maximum(n, 1), count[fit].mean())
    return means[ix, iy]


def _log_likelihood(z: np.ndarray, y: np.ndarray) -> float:
    return float(np.sum(y * z - np.logaddexp(0.0, z)))


def fit_offset_logistic(
    columns: np.ndarray, offset: np.ndarray, y: np.ndarray, iters: int = 100, l2: float = 0.0
) -> np.ndarray:
    """Logistic regression ``logit P(y) = a + columns @ coef + offset`` by Newton steps, each halved until the
    penalized likelihood rises; ``l2`` is a ridge penalty on ``coef`` (not on ``a``). Returns ``[a, *coef]``."""
    x = np.column_stack([np.ones(len(y)), np.asarray(columns, float).reshape(len(y), -1)])
    w = np.zeros(x.shape[1])
    ridge = np.full(x.shape[1], l2)
    ridge[0] = 0.0

    def objective(v: np.ndarray) -> float:
        return _log_likelihood(x @ v + offset, y) - 0.5 * float(ridge @ (v * v))

    best = objective(w)
    for _ in range(iters):
        z = x @ w + offset
        p = np.exp(-np.logaddexp(0.0, -z))
        grad = x.T @ (y - p) - ridge * w
        hess = (x * (p * (1 - p))[:, None]).T @ x + np.diag(ridge) + 1e-9 * np.eye(x.shape[1])
        step = np.linalg.solve(hess, grad)
        for _ in range(40):
            got = objective(w + step)
            if got >= best - 1e-12:
                break
            step = step / 2
        w, best = w + step, max(best, got)
        if np.abs(step).max() < 1e-10:
            break
    return w


def fit_beta(centred: np.ndarray, offset: np.ndarray, y: np.ndarray, iters: int = 100) -> tuple[float, float]:
    """``fit_offset_logistic`` with one column; returns ``(a, beta)``."""
    a, beta = fit_offset_logistic(centred[:, None], offset, y, iters)
    return float(a), float(beta)


ALL_PRIOR = "all"


def prior_key(match_id: str) -> str:
    """The kinematic prior every row of ``match_id``'s fold is read with, training rows included: an IDSSE match's
    fit without it, else ``ALL_PRIOR``, the fit on every IDSSE match, which holds no SkillCorner match."""
    return match_id if match_id in td.IDSSE_MATCHES else ALL_PRIOR


def fold_table(tables: dict[str, dict[str, np.ndarray]], match_id: str) -> dict[str, np.ndarray]:
    """The feature table ``match_id``'s fold reads, from ``{prior key: table}``; raises when that prior is missing."""
    key = prior_key(match_id)
    if key not in tables:
        raise KeyError(
            f"no feature table read with the kinematic prior {key!r} that the fold of {match_id!r} needs: build the "
            "tables under every key of prior_kinematics"
        )
    return tables[key]


def value_base(kind: str, feats: dict[str, np.ndarray], scene: str, xt: np.ndarray):
    """The base of ``V`` (``xT PC_att``) or ``cost_opp`` (``xT_opp``) on grid ``xt``, and the cell coordinates."""
    x, yy = feats["x"], feats["y"]
    if kind == "pass":
        return xt_at(xt, x, yy) * np.clip(feats[f"pc_{scene}"], 1e-6, 1.0), x, yy
    return xt_opp_at(xt, x, yy), PITCH_X - x, PITCH_Y - yy


def held_out_values(
    kind: str,
    tables: dict[str, dict[str, np.ndarray]],
    scene: str,
    y: np.ndarray,
    groups: np.ndarray,
    grids: dict,
    cap: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Per event, ``V`` (pass) or ``cost_opp`` (turnover) from one scene's count, with the xT grid, the kinematic
    prior, the cell means, ``beta`` and ``Z`` all fitted without the event's match (``grids[match]`` is the grid
    fitted without it; ``fold_table`` the features read with its prior). Returns the values and each fold's
    ``beta``."""
    out = np.empty(len(y))
    betas = []
    for m in np.unique(groups):
        test = groups == m
        train = ~test
        feats = fold_table(tables, m)
        count = feats[f"count_{scene}"].astype(float)
        base, cx, cy = value_base(kind, feats, scene, grids[m])
        centred = count - cell_mean(cx, cy, count, train)
        _, beta = fit_beta(centred[train], np.log(base[train]), y[train].astype(float))
        z = fit_cell_normalizer(cx[train], cy[train], count[train], beta)
        ix, iy = xt_cell(cx[test], cy[test])
        out[test] = np.minimum(cap, 100 * base[test] * np.exp(beta * count[test]) / z[ix, iy])
        betas.append(beta)
    return out, np.array(betas)


def held_out_gain(tables: dict[str, dict[str, np.ndarray]], groups: np.ndarray, grids: dict) -> np.ndarray:
    """The secondary ``C`` outcome of each turnover on the grid fitted without its match."""
    out = np.empty(len(groups))
    for m in np.unique(groups):
        test = groups == m
        feats = fold_table(tables, m)
        out[test] = opponent_xt_gain(grids[m], feats["x"][test], feats["y"][test], feats["cells"][test])
    return out


def fast_auc(score: np.ndarray, y: np.ndarray) -> float:
    """AUC by the rank-sum formula with average ranks for ties (``calibration.auc``, vectorized for the bootstrap)."""
    _, inverse, counts = np.unique(score, return_inverse=True, return_counts=True)
    ends = np.cumsum(counts)
    ranks = (ends - (counts - 1) / 2)[inverse]
    n_pos = int(y.sum())
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * (len(y) - n_pos)))


def concordance(score: np.ndarray, outcome: np.ndarray) -> float:
    """The share of event pairs with different outcomes that ``score`` orders the same way (ties count half): AUC for
    a binary outcome, Harrell's C for a continuous one."""
    o = np.asarray(outcome, float)
    sc = np.asarray(score, float)
    if set(np.unique(o)) <= {0.0, 1.0}:
        return fast_auc(sc, o.astype(bool))
    d_o = np.sign(o[:, None] - o[None])
    d_s = np.sign(sc[:, None] - sc[None])
    pairs = d_o != 0
    return float(((d_o * d_s > 0) + 0.5 * (d_s == 0))[pairs].sum() / pairs.sum())


def cluster_bootstrap(
    a: np.ndarray, b: np.ndarray, outcome: np.ndarray, groups: np.ndarray, draws: int, seed: int
) -> np.ndarray:
    """``concordance(a) - concordance(b)`` on ``draws`` resamples of whole groups (matches), the same for both."""
    rng = np.random.default_rng(seed)
    names = np.unique(groups)
    members = [np.flatnonzero(groups == g) for g in names]
    out = np.full(draws, np.nan)
    for i in range(draws):
        idx = np.concatenate([members[k] for k in rng.integers(0, len(names), len(names))])
        if np.unique(outcome[idx]).size < 2:
            continue
        out[i] = concordance(a[idx], outcome[idx]) - concordance(b[idx], outcome[idx])
    return out[np.isfinite(out)]


def compare(
    scored: dict[str, np.ndarray], outcome: np.ndarray, groups: np.ndarray, draws: int = BOOTSTRAP_DRAWS
) -> dict:
    """Concordance per scene, and each scene's gain over the frame at the pass with its cluster-bootstrap CI."""
    result = {"concordance": {name: concordance(scored[name], outcome) for name in SCENES}}
    lo_q, hi_q = (1 - CONFIDENCE) / 2, 1 - (1 - CONFIDENCE) / 2
    for name in ("true", "constant_velocity"):
        diff = cluster_bootstrap(scored[name], scored["frame"], outcome, groups, draws, SEED)
        result[f"gain_{name}"] = {
            "gain": result["concordance"][name] - result["concordance"]["frame"],
            "ci": [float(np.quantile(diff, lo_q)), float(np.quantile(diff, hi_q))],
            "draws": int(len(diff)),
        }
    return result


def decide(
    kind: str,
    tables: dict[str, dict[str, np.ndarray]],
    y: np.ndarray,
    groups: np.ndarray,
    grids: dict,
    cap: float,
    secondary: np.ndarray | None = None,
    draws: int = BOOTSTRAP_DRAWS,
) -> dict:
    """The oracle result of one term: AUC per scene for the shot outcome on leave-one-match-out values, the
    cluster-bootstrap CIs against the frame, and go/no-go. ``beta`` is summarized over the folds. ``secondary`` (a
    continuous outcome) is scored with the same values and reported only."""
    fitted = {name: held_out_values(kind, tables, name, y, groups, grids, cap) for name in SCENES}
    scored = {name: fitted[name][0] for name in SCENES}
    beta = {name: {"median": float(np.median(b)), "min": float(b.min()), "max": float(b.max())}
            for name, (_, b) in fitted.items()}  # fmt: skip
    result = {"events": int(len(y)), "shots": int(y.sum()), "matches": int(np.unique(groups).size),
              "beta_over_folds": beta, "primary": compare(scored, y, groups, draws)}  # fmt: skip
    result["go"] = bool(result["primary"]["gain_true"]["ci"][0] > 0)
    if secondary is not None:
        result["secondary"] = compare(scored, secondary, groups, draws)
    return result


# --------------------------------------------------------------------------------------------------------------------
# Fitted value shapes (analysis on the saved oracle tables)
# --------------------------------------------------------------------------------------------------------------------

# Each shape: the scenes whose features enter one joint fit, with xT (or xT_opp) as a fixed offset.
SHAPES = {
    "frame": ("frame",),
    "constant_velocity": ("constant_velocity",),
    "true": ("true",),
    "frame+constant_velocity": ("frame", "constant_velocity"),
    "frame+true": ("frame", "true"),
}


def shape_columns(
    kind: str, feats: dict[str, np.ndarray], scenes: tuple[str, ...], fit=None
) -> tuple[np.ndarray, list[str]]:
    """Free covariates of a shape: per scene ``ln PC_att`` (passes only) and the count minus its xT-cell mean over the
    ``fit`` rows (all by default)."""
    x, y = (feats["x"], feats["y"]) if kind == "pass" else (PITCH_X - feats["x"], PITCH_Y - feats["y"])
    cols, names = [], []
    for scene in scenes:
        if kind == "pass":
            cols.append(np.log(np.clip(feats[f"pc_{scene}"], 1e-6, 1.0)))
            names.append(f"gamma_{scene}")
        count = feats[f"count_{scene}"].astype(float)
        cols.append(count - cell_mean(x, y, count, fit))
        names.append(f"beta_{scene}")
    return np.column_stack(cols), names


def xt_offset(kind: str, feats: dict[str, np.ndarray], xt: np.ndarray) -> np.ndarray:
    base = xt_at(xt, feats["x"], feats["y"]) if kind == "pass" else xt_opp_at(xt, feats["x"], feats["y"])
    return np.log(np.maximum(base, 1e-9))


def held_out_offset(
    kind: str, tables: dict[str, dict[str, np.ndarray]], groups: np.ndarray, grids: dict
) -> np.ndarray:
    """``xt_offset`` of each event on the grid fitted without its match: the xT-alone score of a held-out match."""
    out = np.empty(len(groups))
    for m in np.unique(groups):
        test = groups == m
        out[test] = xt_offset(kind, fold_table(tables, m), grids[m])[test]
    return out


def shape_scores(
    kind: str,
    tables: dict[str, dict[str, np.ndarray]],
    scenes: tuple[str, ...],
    y: np.ndarray,
    groups: np.ndarray,
    xt: np.ndarray,
    grids: dict,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """The fitted coefficients and the in-sample logit (grid ``xt``, all rows, the ``ALL_PRIOR`` table), and the
    leave-one-match-out logit: each match scored by a fit on the other matches, with their grid, their cell means
    and the fold's kinematic prior on both sides."""
    feats = tables[ALL_PRIOR]
    cols, names = shape_columns(kind, feats, scenes)
    offset = xt_offset(kind, feats, xt)
    yf = y.astype(float)
    w = fit_offset_logistic(cols, offset, yf)
    inside = w[0] + cols @ w[1:] + offset
    held = np.empty(len(y))
    for g in np.unique(groups):
        test = groups == g
        fold = fold_table(tables, g)
        cg, _ = shape_columns(kind, fold, scenes, ~test)
        og = xt_offset(kind, fold, grids[g])
        wg = fit_offset_logistic(cg[~test], og[~test], yf[~test])
        held[test] = wg[0] + cg[test] @ wg[1:] + og[test]
    return dict(zip(names, (float(v) for v in w[1:]), strict=True)), inside, held


def _gain(a: np.ndarray, b: np.ndarray, y: np.ndarray, groups: np.ndarray, draws: int) -> dict:
    diff = cluster_bootstrap(a, b, y, groups, draws, SEED)
    lo_q, hi_q = (1 - CONFIDENCE) / 2, 1 - (1 - CONFIDENCE) / 2
    return {"gain": concordance(a, y) - concordance(b, y),
            "ci": [float(np.quantile(diff, lo_q)), float(np.quantile(diff, hi_q))]}  # fmt: skip


def shape_report(
    kind: str,
    tables: dict[str, dict[str, np.ndarray]],
    y: np.ndarray,
    groups: np.ndarray,
    xt: np.ndarray,
    grids: dict,
    draws: int = BOOTSTRAP_DRAWS,
) -> dict:
    """Per shape: coefficients, concordance in-sample and leave-one-match-out, the gain over xT alone with its
    cluster-bootstrap CI; then the PRD oracle rule (true against frame) on the free shape, both ways. The held-out
    numbers fit everything (grid, cell means, coefficients) without the scored match."""
    xt_only = xt_offset(kind, tables[ALL_PRIOR], xt)
    xt_held = held_out_offset(kind, tables, groups, grids)
    out = {"xt_only": concordance(xt_only, y), "xt_only_held_out_match": concordance(xt_held, y), "shapes": {}}
    fitted = {}
    for name, scenes in SHAPES.items():
        coef, inside, held = shape_scores(kind, tables, scenes, y, groups, xt, grids)
        fitted[name] = (inside, held)
        out["shapes"][name] = {
            "coef": coef,
            "concordance": concordance(inside, y),
            "concordance_held_out_match": concordance(held, y),
            "gain_over_xt": _gain(inside, xt_only, y, groups, draws),
            "gain_over_xt_held_out_match": _gain(held, xt_held, y, groups, draws),
        }
    rule = {}
    for way, k in (("in_sample", 0), ("held_out_match", 1)):
        g = _gain(fitted["true"][k], fitted["frame"][k], y, groups, draws)
        rule[way] = {**g, "go": bool(g["ci"][0] > 0)}
    out["oracle_rule_free_shape"] = rule
    out["any_shape_beats_xt"] = {
        way: sorted(n for n, r in out["shapes"].items() if r[key]["ci"][0] > 0)
        for way, key in (("in_sample", "gain_over_xt"), ("held_out_match", "gain_over_xt_held_out_match"))
    }
    return out


def save_oracle_table(path: Path, tables: dict[str, dict[str, np.ndarray]], y: np.ndarray, groups: np.ndarray):
    """One column ``<feature>@<prior key>`` per feature and prior, beside the outcome and the match."""
    cols = {f"{k}@{key}": v for key, table in tables.items() for k, v in table.items()}
    np.savez_compressed(path, shot=y, match=groups, **cols)


def load_oracle_table(path: Path) -> tuple[dict[str, dict[str, np.ndarray]], np.ndarray, np.ndarray]:
    """``save_oracle_table`` read back: ``{prior key: table}``, the outcome and the match."""
    tables: dict[str, dict[str, np.ndarray]] = {}
    with np.load(path) as z:
        for col in z.files:
            if col not in ("shot", "match"):
                k, key = col.split("@")
                tables.setdefault(key, {})[k] = z[col]
        return tables, z["shot"].astype(bool), z["match"]


def run_shapes(out_dir: Path) -> dict:
    """``shape_report`` for ``V`` and ``C`` from the tables a full oracle run saved."""
    xt = fitted_xt_grid()
    report = {}
    for term, kind in (("V", "pass"), ("C", "turnover")):
        tables, y, groups = load_oracle_table(out_dir / f"oracle_{term}.npz")
        report[term] = shape_report(kind, tables, y, groups, xt, xt_fit.leave_one_out_grids())
        _say(f"{term} shapes: {json.dumps(report[term])}")
    (out_dir / "value_shapes.json").write_text(json.dumps(report, indent=1))
    return report


# --------------------------------------------------------------------------------------------------------------------
# corner_goal_rate
# --------------------------------------------------------------------------------------------------------------------


def corners_and_goals(source: str, match_id: str) -> tuple[int, int]:
    """Corners in the match, and those followed by a goal of the corner team within ``SHOT_WINDOW_S``."""
    track = load_track(source, match_id)
    window = round(SHOT_WINDOW_S * track.fps)
    if source == "idsse":
        events = be.idsse_events(match_id, track, be.idsse_clock(match_id, track))
        corners = [(e.row, e.team) for e in events if "CornerKick" in e.tags]
        goals = [(e.row, e.team) for e in events if "SuccessfulShot" in e.tags]
    else:
        col = {pid: i for i, pid in enumerate(track.player_ids)}
        rows = [r for r in td.skillcorner_possessions(match_id) if r["player_id"] in col]
        team = [int(track.team[col[r["player_id"]]]) for r in rows]
        # The first possession after a corner marks it: ``corner_for`` for the taking team, ``corner_against`` else.
        corners = [(int(r["frame_start"]), t if r["game_interruption_before"] == "corner_for" else 1 - t)
                   for r, t in zip(rows, team, strict=True)
                   if r["game_interruption_before"] in ("corner_for", "corner_against")]  # fmt: skip
        goals = [(int(r["frame_end"]), t) for r, t in zip(rows, team, strict=True)
                 if r["game_interruption_after"] == "goal_for"]  # fmt: skip
    scored = sum(any(gt == ct and c <= g <= c + window for g, gt in goals) for c, ct in corners)
    return len(corners), scored


def measure_corner_goal_rate() -> dict:
    """``corner_goal_rate`` (PRD §6.1): goals within 10 s of a corner, over the 18 calibration matches."""
    per = {f"{src}:{m}": corners_and_goals(src, m) for src, m in calibration_matches()}
    corners = sum(c for c, _ in per.values())
    goals = sum(g for _, g in per.values())
    return {"corners": corners, "goals": goals, "rate": goals / corners if corners else None,
            "per_match": {k: {"corners": c, "goals": g} for k, (c, g) in per.items()}}  # fmt: skip


# --------------------------------------------------------------------------------------------------------------------
# Run
# --------------------------------------------------------------------------------------------------------------------


def calibration_matches() -> list[tuple[str, str]]:
    return [("idsse", m) for m in td.IDSSE_MATCHES] + [("skillcorner", m) for m in td.SC_CALIBRATION]


def _samples_job(args) -> tuple[list[Sample], Counter]:
    source, match_id = args
    track = load_track(source, match_id)
    return idsse_samples(match_id, track) if source == "idsse" else skillcorner_samples(match_id, track)


@cache
def prior_kinematics() -> dict[str, dict]:
    """The group kinematics under each ``prior_key``: per IDSSE match the fit on the other IDSSE matches, and under
    ``ALL_PRIOR`` the fit on all of them."""
    out = {m: group_kinematics(tuple(k for k in td.IDSSE_MATCHES if k != m))[0] for m in td.IDSSE_MATCHES}
    return out | {ALL_PRIOR: group_kinematics()[0]}


def fitted_engine() -> tuple[EngineConstants, dict]:
    fit = json.loads(FITTED.read_text())
    consts = fitted_constants(fit)
    kin = {k: tuple(v) for k, v in fit["group_kinematics"].items()}
    return consts, kin


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, default=td.CACHE / "oracle")
    ap.add_argument("--shapes-only", action="store_true", help="fit the value shapes on the saved tables only")
    args = ap.parse_args()
    if args.shapes_only:
        run_shapes(args.out)
        return
    args.out.mkdir(parents=True, exist_ok=True)
    consts, _ = fitted_engine()
    kin = prior_kinematics()
    grids = xt_fit.leave_one_out_grids()

    matches = calibration_matches()
    with ProcessPoolExecutor(args.workers) as ex:
        found = list(ex.map(_samples_job, matches))
    samples = [s for got, _ in found for s in got]
    log = {
        "matches": {f"{src}:{m}": {"passes": sum(s.kind == "pass" for s in got),
                                   "turnovers": sum(s.kind == "turnover" for s in got), "dropped": dict(why)}
                    for (src, m), (got, why) in zip(matches, found, strict=True)},
    }  # fmt: skip
    _say(f"{len(samples)} samples")

    jobs = sorted(samples, key=lambda s: s.match_id)
    # Every row under every prior: a fold reads its training rows with its own prior too.
    with ProcessPoolExecutor(args.workers) as ex:
        feats = {key: list(ex.map(_features_job, [(s, consts, k) for s in jobs], chunksize=64))
                 for key, k in kin.items()}  # fmt: skip
    keep = [i for i in range(len(jobs)) if all(f[i] is not None for f in feats.values())]
    log["feature_failures"] = len(jobs) - len(keep)
    results = {}
    for kind, term in (("pass", "V"), ("turnover", "C")):
        rows = [i for i in keep if jobs[i].kind == kind]
        tables = {key: {k: np.array([f[i][k] for i in rows]) for k in f[rows[0]]} for key, f in feats.items()}
        y = np.array([jobs[i].shot for i in rows])
        groups = np.array([jobs[i].match_id for i in rows])
        save_oracle_table(args.out / f"oracle_{term}.npz", tables, y, groups)
        secondary = held_out_gain(tables, groups, grids) if kind == "turnover" else None
        results[term] = decide(kind, tables, y, groups, grids, consts.value_cap, secondary)
        results[term]["by_source"] = dict(Counter(jobs[i].source for i in rows))
        _say(f"{term}: {json.dumps(results[term])}")
    log["results"] = results
    log["corner_goal_rate"] = measure_corner_goal_rate()
    _say(f"corner_goal_rate: {json.dumps({k: v for k, v in log['corner_goal_rate'].items() if k != 'per_match'})}")
    log["rule"] = {"bootstrap_draws": BOOTSTRAP_DRAWS, "confidence": CONFIDENCE, "shot_window_s": SHOT_WINDOW_S,
                   "bootstrap": "whole matches resampled (cluster bootstrap)",
                   "go": "true-frame AUC minus frame-at-the-pass AUC, bootstrap CI lower bound > 0",
                   "secondary_C": "opponent xT gain within 10 s, Harrell's C, reported only",
                   "folds": "xT grid, kinematic priors (training and scored rows), cell means, beta and Z fitted "
                            "without the scored match",
                   "end_scene_row": "one row before the arrival; the outcome window starts at the arrival"}  # fmt: skip
    (args.out / "oracle.json").write_text(json.dumps(log, indent=1))
    (args.out / "samples.json").write_text(json.dumps([asdict(s) for s in jobs]))


if __name__ == "__main__":
    main()
