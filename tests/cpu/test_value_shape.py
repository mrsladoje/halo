"""The value-shape fit (``fit_value_shape``): a planted dataset gives a finite beta near the truth; the fit reads
every calibration match, one shot window from the reception, and contest players picked live."""

import hashlib
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from halo_sport import fit_value_shape as fvs
from halo_sport import oracle
from halo_sport import tracking_data as td
from halo_sport.calibration import GROUND_TYPES, HIGH_TYPES
from halo_sport.decision import movement_draw
from halo_sport.fit_value_shape import (
    SAMPLES,
    PassEvent,
    RealScene,
    engine_constants,
    event_seed,
    fit_shape,
    label_future,
    load_samples,
    real_scene,
    sample_event,
    shape_counts,
)
from halo_sport.kscev import PITCH_Y, SAMPLE_TIMES, XT_SHAPE, Engine, EngineConstants, Option, Scene, Team
from halo_sport.movement import WEIGHTS, MovementModel, PassFutures


def test_planted_shape_is_recovered():
    rng = np.random.default_rng(0)
    n = 40000
    counts = rng.integers(0, 6, n).astype(float)
    counts -= counts.mean()
    offset = np.log(rng.uniform(0.005, 0.2, n))
    y = (rng.random(n) < 1 / (1 + np.exp(-(0.5 + offset + 0.2 * counts)))).astype(float)
    a, beta = fit_shape(counts, offset, y)
    assert np.isfinite(beta)
    assert abs(beta - 0.2) < 0.05
    assert abs(a - 0.5) < 0.15


def test_rare_outcomes_in_a_separable_cell_stay_finite():
    """Only events with a high count ever succeed: the old full-step Newton fit ran away to 1e11."""
    rng = np.random.default_rng(1)
    counts = rng.integers(0, 3, 5000).astype(float)
    counts[:5] = 8.0
    y = np.zeros(5000)
    y[:5] = 1.0
    a, beta = fit_shape(counts - counts.mean(), np.full(5000, np.log(0.05)), y)
    assert np.isfinite(a) and np.isfinite(beta)


def test_non_finite_offsets_and_constant_counts_are_refused():
    y = np.array([0.0, 1.0, 0.0, 1.0])
    with pytest.raises(ValueError, match="not finite"):
        fit_shape(np.arange(4.0), np.array([0.0, -np.inf, 0.0, 0.0]), y)
    with pytest.raises(ValueError, match="not identified"):
        fit_shape(np.zeros(4), np.zeros(4), y)


def test_shot_window_starts_at_the_reception_and_stays_in_its_period():
    period = np.ones(300, np.int8)
    period[200:] = 2
    shots = [(105, 0), (99, 1), (210, 0)]
    assert oracle.shot_within(shots, 0, 100, 10, period)
    assert not oracle.shot_within(shots, 0, 106, 10, period)
    assert not oracle.shot_within(shots, 1, 100, 10, period)
    assert not oracle.shot_within(shots, 0, 195, 20, period)


@pytest.mark.skipif(not SAMPLES.exists(), reason="oracle samples not present")
def test_value_samples_cover_every_calibration_match_without_referees():
    samples = load_samples()
    assert {s.match_id for s in samples} == set(td.IDSSE_MATCHES) | set(td.SC_CALIBRATION)
    for s in samples[::500]:
        team = oracle.load_track(s.source, s.match_id).team
        assert team[s.passer] >= 0 and team[s.end_col] >= 0


@pytest.mark.skipif(not SAMPLES.exists(), reason="oracle samples not present")
def test_contest_players_are_picked_live_not_from_the_real_taker():
    consts, kin = engine_constants()
    samples = load_samples()
    checked = 0
    for s in [x for x in samples if x.source == "idsse"][::300][:2] + [x for x in samples if x.kind == "turnover"][
        ::150
    ][:2]:
        ev = sample_event(s)
        rs = real_scene(ev, consts, kin)
        if rs is None:
            continue
        cols = td.scene_at(oracle.load_track(s.source, s.match_id), s.kick_row, s.passer, s.sign, consts, kin)
        other = (cols.att_cols if ev.completed else cols.def_cols)[(rs.taker + 1) % 9]
        moved = real_scene(replace(ev, taker=int(other)), consts, kin)
        assert moved.contest == rs.contest
        assert moved.taker != rs.taker
        checked += 1
    assert checked >= 3


@pytest.mark.skipif(not SAMPLES.exists() or not WEIGHTS.exists(), reason="oracle samples or movement weights missing")
def test_the_value_shape_futures_are_the_ones_label_generation_builds():
    """The engine labelling the real pass with a drawn learned future sees the same players at the arrival as the
    value-shape fit, and another seed draws another future."""
    consts, kin = engine_constants()
    samples = load_samples()
    checked = 0
    for s in samples[::700][:6]:
        ev = sample_event(s)
        rs = real_scene(ev, consts, kin)
        if rs is None:
            continue
        seed = event_seed(ev)
        mine = label_future("learned", rs, consts, seed)
        model = MovementModel.load(consts=consts)
        draw = movement_draw(rs.scene, np.random.default_rng(seed))
        seen = []
        futures = PassFutures(model, consts, rs.context, draw)

        def keep(scene, plans, futures=futures, seen=seen):
            out = futures(scene, plans)
            seen.extend(zip(plans, out, strict=True))
            return out

        aim = rs.point if rs.aim is None else rs.aim
        Engine(consts, futures=keep).label(rs.scene, [Option(t, tuple(aim)) for t in GROUND_TYPES + HIGH_TYPES])
        twin = next(f for p, f in seen if p.receiver == rs.plan.receiver and p.arrival == rs.plan.arrival
                    and np.allclose(p.path, rs.plan.path))  # fmt: skip
        t = float(SAMPLE_TIMES[rs.plan.arrival]) if ev.completed else rs.t_end
        np.testing.assert_allclose(mine.at(t).defenders.pos, twin.at(t).defenders.pos, atol=1e-9)
        other = label_future("learned", rs, consts, seed + 1)
        assert not np.allclose(other.at(t).defenders.pos, mine.at(t).defenders.pos)
        checked += 1
    assert checked >= 3


def test_turnover_shape_counts_reads_scene_at_real_interception_time(monkeypatch):
    """For a turnover, shape_counts must query Ŝ at the real interception time rs.t_end, not SAMPLE_TIMES[plan.arrival];
    for a completed pass, it queries at SAMPLE_TIMES[plan.arrival]."""
    consts = EngineConstants(reaction=0.0)
    att = Team.build([(40.0, 34.0), (65.0, 34.0)], [(0.0, 0.0), (0.0, 0.0)], consts=consts)
    dfn = Team.build([(48.0, 34.0), (80.0, 34.0)], [(0.0, 0.0), (0.0, 0.0)], consts=consts)
    scene = Scene(att, dfn, 0)
    path = np.zeros((SAMPLE_TIMES.size, 3))
    path[:, :2] = (65.0, 34.0)
    plan = SimpleNamespace(arrival=40, path=path)  # SAMPLE_TIMES[40] == 2.0 s, far from real interception 0.4 s
    rs = RealScene(scene, None, None, np.array([48.0, 34.0]), 0.4, [], 0, plan, np.array([65.0, 34.0]))
    seen_times: list[tuple[str, float]] = []

    class _Probe:
        def __init__(self, source: str):
            self.source = source

        def at(self, t: float) -> Scene:
            seen_times.append((self.source, t))
            return scene

    monkeypatch.setattr(fvs, "real_scene_or_reason", lambda ev, c, k: rs)
    monkeypatch.setattr(fvs, "label_future", lambda src, r, c, seed: None if src == "frame" else _Probe(src))

    turnover = PassEvent("m", 10, 0, 1, False, 14, 1, False, True, -1, target=1)
    assert shape_counts((turnover, consts, {})) is not None
    assert seen_times == [("physics", 0.4), ("learned", 0.4)]

    seen_times.clear()
    completed = PassEvent("m", 10, 0, 1, True, 14, 1, True, False, -1, target=1)
    assert shape_counts((completed, consts, {})) is not None
    assert seen_times == [("physics", float(SAMPLE_TIMES[40])), ("learned", float(SAMPLE_TIMES[40]))]


def test_turnover_real_scene_aims_plan_at_intended_target(monkeypatch):
    """A 25 m pass aimed at a teammate 25 m away and intercepted after 8 m aims pass_plan at the intended target
    while keeping rs.point at the 8 m interception spot."""
    consts = EngineConstants(reaction=0.0)
    att = Team.build([(40.0, 34.0), (65.0, 34.0)], [(0.0, 0.0), (0.0, 0.0)], consts=consts)
    dfn = Team.build([(48.0, 34.0), (95.0, 34.0)], [(0.0, 0.0), (0.0, 0.0)], consts=consts)
    scene = Scene(att, dfn, 0)
    n_frames = 50
    pos = np.zeros((n_frames, 4, 2))
    pos[:, 0] = (40.0, 34.0)  # passer
    pos[:, 1] = (65.0, 34.0)  # intended receiver (25 m away)
    pos[:, 2] = (48.0, 34.0)  # interceptor (8 m away)
    pos[:, 3] = (95.0, 34.0)
    ball = np.zeros((n_frames, 3))
    ball[:, 0] = np.linspace(40.0, 48.0, n_frames)
    ball[:, 1] = 34.0
    ball[4:, 0] = 48.0
    track = SimpleNamespace(fps=10.0, pos=pos, ball=ball, period=np.ones(n_frames, int))
    slots = np.zeros((n_frames, 4, 2))
    clock = np.zeros(n_frames)
    to_m = np.arange(4)
    sm = SimpleNamespace(scene=scene, att_cols=np.array([0, 1]), def_cols=np.array([2, 3]))
    aims_seen: list[np.ndarray] = []
    real_pass_plan = fvs.pass_plan

    def spy_pass_plan(c, sc, aim, types):
        aims_seen.append(np.array(aim, float))
        return real_pass_plan(c, sc, aim, types)

    monkeypatch.setattr(fvs, "match_state", lambda mid: (track, slots, clock, to_m))
    monkeypatch.setattr(td, "scene_at", lambda tr, f, p, s, c, k: sm)
    monkeypatch.setattr(fvs, "pass_plan", spy_pass_plan)

    ev = PassEvent("m", 0, 0, 1, False, 4, 2, False, False, -1, target=1)
    rs = real_scene(ev, consts, {})
    assert rs is not None
    np.testing.assert_allclose(rs.point, (48.0, 34.0), atol=1e-6)
    np.testing.assert_allclose(rs.aim, (65.0, 34.0), atol=1e-6)
    np.testing.assert_allclose(aims_seen[0], (65.0, 34.0), atol=1e-6)
    assert rs.t_end == pytest.approx(0.4, abs=1e-9)


# ----------------------------------------------------------------------------------------------------------------
# Gate 0 fixes: mirror symmetry, reception features, missing intentions, provenance
# ----------------------------------------------------------------------------------------------------------------


def _shape_rows(rng: np.random.Generator, n: int = 3000) -> list[dict]:
    """Rows of ``shape_counts`` crowded on one touchline, some on cell edges, with outcomes that depend on side."""
    rows = []
    edges = np.arange(1, 8) * PITCH_Y / 8
    for i in range(n):
        completed = i % 4 != 0
        x = rng.uniform(5, 100)
        y = (
            float(edges[i % 7])
            if i % 5 == 0
            else float(rng.uniform(0, 30) if rng.random() < 0.8 else rng.uniform(30, 68))
        )
        row = {"x": x, "y": y, "completed": completed, "y_for": bool(rng.random() < 0.05 + 0.1 * (y < 20)),
               "y_against": bool(rng.random() < 0.08 + 0.1 * (y > 50))}  # fmt: skip
        for src in fvs.SOURCES:
            row[f"db_{src}"] = int(rng.integers(0, 10))
            row[f"pc_{src}"] = float(rng.uniform(0.1, 1.0))
            row[f"oop_{src}"] = int(rng.integers(0, 4))
        rows.append(row)
    return rows


def test_value_shape_grids_equal_their_reflection():
    """Z_v and Z_c are fitted on rows pooled with their exact y-reflection: each grid equals its reflection, and the
    fit of the reflected rows is the same fit."""
    rows = _shape_rows(np.random.default_rng(3))
    xt = np.random.default_rng(4).uniform(0.01, 0.3, XT_SHAPE)
    xt = (xt + xt[:, ::-1]) / 2
    fit = fvs.fit_source(rows, "frame", xt)
    for key in ("z_v", "z_c"):
        z = np.array(fit[key])
        np.testing.assert_array_equal(z, z[:, ::-1])
    # Off the cell edges (where xt_cell's floor is not mirror-exact), the reflected rows give the same fit.
    inner = [r for r in rows if np.min(np.abs(r["y"] - np.arange(9) * PITCH_Y / 8)) > 1e-6]
    fit = fvs.fit_source(inner, "frame", xt)
    mirrored = fvs.fit_source([{**r, "y": PITCH_Y - r["y"]} for r in inner], "frame", xt)
    for key in ("beta_v", "beta_c", "intercept_v", "intercept_c"):
        assert mirrored[key] == pytest.approx(fit[key], rel=1e-9, abs=1e-12)
    np.testing.assert_allclose(mirrored["z_v"], fit["z_v"], rtol=1e-9)
    np.testing.assert_allclose(mirrored["z_c"], fit["z_c"], rtol=1e-9)


def test_completed_pass_features_are_read_at_the_labelers_reception():
    """A completed pass's DB, PC_att and xT cell are read at the plan's reception point and time, as ``_pass_label``
    reads them, not at the observed endpoint and duration."""
    consts = EngineConstants(reaction=0.0)
    att = Team.build([(40.0, 34.0), (65.0, 20.0)], [(0.0, 0.0), (0.0, 0.0)], consts=consts)
    dfn = Team.build([(48.0, 34.0), (80.0, 34.0)], [(0.0, 0.0), (0.0, 0.0)], consts=consts)
    scene = Scene(att, dfn, 0)
    path = np.zeros((SAMPLE_TIMES.size, 3))
    path[:, :2] = (66.0, 21.0)
    plan = SimpleNamespace(arrival=30, path=path)
    rs = RealScene(scene, None, None, np.array([70.0, 40.0]), 1.1, [], 0, plan, np.array([70.0, 40.0]))
    seen = []

    def spy_db(sc, point, time, c):
        seen.append((tuple(np.round(point, 9)), float(time)))
        return 0

    mp = pytest.MonkeyPatch()
    mp.setattr(fvs, "real_scene_or_reason", lambda ev, c, k: rs)
    mp.setattr(fvs, "label_future", lambda src, r, c, seed: None)
    mp.setattr(fvs, "defenders_beaten", spy_db)
    try:
        ev = PassEvent("m", 10, 0, 1, True, 21, 1, False, False, -1, target=1)
        out = shape_counts((ev, consts, {}))
    finally:
        mp.undo()
    assert (out["x"], out["y"]) == (66.0, 21.0)
    assert set(seen) == {((66.0, 21.0), float(SAMPLE_TIMES[30]))}
    assert out["pc_frame"] == pytest.approx(fvs.pitch_control_disc(scene, np.array([66.0, 21.0]), consts))


def _turnover_world(monkeypatch, target: int):
    consts = EngineConstants(reaction=0.0)
    att = Team.build([(40.0, 34.0), (65.0, 34.0)], [(0.0, 0.0), (0.0, 0.0)], consts=consts)
    dfn = Team.build([(48.0, 34.0), (95.0, 34.0)], [(0.0, 0.0), (0.0, 0.0)], consts=consts)
    n_frames = 50
    pos = np.zeros((n_frames, 4, 2))
    pos[:, 0], pos[:, 1], pos[:, 2], pos[:, 3] = (40.0, 34.0), (65.0, 34.0), (48.0, 34.0), (95.0, 34.0)
    ball = np.zeros((n_frames, 3))
    ball[:, 0] = np.linspace(40.0, 48.0, n_frames)
    ball[:, 1] = 34.0
    ball[4:, 0] = 48.0
    track = SimpleNamespace(fps=10.0, pos=pos, ball=ball, period=np.ones(n_frames, int))
    sm = SimpleNamespace(scene=Scene(att, dfn, 0), att_cols=np.array([0, 1]), def_cols=np.array([2, 3]))
    monkeypatch.setattr(
        fvs, "match_state", lambda mid: (track, np.zeros((n_frames, 4, 2)), np.zeros(n_frames), np.arange(4))
    )
    monkeypatch.setattr(td, "scene_at", lambda tr, f, p, s, c, k: sm)
    return consts, PassEvent("m", 0, 0, 1, False, 4, 2, False, False, -1, target=target)


def test_turnover_without_intended_target_is_excluded_not_aimed_at_the_interception(monkeypatch):
    """A turnover with no intended target, or no plan to it, is excluded with its reason; the observed interception
    point is never used as the aim."""
    consts, ev = _turnover_world(monkeypatch, target=-1)
    aims = []
    real_pass_plan = fvs.pass_plan

    def spy(c, sc, aim, types):
        aims.append(tuple(np.asarray(aim, float)))
        return real_pass_plan(c, sc, aim, types)

    monkeypatch.setattr(fvs, "pass_plan", spy)
    assert real_scene(ev, consts, {}) is None
    assert fvs.real_scene_or_reason(ev, consts, {}) == fvs.NO_TARGET
    assert shape_counts((ev, consts, {})) == {"excluded": fvs.NO_TARGET, "completed": False}
    assert aims == []

    consts, ev = _turnover_world(monkeypatch, target=1)
    monkeypatch.setattr(fvs, "pass_plan", lambda c, sc, aim, types: aims.append(tuple(np.asarray(aim, float))))
    assert fvs.real_scene_or_reason(ev, consts, {}) == fvs.NO_PLAN_TO_TARGET
    assert aims == [(65.0, 34.0)]


def test_value_shape_provenance_hashes_inputs_weights_and_code(monkeypatch, tmp_path):
    files = {}
    for name in ("samples.json", "constants.json", "player_limits.json", "xt_grid.json", "w.npz", "p.json", "s.json"):
        files[name] = tmp_path / name
        files[name].write_text(name)
    monkeypatch.setattr(fvs, "SAMPLES", files["samples.json"])
    monkeypatch.setattr(fvs, "FITTED", tmp_path)
    monkeypatch.setattr(fvs, "WEIGHTS", files["w.npz"])
    monkeypatch.setattr(fvs, "PHYSICS", files["p.json"])
    monkeypatch.setattr(fvs, "SPREAD", files["s.json"])
    got = fvs.provenance([])
    assert got["inputs"]["samples.json"] == hashlib.sha256(b"samples.json").hexdigest()
    assert got["inputs"]["xt_grid.json"] == hashlib.sha256(b"xt_grid.json").hexdigest()
    assert got["inputs"]["player_limits.json"] == hashlib.sha256(b"player_limits.json").hexdigest()
    assert got["weights"] == {n: hashlib.sha256(n.encode()).hexdigest() for n in ("w.npz", "p.json", "s.json")}
    assert set(got["code"]) >= {"kscev.py", "movement.py", "fit_value_shape.py"}


def test_shipped_value_shape_is_symmetric_and_names_its_inputs_and_weights():
    """Every source's Z_v and Z_c equal their reflection; the artifact names the exact weights it was fitted with and
    counts the turnovers it excluded for a missing intention."""
    data = json.loads(fvs.OUT.read_text())
    for fit in data["sources"].values():
        for key in ("z_v", "z_c"):
            z = np.array(fit[key])
            np.testing.assert_array_equal(z, z[:, ::-1])
    assert data["sha256"]["weights"]["movement_weights.npz"] == fvs.file_sha256(WEIGHTS)
    assert data["sha256"]["inputs"]["xt_grid.json"] == fvs.file_sha256(fvs.FITTED / "xt_grid.json")
    assert data["excluded"]["turnover:" + fvs.NO_TARGET] > 0
