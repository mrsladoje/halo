"""The PRD shot check: the likelihood, the penalty rule and the distance bands on hand-built inputs, and the sanity
curve of the fitted shot model."""

import json
import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from halo_sport import fit_shots as fs
from halo_sport.kscev import (
    GOAL_Y,
    PITCH_X,
    Engine,
    EngineConstants,
    Option,
    Scene,
    Team,
    fitted_constants,
    load_fitted_constants,
)


def _shot(outcome: str, goal: bool) -> fs.RealShot:
    return fs.RealShot("idsse", "m", 0, 0, 1, goal, outcome, False, math.nan)


def test_the_likelihood_reads_the_outcome_where_the_event_file_gives_it():
    probs = np.array([[0.2, 0.3, 0.1, 0.4], [0.2, 0.3, 0.1, 0.4]])
    known = [_shot("saved", False), _shot("off", False)]
    assert fs.shot_nll(probs, known) == pytest.approx(-(math.log(0.3) + math.log(0.4)) / 2)
    unknown = [_shot("unknown", True), _shot("unknown", False)]
    assert fs.shot_nll(probs, unknown) == pytest.approx(-(math.log(0.2) + math.log(0.8)) / 2)


def test_a_penalty_is_a_shot_from_the_spot_with_nobody_near():
    def scene(shooter, others):
        return Scene(Team.build([shooter, *others]), Team.build([(20.0, 60.0), (PITCH_X - 0.5, GOAL_Y)], gk=1), 0)

    spot = fs.PENALTY_SPOT
    assert fs.is_penalty(scene(spot, [(PITCH_X - 25.0, GOAL_Y)]))
    assert not fs.is_penalty(scene(spot, [(spot[0] - 3.0, GOAL_Y)]))
    assert not fs.is_penalty(scene((spot[0] - 3.0, GOAL_Y), [(PITCH_X - 25.0, GOAL_Y)]))


def test_band_table_counts_each_shot_once():
    dist = np.array([5.0, 8.0, 11.9, 30.0])
    rows = fs.band_table(np.array([0.5, 0.2, 0.1, 0.01]), np.array([1.0, 0.0, 1.0, 0.0]), dist)
    assert [r["n"] for r in rows] == [1, 2, 0, 0, 0, 1]
    assert rows[1]["goal_rate"] == pytest.approx(0.5) and rows[1]["mean_p"] == pytest.approx(0.15)
    assert rows[2]["goal_rate"] is None


def test_the_fitted_shot_model_falls_smoothly_with_distance():
    """Central, unblocked shots against a set keeper: ``P`` falls with distance and is never 0 (PRD sanity bounds:
    above 0.30 from 8 m, below 0.10 from 30 m); the share of the spread off target rises."""
    consts = load_fitted_constants()
    for ball in fs.SHOT_TYPES:
        rows = [r[ball] for r in fs.sanity_curve(consts)]
        p = np.array([r["p"] for r in rows])
        geometric = np.array([r["spread_off_target"] for r in rows])
        assert np.all(np.diff(p) < 0) and p[-1] > fs.SANITY_MIN_P
        assert p[0] > 0.30 and p[-1] < 0.10
        assert np.all(np.diff(geometric) > 0)


@pytest.mark.parametrize("ball", fs.SHOT_TYPES)
def test_the_untouched_miss_is_what_the_keeper_leaves_of_the_spread_off_target(ball):
    """The untouched miss is the spread off target less what the keeper and blockers touch: never more than the
    spread off target, and less when a keeper stands in the goal (raw shares, before the calibration map)."""
    engine = Engine(replace(load_fitted_constants(), shot_p_map=(1.0, 1.0, 0.0)))
    for d in fs.SANITY_DISTANCES:
        shooter = Team.build([(PITCH_X - d, GOAL_Y), (20.0, 10.0)])
        keeper = Team.build([(20.0, 60.0), (PITCH_X - 1.0, GOAL_Y)], gk=1)
        label = engine.label_option(Scene(shooter, keeper, 0), Option(ball))
        assert 0.0 < label.fail_modes["off_target"] < label.spread_off_target


def test_every_fit_starts_from_the_default_constants(monkeypatch, tmp_path):
    """The match-fold fits and the final fit start from the defaults, never from the fitted constants they replace."""
    starts = []
    monkeypatch.setattr(fs, "load_shots", lambda: SimpleNamespace(shots=[], scenes=[]))
    monkeypatch.setattr(fs, "counts", lambda data: {})
    monkeypatch.setattr(fs, "references", lambda data: {})
    monkeypatch.setattr(fs, "report", lambda *a, **k: {})
    monkeypatch.setattr(fs, "write_fit", lambda consts, provenance=None: None)
    monkeypatch.setattr(fs, "shot_provenance", lambda data, args: {})

    def nested(start, data, pool, sweeps, folds, **kw):
        starts.append(start)
        return {"foot": {"brier": [0.0], "auc": [0.5]}, "baseline": {"brier": [0.0]}, "brier_minus_baseline": [0.0]}

    def model(start, data, pool, sweeps, **kw):
        starts.append(start)
        return start, []

    monkeypatch.setattr(fs, "nested_score", nested)
    monkeypatch.setattr(fs, "fit_shot_model", model)
    fs.main(["--fit", "--workers", "1", "--out", str(tmp_path)])
    defaults = EngineConstants()
    assert len(starts) == 2
    for start in starts:
        assert all(getattr(start, k) == getattr(defaults, k) for k in (*fs.FIT_GRID, "shot_p_map"))


def test_the_shot_fit_writes_its_provenance_beside_the_constants(monkeypatch, tmp_path):
    """The written fit names its matches, its run, its code revision and the hashes of its inputs and code; the
    loader still reads the shot constants."""
    path = tmp_path / "constants.json"
    path.write_text(fs.FITTED.read_text())
    monkeypatch.setattr(fs, "FITTED", path)
    shot = _shot("goal", True)
    data = fs.ShotSet([replace(shot, match_id="J03WMX"), replace(shot, match_id="1874553", header=True)], [], {})
    prov = fs.shot_provenance(data, {"sweeps": "2"})
    assert prov["matches"] == ["1874553", "J03WMX"] and prov["shots"] == 2 and prov["foot_shots"] == 1
    assert prov["args"] == {"sweeps": "2"} and prov["revision"]
    assert (
        set(prov["sha256"]["code"]) == set(fs.SHOT_CODE) and "constants.json without shot" in prov["sha256"]["inputs"]
    )
    fs.write_fit(replace(EngineConstants(), keeper_dive_reach=2.4), prov)
    written = json.loads(path.read_text())
    assert written["shot_provenance"] == prov
    assert fitted_constants(written).keeper_dive_reach == 2.4


def test_the_constant_search_refuses_a_curve_the_engine_tests_reject(monkeypatch):
    """The engine tests need ``P`` above 0.01 from 30 m, so the search refuses constants that fall to 0.005 there,
    however smoothly ``P`` falls."""
    falling = np.array([0.4, 0.25, 0.15, 0.08, 0.03, 0.005])
    curve = [{ball: {"p": float(p)} for ball in fs.SHOT_TYPES} for p in falling]
    monkeypatch.setattr(fs, "sanity_curve", lambda consts: curve)
    assert not fs.has_sanity_shape(EngineConstants())
    curve[-1] = {ball: {"p": 0.012} for ball in fs.SHOT_TYPES}
    assert fs.has_sanity_shape(EngineConstants())


def test_the_nested_score_sets_each_fold_against_its_own_training_goal_rate(monkeypatch):
    """Each outer fold is fitted on the other folds only, and its baseline is their foot goal rate; the difference
    is the paired Brier difference on the same shots."""
    matches = ["a", "b", "c", "d", "e", "f"]
    goals = {"a": [1, 0, 0], "b": [0, 0, 0], "c": [1, 1, 0], "d": [0, 0, 0], "e": [1, 0, 0], "f": [0, 0, 1]}
    shots = [replace(_shot("unknown", bool(g)), match_id=m) for m in matches for g in goals[m]]
    p_of = {m: 0.1 * (i + 1) for i, m in enumerate(matches)}
    data = fs.ShotSet(shots, [m for m in matches for _ in goals[m]], {})
    fitted_on = []

    def model(start, sub, pool, sweeps, **kw):
        fitted_on.append({s.match_id for s in sub.shots})
        return start, []

    monkeypatch.setattr(fs, "fit_shot_model", model)
    monkeypatch.setattr(fs, "outcome_probs", lambda c, scenes, pool: np.array([[p_of[m], 0, 0, 0] for m in scenes]))
    monkeypatch.setattr(fs, "shot_distance", lambda scene: 10.0)
    out = fs.nested_score(EngineConstants(), data, None, 0, 3)
    assert fitted_on == [{"b", "c", "e", "f"}, {"a", "c", "d", "f"}, {"a", "b", "d", "e"}]
    y = np.array([g for m in matches for g in goals[m]], float)
    test = [{"a", "d"}, {"b", "e"}, {"c", "f"}]
    base = np.array([y[[s.match_id not in t for s in shots]].mean() for m in matches for t in test if m in t
                     for _ in goals[m]])  # fmt: skip
    p = np.array([p_of[m] for m in matches for _ in goals[m]])
    assert out["baseline"]["brier"][0] == pytest.approx(np.mean((base - y) ** 2))
    assert out["foot"]["brier"][0] == pytest.approx(np.mean((p - y) ** 2))
    assert out["brier_minus_baseline"][0] == pytest.approx(np.mean((p - y) ** 2) - np.mean((base - y) ** 2))


def test_the_sanity_bounds_are_read_on_the_monotone_map_the_fit_keeps(monkeypatch):
    """The constant search and the map read the bounds on the one map the fit keeps, never on a map it drops; a map
    that breaks them stops the fit."""
    rng = np.random.default_rng(0)
    raw = rng.uniform(0.01, 0.9, 4000)
    y = (rng.uniform(size=len(raw)) < 0.5 * raw**1.5).astype(float)
    seen = []
    monkeypatch.setattr(fs, "passes_sanity", lambda consts: seen.append(consts.shot_p_map) or True)
    mapping = fs.calibrate(raw, y, EngineConstants())
    assert fs.has_sanity_map(EngineConstants(), raw, y)
    assert seen == [mapping, mapping] and min(mapping[:2]) >= 0
    monkeypatch.setattr(fs, "passes_sanity", lambda consts: False)
    with pytest.raises(ValueError, match="sanity bounds"):
        fs.calibrate(raw, y, EngineConstants())


def test_the_shot_fit_keeps_the_best_of_several_search_starts(monkeypatch):
    """The search runs from the defaults and from seeded grid points and keeps the lowest objective, so one local
    optimum from the defaults does not stand when another start beats it."""
    monkeypatch.setattr(fs, "FIT_GRID", {"shot_spread_base": (0.1, 0.3, 0.6, 1.0)})
    monkeypatch.setattr(fs, "fit_constants", lambda start, data, pool, sweeps: (start, []))  # stays where it starts
    monkeypatch.setattr(fs, "fit_objective", lambda c, data, pool: abs(c.shot_spread_base - 0.3))
    monkeypatch.setattr(fs, "outcome_probs", lambda c, scenes, pool: np.zeros((len(scenes), 4)))
    monkeypatch.setattr(fs, "calibrate", lambda raw, y, c: (1.0, 1.0, 0.0))
    data = fs.ShotSet([_shot("unknown", False)], [None], {})
    start = replace(EngineConstants(), shot_spread_base=2.0)
    starts = fs.search_starts(start, 8)
    assert starts[0] == start and starts == fs.search_starts(start, 8)
    assert {s.shot_spread_base for s in starts[1:]} <= {0.1, 0.3, 0.6, 1.0}
    best, _ = fs.fit_shot_model(start, data, None, 1, starts=1)
    assert best.shot_spread_base == 2.0
    best, _ = fs.fit_shot_model(start, data, None, 1, starts=8)
    assert best.shot_spread_base == min((s.shot_spread_base for s in starts), key=lambda v: abs(v - 0.3))


def test_a_coordinate_with_no_feasible_value_keeps_its_value(monkeypatch):
    """From a start whose keeper timing breaks the sanity shape, the spread has no feasible value on the first sweep:
    the search keeps it, off the grid too, then fixes the timing, instead of jumping to the first grid value."""
    monkeypatch.setattr(fs, "FIT_GRID", {"shot_spread_base": (0.1, 0.3, 0.6), "keeper_timing_scale": (0.08, 0.35)})
    monkeypatch.setattr(fs, "has_sanity_shape", lambda c: c.keeper_timing_scale >= 0.3)
    monkeypatch.setattr(fs, "has_sanity_map", lambda c, raw, y: True)
    monkeypatch.setattr(fs, "outcome_probs", lambda c, scenes, pool: np.array([[c.shot_spread_base, 0, 0, 0]]))
    monkeypatch.setattr(fs, "shot_nll", lambda probs, shots: (probs[0, 0] - 0.6) ** 2)
    data = fs.ShotSet([_shot("unknown", False)], [None], {})
    start = replace(EngineConstants(), shot_spread_base=0.25, keeper_timing_scale=0.08)
    best, _ = fs.fit_constants(start, data, None, 1)
    assert (best.shot_spread_base, best.keeper_timing_scale) == (0.25, 0.35)
    best, _ = fs.fit_constants(start, data, None, 2)
    assert (best.shot_spread_base, best.keeper_timing_scale) == (0.6, 0.35)
