"""``gate1a``: both models score the release-time aim, the selection is nested in outer match folds, and the
development comparison is reported per match."""

import numpy as np
import pytest

from halo_sport import gate1a
from halo_sport import tracking_data as td


def test_release_only_gives_the_engine_the_lead_aim():
    rp = td.RealPass("m", 10, 1, 2, True, False, 1, (40.0, 30.0), (52.0, 20.0))
    (got,) = gate1a.release_only([rp])
    assert got.played_aim == rp.aim == (40.0, 30.0)
    assert (got.match_id, got.frame, got.passer, got.target, got.completed) == ("m", 10, 1, 2, True)


def _synthetic(n_matches=8, per=150, seed=0):
    rng = np.random.default_rng(seed)
    groups = np.repeat([f"m{i}" for i in range(n_matches)], per)
    signal = rng.normal(0, 1, len(groups))
    y = (rng.uniform(size=len(groups)) < 1 / (1 + np.exp(-2 * signal))).astype(float)
    return rng, groups, signal, y


def test_selection_picks_the_informative_grid_point_and_counts_calls():
    rng, groups, signal, y = _synthetic()
    good = (gate1a.REACTIONS[1], gate1a.TIMING_SCALES[2], None)
    calls = []

    def p_of(key):
        calls.append(key)
        sharp = 2.0 if key[:2] == good[:2] else 0.2
        return 1 / (1 + np.exp(-sharp * signal - (0.1 if key[2] == 2.0 else 0.0)))

    best, grid = gate1a.select_constants(p_of, y, groups, np.ones(len(y), bool))
    assert (best["reaction"], best["timing_scale"]) == good[:2]
    assert len(grid) == len(gate1a.REACTIONS) * len(gate1a.TIMING_SCALES) + len(gate1a.OFFSIDE_TOLERANCES)
    assert all(g["offside_tolerance"] is None for g in grid[:-4])
    assert [g["offside_tolerance"] for g in grid[-4:]] == list(gate1a.OFFSIDE_TOLERANCES)


def test_nested_selection_never_sees_the_scored_half():
    rng, groups, signal, y = _synthetic()
    seen = []

    def p_of(key):
        return 1 / (1 + np.exp(-signal))

    real_select = gate1a.select_constants

    def spy(p_of, y, groups, rows):
        seen.append(set(groups[rows].tolist()))
        return real_select(p_of, y, groups, rows)

    gate1a.select_constants, saved = spy, gate1a.select_constants
    try:
        out = gate1a.nested_selection(p_of, y, groups)
    finally:
        gate1a.select_constants = saved
    assert len(seen) == 2 and seen[0].isdisjoint(seen[1])
    assert seen[0] | seen[1] == set(groups.tolist())
    assert len(out["chosen_per_outer_fold"]) == 2
    assert 0.5 < out["auc"] <= 1.0


def test_nested_score_is_worse_than_the_selection_score_on_pure_noise():
    rng = np.random.default_rng(3)
    groups = np.repeat([f"m{i}" for i in range(8)], 100)
    y = (rng.uniform(size=len(groups)) < 0.7).astype(float)
    noise = {}

    def p_of(key):
        if key not in noise:
            noise[key] = np.clip(0.7 + rng.normal(0, 0.15, len(y)), 0.01, 0.99)
        return noise[key]

    best, _ = gate1a.select_constants(p_of, y, groups, np.ones(len(y), bool))
    nested = gate1a.nested_selection(p_of, y, groups)
    assert nested["log_loss"] > best["mapped_log_loss"]


def test_compare_by_match_reports_every_match_and_a_cluster_interval():
    rng, groups, signal, y = _synthetic(n_matches=3)
    engine = 1 / (1 + np.exp(-2 * signal))
    xpass = 1 / (1 + np.exp(-0.5 * (signal + rng.normal(0, 1.5, len(signal)))))
    out = gate1a.compare_by_match(engine, xpass, y, groups)
    assert sorted(out["by_match"]) == ["m0", "m1", "m2"]
    assert sum(r["n"] for r in out["by_match"].values()) == len(y)
    point, lo, hi = out["pooled_auc_gain_and_ci95"]
    assert lo <= point <= hi and point > 0
    assert out["by_match"]["m0"]["engine_auc"] > out["by_match"]["m0"]["xpass_auc"]
    assert out["clusters"] == 3


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
