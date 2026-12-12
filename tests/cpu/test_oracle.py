"""The oracle test's decision (PRD §6.1, check 1): a planted signal gives GO, noise gives NO-GO."""

import numpy as np
import pytest

from halo_sport import tracking_data as td
from halo_sport import xt_fit
from halo_sport.kscev import XT_SHAPE, fitted_xt_grid, xt_cell, xt_opp_at
from halo_sport.oracle import (
    ALL_PRIOR,
    SCENES,
    Sample,
    cell_mean,
    cluster_bootstrap,
    concordance,
    decide,
    fit_beta,
    fit_offset_logistic,
    held_out_values,
    opponent_xt_gain,
    scene_row,
    shape_report,
)

XT = fitted_xt_grid()
GRIDS = {str(m): XT for m in range(18)}
CAP = 95.0
MATCHES = 18
DRAWS = 200  # the real run uses BOOTSTRAP_DRAWS; fewer keep the test fast


def _table(rng, n: int, kind: str):
    """Events spread over the attacking half and 18 matches, with counts that carry no signal."""
    feats = {"x": rng.uniform(55.0, 100.0, n), "y": rng.uniform(5.0, 63.0, n)}
    for name in SCENES:
        feats[f"count_{name}"] = rng.integers(0, 6, n).astype(float)
        if kind == "pass":
            feats[f"pc_{name}"] = np.full(n, 0.8)
    return feats, np.repeat(np.arange(MATCHES), -(-n // MATCHES))[:n].astype(str)


def _outcome(rng, signal: np.ndarray, strength: float) -> np.ndarray:
    z = -2.5 + strength * (signal - signal.mean())
    return rng.random(len(signal)) < 1 / (1 + np.exp(-z))


@pytest.mark.parametrize("kind", ["pass", "turnover"])
def test_a_planted_true_frame_signal_gives_go(kind):
    rng = np.random.default_rng(1)
    feats, groups = _table(rng, 3000, kind)
    y = _outcome(rng, feats["count_true"], 1.0)
    result = decide(kind, {ALL_PRIOR: feats}, y, groups, GRIDS, CAP, draws=DRAWS)
    assert result["beta_over_folds"]["true"]["min"] > 0.5
    assert result["primary"]["gain_true"]["ci"][0] > 0
    assert result["go"]


@pytest.mark.parametrize("kind", ["pass", "turnover"])
def test_noise_gives_no_go(kind):
    rng = np.random.default_rng(2)
    feats, groups = _table(rng, 3000, kind)
    y = rng.random(3000) < 0.07
    result = decide(kind, {ALL_PRIOR: feats}, y, groups, GRIDS, CAP, draws=DRAWS)
    lo, hi = result["primary"]["gain_true"]["ci"]
    assert lo <= 0 <= hi
    assert not result["go"]


def test_a_signal_in_the_frame_only_gives_no_go():
    rng = np.random.default_rng(3)
    feats, groups = _table(rng, 3000, "turnover")
    y = _outcome(rng, feats["count_frame"], 1.0)
    result = decide("turnover", {ALL_PRIOR: feats}, y, groups, GRIDS, CAP, draws=DRAWS)
    assert result["primary"]["gain_true"]["ci"][1] < 0
    assert not result["go"]


def test_secondary_outcome_is_reported_and_does_not_decide():
    rng = np.random.default_rng(4)
    feats, groups = _table(rng, 600, "turnover")
    y = rng.random(600) < 0.07
    gain = feats["count_true"] * 0.01 + rng.normal(0, 0.005, 600)
    result = decide("turnover", {ALL_PRIOR: feats}, y, groups, GRIDS, CAP, secondary=gain, draws=DRAWS)
    assert not result["go"]
    assert set(result["secondary"]) == {"concordance", "gain_true", "gain_constant_velocity"}


def test_concordance_is_auc_for_a_binary_outcome_and_harrell_c_otherwise():
    score = np.array([0.1, 0.4, 0.35, 0.8])
    assert concordance(score, np.array([0, 0, 1, 1])) == pytest.approx(0.75)
    assert concordance(score, np.array([1.0, 2.0, 3.0, 4.0])) == pytest.approx(5 / 6)


def test_the_cluster_bootstrap_resamples_whole_matches():
    # One match carries the whole signal: resampling matches makes the CI wide, resampling events would not.
    rng = np.random.default_rng(5)
    n = 1800
    groups = np.repeat(np.arange(MATCHES), n // MATCHES).astype(str)
    a, b = rng.random(n), rng.random(n)
    y = rng.random(n) < 0.2
    hot = groups == "0"
    a[hot] = y[hot] + rng.normal(0, 0.1, hot.sum())
    diff = cluster_bootstrap(a, b, y, groups, 400, 0)
    assert np.quantile(diff, 0.025) < 0.01


def test_fit_beta_recovers_a_known_slope():
    rng = np.random.default_rng(6)
    centred = rng.integers(0, 10, 20000) - 4.5
    offset = np.log(rng.uniform(0.01, 0.3, 20000))
    y = rng.random(20000) < 1 / (1 + np.exp(-(-1.0 + 0.3 * centred + offset)))
    _, beta = fit_beta(centred, offset, y.astype(float))
    assert beta == pytest.approx(0.3, abs=0.05)


def test_fit_offset_logistic_recovers_two_free_slopes():
    rng = np.random.default_rng(7)
    n = 20000
    cols = np.column_stack([np.log(rng.uniform(0.2, 1.0, n)), rng.normal(0, 2, n)])
    offset = np.log(rng.uniform(0.01, 0.3, n))
    y = rng.random(n) < 1 / (1 + np.exp(-(-1.0 - 0.8 * cols[:, 0] + 0.3 * cols[:, 1] + offset)))
    w = fit_offset_logistic(cols, offset, y.astype(float))
    assert w[1] == pytest.approx(-0.8, abs=0.15)
    assert w[2] == pytest.approx(0.3, abs=0.05)


def test_shape_report_finds_an_inverted_pc_and_a_planted_arrival_signal():
    # PC_att lowers the shot chance (gamma < 0) and DB at the true arrival raises it; the frame carries nothing.
    rng = np.random.default_rng(8)
    feats, groups = _table(rng, 3000, "pass")
    feats["pc_true"] = rng.uniform(0.2, 1.0, 3000)
    z = -2.5 - 1.5 * np.log(feats["pc_true"]) + 0.6 * (feats["count_true"] - 2.5)
    y = rng.random(3000) < 1 / (1 + np.exp(-z))
    report = shape_report("pass", {ALL_PRIOR: feats}, y, groups, XT, GRIDS, draws=DRAWS)
    assert report["shapes"]["true"]["coef"]["gamma_true"] < -0.5
    assert "true" in report["any_shape_beats_xt"]["held_out_match"]
    assert "frame" not in report["any_shape_beats_xt"]["held_out_match"]
    assert report["oracle_rule_free_shape"]["held_out_match"]["go"]


def test_shape_report_on_noise_beats_nothing_out_of_match():
    rng = np.random.default_rng(9)
    feats, groups = _table(rng, 3000, "turnover")
    y = rng.random(3000) < 0.07
    report = shape_report("turnover", {ALL_PRIOR: feats}, y, groups, XT, GRIDS, draws=DRAWS)
    assert report["any_shape_beats_xt"]["held_out_match"] == []
    assert not report["oracle_rule_free_shape"]["held_out_match"]["go"]


def test_held_out_values_of_a_match_ignore_its_own_outcomes_and_grid():
    """A held-out match's values come from its own fold: its outcomes do not move them, its fold's grid does, and
    that grid moves no other match."""
    rng = np.random.default_rng(10)
    feats, groups = _table(rng, 1800, "pass")
    y = _outcome(rng, feats["count_true"], 1.0)
    held = groups == "0"
    base, _ = held_out_values("pass", {ALL_PRIOR: feats}, "true", y, groups, GRIDS, CAP)
    flipped = y.copy()
    flipped[held] = ~flipped[held]
    again, _ = held_out_values("pass", {ALL_PRIOR: feats}, "true", flipped, groups, GRIDS, CAP)
    np.testing.assert_allclose(again[held], base[held])
    other = dict(GRIDS, **{"0": XT * 2.0})
    moved, _ = held_out_values("pass", {ALL_PRIOR: feats}, "true", y, groups, other, CAP)
    assert not np.allclose(moved[held], base[held])
    np.testing.assert_allclose(moved[~held], base[~held])


def test_cell_mean_uses_only_the_fit_rows():
    x, y = np.full(80, 60.0), np.full(80, 30.0)
    count = np.r_[np.zeros(40), np.full(40, 10.0)]
    fit = np.r_[np.ones(40, bool), np.zeros(40, bool)]
    np.testing.assert_allclose(cell_mean(x, y, count, fit), 0.0)
    np.testing.assert_allclose(cell_mean(x, y, count), 5.0)


def test_opponent_xt_gain_is_the_best_visited_cell_minus_the_start():
    x, y = np.array([60.0, 60.0]), np.array([30.0, 30.0])
    start = xt_opp_at(XT, x, y)
    cells = np.zeros((2, XT_SHAPE[0] * XT_SHAPE[1]), bool)
    ix, iy = xt_cell(np.array([100.0]), np.array([34.0]))
    cells[0, ix[0] * XT_SHAPE[1] + iy[0]] = True
    gain = opponent_xt_gain(XT, x, y, cells)
    assert gain[0] == pytest.approx(XT[ix[0], iy[0]] - start[0])
    assert gain[1] == 0.0


def test_end_scenes_are_read_before_the_arrival_row():
    s = Sample("skillcorner", "m", "pass", kick_row=100, end_row=120, passer=1, end_col=2, sign=1, shot=True)
    assert scene_row(s) == 119
    assert scene_row(Sample("skillcorner", "m", "pass", 100, 100, 1, 2, 1, False)) == 100


def test_leave_one_out_grids_fit_each_match_without_it(monkeypatch):
    rng = np.random.default_rng(11)

    def actions(n_goals: int) -> xt_fit.Actions:
        moves = np.column_stack(
            [rng.uniform(0, 105, (400, 2)) * [1, 68 / 105], rng.uniform(0, 105, (400, 2)) * [1, 68 / 105]]
        )
        shots = np.column_stack([rng.uniform(85, 104, 60), rng.uniform(20, 48, 60)])
        return xt_fit.Actions(moves, shots, np.arange(60) < n_goals)

    acts = {"a": actions(5), "b": actions(10), "c": actions(30)}
    monkeypatch.setattr(xt_fit, "match_actions", lambda: acts)
    grids = xt_fit.leave_one_out_grids.__wrapped__()
    want = xt_fit.fit_grid(xt_fit.merge_actions([acts["a"], acts["b"]]))[0]
    np.testing.assert_allclose(grids["c"], want)
    assert grids["c"].max() < grids["a"].max()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


def test_a_fold_reads_its_training_rows_with_its_own_kinematic_prior():
    rng = np.random.default_rng(11)
    feats, groups = _table(rng, 1800, "pass")
    idsse = td.IDSSE_MATCHES[0]
    groups = np.where(groups == "0", idsse, groups)
    grids = dict.fromkeys(np.unique(groups), XT)
    y = _outcome(rng, feats["count_true"], 1.0)
    held = groups == idsse
    own = {k: v.copy() for k, v in feats.items()}
    tables = {ALL_PRIOR: feats, idsse: own}
    base, _ = held_out_values("pass", tables, "true", y, groups, grids, CAP)
    # The IDSSE fold's training rows come from its own prior's table, not from the table the other folds read.
    own["count_true"] = np.where(held, own["count_true"], rng.permutation(own["count_true"]))
    moved, _ = held_out_values("pass", tables, "true", y, groups, grids, CAP)
    assert not np.allclose(base[held], moved[held])
    assert np.allclose(base[~held], moved[~held])
    # And the other folds read nothing of it.
    swapped = {ALL_PRIOR: {**feats, "count_true": np.where(held, feats["count_true"] + 1, feats["count_true"])},
               idsse: own}  # fmt: skip
    again, _ = held_out_values("pass", swapped, "true", y, groups, grids, CAP)
    assert np.allclose(moved[held], again[held])


def test_a_fold_without_its_prior_table_fails_loud():
    rng = np.random.default_rng(12)
    feats, groups = _table(rng, 360, "pass")
    groups = np.where(groups == "0", td.IDSSE_MATCHES[0], groups)
    grids = dict.fromkeys(np.unique(groups), XT)
    y = _outcome(rng, feats["count_true"], 1.0)
    with pytest.raises(KeyError, match="kinematic prior"):
        held_out_values("pass", {ALL_PRIOR: feats}, "true", y, groups, grids, CAP)

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
