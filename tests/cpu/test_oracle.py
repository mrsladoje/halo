"""The oracle test's decision (PRD §6.1, check 1): a planted signal gives GO, noise gives NO-GO."""

import numpy as np
import pytest

from halo_sport.kscev import ValueModel
from halo_sport.oracle import SCENES, cluster_bootstrap, concordance, decide, fit_beta

MODEL = ValueModel()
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
    result = decide(kind, feats, y, groups, MODEL, CAP, draws=DRAWS)
    assert result["beta"]["true"] > 0.5
    assert result["primary"]["gain_true"]["ci"][0] > 0
    assert result["go"]


@pytest.mark.parametrize("kind", ["pass", "turnover"])
def test_noise_gives_no_go(kind):
    rng = np.random.default_rng(2)
    feats, groups = _table(rng, 3000, kind)
    y = rng.random(3000) < 0.07
    result = decide(kind, feats, y, groups, MODEL, CAP, draws=DRAWS)
    lo, hi = result["primary"]["gain_true"]["ci"]
    assert lo <= 0 <= hi
    assert not result["go"]


def test_a_signal_in_the_frame_only_gives_no_go():
    rng = np.random.default_rng(3)
    feats, groups = _table(rng, 3000, "turnover")
    y = _outcome(rng, feats["count_frame"], 1.0)
    result = decide("turnover", feats, y, groups, MODEL, CAP, draws=DRAWS)
    assert result["primary"]["gain_true"]["ci"][1] < 0
    assert not result["go"]


def test_secondary_outcome_is_reported_and_does_not_decide():
    rng = np.random.default_rng(4)
    feats, groups = _table(rng, 600, "turnover")
    y = rng.random(600) < 0.07
    gain = feats["count_true"] * 0.01 + rng.normal(0, 0.005, 600)
    result = decide("turnover", feats, y, groups, MODEL, CAP, secondary=gain, draws=DRAWS)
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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
