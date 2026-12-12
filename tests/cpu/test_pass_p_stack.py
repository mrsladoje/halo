"""The stacked pass ``P`` fit: a planted feature that drives the outcome beyond the offset gives a positive held-out
gain whose interval excludes zero, and pure noise gives none."""

import numpy as np
import pytest

from halo_sport.pass_p_stack import gains, held_out_p


def _planted(seed: int, effect: float):
    rng = np.random.default_rng(seed)
    n, matches = 6000, 10
    groups = np.repeat(np.arange(matches), n // matches).astype(str)
    offset = rng.normal(1.5, 1.0, n)
    x = rng.normal(size=(n, 2))
    y = (rng.random(n) < 1 / (1 + np.exp(-(offset + effect * x[:, 0])))).astype(float)
    return x, offset, y, groups


def test_planted_feature_gives_a_gain():
    x, offset, y, groups = _planted(0, 1.0)
    base = held_out_p(np.zeros((len(y), 0)), offset, y, groups)
    stacked = held_out_p(x, offset, y, groups)
    out = gains(stacked, base, y, groups, draws=300, seed=1)
    for metric in ("log_loss", "brier", "auc"):
        assert out[metric]["gain"] > 0
        assert out[metric]["ci"][0] > 0


def test_noise_gives_no_gain():
    x, offset, y, groups = _planted(2, 0.0)
    base = held_out_p(np.zeros((len(y), 0)), offset, y, groups)
    out = gains(held_out_p(x, offset, y, groups), base, y, groups, draws=300, seed=1)
    assert out["log_loss"]["gain"] < 1e-3
    assert out["log_loss"]["ci"][0] < 0

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
