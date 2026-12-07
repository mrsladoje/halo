"""The value-shape fit (``fit_value_shape``): a planted dataset gives a finite beta near the truth."""

import numpy as np
import pytest

from halo_sport.fit_value_shape import fit_shape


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
