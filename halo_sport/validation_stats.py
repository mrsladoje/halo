"""Statistics shared by the Gate 1a checks: paired bootstrap, Wilson interval, and paired AUC and Brier comparisons.

Brier comes from ``halo_sport.calibration``; ``safe_auc`` equals its ``auc`` and runs without a Python loop.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from halo_sport.calibration import brier
from halo_sport.gate1a_bars import BOOTSTRAP_DRAWS, CONFIDENCE


@dataclass(frozen=True)
class Interval:
    """A point estimate and its two-sided confidence interval."""

    estimate: float
    low: float
    high: float

    @property
    def above_zero(self) -> bool:
        return self.low > 0.0

    @property
    def contains_zero(self) -> bool:
        return self.low <= 0.0 <= self.high

    def as_list(self) -> list[float]:
        return [self.estimate, self.low, self.high]


def paired_bootstrap(
    stat: Callable[[np.ndarray], float],
    n: int,
    groups: np.ndarray | None = None,
    draws: int = BOOTSTRAP_DRAWS,
    confidence: float = CONFIDENCE,
    seed: int = 0,
) -> Interval:
    """Percentile interval of ``stat(idx)`` over resampled rows; ``stat`` reads every series at the same ``idx``.

    With ``groups``, whole groups are resampled (a cluster bootstrap). A draw where ``stat`` is not finite (an AUC
    with one class only) is dropped.
    """
    rng = np.random.default_rng(seed)
    members = None
    if groups is not None:
        groups = np.asarray(groups)
        members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    values = []
    for _ in range(draws):
        if members is None:
            idx = rng.integers(0, n, n)
        else:
            idx = np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
        value = stat(idx)
        if math.isfinite(value):
            values.append(value)
    tail = (1 - confidence) / 2 * 100
    low, high = np.percentile(values, [tail, 100 - tail]) if values else (math.nan, math.nan)
    return Interval(float(stat(np.arange(n))), float(low), float(high))


def safe_auc(p: np.ndarray, y: np.ndarray) -> float:
    """AUC by the rank-sum formula with average ranks for ties (vectorized, for bootstrap loops), or NaN when ``y``
    holds one class only."""
    p = np.asarray(p, float)
    y = np.asarray(y, bool)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return math.nan
    _, inverse, counts = np.unique(p, return_inverse=True, return_counts=True)
    average_rank = np.cumsum(counts) - (counts - 1) / 2
    ranks = average_rank[inverse]
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def auc_gain(new: np.ndarray, old: np.ndarray, y: np.ndarray, groups=None, seed: int = 0) -> Interval:
    """``AUC(new) - AUC(old)`` on the same rows, with a paired bootstrap interval."""
    new, old, y = (np.asarray(a, float) for a in (new, old, y))
    return paired_bootstrap(lambda i: safe_auc(new[i], y[i]) - safe_auc(old[i], y[i]), len(y), groups, seed=seed)


def brier_cut(new: np.ndarray, old: np.ndarray, y: np.ndarray, groups=None, seed: int = 0) -> Interval:
    """``Brier(old) - Brier(new)`` (positive when ``new`` is better), with a paired bootstrap interval."""
    new, old, y = (np.asarray(a, float) for a in (new, old, y))
    return paired_bootstrap(lambda i: brier(old[i], y[i]) - brier(new[i], y[i]), len(y), groups, seed=seed)


def wilson(k: int, n: int, confidence: float = CONFIDENCE) -> tuple[float, float]:
    """Wilson score interval of a binomial share ``k / n``."""
    if n <= 0:
        return 0.0, 1.0
    z = _normal_quantile(0.5 + confidence / 2)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def _normal_quantile(q: float) -> float:
    """Inverse standard normal CDF by bisection on ``math.erf`` (exact to 1e-12)."""
    lo, hi = -10.0, 10.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if 0.5 * (1 + math.erf(mid / math.sqrt(2))) < q:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2
