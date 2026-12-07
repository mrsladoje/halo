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
from halo_sport.kscev import normal_quantile


@dataclass(frozen=True)
class Interval:
    """A point estimate and its two-sided confidence interval."""

    estimate: float
    low: float
    high: float

    @property
    def finite(self) -> bool:
        return all(math.isfinite(x) for x in (self.estimate, self.low, self.high))

    @property
    def above_zero(self) -> bool:
        return self.finite and self.low > 0.0

    def high_below(self, bar: float) -> bool:
        """The upper end lies below ``bar`` and every end is finite."""
        return self.finite and self.high < bar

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
    with one class only) is dropped. When the full-sample estimate is not finite, both ends are NaN: such an
    interval never passes a bar. Callers validate their inputs first (``input_problems``).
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
    estimate = float(stat(np.arange(n)))
    if not math.isfinite(estimate) or not values:
        return Interval(estimate, math.nan, math.nan)  # no interval around an undefined estimate
    low, high = np.percentile(values, [tail, 100 - tail])
    return Interval(estimate, float(low), float(high))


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
    z = float(normal_quantile(0.5 + confidence / 2))
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def input_problems(
    n: int,
    *,
    finite: dict[str, object] | None = None,
    probabilities: dict[str, object] | None = None,
    binary: dict[str, object] | None = None,
    groups=None,
    expected_groups=None,
    need_groups: bool = True,
) -> list[str]:
    """Why a check's inputs cannot decide it; empty when they can. Every series must hold ``n`` rows: ``finite``
    series all finite, ``probabilities`` finite and in [0, 1], ``binary`` outcomes 0 or 1 with both classes present.
    ``groups`` (match identities) must be non-empty for every row and cover every ``expected_groups`` member; with
    ``need_groups`` off, absent ``groups`` are not a problem."""
    out = []
    if n <= 0:
        return ["no rows"]
    for kind, series in (("finite", finite), ("probability", probabilities), ("binary", binary)):
        for name, values in (series or {}).items():
            if values is None:
                out.append(f"{name}: missing")
                continue
            x = np.asarray(values, float)
            if x.shape != (n,):
                out.append(f"{name}: {x.shape} rows, {n} expected")
                continue
            bad = int((~np.isfinite(x)).sum())
            if bad:
                out.append(f"{name}: {bad} of {n} values not finite")
            elif kind == "probability" and ((x < 0) | (x > 1)).any():
                out.append(f"{name}: values outside [0, 1]")
            elif kind == "binary":
                if not np.isin(x, (0.0, 1.0)).all():
                    out.append(f"{name}: values other than 0 and 1")
                elif x.min() == x.max():
                    out.append(f"{name}: one outcome class only")
    if groups is None:
        if need_groups:
            out.append("groups: missing (no match identities)")
    else:
        gr = np.asarray(groups, object)
        if gr.shape != (n,):
            out.append(f"groups: {gr.shape} rows, {n} expected")
        elif any(x is None or str(x) in ("", "None", "nan") for x in gr):
            out.append("groups: rows without a match identity")
        elif expected_groups is not None:
            missing = sorted(set(map(str, expected_groups)) - set(map(str, gr)))
            if missing:
                out.append(f"groups: no rows from {missing}")
    return out
