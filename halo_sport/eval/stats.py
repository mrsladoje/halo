"""Shared statistics of the final evaluation (analysis_plan.md "Common statistics", PRD §5.1).

Paired bootstrap over items, B = 2,000, 95% percentile CI; the 3 sampling seeds (42, 43, 44) are averaged per item
before resampling. Holm correction within a test family. Every function is pure numpy and runs on the CPU.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence

import numpy as np

B = 2000
SEEDS = (42, 43, 44)
BOOT_SEED = 20261208


def option_skill(ev: Sequence[float]) -> np.ndarray:
    """SportD skill of every option: ``(EV - mean) / (max - mean)``; 1 for every option when all EVs are equal
    (SportD ``metrics.score_event``: ``span <= 1e-9`` scores 1.0)."""
    ev = np.asarray(ev, float)
    den = ev.max() - ev.mean()
    return np.ones_like(ev) if den <= 1e-9 else (ev - ev.mean()) / den


def skill_of(choice_index: int | None, ev: Sequence[float]) -> float:
    """Skill of a 0-based choice; an invalid answer (``None`` or out of range) takes the worst option (SportD rule)."""
    s = option_skill(ev)
    if choice_index is None or not 0 <= choice_index < len(s):
        return float(s.min())
    return float(s[choice_index])


def top1_of(choice_index: int | None, ev: Sequence[float]) -> float:
    ev = np.asarray(ev, float)
    if choice_index is None or not 0 <= choice_index < len(ev):
        return 0.0
    return float(ev[choice_index] >= ev.max() - 1e-12)


def nanmean(x) -> float:
    a = np.asarray(list(x), float)
    a = a[np.isfinite(a)]
    return float(a.mean()) if len(a) else float("nan")


def seed_mean(per_seed: Mapping[int, Mapping[str, float]]) -> dict[str, float]:
    """``{item: value}`` averaged over seeds, per item, ignoring NaN (an item with no finite value is NaN)."""
    items = sorted({k for d in per_seed.values() for k in d})
    return {k: nanmean(d.get(k, float("nan")) for d in per_seed.values()) for k in items}


def boot_ci(values: Sequence[float], b: int = B, seed: int = BOOT_SEED,
            stat: Callable[[np.ndarray], float] | None = None) -> tuple[float, float, float]:  # fmt: skip
    """``(estimate, lo, hi)``: the mean (or ``stat``) of the finite values and its 95% percentile bootstrap CI."""
    v = np.asarray(list(values), float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return (float("nan"),) * 3
    f = stat or (lambda a: float(a.mean()))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), (b, len(v)))
    boots = np.array([f(v[i]) for i in idx]) if stat else v[idx].mean(axis=1)
    return float(f(v)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def paired_diff(a: Mapping[str, float], b: Mapping[str, float], n_boot: int = B, seed: int = BOOT_SEED) -> dict:
    """Paired bootstrap of ``mean(a - b)`` over the items both have (finite): estimate, 95% CI, two-sided bootstrap
    p-value (twice the smaller tail share of the centred differences, floored at 1/B) and n."""
    keys = sorted(k for k in a if k in b and math.isfinite(a[k]) and math.isfinite(b[k]))
    if not keys:
        return {"diff": float("nan"), "lo": float("nan"), "hi": float("nan"), "p": float("nan"), "n": 0}
    d = np.array([a[k] - b[k] for k in keys])
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(axis=1)
    est = float(d.mean())
    tail = min(np.mean(boots <= 0), np.mean(boots >= 0))
    p = float(min(1.0, max(2 * tail, 1 / n_boot)))
    return {"diff": est, "lo": float(np.percentile(boots, 2.5)), "hi": float(np.percentile(boots, 97.5)), "p": p,
            "n": len(keys)}  # fmt: skip


def holm(pvalues: Mapping[str, float]) -> dict[str, float]:
    """Holm-adjusted p-values within one family (NaN stays NaN)."""
    finite = sorted(((p, k) for k, p in pvalues.items() if math.isfinite(p)))
    m = len(finite)
    out = {k: float("nan") for k in pvalues}
    running = 0.0
    for i, (p, k) in enumerate(finite):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def rankdata(x: Sequence[float]) -> np.ndarray:
    """Ranks from 1 with ties at their average rank (``scipy.stats.rankdata``; numpy only, so the vLLM image and the
    engine venv import this module)."""
    a = np.asarray(x, float)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a))
    ranks[order] = np.arange(1, len(a) + 1)
    _, inv, counts = np.unique(a, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks)
    return sums[inv] / counts[inv]


def brier(p: Sequence[float], y: Sequence[float]) -> float:
    p, y = np.asarray(p, float), np.asarray(y, float)
    return float(np.mean((p - y) ** 2)) if len(p) else float("nan")


def auc(score: Sequence[float], y: Sequence[float]) -> float:
    """ROC AUC by the rank-sum formula (ties count half); NaN when one class is empty."""
    s, y = np.asarray(score, float), np.asarray(y, bool)
    pos, neg = int(y.sum()), int((~y).sum())
    if pos == 0 or neg == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - pos * (pos + 1) / 2) / (pos * neg))


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    """Spearman rho; NaN with fewer than 3 points or a constant side (SportD ``corr_check.per_event_mean``)."""
    x, y = list(x), list(y)
    if len(x) < 3 or len(set(x)) < 2 or len(set(y)) < 2:
        return float("nan")
    return pearson(rankdata(x), rankdata(y))


def pearson(x: Sequence[float], y: Sequence[float]) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, mid - half), min(1.0, mid + half)


def fmt_ci(t: Sequence[float], signed: bool = True) -> str:
    est, lo, hi = t[:3]
    if not math.isfinite(est):
        return "n/a"
    f = "{:+.3f}" if signed else "{:.3f}"
    return f"{f.format(est)} [{f.format(lo)}, {f.format(hi)}]"
