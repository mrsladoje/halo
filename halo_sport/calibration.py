"""Calibration fits and the Gate 1a physics check (PRD §6.1, §8).

Gate 1a: on every pass in the 3 development matches, the engine's ``P`` for the played pass must beat a logistic
``xPass`` (distance, angle, nearest-defender distance; fitted on the calibration matches) on AUC and Brier.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from halo_sport.kscev import Engine, Option, Scene
from halo_sport.tracking_data import RealPass, Tracking, scene_at

# The played pass is labelled with the better of the two ball types that fit what the data says about its height.
GROUND_TYPES = ("ground", "driven")
HIGH_TYPES = ("lofted:chip", "lofted:long")


# --------------------------------------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------------------------------------


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def auc(p: np.ndarray, y: np.ndarray) -> float:
    """Area under the ROC curve by the rank-sum formula, with average ranks for ties."""
    p = np.asarray(p, float)
    y = np.asarray(y, bool)
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p))
    sorted_p = p[order]
    i = 0
    while i < len(p):
        j = i
        while j + 1 < len(p) and sorted_p[j + 1] == sorted_p[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def log_loss(p: np.ndarray, y: np.ndarray, eps: float = 1e-4) -> float:
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def reliability(p: np.ndarray, y: np.ndarray, bins: int = 10) -> list[tuple[float, float, float, int]]:
    """Per bin of predicted ``P`` (equal width): bin centre, mean prediction, real completion rate, count."""
    p = np.asarray(p, float)
    y = np.asarray(y, float)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    out = []
    for b in range(bins):
        m = idx == b
        if m.any():
            out.append(((b + 0.5) / bins, float(p[m].mean()), float(y[m].mean()), int(m.sum())))
    return out


# --------------------------------------------------------------------------------------------------------------------
# Logistic xPass
# --------------------------------------------------------------------------------------------------------------------


def xpass_features(track: Tracking, rp: RealPass, played: bool = False) -> np.ndarray:
    """Distance, angle (cosine and absolute sine of the pass direction against the attacking direction), and the
    nearest-defender distance to the aim, all at the release; ``played`` picks ``played_aim`` over ``aim``."""
    sm = scene_at(track, rp.frame, rp.passer, rp.attack_sign)
    scene = sm.scene
    origin = scene.ball
    aim = np.array(rp.played_aim if played else rp.aim)
    delta = aim - origin
    dist = float(np.hypot(*delta))
    cos = delta[0] / max(dist, 1e-6)
    sin = abs(delta[1]) / max(dist, 1e-6)
    nearest = float(np.min(np.linalg.norm(scene.defenders.pos - aim, axis=1)))
    return np.array([dist, cos, sin, nearest])


@dataclass(frozen=True)
class Logistic:
    """Logistic regression on standardized features."""

    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray

    def predict(self, x: np.ndarray) -> np.ndarray:
        z = (np.atleast_2d(x) - self.mean) / self.scale
        return 1 / (1 + np.exp(-(z @ self.coef[1:] + self.coef[0])))


def fit_logistic(x: np.ndarray, y: np.ndarray, l2: float = 1e-3, iters: int = 50) -> Logistic:
    """Newton's method (IRLS) with a small ridge penalty on the slopes."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    mean, scale = x.mean(axis=0), x.std(axis=0) + 1e-9
    z = np.column_stack([np.ones(len(x)), (x - mean) / scale])
    w = np.zeros(z.shape[1])
    penalty = np.full(z.shape[1], l2 * len(x))
    penalty[0] = 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(z @ w)))
        grad = z.T @ (p - y) + penalty * w
        hess = (z * (p * (1 - p))[:, None]).T @ z + np.diag(penalty)
        step = np.linalg.solve(hess, grad)
        w -= step
        if np.abs(step).max() < 1e-10:
            break
    return Logistic(mean, scale, w)


# --------------------------------------------------------------------------------------------------------------------
# Engine on real passes
# --------------------------------------------------------------------------------------------------------------------


def engine_pass_p(
    engine: Engine, track: Tracking, rp: RealPass, kinematics: dict[str, tuple[float, float, float]] | None = None
) -> float:
    """The engine's ``P`` for the played pass (``played_aim``) with the best ball type that fits its height.

    When no ball type of that height can reach the aim (a long pass the event file does not mark as high), the other
    height's types are used.
    """
    sm = scene_at(track, rp.frame, rp.passer, rp.attack_sign, engine.consts, kinematics)
    return scene_pass_p(engine, sm.scene, rp)


def scene_pass_p(engine: Engine, scene: Scene, rp: RealPass) -> float:
    """``engine_pass_p`` on a given scene of the release (the frame, or a scene with moved players)."""
    for types in (HIGH_TYPES, GROUND_TYPES) if rp.high else (GROUND_TYPES, HIGH_TYPES):
        labels = [lab for lab in engine.label(scene, [Option(t, rp.played_aim) for t in types]) if lab.feasible]
        if labels:
            return max(lab.p for lab in labels)
    return 0.0


def usable(track: Tracking, rp: RealPass) -> bool:
    """The passer and target are on the pitch at the release and the aim lies on the pitch."""
    f = rp.frame
    if f >= len(track.pos) or track.period[f] == 0:
        return False
    if np.isnan(track.pos[f, rp.passer, 0]) or np.isnan(track.pos[f, rp.target, 0]):
        return False
    x, y = rp.aim
    return 0.0 <= x <= 105.0 and 0.0 <= y <= 68.0


@dataclass(frozen=True)
class GateResult:
    n: int
    completion_rate: float
    engine_auc: float
    engine_brier: float
    xpass_auc: float
    xpass_brier: float

    @property
    def passed(self) -> bool:
        return self.engine_auc > self.xpass_auc and self.engine_brier < self.xpass_brier


def gate_1a(engine_p: Sequence[float], xpass_p: Sequence[float], y: Sequence[bool]) -> GateResult:
    e, x, t = (np.asarray(a, float) for a in (engine_p, xpass_p, y))
    return GateResult(len(t), float(t.mean()), auc(e, t), brier(e, t), auc(x, t), brier(x, t))


def _beta_features(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    return np.column_stack([np.log(p), -np.log1p(-p)])


def fit_beta_map(p: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Beta calibration ``(a, b, c)``: ``P' = sigmoid(c + a ln p - b ln(1 - p))``, a monotone map when a, b > 0."""
    fit = fit_logistic(_beta_features(p), y, l2=0.0)
    a, b = fit.coef[1:] / fit.scale
    c = fit.coef[0] - float(np.dot(fit.coef[1:], fit.mean / fit.scale))
    return float(a), float(b), float(c)


def apply_beta_map(p: np.ndarray, mapping: tuple[float, float, float]) -> np.ndarray:
    a, b, c = mapping
    z = _beta_features(p) @ np.array([a, b]) + c
    out = 1 / (1 + np.exp(-z))
    p = np.asarray(p, float)
    return np.where(p <= 0, 0.0, np.where(p >= 1, 1.0, out))


def match_folds(groups) -> np.ndarray:
    """Fold 0 or 1 per row: the sorted distinct ``groups`` (match ids) alternate between the folds, so no match is on
    both sides. Raises when there are fewer than two groups."""
    groups = np.asarray(groups)
    names = np.unique(groups)
    if len(names) < 2:
        raise ValueError(f"two folds by match need at least two matches, got {len(names)}")
    return np.searchsorted(names, groups) % 2


def two_fold(fit, predict, x: np.ndarray, y: np.ndarray, groups) -> np.ndarray:
    """Out-of-fold predictions ``predict(x, fit(x, y))`` over two folds by match (``match_folds``)."""
    fold = match_folds(groups)
    out = np.zeros(len(y))
    for k in (0, 1):
        out[fold == k] = predict(x[fold == k], fit(x[fold != k], y[fold != k]))
    return out


def logistic_recalibration(p: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Slope and intercept of ``logit(y) ~ a + b logit(p)``: slope below 1 means the engine is too sure."""
    eps = 1e-4
    lp = np.log(np.clip(p, eps, 1 - eps) / (1 - np.clip(p, eps, 1 - eps)))
    fit = fit_logistic(lp[:, None], y, l2=0.0)
    b = fit.coef[1] / fit.scale[0]
    a = fit.coef[0] - b * fit.mean[0]
    return float(b), float(a)


def nan_safe(x: float) -> float:
    return x if math.isfinite(x) else float("nan")
