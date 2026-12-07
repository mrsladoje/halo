"""Realism classifier of Gate 1a check 6 (PRD §6.1): offline, outside the Halo environment (needs scikit-learn).

    python halo_sport/realism_probe.py <realism_features_*.npz> [--out realism_<future>.json]

A gradient-boosted classifier tells real arrival frames (label 1) from predicted ones (label 0) on shape features,
with 5-fold cross-validation grouped by match. Writes the out-of-fold scores; ``gate1a_movement 6`` decides the bar.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

FOLDS = 5


def out_of_fold(x: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int = 0) -> tuple[np.ndarray, list[float]]:
    """Out-of-fold scores over ``FOLDS`` folds grouped by ``groups`` (fewer when there are fewer groups)."""
    folds = min(FOLDS, len(np.unique(groups)))
    if folds < 2:
        raise ValueError(f"{len(np.unique(groups))} fold group: cross-validation needs at least 2")
    oof = np.zeros(len(y))
    fold_aucs = []
    # One OpenMP thread: on tables this small, the thread pool is about 40 times slower than one thread.
    with threadpool_limits(1):
        for train, test in GroupKFold(folds).split(x, y, groups):
            model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=seed)
            model.fit(x[train], y[train])
            oof[test] = model.predict_proba(x[test])[:, 1]
            fold_aucs.append(float(roc_auc_score(y[test], oof[test])))
    return oof, fold_aucs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("features", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    with np.load(args.features, allow_pickle=False) as z:
        x, y, groups, future = z["x"], z["y"], z["groups"], str(z["future"])
    oof, fold_aucs = out_of_fold(x, y, groups)
    out = args.out or args.features.with_name(f"realism_{future.replace(':', '_')}.json")
    out.write_text(json.dumps({"future": future, "oof": oof.tolist(), "y": y.tolist(), "fold_aucs": fold_aucs}) + "\n")
    sys.stdout.write(
        f"{future}: pooled AUC {roc_auc_score(y, oof):.3f}, folds {np.round(fold_aucs, 3).tolist()} -> {out}\n"
    )


if __name__ == "__main__":
    main()
