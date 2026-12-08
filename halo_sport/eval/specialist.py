"""The non-LLM tabular specialist baseline (PRD §5.2 item 12, §6.5, §6.6 "Residual probe"; analysis_plan.md P2).

Three scikit-learn ``HistGradientBoostingRegressor`` models predict the engine's ``P``, ``V`` and ``C`` of every
option from what the prompt prints (``tag_verifier.parse_prompt``), never from the answer key or a tracking file.
The specialist picks ``argmax EV`` with ``EV = P V - (1 - P) C`` (``P`` clipped to [0, 1]).

Features of one option (``FEATURES``): the residual-probe set of §6.6 (pass distance, angle, forward distance, ball
type, target kind, xT at the aim point, the nearest defender's distance to the straight ball path, defenders within
5 m of the aim point), a few more option facts (aim x/y, nearest defender to the aim, defenders within 2 m of the
path) and scene facts (passer x/y and speed, offside rule on/off from the sport line, hidden speeds, option count,
opponents goal-side of the passer). A shot aims at the goal centre (105, 34). A hidden speed ("?") reads as 0.

The models are fitted on calibration-match rows only: ``fit`` refuses any row whose ``match`` is not in
``sealed.CALIBRATION`` (so development and held-out rows never enter a fit). ``score_m1``/``score_m2`` call
``sealed.check_matches`` on the match list of their items, so held-out items need the final-run flag and
``HALO_FINAL_EVAL=1``.

M1 metrics, per item then averaged over items, each with a 95% bootstrap CI (``stats.boot_ci``):
- ``skill``: SportD skill of the chosen option, ``(EV - mean EV) / (max EV - mean EV)`` (``stats.skill_of``);
- ``top1``: 1 when the chosen option has the highest true EV;
- ``brier_p``: mean over the item's options of ``(p_hat - P)^2`` (P is the engine's completion chance);
- ``mae_v``, ``mae_c``: mean over the item's options of ``|v_hat - V|`` and ``|c_hat - C|``.
Per-item values are returned keyed by item id for ``stats.paired_diff`` against the LLM.

M2 (real passes): ``p_hat`` of the played option vs real completion (Brier, AUC) and ``v_hat`` of the played option
vs a real shot within 10 s (AUC), bootstrap CIs over passes.

CLI::

    python -m halo_sport.eval.specialist fit --rows ROWS.jsonl --out model.pkl
    python -m halo_sport.eval.specialist score --model model.pkl --m1 m1.jsonl [--m2 m2.jsonl] \\
        --matches development --out summary.json
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from halo_sport import tag_verifier
from halo_sport.eval import sealed, stats
from halo_sport.kscev import GOAL_Y, PITCH_X, fitted_xt_grid, xt_at

GOAL = (PITCH_X, GOAL_Y)
BALL_KINDS = ("ground", "driven", "lofted", "curved", "shot")
TARGET_KINDS = ("mate", "ahead", "space", "goal")
HYPERPARAMS = {
    "loss": "squared_error",
    "learning_rate": 0.05,
    "max_iter": 300,
    "max_leaf_nodes": 31,
    "min_samples_leaf": 20,
    "l2_regularization": 1.0,
    "early_stopping": False,
    "random_state": 0,
}
TARGETS = ("p", "v", "c")
# OpenMP threads per fit/predict: on a shared, oversubscribed CPU the OpenMP barriers of HistGradientBoosting stall
# (seen at load 60 on 16 cores); one thread is fast enough here (a few seconds per model) and gives the same model.
THREADS = 1
FOLDS = 5
FEATURES = (
    "dist", "angle_deg", "abs_angle_deg", "forward", "aim_x", "aim_y", "xt_aim", "xt_gain",
    "path_min_def_dist", "path_defs_2m", "aim_min_def_dist", "aim_defs_5m",
    *(f"ball_{b}" for b in BALL_KINDS), *(f"target_{t}" for t in TARGET_KINDS),
    "you_x", "you_y", "you_speed", "offside", "speeds_hidden", "n_options", "defs_goal_side",
)  # fmt: skip


@lru_cache(maxsize=1)
def _grid() -> np.ndarray:
    return fitted_xt_grid()


def _seg_dist(points: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance of each point to the segment ``a``-``b``."""
    d = b - a
    den = float(d @ d)
    t = np.zeros(len(points)) if den < 1e-12 else np.clip((points - a) @ d / den, 0.0, 1.0)
    return np.hypot(*(points - (a + t[:, None] * d)).T)


def option_features(prompt: str) -> np.ndarray:
    """``(options, len(FEATURES))`` features of one prompt, from its printed text only."""
    shown = tag_verifier.parse_prompt(prompt)
    k = len(shown.options)
    you = np.array([shown.you.x, shown.you.y])
    opp = np.array([[q.x, q.y] for n, q in shown.players.items() if n.startswith("O")], float).reshape(-1, 2)
    grid = _grid()
    xt_you = float(xt_at(grid, *you))
    words = list(shown.targets) or [""] * k
    scene = [you[0], you[1], math.hypot(shown.you.vx, shown.you.vy), float(shown.offside),
             float(shown.speeds_hidden), float(k), float(np.sum(opp[:, 0] > you[0])) if len(opp) else 0.0]  # fmt: skip
    rows = []
    for o, w in zip(shown.options, words, strict=True):
        shot = o.ball_type.startswith("shot")
        aim = np.array(GOAL if shot or o.aim is None else o.aim, float)
        dx, dy = aim - you
        ang = math.degrees(math.atan2(dy, dx))
        xt = float(xt_at(grid, *aim))
        if len(opp):
            path = _seg_dist(opp, you, aim)
            at_aim = np.hypot(*(opp - aim).T)
            defs = [path.min(), float(np.sum(path < 2.0)), at_aim.min(), float(np.sum(at_aim < 5.0))]
        else:
            defs = [50.0, 0.0, 50.0, 0.0]
        ball = [float(o.ball_type.startswith(b)) for b in BALL_KINDS]
        kind = [float(w.startswith("T")), float(w.startswith("ahead:")), float(w.startswith("space:")),
                float(w == "goal" or shot)]  # fmt: skip
        rows.append([math.hypot(dx, dy), ang, abs(ang), dx, aim[0], aim[1], xt, xt - xt_you, *defs, *ball, *kind,
                     *scene])  # fmt: skip
    return np.asarray(rows, float)


def _model() -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(**HYPERPARAMS)


@dataclass
class Specialist:
    models: dict[str, HistGradientBoostingRegressor]
    meta: dict = field(default_factory=dict)

    def predict(self, prompt: str) -> dict[str, np.ndarray]:
        """Per option ``p`` (clipped to [0, 1]), ``v``, ``c`` and ``ev = p v - (1 - p) c``."""
        x = option_features(prompt)
        with threadpool_limits(THREADS):
            p = np.clip(self.models["p"].predict(x), 0.0, 1.0)
            v = self.models["v"].predict(x)
            c = self.models["c"].predict(x)
        return {"p": p, "v": v, "c": c, "ev": p * v - (1 - p) * c}

    def choose(self, prompt: str) -> int:
        """0-based option of the highest predicted EV (ties to the first listed)."""
        return int(np.argmax(self.predict(prompt)["ev"]))

    def save(self, path: Path | str) -> None:
        Path(path).write_bytes(pickle.dumps(self))

    @staticmethod
    def load(path: Path | str) -> Specialist:
        obj = pickle.loads(Path(path).read_bytes())  # noqa: S301 - our own fitted model file
        if not isinstance(obj, Specialist):
            raise TypeError(f"{path} is not a Specialist")
        return obj


def check_fit_rows(rows: Sequence[dict]) -> None:
    """``SealedError`` when a row is not from a calibration match (development and held-out rows never fit)."""
    bad = sorted({str(r.get("match")) for r in rows} - set(sealed.CALIBRATION))
    if bad:
        raise sealed.SealedError(f"fit rows must come from calibration matches only; refused matches {bad}")


def _design(rows: Sequence[dict]) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
    xs, ys, row_of = [], {t: [] for t in TARGETS}, []
    for i, r in enumerate(rows):
        x = option_features(r["prompt"])
        if len(x) != len(r["truth"]):
            raise ValueError(f"row {r.get('id')}: {len(x)} prompt options, {len(r['truth'])} answer-key options")
        xs.append(x)
        row_of += [i] * len(x)
        for t in TARGETS:
            ys[t] += [o[t] for o in r["truth"]]
    return np.concatenate(xs), {t: np.asarray(v, float) for t, v in ys.items()}, np.asarray(row_of)


def fit(rows: Sequence[dict]) -> Specialist:
    """The three regressors fitted on every option of ``rows`` (calibration matches only)."""
    check_fit_rows(rows)
    t0 = time.time()
    x, y, _ = _design(rows)
    with threadpool_limits(THREADS):
        models = {t: _model().fit(x, y[t]) for t in TARGETS}
    meta = {"hyperparams": dict(HYPERPARAMS), "threads": THREADS, "features": list(FEATURES), "n_rows": len(rows), "n_options": len(x),
            "matches": sorted({str(r["match"]) for r in rows}), "fit_seconds": round(time.time() - t0, 2)}  # fmt: skip
    return Specialist(models, meta)


def oof_check(rows: Sequence[dict], folds: int = FOLDS) -> dict:
    """Out-of-fold sanity numbers on calibration rows, folds grouped by match (each match in one fold, matches
    dealt round-robin in sorted order): per-option MAE of P, V, C, and the item mean skill and top-1 of argmax EV."""
    check_fit_rows(rows)
    x, y, row_of = _design(rows)
    matches = sorted({str(r["match"]) for r in rows})
    fold_of = {m: i % folds for i, m in enumerate(matches)}
    opt_fold = np.array([fold_of[str(rows[i]["match"])] for i in row_of])
    pred = {t: np.full(len(x), np.nan) for t in TARGETS}
    for f in range(folds):
        tr, te = opt_fold != f, opt_fold == f
        if not tr.any() or not te.any():
            continue
        with threadpool_limits(THREADS):
            for t in TARGETS:
                pred[t][te] = _model().fit(x[tr], y[t][tr]).predict(x[te])
    pred["p"] = np.clip(pred["p"], 0.0, 1.0)
    ev_hat = pred["p"] * pred["v"] - (1 - pred["p"]) * pred["c"]
    skill, top1 = [], []
    for i, r in enumerate(rows):
        ev = [o["ev"] for o in r["truth"]]
        j = int(np.argmax(ev_hat[row_of == i]))
        skill.append(stats.skill_of(j, ev))
        top1.append(stats.top1_of(j, ev))
    out = {f"mae_{t}": float(np.mean(np.abs(pred[t] - y[t]))) for t in TARGETS}
    out.update(brier_p_option=float(np.mean((pred["p"] - y["p"]) ** 2)), skill=float(np.mean(skill)),
               top1=float(np.mean(top1)), folds=folds, n_rows=len(rows), n_options=len(x))  # fmt: skip
    return out


def _item_matches(items: Iterable[dict]) -> list[str]:
    return sorted({str(it["match"]) for it in items})


def _ci(values: Sequence[float]) -> dict:
    est, lo, hi = stats.boot_ci(values)
    return {"mean": est, "lo": lo, "hi": hi}


def score_m1(spec: Specialist, items: Sequence[dict], final_sealed_run: bool = False) -> dict:
    """M1 metrics of the specialist on decision items (``prompt``, ``truth``, ``match``, ``id``)."""
    sealed.check_matches(_item_matches(items), final_sealed_run)
    per: dict[str, dict[str, float]] = {m: {} for m in ("skill", "top1", "brier_p", "mae_v", "mae_c")}
    choices = {}
    for n, it in enumerate(items):
        key = str(it.get("id", n))
        pr = spec.predict(it["prompt"])
        tr = {t: np.array([o[t] for o in it["truth"]], float) for t in ("p", "v", "c", "ev")}
        if len(pr["p"]) != len(tr["p"]):
            raise ValueError(f"item {key}: {len(pr['p'])} prompt options, {len(tr['p'])} answer-key options")
        j = int(np.argmax(pr["ev"]))
        choices[key] = j + 1
        per["skill"][key] = stats.skill_of(j, tr["ev"])
        per["top1"][key] = stats.top1_of(j, tr["ev"])
        per["brier_p"][key] = float(np.mean((pr["p"] - tr["p"]) ** 2))
        per["mae_v"][key] = float(np.mean(np.abs(pr["v"] - tr["v"])))
        per["mae_c"][key] = float(np.mean(np.abs(pr["c"] - tr["c"])))
    return {"n": len(items), "matches": _item_matches(items),
            "metrics": {m: _ci(list(v.values())) for m, v in per.items()},
            "per_item": per, "choice": choices,
            "definitions": {"brier_p": "per item: mean over options of (p_hat - P)^2; then mean over items",
                            "mae_v": "per item: mean over options of |v_hat - V|; then mean over items",
                            "mae_c": "per item: mean over options of |c_hat - C|; then mean over items",
                            "skill": "SportD (EV_choice - mean EV) / (max EV - mean EV) of argmax predicted EV"}}  # fmt: skip


def _boot_pairs(score: np.ndarray, y: np.ndarray, metric) -> dict:
    """Metric of ``(score, y)`` and its 95% bootstrap CI over passes (``stats.boot_ci`` on the pass indices)."""
    idx = np.arange(len(score), dtype=float)
    est, lo, hi = stats.boot_ci(idx, stat=lambda a: metric(score[a.astype(int)], y[a.astype(int)]))
    return {"value": est, "lo": lo, "hi": hi}


def score_m2(spec: Specialist, items: Sequence[dict], final_sealed_run: bool = False) -> dict:
    """M2 metrics on real-pass items (``prompt``, ``played_option`` 1-based, ``completed``, ``shot_within_10s``)."""
    sealed.check_matches(_item_matches(items), final_sealed_run)
    p_play, v_play, done, shot, keys = [], [], [], [], []
    for n, it in enumerate(items):
        pr = spec.predict(it["prompt"])
        j = int(it["played_option"]) - 1
        if not 0 <= j < len(pr["p"]):
            raise ValueError(f"item {it.get('id', n)}: played option {j + 1} outside 1..{len(pr['p'])}")
        keys.append(str(it.get("id", n)))
        p_play.append(float(pr["p"][j]))
        v_play.append(float(pr["v"][j]))
        done.append(float(bool(it["completed"])))
        shot.append(float(bool(it["shot_within_10s"])))
    p_play, v_play, done, shot = (np.asarray(a, float) for a in (p_play, v_play, done, shot))
    return {"n": len(items), "matches": _item_matches(items),
            "completion_rate": float(done.mean()) if len(done) else float("nan"),
            "shot_rate": float(shot.mean()) if len(shot) else float("nan"),
            "brier_p": _boot_pairs(p_play, done, stats.brier),
            "auc_p": _boot_pairs(p_play, done, stats.auc),
            "auc_v": _boot_pairs(v_play, shot, stats.auc),
            "per_item": {"sq_err_p": {k: float((p - d) ** 2) for k, p, d in zip(keys, p_play, done, strict=True)},
                         "p_hat": dict(zip(keys, p_play.tolist(), strict=True)),
                         "v_hat": dict(zip(keys, v_play.tolist(), strict=True))}}  # fmt: skip


def read_jsonl(path: Path | str, allowed: Sequence[str] | None = None) -> list[dict]:
    """Rows of a JSON-lines file; with ``allowed``, ``SealedError`` at the first row whose match is not in it (the row
    is dropped before anything else reads it)."""
    out = []
    ok = None if allowed is None else set(map(str, allowed))
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if ok is not None and str(row.get("match")) not in ok:
            raise sealed.SealedError(f"{path}: item match {row.get('match')!r} is not in the allowed match list")
        out.append(row)
    return out


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Non-LLM tabular specialist baseline (PRD §5.2 item 12)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit", help="fit on calibration rows")
    f.add_argument("--rows", type=Path, required=True)
    f.add_argument("--out", type=Path, required=True)
    f.add_argument("--oof", action="store_true", help="also report 5-fold grouped-by-match out-of-fold numbers")
    s = sub.add_parser("score", help="score M1 and/or M2 items")
    s.add_argument("--model", type=Path, required=True)
    s.add_argument("--m1", type=Path)
    s.add_argument("--m2", type=Path)
    s.add_argument("--out", type=Path, required=True)
    sealed.add_args(s)
    args = ap.parse_args(argv)
    if args.cmd == "fit":
        rows = read_jsonl(args.rows, sealed.CALIBRATION)
        spec = fit(rows)
        if args.oof:
            spec.meta["oof"] = oof_check(rows)
        spec.save(args.out)
        sys.stdout.write(json.dumps(spec.meta, indent=1) + "\n")
        return
    allowed = sealed.matches_from_args(args)
    spec = Specialist.load(args.model)
    summary: dict = {"model_meta": spec.meta, "allowed_matches": list(allowed)}
    if args.m1:
        summary["m1"] = score_m1(spec, read_jsonl(args.m1, allowed), args.final_sealed_run)
    if args.m2:
        summary["m2"] = score_m2(spec, read_jsonl(args.m2, allowed), args.final_sealed_run)
    args.out.write_text(json.dumps(summary, indent=1) + "\n")
    brief = {
        "m1": summary.get("m1", {}).get("metrics"),
        "m2": {k: summary["m2"][k] for k in ("n", "brier_p", "auc_p", "auc_v")} if "m2" in summary else None,
    }
    sys.stdout.write(json.dumps(brief, indent=1) + "\n")


if __name__ == "__main__":
    # Run through the importable module, so a saved model pickles ``halo_sport.eval.specialist.Specialist``, not
    # ``__main__.Specialist`` (which no other process could load).
    from halo_sport.eval import specialist  # noqa: PLC0415

    specialist.main()
