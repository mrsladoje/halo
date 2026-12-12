"""The non-LLM tabular specialist baseline (``halo_sport.eval.specialist``) on a tiny synthetic dataset: feature
shape, determinism, fit and predict, the argmax-EV choice, and the held-out seal (no fit on development or held-out
rows, no scoring of held-out items without the final-run flag). No tracking file and no corpus file is read."""

from __future__ import annotations

import json

import numpy as np
import pytest

from halo_sport.eval import sealed

pytest.importorskip("sklearn", reason="scikit-learn is not installed (it is in uv.lock)")
pytest.importorskip("scipy", reason="scipy is not installed (stats.auc needs it)")

from halo_sport.eval import specialist as sp  # noqa: E402

CAL = sealed.CALIBRATION[0]


def _prompt(you: tuple[float, float], mates: list, opps: list, options: list, offside: bool = True) -> str:
    """A compact-layout decision prompt (the ``decision.render_layout`` compact form ``parse_prompt`` reads)."""
    sport = "Sport: football (offside applies)" if offside else "Sport: football (no offside)"
    lines = [sport, "Pitch 105x68 m. You attack left to right. Coordinates in m, speeds in m/s.",
             "You have the ball and pass or shoot now. View direction 0 deg.", f"YOU {you[0]:.1f} {you[1]:.1f} +1.0 +0.0",
             "TEAMMATES", "id role x y vx vy pos_err vel_err age_s"]  # fmt: skip
    lines += [f"T{i} - {x:.1f} {y:.1f} +0.0 +0.0 0.0 0.0 0.0" for i, (x, y) in enumerate(mates, 1)]
    lines += ["OPPONENTS", "id role x y vx vy pos_err vel_err age_s"]
    lines += [f"O{i} - {x:.1f} {y:.1f} +0.0 +0.0 0.0 0.0 0.0" for i, (x, y) in enumerate(opps, 1)]
    lines += ["OPTIONS", "id target aim_x aim_y type dist_m"]
    for k, (target, aim, kind) in enumerate(options, 1):
        ax, ay = ("-", "-") if aim is None else (f"{aim[0]:.1f}", f"{aim[1]:.1f}")
        lines.append(f"{k} {target} {ax} {ay} {kind} 10.0")
    return "\n".join([*lines, "Choose the best option."])


def _row(rng: np.random.Generator, n: int, match: str = CAL) -> dict:
    you = (float(rng.uniform(30, 60)), float(rng.uniform(10, 58)))
    mates = [(float(rng.uniform(20, 95)), float(rng.uniform(3, 65))) for _ in range(4)]
    opps = [(float(rng.uniform(30, 100)), float(rng.uniform(3, 65))) for _ in range(5)]
    options = [(f"T{i}", m, "ground" if i % 2 else "driven") for i, m in enumerate(mates, 1)]
    truth = []
    for _, (x, y), _ in options:
        dist = float(np.hypot(x - you[0], y - you[1]))
        p = float(np.clip(1 - dist / 80, 0.05, 0.99))
        v, c = x / 50, 1 + (105 - x) / 30
        truth.append({"p": p, "v": v, "c": c, "ev": p * v - (1 - p) * c, "is_shot": False})
    return {"id": f"syn:{n}", "match": match, "prompt": _prompt(you, mates, opps, options), "truth": truth}


@pytest.fixture(scope="module")
def rows() -> list[dict]:
    rng = np.random.default_rng(7)
    return [_row(rng, n) for n in range(60)]


@pytest.fixture(scope="module")
def spec(rows) -> sp.Specialist:
    return sp.fit(rows)


def test_features_have_one_row_per_option_and_read_the_prompt():
    you = (40.0, 30.0)
    p = _prompt(you, [(60.0, 30.0), (50.0, 50.0)], [(50.0, 30.5), (61.0, 31.0)],
                [("T1", (60.0, 30.0), "ground"), ("goal", None, "shot:placed")], offside=False)  # fmt: skip
    x = sp.option_features(p)
    assert x.shape == (2, len(sp.FEATURES))
    f = {name: x[:, i] for i, name in enumerate(sp.FEATURES)}
    assert f["forward"].tolist() == pytest.approx([20.0, 65.0])  # a shot aims at the goal centre (105, 34)
    assert f["dist"][0] == pytest.approx(20.0)
    assert f["path_min_def_dist"][0] == pytest.approx(0.5)  # O1 sits 0.5 m off the straight path
    assert f["aim_defs_5m"][0] == 1.0 and f["aim_min_def_dist"][0] == pytest.approx(np.hypot(1.0, 1.0))
    assert f["ball_shot"].tolist() == [0.0, 1.0] and f["target_goal"].tolist() == [0.0, 1.0]
    assert f["offside"].tolist() == [0.0, 0.0] and f["n_options"].tolist() == [2.0, 2.0]


def test_fit_is_deterministic_and_survives_save_load(rows, spec, tmp_path):
    again = sp.fit(rows)
    for r in rows[:5]:
        a, b = spec.predict(r["prompt"]), again.predict(r["prompt"])
        for k in ("p", "v", "c", "ev"):
            np.testing.assert_array_equal(a[k], b[k])
    spec.save(tmp_path / "m.pkl")
    loaded = sp.Specialist.load(tmp_path / "m.pkl")
    np.testing.assert_array_equal(loaded.predict(rows[0]["prompt"])["ev"], spec.predict(rows[0]["prompt"])["ev"])
    assert spec.meta["hyperparams"]["random_state"] == 0 and spec.meta["n_options"] == 4 * len(rows)


def test_predictions_learn_the_signal_and_choose_argmax_ev(rows, spec):
    pv = [(spec.predict(r["prompt"])["p"], [t["p"] for t in r["truth"]]) for r in rows]
    hat, true = np.concatenate([a for a, _ in pv]), np.concatenate([b for _, b in pv])
    assert np.corrcoef(hat, true)[0, 1] > 0.8 and hat.min() >= 0 and hat.max() <= 1
    for r in rows[:10]:
        pr = spec.predict(r["prompt"])
        np.testing.assert_allclose(pr["ev"], pr["p"] * pr["v"] - (1 - pr["p"]) * pr["c"])
        assert spec.choose(r["prompt"]) == int(np.argmax(pr["ev"]))


@pytest.mark.parametrize("match", [sealed.DEVELOPMENT[0], sealed.HELD_OUT[0], "not-a-match"])
def test_fit_refuses_rows_outside_calibration(rows, match):
    bad = [*rows[:5], {**rows[5], "match": match}]
    with pytest.raises(sealed.SealedError):
        sp.fit(bad)
    with pytest.raises(sealed.SealedError):
        sp.oof_check(bad)


def test_score_m1_and_m2_on_calibration_items(rows, spec):
    m1 = sp.score_m1(spec, rows[:20])
    assert set(m1["metrics"]) == {"skill", "top1", "brier_p", "mae_v", "mae_c"}
    assert set(m1["per_item"]["skill"]) == {r["id"] for r in rows[:20]}
    s = m1["metrics"]["skill"]
    assert s["lo"] <= s["mean"] <= s["hi"] <= 1.0
    items = [{**r, "played_option": 1 + n % 4, "completed": n % 3 != 0, "shot_within_10s": n % 5 == 0}
             for n, r in enumerate(rows[:30])]  # fmt: skip
    m2 = sp.score_m2(spec, items)
    assert m2["n"] == 30 and 0 <= m2["brier_p"]["value"] <= 1 and 0 <= m2["auc_p"]["value"] <= 1
    with pytest.raises(ValueError, match="played option"):
        sp.score_m2(spec, [{**items[0], "played_option": 9}])


def test_held_out_items_are_sealed_without_the_final_run(rows, spec, monkeypatch, tmp_path):
    held = [{**r, "match": sealed.HELD_OUT[0], "played_option": 1, "completed": True, "shot_within_10s": False}
            for r in rows[:3]]  # fmt: skip
    monkeypatch.delenv(sealed.ENV_FLAG, raising=False)
    for score in (sp.score_m1, sp.score_m2):
        with pytest.raises(sealed.SealedError):
            score(spec, held)
        with pytest.raises(sealed.SealedError):  # the flag alone is not enough without HALO_FINAL_EVAL=1
            score(spec, held, final_sealed_run=True)
    path = tmp_path / "m1.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in held))
    with pytest.raises(sealed.SealedError):  # an item outside the allowed (development) list stops the read
        sp.read_jsonl(path, sealed.DEVELOPMENT)
    with pytest.raises(sealed.SealedError):
        sp.main(["score", "--model", str(tmp_path / "x.pkl"), "--m1", str(path), "--matches", "held_out",
                 "--out", str(tmp_path / "s.json")])  # fmt: skip

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
