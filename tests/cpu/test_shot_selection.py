"""The selection correction of the shot P: the factor, where the engine applies it (decision shot and rebound shot),
the fitted artifact, the fit on hand-built inputs, and the shot fit that must read P without it."""

import json
import math
from dataclasses import replace

import numpy as np
import pytest

from halo_sport import event_trees
from halo_sport import fit_shot_selection as fss
from halo_sport import fit_shots as fs
from halo_sport.kscev import (
    FITTED_CONSTANTS,
    GOAL_Y,
    PITCH_X,
    Engine,
    Option,
    Scene,
    Team,
    load_fitted_constants,
    normal_cdf,
    normal_quantile,
    selection_factor,
)

DISTANCES = np.linspace(0.0, 45.0, 91)


def _scene(d: float, side: float = 3.0) -> Scene:
    return Scene(
        Team.build([(PITCH_X - d, GOAL_Y + side), (PITCH_X - 40.0, 10.0)]),
        Team.build([(20.0, 60.0), (PITCH_X - 1.0, GOAL_Y)], gk=1),
        0,
    )


def test_the_fitted_correction_loads_from_the_artifact_with_its_provenance():
    fitted = json.loads(FITTED_CONSTANTS.read_text())
    params, prov = fitted["shot_selection"], fitted["shot_selection_provenance"]
    consts = load_fitted_constants()
    assert consts.shot_select_logit == tuple(params["shot_select_logit"])
    assert consts.shot_select_sigma == params["shot_select_sigma"] > 0
    assert set(prov["matches"]) <= set(fss.gd.CALIBRATION) and len(prov["matches"]) == 18
    assert prov["revision"] and set(prov["sha256"]["code"]) == set(fss.CODE)
    assert prov["kick_moments"] > prov["kick_shots"] > 0 and prov["sigma_shots"] >= 2


def test_the_fitted_factor_is_in_the_unit_interval_and_falls_with_distance():
    """The fitted shot share falls with distance (b < 0), so the factor does too; it never exceeds 1."""
    consts = load_fitted_constants()
    assert consts.shot_select_logit[1] < 0
    rho = np.array([selection_factor(d, consts.shot_select_logit, consts.shot_select_sigma) for d in DISTANCES])
    assert np.all(rho > 0) and np.all(rho <= 1)
    assert np.all(np.diff(rho) < 0)


@pytest.mark.parametrize("sigma", [0.2, 0.74, 1.5])
@pytest.mark.parametrize("logit", [(3.0, -0.2), (-1.0, 0.1), (0.0, 0.0)])
def test_the_factor_is_the_closed_form_and_follows_the_shot_share(logit, sigma):
    """``rho = q / Phi(sigma + Phi^-1(q))``; it rises with the share ``q``, so it moves with distance as ``q`` does."""
    rho = np.array([selection_factor(d, logit, sigma) for d in DISTANCES])
    q = 1 / (1 + np.exp(-(logit[0] + logit[1] * DISTANCES)))
    assert rho == pytest.approx(q / normal_cdf(sigma + normal_quantile(q)), rel=1e-9)
    assert np.all(rho > 0) and np.all(rho <= 1)
    assert np.all(np.sign(np.diff(rho)) == np.sign(logit[1]))


def test_the_factor_is_the_mean_quality_of_forced_over_taken_shots():
    """Simulated: the shot is taken when its unseen quality clears the share ``q``; a forced shot's mean ``e^eps``
    over the taken shots' mean is ``rho``."""
    rng = np.random.default_rng(0)
    sigma, d = 0.74, 22.0
    logit = (3.0, -0.2)
    q = 1 / (1 + math.exp(-(logit[0] + logit[1] * d)))
    eps = rng.normal(0.0, sigma, 2_000_000)
    taken = eps > np.quantile(eps, 1 - q)
    assert np.exp(eps).mean() / np.exp(eps[taken]).mean() == pytest.approx(selection_factor(d, logit, sigma), rel=0.01)


def test_no_sigma_is_no_correction_and_a_negative_sigma_fails():
    assert selection_factor(30.0, (3.0, -0.2), 0.0) == 1.0
    with pytest.raises(ValueError, match="shot_select_sigma"):
        selection_factor(30.0, (3.0, -0.2), -0.1)


def test_extreme_shares_keep_the_factor_finite():
    for logit in ((200.0, 0.0), (-200.0, 0.0)):
        rho = selection_factor(20.0, logit, 0.74)
        assert 0 < rho <= 1 and math.isfinite(rho)


@pytest.mark.parametrize("ball", ["shot:placed", "shot:power"])
def test_the_engine_scales_the_mapped_shot_p_and_keeps_the_modes_a_distribution(ball):
    """Corrected ``P`` is the mapped ``P`` times ``rho(d)``, ``d`` from the ball to the goal centre; ``P`` stays in
    [0, 1] and the failure modes take what is left, in their shares; a pass is untouched."""
    base = replace(load_fitted_constants(), **fs.TAKEN_SHOT)
    sel = replace(base, shot_select_logit=(3.29, -0.213), shot_select_sigma=0.66)
    for d in (6.0, 12.0, 20.0, 30.0):
        scene = _scene(d)
        raw = Engine(base).label_option(scene, Option(ball))
        got = Engine(sel).label_option(scene, Option(ball))
        rho = selection_factor(math.hypot(d, 3.0), sel.shot_select_logit, sel.shot_select_sigma)
        assert got.p == pytest.approx(raw.p * rho, rel=1e-9)
        assert 0.0 <= got.p <= 1.0
        assert sum(got.fail_modes.values()) == pytest.approx(1 - got.p, abs=1e-9)
        for k, v in raw.fail_modes.items():
            assert got.fail_modes[k] == pytest.approx(v * (1 - got.p) / (1 - raw.p), rel=1e-9, abs=1e-12)
        ground = Option("ground", (PITCH_X - 40.0, 10.0))
        assert Engine(sel).label_option(scene, ground).p == Engine(base).label_option(scene, ground).p


def test_the_rebound_shot_reads_the_corrected_p():
    base = replace(load_fitted_constants(), **fs.TAKEN_SHOT)
    sel = replace(base, shot_select_logit=(3.29, -0.213), shot_select_sigma=0.66)
    point = (PITCH_X - 14.0, GOAL_Y + 2.0)
    scene = _scene(30.0)
    raw = event_trees.rebound_shot_p(Engine(base), scene, point, 1.0, None)
    got = event_trees.rebound_shot_p(Engine(sel), scene, point, 1.0, None)
    assert raw > 0
    assert got == pytest.approx(raw * selection_factor(math.hypot(14.0, 2.0), sel.shot_select_logit, 0.66), rel=1e-9)


def test_the_shot_fit_and_check_read_p_without_the_correction(monkeypatch, tmp_path):
    """Real shots were chosen, so the shot map's fit and its check see the uncorrected ``P``."""
    seen = []
    monkeypatch.setattr(fs, "load_shots", lambda: fs.ShotSet([], [], {}))
    monkeypatch.setattr(fs, "counts", lambda data: {})
    monkeypatch.setattr(fs, "references", lambda data: {})
    monkeypatch.setattr(fs, "report", lambda label, consts, data, pool: seen.append(consts) or {})
    fs.main(["--workers", "1", "--out", str(tmp_path)])
    assert seen and all(c.shot_select_sigma == 0.0 for c in seen)
    assert fs.IDENTITY_MAP["shot_select_sigma"] == 0.0


def test_the_share_fit_recovers_a_planted_logit():
    rng = np.random.default_rng(1)
    d = rng.uniform(5, 35, 20_000)
    y = rng.random(len(d)) < 1 / (1 + np.exp(-(3.0 - 0.2 * d)))
    a, b = fss.fit_share_logit(d, y)
    assert a == pytest.approx(3.0, abs=0.15) and b == pytest.approx(-0.2, abs=0.01)


def test_sigma_reads_only_long_shots_with_xg_and_p():
    rows = [
        {"dist": 20.0, "xg": 0.05, "p": 0.05},
        {"dist": 25.0, "xg": 0.02, "p": 0.01},
        {"dist": 30.0, "xg": math.nan, "p": 0.01},
        {"dist": 10.0, "xg": 0.9, "p": 0.01},
        {"dist": 18.0, "xg": 0.03, "p": 0.0},
    ]
    sigma, n = fss.fit_sigma(rows)
    assert n == 2 and sigma == pytest.approx(np.std([0.0, math.log(2.0)], ddof=1))


def test_the_fit_refuses_a_match_outside_calibration():
    for bad in ("2006363", "2010085"):
        with pytest.raises(ValueError, match="calibration"):
            fss.require_calibration([*fss.gd.CALIBRATION[:2], bad])

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
