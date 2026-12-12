"""The keeper prior of the answer key (``fit_keeper_prior``): coordinates, fit, and the committed fit."""

import json
import math

import numpy as np
import pytest

from halo_sport import fit_keeper_prior as kp
from halo_sport import tracking_data as td


def _mirror(xy):
    out = np.array(xy, float)
    out[..., 1] = 68.0 - out[..., 1]
    return out


def test_coordinates_and_density_are_mirror_symmetric_and_continuous_on_the_centre_line():
    rng = np.random.default_rng(0)
    ball = np.column_stack([rng.uniform(40, 104, 200), rng.uniform(1, 67, 200)])
    keeper = np.column_stack([rng.uniform(95, 105, 200), rng.uniform(25, 43, 200)])
    np.testing.assert_allclose(kp.keeper_coords(ball, keeper), kp.keeper_coords(_mirror(ball), _mirror(keeper)))
    # A keeper on the ball-goal line has lateral offset 0; ``along`` is his distance from the goal centre along it.
    b = np.array([85.0, 14.0])
    u = (b - kp.GOAL) / np.hypot(*(b - kp.GOAL))
    np.testing.assert_allclose(kp.keeper_coords(b, np.array(kp.GOAL) + 3 * u), [3.0, 0.0], atol=1e-12)
    w = rng.normal(0, 0.3, (5, 7))
    k = np.array([101.0, 35.0])
    np.testing.assert_allclose(kp.log_density(w, 4.0, ball, kp.keeper_coords(ball, keeper)),
                               kp.log_density(w, 4.0, _mirror(ball), kp.keeper_coords(_mirror(ball), _mirror(keeper))),
                               atol=1e-12)  # fmt: skip
    below = kp.log_density(w, 4.0, np.array([80.0, 34.0 - 1e-7]), kp.keeper_coords(np.array([80.0, 34.0 - 1e-7]), k))
    above = kp.log_density(w, 4.0, np.array([80.0, 34.0 + 1e-7]), kp.keeper_coords(np.array([80.0, 34.0 + 1e-7]), k))
    assert below == pytest.approx(above, abs=1e-5)


def test_the_density_integrates_to_one():
    w = np.zeros((5, 7))
    w[0, 0], w[2, 0], w[3, 0], w[4, 0] = 3.0, math.log(1.2), math.log(0.6), 1.0
    ball = np.array([88.0, 20.0])
    t = np.linspace(-30, 30, 1201)
    grid = np.stack(np.meshgrid(t, t, indexing="ij"), -1)
    for nu in (3.0, math.inf):
        mass = np.exp(kp.log_density(w, nu, ball, grid)).sum() * (t[1] - t[0]) ** 2
        assert mass == pytest.approx(1.0, abs=0.01)


def test_the_fit_recovers_a_known_prior():
    rng = np.random.default_rng(1)
    n = 6000
    ball = np.column_stack([rng.uniform(50, 100, n), rng.uniform(5, 63, n)])
    w = np.zeros((5, 7))
    w[0, :2] = (1.0, 6.0)  # along = 1 + 6 D / 50
    w[1, 0] = 2.0  # lat = 2 sin(angle)
    w[2, :2] = (-0.5, 1.0)
    w[3, 0] = -0.7
    w[4, 0] = 0.8
    loc, scale, rho = kp.distribution(w, ball)
    z = rng.standard_normal((n, 2))
    z[:, 1] = rho * z[:, 0] + np.sqrt(1 - rho**2) * z[:, 1]
    coords = loc + scale * z
    fit, nu, scores = kp.fit(ball, coords, nu_grid=(10.0, math.inf))
    assert nu == math.inf and scores["inf"] > scores["10.0"]
    probe = np.array([[95.0, 34.0], [85.0, 15.0], [70.0, 50.0]])
    for got, want in zip(kp.distribution(fit, probe), kp.distribution(w, probe), strict=True):
        np.testing.assert_allclose(got, want, atol=0.08)
    cover = kp.coverage(fit, nu, ball, coords)
    assert cover["0.95"] == pytest.approx(0.95, abs=0.015)


def test_the_fit_refuses_development_and_held_out_matches():
    for m in (td.SC_DEVELOPMENT[0], td.SC_HELD_OUT[0]):
        with pytest.raises(ValueError, match="development or held-out"):
            kp.calibration_points((td.SC_CALIBRATION[0], m))


def test_the_committed_fit_is_from_the_18_calibration_matches_with_provenance_and_calibrated_ellipses():
    fitted = json.loads(kp.FITTED.read_text())
    assert fitted["matches"] == sorted(td.IDSSE_MATCHES + td.SC_CALIBRATION)
    assert not set(fitted["matches"]) & set(td.SC_DEVELOPMENT + td.SC_HELD_OUT)
    prov = fitted["provenance"]
    assert prov["revision"] and not prov["revision"].endswith("-dirty") and prov["revision"] != "unknown"
    assert set(prov["sha256"]["code"]) == set(kp.CODE)
    names = prov["sha256"]["inputs"]
    assert len([n for n in names if n.endswith(".npz")]) == 18 and len([n for n in names if n.endswith(".json")]) == 18
    assert np.asarray(fitted["weights"]).shape == (5, 7) and fitted["points"] > 5000
    for p, share in fitted["check"]["coverage"]["all"].items():
        assert share == pytest.approx(float(p), abs=0.02)

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
