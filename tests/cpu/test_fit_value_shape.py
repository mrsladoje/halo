"""Round 2 fixes of the value-shape fitter (``fit_value_shape``): passes it cannot build a scene for are excluded by
a stated rule, never raised on, and the provenance covers the code the features read."""

from types import SimpleNamespace

import numpy as np
import pytest

from halo_sport import fit_value_shape as fvs
from halo_sport import tracking_data as td
from halo_sport.fit_value_shape import PassEvent, shape_counts
from halo_sport.kscev import PITCH_X, PITCH_Y, EngineConstants, ValueModel


def _world(monkeypatch, passer_gap: bool):
    """A 10 Hz track of 4 players and a ball; with ``passer_gap`` the passer's position is missing 3 frames before
    the release, so his velocity there (``Tracking.velocity`` without fill) is not finite."""
    n = 50
    pos = np.zeros((n, 4, 2))
    pos[:, 0] = (40.0, 34.0)
    pos[:, 1] = (65.0, 34.0)
    pos[:, 2] = (48.0, 34.0)
    pos[:, 3] = (95.0, 34.0)
    if passer_gap:
        pos[7, 0] = np.nan
    ball = np.zeros((n, 3))
    ball[:, 0] = 40.0
    ball[:, 1] = 34.0
    track = SimpleNamespace(fps=10.0, pos=pos, ball=ball, period=np.ones(n, int))
    monkeypatch.setattr(fvs, "match_state", lambda mid: (track, np.zeros((n, 4, 2)), np.zeros(n), np.arange(4)))

    def scene_at(tr, f, p, s, c, k):
        if not np.isfinite(td.Tracking.velocity(tr, f, fill=False)[p]).all():
            raise ValueError("the passer is off the pitch")
        raise AssertionError("not reached in this test")

    monkeypatch.setattr(td, "scene_at", scene_at)
    return PassEvent("m", 10, 0, 1, True, 14, 1, False, False, -1, target=1)


def test_a_passer_without_a_velocity_at_the_release_is_excluded_not_raised(monkeypatch):
    # Codex round 2 (refit_frame): 12 calibration passes raised "the passer is off the pitch" inside scene_at and
    # stopped the refit. They are now excluded with their own reason and counted.
    ev = _world(monkeypatch, passer_gap=True)
    consts = EngineConstants()
    assert fvs.real_scene_or_reason(ev, consts, {}) == fvs.PASSER_ABSENT
    assert shape_counts((ev, consts, {})) == {"excluded": fvs.PASSER_ABSENT, "completed": True}


def test_the_value_shape_provenance_hashes_the_feature_code():
    code = fvs.provenance([])["code"]
    assert {"kscev.py", "movement.py", "decision.py", "fit_value_shape.py", "tracking_data.py", "oracle.py"} <= set(
        code
    )


def test_the_fitted_z_v_normalizes_pc_att_with_the_shape_term():
    """``fit_source``: ``Z_v`` is the cell mean of ``PC_att exp(beta_v DB)`` over the pooled completed passes, so the
    mean of ``PC_att exp(beta_v DB) / Z_v`` is 1 in each dense cell; ``Z_c`` stays the cell mean of
    ``exp(beta_c OOP)``."""
    rng = np.random.default_rng(2)
    rows = []
    for _ in range(6000):
        x, y = rng.uniform(55.0, 105.0), rng.uniform(0.0, 68.0)
        db = int(rng.poisson(5))
        rows.append({"completed": True, "x": x, "y": y, "db_frame": db,
                     "pc_frame": float(np.clip(0.3 + 0.05 * db + rng.normal(0, 0.1), 0.05, 1.0)),
                     "y_for": bool(rng.uniform() < 0.05 + 0.01 * db)})  # fmt: skip
    for _ in range(3000):
        oop = int(rng.poisson(1))
        rows.append({"completed": False, "x": rng.uniform(0.0, 50.0), "y": rng.uniform(0.0, 68.0),
                     "oop_frame": oop, "y_against": bool(rng.uniform() < 0.05 + 0.03 * oop)})  # fmt: skip
    fit = fvs.fit_source(rows, "frame", ValueModel().xt)
    z_v, z_c = np.array(fit["z_v"]), np.array(fit["z_c"])
    done = [r for r in rows if r["completed"]]
    iv, jv = fvs.pooled_cells([r["x"] for r in done], [r["y"] for r in done])
    pc = np.tile([r["pc_frame"] for r in done], 2)
    db = np.tile([r["db_frame"] for r in done], 2)
    term = pc * np.exp(fit["beta_v"] * db) / z_v[iv, jv]
    dense = 0
    for i, j in set(zip(iv.tolist(), jv.tolist(), strict=True)):
        cell = (iv == i) & (jv == j)
        if cell.sum() >= fvs.MIN_CELL:
            dense += 1
            assert term[cell].mean() == pytest.approx(1.0, abs=1e-5)  # z_v is rounded to 6 decimals
    assert dense >= 20
    lost = [r for r in rows if not r["completed"]]
    ic, jc = fvs.pooled_cells([PITCH_X - r["x"] for r in lost], [PITCH_Y - r["y"] for r in lost])
    oop = np.tile([r["oop_frame"] for r in lost], 2)
    np.testing.assert_allclose(z_c, fvs.cell_normalizer(ic, jc, oop, fit["beta_c"]).round(6), atol=2e-6)
    assert fit["mean_pc_att"] == pytest.approx(np.mean([r["pc_frame"] for r in done]))

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
