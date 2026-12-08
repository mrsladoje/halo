"""Round 2 fixes of the value-shape fitter (``fit_value_shape``): passes it cannot build a scene for are excluded by
a stated rule, never raised on, and the provenance covers the code the features read."""

from types import SimpleNamespace

import numpy as np

from halo_sport import fit_value_shape as fvs
from halo_sport import tracking_data as td
from halo_sport.fit_value_shape import PassEvent, shape_counts
from halo_sport.kscev import EngineConstants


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
