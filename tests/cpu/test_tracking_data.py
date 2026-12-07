"""SkillCorner coordinates on the engine's 105 x 68 m pitch, whatever the size of the match's own pitch."""

import numpy as np
import pytest

from halo_sport import tracking_data as td
from halo_sport.kscev import PITCH_X, PITCH_Y


@pytest.mark.parametrize("length", [104.0, 105.0, 106.0])
def test_goal_lines_and_touchlines_land_on_the_pitch_edges(monkeypatch, length):
    monkeypatch.setattr(td, "skillcorner_pitch", lambda match_id: (length, 68.0))
    x, y = td.skillcorner_xy("m", [-length / 2, 0.0, length / 2], [-34.0, 0.0, 34.0])
    np.testing.assert_allclose(x, [0.0, PITCH_X / 2, PITCH_X])
    np.testing.assert_allclose(y, [0.0, PITCH_Y / 2, PITCH_Y])


def test_a_turned_goal_line_stays_on_the_pitch_edge(monkeypatch):
    # Turning a team's frame by a half-turn about the centre maps one goal line onto the other.
    monkeypatch.setattr(td, "skillcorner_pitch", lambda match_id: (106.0, 68.0))
    x, _ = td.skillcorner_xy("m", [53.0, -53.0], [0.0, 0.0])
    np.testing.assert_allclose(PITCH_X - x, [0.0, PITCH_X])


def _tiny(match_id: str) -> td.Tracking:
    return td.Tracking(
        source="skillcorner",
        match_id=match_id,
        fps=10.0,
        period=np.ones(2, np.int8),
        ball=np.zeros((2, 3), np.float32),
        pos=np.zeros((2, 1, 2), np.float32),
        detected=np.ones((2, 1), bool),
        player_ids=np.array(["1"]),
        team=np.zeros(1, np.int8),
        is_gk=np.zeros(1, bool),
        group=np.array([""]),
    )


def test_a_save_that_dies_midway_leaves_the_old_cache_readable(monkeypatch, tmp_path):
    path = tmp_path / "t.npz"
    _tiny("old").save(path)

    def dies(file, **arrays):
        with open(file, "wb") as f:
            f.write(b"half a zip")
        raise OSError("disk full")

    monkeypatch.setattr(np, "savez_compressed", dies)
    with pytest.raises(OSError):
        _tiny("new").save(path)
    assert td.Tracking.load(path).match_id == "old"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
