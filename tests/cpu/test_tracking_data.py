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


def _four_players() -> td.Tracking:
    """Five frames at 10 fps: a passer, a full defender, a defender with x but no y at frame 4, and a defender with
    no position at frame 1, so his velocity at frame 4 (from frames 1 to 4) is missing."""
    n = 5
    pos = np.tile(np.array([[50.0, 34.0], [60.0, 30.0], [70.0, 40.0], [80.0, 20.0]], np.float32), (n, 1, 1))
    pos[4, 2, 1] = np.nan
    pos[1, 3] = np.nan
    return td.Tracking("skillcorner", "synthetic", 10.0, np.ones(n, np.int8), np.zeros((n, 3)), pos,
                       np.ones((n, 4), bool), np.arange(4).astype(str), np.array([0, 1, 1, 1], np.int8),
                       np.array([False, True, False, False]), np.full(4, "forward"))  # fmt: skip


def test_a_player_with_any_missing_coordinate_or_velocity_is_absent():
    tr = _four_players()
    assert tr.present(4).tolist() == [True, True, False, False]
    sm = td.scene_at(tr, 4, 0, 1)
    assert sm.def_cols.tolist() == [1]
    assert np.isfinite(sm.scene.defenders.pos).all() and np.isfinite(sm.scene.defenders.vel).all()
    assert tr.present(1).tolist() == [True, True, True, False]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


def test_idsse_signs_come_from_the_kick_off_not_later_frames():
    n = 100
    pos = np.full((n, 4, 2), 34.0, np.float32)
    pos[:, :, 0] = (5.0, 40.0, 100.0, 60.0)
    pos[n // 2 :, :, 0] = PITCH_X - pos[n // 2 :, :, 0]
    tr = td.Tracking("idsse", "synthetic", 25.0, np.repeat([1, 2], n // 2).astype(np.int8), np.zeros((n, 3)), pos,
                     np.ones((n, 4), bool), np.arange(4).astype(str), np.array([0, 0, 1, 1]),
                     np.array([True, False, True, False]), np.full(4, "forward"))  # fmt: skip
    want = {(1, 0): 1, (1, 1): -1, (2, 0): -1, (2, 1): 1}
    assert td.idsse_signs(tr) == want
    later = pos.copy()
    later[1 : n // 2, 0, 0], later[1 : n // 2, 2, 0] = 100.0, 5.0  # keepers swap for the rest of the half
    assert td.idsse_signs(td.Tracking(**{**tr.__dict__, "pos": later})) == want

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
