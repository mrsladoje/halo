"""The movement model's data guards: training and validation lists never share a match or hold a development or
held-out match, and its kinematic priors come from training matches only."""

import json

import numpy as np
import pytest

from halo_sport import movement_data as md
from halo_sport import tracking_data as td
from halo_sport.kscev import PITCH_X, PITCH_Y
from halo_sport.movement import N_PATH, PATH_DT, PATH_FEATURES, PLAYER_FEATURES, SIDE_FEATURE


def test_match_lists_refuse_overlap_and_development_and_held_out_matches():
    md.check_match_lists(md.TRAIN_MATCHES, md.VAL_MATCHES)
    with pytest.raises(ValueError, match="both"):
        md.check_match_lists(md.TRAIN_MATCHES + [md.IDSSE_VAL], md.VAL_MATCHES)
    for banned in (td.SC_DEVELOPMENT[0], td.SC_HELD_OUT[0]):
        with pytest.raises(ValueError, match="development or held-out"):
            md.check_match_lists(md.TRAIN_MATCHES + [banned], md.VAL_MATCHES)
        with pytest.raises(ValueError, match="development or held-out"):
            md.check_match_lists(md.TRAIN_MATCHES, [banned])


def test_default_match_lists_are_disjoint_calibration_matches():
    calibration = set(td.IDSSE_MATCHES) | set(td.SC_CALIBRATION)
    assert set(md.TRAIN_MATCHES) | set(md.VAL_MATCHES) == calibration
    assert not set(md.TRAIN_MATCHES) & set(md.VAL_MATCHES)


def test_kinematic_priors_come_from_training_matches_only(tmp_path, monkeypatch):
    fit = json.loads(md.KINEMATICS.read_text())
    assert set(fit["matches"]) <= set(md.TRAIN_MATCHES)
    assert md.IDSSE_VAL not in fit["matches"]
    leaky = tmp_path / "kinematics.json"
    leaky.write_text(json.dumps({**fit, "matches": fit["matches"] + [md.IDSSE_VAL]}))
    monkeypatch.setattr(md, "KINEMATICS", leaky)
    with pytest.raises(ValueError, match="both"):
        md.group_kinematics()


def test_physics_fit_splits_the_teams_by_the_stored_side_with_fewer_than_eleven_attackers(tmp_path, monkeypatch):
    """Nine attackers follow the ball one to one and eleven defenders stand still: the fit gives gain 1 and 0, so no
    defender token is read as an attacker."""
    n_win, n_att, n_def = 6, 9, 11
    centre = np.array([PITCH_X / 2, PITCH_Y / 2])
    t = np.arange(N_PATH) * PATH_DT
    ball = centre + np.stack([2.0 * t, -1.0 * t], axis=1)
    path = np.zeros((n_win, N_PATH, PATH_FEATURES), np.float32)
    path[..., :2] = ball / centre - 1
    feats = np.zeros((n_win, md.N_TOKENS, PLAYER_FEATURES), np.float32)
    feats[:, :n_att, SIDE_FEATURE] = 1.0
    feats[:, n_att : n_att + n_def, SIDE_FEATURE] = -1.0
    mask = np.zeros((n_win, md.N_TOKENS), bool)
    mask[:, : n_att + n_def] = True
    target = np.zeros((n_win, md.N_TOKENS, md.N_FUTURE, 2), np.float16)
    target[:, :n_att] = ball[1 : md.N_FUTURE + 1] - ball[0]
    np.savez(tmp_path / "planted.npz", mask=mask, target=target, tmask=mask[:, :, None].repeat(md.N_FUTURE, 2),
             path=path, feats=feats)  # fmt: skip
    monkeypatch.setattr(md, "OUT_DIR", tmp_path)
    fit = md.fit_physics(["planted"])
    np.testing.assert_allclose(fit["gain"], [[1.0, 1.0], [0.0, 0.0]], atol=1e-3)


def test_arrival_frames_floor_the_oracle_rows_to_10hz_and_skip_other_matches(tmp_path, monkeypatch):
    samples = [
        {"match_id": td.IDSSE_MATCHES[0], "end_row": 249},
        {"match_id": td.IDSSE_MATCHES[0], "end_row": 250},
        {"match_id": td.SC_CALIBRATION[0], "end_row": 77},
        {"match_id": td.IDSSE_MATCHES[1], "end_row": 10},
    ]
    path = tmp_path / "samples.json"
    path.write_text(json.dumps(samples))
    monkeypatch.setattr(md, "ORACLE_SAMPLES", path)
    np.testing.assert_array_equal(md.arrival_frames(td.IDSSE_MATCHES[0]), [99, 100])
    np.testing.assert_array_equal(md.arrival_frames(td.SC_CALIBRATION[0]), [77])
    assert len(md.arrival_frames(td.SC_DEVELOPMENT[0])) == 0


def test_resampling_keeps_an_exact_row_after_a_missing_row():
    x = np.arange(12.0).reshape(12, 1)
    x[3] = np.nan
    out = md.resample_past(x, 2.0, 6)
    np.testing.assert_array_equal(out[2], [4.0])  # row 4 is exact; the missing row 3 before it does not hide it
    x[6] = np.nan
    assert np.isnan(md.resample_past(x, 2.5, 4)[3, 0])  # 7.5 lies between rows and needs the slope from row 6
    np.testing.assert_allclose(md.resample_past(np.arange(10.0)[:, None], 2.5, 4)[:, 0], [0.0, 2.5, 5.0, 7.5])


def test_training_refuses_old_caches_and_priors_outside_the_training_list():
    with pytest.raises(ValueError, match="outside the training list"):
        md.check_priors(["J03WMX", "J03WN1"], ["J03WN1"], [md.IDSSE_VAL])
    with pytest.raises(ValueError, match="both"):
        md.check_priors(["J03WMX"], ["J03WMX"], ["J03WMX"])
    md.check_priors(["J03WN1"], ["J03WN1", "J03WMX"], [md.IDSSE_VAL])


def test_physics_fit_leaves_out_horizons_with_no_detected_player_of_a_team(tmp_path, monkeypatch):
    """Attackers follow the ball one to one; in half the windows no attacker is detected after 1 s. Those horizons
    have no centroid, so the gain stays 1 instead of being pulled towards a zero displacement."""
    n_win, n_att, n_def = 8, 9, 11
    centre = np.array([PITCH_X / 2, PITCH_Y / 2])
    t = np.arange(N_PATH) * PATH_DT
    ball = centre + np.stack([2.0 * t, -1.0 * t], axis=1)
    path = np.zeros((n_win, N_PATH, PATH_FEATURES), np.float32)
    path[..., :2] = ball / centre - 1
    feats = np.zeros((n_win, md.N_TOKENS, PLAYER_FEATURES), np.float32)
    feats[:, :n_att, SIDE_FEATURE] = 1.0
    feats[:, n_att : n_att + n_def, SIDE_FEATURE] = -1.0
    mask = np.zeros((n_win, md.N_TOKENS), bool)
    mask[:, : n_att + n_def] = True
    target = np.zeros((n_win, md.N_TOKENS, md.N_FUTURE, 2), np.float16)
    target[:, :n_att] = ball[1 : md.N_FUTURE + 1] - ball[0]
    tmask = mask[:, :, None].repeat(md.N_FUTURE, 2)
    target[::2, :n_att, 10:] = 0.0
    tmask[::2, :n_att, 10:] = False
    np.savez(tmp_path / "gaps.npz", mask=mask, target=target, tmask=tmask, path=path, feats=feats)
    monkeypatch.setattr(md, "OUT_DIR", tmp_path)
    fit = md.fit_physics(["gaps"])
    np.testing.assert_allclose(fit["gain"][0], [1.0, 1.0], atol=1e-3)


def test_a_swapped_split_builds_with_priors_from_its_own_training_list(tmp_path, monkeypatch):
    """J03WR9 trains and J03WMX validates: the priors come from J03WR9 and never J03WMX, and the builder accepts them."""
    train = [m for m in md.TRAIN_MATCHES if m != "J03WMX"] + [md.IDSSE_VAL]
    val = ["J03WMX", md.SC_VAL]
    monkeypatch.setattr(md, "KINEMATICS", tmp_path / "kinematics.json")
    monkeypatch.setattr(md.gate1a, "group_kinematics", lambda matches: ({"": (8.0, 4.0, 6.0)}, {"matches": matches}))
    fit = md.fit_kinematics(train, val)
    assert md.IDSSE_VAL in fit["matches"] and "J03WMX" not in fit["matches"]
    assert md.group_kinematics() == {"": (8.0, 4.0, 6.0)}
    md.check_priors(fit["matches"], train, val)
    with pytest.raises(ValueError, match="both"):
        md.check_priors(fit["matches"], md.TRAIN_MATCHES, md.VAL_MATCHES)
    with pytest.raises(ValueError, match="both"):
        md.fit_kinematics(train, val + [md.IDSSE_VAL])


def _orientation_match(n: int = 200) -> md.Match10:
    """Two teams of two: team 0's goalkeeper (col 0) at x = 5, team 1's (col 2) at x = 100; halves of n/2 frames."""
    pos = np.full((n, 4, 2), 34.0)
    pos[:, 0, 0], pos[:, 1, 0], pos[:, 2, 0], pos[:, 3, 0] = 5.0, 40.0, 100.0, 60.0
    pos[n // 2 :, :, 0] = PITCH_X - pos[n // 2 :, :, 0]  # the teams change ends at half time
    return md.Match10(
        "synthetic", "skillcorner", pos, np.ones((n, 4), bool), np.ones((n, 3)), np.repeat([1, 2], n // 2),
        np.ones(n, bool), np.zeros(n, int), np.array([0, 0, 1, 1]), np.array([True, False, True, False]),
        np.full(4, ""), np.array([], int),
    )  # fmt: skip


def test_attack_signs_never_read_a_later_goalkeeper_position():
    m = _orientation_match()
    signs = md.attack_signs(m)
    assert (signs[0, :100] == 1).all() and (signs[0, 100:] == -1).all()
    assert (signs[1] == -signs[0]).all()
    anchor = 15
    moved = m.pos.copy()
    moved[anchor + 1 : 100, 0, 0], moved[anchor + 1 : 100, 2, 0] = 100.0, 5.0  # the keepers swap after the anchor
    later = md.attack_signs(md.Match10(**{**m.__dict__, "pos": moved}))
    np.testing.assert_array_equal(later[:, : anchor + 1], signs[:, : anchor + 1])  # no earlier sign changes
    unseen = m.pos.copy()
    unseen[:10, 0] = np.nan  # team 0's keeper unseen at first: the opponents' keeper decides
    assert (md.attack_signs(md.Match10(**{**m.__dict__, "pos": unseen}))[0, :10] == 1).all()

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
