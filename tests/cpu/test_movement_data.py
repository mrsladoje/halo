"""The movement model's data guards: training and validation lists never share a match or hold a development or
held-out match, and its kinematic priors come from training matches only."""

import json

import pytest

from halo_sport import movement_data as md
from halo_sport import tracking_data as td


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
