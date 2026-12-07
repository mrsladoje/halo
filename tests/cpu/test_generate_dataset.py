"""The decision generator (PRD §6.2): ball-carry moments, option order, filter counts and the trap/safe balance."""

from __future__ import annotations

import numpy as np
import pytest

from halo_sport import generate_dataset as gd
from halo_sport import tracking_data as td
from halo_sport.decision import PerceptionConstants


def test_carry_frames_one_per_second_from_first_touch_to_before_the_kick():
    fps = 10.0
    controlled = np.zeros(100, bool)
    controlled[20:60] = True  # first touch at frame 20, kick at frame 60
    period = np.ones(100, int)
    assert gd.carry_frames(controlled, period, 60, fps) == [20, 30, 40, 50]
    assert gd.carry_frames(controlled, period, 60, fps)[-1] <= 60 - gd.CARRY_END_S * fps


def test_carry_frames_need_the_minimum_control_time_and_one_period():
    fps = 25.0
    controlled = np.zeros(200, bool)
    controlled[100:109] = True  # 0.36 s of control: too short
    period = np.ones(200, int)
    assert gd.carry_frames(controlled, period, 109, fps) == []
    controlled[50:109] = True
    period[80:] = 2  # the carry starts at the period change
    assert gd.carry_frames(controlled, period, 109, fps) == [80]


def test_carry_moments_have_their_own_key():
    kick = gd.Moment("m", 30, 4, 1)
    carry = gd.Moment("m", 30, 4, 1, kind="carry")
    assert kick.key != carry.key
    assert gd.moment_counts([kick, carry, carry]) == {"skillcorner": {"kick": 1, "carry": 2}}


needs_data = pytest.mark.skipif(not (td.IDSSE / "").exists() or not td.SKILLCORNER.exists(),
                                reason="tracking data not available")  # fmt: skip


@needs_data
def test_option_order_is_shuffled_with_the_labels():
    found = gd.moments(gd.CALIBRATION, carries=False)
    consts = PerceptionConstants(key_samples=2)
    slots = []
    for k in np.random.default_rng(3).choice(len(found), 120, replace=False):
        d = gd.label(found[int(k)], int(k), consts)
        if d is None:
            continue
        for opt, po, key in zip(d.options, d.prompt_options, d.keys, strict=True):
            assert (po.target == "goal") == key.is_shot == (opt.aim is None)
        slots += [i for i, po in enumerate(d.prompt_options, start=1) if po.target == "goal"]
    assert len(slots) >= 5
    assert set(slots) != {1}


def test_scan_velocity_is_nan_where_a_player_is_missing():
    pos = np.zeros((10, 2, 2))
    pos[:, 0, 0] = np.arange(10.0)  # player 0 runs at 1 unit per frame
    pos[5, 1] = np.nan  # player 1 is missing at the window start
    tr = td.Tracking("idsse", "m", 10.0, np.ones(10, int), np.zeros((10, 3)), pos, np.ones((10, 2), bool),
                     np.zeros(2), np.zeros(2, int), np.zeros(2, bool), np.zeros(2))  # fmt: skip
    vel = gd.scan_velocity(tr, 8)
    assert np.allclose(vel[0], [10.0, 0.0])
    assert np.isnan(vel[1]).all()


@needs_data
def test_remembered_players_show_the_velocity_of_their_scan():
    found = gd.moments(gd.CALIBRATION, carries=False)
    consts = PerceptionConstants(key_samples=1)
    remembered = moving = 0
    for k in np.random.default_rng(5).choice(len(found), 30, replace=False):
        m = found[int(k)]
        frame = gd.true_frame(m)
        d = gd.label(m, int(k), consts)
        if d is None or frame.past_att_vel is None:
            continue
        for p in d.perception.players:
            if p.age_s > 0:
                scan = (frame.past_att_vel if p.team == "attackers" else frame.past_def_vel)[p.index]
                remembered += 1
                moving += p.vx != 0 or p.vy != 0
                if np.isfinite(scan).all():
                    assert (p.vx, p.vy) == (round(float(scan[0]), 1), round(float(scan[1]), 1))
    assert remembered > 0 and moving > remembered // 2


def test_drop_counts_per_filter_with_shares():
    reasons = [None, "fewer_than_2_options", "g_below_g_min", "g_below_g_min", "class_neither", None, None,
               "engine_answer_not_exact"]  # fmt: skip
    counts = gd.drop_counts(reasons, balance_dropped=1)
    assert [counts[f]["count"] for f in (*gd.FILTERS, gd.BALANCE_CAP)] == [1, 2, 1, 1, 1]
    assert counts["g_below_g_min"]["share"] == 2 / 8
    assert gd.drop_reason(None) == "fewer_than_2_options"
