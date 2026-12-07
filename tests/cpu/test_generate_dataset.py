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
