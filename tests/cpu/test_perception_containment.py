"""The stated uncertainty contains the tracked state after every printed rounding (PRD §6.2 perception).

Codex round 3: rounding the shown centre and the radius independently excluded the tracked state (7 peripheral
positions and 22 velocities outside their discs with a 0.05 rounding allowance), and a remembered opponent stood
12.341 m from his shown centre under a stated 12.0 m.
"""

from dataclasses import replace

import numpy as np
import pytest

from halo_sport import generate_dataset as gd
from halo_sport import tracking_data as td
from halo_sport.decision import ATTACKERS, Frame, perceive

needs_data = pytest.mark.skipif(not (td.IDSSE / "").exists() or not td.SKILLCORNER.exists(),
                                reason="needs the IDSSE and SkillCorner calibration data")  # fmt: skip


def _misses(frame: Frame, seed: int) -> list[tuple]:
    """Every shown position or velocity with a positive stated radius whose disc misses the tracked state."""
    out = []
    p = perceive(frame, np.random.default_rng(seed))
    for q in p.players:
        pos = (frame.att_pos if q.team == ATTACKERS else frame.def_pos)[q.index]
        vel = (frame.att_vel if q.team == ATTACKERS else frame.def_vel)[q.index]
        for name, shown, true, radius in (("pos", (q.x, q.y), pos, q.pos_err), ("vel", (q.vx, q.vy), vel, q.vel_err)):
            if radius > 0 and np.hypot(*(np.asarray(shown) - true)) > radius + 1e-9:
                out.append((name, q.team, q.index, shown, tuple(true), radius, q.age_s))
    return out


def _frame(**changes) -> Frame:
    att = np.array([(60.03, 34.04), (70.06, 25.05), (72.04, 45.06), (40.05, 34.05), (5.0, 34.0)], float)
    dfn = np.array([(66.05, 32.05), (75.04, 30.06), (52.06, 36.04), (103.0, 34.0)], float)
    base = dict(att_pos=att, att_vel=np.tile([[2.04, 0.05]], (5, 1)), def_pos=dfn,
                def_vel=np.tile([[-1.05, 0.46]], (4, 1)), passer=0, att_gk=4, def_gk=3,
                past_att_pos=att - [[3.0, 0.0]], past_def_pos=dfn + [[1.5, -0.7]], past_age=1.5)  # fmt: skip
    base.update(changes)
    return Frame(**base)


def test_peripheral_discs_contain_the_tracked_state_after_rounding():
    frame = _frame()
    assert not [m for seed in range(400) for m in _misses(frame, seed)]


def test_a_remembered_player_who_outran_top_speed_stays_inside_his_disc():
    """The scan lies 12.34 m from where he is now (8.2 m/s over 1.5 s): the shown position is capped to the stated
    radius, so the disc stays honest; the velocity disc holds a current speed above top speed as well."""
    frame = _frame()
    past = frame.def_pos.copy()
    past[2] = frame.def_pos[2] + [12.34, 0.0]
    fast = frame.def_vel.copy()
    fast[2] = [-11.0, 0.3]
    frame = replace(frame, past_def_pos=past, def_vel=fast, past_def_vel=np.tile([[3.0, 0.0]], (4, 1)))
    remembered = [q for q in perceive(frame, np.random.default_rng(0)).players if q.age_s > 0]
    assert any(q.team != ATTACKERS and q.index == 2 for q in remembered)
    assert not [m for seed in range(50) for m in _misses(frame, seed)]


@needs_data
def test_calibration_frames_never_show_a_disc_that_misses_the_tracked_state():
    moments = gd.moments(gd.CALIBRATION)
    picked = np.random.default_rng(55211).choice(len(moments), 400, replace=False)
    misses, checked = [], 0
    for i in sorted(picked):
        frame = gd.true_frame(moments[i])
        for seed in range(3):
            checked += 1
            misses += _misses(frame, 74121 + 7 * int(i) + seed)
    assert checked == 1200
    assert not misses, misses[:5]
