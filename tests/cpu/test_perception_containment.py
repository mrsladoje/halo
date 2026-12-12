"""The stated uncertainty contains the tracked state after every printed rounding (PRD §6.2 perception).

Codex round 3: rounding the shown centre and the radius independently excluded the tracked state (7 peripheral
positions and 22 velocities outside their discs with a 0.05 rounding allowance), and a remembered opponent stood
12.341 m from his shown centre under a stated 12.0 m.

Review round 4: capping the remembered scan towards the current position made the printed x depend on the hidden
position (69.3 against 69.4 for hidden moves of 11.5 and 11.9999 m). The printed scan and its velocity are now the
tracked scan, rounded as printed; a disc that still misses the tracked state is recorded in ``disc_misses`` and the
generator drops the decision (``OUTSIDE_STATED_DISC``).
"""

from dataclasses import replace

import numpy as np
import pytest

from halo_sport import generate_dataset as gd
from halo_sport import tracking_data as td
from halo_sport.decision import ATTACKERS, OUTSIDE_STATED_DISC, Frame, perceive, perception_drop_reason

needs_data = pytest.mark.skipif(not (td.IDSSE / "").exists() or not td.SKILLCORNER.exists(),
                                reason="needs the IDSSE and SkillCorner calibration data")  # fmt: skip


def _misses(frame: Frame, seed: int) -> list[tuple]:
    """Every printed position or velocity with a positive stated radius whose disc misses the tracked state and that
    ``disc_misses`` does not record (a recorded miss drops the decision, so its prompt is never written)."""
    out = []
    p = perceive(frame, np.random.default_rng(seed))
    recorded = set(p.disc_misses)
    for q in p.players:
        pos = (frame.att_pos if q.team == ATTACKERS else frame.def_pos)[q.index]
        vel = (frame.att_vel if q.team == ATTACKERS else frame.def_vel)[q.index]
        for name, shown, true, radius in (("pos", (q.x, q.y), pos, q.pos_err), ("vel", (q.vx, q.vy), vel, q.vel_err)):
            if name == "vel" and p.speeds_hidden:
                continue
            miss = radius > 0 and np.hypot(*(np.asarray(shown) - true)) > radius + 1e-9
            if miss != ((q.team, q.index, name) in recorded):
                out.append((name, q.team, q.index, shown, tuple(true), radius, q.age_s, miss))
    return out


def _frame(**changes) -> Frame:
    att = np.array([(60.03, 34.04), (70.06, 25.05), (72.04, 45.06), (40.05, 34.05), (5.0, 34.0)], float)
    dfn = np.array([(66.05, 32.05), (75.04, 30.06), (52.06, 36.04), (103.0, 34.0)], float)
    base = {"att_pos": att, "att_vel": np.tile([[2.04, 0.05]], (5, 1)), "def_pos": dfn,
                "def_vel": np.tile([[-1.05, 0.46]], (4, 1)), "passer": 0, "att_gk": 4, "def_gk": 3,
                "past_att_pos": att - [[3.0, 0.0]], "past_def_pos": dfn + [[1.5, -0.7]], "past_age": 1.5}  # fmt: skip
    base.update(changes)
    return Frame(**base)


def test_peripheral_discs_contain_the_tracked_state_after_rounding():
    frame = _frame()
    assert not [m for seed in range(400) for m in _misses(frame, seed)]


def _outran(**changes) -> Frame:
    """Defender 2 was scanned 12.34 m from where he is now (8.2 m/s over 1.5 s) and runs at 11 m/s now."""
    frame = _frame()
    past = frame.def_pos.copy()
    past[2] = frame.def_pos[2] + [12.34, 0.0]
    fast = frame.def_vel.copy()
    fast[2] = [-11.0, 0.3]
    return replace(frame, past_def_pos=past, def_vel=fast, past_def_vel=np.tile([[3.0, 0.0]], (4, 1)), **changes)


def test_a_remembered_player_who_outran_top_speed_shows_his_scan_and_drops_the_decision():
    """The printed scan and scan velocity stay the tracked scan; both missed discs are recorded, so the generator
    drops the decision instead of moving a printed number towards the hidden state."""
    frame = _outran()
    for seed in range(50):
        p = perceive(frame, np.random.default_rng(seed))
        q = next(q for q in p.players if q.team != ATTACKERS and q.index == 2)
        assert q.age_s > 0
        assert (q.x, q.y) == tuple(round(float(v), 1) for v in frame.past_def_pos[2])
        assert (q.vx, q.vy) == (3.0, 0.0)
        assert {(q.team, 2, "pos")} <= set(p.disc_misses)
        assert p.speeds_hidden or (q.team, 2, "vel") in p.disc_misses
        assert perception_drop_reason(p) == OUTSIDE_STATED_DISC
        assert not _misses(frame, seed)


def test_the_printed_scan_never_depends_on_the_hidden_current_position():
    """Review round 4: hidden moves of 11.5 m and 11.9999 m from the scan printed x = 69.3 and 69.4."""
    frame = _frame()
    scan = frame.def_pos[2] + [0.03, 0.04]  # behind the passer; the moves below keep him there
    printed = set()
    for move in (6.0, 11.5, 11.95, 11.9999, 12.5, 20.0):
        pos = frame.def_pos.copy()
        pos[2] = scan - [move, 0.0]
        past = frame.def_pos.copy()
        past[2] = scan
        moved = replace(frame, def_pos=pos, past_def_pos=past)
        p = perceive(moved, np.random.default_rng(3))
        q = next(q for q in p.players if q.team != ATTACKERS and q.index == 2)
        assert q.age_s > 0
        printed.add((p.you, p.players, p.view_deg, p.speeds_hidden))
        assert ((q.team, 2, "pos") in p.disc_misses) == (np.hypot(*(pos[2] - (q.x, q.y))) > q.pos_err + 1e-9)
    assert len(printed) == 1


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

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
