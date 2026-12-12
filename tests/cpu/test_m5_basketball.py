"""Unit and cross-verification tests for M5 Basketball zero-shot transfer (halo_sport/basketball.py)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from halo_sport import kscev
from halo_sport.basketball import (
    COURT_X,
    COURT_Y,
    HOOP_X,
    HOOP_Y,
    MIN_PLAYER_SPACING,
    BasketballConstants,
    BasketballOption,
    basketball_launch_table,
    basketball_shortcut_audit,
    candidate_basketball_launches,
    closest_defender_discount,
    evaluate_basketball_option,
    football_offside_forbidden,
    is_three_pointer,
    parse_basketball_prompt,
    shot_make_prob,
    shot_zone_and_base_rate,
    verify_basketball_row,
    write_basketball_dataset,
)
from halo_sport.nonsport import MIN_EV_GAP, ev_gap_share, prompt_leaks, sha256_file
from halo_sport.reward import OptionTruth, engine_answer, engine_answer_is_exact, score


def _scene(att_pos, def_pos, att_vel=None, def_vel=None, consts: BasketballConstants | None = None) -> kscev.Scene:
    consts = consts or BasketballConstants()
    ec = consts.to_engine_constants()
    att_pos = np.asarray(att_pos, float)
    def_pos = np.asarray(def_pos, float).reshape(-1, 2)
    att_vel = np.zeros_like(att_pos) if att_vel is None else np.asarray(att_vel, float)
    def_vel = np.zeros_like(def_pos) if def_vel is None else np.asarray(def_vel, float).reshape(-1, 2)
    return kscev.Scene(
        kscev.Team.build(att_pos, att_vel, gk=None, consts=ec),
        kscev.Team.build(def_pos, def_vel, gk=None, consts=ec),
        passer=0,
        offside_line=math.inf,
    )


def test_fiba_zones_and_hand_computed_shot_and_pass_values():
    # Restricted area (< 1.25 m from hoop at 26.4, 7.5): base 0.69, 2 pts
    z_ra, r_ra, pts_ra = shot_zone_and_base_rate(25.6, 7.5)
    assert (z_ra, pts_ra) == ("restricted_area", 2.0) and r_ra == pytest.approx(0.69)
    # Paint non-RA
    z_p, _, pts_p = shot_zone_and_base_rate(23.5, 7.5)
    assert (z_p, pts_p) == ("paint_non_ra", 2.0)
    # Mid-range
    z_m, _, pts_m = shot_zone_and_base_rate(21.0, 5.0)
    assert (z_m, pts_m) == ("mid_range", 2.0)
    # Corner 3 (x >= 25.0, |y - 7.5| >= 6.60)
    assert is_three_pointer(25.8, 0.8)
    z_c3, r_c3, pts_c3 = shot_zone_and_base_rate(25.8, 0.8)
    assert (z_c3, pts_c3) == ("corner_3", 3.0) and r_c3 == pytest.approx(0.41)
    # Above-the-break 3 (distance >= 6.75 m)
    assert is_three_pointer(19.0, 7.5)
    z_ab3, _, pts_ab3 = shot_zone_and_base_rate(19.0, 7.5)
    assert (z_ab3, pts_ab3) == ("above_break_3", 3.0)

    # Monotone decrease as closest defender closes in; NBA Second Spectrum calibrated ratio
    shooter = np.array([19.0, 7.5])
    probs = [shot_make_prob(shooter, np.array([[19.0 + d, 7.5]]))[0] for d in (0.3, 1.0, 1.8, 3.0, 5.0)]
    assert all(probs[i] < probs[i + 1] for i in range(len(probs) - 1))
    assert closest_defender_discount(0.0) == pytest.approx(0.60)
    assert closest_defender_discount(0.6) == pytest.approx(0.60 + 0.40 * (1.0 - math.exp(-0.95 * 0.6)))
    assert closest_defender_discount(10.0) > 0.999

    # Hand-computed literal shot EV with unified OREB-credited C_shot = 0.5:
    # Wide-open RA layup (no defenders): P = 0.69, V = 2.0, C = 0.5 => EV = 0.69*2.0 - 0.31*0.5 = 1.225
    consts = BasketballConstants()
    sc_ra = _scene(att_pos=[(25.6, 7.5), (15.0, 7.5)], def_pos=[])
    ev_ra = evaluate_basketball_option(sc_ra, BasketballOption("hoop", "shot"), [], consts)
    assert ev_ra is not None
    assert ev_ra.truth.p == pytest.approx(0.69, abs=1e-4)
    assert ev_ra.truth.v == pytest.approx(2.0)
    assert ev_ra.truth.c == pytest.approx(0.5)
    assert ev_ra.truth.ev == pytest.approx(0.69 * 2.0 - 0.31 * 0.5, abs=1e-4)

    # Hand-computed literal open reset pass: receiver at (14.5, 7.5) (deep 3 -> shot_ev < 0.7 -> V floored at 0.7)
    ev_reset = evaluate_basketball_option(sc_ra, BasketballOption("T1", "chest", (15.0, 7.5), 1), [], consts)
    assert ev_reset is not None
    assert ev_reset.truth.v == pytest.approx(consts.possession_floor)
    assert ev_reset.truth.c == pytest.approx(1.1)
    assert ev_reset.truth.ev > 0.45


def test_open_pass_no_defender_acceptance_gate_and_pass_type_ordering():
    """Opus §3.2 Critical 1 acceptance gate: an open pass with no defender has P >= 0.97, and chest >= bounce >= lob."""
    consts = BasketballConstants()
    # Test both stationary and moving receiver (1.5 m/s) with NO defenders on the court
    for att_vel in ([(0.0, 0.0), (0.0, 0.0)], [(0.5, -0.5), (1.0, 0.8)]):
        sc = _scene(att_pos=[(18.0, 7.5), (24.0, 7.5)], def_pos=[], att_vel=att_vel)
        ev_c = evaluate_basketball_option(sc, BasketballOption("T1", "chest", (24.0, 7.5), 1), [], consts)
        ev_b = evaluate_basketball_option(sc, BasketballOption("T1", "bounce", (24.0, 7.5), 1), [], consts)
        ev_l = evaluate_basketball_option(sc, BasketballOption("T1", "lob", (24.0, 7.5), 1), [], consts)
        assert ev_c is not None and ev_b is not None and ev_l is not None
        assert ev_c.truth.p >= 0.985, ev_c.truth.p
        assert ev_b.truth.p >= 0.975, ev_b.truth.p
        assert ev_l.truth.p >= 0.970, ev_l.truth.p
        assert ev_c.truth.p >= ev_b.truth.p >= ev_l.truth.p


def test_thrown_ball_launch_tables_chest_bounce_and_lob_physics():
    consts = BasketballConstants()
    for name in ("chest", "bounce", "lob"):
        idx = candidate_basketball_launches(name, 8.0)
        assert len(idx) > 0, f"no candidate launches for {name} at 8 m"

    _, traj_lob = basketball_launch_table("lob")
    idx_lob = candidate_basketball_launches("lob", 8.0)
    assert float(traj_lob.pos[idx_lob, :, 2].max()) > consts.playable_height

    # Defender fronting at (21.5, 7.5) in an 8 m lane intercepts chest pass, while lob clears over his reach!
    sc = _scene(
        att_pos=[(16.0, 7.5), (24.0, 7.5)],
        def_pos=[(21.5, 7.5), (25.5, 13.0), (25.5, 2.0), (15.0, 2.0), (15.0, 13.0)],
    )
    names = ["O1", "O2", "O3", "O4", "O5"]
    ev_chest = evaluate_basketball_option(sc, BasketballOption("T1", "chest", (24.0, 7.5), 1), names, consts)
    ev_lob = evaluate_basketball_option(sc, BasketballOption("T1", "lob", (24.0, 7.5), 1), names, consts)
    assert ev_chest is not None and ev_lob is not None
    assert ev_lob.truth.p > ev_chest.truth.p + 0.25
    assert ev_chest.truth.obstacle.startswith("O1:")


def test_moving_lane_defender_away_raises_p_and_margin():
    consts = BasketballConstants()
    names = ["O1", "O2", "O3", "O4", "O5"]
    opt = BasketballOption("T1", "chest", (24.0, 7.5), 1)
    ps = []
    margins = []
    for dy in (0.0, 0.5, 1.0, 6.5):
        sc = _scene(
            att_pos=[(16.0, 7.5), (24.0, 7.5)],
            def_pos=[(20.0, 7.5 + dy), (12.0, 1.0), (12.0, 14.0), (10.0, 2.0), (10.0, 13.0)],
        )
        ev = evaluate_basketball_option(sc, opt, names, consts)
        assert ev is not None
        ps.append(ev.truth.p)
        margins.append(ev.blocker_margin)
    assert ps[0] < ps[1] < ps[2] <= ps[3]
    assert margins[0] < margins[1] < margins[2] < margins[3]
    assert (
        evaluate_basketball_option(
            _scene([(16.0, 7.5), (24.0, 7.5)], [(20.0, 14.5), (10.0, 1.0), (10.0, 14.0), (8.0, 2.0), (8.0, 13.0)]),
            opt,
            names,
            consts,
        ).truth.obstacle
        == "clear"
    )


def test_football_offside_diagnostic_flags_without_blocking_basketball_pass():
    consts = BasketballConstants()
    sc = _scene(
        att_pos=[(18.0, 7.5), (25.5, 7.5), (21.0, 3.0)],
        def_pos=[(25.8, 12.0), (24.0, 12.0), (19.0, 12.0), (18.5, 3.0), (17.0, 10.0)],
    )
    assert football_offside_forbidden(sc, 1) is True
    assert football_offside_forbidden(sc, 2) is False
    names = ["O1", "O2", "O3", "O4", "O5"]
    ev_cutter = evaluate_basketball_option(sc, BasketballOption("T1", "chest", (25.5, 7.5), 1), names, consts)
    assert ev_cutter is not None
    assert ev_cutter.football_offside_forbidden is True
    assert ev_cutter.truth.obstacle != "rule_block"
    assert ev_cutter.truth.p > 0.90


def test_m5_full_200_items_contract_balance_twins_and_prompt_reproducibility(tmp_path: Path):
    manifest = write_basketball_dataset(tmp_path, n=200, seed=20261209)
    items_path = tmp_path / "items.jsonl"
    twins_path = tmp_path / "offside_twins.jsonl"
    rows = [json.loads(line) for line in items_path.read_text().splitlines()]
    twins = [json.loads(line) for line in twins_path.read_text().splitlines()]

    assert sha256_file(items_path) == manifest["sha256"]["items.jsonl"]
    assert sha256_file(twins_path) == manifest["sha256"]["offside_twins.jsonl"]
    assert len(rows) == 200
    assert len(twins) == 50
    assert manifest["counts"]["trap"] == 100
    assert manifest["counts"]["safe"] == 100
    assert manifest["invariants"]["prompt_leaks"] == 0
    assert manifest["invariants"]["verifier_disagreements"] == 0
    assert "SportVU" in manifest["sportvu_license_finding"]
    assert manifest["counts"]["items_with_any_football_offside_option"] > 0

    # Verify unconfounded offside twins: exact label invariance while offside flag flips
    for tw in twins:
        tr_off = [OptionTruth(**t) for t in tw["offside"]["truth"]]
        tr_on = [OptionTruth(**t) for t in tw["onside"]["truth"]]
        assert len(tr_off) == len(tr_on)
        for a, b in zip(tr_off, tr_on, strict=True):
            assert abs(a.p - b.p) < 1e-6 and abs(a.ev - b.ev) < 1e-6
        assert tw["offside"]["best_football_offside_forbidden"] is True
        assert tw["onside"]["best_football_offside_forbidden"] is False

    for r in rows:
        truth = [OptionTruth(**t) for t in r["truth"]]
        assert 3 <= len(truth) <= 6, r["id"]
        assert engine_answer_is_exact(truth), r["id"]
        assert r["target"] == engine_answer(truth), r["id"]
        bd = score(r["target"], truth, frozenset(r["listed_ids"]))
        assert bd.valid and bd.r_arith == 1.0 and bd.r_audit == 1.0 and bd.r_why == 1.0, (r["id"], bd)
        assert ev_gap_share(truth) >= MIN_EV_GAP, r["id"]
        assert prompt_leaks(r["prompt"]) == [], r["id"]
        assert "Sport: basketball (no offside)" in r["prompt"]
        assert verify_basketball_row(r) == []
        # Check spacing >= MIN_PLAYER_SPACING on parsed scene
        sc, _, _, _ = parse_basketball_prompt(r["prompt"])
        pts = np.vstack([sc.attackers.pos, sc.defenders.pos])
        diff = pts[:, None, :] - pts[None, :, :]
        dmat = np.hypot(diff[..., 0], diff[..., 1])
        np.fill_diagonal(dmat, math.inf)
        assert float(dmat.min()) >= MIN_PLAYER_SPACING - 1e-6, r["id"]
        p_disp = [round(t.p, 2) for t in truth]
        assert max(p_disp) - min(p_disp) >= 0.05, r["id"]
        if r["kind"] == "trap":
            best_i = max(range(len(truth)), key=lambda i: truth[i].ev)
            assert p_disp[best_i] <= max(p_disp) - 0.02, (r["id"], p_disp)
            assert "verdict=chal" in r["target"], r["id"]
        assert f"Court {int(COURT_X)}x{int(COURT_Y)} m." in r["prompt"]
        assert f"(hoop at {HOOP_X:.1f}, {HOOP_Y:.1f})" in r["prompt"]

    # Opus §3.2 High 3 & §5.1 gate: all 10 named rules |skill| <= 0.10, CV logit probe top1 <= chance + 0.12
    audit = basketball_shortcut_audit(rows)
    chance = manifest["invariants"]["chance_top1"]
    for rule, stats in audit.items():
        if rule == "cv_printed_logit_probe":
            assert stats["top1"] <= chance + 0.12, (rule, stats, chance)
        elif stats["n"]:
            assert abs(stats["skill"]) <= 0.10, (rule, stats)

    # Byte-identical reproducibility
    out_a = tmp_path / "det_a"
    out_b = tmp_path / "det_b"
    write_basketball_dataset(out_a, n=20, seed=777, write_twins=False)
    write_basketball_dataset(out_b, n=20, seed=777, write_twins=False)
    assert (out_a / "items.jsonl").read_bytes() == (out_b / "items.jsonl").read_bytes()

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
