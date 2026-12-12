"""Unit, rulebook-invariant, log-parser, and cross-verification tests for M8 RoboCup SSL (halo_sport/robocup.py)."""

from __future__ import annotations

import gzip
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

from halo_sport import kscev
from halo_sport.nonsport import MIN_EV_GAP, ev_gap_share, prompt_leaks, sha256_file
from halo_sport.reward import OptionTruth, engine_answer, engine_answer_is_exact, score
from halo_sport.robocup import (
    FIELD_X,
    FIELD_Y,
    MAX_KICK_SPEED,
    MSG_REFBOX_2013,
    MSG_TRACKER_2020,
    MSG_VISION_2014,
    SPORT_LINE,
    SSLConstants,
    SSLFrame,
    SSLOption,
    SSLRobotState,
    brier_and_auc,
    brier_ci_vs_constant,
    encode_referee_packet,
    encode_ssl_log_messages,
    encode_tracker_frame,
    evaluate_ssl_option,
    extract_real_passes,
    in_any_defense_area,
    in_opp_defense_area,
    in_own_defense_area,
    iter_ssl_log,
    measure_log_kinematics,
    normalize_ssl_frame,
    ssl_launch_table,
    ssl_shortcut_audit,
    verify_ssl_row,
)


def _ssl_scene(att_pos, def_pos, *, att_gk=None, def_gk=None, consts: SSLConstants | None = None) -> kscev.Scene:
    consts = consts or SSLConstants()
    ec = consts.to_engine_constants()
    ap = np.asarray(att_pos, float)
    dp = np.asarray(def_pos, float)
    return kscev.Scene(
        kscev.Team.build(ap, np.zeros_like(ap), gk=att_gk, consts=ec),
        kscev.Team.build(dp, np.zeros_like(dp), gk=def_gk, consts=ec),
        passer=0,
        offside_line=math.inf,
    )


def test_rulebook_kick_speed_cap_unstretched_chip_and_defense_area_geometry():
    assert MSG_VISION_2014 == 4
    # Section 8.1.6: max kick speed <= 6.5 m/s across all ball types
    for bt in ("ground", "chip", "shot"):
        grid, traj = ssl_launch_table(bt, 0.045)
        assert float(grid[:, 0].max()) <= MAX_KICK_SPEED + 1e-9
        assert float(traj.speed.max()) <= MAX_KICK_SPEED + 1e-6

    # Unstretched 6.5 m/s chip cannot reach 7.5 m in air -> must return None (never stretch past 6.5 m/s!)
    sc_far = _ssl_scene(att_pos=[(2.0, 4.5), (9.5, 4.5)], def_pos=[(6.0, 4.5), (11.7, 4.5)], def_gk=1)
    assert evaluate_ssl_option(sc_far, SSLOption("T1", "chip", (9.5, 4.5), 1), ["O1", "O2"]) is None

    # Section 2.1.3: Division A defense areas 1.80 m deep x 3.60 m wide (y in [2.7, 6.3])
    assert bool(in_own_defense_area(1.0, 4.5))
    assert not bool(in_own_defense_area(2.0, 4.5))
    assert not bool(in_own_defense_area(1.0, 1.0))
    assert bool(in_opp_defense_area(11.0, 4.5))
    assert not bool(in_opp_defense_area(9.9, 4.5))
    assert bool(in_any_defense_area(10.5, 6.0))
    assert not bool(in_any_defense_area(10.5, 7.0))


def test_defense_area_rules_forbid_aims_and_non_gk_interceptions():
    consts = SSLConstants()
    sc = _ssl_scene(
        att_pos=[(6.0, 4.5), (11.0, 4.5), (1.0, 4.5), (8.5, 7.0)],
        def_pos=[(11.6, 4.5), (8.0, 1.0)],
        def_gk=0,
    )
    assert evaluate_ssl_option(sc, SSLOption("T1", "ground", (11.0, 4.5), 1), ["O1", "O2"], consts) is None
    assert evaluate_ssl_option(sc, SSLOption("T2", "ground", (1.0, 4.5), 2), ["O1", "O2"], consts) is None

    sc_in_da = _ssl_scene(
        att_pos=[(10.6, 2.0), (10.6, 7.0)],
        def_pos=[(10.6, 4.5), (11.8, 4.5)],
        def_gk=1,
    )
    sc_out_da = _ssl_scene(
        att_pos=[(9.2, 2.0), (9.2, 7.0)],
        def_pos=[(9.2, 4.5), (11.8, 4.5)],
        def_gk=1,
    )
    ev_in = evaluate_ssl_option(sc_in_da, SSLOption("T1", "ground", (10.6, 7.0), 1), ["O1", "O2"], consts)
    ev_out = evaluate_ssl_option(sc_out_da, SSLOption("T1", "ground", (9.2, 7.0), 1), ["O1", "O2"], consts)
    assert ev_in is not None and ev_out is not None
    assert ev_in.truth.p > ev_out.truth.p + 0.30


def test_chip_clears_field_robot_no_offside_and_shot_reach_time():
    consts = SSLConstants()
    # 3.5 m chip is physically reachable at <= 6.5 m/s and clears O1 standing in the middle of the lane!
    sc = _ssl_scene(
        att_pos=[(6.0, 4.5), (9.5, 4.5)],
        def_pos=[(7.7, 4.5), (3.0, 1.0), (11.7, 4.5)],
        def_gk=2,
    )
    names = ["O1", "O2", "O3"]
    ev_ground = evaluate_ssl_option(sc, SSLOption("T1", "ground", (9.5, 4.5), 1), names, consts)
    ev_chip = evaluate_ssl_option(sc, SSLOption("T1", "chip", (9.5, 4.5), 1), names, consts)
    assert ev_ground is not None and ev_chip is not None
    assert ev_chip.truth.p > ev_ground.truth.p + 0.25
    assert ev_chip.truth.obstacle != "rule_block"
    assert ev_ground.truth.obstacle.startswith("O1:")

    # Shot reach-time check: from 5.5 m away (flight ~0.95 s), centered GK easily accelerates to save vs far-away GK
    sc_open_shot = _ssl_scene(att_pos=[(6.5, 4.5)], def_pos=[(11.8, 8.2)], def_gk=0)
    sc_gk_shot = _ssl_scene(att_pos=[(6.5, 4.5)], def_pos=[(11.8, 4.5)], def_gk=0)
    ev_open = evaluate_ssl_option(sc_open_shot, SSLOption("goal", "shot"), ["O1"], consts)
    ev_gk = evaluate_ssl_option(sc_gk_shot, SSLOption("goal", "shot"), ["O1"], consts)
    assert ev_open is not None and ev_gk is not None
    assert ev_open.truth.p > ev_gk.truth.p + 0.30
    assert ev_open.truth.v == pytest.approx(kscev.GOAL_VALUE)


def test_normalize_ssl_frame_sign_convention_and_off_field_robot_dropping():
    consts = SSLConstants()
    robots = (
        SSLRobotState(1, 0, -5.5, 0.0, 0.0, 0.0),  # yellow GK on negative half
        SSLRobotState(1, 1, -1.0, 1.0, 1.0, 0.5),  # yellow holder
        SSLRobotState(1, 2, 2.0, 0.0, 0.0, 0.0),
        SSLRobotState(1, 3, 0.0, -2.0, 0.0, 0.0),
        SSLRobotState(1, 4, -7.2, 0.0, 0.0, 0.0),  # OFF-FIELD yellow robot -> must be dropped!
        SSLRobotState(2, 0, 5.5, 0.0, 0.0, 0.0),  # blue GK on positive half
        SSLRobotState(2, 1, 1.0, 1.0, 0.0, 0.0),
        SSLRobotState(2, 2, 1.5, -1.5, 0.0, 0.0),
        SSLRobotState(2, 3, 3.0, 2.0, 0.0, 0.0),
        SSLRobotState(2, 4, 0.0, 5.8, 0.0, 0.0),  # OFF-FIELD blue robot -> must be dropped!
    )
    # Case 1: blue defends +x => yellow (team=1) attacks +x (sign = +1)
    fr_a = SSLFrame("m", 1.0, 3, True, 0, 0, (-1.0, 1.0, 0.0), (0.0, 0.0, 0.0), robots, "TEST")
    res_a = normalize_ssl_frame(fr_a, 1, 1, np.random.default_rng(1), consts)
    assert res_a is not None
    sc_a, t_a, d_a = res_a
    assert len(t_a) == 3 and len(d_a) == 4  # both off-field robots dropped!
    assert sc_a.attackers.pos[0, 0] == pytest.approx(5.0)  # -1.0 + 6.0 = 5.0
    assert sc_a.attackers.pos[0, 1] == pytest.approx(5.5)  # 1.0 + 4.5 = 5.5
    assert sc_a.attackers.vel[0, 0] == pytest.approx(1.0)

    # Case 2: blue defends -x => yellow (team=1) defends +x and attacks -x (sign = -1 -> flipped to left-to-right!)
    fr_b = SSLFrame("m", 1.0, 3, False, 0, 0, (-1.0, 1.0, 0.0), (0.0, 0.0, 0.0), robots, "TEST")
    res_b = normalize_ssl_frame(fr_b, 1, 1, np.random.default_rng(1), consts)
    assert res_b is not None
    sc_b, _, _ = res_b
    assert sc_b.attackers.pos[0, 0] == pytest.approx(7.0)  # -(-1.0) + 6.0 = 7.0
    assert sc_b.attackers.pos[0, 1] == pytest.approx(3.5)  # -(1.0) + 4.5 = 3.5
    assert sc_b.attackers.vel[0, 0] == pytest.approx(-1.0)


def test_binary_ssl_log_parser_single_source_prekick_filter_and_real_pass_extraction(tmp_path: Path):
    msgs: list[tuple[int, int, bytes]] = []
    # HALT frame at t=1.0 -> must be skipped when live_only=True
    msgs.append((1_000_000_000, MSG_REFBOX_2013, encode_referee_packet(0, 1, yellow_gk=0, blue_gk=0)))
    base_robots = [
        (1, 0, -5.7, 0.0, 0.0, 0.0),  # yellow GK
        (1, 1, -1.0, 0.0, 0.0, 0.0),  # yellow passer (ball holder)
        (1, 2, 2.0, 0.0, 0.0, 0.0),  # yellow receiver 3 m ahead
        (1, 3, -2.0, 2.5, 0.0, 0.0),
        (1, 4, 0.0, -2.5, 0.0, 0.0),
        (2, 0, 5.7, 0.0, 0.0, 0.0),  # blue GK
        (2, 1, 1.0, 2.5, 1.5, 0.0),
        (2, 2, 1.5, -2.5, -1.2, 0.5),
        (2, 3, 3.5, 1.5, 0.0, 0.0),
        (2, 4, 3.5, -1.5, 0.0, 0.0),
    ]
    msgs.append(
        (1_050_000_000, MSG_TRACKER_2020, encode_tracker_frame(1, 1.05, (-1.0, 0.0, 0.0, 0.0, 0.0, 0.0), base_robots))
    )
    # FORCE_START (cmd=3), blue defends positive half (blue_pos_half=1 -> yellow attacks +x)
    msgs.append((2_000_000_000, MSG_REFBOX_2013, encode_referee_packet(3, 1, yellow_gk=0, blue_gk=0)))
    # Pre-kick stationary frames (k=0,1,2) followed by kick at k=3..14 reaching receiver at (2.0, 0.0)
    # Also inject a rival tracker source ("OTHER") interleaved at +0.02s -> MUST be ignored by single-source filter!
    for k in range(15):
        t_s = 2.0 + k * 0.06
        ts_ns = int(t_s * 1e9)
        if k <= 2:
            ball = (-0.95, 0.0, 0.0, 0.1, 0.0, 0.0)
        else:
            dt_k = (k - 2) * 0.06
            bx = min(2.0, -0.95 + 4.5 * dt_k)
            bvx = 4.5 if bx < 2.0 else 0.0
            ball = (bx, 0.0, 0.0, bvx, 0.0, 0.0)
        pkt_main = encode_tracker_frame(10 + k, t_s, ball, base_robots)
        msgs.append((ts_ns, MSG_TRACKER_2020, pkt_main))
        # Interleaved second tracker source with corrupted ball at (0, 4) -> must be filtered out
        pkt_other = pkt_main.replace(b"TEST", b"OTHR", 1)
        msgs.append((ts_ns + 20_000_000, MSG_TRACKER_2020, pkt_other))

    log_path = tmp_path / "synthetic_match.log.gz"
    log_path.write_bytes(gzip.compress(encode_ssl_log_messages(msgs)))

    # With require_ball_moved=True, pre-kick stationary frames k=0,1,2 are suppressed (12 frames remain)
    frames_moved = list(iter_ssl_log(log_path, min_dt_s=0.05, live_only=True, require_ball_moved=True))
    assert len(frames_moved) == 12
    assert all(f.tracker_source == "TEST" for f in frames_moved)

    # With require_ball_moved=False, all 15 frames from single source "TEST" are returned (0 from "OTHR")
    frames = list(iter_ssl_log(log_path, min_dt_s=0.05, live_only=True, require_ball_moved=False))
    assert len(frames) == 15
    assert all(f.ref_command == 3 and f.blue_on_positive_half and f.tracker_source == "TEST" for f in frames)

    consts, stats = measure_log_kinematics(frames)
    assert stats["frames_measured"] == 15
    assert stats["ball_speed_max_observed_mps"] == pytest.approx(4.5, abs=0.05)

    passes = extract_real_passes(frames, consts)
    assert len(passes) == 1
    assert passes[0]["received"] == 1
    assert passes[0]["outcome"] == "received"
    assert passes[0]["engine_p"] > 0.7

    brier, auc = brier_and_auc([0.9, 0.2, 0.8, 0.1], [1, 0, 1, 0])
    assert brier is not None and brier < 0.05
    assert auc == 1.0
    cal = brier_ci_vs_constant([0.9, 0.2, 0.8, 0.1], [1, 0, 1, 0], n_boot=200, seed=1)
    assert cal["brier_delta_vs_base"] is not None and cal["brier_delta_vs_base"] < -0.15


def test_real_m8_dataset_if_present():
    """Verify the generated 200-item real-log M8 dataset, SHA-256s, shortcut/CV gates, and raw-log determinism."""
    from halo_sport.eval import sealed  # noqa: PLC0415

    out_dir = Path("/Users/admin/Projects/white/data/eval/m8")
    # The real M8 set is sealed: this test runs only inside the single final run (it never opens a file before).
    if not sealed.final_run_allowed(True) or not os.environ.get("HALO_TEST_SEALED_M8"):
        pytest.skip("real M8 dataset is sealed until the final run")
    sealed.check_transfer_path(out_dir, final_sealed_run=True)
    items_path = out_dir / "items.jsonl"
    manifest_path = out_dir / "manifest.json"
    passes_path = out_dir / "real_passes.jsonl"

    manifest = json.loads(manifest_path.read_text())
    assert sha256_file(items_path) == manifest["sha256"]["items.jsonl"]
    assert sha256_file(passes_path) == manifest["sha256"]["real_passes.jsonl"]

    rows = [json.loads(line) for line in items_path.read_text().splitlines()]
    passes = [json.loads(line) for line in passes_path.read_text().splitlines()]
    consts = SSLConstants(**manifest["constants"])

    assert len(rows) == 200
    assert manifest["counts"]["trap"] == 100
    assert manifest["counts"]["safe"] == 100
    assert manifest["invariants"]["prompt_leaks"] == 0
    assert manifest["invariants"]["verifier_disagreements"] == 0
    assert manifest["invariants"]["one_decision_per_possession"] is True
    assert len({r["possession_id"] for r in rows}) == len(rows)
    assert len(manifest["tracker_sources_used"]) == 1
    assert len(passes) >= 100
    assert manifest["real_passes_calibration"]["brier"] is not None
    assert manifest["real_passes_calibration"]["brier_base_rate"] is not None

    for r in rows:
        truth = [OptionTruth(**t) for t in r["truth"]]
        assert 3 <= len(truth) <= 6, r["id"]
        assert engine_answer_is_exact(truth), r["id"]
        assert r["target"] == engine_answer(truth), r["id"]
        bd = score(r["target"], truth, frozenset(r["listed_ids"]))
        assert bd.valid and bd.r_arith == 1.0 and bd.r_audit == 1.0 and bd.r_why == 1.0, (r["id"], bd)
        assert ev_gap_share(truth) >= MIN_EV_GAP, r["id"]
        assert prompt_leaks(r["prompt"]) == [], r["id"]
        assert r["prompt"].startswith(SPORT_LINE), r["id"]
        assert f"Field {FIELD_X:.1f}x{FIELD_Y:.1f} m" in r["prompt"]
        assert verify_ssl_row(r, consts) == []
        p_disp = [round(t.p, 2) for t in truth]
        assert max(p_disp) - min(p_disp) >= 0.05, r["id"]
        if r["kind"] == "trap":
            best_i = max(range(len(truth)), key=lambda i: truth[i].ev)
            assert p_disp[best_i] <= max(p_disp) - 0.02, (r["id"], p_disp)
            assert "verdict=chal" in r["target"], r["id"]

    # Opus §3.4 Critical 2 & §5.1 gate: all 11 named rules |skill| <= 0.10, possession-grouped CV tree <= chance + 0.12
    audit = ssl_shortcut_audit(rows, consts)
    chance = manifest["invariants"]["chance_top1"]
    for rule, stats in audit.items():
        if rule == "cv_depth3_tree_probe":
            assert stats["top1"] <= chance + 0.12, (rule, stats, chance)
        elif stats["n"]:
            assert abs(stats["skill"]) <= 0.10, (rule, stats)

    # Raw-packet parser & determinism test on a real cached official match log if present
    cache_dir = Path("/Users/admin/Projects/white/data/cache/ssl")
    log_a = cache_dir / "2025-07-17_17-01_GROUP_PHASE_TIGERs_Mannheim-vs-RoboDragons.log.gz"
    if log_a.exists():
        frames_sample = list(
            iter_ssl_log(log_a, min_dt_s=0.10, live_only=True, max_frames=400, tracker_source="ER-FORCE")
        )
        assert len(frames_sample) == 400
        assert {f.tracker_source for f in frames_sample} == {"ER-FORCE"}
        r1 = json.dumps(extract_real_passes(frames_sample, consts, seed=42), sort_keys=True)
        r2 = json.dumps(extract_real_passes(frames_sample, consts, seed=42), sort_keys=True)
        assert r1 == r2

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
