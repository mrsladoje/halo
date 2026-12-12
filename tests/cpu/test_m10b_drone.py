"""Unit, hand-checked, blocker-sweep, counterfactual, and cross-verification tests for M10b Drone (halo_sport/nonsport.py)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from halo_sport import kscev
from halo_sport.causal_tags import CLEAR_MARGIN
from halo_sport.nonsport import (
    DRONE_DOMAIN_LINE,
    DRONE_MIN_HAZARD_DIST,
    DRONE_NFZ_RIM_BUFFER,
    MIN_EV_GAP,
    DroneConstants,
    DroneDropOption,
    NoFlyZone,
    _point_to_segment_dist,
    drone_shortcut_audit,
    ev_gap_share,
    evaluate_drone_option,
    parse_drone_prompt,
    path_hits_no_fly_zone,
    prompt_leaks,
    sha256_file,
    verify_drone_row,
    write_drone_dataset,
)
from halo_sport.reward import OptionTruth, engine_answer, engine_answer_is_exact, score


def _dt(tag: str) -> float:
    return float(tag.split(":")[1][:-1])


def _hazards(pos, vel=None, consts: DroneConstants | None = None) -> kscev.Team:
    consts = consts or DroneConstants()
    pos = np.asarray(pos, float).reshape(-1, 2)
    vel = np.zeros_like(pos) if vel is None else np.asarray(vel, float).reshape(-1, 2)
    return kscev.Team.build(pos, vel, gk=None, consts=consts.to_engine_constants())


def test_hand_checked_literal_margin_and_no_fly_zone_rules():
    """Opus §3.3 Medium: hand-checked literal case (20,34)->(62,34), hazard at (41,34) => margin = 0.2 - 1.5 = -1.300 s."""
    consts = DroneConstants()
    origin = np.array([20.0, 34.0])
    opt_mid = DroneDropOption("D1", (62.0, 34.0), "final", 70.0, 30.0)
    # Hazard sits directly on the midpoint (41, 34), 21 m from origin => drone arrives at 21/14 = 1.50 s,
    # hazard reaches its own position at reaction = 0.20 s => exact margin = 0.20 - 1.50 = -1.300 s.
    ev_mid = evaluate_drone_option(origin, _hazards([(41.0, 34.0)], consts=consts), ["O1"], (), opt_mid, consts)
    assert ev_mid.margin == pytest.approx(-1.300, abs=1e-6)
    assert ev_mid.truth.obstacle == "O1:-1.3s"
    assert ev_mid.truth.p < 0.02

    # No-fly zone checks
    nfzs = (NoFlyZone("NFZ1", 45.0, 34.0, 6.0),)
    hazards = _hazards([(5.0, 5.0), (5.0, 65.0)], consts=consts)
    names = ["O1", "O2"]

    assert path_hits_no_fly_zone(origin, (70.0, 34.0), nfzs)
    ev_cross = evaluate_drone_option(
        origin, hazards, names, nfzs, DroneDropOption("D1", (70.0, 34.0), "final", 80.0, 30.0), consts
    )
    assert ev_cross.truth.obstacle == "rule_block"
    assert ev_cross.truth.downside == "dead"
    assert ev_cross.truth.upside == "direct_win"
    assert ev_cross.truth.p == 0.0
    assert ev_cross.truth.ev == -30.0

    assert path_hits_no_fly_zone(origin, (46.0, 36.0), nfzs)
    ev_in = evaluate_drone_option(
        origin, hazards, names, nfzs, DroneDropOption("D2", (46.0, 36.0), "relay", 35.0, 20.0), consts
    )
    assert (ev_in.truth.obstacle, ev_in.truth.upside, ev_in.truth.downside, ev_in.truth.p) == (
        "rule_block",
        "low",
        "dead",
        0.0,
    )

    assert not path_hits_no_fly_zone(origin, (70.0, 50.0), nfzs)
    ev_ok = evaluate_drone_option(
        origin, hazards, names, nfzs, DroneDropOption("D3", (70.0, 50.0), "final", 80.0, 30.0), consts
    )
    assert ev_ok.truth.obstacle == "clear"
    assert ev_ok.truth.downside == "loss"
    assert ev_ok.truth.p > 0.9


def test_blocker_moved_sweep_monotonic_and_flips_clear_agent_and_rule_block():
    """Seeded blocker-moved perturbation sweep (like tests/cpu/test_causal_tags.py)."""
    consts = DroneConstants()
    origin = np.array([20.0, 34.0])
    opt = DroneDropOption("D1", (62.0, 34.0), "final", 70.0, 30.0)
    names = ["O1", "O2", "O3"]
    rng = np.random.default_rng(42)

    for _ in range(30):
        near = float(rng.uniform(0.0, 4.0))
        far = near + float(rng.uniform(3.0, 12.0))
        h_near = _hazards([(41.0, 34.0 + near), (90.0, 5.0), (90.0, 63.0)], consts=consts)
        h_far = _hazards([(41.0, 34.0 + far), (90.0, 5.0), (90.0, 63.0)], consts=consts)
        ev_near = evaluate_drone_option(origin, h_near, names, (), opt, consts)
        ev_far = evaluate_drone_option(origin, h_far, names, (), opt, consts)
        assert ev_near.truth.obstacle.startswith("O1:"), ev_near
        assert abs(_dt(ev_near.truth.obstacle) - ev_near.margin) <= 0.05 + 1e-9
        assert ev_far.margin > ev_near.margin
        assert ev_far.truth.p >= ev_near.truth.p
        assert ev_far.truth.obstacle == "clear" or (
            ev_far.truth.obstacle.startswith("O1:") and ev_far.margin > ev_near.margin
        )

    h_clear = _hazards([(41.0, 66.0), (90.0, 5.0), (90.0, 63.0)], consts=consts)
    ev_clear = evaluate_drone_option(origin, h_clear, names, (), opt, consts)
    assert ev_clear.truth.obstacle == "clear" and ev_clear.margin > CLEAR_MARGIN

    h_o1_tight = _hazards([(41.0, 36.0), (41.0, 26.0), (90.0, 63.0)], consts=consts)
    h_o2_tight = _hazards([(41.0, 36.0), (41.0, 33.5), (90.0, 63.0)], consts=consts)
    ev_o1 = evaluate_drone_option(origin, h_o1_tight, names, (), opt, consts)
    ev_o2 = evaluate_drone_option(origin, h_o2_tight, names, (), opt, consts)
    assert ev_o1.truth.obstacle.startswith("O1:")
    assert ev_o2.truth.obstacle.startswith("O2:")

    ev_nfz = evaluate_drone_option(origin, h_o1_tight, names, (NoFlyZone("NFZ1", 41.0, 34.0, 4.0),), opt, consts)
    assert ev_nfz.truth.obstacle == "rule_block"
    assert ev_nfz.truth.downside == "dead"
    assert ev_nfz.truth.p == 0.0

    ev_toward = evaluate_drone_option(
        origin,
        _hazards([(41.0, 44.0), (90.0, 5.0), (90.0, 63.0)], [(0.0, -7.0), (0, 0), (0, 0)], consts),
        names,
        (),
        opt,
        consts,
    )
    ev_still = evaluate_drone_option(
        origin,
        _hazards([(41.0, 44.0), (90.0, 5.0), (90.0, 63.0)], [(0.0, 0.0), (0, 0), (0, 0)], consts),
        names,
        (),
        opt,
        consts,
    )
    ev_away = evaluate_drone_option(
        origin,
        _hazards([(41.0, 44.0), (90.0, 5.0), (90.0, 63.0)], [(0.0, 7.0), (0, 0), (0, 0)], consts),
        names,
        (),
        opt,
        consts,
    )
    assert ev_toward.margin < ev_still.margin < ev_away.margin
    assert ev_toward.truth.p < ev_still.truth.p < ev_away.truth.p


def test_m10b_full_100_items_contract_balance_cf_and_prompt_reproducibility(tmp_path: Path):
    manifest = write_drone_dataset(tmp_path, n=100, seed=20261210)
    items_path = tmp_path / "items.jsonl"
    cf_path = tmp_path / "counterfactual_pairs.jsonl"
    rows = [json.loads(line) for line in items_path.read_text().splitlines()]
    cf_pairs = [json.loads(line) for line in cf_path.read_text().splitlines()]

    assert sha256_file(items_path) == manifest["sha256"]["items.jsonl"]
    assert sha256_file(cf_path) == manifest["sha256"]["counterfactual_pairs.jsonl"]
    assert len(rows) == 100
    assert len(cf_pairs) == 50
    assert manifest["counts"]["trap"] == 50
    assert manifest["counts"]["safe"] == 50
    assert manifest["counts"]["audit_verdicts"].get("safe", 0) >= 24
    assert 35 <= manifest["counts"]["best_is_final"] <= 65
    assert manifest["counts"]["items_with_rule_block"] >= 20
    assert manifest["invariants"]["prompt_leaks"] == 0
    assert manifest["invariants"]["verifier_disagreements"] == 0

    # Option count must be balanced across trap & safe (Opus §3.3 High 3)
    for k_str, kv in manifest["counts"]["option_counts_by_kind"].items():
        assert abs(kv["trap"] - kv["safe"]) <= 2, (k_str, kv)

    consts = DroneConstants()
    for r in rows:
        truth = [OptionTruth(**t) for t in r["truth"]]
        assert 3 <= len(truth) <= 5, r["id"]
        assert engine_answer_is_exact(truth), r["id"]
        assert r["target"] == engine_answer(truth), r["id"]
        bd = score(r["target"], truth, frozenset(r["listed_ids"]))
        assert bd.valid and bd.r_arith == 1.0 and bd.r_audit == 1.0 and bd.r_why == 1.0, (r["id"], bd)
        assert ev_gap_share(truth) >= MIN_EV_GAP, r["id"]
        assert prompt_leaks(r["prompt"]) == [], r["id"]
        assert r["prompt"].startswith(DRONE_DOMAIN_LINE), r["id"]
        assert "constant 14.0 m/s from now" in r["prompt"], r["id"]
        assert verify_drone_row(r) == []
        # Check geometry invariants: hazard >= 5 m from origin, off boundaries, NFZ rim buffer >= 0.5 m
        origin, hazards, _, nfzs, opts = parse_drone_prompt(r["prompt"], consts)
        assert float(np.hypot(*(hazards.pos - origin).T).min()) >= DRONE_MIN_HAZARD_DIST - 1e-6, r["id"]
        assert (
            float(hazards.pos[:, 0].min()) >= 5.0 - 1e-6
            and float(hazards.pos[:, 0].max()) <= consts.area_x - 5.0 + 1e-6
        )
        assert (
            float(hazards.pos[:, 1].min()) >= 5.0 - 1e-6
            and float(hazards.pos[:, 1].max()) <= consts.area_y - 5.0 + 1e-6
        )
        for opt in opts:
            for z in nfzs:
                d_z = _point_to_segment_dist(np.array([z.cx, z.cy], float), origin, np.array(opt.aim, float))
                assert abs(d_z - z.radius_m) >= DRONE_NFZ_RIM_BUFFER - 1e-6, (r["id"], d_z, z.radius_m)
        for t in truth:
            if t.obstacle == "rule_block":
                assert t.p == 0.0 and t.downside == "dead" and math.isclose(t.ev, -t.c, abs_tol=1e-9)

    # Opus §3.3 Critical 1 & §5.1 gate: every printed-feature rule |skill| <= 0.10, CV depth-3 tree <= chance + 0.12
    audit = drone_shortcut_audit(rows)
    chance = manifest["invariants"]["chance_top1"]
    for rule in (
        "safest",
        "riskiest_legal",
        "highest_v_legal",
        "final_then_clearance",
        "max_clearance_legal",
        "shortest_legal",
        "lowest_loss_legal",
        "first",
        "last",
    ):
        assert abs(audit[rule]["skill"]) <= 0.10, (rule, audit[rule])
    assert audit["cv_depth3_tree_probe"]["top1"] <= chance + 0.12, (audit["cv_depth3_tree_probe"], chance)

    # Byte-identical reproducibility
    out_a = tmp_path / "det_a"
    out_b = tmp_path / "det_b"
    write_drone_dataset(out_a, n=12, seed=555, write_counterfactuals=False)
    write_drone_dataset(out_b, n=12, seed=555, write_counterfactuals=False)
    assert (out_a / "items.jsonl").read_bytes() == (out_b / "items.jsonl").read_bytes()

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
