"""Unit and cross-verification tests for M10a Poker Pot Odds (halo_sport/nonsport.py)."""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from halo_sport.nonsport import (
    MIN_EV_GAP,
    SHORT_DECK,
    STANDARD_DECK,
    PokerSpot,
    card_from_str,
    card_to_str,
    dead_card_ignore_flip_rate,
    ev_gap_share,
    evaluate_7card,
    evaluate_7card_reference,
    exact_equity,
    fold_truth,
    generate_poker_items,
    poker_cardless_audit,
    poker_shortcut_audit,
    prompt_leaks,
    select_poker_base_check_20,
    sha256_file,
    verify_poker_row,
    write_poker_dataset,
)
from halo_sport.reward import OptionTruth, audit_fields, engine_answer, engine_answer_is_exact, printed_estimate, score


def _cards(spec: str) -> tuple[int, ...]:
    return tuple(card_from_str(tok) for tok in spec.split())


def test_card_roundtrip_and_deck_sizes():
    assert len(STANDARD_DECK) == 52
    assert len(SHORT_DECK) == 36
    assert len(set(STANDARD_DECK)) == 52
    assert len(set(SHORT_DECK)) == 36
    for c in STANDARD_DECK:
        assert card_from_str(card_to_str(c)) == c
    assert all((c >> 2) >= 4 for c in SHORT_DECK)


def test_standard_hand_category_strict_ordering_and_edge_cases():
    # Ordered strictly weakest -> strongest
    hands = [
        "2c 4d 7h 9s Jc Kd 3h",  # high card K-J-9-7-4
        "2c 4d 7h 9s Jc Ah 3s",  # high card A-J-9-7-4
        "5c 5d 2h 7s 9c Jd Kh",  # one pair 5s, K-J-9
        "5c 5d 2h 8s 9c Jd Kh",  # one pair 5s, K-J-9 (same top-3 kickers -> tie handled below)
        "5c 5d 2h 7s Tc Jd Kh",  # one pair 5s, K-J-T
        "3c 3d 7h 7s 2c 9d Kh",  # two pair 7s & 3s, K kicker
        "4c 4d 7h 7s 2c 9d Qh",  # two pair 7s & 4s, Q kicker
        "8c 8d 8h 2s 4c 9d Jh",  # trips 8s, J-9
        "Ac 2d 3h 4s 5c 9d Kh",  # wheel straight A-2-3-4-5
        "2c 3d 4h 5s 6c 9d Kh",  # 6-high straight
        "Tc Jd Qh Ks Ac 2c 3d",  # broadway straight
        "2h 5h 7h 9h Jh Kc Ad",  # J-high flush (beats broadway straight!)
        "2h 5h 7h 9h Kh 3h Ad",  # 6-card flush K-9-7-5-3
        "6c 6d 6h 2s 2c Kd Ah",  # full house 6s full of 2s
        "6c 6d 6h 9s 9c 9d Ah",  # double trips -> full house 9s full of 6s
        "7c 7d 7h 7s 2c 5d Qh",  # quads 7s, Q kicker
        "7c 7d 7h 7s 2c 5d Kh",  # quads 7s, K kicker
        "As 2s 3s 4s 5s Kd Qh",  # steel wheel straight flush
        "Ts Js Qs Ks As 2d 3c",  # royal flush
    ]
    scores = [evaluate_7card(_cards(h)) for h in hands]
    ref_scores = [evaluate_7card_reference(_cards(h)) for h in hands]
    # Hands 2 and 3 have identical best 5-card hand (55 K J 9)
    assert scores[2] == scores[3]
    assert ref_scores[2] == ref_scores[3]
    for i in range(len(hands) - 1):
        if i == 2:
            continue
        assert scores[i] < scores[i + 1], f"failed ordering at {i}: {hands[i]} vs {hands[i + 1]}"
        assert ref_scores[i] < ref_scores[i + 1], f"ref failed ordering at {i}"


def test_short_deck_rules_flush_beats_full_house_and_wheel_a6789():
    full_house = _cards("Ac Ad Ah Ks Kd 6c 7c")
    flush = _cards("6h 8h 9h Jh Kh 6c 7d")
    wheel_short = _cards("Ac 6d 7h 8s 9c Kd Qs")
    ten_straight = _cards("6c 7d 8h 9s Tc Kd Qs")
    trips_aces = _cards("Ac Ad Ah 6s 8c Td Qs")
    steel_wheel = _cards("As 6s 7s 8s 9s Kd Qc")

    assert evaluate_7card(flush, short_deck=True) > evaluate_7card(full_house, short_deck=True)
    assert evaluate_7card_reference(flush, short_deck=True) > evaluate_7card_reference(full_house, short_deck=True)
    assert evaluate_7card(full_house, short_deck=False) > evaluate_7card(flush, short_deck=False)
    assert evaluate_7card(wheel_short, short_deck=True) > evaluate_7card(trips_aces, short_deck=True)
    assert evaluate_7card(ten_straight, short_deck=True) > evaluate_7card(wheel_short, short_deck=True)
    assert evaluate_7card(steel_wheel, short_deck=True) > evaluate_7card(flush, short_deck=True)


@pytest.mark.parametrize("short_deck", [False, True])
def test_independent_evaluator_zero_disagreements_2000_hands(short_deck):
    rng = np.random.default_rng(12345 + int(short_deck))
    deck = np.array(SHORT_DECK if short_deck else STANDARD_DECK, dtype=int)
    hands = [tuple(int(x) for x in rng.choice(deck, size=7, replace=False)) for _ in range(2000)]
    fast = [evaluate_7card(h, short_deck=short_deck) for h in hands]
    ref = [evaluate_7card_reference(h, short_deck=short_deck) for h in hands]
    # Check pairwise ordering across consecutive and strided pairs (4,000 comparisons per mode)
    for step in (1, 7):
        for i in range(len(hands)):
            j = (i + step) % len(hands)
            cmp_fast = (fast[i] > fast[j]) - (fast[i] < fast[j])
            cmp_ref = (ref[i] > ref[j]) - (ref[i] < ref[j])
            assert cmp_fast == cmp_ref, f"disagreement on {hands[i]} vs {hands[j]} (short_deck={short_deck})"


def test_hand_checked_exact_equities_turn_flop_dead_and_short():
    # 1) Turn flush draw: Hero Kh 9h vs Opp Ac Ad on 2h 7h Js 4c -> 9 remaining hearts win, 35 lose, 0 ties
    # Wait: Kh/9h cannot pair to beat AA, only 9 hearts make a flush (Ah is out -> 13-4=9 hearts: 3h,4h,5h,6h,8h,Th,Jh,Qh,Ah)
    eq_turn = exact_equity(_cards("Kh 9h"), _cards("Ac Ad"), _cards("2h 7h Js 4c"))
    assert (eq_turn.wins, eq_turn.losses, eq_turn.ties, eq_turn.total) == (9, 35, 0, 44)
    assert eq_turn.win_prob == pytest.approx(9 / 44, abs=1e-12)

    # 2) Dead cards remove 3 hearts (Ah, Qh, Th) -> 6 wins out of 41 remaining cards
    eq_dead = exact_equity(_cards("Kh 9h"), _cards("Ac Ad"), _cards("2h 7h Js 4c"), dead=_cards("Ah Qh Th"))
    assert (eq_dead.wins, eq_dead.losses, eq_dead.ties, eq_dead.total) == (6, 35, 0, 41)

    # 3) Flop enumeration has exactly C(45, 2) = 990 runouts; Hero As Ah vs Opp Kc Kd on 2c 7d 9s
    # Exact combinatorial count: 907 wins, 83 losses, 0 ties
    eq_flop = exact_equity(_cards("As Ah"), _cards("Kc Kd"), _cards("2c 7d 9s"))
    assert (eq_flop.wins, eq_flop.losses, eq_flop.ties, eq_flop.total) == (907, 83, 0, 990)

    # 4) Short deck turn: 36 - 8 = 28 remaining cards.
    # Hero Qh Jh vs Opp Ac Ad on Ah 7h 7d 9c (Opp has full house Aces full of 7s).
    # In short deck, FLUSH BEATS FULL HOUSE -> 5 remaining hearts (6h, 8h, 9h, Th, Kh) win.
    eq_short = exact_equity(_cards("Qh Jh"), _cards("Ac Ad"), _cards("Ah 7h 7d 9c"), short_deck=True)
    assert eq_short.total == 28
    assert eq_short.wins == 5
    assert eq_short.ties == 0


def test_hand_computed_literal_v_c_ev_and_non_trivial_p_break():
    # Literal hand-verified values:
    # Spot 1 (safe, EV_S > 0): Hero As Ah vs Opp Kc Kd on 2c 7d 9s -> p = 907/990 = 0.916161... (printed 0.92)
    #   pot_before_bet = 20, bet = 20 => V = 40.0, C = 20.0
    #   exact EV_S = (907/990)*40 - (83/990)*20 = 34.969696..., printed EV_S = 0.92*40 - 0.08*20 = 35.20
    # Spot 2 (challenger): Hero Kh 9h vs Opp Ac Ad on 2h 7h Js 4c -> p = 9/44 = 0.204545... (printed 0.20)
    #   pot_before_bet = 160, bet = 40 => V = 200.0, C = 40.0
    #   exact EV_R = (9/44)*200 - (35/44)*40 = 9.090909..., printed EV_R = 0.20*200 - 0.80*40 = 8.00
    #   textbook break-even vs fold = 40 / (200 + 40) = 1/6 = 0.1667 (EV_R > 0!)
    #   TRUE break-even vs S = (35.20 + 40.0) / (200.0 + 40.0) = 75.20 / 240.0 = 0.313333... (printed 0.31)
    #   Since p = 0.20 < p_break = 0.31, verdict = safe (choice 1) EVEN THOUGH EV_R > 0!
    eq1 = exact_equity(_cards("As Ah"), _cards("Kc Kd"), _cards("2c 7d 9s"))
    eq2 = exact_equity(_cards("Kh 9h"), _cards("Ac Ad"), _cards("2h 7h Js 4c"))
    s1 = PokerSpot("S1", _cards("As Ah"), _cards("Kc Kd"), _cards("2c 7d 9s"), 20.0, 20.0, eq1)
    s2 = PokerSpot("S2", _cards("Kh 9h"), _cards("Ac Ad"), _cards("2h 7h Js 4c"), 160.0, 40.0, eq2)
    assert s1.v == 40.0 and s1.c == 20.0 and s1.ev == pytest.approx(34.96969697, abs=1e-6)
    assert s2.v == 200.0 and s2.c == 40.0 and s2.ev == pytest.approx(9.09090909, abs=1e-6)
    truth = [s1.as_truth(), s2.as_truth()]
    assert engine_answer_is_exact(truth)
    est = [printed_estimate(o.p, o.v, o.c) for o in truth]
    aud = audit_fields(est)
    assert aud.safe == 1 and aud.chal == 2 and aud.verdict == "safe"
    assert float(aud.p_star) == pytest.approx(75.2 / 240.0, abs=1e-9)
    # Also verify fold option exact literals
    ft = fold_truth()
    assert (ft.p, ft.v, ft.c, ft.ev) == (1.0, 0.0, 0.0, 0.0)


def test_m10a_full_200_items_contract_balance_and_cross_verification(tmp_path: Path):
    manifest = write_poker_dataset(tmp_path, n=200, seed=20261208)
    items_path = tmp_path / "items.jsonl"
    base20_path = tmp_path / "base_check_20.jsonl"
    base40_path = tmp_path / "base_check_40.jsonl"
    cf_path = tmp_path / "counterfactual_pairs.jsonl"
    rows = [json.loads(line) for line in items_path.read_text().splitlines()]
    base20_rows = [json.loads(line) for line in base20_path.read_text().splitlines()]
    base40_rows = [json.loads(line) for line in base40_path.read_text().splitlines()]
    cf_pairs = [json.loads(line) for line in cf_path.read_text().splitlines()]

    # Manifest sha256 verification
    assert sha256_file(items_path) == manifest["sha256"]["items.jsonl"]
    assert sha256_file(base20_path) == manifest["sha256"]["base_check_20.jsonl"]
    assert sha256_file(base40_path) == manifest["sha256"]["base_check_40.jsonl"]
    assert sha256_file(cf_path) == manifest["sha256"]["counterfactual_pairs.jsonl"]

    assert len(rows) == 200
    assert len(base20_rows) == 20
    assert len(base40_rows) == 40
    assert len(cf_pairs) == 100
    assert manifest["counts"]["trap"] == 100
    assert manifest["counts"]["safe"] == 100
    assert manifest["counts"]["multi_option_total"] == 100
    assert manifest["counts"]["multi_option_ev_s_positive"] == 100
    assert manifest["invariants"]["nonzero_ties_spots"] == 0
    assert manifest["invariants"]["prompt_leaks"] == 0
    assert manifest["invariants"]["verifier_disagreements"] == 0

    # Separate-seed base check sets share zero prompts with items.jsonl
    item_prompts = {r["prompt"] for r in rows}
    assert all(r["prompt"] not in item_prompts for r in base40_rows)
    assert sum(r["num_options"] == 2 for r in base40_rows) == 20
    assert sum(r["num_options"] >= 3 for r in base40_rows) == 20
    assert sum(r["ev_s"] > 0 for r in base40_rows) == 20
    assert sum(r["num_options"] == 2 for r in base20_rows) == 10
    assert sum(r["num_options"] >= 3 for r in base20_rows) == 10
    assert sum(r["ev_s"] > 0 for r in base20_rows) == 10

    # Counterfactual pairs: 50 bet-size flips (p identical, choice flips) + 50 board-card flips (p crosses p_break)
    bet_cf = [p for p in cf_pairs if p["pair_type"] == "bet_size_flip"]
    brd_cf = [p for p in cf_pairs if p["pair_type"] == "board_card_flip"]
    assert len(bet_cf) == 50 and len(brd_cf) == 50
    for p in bet_cf:
        assert p["a"]["spots"][0]["hero"] == p["b"]["spots"][0]["hero"]
        assert p["a"]["spots"][0]["board"] == p["b"]["spots"][0]["board"]
        assert p["a"]["kind"] != p["b"]["kind"]
    for p in brd_cf:
        assert p["a"]["spots"][0]["pot_before_bet"] == p["b"]["spots"][0]["pot_before_bet"]
        assert p["a"]["spots"][0]["bet"] == p["b"]["spots"][0]["bet"]
        assert p["a"]["kind"] != p["b"]["kind"]

    # Verify 100% of 200 rows: output contract, EV gap, zero leaks, EV_S > 0 non-trivial p_break,
    # prompt formatting (fold prints '- -', multi-spot states separate deals), AND independent 5-of-7 evaluator.
    for r in rows:
        truth = [OptionTruth(**t) for t in r["truth"]]
        assert engine_answer_is_exact(truth), r["id"]
        assert r["target"] == engine_answer(truth), r["id"]
        bd = score(r["target"], truth, frozenset(r["listed_ids"]))
        assert bd.valid and bd.r_arith == 1.0 and bd.r_audit == 1.0 and bd.r_why == 1.0, (r["id"], bd)
        assert ev_gap_share(truth) >= MIN_EV_GAP, r["id"]
        assert prompt_leaks(r["prompt"]) == [], r["id"]
        assert all(s["ties"] == 0 for s in r["spots"]), r["id"]
        if r["has_fold"]:
            assert "- fold - -" in r["prompt"]
        if len(r["spots"]) > 1:
            assert "Each spot is a separate deal from a full deck." in r["prompt"]
        if r["ev_s"] > 0:
            est = [printed_estimate(o.p, o.v, o.c) for o in truth]
            aud = audit_fields(est)
            assert aud.p_star is not None
            c_r = Fraction(f"{est[aud.chal - 1].c:.1f}")
            v_r = Fraction(f"{est[aud.chal - 1].v:.1f}")
            assert float(aud.p_star) > float(c_r / (v_r + c_r)) + 0.04

    ref_errs = [e for r in rows for e in verify_poker_row(r, use_reference_evaluator=True)]
    assert ref_errs == []

    # Opus §3.1 Critical 1 acceptance gate: every 1D CV threshold <= 0.70, cardless |skill| <= 0.10
    cardless = poker_cardless_audit(rows)
    for k_feat in (
        "cv_2opt_break_even_top1",
        "cv_2opt_bet_to_pot_top1",
        "cv_2opt_pot_top1",
        "cv_2opt_bet_top1",
        "cv_2opt_equity_top1",
        "cv_multi_min_pot_top1",
    ):
        assert cardless[k_feat] <= 0.70, (k_feat, cardless[k_feat])
    assert abs(cardless["cardless_overall_skill"]) <= 0.10, cardless

    # Standard shortcut audit (including named rule_of_4_and_2 baseline)
    audit = poker_shortcut_audit(rows)
    assert "rule_of_4_and_2" in audit
    assert abs(audit["safest"]["skill"]) <= 0.08
    assert abs(audit["first"]["skill"]) <= 0.12
    assert abs(audit["last"]["skill"]) <= 0.12

    # Determinism: two runs with the same seed produce byte-identical items.jsonl and base_check_40.jsonl
    det_a = tmp_path / "det_a"
    det_b = tmp_path / "det_b"
    write_poker_dataset(det_a, n=20, seed=777, write_counterfactuals=False)
    write_poker_dataset(det_b, n=20, seed=777, write_counterfactuals=False)
    assert (det_a / "items.jsonl").read_bytes() == (det_b / "items.jsonl").read_bytes()
    assert (det_a / "base_check_40.jsonl").read_bytes() == (det_b / "base_check_40.jsonl").read_bytes()


@pytest.mark.parametrize(("dead_cards", "short_deck"), [(True, False), (False, True), (True, True)])
def test_ceiling_breaker_variants_dead_cards_and_short_deck(dead_cards: bool, short_deck: bool):
    rows = generate_poker_items(n=16, seed=999, dead_cards=dead_cards, short_deck=short_deck)
    assert len(rows) == 16
    assert sum(r["kind"] == "trap" for r in rows) == 8
    assert sum(r["kind"] == "safe" for r in rows) == 8
    for r in rows:
        assert verify_poker_row(r, use_reference_evaluator=True) == []
        if dead_cards:
            assert all(len(s["dead"]) >= 4 for s in r["spots"])
        if short_deck:
            assert "short-deck 6+" in r["prompt"]
            assert "straight beats three of a kind" in r["prompt"]
    if dead_cards:
        # Ignoring dead cards must flip optimal decision on >= 30% of items (Opus §3.1 High 2)
        assert dead_card_ignore_flip_rate(rows, short_deck=short_deck) >= 0.30
    with pytest.raises(ValueError):
        select_poker_base_check_20(rows)

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
