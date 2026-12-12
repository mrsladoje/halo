"""The decision parser, the audit rule, and the reward formula of PRD §6.3, on hand-made and seeded answers."""

import math
import random
from dataclasses import replace
from fractions import Fraction

import pytest

from halo_sport.reward import (
    INVALID_REWARD,
    SYSTEM_PROMPT,
    AuditFields,
    OptionEstimate,
    OptionTags,
    OptionTruth,
    RewardConfig,
    RewardWeights,
    _exact,
    audit_fields,
    audit_score,
    best_index,
    engine_answer,
    engine_answer_is_exact,
    printed_estimate,
    score,
    signed_log,
    signed_two_decimals,
    why_score,
)

LISTED = frozenset({"O3", "O7"})
TRUTH = [
    OptionTruth(0.89, 4.2, 1.1, 0.89 * 4.2 - 0.11 * 1.1, False, "clear", "low", "loss", "T2"),
    OptionTruth(0.48, 19.5, 3.4, 0.48 * 19.5 - 0.52 * 3.4, False, "O3:+0.2s", "high:3", "exposed:2", "ahead:T5"),
    OptionTruth(0.0, 12.0, 2.0, -2.0, False, "rule_block", "open", "dead", "space:box"),
    OptionTruth(0.06, 100.0, -1.0, 6.0 + 0.94, True, "O7:-0.1s", "direct_win", "net_pos", "goal"),
]
LINES = [
    "1 T2 clear low loss 0.89 4.2 1.1 3.62",
    "2 ahead:T5 O3:+0.2s high:3 exposed:2 0.48 19.5 3.4 7.59",
    "3 space:box rule_block open dead 0.00 12.0 2.0 -2.00",
    "4 goal O7:-0.1s direct_win net_pos 0.06 100.0 -1.0 6.94",
    "audit safe=1 chal=2 p=0.48 ratio=7.02/22.90 p_break=0.31 verdict=chal",
    "choice 2",
]


def _block(*lines: str) -> str:
    return "\n".join(["<decision>", *lines, "</decision>"])


def _with(index: int, line: str | None) -> str:
    lines = list(LINES)
    if line is None:
        del lines[index]
    else:
        lines[index] = line
    return _block(*lines)


def test_system_prompt_is_the_prd_sentence():
    assert SYSTEM_PROMPT == (
        "Answer in decision format: one line per option (id target obstacle upside downside p v c ev), "
        "then the audit line, then the choice."
    )


def test_prd_example_parses_and_scores_full_marks():
    result = score(_block(*LINES), TRUTH, LISTED)
    assert result.valid, result.reason
    assert result.choice == 2
    assert (result.r_p, result.r_vc, result.r_why, result.r_arith, result.r_audit) == (1.0, 1.0, 1.0, 1.0, 1.0)
    assert result.r_choice == pytest.approx(1.0, abs=1e-6)
    assert result.reward == pytest.approx(1.0, abs=1e-6)


def test_three_option_example_parses():
    truth = TRUTH[:3]
    lines = [*LINES[:3], LINES[4], LINES[5]]
    result = score(_block(*lines), truth, frozenset({"O3"}))
    assert result.valid, result.reason
    assert result.r_audit == 1.0


def test_engine_answer_writes_the_prd_example():
    assert engine_answer(TRUTH) == _block(*LINES)


INVALID = {
    "no block": "no block at all",
    "two blocks": _block(*LINES) + "\n" + _block(*LINES),
    "text after block": _block(*LINES) + " trailing",
    "empty block": _block(),
    "missing id": _with(2, None),
    "duplicate id": _with(2, LINES[1]),
    "extra id": _block(*LINES[:4], "5 T9 clear low loss 0.50 1.0 1.0 0.00", *LINES[4:]),
    "id out of range": _with(2, "5 T9 rule_block open dead 0.00 12.0 2.0 -2.00"),
    "line missing a field": _with(0, "1 T2 clear low 0.89 4.2 1.1 3.62"),
    "unknown obstacle word": _with(0, "1 T2 blocked low loss 0.89 4.2 1.1 3.62"),
    "unsigned dt": _with(1, "2 ahead:T5 O3:0.2s high:3 exposed:2 0.48 19.5 3.4 7.59"),
    "dt without unit": _with(1, "2 ahead:T5 O3:+0.2 high:3 exposed:2 0.48 19.5 3.4 7.59"),
    "malformed agent id": _with(1, "2 ahead:T5 3O:+0.2s high:3 exposed:2 0.48 19.5 3.4 7.59"),
    "unlisted agent id": _with(1, "2 ahead:T5 O9:+0.2s high:3 exposed:2 0.48 19.5 3.4 7.59"),
    "non-finite dt": _with(1, f"2 ahead:T5 O3:+{'9' * 400}s high:3 exposed:2 0.48 19.5 3.4 7.59"),
    "unknown upside word": _with(0, "1 T2 clear mid loss 0.89 4.2 1.1 3.62"),
    "high with zero": _with(1, "2 ahead:T5 O3:+0.2s high:0 exposed:2 0.48 19.5 3.4 7.59"),
    "high without count": _with(1, "2 ahead:T5 O3:+0.2s high exposed:2 0.48 19.5 3.4 7.59"),
    "downside word as upside": _with(0, "1 T2 clear loss loss 0.89 4.2 1.1 3.62"),
    "unknown downside word": _with(0, "1 T2 clear low lost 0.89 4.2 1.1 3.62"),
    "exposed with zero": _with(1, "2 ahead:T5 O3:+0.2s high:3 exposed:0 0.48 19.5 3.4 7.59"),
    "exposed with fraction": _with(1, "2 ahead:T5 O3:+0.2s high:3 exposed:1.5 0.48 19.5 3.4 7.59"),
    "missing audit line": _with(4, None),
    "unparseable audit": _with(4, "audit safe=1 chal=2 p=0.48 ratio=7.02/22.90 p_break=0.31 verdict=maybe"),
    "audit field missing": _with(4, "audit safe=1 chal=2 p_break=0.31 verdict=chal"),
    "audit safe equals chal": _with(4, "audit safe=2 chal=2 p=0.48 ratio=7.02/22.90 p_break=0.31 verdict=chal"),
    "audit unlisted id": _with(4, "audit safe=1 chal=5 p=0.48 ratio=7.02/22.90 p_break=0.31 verdict=chal"),
    "audit p outside [0, 1]": _with(4, "audit safe=1 chal=2 p=1.48 ratio=7.02/22.90 p_break=0.31 verdict=chal"),
    "audit p_break malformed": _with(4, "audit safe=1 chal=2 p=0.48 ratio=7.02/22.90 p_break=<0.10 verdict=chal"),
    "audit p_break non-finite": _with(4, "audit safe=1 chal=2 p=0.48 ratio=7.02/22.90 p_break=1e999 verdict=chal"),
    "audit after choice": _block(*LINES[:4], LINES[5], LINES[4]),
    "line without target": _with(0, "1 clear low loss 0.89 4.2 1.1 3.62"),
    "wrong option's target": _with(2, "3 ahead:T5 rule_block open dead 0.00 12.0 2.0 -2.00"),
    "line copied from another option": _with(2, "3 ahead:T5 O3:+0.2s high:3 exposed:2 0.48 19.5 3.4 7.59"),
    "audit ratio missing": _with(4, "audit safe=1 chal=2 p=0.48 p_break=0.31 verdict=chal"),
    "audit ratio without denominator": _with(4, "audit safe=1 chal=2 p=0.48 ratio=7.02 p_break=0.31 verdict=chal"),
    "audit ratio after p_break": _with(4, "audit safe=1 chal=2 p=0.48 p_break=0.31 ratio=7.02/22.90 verdict=chal"),
    "audit ratio non-finite": _with(4, "audit safe=1 chal=2 p=0.48 ratio=1e999/22.90 p_break=0.31 verdict=chal"),
    "missing choice": _with(5, None),
    "unlisted choice": _with(5, "choice 5"),
    "choice zero": _with(5, "choice 0"),
    "probability above 1": _with(0, "1 T2 clear low loss 1.20 4.2 1.1 3.62"),
    "probability below 0": _with(0, "1 T2 clear low loss -0.10 4.2 1.1 3.62"),
    "negative value": _with(0, "1 T2 clear low loss 0.89 -4.2 1.1 3.62"),
    "negative cost on a pass": _with(0, "1 T2 clear low loss 0.89 4.2 -1.1 3.62"),
    "nan number": _with(0, "1 T2 clear low loss 0.89 4.2 1.1 nan"),
    "infinite number": _with(0, "1 T2 clear low loss 0.89 4.2 1e999 3.62"),
    # Past float precision: float() rounds these to 1.0 or -0.0, so the check reads the written decimal (review r3).
    "audit p just above 1": _with(4, "audit safe=1 chal=2 p=1.0000000000000001 ratio=7.02/22.90 p_break=0.31 verdict=chal"),
    "audit p tiny negative": _with(4, "audit safe=1 chal=2 p=-1e-400 ratio=7.02/22.90 p_break=0.31 verdict=chal"),
    "audit p negative huge exponent": _with(4, "audit safe=1 chal=2 p=-1e-1000000 ratio=7.02/22.90 p_break=0.31 verdict=chal"),
    "audit p_break just above 1": _with(4, "audit safe=1 chal=2 p=0.48 ratio=7.02/22.90 p_break=1.0000000000000001 verdict=chal"),
    "audit p_break tiny negative": _with(4, "audit safe=1 chal=2 p=0.48 ratio=7.02/22.90 p_break=-1e-1000000 verdict=chal"),
    "probability just above 1": _with(0, "1 T2 clear low loss 1.0000000000000001 4.2 1.1 3.62"),
    "probability long mantissa above 1": _with(0, f"1 T2 clear low loss 1.{'0' * 500}1 4.2 1.1 3.62"),
    "probability tiny negative": _with(0, "1 T2 clear low loss -1e-1000000 4.2 1.1 3.62"),
    "value tiny negative": _with(0, "1 T2 clear low loss 0.89 -1e-1000000 1.1 3.62"),
    "value tiny negative short exponent": _with(0, "1 T2 clear low loss 0.89 -1e-400 1.1 3.62"),
    "pass cost tiny negative": _with(0, "1 T2 clear low loss 0.89 4.2 -1e-1000000 3.62"),
    "pass cost tiny negative short exponent": _with(0, "1 T2 clear low loss 0.89 4.2 -1e-400 3.62"),
}


@pytest.mark.parametrize("text", INVALID.values(), ids=INVALID.keys())
def test_contract_breaches_score_minus_one(text):
    result = score(text, TRUTH, LISTED)
    assert result.reward == INVALID_REWARD
    assert not result.valid
    assert result.reason


def test_truncated_answer_scores_minus_one():
    assert score(_block(*LINES), TRUTH, LISTED, truncated=True).reward == INVALID_REWARD


@pytest.mark.parametrize("weights", [RewardWeights(), RewardWeights.choice_only()])
def test_invalid_rule_holds_in_both_arms(weights):
    config = RewardConfig(weights=weights)
    assert score(INVALID["duplicate id"], TRUTH, LISTED, config).reward == INVALID_REWARD
    assert score(_block(*LINES), TRUTH, LISTED, config, truncated=True).reward == INVALID_REWARD


def test_fewer_than_two_options_is_a_caller_error():
    with pytest.raises(ValueError):
        score(_block(LINES[0], "choice 1"), TRUTH[:1])
    with pytest.raises(ValueError):
        audit_fields([OptionEstimate(0.5, 1.0, 1.0, 0.0)])


def test_only_listed_agent_ids_are_valid():
    # PRD §6.3: an <agent_id> not listed in the prompt scores R = -1; a caller with no listed agents accepts none
    text = _with(1, "2 ahead:T5 O9:+0.2s high:3 exposed:2 0.48 19.5 3.4 7.59")
    assert not score(text, TRUTH).valid
    assert not score(text, TRUTH, LISTED).valid
    assert not score(_block(*LINES), TRUTH).valid  # O3 and O7 are invented when nothing is listed
    assert score(_block(*LINES), TRUTH, LISTED).valid


def test_negative_cost_is_allowed_on_a_shot_only():
    assert TRUTH[3].is_shot and score(_block(*LINES), TRUTH, LISTED).valid
    as_pass = [*TRUTH[:3], OptionTruth(0.06, 100.0, -1.0, 6.94, False, "O7:-0.1s", "direct_win", "net_pos", "goal")]
    assert not score(_block(*LINES), as_pass, LISTED).valid


@pytest.mark.parametrize(
    "line",
    [
        "1 T2 clear low loss -0.00 4.2 1.1 3.62",
        "1 T2 clear low loss 0e-1000000 4.2 1.1 3.62",
        "1 T2 clear low loss 0.89 -0 1.1 3.62",
        "1 T2 clear low loss 0.89 4.2 -0.0e5 3.62",
        "1 T2 clear low loss 1.000000000000000000000 4.2 1.1 3.62",
        "1 T2 clear low loss 1e-1000000 4.2 1.1 3.62",
    ],
)
def test_signed_zero_and_exact_edges_stay_valid(line):
    # a minus with only zero digits is zero, not negative; exactly 1 and a tiny positive p are inside [0, 1]
    assert score(_with(0, line), TRUTH, LISTED).valid


def test_free_text_before_the_block_is_allowed_and_counted():
    result = score("I think the through ball.\n" + _block(*LINES), TRUTH, LISTED)
    assert result.valid
    assert result.tokens_before == 5
    assert result.reward == pytest.approx(score(_block(*LINES), TRUTH, LISTED).reward)


@pytest.mark.parametrize(
    "guess,true,expected",
    [
        (("clear", "low", "loss"), ("clear", "low", "loss"), 1.0),
        (("rule_block", "open", "dead"), ("rule_block", "open", "dead"), 1.0),
        (("O3:+0.2s", "high:3", "exposed:2"), ("O3:+0.2s", "high:3", "exposed:2"), 1.0),
        (("O3:+0.7s", "low", "loss"), ("O3:+0.2s", "low", "loss"), 0.5 * (0.5 + 0.5 * math.exp(-1.0)) + 0.5),
        (("O4:+0.2s", "low", "loss"), ("O3:+0.2s", "low", "loss"), 0.5 * 0.5 + 0.5),
        (("O4:-0.3s", "low", "loss"), ("O3:+0.2s", "low", "loss"), 0.5 * 0.5 * math.exp(-1.0) + 0.5),
        (("clear", "low", "loss"), ("O3:+0.2s", "low", "loss"), 0.5),
        (("rule_block", "low", "loss"), ("clear", "low", "loss"), 0.5),
        (("clear", "high:4", "loss"), ("clear", "high:3", "loss"), 0.5 + 0.25 * 0.5 + 0.25),
        (("clear", "high:5", "loss"), ("clear", "high:3", "loss"), 0.5 + 0.25),
        (("clear", "open", "loss"), ("clear", "high:3", "loss"), 0.5 + 0.25),
        (("clear", "direct_win", "loss"), ("clear", "low", "loss"), 0.5 + 0.25),
        (("clear", "low", "exposed:1"), ("clear", "low", "exposed:2"), 0.5 + 0.25 + 0.25 * 0.5),
        (("clear", "low", "exposed:4"), ("clear", "low", "exposed:2"), 0.5 + 0.25),
        (("clear", "low", "dead"), ("clear", "low", "loss"), 0.5 + 0.25),
        (("clear", "low", "net_pos"), ("clear", "low", "loss"), 0.5 + 0.25),
        (("clear", "low", "loss"), ("", "", ""), 0.0),
    ],
)
def test_why_score_cases(guess, true, expected):
    truth = OptionTruth(0.5, 1.0, 1.0, 0.0, False, *true)
    assert why_score(OptionTags(*guess), truth) == pytest.approx(expected, abs=1e-12)


def test_r_why_is_the_mean_over_options():
    text = _with(0, "1 T2 O3:+0.2s low loss 0.89 4.2 1.1 3.62")
    result = score(text, TRUTH, LISTED)
    assert result.r_why == pytest.approx((0.5 + 3.0) / 4)
    assert result.reward == pytest.approx(score(_block(*LINES), TRUTH, LISTED).reward - 0.10 * 0.5 / 4, abs=1e-12)


def _est(p: float, v: float, c: float, ev: float | None = None) -> OptionEstimate:
    return OptionEstimate(p, v, c, round(p * v - (1 - p) * c, 2) if ev is None else ev)


AUDIT_CASES = {
    # p* = (3.62 + 3.4) / (19.5 + 3.4) = 0.3066
    "normal chal": ([_est(0.89, 4.2, 1.1), _est(0.48, 19.5, 3.4), _est(0.0, 12.0, 2.0)], (1, 2, 0.48, "0.31", "chal")),
    # p* = (8.9 + 2) / (20 + 2) = 0.4955; R loses on its own chance
    "normal safe": ([_est(0.9, 10.0, 1.0), _est(0.3, 20.0, 2.0)], (1, 2, 0.3, "0.50", "safe")),
    # V_R + C_R = 0 and EV_S + C_R = 4.4 > 0
    "zero span, above one": ([_est(0.9, 5.0, 1.0), _est(0.5, 0.0, 0.0)], (1, 2, 0.5, ">1.00", "safe")),
    # V_R + C_R = 0 (shot with C = -V) and EV_S + C_R = -1 - 2 < 0: R always gives 2
    "zero span, zero chal": ([_est(0.9, 0.0, 10.0), _est(0.3, 2.0, -2.0)], (1, 2, 0.3, "0.00", "chal")),
    # V_R + C_R = 0 and EV_S + C_R = 0 exactly: a tie, so safe
    "zero span, zero tie": ([_est(1.0, 2.0, 0.0), _est(0.3, 2.0, -2.0)], (1, 2, 0.3, "0.00", "safe")),
    # V_R = 8 <= EV_S = 9
    "R loses when it always works": ([_est(0.9, 10.0, 0.0), _est(0.5, 8.0, 2.0)], (1, 2, 0.5, ">1.00", "safe")),
    "V_R equals EV_S": ([_est(0.9, 10.0, 0.0), _est(0.5, 9.0, 2.0)], (1, 2, 0.5, ">1.00", "safe")),
    # EV_S + C_R = -0.55 + 0.5 < 0
    "R wins when it always fails": ([_est(0.95, 1.0, 30.0), _est(0.1, 100.0, -0.5)], (1, 2, 0.1, "0.00", "chal")),
    "EV_S + C_R equals 0": ([_est(1.0, 0.0, 0.0, -2.0), _est(0.5, 8.0, 2.0)], (1, 2, 0.5, "0.00", "chal")),
    # S tie on p broken by ev (option 2), R tie on ev broken by v (option 4 over 3)
    "ties on p then ev, R on v": (
        [_est(0.8, 5.0, 1.0), _est(0.8, 6.0, 1.0), _est(0.5, 9.0, 1.0, 4.0), _est(0.4, 11.0, 1.0, 4.0)],
        (2, 4, 0.4, None, "safe"),
    ),
    # full ties: lowest ID wins both roles
    "ties down to the ID": ([_est(0.5, 4.0, 2.0)] * 3, (1, 2, 0.5, "0.50", "safe")),
}


@pytest.mark.parametrize("estimates,expected", AUDIT_CASES.values(), ids=AUDIT_CASES.keys())
def test_audit_fields_hand_checked(estimates, expected):
    fields = audit_fields(estimates)
    safe, chal, p, p_break, verdict = expected
    assert (fields.safe, fields.chal, fields.p, fields.verdict) == (safe, chal, p, verdict)
    if p_break is not None:
        assert fields.p_break == p_break
        # every "0.00" in this table comes from an edge case, so it carries no numeric p*
        assert (fields.p_star is None) == (p_break in (">1.00", "0.00"))
    assert fields.pick == (chal if verdict == "chal" else safe)


def test_formula_p_star_of_zero_stays_numeric():
    # EV_S + C_R = 0.001 > 0, so no edge case applies, and p* = 0.001 / 10 prints 0.00 but stays numeric
    fields = audit_fields([_est(1.0, 0.0, 0.0, -1.999), _est(0.5, 8.0, 2.0)])
    assert fields.p_break == "0.00" and fields.p_star == Fraction(1, 10000)


# p* = (1.0 + 2.0) / (8.0 + 2.0) = 0.30 exactly
TOL_ESTIMATES = [_est(1.0, 1.0, 0.0), _est(0.5, 8.0, 2.0)]


@pytest.mark.parametrize(
    "p_break,right",
    [("0.30", True), ("0.35", True), ("0.25", True), ("0.3500", True), ("0.351", False), ("0.249", False)],
)
def test_p_break_tolerance_boundary(p_break, right):
    assert audit_fields(TOL_ESTIMATES).p_star == Fraction(3, 10)
    line = f"audit safe=1 chal=2 p=0.50 ratio=3.00/10.00 p_break={p_break} verdict=chal"
    truth = [OptionTruth(e.p, e.v, e.c, e.ev) for e in TOL_ESTIMATES]
    text = _block("1 T2 clear low loss 1.00 1.0 0.0 1.00", "2 ahead:T5 clear low loss 0.50 8.0 2.0 3.00", line, "choice 2")
    assert score(text, truth).r_audit == pytest.approx(1.0 if right else 0.8)


EDGE_WRITTEN = [
    ("R wins when it always fails", "0.00", True),
    ("R wins when it always fails", "0", True),
    ("R wins when it always fails", "0.04", False),  # PRD §6.3: exactly right on 0.00, no tolerance
    ("R wins when it always fails", "0.05", False),
    ("R wins when it always fails", "0.01", False),
    ("zero span, zero chal", "0.05", False),
    ("zero span, zero tie", "0.05", False),
    ("EV_S + C_R equals 0", "0.05", False),
    ("R wins when it always fails", "0.06", False),
    ("R wins when it always fails", ">1.00", False),
    ("R loses when it always works", ">1.00", True),
    ("R loses when it always works", "1.00", False),
    ("R loses when it always works", "0.99", False),
    ("zero span, above one", ">1.00", True),
    ("zero span, zero chal", "0.00", True),
    ("zero span, zero chal", ">1.00", False),
]


@pytest.mark.parametrize("case,p_break,right", EDGE_WRITTEN)
def test_p_break_edge_words_and_zero_tolerance(case, p_break, right):
    estimates = AUDIT_CASES[case][0]
    own = audit_fields(estimates)
    written = AuditFields(
        own.safe, own.chal, own.p, p_break, own.verdict, None if p_break == ">1.00" else Fraction(p_break),
        own.num, own.den,
    )
    assert audit_score(written, estimates, own.pick) == pytest.approx(1.0 if right else 0.8)


def test_long_decimals_keep_their_written_order():
    # both p are accepted decimals; the second is larger at the 17th place, so it is S, as an exact verifier says
    truth = [OptionTruth(0.8, 10.0, 2.0, 7.6), OptionTruth(0.6, 7.0, 2.0, 3.4)]
    lines = ["1 T2 clear low loss 0.80000000000000001 10.0 2.0 7.60", "2 ahead:T5 clear low loss 0.80000000000000002 7.0 2.0 5.20"]
    text = _block(*lines, "audit safe=2 chal=1 p=0.80 ratio=7.20/12.00 p_break=0.60 verdict=chal", "choice 1")
    result = score(text, truth)
    assert result.valid, result.reason
    assert result.r_audit == 1.0
    tie = _block(lines[0], lines[1].replace("0.80000000000000002", "0.80000000000000001"),
                 "audit safe=1 chal=2 p=0.80 ratio=9.60/9.00 p_break=>1.00 verdict=safe", "choice 1")  # fmt: skip
    assert audit_fields(
        [OptionEstimate(Fraction("0.80000000000000001"), 10, 2, Fraction("7.6")),
         OptionEstimate(Fraction("0.80000000000000002"), 7, 2, Fraction("5.2"))]
    ).safe == 2  # fmt: skip
    assert score(tie, truth).r_audit == 1.0


def test_audit_fifths():
    # PRD §6.3: roles, p copy, ratio, p_break, verdict with choice; 0.20 each
    estimates = AUDIT_CASES["normal chal"][0]
    own = audit_fields(estimates)
    assert (own.num, own.den) == (Fraction("7.02"), Fraction("22.9"))
    assert audit_score(own, estimates, 2) == 1.0
    swapped = replace(own, safe=own.chal, chal=own.safe)
    assert audit_score(swapped, estimates, 2) == pytest.approx(0.8)
    assert audit_score(replace(own, p=0.49), estimates, 2) == pytest.approx(0.8)
    assert audit_score(replace(own, verdict="safe"), estimates, 1) == pytest.approx(0.8)
    assert audit_score(replace(own, num=own.num + Fraction(6, 100)), estimates, 2) == pytest.approx(0.8)
    assert audit_score(replace(own, den=own.den - Fraction(6, 100)), estimates, 2) == pytest.approx(0.8)
    # the verdict is right, but the choice does not name the option the verdict picks
    assert audit_score(own, estimates, 1) == pytest.approx(0.8)
    assert audit_score(own, estimates, 3) == pytest.approx(0.8)
    assert audit_score(replace(own, safe=2, chal=1, p=0.9, num=0, den=0, p_break="0.99", p_star=Fraction("0.99"),
                               verdict="safe"), estimates, 1) == 0.0  # fmt: skip


@pytest.mark.parametrize(
    "num,den,right",
    [("7.02", "22.90", True), ("7.07", "22.85", True), ("6.97", "22.95", True), ("7.0700", "22.90", True),
     ("7.071", "22.90", False), ("7.02", "22.849", False), ("+7.02", "+22.90", True), ("22.90", "7.02", False)],
)  # fmt: skip
def test_ratio_tolerance_boundary(num, den, right):
    line = f"audit safe=1 chal=2 p=0.48 ratio={num}/{den} p_break=0.31 verdict=chal"
    result = score(_with(4, line), TRUTH, LISTED)
    assert result.valid, result.reason
    assert result.r_audit == pytest.approx(1.0 if right else 0.8)


@pytest.mark.parametrize(
    "x,text",
    [("7.02", "7.02"), ("-0.004", "0.00"), ("-0.005", "0.00"), ("-0.006", "-0.01"), ("-0.55", "-0.55"),
     ("0", "0.00"), ("-12.345", "-12.34"), ("-12.355", "-12.36"), ("100", "100.00")],
)  # fmt: skip
def test_signed_two_decimals(x, text):
    assert signed_two_decimals(Fraction(x)) == text


def test_ratio_is_written_on_every_audit_edge_case():
    for case, (estimates, _) in AUDIT_CASES.items():
        own = audit_fields(estimates)
        assert own.num == _exact(estimates[own.safe - 1].ev) + _exact(estimates[own.chal - 1].c), case
        assert own.den == _exact(estimates[own.chal - 1].v) + _exact(estimates[own.chal - 1].c), case
        assert f" ratio={signed_two_decimals(own.num)}/{signed_two_decimals(own.den)} p_break=" in own.line(), case
    # "R wins when it always fails": num = -0.55 + -0.5 = -1.05, a negative numerator that cues p_break=0.00
    own = audit_fields(AUDIT_CASES["R wins when it always fails"][0])
    assert own.line() == "audit safe=1 chal=2 p=0.10 ratio=-1.05/99.50 p_break=0.00 verdict=chal"
    estimates = AUDIT_CASES["R wins when it always fails"][0]
    truth = [OptionTruth(e.p, e.v, e.c, e.ev, i == 1) for i, e in enumerate(estimates)]
    lines = ["1 T1 clear low loss 0.95 1.0 30.0 -0.55", "2 goal clear low net_pos 0.10 100.0 -0.5 9.55"]
    result = score(_block(*lines, own.line(), "choice 2"), truth)
    assert result.valid, result.reason
    assert result.r_audit == 1.0


def test_written_target_is_checked_only_when_the_key_knows_it():
    copied = _with(2, "3 ahead:T5 rule_block open dead 0.00 12.0 2.0 -2.00")
    assert not score(copied, TRUTH, LISTED).valid
    untargeted = [replace(o, target="") for o in TRUTH]
    assert score(copied, untargeted, LISTED).valid


def test_audit_reads_the_models_own_lines_not_the_truth():
    # the model believes option 1 is far better; its audit follows its own numbers and earns full R_audit
    lines = [
        "1 T2 clear low loss 0.95 20.0 1.0 18.95",
        "2 ahead:T5 O3:+0.2s high:3 exposed:2 0.48 19.5 3.4 7.59",
        "3 space:box rule_block open dead 0.00 12.0 2.0 -2.00",
        "4 goal O7:-0.1s direct_win net_pos 0.06 100.0 -1.0 6.94",
        "audit safe=1 chal=2 p=0.48 ratio=22.35/22.90 p_break=0.98 verdict=safe",
        "choice 1",
    ]
    result = score(_block(*lines), TRUTH, LISTED)
    assert result.r_audit == 1.0
    assert result.r_choice < 0.5


@pytest.mark.parametrize("err,expected", [(0.05, 0.93), (0.10, 0.75), (0.20, 0.32), (0.30, 0.08)])
def test_r_p_scale(err, expected):
    truth = [OptionTruth(0.5, 10.0, 2.0, 4.0), OptionTruth(0.4, 20.0, 2.0, 6.8)]
    lines = [f"{i} T{i} clear low loss {o.p + err:.2f} {o.v} {o.c} {o.ev}" for i, o in enumerate(truth, 1)]
    result = score(_block(*lines, "audit safe=1 chal=2 p=0.50 ratio=7.02/22.90 p_break=0.50 verdict=chal", "choice 2"), truth)
    assert result.valid, result.reason
    assert result.r_p == pytest.approx(expected, abs=0.005)


def test_r_vc_uses_signed_log():
    truth = [OptionTruth(0.5, 2.0, 2.0, 0.0), OptionTruth(0.5, 8.0, 2.0, 3.0)]
    lines = ["1 T2 clear low loss 0.50 2.0 2.0 0.00", "2 ahead:T5 clear low loss 0.50 26.0 2.0 12.00"]
    result = score(_block(*lines, "audit safe=1 chal=2 p=0.50 ratio=7.02/22.90 p_break=0.50 verdict=chal", "choice 2"), truth)
    err = (math.log(27.0) - math.log(9.0)) / 4
    assert result.r_vc == pytest.approx(1.0 - err / math.log(3.0))


def test_r_arith_tolerance_band():
    spread = max(o.ev for o in TRUTH) - min(o.ev for o in TRUTH)
    tol = max(0.15, 0.05 * spread)

    def arith(offset):
        lines = list(LINES)
        lines[2] = f"3 space:box rule_block open dead 0.00 12.0 2.0 {-2.0 + offset:.6f}"
        return score(_block(*lines), TRUTH, LISTED).r_arith

    assert arith(0.9 * tol) == pytest.approx(1.0)
    assert arith(2.0 * tol) == pytest.approx(1 - 1 / 2 / 4, abs=1e-5)
    assert arith(3.5 * tol) == pytest.approx(3 / 4, abs=1e-5)


def test_r_arith_needs_the_choice_to_follow_own_numbers():
    assert score(_with(5, "choice 1"), TRUTH, LISTED).r_arith == 0.0


def test_signed_log_keeps_the_sign():
    assert signed_log(-math.e + 1) == pytest.approx(-1.0)
    assert signed_log(0.0) == 0.0


def test_default_weights_sum_to_one():
    w = RewardWeights()
    assert (w.choice, w.p, w.vc, w.why, w.arith, w.audit) == (0.45, 0.20, 0.13, 0.10, 0.08, 0.04)
    assert w.choice + w.p + w.vc + w.why + w.arith + w.audit == pytest.approx(1.0)


def test_choice_only_weights_read_only_the_choice():
    config = RewardConfig(weights=RewardWeights.choice_only())
    lines = [f"{i} {o.target} clear low loss 0.50 1.0 1.0 0.00" for i, o in enumerate(TRUTH, 1)]
    result = score(
        _block(*lines, "audit safe=1 chal=2 p=0.50 ratio=7.02/22.90 p_break=0.50 verdict=chal", "choice 2"), TRUTH, LISTED, config
    )
    assert result.r_p < 1.0 and result.r_why < 1.0 and result.r_audit < 1.0
    assert result.reward == pytest.approx(result.r_choice)
    assert result.reward == pytest.approx(1.0, abs=1e-6)


def _random_tags(rng: random.Random, o: OptionTruth) -> tuple[str, str, str]:
    obstacle = rng.choice(["rule_block", "clear", f"O{rng.randint(1, 11)}:{rng.uniform(-1, 1):+.1f}s"])
    upside = "direct_win" if o.is_shot else rng.choice(["open", "low", f"high:{rng.randint(1, 5)}"])
    downside = (
        ("net_pos" if o.c < 0 else "loss")
        if o.is_shot
        else rng.choice(["loss", "dead", f"exposed:{rng.randint(1, 4)}"])
    )
    return obstacle, upside, downside


TARGET_WORDS = ["T1", "T4", "ahead:T4", "ahead:T9", "space:box", "T11"]


def _printed_truth(rng: random.Random, k: int) -> list[OptionTruth]:
    """True numbers already at printed precision, so the engine answer is exact."""
    shot_at = rng.randrange(k) if rng.random() < 0.5 else -1
    truth = []
    for i in range(k):
        shot = i == shot_at
        p = rng.randint(0, 100) / 100
        v = 100.0 if shot else rng.randint(0, 400) / 10
        c = rng.randint(-100, 300) / 10 if shot else rng.randint(0, 300) / 10
        o = OptionTruth(p, v, c, p * v - (1 - p) * c, shot)
        target = "goal" if shot else rng.choice(TARGET_WORDS)
        truth.append(OptionTruth(o.p, o.v, o.c, o.ev, shot, *_random_tags(rng, o), target))
    return truth


def test_engine_answer_scores_one_on_exact_decisions():
    rng = random.Random(2026)
    exact = 0
    for _ in range(1000):
        truth = _printed_truth(rng, rng.randint(2, 8))
        if not engine_answer_is_exact(truth):
            continue
        exact += 1
        result = score(engine_answer(truth), truth, frozenset(f"O{j}" for j in range(1, 12)))
        assert result.valid, result.reason
        assert (result.r_p, result.r_vc, result.r_why, result.r_arith, result.r_audit) == (1.0, 1.0, 1.0, 1.0, 1.0)
        assert result.choice == best_index(truth) + 1
        # the only shortfall is the 1e-6 in Δ of the graded choice half
        span = max(o.ev for o in truth) - min(o.ev for o in truth)
        assert result.r_choice == pytest.approx(0.5 + 0.5 * span / (span + 1e-6), abs=1e-12)
        assert result.reward == pytest.approx(1.0 - 0.45 * (1.0 - result.r_choice), abs=1e-12)
        assert math.isfinite(result.reward)
    assert exact >= 900


def test_engine_answer_is_not_exact_on_a_printed_tie():
    truth = [
        OptionTruth(0.5, 10.002, 0.0, 5.001),
        OptionTruth(0.5, 10.008, 0.0, 5.004),
        OptionTruth(1.0, 1.0, 0.0, 1.0),
    ]
    assert not engine_answer_is_exact(truth)
    assert engine_answer_is_exact([truth[1], truth[2]])


def test_printed_ev_is_exact_half_even():
    # 0.95 * 0.2 - 0.05 * 25.1 = -1.065 exactly; float arithmetic would print -1.07
    estimate = printed_estimate(0.95, 0.2, 25.1)
    assert f"{estimate.ev:.2f}" == "-1.06"
    assert printed_estimate(0.954, 19.46, 3.44) == OptionEstimate(0.95, 19.5, 3.4, 18.36)


def test_engine_answer_of_an_untagged_key_is_valid():
    truth = [OptionTruth(0.8, 5.0, 1.0, 3.8), OptionTruth(0.2, 100.0, -2.0, 21.6, True)]
    result = score(engine_answer(truth), truth)
    assert result.valid and result.r_arith == 1.0 and result.r_why == 0.0


def _exact_rule(p, v, c, ev):
    """An independent exact recomputation of the PRD §6.3 audit on Fractions: (S, R, p_break, chal, p*)."""
    k = len(p)
    s = max(range(k), key=lambda i: (p[i], ev[i], -i))
    r = max((i for i in range(k) if i != s), key=lambda i: (ev[i], v[i], -i))
    num, den = ev[s] + c[r], v[r] + c[r]
    if den <= Fraction(1, 10**6):
        return s, r, (">1.00" if num > 0 else "0.00"), ev[r] > ev[s], None
    if v[r] <= ev[s]:
        return s, r, ">1.00", False, None
    if num <= 0:
        return s, r, "0.00", True, None
    p_star = num / den
    return s, r, f"{float(round(p_star, 2)):.2f}", ev[r] > ev[s], p_star


def test_audit_fields_match_exact_rational_recomputation():
    rng = random.Random(77)
    branches = {">1.00": 0, "0.00": 0, "numeric": 0, "zero span": 0}
    for n in range(5000):
        k = rng.randint(2, 8)
        shot_at = rng.randrange(k) if rng.random() < 0.5 else -1
        p, v, c = [], [], []
        for i in range(k):
            p.append(Fraction(rng.randint(0, 100), 100))
            if i == shot_at:
                v.append(Fraction(rng.randint(0, 1000), 10))
                c.append(-v[-1] if rng.random() < 0.15 else Fraction(rng.randint(-100, 300), 10))
            else:
                v.append(Fraction(rng.randint(0, 400), 10) if rng.random() < 0.9 else Fraction(0))
                c.append(Fraction(rng.randint(0, 300), 10))
        exact_ev = [p[i] * v[i] - (1 - p[i]) * c[i] for i in range(k)]
        # half the sweep writes the exact ev (3 decimals), half the printed ev (2 decimals)
        ev = exact_ev if n % 2 == 0 else [round(x, 2) for x in exact_ev]
        fields = audit_fields([OptionEstimate(float(p[i]), float(v[i]), float(c[i]), float(ev[i])) for i in range(k)])
        s, r, p_break, chal, p_star = _exact_rule(p, v, c, ev)
        assert (fields.safe, fields.chal) == (s + 1, r + 1)
        assert fields.p_break == p_break
        assert fields.p_star == p_star
        assert fields.verdict == ("chal" if chal else "safe")
        assert fields.p == float(p[r])
        if p_star is not None and n % 2 == 0:
            assert (fields.verdict == "chal") == (p[r] > p_star)
        if v[r] + c[r] <= 0:
            branches["zero span"] += 1
        branches["numeric" if p_star is not None else p_break] += 1
    assert min(branches.values()) >= 10, branches



# Numbers and words that break naive parsers: huge, tiny, signed zero, non-finite, over-long, non-ASCII digits.
NASTY_TOKENS = [
    "0", "-0", "+0.0", "1e308", "-1e308", "1.8e308", "1e309", "1e-400", "5e-324", "nan", "inf", "-inf", "NaN",
    "9" * 400, "1" + "0" * 160 + ".0", "0." + "0" * 5000 + "1", "1" * 5000, "1e" + "9" * 5000, "1e-999999999",
    "0.80000000000000001", "٣", "１", "+", "-", ".", "e5", "1e", "1_000", "0x10", "", " ", "\t", "\u2028",
    "<decision>", "</decision>", "choice", "audit", ">1.00", "O3:+1" + "0" * 160 + ".0s", "O3:+" + "9" * 400 + "s",
    "O3:-0.0s", "high:" + "9" * 5000, "exposed:" + "1" * 5000, "high:-1", "exposed:0", "rule_block", "clear",
]


def _mutate(rng: random.Random, text: str) -> str:
    """One adversarial edit of a valid block: a token, line or marker changed, cut, repeated or moved."""
    lines = text.split("\n")
    kind = rng.randrange(9)
    i = rng.randrange(len(lines))
    if kind == 0:  # replace one field with a nasty token
        fields = lines[i].split(" ")
        fields[rng.randrange(len(fields))] = rng.choice(NASTY_TOKENS)
        lines[i] = " ".join(fields)
    elif kind == 1:  # delete, repeat or swap lines
        j = rng.randrange(len(lines))
        choice = rng.randrange(3)
        if choice == 0:
            del lines[i]
        elif choice == 1:
            lines.insert(j, lines[i])
        else:
            lines[i], lines[j] = lines[j], lines[i]
    elif kind == 2:  # reverse, double or drop the markers
        return rng.choice(
            [
                text.replace(OPEN, "\0").replace(CLOSE, OPEN).replace("\0", CLOSE),
                text + "\n" + text,
                text.replace(OPEN, ""),
                text.replace(CLOSE, ""),
                CLOSE + text,
                text + OPEN,
            ]
        )
    elif kind == 3:  # cut at a random character
        return text[: rng.randrange(len(text) + 1)]
    elif kind == 4:  # random characters spliced in
        at = rng.randrange(len(text) + 1)
        junk = "".join(rng.choice("0123456789.+-eE:s <>/\n\tOT_abcdefghijklmnopqrstuvwxyz٣１\u2028") for _ in range(9))
        return text[:at] + junk + text[at:]
    elif kind == 5:  # audit fields with nasty values, the ratio included
        fields = {"safe": rng.choice(NASTY_TOKENS + ["1", "2", "99"]), "chal": rng.choice(NASTY_TOKENS + ["2", "3"])}
        lines = [
            f"audit safe={fields['safe']} chal={fields['chal']} p={rng.choice(NASTY_TOKENS)} "
            f"ratio={rng.choice(NASTY_TOKENS + ['-1.05', '7.02'])}/{rng.choice(NASTY_TOKENS + ['22.90', '-0.00'])} "
            f"p_break={rng.choice(NASTY_TOKENS)} verdict={rng.choice(['chal', 'safe', 'x'])}"
            if line.startswith("audit")
            else line
            for line in lines
        ]
    elif kind == 6:  # a nasty choice line
        lines = [f"choice {rng.choice(NASTY_TOKENS + ['1', '2', '0', '99'])}" if x.startswith("choice") else x for x in lines]
    elif kind == 7:  # every number of one option line replaced
        fields = lines[i].split(" ")
        lines[i] = " ".join(fields[:5] + [rng.choice(NASTY_TOKENS) for _ in fields[5:]])
    else:  # pure noise
        return "".join(rng.choice("<>/decisionaudtchoe 0123456789.\n:+-=") for _ in range(rng.randrange(400)))
    return "\n".join(lines)


OPEN, CLOSE = "<decision>", "</decision>"


def test_every_completion_gets_a_finite_grade():
    """10,000 random and adversarial completions: no exception, a finite R in [-1, 1], -1 when invalid."""
    rng = random.Random(9)
    listed = frozenset(f"O{j}" for j in range(1, 12))
    keys = [(TRUTH, LISTED), (TRUTH, frozenset())] + [(_printed_truth(rng, rng.randint(2, 8)), listed) for _ in range(30)]
    seen_valid = seen_invalid = 0
    for n in range(10_000):
        truth, ids = keys[n % len(keys)]
        text = engine_answer(truth) if n % len(keys) else _block(*LINES)
        for _ in range(rng.randint(0, 3)):  # 0 keeps a valid block in the mix
            text = _mutate(rng, text)
        result = score(text, truth, ids)
        assert math.isfinite(result.reward) and -1.0 <= result.reward <= 1.0, (text, result)
        if result.valid:
            seen_valid += 1
        else:
            seen_invalid += 1
            assert result.reward == INVALID_REWARD, (text, result)
    assert seen_valid >= 500 and seen_invalid >= 5000, (seen_valid, seen_invalid)


@pytest.mark.parametrize(
    "case",
    ["reversed markers", "finite huge margin", "long option ID", "long count", "long choice", "huge exponent"],
)
def test_named_breaking_inputs_get_a_grade(case):
    block = _block(*LINES)
    text = {
        "reversed markers": block.replace(OPEN, "\0").replace(CLOSE, OPEN).replace("\0", CLOSE),
        "finite huge margin": _with(1, "2 ahead:T5 O3:+1" + "0" * 160 + ".0s high:3 exposed:2 0.48 19.5 3.4 7.59"),
        "long option ID": _with(0, "1" * 5000 + " T2 clear low loss 0.89 4.2 1.1 3.62"),
        "long count": _with(1, "2 ahead:T5 O3:+0.2s high:" + "9" * 5000 + " exposed:2 0.48 19.5 3.4 7.59"),
        "long choice": _with(5, "choice " + "2" * 5000),
        "huge exponent": _with(0, "1 T2 clear low loss 0.89 4.2 1.1 3.62e-" + "9" * 5000),
    }[case]
    result = score(text, TRUTH, LISTED)
    assert math.isfinite(result.reward) and -1.0 <= result.reward <= 1.0
    if case == "finite huge margin":  # a valid answer: the far-off margin earns 0 of the dt half, not an error
        assert result.valid and result.r_why == pytest.approx(score(block, TRUTH, LISTED).r_why - 0.25 / 4, abs=1e-9)
    elif case != "huge exponent":
        assert result.reward == INVALID_REWARD


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


# Review round 4 (core/numeric_boundary.py): a negative probability with a 21-digit exponent raised
# decimal.InvalidOperation out of reward.score and env.grade_completion instead of grading the episode 0.
BOUNDARY_PROBABILITIES = [
    ("1.0000000000000001", False),
    ("-1e-400", False),
    ("-1e-1000000", False),
    ("-1e-1000000000000000000", False),
    ("-1e-100000000000000000000", False),
    ("1e-100000000000000000000", False),  # beyond Decimal's exponent range: invalid, never an exception
    ("-0e-1000000000000000000", True),  # a written zero is zero
]


@pytest.mark.parametrize("token,valid", BOUNDARY_PROBABILITIES)
def test_an_out_of_range_probability_grades_zero_and_never_raises(token, valid):
    from halo_sport import env  # noqa: PLC0415

    for line in range(4):
        fields = LINES[line].split()
        fields[5] = token
        grade, result = env.grade_completion(_with(line, " ".join(fields)), TRUTH, LISTED)
        assert result.valid is valid, result.reason
        if not valid:
            assert result.reward == INVALID_REWARD == -1 and grade == 0
    audit = LINES[4].replace("p=0.48", f"p={token}")
    grade, result = env.grade_completion(_with(4, audit), TRUTH, LISTED)
    assert valid or (result.reward == -1 and grade == 0 and not result.valid)
    p_break = LINES[4].replace("p_break=0.31", f"p_break={token}")
    grade, result = env.grade_completion(_with(4, p_break), TRUTH, LISTED)
    assert valid or (result.reward == -1 and grade == 0 and not result.valid)
    for ratio in (f"ratio={token}/22.90", f"ratio=7.02/{token}"):
        grade, result = env.grade_completion(_with(4, LINES[4].replace("ratio=7.02/22.90", ratio)), TRUTH, LISTED)
        assert math.isfinite(result.reward) and 0 <= grade <= 1


def _extreme_number(rng: random.Random) -> str:
    sign = rng.choice(["", "-", "+"])
    mantissa = rng.choice(["0", "1", "9", "0.5", "0.00", "1.0000000000000001", "123.456", "0." + "0" * 30 + "1"])
    if rng.random() < 0.15:
        return sign + mantissa
    digits = rng.choice([1, 2, 5, 6, 17, 18, 19, 20, 21, 25, 40, 400])
    exponent = str(rng.randint(1, 9)) + "".join(rng.choice("0123456789") for _ in range(digits - 1))
    return f"{sign}{mantissa}{rng.choice('eE')}{rng.choice(['', '-', '+'])}{exponent}"


def test_fuzzed_extreme_exponents_in_every_number_never_raise():
    """Every numeric field (p, V, C, EV, audit p, ratio and p_break) with extreme exponents: a grade always comes back, and
    an invalid answer always has R = -1 and grade 0."""
    from halo_sport import env  # noqa: PLC0415

    rng = random.Random(20261208)
    invalid = 0
    for _ in range(3000):
        line = rng.randrange(5)
        fields = LINES[line].split()
        if line == 4:
            key = rng.choice([3, 4, 5])
            name = fields[key].split("=")[0]
            value = f"{_extreme_number(rng)}/{_extreme_number(rng)}" if name == "ratio" else _extreme_number(rng)
            fields[key] = f"{name}={value}"
        else:
            fields[rng.randrange(5, 9)] = _extreme_number(rng)
        grade, result = env.grade_completion(_with(line, " ".join(fields)), TRUTH, LISTED)
        assert math.isfinite(result.reward) and 0 <= grade <= 1
        if not result.valid:
            invalid += 1
            assert result.reward == -1 and grade == 0
    assert invalid > 1000

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
