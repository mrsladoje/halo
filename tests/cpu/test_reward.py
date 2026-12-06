"""The decision parser and the reward formula of PRD §6.3, on hand-made answers."""

import math

import pytest

from halo_sport.reward import (
    INVALID_REWARD,
    OptionTruth,
    RewardConfig,
    RewardWeights,
    engine_answer,
    score,
    signed_log,
)

TRUTH = [
    OptionTruth(0.82, 9.1, 1.4, 0.82 * 9.1 - 0.18 * 1.4),
    OptionTruth(0.41, 22.0, 3.5, 0.41 * 22.0 - 0.59 * 3.5),
    OptionTruth(0.12, 100.0, -2.0, 0.12 * 100.0 + 0.88 * 2.0, is_shot=True),
]


def _block(*lines: str) -> str:
    return "\n".join(["<decision>", *lines, "</decision>"])


def test_engine_answer_is_near_perfect():
    result = score(engine_answer(TRUTH), TRUTH)
    assert result.valid
    assert result.choice == 3
    assert result.r_choice == pytest.approx(1.0, abs=1e-6)
    assert result.r_arith == 1.0
    assert result.reward > 0.99


def test_free_text_before_the_block_is_allowed_and_counted():
    result = score("I think the shot.\n" + engine_answer(TRUTH), TRUTH)
    assert result.valid
    assert result.tokens_before == 4


@pytest.mark.parametrize(
    "text",
    [
        "no block at all",
        _block("1 0.8 9 1 7", "2 0.4 22 3 7", "choice 1"),
        _block("1 0.8 9 1 7", "2 0.4 22 3 7", "3 0.1 100 -2 12"),
        _block("1 1.2 9 1 7", "2 0.4 22 3 7", "3 0.1 100 -2 12", "choice 1"),
        _block("1 0.8 -9 1 7", "2 0.4 22 3 7", "3 0.1 100 -2 12", "choice 1"),
        _block("1 0.8 9 -1 7", "2 0.4 22 3 7", "3 0.1 100 -2 12", "choice 1"),
        _block("1 0.8 9 1 nan", "2 0.4 22 3 7", "3 0.1 100 -2 12", "choice 1"),
        _block("1 0.8 9 1 7", "2 0.4 22 3 7", "4 0.1 100 -2 12", "choice 1"),
        _block("1 0.8 9 1 7", "2 0.4 22 3 7", "3 0.1 100 -2 12", "choice 0"),
        _block("1 0.8 9 1 7", "2 0.4 22 3 7", "3 0.1 100 -2 12", "choice 1") + " trailing",
        _block("1 0.8 9 1 7", "2 0.4 22 3 7", "3 0.1 100 -2 12", "choice 1") * 2,
    ],
)
def test_contract_breaches_score_minus_one(text):
    result = score(text, TRUTH)
    assert result.reward == INVALID_REWARD
    assert not result.valid


def test_negative_cost_is_allowed_on_a_shot():
    assert score(_block("1 0.8 9 1 7.1", "2 0.4 22 3 7", "3 0.1 100 -2 11.8", "choice 3"), TRUTH).valid


def test_truncated_answer_scores_minus_one():
    assert score(engine_answer(TRUTH), TRUTH, truncated=True).reward == INVALID_REWARD


@pytest.mark.parametrize("err,expected", [(0.05, 0.93), (0.10, 0.75), (0.20, 0.32), (0.30, 0.08)])
def test_r_p_scale(err, expected):
    lines = [
        f"{i} {o.p + err if o.p + err <= 1 else o.p - err:.4f} {o.v} {o.c} {o.ev}" for i, o in enumerate(TRUTH, 1)
    ]
    result = score(_block(*lines, "choice 3"), TRUTH)
    assert result.r_p == pytest.approx(expected, abs=0.005)


def test_r_arith_tolerance_band():
    spread = max(o.ev for o in TRUTH) - min(o.ev for o in TRUTH)
    tol = max(0.15, 0.05 * spread)

    def arith(offset):
        lines = [f"{i} {o.p} {o.v} {o.c} {o.ev + (offset if i == 1 else 0)}" for i, o in enumerate(TRUTH, 1)]
        return score(_block(*lines, "choice 3"), TRUTH).r_arith

    assert arith(0.9 * tol) == pytest.approx(1.0)
    assert arith(2.0 * tol) == pytest.approx(1 - 1 / 2 / 3, abs=1e-6)
    assert arith(3.5 * tol) == pytest.approx(2 / 3, abs=1e-6)


def test_r_arith_needs_the_choice_to_follow_own_numbers():
    lines = [f"{i} {o.p} {o.v} {o.c} {o.ev}" for i, o in enumerate(TRUTH, 1)]
    assert score(_block(*lines, "choice 1"), TRUTH).r_arith == 0.0


def test_signed_log_keeps_the_sign():
    assert signed_log(-math.e + 1) == pytest.approx(-1.0)
    assert signed_log(0.0) == 0.0


def test_choice_only_weights_read_only_the_choice():
    config = RewardConfig(weights=RewardWeights.choice_only())
    lines = [f"{i} 0.5 1 1 0" for i in range(1, 4)]
    result = score(_block(*lines, "choice 3"), TRUTH, config)
    assert result.reward == pytest.approx(result.r_choice)
    assert result.reward == pytest.approx(1.0, abs=1e-6)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
