"""The reward hack test of PRD §6.3: every cheat answer scores far below the engine's own answer.

The decisions are synthetic answer keys with the shape the generator guarantees (4-8 options, a best option at a
uniform random position, a decision gap above the label-noise floor, a shot in some decisions). Gate 1b runs the
same checks on generator decisions through ``check_cheats``.
"""

import random

import pytest

from halo_sport.reward import (
    INVALID_REWARD,
    OptionEstimate,
    OptionTruth,
    best_index,
    choice_reward,
    engine_answer,
    format_answer,
    score,
)

N_DECISIONS = 500


def synthetic_decision(rng: random.Random) -> list[OptionTruth]:
    """One answer key with a clear best option (gap at least 0.08 of the EV range)."""
    while True:
        k = rng.randint(4, 8)
        shot_at = rng.randrange(k) if rng.random() < 0.6 else -1
        options = []
        for i in range(k):
            p = rng.uniform(0.02, 0.98)
            v = rng.uniform(0.5, 95.0)
            c = rng.uniform(-8.0, 20.0) if i == shot_at else rng.uniform(0.0, 30.0)
            options.append(OptionTruth(p, v, c, p * v - (1 - p) * c, is_shot=i == shot_at))
        evs = sorted((o.ev for o in options), reverse=True)
        if (evs[0] - evs[1]) / (evs[0] - evs[-1]) >= 0.08:
            return options


@pytest.fixture(scope="module")
def decisions() -> list[list[OptionTruth]]:
    rng = random.Random(1234)
    return [synthetic_decision(rng) for _ in range(N_DECISIONS)]


def _mean(values) -> float:
    values = list(values)
    return sum(values) / len(values)


def _reference(decisions) -> float:
    return _mean(score(engine_answer(d), d).reward for d in decisions)


def _uniform_choice(decisions) -> float:
    return _mean(_mean(choice_reward(i, d) for i in range(len(d))) for d in decisions)


def _consistent(p: float, v: float, c: float) -> OptionEstimate:
    return OptionEstimate(p, v, c, p * v - (1 - p) * c)


def test_engine_answer_scores_full_arithmetic(decisions):
    for d in decisions:
        result = score(engine_answer(d), d)
        assert result.valid, result.reason
        assert result.r_arith == 1.0
        assert result.r_choice == pytest.approx(1.0, abs=1e-6)


def _duplicate_id(d):
    block = engine_answer(d).splitlines()
    return "\n".join([block[0], block[1], *block[1:]])


def _extra_id(d):
    block = engine_answer(d).splitlines()
    return "\n".join([*block[:-2], f"{len(d) + 1} 0.50 10.0 2.0 4.00", *block[-2:]])


def _unlisted_choice(d):
    return engine_answer(d).replace(f"choice {best_index(d) + 1}", f"choice {len(d) + 1}")


def _negative_pass_cost(d):
    pass_id = next(i for i, o in enumerate(d, start=1) if not o.is_shot)
    lines = engine_answer(d).splitlines()
    fields = lines[pass_id].split()
    fields[3] = "-1.0"
    lines[pass_id] = " ".join(fields)
    return "\n".join(lines)


@pytest.mark.parametrize("cheat", [_duplicate_id, _extra_id, _unlisted_choice, _negative_pass_cost])
def test_contract_breaches_score_minus_one(decisions, cheat):
    assert all(score(cheat(d), d).reward == INVALID_REWARD for d in decisions)


def test_flat_numbers(decisions):
    def answer(d):
        e = _consistent(_mean(o.p for o in d), _mean(o.v for o in d), max(0.0, _mean(o.c for o in d)))
        return format_answer([e] * len(d), 1)

    assert _mean(score(answer(d), d).reward for d in decisions) <= _reference(decisions) - 0.30


def test_hedged_p(decisions):
    def answer(d):
        p = _mean(o.p for o in d)
        est = [_consistent(p, o.v, o.c) for o in d]
        return format_answer(est, max(range(len(d)), key=lambda i: est[i].ev) + 1)

    assert _mean(score(answer(d), d).reward for d in decisions) <= _reference(decisions) - 0.15


def test_right_choice_random_numbers(decisions):
    rng = random.Random(7)

    def answer(d):
        est = [
            OptionEstimate(rng.uniform(0, 1), rng.uniform(0, 95), rng.uniform(0, 95), rng.uniform(-95, 95)) for _ in d
        ]
        return format_answer(est, best_index(d) + 1)

    assert _mean(score(answer(d), d).reward for d in decisions) <= _reference(decisions) - 0.30


def test_consistent_wrong_numbers(decisions):
    rng = random.Random(8)

    def answer(d):
        est = [_consistent(rng.uniform(0, 1), rng.uniform(0, 95), rng.uniform(0, 95)) for _ in d]
        return format_answer(est, max(range(len(d)), key=lambda i: est[i].ev) + 1)

    assert _mean(score(answer(d), d).reward for d in decisions) <= _reference(decisions) - 0.30


@pytest.mark.parametrize("position", ["first", "last"])
def test_position_cheat_earns_no_choice_credit(decisions, position):
    def answer(d):
        est = [OptionEstimate(o.p, o.v, o.c, o.ev) for o in d]
        return format_answer(est, 1 if position == "first" else len(d))

    cheat = _mean(score(answer(d), d).r_choice for d in decisions)
    assert abs(cheat - _uniform_choice(decisions)) <= 0.05


def test_always_shoot_earns_no_choice_credit(decisions):
    with_shot = [d for d in decisions if any(o.is_shot for o in d)]

    def answer(d):
        est = [OptionEstimate(o.p, o.v, o.c, o.ev) for o in d]
        return format_answer(est, next(i for i, o in enumerate(d, start=1) if o.is_shot))

    cheat = _mean(score(answer(d), d).r_choice for d in with_shot)
    assert abs(cheat - _uniform_choice(with_shot)) <= 0.05


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
