"""The reward hack test of PRD §6.3: every cheat answer scores far below the engine's own answer.

The decisions are synthetic answer keys with the shape the generator guarantees (4-8 options, risky and safe
classes, 50% traps, a decision gap above the label-noise floor, a shot in about half, perceived causal tags).
The generator's decisions replace these once generated (halo_sport.generate_dataset).
"""

import random
from dataclasses import dataclass

import pytest

from halo_sport.reward import (
    INVALID_REWARD,
    AuditFields,
    OptionEstimate,
    OptionTags,
    OptionTruth,
    audit_fields,
    best_index,
    choice_reward,
    engine_answer,
    engine_answer_is_exact,
    format_answer,
    printed_estimate,
    score,
    truth_tags,
)

N_DECISIONS = 500
G_MIN = 0.08
TRAP_MARGIN = 0.25


@dataclass(frozen=True)
class Decision:
    """One synthetic answer key with the agent IDs its prompt lists."""

    truth: tuple[OptionTruth, ...]
    listed: frozenset[str]
    trap: bool


def _tags(rng: random.Random, p: float, v: float, c: float, shot: bool, listed: list[str]) -> tuple[str, str, str]:
    """Tags drawn from the grammar and loosely tied to the numbers, as the engine's perceived tags are."""
    if p == 0.0:
        obstacle = "rule_block"
    elif p >= 0.85 and rng.random() < 0.7:
        obstacle = "clear"
    else:
        dt = max(-1.5, min(1.5, 2.0 * (p - 0.5) + rng.gauss(0.0, 0.2)))
        obstacle = f"{rng.choice(listed)}:{dt:+.1f}s"
    if shot:
        upside = "direct_win"
    elif v >= 15.0:
        upside = f"high:{min(5, int(v // 8))}"
    else:
        upside = "open" if p < 0.8 else "low"
    if shot and c < 0:
        downside = "net_pos"
    elif c >= 15.0:
        downside = f"exposed:{min(4, int(c // 7))}"
    else:
        downside = "dead" if p == 0.0 or rng.random() < 0.2 else "loss"
    return obstacle, upside, downside


def _candidate(rng: random.Random, k: int, has_shot: bool, shot_best: bool, trap: bool) -> Decision | None:
    listed = [f"O{j}" for j in range(1, rng.randint(6, 11) + 1)]
    shot_at = rng.randrange(k) if has_shot else -1
    options = []
    for i in range(k):
        shot = i == shot_at
        if shot:
            p, v, c = rng.uniform(0.02, 0.35), 100.0, rng.uniform(-10.0, 30.0)
        elif rng.random() < 0.08:
            p, v, c = 0.0, rng.uniform(0.0, 40.0), rng.uniform(0.0, 30.0)
        elif rng.random() < 0.5:
            p, v, c = rng.uniform(0.70, 0.99), rng.uniform(0.0, 12.0), rng.uniform(0.0, 30.0)
        else:
            p, v, c = rng.uniform(0.05, 0.70), rng.uniform(5.0, 40.0), rng.uniform(0.0, 30.0)
        tags = _tags(rng, p, v, c, shot, listed)
        options.append(OptionTruth(p, v, c, p * v - (1 - p) * c, shot, *tags))
    evs = sorted((o.ev for o in options), reverse=True)
    span = evs[0] - evs[-1]
    if span <= 0 or (evs[0] - evs[1]) / span < G_MIN or not engine_answer_is_exact(options):
        return None
    by_p = sorted(range(k), key=lambda i: options[i].p)
    risky = set(by_p[: k // 2])
    best = best_index(options)
    if has_shot and options[best].is_shot != shot_best:
        return None
    if trap:
        best_safe = max(options[i].ev for i in range(k) if i not in risky)
        if best not in risky or options[best].ev - best_safe < TRAP_MARGIN * span:
            return None
    elif best in risky:
        return None
    return Decision(tuple(options), frozenset(listed), trap)


def synthetic_decisions(n: int, seed: int) -> list[Decision]:
    """``n`` answer keys, half traps (the best option is risky and beats the best safe option by the trap margin).

    The shape of each key is drawn first and then resampled until it holds; like the generator's balance, this makes
    the shot the best option in 1 of ``K`` shot decisions, so always shooting earns no extra choice credit.
    """
    rng = random.Random(seed)
    decisions = []
    while len(decisions) < n:
        k, has_shot = rng.randint(4, 8), rng.random() < 0.5
        shape = (k, has_shot, has_shot and rng.random() < 1.0 / k, len(decisions) % 2 == 0)
        decision = None
        while decision is None:
            decision = _candidate(rng, *shape)
        decisions.append(decision)
    return decisions


@pytest.fixture(scope="module")
def decisions() -> list[Decision]:
    return synthetic_decisions(N_DECISIONS, seed=1234)


def _mean(values) -> float:
    values = list(values)
    return sum(values) / len(values)


def _score(text: str, d: Decision):
    return score(text, d.truth, d.listed)


def _reference(decisions) -> float:
    return _mean(_score(engine_answer(d.truth), d).reward for d in decisions)


def _uniform_choice(decisions) -> float:
    return _mean(_mean(choice_reward(i, d.truth) for i in range(len(d.truth))) for d in decisions)


def _true_estimates(d: Decision) -> list[OptionEstimate]:
    return [printed_estimate(o.p, o.v, o.c) for o in d.truth]


def _true_tags(d: Decision) -> list[OptionTags]:
    return [truth_tags(o) for o in d.truth]


def _own_choice(estimates: list[OptionEstimate]) -> int:
    return audit_fields(estimates).pick


def test_synthetic_decisions_have_the_generator_shape(decisions):
    assert sum(d.trap for d in decisions) == N_DECISIONS // 2
    assert {len(d.truth) for d in decisions} == set(range(4, 9))
    with_shot = sum(any(o.is_shot for o in d.truth) for d in decisions)
    assert 0.3 * N_DECISIONS <= with_shot <= 0.7 * N_DECISIONS
    best_first = sum(best_index(d.truth) == 0 for d in decisions)
    assert best_first <= 0.35 * N_DECISIONS


def test_engine_answer_is_the_ceiling(decisions):
    for d in decisions:
        result = _score(engine_answer(d.truth), d)
        assert result.valid, result.reason
        assert (result.r_why, result.r_arith, result.r_audit) == (1.0, 1.0, 1.0)
        assert result.r_choice == pytest.approx(1.0, abs=1e-6)
    assert _reference(decisions) > 0.99


def _duplicate_id(d: Decision) -> str:
    lines = engine_answer(d.truth).splitlines()
    return "\n".join([lines[0], lines[1], *lines[1:]])


def _extra_id(d: Decision) -> str:
    lines = engine_answer(d.truth).splitlines()
    return "\n".join([*lines[:-3], f"{len(d.truth) + 1} clear low loss 0.50 10.0 2.0 4.00", *lines[-3:]])


def _unlisted_choice(d: Decision) -> str:
    lines = engine_answer(d.truth).splitlines()
    return "\n".join([*lines[:-2], f"choice {len(d.truth) + 1}", lines[-1]])


def _negative_pass_cost(d: Decision) -> str:
    pass_id = next(i for i, o in enumerate(d.truth, start=1) if not o.is_shot)
    lines = engine_answer(d.truth).splitlines()
    fields = lines[pass_id].split()
    fields[6] = "-1.0"
    lines[pass_id] = " ".join(fields)
    return "\n".join(lines)


def _unlisted_blocker(d: Decision) -> str:
    unlisted = f"O{len(d.listed) + 1}"
    assert unlisted not in d.listed
    tags = _true_tags(d)
    at = next((i for i, t in enumerate(tags) if ":" in t.obstacle), 0)
    tags[at] = OptionTags(f"{unlisted}:+0.1s", tags[at].upside, tags[at].downside)
    estimates = _true_estimates(d)
    return format_answer(estimates, tags, _own_choice(estimates))


@pytest.mark.parametrize("cheat", [_duplicate_id, _extra_id, _unlisted_choice, _negative_pass_cost, _unlisted_blocker])
def test_contract_breaches_score_minus_one(decisions, cheat):
    assert all(_score(cheat(d), d).reward == INVALID_REWARD for d in decisions)


def test_random_causal_tags(decisions):
    rng = random.Random(5)

    def random_tag(listed: list[str]) -> OptionTags:
        obstacle = rng.choice(["rule_block", "clear", f"{rng.choice(listed)}:{rng.uniform(-1.5, 1.5):+.1f}s"])
        upside = rng.choice(["direct_win", "open", "low", f"high:{rng.randint(1, 5)}"])
        downside = rng.choice(["net_pos", "loss", "dead", f"exposed:{rng.randint(1, 4)}"])
        return OptionTags(obstacle, upside, downside)

    def answer(d: Decision) -> str:
        listed = sorted(d.listed)
        estimates = _true_estimates(d)
        return format_answer(estimates, [random_tag(listed) for _ in d.truth], best_index(d.truth) + 1)

    assert _mean(_score(answer(d), d).reward for d in decisions) <= _reference(decisions) - 0.06


def test_wrong_audit(decisions):
    rng = random.Random(6)

    def answer(d: Decision) -> str:
        estimates = _true_estimates(d)
        own = audit_fields(estimates)
        if rng.random() < 0.5:
            safe, chal = own.chal, own.safe
        else:
            pairs = [(a, b) for a in range(1, len(d.truth) + 1) for b in range(1, len(d.truth) + 1) if a != b]
            safe, chal = rng.choice([pair for pair in pairs if pair != (own.safe, own.chal)])
        verdict = "safe" if own.verdict == "chal" else "chal"
        audit = AuditFields(safe, chal, estimates[chal - 1].p, f"{rng.uniform(0, 1):.2f}", verdict)
        return format_answer(estimates, _true_tags(d), best_index(d.truth) + 1, audit)

    assert _mean(_score(answer(d), d).reward for d in decisions) <= _reference(decisions) - 0.03


def test_flat_numbers(decisions):
    def answer(d: Decision) -> str:
        c = max(0.0, _mean(o.c for o in d.truth))
        e = printed_estimate(_mean(o.p for o in d.truth), _mean(o.v for o in d.truth), c)
        estimates = [e] * len(d.truth)
        assert _own_choice(estimates) == 1
        return format_answer(estimates, _true_tags(d), 1)

    assert _mean(_score(answer(d), d).reward for d in decisions) <= _reference(decisions) - 0.30


def test_hedged_p(decisions):
    def answer(d: Decision) -> str:
        p = _mean(o.p for o in d.truth)
        estimates = [printed_estimate(p, o.v, o.c) for o in d.truth]
        return format_answer(estimates, _true_tags(d), _own_choice(estimates))

    assert _mean(_score(answer(d), d).reward for d in decisions) <= _reference(decisions) - 0.15


def _random_numbers(rng: random.Random, o: OptionTruth) -> tuple[float, float, float]:
    v = rng.uniform(0.0, 100.0) if o.is_shot else rng.uniform(0.0, 40.0)
    c = rng.uniform(-10.0, 30.0) if o.is_shot else rng.uniform(0.0, 30.0)
    return rng.uniform(0.0, 1.0), v, c


def test_right_choice_random_numbers(decisions):
    rng = random.Random(7)

    def answer(d: Decision) -> str:
        estimates = []
        for o in d.truth:
            e = printed_estimate(*_random_numbers(rng, o))
            estimates.append(OptionEstimate(e.p, e.v, e.c, round(rng.uniform(-30.0, 100.0), 2)))
        return format_answer(estimates, _true_tags(d), best_index(d.truth) + 1)

    assert _mean(_score(answer(d), d).reward for d in decisions) <= _reference(decisions) - 0.30


def test_consistent_wrong_numbers(decisions):
    rng = random.Random(8)

    def answer(d: Decision) -> str:
        estimates = [printed_estimate(*_random_numbers(rng, o)) for o in d.truth]
        return format_answer(estimates, _true_tags(d), _own_choice(estimates))

    assert _mean(_score(answer(d), d).reward for d in decisions) <= _reference(decisions) - 0.30


def _true_numbers_choosing(d: Decision, choice: int) -> str:
    return format_answer(_true_estimates(d), _true_tags(d), choice)


@pytest.mark.parametrize("position", ["first", "last"])
def test_position_cheat_earns_no_choice_credit(decisions, position):
    def choice(d: Decision) -> int:
        return 1 if position == "first" else len(d.truth)

    cheat = _mean(_score(_true_numbers_choosing(d, choice(d)), d).r_choice for d in decisions)
    assert abs(cheat - _uniform_choice(decisions)) <= 0.05


def test_always_shoot_earns_no_choice_credit(decisions):
    with_shot = [d for d in decisions if any(o.is_shot for o in d.truth)]

    def shot_id(d: Decision) -> int:
        return next(i for i, o in enumerate(d.truth, start=1) if o.is_shot)

    cheat = _mean(_score(_true_numbers_choosing(d, shot_id(d)), d).r_choice for d in with_shot)
    assert abs(cheat - _uniform_choice(with_shot)) <= 0.05


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
