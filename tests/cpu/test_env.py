"""The ``kscev_decision`` environment (PRD §6.4 Stage 2, Gate 1c): its episode grade is ``(R + 1) / 2`` of
``reward.score`` on the same completion, a cut or empty answer grades 0, and a rows.jsonl row converts losslessly."""

import importlib
import importlib.util
import json
import math
import random
import sys
import types
from unittest.mock import patch

import pytest

from halo_sport import env as kscev_env
from halo_sport.env import ENV_TYPE, answer_key, grade_completion, grade_of, grpo_record
from halo_sport.reward import SYSTEM_PROMPT, OptionTruth, engine_answer, score

try:  # Halo's training stack; the engine venv has none, so the environment tests skip there
    from halo.environments.registry import _environment_registry, build_environment
except ImportError:
    _environment_registry = None
try:  # the trainer's own env_config; its config module needs triton, which macOS lacks
    from halo.configs.grpo_environmental import EnvironmentConfig
except ImportError:
    EnvironmentConfig = None

TRUTH = [
    OptionTruth(0.89, 4.2, 1.1, 0.89 * 4.2 - 0.11 * 1.1, False, "clear", "low", "loss"),
    OptionTruth(0.48, 19.5, 3.4, 0.48 * 19.5 - 0.52 * 3.4, False, "O3:+0.2s", "high:3", "exposed:2"),
    OptionTruth(0.0, 12.0, 2.0, -2.0, False, "rule_block", "open", "dead"),
    OptionTruth(0.06, 100.0, -1.0, 6.0 + 0.94, True, "O7:-0.1s", "direct_win", "net_pos"),
]
LISTED = ["O3", "O7"]
ROW = {
    "id": "m:1:7",
    "system": SYSTEM_PROMPT,
    "prompt": "Sport: football\nYou are player 5 ...",
    "layout": "compact",
    "band": "medium",
    "truth": [t.__dict__ for t in TRUTH],
    "listed_ids": LISTED,
}


def _perturbed(rng: random.Random) -> str:
    """A completion near the engine answer: numbers jittered, sometimes another choice, sometimes a broken line."""
    lines = engine_answer(TRUTH).splitlines()
    out = []
    for line in lines:
        parts = line.split(" ")
        if len(parts) == 9 and parts[0].isdigit():
            p = min(1.0, max(0.0, float(parts[5]) + rng.uniform(-0.2, 0.2)))
            v, c = float(parts[6]) * rng.uniform(0.7, 1.3), float(parts[7]) * rng.uniform(0.7, 1.3)
            parts[5:9] = [f"{p:.2f}", f"{v:.1f}", f"{c:.1f}", f"{p * v - (1 - p) * c:.2f}"]
            line = " ".join(parts)
        elif line.startswith("choice") and rng.random() < 0.4:
            line = f"choice {rng.randint(1, len(TRUTH))}"
        out.append(line)
    if rng.random() < 0.15:
        del out[rng.randrange(1, len(out) - 1)]
    return "\n".join(out)


def _completions() -> list[str]:
    rng = random.Random(20261207)
    fixed = [engine_answer(TRUTH), "", "I would pass to option 2.", "<decision>\nchoice 2\n</decision>"]
    return fixed + [_perturbed(rng) for _ in range(16)]


def test_grade_is_half_r_plus_one_on_20_completions():
    completions = _completions()
    assert len(completions) == 20
    rewards = set()
    for text in completions:
        grade, breakdown = grade_completion(text, TRUTH, frozenset(LISTED))
        expected = score(text, TRUTH, frozenset(LISTED))
        assert breakdown == expected
        assert grade == pytest.approx((expected.reward + 1) / 2, abs=1e-12)
        assert 0.0 <= grade <= 1.0
        rewards.add(round(expected.reward, 6))
    assert -1.0 in rewards and len(rewards) >= 5  # the set spans invalid, partial and full answers


def test_cut_answer_grades_zero():
    grade, breakdown = grade_completion(engine_answer(TRUTH), TRUTH, frozenset(LISTED), truncated=True)
    assert breakdown.reward == -1.0 and grade == 0.0
    assert grade_of(1.0) == 1.0 and grade_of(-1.0) == 0.0


def test_grpo_record_round_trips_the_answer_key():
    record = grpo_record(ROW)
    assert set(record) == {"prompt", "answer", "id", "layout", "band"}
    truth, listed = answer_key(record["answer"])
    assert truth == TRUTH and listed == frozenset(LISTED)
    with pytest.raises(ValueError):
        grpo_record(ROW | {"system": "another prompt"})


def test_answer_key_requires_the_listed_ids():
    record = grpo_record(ROW)
    data = json.loads(record["answer"])
    del data["listed_ids"]
    with pytest.raises(KeyError):
        answer_key(json.dumps(data))


def test_an_invented_agent_id_grades_zero():
    text = engine_answer(TRUTH).replace("O3:", "O9:")
    assert "O9" not in LISTED
    grade, breakdown = grade_completion(text, TRUTH, frozenset(LISTED))
    assert grade == 0.0 and not breakdown.valid
    grade, breakdown = grade_completion(engine_answer(TRUTH), TRUTH, frozenset())
    assert grade == 0.0 and not breakdown.valid  # no listed agents: O3 and O7 are invented


# --- The Gate 1c checkers (halo_sport/jobs): grades of a smoke run, and trainer-vs-vLLM log-prob parity ---


def _import_with_stubs(module: str, *stubs: str):
    """Import a jobs module whose GPU-image dependencies (pandas, transformers) this venv may lack."""
    fakes = {name: types.ModuleType(name) for name in stubs if importlib.util.find_spec(name) is None}
    for fake in fakes.values():
        fake.AutoTokenizer = object
    with patch.dict(sys.modules, fakes):
        sys.modules.pop(module, None)
        return importlib.import_module(module)


@pytest.fixture(scope="module")
def check_grades():
    return _import_with_stubs("halo_sport.jobs.check_grades", "pandas")


@pytest.fixture(scope="module")
def parity():
    return _import_with_stubs("halo_sport.jobs.logprob_parity", "transformers")


def _smoke_episodes():
    record = grpo_record(ROW)
    keys = {record["prompt"]: answer_key(record["answer"])}
    text = engine_answer(TRUTH)
    good = (record["prompt"], text, grade_of(score(text, TRUTH, frozenset(LISTED)).reward))
    return keys, good


def test_check_grades_passes_a_matching_ten_step_run(check_grades):
    keys, good = _smoke_episodes()
    assert check_grades.verdict([good] * 3, keys, steps=check_grades.MIN_STEPS)["pass"]


@pytest.mark.parametrize("case", ["nonfinite grade", "unmatched episode", "wrong grade", "too few steps", "empty"])
def test_check_grades_fails(check_grades, case):
    keys, good = _smoke_episodes()
    prompt, text, grade = good
    episodes, steps = {
        "nonfinite grade": ([good, (prompt, text, math.nan)], 10),
        "unmatched episode": ([good, ("a prompt the run never saw", text, 0.0)], 10),
        "wrong grade": ([good, (prompt, text, grade - 0.01)], 10),
        "too few steps": ([good], 9),
        "empty": ([], 10),
    }[case]
    assert not check_grades.verdict(episodes, keys, steps)["pass"]


def _parity_row(i: int, n: int = 3, gap: float = 0.0, merged_gap: float = 0.0) -> dict:
    logp = [-0.5] * n
    return {"id": str(i), "ids": list(range(5 + n)), "start": 5,
            "logps": {"base": logp, "merged": logp},
            "engine": {"base": [x + gap for x in logp], "merged": [x + merged_gap for x in logp]}}  # fmt: skip


def test_parity_passes_twenty_prompts_within_the_margin(parity):
    rows = [_parity_row(i, gap=0.3, merged_gap=0.34) for i in range(parity.MIN_PROMPTS)]
    verdict = parity.parity_verdict(rows)
    assert verdict["pass"], verdict
    assert verdict["gap_merged_nats"] == pytest.approx(0.34)
    over = [_parity_row(i, gap=0.3, merged_gap=0.36) for i in range(parity.MIN_PROMPTS)]
    assert not parity.parity_verdict(over)["pass"]


@pytest.mark.parametrize("case", ["one token from one prompt", "19 prompts", "repeated prompt", "no target token",
                                  "short engine row", "nonfinite log-prob"])  # fmt: skip
def test_parity_rejects_too_little_or_broken_evidence(parity, case):
    rows = [_parity_row(i) for i in range(parity.MIN_PROMPTS)]
    if case == "one token from one prompt":
        rows = [_parity_row(0, n=1)]
    elif case == "19 prompts":
        rows = rows[:19]
    elif case == "repeated prompt":
        rows[1]["id"] = rows[0]["id"]
    elif case == "no target token":
        rows[0] = _parity_row(0, n=0)
    elif case == "short engine row":
        rows[0]["engine"]["merged"] = rows[0]["engine"]["merged"][:-1]
    else:
        rows[0]["engine"]["base"][0] = math.nan
    verdict = parity.parity_verdict(rows)
    assert not verdict["pass"] and verdict["reasons"], verdict


# --- The Halo environment itself (needs Halo's training stack: skipped in the engine venv) ---


@pytest.fixture
def env():
    if _environment_registry is None:
        pytest.skip("Halo's training stack is not installed")
    env_config = {} if EnvironmentConfig is None else EnvironmentConfig(environment_type=ENV_TYPE).to_env_config()
    before = dict(_environment_registry)
    kscev_env.register()
    yield build_environment(ENV_TYPE, env_config)
    for name in set(_environment_registry) - set(before):
        del _environment_registry[name]


def test_environment_grade_equals_reward_on_20_completions(env):
    record = grpo_record(ROW)
    completions = _completions()
    non_empty = [t for t in completions if t.strip()]
    ids, steps = env.reset([record["prompt"]] * len(non_empty), [{"answer": record["answer"]}] * len(non_empty))
    assert steps[0].observation[0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert steps[0].observation[1] == {"role": "user", "content": ROW["prompt"]}
    done = env.step(ids, non_empty, [{"finish_reason": "stop"}] * len(non_empty))
    for text, step in zip(non_empty, done, strict=True):
        assert step.done
        objective = step.trajectory.info["reward_components"]["reward/objective"]
        assert objective == pytest.approx(grade_of(score(text, TRUTH, frozenset(LISTED)).reward), abs=1e-12)


def test_environment_cut_and_empty_turns_end_truncated_with_grade_zero(env):
    record = grpo_record(ROW)
    ids, _ = env.reset([record["prompt"]] * 2, [{"answer": record["answer"]}] * 2)
    cut, empty = env.step(
        ids, [engine_answer(TRUTH)[:40], ""], [{"finish_reason": "length"}, {"finish_reason": "stop"}]
    )
    for step in (cut, empty):
        assert step.done and step.truncated
        assert step.trajectory.info["reward_components"]["reward/objective"] == 0.0


def test_environment_choice_only_arm(env):
    arm = kscev_env.KscevDecisionEnvironment(choice_only=True)
    record = grpo_record(ROW)
    ids, _ = arm.reset([record["prompt"]], [{"answer": record["answer"]}])
    (step,) = arm.step(ids, [engine_answer(TRUTH)], [{"finish_reason": "stop"}])
    assert step.trajectory.info["reward_components"]["reward/objective"] == pytest.approx(1.0)
    assert json.loads(record["answer"])["listed_ids"] == LISTED


def test_environment_weights_arms(env):
    record = grpo_record(ROW)
    full = kscev_env.KscevDecisionEnvironment()
    assert kscev_env.KscevDecisionEnvironment(weights={}).reward_config == full.reward_config
    zero = {"choice": 0.45, "p": 0, "vc": 0, "why": 0, "arith": 0, "audit": 0}
    choice45 = kscev_env.KscevDecisionEnvironment(weights=zero)
    assert choice45.reward_config.weights == kscev_env.RewardWeights(**zero)
    no_audit = kscev_env.KscevDecisionEnvironment(weights={"audit": 0})
    assert no_audit.reward_config.weights.audit == 0.0
    assert no_audit.reward_config.weights.choice == full.reward_config.weights.choice
    ids, _ = choice45.reset([record["prompt"]], [{"answer": record["answer"]}])
    (step,) = choice45.step(ids, [engine_answer(TRUTH)], [{"finish_reason": "stop"}])
    assert step.trajectory.info["reward_components"]["reward/objective"] == pytest.approx((0.45 + 1) / 2)


@pytest.mark.parametrize("bad", [{"chioce": 1.0}, {"audit": -0.1}, {"audit": float("nan")}, {"audit": True},
                                 {"choice": 0, "p": 0, "vc": 0, "why": 0, "arith": 0, "audit": 0}])
def test_environment_weights_refused(env, bad):
    with pytest.raises(ValueError):
        kscev_env.KscevDecisionEnvironment(weights=bad)


def test_environment_weights_and_choice_only_refused(env):
    with pytest.raises(ValueError):
        kscev_env.KscevDecisionEnvironment(choice_only=True, weights={"audit": 0})


def test_reward_weights_helper():
    from halo_sport.reward import RewardWeights  # noqa: PLC0415

    assert kscev_env.reward_weights({}) == RewardWeights()
    assert kscev_env.reward_weights({"audit": 0}) == RewardWeights(audit=0.0)
    zero = {"choice": 0.45, "p": 0, "vc": 0, "why": 0, "arith": 0, "audit": 0}
    assert kscev_env.reward_weights(zero) == RewardWeights(**zero)
    for bad in ({"chioce": 1.0}, {"audit": -0.1}, {"audit": float("nan")}, {"audit": True}, {"audit": float("inf")},
                {"choice": 0, "p": 0, "vc": 0, "why": 0, "arith": 0, "audit": 0}):
        with pytest.raises(ValueError):
            kscev_env.reward_weights(bad)

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
