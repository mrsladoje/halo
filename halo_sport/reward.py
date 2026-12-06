"""The output contract and the reward for one football decision (PRD §6.3).

The model answers in one ``<decision>`` block: one line ``id p v c ev`` per option, then ``choice id``. ``score``
parses the block strictly and returns ``R`` in [-1, 1] with its parts; an invalid answer scores ``R = -1``.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass

SYSTEM_PROMPT = "Answer in decision format: one line per option (id p v c ev), then the choice."

INVALID_REWARD = -1.0
OPEN_TAG = "<decision>"
CLOSE_TAG = "</decision>"

_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_OPTION_LINE = re.compile(rf"^(\d+) ({_NUMBER}) ({_NUMBER}) ({_NUMBER}) ({_NUMBER})$")
_CHOICE_LINE = re.compile(r"^choice (\d+)$")


@dataclass(frozen=True)
class OptionTruth:
    """The answer key of one option: success chance, value if it works, cost if it fails, expected value."""

    p: float
    v: float
    c: float
    ev: float
    is_shot: bool = False


@dataclass(frozen=True)
class OptionEstimate:
    """The model's own numbers for one option."""

    p: float
    v: float
    c: float
    ev: float


@dataclass(frozen=True)
class ParsedAnswer:
    """A valid answer: the estimates in option order (ID 1 first) and the chosen ID."""

    estimates: tuple[OptionEstimate, ...]
    choice: int
    text_before: str


@dataclass(frozen=True)
class RewardWeights:
    """Weights of the four reward parts; ``choice_only`` gives the reward-comparison arm (PRD §6.4)."""

    choice: float = 0.50
    p: float = 0.25
    vc: float = 0.15
    arith: float = 0.10

    @classmethod
    def choice_only(cls) -> RewardWeights:
        return cls(choice=1.0, p=0.0, vc=0.0, arith=0.0)


@dataclass(frozen=True)
class RewardConfig:
    """Reward weights and scales. ``p_scale`` is the ``R_p`` scale the hedged-``P`` monitor may sharpen to 0.02."""

    weights: RewardWeights = RewardWeights()
    p_scale: float = 0.035
    vc_scale: float = math.log(3.0)
    arith_floor: float = 0.15
    arith_rel: float = 0.05


@dataclass(frozen=True)
class RewardBreakdown:
    """``R`` and its parts. Parts are 0 for an invalid answer; ``reason`` says why it is invalid."""

    reward: float
    r_choice: float = 0.0
    r_p: float = 0.0
    r_vc: float = 0.0
    r_arith: float = 0.0
    valid: bool = False
    reason: str = ""
    choice: int | None = None
    tokens_before: int = 0


class InvalidAnswer(ValueError):
    """The answer breaks the output contract."""


def signed_log(x: float) -> float:
    """``sign(x) * ln(1 + |x|)``: a log scale that keeps the sign, because a shot's ``C`` can be negative."""
    return math.copysign(math.log1p(abs(x)), x)


def parse_answer(text: str, truth: Sequence[OptionTruth]) -> ParsedAnswer:
    """Parse one completion against its ``K`` options; raise ``InvalidAnswer`` on any breach of the contract."""
    if text.count(OPEN_TAG) != 1 or text.count(CLOSE_TAG) != 1:
        raise InvalidAnswer("not exactly one decision block")
    before, rest = text.split(OPEN_TAG, 1)
    body, after = rest.split(CLOSE_TAG, 1)
    if after.strip():
        raise InvalidAnswer("text after the decision block")
    lines = [line.strip() for line in body.strip().splitlines() if line.strip()]
    if not lines:
        raise InvalidAnswer("empty decision block")
    k = len(truth)
    choice_match = _CHOICE_LINE.match(lines[-1])
    if choice_match is None:
        raise InvalidAnswer("last line is not a choice line")
    option_lines = lines[:-1]
    if len(option_lines) != k:
        raise InvalidAnswer(f"{len(option_lines)} option lines for {k} options")
    by_id: dict[int, OptionEstimate] = {}
    for line in option_lines:
        match = _OPTION_LINE.match(line)
        if match is None:
            raise InvalidAnswer(f"option line does not parse: {line!r}")
        option_id = int(match.group(1))
        if not 1 <= option_id <= k:
            raise InvalidAnswer(f"option ID {option_id} is not in 1..{k}")
        if option_id in by_id:
            raise InvalidAnswer(f"duplicate option ID {option_id}")
        p, v, c, ev = (float(match.group(i)) for i in range(2, 6))
        if not all(math.isfinite(x) for x in (p, v, c, ev)):
            raise InvalidAnswer("non-finite number")
        if not 0.0 <= p <= 1.0:
            raise InvalidAnswer(f"probability {p} outside [0, 1]")
        if v < 0.0:
            raise InvalidAnswer(f"negative value {v}")
        if c < 0.0 and not truth[option_id - 1].is_shot:
            raise InvalidAnswer(f"negative cost {c} on a pass")
        by_id[option_id] = OptionEstimate(p, v, c, ev)
    choice = int(choice_match.group(1))
    if choice not in by_id:
        raise InvalidAnswer(f"choice {choice} is not a listed ID")
    return ParsedAnswer(tuple(by_id[i] for i in range(1, k + 1)), choice, before)


def best_index(truth: Sequence[OptionTruth]) -> int:
    """0-based index of the option with the highest true ``EV``."""
    return max(range(len(truth)), key=lambda i: truth[i].ev)


def choice_reward(choice_index: int, truth: Sequence[OptionTruth]) -> float:
    """``R_choice``: half graded by ``EV``, half for the best option."""
    evs = [o.ev for o in truth]
    spread = max(evs) - min(evs) + 1e-6
    graded = (evs[choice_index] - min(evs)) / spread
    return 0.5 * graded + 0.5 * float(choice_index == best_index(truth))


def score(
    text: str, truth: Sequence[OptionTruth], config: RewardConfig | None = None, *, truncated: bool = False
) -> RewardBreakdown:
    """Score one completion with ``config`` (the PRD defaults when ``None``); a cut completion scores ``R = -1``."""
    config = config or RewardConfig()
    if truncated:
        return RewardBreakdown(INVALID_REWARD, reason="cut by the length cap")
    try:
        answer = parse_answer(text, truth)
    except InvalidAnswer as error:
        return RewardBreakdown(INVALID_REWARD, reason=str(error))

    k = len(truth)
    est = answer.estimates
    choice_index = answer.choice - 1
    evs = [o.ev for o in truth]
    spread = max(evs) - min(evs) + 1e-6

    r_choice = choice_reward(choice_index, truth)
    r_p = math.exp(-sum((e.p - o.p) ** 2 for e, o in zip(est, truth, strict=True)) / k / config.p_scale)
    vc_err = sum(
        abs(signed_log(e.v) - signed_log(o.v)) + abs(signed_log(e.c) - signed_log(o.c))
        for e, o in zip(est, truth, strict=True)
    ) / (2 * k)
    r_vc = max(0.0, 1.0 - vc_err / config.vc_scale)
    tol = max(config.arith_floor, config.arith_rel * spread)
    arith = sum(min(1.0, max(0.0, 1.0 - (abs(e.ev - (e.p * e.v - (1 - e.p) * e.c)) - tol) / (2 * tol))) for e in est)
    top_ev = max(e.ev for e in est)
    r_arith = float(est[choice_index].ev == top_ev) * arith / k

    w = config.weights
    reward = w.choice * r_choice + w.p * r_p + w.vc * r_vc + w.arith * r_arith
    if not math.isfinite(reward):
        return RewardBreakdown(INVALID_REWARD, reason="non-finite reward")
    return RewardBreakdown(
        reward,
        r_choice,
        r_p,
        r_vc,
        r_arith,
        valid=True,
        choice=answer.choice,
        tokens_before=len(answer.text_before.split()),
    )


def format_answer(estimates: Sequence[OptionEstimate], choice: int) -> str:
    """The decision block for ``estimates`` in option order; SFT targets and the hack test use it."""
    lines = [f"{i} {e.p:.2f} {e.v:.1f} {e.c:.1f} {e.ev:.2f}" for i, e in enumerate(estimates, start=1)]
    return "\n".join([OPEN_TAG, *lines, f"choice {choice}", CLOSE_TAG])


def engine_answer(truth: Sequence[OptionTruth]) -> str:
    """The engine's own answer: the true numbers and the best choice.

    ``p``, ``v`` and ``c`` are rounded to their printed precision first and ``ev`` is computed from the rounded
    values, so the printed line keeps ``ev = p v - (1 - p) c`` and earns full ``R_arith``.
    """
    estimates = []
    for o in truth:
        p, v, c = round(o.p, 2), round(o.v, 1), round(o.c, 1)
        estimates.append(OptionEstimate(p, v, c, round(p * v - (1 - p) * c, 2)))
    return format_answer(estimates, best_index(truth) + 1)
