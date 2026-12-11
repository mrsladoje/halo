"""The output contract and the reward for one decision (PRD §6.3).

The model answers in one ``<decision>`` block: per option ``id target obstacle upside downside p v c ev``, then the
audit line (with the pot-odds ``ratio=<num>/<den>`` written before ``p_break``), then ``choice id``. ``score`` parses the block strictly and returns ``R`` in [-1, 1] with its parts; an invalid
answer scores ``R = -1``. ``audit_fields`` is the one pot-odds audit rule for both the reward and the SFT targets.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal, DecimalException
from fractions import Fraction

SYSTEM_PROMPT = (
    "Answer in decision format: one line per option (id target obstacle upside downside p v c ev), "
    "then the audit line, then the choice."
)

# The causal-tag drill rows of SFT (PRD §6.4 Stage 1): tags only, no numbers, no audit, no choice. Never a GRPO or
# evaluation format.
TAGS_SYSTEM_PROMPT = "Answer in causal-tag format: one line per option (id target obstacle upside downside)."
TAGS_OPEN, TAGS_CLOSE = "<tags>", "</tags>"

INVALID_REWARD = -1.0
OPEN_TAG = "<decision>"
CLOSE_TAG = "</decision>"
ABOVE_ONE = ">1.00"
EDGE_ZERO = "0.00"

_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_OPTION_LINE = re.compile(rf"^(\d+) (\S+) (\S+) (\S+) (\S+) ({_NUMBER}) ({_NUMBER}) ({_NUMBER}) ({_NUMBER})$")
_AUDIT_LINE = re.compile(
    rf"^audit safe=(\d+) chal=(\d+) p=({_NUMBER}) ratio=({_NUMBER})/({_NUMBER}) "
    rf"p_break=({re.escape(ABOVE_ONE)}|{_NUMBER}) verdict=(chal|safe)$"
)
_CHOICE_LINE = re.compile(r"^choice (\d+)$")
_AGENT_OBSTACLE = re.compile(r"^([A-Za-z][A-Za-z0-9_]*):([+-](?:\d+(?:\.\d*)?|\.\d+))s$")
_COUNT_TAG = re.compile(r"^(high|exposed):(\d+)$")
_UPSIDE_WORDS = frozenset({"direct_win", "open", "low"})
_DOWNSIDE_WORDS = frozenset({"net_pos", "loss", "dead"})
_TINY_SPAN = Fraction(1, 10**6)
_P_BREAK_TOL = Fraction(5, 100)
_RATIO_TOL = Fraction(5, 100)
_MAX_INT_DIGITS = 18  # an ID or a count longer than this does not parse (int() refuses over 4,300 digits)


@dataclass(frozen=True)
class OptionTruth:
    """The answer key of one option: true numbers, the perceived-state causal tags ("" when untagged), and the
    option's ``target`` word from the prompt's OPTIONS table ("" when unknown: the written target is then not checked)."""

    p: float
    v: float
    c: float
    ev: float
    is_shot: bool = False
    obstacle: str = ""
    upside: str = ""
    downside: str = ""
    target: str = ""


@dataclass(frozen=True)
class OptionEstimate:
    """The model's own numbers for one option."""

    p: float
    v: float
    c: float
    ev: float


@dataclass(frozen=True)
class OptionTags:
    """The three causal tags of one option line, as written, and the echoed option ``target`` ("" renders as ``-``)."""

    obstacle: str
    upside: str
    downside: str
    target: str = ""


@dataclass(frozen=True)
class AuditFields:
    """One audit line with 1-based ``safe`` and ``chal``. ``p_star`` is the exact break-even chance, or ``None``
    when ``p_break`` is an edge-case word (``>1.00``, or ``0.00`` from an edge case). ``num`` and ``den`` are the
    pot-odds ratio ``(ev_S + c_R) / (v_R + c_R)``, written on every audit line, edge cases included."""

    safe: int
    chal: int
    p: float
    p_break: str
    verdict: str
    p_star: Fraction | None = None
    num: Fraction = Fraction(0)
    den: Fraction = Fraction(0)

    @property
    def pick(self) -> int:
        """The ID the verdict picks: ``chal`` on ``chal``, ``safe`` on ``safe``."""
        return self.chal if self.verdict == "chal" else self.safe

    def line(self) -> str:
        return (
            f"audit safe={self.safe} chal={self.chal} p={self.p:.2f} "
            f"ratio={signed_two_decimals(self.num)}/{signed_two_decimals(self.den)} "
            f"p_break={self.p_break} verdict={self.verdict}"
        )


@dataclass(frozen=True)
class ParsedAnswer:
    """A valid answer in option order (ID 1 first): estimates, tags, the audit line, and the chosen ID.

    ``estimates`` hold the exact written decimals as Fractions; ``score`` reads floats for the smooth parts.
    """

    estimates: tuple[OptionEstimate, ...]
    tags: tuple[OptionTags, ...]
    audit: AuditFields
    choice: int
    text_before: str
    echo_dropped: int = 0  # option lines accepted only after the echoed-OPTIONS-cell rule (``echo_cells``)


@dataclass(frozen=True)
class RewardWeights:
    """Weights of the six reward parts; ``choice_only`` gives the reward-comparison arm (PRD §6.4)."""

    choice: float = 0.45
    p: float = 0.20
    vc: float = 0.13
    why: float = 0.10
    arith: float = 0.08
    audit: float = 0.04

    @classmethod
    def choice_only(cls) -> RewardWeights:
        return cls(choice=1.0, p=0.0, vc=0.0, why=0.0, arith=0.0, audit=0.0)


@dataclass(frozen=True)
class RewardConfig:
    """Reward weights and scales. ``p_scale`` is the ``R_p`` scale the hedged-``P`` monitor may sharpen to 0.02."""

    weights: RewardWeights = RewardWeights()
    p_scale: float = 0.035
    vc_scale: float = math.log(3.0)
    dt_scale: float = 0.25
    arith_floor: float = 0.15
    arith_rel: float = 0.05


@dataclass(frozen=True)
class RewardBreakdown:
    """``R`` and its parts. Parts are 0 for an invalid answer; ``reason`` says why it is invalid."""

    reward: float
    r_choice: float = 0.0
    r_p: float = 0.0
    r_vc: float = 0.0
    r_why: float = 0.0
    r_arith: float = 0.0
    r_audit: float = 0.0
    valid: bool = False
    reason: str = ""
    choice: int | None = None
    tokens_before: int = 0


class InvalidAnswer(ValueError):
    """The answer breaks the output contract."""


def signed_log(x: float) -> float:
    """``sign(x) * ln(1 + |x|)``: a log scale that keeps the sign, because a shot's ``C`` can be negative."""
    return math.copysign(math.log1p(abs(x)), x)


def _exact(x: float | Fraction) -> Fraction:
    # A Fraction is already exact (a parsed answer keeps its written decimals). The shortest repr of a rounded float
    # is the decimal that was printed, so the audit is exact on it.
    return x if isinstance(x, Fraction) else Fraction(repr(float(x)))


def _two_decimals(x: Fraction) -> str:
    """A non-negative value at 2 decimals, half to even (a negative value would print wrongly: use the signed one)."""
    hundredths = round(x * 100)
    return f"{hundredths // 100}.{hundredths % 100:02d}"


def signed_two_decimals(x: Fraction) -> str:
    """Any value at 2 decimals, half to even; a value that rounds to zero prints ``0.00``, never ``-0.00``."""
    body = _two_decimals(abs(Fraction(x)))
    return ("-" if x < 0 and body != "0.00" else "") + body


def audit_fields(estimates: Sequence[OptionEstimate]) -> AuditFields:
    """The pot-odds audit line of PRD §6.3 for ``estimates`` in option order, computed exactly on their decimals.

    The fields may be floats (printed values) or Fractions (the written decimals of a parsed answer, so two written
    numbers that differ only past float precision still order as written).
    """
    k = len(estimates)
    if k < 2:
        raise ValueError(f"an audit needs at least 2 options, got {k}")
    s = max(range(k), key=lambda i: (estimates[i].p, estimates[i].ev, -i))
    r = max((i for i in range(k) if i != s), key=lambda i: (estimates[i].ev, estimates[i].v, -i))
    ev_s, ev_r = _exact(estimates[s].ev), _exact(estimates[r].ev)
    v_r, c_r = _exact(estimates[r].v), _exact(estimates[r].c)
    num, den = ev_s + c_r, v_r + c_r
    p_star = None
    if v_r + c_r <= _TINY_SPAN:
        p_break, chal = (ABOVE_ONE if ev_s + c_r > 0 else EDGE_ZERO), ev_r > ev_s
    elif v_r <= ev_s:
        p_break, chal = ABOVE_ONE, False
    elif ev_s + c_r <= 0:
        p_break, chal = EDGE_ZERO, True
    else:
        p_star = (ev_s + c_r) / (v_r + c_r)
        p_break, chal = _two_decimals(p_star), ev_r > ev_s
    return AuditFields(s + 1, r + 1, float(estimates[r].p), p_break, "chal" if chal else "safe", p_star, num, den)


def _obstacle(tag: str, listed_ids: frozenset[str] | None) -> tuple[str, str, float] | None:
    """``(kind, agent_id, dt)`` of an obstacle tag, or ``None`` when it breaks the grammar or names an agent outside
    ``listed_ids`` (``None`` skips that check: grading a tag already validated, or the answer key)."""
    if tag in ("rule_block", "clear"):
        return tag, "", 0.0
    match = _AGENT_OBSTACLE.match(tag)
    if match is None:
        return None
    dt = float(match.group(2))
    if not math.isfinite(dt) or (listed_ids is not None and match.group(1) not in listed_ids):
        return None
    return "agent", match.group(1), dt


def _count_tag(tag: str, words: frozenset[str], counted: str) -> tuple[str, int] | None:
    """``(kind, n)`` of an upside or downside tag, or ``None`` when it breaks the grammar."""
    if tag in words:
        return tag, 0
    match = _COUNT_TAG.match(tag)
    if match is None or match.group(1) != counted or len(match.group(2)) > _MAX_INT_DIGITS:
        return None
    n = int(match.group(2))
    return (counted, n) if n >= 1 else None


def _upside(tag: str) -> tuple[str, int] | None:
    return _count_tag(tag, _UPSIDE_WORDS, "high")


def _downside(tag: str) -> tuple[str, int] | None:
    return _count_tag(tag, _DOWNSIDE_WORDS, "exposed")


def _id(text: str) -> int:
    """A written ID: digits that parse to an int, or ``InvalidAnswer`` (never ``ValueError``) when too long."""
    if len(text) > _MAX_INT_DIGITS:
        raise InvalidAnswer(f"integer of {len(text)} digits")
    return int(text)


def _finite(text: str) -> float:
    x = float(text)
    if not math.isfinite(x):
        raise InvalidAnswer(f"non-finite number {text}")
    return x


def _written(text: str) -> Decimal:
    """The exact written value of a number, for range and sign checks. ``Decimal`` keeps every digit and any exponent,
    so ``1.0000000000000001`` stays above 1 and ``-1e-400`` stays below 0, where ``float`` rounds them to 1.0 and -0.0.
    A minus with only zero digits (``-0.00``) is zero, not negative. An exponent beyond ``Decimal``'s range (more
    than 18 digits) is ``InvalidAnswer``, never ``decimal.InvalidOperation``."""
    _finite(text)
    try:
        value = Decimal(text)
        value.compare(0)  # the range and sign checks compare with 0 and 1; a value they cannot compare is invalid
        value.compare(1)
    except (DecimalException, ArithmeticError, ValueError) as error:
        raise InvalidAnswer(f"number {text[:40]} outside the exact range") from error
    return value


def _check_unit(text: str, what: str) -> None:
    if not 0 <= _written(text) <= 1:
        raise InvalidAnswer(f"{what} {text} outside [0, 1]")


def _decimal(text: str) -> Fraction:
    """The exact value of a written finite number. Past 400 mantissa characters or a 5-digit exponent, the float's
    own decimal stands in: those digits are beyond any float, and an exact 10 ** exponent would not finish."""
    x = _finite(text)
    mantissa, _, exponent = text.lower().partition("e")
    if len(mantissa) > 400 or len(exponent) > 5:
        return _exact(x)
    try:
        return Fraction(text)
    except ValueError:
        return _exact(x)


def _parse_audit(line: str, k: int) -> AuditFields:
    match = _AUDIT_LINE.match(line)
    if match is None:
        raise InvalidAnswer(f"audit line does not parse: {line!r}")
    safe, chal = _id(match.group(1)), _id(match.group(2))
    if not (1 <= safe <= k and 1 <= chal <= k) or safe == chal:
        raise InvalidAnswer(f"audit names safe={safe} chal={chal}, not two different listed IDs")
    _check_unit(match.group(3), "audit probability")
    p = _finite(match.group(3))
    num, den = _decimal(match.group(4)), _decimal(match.group(5))
    p_break = match.group(6)
    if p_break != ABOVE_ONE:
        _check_unit(p_break, "audit p_break")
    p_star = None if p_break == ABOVE_ONE else _decimal(p_break)
    return AuditFields(safe, chal, p, p_break, match.group(7), p_star, num, den)


def _drop_echo(fields: Sequence[str], cells: Sequence[str]) -> list[str] | None:
    """The 9 contract fields of an option line that carries ``n >= 1`` extra fields right after its target, when those
    extra fields are, in order, printed cells of the SAME option's OPTIONS row (any column but ``id`` and ``target``);
    else ``None``. Model-agnostic: it reads only the field count, one fixed position and the prompt's own cells."""
    if len(fields) <= 9:
        return None
    extra = list(fields[2 : len(fields) - 7])
    j = 0
    for cell in cells:
        if j < len(extra) and extra[j] == cell:
            j += 1
    if j != len(extra):
        return None
    return [*fields[:2], *fields[2 + len(extra) :]]


def parse_answer(
    text: str,
    truth: Sequence[OptionTruth],
    listed_ids: frozenset[str] = frozenset(),
    *,
    echo_cells: Sequence[Sequence[str]] | None = None,
) -> ParsedAnswer:
    """Parse one completion against its ``K`` options; raise ``InvalidAnswer`` on any breach of the contract.

    ``listed_ids`` are the agent IDs the prompt lists; an agent obstacle naming any other ID is invalid, so an empty
    set accepts no agent ID at all (PRD §6.3: only listed agent IDs). Each option line echoes its option's ``target``
    word; where the key knows it (``truth[i].target`` not empty), any other word is invalid, so a line copied from
    another option is rejected.

    ``echo_cells`` (transfer scoring only; ``option_cells`` of the prompt): an option line with extra fields after its
    target is accepted when ``_drop_echo`` removes them; the other 9 fields then pass every unchanged check. ``None``
    (the default: training reward, SFT checks) keeps the strict contract byte-identical.
    """
    if text.count(OPEN_TAG) != 1 or text.count(CLOSE_TAG) != 1:
        raise InvalidAnswer("not exactly one decision block")
    if text.index(CLOSE_TAG) < text.index(OPEN_TAG):
        raise InvalidAnswer("the block closes before it opens")
    before, rest = text.split(OPEN_TAG, 1)
    body, after = rest.split(CLOSE_TAG, 1)
    if after.strip():
        raise InvalidAnswer("text after the decision block")
    lines = [line.strip() for line in body.strip().splitlines() if line.strip()]
    k = len(truth)
    if len(lines) < 2:
        raise InvalidAnswer("no audit and choice lines")
    choice_match = _CHOICE_LINE.match(lines[-1])
    if choice_match is None:
        raise InvalidAnswer("last line is not a choice line")
    audit = _parse_audit(lines[-2], k)
    option_lines = lines[:-2]
    if len(option_lines) != k:
        raise InvalidAnswer(f"{len(option_lines)} option lines for {k} options")
    by_id: dict[int, tuple[OptionEstimate, OptionTags]] = {}
    echo_dropped = 0
    for line in option_lines:
        match = _OPTION_LINE.match(line)
        if match is None and echo_cells is not None:
            fields = line.split(" ")
            if fields[0].isdigit() and len(fields[0]) <= _MAX_INT_DIGITS and 1 <= int(fields[0]) <= len(echo_cells):
                kept = _drop_echo(fields, echo_cells[int(fields[0]) - 1])
                if kept is not None:
                    match = _OPTION_LINE.match(" ".join(kept))
                    echo_dropped += match is not None
        if match is None:
            raise InvalidAnswer(f"option line does not parse: {line!r}")
        option_id = _id(match.group(1))
        if not 1 <= option_id <= k:
            raise InvalidAnswer(f"option ID {option_id} is not in 1..{k}")
        if option_id in by_id:
            raise InvalidAnswer(f"duplicate option ID {option_id}")
        written_target = match.group(2)
        want_target = truth[option_id - 1].target
        if want_target and written_target != want_target:
            raise InvalidAnswer(f"option {option_id} target {written_target[:40]!r} is not {want_target!r}")
        tags = OptionTags(match.group(3), match.group(4), match.group(5), written_target)
        if _obstacle(tags.obstacle, listed_ids) is None:
            raise InvalidAnswer(f"invalid obstacle tag {tags.obstacle!r}")
        if _upside(tags.upside) is None:
            raise InvalidAnswer(f"invalid upside tag {tags.upside!r}")
        if _downside(tags.downside) is None:
            raise InvalidAnswer(f"invalid downside tag {tags.downside!r}")
        # Range and sign checks read the written decimal (``_written``), never a rounded float or Fraction.
        _check_unit(match.group(6), "probability")
        if _written(match.group(7)) < 0:
            raise InvalidAnswer(f"negative value {match.group(7)}")
        if _written(match.group(8)) < 0 and not truth[option_id - 1].is_shot:
            raise InvalidAnswer(f"negative cost {match.group(8)} on a pass")
        p, v, c, ev = (_decimal(match.group(i)) for i in range(6, 10))
        by_id[option_id] = (OptionEstimate(p, v, c, ev), tags)
    choice = _id(choice_match.group(1))
    if choice not in by_id:
        raise InvalidAnswer(f"choice {choice} is not a listed ID")
    ordered = [by_id[i] for i in range(1, k + 1)]
    return ParsedAnswer(
        tuple(e for e, _ in ordered), tuple(t for _, t in ordered), audit, choice, before, echo_dropped
    )


def option_targets(prompt: str) -> list[str]:
    """The ``target`` word of every option, in option order, read back from a prompt in any
    ``decision.render_layout`` layout (the column named ``target`` in ``compact`` and ``reordered``, ``target=`` in
    ``summary``). It completes the answer key of a stored row whose truth has no targets;
    ``tag_verifier.parse_prompt`` reads the same table on its own."""
    lines = prompt.splitlines()
    at = lines.index("OPTIONS")
    out: list[str] = []
    rows = lines[at + 1 :]
    if rows and rows[0].startswith("id "):
        column = rows[0].split().index("target")
        for k, row in enumerate(rows[1:], start=1):
            fields = row.split()
            if not fields or fields[0] != str(k):
                break
            out.append(fields[column])
    else:
        for k, row in enumerate(rows, start=1):
            fields = row.split()
            if not fields or fields[0] != str(k) or not fields[1].startswith("target="):
                break
            out.append(fields[1].removeprefix("target="))
    if not out:
        raise ValueError("the prompt lists no options")
    return out


def option_cells(prompt: str) -> list[list[str]]:
    """The printed cells of every option's OPTIONS row except ``id`` and ``target``, in option order and column order
    (the table ``option_targets`` reads; ``summary`` layout: the full ``key=value`` tokens after ``target=``). The
    echoed-cell rule of ``parse_answer`` (``echo_cells``) reads only these strings."""
    lines = prompt.splitlines()
    at = lines.index("OPTIONS")
    out: list[list[str]] = []
    rows = lines[at + 1 :]
    if rows and rows[0].startswith("id "):
        header = rows[0].split()
        skip = {header.index("id"), header.index("target")}
        for k, row in enumerate(rows[1:], start=1):
            fields = row.split()
            if not fields or fields[0] != str(k):
                break
            out.append([f for j, f in enumerate(fields) if j not in skip])
    else:
        for k, row in enumerate(rows, start=1):
            fields = row.split()
            if not fields or fields[0] != str(k) or len(fields) < 2 or not fields[1].startswith("target="):
                break
            out.append(fields[2:])
    if not out:
        raise ValueError("the prompt lists no options")
    return out


def best_index(truth: Sequence[OptionTruth]) -> int:
    """0-based index of the option with the highest true ``EV``."""
    return max(range(len(truth)), key=lambda i: truth[i].ev)


def choice_reward(choice_index: int, truth: Sequence[OptionTruth]) -> float:
    """``R_choice``: half graded by ``EV``, half for the best option."""
    evs = [o.ev for o in truth]
    spread = max(evs) - min(evs) + 1e-6
    graded = (evs[choice_index] - min(evs)) / spread
    return 0.5 * graded + 0.5 * float(choice_index == best_index(truth))


def _count_score(guess: tuple[str, int] | None, true: tuple[str, int] | None) -> float:
    if guess is None or true is None or guess[0] != true[0]:
        return 0.0
    return max(0.0, 1.0 - abs(guess[1] - true[1]) / 2.0)


def why_score(tags: OptionTags, truth: OptionTruth, dt_scale: float = 0.25) -> float:
    """One option's causal-tag score ``0.50 s_obstacle + 0.25 s_upside + 0.25 s_downside``; an untagged key gives 0."""
    guess, true = _obstacle(tags.obstacle, None), _obstacle(truth.obstacle, None)
    s_obstacle = 0.0
    if guess is not None and true is not None and guess[0] == true[0]:
        if guess[0] != "agent":
            s_obstacle = 1.0
        else:
            gap = guess[2] - true[2]  # a finite margin can be huge: gap * gap goes to inf (exp gives 0), ** raises
            s_obstacle = 0.5 * float(guess[1] == true[1]) + 0.5 * math.exp(-(gap * gap) / dt_scale)
    s_upside = _count_score(_upside(tags.upside), _upside(truth.upside))
    s_downside = _count_score(_downside(tags.downside), _downside(truth.downside))
    return 0.50 * s_obstacle + 0.25 * s_upside + 0.25 * s_downside


def audit_score(written: AuditFields, estimates: Sequence[OptionEstimate], choice: int) -> float:
    """``R_audit``: five equal parts (0.20 each), each checked against ``audit_fields`` of the model's own option
    lines: the roles, the ``p`` copy, the ``ratio`` (numerator and denominator each within 0.05), ``p_break``, and the
    verdict with a matching choice."""
    own = audit_fields(estimates)
    roles = written.safe == own.safe and written.chal == own.chal
    p_right = f"{written.p:.2f}" == f"{own.p:.2f}"
    ratio_right = abs(written.num - own.num) <= _RATIO_TOL and abs(written.den - own.den) <= _RATIO_TOL
    if own.p_star is not None:
        p_break_right = written.p_star is not None and abs(written.p_star - own.p_star) <= _P_BREAK_TOL
    elif own.p_break == EDGE_ZERO:  # PRD §6.3: exactly right on 0.00, no tolerance
        p_break_right = written.p_star is not None and written.p_star == 0
    else:
        p_break_right = written.p_break == ABOVE_ONE
    verdict_right = written.verdict == own.verdict and choice == own.pick
    parts = (roles, p_right, ratio_right, p_break_right, verdict_right)
    return 0.20 * sum(float(x) for x in parts)


def score(
    text: str,
    truth: Sequence[OptionTruth],
    listed_ids: frozenset[str] = frozenset(),
    config: RewardConfig | None = None,
    *,
    truncated: bool = False,
    echo_cells: Sequence[Sequence[str]] | None = None,
) -> RewardBreakdown:
    """Score one completion with ``config`` (the PRD defaults when ``None``); a cut completion scores ``R = -1``.

    ``K < 2`` is a caller error and raises ``ValueError``.
    """
    if len(truth) < 2:
        raise ValueError(f"a decision needs at least 2 options, got {len(truth)}")
    config = config or RewardConfig()
    if truncated:
        return RewardBreakdown(INVALID_REWARD, reason="cut by the length cap")
    try:
        answer = parse_answer(text, truth, listed_ids, echo_cells=echo_cells)
    except InvalidAnswer as error:
        return RewardBreakdown(INVALID_REWARD, reason=str(error))
    except (ArithmeticError, ValueError) as error:  # a last guard (``decimal`` errors are ``ArithmeticError``s)
        return RewardBreakdown(INVALID_REWARD, reason=f"number failed to parse: {type(error).__name__}")

    try:
        return _graded(answer, truth, config)
    except (ArithmeticError, ValueError) as error:  # a last guard: every completion gets a grade, never an exception
        return RewardBreakdown(INVALID_REWARD, reason=f"arithmetic failed: {error}")


def _graded(answer: ParsedAnswer, truth: Sequence[OptionTruth], config: RewardConfig) -> RewardBreakdown:
    k = len(truth)
    exact = answer.estimates
    est = [OptionEstimate(float(e.p), float(e.v), float(e.c), float(e.ev)) for e in exact]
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
    r_why = sum(why_score(t, o, config.dt_scale) for t, o in zip(answer.tags, truth, strict=True)) / k
    tol = max(config.arith_floor, config.arith_rel * spread)
    arith = sum(min(1.0, max(0.0, 1.0 - (abs(e.ev - (e.p * e.v - (1 - e.p) * e.c)) - tol) / (2 * tol))) for e in est)
    r_arith = float(exact[choice_index].ev == max(e.ev for e in exact)) * arith / k
    r_audit = audit_score(answer.audit, exact, answer.choice)

    w = config.weights
    reward = w.choice * r_choice + w.p * r_p + w.vc * r_vc + w.why * r_why + w.arith * r_arith + w.audit * r_audit
    if not math.isfinite(reward):
        return RewardBreakdown(INVALID_REWARD, reason="non-finite reward")
    return RewardBreakdown(
        reward,
        r_choice,
        r_p,
        r_vc,
        r_why,
        r_arith,
        r_audit,
        valid=True,
        choice=answer.choice,
        tokens_before=len(answer.text_before.split()),
    )


def printed_estimate(p: float, v: float, c: float) -> OptionEstimate:
    """``p``, ``v``, ``c`` at their printed precision, with ``ev`` computed exactly from the printed values.

    ``ev`` is rounded half-to-even on the exact decimal, so it matches an exact verifier (float gives -1.07 for -1.065).
    """
    fp, fv, fc = Fraction(f"{p:.2f}"), Fraction(f"{v:.1f}"), Fraction(f"{c:.1f}")
    # + 0.0 turns a rounded -0.0 into 0.0, so a zero ev prints as "0.00".
    return OptionEstimate(float(fp), float(fv), float(fc), float(round(fp * fv - (1 - fp) * fc, 2)) + 0.0)


def format_answer(
    estimates: Sequence[OptionEstimate],
    tags: Sequence[OptionTags],
    choice: int,
    audit: AuditFields | None = None,
) -> str:
    """The decision block in option order; the audit line is ``audit_fields(estimates)`` unless one is given."""
    audit = audit or audit_fields(estimates)
    lines = [
        f"{i} {t.target or '-'} {t.obstacle} {t.upside} {t.downside} {e.p:.2f} {e.v:.1f} {e.c:.1f} {e.ev:.2f}"
        for i, (e, t) in enumerate(zip(estimates, tags, strict=True), start=1)
    ]
    return "\n".join([OPEN_TAG, *lines, audit.line(), f"choice {choice}", CLOSE_TAG])


def truth_tags(o: OptionTruth) -> OptionTags:
    """The true tags of one option. An untagged key (engine-only checks) gets neutral valid tags."""
    return OptionTags(
        o.obstacle or "clear", o.upside or "low", o.downside or ("net_pos" if o.c < 0 else "loss"), o.target
    )


def engine_answer(truth: Sequence[OptionTruth]) -> str:
    """The engine's own answer: the true numbers at printed precision, the true tags, and the verdict's pick.

    ``ev`` is computed from the rounded ``p``, ``v``, ``c``, so the printed line keeps ``ev = p v - (1 - p) c`` and
    earns full ``R_arith``; the audit line is ``audit_fields`` of those printed numbers.
    """
    estimates = [printed_estimate(o.p, o.v, o.c) for o in truth]
    return format_answer(estimates, [truth_tags(o) for o in truth], audit_fields(estimates).pick)


def engine_answer_is_exact(truth: Sequence[OptionTruth]) -> bool:
    """True when the engine answer chooses the true best option and its printed ``ev`` has a unique maximum."""
    estimates = [printed_estimate(o.p, o.v, o.c) for o in truth]
    evs = [e.ev for e in estimates]
    return audit_fields(estimates).pick == best_index(truth) + 1 and evs.count(max(evs)) == 1
