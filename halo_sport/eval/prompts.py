"""Prompt modes of the final evaluation and the parser of the factored answer format.

- ``decision``: our system prompt and the ``<decision>`` contract (PRD §6.3); the SFT, GRPO full and GRPO choice-only
  models. Graded with ``reward.parse_answer`` / ``evaluate.grade``.
- ``factored``: the base model's factored ``(P, V, C)`` prompt (PRD §5.2 item 8). The wording is the frozen Task 1C
  pilot wording (``sportd_pilot``: its system prompt, ``FACTORED``, ``DEFS`` and ``FORMAT``; locked by the lead Dec 8), the only base prompt
  text committed before GRPO; the decision layout stays as it is. Answers are one ``<id> p=.. v=.. c=..`` line per
  option and ``choice <id>`` (``sportd_pilot.parse``). Its ``v`` and ``c`` are on a 0-1 scale, not the engine unit, so
  only the choice, ``p`` and the model's own ``ev`` are compared with the engine.
- No system prompt (plain words, M6): ``system`` is ``None`` in the item and stays ``None`` in every mode.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

# The frozen Task 1C pilot wording (``sportd_pilot``), copied so the vLLM venv imports this module without the engine;
# tests/cpu/test_eval_harness.py checks that it equals the pilot's text.
SYSTEM = "You judge football passing and shooting decisions from a text description of one moment. Answer directly. Do not call any tool; answer from your own judgment in one message."
DEFS = "For every option estimate three numbers:\np = probability the action succeeds (a pass reaches the target player under control; a shot scores), 0 to 1.\nv = value if it succeeds: how much the resulting situation raises your team's chance of scoring soon, 0 to 1 (a goal = 1).\nc = cost if it fails: how much the failure lowers your team's position, as the chance of conceding soon it creates, 0 to 1."
FORMAT = "Answer with exactly one line per option, in option id order, in this form:\n<id> p=<number> v=<number> c=<number>\nthen one last line:\nchoice <id>\nWrite nothing else."
FACTORED = "Judge each option on three separate questions: will it work (p), what is it worth if it works (v), and what does it cost if it fails (c). Estimate them independently. Then compute EV = p*v - (1-p)*c for each option and choose the option with the highest EV."
INTRO = "Speeds are not known (shown as ?). Every listed player is exact. Option types: ground = ground pass, lofted:long = long lofted pass, shot:placed = shot at goal."
_LINE = re.compile(r"^\s*(\d+)\s+p\s*=\s*([0-9.]+)\s+v\s*=\s*([0-9.]+)\s+c\s*=\s*([0-9.]+)\s*$")
_CHOICE = re.compile(r"^\s*choice\s+(\d+)\s*$", re.IGNORECASE)

MODES = ("decision", "factored")
FACTORED_MAX_TOKENS = 400


def factored_user(prompt: str, sportd: bool = False) -> str:
    """The factored user prompt of one decision layout (the pilot's ``user_prompt``; the hidden-speed intro only on
    SportD, where every speed is ``?``)."""
    parts = [prompt, *([INTRO] if sportd else []), FACTORED, DEFS, FORMAT]
    return "\n\n".join(parts)


def render(item: Mapping, mode: str) -> tuple[str | None, str, int]:
    """``(system, user, max_tokens)`` of an item in ``mode``. Items with no system prompt (plain words) and items that
    carry their own fixed wording (``fixed_prompt``: SportD belief questions, M6) are the same in every mode."""
    if mode not in MODES:
        raise ValueError(f"mode {mode!r} is not one of {MODES}")
    if mode == "decision" or item.get("system") is None or item.get("fixed_prompt"):
        return item.get("system"), item["prompt"], int(item.get("max_tokens", 360))
    if item.get("prompt_neutral"):  # a transfer item: the domain-neutral p/v/c prompt with its own payoff unit
        # D-7 (analysis_plan amendment, Dec 11): prepare_transfer writes ``max_tokens_factored`` 1024 on the sealed
        # transfer items; any other item keeps the registered factored cap.
        return item["system_neutral"], item["prompt_neutral"], int(item.get("max_tokens_factored", FACTORED_MAX_TOKENS))
    return SYSTEM, factored_user(item["prompt"], bool(item.get("sportd"))), FACTORED_MAX_TOKENS


_STRIP = re.compile(r"<\|channel>.*?<channel\|>|<think>.*?</think>", re.S)


def parse_factored(text: str, k: int) -> dict | None:
    """``{"est": {id: (p, v, c)}, "choice": id, "ev": {id: p v - (1 - p) c}}`` or ``None`` (format broken)."""
    got = parse_pilot(_STRIP.sub("", text), k)
    if got is None:
        return None
    got["ev"] = {i: p * v - (1 - p) * c for i, (p, v, c) in got["est"].items()}
    return got


def parse_pilot(text: str, n_options: int) -> dict | None:
    """``sportd_pilot.parse``: ``{id: (p, v, c)}`` for every option and the choice, or ``None``."""
    est, choice = {}, None
    for line in text.strip().strip("`").splitlines():
        line = line.strip().strip("`")
        if m := _LINE.match(line):
            est[int(m[1])] = tuple(float(m[i]) for i in (2, 3, 4))
        elif m := _CHOICE.match(line):
            choice = int(m[1])
    if set(est) != set(range(1, n_options + 1)) or choice not in est:
        return None
    if any(not (0 <= x <= 1) for t in est.values() for x in t):
        return None
    return {"est": est, "choice": choice}
