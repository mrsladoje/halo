"""Prompt modes of the final evaluation and the parser of the factored answer format.

- ``decision``: our system prompt and the ``<decision>`` contract (PRD §6.3); the SFT, GRPO full and GRPO choice-only
  models. Graded with ``reward.parse_answer`` / ``evaluate.grade``.
- ``factored``: the base model's factored ``(P, V, C)`` prompt (PRD §5.2 item 8). The wording is the frozen Task 1C
  pilot wording (``sportd_pilot``: its system prompt, ``FACTORED``, ``DEFS`` and ``FORMAT``), the only base prompt
  text committed before GRPO; the decision layout stays as it is. Answers are one ``<id> p=.. v=.. c=..`` line per
  option and ``choice <id>`` (``sportd_pilot.parse``). Its ``v`` and ``c`` are on a 0-1 scale, not the engine unit, so
  only the choice, ``p`` and the model's own ``ev`` are compared with the engine.
- No system prompt (plain words, M6): ``system`` is ``None`` in the item and stays ``None`` in every mode.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

from halo_sport import sportd_pilot as pilot

MODES = ("decision", "factored")
FACTORED_MAX_TOKENS = 400


def factored_user(prompt: str, sportd: bool = False) -> str:
    """The factored user prompt of one decision layout (the pilot's ``user_prompt``; the hidden-speed intro only on
    SportD, where every speed is ``?``)."""
    parts = [prompt, *([pilot.INTRO] if sportd else []), pilot.FACTORED, pilot.DEFS, pilot.FORMAT]
    return "\n\n".join(parts)


def render(item: Mapping, mode: str) -> tuple[str | None, str, int]:
    """``(system, user, max_tokens)`` of an item in ``mode``. Items with no system prompt (plain words) and items that
    carry their own fixed wording (``fixed_prompt``: SportD belief questions, M6) are the same in every mode."""
    if mode not in MODES:
        raise ValueError(f"mode {mode!r} is not one of {MODES}")
    if mode == "decision" or item.get("system") is None or item.get("fixed_prompt"):
        return item.get("system"), item["prompt"], int(item.get("max_tokens", 360))
    return pilot.SYSTEM, factored_user(item["prompt"], bool(item.get("sportd"))), FACTORED_MAX_TOKENS


_STRIP = re.compile(r"<\|channel>.*?<channel\|>|<think>.*?</think>", re.S)


def parse_factored(text: str, k: int) -> dict | None:
    """``{"est": {id: (p, v, c)}, "choice": id, "ev": {id: p v - (1 - p) c}}`` or ``None`` (format broken)."""
    got = pilot.parse(_STRIP.sub("", text), k)
    if got is None:
        return None
    got["ev"] = {i: p * v - (1 - p) * c for i, (p, v, c) in got["est"].items()}
    return got
