"""Decision-format syntax that replay rows (PRD §6.4 Stage 1) must never carry: the M6 format-leakage patterns
(PRD §6.5): ``<decision>`` blocks, causal-tag syntax, the audit line, and option lines. Standard library only, so the
vLLM image can import it."""

from __future__ import annotations

import re

# Replay rows must never carry any of this (M6 format leakage, PRD §6.5).
LEAK_PATTERNS = [
    r"<\s*/?\s*decision",
    r"<\s*/?\s*tags\b",
    r"\baudit\b",
    r"\bp_break\b",
    r"\bverdict\s*=",
    r"\b(safe|chal)\s*=",
    r"\bchoice\s+\d+\s*$",
    r"\b(high|exposed):\d",
    r"\b[OT]\d+:[+-]?\d",
    r"\b(direct_win|net_pos|rule_block)\b",
    r"\bid (target )?obstacle upside downside\b",
    r"^\s*\d+\s+(clear|rule_block|[OT]\d+:[+-]?[\d.]+s)\s+\S+\s+\S+\s+[\d.-]+",
    r"^\s*\d+\s+\S+\s+(clear|rule_block|[OT]\d+:[+-]?[\d.]+s)\s+\S+\s+\S+\s+[\d.-]+",
    r"\bratio=[+-]?\d+\.\d\d/[+-]?\d+\.\d\d\b",
]
LEAK_RE = re.compile("|".join(f"(?:{p})" for p in LEAK_PATTERNS), re.IGNORECASE | re.MULTILINE)


def leaks(text: str) -> bool:
    return bool(LEAK_RE.search(text))


PRD_FOOTBALL, PRD_PLAIN, PRD_GENERAL = 24_000, 1_200, 3_400  # PRD §6.4 Stage 1 corpus


def scaled(n_football: int) -> tuple[int, int]:
    """Plain and general replay rows for ``n_football`` football SFT rows (PRD 24,000 : 1,200 : 3,400)."""
    return round(n_football * PRD_PLAIN / PRD_FOOTBALL), round(n_football * PRD_GENERAL / PRD_FOOTBALL)
