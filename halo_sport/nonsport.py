"""Non-sport transfer benchmarks (PRD §6.5 M10): (a) poker pot odds, (b) drone hazard routing.

Zero rows of this module ever enter training; generated evaluation sets live only under ``data/eval/<set>/``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import numpy as np

from halo_sport import kscev
from halo_sport.causal_tags import CLEAR_MARGIN, format_dt
from halo_sport.reward import (
    SYSTEM_PROMPT,
    OptionTruth,
    audit_fields,
    best_index,
    choice_reward,
    engine_answer,
    engine_answer_is_exact,
    printed_estimate,
    score,
)
from halo_sport.shortcut_rules import option_skill

# ---------------------------------------------------------------------------------------------------------------------
# Shared transfer helpers
# ---------------------------------------------------------------------------------------------------------------------

POKER_DOMAIN_LINE = "Domain: poker (heads-up all-in, opponent cards shown)"
MIN_EV_GAP = 0.08  # minimum (EV_best - EV_second) / (max EV - min EV) (PRD §6.4 / §6.5)

# Regexes confirming no prompt leaks stated probabilities, odds, or target fields.
LEAK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("percent_sign", re.compile(r"\d\s*%")),
    ("probability_word", re.compile(r"\b(?:probabilit(?:y|ies)|equity|win\s*chance|win\s*rate|odds)\b", re.I)),
    ("p_break_token", re.compile(r"\bp_break\b", re.I)),
    ("ev_field", re.compile(r"\b(?:ev|p|v|c)\s*=", re.I)),
    ("decision_tag", re.compile(r"</?decision>", re.I)),
)


def prompt_leaks(prompt: str) -> list[str]:
    """Return any leaked probability/target pattern names found in ``prompt`` (empty list = clean)."""
    return [name for name, pat in LEAK_PATTERNS if pat.search(prompt)]


def git_commit_hash(repo_dir: Path | None = None) -> str:
    """Return the current HEAD git hash (with '-dirty' suffix if tracked files are modified)."""
    cwd = repo_dir or Path(__file__).resolve().parent.parent
    try:
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=cwd, text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=cwd, text=True).strip()
        return f"{head}-dirty" if dirty else head
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def sha256_file(path: Path) -> str:
    """Return hex SHA-256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ev_gap_share(truth: Sequence[OptionTruth]) -> float:
    """``(EV_best - EV_second) / (max EV - min EV)``; 0.0 when all EVs are equal."""
    evs = sorted((o.ev for o in truth), reverse=True)
    spread = evs[0] - evs[-1]
    if spread <= 1e-12:
        return 0.0
    return float((evs[0] - evs[1]) / spread)


# ---------------------------------------------------------------------------------------------------------------------
# M10a: Poker Pot Odds (Texas Hold'em + dead-cards and 6+ short-deck variants)
# ---------------------------------------------------------------------------------------------------------------------

RANKS = "23456789TJQKA"
SHORT_DECK_MIN_RANK = 4  # index of '6' in RANKS (ranks 6..A = 9 ranks * 4 suits = 36 cards)
SUITS = "cdhs"
RANK_INDEX = {r: i for i, r in enumerate(RANKS)}
SUIT_INDEX = {s: i for i, s in enumerate(SUITS)}

STANDARD_DECK: tuple[int, ...] = tuple(range(52))
SHORT_DECK: tuple[int, ...] = tuple(r * 4 + s for r in range(SHORT_DECK_MIN_RANK, 13) for s in range(4))


def card_from_str(text: str) -> int:
    """Parse a 2-char card like ``'Ah'`` or ``'Td'`` into integer ``0..51`` (``rank * 4 + suit``)."""
    if len(text) != 2 or text[0] not in RANK_INDEX or text[1] not in SUIT_INDEX:
        raise ValueError(f"invalid card {text!r}")
    return RANK_INDEX[text[0]] * 4 + SUIT_INDEX[text[1]]


def card_to_str(card: int) -> str:
    """Format integer card ``0..51`` into 2-char notation like ``'Ah'``."""
    return f"{RANKS[card >> 2]}{SUITS[card & 3]}"


def _build_lookup_tables() -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Precompute 13-bit rank-mask tables for O(1) straight and top-k kicker extraction."""
    straight_std = [0] * 8192
    straight_short = [0] * 8192
    top1 = [0] * 8192
    top5 = [0] * 8192

    # Standard straights: A-2-3-4-5 (wheel -> value 5) up to T-J-Q-K-A (value 14).
    std_patterns: list[tuple[int, int]] = [(0b1000000001111, 5)]
    for high in range(4, 13):  # rank index 4 ('6') .. 12 ('A')
        std_patterns.append((0b11111 << (high - 4), high + 2))

    # Short-deck (6+ Hold'em) straights: A-6-7-8-9 (wheel -> value 9) up to T-J-Q-K-A (value 14).
    # Rank indices: 6=4, 7=5, 8=6, 9=7, T=8, J=9, Q=10, K=11, A=12.
    short_patterns: list[tuple[int, int]] = [((1 << 12) | (0b1111 << 4), 9)]
    for high in range(8, 13):  # rank index 8 ('T') .. 12 ('A')
        short_patterns.append((0b11111 << (high - 4), high + 2))

    for mask in range(1, 8192):
        # Highest single bit rank (2..14)
        top1[mask] = mask.bit_length() + 1
        # Highest straight
        best_std = 0
        for pat, val in std_patterns:
            if (mask & pat) == pat and val > best_std:
                best_std = val
        straight_std[mask] = best_std
        best_short = 0
        for pat, val in short_patterns:
            if (mask & pat) == pat and val > best_short:
                best_short = val
        straight_short[mask] = best_short
        # Top-5 ranks packed into 20 bits (4 bits per rank, 2..14)
        score_val = 0
        taken = 0
        for r in range(12, -1, -1):
            if mask & (1 << r):
                score_val = (score_val << 4) | (r + 2)
                taken += 1
                if taken == 5:
                    break
        top5[mask] = score_val

    return tuple(straight_std), tuple(straight_short), tuple(top1), tuple(top5)


_STRAIGHT_STD, _STRAIGHT_SHORT, _TOP1, _TOP5 = _build_lookup_tables()


def _eval_hand_bitmask(cards: Sequence[int], *, short_deck: bool = False) -> int:
    """Bitmask evaluator for any 5-, 6-, or 7-card hand."""
    s0 = s1 = s2 = s3 = 0
    r1 = r2 = r3 = r4 = 0
    for c in cards:
        bit = 1 << (c >> 2)
        suit = c & 3
        if suit == 0:
            s0 |= bit
        elif suit == 1:
            s1 |= bit
        elif suit == 2:
            s2 |= bit
        else:
            s3 |= bit
        r4 |= r3 & bit
        r3 |= r2 & bit
        r2 |= r1 & bit
        r1 |= bit

    straight_tbl = _STRAIGHT_SHORT if short_deck else _STRAIGHT_STD
    flush_mask = 0
    if s0.bit_count() >= 5:
        flush_mask = s0
    elif s1.bit_count() >= 5:
        flush_mask = s1
    elif s2.bit_count() >= 5:
        flush_mask = s2
    elif s3.bit_count() >= 5:
        flush_mask = s3

    if flush_mask:
        sf = straight_tbl[flush_mask]
        if sf:
            return (8 << 20) | sf
    if r4:
        quad_rank = _TOP1[r4]
        kicker = _TOP1[r1 & ~r4]
        return (7 << 20) | (quad_rank << 4) | kicker
    trips = r3 & ~r4
    pairs = r2 & ~r3
    if short_deck and flush_mask:
        return (6 << 20) | _TOP5[flush_mask]
    if trips:
        hi_trip = _TOP1[trips]
        rem_trips = trips & ~(1 << (hi_trip - 2))
        if rem_trips:
            pair_rank = _TOP1[rem_trips]
            fh_cat = 5 if short_deck else 6
            return (fh_cat << 20) | (hi_trip << 4) | pair_rank
        if pairs:
            pair_rank = _TOP1[pairs]
            fh_cat = 5 if short_deck else 6
            return (fh_cat << 20) | (hi_trip << 4) | pair_rank
    if not short_deck and flush_mask:
        return (5 << 20) | _TOP5[flush_mask]
    st = straight_tbl[r1]
    if st:
        return (4 << 20) | st
    if trips:
        t_rank = _TOP1[trips]
        rem = r1 & ~trips
        k1 = _TOP1[rem]
        k2 = _TOP1[rem & ~(1 << (k1 - 2))]
        return (3 << 20) | (t_rank << 8) | (k1 << 4) | k2
    if pairs:
        p1 = _TOP1[pairs]
        rem_p = pairs & ~(1 << (p1 - 2))
        if rem_p:
            p2 = _TOP1[rem_p]
            k = _TOP1[r1 & ~((1 << (p1 - 2)) | (1 << (p2 - 2)))]
            return (2 << 20) | (p1 << 8) | (p2 << 4) | k
        rem = r1 & ~pairs
        k1 = _TOP1[rem]
        rem2 = rem & ~(1 << (k1 - 2))
        k2 = _TOP1[rem2]
        k3 = _TOP1[rem2 & ~(1 << (k2 - 2))]
        return (1 << 20) | (p1 << 12) | (k1 << 8) | (k2 << 4) | k3
    return _TOP5[r1]


def evaluate_7card(cards: Sequence[int], *, short_deck: bool = False) -> int:
    """Return an exact comparable integer rank for a 7-card hand (higher = stronger).

    Standard Hold'em categories: 0=High Card, 1=Pair, 2=Two Pair, 3=Trips, 4=Straight,
    5=Flush, 6=Full House, 7=Quads, 8=Straight Flush.
    Short-deck (6+ Hold'em) categories swap Flush and Full House (5=Full House, 6=Flush)
    and treat A-6-7-8-9 as the lowest straight.
    """
    if len(cards) != 7:
        raise ValueError(f"evaluate_7card requires 7 cards, got {len(cards)}")
    return _eval_hand_bitmask(cards, short_deck=short_deck)


def evaluate_7card_reference(cards: Sequence[int], *, short_deck: bool = False) -> tuple[int, tuple[int, ...]]:
    """Structurally independent brute-force 5-of-7 evaluator for cross-verification (no bitmasks)."""
    if len(cards) != 7:
        raise ValueError(f"evaluate_7card_reference requires 7 cards, got {len(cards)}")
    best: tuple[int, tuple[int, ...]] = (-1, ())
    for five in combinations(cards, 5):
        ranks = sorted(((c >> 2) + 2 for c in five), reverse=True)
        suits = [c & 3 for c in five]
        is_flush = len(set(suits)) == 1
        counts = Counter(ranks)
        by_freq = sorted(counts.items(), key=lambda kv: (kv[1], kv[0]), reverse=True)
        freq_sig = tuple(cnt for _, cnt in by_freq)
        ordered_ranks = tuple(rk for rk, _ in by_freq)

        is_straight = False
        straight_high = 0
        if len(counts) == 5:
            if ranks[0] - ranks[4] == 4:
                is_straight = True
                straight_high = ranks[0]
            elif not short_deck and ranks == [14, 5, 4, 3, 2]:
                is_straight = True
                straight_high = 5
            elif short_deck and ranks == [14, 9, 8, 7, 6]:
                is_straight = True
                straight_high = 9

        if is_flush and is_straight:
            val = (8, (straight_high,))
        elif freq_sig == (4, 1):
            val = (7, ordered_ranks)
        elif short_deck and is_flush:
            val = (6, tuple(ranks))
        elif freq_sig == (3, 2):
            val = (5 if short_deck else 6, ordered_ranks)
        elif not short_deck and is_flush:
            val = (5, tuple(ranks))
        elif is_straight:
            val = (4, (straight_high,))
        elif freq_sig == (3, 1, 1):
            val = (3, ordered_ranks)
        elif freq_sig == (2, 2, 1):
            val = (2, ordered_ranks)
        elif freq_sig == (2, 1, 1, 1):
            val = (1, ordered_ranks)
        else:
            val = (0, tuple(ranks))
        if val > best:
            best = val
    return best


@dataclass(frozen=True)
class EquityResult:
    """Exact runout counts over all remaining board completions."""

    wins: int
    losses: int
    ties: int

    @property
    def total(self) -> int:
        return self.wins + self.losses + self.ties

    @property
    def win_prob(self) -> float:
        return self.wins / self.total if self.total else 0.0


def exact_equity(
    hero: Sequence[int],
    opp: Sequence[int],
    board: Sequence[int],
    *,
    dead: Sequence[int] = (),
    short_deck: bool = False,
) -> EquityResult:
    """Enumerate every remaining board completion on flop (2 cards) or turn (1 card)."""
    if len(hero) != 2 or len(opp) != 2:
        raise ValueError("hero and opp must each have 2 cards")
    if len(board) not in (3, 4):
        raise ValueError(f"board must have 3 (flop) or 4 (turn) cards, got {len(board)}")
    deck = SHORT_DECK if short_deck else STANDARD_DECK
    deck_set = set(deck)
    used = list(hero) + list(opp) + list(board) + list(dead)
    if len(set(used)) != len(used):
        raise ValueError("duplicate card across hero, opp, board, and dead cards")
    if any(c not in deck_set for c in used):
        raise ValueError("card outside active deck")
    used_set = set(used)
    remaining = [c for c in deck if c not in used_set]
    need = 5 - len(board)

    h0, h1 = hero
    o0, o1 = opp
    wins = losses = ties = 0
    if need == 1:
        b0, b1, b2, b3 = board
        for c4 in remaining:
            hs = evaluate_7card((h0, h1, b0, b1, b2, b3, c4), short_deck=short_deck)
            os_ = evaluate_7card((o0, o1, b0, b1, b2, b3, c4), short_deck=short_deck)
            if hs > os_:
                wins += 1
            elif hs < os_:
                losses += 1
            else:
                ties += 1
    else:
        b0, b1, b2 = board
        n_rem = len(remaining)
        for i in range(n_rem):
            c3 = remaining[i]
            for j in range(i + 1, n_rem):
                c4 = remaining[j]
                hs = evaluate_7card((h0, h1, b0, b1, b2, c3, c4), short_deck=short_deck)
                os_ = evaluate_7card((o0, o1, b0, b1, b2, c3, c4), short_deck=short_deck)
                if hs > os_:
                    wins += 1
                elif hs < os_:
                    losses += 1
                else:
                    ties += 1
    return EquityResult(wins, losses, ties)


@dataclass(frozen=True)
class PokerSpot:
    """One shown heads-up all-in spot."""

    spot_id: str
    hero: tuple[int, int]
    opp: tuple[int, int]
    board: tuple[int, ...]
    pot_before_bet: float
    bet: float
    equity: EquityResult
    dead: tuple[int, ...] = ()

    @property
    def v(self) -> float:
        return self.pot_before_bet + self.bet

    @property
    def c(self) -> float:
        return self.bet

    @property
    def p(self) -> float:
        return self.equity.win_prob

    @property
    def ev(self) -> float:
        return self.p * self.v - (1.0 - self.p) * self.c

    def as_truth(self) -> OptionTruth:
        return OptionTruth(
            p=self.p,
            v=self.v,
            c=self.c,
            ev=self.ev,
            is_shot=False,
            obstacle="clear",
            upside="direct_win",
            downside="loss",
        )


def fold_truth() -> OptionTruth:
    """Exact OptionTruth for folding in M10a."""
    return OptionTruth(
        p=1.0,
        v=0.0,
        c=0.0,
        ev=0.0,
        is_shot=False,
        obstacle="clear",
        upside="low",
        downside="loss",
    )


def render_poker_prompt(
    spots: Sequence[PokerSpot],
    option_order: Sequence[str],
    *,
    dead_cards: bool = False,
    short_deck: bool = False,
) -> str:
    """Render one M10a prompt: poker CARDS table + football-style OPTIONS block.

    ``option_order`` is a sequence of spot IDs (``'S1'``, ...) and optionally ``'fold'``,
    determining the 1..K option IDs in the OPTIONS block. Never prints probabilities or EV.
    """
    by_id = {s.spot_id: s for s in spots}
    has_fold = "fold" in option_order
    deck_desc = (
        "short-deck 6+ Hold'em (36 cards, ranks 6-A; flush beats full house; "
        "straight beats three of a kind; A-6-7-8-9 is a straight)"
        if short_deck
        else "standard 52-card Texas Hold'em"
    )
    dead_desc = " Known dead cards are removed from the deck." if dead_cards else ""
    multi_desc = " Each spot is a separate deal from a full deck." if len(spots) > 1 else ""
    pot_desc = " In each spot, the opponent is all-in for bet into pot_before_bet; calling costs bet."
    action_desc = (
        "You may call one shown all-in spot or fold." if has_fold else "Choose one shown all-in spot to call."
    )
    lines = [
        POKER_DOMAIN_LINE,
        f"Rules: {deck_desc}.{dead_desc}{multi_desc}{pot_desc} {action_desc}",
        "CARDS",
        "spot hero opp board dead pot_before_bet bet" if dead_cards else "spot hero opp board pot_before_bet bet",
    ]
    for s in spots:
        hero_s = ",".join(card_to_str(c) for c in s.hero)
        opp_s = ",".join(card_to_str(c) for c in s.opp)
        board_s = ",".join(card_to_str(c) for c in s.board)
        if dead_cards:
            dead_s = ",".join(card_to_str(c) for c in s.dead) if s.dead else "-"
            lines.append(f"{s.spot_id} {hero_s} {opp_s} {board_s} {dead_s} {s.pot_before_bet:.1f} {s.bet:.1f}")
        else:
            lines.append(f"{s.spot_id} {hero_s} {opp_s} {board_s} {s.pot_before_bet:.1f} {s.bet:.1f}")
    lines += ["OPTIONS", "id target type pot_before_bet bet"]
    for idx, tok in enumerate(option_order, start=1):
        if tok == "fold":
            lines.append(f"{idx} - fold - -")
        else:
            s = by_id[tok]
            lines.append(f"{idx} {s.spot_id} call {s.pot_before_bet:.1f} {s.bet:.1f}")
    lines.append("Choose the best option.")
    return "\n".join(lines)


def _sample_no_tie_hand(
    rng: np.random.Generator,
    *,
    p_lo: float,
    p_hi: float,
    dead_count: int = 0,
    short_deck: bool = False,
    street: str | None = None,
    flip_target_pb: float | None = None,
    want_above_pb: bool | None = None,
) -> tuple[tuple[int, int], tuple[int, int], tuple[int, ...], tuple[int, ...], EquityResult]:
    """Sample a heads-up flop or turn spot with ``ties == 0`` and ``p_lo <= win_prob <= p_hi``.

    When ``dead_count > 0`` and ``flip_target_pb`` is provided, actively selects dead cards from
    hero/opponent outs so removing them shifts equity across ``flip_target_pb`` (preventing naive
    dead-card ignoring from solving the dead-card variant).
    """
    deck = np.array(SHORT_DECK if short_deck else STANDARD_DECK, dtype=int)
    flop_prob = 0.25 if (p_hi - p_lo) < 0.08 else 0.45
    max_iters = 500 if flip_target_pb is not None else 1500
    for _ in range(max_iters):
        st = street or ("flop" if rng.random() < flop_prob else "turn")
        n_board = 3 if st == "flop" else 4
        if dead_count > 0 and flip_target_pb is not None and want_above_pb is not None:
            n_base = 4 + n_board
            draw = [int(x) for x in rng.choice(deck, size=n_base, replace=False)]
            hero = (draw[0], draw[1])
            opp = (draw[2], draw[3])
            board = tuple(draw[4:])
            eq_no_dead = exact_equity(hero, opp, board, dead=(), short_deck=short_deck)
            if eq_no_dead.ties != 0:
                continue
            # We want eq_no_dead on the OPPOSITE side of flip_target_pb from want_above_pb
            if want_above_pb and not (flip_target_pb - 0.14 <= eq_no_dead.win_prob <= flip_target_pb - 0.015):
                continue
            if not want_above_pb and not (flip_target_pb + 0.015 <= eq_no_dead.win_prob <= flip_target_pb + 0.14):
                continue
            used = set(draw)
            rem = [int(c) for c in deck if int(c) not in used]
            # Rank each remaining card by whether removing it shifts equity in the desired direction
            # On turn (len(board)==4), single-card outcome is exact; on flop, approximate via 6-card eval
            helpful: list[int] = []
            for c in rem:
                if n_board == 4:
                    hs = evaluate_7card((*hero, *board, c), short_deck=short_deck)
                    os_ = evaluate_7card((*opp, *board, c), short_deck=short_deck)
                    # want_above_pb=True => remove cards where OPP wins; want_above_pb=False => remove cards where HERO wins
                    if (want_above_pb and os_ > hs) or ((not want_above_pb) and hs > os_):
                        helpful.append(c)
                else:
                    hs = evaluate_7card((*hero, *board, c, rem[0] if rem[0] != c else rem[1]), short_deck=short_deck)
                    os_ = evaluate_7card((*opp, *board, c, rem[0] if rem[0] != c else rem[1]), short_deck=short_deck)
                    if (want_above_pb and os_ > hs) or ((not want_above_pb) and hs > os_):
                        helpful.append(c)
            if len(helpful) < dead_count:
                continue
            dead = tuple(int(x) for x in rng.choice(helpful, size=dead_count, replace=False))
            eq = exact_equity(hero, opp, board, dead=dead, short_deck=short_deck)
            if eq.ties == 0 and p_lo <= eq.win_prob <= p_hi:
                return hero, opp, board, dead, eq
        else:
            n_need = 4 + n_board + dead_count
            draw = [int(x) for x in rng.choice(deck, size=n_need, replace=False)]
            hero = (draw[0], draw[1])
            opp = (draw[2], draw[3])
            board = tuple(draw[4 : 4 + n_board])
            dead = tuple(draw[4 + n_board :])
            eq = exact_equity(hero, opp, board, dead=dead, short_deck=short_deck)
            if eq.ties == 0 and p_lo <= eq.win_prob <= p_hi:
                return hero, opp, board, dead, eq
    raise RuntimeError(f"failed to sample no-tie hand in [{p_lo}, {p_hi}] (short_deck={short_deck})")


def _round_clean(x: float, step: float = 5.0, lo: float = 10.0, hi: float = 200.0) -> float:
    return float(np.clip(round(x / step) * step, lo, hi))


def rule_of_4_and_2_equity(
    hero: Sequence[int],
    opp: Sequence[int],
    board: Sequence[int],
    *,
    short_deck: bool = False,
) -> float:
    """Textbook 'Rule of 4 and 2' heuristic (ignores dead cards): counts single-card outs * 4% (flop) / 2% (turn)."""
    deck = SHORT_DECK if short_deck else STANDARD_DECK
    used = set(hero) | set(opp) | set(board)
    rem = [c for c in deck if c not in used]
    h_now = _eval_hand_bitmask((*hero, *board), short_deck=short_deck)
    o_now = _eval_hand_bitmask((*opp, *board), short_deck=short_deck)
    mult = 0.04 if len(board) == 3 else 0.02
    hero_ahead = h_now > o_now
    outs = 0
    for c in rem:
        hs = _eval_hand_bitmask((*hero, *board, c), short_deck=short_deck)
        os_ = _eval_hand_bitmask((*opp, *board, c), short_deck=short_deck)
        if (hero_ahead and os_ > hs) or ((not hero_ahead) and hs > os_):
            outs += 1
    if hero_ahead:
        return float(np.clip(1.0 - outs * mult, 0.01, 0.99))
    return float(np.clip(outs * mult, 0.01, 0.99))


def _build_two_option_item(
    item_id: str,
    kind: str,
    rng: np.random.Generator,
    *,
    dead_cards: bool,
    short_deck: bool,
    force_dead_flip: bool = False,
) -> dict:
    """Build one 2-option (call vs fold) item with identical (pot, bet, break-even) distributions across classes.

    Draws ``(pot_before_bet, bet)`` FIRST from a shared distribution (``be in [0.09, 0.46]``), then
    samples a hand whose equity sits ``margin ~ U(0.05, 0.085)`` above (trap) or below (safe) ``be``.
    Consequently, cardless features carry ~0 mutual information with ``kind`` while equity-only
    thresholds stay <= 0.68 cross-validated top-1.
    """
    dead_count = (7 if (force_dead_flip and kind == "trap" and not short_deck) else 5) if dead_cards else 0
    for _ in range(400):
        be_lo = 0.28 if (force_dead_flip and kind == "trap" and not short_deck) else 0.08
        target_be = float(rng.uniform(be_lo, 0.475))
        bet = float(rng.choice([15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90]))
        pot_raw = bet * (1.0 / target_be - 2.0)
        if pot_raw < 10.0 or pot_raw > 380.0:
            continue
        pot = _round_clean(pot_raw, 5.0, 10.0, 380.0)
        be = bet / (pot + 2.0 * bet)
        if not (0.075 <= be <= 0.48):
            continue
        margin = float(rng.uniform(0.032, 0.070)) if force_dead_flip else float(rng.uniform(0.051, 0.076))
        if kind == "trap":
            p_lo, p_hi = be + margin - 0.015, be + margin + 0.015
            if p_hi > 0.72:
                continue
        else:
            p_lo, p_hi = be - margin - 0.015, be - margin + 0.015
            if p_lo < 0.025:
                continue
        try:
            hero, opp, board, dead, eq = _sample_no_tie_hand(
                rng,
                p_lo=p_lo,
                p_hi=p_hi,
                dead_count=dead_count,
                short_deck=short_deck,
                street=("turn" if force_dead_flip else None),
                flip_target_pb=(be if force_dead_flip else None),
                want_above_pb=(kind == "trap") if force_dead_flip else None,
            )
        except RuntimeError:
            continue
        spot = PokerSpot("S1", hero, opp, board, pot, bet, eq, dead)
        min_gap_p = 0.025 if force_dead_flip else 0.05
        if kind == "trap" and (spot.ev < 2.5 or spot.p - be < min_gap_p):
            continue
        if kind == "safe" and (spot.ev > -2.5 or be - spot.p < min_gap_p):
            continue
        order = ["S1", "fold"] if rng.random() < 0.5 else ["fold", "S1"]
        truth = [spot.as_truth() if tok == "S1" else fold_truth() for tok in order]
        if not engine_answer_is_exact(truth):
            continue
        aud = audit_fields([printed_estimate(o.p, o.v, o.c) for o in truth])
        want_verdict = "chal" if kind == "trap" else "safe"
        if aud.verdict != want_verdict:
            continue
        prompt = render_poker_prompt([spot], order, dead_cards=dead_cards, short_deck=short_deck)
        target = engine_answer(truth)
        return _pack_poker_row(
            item_id,
            kind,
            [spot],
            order,
            truth,
            prompt,
            target,
            dead_cards=dead_cards,
            short_deck=short_deck,
        )
    raise RuntimeError(f"failed to build 2-option poker item {item_id}")


def _build_multi_option_ev_s_pos_item(
    item_id: str,
    kind: str,
    num_options: int,
    rng: np.random.Generator,
    *,
    dead_cards: bool,
    short_deck: bool,
    force_dead_flip: bool = False,
) -> dict:
    """Build a 3- or 4-option pick-a-spot item where the safest option S has ``EV_S > 0``.

    No fold option is listed, so ``audit_fields`` selects the highest-P call as S (with ``EV_S > 0``)
    and ``p_break = (EV_S + C_R) / (V_R + C_R)`` is strictly larger than textbook ``C_R / (V_R + C_R)``.
    Crucially, ``(pot, bet)`` menus for S, R, and distractors are IDENTICAL across trap and safe items
    so cardless rules cannot distinguish them.
    """
    dead_count = (6 if (force_dead_flip and not short_deck) else int(rng.integers(4, 6))) if dead_cards else 0
    for _ in range(800):
        # 1) Safe option: high equity, identical (pot_s, bet_s) menu for both trap & safe
        p_s_hand = _sample_no_tie_hand(rng, p_lo=0.70, p_hi=0.93, dead_count=dead_count, short_deck=short_deck)
        p_s = p_s_hand[4].win_prob
        bet_s = float(rng.choice([15, 20, 25, 30]))
        pot_s = float(rng.choice([15, 20, 25, 30, 35, 40]))
        ev_s = p_s * (pot_s + bet_s) - (1.0 - p_s) * bet_s
        if ev_s < 8.0:
            continue

        # 2) Risky challenger: identical (pot_r, bet_r) menu for both trap & safe
        bet_r = float(rng.choice([30, 40, 50, 60, 70]))
        pot_r = float(rng.choice([55, 65, 75, 85, 95, 110, 125, 140, 160, 180, 200, 220]))
        textbook_pb = bet_r / (pot_r + 2.0 * bet_r)
        true_pb = (ev_s + bet_r) / (pot_r + 2.0 * bet_r)
        if not (0.20 <= true_pb <= 0.62) or (true_pb - textbook_pb) < 0.06:
            continue
        margin_r = float(rng.uniform(0.042, 0.12)) if force_dead_flip else float(rng.uniform(0.055, 0.14))
        if kind == "trap":
            r_lo, r_hi = true_pb + margin_r - 0.02, min(p_s - 0.14, true_pb + margin_r + 0.02)
        else:
            r_lo, r_hi = max(textbook_pb + 0.025, true_pb - margin_r - 0.02), true_pb - margin_r + 0.02
        if r_hi <= r_lo + 0.008 or r_hi >= p_s - 0.10:
            continue
        try:
            p_r_hand = _sample_no_tie_hand(
                rng,
                p_lo=r_lo,
                p_hi=r_hi,
                dead_count=dead_count,
                short_deck=short_deck,
                street=("turn" if force_dead_flip else None),
                flip_target_pb=(true_pb if force_dead_flip else None),
                want_above_pb=(kind == "trap") if force_dead_flip else None,
            )
        except RuntimeError:
            continue
        p_r = p_r_hand[4].win_prob
        ev_r = p_r * (pot_r + bet_r) - (1.0 - p_r) * bet_r
        if kind == "trap" and (ev_r - ev_s < 10.0 or p_r - true_pb < (0.03 if force_dead_flip else 0.05)):
            continue
        if kind == "safe" and (
            ev_s - ev_r < 6.0 or true_pb - p_r < (0.03 if force_dead_flip else 0.05) or ev_r <= 1.0
        ):
            continue

        # 3) Distractor(s): shared (pot_d, bet_d) menus for both trap & safe
        distractors: list[PokerSpot] = []
        ok_dist = True
        for d_idx in range(num_options - 2):
            bet_d = float(rng.choice([25, 35, 45, 55, 65, 75]))
            pot_d = float(rng.choice([45, 65, 85, 110, 140, 175, 210, 250, 290]))
            if kind == "trap":
                # Place EV_d strictly below EV_R (and preferably above EV_S so safest stays ~0 skill)
                pb_lo = (ev_s + 2.0 + bet_d) / (pot_d + 2.0 * bet_d)
                pb_hi = (ev_r - 6.0 + bet_d) / (pot_d + 2.0 * bet_d)
                d_lo = max(0.08, pb_lo)
                d_hi = min(p_s - 0.05, pb_hi)
            else:
                pb_hi = (min(ev_s, ev_r) - 4.0 + bet_d) / (pot_d + 2.0 * bet_d)
                d_lo = 0.06
                d_hi = min(p_s - 0.05, pb_hi)
            if d_hi <= d_lo + 0.02:
                ok_dist = False
                break
            try:
                dh = _sample_no_tie_hand(rng, p_lo=d_lo, p_hi=d_hi, dead_count=dead_count, short_deck=short_deck)
            except RuntimeError:
                ok_dist = False
                break
            p_d = dh[4].win_prob
            ev_d = p_d * (pot_d + bet_d) - (1.0 - p_d) * bet_d
            if p_d >= p_s - 0.03:
                ok_dist = False
                break
            if kind == "trap" and not (ev_s + 1.0 < ev_d < ev_r - 5.0):
                ok_dist = False
                break
            if kind == "safe" and ev_d >= min(ev_s, ev_r) - 3.5:
                ok_dist = False
                break
            distractors.append(PokerSpot(f"D{d_idx}", dh[0], dh[1], dh[2], pot_d, bet_d, dh[4], dh[3]))
        if not ok_dist:
            continue

        raw_spots = [
            PokerSpot("X0", p_s_hand[0], p_s_hand[1], p_s_hand[2], pot_s, bet_s, p_s_hand[4], p_s_hand[3]),
            PokerSpot("X1", p_r_hand[0], p_r_hand[1], p_r_hand[2], pot_r, bet_r, p_r_hand[4], p_r_hand[3]),
            *distractors,
        ]
        # Permute spot ordering & IDs S1..Sk uniformly so slot 1 never reveals safe/risky
        perm = [int(i) for i in rng.permutation(len(raw_spots))]
        spots = [
            PokerSpot(
                f"S{k}",
                raw_spots[i].hero,
                raw_spots[i].opp,
                raw_spots[i].board,
                raw_spots[i].pot_before_bet,
                raw_spots[i].bet,
                raw_spots[i].equity,
                raw_spots[i].dead,
            )
            for k, i in enumerate(perm, start=1)
        ]
        order = [s.spot_id for s in spots]
        truth = [s.as_truth() for s in spots]
        if not engine_answer_is_exact(truth):
            continue
        gap = ev_gap_share(truth)
        if gap < MIN_EV_GAP:
            continue
        est = [printed_estimate(o.p, o.v, o.c) for o in truth]
        aud = audit_fields(est)
        if est[aud.safe - 1].ev <= 0.0 or aud.p_star is None:
            continue
        c_r_f = Fraction(f"{est[aud.chal - 1].c:.1f}")
        v_r_f = Fraction(f"{est[aud.chal - 1].v:.1f}")
        if float(aud.p_star) - float(c_r_f / (v_r_f + c_r_f)) < 0.05:
            continue
        want_verdict = "chal" if kind == "trap" else "safe"
        if aud.verdict != want_verdict:
            continue
        # Confirm trap winner is in riskier half by P and beats safer half by >= 25% of EV range (PRD §6.2)
        p_order = list(np.argsort([o.p for o in truth], kind="stable"))
        risky_half = set(p_order[: len(truth) // 2])
        safe_half = set(p_order[len(truth) // 2 :])
        evs_arr = np.array([o.ev for o in truth])
        spread = float(evs_arr.max() - evs_arr.min())
        win_idx = best_index(truth)
        if kind == "trap":
            if win_idx not in risky_half or evs_arr[win_idx] - max(evs_arr[i] for i in safe_half) < 0.25 * spread:
                continue
        else:
            if win_idx != aud.safe - 1 or evs_arr[win_idx] - max(evs_arr[i] for i in risky_half) < 0.25 * spread:
                continue
        prompt = render_poker_prompt(spots, order, dead_cards=dead_cards, short_deck=short_deck)
        target = engine_answer(truth)
        return _pack_poker_row(
            item_id,
            kind,
            spots,
            order,
            truth,
            prompt,
            target,
            dead_cards=dead_cards,
            short_deck=short_deck,
        )
    raise RuntimeError(f"failed to build EV_S>0 multi-option poker item {item_id}")


def _pack_poker_row(
    item_id: str,
    kind: str,
    spots: Sequence[PokerSpot],
    option_order: Sequence[str],
    truth: Sequence[OptionTruth],
    prompt: str,
    target: str,
    *,
    dead_cards: bool,
    short_deck: bool,
) -> dict:
    est = [printed_estimate(o.p, o.v, o.c) for o in truth]
    aud = audit_fields(est)
    ev_s = float(est[aud.safe - 1].ev)
    p_break_exact = None if aud.p_star is None else float(aud.p_star)
    return {
        "id": item_id,
        "domain": "poker",
        "variant": ("short_deck" if short_deck else "standard") + ("+dead" if dead_cards else ""),
        "kind": kind,
        "num_options": len(truth),
        "has_fold": "fold" in option_order,
        "ev_s": ev_s,
        "p_break_exact": p_break_exact,
        "gap": ev_gap_share(truth),
        "system": SYSTEM_PROMPT,
        "prompt": prompt,
        "target": target,
        "truth": [asdict(t) for t in truth],
        "listed_ids": [],
        "spots": [
            {
                "spot_id": s.spot_id,
                "hero": [card_to_str(c) for c in s.hero],
                "opp": [card_to_str(c) for c in s.opp],
                "board": [card_to_str(c) for c in s.board],
                "dead": [card_to_str(c) for c in s.dead],
                "pot_before_bet": s.pot_before_bet,
                "bet": s.bet,
                "wins": s.equity.wins,
                "losses": s.equity.losses,
                "ties": s.equity.ties,
                "total": s.equity.total,
            }
            for s in spots
        ],
        "option_order": list(option_order),
    }


def generate_poker_items(
    n: int = 200,
    seed: int = 20261208,
    *,
    dead_cards: bool = False,
    short_deck: bool = False,
    id_prefix: str = "m10a",
) -> list[dict]:
    """Generate ``n`` balanced M10a poker pot-odds items: 50% 2-option (call/fold) + 50% 3-4 option EV_S > 0.

    For ``n=200``, this yields 100 two-option items and 100 multi-option ``EV_S > 0`` items (50/50 trap/safe),
    giving high statistical power on non-textbook ``p_break`` accuracy while eliminating cardless shortcuts.
    """
    if n < 4 or n % 4 != 0:
        raise ValueError(f"n must be a positive multiple of 4, got {n}")
    rng = np.random.default_rng(seed)
    n_two = n // 2  # 50% two-option (100 of 200)
    n_multi = n - n_two  # 50% multi-option EV_S > 0 (100 of 200)

    specs: list[tuple[str, str, int, bool]] = []
    for i in range(n_two // 2):
        # On dead_cards variant, force 80% of 2-opt spots to flip when dead cards are ignored (>= 40% overall flip rate)
        flip = dead_cards and (i % 5 != 4)
        specs.append(("two", "trap", 2, flip))
        specs.append(("two", "safe", 2, flip))
    for i in range(n_multi // 2):
        n_opt = 3 if i % 2 == 0 else 4
        specs.append(("multi_ev_pos", "trap", n_opt, False))
        specs.append(("multi_ev_pos", "safe", n_opt, False))

    perm = [int(i) for i in rng.permutation(len(specs))]
    specs = [specs[i] for i in perm]

    rows: list[dict] = []
    for idx, (mode, kind, n_opt, flip) in enumerate(specs):
        item_id = f"{id_prefix}:{idx:04d}"
        if mode == "two":
            row = _build_two_option_item(
                item_id, kind, rng, dead_cards=dead_cards, short_deck=short_deck, force_dead_flip=flip
            )
        else:
            row = _build_multi_option_ev_s_pos_item(
                item_id, kind, n_opt, rng, dead_cards=dead_cards, short_deck=short_deck, force_dead_flip=flip
            )
        rows.append(row)
    return rows


def generate_poker_counterfactual_pairs(
    n_per_type: int = 50,
    seed: int = 20261208 + 77771,
    *,
    short_deck: bool = False,
) -> list[dict]:
    """Generate counterfactual poker pairs (Opus §5.2) testing break-even & equity causality:

    - ``bet_size_flip`` (``n_per_type`` pairs): identical cards/board, two (pot, bet) sizes on opposite sides of p.
    - ``board_card_flip`` (``n_per_type`` pairs): identical hero/opp/pot/bet, one board card changed so p crosses p_break.
    """
    rng = np.random.default_rng(seed)
    pairs: list[dict] = []
    # 1) Bet-size flip pairs: same cards, p unchanged, choice flips between call and fold
    idx = 0
    while len([p for p in pairs if p["pair_type"] == "bet_size_flip"]) < n_per_type:
        hero, opp, board, dead, eq = _sample_no_tie_hand(rng, p_lo=0.18, p_hi=0.40, short_deck=short_deck)
        p = eq.win_prob
        bet = float(rng.choice([25, 30, 40, 50, 60]))
        pot_call = _round_clean(bet * (1.0 / (p - 0.08) - 2.0), 5.0, 10.0, 340.0)
        pot_fold = _round_clean(bet * (1.0 / (p + 0.08) - 2.0), 5.0, 10.0, 340.0)
        be_call = bet / (pot_call + 2.0 * bet)
        be_fold = bet / (pot_fold + 2.0 * bet)
        if not (p - be_call >= 0.055 and be_fold - p >= 0.055):
            continue
        order = ["S1", "fold"] if rng.random() < 0.5 else ["fold", "S1"]
        s_a = PokerSpot("S1", hero, opp, board, pot_call, bet, eq, dead)
        s_b = PokerSpot("S1", hero, opp, board, pot_fold, bet, eq, dead)
        t_a = [s_a.as_truth() if tok == "S1" else fold_truth() for tok in order]
        t_b = [s_b.as_truth() if tok == "S1" else fold_truth() for tok in order]
        if not (engine_answer_is_exact(t_a) and engine_answer_is_exact(t_b)):
            continue
        if best_index(t_a) == best_index(t_b):
            continue
        row_a = _pack_poker_row(
            f"m10a_cf:bet:{idx:03d}:a",
            "trap",
            [s_a],
            order,
            t_a,
            render_poker_prompt([s_a], order, short_deck=short_deck),
            engine_answer(t_a),
            dead_cards=False,
            short_deck=short_deck,
        )
        row_b = _pack_poker_row(
            f"m10a_cf:bet:{idx:03d}:b",
            "safe",
            [s_b],
            order,
            t_b,
            render_poker_prompt([s_b], order, short_deck=short_deck),
            engine_answer(t_b),
            dead_cards=False,
            short_deck=short_deck,
        )
        pairs.append({"pair_id": f"m10a_cf:bet:{idx:03d}", "pair_type": "bet_size_flip", "a": row_a, "b": row_b})
        idx += 1

    # 2) Board-card flip pairs: same pot/bet/hero/opp, 1 board card swapped so p crosses p_break
    deck = SHORT_DECK if short_deck else STANDARD_DECK
    idx = 0
    while len([p for p in pairs if p["pair_type"] == "board_card_flip"]) < n_per_type:
        hero, opp, board, dead, eq_a = _sample_no_tie_hand(
            rng, p_lo=0.22, p_hi=0.45, street="turn", short_deck=short_deck
        )
        bet = float(rng.choice([25, 30, 40, 50, 60]))
        target_be = float(rng.uniform(0.18, 0.38))
        pot = _round_clean(bet * (1.0 / target_be - 2.0), 5.0, 10.0, 320.0)
        be = bet / (pot + 2.0 * bet)
        if eq_a.win_prob - be < 0.06:
            continue
        used = set(hero) | set(opp) | set(board)
        rem = [c for c in deck if c not in used]
        rng.shuffle(rem)
        found = None
        for repl in rem[:25]:
            board_b = (*board[:3], repl)
            eq_b = exact_equity(hero, opp, board_b, short_deck=short_deck)
            if eq_b.ties == 0 and be - eq_b.win_prob >= 0.06:
                found = (board_b, eq_b)
                break
        if found is None:
            continue
        board_b, eq_b = found
        order = ["S1", "fold"] if rng.random() < 0.5 else ["fold", "S1"]
        s_a = PokerSpot("S1", hero, opp, board, pot, bet, eq_a, dead)
        s_b = PokerSpot("S1", hero, opp, board_b, pot, bet, eq_b, dead)
        t_a = [s_a.as_truth() if tok == "S1" else fold_truth() for tok in order]
        t_b = [s_b.as_truth() if tok == "S1" else fold_truth() for tok in order]
        if not (engine_answer_is_exact(t_a) and engine_answer_is_exact(t_b)):
            continue
        if best_index(t_a) == best_index(t_b):
            continue
        row_a = _pack_poker_row(
            f"m10a_cf:brd:{idx:03d}:a",
            "trap",
            [s_a],
            order,
            t_a,
            render_poker_prompt([s_a], order, short_deck=short_deck),
            engine_answer(t_a),
            dead_cards=False,
            short_deck=short_deck,
        )
        row_b = _pack_poker_row(
            f"m10a_cf:brd:{idx:03d}:b",
            "safe",
            [s_b],
            order,
            t_b,
            render_poker_prompt([s_b], order, short_deck=short_deck),
            engine_answer(t_b),
            dead_cards=False,
            short_deck=short_deck,
        )
        pairs.append({"pair_id": f"m10a_cf:brd:{idx:03d}", "pair_type": "board_card_flip", "a": row_a, "b": row_b})
        idx += 1
    return pairs


def select_poker_base_check_20(rows: Sequence[dict]) -> list[dict]:
    """Select a stratified 20-item base-model subset: 10 two-option, 10 multi-option, 50/50 trap/safe, >=5 EV_S > 0."""
    two_trap = [r for r in rows if r["num_options"] == 2 and r["kind"] == "trap"]
    two_safe = [r for r in rows if r["num_options"] == 2 and r["kind"] == "safe"]
    m_pos_trap = [r for r in rows if r["num_options"] >= 3 and r["ev_s"] > 0 and r["kind"] == "trap"]
    m_pos_safe = [r for r in rows if r["num_options"] >= 3 and r["ev_s"] > 0 and r["kind"] == "safe"]
    picked = two_trap[:5] + two_safe[:5] + m_pos_trap[:5] + m_pos_safe[:5]
    if len(picked) != 20:
        raise ValueError(f"could not form stratified 20-item subset (got {len(picked)})")
    return picked


def _cv_best_1d_threshold(xs: Sequence[float], ys: Sequence[int], n_folds: int = 5) -> float:
    """5-fold cross-validated best single-feature threshold accuracy on binary labels ``ys in {0, 1}``."""
    x = np.asarray(xs, float)
    y = np.asarray(ys, int)
    n = len(y)
    if n < n_folds:
        return 0.5
    correct = 0
    for fold in range(n_folds):
        val_mask = (np.arange(n) % n_folds) == fold
        tr_x, tr_y = x[~val_mask], y[~val_mask]
        va_x, va_y = x[val_mask], y[val_mask]
        uniq = np.unique(tr_x)
        mids = np.concatenate(([uniq[0] - 1.0], 0.5 * (uniq[:-1] + uniq[1:]), [uniq[-1] + 1.0]))
        best_acc = -1.0
        best_rule = (0.0, 1)
        for thr in mids:
            for sign in (1, -1):
                pred = (tr_x >= thr) if sign == 1 else (tr_x <= thr)
                acc = float((pred == tr_y).mean())
                if acc > best_acc:
                    best_acc = acc
                    best_rule = (float(thr), sign)
        thr, sign = best_rule
        va_pred = (va_x >= thr) if sign == 1 else (va_x <= thr)
        correct += int((va_pred == va_y).sum())
    return round(correct / n, 4)


def poker_cardless_audit(rows: Sequence[dict]) -> dict[str, float]:
    """Audit cardless & single-feature shortcuts on M10a (Opus §3.1 Critical 1 gate).

    Checks:
    - 5-fold CV single-feature thresholds on 2-option items (``break_even``, ``bet_to_pot``, ``pot``, ``bet``, ``equity``).
    - 5-fold CV cardless rule across ALL items (picks call vs fold on 2-opt via CV ``break_even`` threshold,
      and picks best-pot-odds spot on multi-opt via smallest ``bet/(pot+2*bet)``), reporting overall ``top1`` & ``skill``.
    """
    two_rows = [r for r in rows if r["num_options"] == 2]
    ys = [1 if r["kind"] == "trap" else 0 for r in two_rows]
    bes = [r["spots"][0]["bet"] / (r["spots"][0]["pot_before_bet"] + 2.0 * r["spots"][0]["bet"]) for r in two_rows]
    b2p = [r["spots"][0]["bet"] / max(r["spots"][0]["pot_before_bet"], 1e-6) for r in two_rows]
    pots = [r["spots"][0]["pot_before_bet"] for r in two_rows]
    bets = [r["spots"][0]["bet"] for r in two_rows]
    eqs = [r["spots"][0]["wins"] / r["spots"][0]["total"] for r in two_rows]

    # Full-set cardless rule (5-fold CV break-even threshold on 2-opt, lowest break-even on multi-opt)
    n_folds = 5
    two_indices = [i for i, r in enumerate(rows) if r["num_options"] == 2]
    two_be_map = {
        i: rows[i]["spots"][0]["bet"] / (rows[i]["spots"][0]["pot_before_bet"] + 2.0 * rows[i]["spots"][0]["bet"])
        for i in two_indices
    }
    two_y_map = {i: (1 if rows[i]["kind"] == "trap" else 0) for i in two_indices}
    cardless_skill_sum = 0.0
    cardless_top1_sum = 0.0
    for idx, row in enumerate(rows):
        truth = [OptionTruth(**t) for t in row["truth"]]
        sk = option_skill([t.ev for t in truth])
        best = best_index(truth)
        order = row["option_order"]
        if row["num_options"] == 2:
            fold = idx % n_folds
            tr_idx = [j for j in two_indices if (j % n_folds) != fold]
            tr_x = np.array([two_be_map[j] for j in tr_idx], float)
            tr_y = np.array([two_y_map[j] for j in tr_idx], int)
            uniq = np.unique(tr_x)
            mids = np.concatenate(([uniq[0] - 1.0], 0.5 * (uniq[:-1] + uniq[1:]), [uniq[-1] + 1.0]))
            best_acc, best_thr, best_sign = -1.0, 0.25, -1
            for thr in mids:
                for sign in (-1, 1):
                    pred = (tr_x <= thr) if sign == -1 else (tr_x >= thr)
                    acc = float((pred == tr_y).mean())
                    if acc > best_acc:
                        best_acc, best_thr, best_sign = acc, float(thr), sign
            x_cur = two_be_map[idx]
            want_call = (x_cur <= best_thr) if best_sign == -1 else (x_cur >= best_thr)
            pick = next(i for i, tok in enumerate(order) if (tok != "fold") == want_call)
        else:
            # Cardless multi-opt: pick spot with smallest break-even (highest pot-to-bet ratio)
            by_id = {s["spot_id"]: s for s in row["spots"]}
            call_bes = [
                (by_id[tok]["bet"] / (by_id[tok]["pot_before_bet"] + 2.0 * by_id[tok]["bet"]), i)
                for i, tok in enumerate(order)
                if tok != "fold"
            ]
            pick = min(call_bes)[1]
        cardless_skill_sum += float(sk[pick])
        cardless_top1_sum += float(pick == best)

    # Also check smallest-pot threshold on multi-opt EV_S > 0
    m_pos = [r for r in rows if r["num_options"] >= 3 and r["ev_s"] > 0]
    m_min_pots = [min(s["pot_before_bet"] for s in r["spots"]) for r in m_pos]
    m_ys = [1 if r["kind"] == "trap" else 0 for r in m_pos]

    return {
        "cv_2opt_break_even_top1": _cv_best_1d_threshold(bes, ys),
        "cv_2opt_bet_to_pot_top1": _cv_best_1d_threshold(b2p, ys),
        "cv_2opt_pot_top1": _cv_best_1d_threshold(pots, ys),
        "cv_2opt_bet_top1": _cv_best_1d_threshold(bets, ys),
        "cv_2opt_equity_top1": _cv_best_1d_threshold(eqs, ys),
        "cv_multi_min_pot_top1": _cv_best_1d_threshold(m_min_pots, m_ys) if len(m_pos) >= 10 else 0.5,
        "cardless_overall_skill": round(cardless_skill_sum / len(rows), 4),
        "cardless_overall_top1": round(cardless_top1_sum / len(rows), 4),
    }


def poker_shortcut_audit(rows: Sequence[dict]) -> dict[str, dict[str, float | int]]:
    """Measure simple & textbook shortcut rules on M10a: safest, riskiest, highest_v, always_call, first, last, rule_of_4_and_2."""
    rules = ("safest", "riskiest", "highest_v", "always_call", "first", "last", "rule_of_4_and_2")
    acc: dict[str, list[float]] = {r: [0.0, 0.0, 0.0, 0.0] for r in rules}  # n, skill, top1, credit
    for row in rows:
        truth = [OptionTruth(**t) for t in row["truth"]]
        k = len(truth)
        evs = [t.ev for t in truth]
        ps = [t.p for t in truth]
        vs = [t.v for t in truth]
        sk = option_skill(evs)
        best = best_index(truth)
        cr = np.array([choice_reward(i, truth) for i in range(k)])
        order = row["option_order"]
        call_idxs = [i for i, tok in enumerate(order) if tok != "fold"]
        always_call_pick = max(call_idxs, key=lambda i: (vs[i], -i)) if call_idxs else 0

        # Textbook Rule-of-4-and-2 baseline (ignores dead cards, standard Hold'em outs approximation)
        short_deck = row.get("variant", "").startswith("short_deck")
        by_id = {s["spot_id"]: s for s in row["spots"]}
        r42_evs = []
        for tok in order:
            if tok == "fold":
                r42_evs.append(0.0)
            else:
                s = by_id[tok]
                p_est = rule_of_4_and_2_equity(
                    [card_from_str(c) for c in s["hero"]],
                    [card_from_str(c) for c in s["opp"]],
                    [card_from_str(c) for c in s["board"]],
                    short_deck=short_deck,
                )
                v_s = s["pot_before_bet"] + s["bet"]
                c_s = s["bet"]
                r42_evs.append(p_est * v_s - (1.0 - p_est) * c_s)
        r42_pick = int(np.argmax(r42_evs))

        picks = {
            "safest": int(np.argmax(ps)),
            "riskiest": int(np.argmin(ps)),
            "highest_v": int(np.argmax(vs)),
            "always_call": always_call_pick,
            "first": 0,
            "last": k - 1,
            "rule_of_4_and_2": r42_pick,
        }
        for r, idx in picks.items():
            a = acc[r]
            a[0] += 1.0
            a[1] += float(sk[idx])
            a[2] += float(idx == best)
            a[3] += float(cr[idx] - cr.mean())
    return {
        r: {
            "n": int(a[0]),
            "skill": round(a[1] / a[0], 4) if a[0] else 0.0,
            "top1": round(a[2] / a[0], 4) if a[0] else 0.0,
            "credit": round(a[3] / a[0], 4) if a[0] else 0.0,
        }
        for r, a in acc.items()
    }


def parse_poker_prompt(prompt: str) -> tuple[bool, bool, list[dict], list[tuple[int, str, str, float, float]]]:
    """Parse an M10a prompt back into ``(dead_cards, short_deck, cards_rows, option_rows)`` for verification."""
    lines = prompt.strip().splitlines()
    if len(lines) < 7 or lines[0] != POKER_DOMAIN_LINE or lines[-1] != "Choose the best option.":
        raise ValueError("not a valid M10a poker prompt")
    short_deck = "short-deck 6+" in lines[1]
    dead_cards = "Known dead cards" in lines[1]
    if lines[2] != "CARDS":
        raise ValueError("missing CARDS header")
    opt_idx = lines.index("OPTIONS")
    card_cols = lines[3].split(" ")
    cards_rows = []
    for line in lines[4:opt_idx]:
        toks = line.split(" ")
        f = dict(zip(card_cols, toks, strict=True))
        cards_rows.append(
            {
                "spot_id": f["spot"],
                "hero": tuple(card_from_str(x) for x in f["hero"].split(",")),
                "opp": tuple(card_from_str(x) for x in f["opp"].split(",")),
                "board": tuple(card_from_str(x) for x in f["board"].split(",")),
                "dead": ()
                if (not dead_cards or f["dead"] == "-")
                else tuple(card_from_str(x) for x in f["dead"].split(",")),
                "pot_before_bet": float(f["pot_before_bet"]),
                "bet": float(f["bet"]),
            }
        )
    opt_cols = lines[opt_idx + 1].split(" ")
    opt_rows = []
    for line in lines[opt_idx + 2 : -1]:
        toks = line.split(" ")
        f = dict(zip(opt_cols, toks, strict=True))
        pot_val = 0.0 if f["pot_before_bet"] == "-" else float(f["pot_before_bet"])
        bet_val = 0.0 if f["bet"] == "-" else float(f["bet"])
        opt_rows.append((int(f["id"]), f["target"], f["type"], pot_val, bet_val))
    return dead_cards, short_deck, cards_rows, opt_rows


def dead_card_ignore_flip_rate(rows: Sequence[dict], *, short_deck: bool = False) -> float:
    """Share of dead-card items whose optimal choice flips when dead cards are ignored."""
    flips = 0
    for r in rows:
        truth = [OptionTruth(**t) for t in r["truth"]]
        best_true = best_index(truth)
        by_id = {s["spot_id"]: s for s in r["spots"]}
        ign_evs = []
        for tok in r["option_order"]:
            if tok == "fold":
                ign_evs.append(0.0)
            else:
                s = by_id[tok]
                eq_nd = exact_equity(
                    [card_from_str(c) for c in s["hero"]],
                    [card_from_str(c) for c in s["opp"]],
                    [card_from_str(c) for c in s["board"]],
                    dead=(),
                    short_deck=short_deck,
                )
                v_s = s["pot_before_bet"] + s["bet"]
                c_s = s["bet"]
                ign_evs.append(eq_nd.win_prob * v_s - (1.0 - eq_nd.win_prob) * c_s)
        if int(np.argmax(ign_evs)) != best_true:
            flips += 1
    return round(flips / len(rows), 4) if rows else 0.0


def verify_poker_row(row: dict, *, use_reference_evaluator: bool = False) -> list[str]:
    """Independent verification of one M10a row from its printed prompt alone; empty list = 0 disagreements."""
    errs: list[str] = []
    leaks = prompt_leaks(row["prompt"])
    if leaks:
        errs.append(f"{row['id']}: prompt leaks {leaks}")
    truth = [OptionTruth(**t) for t in row["truth"]]
    if not engine_answer_is_exact(truth):
        errs.append(f"{row['id']}: engine_answer_is_exact is False")
    if row["target"] != engine_answer(truth):
        errs.append(f"{row['id']}: target != engine_answer(truth)")
    bd = score(row["target"], truth, frozenset(row["listed_ids"]))
    if not bd.valid or bd.r_arith != 1.0 or bd.r_audit != 1.0 or bd.r_why != 1.0:
        errs.append(f"{row['id']}: score failed: {bd}")
    _, short_deck, cards_rows, opt_rows = parse_poker_prompt(row["prompt"])
    by_id = {c["spot_id"]: c for c in cards_rows}
    if len(opt_rows) != len(truth):
        errs.append(f"{row['id']}: prompt option count mismatch")
        return errs
    for k, (opt_id, target_tok, typ, pot_b, bet) in enumerate(opt_rows, start=1):
        t = truth[k - 1]
        if opt_id != k:
            errs.append(f"{row['id']}: option id {opt_id} != {k}")
        if typ == "fold":
            if (t.p, t.v, t.c, t.ev) != (1.0, 0.0, 0.0, 0.0):
                errs.append(f"{row['id']}: fold truth wrong {t}")
        elif typ == "call":
            c = by_id[target_tok]
            if abs(pot_b - c["pot_before_bet"]) > 1e-9 or abs(bet - c["bet"]) > 1e-9:
                errs.append(f"{row['id']}: pot/bet mismatch between CARDS and OPTIONS")
            if use_reference_evaluator:
                deck = SHORT_DECK if short_deck else STANDARD_DECK
                used = set(c["hero"]) | set(c["opp"]) | set(c["board"]) | set(c["dead"])
                rem = [x for x in deck if x not in used]
                need = 5 - len(c["board"])
                wins = losses = ties = 0
                for runout in combinations(rem, need):
                    hs = evaluate_7card_reference((*c["hero"], *c["board"], *runout), short_deck=short_deck)
                    os_ = evaluate_7card_reference((*c["opp"], *c["board"], *runout), short_deck=short_deck)
                    if hs > os_:
                        wins += 1
                    elif hs < os_:
                        losses += 1
                    else:
                        ties += 1
                eq = EquityResult(wins, losses, ties)
            else:
                eq = exact_equity(c["hero"], c["opp"], c["board"], dead=c["dead"], short_deck=short_deck)
            if eq.ties != 0:
                errs.append(f"{row['id']} opt {k}: nonzero ties={eq.ties}")
            v_want = pot_b + bet
            c_want = bet
            ev_want = eq.win_prob * v_want - (1.0 - eq.win_prob) * c_want
            if (
                abs(t.p - eq.win_prob) > 1e-12
                or abs(t.v - v_want) > 1e-9
                or abs(t.c - c_want) > 1e-9
                or abs(t.ev - ev_want) > 1e-9
            ):
                errs.append(f"{row['id']} opt {k}: truth mismatch vs recomputed equity")
        else:
            errs.append(f"{row['id']} opt {k}: unknown option type {typ!r}")
    return errs


def write_poker_dataset(
    out_dir: Path,
    *,
    n: int = 200,
    seed: int = 20261208,
    dead_cards: bool = False,
    short_deck: bool = False,
    write_counterfactuals: bool = True,
) -> dict:
    """Generate, verify, gate, and write M10a ``items.jsonl``, ``base_check_20.jsonl``, ``base_check_40.jsonl``,
    ``counterfactual_pairs.jsonl``, and ``manifest.json``."""
    out_dir = Path(out_dir)
    from halo_sport.eval.sealed import refuse_sealed_overwrite  # noqa: PLC0415

    refuse_sealed_overwrite(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = generate_poker_items(n=n, seed=seed, dead_cards=dead_cards, short_deck=short_deck)
    errs = [e for r in rows for e in verify_poker_row(r)]
    if errs:
        raise RuntimeError(f"M10a verification failed ({len(errs)} errors): {errs[:5]}")

    audit = poker_shortcut_audit(rows)
    cardless = poker_cardless_audit(rows)
    # Enforce Opus §3.1 Critical 1 acceptance gate on full-sized datasets (n >= 100)
    if n >= 100:
        for k_feat in (
            "cv_2opt_break_even_top1",
            "cv_2opt_bet_to_pot_top1",
            "cv_2opt_pot_top1",
            "cv_2opt_bet_top1",
            "cv_2opt_equity_top1",
        ):
            if cardless[k_feat] > 0.70:
                raise RuntimeError(f"M10a shortcut gate failed: {k_feat}={cardless[k_feat]} > 0.70")
        if abs(cardless["cardless_overall_skill"]) > 0.10:
            raise RuntimeError(
                f"M10a cardless gate failed: cardless_overall_skill={cardless['cardless_overall_skill']}"
            )
    flip_rate = dead_card_ignore_flip_rate(rows, short_deck=short_deck) if dead_cards else 0.0
    if dead_cards and n >= 40 and flip_rate < 0.30:
        raise RuntimeError(f"M10a dead-cards gate failed: ignore flip rate {flip_rate} < 0.30")

    # Separate-seed base check sets so final items.jsonl stays 100% unseen (Opus §3.1 Medium / D8)
    base_40_seed = seed + 99991
    base_40 = generate_poker_items(
        n=40, seed=base_40_seed, dead_cards=dead_cards, short_deck=short_deck, id_prefix="m10a_base"
    )
    base_errs = [e for r in base_40 for e in verify_poker_row(r)]
    if base_errs:
        raise RuntimeError(f"M10a base_check_40 verification failed: {base_errs[:5]}")
    base_20 = select_poker_base_check_20(base_40)

    items_path = out_dir / "items.jsonl"
    base20_path = out_dir / "base_check_20.jsonl"
    base40_path = out_dir / "base_check_40.jsonl"
    items_path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    base20_path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in base_20))
    base40_path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in base_40))

    sha_map = {
        "items.jsonl": sha256_file(items_path),
        "base_check_20.jsonl": sha256_file(base20_path),
        "base_check_40.jsonl": sha256_file(base40_path),
    }
    cf_count = 0
    if write_counterfactuals and not dead_cards:
        cf_pairs = generate_poker_counterfactual_pairs(n_per_type=50, seed=seed + 77771, short_deck=short_deck)
        cf_errs = [e for p in cf_pairs for e in verify_poker_row(p["a"]) + verify_poker_row(p["b"])]
        if cf_errs:
            raise RuntimeError(f"M10a counterfactual verification failed: {cf_errs[:5]}")
        cf_path = out_dir / "counterfactual_pairs.jsonl"
        cf_path.write_text("".join(json.dumps(p, sort_keys=True) + "\n" for p in cf_pairs))
        sha_map["counterfactual_pairs.jsonl"] = sha256_file(cf_path)
        cf_count = len(cf_pairs)

    opt_counts = dict(sorted(Counter(r["num_options"] for r in rows).items()))
    multi_rows = [r for r in rows if r["num_options"] >= 3]
    chance_top1 = round(float(np.mean([1.0 / r["num_options"] for r in rows])), 4)
    manifest = {
        "benchmark": "M10a_poker",
        "generator": "halo_sport/nonsport.py",
        "commit": git_commit_hash(),
        "seed": seed,
        "base_check_seed": base_40_seed,
        "variant": ("short_deck" if short_deck else "standard") + ("+dead" if dead_cards else ""),
        "dead_cards": dead_cards,
        "short_deck": short_deck,
        "design_notes": {
            "ev_s_positive_no_fold": (
                "Multi-option EV_S > 0 items omit fold by design because reward.audit_fields selects "
                "safe = argmax(P); omitting fold makes S the high-equity small-pot call with EV_S > 0 "
                "and p_break = (EV_S + C_R) / (V_R + C_R) strictly above textbook C_R / (V_R + C_R)."
            ),
            "p_break_eval_scope": "Pre-registered p_break accuracy is evaluated on the EV_S > 0 subset only.",
            "brier_rho_scope": "Brier(P) and rho(p, ev) are scored on call options only (excluding trivial P=1 folds).",
        },
        "counts": {
            "total": len(rows),
            "trap": sum(r["kind"] == "trap" for r in rows),
            "safe": sum(r["kind"] == "safe" for r in rows),
            "option_counts": {str(k): v for k, v in opt_counts.items()},
            "multi_option_total": len(multi_rows),
            "multi_option_ev_s_positive": sum(r["ev_s"] > 0 for r in multi_rows),
            "counterfactual_pairs": cf_count,
            "base_check_40": {
                "total": len(base_40),
                "two_option": sum(r["num_options"] == 2 for r in base_40),
                "multi_option": sum(r["num_options"] >= 3 for r in base_40),
                "trap": sum(r["kind"] == "trap" for r in base_40),
                "safe": sum(r["kind"] == "safe" for r in base_40),
                "ev_s_positive": sum(r["ev_s"] > 0 for r in base_40),
            },
            "base_check_20": {
                "total": len(base_20),
                "two_option": sum(r["num_options"] == 2 for r in base_20),
                "multi_option": sum(r["num_options"] >= 3 for r in base_20),
                "trap": sum(r["kind"] == "trap" for r in base_20),
                "safe": sum(r["kind"] == "safe" for r in base_20),
                "ev_s_positive": sum(r["ev_s"] > 0 for r in base_20),
            },
        },
        "invariants": {
            "nonzero_ties_spots": sum(s["ties"] != 0 for r in rows for s in r["spots"]),
            "min_ev_gap_share": round(min(r["gap"] for r in rows), 4),
            "prompt_leaks": sum(len(prompt_leaks(r["prompt"])) for r in rows),
            "verifier_disagreements": len(errs),
            "chance_top1": chance_top1,
            "dead_card_ignore_flip_rate": flip_rate,
        },
        "shortcut_audit": audit,
        "cardless_audit": cardless,
        "shortcut_notes": (
            f"50% 2-option (chance top-1 = 0.50) + 50% 3-4 option EV_S > 0 (overall chance 1/K = {chance_top1}). "
            "All single-feature 2-option CV thresholds are <= 0.70 and overall cardless |skill| <= 0.10. "
            "Rule-of-4-and-2 is reported as a named textbook baseline."
        ),
        "sources": {
            "rules": (
                "Standard 52-card Texas Hold'em (and optional 36-card 6+ Short Deck Hold'em where "
                "flush beats full house and straight beats three of a kind)"
            ),
            "labels": "Exact full-board enumeration (flop C(45,2)=990, turn 44), ties==0 enforced on 100% of spots",
        },
        "sha256": sha_map,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


# ---------------------------------------------------------------------------------------------------------------------
# M10b: Drone Hazard Routing (105 x 68 m delivery area, moving hazards, no-fly zones)
# ---------------------------------------------------------------------------------------------------------------------

DRONE_DOMAIN_LINE = "Domain: drone delivery (no-fly zones apply)"
DRONE_TRAP_MARGIN = 0.25  # matches generate_dataset.py TRAP_MARGIN = 0.25 (Opus §3.5 D5)
DRONE_MIN_HAZARD_DIST = 5.0  # m: minimum hazard distance from drone origin (Opus §3.3 High 2)
DRONE_NFZ_RIM_BUFFER = 0.5  # m: reject paths passing within 0.5 m of an NFZ rim (Opus §3.3 Low)


@dataclass(frozen=True)
class DroneConstants:
    """Kinematics and interception constants for M10b drone delivery (every constant is an ASSUMPTION)."""

    area_x: float = kscev.PITCH_X  # 105.0 m (ASSUMPTION: matches kscev pitch dimensions)
    area_y: float = kscev.PITCH_Y  # 68.0 m (ASSUMPTION: matches kscev pitch dimensions)
    drone_cruise_speed: float = 14.0  # m/s constant horizontal cruise speed from t=0 (ASSUMPTION)
    hazard_top_speed: float = 10.0  # m/s max speed of other drones / birds (ASSUMPTION)
    hazard_max_acc: float = 6.0  # m/s^2 hazard acceleration (ASSUMPTION)
    hazard_max_dec: float = 8.0  # m/s^2 hazard braking deceleration (ASSUMPTION)
    hazard_speed_clamp: float = 12.0  # m/s hazard velocity clamp (ASSUMPTION)
    hazard_reaction: float = 0.20  # s hazard detection/manoeuvre delay (ASSUMPTION)
    timing_scale: float = 0.30  # s logistic interception timing scale (ASSUMPTION)
    spread_base: float = 0.25  # m base wind/navigation drift (ASSUMPTION)
    spread_per_metre: float = 0.02  # m/m distance drift growth (ASSUMPTION)

    def to_engine_constants(self) -> kscev.EngineConstants:
        """Map drone hazard kinematics into ``kscev.EngineConstants`` for unchanged ``kscev`` calls."""
        return kscev.EngineConstants(
            reaction=self.hazard_reaction,
            top_speed=self.hazard_top_speed,
            max_acc=self.hazard_max_acc,
            max_dec=self.hazard_max_dec,
            speed_clamp=self.hazard_speed_clamp,
            timing_scale=self.timing_scale,
        )


@dataclass(frozen=True)
class NoFlyZone:
    """Circular no-fly zone ``(cx, cy, radius_m)`` in the 105 x 68 m delivery area."""

    zone_id: str
    cx: float
    cy: float
    radius_m: float


@dataclass(frozen=True)
class DroneDropOption:
    """One candidate drop point: final destination (``direct_win``) or relay drop (``low``)."""

    target: str  # 'D1'..'D5'
    aim: tuple[float, float]
    drop_kind: str  # 'final' | 'relay'
    delivery_val: float  # V
    crash_loss: float  # C


@dataclass(frozen=True)
class DroneEval:
    """Engine evaluation for one drone drop option."""

    truth: OptionTruth
    margin: float  # tightest hazard margin (s); -inf on rule_block; > CLEAR_MARGIN on clear


def _point_to_segment_dist(point: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    denom = float(ab @ ab)
    if denom <= 1e-12:
        return float(np.hypot(*(point - a)))
    u = float(np.clip(((point - a) @ ab) / denom, 0.0, 1.0))
    proj = a + u * ab
    return float(np.hypot(*(point - proj)))


def path_hits_no_fly_zone(
    origin: np.ndarray,
    aim: tuple[float, float],
    nfzs: Sequence[NoFlyZone],
) -> bool:
    """True when ``aim`` lies inside any no-fly zone or the straight segment ``origin -> aim`` intersects one."""
    a = np.asarray(origin, float)
    b = np.asarray(aim, float)
    for z in nfzs:
        centre = np.array([z.cx, z.cy], float)
        if _point_to_segment_dist(centre, a, b) <= z.radius_m + 1e-9:
            return True
    return False


def _drone_flight_xy_and_times(
    origin: np.ndarray,
    aim: np.ndarray,
    consts: DroneConstants,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample straight-line drone flight ``origin -> aim`` on ``kscev.SAMPLE_TIMES`` (excluding t=0)."""
    delta = aim - origin
    dist = float(np.hypot(*delta))
    if dist <= 1e-6:
        return aim[None], np.array([kscev.DT_SAMPLE])
    unit = delta / dist
    t_arr = dist / consts.drone_cruise_speed
    k_arr = min(max(1, int(math.ceil(t_arr / kscev.DT_SAMPLE))), kscev.N_SAMPLES - 1)
    times = kscev.SAMPLE_TIMES[1 : k_arr + 1].copy()
    times[-1] = min(t_arr, float(times[-1]))
    dists = np.minimum(dist, consts.drone_cruise_speed * times)
    xy = origin[None] + dists[:, None] * unit[None]
    return xy, times


def evaluate_drone_option(
    origin: np.ndarray,
    hazards: kscev.Team,
    hazard_names: Sequence[str],
    nfzs: Sequence[NoFlyZone],
    option: DroneDropOption,
    consts: DroneConstants | None = None,
) -> DroneEval:
    """Evaluate one drone delivery option with ``kscev.reach_time`` and ``kscev._logistic``."""
    consts = consts or DroneConstants()
    upside = "direct_win" if option.drop_kind == "final" else "low"
    v = float(option.delivery_val)
    c = float(option.crash_loss)

    if path_hits_no_fly_zone(origin, option.aim, nfzs):
        truth = OptionTruth(
            p=0.0,
            v=v,
            c=c,
            ev=-c,
            is_shot=False,
            obstacle="rule_block",
            upside=upside,
            downside="dead",
        )
        return DroneEval(truth=truth, margin=-math.inf)

    aim = np.asarray(option.aim, float)
    delta = aim - origin
    dist = float(np.hypot(*delta))
    along = delta / max(dist, 1e-9)
    lateral = np.array([-along[1], along[0]])

    # Nominal flight path -> exact obstacle tag via kscev.reach_time (same rule as causal_tags.py)
    xy_nom, t_nom = _drone_flight_xy_and_times(origin, aim, consts)
    if len(hazards) > 0:
        t_haz = kscev.reach_time(hazards, xy_nom, consts.hazard_reaction)
        margins = (t_haz - t_nom[None]).min(axis=1)
        min_margin = float(margins.min())
        if min_margin > CLEAR_MARGIN:
            obstacle = "clear"
        else:
            j = int(np.argmin(margins))
            obstacle = f"{hazard_names[j]}:{format_dt(min_margin)}s"
    else:
        min_margin = math.inf
        obstacle = "clear"

    # Interception survival probability averaged over 9-point Gauss-Hermite drift quadrature (single batched reach_time)
    sigma = consts.spread_base + consts.spread_per_metre * dist
    if len(hazards) == 0:
        p = 1.0
    else:
        targets = aim + kscev.QUAD_OFFSETS[:, :1] * sigma * lateral + kscev.QUAD_OFFSETS[:, 1:] * sigma * along
        targets = np.clip(targets, (0.5, 0.5), (consts.area_x - 0.5, consts.area_y - 0.5))
        # Use nominal sample times along each quadrature ray -> one batched (9, S, 2) reach_time call!
        q_delta = targets - origin[None]
        q_dist = np.hypot(q_delta[:, 0], q_delta[:, 1])
        q_unit = q_delta / np.maximum(q_dist, 1e-9)[:, None]
        q_t_arr = q_dist / consts.drone_cruise_speed
        max_k = min(max(1, int(math.ceil(float(q_t_arr.max()) / kscev.DT_SAMPLE))), kscev.N_SAMPLES - 1)
        t_grid = kscev.SAMPLE_TIMES[1 : max_k + 1]  # (S,)
        t_eff = np.minimum(t_grid[None, :], q_t_arr[:, None])  # (9, S)
        active = t_grid[None, :] <= q_t_arr[:, None] + kscev.DT_SAMPLE - 1e-9  # (9, S)
        q_xy = (
            origin[None, None, :] + (consts.drone_cruise_speed * t_eff)[:, :, None] * q_unit[:, None, :]
        )  # (9, S, 2)
        t_h = kscev.reach_time(hazards, q_xy, consts.hazard_reaction)  # (H, 9, S)
        pi_h = np.where(active[None, :, :], kscev._logistic(t_eff[None, :, :] - t_h, consts.timing_scale), 0.0)
        q_surv = np.prod(1.0 - pi_h.max(axis=2), axis=0)  # (9,)
        p = float(np.clip(q_surv @ kscev.QUAD_WEIGHTS, 0.0, 1.0))

    ev = p * v - (1.0 - p) * c
    truth = OptionTruth(
        p=p,
        v=v,
        c=c,
        ev=ev,
        is_shot=False,
        obstacle=obstacle,
        upside=upside,
        downside="loss",
    )
    return DroneEval(truth=truth, margin=min_margin)


def render_drone_prompt(
    origin: np.ndarray,
    hazards: kscev.Team,
    hazard_names: Sequence[str],
    nfzs: Sequence[NoFlyZone],
    options: Sequence[DroneDropOption],
    consts: DroneConstants | None = None,
) -> str:
    """Render one M10b prompt: explicit cruise/intercept assumptions + NO_FLY_ZONES + OPPONENTS + OPTIONS."""
    consts = consts or DroneConstants()
    lines = [
        DRONE_DOMAIN_LINE,
        f"Area {int(consts.area_x)}x{int(consts.area_y)} m. Coordinates in m, speeds in m/s.",
        f"You fly each leg at a constant {consts.drone_cruise_speed:.1f} m/s from now, at the hazards' altitude. Hazards steer to intercept.",
        f"YOU {origin[0]:.1f} {origin[1]:.1f} +0.0 +0.0",
        "NO_FLY_ZONES",
        "id cx cy radius_m",
    ]
    for z in nfzs:
        lines.append(f"{z.zone_id} {z.cx:.1f} {z.cy:.1f} {z.radius_m:.1f}")
    lines += ["OPPONENTS", "id role x y vx vy pos_err vel_err age_s"]
    for idx, name in enumerate(hazard_names):
        p, v = hazards.pos[idx], hazards.vel[idx]
        lines.append(f"{name} - {p[0]:.1f} {p[1]:.1f} {v[0]:+.1f} {v[1]:+.1f} 0.0 0.0 0.0")
    lines += ["OPTIONS", "id target aim_x aim_y type dist_m delivery_val crash_loss"]
    for k, opt in enumerate(options, start=1):
        dist = math.hypot(opt.aim[0] - float(origin[0]), opt.aim[1] - float(origin[1]))
        lines.append(
            f"{k} {opt.target} {opt.aim[0]:.1f} {opt.aim[1]:.1f} {opt.drop_kind} {dist:.1f} {opt.delivery_val:.1f} {opt.crash_loss:.1f}"
        )
    lines.append("Choose the best option.")
    return "\n".join(lines)


def parse_drone_prompt(
    prompt: str,
    consts: DroneConstants | None = None,
) -> tuple[np.ndarray, kscev.Team, list[str], list[NoFlyZone], list[DroneDropOption]]:
    """Parse an M10b prompt back into exact scene objects for independent cross-verification."""
    consts = consts or DroneConstants()
    lines = prompt.strip().splitlines()
    if len(lines) < 10 or lines[0] != DRONE_DOMAIN_LINE or lines[-1] != "Choose the best option.":
        raise ValueError("not a valid M10b drone prompt")
    m_you = re.fullmatch(r"YOU (-?\d+\.\d) (-?\d+\.\d) ([+-]\d+\.\d) ([+-]\d+\.\d)", lines[3])
    if m_you is None:
        raise ValueError(f"bad YOU line: {lines[3]!r}")
    origin = np.array([float(m_you.group(1)), float(m_you.group(2))], float)
    idx_nfz = lines.index("NO_FLY_ZONES")
    idx_opp = lines.index("OPPONENTS")
    idx_opt = lines.index("OPTIONS")
    nfzs: list[NoFlyZone] = []
    for line in lines[idx_nfz + 2 : idx_opp]:
        toks = line.split(" ")
        nfzs.append(NoFlyZone(toks[0], float(toks[1]), float(toks[2]), float(toks[3])))
    h_names: list[str] = []
    h_pos: list[list[float]] = []
    h_vel: list[list[float]] = []
    for line in lines[idx_opp + 2 : idx_opt]:
        toks = line.split(" ")
        h_names.append(toks[0])
        h_pos.append([float(toks[2]), float(toks[3])])
        h_vel.append([float(toks[4]), float(toks[5])])
    hazards = kscev.Team.build(
        np.array(h_pos, float).reshape(-1, 2),
        np.array(h_vel, float).reshape(-1, 2),
        gk=None,
        consts=consts.to_engine_constants(),
    )
    options: list[DroneDropOption] = []
    for k, line in enumerate(lines[idx_opt + 2 : -1], start=1):
        toks = line.split(" ")
        if int(toks[0]) != k:
            raise ValueError(f"option id {toks[0]} != {k}")
        options.append(
            DroneDropOption(
                target=toks[1],
                aim=(float(toks[2]), float(toks[3])),
                drop_kind=toks[4],
                delivery_val=float(toks[6]),
                crash_loss=float(toks[7]),
            )
        )
    return origin, hazards, h_names, nfzs, options


def verify_drone_row(row: dict, consts: DroneConstants | None = None) -> list[str]:
    """Recompute every M10b label, obstacle/upside/downside tag, and audit strictly from the printed prompt."""
    consts = consts or DroneConstants()
    errs: list[str] = []
    leaks = prompt_leaks(row["prompt"])
    if leaks:
        errs.append(f"{row['id']}: prompt leaks {leaks}")
    truth = [OptionTruth(**t) for t in row["truth"]]
    if not engine_answer_is_exact(truth):
        errs.append(f"{row['id']}: engine_answer_is_exact is False")
    if row["target"] != engine_answer(truth):
        errs.append(f"{row['id']}: target != engine_answer(truth)")
    bd = score(row["target"], truth, frozenset(row["listed_ids"]))
    if not bd.valid or bd.r_arith != 1.0 or bd.r_audit != 1.0 or bd.r_why != 1.0:
        errs.append(f"{row['id']}: score failed: {bd}")
    origin, hazards, h_names, nfzs, options = parse_drone_prompt(row["prompt"], consts)
    if len(options) != len(truth):
        errs.append(f"{row['id']}: parsed option count mismatch")
        return errs
    for k, (opt, t) in enumerate(zip(options, truth, strict=True), start=1):
        ev = evaluate_drone_option(origin, hazards, h_names, nfzs, opt, consts)
        wt = ev.truth
        if (
            abs(t.p - wt.p) > 1e-9
            or abs(t.v - wt.v) > 1e-9
            or abs(t.c - wt.c) > 1e-9
            or abs(t.ev - wt.ev) > 1e-9
            or (t.obstacle, t.upside, t.downside) != (wt.obstacle, wt.upside, wt.downside)
        ):
            errs.append(f"{row['id']} opt {k}: recomputed {wt} != stored {t}")
    return errs


def _drone_printed_option_features(
    origin: np.ndarray,
    hazards: kscev.Team,
    nfzs: Sequence[NoFlyZone],
    options: Sequence[DroneDropOption],
    consts: DroneConstants,
) -> np.ndarray:
    """Extract 7 purely prompt-visible features per drone drop option for shortcut rules & CV probes."""
    rows = []
    for opt in options:
        aim = np.asarray(opt.aim, float)
        dist = float(np.hypot(*(aim - origin)))
        legal = 0.0 if path_hits_no_fly_zone(origin, opt.aim, nfzs) else 1.0
        is_final = 1.0 if opt.drop_kind == "final" else 0.0
        if len(hazards) > 0:
            dists = np.array([_point_to_segment_dist(hazards.pos[i], origin, aim) for i in range(len(hazards))])
            j_near = int(np.argmin(dists))
            min_clr = float(dists[j_near])
            near_spd = float(np.hypot(*hazards.vel[j_near]))
            t_mid = 0.5 * dist / max(consts.drone_cruise_speed, 1e-6)
            proj_pos = hazards.pos + hazards.vel * t_mid
            proj_clr = min(_point_to_segment_dist(proj_pos[i], origin, aim) for i in range(len(hazards)))
        else:
            min_clr = 100.0
            near_spd = 0.0
            proj_clr = 100.0
        # Cols 0..6 are purely static printed features; col 7 is kinematic projected clearance (used for named rules)
        rows.append(
            [legal, is_final, float(opt.delivery_val), float(opt.crash_loss), dist, min_clr, near_spd, proj_clr]
        )
    return np.asarray(rows, float)


def _drone_rule_picks(row: dict, consts: DroneConstants | None = None) -> dict[str, int]:
    """Compute all audited drone shortcut picks (truth-based + Opus §3.3 printed-feature rules with NFZ filter)."""
    consts = consts or DroneConstants()
    truth = [OptionTruth(**t) for t in row["truth"]]
    k = len(truth)
    ps = [t.p for t in truth]
    vs = [t.v for t in truth]
    origin, hazards, _, nfzs, opts = parse_drone_prompt(row["prompt"], consts)
    feats = _drone_printed_option_features(origin, hazards, nfzs, opts, consts)
    # feats columns: 0=legal, 1=is_final, 2=delivery_val, 3=crash_loss, 4=dist, 5=min_clr, 6=near_spd, 7=proj_clr
    legal = [i for i in range(k) if feats[i, 0] > 0.5]
    pool = legal if legal else list(range(k))
    riskiest_legal = min(pool, key=lambda i: (ps[i], i))
    highest_v_legal = max(pool, key=lambda i: (feats[i, 2], -i))
    final_legal = [i for i in pool if feats[i, 1] > 0.5]
    ftc_pool = final_legal if final_legal else pool
    final_then_clearance = max(ftc_pool, key=lambda i: (feats[i, 7], -i))
    max_clearance_legal = max(pool, key=lambda i: (feats[i, 7], -i))
    shortest_legal = min(pool, key=lambda i: (feats[i, 4], i))
    lowest_loss_legal = min(pool, key=lambda i: (feats[i, 3], i))
    return {
        "safest": int(np.argmax(ps)),
        "riskiest": int(np.argmin(ps)),
        "riskiest_legal": riskiest_legal,
        "highest_v": int(np.argmax(vs)),
        "highest_v_legal": highest_v_legal,
        "final_then_clearance": final_then_clearance,
        "max_clearance_legal": max_clearance_legal,
        "shortest_legal": shortest_legal,
        "lowest_loss_legal": lowest_loss_legal,
        "first": 0,
        "last": k - 1,
    }


def _fit_reg_tree(x: np.ndarray, y: np.ndarray, depth: int, min_leaf: int = 10) -> tuple:
    """Pure-NumPy depth-bounded regression tree (leaf -> ('leaf', mean); split -> ('node', feat, thr, left, right))."""
    if depth <= 0 or len(y) < 2 * min_leaf or float(np.var(y)) < 1e-12:
        return ("leaf", float(y.mean()) if len(y) else 0.0)
    best_loss = float(np.sum((y - y.mean()) ** 2))
    best_split = None
    n_feat = x.shape[1]
    for f in range(n_feat):
        col = x[:, f]
        qs = np.unique(np.quantile(col, np.linspace(0.15, 0.85, 7)))
        for thr in qs:
            left = col <= thr
            nl = int(left.sum())
            nr = len(y) - nl
            if nl < min_leaf or nr < min_leaf:
                continue
            yl, yr = y[left], y[~left]
            loss = float(np.sum((yl - yl.mean()) ** 2) + np.sum((yr - yr.mean()) ** 2))
            if loss < best_loss - 1e-9:
                best_loss = loss
                best_split = (f, float(thr), left)
    if best_split is None:
        return ("leaf", float(y.mean()))
    f, thr, left = best_split
    return (
        "node",
        f,
        thr,
        _fit_reg_tree(x[left], y[left], depth - 1, min_leaf),
        _fit_reg_tree(x[~left], y[~left], depth - 1, min_leaf),
    )


def _pred_reg_tree(tree: tuple, x: np.ndarray) -> np.ndarray:
    out = np.empty(len(x), float)
    for i in range(len(x)):
        node = tree
        while node[0] == "node":
            node = node[3] if x[i, node[1]] <= node[2] else node[4]
        out[i] = node[1]
    return out


def cv_depth3_tree_probe(
    feats_list: Sequence[np.ndarray],
    truth_list: Sequence[Sequence[OptionTruth]],
    n_folds: int = 5,
    groups: Sequence[int] | None = None,
) -> dict[str, float]:
    """5-fold CV depth-3 decision tree probe on printed per-option features (Opus §5.1 shared gate)."""
    n = len(feats_list)
    if n < n_folds:
        return {"top1": 0.0, "skill": 0.0}
    bests = [best_index(t) for t in truth_list]
    skills = [option_skill([o.ev for o in t]) for t in truth_list]
    fold_ids = [int(g) % n_folds for g in groups] if groups is not None else [i % n_folds for i in range(n)]
    top1_sum = 0.0
    skill_sum = 0.0
    for fold in range(n_folds):
        tr_idx = [i for i in range(n) if fold_ids[i] != fold]
        va_idx = [i for i in range(n) if fold_ids[i] == fold]
        if not tr_idx or not va_idx:
            continue
        x_tr = np.vstack([feats_list[i] for i in tr_idx])
        y_tr = np.concatenate([skills[i] for i in tr_idx])
        tree = _fit_reg_tree(x_tr, y_tr, depth=3, min_leaf=12)
        for i in va_idx:
            scores = _pred_reg_tree(tree, feats_list[i])
            pick = int(np.argmax(scores))
            top1_sum += float(pick == bests[i])
            skill_sum += float(skills[i][pick])
    return {"top1": round(top1_sum / n, 4), "skill": round(skill_sum / n, 4)}


def drone_shortcut_audit(
    rows: Sequence[dict],
    consts: DroneConstants | None = None,
) -> dict[str, dict[str, float | int | None]]:
    """Measure all 11 named shortcut rules (including NFZ-filtered printed rules) + 5-fold CV depth-3 tree probe."""
    consts = consts or DroneConstants()
    rules = (
        "safest",
        "riskiest",
        "riskiest_legal",
        "highest_v",
        "highest_v_legal",
        "final_then_clearance",
        "max_clearance_legal",
        "shortest_legal",
        "lowest_loss_legal",
        "first",
        "last",
    )
    acc: dict[str, list[float]] = {r: [0.0, 0.0, 0.0, 0.0] for r in rules}
    feats_list: list[np.ndarray] = []
    truth_list: list[list[OptionTruth]] = []
    for row in rows:
        truth = [OptionTruth(**t) for t in row["truth"]]
        k = len(truth)
        evs = [t.ev for t in truth]
        sk = option_skill(evs)
        best = best_index(truth)
        cr = np.array([choice_reward(i, truth) for i in range(k)])
        picks = _drone_rule_picks(row, consts)
        origin, hazards, _, nfzs, opts = parse_drone_prompt(row["prompt"], consts)
        feats_list.append(_drone_printed_option_features(origin, hazards, nfzs, opts, consts)[:, :7])
        truth_list.append(truth)
        for r, idx in picks.items():
            a = acc[r]
            a[0] += 1.0
            a[1] += float(sk[idx])
            a[2] += float(idx == best)
            a[3] += float(cr[idx] - cr.mean())
    out: dict[str, dict[str, float | int | None]] = {
        r: {
            "n": int(a[0]),
            "skill": round(a[1] / a[0], 4) if a[0] else 0.0,
            "top1": round(a[2] / a[0], 4) if a[0] else 0.0,
            "credit": round(a[3] / a[0], 4) if a[0] else 0.0,
        }
        for r, a in acc.items()
    }
    probe = cv_depth3_tree_probe(feats_list, truth_list)
    out["cv_depth3_tree_probe"] = {"n": len(rows), "skill": probe["skill"], "top1": probe["top1"], "credit": None}
    return out


def _r1_drone(x: float) -> float:
    return float(f"{x:.1f}")


def _classify_drone(truth: Sequence[OptionTruth]) -> str:
    """Classify strictly on LEGAL (non-rule_block) options with ``DRONE_TRAP_MARGIN = 0.25`` (Opus §3.3 High 3 & D5).

    Ensures ``audit.verdict == 'chal'`` on 100% of trap items and ``audit.verdict == 'safe'`` on 100% of safe items.
    """
    legal = [i for i, o in enumerate(truth) if o.obstacle != "rule_block"]
    if len(legal) < 2:
        return "neither"
    best = best_index(truth)
    if best not in legal:
        return "neither"
    p_leg = np.array([truth[i].p for i in legal])
    ev_leg = np.array([truth[i].ev for i in legal])
    p_disp = [round(float(x), 2) for x in p_leg]
    if max(p_disp) - min(p_disp) < 0.05:
        return "neither"
    spread = float(ev_leg.max() - ev_leg.min())
    if spread <= 1e-9:
        return "neither"
    order_loc = np.argsort(p_leg, kind="stable")
    risky_idx = {legal[int(i)] for i in order_loc[: len(legal) // 2]}
    safe_idx = {legal[int(i)] for i in order_loc[len(legal) // 2 :]}
    top2_safe_idx = {legal[int(i)] for i in order_loc[-2:]}
    est = [printed_estimate(o.p, o.v, o.c) for o in truth]
    aud = audit_fields(est)
    best_p_disp = round(float(truth[best].p), 2)
    max_p_disp = max(p_disp)
    if (
        best in risky_idx
        and aud.verdict == "chal"
        and best_p_disp <= max_p_disp - 0.02
        and truth[best].ev - max(truth[i].ev for i in safe_idx) >= DRONE_TRAP_MARGIN * spread
    ):
        return "trap"
    if (
        best in top2_safe_idx
        and risky_idx
        and best_p_disp >= min(p_disp) + 0.02
        and truth[best].ev - max(truth[i].ev for i in risky_idx) >= DRONE_TRAP_MARGIN * spread
    ):
        return "safe"
    return "neither"


def _select_balanced_drone(
    traps: list[dict],
    safes: list[dict],
    n_each: int,
    consts: DroneConstants,
) -> list[dict]:
    """Balance trap/safe within each option count (3, 4, 5), drive printed rules & feature gradients near 0."""
    rules = (
        "safest",
        "riskiest_legal",
        "highest_v",
        "highest_v_legal",
        "final_then_clearance",
        "max_clearance_legal",
        "shortest_legal",
        "lowest_loss_legal",
        "first",
        "last",
    )

    def vec(row: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        truth = [OptionTruth(**t) for t in row["truth"]]
        sk = option_skill([t.ev for t in truth])
        best = best_index(truth)
        picks = _drone_rule_picks(row, consts)
        origin, hazards, _, nfzs, opts = parse_drone_prompt(row["prompt"], consts)
        feats = _drone_printed_option_features(origin, hazards, nfzs, opts, consts)
        # Standardized linear + interaction + 4-quadrant (val x min_clr) indicators to neutralize depth-3 tree splits
        legal_idx = [i for i in range(len(opts)) if feats[i, 0] > 0.5]
        lf = feats[legal_idx, :7]
        f_scale = np.array([1.0, 0.5, 20.0, 8.0, 15.0, 10.0, 4.0], float)
        lin = (feats[best, :7] - lf.mean(axis=0)) / f_scale
        z = (lf - lf.mean(axis=0)) / f_scale
        b_loc = legal_idx.index(best) if best in legal_idx else 0
        hi_v = (lf[:, 2] >= 35.0).astype(float)
        hi_c = (lf[:, 5] >= 10.0).astype(float)
        quads = np.column_stack(
            [
                hi_v * hi_c,
                hi_v * (1.0 - hi_c),
                (1.0 - hi_v) * hi_c,
                (1.0 - hi_v) * (1.0 - hi_c),
                (lf[:, 5] >= 6.0).astype(float),
                (lf[:, 5] >= 15.0).astype(float),
            ]
        )
        inter = np.concatenate(
            [
                np.array(
                    [
                        z[b_loc, 2] * z[b_loc, 5] - float(np.mean(z[:, 2] * z[:, 5])),  # val * min_clr
                        z[b_loc, 2] * z[b_loc, 4] - float(np.mean(z[:, 2] * z[:, 4])),  # val * dist
                        z[b_loc, 5] ** 2 - float(np.mean(z[:, 5] ** 2)),  # min_clr^2
                        z[b_loc, 2] ** 2 - float(np.mean(z[:, 2] ** 2)),  # val^2
                    ],
                    float,
                ),
                quads[b_loc] - quads.mean(axis=0),
            ]
        )
        f_diff = np.concatenate([lin, inter])
        is_final_best = 1.0 if opts[best].drop_kind == "final" else 0.0
        return (
            np.array([float(sk[picks[r]]) for r in rules]),
            np.array([float(picks[r] == best) for r in rules]),
            f_diff,
            is_final_best,
        )

    tv = [vec(r) for r in traps]
    sv = [vec(r) for r in safes]

    def loss(s_sum: np.ndarray, t_sum: np.ndarray, f_sum: np.ndarray, fin_sum: float, n_cur: int) -> float:
        m_sk = s_sum / max(n_cur, 1)
        m_t1 = t_sum / max(n_cur, 1)
        m_f = f_sum / max(n_cur, 1)
        m_fin = fin_sum / max(n_cur, 1)
        # Hard quadratic barrier outside ±0.07 on all 9 gated legal rules + strong 4-quadrant balance to keep CV tree <= chance+0.12
        gated_idx = [0, 1, 3, 4, 5, 6, 7, 8, 9]
        g_sk = m_sk[gated_idx]
        return float(
            50000.0 * np.sum(np.maximum(0.0, np.abs(g_sk) - 0.07) ** 2)
            + 30.0 * np.sum(np.maximum(0.0, np.abs(g_sk) - 0.03))
            + 12.0 * np.sum(np.maximum(0.0, m_t1[gated_idx] - 0.28))
            + 8.0 * np.sum(g_sk * g_sk)
            + 200.0 * np.sum(m_f * m_f)
            + 15.0 * (m_fin - 0.50) ** 2
        )

    # Target balanced option-count quotas per kind so option count carries zero signal about kind (Opus §3.3 High 3)
    k_quotas: dict[int, int] = {}
    base_q = n_each // 3
    rem_q = n_each - 3 * base_q
    for j, k_val in enumerate((3, 4, 5)):
        k_quotas[k_val] = base_q + (1 if j < rem_q else 0)

    picked: list[dict] = []
    used_t: set[int] = set()
    used_s: set[int] = set()
    s_tot = np.zeros(len(rules))
    t_tot = np.zeros(len(rules))
    f_tot = np.zeros(17)
    fin_tot = 0.0

    for k_val in (3, 4, 5):
        for _ in range(k_quotas[k_val]):
            t_cands = [i for i in range(len(traps)) if i not in used_t and traps[i]["num_options"] == k_val]
            if not t_cands:
                t_cands = [i for i in range(len(traps)) if i not in used_t]
            bi = min(
                t_cands,
                key=lambda i: loss(
                    s_tot + tv[i][0], t_tot + tv[i][1], f_tot + tv[i][2], fin_tot + tv[i][3], len(picked) + 1
                ),
            )
            used_t.add(bi)
            s_tot += tv[bi][0]
            t_tot += tv[bi][1]
            f_tot += tv[bi][2]
            fin_tot += tv[bi][3]
            picked.append(traps[bi])

            s_cands = [j for j in range(len(safes)) if j not in used_s and safes[j]["num_options"] == k_val]
            if not s_cands:
                s_cands = [j for j in range(len(safes)) if j not in used_s]
            bj = min(
                s_cands,
                key=lambda j: loss(
                    s_tot + sv[j][0], t_tot + sv[j][1], f_tot + sv[j][2], fin_tot + sv[j][3], len(picked) + 1
                ),
            )
            used_s.add(bj)
            s_tot += sv[bj][0]
            t_tot += sv[bj][1]
            f_tot += sv[bj][2]
            fin_tot += sv[bj][3]
            picked.append(safes[bj])

    # Local 1-for-1 swap polish preserving option-count & trap/safe quotas exactly
    picked_t = list(used_t)
    picked_s = list(used_s)
    unused_t = [i for i in range(len(traps)) if i not in used_t]
    unused_s = [j for j in range(len(safes)) if j not in used_s]
    cur_l = loss(s_tot, t_tot, f_tot, fin_tot, len(picked))
    for _ in range(6):
        improved = False
        for p_idx, cur_i in enumerate(picked_t):
            kv = traps[cur_i]["num_options"]
            bs, bt, bf, bfin = (
                s_tot - tv[cur_i][0],
                t_tot - tv[cur_i][1],
                f_tot - tv[cur_i][2],
                fin_tot - tv[cur_i][3],
            )
            best_u, best_l = None, cur_l - 1e-6
            for u_pos, cand_i in enumerate(unused_t):
                if traps[cand_i]["num_options"] != kv:
                    continue
                ll = loss(
                    bs + tv[cand_i][0], bt + tv[cand_i][1], bf + tv[cand_i][2], bfin + tv[cand_i][3], len(picked)
                )
                if ll < best_l:
                    best_l, best_u = ll, u_pos
            if best_u is not None:
                cand_i = unused_t[best_u]
                unused_t[best_u] = cur_i
                picked_t[p_idx] = cand_i
                s_tot, t_tot, f_tot, fin_tot = (
                    bs + tv[cand_i][0],
                    bt + tv[cand_i][1],
                    bf + tv[cand_i][2],
                    bfin + tv[cand_i][3],
                )
                cur_l = best_l
                improved = True
        for p_idx, cur_j in enumerate(picked_s):
            kv = safes[cur_j]["num_options"]
            bs, bt, bf, bfin = (
                s_tot - sv[cur_j][0],
                t_tot - sv[cur_j][1],
                f_tot - sv[cur_j][2],
                fin_tot - sv[cur_j][3],
            )
            best_u, best_l = None, cur_l - 1e-6
            for u_pos, cand_j in enumerate(unused_s):
                if safes[cand_j]["num_options"] != kv:
                    continue
                ll = loss(
                    bs + sv[cand_j][0], bt + sv[cand_j][1], bf + sv[cand_j][2], bfin + sv[cand_j][3], len(picked)
                )
                if ll < best_l:
                    best_l, best_u = ll, u_pos
            if best_u is not None:
                cand_j = unused_s[best_u]
                unused_s[best_u] = cur_j
                picked_s[p_idx] = cand_j
                s_tot, t_tot, f_tot, fin_tot = (
                    bs + sv[cand_j][0],
                    bt + sv[cand_j][1],
                    bf + sv[cand_j][2],
                    bfin + sv[cand_j][3],
                )
                cur_l = best_l
                improved = True
        if not improved:
            break
    return [traps[i] for i in picked_t] + [safes[j] for j in picked_s]


def generate_drone_counterfactual_pairs(
    n_pairs: int = 50,
    seed: int = 20261210 + 66661,
    consts: DroneConstants | None = None,
) -> list[dict]:
    """Generate 50 counterfactual drone pairs (Opus §5.2): move ONE hazard across the best lane so choice flips."""
    consts = consts or DroneConstants()
    rng = np.random.default_rng(seed)
    pairs: list[dict] = []
    attempt = 0
    while len(pairs) < n_pairs and attempt < n_pairs * 80:
        attempt += 1
        origin = np.array([_r1_drone(float(rng.uniform(14.0, 34.0))), _r1_drone(float(rng.uniform(18.0, 50.0)))])
        k = int(rng.choice([3, 4]))
        angles = np.linspace(-0.85, 0.85, k) + rng.uniform(-0.12, 0.12, k)
        aims = [
            (
                _r1_drone(
                    float(np.clip(origin[0] + rng.uniform(26.0, 48.0) * math.cos(a), 10.0, consts.area_x - 8.0))
                ),
                _r1_drone(float(np.clip(origin[1] + rng.uniform(26.0, 48.0) * math.sin(a), 8.0, consts.area_y - 8.0))),
            )
            for a in angles
        ]
        nfzs = [NoFlyZone("NFZ1", 92.0, 12.0, 6.0)]
        if any(path_hits_no_fly_zone(origin, a, nfzs) for a in aims):
            continue
        vals = [float(rng.choice([35, 45, 55, 65, 75, 85])) for _ in range(k)]
        losses = [float(rng.choice([15, 20, 25, 30, 40])) for _ in range(k)]
        kinds = ["final" if rng.random() < 0.5 else "relay" for _ in range(k)]
        options = [DroneDropOption(f"D{i + 1}", aims[i], kinds[i], vals[i], losses[i]) for i in range(k)]

        # Place 5 hazards away from all lanes initially so the highest-V option wins in scene A
        h_names = [f"O{j}" for j in range(1, 6)]
        h_pos_a = np.array(
            [[_r1_drone(float(rng.uniform(72.0, 96.0))), _r1_drone(float(rng.uniform(8.0, 60.0)))] for _ in range(5)],
            float,
        )
        h_vel = np.zeros((5, 2), float)
        if float(np.hypot(*(h_pos_a - origin).T).min()) < DRONE_MIN_HAZARD_DIST:
            continue
        haz_a = kscev.Team.build(h_pos_a, h_vel, gk=None, consts=consts.to_engine_constants())
        ev_a = [evaluate_drone_option(origin, haz_a, h_names, nfzs, opt, consts) for opt in options]
        tr_a = [e.truth for e in ev_a]
        if not engine_answer_is_exact(tr_a) or ev_gap_share(tr_a) < MIN_EV_GAP:
            continue
        best_a = best_index(tr_a)

        # Scene B: move ONLY hazard 0 onto the midpoint of best_a's lane -> blocks best_a and flips choice!
        mid = 0.55 * np.array(options[best_a].aim, float) + 0.45 * origin
        p_block = np.array([_r1_drone(float(mid[0])), _r1_drone(float(mid[1]))])
        if float(np.hypot(*(p_block - origin))) < DRONE_MIN_HAZARD_DIST:
            continue
        h_pos_b = h_pos_a.copy()
        h_pos_b[0] = p_block
        haz_b = kscev.Team.build(h_pos_b, h_vel, gk=None, consts=consts.to_engine_constants())
        ev_b = [evaluate_drone_option(origin, haz_b, h_names, nfzs, opt, consts) for opt in options]
        tr_b = [e.truth for e in ev_b]
        if not engine_answer_is_exact(tr_b) or ev_gap_share(tr_b) < MIN_EV_GAP:
            continue
        best_b = best_index(tr_b)
        if best_b == best_a or tr_a[best_a].p - tr_b[best_a].p < 0.40:
            continue
        idx = len(pairs)
        row_a = {
            "id": f"m10b_cf:{idx:03d}:a",
            "domain": "drone_delivery",
            "system": SYSTEM_PROMPT,
            "prompt": render_drone_prompt(origin, haz_a, h_names, nfzs, options, consts),
            "target": engine_answer(tr_a),
            "truth": [asdict(t) for t in tr_a],
            "listed_ids": sorted(h_names),
        }
        row_b = {
            "id": f"m10b_cf:{idx:03d}:b",
            "domain": "drone_delivery",
            "system": SYSTEM_PROMPT,
            "prompt": render_drone_prompt(origin, haz_b, h_names, nfzs, options, consts),
            "target": engine_answer(tr_b),
            "truth": [asdict(t) for t in tr_b],
            "listed_ids": sorted(h_names),
        }
        pairs.append({"pair_id": f"m10b_cf:{idx:03d}", "moved_hazard": "O1", "a": row_a, "b": row_b})
    if len(pairs) < n_pairs:
        raise RuntimeError(f"could only generate {len(pairs)}/{n_pairs} drone counterfactual pairs")
    return pairs


def generate_drone_items(
    n: int = 100,
    seed: int = 20261210,
    consts: DroneConstants | None = None,
) -> list[dict]:
    """Generate ``n`` balanced M10b drone hazard-routing items (3-5 drops, overlapping V, legal-only balance)."""
    if n < 2 or n % 2 != 0:
        raise ValueError(f"n must be an even positive integer, got {n}")
    consts = consts or DroneConstants()
    rng = np.random.default_rng(seed)
    n_each = n // 2
    pool_per_k = max(int(n_each * 1.25), 32)
    traps_by_k: dict[int, list[dict]] = {3: [], 4: [], 5: []}
    safes_by_k: dict[int, list[dict]] = {3: [], 4: [], 5: []}

    attempt = 0
    while (
        any(len(v) < pool_per_k for v in traps_by_k.values()) or any(len(v) < pool_per_k for v in safes_by_k.values())
    ) and attempt < n * 160:
        attempt += 1
        origin = np.array([_r1_drone(float(rng.uniform(12.0, 36.0))), _r1_drone(float(rng.uniform(14.0, 54.0)))])
        k = (3, 4, 5)[attempt % 3]
        n_haz = int(rng.integers(5, 9))
        angles = np.sort(rng.uniform(-1.15, 1.15, k))
        for j in range(1, k):
            if angles[j] - angles[j - 1] < 0.30:
                angles[j] = angles[j - 1] + 0.30
        raw_aims: list[tuple[float, float]] = []
        for ang in angles:
            dist = float(rng.uniform(18.0, 54.0))
            ax = _r1_drone(float(np.clip(origin[0] + dist * math.cos(ang), 8.0, consts.area_x - 6.0)))
            ay = _r1_drone(float(np.clip(origin[1] + dist * math.sin(ang), 6.0, consts.area_y - 6.0)))
            raw_aims.append((ax, ay))
        if any(math.hypot(a[0] - origin[0], a[1] - origin[1]) < 14.0 for a in raw_aims):
            continue

        # Place 1-2 NFZs; deliberately block 1 lane only on k >= 4 (~22% of scenes) so rule_block doesn't inflate
        # every legal rule's average skill on 3-option items, while keeping >= 15% items with obstacle=rule_block.
        nfzs: list[NoFlyZone] = []
        n_nfz = int(rng.choice([1, 2], p=[0.70, 0.30]))
        block_slot = int(rng.integers(0, k)) if (k >= 4 and rng.random() < 0.25) else -1
        for z_i in range(n_nfz):
            rad = _r1_drone(float(rng.uniform(5.0, 8.0)))
            if z_i == 0 and block_slot >= 0:
                aim_b = np.array(raw_aims[block_slot], float)
                frac = float(rng.uniform(0.45, 0.90))
                pt = origin + frac * (aim_b - origin)
                cx = _r1_drone(float(np.clip(pt[0] + rng.uniform(-1.2, 1.2), rad + 3.0, consts.area_x - rad - 3.0)))
                cy = _r1_drone(float(np.clip(pt[1] + rng.uniform(-1.2, 1.2), rad + 3.0, consts.area_y - rad - 3.0)))
            else:
                cx = _r1_drone(float(rng.uniform(25.0, 90.0)))
                cy = _r1_drone(float(rng.uniform(10.0, 56.0)))
            if math.hypot(cx - origin[0], cy - origin[1]) > rad + 4.0:
                nfzs.append(NoFlyZone(f"NFZ{len(nfzs) + 1}", cx, cy, rad))
        if not nfzs:
            nfzs.append(NoFlyZone("NFZ1", 92.0, 12.0, 6.0))
        # Reject near-rim ambiguities (|dist_to_center - radius| < 0.5 m, Opus §3.3 Low)
        near_rim = False
        for a in raw_aims:
            ab = np.array(a, float)
            for z in nfzs:
                d_z = _point_to_segment_dist(np.array([z.cx, z.cy], float), origin, ab)
                if abs(d_z - z.radius_m) < DRONE_NFZ_RIM_BUFFER:
                    near_rim = True
                    break
            if near_rim:
                break
        if near_rim:
            continue

        # Place moving hazards strictly inside interior (>= 5 m from boundaries & >= 5 m from drone origin!)
        h_pos_list: list[list[float]] = []
        h_vel_list: list[list[float]] = []
        bad_haz = False
        for h_i in range(n_haz):
            if h_i < k and rng.random() < 0.75:
                aim_t = np.array(raw_aims[h_i], float)
                lv = aim_t - origin
                ll = max(float(np.hypot(*lv)), 1e-6)
                perp = np.array([-lv[1], lv[0]]) / ll
                sign = 1.0 if rng.random() < 0.5 else -1.0
                t_l = float(rng.uniform(0.30, 0.85))
                off = float(rng.uniform(1.5, 16.0))
                pt = origin + t_l * lv + sign * off * perp
                px, py = _r1_drone(float(pt[0])), _r1_drone(float(pt[1]))
            else:
                px = _r1_drone(float(rng.uniform(14.0, consts.area_x - 6.0)))
                py = _r1_drone(float(rng.uniform(6.0, consts.area_y - 6.0)))
            if not (5.0 <= px <= consts.area_x - 5.0 and 5.0 <= py <= consts.area_y - 5.0):
                bad_haz = True
                break
            if math.hypot(px - float(origin[0]), py - float(origin[1])) < DRONE_MIN_HAZARD_DIST:
                bad_haz = True
                break
            vx = _r1_drone(float(rng.uniform(-7.0, 7.0)))
            vy = _r1_drone(float(rng.uniform(-7.0, 7.0)))
            h_pos_list.append([px, py])
            h_vel_list.append([vx, vy])
        if bad_haz:
            continue

        h_perm = [int(i) for i in rng.permutation(n_haz)]
        h_pos = np.array([h_pos_list[i] for i in h_perm], float)
        h_vel = np.array([h_vel_list[i] for i in h_perm], float)
        h_names = [f"O{j}" for j in range(1, n_haz + 1)]
        hazards = kscev.Team.build(h_pos, h_vel, gk=None, consts=consts.to_engine_constants())

        # Identical delivery value distribution for 'final' and 'relay'; includes low safe-haven pads (4, 8)
        # so safest isn't floored above mean(EV) on traps, and moderate crash_loss prevents extreme negative EV outliers.
        perm_d = [int(i) for i in rng.permutation(k)]
        options: list[DroneDropOption] = []
        for idx_d, raw_i in enumerate(perm_d, start=1):
            drop_kind = "final" if rng.random() < 0.50 else "relay"
            val = float(rng.choice([4, 8, 16, 28, 42, 58, 74]))
            loss = float(rng.choice([8, 12, 16, 22]))
            options.append(DroneDropOption(f"D{idx_d}", raw_aims[raw_i], drop_kind, val, loss))

        evals = [evaluate_drone_option(origin, hazards, h_names, nfzs, opt, consts) for opt in options]
        truth = [e.truth for e in evals]
        n_legal = sum(t.obstacle != "rule_block" for t in truth)
        if k == 3 and n_legal < 3:
            continue
        if n_legal < (k - 1):
            continue
        if max(t.ev for t in truth) <= 0.0:
            continue
        gap = ev_gap_share(truth)
        if gap < MIN_EV_GAP:
            continue
        if not engine_answer_is_exact(truth):
            continue
        kind = _classify_drone(truth)
        if kind == "neither":
            continue
        bucket = traps_by_k[k] if kind == "trap" else safes_by_k[k]
        if len(bucket) >= pool_per_k:
            continue
        sk_cur = option_skill([o.ev for o in truth])
        safest_i = int(np.argmax([o.p for o in truth]))
        safest_sk = float(sk_cur[safest_i])
        best_i = best_index(truth)
        legal_idx = [i for i, o in enumerate(truth) if o.obstacle != "rule_block"]
        hv_leg = max(legal_idx, key=lambda i: (truth[i].v, -i))
        hv_leg_sk = float(sk_cur[hv_leg])
        # Light stratification so pools fill fast and give swap polish both negative-safest traps and negative-hv safes
        if kind == "trap":
            if safest_sk > 0.0 and sum(1 for r in bucket if r["_safest_sk"] > 0.0) >= pool_per_k // 2:
                continue
        else:
            if hv_leg_sk > -0.15 and sum(1 for r in bucket if r["_hv_leg_sk"] > -0.15) >= pool_per_k // 2:
                continue
            if best_i == safest_i and sum(1 for r in bucket if r["_best_is_safest"]) >= pool_per_k // 2:
                continue

        prompt = render_drone_prompt(origin, hazards, h_names, nfzs, options, consts)
        target = engine_answer(truth)
        bd = score(target, truth, frozenset(h_names))
        if not (bd.valid and bd.r_arith == 1.0 and bd.r_audit == 1.0 and bd.r_why == 1.0):
            continue
        est = [printed_estimate(o.p, o.v, o.c) for o in truth]
        aud = audit_fields(est)
        row = {
            "id": "",
            "domain": "drone_delivery",
            "kind": kind,
            "audit_verdict": aud.verdict,
            "num_options": len(truth),
            "has_rule_block": any(t.obstacle == "rule_block" for t in truth),
            "best_is_final": options[best_i].drop_kind == "final",
            "gap": gap,
            "system": SYSTEM_PROMPT,
            "prompt": prompt,
            "target": target,
            "truth": [asdict(t) for t in truth],
            "listed_ids": sorted(h_names),
            "_safest_sk": safest_sk,
            "_best_is_safest": best_i == safest_i,
            "_hv_leg_sk": hv_leg_sk,
        }
        bucket.append(row)

    traps = [r for k_v in (3, 4, 5) for r in traps_by_k[k_v]]
    safes = [r for k_v in (3, 4, 5) for r in safes_by_k[k_v]]
    if len(traps) < n_each or len(safes) < n_each:
        raise RuntimeError(f"insufficient M10b candidates: traps={len(traps)}, safes={len(safes)}")
    selected = _select_balanced_drone(traps, safes, n_each, consts)
    order = [int(i) for i in rng.permutation(len(selected))]
    rows = []
    for idx, i in enumerate(order):
        r = {k_r: v_r for k_r, v_r in selected[i].items() if not k_r.startswith("_")}
        r["id"] = f"m10b:{idx:04d}"
        rows.append(r)
    return rows


def write_drone_dataset(
    out_dir: Path,
    *,
    n: int = 100,
    seed: int = 20261210,
    consts: DroneConstants | None = None,
    write_counterfactuals: bool = True,
) -> dict:
    """Generate, cross-verify, gate, and write M10b ``items.jsonl``, ``counterfactual_pairs.jsonl``, and ``manifest.json``."""
    consts = consts or DroneConstants()
    out_dir = Path(out_dir)
    from halo_sport.eval.sealed import refuse_sealed_overwrite  # noqa: PLC0415

    refuse_sealed_overwrite(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = generate_drone_items(n=n, seed=seed, consts=consts)
    errs = [e for r in rows for e in verify_drone_row(r, consts)]
    if errs:
        raise RuntimeError(f"M10b verification failed ({len(errs)} errors): {errs[:5]}")

    audit = drone_shortcut_audit(rows, consts)
    chance_top1 = round(float(np.mean([1.0 / r["num_options"] for r in rows])), 4)
    if n >= 60:
        for rule in (
            "safest",
            "riskiest_legal",
            "highest_v_legal",
            "final_then_clearance",
            "max_clearance_legal",
            "shortest_legal",
            "lowest_loss_legal",
            "first",
            "last",
        ):
            if abs(float(audit[rule]["skill"])) > 0.10:
                raise RuntimeError(f"M10b shortcut gate failed: {rule}={audit[rule]}")
        if float(audit["cv_depth3_tree_probe"]["top1"]) > chance_top1 + 0.12:
            raise RuntimeError(
                f"M10b CV tree probe gate failed: {audit['cv_depth3_tree_probe']} (chance={chance_top1})"
            )

    items_path = out_dir / "items.jsonl"
    items_path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    sha_map = {"items.jsonl": sha256_file(items_path)}

    cf_count = 0
    if write_counterfactuals and n >= 60:
        cf_pairs = generate_drone_counterfactual_pairs(n_pairs=50, seed=seed + 66661, consts=consts)
        cf_errs = [e for p in cf_pairs for e in verify_drone_row(p["a"], consts) + verify_drone_row(p["b"], consts)]
        if cf_errs:
            raise RuntimeError(f"M10b counterfactual verification failed: {cf_errs[:5]}")
        cf_path = out_dir / "counterfactual_pairs.jsonl"
        cf_path.write_text("".join(json.dumps(p, sort_keys=True) + "\n" for p in cf_pairs))
        sha_map["counterfactual_pairs.jsonl"] = sha256_file(cf_path)
        cf_count = len(cf_pairs)

    opt_counts = dict(sorted(Counter(r["num_options"] for r in rows).items()))
    opt_by_kind = {
        str(k): {
            "trap": sum(r["num_options"] == k and r["kind"] == "trap" for r in rows),
            "safe": sum(r["num_options"] == k and r["kind"] == "safe" for r in rows),
        }
        for k in sorted(opt_counts)
    }
    verdict_counts = dict(sorted(Counter(r["audit_verdict"] for r in rows).items()))
    obs_kinds = Counter(
        "rule_block" if t["obstacle"] == "rule_block" else ("clear" if t["obstacle"] == "clear" else "agent")
        for r in rows
        for t in r["truth"]
    )
    manifest = {
        "benchmark": "M10b_drone",
        "generator": "halo_sport/nonsport.py",
        "commit": git_commit_hash(),
        "seed": seed,
        "trap_margin": DRONE_TRAP_MARGIN,
        "counts": {
            "total": len(rows),
            "trap": sum(r["kind"] == "trap" for r in rows),
            "safe": sum(r["kind"] == "safe" for r in rows),
            "audit_verdicts": verdict_counts,
            "best_is_final": sum(r["best_is_final"] for r in rows),
            "option_counts": {str(k): v for k, v in opt_counts.items()},
            "option_counts_by_kind": opt_by_kind,
            "items_with_rule_block": sum(r["has_rule_block"] for r in rows),
            "obstacle_tag_counts": dict(sorted(obs_kinds.items())),
            "counterfactual_pairs": cf_count,
        },
        "invariants": {
            "min_ev_gap_share": round(min(r["gap"] for r in rows), 4),
            "prompt_leaks": sum(len(prompt_leaks(r["prompt"])) for r in rows),
            "verifier_disagreements": len(errs),
            "chance_top1": chance_top1,
            "min_hazard_origin_dist_m": DRONE_MIN_HAZARD_DIST,
            "nfz_rim_buffer_m": DRONE_NFZ_RIM_BUFFER,
        },
        "shortcut_audit": audit,
        "shortcut_notes": (
            "Raw 'riskiest' (argmin P) always selects forbidden 'rule_block' options (P=0, EV=-C) when present; "
            "'riskiest_legal' and NFZ-filtered printed-feature rules (highest_v_legal, final_then_clearance, "
            "max_clearance_legal, shortest_legal, lowest_loss_legal) plus a 5-fold CV depth-3 tree probe are gated."
        ),
        "constants_note": "All DroneConstants kinematics & drift parameters are marked ASSUMPTION (PRD §6.5).",
        "constants": asdict(consts),
        "sha256": sha_map,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point for generating M10a poker and M10b drone eval sets."""
    ap = argparse.ArgumentParser(description="Generate M10 non-sport transfer benchmarks")
    sub = ap.add_subparsers(dest="task", required=True)
    p_poker = sub.add_parser("poker", help="Generate M10a poker pot-odds set")
    p_poker.add_argument("--out", type=Path, required=True)
    p_poker.add_argument("--n", type=int, default=200)
    p_poker.add_argument("--seed", type=int, default=20261208)
    p_poker.add_argument("--dead-cards", action="store_true")
    p_poker.add_argument("--short-deck", action="store_true")
    p_drone = sub.add_parser("drone", help="Generate M10b drone hazard-routing set")
    p_drone.add_argument("--out", type=Path, required=True)
    p_drone.add_argument("--n", type=int, default=100)
    p_drone.add_argument("--seed", type=int, default=20261210)
    args = ap.parse_args(argv)
    if args.task == "poker":
        manifest = write_poker_dataset(
            args.out,
            n=args.n,
            seed=args.seed,
            dead_cards=args.dead_cards,
            short_deck=args.short_deck,
        )
    else:
        manifest = write_drone_dataset(args.out, n=args.n, seed=args.seed)
    sys.stdout.write(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
