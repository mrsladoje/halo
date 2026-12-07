"""SportD decisions in our text layout (PRD §6.5, Task 1C conflation pilot).

SportD (arXiv 2607.14616) gives, per decision, the camera-visible players and per-option truth: ``p_succ``,
``v_plus`` (value if the action works), ``v_minus`` (value lost if it fails) and ``ev``. This module turns one
decision into our prompt layout (``decision.render_layout``) with the hidden-speed convention (SportD has no
speeds, so every speed is ``?``) and maps our option IDs back to SportD action letters.

Positions: men's from ``stimuli/<game>/<stratum>/<stem>_player_map.csv``; women's from the StatsBomb open-data 360
freeze frame of the decision's ``event_uuid`` (the source SportD used). SportD coordinates are 105 x 68 m in a
fixed pitch frame; a ``right_to_left`` decision is turned 180 degrees so the attack runs left to right, as in our
layout. The SportD repository is third-party data: this module only reads its CSV files and never runs its code.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from halo_sport.decision import ATTACKERS, DEFENDERS, Perception, PromptOption, SeenPlayer, render_layout

PITCH_X, PITCH_Y = 105.0, 68.0
SB_X, SB_Y = 120.0, 80.0
GROUND_MAX_M = 25.0  # PRD §6.5 DEFAULT: ground pass up to 25 m, long lofted ball beyond
SHOOT = "SHOOT"
GENDERS = ("men", "women")


@dataclass(frozen=True)
class OptionTruth:
    """SportD truth of one action: ``v_plus``/``v_minus`` are ``None`` for a shot (SportD prices it by xG)."""

    action: str
    is_shot: bool
    p_succ: float
    v_plus: float | None
    v_minus: float | None
    ev: float  # the options-table EV, which SportD's skill formula uses
    is_a_star: bool


@dataclass(frozen=True)
class SportdDecision:
    uid: str
    gender: str
    stratum: str
    attack_dir: str
    actor: tuple[float, float]  # left-to-right frame
    mates: dict[str, tuple[float, float]]  # SportD letter -> position, left-to-right frame
    opponents: tuple[tuple[float, float], ...]
    truth: dict[str, OptionTruth]  # SportD action (letter or SHOOT) -> truth
    human: str


def to_left_to_right(x: float, y: float, attack_dir: str) -> tuple[float, float]:
    """SportD fixed-frame point -> our frame (attack towards x = 105). A 180-degree turn keeps left and right."""
    if attack_dir == "left_to_right":
        return float(x), float(y)
    if attack_dir == "right_to_left":
        return PITCH_X - float(x), PITCH_Y - float(y)
    raise ValueError(f"unknown attack_dir {attack_dir!r}")


def sb_to_pitch(x: float, y: float) -> tuple[float, float]:
    """StatsBomb 120 x 80 (y top to bottom, acting team attacks right) -> 105 x 68 (y bottom to top)."""
    return x / SB_X * PITCH_X, (SB_Y - y) / SB_Y * PITCH_Y


# ---------------------------------------------------------------- SportD tables


def _rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def load_tables(repo: Path, gender: str) -> tuple[dict[str, dict], dict[str, dict[str, OptionTruth]]]:
    """``(ground-truth row per uid, truth per uid and action)`` for one gender."""
    pre = "" if gender == "men" else "women_"
    gt = {r["uid"]: r for r in _rows(repo / "eval" / f"{pre}ground_truth.csv")}
    acts: dict[str, dict[str, dict]] = {}
    for r in _rows(repo / "data" / "processed" / f"actions_{gender}.csv"):
        acts.setdefault(r["event_id"], {})[r["action_letter"]] = r
    truth: dict[str, dict[str, OptionTruth]] = {}
    for r in _rows(repo / "eval" / f"{pre}options.csv"):
        a = acts.get(r["uid"], {}).get(r["action"])
        if a is None:
            continue
        shot = r["type"] == "shot"
        truth.setdefault(r["uid"], {})[r["action"]] = OptionTruth(
            action=r["action"], is_shot=shot, p_succ=float(a["p_succ"]),
            v_plus=None if shot or a["v_plus"] == "" else float(a["v_plus"]),
            v_minus=None if shot or a["v_minus"] == "" else float(a["v_minus"]),
            ev=float(r["ev"]), is_a_star=r["is_a_star"] == "True",
        )  # fmt: skip
    return gt, truth


def receivers(repo: Path, gender: str) -> dict[str, dict[str, tuple[float, float]]]:
    """Receiver point of every pass option, SportD fixed frame."""
    out: dict[str, dict[str, tuple[float, float]]] = {}
    for r in _rows(repo / "data" / "processed" / f"actions_{gender}.csv"):
        if r["action_type"] == "pass" and r["receiver_x"]:
            out.setdefault(r["event_id"], {})[r["action_letter"]] = (float(r["receiver_x"]), float(r["receiver_y"]))
    return out


# ---------------------------------------------------------------- positions


def men_positions(repo: Path, gt_row: dict) -> tuple[dict[str, tuple[float, float]], list[tuple[float, float]]]:
    """Teammates by letter and opponents from the SportD player map (fixed frame, metres)."""
    path = repo / "stimuli" / gt_row["game"] / gt_row["stratum"] / f"{gt_row['stem']}_player_map.csv"
    mates, opps = {}, []
    for r in _rows(path):
        xy = (float(r["x"]), float(r["y"]))
        if r["team"] == "T":
            mates[r["letter"]] = xy
        else:
            opps.append(xy)
    return mates, opps


# FIFA codes of the 2023 Women's World Cup teams -> StatsBomb team name (without " Women's").
WWC2023_TEAMS = {
    "ARG": "Argentina", "AUS": "Australia", "BRA": "Brazil", "CAN": "Canada", "CHN": "China PR", "COL": "Colombia",
    "CRC": "Costa Rica", "DEN": "Denmark", "ENG": "England", "ESP": "Spain", "FRA": "France", "GER": "Germany",
    "HAI": "Haiti", "IRL": "Republic of Ireland", "ITA": "Italy", "JAM": "Jamaica", "JPN": "Japan",
    "KOR": "Korea Republic", "MAR": "Morocco", "NED": "Netherlands", "NGA": "Nigeria", "NOR": "Norway",
    "NZL": "New Zealand", "PAN": "Panama", "PHI": "Philippines", "POR": "Portugal", "RSA": "South Africa",
    "SUI": "Switzerland", "SWE": "Sweden", "USA": "United States", "VIE": "Vietnam", "ZAM": "Zambia",
}  # fmt: skip


def women_match_ids(gt_rows: list[dict], matches: list[dict]) -> dict[str, int]:
    """SportD game code (``ARG_RSA_GAME``) -> StatsBomb match id, by the two teams' FIFA codes."""

    def name(m: dict, side: str) -> str:
        return m[side][f"{side}_name"].removesuffix(" Women's").removesuffix(" W")

    by_pair = {frozenset((name(m, "home_team"), name(m, "away_team"))): m["match_id"] for m in matches}
    out = {}
    for game in sorted({r["game"] for r in gt_rows}):
        a, b = game.split("_")[:2]
        out[game] = by_pair[frozenset((WWC2023_TEAMS[a], WWC2023_TEAMS[b]))]
    return out


def women_positions(frame: dict, gt_row: dict, recv: dict[str, tuple[float, float]], tol_m: float = 2.0
                    ) -> tuple[dict[str, tuple[float, float]], list[tuple[float, float]]]:  # fmt: skip
    """Teammates by SportD letter and opponents from one StatsBomb 360 frame, in the SportD fixed frame.

    Each teammate is matched to the SportD receiver point of its letter. The frame's orientation (as given, or
    turned 180 degrees) is the one whose teammates match the receivers; the match must be within ``tol_m``."""
    ff = frame["freeze_frame"]
    best = None
    for turn in (False, True):
        pts = []
        for p in ff:
            x, y = sb_to_pitch(*p["location"][:2])
            if turn:
                x, y = PITCH_X - x, PITCH_Y - y
            pts.append((p, (x, y)))
        mates_xy = [xy for p, xy in pts if p.get("teammate") and not p.get("actor")]
        if len(mates_xy) < len(recv):
            continue
        letters, err = {}, 0.0
        free = list(range(len(mates_xy)))
        for letter, r in sorted(recv.items()):
            k = min(free, key=lambda i: math.dist(mates_xy[i], r))
            err = max(err, math.dist(mates_xy[k], r))
            letters[letter] = k
            free.remove(k)
        if best is None or err < best[0]:
            opps = [xy for p, xy in pts if not p.get("teammate")]
            best = (err, {lt: mates_xy[k] for lt, k in letters.items()}, opps,
                    [mates_xy[i] for i in free])  # fmt: skip
    if best is None or best[0] > tol_m:
        raise ValueError(f"{gt_row['uid']}: 360 teammates do not match the SportD receivers (err {best and best[0]})")
    _, mates, opps, unmatched = best
    for k, xy in enumerate(unmatched):  # a visible teammate with no SportD option is still listed
        mates[f"_x{k}"] = xy
    return mates, opps


# ---------------------------------------------------------------- decisions


def build_decision(gt_row: dict, truth: dict[str, OptionTruth], mates: dict[str, tuple[float, float]],
                   opps: list[tuple[float, float]], gender: str) -> SportdDecision:  # fmt: skip
    d = gt_row["attack_dir"]
    missing = [a for a in truth if a != SHOOT and a not in mates]
    if missing:
        raise ValueError(f"{gt_row['uid']}: options {missing} have no teammate position")
    return SportdDecision(
        uid=gt_row["uid"], gender=gender, stratum=gt_row["stratum"], attack_dir=d,
        actor=to_left_to_right(float(gt_row["actor_x"]), float(gt_row["actor_y"]), d),
        mates={k: to_left_to_right(*xy, d) for k, xy in mates.items()},
        opponents=tuple(to_left_to_right(*xy, d) for xy in opps),
        truth=truth, human=gt_row["human_letter"],
    )  # fmt: skip


def _seen(team: str, index: int, xy: tuple[float, float]) -> SeenPlayer:
    return SeenPlayer(team=team, index=index, is_gk=False, x=round(xy[0], 1), y=round(xy[1], 1), vx=0.0, vy=0.0,
                      pos_err=0.0, vel_err=0.0, age_s=0.0)  # fmt: skip


def ball_type(dist_m: float) -> str:
    return "ground" if dist_m <= GROUND_MAX_M else "lofted:long"


def render(dec: SportdDecision, seed: int) -> tuple[str, dict[int, str]]:
    """``(compact-layout prompt, our option id -> SportD action)``.

    Every listed player is exact (SportD gives camera positions, no error columns), every speed is ``?`` and the
    view direction is 0 deg (no head direction in SportD; our convention for a passer with no known view). Player
    IDs and the option order are shuffled with ``seed`` so neither carries SportD's letter order."""
    rng = np.random.default_rng(seed)
    you = _seen(ATTACKERS, 0, dec.actor)
    letters = sorted(dec.mates)
    mates = [_seen(ATTACKERS, k + 1, dec.mates[lt]) for k, lt in enumerate(letters)]
    opps = [_seen(DEFENDERS, k, xy) for k, xy in enumerate(dec.opponents)]
    perception = Perception(you=you, players=tuple(mates + opps), view_deg=0.0, speeds_hidden=True)
    ids: dict[str, SeenPlayer] = {}
    for _team, prefix, members in ((ATTACKERS, "T", mates), (DEFENDERS, "O", opps)):
        for k, m in enumerate(rng.permutation(len(members)), start=1):
            ids[f"{prefix}{k}"] = members[m]
    name_of_letter = {letters[m.index - 1]: n for n, m in ids.items() if n.startswith("T")}
    actions = sorted(dec.truth)
    order = [actions[i] for i in rng.permutation(len(actions))]
    options, id_map = [], {}
    for k, a in enumerate(order, start=1):
        if a == SHOOT:
            options.append(PromptOption("goal", None, "shot:placed"))
        else:
            m = ids[name_of_letter[a]]
            options.append(
                PromptOption(name_of_letter[a], (m.x, m.y), ball_type(math.hypot(m.x - you.x, m.y - you.y)))
            )
        id_map[k] = a
    return render_layout(perception, options, ids, layout="compact", offside=True), id_map


def load_decisions(repo: Path, uids: list[str], statsbomb_dir: Path | None = None) -> dict[str, SportdDecision]:
    """The named decisions of both genders; women's need the StatsBomb 360 files under ``statsbomb_dir``."""
    out: dict[str, SportdDecision] = {}
    for gender in GENDERS:
        gt, truth = load_tables(repo, gender)
        want = [u for u in uids if u in gt]
        if not want:
            continue
        if gender == "men":
            for u in want:
                mates, opps = men_positions(repo, gt[u])
                out[u] = build_decision(gt[u], truth[u], mates, opps, gender)
            continue
        if statsbomb_dir is None:
            raise ValueError("women's decisions need statsbomb_dir")
        matches = json.loads((statsbomb_dir / "matches_72_107.json").read_text())
        game_ids = women_match_ids(list(gt.values()), matches)
        recv = receivers(repo, gender)
        frames: dict[int, dict[str, dict]] = {}
        for u in want:
            mid = game_ids[gt[u]["game"]]
            if mid not in frames:
                raw = json.loads((statsbomb_dir / "three-sixty" / f"{mid}.json").read_text())
                frames[mid] = {f["event_uuid"]: f for f in raw}
            mates, opps = women_positions(frames[mid][gt[u]["event_uuid"]], gt[u], recv.get(u, {}))
            out[u] = build_decision(gt[u], truth[u], mates, opps, gender)
    return out
