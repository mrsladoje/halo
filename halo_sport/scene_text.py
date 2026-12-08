"""Lossless parsing of a decision prompt back into the objects ``decision.render_layout`` draws it from, and the
symmetry-equivariant re-render of a stored row (PRD §6.4 Stage 1 augmentation).

``parse_layout(prompt)`` reads every printed field (positions, velocities, ``pos_err``, ``vel_err``, ``age_s``, the
goalkeeper role, the view direction, the offside rule, the option table) in any of the three layouts. In ``summary``,
a FOCUS player has ``pos_err = vel_err = age_s = 0`` and a PERIPHERAL player ``age_s = 0`` (the layout prints only
the non-zero columns). Re-rendering the parsed scene in its own layout gives back the prompt byte for byte
(``compact`` and ``summary``; ``reordered`` draws its column order from an rng, so it is checked through the parse).

``permuted_row(row, layout, rng)`` renames the teammates ``T1..Tm`` and the opponents ``O1..On`` with fresh random
permutations, shuffles the option order, and renders the scene in ``layout``. The answer key moves with it: the truth
is reordered, every agent ID in ``target`` and ``obstacle`` is renamed, ``listed_ids`` are renamed, and the target is
re-rendered with ``reward.engine_answer``. Nothing physical changes: positions, speeds, options and their true
``P V C EV`` and tags are the same, so the decision is the same decision under a new naming.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from halo_sport.decision import (
    ATTACKERS,
    DEFENDERS,
    NO_OFFSIDE_LINE,
    SPORT_LINE,
    Perception,
    PromptOption,
    SeenPlayer,
    render_layout,
)
from halo_sport.reward import OptionTruth, engine_answer

_ID = re.compile(r"\b([TO])(\d+)\b")
_VIEW = re.compile(r"^You have the ball and pass or shoot now\. View direction (-?\d+) deg\.$")
_ZONES = {"FOCUS (exact)": "FOCUS", "PERIPHERAL": "PERIPHERAL", "REMEMBERED": "REMEMBERED"}


@dataclass(frozen=True)
class ParsedScene:
    perception: Perception
    options: list[PromptOption]
    ids: dict[str, SeenPlayer]
    layout: str
    offside: bool


def _f(text: str) -> float:
    return 0.0 if text == "?" else float(text)


def _player(name: str, gk: bool, f: dict[str, str], index: int) -> SeenPlayer:
    team = ATTACKERS if name.startswith("T") else DEFENDERS
    return SeenPlayer(team, index, gk, _f(f["x"]), _f(f["y"]), _f(f.get("vx", "0")), _f(f.get("vy", "0")),
                      _f(f.get("pos_err", "0")), _f(f.get("vel_err", "0")), _f(f.get("age_s", "0")))  # fmt: skip


def _option(f: dict[str, str]) -> PromptOption:
    if f.get("aim") is not None:
        aim = None if f["aim"] == "-" else tuple(float(x) for x in f["aim"].split(","))
    else:
        aim = None if f["aim_x"] == "-" else (float(f["aim_x"]), float(f["aim_y"]))
    return PromptOption(f["target"], aim, f["type"])


def _id_key(name: str) -> tuple[int, int]:
    return (0 if name[0] == "T" else 1, int(name[1:]))


def parse_layout(prompt: str) -> ParsedScene:
    """The scene a prompt shows, read from every printed field; raises ``ValueError`` on a prompt it cannot read."""
    lines = prompt.split("\n")
    if lines[0] not in (SPORT_LINE, NO_OFFSIDE_LINE) or lines[-1] != "Choose the best option.":
        raise ValueError("not a decision prompt")
    offside = lines[0] == SPORT_LINE
    view = _VIEW.match(lines[2])
    you_f = lines[3].split(" ")
    if view is None or you_f[0] != "YOU":
        raise ValueError("no view or YOU line")
    hidden = you_f[3] == "?"
    you = SeenPlayer(ATTACKERS, 0, you_f[-1] == "GK", float(you_f[1]), float(you_f[2]), _f(you_f[3]), _f(you_f[4]),
                     0.0, 0.0, 0.0)  # fmt: skip
    at = lines.index("OPTIONS")
    players: dict[str, SeenPlayer] = {}
    body = lines[4:at]
    if body and body[0] in _ZONES:
        layout = "summary"
        for line in body:
            if line in _ZONES:
                continue
            tok = line.split(" ")
            gk = len(tok) > 1 and tok[1] == "GK"
            f = dict(t.split("=", 1) for t in tok[(2 if gk else 1) :])
            players[tok[0]] = _player(tok[0], gk, f, len(players))
        options = []
        for line in lines[at + 1 : -1]:
            tok = line.split(" ")
            options.append(_option(dict(t.split("=", 1) for t in tok[1:])))
    else:
        cols: list[str] = []
        titles: list[str] = []
        for line in body:
            if line in ("TEAMMATES", "OPPONENTS"):
                titles.append(line)
                continue
            tok = line.split(" ")
            if tok[0] == "id":
                cols = tok[1:]
                continue
            f = dict(zip(cols, tok[1:], strict=True))
            players[tok[0]] = _player(tok[0], f["role"] == "GK", f, len(players))
        ocols = lines[at + 1].split(" ")[1:]
        options = [_option(dict(zip(ocols, line.split(" ")[1:], strict=True))) for line in lines[at + 2 : -1]]
        canonical = cols == ["role", "x", "y", "vx", "vy", "pos_err", "vel_err", "age_s"] and ocols == [
            "target", "aim_x", "aim_y", "type", "dist_m"] and titles == ["TEAMMATES", "OPPONENTS"]  # fmt: skip
        layout = "compact" if canonical else "reordered"
    ids = {name: players[name] for name in sorted(players, key=_id_key)}
    perception = Perception(you, tuple(ids.values()), float(view.group(1)), hidden)
    return ParsedScene(perception, options, ids, layout, offside)


def render_scene(scene: ParsedScene, layout: str | None = None, rng: np.random.Generator | None = None) -> str:
    return render_layout(scene.perception, scene.options, scene.ids, layout or scene.layout, scene.offside, rng)


def _rename(text: str, mapping: dict[str, str]) -> str:
    return _ID.sub(lambda m: mapping.get(m.group(0), m.group(0)), text)


def permuted_row(row: dict, layout: str, rng: np.random.Generator) -> dict:
    """``row`` (a corpus or SFT football row with ``prompt``, ``truth``, ``listed_ids``) under fresh random agent IDs
    and option order, rendered in ``layout``; the answer key and target follow (module docstring)."""
    scene = parse_layout(row["prompt"])
    mates = [n for n in scene.ids if n.startswith("T")]
    opps = [n for n in scene.ids if n.startswith("O")]
    mapping = {old: f"T{k}" for k, old in zip(rng.permutation(len(mates)) + 1, mates, strict=True)}
    mapping |= {old: f"O{k}" for k, old in zip(rng.permutation(len(opps)) + 1, opps, strict=True)}
    ids = {mapping[n]: p for n, p in scene.ids.items()}
    ids = {n: ids[n] for n in sorted(ids, key=_id_key)}
    order = rng.permutation(len(scene.options))
    options = [PromptOption(_rename(scene.options[i].target, mapping), scene.options[i].aim, scene.options[i].ball_type)
               for i in order]  # fmt: skip
    truth = []
    for i in order:
        t = dict(row["truth"][i])
        t["target"] = _rename(t["target"], mapping)
        t["obstacle"] = _rename(t["obstacle"], mapping)
        truth.append(t)
    new_scene = ParsedScene(Perception(scene.perception.you, tuple(ids.values()), scene.perception.view_deg,
                                       scene.perception.speeds_hidden), options, ids, layout, scene.offside)  # fmt: skip
    prompt = render_scene(new_scene, layout, rng)
    target = engine_answer([OptionTruth(**t) for t in truth])
    listed = sorted(mapping[n] for n in row["listed_ids"])
    return {**row, "prompt": prompt, "layout": layout, "truth": truth, "listed_ids": listed, "target": target,
            "option_order": [int(i) for i in order], "id_map": mapping}  # fmt: skip
