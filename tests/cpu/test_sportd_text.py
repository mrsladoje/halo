"""SportD -> our text layout: option mapping on 3 hand-checked decisions (Task 1C).

The expected numbers were read by hand from SportD's CSV files: men's ``stimuli/.../*_player_map.csv`` and
``eval/ground_truth.csv``, women's ``data/processed/actions_women.csv`` receiver points. Skipped when the SportD
data is not on this machine (it is never stored in the repository, PRD §6.5).
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from halo_sport import sportd_text as st
from halo_sport.sportd_pilot import parse

REPO = Path("/Users/admin/Projects/white/data/sportd/repo")
SB_DIR = Path("/Users/admin/Projects/white/data/sportd/statsbomb")

pytestmark = pytest.mark.skipif(not (REPO / "eval" / "ground_truth.csv").exists(), reason="SportD data not on disk")


def _options(prompt: str) -> dict[int, tuple[str, str, str, str]]:
    """Option rows of the compact layout: id -> (target, aim_x, aim_y, type)."""
    rows = prompt.split("OPTIONS\n", 1)[1].splitlines()[1:]
    out = {}
    for r in rows:
        if m := re.match(r"^(\d+) (\S+) (\S+) (\S+) (\S+) \S+$", r):
            out[int(m[1])] = (m[2], m[3], m[4], m[5])
    return out


def _player(prompt: str, pid: str) -> tuple[str, str]:
    m = re.search(rf"^{pid} - (\S+) (\S+) ", prompt, re.MULTILINE)
    assert m, pid
    return m[1], m[2]


def test_men_left_to_right():
    """ARG-CRO 24:35 Fernandez: map D = (83, 31), G = (89, 38); actor (81.4, 36.7); 7 passes + SHOOT."""
    uid = "ARG_CRO_GAME__024m35_Argentina_Fernandez"
    dec = st.load_decisions(REPO, [uid])[uid]
    assert dec.actor == (81.4, 36.7)
    prompt, id_map = st.render(dec, seed=0)
    assert sorted(id_map.values()) == ["A", "B", "C", "D", "E", "F", "G", "SHOOT"]
    assert "YOU 81.4 36.7 ? ?" in prompt
    opts = _options(prompt)
    by_action = {a: opts[k] for k, a in id_map.items()}
    assert by_action["D"][1:] == ("83.0", "31.0", "ground")
    assert by_action["G"][1:] == ("89.0", "38.0", "ground")
    assert by_action["SHOOT"] == ("goal", "-", "-", "shot:placed")
    assert _player(prompt, by_action["D"][0]) == ("83.0", "31.0")  # the target ID is the listed teammate
    assert len(re.findall(r"^O\d+ ", prompt, re.MULTILINE)) == 11  # map letters H..R


def test_men_right_to_left_is_turned():
    """ARG-CRO 37:21 Modric attacks right to left: actor (37.1, 22.2) -> (67.9, 45.8); map I = (42, 20) -> (63, 48);
    map A = (10, 37) -> (95, 31)."""
    uid = "ARG_CRO_GAME__037m21_Croatia_Modrić"
    dec = st.load_decisions(REPO, [uid])[uid]
    prompt, id_map = st.render(dec, seed=3)
    assert "YOU 67.9 45.8 ? ?" in prompt
    by_action = {a: _options(prompt)[k] for k, a in id_map.items()}
    assert by_action["I"][1:3] == ("63.0", "48.0")
    assert by_action["A"][1:3] == ("95.0", "31.0")
    assert by_action["A"][3] == "lofted:long"  # 30.9 m from the actor, beyond the 25 m ground limit


@pytest.mark.skipif(not (SB_DIR / "three-sixty").exists(), reason="StatsBomb 360 files not fetched")
def test_women_from_statsbomb_360():
    """COL-KOR 19:26 Cataño: SportD receivers A = (84.4, 22.1), D = (91.0, 48.0); actor (91.9, 41.3)."""
    uid = "COL_KOR_GAME__019m26_Colombia_Cataño"
    dec = st.load_decisions(REPO, [uid], SB_DIR)[uid]
    assert dec.gender == "women"
    prompt, id_map = st.render(dec, seed=1)
    assert "YOU 91.9 41.3 ? ?" in prompt
    by_action = {a: _options(prompt)[k] for k, a in id_map.items()}
    assert sorted(by_action) == ["A", "B", "C", "D", "E", "F", "SHOOT"]
    assert by_action["A"][1:3] == ("84.4", "22.1")
    assert by_action["D"][1:3] == ("91.0", "48.0")
    assert dec.truth["SHOOT"].is_a_star and dec.truth["SHOOT"].ev == pytest.approx(0.0996)


def test_ball_type_limit():
    assert st.ball_type(25.0) == "ground"
    assert st.ball_type(25.1) == "lofted:long"


def test_parse_reply():
    ok = "1 p=0.80 v=0.05 c=0.01\n2 p=0.30 v=0.20 c=0.02\nchoice 2"
    assert parse(ok, 2) == {"est": {1: (0.8, 0.05, 0.01), 2: (0.3, 0.2, 0.02)}, "choice": 2}
    assert parse("```\n" + ok + "\n```", 2) is not None
    assert parse(ok, 3) is None  # an option is missing
    assert parse(ok.replace("choice 2", "choice 5"), 2) is None
    assert parse(ok.replace("p=0.30", "p=1.30"), 2) is None
