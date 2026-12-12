"""SportD -> our text layout: option mapping, turning and 360 matching on 3 synthetic decisions (Task 1C).

The fixture writes a tiny SportD checkout and StatsBomb 360 files with the real file layout and column names, but
every uid, position and value is invented, so the test needs no SportD or StatsBomb data and runs everywhere.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import pytest

from halo_sport import sportd_text as st
from halo_sport.sportd_pilot import parse

MEN_LR = "AAA_BBB_GAME__010m00_Alpha_One"  # attacks left to right
MEN_RL = "AAA_BBB_GAME__020m00_Beta_Two"  # attacks right to left
WOMEN = "COL_KOR_GAME__030m00_Colombia_Three"  # positions from a 360 frame

GT_COLS = ["uid", "game", "stratum", "stem", "event_uuid", "attack_dir", "actor_x", "actor_y", "human_letter"]
ACT_COLS = ["event_id", "action_letter", "action_type", "p_succ", "v_plus", "v_minus", "receiver_x", "receiver_y"]
OPT_COLS = ["uid", "action", "type", "ev", "is_a_star"]

# Men, left to right: teammates A-G, 11 opponents; actor (80, 34).
MEN_LR_MATES = {"A": (60.0, 20.0), "B": (65.0, 50.0), "C": (70.0, 30.0), "D": (85.0, 28.0), "E": (75.0, 45.0),
                "F": (90.0, 50.0), "G": (92.0, 40.0)}  # fmt: skip
MEN_LR_OPPS = [(70.0 + 2 * k, 10.0 + 4 * k) for k in range(11)]
# Men, right to left: actor (40, 20) -> (65, 48); I (45, 18) -> (60, 50); A (12, 36) -> (93, 32), 32.2 m away.
MEN_RL_MATES = {"A": (12.0, 36.0), "B": (30.0, 30.0), "I": (45.0, 18.0)}
MEN_RL_OPPS = [(35.0, 25.0), (20.0, 40.0)]
# Women: StatsBomb 360 teammates (120 x 80) -> pitch (105 x 68). The frame is stored turned by 180 degrees, so
# the loader has to find the orientation whose teammates match the SportD receiver points.
WOMEN_SB_MATES = {"A": (96, 60), "B": (88, 40), "C": (80, 20), "D": (104, 20), "E": (112, 50), "F": (96, 30)}
WOMEN_PITCH = {"A": (84.0, 17.0), "B": (77.0, 34.0), "C": (70.0, 51.0), "D": (91.0, 51.0), "E": (98.0, 25.5),
               "F": (84.0, 42.5)}  # fmt: skip
WOMEN_SB_EXTRA_MATE = (60, 40)  # a visible teammate with no SportD option
WOMEN_SB_OPPS = [(100, 36), (108, 44), (92, 24)]
WOMEN_SB_ACTOR = (104, 30)  # -> (91.0, 42.5)


def _write(path: Path, cols: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def _pass(uid: str, letter: str, xy: tuple[float, float]) -> dict:
    return {"event_id": uid, "action_letter": letter, "action_type": "pass", "p_succ": 0.8, "v_plus": 0.02,
            "v_minus": 0.01, "receiver_x": xy[0], "receiver_y": xy[1]}  # fmt: skip


def _shot(uid: str) -> dict:
    return {"event_id": uid, "action_letter": st.SHOOT, "action_type": "shot", "p_succ": 0.1, "v_plus": "",
            "v_minus": "", "receiver_x": "", "receiver_y": ""}  # fmt: skip


def _options(uid: str, letters: list[str], star: str, star_ev: float) -> list[dict]:
    return [{"uid": uid, "action": a, "type": "shot" if a == st.SHOOT else "pass",
             "ev": star_ev if a == star else 0.01, "is_a_star": str(a == star)} for a in letters]  # fmt: skip


@pytest.fixture(scope="module")
def sportd(tmp_path_factory) -> tuple[Path, Path]:
    """``(SportD checkout, StatsBomb dir)`` with the three synthetic decisions."""
    root = tmp_path_factory.mktemp("sportd")
    repo, sb = root / "repo", root / "statsbomb"
    men_gt = [
        {"uid": MEN_LR, "game": "AAA_BBB_GAME", "stratum": "easy", "stem": "lr", "event_uuid": "", "attack_dir":
         "left_to_right", "actor_x": 80.0, "actor_y": 34.0, "human_letter": "C"},
        {"uid": MEN_RL, "game": "AAA_BBB_GAME", "stratum": "hard", "stem": "rl", "event_uuid": "", "attack_dir":
         "right_to_left", "actor_x": 40.0, "actor_y": 20.0, "human_letter": "B"},
    ]  # fmt: skip
    _write(repo / "eval" / "ground_truth.csv", GT_COLS, men_gt)
    men_acts = [_pass(MEN_LR, lt, xy) for lt, xy in MEN_LR_MATES.items()] + [_shot(MEN_LR)]
    men_acts += [_pass(MEN_RL, lt, xy) for lt, xy in MEN_RL_MATES.items()] + [_shot(MEN_RL)]
    _write(repo / "data" / "processed" / "actions_men.csv", ACT_COLS, men_acts)
    _write(repo / "eval" / "options.csv", OPT_COLS,
           _options(MEN_LR, [*MEN_LR_MATES, st.SHOOT], "D", 0.05)
           + _options(MEN_RL, [*MEN_RL_MATES, st.SHOOT], "I", 0.04))  # fmt: skip
    for stratum, stem, mates, opps in (("easy", "lr", MEN_LR_MATES, MEN_LR_OPPS),
                                       ("hard", "rl", MEN_RL_MATES, MEN_RL_OPPS)):  # fmt: skip
        letters = "HIJKLMNOPQR" if stem == "lr" else "XY"
        rows = [{"team": "T", "letter": lt, "x": x, "y": y} for lt, (x, y) in mates.items()]
        rows += [{"team": "O", "letter": letters[k], "x": x, "y": y} for k, (x, y) in enumerate(opps)]
        _write(repo / "stimuli" / "AAA_BBB_GAME" / stratum / f"{stem}_player_map.csv", ["team", "letter", "x", "y"],
               rows)  # fmt: skip

    women_gt = [{"uid": WOMEN, "game": "COL_KOR_GAME", "stratum": "medium", "stem": "w", "event_uuid": "ev-1",
                 "attack_dir": "left_to_right", "actor_x": 91.0, "actor_y": 42.5, "human_letter": "A"}]  # fmt: skip
    _write(repo / "eval" / "women_ground_truth.csv", GT_COLS, women_gt)
    # receiver points 0.5 m off the 360 positions (within the 2 m match tolerance)
    women_acts = [_pass(WOMEN, lt, (x + 0.5, y - 0.5)) for lt, (x, y) in WOMEN_PITCH.items()] + [_shot(WOMEN)]
    _write(repo / "data" / "processed" / "actions_women.csv", ACT_COLS, women_acts)
    _write(repo / "eval" / "women_options.csv", OPT_COLS, _options(WOMEN, [*WOMEN_PITCH, st.SHOOT], st.SHOOT, 0.125))

    def turned(xy):
        return [120 - xy[0], 80 - xy[1]]

    frame = [{"location": turned(WOMEN_SB_ACTOR), "teammate": True, "actor": True}]
    frame += [{"location": turned(xy), "teammate": True, "actor": False}
              for xy in [*WOMEN_SB_MATES.values(), WOMEN_SB_EXTRA_MATE]]  # fmt: skip
    frame += [{"location": turned(xy), "teammate": False, "actor": False} for xy in WOMEN_SB_OPPS]
    (sb / "three-sixty").mkdir(parents=True)
    (sb / "three-sixty" / "1.json").write_text(json.dumps([{"event_uuid": "ev-1", "freeze_frame": frame}]))
    (sb / "matches_72_107.json").write_text(json.dumps([
        {"match_id": 1, "home_team": {"home_team_name": "Colombia Women's"},
         "away_team": {"away_team_name": "Korea Republic Women's"}},
    ]))  # fmt: skip
    return repo, sb


def _options_of(prompt: str) -> dict[int, tuple[str, str, str, str]]:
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


def test_men_left_to_right(sportd):
    repo, _ = sportd
    dec = st.load_decisions(repo, [MEN_LR])[MEN_LR]
    assert dec.actor == (80.0, 34.0)
    prompt, id_map = st.render(dec, seed=0)
    assert sorted(id_map.values()) == ["A", "B", "C", "D", "E", "F", "G", "SHOOT"]
    assert "YOU 80.0 34.0 ? ?" in prompt
    by_action = {a: _options_of(prompt)[k] for k, a in id_map.items()}
    assert by_action["D"][1:] == ("85.0", "28.0", "ground")
    assert by_action["G"][1:] == ("92.0", "40.0", "ground")
    assert by_action["SHOOT"] == ("goal", "-", "-", "shot:placed")
    assert _player(prompt, by_action["D"][0]) == ("85.0", "28.0")  # the target ID is the listed teammate
    assert len(re.findall(r"^O\d+ ", prompt, re.MULTILINE)) == 11  # every opponent of the map is listed


def test_men_right_to_left_is_turned(sportd):
    repo, _ = sportd
    dec = st.load_decisions(repo, [MEN_RL])[MEN_RL]
    prompt, id_map = st.render(dec, seed=3)
    assert "YOU 65.0 48.0 ? ?" in prompt
    by_action = {a: _options_of(prompt)[k] for k, a in id_map.items()}
    assert by_action["I"][1:3] == ("60.0", "50.0")
    assert by_action["A"][1:3] == ("93.0", "32.0")
    assert by_action["A"][3] == "lofted:long"  # 32.2 m from the actor, beyond the 25 m ground limit
    assert by_action["B"][3] == "ground"


def test_women_from_statsbomb_360(sportd):
    repo, sb = sportd
    dec = st.load_decisions(repo, [WOMEN], sb)[WOMEN]
    assert dec.gender == "women"
    prompt, id_map = st.render(dec, seed=1)
    assert "YOU 91.0 42.5 ? ?" in prompt
    by_action = {a: _options_of(prompt)[k] for k, a in id_map.items()}
    assert sorted(by_action) == ["A", "B", "C", "D", "E", "F", "SHOOT"]
    assert by_action["A"][1:3] == ("84.0", "17.0")
    assert by_action["D"][1:3] == ("91.0", "51.0")
    assert len(re.findall(r"^T\d+ ", prompt, re.MULTILINE)) == 7  # the teammate with no option is still listed
    assert dec.truth["SHOOT"].is_a_star and dec.truth["SHOOT"].ev == pytest.approx(0.125)


def test_women_360_mismatch_fails_loud(sportd):
    _, sb = sportd
    recv = {"A": (10.0, 10.0)}  # no teammate within 2 m in either orientation
    frame = json.loads((sb / "three-sixty" / "1.json").read_text())[0]
    with pytest.raises(ValueError, match="do not match"):
        st.women_positions(frame, {"uid": WOMEN}, recv)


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

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
