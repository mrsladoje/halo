"""The independent tag verifier (PRD §6.3): ``verify_written`` recomputes every tag and audit field from the printed
prompt text alone, agrees with the generator on its rows, and catches a replaced prompt, a wrong tag and a wrong
blocker (Codex round 2)."""

import json
import re
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from halo_sport import generate_dataset as gd
from halo_sport import kscev
from halo_sport.causal_tags import _obstacle, perceived_scene
from halo_sport.decision import (
    ATTACKERS,
    DEFENDERS,
    LAYOUTS,
    Perception,
    PerceptionConstants,
    PromptOption,
    SeenPlayer,
    render_layout,
)
from halo_sport.gate1a_movement import label_engine
from halo_sport.reward import engine_answer
from halo_sport.tag_verifier import _pass_tags, expected_tags, expected_targets, parse_prompt, verify_written
from tests.cpu.test_causal_tags import _out_of_play_pass, shot_contest_margins
from tests.cpu.test_decision import _frame

MOMENT = gd.Moment("synthetic", 42, 0, 1)
KEYS = PerceptionConstants(key_samples=4)
# Written calibration rows the Codex round 3 review found wrong (prompt and target as written).
ROUND3 = {r["id"]: r for r in json.loads((Path(__file__).parent / "codex_round3_rows.json").read_text())}


def _row(d: gd.Decision, layout: str, seed: int) -> dict:
    """The prompt and target of ``gd.render_row`` (which also reads the match's tracking, absent for this frame)."""
    prompt = render_layout(d.perception, d.prompt_options, d.ids, layout, d.offside, np.random.default_rng(seed))
    return {"id": f"{seed}:{layout}", "layout": layout, "prompt": prompt, "target": engine_answer(d.truth())}


@pytest.fixture(scope="module")
def rows():
    """Generator rows of the test frame: three seeds, each in every layout."""
    out = []
    for seed in (23, 24, 25):
        d = gd.label_frame(MOMENT, _frame(), seed, KEYS)
        out += [(d, _row(d, layout, seed)) for layout in LAYOUTS]
    return out


def test_the_generator_rows_agree_in_every_layout(rows):
    for _, row in rows:
        assert verify_written(row["prompt"], row["target"]) == [], row["layout"]


def test_a_replaced_prompt_disagrees(rows):
    # Codex round 2: replacing the whole printed prompt produced no disagreement (the verifier read the decision).
    _, row = rows[0]
    assert verify_written("no players or choices", row["target"])
    # Another decision's prompt: same format, other facts.
    other = next(r for _, r in rows if r["prompt"].count("\n") == row["prompt"].count("\n") and r["id"] != row["id"])
    if other["target"].splitlines()[1:-3] != row["target"].splitlines()[1:-3]:
        assert verify_written(other["prompt"], row["target"])


def test_moving_the_blocker_in_the_prompt_disagrees(rows):
    # The verifier reads the printed positions: the named blocker moved 30 m away in the prompt text no longer fits.
    for _, row in rows:
        m = re.search(r"^\d+ \S+ (O\d+):", row["target"], re.M)
        if m is None or row["layout"] != "compact":
            continue
        who = m.group(1)
        lines = row["prompt"].splitlines()
        k = next(i for i, line in enumerate(lines) if line.startswith(who + " "))
        cols = next(x for x in reversed(lines[:k]) if x.startswith("id ")).split(" ")
        tokens = lines[k].split(" ")
        tokens[cols.index("y")] = f"{(float(tokens[cols.index('y')]) + 30) % 68:.1f}"
        lines[k] = " ".join(tokens)
        assert verify_written("\n".join(lines), row["target"])
        return
    pytest.skip("no named blocker in the compact rows")


def test_a_wrong_tag_and_a_wrong_blocker_disagree(rows):
    d, row = rows[0]
    bad = row["target"].replace(d.tags[0].upside, "bad", 1)
    assert any("upside" in e for e in verify_written(row["prompt"], bad))
    lines = row["target"].splitlines()
    k = next(i for i, line in enumerate(lines) if re.match(r"^\d+ \S+ O\d+:", line))
    who = lines[k].split(" ")[2].split(":")[0]
    other = next(n for n in sorted(d.ids) if n.startswith("O") and n != who)
    lines[k] = lines[k].replace(who + ":", other + ":", 1)
    assert any("obstacle" in e for e in verify_written(row["prompt"], "\n".join(lines)))


def test_a_wrong_target_or_ratio_disagrees(rows):
    # PRD §6.3: each option line echoes its option's target word; the audit writes the exact pot-odds ratio
    _, row = rows[0]
    lines = row["target"].splitlines()
    first, second = lines[1].split(" "), lines[2].split(" ")
    swapped = [lines[0], " ".join([first[0], second[1], *first[2:]]), *lines[2:]]
    if first[1] != second[1]:
        assert any(e.startswith("option 1: target expected") for e in verify_written(row["prompt"], "\n".join(swapped)))
    num, den = re.search(r"ratio=(\S+)/(\S+) ", row["target"]).groups()
    for bad in (f"ratio={num}/{den}0 ", f"ratio=-{num}/{den} ", f"ratio={den}/{num} "):
        out = verify_written(row["prompt"], row["target"].replace(f"ratio={num}/{den} ", bad))
        assert out, bad
    assert verify_written(row["prompt"], row["target"].replace(f" ratio={num}/{den}", ""))  # no ratio: unparseable


def test_a_wrong_audit_or_choice_disagrees(rows):
    _, row = rows[0]
    flipped = row["target"].replace("verdict=chal", "verdict=SAFE").replace("verdict=safe", "verdict=chal")
    assert verify_written(row["prompt"], flipped.replace("verdict=SAFE", "verdict=safe"))
    choice = int(re.search(r"choice (\d+)", row["target"]).group(1))
    assert verify_written(row["prompt"], row["target"].replace(f"choice {choice}", f"choice {choice % 2 + 1}"))


def test_the_parser_reads_the_passer_goalkeeper_role():
    you = SeenPlayer(ATTACKERS, 0, True, 20.0, 34.0, 1.0, 0.0, 0.0, 0.0, 0.0)
    opp = SeenPlayer(DEFENDERS, 0, False, 40.0, 30.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    mate = SeenPlayer(ATTACKERS, 1, False, 35.0, 40.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    perception = Perception(you, (mate, opp), 0.0, False)
    for layout in LAYOUTS:
        text = render_layout(perception, [PromptOption("T1", (35.0, 40.0), "ground")], {"T1": mate, "O1": opp},
                             layout, True, np.random.default_rng(0))  # fmt: skip
        if "YOU" in text and text.splitlines()[3].endswith(" GK"):
            assert parse_prompt(text).you.is_gk
        lines = text.splitlines()
        lines[3] = lines[3].removesuffix(" GK") + " GK"
        assert parse_prompt("\n".join(lines)).you.is_gk
        lines[3] = lines[3].removesuffix(" GK")
        assert not parse_prompt("\n".join(lines)).you.is_gk


def test_the_verifier_names_the_contester_on_the_shot_path_the_engine_scores():
    # Codex round 2: both calculations used a ground path to the goal centre; the scored shot (y 37.06 m, z 0.4 m)
    # met O3 at +0.2 s, both named O1 at -0.1 s.
    engine = label_engine()
    rng = np.random.default_rng(24351)
    checked = 0
    for _ in range(30):
        dfn = [SeenPlayer(DEFENDERS, i, False, round(rng.uniform(85, 104), 1), round(rng.uniform(29, 39), 1),
                          0.0, 0.0, 0.0, 0.0, 0.0) for i in range(3)]  # fmt: skip
        mate = SeenPlayer(ATTACKERS, 1, False, 76.0, 40.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        perception = Perception(SeenPlayer(ATTACKERS, 0, False, 80.0, 34.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                                (mate, *dfn), 0.0, False)  # fmt: skip
        ids = {"T1": mate, "O1": dfn[0], "O2": dfn[1], "O3": dfn[2]}
        text = render_layout(perception, [PromptOption("goal", None, "shot:placed")], ids)
        scene = perceived_scene(perception)
        option = kscev.Option("shot:placed")
        seen = {}
        real_paths, real_pick = engine._shot_paths, kscev._mirror_fair_pick

        def paths(ball, origin, aims, real_paths=real_paths, seen=seen):
            seen["c"] = real_paths(ball, origin, aims)[2]
            return real_paths(ball, origin, aims)

        def pick(*a, real_pick=real_pick, seen=seen):
            seen["best"] = real_pick(*a)
            return seen["best"]

        with patch.object(engine, "_shot_paths", paths), patch.object(kscev, "_mirror_fair_pick", pick):
            if engine._shot_spread(scene, option, kscev.BALL_TYPES["shot:placed"]) is None:
                continue
        path = seen["c"][seen["best"]]
        want = _obstacle(shot_contest_margins(scene, path, engine.consts), ["O1", "O2", "O3"])[0]
        assert expected_tags(parse_prompt(text), engine)[0][0] == want
        checked += 1
    assert checked >= 20


def _written(row_id: str) -> list[str]:
    row = ROUND3[row_id]
    return verify_written(row["prompt"], row["target"])


def test_a_written_lead_pass_behind_a_slow_run_disagrees():
    # Codex round 3: ``ahead:T6`` for a teammate running away from the aim at 1.49 m/s passed verification.
    assert any(e.startswith("option 3: target ahead:T6") for e in _written("J03WR9:47690:c:m:3000040"))


def test_the_target_words_follow_the_printed_runs():
    # ``ahead:`` needs a printed run at 2 m/s or more with the aim ahead of it; an unlisted teammate and ``goal`` on
    # a pass disagree too.
    you = SeenPlayer(ATTACKERS, 0, False, 60.0, 34.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    runner = SeenPlayer(ATTACKERS, 1, False, 75.0, 40.0, 3.0, 0.5, 0.0, 0.0, 0.0)
    slow = SeenPlayer(ATTACKERS, 2, False, 51.5, -0.5, 1.4, -0.5, 0.0, 0.0, 0.0)
    opp = SeenPlayer(DEFENDERS, 0, False, 66.0, 32.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    perception = Perception(you, (runner, slow, opp), 0.0, False)
    ids = {"T1": runner, "T2": slow, "O1": opp}
    lead = (78.6, 40.6)
    for words, bad in (
        (["T1", "ahead:T1", "T2"], set()),
        (["ahead:T1", "ahead:T1", "T2"], {1}),
        (["T1", "ahead:T1", "ahead:T2"], {3}),
        (["T3", "ahead:T1", "goal"], {1, 3}),
    ):
        opts = [PromptOption(words[0], (75.0, 40.0), "ground"), PromptOption(words[1], lead, "ground"),
                PromptOption(words[2], (51.5, 0.5), "ground")]  # fmt: skip
        got = expected_targets(parse_prompt(render_layout(perception, opts, ids)))
        assert {k for k, e in enumerate(got, start=1) if e} == bad, (words, got)


def test_a_written_shot_naming_the_wrong_contester_disagrees():
    # Codex round 3: J03WQQ:153784 slot 2 said O9:+0.3s and passed; the engine's block lunge gives O11 +0.3 s.
    assert "option 2: obstacle expected O11:+0.3s written O9:+0.3s" in _written("J03WQQ:153784:m:3000144")


def test_a_keeper_behind_the_shooter_is_not_named():
    you = SeenPlayer(ATTACKERS, 0, False, 96.0, 34.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    mate = SeenPlayer(ATTACKERS, 1, False, 91.0, 35.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    keeper = SeenPlayer(DEFENDERS, 0, True, 95.9, 34.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    perception = Perception(you, (mate, keeper), 0.0, False)
    text = render_layout(perception, [PromptOption("goal", None, "shot:placed")], {"T1": mate, "O1": keeper})
    assert expected_tags(parse_prompt(text), label_engine())[0][0] == "clear"


@pytest.mark.parametrize(("row_id", "slot"), [("J03WOY:40019:c:3000019", 3), ("J03WMX:33743:m:3000030", 1),
                                              ("1986691:30520:c:3000209", 2)])  # fmt: skip
def test_a_written_loss_that_mostly_ends_in_a_restart_disagrees(row_id, slot):
    # Codex round 3: a pass at 98.98% restart, one at 98.50% and a shot at 88.09% (after contact) passed as ``loss``.
    assert f"option {slot}: downside expected dead written loss" in _written(row_id)


def test_a_pass_nobody_reaches_is_verified_on_its_own_launch():
    # Codex round 3 (Check 11): option 4 of this mirrored row is a pass nobody reaches; it arrives at the kick on all
    # 8 launches of its speed and the verifier raised instead of verifying. Speed and angle name the scored launch.
    row = ROUND3["1986691:16306:m:2177"]
    assert len(expected_tags(parse_prompt(row["prompt"]), label_engine())) == 7
    assert isinstance(verify_written(row["prompt"], row["target"]), list)


def test_a_scored_action_the_verifier_cannot_place_is_a_disagreement_not_a_crash(rows):
    _, row = rows[0]
    with patch("halo_sport.tag_verifier.expected_tags", side_effect=ValueError("2 launches match")):
        assert verify_written(row["prompt"], row["target"]) == ["unverifiable: 2 launches match"]


def test_the_verifier_contests_a_pass_only_until_it_leaves_the_pitch():
    # Review round 4: the verifier timed a pass nobody reaches over its whole path, beyond the goal line.
    scene, option, names = _out_of_play_pass()
    engine = label_engine()
    label = engine.label_option(scene, option)
    assert label.feasible and label.arrival_time == 0
    assert _pass_tags(scene, option, label, names, engine.consts)[0] == "clear"
    # Row 1986691:16306 slot 4 printed O3:-1.9s, timed 10.84 m beyond the goal line; in play it is -0.7 s.
    assert expected_tags(parse_prompt(ROUND3["1986691:16306:m:2177"]["prompt"]), engine)[3][0] == "O3:-0.7s"

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
