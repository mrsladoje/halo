"""PRD §6.1 fallback of Gate 1a check 5: the event shares still outside the measured CI after the contact refit take
their measured value as the trees' input; every other share is still simulated."""

import json
from dataclasses import replace

import numpy as np
import pytest

from halo_sport import event_shares as es
from halo_sport import event_trees
from halo_sport.event_trees import (
    MEASURED_SHARES,
    NEAR_GOAL_M,
    EventTrees,
    MeasuredShares,
    TreeConstants,
    near_goal,
    rebound_goal_rate,
    with_goal_mass,
    with_recovery_share,
)
from halo_sport.kscev import GOAL_Y, PITCH_X, Engine, EngineConstants, Option, Scene, Team, ValueModel

SHARES = tuple(MeasuredShares.__dataclass_fields__)


def _pass_tree(tc: TreeConstants):
    scene = Scene(
        Team.build([(50.0, 34.0), (70.0, 34.0)]), Team.build([(60.0, 35.0), (100.0, 60.0), (104.0, GOAL_Y)], gk=2), 0
    )
    trees = es.RecordedTrees(TreeConstants())
    Engine(EngineConstants(), trees=trees).label_option(scene, Option("ground", (70.0, 34.0)))
    return EventTrees(tc).pass_trees(*trees.pass_inputs[0])


def _shot_scene(mate) -> Scene:
    """A shot from 16 m through a blocker in the lane, the keeper on his line; ``mate`` is the shooter's team-mate."""
    att = Team.build([(PITCH_X - 16.0, GOAL_Y), mate, (5.0, 5.0)])
    dfn = Team.build([(PITCH_X - 12.0, GOAL_Y + 0.9), (20.0, 60.0), (104.0, GOAL_Y)], gk=2)
    return Scene(att, dfn, 0)


NEAR_MATE = (PITCH_X - 8.0, GOAL_Y - 4.0)
FAR_MATE = (PITCH_X - 30.0, GOAL_Y - 20.0)


def _shot_tree(tc: TreeConstants, scene: Scene, option=Option("shot:placed", (GOAL_Y + 2.0, 0.5))):
    trees = EventTrees(tc)
    seen = []
    original = trees.shot_tree

    def record(engine, sc, future, shot):
        tree = original(engine, sc, future, shot)
        seen.append(tree)
        return tree

    trees.shot_tree = record
    Engine(EngineConstants(), ValueModel(), trees).label_option(scene, option)
    return seen[0]


def test_the_measured_shares_file_holds_counts_and_source_for_the_shares_outside_after_the_refit():
    data = json.loads(MEASURED_SHARES.read_text())
    assert data["shares"] and set(data["shares"]) <= set(SHARES)
    assert data["source"] and data["matches"]
    for s in data["shares"].values():
        assert 0 <= s["k"] <= s["n"] and s["n"] > 0
        assert sum(k for k, _ in s["by_match"].values()) == s["k"]
        assert sum(n for _, n in s["by_match"].values()) == s["n"]
        lo, hi = s["ci"]
        assert not lo <= s["simulated_after_refit"] <= hi  # only a share outside after the refit is replaced
    measured = MeasuredShares.load()
    for name in SHARES:
        s = data["shares"].get(name)
        assert getattr(measured, name) == (None if s is None else pytest.approx(s["k"] / s["n"]))
    assert TreeConstants.fitted().measured == measured
    assert TreeConstants.fitted(measured=None).measured is None
    assert TreeConstants().measured is None


def test_the_near_rule_is_the_measured_one():
    assert NEAR_GOAL_M == es.NEAR_GOAL_M
    assert near_goal(_shot_scene(NEAR_MATE))
    assert not near_goal(_shot_scene(FAR_MATE))
    # The shooter himself never makes a shot near.
    alone = Scene(Team.build([(PITCH_X - 5.0, GOAL_Y), FAR_MATE]), Team.build([(20.0, 60.0)]), 0)
    assert not near_goal(alone)


def test_a_recovery_share_keeps_the_in_play_mass_and_where_each_team_wins():
    race = event_trees.LooseBallRace(
        None, np.zeros((4, 2)), np.zeros(4), np.array([0.2, 0.1, 0.0, 0.0]), np.array([0.0, 0.0, 0.3, 0.4]),
        np.zeros(4), np.array([0, 0, 0, 1]), np.zeros((0, 2)), np.zeros(0), np.zeros(0), np.zeros(0, str),
        np.zeros(0, bool), np.zeros(0, int),
    )  # fmt: skip
    rows = race.point_row == 0
    got = with_recovery_share(race, rows, 0.25)
    us, them = got.p_us[rows].sum(), got.p_them[rows].sum()
    assert us / (us + them) == pytest.approx(0.25)
    assert us + them == pytest.approx(0.6)
    assert got.p_us[0] / got.p_us[1] == pytest.approx(2.0)  # our points keep their ratio
    assert got.p_them[3] == race.p_them[3]  # rows outside are untouched
    # One team wins none of it: each point splits by the share.
    lone = with_recovery_share(race, race.point_row == 1, 0.25)
    assert lone.p_us[3] == pytest.approx(0.1) and lone.p_them[3] == pytest.approx(0.3)


def test_a_rebound_goal_rate_scales_the_engine_shot_p():
    p_us = np.array([0.5, 0.5, 0.0])
    shot_p = np.array([0.2, 0.1, 0.9])
    assert (p_us @ rebound_goal_rate(p_us, shot_p, 0.3)) / p_us.sum() == pytest.approx(0.3)
    assert not rebound_goal_rate(p_us, shot_p, 0.0).any()
    assert rebound_goal_rate(p_us, np.zeros(3), 0.2).tolist() == [0.2, 0.2, 0.0]


def test_a_goal_mass_takes_from_the_rest_of_the_paths_in_proportion():
    race = event_trees.LooseBallRace(
        None, np.zeros((2, 2)), np.zeros(2), np.array([0.2, 0.0]), np.array([0.0, 0.3]), np.zeros(2),
        np.array([0, 0]), np.zeros((2, 2)), np.zeros(2), np.array([0.05, 0.45]), np.array(["goal_for", "far_line"]),
        np.zeros(2, bool), np.array([0, 0]),
    )  # fmt: skip
    got = with_goal_mass(race, np.ones(2, bool), np.ones(2, bool), 0.1)
    assert got.exit_mass[0] == pytest.approx(0.1)
    total = got.p_us.sum() + got.p_them.sum() + got.exit_mass.sum()
    assert total == pytest.approx(1.0)
    assert got.p_us[0] / got.p_them[1] == pytest.approx(0.2 / 0.3)
    assert got.exit_mass[1] / got.p_them[1] == pytest.approx(0.45 / 0.3)
    # No path into the goal: nothing to scale.
    dry = replace(race, exit_line=np.array(["side_line", "far_line"]))
    assert with_goal_mass(dry, np.ones(2, bool), np.ones(2, bool), 0.1) is dry


def test_the_pass_tree_takes_the_measured_loose_recovery_and_simulates_the_rest():
    q = 131 / 923
    simulated = es.pass_shares(_pass_tree(TreeConstants()))
    measured = es.pass_shares(_pass_tree(TreeConstants(measured=MeasuredShares(loose_recovery_own=q))))
    assert simulated["loose_recovery_own"] != pytest.approx(q, abs=1e-3)
    assert measured["loose_recovery_own"] == pytest.approx(q)
    for name in ("clean_interception", "out_of_play_pass", "touched_exit", "defender_touch"):
        assert measured[name] == pytest.approx(simulated[name])


@pytest.mark.parametrize("mate, side", [(NEAR_MATE, "near"), (FAR_MATE, "far")])
def test_the_shot_tree_takes_the_measured_recovery_of_its_side_and_simulates_the_rest(mate, side):
    scene = _shot_scene(mate)
    measured = MeasuredShares(
        attacker_recovery_block_near=0.1, attacker_recovery_block_far=0.75, attacker_recovery_save_near=0.05,
        rebound_goal=0.0, goal_deflection=0.05,
    )  # fmt: skip
    sim = es.shot_shares(_shot_tree(TreeConstants(), scene))
    got = es.shot_shares(_shot_tree(TreeConstants(measured=measured), scene))
    assert sim.get("recovery_blocked") is not None and sim["rebound_goal_blocked"] > 0
    assert got["recovery_blocked"] == pytest.approx(0.1 if side == "near" else 0.75)
    assert got["rebound_goal_blocked"] in (0.0, None)
    if "recovery_parried" in sim:
        if side == "near":
            assert got["recovery_parried"] == pytest.approx(0.05)
        else:  # the save on the far side is not given here: still simulated
            assert got["recovery_parried"] == pytest.approx(sim["recovery_parried"])
    assert sim["goal_deflection"] > 0 and got["goal_deflection"] == pytest.approx(0.05)
    # The branch masses stay the simulated ones.
    for name, value in sim.items():
        if name.startswith("branch_"):
            assert got[name] == pytest.approx(value)
    # Without the goal share the corners are the simulated ones too.
    no_goal = es.shot_shares(_shot_tree(TreeConstants(measured=replace(measured, goal_deflection=None)), scene))
    assert no_goal["corner_after_shot"] == pytest.approx(sim["corner_after_shot"])
    assert no_goal["goal_deflection"] == pytest.approx(sim["goal_deflection"])


def test_without_measured_shares_the_shot_tree_is_unchanged():
    scene = _shot_scene(FAR_MATE)
    a = _shot_tree(TreeConstants(), scene)
    b = _shot_tree(TreeConstants(measured=MeasuredShares()), scene)
    assert np.array_equal(a.race.p_us, b.race.p_us) and np.array_equal(a.race.shot_p, b.race.shot_p)
    c = _shot_tree(replace(TreeConstants(), measured=MeasuredShares(loose_recovery_own=0.5)), scene)
    assert np.array_equal(a.race.p_us, c.race.p_us)  # the pass share does not touch shots
