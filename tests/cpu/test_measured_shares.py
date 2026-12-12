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


SHOT_OPTION = Option("shot:placed", (GOAL_Y + 2.0, 0.5))


def _shot_tree(tc: TreeConstants, scene: Scene, option=SHOT_OPTION):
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
        rate = None if s is None else (s["touch_k"] / s["touch_n"] if "touch_n" in s else s["k"] / s["n"])
        assert getattr(measured, name) == (None if s is None else pytest.approx(rate))
    goal = data["shares"].get("goal_deflection")
    if goal is not None:
        # The tree input is the rate per shot blocked or parried into play; its counts are a subset of the shots.
        assert goal["touch_k"] == goal["k"] and 0 < goal["touch_n"] <= goal["n"]
        assert sum(n for _, n in goal["touch_by_match"].values()) == goal["touch_n"]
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
    # No blocked or parried path of this shot ends in the goal (its simulated goals come off the woodwork, which is no
    # defending touch); the measured rate still puts 0.05 of each of those branches into the goal.
    touched = sum(value for name, value in sim.items() if name in ("branch_blocked", "branch_parried") and value)
    assert sim["goal_deflection"] == 0.0 and got["goal_deflection"] == pytest.approx(0.05 * touched)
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


# -------------------------------------------------------------------- branch totals (review round 4)

ROUND4 = MeasuredShares(
    loose_recovery_own=131 / 923,
    attacker_recovery_block_near=2 / 3,
    attacker_recovery_block_far=4 / 8,
    attacker_recovery_save_near=0.0,
    attacker_recovery_save_far=3 / 6,
    rebound_goal=0.0,
    goal_deflection=6 / 46,
)
EXTREME = MeasuredShares(loose_recovery_own=0.97, attacker_recovery_block_far=0.02, goal_deflection=0.6)


def _random_scene(rng: np.random.Generator, shot: bool) -> tuple[Scene, Option]:
    n_att, n_def = rng.integers(3, 8), rng.integers(3, 8)
    if shot:
        shooter = (PITCH_X - rng.uniform(8.0, 28.0), GOAL_Y + rng.uniform(-14.0, 14.0))
        att = [shooter] + [(rng.uniform(60, PITCH_X - 2), rng.uniform(5, 63)) for _ in range(n_att - 1)]
        # Defenders between the shooter and the goal, so blocks, saves and parries all happen.
        dfn = [
            (rng.uniform(shooter[0] + 1.0, PITCH_X - 2.0), GOAL_Y + rng.uniform(-6.0, 6.0)) for _ in range(n_def - 1)
        ] + [(PITCH_X - rng.uniform(0.3, 2.0), GOAL_Y + rng.uniform(-1.0, 1.0))]
        option = Option(
            str(rng.choice(["shot:placed", "shot:power"])), (GOAL_Y + rng.uniform(-3.4, 3.4), rng.uniform(0.2, 2.2))
        )
    else:
        att = [(rng.uniform(20, 80), rng.uniform(5, 63)) for _ in range(n_att)]
        dfn = [(rng.uniform(20, 95), rng.uniform(5, 63)) for _ in range(n_def - 1)] + [(104.0, GOAL_Y)]
        target = att[int(rng.integers(1, n_att))]
        option = Option(str(rng.choice(["ground", "driven", "lofted:long", "curved:left"])), target)
    return Scene(Team.build(att), Team.build(dfn, gk=len(dfn) - 1), 0), option


def _pass_branch_errors(trees) -> list[float]:
    errors = []
    for j, (lo, hi) in enumerate(trees.spans):
        n = (hi - lo - 1) // 2
        for parent, a, b in zip(trees.loose_mass[j], (lo, lo + n, lo + 2 * n), (lo + n, lo + 2 * n, hi), strict=True):
            r = trees.race.rows(a, b)
            errors.append(abs(float(r.p_us.sum() + r.p_them.sum() + r.exit_mass.sum()) - parent))
    return errors


def _shot_branch_errors(tree) -> list[float]:
    if tree.race is None:
        return []
    errors = []
    for _, lo, hi, mass in tree.loose:
        r = tree.race.rows(lo, hi)
        errors.append(abs(float(r.p_us.sum() + r.p_them.sum() + r.exit_mass.sum()) - mass))
    return errors


@pytest.mark.parametrize("measured", [None, ROUND4, EXTREME], ids=["simulated", "round4", "extreme"])
def test_every_pass_branch_keeps_its_total_under_the_measured_recovery(measured):
    """Review round 4: the measured recovery share moved mass between the touched, miscontrolled and unclaimed
    branches (one touched branch of 0.000757 held children of 0.053691). The share now splits inside each branch."""
    rng = np.random.default_rng(4)
    checked = 0
    for _ in range(60):
        scene, option = _random_scene(rng, shot=False)
        trees = es.RecordedTrees(TreeConstants())
        Engine(EngineConstants(), trees=trees).label_option(scene, option)
        for inputs in trees.pass_inputs:
            got = EventTrees(TreeConstants(measured=measured)).pass_trees(*inputs)
            errors = _pass_branch_errors(got)
            checked += len(errors)
            assert max(errors, default=0.0) <= 1e-9
            if measured is not None:
                # The measured share holds inside every branch with in-play mass.
                for lo, hi in got.spans:
                    n = (hi - lo - 1) // 2
                    for a, b in ((lo, lo + n), (lo + n, lo + 2 * n), (lo + 2 * n, hi)):
                        r = got.race.rows(a, b)
                        us, them = r.p_us.sum(), r.p_them.sum()
                        if us + them > 1e-9:
                            assert us / (us + them) == pytest.approx(measured.loose_recovery_own, abs=1e-9)
    assert checked > 100


@pytest.mark.parametrize("measured", [None, ROUND4, EXTREME], ids=["simulated", "round4", "extreme"])
def test_every_shot_branch_keeps_its_total_under_the_measured_shares(measured):
    """Review round 4: the measured goal after a defending touch moved mass between branches (up to 7.06 points of
    failure probability). The goal share now scales inside the blocked and parried branches only."""
    rng = np.random.default_rng(5)
    checked = with_goal = 0
    for _ in range(40):
        scene, option = _random_scene(rng, shot=True)
        tree = _shot_tree(TreeConstants(measured=measured), scene, option)
        errors = _shot_branch_errors(tree)
        checked += len(errors)
        assert max(errors, default=0.0) <= 1e-9
        if tree.race is None:
            continue
        # The check 5 share counts the blocked and parried goals only: the rate times their share of the failures.
        if measured is not None and measured.goal_deflection is not None:
            total = sum(m for _, m, _ in tree.settled) + sum(m for *_, m in tree.loose)
            touched = sum(m for name, *_, m in tree.loose if name in event_trees.DEFENDING_TOUCH)
            share = es.shot_shares(tree)["goal_deflection"]
            assert share == pytest.approx(measured.goal_deflection * touched / total, abs=1e-9)
        # A woodwork rebound into the net is no defending touch: its goal mass stays simulated and uncounted.
        for name, lo, hi, _ in tree.loose:
            if name == "woodwork":
                base = _shot_tree(TreeConstants(), scene, option)
                wood = next(b for b in base.loose if b[0] == "woodwork")
                assert np.allclose(tree.race.rows(lo, hi).exit_mass, base.race.rows(wood[1], wood[2]).exit_mass)
        if measured is not None and measured.goal_deflection is not None:
            # Each blocked or parried branch sends the measured rate of its own mass into the goal, path or no path.
            for name, lo, hi, mass in tree.loose:
                if name in event_trees.DEFENDING_TOUCH:
                    r = tree.race.rows(lo, hi)
                    goal = float(r.exit_mass[r.exit_line == "goal_for"].sum())
                    assert goal == pytest.approx(measured.goal_deflection * mass, abs=1e-9)
                    with_goal += mass > 1e-6
    assert checked > 40
    if measured is not None:
        assert with_goal > 10


def _two_branch_race(lines) -> event_trees.LooseBallRace:
    """Paths 0 and 1 (one branch) and path 2 (another): points on paths 0 and 2, exits on paths 0, 1 and 2."""
    return event_trees.LooseBallRace(
        None, np.zeros((2, 2)), np.zeros(2), np.array([0.2, 0.0]), np.array([0.0, 0.3]), np.zeros(2),
        np.array([0, 2]), np.zeros((3, 2)), np.zeros(3), np.array([0.05, 0.1, 0.2]), np.array(lines),
        np.zeros(3, bool), np.array([0, 1, 2]),
    )  # fmt: skip


def _branch_total(race, lo, hi) -> float:
    r = race.rows(lo, hi)
    return float(r.p_us.sum() + r.p_them.sum() + r.exit_mass.sum())


def test_a_touch_goal_scales_the_paths_into_the_goal_and_keeps_the_branch_total():
    race = _two_branch_race(["goal_for", "far_line", "side_line"])
    got = event_trees.with_touch_goal(race, 0, 2, np.array([0.1, 0.2]), 0.4)
    assert len(got.exit_mass) == 3  # the race's own path into the goal takes it
    assert got.exit_mass[0] == pytest.approx(0.4 * 0.35)
    assert _branch_total(got, 0, 2) == pytest.approx(0.35, abs=1e-12)
    assert _branch_total(got, 2, 3) == _branch_total(race, 2, 3)  # the other branch is untouched


def test_a_touch_goal_adds_a_goal_exit_where_no_path_reaches_the_goal():
    """The measured share is the input even where no simulated path ends in the goal: each path of the branch gets a
    goal exit with the rate of its own mass, and every other entry of the branch gives up the same share."""
    race = _two_branch_race(["far_line", "side_line", "side_line"])
    got = event_trees.with_touch_goal(race, 0, 2, np.array([0.1, 0.2]), 0.4)
    goal = got.exit_line == "goal_for"
    assert goal.sum() == 2 and got.exit_row[goal].tolist() == [0, 1]
    assert got.exit_mass[goal].tolist() == pytest.approx([0.4 * 0.25, 0.4 * 0.1])
    assert got.exit_times[goal].tolist() == [0.1, 0.2]
    assert got.exit_points[goal].tolist() == [[PITCH_X, GOAL_Y]] * 2
    assert _branch_total(got, 0, 2) == pytest.approx(0.35, abs=1e-12)
    assert got.p_us[0] == pytest.approx(0.2 * 0.6) and got.exit_mass[1] == pytest.approx(0.1 * 0.6)
    assert _branch_total(got, 2, 3) == _branch_total(race, 2, 3)


def test_a_touch_goal_on_a_branch_with_exits_only_and_no_race_points():
    """A branch with no race points: bincount of the empty point selection is int64 and must not break the float sum
    (the crash of Check 11 shards s8 and s17 at 7b1c93d2)."""
    race = _two_branch_race(["far_line", "side_line", "side_line"])
    got = event_trees.with_touch_goal(race, 1, 2, np.array([0.3]), 0.4)
    goal = got.exit_line == "goal_for"
    assert goal.sum() == 1 and got.exit_row[goal].tolist() == [1]
    assert got.exit_mass[goal].tolist() == pytest.approx([0.4 * 0.1])
    assert _branch_total(got, 1, 2) == pytest.approx(0.1, abs=1e-12)


def test_a_touch_goal_on_a_branch_with_goal_exits_only_keeps_its_total():
    """A branch whose only entries are goal exits has nothing to give up: it keeps its total (round 5, control at
    event_trees.py:867)."""
    race = _two_branch_race(["goal_for", "goal_for", "side_line"])
    race = event_trees.LooseBallRace(*[getattr(race, f.name) for f in __import__("dataclasses").fields(race)])
    race.p_us[:] = 0.0
    race.p_them[:] = 0.0
    got = event_trees.with_touch_goal(race, 0, 2, np.array([0.1, 0.2]), 0.4)
    assert _branch_total(got, 0, 2) == pytest.approx(_branch_total(race, 0, 2), abs=1e-12)

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
