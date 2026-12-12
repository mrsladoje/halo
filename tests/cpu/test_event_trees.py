"""The event-tree, contact and loose-ball checks of PRD §6.1 on hand-built scenes."""

import math
import time
from dataclasses import replace

import numpy as np
import pytest

from halo_sport import event_trees
from halo_sport.contacts import (
    BALL_RADIUS,
    POST_RADIUS,
    POST_Y,
    ContactConstants,
    DeflectedPaths,
    deflected_paths,
    run_on,
    woodwork_hit,
)
from halo_sport.event_trees import (
    RACE_SAMPLES,
    KeeperState,
    LooseBalls,
    TreeConstants,
    keeper_reach_times,
    loose_ball_race,
    race_cost,
    race_share,
    tree_engine,
    woodwork_bands,
)
from halo_sport.kscev import (
    BALL_TYPES,
    CROSSBAR,
    GOAL_INNER_HEIGHT,
    GOAL_Y,
    PITCH_X,
    PITCH_Y,
    SAMPLE_TIMES,
    Engine,
    EngineConstants,
    Option,
    Scene,
    Team,
    ValueModel,
    integrate_flight,
)
from halo_sport.scene_future import FrameFuture, tree_grid_bracket

FAR_AWAY = (5.0, 5.0)


def _scene(attackers, defenders, *, att_gk=None, def_gk=None, passer=0, att_vel=None, def_vel=None) -> Scene:
    return Scene(Team.build(attackers, att_vel, gk=att_gk), Team.build(defenders, def_vel, gk=def_gk), passer)


def _keeper_scene(shooter, *, attackers=(), defenders=(), keeper=(104.0, GOAL_Y)) -> Scene:
    att = [shooter, *attackers, FAR_AWAY]
    dfn = [*defenders, (20.0, 60.0), keeper]
    return _scene(att, dfn, def_gk=len(dfn) - 1)


@pytest.fixture(scope="module")
def engine():
    return tree_engine()


def _race(paths_pos, start, last_us, scene, consts=None, keeper=None):
    consts = consts or EngineConstants()
    pos = np.asarray(paths_pos, float)
    balls = LooseBalls(
        pos,
        start + np.arange(pos.shape[1])[None] * 0.1,
        np.array([start]),
        np.array([1.0]),
        np.array([last_us]),
        [keeper],
    )
    return loose_ball_race(FrameFuture(scene), balls, consts)


def test_pass_tree_mass_splits_the_whole_path():
    engine = tree_engine()
    scene = _scene([(50.0, 34.0), (70.0, 34.0)], [(60.0, 35.0), (100.0, 60.0), (104.0, GOAL_Y)], def_gk=2)
    seen = {}
    trees = engine.trees

    class Spy:
        def pass_costs(self, eng, sc, future, placed, outcome, rows):
            seen["outcome"], seen["rows"] = outcome, rows
            return trees.pass_costs(eng, sc, future, placed, outcome, rows)

        def shot_cost(self, *args):
            return trees.shot_cost(*args)

    engine.trees = Spy()
    engine.label_option(scene, Option("ground", (70.0, 34.0)))
    out = seen["outcome"]
    total = out.intercept.sum(axis=1) + out.reach + out.unclaimed
    np.testing.assert_allclose(total, 1.0, atol=1e-9)
    assert (out.intercept >= -1e-12).all()
    assert out.intercept[seen["rows"]].sum() > 0.05


def test_touched_pass_recovered_by_us_costs_less_than_a_clean_interception():
    # In front of our own goal a defender stands in the lane at (30, 34.5); two of our players stand next to the
    # interception point.
    scene = _scene(
        [(20.0, 34.0), (45.0, 34.0), (31.0, 37.0), (31.0, 31.0), (1.0, GOAL_Y)],
        [(30.0, 34.5), (100.0, 60.0), (104.0, GOAL_Y)],
        att_gk=4,
        def_gk=2,
    )
    option = Option("ground", (45.0, 34.0))
    clean = tree_engine(tc=TreeConstants(q_ctrl=(50.0, 0.0, 0.0))).label_option(scene, option)
    touched = tree_engine(tc=TreeConstants(q_ctrl=(-50.0, 0.0, 0.0))).label_option(scene, option)
    assert clean.p == pytest.approx(touched.p)
    assert clean.c > 0.3
    assert touched.c < clean.c


def test_pass_cost_is_never_negative(engine):
    rng = np.random.default_rng(7)
    for _ in range(10):
        att = rng.uniform((0, 0), (PITCH_X, 68), (11, 2))
        dfn = rng.uniform((0, 0), (PITCH_X, 68), (11, 2))
        scene = _scene(att, dfn, def_gk=10, att_vel=rng.normal(0, 2, (11, 2)), def_vel=rng.normal(0, 2, (11, 2)))
        for label in engine.label(scene, [Option("ground", tuple(att[i])) for i in range(1, 5)]):
            assert 0.0 <= label.c <= 95.0
            assert math.isfinite(label.c)


def _tree_branch_cost(engine, scene, option=None) -> float:
    """The unfloored tree branch cost of a shot (``EventTrees.shot_cost``) on the label's own spread."""
    option = option or Option("shot:placed")
    spread = engine._shot_spread(scene, option, BALL_TYPES[option.ball_type])
    return engine.trees.shot_cost(engine, scene, None, spread.shot)


def test_shot_cost_from_8_m_with_two_attackers_near_goal_is_negative(engine):
    shooter = (PITCH_X - 8.0, GOAL_Y)
    blockers = [(PITCH_X - 6.0, GOAL_Y + 0.5)]
    alone = _tree_branch_cost(engine, _keeper_scene(shooter, defenders=blockers))
    helped_scene = _keeper_scene(shooter, defenders=blockers, attackers=[(PITCH_X - 5.0, 30.0), (PITCH_X - 5.0, 38.0)])
    helped = _tree_branch_cost(engine, helped_scene)
    assert helped < alone
    assert helped < 0
    # The label floors the branch cost at 0: a failed shot is never a gain.
    label = engine.label_option(helped_scene, Option("shot:placed"))
    assert label.c == 0.0
    assert label.ev == pytest.approx(label.p * 100.0)


def test_every_shot_label_cost_is_its_branch_cost_floored_at_zero(engine):
    rng = np.random.default_rng(11)
    seen_negative = False
    for _ in range(6):
        shooter = (PITCH_X - rng.uniform(6.0, 30.0), GOAL_Y + rng.uniform(-10.0, 10.0))
        attackers = [tuple(p) for p in rng.uniform((PITCH_X - 12.0, 26.0), (PITCH_X - 2.0, 42.0), (2, 2))]
        scene = _keeper_scene(shooter, attackers=attackers)
        branch = _tree_branch_cost(engine, scene)
        seen_negative |= branch < 0
        label = engine.label_option(scene, Option("shot:placed"))
        assert label.c >= 0.0
        assert label.c == pytest.approx(max(0.0, branch), abs=1e-9)
    assert seen_negative


def test_an_attacker_on_the_parry_line_lowers_shot_cost_more_than_one_at_the_box_edge():
    # Every save is parried. The shot goes low to the keeper's left; he dives and pushes the ball wide along the dive.
    engine = tree_engine(tc=TreeConstants(held=(-20.0, 0.0, 0.0)))
    shooter = (PITCH_X - 14.0, GOAL_Y)
    option = Option("shot:placed", (GOAL_Y + 1.6, 0.4))
    keeper = (PITCH_X - 1.5, GOAL_Y)
    base = _keeper_scene(shooter, keeper=keeper)
    label = engine.label_option(base, option)
    assert label.fail_modes["saved"] > 0.3
    # The parried ball runs wide along +y from about (103.5, 35.6). Both attackers stand 7 m from that point.
    parry_line = _keeper_scene(shooter, attackers=[(102.5, 42.5)], keeper=keeper)
    box_edge = _keeper_scene(shooter, attackers=[(96.5, 35.6)], keeper=keeper)
    # The branch costs, before the label's floor at 0 (both attackers can make a parried shot a net gain).
    on_line = _tree_branch_cost(engine, parry_line, option)
    at_edge = _tree_branch_cost(engine, box_edge, option)
    assert on_line < at_edge < _tree_branch_cost(engine, base, option) + 1e-9


def _shot_with_futures(monkeypatch, distance):
    """A placed shot from ``distance`` m with ``Engine.futures``: its label, the plans the engine asked futures for,
    the times read from them, and each rebound call ``(points, time, keeper)``."""
    plans, reads, calls = [], [], []
    shooter = (PITCH_X - distance, GOAL_Y)
    scene = _keeper_scene(shooter, attackers=[(102.5, 42.5)], keeper=(PITCH_X - 1.5, GOAL_Y))

    class Recorded(FrameFuture):
        def __init__(self, sc, tag):
            super().__init__(sc)
            self.tag = tag

        def at(self, t):
            reads.append((self.tag, float(t)))
            return super().at(t)

    def futures(sc, ps):
        plans.extend(ps)
        return [Recorded(sc, len(plans) - len(ps) + i) for i in range(len(ps))]

    def rebound(eng, sc, point, t, keeper):
        calls.append((np.shape(point), float(t), keeper))
        return 0.2

    monkeypatch.setattr(event_trees, "rebound_shot_p", rebound)
    trees = event_trees.EventTrees(TreeConstants(held=(-20.0, 0.0, 0.0)))
    engine = Engine(EngineConstants(), ValueModel(), trees, futures)
    return engine.label_option(scene, Option("shot:placed", (GOAL_Y + 1.6, 0.4))), plans, reads, calls


def test_each_shot_branch_reads_the_future_of_its_own_execution_path(monkeypatch):
    """With ``Engine.futures``, a shot asks one future per execution path a branch comes off (no receiver: the ball
    stays loose), not one for the nominal path. The branches read several of them; each rebound point is scored once,
    at its own recovery time (read through the tree grid) and with its own path's keeper."""
    label, plans, reads, calls = _shot_with_futures(monkeypatch, 14.0)
    assert label.fail_modes["saved"] > 0.3
    assert len(plans) > 1 and all(p.receiver == -1 and p.path[p.arrival, 0] >= PITCH_X for p in plans)
    assert len({tuple(p.path[p.arrival, 1:].round(3)) for p in plans}) == len(plans)
    assert len({tag for tag, _ in reads}) > 1
    assert (
        calls
        and all(n == (2,) for n, _, _ in calls)
        and {float(tree_grid_bracket(t)[0]) for _, t, _ in calls} <= {t for _, t in reads}
    )
    # The parried balls carry the keeper of their own dive: several distinct dives, not one for the whole branch.
    dives = {round(k.lateral, 6) for _, _, k in calls if k is not None}
    assert len(dives) > 1


def test_a_close_shot_reads_the_engine_futures_too(monkeypatch):
    """From 10 m the shot also asks for the futures of its execution paths, and its parried balls each keep their
    own dive."""
    _, plans, reads, calls = _shot_with_futures(monkeypatch, 10.0)
    assert len(plans) > 1 and all(p.receiver == -1 and p.path[p.arrival, 0] >= PITCH_X for p in plans)
    assert (
        calls
        and all(n == (2,) for n, _, _ in calls)
        and {float(tree_grid_bracket(t)[0]) for _, t, _ in calls} <= {t for _, t in reads}
    )
    dives = {round(k.lateral, 6) for _, _, k in calls if k is not None}
    assert len(dives) > 1


def test_a_race_costs_each_path_against_its_own_future():
    """Two equal loose balls at the same place, one read against a future with a defender on the ball, one against a
    future with nobody near: the race cost is the mean of the two single-future costs."""
    consts = EngineConstants()
    pos = np.tile(np.array([60.0, 34.0, 0.0]), (1, len(RACE_SAMPLES), 1))
    near = FrameFuture(_scene([(40.0, 34.0)], [(60.5, 34.0)]))
    far = FrameFuture(_scene([(40.0, 34.0)], [(90.0, 60.0)]))

    def balls(futures):
        n = len(futures)
        times = 1.0 + RACE_SAMPLES[None].repeat(n, 0) * 0.05
        return LooseBalls(np.repeat(pos, n, 0), times, np.ones(n), np.full(n, 1.0 / n), np.zeros(n, bool),
                          [None] * n, futures)  # fmt: skip

    model = ValueModel()
    both = race_cost(loose_ball_race(near, balls([near, far]), consts), "pass", consts, model)
    alone = [race_cost(loose_ball_race(f, balls([f]), consts), "pass", consts, model) for f in (near, far)]
    assert alone[0] != pytest.approx(alone[1])
    assert both == pytest.approx(0.5 * (alone[0] + alone[1]))


class _CountingFuture(FrameFuture):
    """A batching future that counts its batches and every time read before its batch (a cache miss)."""

    def __init__(self, scene):
        super().__init__(scene)
        object.__setattr__(self, "ready", set())
        object.__setattr__(self, "batches", [])
        object.__setattr__(self, "misses", [])
        object.__setattr__(self, "reads", [])

    calls: list[int] = []  # per class-level batch with new times, the futures that get new times

    @classmethod
    def prefetch_batch(cls, futures, times):
        new = 0
        for f, ts in zip(futures, times, strict=True):
            f.batches.append(sorted({float(t) for t in np.ravel(ts)}))
            new += not f.ready.issuperset(f.batches[-1])
            f.ready.update(f.batches[-1])
        if new:
            cls.calls.append(new)

    def at(self, t):
        if t > 0.0:
            self.reads.append(float(t))
            if float(t) not in self.ready:
                self.misses.append(float(t))
        return super().at(t)


def test_the_trees_prefetch_every_time_they_read_from_a_batching_future(monkeypatch):
    """A pass and a shot with ``Engine.futures``: the trees read their futures only at times they asked for in a
    batch first, so a learned future runs its reach check once per batch, not once per time."""
    made = []

    def futures(sc, plans):
        made.extend(_CountingFuture(sc) for _ in plans)
        return made[-len(plans) :]

    engine = Engine(EngineConstants(), ValueModel(), event_trees.EventTrees(TreeConstants()), futures)
    scene = _keeper_scene((PITCH_X - 16.0, GOAL_Y), attackers=[(PITCH_X - 30.0, 20.0), (102.5, 42.5)],
                          defenders=[(PITCH_X - 23.0, 27.0), (PITCH_X - 12.0, GOAL_Y + 1.0)])  # fmt: skip
    engine.label(scene, [Option("ground", (PITCH_X - 30.0, 20.0)), Option("shot:placed", (GOAL_Y + 1.6, 0.4))])
    assert len(made) > 2 and sum(len(f.reads) for f in made) > 20
    # The trees read and batch on the 0.1 s grid, so branches whose times round alike share a scene; the one read
    # off it is V's at the pass arrival, outside the trees.
    on_grid = [[t for t in f.reads if t == round(t * 10) / 10] for f in made]
    assert [[t for t in g if t not in f.ready] for f, g in zip(made, on_grid, strict=True)] == [[] for _ in made]
    assert all(t == round(t * 10) / 10 for f in made for b in f.batches for t in b)
    assert all(len(f.reads) - len(g) <= 1 for f, g in zip(made, on_grid, strict=True))
    assert sum(map(len, on_grid)) > 20


def test_the_pass_trees_of_all_options_share_their_batches(monkeypatch):
    """The pass trees of every option run in one call: three passes compute their futures' scenes in as many
    batches as one pass, and the batches hold the futures of all three."""
    scene = _keeper_scene((60.0, 34.0), attackers=[(75.0, 20.0), (78.0, 48.0), (85.0, 34.0)],
                          defenders=[(68.0, 27.0), (70.0, 42.0), (80.0, 34.0)])  # fmt: skip
    options = [Option("ground", (75.0, 20.0)), Option("ground", (78.0, 48.0)), Option("driven", (85.0, 34.0))]
    runs = []
    for opts in (options[:1], options):
        monkeypatch.setattr(_CountingFuture, "calls", [])
        engine = Engine(EngineConstants(), ValueModel(), event_trees.EventTrees(TreeConstants()),
                        lambda sc, plans: [_CountingFuture(sc) for _ in plans])  # fmt: skip
        engine.label(scene, opts)
        runs.append(_CountingFuture.calls)
    assert len(runs[0]) >= 3 and len(runs[1]) == len(runs[0])
    assert max(runs[1]) == 3


def test_a_rebound_shot_scores_as_the_engine_scores_a_shot_from_there():
    """A rebound won 10 m out is the engine's placed shot from that point, with the nearest attacker as shooter; a
    keeper still down from his dive lies where he landed and comes late."""
    engine = Engine(EngineConstants())
    point = (PITCH_X - 10.0, GOAL_Y + 1.0)
    scene = _keeper_scene((60.0, 30.0), attackers=[(PITCH_X - 12.0, GOAL_Y)], keeper=(PITCH_X - 0.5, GOAL_Y))
    shooter = _keeper_scene(point, attackers=[(60.0, 30.0)], keeper=(PITCH_X - 0.5, GOAL_Y))
    standard = engine.label_option(shooter, Option("shot:placed")).p
    assert event_trees.rebound_shot_p(engine, scene, point, 1.0, None) == pytest.approx(standard, abs=1e-12)
    keeper = KeeperState((PITCH_X - 0.5, GOAL_Y), -2.0, EngineConstants(), 1.0)
    down = event_trees.rebound_shot_p(engine, scene, point, keeper.free_time - 0.3, keeper)
    landed = replace(shooter.defenders, pos=shooter.defenders.pos.copy())
    landed.pos[-1] = keeper.landing
    assert down == pytest.approx(engine.shot_p(replace(shooter, defenders=landed), keeper_delay=0.3), abs=1e-9)
    assert down > standard


def _shot_tree(scene, option):
    trees = event_trees.EventTrees(TreeConstants())
    seen = []
    original = trees.shot_tree

    def record(engine, sc, future, shot):
        tree = original(engine, sc, future, shot)
        seen.append(tree)
        return tree

    trees.shot_tree = record
    Engine(EngineConstants(), ValueModel(), trees).label_option(scene, option)
    return seen[0]


def test_the_woodwork_takes_only_the_mass_nobody_touched():
    """A shot at the post through a blocker: the woodwork branch keeps only the share the blocker leaves."""
    option = Option("shot:placed", (GOAL_Y + 3.6, 0.5))
    shooter = (PITCH_X - 16.0, GOAL_Y)
    free = _shot_tree(_keeper_scene(shooter), option)
    lane = (PITCH_X - 12.0, GOAL_Y + 0.9)
    blocked = _shot_tree(_keeper_scene(shooter, defenders=[lane]), option)

    def woodwork(tree):
        return sum(m for name, *_, m in tree.loose if name == "woodwork")

    def share(tree, name):
        return sum(m for nm, *_, m in tree.loose if nm == name) + sum(m for nm, m, _ in tree.settled if nm == name)

    assert woodwork(free) > 0.02
    assert share(blocked, "blocked") > 0.5
    # The old tree gave the woodwork the whole wide mass left (0.022 here), about 3.5 times this bound.
    assert woodwork(blocked) < 1.1 * woodwork(free) * (1 - share(blocked, "blocked"))


def test_a_path_carries_no_more_to_the_woodwork_than_its_own_surviving_mass():
    """A shot at the post keeps one light off-target path by the woodwork (the others taken out as missed nodes):
    every woodwork cell it is nearest to draws on that one path, so together they take at most its mass."""
    option = Option("shot:placed", (GOAL_Y + 3.6, 0.5))
    trees = event_trees.EventTrees(TreeConstants())
    seen = []
    original = trees.shot_tree

    def record(engine, sc, future, shot):
        seen.append((engine, sc, future, shot))
        return original(engine, sc, future, shot)

    trees.shot_tree = record
    Engine(EngineConstants(), ValueModel(), trees).label_option(_keeper_scene((PITCH_X - 16.0, GOAL_Y)), option)
    engine, sc, future, shot = seen[0]
    out = shot.outcome
    _, source = event_trees._surviving_share(shot, *woodwork_bands(shot.aim, shot.sigma)[:2])
    fed = np.unique(source[source >= 0])
    light = int(fed[np.argmin(shot.weights[fed])])
    keep = (out.off_target < 0.5) | (np.arange(len(shot.weights)) == light)
    rows = {f: getattr(out, f)[keep] for f in out.__dataclass_fields__}
    probe = replace(shot, paths=shot.paths[keep], weights=shot.weights[keep], outcome=replace(out, **rows),
                    missed=shot.missed + float(shot.weights[~keep].sum()))  # fmt: skip
    tree = original(engine, sc, future, probe)
    wood = sum(m for name, *_, m in tree.loose if name == "woodwork")
    assert 0 < wood <= shot.weights[light] * out.off_target[light] + 1e-12


def test_each_woodwork_rebound_starts_where_and_when_its_path_meets_the_woodwork(monkeypatch):
    """A 16 m shot at the post: each rebound starts at its own path's contact time, where that path is then."""
    calls = []
    hit_fn, from_deflection = event_trees.woodwork_hit, LooseBalls.from_deflection

    def record_hit(y, z, v, cc):
        hit = hit_fn(y, z, v, cc)
        calls.append({"hit": hit})
        return hit

    def record_balls(paths, start, *args, **kwargs):
        if calls and "start" not in calls[-1]:
            calls[-1]["start"] = np.asarray(start, float)
        return from_deflection(paths, start, *args, **kwargs)

    monkeypatch.setattr(event_trees, "woodwork_hit", record_hit)
    monkeypatch.setattr(LooseBalls, "from_deflection", staticmethod(record_balls))
    trees = event_trees.EventTrees(TreeConstants())
    shots = []
    original = trees.shot_tree
    trees.shot_tree = lambda engine, sc, future, shot: shots.append(shot) or original(engine, sc, future, shot)
    option = Option("shot:placed", (GOAL_Y + 3.6, 0.5))
    Engine(EngineConstants(), ValueModel(), trees).label_option(_keeper_scene((PITCH_X - 16.0, GOAL_Y)), option)
    (call,) = calls
    hit, start = call["hit"], call["start"]
    assert hit.hit.any() and np.ptp(start) > 0
    # Some shot path is at each contact point at that rebound's start time.
    paths = shots[0].paths
    for c, t in zip(hit.contact[hit.hit], start[hit.hit], strict=True):
        at = np.stack([[np.interp(t, SAMPLE_TIMES, p[:, k]) for k in range(3)] for p in paths])
        assert np.linalg.norm(at - c, axis=1).min() < 0.3


def test_the_woodwork_takes_no_mass_that_no_path_carries_to_it():
    """A shot at the post with every off-target path taken out (their weight left as missed nodes): wide mass stays,
    but no surviving path crosses by the woodwork, so the woodwork gets none of it."""
    option = Option("shot:placed", (GOAL_Y + 3.6, 0.5))
    trees = event_trees.EventTrees(TreeConstants())
    seen = []
    original = trees.shot_tree

    def record(engine, sc, future, shot):
        seen.append((engine, sc, future, shot))
        return original(engine, sc, future, shot)

    trees.shot_tree = record
    Engine(EngineConstants(), ValueModel(), trees).label_option(_keeper_scene((PITCH_X - 16.0, GOAL_Y)), option)
    engine, sc, future, shot = seen[0]
    out = shot.outcome
    keep = out.off_target < 0.5
    gone = float(shot.weights[~keep].sum())
    assert gone > 0.05
    rows = {f: getattr(out, f)[keep] for f in out.__dataclass_fields__}
    probe = replace(shot, paths=shot.paths[keep], weights=shot.weights[keep], outcome=replace(out, **rows),
                    missed=shot.missed + gone)  # fmt: skip
    tree = original(engine, sc, future, probe)
    assert sum(m for name, m, _ in tree.settled if name == "wide") > 0.05
    assert not any(name == "woodwork" for name, *_ in tree.loose)


def test_keeper_state_machine_and_get_up_delay():
    consts = EngineConstants()
    keeper = KeeperState((104.0, GOAL_Y), 2.0, consts, t_up=0.9)
    assert keeper.dives
    assert keeper.phase(-0.1) == "set"
    assert keeper.phase(0.1) == "reacting"
    assert keeper.phase(0.3) == "side step"
    assert keeper.phase(keeper.dive_end - 0.01) == "airborne"
    assert keeper.phase(keeper.dive_end + 0.5) == "on the ground"
    assert keeper.phase(keeper.free_time + 0.01) == "normal"
    assert keeper.free_time == pytest.approx(keeper.dive_end + 0.9)
    standing = KeeperState((104.0, GOAL_Y), 0.3, consts, t_up=0.9)
    assert not standing.dives and standing.free_time < 0.5


def test_a_keeper_on_the_ground_cannot_reach_a_rebound_before_t_up():
    consts = EngineConstants()
    keeper = KeeperState((104.0, GOAL_Y), 2.0, consts, t_up=0.9)
    t_contact = 0.5
    right_beside = keeper.landing + np.array([0.3, 0.0])
    t = keeper_reach_times(keeper, 5.7, 5.5, 6.5, right_beside, t_contact, consts)
    assert t[0] >= keeper.free_time - t_contact - 1e-9
    # In the race the same ball, rolling slowly past him, stays loose until he is up.
    scene = _keeper_scene((90.0, 20.0), keeper=(104.0, GOAL_Y))
    path = np.zeros((1, len(RACE_SAMPLES), 3))
    path[0, :, 0] = right_beside[0]
    path[0, :, 1] = right_beside[1] + 0.2 * np.arange(len(RACE_SAMPLES)) * 0.1
    race = _race(path, t_contact, False, scene, consts, keeper)
    early = race.times < keeper.free_time
    assert race.p_them[early].sum() == 0.0
    assert race.p_them.sum() > 0.5


def test_a_ball_deflected_over_the_goal_line_by_a_defender_gives_a_corner():
    consts, model = EngineConstants(), ValueModel()
    scene = _scene([(60.0, 34.0)], [(50.0, 60.0), (104.0, GOAL_Y)], def_gk=1)
    # A defender's touch sends the ball over his own goal line, 15 m wide of the goal, with nobody near.
    paths = deflected_paths([[100.0, 10.0, 0.3]], [[14.0, -2.0, 0.0]], consts)
    balls = LooseBalls.from_deflection(paths, [1.0], [1.0], False)
    race = loose_ball_race(FrameFuture(scene), balls, consts)
    assert list(race.exit_line) == ["far_line"]
    assert race.exit_mass.sum() > 0.95
    cost = race_cost(race, "pass", consts, model)
    assert cost == pytest.approx(-100 * consts.shot_outcomes.corner_goal_rate, abs=0.5)
    # The same ball off our own player is a goal kick for them.
    ours = loose_ball_race(FrameFuture(scene), LooseBalls.from_deflection(paths, [1.0], [1.0], True), consts)
    assert race_cost(ours, "pass", consts, model) > 0


def test_post_hit_reflects_by_the_cylinder_geometry():
    cc = ContactConstants(post_restitution=0.6)
    reach = POST_RADIUS + BALL_RADIUS
    # Head-on at the post's axis: the ball comes straight back with e_w of its speed.
    head_on = woodwork_hit(POST_Y[0], 1.0, [25.0, 0.0, 0.0], cc)
    assert head_on.hit[0]
    np.testing.assert_allclose(head_on.v_out[0], [-15.0, 0.0, 0.0], atol=1e-9)
    assert head_on.contact[0, 0] == pytest.approx(PITCH_X - reach)
    # Off-centre: the normal is the radius through the contact point, so the outgoing angle follows from it.
    b = 0.5 * reach
    hit = woodwork_hit(POST_Y[0] + b, 1.0, [25.0, 0.0, 0.0], cc)
    n = np.array([-math.sqrt(reach**2 - b**2), b, 0.0]) / reach
    v = np.array([25.0, 0.0, 0.0])
    expected = v - (1 + 0.6) * (v @ n) * n
    np.testing.assert_allclose(hit.v_out[0], expected, atol=1e-9)
    assert np.linalg.norm(hit.contact[0, :2] - [PITCH_X, POST_Y[0]]) == pytest.approx(reach)
    # Wide of the reach: no contact.
    assert not woodwork_hit(POST_Y[0] - reach - 0.01, 1.0, [25.0, 0.0, 0.0], cc).hit[0]


def test_an_oblique_ball_meets_the_post_before_it_crosses_the_line():
    """A ball running almost along the line crosses it 0.46 m inside the post, but its path passes 0.112 m from the
    post's axis on the way, inside the 0.17 m reach: it hits the post on the field side."""
    cc = ContactConstants()
    v = np.array([5.0, 20.0, 0.0])
    lateral = 0.112 * np.linalg.norm(v[:2]) / v[0]
    hit = woodwork_hit(POST_Y[0] + lateral, 1.0, v, cc)
    assert hit.hit[0]
    assert hit.contact[0, 0] < PITCH_X
    assert np.hypot(hit.contact[0, 0] - PITCH_X, hit.contact[0, 1] - POST_Y[0]) == pytest.approx(
        POST_RADIUS + BALL_RADIUS
    )
    assert hit.v_out[0, 0] < 0  # it comes back off the post


def test_a_deflection_starts_at_its_own_contact_height():
    """The table reads the contact height between its rows: a ball off the bar's underside at 2.28 m starts there,
    not at the 2.5 m row."""
    paths = deflected_paths([[PITCH_X - 0.2, GOAL_Y, 2.28]], [[-8.0, 0.0, 0.0]], EngineConstants())
    assert paths.pos[0, 0, 2] == pytest.approx(2.28, abs=0.01)


def test_a_post_reflection_into_the_goal_is_a_goal():
    consts, model = EngineConstants(), ValueModel()
    cc = ContactConstants()
    reach = POST_RADIUS + BALL_RADIUS
    # A glancing hit on the inside of the left post.
    hit = woodwork_hit(POST_Y[0] + 0.9 * reach, 0.5, [24.0, 1.0, 0.0], cc)
    assert hit.hit[0] and hit.v_out[0, 0] > 0
    scene = _scene([(80.0, 34.0)], [(20.0, 60.0), (90.0, 60.0)], def_gk=1)
    balls = LooseBalls.from_deflection(deflected_paths(hit.contact, hit.v_out, consts), [0.6], [1.0], True)
    race = loose_ball_race(FrameFuture(scene), balls, consts)
    assert list(race.exit_line) == ["goal_for"]
    assert race_cost(race, "shot", consts, model) == pytest.approx(-100.0, abs=1.0)


def test_a_loose_ball_that_touches_the_crossbar_is_no_goal():
    """A goal needs the whole ball under the bar; the woodwork band of the bar starts where the mouth ends."""
    scene = _scene([(60.0, 34.0)], [(20.0, 60.0), (90.0, 60.0)], def_gk=1)

    def exit_line(z):
        x = np.linspace(PITCH_X - 2.0, PITCH_X + 2.0, 9)
        pos = np.stack([x, np.full(9, GOAL_Y), np.full(9, z)], -1)[None]
        return list(_race(pos, 1.0, True, scene).exit_line)

    assert exit_line(GOAL_INNER_HEIGHT - 0.01) == ["goal_for"]
    assert exit_line(CROSSBAR - 0.04) == ["far_line"]
    _, zs, ms = woodwork_bands((GOAL_Y, 2.0), 0.5)
    bar = zs > GOAL_INNER_HEIGHT - 1e-9
    assert bar.sum() == 8 and ms[bar].sum() > 0
    assert zs[bar].min() - (POST_RADIUS + BALL_RADIUS) / 8 == pytest.approx(GOAL_INNER_HEIGHT)


def test_a_loose_ball_runs_on_until_it_leaves_the_pitch():
    """A ball deflected towards the side line crosses it after 3 s, with nobody near: it goes out, not stops."""
    consts = EngineConstants()
    scene = _scene([(20.0, 10.0), (15.0, 5.0)], [(10.0, 10.0), (5.0, GOAL_Y)], def_gk=1)
    paths = deflected_paths([[50.0, 40.0, 0.0]], [[0.0, 12.0, 0.0]], consts)
    i_out = np.argmax(paths.pos[0, :, 1] > 68.0)
    assert SAMPLE_TIMES[min(i_out, len(SAMPLE_TIMES) - 1)] > 2.4
    race = loose_ball_race(FrameFuture(scene), LooseBalls.from_deflection(paths, [1.0], [1.0], False), consts)
    assert list(race.exit_line) == ["side_line"] and race.exit_mass.sum() > 0.9


def test_a_loose_ball_leaves_at_the_time_it_crosses_the_line():
    """A ground ball that reaches the side line 2.55 s after the contact, past the old 2.4 s reading, leaves there at
    that time."""
    consts = EngineConstants()
    v = [[0.0, 10.0, 0.0]]
    reach = deflected_paths([[50.0, 0.0, 0.0]], v, consts).pos[0, 51, 1]
    paths = deflected_paths([[50.0, PITCH_Y - reach, 0.0]], v, consts)
    scene = _scene([(20.0, 10.0), (15.0, 5.0)], [(10.0, 10.0), (5.0, GOAL_Y)], def_gk=1)
    race = loose_ball_race(FrameFuture(scene), LooseBalls.from_deflection(paths, [0.0], [1.0], False), consts)
    assert list(race.exit_line) == ["side_line"] and race.exit_mass.sum() > 0.99
    assert race.exit_times[0] == pytest.approx(51 * 0.05, abs=0.03)
    assert race.exit_points[0, 1] == pytest.approx(PITCH_Y)


def test_a_ball_smashed_down_off_the_bar_bounces_near_the_line():
    """Off the bar's underside at 18 m/s down and 1 m/s back, the ball bounces by the goal line and stays in play; it
    never rolls back up the pitch at the full speed."""
    consts = EngineConstants()
    paths = deflected_paths([[PITCH_X - 0.15, GOAL_Y, 2.35]], [[-1.0, 0.0, -18.0]], consts)
    balls = LooseBalls.from_deflection(paths, [0.0], [1.0], True)
    scene = _scene([(20.0, 10.0), (15.0, 5.0)], [(10.0, 10.0), (5.0, GOAL_Y)], def_gk=1)
    race = loose_ball_race(FrameFuture(scene), balls, consts)
    assert race.exit_mass.sum() < 1e-9
    assert paths.pos[0, :, 0].min() > PITCH_X - 6.0


def test_a_fast_ball_runs_on_past_the_horizon_until_it_rests():
    paths = deflected_paths([[10.0, 34.0, 0.0]], [[30.0, 0.0, 0.0]], EngineConstants())
    assert paths.pos.shape[1] > len(SAMPLE_TIMES) and paths.speed[0, len(SAMPLE_TIMES) - 1] > 5.0
    assert paths.speed[0, -1] < paths.speed[0, len(SAMPLE_TIMES) - 1] / 2
    steps = np.linalg.norm(np.diff(paths.pos[0], axis=0), axis=1)
    assert steps.max() < 30.0 * 0.05 + 1e-6  # no jump where one lookup joins the next


def test_a_ball_at_its_last_sample_runs_on_with_its_own_velocity():
    """A ground ball whose path has only its last sample left (4.95 m/s at 5 s) has no step to read a heading from:
    with its velocity it rolls on about 14.4 m, not stops where it is."""
    one = DeflectedPaths(np.array([[[50.0, 34.0, 0.0]]]), np.array([[4.95]]))
    out = run_on(one, EngineConstants(), np.array([[4.95, 0.0, 0.0]]))
    assert out.pos[0, -1, 0] - 50.0 == pytest.approx(14.44, abs=0.1) and out.speed[0, -1] == 0.0


def test_the_unclaimed_ball_runs_on_with_the_velocity_at_the_end_of_its_path(monkeypatch):
    seen = []

    def spy(paths, consts, v_end=None):
        seen.append((paths, v_end))
        return run_on(paths, consts, v_end)

    monkeypatch.setattr(event_trees, "run_on", spy)
    scene = _scene(
        [(20.0, 34.0), (60.0, 34.0), (1.0, GOAL_Y)], [(40.0, 35.5), (100.0, 60.0), (104.0, GOAL_Y)], att_gk=2, def_gk=2
    )
    tree_engine().label_option(scene, Option("ground", (60.0, 34.0)))
    assert seen
    for paths, v_end in seen:
        assert v_end is not None
        assert np.linalg.norm(v_end[0]) == pytest.approx(paths.speed[0, -1], rel=0.05)
        assert v_end[0, 0] > 0 and abs(v_end[0, 1]) < 1e-6


@pytest.mark.parametrize("end", ["far", "own"])
def test_a_deflected_ball_bounces_off_the_post(end):
    """A ball deflected straight at a post, at either goal, comes back off it instead of crossing the line."""
    consts, cc = EngineConstants(), ContactConstants()
    x0, vx = (PITCH_X - 5.0, 20.0) if end == "far" else (5.0, -20.0)
    straight = deflected_paths([[x0, POST_Y[0], 1.0]], [[vx, 0.0, 0.0]], consts)
    assert ((straight.pos[0, :, 0] > PITCH_X) | (straight.pos[0, :, 0] < 0)).any()
    bounced = deflected_paths([[x0, POST_Y[0], 1.0]], [[vx, 0.0, 0.0]], consts, cc).pos[0]
    reach = POST_RADIUS + BALL_RADIUS
    assert bounced[:, 0].max() <= PITCH_X - reach + 0.05 and bounced[:, 0].min() >= reach - 0.05
    back = bounced[-1, 0] - bounced[10, 0]
    assert back * vx < 0  # it travels back into the pitch


@pytest.mark.parametrize("end", ["far", "own"])
def test_a_ball_running_along_the_goal_line_meets_the_post(end):
    """A ball rolling parallel to the goal line inside the pitch, 0.10 m from the post axis (reach 0.17 m), never
    crosses the line but still meets the post and comes back off it."""
    consts, cc = EngineConstants(), ContactConstants()
    x0 = PITCH_X - 0.10 if end == "far" else 0.10
    at, v = [[x0, POST_Y[0] - 5.0, 0.0]], [[0.0, 15.0, 0.0]]
    straight = deflected_paths(at, v, consts).pos[0]
    assert straight[:, 1].max() > POST_Y[0] + 1.0 and np.ptp(straight[:, 0]) < 1e-6
    bounced = deflected_paths(at, v, consts, cc).pos[0]
    gap = np.sqrt((POST_RADIUS + BALL_RADIUS) ** 2 - 0.10**2)
    assert bounced[:, 1].max() <= POST_Y[0] - gap + 0.05
    assert bounced[-1, 1] < bounced[:, 1].max() - 0.5  # it travels back


def test_deflection_table_matches_direct_integration():
    """Every outgoing direction, a ball sent almost straight up or down off the bar included: the table keeps its
    flight, never a flat run at the full speed."""
    consts = EngineConstants()
    v = np.array(
        [
            [12.0, 3.0, 4.0],
            [20.0, 0.0, -2.0],
            [5.0, -5.0, 0.0],
            [-1.2, 0.0, 19.0],
            [1.5, 0.0, -19.2],
            [-6.4, 0.5, -18.3],
        ]
    )
    at = np.array(
        [
            [50.0, 30.0, 1.0],
            [60.0, 20.0, 1.5],
            [10.0, 10.0, 0.0],
            [104.9, 33.0, 2.4],
            [104.9, 33.0, 2.4],
            [104.8, 35, 2.4],
        ]
    )
    table = deflected_paths(at, v, consts)
    two_s = np.flatnonzero(SAMPLE_TIMES <= 2.0 + 1e-9)
    for i in range(len(v)):
        speed = np.linalg.norm(v[i])
        elev = math.degrees(math.atan2(v[i, 2], math.hypot(*v[i, :2])))
        direct = integrate_flight([speed], [elev], np.zeros((1, 3)), BALL_TYPES["ground"], consts, at[i, 2]).pos[0]
        heading = math.atan2(v[i, 1], v[i, 0])
        x = at[i, 0] + math.cos(heading) * direct[:, 0]
        y = at[i, 1] + math.sin(heading) * direct[:, 0]
        err = np.hypot(table.pos[i, two_s, 0] - x[two_s], table.pos[i, two_s, 1] - y[two_s])
        assert err.max() < 0.6
        assert np.abs(table.pos[i, two_s, 2] - direct[two_s, 2]).max() < 0.6


def test_fitted_tree_constants_load_from_the_constants_file(tmp_path):
    path = tmp_path / "constants.json"
    path.write_text(
        '{"reaction": 0.0, "event_trees": {"q_ctrl": [1.4, 0.0, 0.0], "held": [-0.5, -0.1, -0.4], '
        '"race": [-1.3, 0.9, -0.06], "contacts": {"parry_lambda": 0.2}}}'
    )
    tc = TreeConstants.fitted(path)
    assert tc.q_ctrl == (1.4, 0.0, 0.0) and tc.held == (-0.5, -0.1, -0.4)
    assert tc.race == (-1.3, 0.9, -0.06)
    assert tc.contacts.parry_lambda == 0.2
    assert tc.contacts.block_restitution == ContactConstants().block_restitution
    assert tc.t_up == TreeConstants().t_up


def test_identical_options_get_identical_labels(engine):
    scene = _scene([(50.0, 34.0), (70.0, 34.0)], [(60.0, 35.0), (100.0, 60.0), (104.0, GOAL_Y)], def_gk=2)
    a, b = engine.label(scene, [Option("ground", (70.0, 34.0)), Option("ground", (70.0, 34.0))])
    assert (a.p, a.v, a.c) == (b.p, b.v, b.c)


def test_one_decision_with_eight_options_and_event_trees(engine):
    """The 8-option decision of ``test_kscev`` with both trees costs at most ``TREE_COST_RATIO`` times the same
    decision without them, in CPU time, measured interleaved so machine load hits both alike."""
    rng = np.random.default_rng(5)
    att = [(60, 34), (70, 25), (72, 45), (80, 34), (55, 20), (50, 50), (40, 34), (45, 10), (45, 58), (85, 40), (5, 34)]
    dfn = [
        (66, 32),
        (75, 30),
        (76, 40),
        (82, 25),
        (82, 43),
        (85, 34),
        (70, 20),
        (70, 50),
        (90, 30),
        (90, 38),
        (103, 34),
    ]
    scene = _scene(
        att, dfn, att_vel=rng.normal(0, 3, (11, 2)), def_vel=rng.normal(0, 3, (11, 2)), att_gk=10, def_gk=10
    )
    options = [
        Option("ground", (70, 25)),
        Option("ground", (72, 45)),
        Option("driven", (80, 34)),
        Option("lofted:long", (92, 40)),
        Option("lofted:chip", (78, 34)),
        Option("curved:left", (85, 40)),
        Option("ground", (55, 20)),
        Option("shot:power"),
    ]
    plain = Engine(engine.consts, engine.model)
    times = {"trees": [], "plain": []}
    for eng in (engine, plain):
        eng.label(scene, options)
    for _ in range(10):
        for name, eng in (("trees", engine), ("plain", plain)):
            start = time.process_time()
            eng.label(scene, options)
            times[name].append(time.process_time() - start)
    assert min(times["trees"]) <= TREE_COST_RATIO * min(times["plain"])


# PRD §6.1 targets 20 ms for the whole decision; the engine without trees already needs about 41 ms of CPU time on an
# Apple M-series CPU. Measured with the trees at the cut order's 4 deflection samples and 2 interception quantiles:
# about 58 ms (8 samples and 4 quantiles: about 70 ms), 1.2 to 1.5 times the plain engine. This bound guards against
# regressions until the target is met or changed.
TREE_COST_RATIO = 1.75


def test_a_pass_cost_stays_within_the_value_cap(monkeypatch):
    """A loose ball raced into our own net costs 100; the conditional pass cost is still at most ``value_cap``."""
    scene = _scene(
        [(20.0, 34.0), (45.0, 34.0), (31.0, 37.0), (31.0, 31.0), (1.0, GOAL_Y)],
        [(30.0, 34.5), (100.0, 60.0), (104.0, GOAL_Y)],
        att_gk=4,
        def_gk=2,
    )
    # Codex round 2: this test patched race_cost and cost_opp, which sent pass_costs down a separate test-only
    # branch; a broken production cost (-999, clipped to 0) still passed. pass_costs now has one path, and the test
    # drives it through the batch it calls: every opponent ball costs far beyond the cap.
    calls = []

    def huge(futures, pts, *a, **k):
        calls.append(len(pts))
        return np.full(len(pts), 1e6)

    monkeypatch.setattr(event_trees.branch_costs, "cost_opp_multi", huge)
    label = tree_engine().label_option(scene, Option("ground", (45.0, 34.0)))
    assert calls and label.c == pytest.approx(EngineConstants().value_cap)
    assert event_trees.conditional_cost(1e6, 2.0, 95.0) == 95.0
    assert event_trees.conditional_cost(-5.0, 2.0, 95.0) == 0.0
    assert event_trees.conditional_cost(5.0, 0.0, 95.0) == 0.0


def test_a_pass_with_no_defender_in_view_is_labelled():
    """Perception can hide every defender: the touched branch has no mass and the race has an empty team."""
    scene = Scene(Team.build([(20.0, 34.0), (45.0, 34.0), (1.0, GOAL_Y)], gk=2), Team.build([]), 0)
    label = tree_engine().label_option(scene, Option("ground", (45.0, 34.0)))
    assert label.feasible and 0.9 < label.p <= 1.0 and label.c == 0.0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


def test_a_fitted_race_splits_each_claim_by_its_margin_and_the_ball_speed():
    """Without a fitted race each claim goes by the arrival logistic; a fitted race replaces it with
    ``sigmoid(a + b margin + c (speed - 10))`` and moves no mass in or out of the race."""
    consts = EngineConstants()
    margin, speed = np.array([-1.0, 0.0, 2.0]), np.array([4.0, 10.0, 16.0])
    logistic = 1 / (1 + np.exp(-math.pi / math.sqrt(3) * margin / consts.timing_scale))
    np.testing.assert_allclose(race_share(margin, speed, consts, None), logistic)
    a, b, c = -1.3, 0.9, -0.06
    want = 1 / (1 + np.exp(-(a + b * margin + c * (speed - 10.0))))
    np.testing.assert_allclose(race_share(margin, speed, consts, (a, b, c)), want)
    # Our attacker stands on the ball's line, far ahead of the defender: the arrival logistic gives us the ball, a
    # fitted race that ignores the margin gives us sigmoid(-3) of it.
    scene = _scene([(30.0, 10.0), (62.0, 34.0)], [(45.0, 60.0), (104.0, GOAL_Y)], def_gk=1)
    path = np.stack([np.linspace(60.0, 66.0, 13), np.full(13, 34.0), np.zeros(13)], -1)[None]
    balls = LooseBalls(path, 1.0 + np.arange(13)[None] * 0.1, np.array([1.0]), np.array([1.0]), np.array([False]),
                       [None])  # fmt: skip
    arrival = loose_ball_race(FrameFuture(scene), balls, consts)
    fitted = loose_ball_race(FrameFuture(scene), balls, consts, (-3.0, 0.0, 0.0))
    assert arrival.p_us.sum() > 0.95
    assert fitted.p_us.sum() == pytest.approx(1 / (1 + np.exp(3.0)), abs=1e-6)
    assert fitted.p_us.sum() + fitted.p_them.sum() == pytest.approx(arrival.p_us.sum() + arrival.p_them.sum())


def test_a_save_on_the_plane_carries_its_point_and_time_into_the_keepers_state():
    consts = EngineConstants()
    # Touched 1.0 m to his side at 1.2 s, later than his dive alone would end: he is still diving at the touch.
    keeper = KeeperState((101.0, GOAL_Y), 1.0, consts, 0.9, (101.0, GOAL_Y + 1.0), 1.2)
    assert keeper.dive_end == pytest.approx(1.2)
    assert keeper.free_time == pytest.approx(1.2 + 0.9)
    assert keeper.landing[0] == pytest.approx(101.0)


def test_a_parried_shot_puts_the_keeper_where_and_when_he_saved_it(monkeypatch):
    # A placed shot from 24 m at an off-line keeper, 1 m to his side: the ball reaches his plane after his dive.
    seen = []
    original = event_trees.loose_ball_race

    def record(future, balls, consts, race):
        seen.append(balls)
        return original(future, balls, consts, race)

    monkeypatch.setattr(event_trees, "loose_ball_race", record)
    scene = _keeper_scene((PITCH_X - 24.0, GOAL_Y), keeper=(101.0, GOAL_Y))
    _shot_tree(scene, Option("shot:placed", (GOAL_Y + 1.0, 0.5)))
    keepers = [(k, t) for balls in seen for k, t in zip(balls.keeper, balls.start, strict=True) if k is not None]
    assert keepers
    for keeper, t_touch in keepers:
        assert keeper.dive_end >= t_touch - 1e-9
        assert keeper.landing[0] == pytest.approx(101.0)


def _mirrored(scene: Scene) -> Scene:
    def flip(team):
        return replace(team, pos=team.pos * [1.0, -1.0] + [0.0, PITCH_Y], vel=team.vel * [1.0, -1.0])

    return Scene(flip(scene.attackers), flip(scene.defenders), scene.passer, scene.offside_line)


def _mirrored_option(option: Option) -> Option:
    swap = {"curved:left": "curved:right", "curved:right": "curved:left"}
    name = swap.get(option.ball_type, option.ball_type)
    if option.aim is None:
        return Option(name)
    if option.ball_type.startswith("shot"):
        return Option(name, (PITCH_Y - option.aim[0], option.aim[1]))  # a goal-mouth point (y, z)
    return Option(name, (option.aim[0], PITCH_Y - option.aim[1]))


def test_an_exactly_reflected_scene_gets_the_same_labels():
    # With value grids symmetric across the pitch's long axis, P, V and C must not depend on which side play is on:
    # contact strata take both angle signs and shot branches walk their paths by lateral offset both ways.
    vm = ValueModel()
    sym = ValueModel(*((g + g[:, ::-1]) / 2 for g in (vm.xt, vm.z_v, vm.z_c)))
    engine = tree_engine(EngineConstants(), sym)
    rng = np.random.default_rng(1)
    for _ in range(4):
        att = rng.uniform((50, 8), (100, 60), (11, 2))
        dfn = rng.uniform((55, 8), (103, 60), (11, 2))
        dfn[-1] = (103.5, GOAL_Y + rng.normal(0, 2))
        scene = Scene(Team.build(att, rng.normal(0, 2, (11, 2))), Team.build(dfn, rng.normal(0, 2, (11, 2)), gk=10), 0)
        options = [
            Option("ground", tuple(att[1])),
            Option("driven", tuple(att[2])),
            Option("lofted:long", tuple(att[3])),
            Option("curved:left", tuple(att[4])),
            Option("shot:placed"),
            Option("shot:power"),
            Option("shot:placed", (36.0, 0.8)),
        ]
        a = np.array([[x.p, x.v, x.c, x.ev] for x in engine.label(scene, options)])
        b = [[x.p, x.v, x.c, x.ev] for x in engine.label(_mirrored(scene), [_mirrored_option(o) for o in options])]
        np.testing.assert_allclose(b, a, atol=1e-9)


def test_scene_chirality_flips_under_the_reflection_and_breaks_on_line_ties():
    rng = np.random.default_rng(7)
    scene = Scene(
        Team.build(rng.uniform(20, 60, (4, 2)), rng.normal(0, 2, (4, 2))), Team.build([[40, 34], [50, 30]]), 0
    )
    assert event_trees.scene_chirality(scene) == -event_trees.scene_chirality(_mirrored(scene))
    symmetric = Scene(Team.build([[40, 30], [40, 38]]), Team.build([[50, 34]]), 0)
    assert event_trees.scene_chirality(symmetric) == 1.0
    # A body on the ball's line takes the tie value; off the line the cross product decides.
    v, ball = np.array([[10.0, 0.0]] * 3), np.array([[40.0, 34.0]] * 3)
    body = np.array([[41.0, 34.0], [41.0, 33.0], [41.0, 35.0]])
    assert event_trees.side_sign(v, ball, body, [-1.0, -1.0, -1.0]).tolist() == [-1.0, 1.0, -1.0]
    assert event_trees.side_sign(v, ball, body, 1.0).tolist() == [1.0, 1.0, -1.0]


def test_a_defender_on_the_balls_line_gets_the_same_cost_in_the_reflected_scene():
    # Codex round 2 (physics_edge): a pass along y = 34 through a defender on that line. The leg's angle node had
    # the same sign in both scenes, so the reflected touch turned the same way and C changed (0.703 -> 0.651).
    vm = ValueModel()
    sym = ValueModel(*((g + g[:, ::-1]) / 2 for g in (vm.xt, vm.z_v, vm.z_c)))
    engine = tree_engine(EngineConstants(), sym)
    dx = 27.468370267103225
    scene = _scene(
        [[dx, 34], [dx + 22, 34], [dx + 8, 20]], [[dx + 8, 34], [dx + 16, 31.1838], [96, 34], [102, 34]], def_gk=3
    )
    option = Option("ground", (dx + 22, 34))
    a, b = engine.label_option(scene, option), engine.label_option(_mirrored(scene), option)
    assert 0 < a.p < 1
    np.testing.assert_allclose([b.p, b.v, b.c, b.ev], [a.p, a.v, a.c, a.ev], atol=1e-9)


def test_a_wide_parry_leaves_the_keeper_where_he_touched_the_ball():
    # Codex round 2: a save 4 m to his side (past his 3.1 m dive reach) put him back at 3.1 m on landing.
    consts = EngineConstants()
    keeper = KeeperState((101.0, GOAL_Y), 4.0, consts, 0.9, (101.0, GOAL_Y + 4.0), 1.3125)
    assert keeper.landing.tolist() == [101.0, GOAL_Y + 4.0]
    reflected = KeeperState((101.0, GOAL_Y), -4.0, consts, 0.9, (101.0, GOAL_Y - 4.0), 1.3125)
    assert reflected.landing.tolist() == [101.0, GOAL_Y - 4.0]

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
