"""Gate 1a check 5 (event shares): the measured outcome rules on synthetic tracks and the simulated shares on
hand-built trees."""

from types import SimpleNamespace

import numpy as np
import pytest

from halo_sport import event_shares as es
from halo_sport import gate1a_movement as gm
from halo_sport import tracking_data as td
from halo_sport.contacts import ContactConstants
from halo_sport.event_trees import (
    EventTrees,
    LooseBalls,
    ShotTree,
    TreeConstants,
    clearance_chance,
    clearance_features,
    loose_ball_race,
)
from halo_sport.kscev import GOAL_Y, PITCH_X, PITCH_Y, Engine, EngineConstants, Option, Scene, Team
from halo_sport.scene_future import FrameFuture
from halo_sport.validation_stats import wilson

FPS = 25.0


def _track(ball: np.ndarray, pos: np.ndarray, team=(0, 1, 1)) -> td.Tracking:
    n, players = pos.shape[:2]
    return td.Tracking(
        source="idsse",
        match_id="synthetic",
        fps=FPS,
        period=np.ones(n, np.int8),
        ball=ball.astype(np.float32),
        pos=pos.astype(np.float32),
        detected=np.ones((n, players), bool),
        player_ids=np.array([str(i) for i in range(players)]),
        team=np.array(team, np.int8),
        is_gk=np.zeros(players, bool),
        group=np.array(["midfield"] * players),
    )


def _rebound_track(attacker_at: float, defender_at: float) -> td.Tracking:
    """A ball rolling along +x at 5 m/s from a blocker at x = 50 (frame 0), with one attacker and one defender
    waiting on its line at the given x."""
    n = 100
    t = np.arange(n) / FPS
    ball = np.stack([50.0 + 5.0 * t, np.full(n, 34.0), np.zeros(n)], -1)
    pos = np.zeros((n, 3, 2))
    pos[:, 0] = (attacker_at, 34.0)
    pos[:, 1] = (defender_at, 34.0)
    pos[:, 2] = (50.0, 34.0)  # the blocker stays put
    return _track(ball, pos)


def test_the_first_player_to_reach_a_rebound_wins_it():
    tr = _rebound_track(attacker_at=55.0, defender_at=60.0)
    assert es._recovery(tr, np.ones(100, bool), 0, 2, 1, 1, EngineConstants()) == 0
    tr = _rebound_track(attacker_at=60.0, defender_at=55.0)
    assert es._recovery(tr, np.ones(100, bool), 0, 2, 1, 1, EngineConstants()) == 1


def test_an_official_on_the_ball_line_wins_no_rebound_and_is_no_opponent():
    # The official (team -1) stands first on the ball's line; the attacker at x = 60 wins the rebound.
    n = 100
    t = np.arange(n) / FPS
    ball = np.stack([50.0 + 5.0 * t, np.full(n, 34.0), np.zeros(n)], -1)
    pos = np.zeros((n, 4, 2))
    pos[:, 0] = (60.0, 34.0)
    pos[:, 1] = (90.0, 34.0)
    pos[:, 2] = (50.0, 34.0)
    pos[:, 3] = (55.0, 34.0)
    tr = _track(ball, pos, team=(0, 1, 1, -1))
    assert not td.reaching(tr, 25, 1, 1, EngineConstants())[3]
    assert es._recovery(tr, np.ones(n, bool), 0, 2, 1, 1, EngineConstants()) == 0
    # Measured from the attackers' side at frame 25 (ball at x = 55), the official is not the nearest opponent.
    assert es.measured_contact(tr, 25, 0, 1) == es.measured_contact(_track(ball, pos[:, :3]), 25, 0, 1)


def test_the_blocker_counts_only_after_his_own_contact_and_a_dead_ball_ends_the_race():
    tr = _rebound_track(attacker_at=90.0, defender_at=90.0)
    # The ball starts at the blocker: his reach in the first CONTACT_ACTION_S is his contact, not a recovery.
    assert es._recovery(tr, np.ones(100, bool), 0, 2, 1, 1, EngineConstants()) is None
    tr = _rebound_track(attacker_at=60.0, defender_at=90.0)
    alive = np.ones(100, bool)
    alive[10:] = False
    assert es._recovery(tr, alive, 0, 2, 1, 1, EngineConstants()) is None


def test_shot_aim_reads_the_launch_before_a_block():
    """A shot from (85, 30) at 20 m/s along +x and 2 m/s along +y, blocked 0.08 s later: the ball comes back at 10
    m/s. The launch comes from the flight before the block, so the shot keeps its aim."""
    n = 40
    t = np.arange(n) / FPS
    ball = np.stack([85.0 + 20.0 * t, 30.0 + 2.0 * t, np.full(n, 0.3)], -1)
    hit = 2
    back = t[hit:] - t[hit]
    ball[hit:, 0] = ball[hit, 0] - 10.0 * back
    ball[hit:, 1] = ball[hit, 1] - 1.0 * back
    tr = _track(ball, np.full((n, 3, 2), 50.0))
    aim = es.shot_aim(tr, 0, 1)
    assert aim is not None
    speed, (y, _) = aim
    assert y == pytest.approx(32.0, abs=0.05)
    assert speed == pytest.approx(np.hypot(20.0, 2.0), rel=0.05)


def test_shot_aim_reads_the_launch_before_a_vertical_deflection():
    """A shot from (95, 30) at 20 m/s along +x, rising at 3 m/s, flicked up 0.08 s later to rise at 15 m/s with its
    ground track unchanged: the crossing height (0.5 s on) comes from the flight before the flick."""
    n = 40
    t = np.arange(n) / FPS
    ball = np.stack([95.0 + 20.0 * t, np.full(n, 30.0), 0.3 + 3.0 * t - 4.905 * t**2], -1)
    hit = 2
    after = t[hit:] - t[hit]
    ball[hit:, 2] = ball[hit, 2] + 15.0 * after - 4.905 * after**2
    tr = _track(ball, np.full((n, 3, 2), 50.0))
    _, (y, z) = es.shot_aim(tr, 0, 1)
    assert y == pytest.approx(30.0, abs=0.05)
    assert z == pytest.approx(0.3 + 3.0 * 0.5 - 4.905 * 0.25, abs=0.15)


def _rolled_shot(roll: int, n: int = 40) -> np.ndarray:
    """A ball rolling at 1 m/s along -y for ``roll`` frames, then struck from there at 20 m/s along +x and 2 m/s along
    +y, rising at 3 m/s."""
    ball = np.zeros((n, 3))
    ball[: roll + 1] = np.stack([np.full(roll + 1, 85.0), 30.0 - np.arange(roll + 1) / FPS, np.zeros(roll + 1)], -1)
    t = np.arange(n - roll) / FPS
    x0, y0 = ball[roll, :2]
    ball[roll:] = np.stack([x0 + 20.0 * t, y0 + 2.0 * t, 3.0 * t - 4.905 * t**2], -1)
    return ball


@pytest.mark.parametrize("roll", [1, 2, 3])
def test_shot_aim_reads_the_launch_from_the_strike_not_the_roll_before_it(roll):
    """The kick frame lies a few frames before the strike: the launch is read from the strike on, so the slow roll
    before it neither turns the launch nor loses the shot."""
    ball = _rolled_shot(roll)
    tr = _track(ball, np.full((len(ball), 3, 2), 50.0))
    aim = es.shot_aim(tr, 0, 1)
    assert aim is not None
    speed, (y, z) = aim
    y0 = ball[roll, 1]
    t_line = (PITCH_X - 85.0) / 20.0
    assert y == pytest.approx(y0 + 2.0 * t_line, abs=0.1)
    assert z == pytest.approx(np.clip(3.0 * t_line - 4.905 * t_line**2, 0.05, 4.0), abs=0.15)
    assert speed == pytest.approx(np.sqrt(20.0**2 + 2.0**2 + 3.0**2), rel=0.05)


def test_shot_aim_reads_past_one_jump_in_the_tracking():
    """One step of the struck ball jumps 1.5 m sideways (a tracking glitch) and the next comes back: the launch is
    read from the flight around it, not from the glitch."""
    ball = _rolled_shot(2)
    ball[4, 1] += 1.5
    tr = _track(ball, np.full((len(ball), 3, 2), 50.0))
    speed, (y, _) = es.shot_aim(tr, 0, 1)
    assert y == pytest.approx(ball[2, 1] + 2.0 * (PITCH_X - 85.0) / 20.0, abs=0.3)
    assert speed == pytest.approx(np.sqrt(20.0**2 + 2.0**2 + 3.0**2), rel=0.1)


def _struck_then_touched(roll: int, contact: int | None, n: int = 16) -> np.ndarray:
    """Review round 4 case: a ball rolling 1 m/s along -y for ``roll`` frames from (98, 31), struck at 25 m/s along
    +x rising at 3 m/s, and ``contact`` frames after the strike turned to 10 m/s along +x and 12 m/s along +y."""
    k = np.arange(n)
    contact = 99 if contact is None else contact
    pre = np.maximum(0, np.minimum(k - roll, contact)) / FPS
    post = np.maximum(0, k - roll - contact) / FPS
    return np.c_[
        98.0 + 25 * pre + 10 * post,
        31.0 - np.minimum(k, roll) / FPS + 12 * post,
        0.3 + 3 * (pre + post) - 0.5 * es.GRAVITY * (pre + post) ** 2,
    ]


@pytest.mark.parametrize("roll", [0, 1, 2, 3])
@pytest.mark.parametrize("contact", [None, 1, 2])
def test_shot_aim_stops_the_launch_window_at_a_contact_one_step_after_the_strike(roll, contact):
    """A block 0.04 s after the strike no longer sets the launch: the aim is the strike's (31.00 m, not 38.20 m)."""
    ball = _struck_then_touched(roll, contact)
    aim = es.shot_aim(_track(ball, np.full((len(ball), 3, 2), 50.0)), 0, 1)
    assert aim is not None
    speed, (y, z) = aim
    assert y == pytest.approx(31.0 - roll / FPS, abs=1e-6)
    assert speed == pytest.approx(np.hypot(25.0, 3.0), rel=1e-6)


def test_a_share_with_no_real_event_is_reported_unavailable():
    """A branch no real event takes (no rebound goal among the recoveries, say) has no simulated mean or interval;
    the log says so instead of failing."""
    empty = es._share([])
    assert "unavailable" in es.share_line("rebound_goal", empty)
    full = es._share([(True, 0.4, "m1"), (False, 0.4, "m1"), (False, 0.4, "m2")])
    assert "simulated 0.400, measured 1/3" in es.share_line("corner_after_shot", full)


def test_a_ball_above_the_playable_height_is_not_reached_except_by_the_keeper_in_his_box():
    """The engine's height rule on the measured side: at 2.4 m only the defending keeper inside his own box reaches
    the ball; the same ball outside the box, or at an outfield player, passes over."""
    consts = EngineConstants()
    pos = np.array([[[PITCH_X - 5.0, GOAL_Y]] * 3, [[60.0, GOAL_Y]] * 3], float)  # all three players at the ball
    ball = np.array([[PITCH_X - 5.0, GOAL_Y, 2.4], [60.0, GOAL_Y, 2.4]])
    tr = _track(ball, pos)
    tr.is_gk[1] = True
    assert td.reaching(tr, 0, 1, 1, consts).tolist() == [False, True, False]
    assert not td.reaching(tr, 1, 1, 1, consts).any()
    # Attacking towards x = 0, the same spot is the far end: the keeper is outside his box.
    assert not td.reaching(tr, 0, 1, -1, consts).any()
    tr.ball[:, 2] = 1.9
    assert td.reaching(tr, 0, 1, 1, consts).all()


def test_shot_aim_projects_the_first_flight_to_the_goal_line():
    n = 40
    t = np.arange(n) / FPS
    # From (85, 30) at 20 m/s along +x and 2 m/s along +y, rising at 3 m/s.
    ball = np.stack([85.0 + 20.0 * t, 30.0 + 2.0 * t, 3.0 * t - 4.905 * t**2], -1)
    tr = _track(ball, np.full((n, 3, 2), 50.0))
    speed, (y, z) = es.shot_aim(tr, 0, 1)
    assert y == pytest.approx(32.0, abs=0.05)
    assert z == pytest.approx(3.0 - 4.905, abs=0.15) or z == pytest.approx(0.05)
    assert speed == pytest.approx(np.sqrt(20.0**2 + 2.0**2 + 3.0**2), rel=0.05)
    # Turned: the same flight towards x = 0 is a shot when the team attacks with sign -1, none with +1.
    back = ball.copy()
    back[:, 0] = PITCH_X - back[:, 0]
    back[:, 1] = 2 * GOAL_Y - back[:, 1]
    tr = _track(back, np.full((n, 3, 2), 50.0))
    assert es.shot_aim(tr, 0, -1)[1][0] == pytest.approx(32.0, abs=0.05)
    assert es.shot_aim(tr, 0, 1) is None


def test_summarize_counts_each_share_inside_its_branch():
    passes = [
        ({"match_id": "a", "intercepted": True, "clean": True, "loose": False, "recovered_own": None,
          "out_of_play": False},
         {"clean_interception": 0.8, "loose_recovery_own": 0.3, "out_of_play_pass": 0.1}),
        ({"match_id": "b", "intercepted": True, "clean": False, "loose": True, "recovered_own": True,
          "out_of_play": False},
         {"clean_interception": 0.6, "loose_recovery_own": 0.5, "out_of_play_pass": 0.2}),
        ({"match_id": "b", "intercepted": False, "clean": None, "loose": False, "recovered_own": None,
          "out_of_play": True},
         {"clean_interception": None, "loose_recovery_own": 0.4, "out_of_play_pass": 0.3}),
    ]  # fmt: skip
    shots = [
        ({"match_id": "a", "branch": "blocked", "near": True, "corner": False, "attacker_recovery": True, "rebound_goal": True},
         {"corner_after_shot": 0.1, "recovery_blocked": 0.4, "rebound_goal_blocked": 0.2}),
        ({"match_id": "b", "branch": "saved", "near": False, "corner": True, "attacker_recovery": None, "rebound_goal": None},
         {"corner_after_shot": 0.3, "recovery_parried": 0.2, "rebound_goal_parried": 0.1}),
    ]  # fmt: skip
    s = es.summarize(passes, shots)
    assert (s["clean_interception"]["measured_k"], s["clean_interception"]["measured_n"]) == (1, 2)
    assert s["clean_interception"]["simulated"] == pytest.approx(0.7)
    assert (s["loose_recovery_own"]["measured_k"], s["loose_recovery_own"]["measured_n"]) == (1, 1)
    assert s["loose_recovery_own"]["simulated"] == pytest.approx(0.5)
    assert (s["out_of_play_pass"]["measured_k"], s["out_of_play_pass"]["measured_n"]) == (1, 3)
    assert (s["corner_after_shot"]["measured_k"], s["corner_after_shot"]["measured_n"]) == (1, 2)
    assert s["attacker_recovery_block_near"]["measured_n"] == 1
    assert s["attacker_recovery_save_far"]["measured_n"] == 0  # a held or dead-ball save has no recovery
    assert (s["rebound_goal"]["measured_k"], s["rebound_goal"]["simulated"]) == (1, pytest.approx(0.2))
    assert s["clean_interception"]["ci_wilson"] == list(wilson(1, 2))
    # Two matches, one clean (a) and one not (b): resampling whole matches gives shares 0, 0.5 or 1 only.
    assert s["clean_interception"]["ci"] == [0.0, 1.0]
    assert s["clean_interception"]["by_match"] == {"a": [1, 1], "b": [0, 1]}
    assert s["clean_interception"]["inside"]


def test_share_ci_resamples_whole_matches():
    rows = [(True, 0.5, "a")] * 50 + [(False, 0.5, "b")] * 50
    one_match_each = es._share(rows)
    assert one_match_each["ci"] == [0.0, 1.0]  # the matches disagree completely
    lo, hi = one_match_each["ci_wilson"]
    assert hi - lo < 0.25  # the event-level interval ignores that


def test_the_refit_score_prefers_the_measured_share():
    shares = {"x": {"simulated": 0.3, "measured_k": 30, "measured_n": 100}}
    best = es._fit_score(shares, ["x"])
    for other in (0.1, 0.25, 0.35, 0.6):
        assert es._fit_score({"x": {**shares["x"], "simulated": other}}, ["x"]) < best


def test_pass_shares_split_the_tree_masses():
    scene = Scene(
        Team.build([(50.0, 34.0), (70.0, 34.0)]), Team.build([(60.0, 35.0), (100.0, 60.0), (104.0, GOAL_Y)], gk=2), 0
    )
    trees = es.RecordedTrees(TreeConstants())
    Engine(EngineConstants(), trees=trees).label_option(scene, Option("ground", (70.0, 34.0)))
    tree = EventTrees(TreeConstants()).pass_trees(*trees.pass_inputs[0])
    got = es.pass_shares(tree)
    clean = tree.clean_mass[tree.clean_owner == 0].sum()
    assert got["clean_interception"] == pytest.approx(clean / (clean + tree.loose_mass[0][0]))
    us, them = tree.race.p_us.sum(), tree.race.p_them.sum()
    assert got["loose_recovery_own"] == pytest.approx(us / (us + them))
    assert 0.0 <= got["out_of_play_pass"] <= 1.0
    # The per-branch diagnostics split the same in-play loose mass, and our share is its mass-weighted mean.
    names = ("touched", "heavy", "unclaimed")
    masses = np.array([got[f"loose_mass_{b}"] for b in names])
    assert masses.sum() == pytest.approx(us + them)
    shares = [got[f"loose_us_{b}"] or 0.0 for b in names]
    assert float(np.dot(shares, masses)) == pytest.approx(us)


def test_a_clearance_takes_its_share_of_the_loose_touch_and_leaves_where_the_deflection_does():
    """The clearance takes ``c`` of the uncontrolled mass only: the clean mass is the whole ``w q``. It takes from
    each deflected path that leaves the pitch, at that path's own mass: some but not all of the four equal paths
    (each a quarter of the uncontrolled mass ``w (1 - q)``, ``q`` = 0.75) leave, so even a sure clearance takes
    only their quarters. Each cleared ball leaves where its path crosses a line, never at a nearest-line guess."""
    scene = Scene(
        Team.build([(50.0, 34.0), (70.0, 34.0)]), Team.build([(60.0, 35.0), (100.0, 60.0), (104.0, GOAL_Y)], gk=2), 0
    )
    trees = es.RecordedTrees(TreeConstants())
    Engine(EngineConstants(), trees=trees).label_option(scene, Option("ground", (70.0, 34.0)))
    bare = EventTrees(TreeConstants()).pass_trees(*trees.pass_inputs[0])
    clearing = TreeConstants(clearance=(-1.0, 0.0, 0.0, 0.0))
    tree = EventTrees(clearing).pass_trees(*trees.pass_inputs[0])
    c = 1.0 / (1.0 + np.exp(1.0))
    uncontrolled = bare.loose_mass[0][0]
    n = TreeConstants().deflection_samples
    _, _, _, outcome, rows = trees.pass_inputs[0]
    # The interception mass depends on the launch the engine chooses; the split of it does not.
    intercept = float(outcome.intercept[rows[0]].sum())
    assert intercept > 0.1 and uncontrolled == pytest.approx(0.25 * intercept)
    leaving = len(bare.clear_mass)
    assert 0 < leaving < n
    out = leaving * uncontrolled / n
    assert bare.clearable[0] == pytest.approx(out)
    assert tree.clean_mass.sum() == pytest.approx(bare.clean_mass.sum())
    assert tree.clear_mass.sum() == pytest.approx(c * out)
    assert tree.loose_mass[0][0] == pytest.approx(uncontrolled - c * out)
    sure = EventTrees(TreeConstants(clearance=(20.0, 0.0, 0.0, 0.0))).pass_trees(*trees.pass_inputs[0])
    assert sure.clear_mass.sum() == pytest.approx(out)
    # Every exit is on a line of the pitch, and the costs read them as the opponent's last touch.
    x, y = tree.clear_points.T
    on_line = np.isclose(x, 0) | np.isclose(x, PITCH_X) | np.isclose(y, 0) | np.isclose(y, PITCH_Y)
    assert on_line.all() and len(x) > 0
    assert set(tree.clear_line) <= {"far_line", "own_line", "side_line", "goal_for", "goal_against"}
    got, before = es.pass_shares(tree), es.pass_shares(bare)
    assert got["out_of_play_pass"] > before["out_of_play_pass"]
    assert before["clearable"] == pytest.approx(out / (bare.clean_mass.sum() + uncontrolled))
    reached = bare.clean_mass.sum() + uncontrolled
    assert before["defender_touch"] == pytest.approx(reached / (reached + sum(bare.loose_mass[0][1:])))


def test_a_touch_whose_deflections_stay_on_the_pitch_is_never_cleared():
    """Without a deflected path off the pitch there is no exit to clear over: the uncontrolled mass stays loose. A
    dead leg (restitution 0.1) keeps every deflection of a short midfield pass on the pitch."""
    scene = Scene(Team.build([(45.0, 34.0), (53.0, 34.0)]), Team.build([(49.0, 34.4), (104.0, GOAL_Y)], gk=1), 0)
    trees = es.RecordedTrees(TreeConstants())
    Engine(EngineConstants(), trees=trees).label_option(scene, Option("ground", (53.0, 34.0)))
    dead = TreeConstants(clearance=(5.0, 0.0, 0.0, 0.0), contacts=ContactConstants(leg_restitution=0.1))
    tree = EventTrees(dead).pass_trees(*trees.pass_inputs[0])
    assert tree.loose_mass[0][0] > 1e-2
    assert tree.clearable[0] == 0.0 and tree.clear_mass.sum() == 0.0
    assert es.pass_shares(tree)["clearable"] is None


def test_the_clearance_fit_recovers_a_known_logit_from_the_clearable_share():
    """``P(out) = u + c (v - u)``: the clearance moves only the clearable share ``v``; rows with nothing clearable
    (``clearable`` ``None``) leave the ball out at the touched rate ``u`` whatever ``c`` is."""
    rng = np.random.default_rng(0)
    n = 6000
    goal = rng.uniform(5.0, 60.0, n)
    feats = np.stack([goal, rng.uniform(0.0, 2.0, n), rng.uniform(0.5, 10.0, n)], -1)
    truth = (1.0, -0.08, 0.0, 0.0)
    c = clearance_chance(feats, TreeConstants(clearance=truth))
    u = np.full(n, 0.1)
    v = np.where(np.arange(n) % 5 == 0, np.nan, 0.6)
    out = rng.random(n) < np.where(np.isnan(v), u, u + c * (v - u))
    passes = [
        (
            {"cleared": bool(o), "contact": tuple(f), "match_id": f"m{i % 6}"},
            {"touched_exit": 0.1, "clearable": None if np.isnan(vi) else 0.6},
        )
        for i, (o, f, vi) in enumerate(zip(out, feats, v, strict=True))
    ]
    logit, report = es.fit_clearance(passes)
    assert report["model"] in ("goal", "goal+height", "goal+height+pressure")
    assert logit[0] == pytest.approx(1.0, abs=0.3) and logit[1] == pytest.approx(-0.08, abs=0.015)
    assert report["fitted_out_share"] == pytest.approx(out.mean(), abs=0.01)


def test_clearance_features_measure_from_the_defenders_own_goal():
    f = clearance_features(np.array([PITCH_X - 3.0]), np.array([GOAL_Y + 4.0]), np.array([0.5]), np.array([30.0]))
    np.testing.assert_allclose(f, [[5.0, 0.5, 10.0]])


def test_a_block_over_the_goal_line_is_a_corner_share():
    scene = Scene(Team.build([(90.0, 34.0), (60.0, 10.0)]), Team.build([(30.0, 60.0), (104.0, GOAL_Y)], gk=1), 0)
    pos = np.stack([np.linspace(100.0, 108.0, 17), np.full(17, 20.0), np.full(17, 1.0)], -1)[None]
    balls = LooseBalls(pos, 0.5 + np.arange(17)[None] * 0.1, np.array([0.5]), np.array([0.25]), np.array([False]),
                       [None])  # fmt: skip
    race = loose_ball_race(FrameFuture(scene), balls, EngineConstants())
    tree = ShotTree([("wide", 0.75, 0.0)], [("blocked", 0, 1, 0.25)], race)
    got = es.shot_shares(tree)
    # Nobody gets near the ball before it crosses the line: all but a logistic tail of the block is a corner.
    assert got["corner_after_shot"] == pytest.approx(0.25, abs=1e-3)
    assert got["branch_blocked"] == pytest.approx(0.25)
    assert got["branch_wide"] == pytest.approx(0.75)


def test_a_shot_simulation_never_reads_its_recorded_outcome(monkeypatch):
    """The same shot recorded as blocked, saved or missed gets the same simulated shares."""
    scene = Scene(
        Team.build([(PITCH_X - 18.0, GOAL_Y), (95.0, 40.0)]),
        Team.build([(PITCH_X - 12.0, GOAL_Y + 1.0), (20.0, 60.0), (PITCH_X - 1.0, GOAL_Y)], gk=2),
        0,
    )
    monkeypatch.setattr(es.gm, "query_at", lambda *a: SimpleNamespace(scene=scene))
    tcs = [TreeConstants()]

    def shares(branch):
        shot = es.FailedShot("m", 0, 0, 1, 20.0, (GOAL_Y + 3.0, 0.6), branch, None, True, False, None, None)
        return es.simulate_shot(shot, tcs, None)

    blocked = shares("blocked")
    assert blocked is not None
    assert shares("missed") == blocked
    assert shares("saved") == blocked


def test_the_failed_pass_check_counts_only_unsuccessful_passes(monkeypatch):
    """A completed pass a defender touched on its way does not take the failure tree, so the check skips it."""
    n = 60
    ball = np.zeros((n, 3))
    ball[:, 0] = np.linspace(40.0, 60.0, n)
    ball[:, 1] = GOAL_Y
    pos = np.zeros((n, 3, 2))
    pos[:, 0] = (40.0, GOAL_Y)
    pos[:, 1] = (50.0, GOAL_Y + 1.0)
    pos[:, 2] = (60.0, GOAL_Y)
    track = _track(ball, pos, team=(0, 1, 0))

    def poss(outcome):
        return [
            es.Possession(0, 10, 0, 0, "pass", outcome, "", 1),
            es.Possession(20, 40, 1 if outcome == "unsuccessful" else 2, 1 if outcome == "unsuccessful" else 0,
                          "pass", "successful", "", 1),
            es.Possession(41, 50, 2, 0, "pass", "successful", "", 1),
        ]  # fmt: skip

    monkeypatch.setattr(es, "first_touch", lambda *a, **k: 15)
    monkeypatch.setattr(es, "possessions", lambda m, t: poss("successful"))
    assert es.failed_passes("synthetic", track, 4.0) == []
    monkeypatch.setattr(es, "possessions", lambda m, t: poss("unsuccessful"))
    assert len(es.failed_passes("synthetic", track, 4.0)) == 1


def _race_contact_track() -> td.Tracking:
    """A pass released at frame 10 that a defender reaches at frame 30, x = 60, where the ball rolls on along +x at
    5 m/s. The defender (column 1) stands at x = 20 at the release and is on the ball's line at x = 63 by the reach;
    our attacker (column 2) waits at x = 75."""
    n = 80
    f = np.arange(n)
    ball = np.zeros((n, 3))
    ball[:, 0] = np.where(f < 30, 40.0 + (f - 10).clip(0) * 1.0, 60.0 + (f - 30) * 5.0 / FPS)
    ball[:, 1] = GOAL_Y
    pos = np.zeros((n, 3, 2))
    pos[:, 0] = (40.0, GOAL_Y - 10.0)
    pos[:, 1, 0] = np.where(f < 10, 20.0, np.minimum(20.0 + (f - 10) * 43.0 / 20.0, 63.0))
    pos[:, 1, 1] = GOAL_Y
    pos[:, 2] = (75.0, GOAL_Y)
    return _track(ball, pos, team=(0, 1, 0))


def _race_query(track: td.Tracking) -> gm.MovementQuery:
    scene = Scene(Team.build([(40.0, GOAL_Y - 10.0), (75.0, GOAL_Y)]), Team.build([(20.0, GOAL_Y)]), 0)
    times = np.arange(0.0, 2.0, 0.1)
    xyz = track.ball[10 + np.rint(times * FPS).astype(int)].astype(float)
    return gm.MovementQuery(scene, track, 10, 1, np.array([0, 2]), np.array([1]), times, xyz)


def test_a_race_contact_races_the_measured_players_from_the_reach(monkeypatch):
    """The race starts from the tracked scene at the reach, not from the release: the defender who ran onto the
    ball's line claims it first, though at the release he stood 40 m away."""
    track = _race_contact_track()
    monkeypatch.setattr(es, "first_reach", lambda tr, start, end, team, sign, consts: 30 if team == 1 else None)
    monkeypatch.setattr(es.gm, "query_at", lambda m, frame, kicker, sign: _race_query(track))
    monkeypatch.setattr(
        es,
        "possessions",
        lambda m, t: [
            es.Possession(0, 10, 0, 0, "pass", "unsuccessful", "", 1),
            es.Possession(45, 60, 2, 0, "pass", "successful", "", 1),
        ],
    )
    (contact,) = es.race_contacts("synthetic", track)
    assert contact.frame == 30 and contact.winner == "us"
    assert contact.speed == pytest.approx(5.0, rel=0.2)
    new, margin = np.array(contact.new), np.array(contact.margin)
    # The defender claims nearly all of the ball as it reaches him: our best player trails him by seconds.
    assert new.max() > 0.9 and margin[new.argmax()] < -1.0
    # A reach the defender's team keeps is a clean interception, not a loose ball.
    monkeypatch.setattr(
        es,
        "possessions",
        lambda m, t: [
            es.Possession(0, 10, 0, 0, "pass", "unsuccessful", "", 1),
            es.Possession(31, 70, 1, 1, "pass", "successful", "", 1),
        ],
    )
    assert es.race_contacts("synthetic", track) == []


def test_the_race_fit_recovers_a_known_share_and_beats_the_constant_forecast():
    rng = np.random.default_rng(0)
    n, r = 4000, 3
    margin = rng.normal(0.0, 1.5, (n, r))
    speed = rng.uniform(2.0, 20.0, n)
    new = rng.dirichlet(np.ones(r), n)
    truth = (-1.3, 0.9, -0.06)
    share = 1 / (1 + np.exp(-(truth[0] + truth[1] * margin + truth[2] * (speed[:, None] - 10.0))))
    us = rng.random(n) < (new * share).sum(axis=1)
    exits = rng.random(n) < 0.05
    contacts = [
        es.RaceContact(f"m{i % 8}", i, "exit" if e else ("us" if u else "them"), tuple(w), tuple(m), float(s), 0.05)
        for i, (u, e, w, m, s) in enumerate(zip(us, exits, new, margin, speed, strict=True))
    ]
    race, report = es.fit_race(contacts, EngineConstants())
    assert report["model"] == "margin+speed"
    for got, want, tol in zip(race, truth, (0.15, 0.1, 0.02), strict=True):
        assert got == pytest.approx(want, abs=tol)
    brier = report["brier_out_of_fold"]
    assert brier["margin+speed"]["binary_no_exit"][0] < brier["constant"]["binary_no_exit"][0] - 0.01
    assert report["fitted_p_us_no_exit"] == pytest.approx(report["real_us_no_exit"], abs=0.02)


def test_the_contact_refit_simulates_every_share_even_with_measured_shares_fitted(monkeypatch):
    """PRD §6.1: the measured shares replace only what is still outside after the refit, so the refit itself scores
    the simulated shares of every grid point."""
    from halo_sport.event_trees import MeasuredShares  # noqa: PLC0415

    seen = []

    def fake_simulate(pass_tcs, shot_tcs, *_):
        seen.extend(pass_tcs + shot_tcs)
        return [], [], []

    fitted = TreeConstants(measured=MeasuredShares(loose_recovery_own=0.1, rebound_goal=0.0))
    monkeypatch.setattr(es.TreeConstants, "fitted", classmethod(lambda cls, *a, **k: fitted))
    monkeypatch.setattr(es, "simulate", fake_simulate)
    es.refit(None, None, 1)
    assert seen and all(tc.measured is None for tc in seen)

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
