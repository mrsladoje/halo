"""The defenders' first touch of a pass (the ``q_ctrl`` sample) on synthetic tracks: nearness alone is no touch."""

import numpy as np
import pytest

from halo_sport import fit_event_trees as fet
from halo_sport import tracking_data as td
from halo_sport.kscev import GOAL_Y, EngineConstants

FPS = 10.0
N = 40


def _track(ball: np.ndarray, pos: np.ndarray, team=(0, 1)) -> td.Tracking:
    players = pos.shape[1]
    return td.Tracking(
        source="skillcorner",
        match_id="synthetic",
        fps=FPS,
        period=np.ones(N, np.int8),
        ball=ball.astype(np.float32),
        pos=pos.astype(np.float32),
        detected=np.ones((N, players), bool),
        player_ids=np.array([str(i) for i in range(players)]),
        team=np.array(team, np.int8),
        is_gk=np.zeros(players, bool),
        group=np.array(["midfield"] * players),
    )


def _pass(deflect_at: int | None, defender_y: float = GOAL_Y + 0.8) -> td.Tracking:
    """A ball rolling along +x at 12 m/s from x = 30; at frame ``deflect_at`` it turns to +y at the same speed.
    Player 0 (the passer's team) stands far away, player 1 (the defenders) beside the line at x = 42."""
    t = np.arange(N) / FPS
    ball = np.stack([30.0 + 12.0 * t, np.full(N, GOAL_Y), np.zeros(N)], -1)
    if deflect_at is not None:
        later = np.arange(N) > deflect_at
        ball[later, 0] = ball[deflect_at, 0]
        ball[later, 1] = GOAL_Y + 12.0 * (t[later] - t[deflect_at])
    pos = np.zeros((N, 2, 2))
    pos[:, 0] = (10.0, 10.0)
    pos[:, 1] = (42.0, defender_y)
    return _track(ball, pos)


def test_a_ball_that_runs_past_a_defender_is_no_touch():
    assert fet.first_touch(_pass(None), 1, N - 1, 1, 1, EngineConstants(), 4.0) is None


def test_a_ball_that_turns_at_the_defender_is_his_touch():
    # The ball turns at x = 42 (frame 10) and passes closest to the defender a frame later; the touch is the turn.
    assert fet.first_touch(_pass(10), 1, N - 1, 1, 1, EngineConstants(), 4.0) == 10


def test_the_kick_itself_is_no_touch_of_a_defender_beside_the_passer():
    """The ball rests by a defender and is kicked at frame 5: its velocity changes there, but no flight comes into
    that change, so it is the pass, not his touch."""
    t = np.arange(N) / FPS
    ball = np.stack([np.where(t > 0.5, 41.0 + 12.0 * (t - 0.5), 41.0), np.full(N, GOAL_Y), np.zeros(N)], -1)
    pos = np.zeros((N, 2, 2))
    pos[:, 0] = (40.5, GOAL_Y)
    pos[:, 1] = (41.5, GOAL_Y + 0.8)
    tr = _track(ball, pos)
    assert fet.velocity_change(tr, np.array([5]))[0] > 4.0
    assert fet.first_touch(tr, 6, N - 1, 1, 1, EngineConstants(), 4.0) is None


def test_a_turn_below_the_noise_threshold_is_no_touch():
    assert fet.first_touch(_pass(10), 1, N - 1, 1, 1, EngineConstants(), 100.0) is None


def test_a_turn_at_a_nearer_attacker_is_not_the_defenders_touch():
    tr = _pass(10)
    tr.pos[:, 0] = (42.0, GOAL_Y + 1.2)  # an attacker on the new line, nearer than the defender where it is read
    assert fet.first_touch(tr, 1, N - 1, 1, 1, EngineConstants(), 4.0) is None


def test_a_turn_beside_the_defender_at_an_attacker_is_not_his_touch():
    """The defender is nearest where the ball passes him (frame 10), but the ball turns a frame later at an attacker
    1.4 m past him: the turn is the attacker's, not the defender's touch."""
    tr = _pass(11)
    tr.pos[:, 0] = (43.4, GOAL_Y - 0.3)
    assert fet.velocity_change(tr, np.array([10]))[0] > 4.0
    assert fet.first_touch(tr, 1, N - 1, 1, 1, EngineConstants(), 4.0) is None


def test_a_turn_out_of_the_defenders_reach_is_not_his_touch():
    """The defender stands 1 m off the line at x = 42; the ball turns at x = 43.2 (frame 11), where he no longer
    reaches it, so no touch is his."""
    tr = _pass(11, defender_y=GOAL_Y + 1.0)
    tr.pos[:, 0] = (10.0, 10.0)
    reach = td.reaching(tr, 11, 1, 1, EngineConstants())
    assert not reach[1] and td.reaching(tr, 10, 1, 1, EngineConstants())[1]
    assert fet.first_touch(tr, 1, N - 1, 1, 1, EngineConstants(), 4.0) is None


def test_free_flight_reads_only_frames_with_nobody_near():
    tr = _pass(None)
    tr.pos[:, 1] = (90.0, 60.0)
    dv = fet.free_flight_change(tr)
    assert len(dv) > 0 and np.allclose(dv, 0.0, atol=1e-3)


def test_kept_needs_their_possession_at_once_and_no_opponent_possession_for_a_second():
    """At 10 fps, a touch at frame 100: the defenders (team 1) start a possession within 0.5 s, the attackers have
    none before 1 s, and the defenders hold the ball through that second (a pass between two of them counts)."""
    assert fet.is_kept([(100, 112, 1)], 100, 1, FPS)
    assert fet.is_kept([(103, 106, 1), (109, 115, 1)], 100, 1, FPS)  # a pass between two defenders
    assert fet.is_kept([(100, 104, 1), (112, 130, 1)], 100, 1, FPS)  # a longer pass between two defenders
    assert not fet.is_kept([(100, 104, 1), (115, 130, 0)], 100, 1, FPS)  # 0.4 s, nothing, then the attackers
    assert not fet.is_kept([(106, 140, 1)], 100, 1, FPS)  # their possession starts 0.6 s after the touch
    assert not fet.is_kept([(100, 105, 1), (106, 130, 0)], 100, 1, FPS)  # the passer's team wins it back
    assert not fet.is_kept([(100, 104, 1), (109, 130, 0)], 100, 1, FPS)  # an opponent possession at 0.9 s
    assert not fet.is_kept([(102, 130, 0)], 100, 1, FPS)  # the attackers have the next possession
    assert not fet.is_kept([(100, 105, 1)], 100, 1, FPS)  # held only 0.5 s, then nothing
    assert not fet.is_kept([(100, 100, 1), (642, 700, 0)], 100, 1, FPS)  # a one-frame possession, then 54 s later
    assert not fet.is_kept([(100, 100, 1), (642, 700, 1)], 100, 1, FPS)  # their own, but 54 s later: no evidence
    assert fet.is_kept([(100, 104, 1), (125, 140, 1)], 100, 1, FPS)  # a 2.1 s pass between two defenders


def test_q_ctrl_is_fitted_on_the_touches_of_failed_passes_only():
    """The tree's interception is a failed pass, so a touched pass that is still completed (almost never kept) does
    not pull ``q_ctrl`` down: half the failed touches kept gives a constant of about one half."""
    rng = np.random.default_rng(1)
    failed = [(float(rng.uniform(4, 16)), 0.5, bool(i % 2), False) for i in range(400)]
    completed = [(float(rng.uniform(4, 16)), 0.5, False, True) for _ in range(400)]
    samples = failed + completed
    matches = np.array([f"m{i % 6}" for i in range(len(samples))])
    report = fet.fit_q_ctrl(samples, matches)
    assert report["n"] == 400 and report["kept_rate"] == pytest.approx(0.5)
    a, b, _ = report["coef"]
    assert 1 / (1 + np.exp(-a)) == pytest.approx(0.5, abs=0.05) and abs(b) < 0.05
    assert report["completed_passes"] == {"n": 400, "kept": 0}

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
