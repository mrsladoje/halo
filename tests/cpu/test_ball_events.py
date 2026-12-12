"""Kicks and contacts from the ball track (PRD §6.1): a speed change over 3 m/s within 0.08 s, a player within 1.5 m."""

import numpy as np
import pytest

from halo_sport.ball_events import detect, detect_contacts, match_labels, window_frames
from halo_sport.tracking_data import Tracking


def _track(ball_xy: np.ndarray, players: np.ndarray, fps: float, z: np.ndarray | None = None, team=(0, 1)) -> Tracking:
    n = len(ball_xy)
    ball = np.zeros((n, 3), np.float32)
    ball[:, :2] = ball_xy
    if z is not None:
        ball[:, 2] = z
    m = players.shape[1]
    return Tracking(
        source="synthetic",
        match_id="t",
        fps=fps,
        period=np.ones(n, np.int8),
        ball=ball,
        pos=players.astype(np.float32),
        detected=np.ones((n, m), bool),
        player_ids=np.array([str(i) for i in range(m)]),
        team=np.array(team[:m], np.int8),
        is_gk=np.zeros(m, bool),
        group=np.array([""] * m),
    )


def _path(fps: float, segments: list[tuple[float, tuple[float, float]]], start=(30.0, 34.0)) -> np.ndarray:
    """Ball positions from (duration, velocity) segments."""
    out, here = [], np.array(start, float)
    for duration, vel in segments:
        for _ in range(round(duration * fps)):
            out.append(here.copy())
            here = here + np.array(vel) / fps
    return np.array(out)


def _players(n: int, *spots) -> np.ndarray:
    pos = np.full((n, len(spots), 2), 80.0)
    for j, spot in enumerate(spots):
        pos[:, j] = spot
    return pos


@pytest.mark.parametrize("fps", [25.0, 10.0])
def test_a_kick_from_rest_next_to_a_player_is_a_kick(fps):
    ball = _path(fps, [(1.0, (0.0, 0.0)), (1.0, (15.0, 0.0))])
    track = _track(ball, _players(len(ball), (30.0, 34.5), (60.0, 10.0)), fps)
    events = detect(track)
    assert len(events) == 1
    ev = events[0]
    assert ev.kind == "kick" and ev.player == 0
    assert abs(ev.frame - round(1.0 * fps)) <= window_frames(fps)
    assert ev.speed_out == pytest.approx(15.0, abs=0.1)


def test_a_deflection_is_a_contact_with_the_nearest_player():
    fps = 25.0
    ball = _path(fps, [(1.0, (10.0, 0.0)), (1.0, (7.0, 7.0))])
    hit = ball[round(fps)]
    track = _track(ball, _players(len(ball), (hit[0], hit[1] + 3.0), (hit[0] + 0.5, hit[1] - 0.8)), fps)
    events = detect(track)
    assert [(e.kind, e.player) for e in events] == [("contact", 1)]


def test_an_official_next_to_the_ball_takes_no_kick_or_contact():
    fps = 25.0
    ball = _path(fps, [(1.0, (0.0, 0.0)), (1.0, (15.0, 0.0))])
    players = _players(len(ball), (30.0, 34.3), (30.0, 35.2))
    track = _track(ball, players, fps, team=(-1, 1))
    assert [e.player for e in detect(track)] == [1]
    assert {c.player for c in detect_contacts(track)} == {1}
    track = _track(ball, _players(len(ball), (30.0, 34.3), (60.0, 10.0)), fps, team=(-1, 1))
    assert detect(track) == [] and detect_contacts(track) == []


def test_a_touch_is_kept_when_the_largest_jump_of_its_run_has_no_player_near():
    # A kick next to player 0, then within the merge time a larger turn of the ball 2.2 m away from him.
    fps = 25.0
    ball = _path(fps, [(1.0, (0.0, 0.0)), (0.12, (10.0, 0.0)), (1.0, (0.0, 20.0))])
    track = _track(ball, _players(len(ball), (29.0, 34.0), (60.0, 10.0)), fps)
    events = detect(track)
    assert [e.player for e in events] == [0]
    assert abs(events[0].frame - round(fps)) <= window_frames(fps)


@pytest.mark.parametrize("fps", [25.0, 10.0])
def test_a_contact_reports_the_row_where_its_ball_and_player_were_read(fps):
    ball = _path(fps, [(1.0, (10.0, 0.0)), (1.0, (7.0, 7.0))])
    hit = ball[round(fps)]
    track = _track(ball, _players(len(ball), (hit[0], hit[1] + 0.8), (60.0, 10.0)), fps)
    (contact,) = detect_contacts(track)
    np.testing.assert_allclose(contact.ball[:2], track.ball[contact.frame, :2])
    assert np.hypot(*(track.pos[contact.frame, 0] - contact.ball[:2])) <= 1.5


def test_a_contact_window_across_a_gap_or_a_period_change_is_skipped():
    fps = 25.0
    ball = _path(fps, [(1.0, (10.0, 0.0)), (1.0, (7.0, 7.0))])
    hit = ball[round(fps)]
    track = _track(ball, _players(len(ball), (hit[0], hit[1] + 0.8), (60.0, 10.0)), fps)
    assert len(detect_contacts(track)) == 1
    track.ball[round(fps)] = np.nan
    assert detect_contacts(track) == []
    track = _track(ball, _players(len(ball), (hit[0], hit[1] + 0.8), (60.0, 10.0)), fps)
    track.period[round(fps) :] = 2
    assert detect_contacts(track) == []


def test_no_event_without_a_player_or_a_large_enough_change():
    fps = 25.0
    ball = _path(fps, [(1.0, (10.0, 0.0)), (1.0, (0.0, 10.0))])
    far = _track(ball, _players(len(ball), (30.0, 60.0), (0.0, 0.0)), fps)
    assert detect(far) == []
    slow = _path(fps, [(1.0, (10.0, 0.0)), (1.0, (8.0, 0.0))])
    near = _track(slow, _players(len(slow), tuple(slow[round(fps)]), (0.0, 0.0)), fps)
    assert detect(near) == []


def test_a_bounce_is_not_a_contact():
    fps = 25.0
    ball = _path(fps, [(2.0, (12.0, 0.0))])
    t = np.arange(len(ball)) / fps
    z = np.abs(5.0 * (t - 1.0))  # vertical velocity flips at t = 1 s
    track = _track(ball, _players(len(ball), tuple(ball[round(fps)]), (0.0, 0.0)), fps, z=z)
    assert detect(track) == []


def test_a_dead_ball_is_ignored():
    fps = 25.0
    ball = _path(fps, [(1.0, (0.0, 0.0)), (1.0, (15.0, 0.0))])
    track = _track(ball, _players(len(ball), (30.0, 34.5), (60.0, 10.0)), fps)
    alive = np.ones(len(ball), bool)
    alive[round(fps) - 3 : round(fps) + 3] = False
    assert detect(track, alive) == []


def test_match_labels_gives_signed_offsets_within_the_window():
    fps = 25.0
    ball = _path(fps, [(1.0, (0.0, 0.0)), (1.0, (15.0, 0.0))])
    track = _track(ball, _players(len(ball), (30.0, 34.5), (60.0, 10.0)), fps)
    events = detect(track)
    off = match_labels(events, np.array([events[0].frame - 10, events[0].frame + 100]), fps)
    assert off[0] == pytest.approx(10 / fps)
    assert np.isnan(off[1])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


def test_a_turn_on_a_missing_frame_is_no_kick_or_contact():
    # The ball turns at frame 25; frame 24 is untracked, so no window sees the ball on every row around the turn.
    fps = 25.0
    ball = _path(fps, [(1.0, (10.0, 0.0)), (1.0, (0.0, 10.0))])
    hit = ball[25]
    track = _track(ball, _players(len(ball), (hit[0], hit[1] + 0.8), (60.0, 10.0)), fps)
    assert len(detect(track)) == 1
    track.ball[24] = np.nan
    assert detect(track) == []


@pytest.mark.parametrize("fps", [25.0, 10.0])
def test_one_turn_is_one_contact_on_its_own_frame(fps):
    # A sharp reversal: at 25 fps the jump stays over the threshold for more frames than one window.
    ball = _path(fps, [(1.0, (15.0, 0.0)), (1.0, (-15.0, 0.0))])
    turn = round(fps)
    track = _track(ball, _players(len(ball), (ball[turn][0], ball[turn][1] + 0.8), (60.0, 10.0)), fps)
    (contact,) = detect_contacts(track)
    assert contact.frame == turn


def test_the_end_of_a_kick_is_no_touch():
    # The search starts two frames after the kick: its incoming window still holds the ball at rest.
    fps = 25.0
    ball = _path(fps, [(1.0, (0.0, 0.0)), (1.0, (15.0, 0.0))])
    kick = round(fps)
    players = _players(len(ball), (30.0, 34.6), (31.2, 34.9))
    track = _track(ball, players, fps)
    assert [c.player for c in detect_contacts(track)] == [0]
    assert detect_contacts(track, np.arange(kick + 2, kick + 15)) == []


def test_a_deflection_at_10_hz_is_on_its_turn_frame():
    fps = 10.0
    ball = _path(fps, [(1.0, (10.0, 0.0)), (1.0, (7.0, 7.0))])
    turn = round(fps)
    track = _track(ball, _players(len(ball), (ball[turn][0], ball[turn][1] + 0.8), (60.0, 10.0)), fps)
    assert [c.frame for c in detect_contacts(track)] == [turn]

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
