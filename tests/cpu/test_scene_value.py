"""The fitted scene-value model on top of xT: features, leave-one-match-out scores, the gain over xT."""

import json
from dataclasses import replace

import numpy as np
import pytest

from halo_sport import scene_value as sv
from halo_sport import tracking_data as td
from halo_sport.kscev import (
    GOAL_CENTRE,
    PITCH_X,
    PITCH_Y,
    EngineConstants,
    Scene,
    Team,
    cone_points,
    handed_over,
    point_features,
    scene_features,
    space_ahead,
)
from halo_sport.movement_data import TRAIN_MATCHES, VAL_MATCHES
from halo_sport.oracle import Sample, end_point, load_samples
from halo_sport.scene_value import (
    MOVEMENT_UNSEEN,
    PREDICTED_SOURCES,
    TABLE_VERSION,
    added_report,
    held_out_scores,
    load_tables,
    past_ball,
    press_features,
    recovery,
    regain,
    release_estimate,
    unseen_gain,
)

CONSTS = EngineConstants()


def _scene(defender_x: float) -> Scene:
    att = Team.build([(60.0, 34.0), (70.0, 30.0)], [(0.0, 0.0), (3.0, 0.0)])
    dfn = Team.build([(defender_x, 34.0), (104.0, 34.0)], [(-2.0, 0.0), (0.0, 0.0)], gk=1)
    return Scene(att, dfn, 0)


def test_cone_points_lie_toward_goal_within_the_radius():
    point = np.array([80.0, 20.0])
    pts = cone_points(point, 10.0)
    dist = np.hypot(*(pts - point).T)
    assert dist.max() <= 10.0 + 1e-9
    to_goal = (GOAL_CENTRE - point) / np.hypot(*(GOAL_CENTRE - point))
    cos = ((pts - point) @ to_goal) / dist
    assert cos.min() >= np.cos(np.radians(30.0)) - 1e-9


def test_space_ahead_shrinks_when_a_defender_stands_in_the_cone():
    point = np.array([70.0, 30.0])
    open_space = space_ahead(_scene(defender_x=40.0), point, 10.0, CONSTS)
    blocked = space_ahead(_scene(defender_x=76.0), point, 10.0, CONSTS)
    assert open_space > blocked


def test_scene_features_count_defenders_goal_side_and_bypassed():
    near = scene_features(_scene(defender_x=78.0), np.array([70.0, 30.0]), 1, 50.0, 0.4, CONSTS)
    far = scene_features(_scene(defender_x=65.0), np.array([70.0, 30.0]), 1, 50.0, 0.4, CONSTS)
    assert near["def_goal_side"] == 1 and far["def_goal_side"] == 0
    assert far["def_bypassed"] == 1 and near["def_bypassed"] == 0
    assert near["receiver_to_goal"] > 0
    assert near["closing_speed"] > 0 > far["closing_speed"]


def test_point_features_are_larger_angles_nearer_goal():
    close, far = point_features(np.array([PITCH_X - 8.0, 34.0])), point_features(np.array([60.0, 34.0]))
    assert close["goal_distance"] == pytest.approx(8.0)
    assert close["goal_angle"] > far["goal_angle"]


def test_held_out_scores_find_a_planted_feature_and_ignore_noise():
    rng = np.random.default_rng(0)
    n, groups = 4000, np.repeat(np.arange(10), 400).astype(str)
    offset = np.log(rng.uniform(0.01, 0.2, n))
    signal, noise = rng.normal(size=n), rng.normal(size=n)
    y = rng.random(n) < 1 / (1 + np.exp(-(-1.0 + offset + 1.0 * signal)))
    with_signal = held_out_scores(np.column_stack([signal, noise]), offset, y, groups, "logistic")
    noise_only = held_out_scores(noise[:, None], offset, y, groups, "logistic")
    corr = np.corrcoef(with_signal - offset, signal)[0, 1]
    assert corr > 0.9
    assert np.std(noise_only - offset) < 0.2


def test_held_out_ridge_scores_a_match_without_its_own_target():
    rng = np.random.default_rng(1)
    n, groups = 1000, np.repeat(np.arange(5), 200).astype(str)
    x = rng.normal(size=(n, 1))
    y = 2.0 * x[:, 0] + rng.normal(0, 0.1, n)
    y_poisoned = y.copy()
    y_poisoned[groups == "0"] = 100.0
    clean = held_out_scores(x, np.zeros(n), y, groups, "ridge")
    poisoned = held_out_scores(x, np.zeros(n), y_poisoned, groups, "ridge")
    np.testing.assert_allclose(clean[groups == "0"], poisoned[groups == "0"])


def test_held_out_scores_read_each_folds_own_offset():
    rng = np.random.default_rng(2)
    n, groups = 1000, np.repeat(np.arange(5), 200).astype(str)
    x = rng.normal(size=(n, 1))
    y = 2.0 * x[:, 0] + rng.normal(0, 0.1, n)
    flat = np.zeros(n)
    folds = dict.fromkeys(np.unique(groups), flat)
    np.testing.assert_allclose(
        held_out_scores(x, folds, y, groups, "ridge"), held_out_scores(x, flat, y, groups, "ridge")
    )
    shifted = dict(folds, **{"0": rng.normal(0, 1.0, n)})
    got = held_out_scores(x, shifted, y, groups, "ridge")
    base = held_out_scores(x, flat, y, groups, "ridge")
    np.testing.assert_allclose(got[groups != "0"], base[groups != "0"])
    assert not np.allclose(got[groups == "0"], base[groups == "0"])


def test_handed_over_swaps_teams_and_turns_the_pitch():
    scene = _scene(defender_x=78.0)
    turned = handed_over(scene, 0)
    np.testing.assert_allclose(turned.attackers.pos, np.array([PITCH_X, PITCH_Y]) - scene.defenders.pos)
    np.testing.assert_allclose(turned.defenders.vel, -scene.attackers.vel)
    assert turned.passer == 0 and turned.attackers.is_gk[1]


def test_recovery_is_undefined_when_the_oracle_gains_nothing():
    rng = np.random.default_rng(3)
    n = 1800
    groups = np.repeat(np.arange(18), n // 18).astype(str)
    y = rng.random(n) < 0.1
    frame = rng.random(n)
    # frame+true is the frame itself: no oracle gain on the whole set or on any resample.
    got = recovery({"frame": frame, "frame+true": frame, "frame+learned": rng.random(n)}, y, groups, 50)
    assert got["share"] is None and got["ci"] is None and got["draws_with_oracle_gain"] == 0


def test_load_tables_refuses_a_cache_of_another_version(tmp_path):
    for kind in ("pass", "turnover"):
        np.savez(tmp_path / f"scene_value_{kind}.npz", match=np.array(["a"]), x=np.array([1.0]))
    with pytest.raises(ValueError, match="version 1"):
        load_tables(tmp_path)
    for kind in ("pass", "turnover"):
        np.savez(tmp_path / f"scene_value_{kind}.npz", match=np.array(["a"]), version=TABLE_VERSION,
                 **{"x@all": np.array([1.0]), "x@J03WR9": np.array([2.0])})  # fmt: skip
    tables, groups = load_tables(tmp_path)
    assert tables["pass"] == {"all": {"x": [1.0]}, "J03WR9": {"x": [2.0]}} and groups["pass"].tolist() == ["a"]


def test_held_out_scores_fit_each_fold_on_its_own_design():
    rng = np.random.default_rng(5)
    n = 1800
    groups = np.repeat(np.arange(18), n // 18).astype(str)
    signal = rng.normal(size=n)
    y = rng.random(n) < 1 / (1 + np.exp(-(signal - 2)))
    noise = rng.normal(size=(n, 1))
    # Fold "0" reads the signal on every row; the others read noise. Only fold "0" may rank its rows by the signal.
    x = {g: (signal[:, None] if g == "0" else noise) for g in np.unique(groups)}
    got = held_out_scores(x, np.zeros(n), y, groups, "logistic")
    test = groups == "0"
    assert np.corrcoef(got[test], signal[test])[0, 1] > 0.99
    assert abs(np.corrcoef(got[~test], signal[~test])[0, 1]) < 0.2


def test_matches_used_to_select_the_movement_checkpoint_are_not_unseen():
    assert not set(MOVEMENT_UNSEEN) & set(TRAIN_MATCHES + VAL_MATCHES)


def test_unseen_gain_scores_only_unseen_matches_and_reports_each():
    rng = np.random.default_rng(4)
    n = 1800
    groups = np.repeat(np.arange(18), n // 18).astype(str)
    y = rng.random(n) < 0.15
    frame = rng.random(n)
    scores = {"frame": frame, "frame+true": frame + y, "frame+learned": frame + 0.5 * y,
              "frame+constant_velocity": frame}  # fmt: skip
    got = unseen_gain(scores, y, groups, 50, unseen=("3", "7"))
    assert got["events"] == 200 and set(got["by_match"]) == {"3", "7"}
    assert got["by_match"]["3"]["frame+true"] > got["by_match"]["3"]["frame"]
    empty = unseen_gain(scores, y, groups, 50, unseen=())
    assert empty["events"] == 0 and "undefined" in empty and "learned_recovery" not in empty


KICK, END = 50, 75


def _track(ball_after_kick: tuple[float, float]) -> td.Tracking:
    """Six still players at 25 fps: passer 0 and receiver 1 attack, 3 to 5 defend (5 the keeper); the ball sits at
    the passer until ``KICK`` and is at ``ball_after_kick`` on every row after it."""
    frames = 120
    at = np.array([[40.0, 34.0], [60.0, 30.0], [50.0, 50.0], [55.0, 40.0], [80.0, 20.0], [104.0, 34.0]])
    ball = np.zeros((frames, 3))
    ball[: KICK + 1, :2] = at[0]
    ball[KICK + 1 :, :2] = ball_after_kick
    return td.Tracking(
        source="skillcorner",
        match_id="m",
        fps=25.0,
        period=np.ones(frames, int),
        ball=ball,
        pos=np.repeat(at[None], frames, axis=0),
        detected=np.ones((frames, len(at)), bool),
        player_ids=np.arange(len(at)),
        team=np.array([0, 0, 0, 1, 1, 1]),
        is_gk=np.array([False, False, False, False, False, True]),
        group=np.array(["", "", "", "", "", ""]),
    )


def _sample(kind: str = "pass", target: int = 1) -> Sample:
    return Sample("skillcorner", "m", kind, KICK, END, 0, 1, 1, False, target)


@pytest.mark.parametrize("kind", ["pass", "turnover"])
def test_the_release_estimate_reads_nothing_after_the_release(kind):
    estimates = []
    for after in [(48.0, 32.0), (44.0, 40.0)]:
        track = _track(after)
        scene = td.scene_at(track, KICK, 0, 1, CONSTS).scene
        point, time, who = release_estimate(_sample(kind), track, scene, CONSTS)
        estimates.append((tuple(point), time, who))
    assert estimates[0] == estimates[1]
    if kind == "pass":  # the lead aim at the still receiver is the receiver's spot
        assert np.hypot(*(np.array(estimates[0][0]) - (60.0, 30.0))) < 2.0


def test_a_release_without_an_intended_receiver_has_no_estimate():
    track = _track((48.0, 32.0))
    scene = td.scene_at(track, KICK, 0, 1, CONSTS).scene
    with pytest.raises(ValueError, match="no intended receiver"):
        release_estimate(_sample(target=-1), track, scene, CONSTS)


def test_the_end_point_is_read_before_the_contact():
    track = _track((60.0, 30.0))
    track.ball[END, :2] = (70.0, 10.0)
    assert np.allclose(end_point(track, _sample()), (60.0, 30.0))
    track.ball[END - 1] = np.nan
    assert np.allclose(end_point(track, _sample()), (60.0, 30.0))  # the receiver's position at the same row


def test_the_past_ball_fills_gaps_from_earlier_rows_and_stops_at_the_scene_row():
    track = _track((48.0, 32.0))
    track.ball[KICK + 3 : KICK + 6] = np.nan
    track.ball[KICK + 6 :, :2] = (52.0, 31.0)
    track.ball[END - 1 :, :2] = (90.0, 5.0)  # the scene row and after
    track.ball[END:, :2] = (99.0, 1.0)  # after the scene row: never read
    ball = past_ball(track, _sample())
    assert len(ball) == END - KICK
    assert np.allclose(ball[3:6, :2], (48.0, 32.0))
    assert np.allclose(ball[-1, :2], (90.0, 5.0))
    track.ball[KICK] = np.nan
    assert np.allclose(past_ball(track, _sample())[0], (40.0, 34.0, 0.0))


def test_press_features_read_the_two_nearest_outfield_defenders():
    att = Team.build([(60.0, 34.0)], [(0.0, 0.0)])
    # The keeper stands nearest and is no presser; the second defender runs away from the point.
    dfn = Team.build([(70.0, 34.0), (62.0, 34.0), (50.0, 34.0), (60.5, 34.0)], [(-2.0, 0.0), (1.0, 0.0), (0, 0), (0, 0)],
                     gk=3)  # fmt: skip
    got = press_features(Scene(att, dfn, 0), np.array([60.0, 34.0]))
    assert got == pytest.approx({"press_d1": 2.0, "press_c1": -1.0, "press_d2": 10.0, "press_c2": 2.0})
    alone = Team.build([(70.0, 34.0), (104.0, 34.0)], [(0.0, 0.0), (0.0, 0.0)], gk=1)
    assert press_features(Scene(att, alone, 0), np.array([60.0, 34.0]))["press_d2"] == 50.0


def _long_track(frames: int = 200) -> td.Tracking:
    t = _track((48.0, 32.0))
    pad = frames - len(t.period)
    return replace(t, period=np.ones(frames, int), ball=np.concatenate([t.ball, np.repeat(t.ball[-1:], pad, 0)]),
                   pos=np.concatenate([t.pos, np.repeat(t.pos[-1:], pad, 0)]),
                   detected=np.ones((frames, t.pos.shape[1]), bool))  # fmt: skip


def _possession(start: int, end: int, team: str, dead: bool = False) -> dict:
    return {"frame_start": str(start), "frame_end": str(end), "team_id": team,
            "game_interruption_after": "out_of_play" if dead else ""}  # fmt: skip


@pytest.mark.parametrize(
    ("after", "want"),
    [
        ([_possession(END, END + 20, "them"), _possession(END + 50, END + 60, "us")], 1.0),  # back at 2 s
        ([_possession(END, END + 90, "them"), _possession(END + 100, END + 110, "us")], 0.0),  # back at 4 s
        ([_possession(END, END + 20, "them", dead=True), _possession(END + 50, END + 60, "us")], None),  # dead first
        ([_possession(END, END + 60, "them"), _possession(END + 60, END + 70, "us", dead=True)], 1.0),  # regain wins
    ],
)
def test_a_regain_counts_only_inside_three_seconds_of_open_play(monkeypatch, after, want):
    monkeypatch.setattr(sv, "_possessions", lambda _: [_possession(KICK - 30, KICK, "us"), *after])
    got = regain(_sample("turnover"), _long_track())
    assert np.isnan(got) if want is None else got == want


def test_a_regain_is_undefined_for_a_pass_and_past_the_period():
    track = _long_track()
    assert np.isnan(regain(_sample("pass"), track))
    track.period[END + 40 :] = 2
    assert np.isnan(regain(_sample("turnover"), track))


@pytest.mark.parametrize("kind", ["pass", "turnover"])
def test_the_predicted_sources_read_nothing_after_the_release(monkeypatch, kind):
    """``learned_predicted`` runs along the engine's ball path, never the tracked one (the rollout itself needs a real
    match, so a stand-in returns the kick scene and keeps the path it gets)."""
    paths = []

    def rollout(s, sm, path, contest, t):
        paths.append((path.xyz.copy(), contest, t))
        return sm.scene

    monkeypatch.setattr(sv, "_rollout", rollout)
    got = [sv.predicted_features(_sample(kind), _track(after), CONSTS, None) for after in [(48.0, 32.0), (44.0, 40.0)]]
    assert got[0] == got[1]
    np.testing.assert_array_equal(paths[0][0], paths[1][0])
    assert paths[0][1] == paths[1][1]
    assert {k.split(":")[0] for k in got[0]} == set(PREDICTED_SOURCES)
    assert all(np.isfinite(v) for v in got[0].values())


def test_the_added_report_gives_the_true_gain_and_each_share_of_it():
    rng = np.random.default_rng(3)
    n, groups = 3000, np.repeat(np.arange(10), 300).astype(str)
    signal = rng.normal(size=n)
    y = rng.random(n) < 1 / (1 + np.exp(-(-2.0 + 1.5 * signal)))
    frame = rng.normal(size=n)
    true = frame + 3 * signal
    got = added_report({"true": true, "same": true, "nothing": frame}, frame, y, groups, 50)
    assert got["frame+true"]["gain"] > 0.2 and got["frame+true"]["ci"][0] > 0
    assert got["frame+same"]["share_of_true"]["share"] == pytest.approx(1.0)
    assert got["frame+nothing"]["gain"] == 0.0
    assert got["frame+nothing"]["share_of_true"]["share"] == 0.0
    assert "share_of_true" not in got["frame+true"]


def test_samples_an_older_oracle_wrote_without_a_target_are_refused(tmp_path):
    """A row without ``target`` would take the default -1: every release estimate fails and the report is empty."""
    full = {"source": "skillcorner", "match_id": "m", "kind": "pass", "kick_row": 1, "end_row": 9, "passer": 0,
            "end_col": 1, "sign": 1, "shot": False, "target": 1}  # fmt: skip
    path = tmp_path / "samples.json"
    path.write_text(json.dumps([full, full]))
    assert load_samples(path) == [Sample(**full)] * 2
    path.write_text(json.dumps([full, {k: v for k, v in full.items() if k != "target"}]))
    with pytest.raises(ValueError, match=r"1 of 2 rows lack the Sample fields \['target'\]"):
        load_samples(path)


def test_the_release_report_is_undefined_without_any_release_estimate():
    n = 6
    v = {"all": {"release:db": np.full(n, np.nan)}, "J03WMX": {"release:db": np.full(n, np.nan)}}
    got = sv.release_report(v, np.array(["a", "b"] * 3), np.zeros(n, bool), {"frame": np.zeros(n)}, 10)
    assert got["events"] == 0 and "undefined" in got


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
