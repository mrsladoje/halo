"""Gate 1a movement and event-tree checks (PRD §6.1 items 2 to 10): each passes a planted good case and fails a
planted bad one, on synthetic data only."""

import json
import math
from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np
import pytest

from halo_sport import event_shares as es
from halo_sport import gate1a_bars as bars
from halo_sport import gate1a_movement as g
from halo_sport import generate_dataset as gd
from halo_sport import options as opts
from halo_sport import tracking_data as td
from halo_sport.calibration import auc
from halo_sport.event_shares import PASS_SHARES, SHOT_SHARES
from halo_sport.event_trees import LooseBalls, ShotTree, TreeConstants, loose_ball_race
from halo_sport.fit_value_shape import load_value_shape
from halo_sport.kscev import (
    GOAL_Y,
    PITCH_X,
    PITCH_Y,
    Engine,
    EngineConstants,
    Scene,
    Team,
    under_pressure,
    with_constants,
)
from halo_sport.scene_future import FrameFuture
from halo_sport.validation_stats import auc_gain, paired_bootstrap, safe_auc, wilson

FPS = 10.0
RELEASE = 20
END = 40  # 2 s after the release


def _synthetic_track() -> td.Tracking:
    """22 players on a grid, every one running at 1 m/s along +x; the ball flies from the passer at 8 m/s along +y."""
    n = 80
    xs = np.repeat(np.linspace(20, 80, 11), 2)
    ys = np.where((np.arange(22) // 2) % 2 == 0, 20.0, 48.0)  # both teams hold both rows
    t = np.arange(n) / FPS
    pos = np.stack([xs[None] + t[:, None], np.broadcast_to(ys, (n, 22))], axis=-1).astype(np.float32)
    ball = np.zeros((n, 3), np.float32)
    ball[:, 0] = pos[RELEASE, 5, 0]
    ball[:, 1] = pos[RELEASE, 5, 1] + np.clip(t - RELEASE / FPS, 0, None) * 8.0
    team = np.array([0, 1] * 11, np.int8)
    is_gk = np.zeros(22, bool)
    is_gk[[0, 21]] = True
    groups = np.array(["goalkeeper", *(["centre_back", "midfield", "forward", "wide", "full_back"] * 4), "goalkeeper"])
    return td.Tracking(
        source="skillcorner",
        match_id="synthetic",
        fps=FPS,
        period=np.ones(n, np.int8),
        ball=ball,
        pos=pos,
        detected=np.ones((n, 22), bool),
        player_ids=np.array([str(i) for i in range(22)]),
        team=team,
        is_gk=is_gk,
        group=groups,
    )


@pytest.fixture
def event(monkeypatch):
    tr = _synthetic_track()
    monkeypatch.setitem(g._TRACKS, "synthetic", tr)
    monkeypatch.setattr(td, "skillcorner_pitch", lambda match_id: (PITCH_X, PITCH_Y))
    aim = (float(tr.pos[RELEASE, 7, 0]), float(tr.pos[RELEASE, 7, 1]))
    rp = td.RealPass("synthetic", RELEASE, 5, 7, True, False, 1, aim, aim)
    return g.MovementEvent(rp, END, "arrival")


# --------------------------------------------------------------------------------------------------------------------
# Shared statistics
# --------------------------------------------------------------------------------------------------------------------


def test_wilson_matches_the_textbook_interval():
    lo, hi = wilson(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-4)
    assert hi == pytest.approx(0.7634, abs=1e-4)


def test_paired_bootstrap_covers_a_known_mean():
    x = np.random.default_rng(0).normal(1.0, 1.0, 400)
    ci = paired_bootstrap(lambda i: float(x[i].mean()), len(x))
    assert ci.low < 1.0 < ci.high
    assert ci.high - ci.low == pytest.approx(2 * 1.96 / 20, rel=0.25)


def test_safe_auc_equals_the_loop_auc_with_ties():
    rng = np.random.default_rng(9)
    p = np.round(rng.random(300), 1)
    y = rng.random(300) < 0.5
    assert safe_auc(p, y) == pytest.approx(auc(p, y), abs=1e-12)
    assert math.isnan(safe_auc(p, np.ones(300, bool)))


def test_auc_gain_is_positive_for_a_better_score():
    rng = np.random.default_rng(1)
    y = rng.random(500) < 0.4
    good = y + rng.normal(0, 0.5, 500)
    bad = rng.random(500)
    assert auc_gain(good, bad, y).above_zero
    assert not auc_gain(bad, good, y).above_zero


def test_a_failed_check_carries_its_fallback(tmp_path):
    result = g.CheckResult(2, "movement accuracy", "fail", "bar")
    assert result.fallback == bars.FALLBACKS[2]
    data = json.loads(result.write(tmp_path).read_text())
    assert data["state"] == "fail" and data["fallback"] == bars.FALLBACKS[2]
    assert "project lead" in g.CheckResult(6, "realism", "fail", "bar").fallback
    assert g.CheckResult(6, "realism", "pass", "bar").fallback is None


# --------------------------------------------------------------------------------------------------------------------
# Check 2: movement accuracy
# --------------------------------------------------------------------------------------------------------------------


def test_errors_are_zero_for_the_true_motion_and_the_run_distance_for_a_static_future(event):
    cv = g.summarize_errors(g.player_errors(0, event, g.constant_velocity_factory))
    static = g.summarize_errors(g.player_errors(0, event, g.static_factory))
    assert cv["fde_bar_band"] == pytest.approx(0.0, abs=1e-4)
    assert static["fde_bar_band"] == pytest.approx(2.0, abs=1e-4)  # 1 m/s for 2 s
    assert static["bands"]["1-2s"]["all"]["ade"] == pytest.approx(1.05, abs=1e-3)  # mean of 0.1 ... 2.0 m
    assert static["bands"]["1-2s"]["keeper"]["n"] == 2
    assert cv["coverage"] is None


def test_only_detected_players_count(event):
    g._TRACKS["synthetic"].detected[END, :5] = False
    assert len(g.player_errors(0, event, g.static_factory)) == 17


@dataclass(frozen=True)
class _OffsetFuture:
    """The constant-velocity future shifted by ``offset`` metres in x, with an isotropic spread ``sigma``."""

    scene: Scene
    offset: float
    sigma: float

    def at(self, t):
        moved = g.ConstantVelocityFuture(self.scene).at(t)
        shift = np.array([self.offset, 0.0])
        a, d = moved.attackers, moved.defenders
        return Scene(
            Team(a.pos + shift, a.vel, a.top_speed, a.max_acc, a.max_dec, a.is_gk),
            Team(d.pos + shift, d.vel, d.top_speed, d.max_acc, d.max_dec, d.is_gk),
            moved.passer,
        )

    def covariance(self, t):
        n = len(self.scene.attackers) + len(self.scene.defenders)
        return np.broadcast_to(np.eye(2) * self.sigma**2, (n, 2, 2))


def test_coverage_counts_real_positions_inside_the_two_sigma_ellipse(event):
    inside = g.summarize_errors(g.player_errors(0, event, lambda q: _OffsetFuture(q.scene, 1.0, 1.0)))
    outside = g.summarize_errors(g.player_errors(0, event, lambda q: _OffsetFuture(q.scene, 3.0, 1.0)))
    assert inside["coverage"] == 1.0  # Mahalanobis² 1 <= 4
    assert outside["coverage"] == 0.0  # Mahalanobis² 9 > 4


def test_movement_accuracy_passes_a_good_model_and_fails_a_bad_one():
    assert g.decide_movement_accuracy(1.0, 2.0, 1.5, 0.86)[0] == "pass"
    assert g.decide_movement_accuracy(1.4, 2.0, 1.5, 0.86)[0] == "fail"  # only 30% below constant velocity
    assert g.decide_movement_accuracy(1.0, 2.0, 1.1, 0.86)[0] == "fail"  # only 9% below calibrated physics
    assert g.decide_movement_accuracy(1.0, 2.0, 1.5, 0.95)[0] == "fail"  # spreads too wide
    assert g.decide_movement_accuracy(None, 2.0, None, None)[0] == "waits"


# --------------------------------------------------------------------------------------------------------------------
# Checks 3, 4, 9: paired comparisons on AUC and Brier
# --------------------------------------------------------------------------------------------------------------------


def _outcomes(n=600, seed=2):
    rng = np.random.default_rng(seed)
    y = rng.random(n) < 0.7
    return rng, y


def test_movement_p_replaces_pass_p_only_when_it_wins_on_both():
    rng, y = _outcomes()
    sharp = np.clip(np.where(y, 0.85, 0.35) + rng.normal(0, 0.1, len(y)), 0.01, 0.99)
    vague = np.clip(0.7 + rng.normal(0, 0.15, len(y)), 0.01, 0.99)
    groups = np.arange(len(y)) % 6
    assert g.decide_movement_p(vague, sharp, y, groups)[0] == "pass"
    assert g.decide_movement_p(sharp, vague, y, groups)[0] == "fail"


def test_match_clusters_widen_the_ci_when_matches_differ():
    rng = np.random.default_rng(12)
    groups = np.repeat(np.arange(3), 400)
    gaps = np.array([-0.3, 0.0, 0.3])[groups] + rng.normal(0, 0.05, len(groups))
    rows = paired_bootstrap(lambda i: float(gaps[i].mean()), len(gaps))
    clusters = paired_bootstrap(lambda i: float(gaps[i].mean()), len(gaps), groups)
    assert clusters.high - clusters.low > 5 * (rows.high - rows.low)


def test_value_gain_needs_half_the_oracle_gain():
    rng, y = _outcomes(seed=3)
    frame = rng.random(len(y))
    true = y + rng.normal(0, 0.6, len(y))
    halfway = 0.5 * frame + 0.5 * (y + rng.normal(0, 0.6, len(y)))
    assert g.decide_value_gain(frame, true, halfway, y)[0] == "pass"
    assert g.decide_value_gain(frame, true, frame + rng.normal(0, 0.01, len(y)), y)[0] == "fail"
    assert g.decide_value_gain(frame, true, halfway, y, oracle_go=False)[0] == "not_applicable"


def test_lookahead_goes_only_with_a_ci_above_zero():
    rng, y = _outcomes(seed=4)
    v = rng.random(len(y))
    groups = np.arange(len(y)) % 6
    assert g.decide_lookahead(v, v + y * 0.5, y, groups)[0] == "pass"
    assert g.decide_lookahead(v, v + rng.normal(0, 0.01, len(y)), y, groups)[0] == "fail"


def test_check_files_from_other_sessions_are_read(tmp_path):
    rng, y = _outcomes(seed=5)
    frame = rng.random(len(y))
    true = y + rng.normal(0, 0.6, len(y))
    rows = {"frame": frame.tolist(), "true": true.tolist(), "model": true.tolist()}
    groups = [f"m{i % 3}" for i in range(len(y))]
    gain = {
        "oracle": {"v_go": True, "c_go": True},
        "development": {
            "v": {**rows, "own_shot_10s": y.tolist(), "groups": groups},
            "c": {**rows, "opp_shot_10s": y.tolist(), "groups": groups},
        },
    }
    (tmp_path / "value_gain.json").write_text(json.dumps(gain))
    assert g.run_value_gain(tmp_path / "value_gain.json").state == "pass"
    assert g.run_value_gain(tmp_path / "missing.json").state == "waits"
    assert g.run_lookahead(tmp_path / "lookahead.json").state == "waits"
    v = rng.random(len(y))
    rows = {"v": v.tolist(), "v_look": (v + y * 0.5).tolist(), "own_shot_10s": y.tolist(),
            "groups": [f"m{i % 3}" for i in range(len(y))]}  # fmt: skip
    (tmp_path / "lookahead.json").write_text(json.dumps({"temperature": 1.0, "development": rows}))
    assert g.run_lookahead(tmp_path / "lookahead.json").state == "pass"


# --------------------------------------------------------------------------------------------------------------------
# Check 5: event shares
# --------------------------------------------------------------------------------------------------------------------


SHARE_MATCHES = ["m1", "m2", "m3", "m4"]


def _share(simulated, k, n, ci=None):
    """A share measured on 4 matches with uneven per-match shares; its CI is the match-cluster CI of those counts
    (``measured_share_ci``) unless ``ci`` is given."""
    ks, ns = [k // 4 - 2, k // 4 + 1, k // 4 + 3, k - 3 * (k // 4) - 2], [n // 4] * 3 + [n - 3 * (n // 4)]
    by_match = {m: [a, b] for m, a, b in zip(SHARE_MATCHES, ks, ns, strict=True)}
    ci = g.measured_share_ci(by_match) if ci is None else ci
    return {"simulated": simulated, "measured_k": k, "measured_n": n, "ci": ci, "by_match": by_match}


def test_event_shares_must_lie_inside_the_measured_ci(tmp_path):
    good = {name: _share(0.62, 60, 100) for name in g.REQUIRED_EVENT_SHARES}
    bad = {**good, "corner_after_shot": _share(0.30, 10, 100)}
    assert g.decide_event_shares(good)[0] == "pass"
    assert g.decide_event_shares(bad)[0] == "fail"
    assert g.decide_event_shares({})[0] == g.INVALID
    (tmp_path / "event_shares.json").write_text(json.dumps({"shares": bad}))
    result = g.run_event_shares(tmp_path / "event_shares.json")
    assert result.state == "fail" and result.fallback == bars.FALLBACKS[5]


# --------------------------------------------------------------------------------------------------------------------
# Invalid inputs never pass (checks 2, 3, 4, 5, 7), smoke runs and gate records
# --------------------------------------------------------------------------------------------------------------------


def test_bootstrap_of_an_undefined_estimate_never_passes():
    y = np.tile([0.0, 1.0], 3)
    x = np.array([0.1, 0.9, 0.2, 0.8, 0.3, np.nan])
    ci = paired_bootstrap(lambda i: float(x[i].mean()), len(x), np.repeat(["A", "B", "C"], 2))
    assert math.isnan(ci.low) and not ci.above_zero and not ci.high_below(1e9)
    assert math.isnan(auc(x, y)) and math.isnan(auc(np.arange(6.0), np.ones(6)))


def test_check_2_scores_every_future_on_the_same_observed_players(event):
    class _Blind:
        """Constant velocity without a prediction for track column 4 at any time."""

        def __init__(self, q):
            self.cv, self.col = g.ConstantVelocityFuture(q.scene), int(np.flatnonzero(q.def_cols == 4)[0])

        def at(self, t):
            s = self.cv.at(t)
            pos = s.defenders.pos.copy()
            pos[self.col] = np.nan
            return replace(s, defenders=replace(s.defenders, pos=pos))

    cv = g.player_errors(0, event, g.constant_velocity_factory)
    blind = g.player_errors(0, event, _Blind)
    assert len(blind) == len(cv) == 22  # the player without a prediction stays in the population
    assert sum(not math.isfinite(r.fde) for r in blind) == 1
    problems = g.population_problems({"constant_velocity": cv, "model": blind}, ("model",))
    assert problems and "without a finite prediction" in problems[0]
    assert g.population_problems({"constant_velocity": cv, "model": cv[1:]})[0].startswith("futures scored on")
    assert g.decide_movement_accuracy(1.0, 2.0, 1.5, 0.86, problems)[0] == g.INVALID
    assert g.decide_movement_accuracy(math.nan, 2.0, 1.5, 0.86)[0] == g.INVALID


def test_check_3_and_lookahead_refuse_invalid_predictions_and_missing_matches():
    y = np.tile([0, 1], 3)
    a, b = np.tile([0.7, 0.3], 3), np.tile([0.1, 0.9], 3)
    groups = np.repeat(["A", "B", "C"], 2)
    assert g.decide_movement_p(a, b, y, groups)[0] == "pass"
    nan = b.copy()
    nan[-1] = np.nan
    assert g.decide_movement_p(a, nan, y, groups)[0] == g.INVALID  # the review's false pass
    assert g.decide_movement_p(a, b, y, None)[0] == g.INVALID
    assert g.decide_movement_p(a, b, np.ones(6), groups)[0] == g.INVALID  # one outcome class
    assert g.decide_movement_p(a, b * 2, y, groups)[0] == g.INVALID  # not a probability
    assert g.decide_movement_p(a, b, y, groups, ["A", "B", "C", "D"])[0] == g.INVALID  # match D supplies no rows
    assert g.decide_lookahead(a, nan, y, groups)[0] == g.INVALID


def test_check_4_refuses_nonfinite_scores_missing_identities_and_missing_cost_rows(tmp_path):
    assert g.decide_value_gain([0.8, 0.2], [0.1, 0.9], [np.nan, np.nan], [False, True])[0] == g.INVALID
    path = tmp_path / "value_gain.json"
    v = {"frame": [0.8, 0.2], "true": [0.1, 0.9], "model": [0.1, 0.9], "own_shot_10s": [False, True]}
    path.write_text(json.dumps({"oracle": {"v_go": True, "c_go": False}, "development": {"v": v}}))
    assert g.run_value_gain(path).state == g.INVALID  # no match identities
    v["groups"] = ["m1", "m2"]
    path.write_text(json.dumps({"oracle": {"v_go": True, "c_go": False}, "development": {"v": v}}))
    assert g.run_value_gain(path).state == "pass"
    assert g.run_value_gain(path, ["m1", "m2", "m3"]).state == g.INVALID  # match m3 is missing
    path.write_text(json.dumps({"oracle": {"v_go": True, "c_go": True}, "development": {"v": v}}))
    result = g.run_value_gain(path)
    assert result.state == g.INVALID and "turnover" in result.log[-1]


def test_check_5_needs_every_required_share_well_formed():
    assert g.REQUIRED_EVENT_SHARES == PASS_SHARES + SHOT_SHARES
    good = {name: _share(0.62, 60, 100) for name in g.REQUIRED_EVENT_SHARES}
    one = {"out_of_play_pass": _share(0.5, 10, 20)}
    assert g.decide_event_shares(one)[0] == g.INVALID  # the review's false pass: one of nine shares
    for name, broken in (
        ("rebound_goal", {**good["rebound_goal"], "simulated": math.nan}),
        ("rebound_goal", {**good["rebound_goal"], "measured_n": 0, "measured_k": 0}),
        ("rebound_goal", {**good["rebound_goal"], "ci": [None, None]}),
        ("rebound_goal", {**good["rebound_goal"], "by_match": {"m1": [1, 5]}}),
    ):
        assert g.decide_event_shares({**good, name: broken})[0] == g.INVALID
    assert g.decide_event_shares(good, SHARE_MATCHES)[0] == "pass"
    assert g.decide_event_shares(good, ["m1"])[0] == g.INVALID  # counts from a match outside the scope


def test_check_5_needs_every_match_and_the_ci_its_counts_give():
    """Codex round 2: nine shares, all from one of 18 matches, each with a supplied CI of [0, 1], passed."""
    good = {name: _share(0.62, 60, 100) for name in g.REQUIRED_EVENT_SHARES}
    assert g.decide_event_shares(good, [*SHARE_MATCHES, "m5"])[0] == g.INVALID  # m5 supplies no counts
    one_match = {
        name: {"simulated": 0.8, "measured_k": 0, "measured_n": 2, "ci": [0, 1], "by_match": {"m1": [0, 2]}}
        for name in g.REQUIRED_EVENT_SHARES
    }
    assert g.decide_event_shares(one_match, SHARE_MATCHES)[0] == g.INVALID
    wide = {**good, "rebound_goal": _share(0.62, 60, 100, [0.0, 1.0])}
    assert g.decide_event_shares(wide, SHARE_MATCHES)[0] == g.INVALID  # not the CI of its counts


def test_check_5_requires_the_goal_by_deflection_share():
    assert "goal_deflection" in g.REQUIRED_EVENT_SHARES
    good = {name: _share(0.62, 60, 100) for name in g.REQUIRED_EVENT_SHARES}
    without = {k: v for k, v in good.items() if k != "goal_deflection"}
    assert g.decide_event_shares(without, SHARE_MATCHES)[0] == g.INVALID
    # The refit scores every shot share the contact constants move, the goal by deflection too.
    assert tuple(n for n in SHOT_SHARES if n != "rebound_goal") == es.SHOT_REFIT_SHARES
    assert "goal_deflection" in es.SHOT_REFIT_SHARES


def test_a_block_into_the_mouth_is_a_goal_by_deflection_share():
    scene = Scene(Team.build([(90.0, 34.0), (60.0, 10.0)]), Team.build([(30.0, 60.0), (95.0, 10.0)], gk=1), 0)
    pos = np.stack([np.linspace(100.0, 108.0, 17), np.full(17, GOAL_Y), np.full(17, 1.0)], -1)[None]
    balls = LooseBalls(pos, 0.5 + np.arange(17)[None] * 0.1, np.array([0.5]), np.array([0.25]), np.array([False]),
                       [None])  # fmt: skip
    race = loose_ball_race(FrameFuture(scene), balls, EngineConstants())
    got = es.shot_shares(ShotTree([("wide", 0.75, 0.0)], [("blocked", 0, 1, 0.25)], race))
    assert got["goal_deflection"] == pytest.approx(0.25, abs=1e-3)  # nobody reaches it before it crosses the line
    assert got["corner_after_shot"] == pytest.approx(0.0, abs=1e-3)
    assert es.shot_shares(ShotTree([("wide", 1.0, 0.0)], [], None))["goal_deflection"] == 0.0


def test_summarize_counts_a_goal_after_a_touch_among_all_failed_shots():
    def shot(match, deflected, corner=False):
        real = {"match_id": match, "branch": "blocked", "near": True, "corner": corner, "attacker_recovery": None,
                "rebound_goal": None, "deflected_goal": deflected}  # fmt: skip
        return real, {"corner_after_shot": 0.1, "goal_deflection": 0.05}

    s = es.summarize([], [shot("a", True), shot("a", False, True), shot("b", False), shot("b", False)])
    assert (s["goal_deflection"]["measured_k"], s["goal_deflection"]["measured_n"]) == (1, 4)
    assert s["goal_deflection"]["simulated"] == pytest.approx(0.05)
    assert s["goal_deflection"]["by_match"] == {"a": [1, 2], "b": [0, 2]}
    assert (s["corner_after_shot"]["measured_k"], s["corner_after_shot"]["measured_n"]) == (1, 4)


def test_deflected_goals_read_the_idsse_deflection_attributes(tmp_path, monkeypatch):
    xml = """<PutDataRequest>
      <Event CalculatedFrame="10100"><ShotAtGoal Player="p1"><SuccessfulShot DeflectionPlayer="d1"/></ShotAtGoal></Event>
      <Event CalculatedFrame="10200"><ShotAtGoal Player="p1"><SuccessfulShot DeflectionKeeper="k1"/></ShotAtGoal></Event>
      <Event CalculatedFrame="10300"><ShotAtGoal Player="p1"><SuccessfulShot GoalZone="5"/></ShotAtGoal></Event>
      <Event CalculatedFrame="10400"><ShotAtGoal Player="p1"><BlockedShot Player="d1"/></ShotAtGoal></Event>
    </PutDataRequest>"""
    (tmp_path / "DFL_03_02_events_raw_X.xml").write_text(xml)
    monkeypatch.setattr(es.td, "IDSSE", tmp_path)
    assert es.deflected_goals("X") == {100: "blocked", 200: "saved"}


def test_check_7_refuses_missing_responses_matches_and_ratings(tmp_path, monkeypatch):
    groups = np.array(["a", "b", "c"])
    assert g.decide_anticipation([0.0, 0.0], ["a", "b"])[0] == "pass"
    assert g.decide_anticipation([0.0, 0.0, np.nan], groups)[0] == g.INVALID  # the review's false pass
    assert g.decide_anticipation([0.0, 0.0], ["a", "b"], expected_groups=["a", "b", "c"])[0] == g.INVALID
    key = [{"id": f"s{i}", "played": i < 10, "match": g.PLAUSIBILITY_MATCHES[i % 18], "frame": i} for i in range(20)]
    full = {f"s{i}": 4.0 for i in range(20)}
    assert g.decide_plausibility(full, key)[0] == "pass"
    assert g.decide_plausibility({"s0": 22, "s10": 22}, key)[0] == g.INVALID  # two of twenty, off the scale
    assert g.decide_plausibility(dict.fromkeys(full, 99), key)[0] == g.INVALID
    assert g.decide_plausibility({**full, "s3": math.nan}, key)[0] == g.INVALID
    assert g.decide_plausibility({**full, "extra": 3.0}, key)[0] == g.INVALID
    # Codex round 2: a two-scene key, and 1 played against 19 unplayed scenes without provenance, both passed.
    two = [{"id": "a", "played": False, "match": key[0]["match"], "frame": 1}, {**key[0], "id": "b"}]
    assert g.decide_plausibility({"a": 3, "b": 3}, two)[0] == g.INVALID
    skew = [{"id": f"scene-{k}", "played": k != 0} for k in range(20)]
    assert g.decide_plausibility({r["id"]: 3 for r in skew}, skew)[0] == g.INVALID
    no_source = [{k: v for k, v in r.items() if k != "match"} for r in key]
    assert g.decide_plausibility(full, no_source)[0] == g.INVALID
    assert g.combine_check_7("pass", None) == "waits"
    assert g.combine_check_7("pass", "pass") == "pass"
    assert g.combine_check_7("pass", g.INVALID) == g.INVALID
    assert g.combine_check_7("fail", None) == "fail"

    class _Pool:
        def __init__(self, *a):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(g, "ProcessPoolExecutor", _Pool)
    monkeypatch.setattr(g, "anticipation_rows", lambda ev, spec, ex: (np.zeros(3), np.zeros(3), groups))
    reacting = (np.array([0.2, 0.3, 0.25]), np.full(3, 0.2), np.full(3, 0.4), groups)
    monkeypatch.setattr(g, "control_rows", lambda ev, spec, ex: reacting)
    result = g.run_anticipation([], "learned", 1, tmp_path, ["a", "b", "c"])
    assert result.state == "waits" and result.numbers["numerical_state"] == "pass"
    (tmp_path / "plausibility_review_key.json").write_text(json.dumps(key))
    (tmp_path / g.PLAUSIBILITY_SCORES).write_text(json.dumps({"s0": 3.0, "s10": 3.0}))
    assert g.run_anticipation([], "learned", 1, tmp_path, ["a", "b", "c"]).state == g.INVALID
    (tmp_path / g.PLAUSIBILITY_SCORES).write_text(json.dumps(full))
    assert g.run_anticipation([], "learned", 1, tmp_path, ["a", "b", "c"]).state == "pass"
    assert g.run_anticipation([], "learned", 1, tmp_path, ["a", "b", "c", "d"]).state == g.INVALID
    monkeypatch.setattr(g, "control_rows", lambda ev, spec, ex: (np.zeros(3), np.zeros(3), np.full(3, 0.4), groups))
    inert = g.run_anticipation([], "learned", 1, tmp_path, ["a", "b", "c"])
    assert inert.state == "fail" and inert.numbers["control_state"] == "fail"  # prefix test alone would pass


def test_a_smoke_run_writes_its_own_file_and_records_its_provenance(tmp_path):
    result = g.CheckResult(8, "crn", "pass", "bar", provenance={"model": "label_engine", "scope": ["x"]})
    path = result.write(tmp_path, smoke=True)
    assert path.name == "check_8_smoke.json" and not (tmp_path / "check_8.json").exists()
    prov = json.loads(path.read_text())["provenance"]
    assert prov["smoke"] is True and prov["revision"] and prov["model"] == "label_engine"


def test_scoreboard_reads_only_gate_records_of_this_model_revision_and_scope(tmp_path):
    def record(n, **prov):
        base = {"model": "learned", "scope": list(g.GATE_SCOPES[n]), "revision": "abc", "smoke": False}
        d = {"check": n, "name": f"check {n}", "state": "pass", "log": [], "provenance": {**base, **prov}}
        (tmp_path / f"check_{n}.json").write_text(json.dumps(d))

    record(3)
    assert g.gate_files(tmp_path, "learned", "abc")["3"]["state"] == "pass"
    for bad in ({"model": "other"}, {"revision": "def"}, {"smoke": True}, {"scope": ["J03WR9"]}):
        record(3, **bad)
        got = g.gate_files(tmp_path, "learned", "abc")["3"]
        assert got["state"] == "stale" and got["recorded"] == "pass"
    (tmp_path / "check_3.json").write_text(json.dumps({"name": "old", "state": "pass", "log": []}))
    assert g.gate_files(tmp_path, "learned", "abc")["3"]["state"] == "stale"  # no provenance at all
    record(8, model="label_engine", inputs=g.label_input_hashes(None))
    assert g.gate_files(tmp_path, "learned", "abc")["8"]["state"] == "pass"  # check 8's model is its label engine
    assert g.gate_files(tmp_path, "learned", "abc-dirty")["8"]["state"] == "stale"
    # Codex round 2: a record declaring this revision passed with another label engine and no input digest.
    for bad in ({"model": "learned_label"}, {"inputs": {}}, {"inputs": {"value_shape.json": "0" * 64}}):
        record(8, **{"model": "label_engine", "inputs": g.label_input_hashes(None), **bad})
        assert g.gate_files(tmp_path, "learned", "abc")["8"]["state"] == "stale"
    record(5, model="event_shares.json")
    assert g.gate_files(tmp_path, "learned", "abc")["5"]["state"] == "stale"  # no digest of its input file
    record(5, model="event_shares.json", inputs={"event_shares.json": "ab"})
    assert g.gate_files(tmp_path, "learned", "abc")["5"]["state"] == "pass"


# --------------------------------------------------------------------------------------------------------------------
# Check 6: realism
# --------------------------------------------------------------------------------------------------------------------


def test_realism_passes_a_classifier_at_chance_and_fails_a_separating_one():
    rng = np.random.default_rng(6)
    y = np.repeat([1, 0], 300)
    assert g.decide_realism(rng.random(600), y, cv_auc=0.62)[0] == "pass"
    assert g.decide_realism(y + rng.normal(0, 0.3, 600), y, cv_auc=0.99)[0] == "fail"  # above 0.65


def test_realism_decides_on_the_prd_bar_alone_and_reports_the_margin():
    rng = np.random.default_rng(10)
    y = np.repeat([1, 0], 2000)
    scores = y * 0.5 + rng.normal(0, 1, 4000)  # AUC about 0.64
    state, numbers, _ = g.decide_realism(scores, y, cv_auc=0.66)
    assert numbers["auc"] < bars.REALISM_MAX_AUC and state == "pass"  # only 0.02 below constant velocity
    assert numbers["exploratory_margin_vs_constant_velocity"] == pytest.approx(0.66 - numbers["auc"])
    assert g.decide_realism(scores, y, cv_auc=None)[0] == "pass"
    assert g.decide_realism(y * 1.5 + rng.normal(0, 1, 4000), y, cv_auc=0.99)[0] == "fail"


def test_run_realism_reads_the_model_and_constant_velocity_probes(tmp_path):
    y = np.repeat([1.0, 0.0], 50)
    for future, oof in (("learned", np.full(100, 0.5)), ("constant_velocity", y)):
        g.realism_path(tmp_path, future).write_text(
            json.dumps({"future": future, "oof": oof.tolist(), "y": y.tolist()})
        )
    result = g.run_realism(tmp_path, "learned")
    assert result.state == "pass" and result.numbers["constant_velocity_auc"] == 1.0
    assert g.run_realism(tmp_path, "missing").state == "waits"


def test_shape_features_read_the_scene(event):
    q = g.build_query(event)
    f = g.shape_features(q.scene, q.scene.ball)
    names = dict(zip(g.SHAPE_FEATURES, f, strict=True))
    assert len(f) == len(g.SHAPE_FEATURES)
    assert names["att_width"] == pytest.approx(28.0, abs=1e-6)
    shifted = g.shape_features(g.ConstantVelocityFuture(q.scene).at(2.0), q.scene.ball)
    assert dict(zip(g.SHAPE_FEATURES, shifted, strict=True))["att_centroid_dx"] == pytest.approx(
        names["att_centroid_dx"] + 2.0, abs=1e-6
    )


def test_realism_probe_separates_shifted_shapes_offline():
    pytest.importorskip("sklearn")
    from halo_sport.realism_probe import out_of_fold  # noqa: PLC0415  (scikit-learn lives outside the Halo env)

    rng = np.random.default_rng(7)
    groups = np.repeat(np.arange(10), 60)
    same = rng.normal(0, 1, (600, 4))
    y = np.tile(np.repeat([1, 0], 30), 10)
    oof_same, _ = out_of_fold(same, y, groups)
    shifted = same + y[:, None] * 1.5
    oof_shifted, _ = out_of_fold(shifted, y, groups)
    assert g.decide_realism(oof_same, y, cv_auc=0.7)[0] == "pass"
    assert g.decide_realism(oof_shifted, y, cv_auc=0.7)[0] == "fail"


def test_ghost_test_export_hides_the_key(event, tmp_path):
    scenes_path, key_path = g.export_ghost_test([event], g.constant_velocity_factory, tmp_path)
    scenes, key = json.loads(scenes_path.read_text()), json.loads(key_path.read_text())
    assert len(scenes) == len(key) == 1
    assert "real" not in json.dumps(scenes)
    real = scenes[0][f"arrival_{key[0]['real']}"]
    truth = g._turn(g._TRACKS["synthetic"].pos[END, 0], 1)  # the passer is in team 1, so column 0 defends
    assert real["defenders"][0]["x"] == pytest.approx(truth[0], abs=0.01)
    assert g.score_ghost_test({"ghost-01": key[0]["real"]}, key)["accuracy"] == 1.0


# --------------------------------------------------------------------------------------------------------------------
# Check 7: counterfactual tests
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _ReactingFuture:
    """Moves every defender toward the destination of its own query's ball path: ``played`` metres when that path is
    the real one (read from the tracking after the release), ``unplayed`` metres when it is not."""

    query: g.MovementQuery
    played: float
    unplayed: float

    def at(self, t):
        s = self.query.scene
        k = int(np.argmin(np.abs(self.query.ball_times - (END - RELEASE) / FPS)))
        dest = self.query.ball_xyz[k, :2]
        real = g._turn(self.query.track.ball[END, :2], self.query.attack_sign)
        size = self.played if np.allclose(dest, real) else self.unplayed
        d = s.defenders
        u = dest - d.pos
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        moved = Team(d.pos + d.vel * t + u * size * min(t, 1.0), d.vel, d.top_speed, d.max_acc, d.max_dec, d.is_gk)
        return Scene(s.attackers, moved, s.passer)


def test_anticipation_response_is_zero_for_constant_velocity_and_measures_only_the_ball_path(event):
    assert g.anticipation_gaps(event, g.static_factory) == (0.0, 0.0)
    # Both runs share the release velocities: constant velocity has no ball-path response, though its old gap has.
    response_cv, old_gap_cv = g.anticipation_gaps(event, g.constant_velocity_factory)
    assert response_cv == 0.0 and old_gap_cv != 0.0
    # On top of the same velocities, a pull toward each run's destination: the response is linear in the pulls,
    # 0.3 * |u_real - u_mirror|^2 * (played + unplayed) / 2 per defender over 0.6 s.
    even, _ = g.anticipation_gaps(event, lambda q: _ReactingFuture(q, 1.0, 1.0))
    half, _ = g.anticipation_gaps(event, lambda q: _ReactingFuture(q, 0.5, 0.5))
    skew, _ = g.anticipation_gaps(event, lambda q: _ReactingFuture(q, 2.0, 0.5))
    assert even > 0.0
    assert half == pytest.approx(even / 2, rel=1e-9) and skew == pytest.approx(1.25 * even, rel=1e-9)


def test_anticipation_passes_only_when_the_upper_end_of_the_ci_is_below_five_centimetres():
    rng = np.random.default_rng(8)
    groups = np.arange(400) % 4
    state, numbers, _ = g.decide_anticipation(rng.normal(0, 0.05, 400), groups, rng.normal(0.3, 0.3, 400))
    assert state == "pass" and numbers["exploratory_old_gap_m"].low > 0  # the old gap never decides
    assert set(numbers["by_match"]) == {"0", "1", "2", "3"}
    assert g.decide_anticipation(np.full(400, 0.049), groups)[0] == "pass"
    assert g.decide_anticipation(np.full(400, 0.051), groups)[0] == "fail"
    assert g.decide_anticipation(np.full(400, -0.3), groups)[0] == "pass"
    spread = 0.04 + 0.1 * (groups - 1.5)  # mean 0.04, matches far apart: the CI reaches past 0.05
    assert g.decide_anticipation(spread, groups)[0] == "fail"


@dataclass(frozen=True)
class _CausalFuture:
    """Constant velocity plus a pull toward the ball where its path was ``delay`` seconds ago (from the release
    ball), growing at 1 m/s: it reads only past ball tokens, so it cannot anticipate."""

    query: g.MovementQuery
    delay: float = 0.2

    def at(self, t):
        s = g.ConstantVelocityFuture(self.query.scene).at(t)
        seen = max(0.0, t - self.delay)
        ball = g.ball_on_path(self.query, seen)
        d = s.defenders
        u = ball - self.query.scene.ball
        pull = u * seen / max(float(np.linalg.norm(u)), 1e-9)
        return Scene(s.attackers, replace(d, pos=d.pos + pull), s.passer)


def test_check_7_positive_control_after_the_first_informative_token(event):
    q = g.build_query(event)
    assert g.first_informative_time(q) == pytest.approx(0.1)  # the paths split at the first token after release
    cv = g.control_response(event, g.constant_velocity_factory)
    causal = g.control_response(event, _CausalFuture)
    assert cv[0] == 0.0 and cv[3] == pytest.approx(0.1 + g.CONTROL_DELAY_S)
    assert causal[0] > 0.1 and causal[1] > 0.0
    # The real defenders run at the constant velocity of the synthetic track: no real response beyond it.
    assert cv[2] == pytest.approx(0.0, abs=1e-4)  # float32 track
    groups = np.repeat(["a", "b", "c"], 4)
    assert g.decide_control(np.full(12, cv[0]), groups)[0] == "fail"  # an inert future fails the control
    assert g.decide_control(np.full(12, causal[0]), groups)[0] == "pass"
    assert g.decide_control(np.r_[np.full(11, causal[0]), np.nan], groups)[0] == g.INVALID
    late = g.MovementEvent(event.rp, RELEASE + 10, event.kind)  # the ball arrives 1 s after release
    assert g.control_response(late, _CausalFuture) is None


def test_plausibility_export_moves_the_ball_and_stops_the_path_at_the_arrival(event, tmp_path):
    scenes_path, _ = g.export_plausibility([event, event], g.constant_velocity_factory, tmp_path)
    for scene in json.loads(scenes_path.read_text()):
        balls = [r["ball"] for r in scene["response"]]
        assert len({tuple(b) for b in balls}) == len(balls)  # the ball is where its path is at each review time
        assert balls[0] != scene["at_pass"]["ball"]
        assert len(scene["ball_path"]) == (END - RELEASE) + 1  # tokens 0 to 2.0 s, nothing after the arrival
        assert scene["ball_path"][-1] == balls[-1]


def test_errors_and_anticipation_are_in_physical_metres(event, monkeypatch):
    # Every player runs 1 pitch unit/s along x; a static future misses each by 2 units along x at the 2 s end.
    on_pitch = g.player_errors(0, event, g.static_factory)
    assert {round(r.fde, 6) for r in on_pitch} == {2.0}
    monkeypatch.setattr(td, "skillcorner_pitch", lambda match_id: (106.0, 70.0))
    stretched = g.player_errors(0, event, g.static_factory)
    assert {round(r.fde, 6) for r in stretched} == {round(2.0 * 106.0 / PITCH_X, 6)}
    _, old_gap = g.anticipation_gaps(event, g.constant_velocity_factory)
    response, _ = g.anticipation_gaps(event, lambda q: _ReactingFuture(q, 1.0, 1.0))
    monkeypatch.setattr(td, "skillcorner_pitch", lambda match_id: (PITCH_X, PITCH_Y))
    assert old_gap != pytest.approx(g.anticipation_gaps(event, g.constant_velocity_factory)[1], abs=1e-9)
    assert response != pytest.approx(g.anticipation_gaps(event, lambda q: _ReactingFuture(q, 1.0, 1.0))[0], abs=1e-9)
    np.testing.assert_allclose(g.metres_per_unit(g.build_query(event).track), [1.0, 1.0])


def test_mirrored_query_mirrors_the_ball_across_the_tracked_release_ball(event):
    q = g.build_query(event)
    # The tracked ball at the release sits 1.5 m off the passer: the mirrored path must still start there.
    xyz = q.ball_xyz.copy()
    xyz[:, 1] += 1.5
    q = g.MovementQuery(**{**q.__dict__, "ball_xyz": xyz})
    m = q.mirrored_ball()
    np.testing.assert_allclose(m.ball_xyz[0], q.ball_xyz[0])
    np.testing.assert_allclose(m.ball_xyz[:, 1] + q.ball_xyz[:, 1], 2 * q.ball_xyz[0, 1])
    np.testing.assert_array_equal(m.ball_xyz[:, 0], q.ball_xyz[:, 0])


def test_plausibility_review_export_and_bar(event, tmp_path, monkeypatch):
    monkeypatch.setattr(g, "PLAUSIBILITY_MATCHES", ("synthetic",))
    scenes_path, key_path = g.export_plausibility([event] * 20, g.constant_velocity_factory, tmp_path)
    scenes, key = json.loads(scenes_path.read_text()), json.loads(key_path.read_text())
    assert sorted(k["played"] for k in key) == [False] * 10 + [True] * 10
    assert "played" not in json.dumps(scenes)
    assert scenes[0]["response"][-1]["t"] == pytest.approx(2.0)
    played = [k["id"] for k in key if k["played"]]
    unplayed = [k["id"] for k in key if not k["played"]]
    assert g.decide_plausibility({**dict.fromkeys(played, 4.0), **dict.fromkeys(unplayed, 3.6)}, key)[0] == "pass"
    assert g.decide_plausibility({**dict.fromkeys(played, 4.0), **dict.fromkeys(unplayed, 3.0)}, key)[0] == "fail"
    # Codex round 2: a two-scene export passed with two ratings. The key must be the PRD's 20 scenes, 10 and 10.
    _, short = g.export_plausibility([event, event], g.constant_velocity_factory, tmp_path / "short")
    short_key = json.loads(short.read_text())
    two = {k["id"]: 4.0 for k in short_key}
    assert g.decide_plausibility(two, short_key)[0] == g.INVALID


# --------------------------------------------------------------------------------------------------------------------
# Check 8: common random numbers; check 10: speed
# --------------------------------------------------------------------------------------------------------------------


def _ev_draws(common: float, own: float, seed: int, n: int = 12) -> np.ndarray:
    """EV of 3 options: shared noise with weight ``common`` plus per-option noise with weight ``own``."""
    rng = np.random.default_rng(seed)
    shared = rng.normal(0, 1, (n, 1))
    return np.array([10.0, 8.0, 0.0]) + common * shared + own * rng.normal(0, 1, (n, 3))


def test_crn_passes_when_shared_draws_dominate_and_fails_when_they_do_not():
    good = [
        g.crn_standard_errors(
            _ev_draws(3.0, 0.5, 3 * k), _ev_draws(3.0, 0.5, 3 * k + 1), _ev_draws(3.0, 0.5, 3 * k + 2)
        )
        for k in range(200)
    ]
    bad = [
        g.crn_standard_errors(
            _ev_draws(0.0, 1.0, 3 * k), _ev_draws(0.0, 1.0, 3 * k + 1), _ev_draws(0.0, 1.0, 3 * k + 2)
        )
        for k in range(200)
    ]
    state, numbers, _ = g.decide_crn(*zip(*good, strict=True))
    assert state == "pass" and numbers["cut"] > 0.7
    assert g.decide_crn(*zip(*bad, strict=True))[0] == "fail"


def test_crn_picks_best_and_second_on_the_separate_draws_and_reports_flips():
    shared = np.array([[10.0, 0.0, 1.0], [10.0, 2.0, 3.0], [10.0, 4.0, 5.0]])
    select = np.array([[0.0, 9.0, 8.0]] * 3)  # options 1 and 2 lead here, not option 0
    se_crn, _ = g.crn_standard_errors(shared, shared, select)
    assert se_crn == 0.0  # options 1 and 2 move together; option 0 against either would not
    _, numbers, lines = g.decide_crn([0.1, 0.1, 0.1, 0.1], [0.2, 0.2, 0.2, 0.2], [True, False, False, False])
    assert numbers["best_option_flip_share"] == 0.25 and "1 of 4" in lines[-1]


def test_ev_samples_share_each_draw_across_options(event):
    q = g.build_query(event)
    options = g.decision_options(q.scene)
    perception = g.perceive(g.decision_frame(q), np.random.default_rng(0), g.PerceptionConstants())
    consts = g.PerceptionConstants(key_samples=3)
    seen: list[int] = []

    def label(engine, scene, opts, seed):
        seen.append(seed)
        return [g.OptionLabel(0.5, float(seed % 7), 0.0, float(seed % 7), False) for _ in opts]

    ev = g.ev_samples(g.fitted_engine(), perception, options, label, 11, consts)
    assert ev.shape == (3, len(options))
    assert len(seen) == 3 and (ev == ev[:, :1]).all()


def test_speed_bar_is_the_mean_of_one_eight_option_evaluation():
    assert g.decide_speed([0.012, 0.018, 0.025])[0] == "pass"  # mean 18.3 ms
    assert g.decide_speed([0.015, 0.030, 0.030])[0] == "fail"  # mean 25 ms
    result = g.CheckResult(10, "8-option speed", "fail", "bar")
    assert result.fallback.startswith("Cut 1: 4 deflection samples")


def test_decision_options_are_eight_generated_passes_far_from_goal(event):
    scene = g.build_query(event).scene
    options = g.decision_options(scene)
    assert len(options) == bars.SPEED_OPTIONS  # 10 teammates, far from goal: no shot
    assert all(o.aim is not None for o in options)


def test_shared_option_shuffle_is_seeded_and_moves_the_shot_off_slot_one():
    consts = EngineConstants()
    rng = np.random.default_rng(4)
    pos = np.column_stack([rng.uniform(60, 100, 11), rng.uniform(5, 63, 11)])
    pos[0] = (88.0, 34.0)
    att = Team.build(pos, rng.normal(0, 4, (11, 2)), consts=consts)
    scene = Scene(att, Team.build(rng.uniform(60, 104, (11, 2)), gk=0, consts=consts), 0)
    slots = []
    for frame in range(0, 4000, 20):
        options, who = opts.decision_options(scene, "1874553", frame)
        cut, cut_who = opts.generate_options(scene, opts.option_count("1874553", frame))
        assert sorted(map(repr, options)) == sorted(map(repr, cut)) and sorted(who) == sorted(cut_who)
        assert (options, who) == opts.decision_options(scene, "1874553", frame)  # seeded: every caller alike
        assert all(o.aim is None for o, w in zip(options, who, strict=True) if w == opts.SHOT)
        slots.append(who.index(opts.SHOT))
    assert set(slots) == set(range(opts.MAX_OPTIONS))  # the shot takes every slot, not always the first
    assert slots.count(0) < len(slots) / 3


class _FakeKey:
    def __init__(self, ev_samples):
        self.ev_samples = tuple(ev_samples)
        self.ev = float(np.mean(ev_samples))


def _fake_generator(monkeypatch, dropped=()):
    """``generate_dataset.label`` and ``answer_key`` without labelling: 3 options whose 48 antithetic samples share
    one draw per pair; moments whose key is in ``dropped`` fail the generator's ``g_min`` filter."""
    calls = {"label": [], "key": []}

    def samples(rng):
        common = np.repeat(rng.normal(0, 3, 24), 2)
        return [10 + common + rng.normal(0, 0.5, 48), 8 + common + rng.normal(0, 0.5, 48), rng.normal(0, 0.5, 48)]

    def label(m, seed, cfg, offside=None):
        calls["label"].append((m, seed, cfg))
        keys = [_FakeKey(x) for x in samples(np.random.default_rng(seed))]
        options = [g.Option("ground", (60.0, 30.0)), g.Option("ground", (70.0, 40.0)), g.Option("shot:placed")]
        return gd.Decision(m, "perception", None, None, options, keys, None, True, 0.5, 0.1, None, None)

    def key(perception, options, engine, rng, cfg, offside):
        calls["key"].append((perception, list(options), cfg, offside))
        return [_FakeKey(x) for x in samples(rng)]

    monkeypatch.setattr(gd, "label", label)
    monkeypatch.setattr(gd, "drop_reason", lambda d: "g_below_g_min" if d.moment.key in dropped else None)
    monkeypatch.setattr(g, "answer_key", key)
    monkeypatch.setattr(g, "label_engine", lambda: None)
    return gd, calls


def test_decision_options_come_from_the_perception_only(event):
    q = g.build_query(event)
    perception = g.perceive(g.decision_frame(q), np.random.default_rng(0), g.PerceptionConstants())
    assert g.sampled_decision_options(event, perception)
    with pytest.raises(TypeError):
        g.sampled_decision_options(event, q.scene)


def test_check_8_measures_generated_decisions_at_the_corpus_setting(monkeypatch):
    """Codex round 2: Check 8 labelled release frames with 2 independent samples. It now labels the generator's
    decisions (``generate_dataset.label``, 48 antithetic samples), keeps only those the generator keeps, and takes
    its standard errors from the 24 pair means of two further keys on the same perception and options."""
    gd, calls = _fake_generator(monkeypatch, dropped={"m:2"})
    kept = g._crn_job((gd.Moment("m", 1, 0, 1), 5))
    assert g._crn_job((gd.Moment("m", 2, 0, 1), 6)) == "g_below_g_min"
    cfg = calls["label"][0][2]
    assert cfg.key_samples == gd.CORPUS_KEY_SAMPLES == 48 and cfg.antithetic
    assert len(calls["key"]) == 2  # two further keys for the kept decision only
    assert all(k[0] == "perception" and k[2] == cfg and k[3] is True and len(k[1]) == 3 for k in calls["key"])
    se_crn, se_ind, flip, record = kept
    # Shared pair draws cancel in EV_best - EV_second with common random numbers, not without them.
    assert se_crn < 0.5 * se_ind
    assert record["moment"] == "m:1" and len(record["options"]) == 3
    pairs = g.pair_means([_FakeKey(np.arange(48.0))])
    assert pairs.shape == (24, 1) and pairs[0, 0] == 0.5


def test_a_kicker_without_a_velocity_at_the_kick_is_skipped_not_raised(event, monkeypatch):
    """Codex round 2: the 1,000-decision Check 8 aborted at release 562, a kicker with a position but no finite
    velocity at the kick frame. ``load_events`` now drops him as ``scene_at`` would refuse him."""
    tr = g.track("synthetic")
    pos = tr.pos.copy()
    pos[event.rp.frame - 3, event.rp.passer] = np.nan  # the start of his 0.3 s velocity window
    monkeypatch.setitem(g._TRACKS, "synthetic", replace(tr, pos=pos))
    assert np.isfinite(pos[event.rp.frame, event.rp.passer]).all()
    assert not g.kicker_on_pitch(event)
    monkeypatch.setattr(g, "movement_events", lambda m: [event])
    assert g.load_events(["synthetic"]) == []
    with pytest.raises(ValueError, match="off the pitch"):
        g.build_query(event)


class _InlinePool:
    """A process pool that runs every job in this process."""

    def __init__(self, *a):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def map(self, fn, jobs, chunksize=1):
        return map(fn, jobs)


def test_check_8_records_revision_scene_source_input_hashes_and_options(monkeypatch, tmp_path):
    gd, _ = _fake_generator(monkeypatch, dropped={"m:1"})
    monkeypatch.setattr(bars, "CRN_DECISIONS", 2)
    monkeypatch.setattr(g, "ProcessPoolExecutor", _InlinePool)
    moments = [gd.Moment("m", f, 0, 1) for f in range(4)]
    result = g.run_crn(moments, None, 1)
    record = json.loads(result.write(tmp_path).read_text())
    prov = record["provenance"]
    assert prov["revision"] and prov["model"] == "label_engine" and prov["value_shape_source"] == "frame"
    assert "generated decisions" in prov["scene_source"] and "antithetic" in prov["scene_source"]
    fitted = g.Path(g.__file__).parent / "fitted"
    assert prov["inputs"]["value_shape.json"] == g.file_hash(fitted / "value_shape.json")
    assert set(prov["inputs"]) >= {"constants.json", "xt_grid.json", "decisions_and_options"}
    detail = record["numbers"]["decisions_detail"]
    assert len(detail) == 2 and all(d["match"] == "m" and len(d["options"]) >= 2 for d in detail)
    assert record["numbers"]["moments_not_generated"] == {"g_below_g_min": 1}
    with pytest.raises(ValueError, match="label engine"):
        g.run_crn(moments, "some.module:label", 1)


def test_decision_frame_remembers_off_cone_keeper_and_defenders(monkeypatch):
    """A passer running away from the defending keeper (>100 deg) still remembers the keeper and defenders behind
    him from 1.5 s earlier instead of dropping them into an empty-net scene; players untracked 1.5 s ago are skipped."""
    tr = _synthetic_track()
    # Passer is col 5 (team 1); defenders are even cols, with defending GK at col 0 (x ~ 22) and col 2 (x ~ 28).
    # Running col 5 along +x puts the defending GK and col 2 directly behind him (>100 deg off his view).
    t = np.arange(len(tr.pos)) / tr.fps
    pos = tr.pos.copy()
    pos[:, 5, 0] = 50.0 + 4.0 * t
    pos[RELEASE - 15, 2] = np.nan  # one defender behind the passer untracked 1.5 s earlier
    tr = replace(tr, pos=pos)
    monkeypatch.setitem(g._TRACKS, "synthetic", tr)
    monkeypatch.setattr(td, "skillcorner_pitch", lambda match_id: (PITCH_X, PITCH_Y))

    q = g.query_at("synthetic", RELEASE, 5, 1)
    frame = g.decision_frame(q)
    assert frame.past_att_pos is not None and frame.past_def_pos is not None
    assert frame.past_age == pytest.approx(1.5)
    np.testing.assert_allclose(frame.past_def_pos[frame.def_gk], tr.pos[RELEASE - 15, q.def_cols[frame.def_gk]])

    perception = g.perceive(frame, np.random.default_rng(0), g.PerceptionConstants())
    gks = [p for p in perception.players if p.team == g.DEFENDERS and p.is_gk]
    assert len(gks) == 1 and gks[0].age_s == pytest.approx(1.5)
    assert sum(p.team == g.DEFENDERS for p in perception.players) == len(q.def_cols) - 1
    assert all(np.isfinite([p.x, p.y, p.vx, p.vy]).all() for p in perception.players)

    # Without past positions, that same off-cone goalkeeper would vanish.
    old_perception = g.perceive(replace(frame, past_att_pos=None, past_def_pos=None), np.random.default_rng(0))
    assert not any(p.team == g.DEFENDERS and p.is_gk for p in old_perception.players)

    # Across a period boundary, past positions are omitted rather than read from the previous half.
    period = tr.period.copy()
    period[:RELEASE] = 0
    monkeypatch.setitem(g._TRACKS, "synthetic", replace(tr, period=period))
    early = g.decision_frame(g.query_at("synthetic", RELEASE, 5, 1))
    assert early.past_att_pos is None and early.past_def_pos is None


# --------------------------------------------------------------------------------------------------------------------
# Scoreboard
# --------------------------------------------------------------------------------------------------------------------


def _row(fde, coverage=None, realism=None, gap=(0.0, -0.02, 0.02)):
    return {
        "fde_1_3s": fde,
        "ade_1_3s": fde / 2,
        "fde_by_band": {"0-1s": fde / 3, "1-2s": fde},
        "coverage_2_sigma": coverage,
        "realism_auc": realism,
        "anticipation_response_m": list(gap),
        "exploratory_old_gap_m": [0.3, 0.2, 0.4],
    }


def test_scoreboard_verdicts_judge_the_model_against_the_baselines_of_the_same_table():
    table = {
        "static": _row(4.0, realism=0.64),
        "constant_velocity": _row(2.0, realism=0.62),
        "calibrated_physics": _row(1.6, realism=0.60),
        "learned": _row(1.1, coverage=0.87, realism=0.55),
    }
    good = g.scoreboard_verdicts(table, "learned")
    assert {v["state"] for v in good.values()} == {"pass"} and len(good) == 3
    table["learned"] = _row(1.5, coverage=0.87, realism=0.70, gap=(0.2, 0.1, 0.3))
    bad = g.scoreboard_verdicts(table, "learned")
    assert {v["state"] for v in bad.values()} == {"fail"}
    board = {
        "scope": "inner",
        "matches": ["a"],
        "events": 3,
        "oracle_exclusions": {"pass after a throw-in": 7, "reception by a teammate other than the target": 1},
        "model": "learned",
        "futures": table,
        "verdicts": bad,
        "gate_files": {},
    }
    text = g.scoreboard_markdown(board)
    assert "| FDE 1–3 s (m) | 4.000 | 2.000 | 1.600 | 1.500 |" in text
    assert "Check 2 movement_accuracy: **fail**" in text
    assert "7 pass after a throw-in; 1 reception by a teammate other than the target." in text


def test_oracle_exclusions_count_throw_ins_and_other_receivers(monkeypatch):
    def row(end="pass", before="", outcome="successful", start="pass_reception", player="p", target="p"):
        return {"end_type": end, "game_interruption_before": before, "pass_outcome": outcome,
                "start_type": start, "player_id": player, "player_targeted_id": target}  # fmt: skip

    rows = [
        row(before="throw_in_for", target="b"),
        row(player="a", target="b"),  # its next row is received by c, not b
        row(player="c", target="d"),  # received by d: kept
        row(player="d", outcome="unsuccessful", target="e"),
        row(end="shot", before="throw_in_for", start="pass_interception", player="x"),
        row(before="throw_in_against", player="f"),
    ]
    rows[2]["player_id"] = "c"
    monkeypatch.setattr(td, "skillcorner_possessions", lambda match_id: rows)
    got = g.oracle_exclusions(["m1", "m2"])
    assert got == {"pass after a throw-in": 4, "reception by a teammate other than the target": 2}
    assert set(g.oracle_exclusions([td.IDSSE_MATCHES[0]]).values()) == {0}


def test_label_engine_uses_the_fitted_tree_constants(monkeypatch):
    monkeypatch.setattr(g, "_LABEL_ENGINE", [])
    tc = g.label_engine().trees.tc
    assert tc == TreeConstants.fitted()
    assert tc != TreeConstants()
    assert tc.clearance is not None


def test_label_engine_uses_the_frame_value_shape(monkeypatch):
    """The label engine has no future provider, so its value model and betas are the "frame" source's."""
    monkeypatch.setattr(g, "_LABEL_ENGINE", [])
    engine = g.label_engine()
    assert engine.futures is None
    model, betas = load_value_shape("frame")
    learned, learned_betas = load_value_shape("learned")
    assert np.array_equal(engine.model.z_v, model.z_v)
    assert np.array_equal(engine.model.z_c, model.z_c)
    assert engine.consts.beta_v == betas["beta_v"]
    assert engine.consts.beta_c == betas["beta_c"]
    assert not np.array_equal(model.z_v, learned.z_v) or betas != learned_betas  # the test can tell the sources apart


def test_inner_matches_are_calibration_matches_and_scopes_never_hold_held_out_ones():
    assert set(g.INNER_MATCHES) <= set(td.IDSSE_MATCHES) | set(td.SC_CALIBRATION)
    for matches in (*g.SCOPES.values(), g.REALISM_MATCHES):
        assert not set(matches) & set(td.SC_HELD_OUT)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


def test_chase_scene_starts_each_defender_from_his_predicted_state():
    att = Team.build([[50.0, 30.0], [60.0, 30.0]], gk=None)
    frame = Scene(att, Team.build([[70.0, 30.0], [80.0, 40.0]], [[0.0, 0.0], [0.0, 0.0]], gk=None), 0)
    predicted = Scene(att, Team.build([[71.0, 31.0], [79.0, 40.0]], [[4.0, 0.0], [0.0, -20.0]], gk=None), 0)
    moved = g.chase_scene(frame, predicted, reaction=0.25, clamp=11.5)
    d = moved.defenders
    np.testing.assert_allclose(d.pos[0] + 0.25 * d.vel[0], [71.0, 31.0])
    np.testing.assert_allclose(d.vel[0], [4.0, 0.0])
    assert np.hypot(*d.vel[1]) <= 11.5 + 1e-9
    np.testing.assert_allclose(moved.attackers.pos, frame.attackers.pos)


def test_movement_pass_ps_score_the_release_aim_against_the_deployed_engine(event):
    q = g.build_query(event)
    engine = Engine(EngineConstants())  # reaction 0, as deployed
    released = event.rp
    # A played aim 25 m off the release-time aim: neither arm may read it.
    rp = replace(released, played_aim=(released.aim[0] - 25.0, released.aim[1]))
    assert g.scene_pass_p(engine, q.scene, rp) != pytest.approx(g.scene_pass_p(engine, q.scene, released), abs=1e-6)
    p_pass, p_move, moved = g.movement_pass_ps(engine, q, g.constant_velocity_factory(q), rp, 0.2)
    # The baseline is the deployed engine (its own reaction) at the release aim, not the delayed one.
    delayed = with_constants(engine, reaction=0.2)
    assert p_pass == pytest.approx(g.scene_pass_p(engine, q.scene, released), abs=1e-12)
    assert p_pass != pytest.approx(g.scene_pass_p(delayed, q.scene, released), abs=1e-6)
    # Constant velocity is what the reach model's reaction drift assumes: the chase arm is the delayed engine's P.
    assert p_move == pytest.approx(g.scene_pass_p(delayed, q.scene, released), abs=1e-12) and not moved


def test_movement_pass_ps_freezes_the_line_and_flags_where_it_would_move(event):
    q = g.build_query(event)

    class Dropped:
        """Every defender 30 m deeper toward x = 0 and standing: the offside line falls behind attackers."""

        def at(self, t):
            d = q.scene.defenders
            return Scene(q.scene.attackers, replace(d, pos=d.pos - [30.0, 0.0], vel=d.vel * 0), q.scene.passer)

    chase = g.chase_scene(q.scene, Dropped().at(0.2), 0.2, EngineConstants().speed_clamp)
    # The scored chase keeps the release line; without the freeze, more attackers would be offside.
    np.testing.assert_array_equal(g.offside_mask(chase), g.offside_mask(q.scene))
    assert g.offside_mask(replace(chase, offside_line=None)).sum() > g.offside_mask(q.scene).sum()
    *_, moved = g.movement_pass_ps(Engine(EngineConstants()), q, Dropped(), event.rp, 0.2)
    assert moved


def test_load_events_skips_a_kicker_off_the_pitch(event, monkeypatch):
    off = replace(event, rp=replace(event.rp, frame=event.rp.frame + 1))
    tr = g.track("synthetic")
    pos = tr.pos.copy()
    pos[off.rp.frame, off.rp.passer] = np.nan
    monkeypatch.setitem(g._TRACKS, "synthetic", replace(tr, pos=pos))
    monkeypatch.setattr(g, "movement_events", lambda m: [event, off])
    assert g.load_events(["synthetic"]) == [event]
    with pytest.raises(ValueError, match="off the pitch"):
        g.build_query(off)


def test_pressure_held_keeps_the_release_pressure():
    att = Team.build([[50.0, 30.0], [60.0, 30.0]], gk=None)
    near = Scene(att, Team.build([[52.0, 30.0], [80.0, 40.0]], gk=None), 0)
    far = Scene(att, Team.build([[62.0, 40.0], [80.0, 40.0]], gk=None), 0)
    engine = Engine(EngineConstants())
    assert under_pressure(near, engine.consts) and not under_pressure(far, engine.consts)
    assert under_pressure(far, g.pressure_held(engine, near).consts)
    assert not under_pressure(near, g.pressure_held(engine, far).consts)


def test_decompose_noise_splits_variance_and_counts_flips():
    rng = np.random.default_rng(0)
    rows = []
    for flip in (True, False, False, False):
        base = np.array([1.0, 0.5, 0.0])
        movement = base + np.column_stack([rng.normal(0, 0.3, 12), np.zeros(12), np.zeros(12)])
        scene = base + np.column_stack([rng.normal(0, 0.1, 12), np.zeros(12), np.zeros(12)])
        both_1 = base + np.column_stack([rng.normal(0, 0.3, 12), np.zeros(12), np.zeros(12)])
        both_2 = both_1[:, [1, 0, 2]] if flip else both_1.copy()
        rows.append({"sets": {"movement": movement, "scene": scene, "both_1": both_1, "both_2": both_2},
                     "seconds_per_label": 0.1})  # fmt: skip
    got = g.decompose_noise(rows)
    assert got["share_movement_draw"] > 0.8
    assert got["best_option_flip_share"] == 0.25
    assert got["share_event_tree_draws"] == 0.0


def test_check_4_refuses_turnovers_from_another_population(tmp_path):
    """Codex round 2: valid pass groups with turnover rows from another match passed."""
    pop = {"frame": [0.8, 0.2] * 3, "true": [0.1, 0.9] * 3, "model": [0.1, 0.9] * 3}
    path = tmp_path / "value_gain.json"
    v = {**pop, "own_shot_10s": [False, True] * 3, "groups": ["A", "A", "B", "B", "C", "C"]}
    c = {**pop, "opp_shot_10s": [False, True] * 3, "groups": ["A", "A", "B", "B", "C", "C"]}
    for c_groups, want in ((c["groups"], "pass"), (["other"] * 6, g.INVALID), (None, g.INVALID)):
        dev = {"v": v, "c": {**c, "groups": c_groups} if c_groups else {k: x for k, x in c.items() if k != "groups"}}
        path.write_text(json.dumps({"oracle": {"v_go": True, "c_go": True}, "development": dev}))
        assert g.run_value_gain(path, ["A", "B", "C"]).state == want
        assert g.run_value_gain(path).state == want


def test_check_7_weighs_every_defender_alike(monkeypatch):
    """Codex round 2 (check7_weighting): per match, a release with 1 defender (response 0) and one with 11 (0.09 m).
    Equal release weights gave 0.045 m and a pass; the PRD's unit is each defender, so the mean is 0.0825 m."""
    events = [SimpleNamespace(match_id=m, n=n) for m in ("a", "b", "c") for n in (1, 11)]
    monkeypatch.setattr(g, "resolve", lambda spec: None)
    monkeypatch.setattr(
        g, "anticipation_responses", lambda e, f: (np.full(e.n, 0.0 if e.n == 1 else 0.09), np.zeros(e.n))
    )
    responses, _, groups = g.anticipation_rows(events, "x", _InlinePool())
    assert len(responses) == 36 and list(groups[:12]) == ["a"] * 12
    state, numbers, _ = g.decide_anticipation(responses, groups)
    assert state == "fail" and numbers["mean_response_m"].estimate == pytest.approx(0.0825)

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
