"""The lookahead value of PRD §6.1: gross units, never negative, and the hold option keeps ``V`` when nothing is
better."""

import json

import numpy as np
import pytest

from halo_sport import gate1a_movement as gm
from halo_sport import lookahead
from halo_sport.kscev import EngineConstants, OptionLabel, Scene, Team
from halo_sport.lookahead import (
    LookaheadPolicy,
    development_rows,
    fit_policy,
    look_value,
    real_choice,
)
from halo_sport.options import MAX_OPTIONS, MIN_OPTIONS, SHOT, SPACE, candidate_options, generate_options, option_count


def test_v_look_is_never_negative_on_1000_decisions():
    rng = np.random.default_rng(0)
    for _ in range(1000):
        policy = LookaheadPolicy(float(rng.uniform(0.3, 20.0)), float(rng.uniform(-5.0, 5.0)))
        n = int(rng.integers(0, 11))
        labels = [
            OptionLabel(float(p), float(v), float(c), 0.0, False)
            for p, v, c in zip(rng.uniform(0, 1, n), rng.uniform(0, 95, n), rng.uniform(0, 95, n), strict=True)
        ]
        value = look_value(labels, float(rng.uniform(0, 95)), policy)
        assert 0.0 <= value <= 95.0


def test_v_look_is_a_weighted_mean_of_hold_and_the_options():
    policy = LookaheadPolicy(1.0, 0.0)
    assert look_value([], 12.0, policy) == pytest.approx(12.0)
    better = look_value([OptionLabel(0.9, 60.0, 5.0, 0.0, False)], 12.0, policy)
    assert 12.0 < better < 54.0 + 1e-9


def test_receiver_options_follow_the_generator_rules():
    consts = EngineConstants()
    att = Team.build(
        [(80.0, 34.0), (90.0, 30.0), (60.0, 20.0), (30.0, 60.0)], [(0, 0), (4.0, 0.0), (0, 0), (0, 0)], consts=consts
    )
    dfn = Team.build([(95.0, 34.0), (104.0, 34.0)], gk=1, consts=consts)
    options, who = candidate_options(Scene(att, dfn, 0))
    # At each teammate, ahead of the running one, the open box from the attacking third, and the shot.
    assert who == [1, 1, 2, 3, SPACE, SHOT]
    assert options[0].aim == (90.0, 30.0) and options[1].aim[0] > 90.0
    assert [o.ball_type for o in options] == ["ground", "ground", "ground", "lofted:long", "ground", "shot:placed"]
    far = Team.build([(40.0, 34.0), (50.0, 30.0)], consts=consts)
    _, who_far = candidate_options(Scene(far, dfn, 0))
    assert who_far == [1]


def test_generated_options_keep_the_shot_and_at_most_eight():
    consts = EngineConstants()
    rng = np.random.default_rng(4)
    pos = np.column_stack([rng.uniform(60, 100, 11), rng.uniform(5, 63, 11)])
    pos[0] = (88.0, 34.0)
    att = Team.build(pos, rng.normal(0, 4, (11, 2)), consts=consts)
    dfn = Team.build(rng.uniform(60, 104, (11, 2)), gk=0, consts=consts)
    scene = Scene(att, dfn, 0)
    every, _ = candidate_options(scene)
    options, who = generate_options(scene)
    assert len(every) > MAX_OPTIONS and len(options) == MAX_OPTIONS
    assert who[0] == SHOT and options[0].aim is None
    dist = [float(np.hypot(o.aim[0] - 88.0, o.aim[1] - 34.0)) for o in options[1:]]
    assert dist == sorted(dist)
    assert all(o in every for o in options)
    assert gm.decision_options(scene) == options


def test_decisions_keep_four_to_eight_options_in_the_set_shares():
    counts = np.array([option_count(m, f) for m in ("1874553", "J03WMX") for f in range(0, 50_000, 25)])
    assert set(counts.tolist()) == set(range(MIN_OPTIONS, MAX_OPTIONS + 1))
    shares = np.bincount(counts, minlength=MAX_OPTIONS + 1)[MIN_OPTIONS:] / len(counts)
    assert np.all(np.abs(shares - 0.2) < 0.04)  # 4,000 draws: about 0.009 standard error per share
    assert option_count("1874553", 1200) == option_count("1874553", 1200)


def test_a_sampled_count_cuts_the_generated_options():
    consts = EngineConstants()
    rng = np.random.default_rng(4)
    pos = np.column_stack([rng.uniform(60, 100, 11), rng.uniform(5, 63, 11)])
    att = Team.build(pos, rng.normal(0, 4, (11, 2)), consts=consts)
    scene = Scene(att, Team.build(rng.uniform(60, 104, (11, 2)), gk=0, consts=consts), 0)
    for k in range(MIN_OPTIONS, MAX_OPTIONS + 1):
        options, _ = generate_options(scene, k)
        assert len(options) == k and options == generate_options(scene)[0][:k]


def test_the_policy_fit_refuses_rows_with_no_usable_choice():
    with pytest.raises(ValueError, match="unavailable"):
        fit_policy([{"v": 10.0, "pv": [30.0], "choice": "unavailable", "choice_options": []}] * 3)


def test_check_9_reads_by_default_the_path_the_lookahead_writes(monkeypatch, tmp_path):
    seen = []

    def spy(path):
        seen.append(path)
        return gm.CheckResult(9, "lookahead go/no-go", "waits", "bar")

    monkeypatch.setattr(gm, "run_lookahead", spy)
    gm.main(["9", "--out", str(tmp_path)])
    assert seen == [lookahead.FITTED]


def test_an_action_no_option_offers_is_unavailable_never_a_hold():
    who, feasible = [1, 1, 2, SHOT], [0, 1, 2]  # the shot is not feasible
    assert real_choice(-1, None, who, feasible) == ("hold", [])
    assert real_choice(1, 1, who, feasible) == ("option", [0, 1])
    assert real_choice(-2, None, who, feasible) == ("unavailable", [])  # a recorded shot with no shot on offer
    assert real_choice(4, 7, who, feasible) == ("unavailable", [])


def test_the_policy_fit_leaves_unavailable_actions_out():
    rows = [{"v": 10.0, "pv": [30.0], "choice": "option", "choice_options": [0]}] * 20
    unavailable = [{"v": 10.0, "pv": [30.0], "choice": "unavailable", "choice_options": []}] * 200
    policy, _ = fit_policy(rows + unavailable)
    assert policy.weights(np.array([30.0]), 10.0)[0] > 0.9  # 200 unavailable rows did not count as holds


def test_policy_rejects_a_zero_temperature_and_non_finite_values():
    with pytest.raises(ValueError):
        LookaheadPolicy(0.0, 0.0)
    with pytest.raises(ValueError):
        LookaheadPolicy(float("nan"), 0.0)
    with pytest.raises(ValueError):
        LookaheadPolicy(1.0, 0.0).weights(np.array([np.inf]), 10.0)


def test_check_9_reads_the_report_the_lookahead_writes(tmp_path):
    rng = np.random.default_rng(3)
    y = rng.random(600) < 0.3
    v = rng.random(600)
    report = {"temperature": 1.0, "development": development_rows(v, v + y * 0.5, y, np.arange(600) % 3)}
    (tmp_path / "lookahead.json").write_text(json.dumps(report))
    assert gm.run_lookahead(tmp_path / "lookahead.json").state == "pass"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
