"""Perception, answer key, prompt and mirror of PRD §6.2."""

import re
from dataclasses import asdict, replace

import numpy as np
import pytest

import halo_sport.decision as dec
from halo_sport import fit_keeper_prior as kp
from halo_sport.causal_tags import perceived_scene
from halo_sport.decision import (
    ATTACKERS,
    LAYOUTS,
    SPORT_LINE,
    Frame,
    KeyLabel,
    PerceptionConstants,
    PromptOption,
    aggregate_samples,
    answer_key,
    assign_ids,
    decision_gap,
    hidden_scenes,
    keeper_offset,
    keeper_prior,
    mirror_option,
    perceive,
    render_layout,
    render_prompt,
)
from halo_sport.kscev import Engine, EngineConstants, Option, OptionLabel
from halo_sport.movement import MovementModel, PassFutures
from halo_sport.options import decision_options
from halo_sport.reward import OptionTruth, engine_answer, score


def _frame(**changes) -> Frame:
    """The passer at (60, 34) running towards goal; teammates and opponents ahead, beside and behind him."""
    att = np.array([(60, 34), (70, 25), (72, 45), (80, 34), (50, 20), (45, 50), (40, 34), (5, 34)], float)
    dfn = np.array([(66, 32), (75, 30), (76, 40), (82, 25), (85, 34), (52, 36), (103, 34)], float)
    base = {
        "att_pos": att,
        "att_vel": np.tile([[2.0, 0.0]], (len(att), 1)),
        "def_pos": dfn,
        "def_vel": np.tile([[-1.0, 0.5]], (len(dfn), 1)),
        "passer": 0,
        "att_gk": 7,
        "def_gk": 6,
        "past_att_pos": att - [[3.0, 0.0]],
        "past_def_pos": dfn + [[1.5, -0.7]],
    }
    base.update(changes)
    return Frame(**base)


OPTIONS = [
    PromptOption("T1", (70.0, 25.0), "ground"),
    PromptOption("ahead:T2", (76.0, 45.0), "curved:left"),
    PromptOption("space:box", (95.0, 40.0), "lofted:cross:right"),
    PromptOption("goal", None, "shot:power"),
]


def test_answer_key_identity_on_random_samples():
    rng = np.random.default_rng(0)
    for k in range(1000):
        n = 12
        p = rng.uniform(0, 1, n)
        if k % 50 == 0:
            p = np.zeros(n)
        elif k % 50 == 1:
            p = np.ones(n)
        v = rng.uniform(0, 95, n)
        c = rng.uniform(-10, 95, n)
        key = aggregate_samples(p, v, c, is_shot=True)
        assert abs(key.ev - (key.p * key.v - (1 - key.p) * key.c)) < 1e-9


def test_engine_answer_scores_full_arithmetic_on_real_keys():
    rng = np.random.default_rng(1)
    engine = Engine()
    options = [Option("ground", (70.0, 25.0)), Option("driven", (80.0, 34.0)), Option("shot:power")]
    for _ in range(3):
        perception = perceive(_frame(), rng)
        keys = answer_key(perception, options, engine, rng)
        for key in keys:
            assert abs(key.ev - (key.p * key.v - (1 - key.p) * key.c)) < 1e-9
        truth = [OptionTruth(k.p, k.v, k.c, k.ev, k.is_shot) for k in keys]
        if decision_gap(keys)[0] > 0.01:
            assert score(engine_answer(truth), truth).r_arith == 1.0


def test_mirror_twice_gives_back_the_row():
    frame = _frame(ball_from=(55.0, 20.0))
    twice = frame.mirrored().mirrored()
    for name in ("att_pos", "att_vel", "def_pos", "def_vel", "past_att_pos", "past_def_pos"):
        np.testing.assert_allclose(getattr(twice, name), getattr(frame, name))
    assert twice.ball_from == frame.ball_from
    once = frame.mirrored()
    np.testing.assert_allclose(once.att_pos[:, 1], 68 - frame.att_pos[:, 1])
    np.testing.assert_allclose(once.att_vel[:, 1], -frame.att_vel[:, 1])
    for option in OPTIONS:
        assert mirror_option(mirror_option(option)) == option
    assert mirror_option(OPTIONS[1]).ball_type == "curved:right"


def _prompt(frame: Frame, seed: int = 7, consts: PerceptionConstants | None = None) -> str:
    rng = np.random.default_rng(seed)
    return render_prompt(perceive(frame, rng, consts), OPTIONS, rng)[0]


def test_no_hidden_fact_leakage():
    frame = _frame()
    prompt = _prompt(frame)
    assert not re.search(r"\b(EV|ev|probability|value|cost|P|V|C)\b", prompt)

    # A player behind the passer, not remembered (no past positions): moving him changes nothing.
    forgotten = _frame(past_att_pos=None, past_def_pos=None)
    moved = forgotten.att_pos.copy()
    moved[6] = (30.0, 40.0)
    assert _prompt(forgotten) == _prompt(_frame(past_att_pos=None, past_def_pos=None, att_pos=moved))

    # With every speed hidden, the other players' true velocities do not reach the prompt. (The passer's own motion
    # sets his view direction, which he knows and the prompt states.)
    hidden = PerceptionConstants(hidden_speed_share=1.0)
    att_vel = np.tile([[6.0, -3.0]], (8, 1))
    att_vel[0] = frame.att_vel[0]
    faster = _frame(att_vel=att_vel, def_vel=np.tile([[4.0, 2.0]], (7, 1)))
    hidden_prompt = _prompt(frame, consts=hidden)
    assert "? ?" in hidden_prompt
    assert hidden_prompt == _prompt(faster, consts=hidden)

    # The generated options and every answer-key field must not read a hidden fact either (Codex round 2: a key that
    # read every hidden speed moved P by 0.073 with the prompt unchanged, and the prompt-only checks above passed).
    engine = Engine()

    def observed(f: Frame, consts: PerceptionConstants | None = None) -> tuple:
        rng = np.random.default_rng(11)
        perception = perceive(f, rng, consts)
        options, _ = decision_options(perceived_scene(perception), "synthetic", 42)
        keys = answer_key(perception, options, engine, rng, consts)
        return render_prompt(perception, OPTIONS, rng)[0], options, [asdict(k) for k in keys]

    # Every unperceived player (behind the passer, not remembered) at a new position and velocity.
    seen = {(p.team, p.index) for p in perceive(forgotten, np.random.default_rng(11)).players}
    hidden_att = [i for i in range(1, 8) if (ATTACKERS, i) not in seen]
    hidden_def = [i for i in range(7) if ("defenders", i) not in seen]
    assert hidden_att and hidden_def
    att_pos, def_pos = forgotten.att_pos.copy(), forgotten.def_pos.copy()
    att_v, def_v = forgotten.att_vel.copy(), forgotten.def_vel.copy()
    att_pos[hidden_att] += (-4.0, 3.0)
    def_pos[hidden_def] += (-4.0, -3.0)
    att_v[hidden_att] = (-3.0, 1.0)
    def_v[hidden_def] = (5.0, -2.0)
    elsewhere = replace(forgotten, att_pos=att_pos, def_pos=def_pos, att_vel=att_v, def_vel=def_v)
    assert observed(forgotten) == observed(elsewhere)

    # With every speed hidden: every true velocity, the passer's own speed included (same direction, same view).
    hidden_vel = faster.att_vel.copy()
    hidden_vel[0] *= 1.8
    assert observed(frame, hidden) == observed(replace(faster, att_vel=hidden_vel), hidden)


def test_stated_radii_are_honest():
    frame = _frame()
    rng = np.random.default_rng(3)
    for _ in range(50):
        perception = perceive(frame, rng)
        for p in perception.players:
            truth = (frame.att_pos if p.team == ATTACKERS else frame.def_pos)[p.index]
            assert np.hypot(p.x - truth[0], p.y - truth[1]) <= p.pos_err + 0.1
            if p.pos_err == 0:
                assert (p.x, p.y) == (round(truth[0], 1), round(truth[1], 1))


def test_still_passer_looks_where_the_ball_came_from():
    frame = _frame(att_vel=np.zeros((8, 2)), ball_from=(60.0, 10.0))
    perception = perceive(frame, np.random.default_rng(0))
    assert perception.view_deg == pytest.approx(-90.0)


def test_prompt_layout():
    lines = _prompt(_frame()).splitlines()
    assert lines[0] == SPORT_LINE
    assert lines[-1] == "Choose the best option."
    options = lines[lines.index("OPTIONS") + 2 : -1]
    assert [line.split()[0] for line in options] == ["1", "2", "3", "4"]
    assert options[3].split()[1:4] == ["goal", "-", "-"]
    assert all("  " not in line for line in lines)
    teammates = lines[lines.index("TEAMMATES") + 2 : lines.index("OPPONENTS")]
    assert all(len(line.split()) == 9 for line in teammates)


def test_decision_gap_and_floor():
    keys = [aggregate_samples([0.5] * 12, [10.0] * 12, [2.0] * 12, False)]
    keys.append(aggregate_samples([0.4] * 12, [10.0] * 12, [2.0] * 12, False))
    keys.append(aggregate_samples([0.1] * 12, [10.0] * 12, [2.0] * 12, False))
    gap, floor = decision_gap(keys)
    assert gap == pytest.approx(0.25)
    assert floor == pytest.approx(0.08)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


def test_answer_key_draws_one_movement_draw_per_hidden_state(monkeypatch):
    seen = []

    def record(self, scene, options, future=None):
        seen.append(self.futures.draw)
        return [OptionLabel(0.5, 10.0, 5.0, 2.5, False) for _ in options]

    monkeypatch.setattr(Engine, "label", record)
    mover = MovementModel.__new__(MovementModel)  # no weights: the stubbed label never runs it
    engine = Engine(futures=PassFutures(mover, EngineConstants()))
    consts = PerceptionConstants()
    answer_key(perceive(_frame(), np.random.default_rng(0)), [Option("ground", (70.0, 25.0))], engine,
               np.random.default_rng(1), consts)  # fmt: skip
    assert len(seen) == consts.key_samples
    assert len({d.u for d in seen}) == consts.key_samples  # a fresh draw for every hidden state
    assert engine.futures.draw is None  # the caller's engine keeps no draw


def test_perceive_skips_untracked_past_position_without_nan():
    past_att = _frame().past_att_pos.copy()
    past_att[6] = np.nan  # player 6 is behind the passer and was off-camera 1.5 s ago
    perception = perceive(_frame(past_att_pos=past_att), np.random.default_rng(0))
    assert all(not (p.team == ATTACKERS and p.index == 6) for p in perception.players)
    assert all(np.isfinite([p.x, p.y, p.vx, p.vy]).all() for p in perception.players)


def test_a_remembered_player_never_shows_his_hidden_current_velocity():
    frame = _frame()
    past = frame.att_pos.copy()
    remembered = replace(frame, past_att_pos=past, past_def_pos=frame.def_pos.copy(), past_age=1.5)
    # Current speeds above top speed too (review round 4): the shown scan velocity never moves towards the hidden
    # one; a disc that misses the tracked velocity drops the decision instead (test_perception_containment).
    att_vel = remembered.att_vel + [4.0, 4.0]
    att_vel[frame.passer] = frame.att_vel[frame.passer]  # his own speed sets his view; only the others change
    for def_shift in ([6.0, 3.0], [12.0, 9.0]):
        faster = replace(remembered, att_vel=att_vel, def_vel=remembered.def_vel - def_shift)
        for seed in range(5):
            a, b = perceive(remembered, np.random.default_rng(seed)), perceive(faster, np.random.default_rng(seed))
            for pa, pb in zip(a.players, b.players, strict=True):
                if pa.age_s > 0:
                    assert (pa.vx, pa.vy) == (pb.vx, pb.vy) == (0.0, 0.0)


def test_the_passer_is_shown_and_labelled_at_one_decimal_and_keeps_his_keeper_flag():
    frame = _frame()
    att = frame.att_pos.copy()
    att[frame.passer] += 0.001
    a = perceive(frame, np.random.default_rng(1))
    b = perceive(replace(frame, att_pos=att), np.random.default_rng(1))
    assert a == b
    keeper = perceive(replace(frame, att_gk=frame.passer), np.random.default_rng(1))
    assert keeper.you.is_gk


def test_a_player_with_a_missing_coordinate_is_not_perceived_and_a_bad_passer_raises():
    frame = _frame()
    dfn = frame.def_pos.copy()
    dfn[0, 1] = np.nan
    perception = perceive(replace(frame, def_pos=dfn), np.random.default_rng(0))
    assert all(not (p.team != ATTACKERS and p.index == 0) for p in perception.players)
    att = frame.att_pos.copy()
    att[frame.passer, 1] = np.nan
    with pytest.raises(ValueError):
        perceive(replace(frame, att_pos=att), np.random.default_rng(0))


def test_a_tiny_positive_weight_keeps_the_weighted_mean_and_the_identity():
    p_i = np.array([9e-10] + [0.0] * 11)
    v_i = np.array([95.0] * 12)
    key = aggregate_samples(p_i, v_i, np.ones(12), False)
    assert key.v == pytest.approx(95.0)
    assert abs(key.ev - (key.p * key.v - (1 - key.p) * key.c)) < 1e-12


def test_a_remembered_player_shows_his_scan_and_a_radius_he_cannot_outrun():
    frame = _frame()
    past = frame.att_pos + 3.0
    remembered = replace(frame, past_att_pos=past, past_def_pos=frame.def_pos + 3.0, past_age=1.5)
    elsewhere = replace(remembered, att_pos=remembered.att_pos.copy())
    for p in perceive(remembered, np.random.default_rng(2)).players:
        if p.age_s > 0:
            scan = (past if p.team == ATTACKERS else remembered.past_def_pos)[p.index]
            assert (p.x, p.y) == (round(scan[0], 1), round(scan[1], 1))
            assert p.pos_err == round(1.5 * PerceptionConstants().memory_top_speed, 1)
    assert perceive(remembered, np.random.default_rng(2)) == perceive(elsewhere, np.random.default_rng(2))


def test_an_option_impossible_in_one_hidden_sample_marks_its_key_infeasible():
    class Stub:
        futures = None
        calls = 0

        def label(self, scene, options):
            Stub.calls += 1
            ok = Stub.calls != 3
            return [OptionLabel(0.5, 2.0, 1.0, 0.5, False, ok) if k == 0 else OptionLabel(0.5, 1.0, 1.0, 0.0, False, True)
                    for k in range(len(options))]  # fmt: skip

    frame = _frame()
    perception = perceive(frame, np.random.default_rng(0))
    keys = answer_key(perception, [Option("ground", (60.0, 30.0)), Option("ground", (55.0, 40.0))], Stub(),
                      np.random.default_rng(1), PerceptionConstants(key_samples=4))  # fmt: skip
    assert [k.feasible for k in keys] == [False, True]


def test_a_goalkeeper_passer_is_marked_on_the_you_line_in_every_layout():
    """The engine reads the passer's keeper role (``Team.build(gk=...)``), so the prompt must show it: at
    2006229/36812 the role alone changed a kept target under three identical prompts (Codex round 2)."""
    frame = _frame()
    keeper, field = (perceive(f, np.random.default_rng(4)) for f in (replace(frame, att_gk=frame.passer), frame))
    ids = assign_ids(keeper, np.random.default_rng(5))
    ids_field = assign_ids(field, np.random.default_rng(5))
    for layout in LAYOUTS:
        a = render_layout(keeper, OPTIONS, ids, layout, rng=np.random.default_rng(6))
        b = render_layout(field, OPTIONS, ids_field, layout, rng=np.random.default_rng(6))
        you_a = next(line for line in a.splitlines() if line.startswith("YOU "))
        you_b = next(line for line in b.splitlines() if line.startswith("YOU "))
        assert you_a == you_b + " GK"
        assert len(you_b.split()) == 5 and len(you_a.split()) == 6


def test_a_remembered_players_current_velocity_lies_inside_the_stated_radius():
    """Scan velocity +6 m/s, current velocity -1.5 m/s: the stated radius (and so the hidden-state sampler, which draws
    inside it) must cover the current velocity; the old fixed 2 m/s radius missed 312/1,258 calibration cases."""
    frame = _frame()
    past_vel = np.tile([[6.0, 0.0]], (8, 1))
    remembered = replace(frame, past_att_vel=past_vel, past_def_vel=-past_vel[:7], past_age=1.5)
    att_vel = np.tile([[-1.5, 0.0]], (8, 1))
    att_vel[frame.passer] = frame.att_vel[frame.passer]
    turned = replace(remembered, att_vel=att_vel, def_vel=np.tile([[1.5, 0.0]], (7, 1)))
    seen = 0
    for seed in range(5):
        for p in perceive(turned, np.random.default_rng(seed)).players:
            if p.age_s == 0:
                continue
            seen += 1
            now = (turned.att_vel if p.team == ATTACKERS else turned.def_vel)[p.index]
            assert np.hypot(now[0] - p.vx, now[1] - p.vy) <= p.vel_err
            assert p.vel_err == pytest.approx(np.hypot(p.vx, p.vy) + PerceptionConstants().memory_top_speed)
    assert seen


def test_one_antithetic_pair_or_one_sample_has_no_standard_error_and_raises():
    keys = [KeyLabel(0, 0, 0, ev, False, samples) for ev, samples in [(2.0, (-100.0, 104.0)), (0.0, (0.0, 0.0)),
                                                                      (-8.0, (-8.0, -8.0))]]  # fmt: skip
    with pytest.raises(ValueError, match="at least 2"):
        decision_gap(keys, antithetic=True)
    with pytest.raises(ValueError, match="at least 2"):
        decision_gap([KeyLabel(0, 0, 0, ev, False, (ev,)) for ev in (2.0, 0.0, -8.0)])
    four = [KeyLabel(0, 0, 0, ev, False, s + s) for ev, s in [(2.0, (-100.0, 104.0)), (0.0, (0.0, 0.0)),
                                                              (-8.0, (-8.0, -8.0))]]  # fmt: skip
    assert decision_gap(four, antithetic=True) == (pytest.approx(0.2), pytest.approx(0.08))


# ---------------------------------------------------------------------------------------------------------------------
# Keeper prior of the hidden opposing goalkeeper
# ---------------------------------------------------------------------------------------------------------------------


def _keeper_frame() -> Frame:
    """The passer wide at (85, 12): the opposing keeper (103, 34) is in his peripheral vision, with a radius."""
    att = np.array([(85, 12), (70, 25), (72, 45), (80, 34), (50, 20), (45, 50), (40, 34), (5, 34)], float)
    return _frame(att_pos=att, past_att_pos=None, past_def_pos=None)


def _shown_keeper(perception):
    return next(p for p in perception.players if p.team == "defenders" and p.is_gk)


def _restricted_prior_mean(ball, shown, radius, n=400):
    """Mean of the keeper prior restricted to the disc, by brute-force integration on a fine square grid (an
    implementation independent of the sampler's conditional inverse CDF)."""
    weights, nu = keeper_prior()
    t = (np.arange(n) + 0.5) / n * 2 - 1
    xy = np.stack(np.meshgrid(t, t, indexing="ij"), -1).reshape(-1, 2)
    xy = xy[np.hypot(*xy.T) <= 1] * radius + shown
    b = np.asarray(ball, float)
    w = np.exp(kp.log_density(weights, nu, b, kp.keeper_coords(b, xy)))
    return (xy * w[:, None]).sum(0) / w.sum()


def test_the_hidden_keeper_follows_the_keeper_prior_inside_his_stated_radius():
    perception = perceive(_keeper_frame(), np.random.default_rng(11))
    gk = _shown_keeper(perception)
    assert gk.pos_err > 2
    ball, shown = (perception.you.x, perception.you.y), np.array([gk.x, gk.y])
    # A zero latent is the shown position, so a zero noise stays the perceived scene.
    assert np.array_equal(keeper_offset(ball, (gk.x, gk.y), gk.pos_err, [0.0, 0.0]), [0.0, 0.0])
    rng = np.random.default_rng(5)
    latent = rng.uniform(-1, 1, (3000, 2))
    draws = np.array([keeper_offset(ball, (gk.x, gk.y), gk.pos_err, v) for v in latent])
    mirror = np.array([keeper_offset(ball, (gk.x, gk.y), gk.pos_err, -v) for v in latent])
    # Every draw (and every antithetic partner) is inside the stated radius: the radius stays honest.
    assert np.hypot(*draws.T).max() <= gk.pos_err + 1e-9
    assert np.hypot(*mirror.T).max() <= gk.pos_err + 1e-9
    # Both members of the antithetic pairs follow the restricted prior, not the uniform disc (mean = shown).
    target = _restricted_prior_mean(ball, shown, gk.pos_err) - shown
    assert np.hypot(*target) > 0.5
    np.testing.assert_allclose(draws.mean(0), target, atol=0.08)
    np.testing.assert_allclose(mirror.mean(0), target, atol=0.08)
    # The answer key's hidden states carry it: the keeper rows of the 48 antithetic samples.
    consts = PerceptionConstants(key_samples=48, antithetic=True)
    keepers = np.array([s.defenders.pos[s.defenders.is_gk][0] for s in hidden_scenes(perception, rng, consts)])
    assert np.hypot(*(keepers - shown).T).max() <= gk.pos_err + 1e-9
    np.testing.assert_allclose(keepers.mean(0) - shown, target, atol=0.3)
    # The perceived scene keeps the shown keeper.
    scene = perceived_scene(perception)
    np.testing.assert_allclose(scene.defenders.pos[scene.defenders.is_gk][0], shown)


def test_moving_the_true_keeper_inside_his_radius_with_the_same_prompt_leaves_the_key_unchanged(monkeypatch):
    frame = _keeper_frame()
    original = dec._uniform_in_disk
    calls = []

    def recording(rng, radius):
        calls.append(original(rng, radius))
        return calls[-1]

    def observed(f: Frame, replay=None) -> tuple:
        rng = np.random.default_rng(11)
        it = iter(range(10**6))
        if replay is None:
            monkeypatch.setattr(dec, "_uniform_in_disk", recording)
        else:
            # Same rng draws, and the shown error of every player replayed, the keeper's shifted by ``replay``:
            # the prompt is identical, only the true keeper differs.
            def replaying(rng, radius):
                original(rng, radius)
                k = next(it)
                return calls[k] - (replay[1] if k == replay[0] else 0.0)

            monkeypatch.setattr(dec, "_uniform_in_disk", replaying)
        perception = perceive(f, rng)
        monkeypatch.setattr(dec, "_uniform_in_disk", original)
        options, _ = decision_options(perceived_scene(perception), "synthetic", 42)
        keys = answer_key(perception, options, Engine(), rng, PerceptionConstants(key_samples=8, antithetic=True))
        return perception, render_prompt(perception, OPTIONS, rng)[0], options, [asdict(k) for k in keys]

    perception, *base = observed(frame)
    gk = _shown_keeper(perception)
    assert any(o.ball_type.startswith("shot") for o in base[1])
    # The keeper's position error is the first draw of his pair (position, velocity) of peripheral draws.
    before = [p for p in perception.players[: perception.players.index(gk)] if p.pos_err and not p.age_s]
    call = 2 * len(before)
    # Moves along the line from the passer keep the keeper's view angle; these two also keep his distance term
    # inside the same printed (rounded up) radius, so both stated radii stay the same.
    away = frame.def_pos[frame.def_gk] - frame.att_pos[frame.passer]
    for delta in (0.15 * away / np.hypot(*away), 0.3 * away / np.hypot(*away)):
        def_pos = frame.def_pos.copy()
        def_pos[frame.def_gk] += delta
        moved = replace(frame, def_pos=def_pos)
        # Still inside the stated radius of the same shown position, so the same prompt is an honest perception.
        assert np.hypot(gk.x - def_pos[frame.def_gk][0], gk.y - def_pos[frame.def_gk][1]) <= gk.pos_err
        again, *rest = observed(moved, (call, delta))
        assert again == perception
        assert rest == base

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
