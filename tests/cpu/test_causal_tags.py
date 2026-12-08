"""Seeded sweeps of the causal tags (PRD §6.3): blocker moves, the offside rule, mirror symmetry and the perception
boundary, on random synthetic scenes."""

import math
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

from halo_sport import kscev
from halo_sport.causal_tags import CLEAR_MARGIN, _margins, _obstacle, option_tags, pass_tags, perceived_scene
from halo_sport.decision import (
    ATTACKERS,
    DEFENDERS,
    LAYOUTS,
    Frame,
    KeyLabel,
    Perception,
    PerceptionConstants,
    PromptOption,
    SeenPlayer,
    assign_ids,
    perceive,
    render_layout,
)
from halo_sport.kscev import Engine, Option, Scene, Team

ENGINE = Engine()


def _random_frame(rng: np.random.Generator) -> Frame:
    """11 v 11 on the pitch, the passer in the middle third or beyond, everybody moving a little."""
    att = np.column_stack([rng.uniform(20, 100, 11), rng.uniform(3, 65, 11)])
    dfn = np.column_stack([rng.uniform(25, 103, 11), rng.uniform(3, 65, 11)])
    att[0] = (rng.uniform(40, 85), rng.uniform(10, 58))
    dfn[10] = (103.5, 34.0 + rng.uniform(-2, 2))
    return Frame(att, rng.normal(0, 1.5, (11, 2)), dfn, rng.normal(0, 1.5, (11, 2)), 0, None, 10,
                 past_att_pos=None, past_def_pos=None)  # fmt: skip


def _team(pos, vel, gk=None):
    return Team.build(np.asarray(pos, float), np.asarray(vel, float), gk=gk)


def _pass_scene(rng, blocker_offset):
    """A ground pass from (50, 34) to a teammate at (68, 34); one defender ``blocker_offset`` metres beside the lane
    at x = 59, the others far away."""
    att = _team([(50, 34), (68, 34), (40, 10)], np.zeros((3, 2)))
    far = [(90.0, 5.0), (90.0, 63.0), (30.0, 5.0), (30.0, 15.0), (30.0, 25.0)]
    dfn = _team([(59.0, 34.0 + blocker_offset), *far, (103.5, 34.0)], np.zeros((7, 2)), gk=6)
    return Scene(att, dfn, 0)


NAMES = [f"O{k}" for k in range(1, 8)]
PASS = Option("ground", (68.0, 34.0))


def _dt(tag: str) -> float:
    return float(tag.split(":")[1][:-1])


def test_moving_the_blocker_away_clears_the_lane_or_raises_his_margin():
    rng = np.random.default_rng(0)
    for _ in range(40):
        near = rng.uniform(0.0, 2.0)
        tags = pass_tags(_pass_scene(rng, near), PASS, NAMES, ENGINE.consts)
        assert tags.obstacle.startswith("O1:"), tags
        farther = pass_tags(_pass_scene(rng, near + rng.uniform(1.0, 6.0)), PASS, NAMES, ENGINE.consts)
        assert farther.obstacle == "clear" or (farther.obstacle.startswith("O1:") and farther.margin > tags.margin)
    assert pass_tags(_pass_scene(rng, 25.0), PASS, NAMES, ENGINE.consts).obstacle == "clear"


def test_obstacle_margin_is_the_rounded_signed_margin_and_clear_above_the_limit():
    rng = np.random.default_rng(1)
    for _ in range(40):
        tags = pass_tags(_pass_scene(rng, rng.uniform(0.0, 12.0)), PASS, NAMES, ENGINE.consts)
        if tags.obstacle == "clear":
            assert tags.margin > CLEAR_MARGIN
        else:
            assert tags.margin <= CLEAR_MARGIN
            assert abs(_dt(tags.obstacle) - tags.margin) <= 0.05 + 1e-9


def test_offside_rule_blocks_exactly_when_the_receiver_is_offside_and_the_rule_applies():
    for x_recv, offside_pos in ((80.0, True), (60.0, False)):
        att = _team([(50, 34), (x_recv, 34), (40, 10)], np.zeros((3, 2)))
        dfn = _team([(70, 20), (70, 50), (30, 5), (103.5, 34)], np.zeros((4, 2)), gk=3)
        option = Option("ground" if x_recv - 50 <= 25 else "driven", (x_recv, 34.0))
        with_rule = pass_tags(Scene(att, dfn, 0), option, NAMES, ENGINE.consts)
        without = pass_tags(Scene(att, dfn, 0, math.inf), option, NAMES, ENGINE.consts)
        assert (with_rule.obstacle == "rule_block") == offside_pos
        assert with_rule.downside == ("dead" if offside_pos else with_rule.downside)
        assert without.obstacle != "rule_block"


def _decision(frame: Frame, seed: int, options, offside=True):
    rng = np.random.default_rng(seed)
    perception = perceive(frame, rng)
    ids = assign_ids(perception, rng)
    keys = [KeyLabel(0.5, 1.0, 1.0, 0.0, o.ball_type.startswith("shot")) for o in options]
    tags = option_tags(perception, ids, options, keys, ENGINE, offside)
    return perception, ids, tags


def _options(frame: Frame) -> list[Option]:
    me = frame.att_pos[0]
    out = [Option("shot:placed")] if math.hypot(105 - me[0], 34 - me[1]) <= 35 else []
    for j in (1, 2, 3):
        aim = np.clip(frame.att_pos[j], 0.5, (104.5, 67.5))
        d = math.hypot(*(aim - me))
        out.append(Option("ground" if d <= 25 else "driven" if d <= 40 else "lofted:long", tuple(map(float, aim))))
    return out


def _mirror(perception):
    def flip(q):
        return replace(q, y=round(68.0 - q.y, 1), vy=-q.vy)

    return replace(perception, you=flip(perception.you), players=tuple(flip(q) for q in perception.players),
                   view_deg=-perception.view_deg)  # fmt: skip


@pytest.mark.parametrize("seed", range(12))
def test_mirroring_keeps_every_tag(seed):
    rng = np.random.default_rng(100 + seed)
    frame = _random_frame(rng)
    options = _options(frame)
    mirrored_opts = [o if o.aim is None else Option(o.ball_type, (o.aim[0], 68.0 - o.aim[1])) for o in options]
    r = np.random.default_rng(seed)
    perception = perceive(frame, r)
    ids = assign_ids(perception, r)
    mirrored = _mirror(perception)
    ids_m = {n: mirrored.players[perception.players.index(q)] for n, q in ids.items()}
    keys = [KeyLabel(0.5, 1.0, 1.0, 0.0, o.ball_type.startswith("shot")) for o in options]
    tags = option_tags(perception, ids, options, keys, ENGINE)
    tags_m = option_tags(mirrored, ids_m, mirrored_opts, keys, ENGINE)
    assert [(t.obstacle, t.upside, t.downside) for t in tags] == [(t.obstacle, t.upside, t.downside) for t in tags_m]


@pytest.mark.parametrize("seed", range(10))
def test_unperceived_players_change_no_prompt_byte_and_no_tag(seed):
    rng = np.random.default_rng(200 + seed)
    frame = _random_frame(rng)
    perception = perceive(frame, np.random.default_rng(seed))
    seen = {(p.team, p.index) for p in perception.players}
    hidden_att = [i for i in range(1, 11) if ("attackers", i) not in seen]
    hidden_def = [i for i in range(11) if ("defenders", i) not in seen]
    me = frame.att_pos[0]
    view = np.array([math.cos(math.radians(perception.view_deg)), math.sin(math.radians(perception.view_deg))])

    def behind(k):
        # A point behind the passer, outside +-100 deg of his view direction, so he cannot see it.
        a = math.atan2(-view[1], -view[0]) + rng.uniform(-1.2, 1.2)
        r = rng.uniform(3, 30)
        return np.clip(me + r * np.array([math.cos(a), math.sin(a)]), 0.5, (104.5, 67.5))

    att, dfn = frame.att_pos.copy(), frame.def_pos.copy()
    att_v, dfn_v = frame.att_vel.copy(), frame.def_vel.copy()
    for i in hidden_att:
        att[i], att_v[i] = behind(i), rng.normal(0, 3, 2)
    for i in hidden_def:
        dfn[i], dfn_v[i] = behind(i), rng.normal(0, 3, 2)
    changed = Frame(att, att_v, dfn, dfn_v, 0, None, frame.def_gk, past_att_pos=None, past_def_pos=None)
    options = _options(frame)
    prompt_opts = [
        PromptOption("goal" if o.aim is None else f"T{k}", o.aim, o.ball_type) for k, o in enumerate(options)
    ]
    for f_a, f_b in ((frame, changed),):
        pa, ia, ta = _decision(f_a, seed, options)
        pb, ib, tb = _decision(f_b, seed, options)
        if {(p.team, p.index) for p in pb.players} != seen:
            continue  # a moved player came into view: not an unperceived change
        for layout in LAYOUTS:
            text_a = render_layout(pa, prompt_opts, ia, layout, True, np.random.default_rng(seed))
            text_b = render_layout(pb, prompt_opts, ib, layout, True, np.random.default_rng(seed))
            assert text_a == text_b
        assert [(t.obstacle, t.upside, t.downside) for t in ta] == [(t.obstacle, t.upside, t.downside) for t in tb]


def test_perceived_scene_lists_only_perceived_players_and_stands_still_with_hidden_speeds():
    rng = np.random.default_rng(5)
    frame = _random_frame(rng)
    perception = perceive(frame, rng, PerceptionConstants(hidden_speed_share=1.0))
    scene = perceived_scene(perception)
    assert len(scene.attackers) + len(scene.defenders) == 1 + len(perception.players)
    assert not np.any(scene.attackers.vel) and not np.any(scene.defenders.vel)
    assert perceived_scene(perception, offside=False).offside_line == math.inf


def test_a_back_pass_bypasses_nobody_however_many_opponents_stand_wide():
    # Passer at (60, 34) with a high press around him; the pass goes back to (35, 34).
    att = _team([(60, 34), (35, 34), (40, 10)], np.zeros((3, 2)))
    press = [(62.0, 30.0), (62.0, 38.0), (55.0, 20.0), (55.0, 48.0), (45.0, 10.0), (45.0, 58.0)]
    dfn = _team([*press, (80.0, 34.0), (103.5, 34.0)], np.zeros((8, 2)), gk=7)
    tags = pass_tags(Scene(att, dfn, 0), Option("ground", (35.0, 34.0)), NAMES, ENGINE.consts)
    assert tags.beaten == 0
    assert not tags.upside.startswith("high:")


def test_a_pass_through_a_line_counts_the_goal_side_defenders_it_takes_out():
    # Two midfielders goal-side of the ball at x = 58, standing still; a ground pass to a teammate in behind at 75.
    att = _team([(50, 34), (75, 34), (40, 10)], np.zeros((3, 2)))
    dfn = _team([(58.0, 28.0), (58.0, 40.0), (95.0, 10.0), (95.0, 58.0), (103.5, 34.0)], np.zeros((5, 2)), gk=4)
    tags = pass_tags(Scene(att, dfn, 0), Option("ground", (75.0, 34.0)), NAMES, ENGINE.consts)
    assert tags.beaten == 2
    assert tags.upside == "high:2"


def _shot_perception(rng: np.random.Generator) -> tuple[Perception, dict]:
    """The Codex round 2 shot probe: the shooter at (80, 34), a teammate at (76, 40), three opponents and no
    goalkeeper between x = 85 and 104, all standing still, at the precision the prompt prints."""

    def seen(team, i, x, y):
        return SeenPlayer(team, i, False, round(x, 1), round(y, 1), 0.0, 0.0, 0.0, 0.0, 0.0)

    dfn = [seen(DEFENDERS, i, rng.uniform(85, 104), rng.uniform(29, 39)) for i in range(3)]
    mate = seen(ATTACKERS, 1, 76.0, 40.0)
    perception = Perception(seen(ATTACKERS, 0, 80.0, 34.0), (mate, *dfn), 0.0, False)
    return perception, {"T1": mate, **{f"O{k + 1}": q for k, q in enumerate(dfn)}}


def _scored_shot_obstacle(scene: Scene, option: Option) -> str | None:
    """The tightest contester on the 3-D path ``Engine._shot_spread`` scores, read from its own candidate paths."""
    seen_paths = {}
    real_paths, real_pick = ENGINE._shot_paths, kscev._mirror_fair_pick

    def paths(ball, origin, aims):
        seen_paths["c"] = real_paths(ball, origin, aims)[2]
        return real_paths(ball, origin, aims)

    def pick(*a):
        seen_paths["best"] = real_pick(*a)
        return seen_paths["best"]

    with patch.object(ENGINE, "_shot_paths", paths), patch.object(kscev, "_mirror_fair_pick", pick):
        if ENGINE._shot_spread(scene, option, kscev.BALL_TYPES[option.ball_type]) is None:
            return None
    path = seen_paths["c"][seen_paths["best"]]
    past = np.flatnonzero(path[:, 0] >= kscev.PITCH_X)
    path = path[: past[0]] if len(past) else path
    t = kscev.SAMPLE_TIMES[: len(path)]
    margins = _margins(scene, path[:, :2], path[:, 2], t, ENGINE.consts)
    return _obstacle(margins, ["O1", "O2", "O3"])[0]


def test_shot_obstacle_is_the_contester_on_the_path_the_engine_scores():
    # Codex round 2: a shot aimed at y = 37.06 m, z = 0.4 m was blocked by O3 at +0.2 s; the tag named O1 at -0.1 s
    # from a ground path to the goal centre.
    rng = np.random.default_rng(24351)
    checked = 0
    for _ in range(40):
        perception, ids = _shot_perception(rng)
        option = Option("shot:placed")
        want = _scored_shot_obstacle(perceived_scene(perception), option)
        if want is None:
            continue
        keys = [KeyLabel(0.3, 100.0, 1.0, 29.3, True)]
        assert option_tags(perception, ids, [option], keys, ENGINE)[0].obstacle == want
        checked += 1
    assert checked >= 30


def test_no_tag_reads_the_sampled_cost():
    # Codex round 2: under identical perception, key C = -2 gave ``net_pos`` and C = 2 gave ``loss``.
    rng = np.random.default_rng(7)
    for seed in range(6):
        frame = _random_frame(rng)
        perception = perceive(frame, np.random.default_rng(seed))
        ids = assign_ids(perception, np.random.default_rng(seed))
        options = [Option("shot:placed"), *_options(frame)]
        tags = []
        for c in (-2.0, 2.0, 50.0):
            keys = [KeyLabel(0.5, 1.0, c, 0.0, o.ball_type.startswith("shot")) for o in options]
            tags.append(
                [(t.obstacle, t.upside, t.downside) for t in option_tags(perception, ids, options, keys, ENGINE)]
            )
        assert tags[0] == tags[1] == tags[2]


@pytest.mark.parametrize("seed", range(6))
def test_tags_read_only_the_printed_precision(seed):
    # Two perceptions that print the same prompt get the same tags (the passer stays: the option distances read him).
    rng = np.random.default_rng(300 + seed)
    frame = _random_frame(rng)
    perception = perceive(frame, np.random.default_rng(seed))
    ids = assign_ids(perception, np.random.default_rng(seed))

    def nudge(q):
        def move(v):
            shown = float(f"{v:.1f}")
            return shown if shown == 0 else shown + rng.uniform(-0.04, 0.04)

        return replace(q, x=move(q.x), y=move(q.y), vx=move(q.vx), vy=move(q.vy))

    other = replace(perception, players=tuple(nudge(q) for q in perception.players))
    ids_o = {n: other.players[perception.players.index(q)] for n, q in ids.items()}
    options = _options(frame)
    prompt_opts = [PromptOption("goal" if o.aim is None else "T1", o.aim, o.ball_type) for o in options]
    text = render_layout(perception, prompt_opts, ids, "compact")
    assert text == render_layout(other, prompt_opts, ids_o, "compact")
    keys = [KeyLabel(0.5, 1.0, 1.0, 0.0, o.ball_type.startswith("shot")) for o in options]
    tags = option_tags(perception, ids, options, keys, ENGINE)
    tags_o = option_tags(other, ids_o, options, keys, ENGINE)
    assert [(t.obstacle, t.upside, t.downside) for t in tags] == [(t.obstacle, t.upside, t.downside) for t in tags_o]
