"""Seeded sweeps of the causal tags (PRD §6.3): blocker moves, the offside rule, mirror symmetry and the perception
boundary, on random synthetic scenes."""

import json
import math
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from halo_sport import kscev
from halo_sport.causal_tags import (
    CLEAR_MARGIN,
    _obstacle,
    nominal_pass,
    option_tags,
    pass_tags,
    perceived_scene,
    scene_tags,
    shot_tags,
)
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
from halo_sport.gate1a_movement import label_engine
from halo_sport.kscev import Engine, Option, Scene, Team
from halo_sport.tag_verifier import parse_prompt, shown_scene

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


def _scored_shot_path(scene: Scene, option: Option, engine: Engine = ENGINE) -> np.ndarray | None:
    """The full nominal 3-D path ``Engine._shot_spread`` scores, read from its own candidate paths."""
    seen_paths = {}
    real_paths, real_pick = engine._shot_paths, kscev._mirror_fair_pick

    def paths(ball, origin, aims):
        seen_paths["c"] = real_paths(ball, origin, aims)[2]
        return real_paths(ball, origin, aims)

    def pick(*a):
        seen_paths["best"] = real_pick(*a)
        return seen_paths["best"]

    with patch.object(engine, "_shot_paths", paths), patch.object(kscev, "_mirror_fair_pick", pick):
        if engine._shot_spread(scene, option, kscev.BALL_TYPES[option.ball_type]) is None:
            return None
    return seen_paths["c"][seen_paths["best"]]


def shot_contest_margins(scene: Scene, path: np.ndarray, consts) -> np.ndarray:
    """Reference ``t_agent - t_ball`` of every defender on the shot ``path`` under the engine's own shot contest
    (``kscev.evaluate_shots``): an outfield player blocks with a lunge at a sample before the goal line at a playable
    height; the goalkeeper saves where the ball crosses his plane, read from the engine's own crossing. ``inf`` for a
    defender who cannot contest the shot at all (a keeper the ball never passes, or a ball above his reach)."""
    out = kscev.evaluate_shots(scene, path[None], consts)
    past = np.flatnonzero(path[:, 0] >= kscev.PITCH_X)
    cross = int(past[0]) if len(past) else len(path)
    dfn = scene.defenders
    margins = np.full(len(dfn), math.inf)
    for j in range(len(dfn)):
        if dfn.is_gk[j]:
            if out.save_k[0] >= 0 and out.save_at[0, 2] <= consts.keeper_reach_height:
                lateral = math.hypot(*(out.save_at[0, :2] - dfn.pos[j]))
                margins[j] = float(kscev.keeper_need_time(np.array(lateral), consts)) - float(out.save_t[0])
            continue
        for k in range(1, cross):
            if path[k, 2] > consts.playable_height:
                continue
            d = math.hypot(*(path[k, :2] - dfn.pos[j]))
            t_need = consts.block_reaction + max(0.0, d - consts.block_reach) / consts.block_lunge_speed
            margins[j] = min(margins[j], t_need - float(kscev.SAMPLE_TIMES[k]))
    return margins


def _scored_shot_obstacle(scene: Scene, option: Option, names, engine: Engine = ENGINE) -> str | None:
    path = _scored_shot_path(scene, option, engine)
    if path is None:
        return None
    return _obstacle(shot_contest_margins(scene, path, engine.consts), names)[0]


def test_shot_obstacle_is_the_contester_on_the_path_the_engine_scores():
    # Codex round 2: a shot aimed at y = 37.06 m, z = 0.4 m was blocked by O3 at +0.2 s; the tag named O1 at -0.1 s
    # from a ground path to the goal centre. Codex round 3: the contest is the engine's block lunge, not a run.
    rng = np.random.default_rng(24351)
    checked = 0
    for _ in range(40):
        perception, ids = _shot_perception(rng)
        option = Option("shot:placed")
        want = _scored_shot_obstacle(perceived_scene(perception), option, ["O1", "O2", "O3"])
        if want is None:
            continue
        keys = [KeyLabel(0.3, 100.0, 1.0, 29.3, True)]
        assert option_tags(perception, ids, [option], keys, ENGINE)[0].obstacle == want
        checked += 1
    assert checked >= 30


def _keeper_scene(rng: np.random.Generator) -> Scene:
    """A shooter 12 to 30 m out, a keeper near his line and two outfield players between, all standing still."""
    me = (rng.uniform(75, 93), rng.uniform(22, 46))
    att = _team([me, (me[0] - 4, me[1] + 5)], np.zeros((2, 2)))
    outfield = [(rng.uniform(me[0] + 1, 103), rng.uniform(26, 42)) for _ in range(2)]
    keeper = (rng.uniform(100.5, 104.5), 34.0 + rng.uniform(-3, 3))
    return Scene(att, _team([*outfield, keeper], np.zeros((3, 2)), gk=2), 0)


def test_shot_obstacle_follows_the_engine_block_lunge_and_save_plane():
    # Codex round 3: both calculations used running reach for a shot; 33 of 87 written keeper margins had the wrong
    # sign or named a keeper who could not save.
    rng = np.random.default_rng(31)
    option, names = Option("shot:placed"), ["O1", "O2", "O3"]
    checked = keeper_named = 0
    for _ in range(40):
        scene = _keeper_scene(rng)
        want = _scored_shot_obstacle(scene, option, names)
        if want is None:
            continue
        label = ENGINE.label(scene, [option])[0]
        got = shot_tags(scene, option, label, names, ENGINE).obstacle
        assert got == want
        keeper_named += got.startswith("O3:")
        checked += 1
    assert checked >= 30 and keeper_named >= 5


def test_the_named_contester_wins_his_engine_contest_exactly_when_his_margin_is_negative():
    # Alone with the shooter, the named player's engine chance (block or save) is above one half when he arrives
    # first (t_agent - t_ball < 0) and below it when the ball beats him.
    rng = np.random.default_rng(32)
    option, names = Option("shot:placed"), ["O1", "O2", "O3"]
    checked = 0
    for _ in range(40):
        scene = _keeper_scene(rng)
        path = _scored_shot_path(scene, option)
        if path is None:
            continue
        tags = shot_tags(scene, option, ENGINE.label(scene, [option])[0], names, ENGINE)
        if tags.blocker is None or abs(tags.margin) < 0.03:
            continue
        j = tags.blocker
        dfn = scene.defenders
        if not dfn.is_gk[j] and np.hypot(*(path[:, :2] - dfn.pos[j]).T).min() <= ENGINE.consts.block_body:
            continue  # standing in the way blocks at a fixed chance, whatever the timing
        alone = Scene(scene.attackers, _team(dfn.pos[j : j + 1], np.zeros((1, 2)), gk=0 if dfn.is_gk[j] else None), 0)
        out = kscev.evaluate_shots(alone, path[None], ENGINE.consts)
        chance = float(out.saved[0] / max(1 - out.blocked[0], 1e-12) if dfn.is_gk[j] else out.blocked[0])
        assert (chance > 0.5) == (tags.margin < 0), (tags, chance)
        checked += 1
    assert checked >= 20


def test_a_keeper_who_cannot_save_is_not_named():
    # Codex round 3: a keeper 0.1 m behind the shooter has zero save probability, yet got O1:+0.2s.
    scene = Scene(
        _team([(96.0, 34.0), (91.0, 35.0)], np.zeros((2, 2))), _team([(95.9, 34.0)], np.zeros((1, 2)), gk=0), 0
    )
    option = Option("shot:placed")
    label = ENGINE.label(scene, [option])[0]
    assert label.fail_modes["saved"] == 0.0
    assert shot_tags(scene, option, label, ["O1"], ENGINE).obstacle == "clear"


ROUND3 = {r["id"]: r for r in json.loads((Path(__file__).parent / "codex_round3_rows.json").read_text())}


def _written_scene_tags(row_id: str):
    """The tags of a written calibration row (Codex round 3 witnesses), from the scene its prompt prints."""
    shown = parse_prompt(ROUND3[row_id]["prompt"])
    scene, names = shown_scene(shown)
    return scene, names, shown.options, scene_tags(scene, names, shown.options, label_engine())


def test_written_shot_names_the_engine_contester():
    # Codex round 3: J03WQQ:153784 slot 2 said O9:+0.3s; the engine's block lunge gives O11 the smaller margin.
    scene, names, options, tags = _written_scene_tags("J03WQQ:153784:m:3000144")
    assert tags[1].obstacle == _scored_shot_obstacle(scene, options[1], names, label_engine())
    assert tags[1].obstacle.startswith("O11:")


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


@pytest.mark.parametrize(("row_id", "slot"), [("J03WOY:40019:c:3000019", 3), ("J03WMX:33743:m:3000030", 1),
                                              ("1986691:30520:c:3000209", 2)])  # fmt: skip
def test_a_failure_that_mostly_ends_in_a_restart_is_dead(row_id, slot):
    # Codex round 3: passes at 98.98% and 98.50% restart and a shot at 88.09% restart (after contact) said ``loss``:
    # the taggers read only the initial off-target share.
    *_, tags = _written_scene_tags(row_id)
    assert tags[slot - 1].downside == "dead"
    assert tags[slot - 1].restart_share >= 0.5


def test_a_pass_nobody_reaches_is_tagged_alike_in_any_listing_order():
    # Check 11 row 1986691:16306 option 4: nobody reaches the pass, so the engine's receiver is the first teammate
    # listed; the generator (perception order) and the verifier (ID order) timed O6 against different receivers.
    scene, names, options, _ = _written_scene_tags("1986691:16306:m:2177")
    engine = label_engine()
    att = scene.attackers
    order = np.r_[0, np.arange(len(att) - 1, 0, -1)]
    gk = int(np.flatnonzero(order == np.argmax(att.is_gk))[0])
    flipped = Scene(Team.build(att.pos[order], att.vel[order], gk=gk), scene.defenders, 0, scene.offside_line)
    a = pass_tags(scene, options[3], names, engine.consts)
    b = pass_tags(flipped, options[3], names, engine.consts)
    assert a.margin < 0 and (a.obstacle, a.upside, a.downside) == (b.obstacle, b.upside, b.downside)


def _out_of_play_pass():
    """A driven pass from (80, 20) that nobody reaches: it rolls over the goal line at about 1.3 s. Only O1, at
    (100, 2), gets near its path, and only beyond the line."""
    att = _team([(80, 20), (20, 10), (20, 60)], np.zeros((3, 2)))
    dfn = _team([(100, 2), (30, 5), (30, 63), (5, 34)], np.zeros((4, 2)), gk=3)
    return Scene(att, dfn, 0), Option("driven", (100.0, 20.0)), ["O1", "O2", "O3", "O4"]


def _in_play_margins(scene: Scene, path: np.ndarray, consts) -> tuple[np.ndarray, np.ndarray]:
    """Per defender, the smallest margin over the samples the engine lets him play (after the kick, on the pitch up to
    the first sample off it, ``kscev.evaluate_passes``), and over every sample of the path."""
    xy, z = path[:, :2], path[:, 2]
    on = (xy[:, 0] >= 0) & (xy[:, 0] <= kscev.PITCH_X) & (xy[:, 1] >= 0) & (xy[:, 1] <= kscev.PITCH_Y)
    in_play = np.logical_and.accumulate(on)
    in_play[0] = False
    t = kscev.SAMPLE_TIMES[: len(xy)]
    margin = kscev.reach_time(scene.defenders, xy, consts.reaction) - t[None]
    low = z[None] <= consts.playable_height
    return np.where(low & in_play[None], margin, math.inf).min(1), np.where(low, margin, math.inf).min(1)


def test_a_pass_that_leaves_the_pitch_before_anyone_reaches_it_is_contested_only_in_play():
    # Review round 4: a pass nobody reaches was contested over its whole 5 s path. O3 was timed at 5.00 s, 10.84 m
    # beyond the goal line (-1.9 s), where the engine's restart has already ended the play (-0.7 s in play).
    scene, option, names = _out_of_play_pass()
    consts = label_engine().consts
    nominal = nominal_pass(scene, option, consts)
    assert nominal.arrival == 0 and (nominal.path[:, 0] > kscev.PITCH_X).any()
    in_play, everywhere = _in_play_margins(scene, nominal.path, consts)
    assert everywhere[0] < 0 < CLEAR_MARGIN < in_play.min()  # the scene separates the two rules
    assert pass_tags(scene, option, names, consts).obstacle == "clear"


def test_the_round4_pass_beyond_the_goal_line_names_its_in_play_margin():
    # Review round 4: row 1986691:16306 slot 4 printed O3:-1.9s, timed beyond the goal line; in play it is -0.7 s.
    scene, names, options, tags = _written_scene_tags("1986691:16306:m:2177")
    assert tags[3].obstacle == "O3:-0.7s"

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
