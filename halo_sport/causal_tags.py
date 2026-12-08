"""The causal tags of each option (PRD §6.3): ``obstacle``, ``upside`` and ``downside``, read only from the displayed
scene: the numbers the prompt prints (shown positions, speeds and aims at their printed precision; a player stands
still when speeds are hidden). No tag reads a sampled hidden state or the answer key.

The tags name the engine's own drivers: ``obstacle`` the tightest opponent on the ball's path, the time margin behind
``P`` (for a shot the engine's own shot contest on the 3-D path it scores: an outfield player's block lunge, the
goalkeeper's save where the ball crosses his plane); ``upside`` the goal-side defenders the pass bypasses and pitch
control at the arrival (the terms of ``V``); ``downside`` the players out of position where the ball is most likely
lost (the term of ``C``), a restart, or a shot whose displayed-scene ``C`` is below 0."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace

import numpy as np

from halo_sport.decision import DEFENDERS, KeyLabel, Perception, SeenPlayer, scene_from_noise
from halo_sport.kscev import (
    BALL_TYPES,
    PASS_SAMPLES,
    PITCH_X,
    PITCH_Y,
    SAMPLE_TIMES,
    Engine,
    EngineConstants,
    Option,
    Scene,
    attackers_out_of_position,
    candidate_launches,
    defender_can_play,
    evaluate_passes,
    evaluate_shots,
    goal_side_targets,
    keeper_need_time,
    launch_table,
    pick_launch,
    pitch_control_disc,
    reach_time,
    reach_time_pairs,
    solved_launches,
)

CLEAR_MARGIN = 1.0  # s: no listed opponent reaches the path within this margin (DEFAULT)
OPEN_CONTROL = 0.70  # pitch control at the arrival for ``open`` (DEFAULT)
THREAT_X = 70.0  # m: a loss short of the final third exposes the players out of position (DEFAULT)
DEAD_SHARE = 0.5  # share of the failure mass ending in a restart for ``dead`` (PRD §6.3: "primarily")
RESTART_LINES = ("far_line", "own_line", "side_line")  # an exit over these lines is a restart; into a net, a goal


@dataclass(frozen=True)
class OptionTags:
    """The three tags of one option, and the numbers behind them (for the verifier and the error analysis)."""

    obstacle: str
    upside: str
    downside: str
    blocker: int | None = None  # perceived-scene defender row named by ``obstacle``
    margin: float = math.inf  # s, ``t_agent - t_ball`` of that defender before rounding
    beaten: int = 0
    control: float = 0.0
    out_of_position: int = 0
    loss_point: tuple[float, float] | None = None
    restart_share: float = 0.0  # share of the failure mass that ends in a restart (event tree, every exit)


@dataclass(frozen=True)
class NominalPass:
    """A pass on the perceived scene as the engine kicks it: the path, receiver, arrival sample, offside flag and the
    interception mass at each sample (``evaluate_passes``)."""

    path: np.ndarray  # (S, 3)
    receiver: int
    arrival: int
    offside: bool
    intercept: np.ndarray  # (S,)


def perceived_scene(perception: Perception, offside: bool = True) -> Scene:
    """The scene the prompt shows: every listed player at his shown position and velocity (standing still when the
    speeds are hidden), nothing else. Without ``offside`` no receiver is offside."""
    scene = scene_from_noise(perception, np.zeros((1 + len(perception.players), 4)))
    return scene if offside else replace(scene, offside_line=math.inf)


def defender_ids(perception: Perception, ids: dict[str, SeenPlayer]) -> list[str]:
    """The prompt ID of each perceived-scene defender row (perception order, as ``scene_from_noise`` builds it)."""
    by_player = {id(p): name for name, p in ids.items()}
    return [by_player[id(p)] for p in perception.players if p.team == DEFENDERS]


def nominal_pass(scene: Scene, option: Option, consts: EngineConstants) -> NominalPass | None:
    """The launch the engine kicks for ``option`` (``Engine._label_passes``: highest nominal ``P`` among the launches
    that reach the aim, ``pick_launch``), evaluated in full on ``scene``; ``None`` when no launch reaches the aim."""
    ball = BALL_TYPES[option.ball_type]
    origin = scene.ball.astype(float)
    aim = np.asarray(option.aim, float)
    dist = float(np.hypot(*(aim - origin)))
    idx = candidate_launches(ball.name, dist, consts) if dist >= 1.0 else np.array([], int)
    if len(idx) == 0 or len(scene.attackers) < 2:
        return None
    idx, placed, _ = solved_launches(ball.name, idx, origin, aim, consts)
    out = evaluate_passes(scene, placed, np.full(len(idx), ball.control), consts, PASS_SAMPLES)
    k = pick_launch(placed.pos, out.p, origin, dist)
    full = np.zeros(placed.pos.shape[1])
    full[out.samples] = out.intercept[k]
    return NominalPass(placed.pos[k], int(out.receiver[k]), int(out.arrival[k]), bool(out.offside[k]), full)


def _margins(
    scene: Scene, xy: np.ndarray, z: np.ndarray, t_contest: np.ndarray, consts: EngineConstants
) -> np.ndarray:
    """Per defender, the smallest ``t_defender - t_contest`` over the path points he may play (``inf`` when none).
    ``xy`` starts at the kick. The ball is in play as ``kscev.evaluate_passes`` has it: after the kick and up to the
    first sample off the pitch, where the event tree's restart ends the play (no contest beyond the line)."""
    dfn = scene.defenders
    if len(dfn) == 0:
        return np.zeros(0)
    on_pitch = (xy[:, 0] >= 0) & (xy[:, 0] <= PITCH_X) & (xy[:, 1] >= 0) & (xy[:, 1] <= PITCH_Y)
    in_play = np.logical_and.accumulate(on_pitch)
    in_play[0] = False  # the passer's own foot
    t_def = reach_time(dfn, xy, consts.reaction)
    can = defender_can_play(dfn, xy, z, in_play, consts)
    return np.where(can, t_def - t_contest[None], math.inf).min(axis=1)


def format_dt(margin: float) -> str:
    """``margin`` rounded to 0.1 s with a sign (``+0.0`` for a tie)."""
    tenths = math.floor(abs(margin) * 10 + 0.5)  # half away from zero
    return f"{'-' if margin < 0 and tenths else '+'}{tenths // 10}.{tenths % 10}"


def _obstacle(margins: np.ndarray, names: list[str]) -> tuple[str, int | None, float]:
    if len(margins) == 0 or not np.isfinite(margins).any() or margins.min() > CLEAR_MARGIN:
        return "clear", None, math.inf
    j = int(np.argmin(margins))
    return f"{names[j]}:{format_dt(float(margins[j]))}s", j, float(margins[j])


def bypassed(scene: Scene, arrival: np.ndarray, time: float, consts: EngineConstants) -> int:
    """Perceived outfield opponents the pass takes out of the game (packing): between the ball and the arrival along
    the pitch at the kick, and unable to get goal-side of ``arrival`` within ``time`` seconds (PRD §6.3 ``high:<n>``).
    A back or square pass bypasses nobody, however many opponents stand wide of its arrival."""
    dfn = scene.defenders
    before = (dfn.pos[:, 0] > scene.ball[0]) & (dfn.pos[:, 0] < arrival[0])
    after, targets = goal_side_targets(dfn.pos, arrival, consts.goal_side_margin)
    times = np.where(after, 0.0, reach_time_pairs(dfn, np.arange(len(dfn)), targets, consts.reaction))
    return int(np.sum(~dfn.is_gk & before & (times > time)))


def pass_tags(
    scene: Scene, option: Option, names: list[str], consts: EngineConstants, restart: float = 0.0
) -> OptionTags:
    """Tags of a pass on the perceived ``scene``. ``rule_block`` when the engine's receiver is offside (the scene
    carries the rule: no offside line, no offside); the failure is then a free kick, ``dead``. ``restart`` is the share
    of the failure mass that ends in a restart (``pass_restart_share``): ``dead`` from ``DEAD_SHARE`` up."""
    nominal = nominal_pass(scene, option, consts)
    if nominal is None:
        return OptionTags("clear", "low", "loss")
    k = nominal.arrival
    receiver = scene.attackers.pos[nominal.receiver]
    arrival = nominal.path[k, :2]
    if k > 0:
        xy, z = nominal.path[: k + 1, :2], nominal.path[: k + 1, 2]
        t_contest = SAMPLE_TIMES[: k + 1].copy()
        t_receiver = float(reach_time(scene.attackers, xy[-1:], consts.reaction)[nominal.receiver, 0])
        t_contest[-1] = max(t_contest[-1], t_receiver)
    else:
        # Nobody reaches the pass: it "arrives" at the kick and its receiver is a tie-break of the listing order.
        # The contest is the ball path while it is in play (``_margins``), with no receiver to wait for.
        xy, z, t_contest = nominal.path[:, :2], nominal.path[:, 2], SAMPLE_TIMES[: len(nominal.path)]
    obstacle, blocker, margin = _obstacle(_margins(scene, xy, z, t_contest, consts), names)
    beaten = bypassed(scene, arrival, float(SAMPLE_TIMES[k]), consts)
    control = pitch_control_disc(scene, arrival, consts)
    upside = f"high:{beaten}" if beaten >= 1 else ("open" if control >= OPEN_CONTROL else "low")
    if nominal.offside:
        return OptionTags("rule_block", upside, "dead", beaten=beaten, control=control,
                          loss_point=(float(receiver[0]), float(receiver[1])))  # fmt: skip
    lost = nominal.intercept[: k + 1]
    at = int(np.argmax(lost)) if lost.sum() > 0 else k
    loss = nominal.path[at, :2]
    oop = attackers_out_of_position(scene, loss, consts)
    exposed = oop >= 1 and loss[0] < THREAT_X
    downside = "dead" if restart >= DEAD_SHARE else f"exposed:{oop}" if exposed else "loss"
    return OptionTags(obstacle, upside, downside, blocker, margin, beaten, control, oop,
                      (float(loss[0]), float(loss[1])), restart)  # fmt: skip


def shot_path(scene: Scene, option: Option, engine) -> np.ndarray | None:
    """The full nominal path ``(S, 3)`` of the shot the engine scores for ``option`` on ``scene``: the aim ``(y, z)``
    and launch ``(speed, angle)`` of ``Engine._shot_spread``, re-placed by ``Engine._shot_paths``. ``None`` when no
    launch reaches an aim."""
    ball = BALL_TYPES[option.ball_type]
    spread = engine._shot_spread(scene, option, ball)
    if spread is None:
        return None
    _, rows, paths = engine._shot_paths(ball, scene.ball.astype(float), [spread.shot.aim])
    grid, _ = launch_table(ball.name, engine.consts)
    match = [k for k, r in enumerate(rows) if tuple(map(float, grid[int(r)])) == spread.launch]
    if len(match) != 1:
        raise ValueError(f"{len(match)} launches of {option} match the engine's chosen launch {spread.launch}")
    return paths[match[0]]


def shot_margins(scene: Scene, path: np.ndarray, consts: EngineConstants) -> np.ndarray:
    """Per defender, ``t_agent - t_ball`` of the engine's shot contest on ``path`` (``kscev.evaluate_shots``), on the
    perceived scene. An outfield player blocks with a lunge (``block_reaction`` plus the distance beyond
    ``block_reach`` at ``block_lunge_speed``) at a sample after the kick and before the goal line where the ball is
    at most ``playable_height`` high; his margin is the smallest over those samples. The goalkeeper saves where the
    ball crosses the plane through him parallel to the goal line (``keeper_need_time`` of the lateral distance there,
    against the crossing time). ``inf`` for a defender who cannot contest the shot: no playable sample, or a keeper
    the ball never passes (behind the shooter, beyond the goal line) or passes above ``keeper_reach_height``."""
    dfn = scene.defenders
    margins = np.full(len(dfn), math.inf)
    if len(dfn) == 0:
        return margins
    past = np.flatnonzero(path[:, 0] >= PITCH_X)
    ks = np.arange(1, int(past[0]) if len(past) else len(path))
    ks = ks[path[ks, 2] <= consts.playable_height]
    if len(ks):
        d = np.linalg.norm(dfn.pos[:, None, :] - path[None, ks, :2], axis=2)
        t_need = consts.block_reaction + np.maximum(0.0, d - consts.block_reach) / consts.block_lunge_speed
        margins = np.where(dfn.is_gk, math.inf, (t_need - SAMPLE_TIMES[ks][None]).min(axis=1))
    if dfn.is_gk.any():
        g = int(np.argmax(dfn.is_gk))
        out = evaluate_shots(scene, path[None], consts)
        if out.save_k[0] >= 0 and out.save_at[0, 2] <= consts.keeper_reach_height:
            lateral = np.hypot(*(out.save_at[0, :2] - dfn.pos[g]))
            margins[g] = float(keeper_need_time(lateral, consts)) - float(out.save_t[0])
    return margins


def shot_tags(scene: Scene, option: Option, label, names: list[str], engine, restart: float | None = None
              ) -> OptionTags:  # fmt: skip
    """Tags of a shot on the perceived ``scene``: the tightest contester of the engine's shot contest
    (``shot_margins``) on the 3-D path it scores (its own aim and height, ``shot_path``); ``net_pos`` when that
    scene's ``C`` is below 0; ``dead`` when at least ``DEAD_SHARE`` of the failure ends in a restart: ``restart``
    from the event tree (``shot_restart_share``: the miss wide and every exit after a block, a parry or the woodwork),
    else, without event trees, the miss off target nobody touches. ``label`` is the engine label of ``option`` on
    ``scene``, so no tag reads a sampled hidden state or the answer key."""
    path = shot_path(scene, option, engine)
    if path is None:
        return OptionTags("clear", "direct_win", "loss")
    obstacle, blocker, margin = _obstacle(shot_margins(scene, path, engine.consts), names)
    if restart is None:
        modes = label.fail_modes or {}
        fail = sum(modes.values())
        restart = modes["off_target"] / fail if fail > 0 else 0.0
    if label.c < 0:
        downside = "net_pos"
    elif restart >= DEAD_SHARE:
        downside = "dead"
    else:
        downside = "loss"
    return OptionTags(obstacle, "direct_win", downside, blocker, margin, restart_share=restart)


def _recording(engine) -> tuple[Engine, dict[str, list]]:
    """``engine`` with event trees that also keep every pass and shot tree they build (``pass_trees`` once per
    ``label`` call over its feasible passes in order, ``shot_tree`` once per feasible shot in order); the labels do not
    change. Without event trees, ``engine`` itself and empty logs."""
    log: dict[str, list] = {"pass": [], "shot": []}
    trees = engine.trees
    if trees is None:
        return engine, log
    base = type(trees)

    class Recording(base):
        def pass_trees(self, *args, **kwargs):
            log["pass"].append(super().pass_trees(*args, **kwargs))
            return log["pass"][-1]

        def shot_tree(self, *args, **kwargs):
            log["shot"].append(super().shot_tree(*args, **kwargs))
            return log["shot"][-1]

    recording = Recording(**{f.name: getattr(trees, f.name) for f in fields(trees)})
    return Engine(engine.consts, engine.model, recording, engine.futures), log


def _race_restart(race, points: np.ndarray, exits: np.ndarray) -> tuple[float, float]:
    """Restart mass and total mass of the loose-ball ``race`` entries selected by ``points`` and ``exits``."""
    total = float(race.p_us[points].sum() + race.p_them[points].sum() + race.exit_mass[exits].sum())
    restart = float(race.exit_mass[exits & np.isin(race.exit_line, RESTART_LINES)].sum())
    return restart, total


def pass_restart_share(trees, j: int) -> float:
    """The share of pass ``j``'s failure mass in ``trees`` (``EventTrees.pass_trees``) that ends in a restart, by the
    weights of ``EventTrees.pass_costs``: clean interceptions none; clearances out of play over a touch or goal line;
    the loose balls (touched, miscontrolled, unclaimed) by the race's share of exits over those lines."""
    clean = float(trees.clean_mass[trees.clean_owner == j].sum())
    mine = trees.clear_owner == j
    clear = float(trees.clear_mass[mine].sum())
    total, restart = clean, 0.0
    if clear > 1e-9:
        total += clear
        restart += float(trees.clear_mass[mine & np.isin(trees.clear_line, RESTART_LINES)].sum())
    loose = sum(trees.loose_mass[j])
    if loose > 1e-9:
        lo, hi = trees.spans[j]
        race = trees.race
        r_restart, r_total = _race_restart(
            race, (race.point_row >= lo) & (race.point_row < hi), (race.exit_row >= lo) & (race.exit_row < hi)
        )
        total += loose
        restart += loose * r_restart / r_total if r_total > 1e-12 else 0.0
    return restart / total if total > 1e-12 else 0.0


def shot_restart_share(tree) -> float:
    """The share of a shot's failure mass in ``tree`` (``EventTrees.shot_tree``) that ends in a restart, by the weights
    of ``EventTrees.shot_cost``: the miss wide (a goal kick), not a held save, and the loose balls after the woodwork,
    a block or a parry by the race's share of exits over a touch or goal line (a corner, goal kick or throw-in)."""
    total = sum(m for _, m, _ in tree.settled)
    restart = sum(m for name, m, _ in tree.settled if name == "wide")
    if tree.race is not None:
        loose = sum(m for *_, m in tree.loose)
        race = tree.race
        r_restart, r_total = _race_restart(race, np.ones(len(race.p_us), bool), np.ones(len(race.exit_mass), bool))
        total += loose
        restart += loose * r_restart / r_total if r_total > 1e-12 else 0.0
    return restart / total if total > 1e-12 else 0.0


def shown(x: float) -> float:
    """``x`` as the prompt prints it (``decision._num``: one decimal)."""
    return float(f"{x:.1f}")


def displayed_perception(perception: Perception) -> Perception:
    """``perception`` with every position and velocity at the precision the prompt prints, so the tags are a function
    of the prompt text alone."""

    def cut(q: SeenPlayer) -> SeenPlayer:
        return replace(q, x=shown(q.x), y=shown(q.y), vx=shown(q.vx), vy=shown(q.vy))

    return replace(perception, you=cut(perception.you), players=tuple(cut(q) for q in perception.players))


def displayed_option(option: Option) -> Option:
    """``option`` with the aim the prompt prints (a shot shows none: the engine picks its aim in the goal mouth)."""
    if option.aim is None or BALL_TYPES[option.ball_type].is_shot:
        return option
    return replace(option, aim=(shown(option.aim[0]), shown(option.aim[1])))


def option_tags(
    perception: Perception,
    ids: dict[str, SeenPlayer],
    options: list[Option],
    keys: list[KeyLabel] | None,
    engine,
    offside: bool = True,
) -> list[OptionTags]:
    """The tags of every option, from the displayed scene only (``displayed_perception`` and ``displayed_option``:
    the numbers the prompt prints). ``keys`` is not read: no tag depends on the sampled hidden states."""
    del keys
    shown_view = displayed_perception(perception)
    scene = perceived_scene(shown_view, offside)
    names = defender_ids(shown_view, {n: shown_view.players[perception.players.index(p)] for n, p in ids.items()})
    return scene_tags(scene, names, [displayed_option(o) for o in options], engine)


def scene_tags(scene: Scene, names: list[str], options: list[Option], engine) -> list[OptionTags]:
    """The tags of every option on a displayed ``scene`` (``option_tags``); ``names`` is the prompt ID of each
    defender row. The restart shares come from the event trees the engine builds for these labels on ``scene``."""
    recording, log = _recording(engine)
    labels = recording.label(scene, options)
    trees = log["pass"][0] if log["pass"] else None
    if len(log["pass"]) > 1:
        raise ValueError(f"one label call built {len(log['pass'])} pass trees")
    shots = iter(log["shot"]) if log["shot"] else None
    out, j = [], 0
    for option, label in zip(options, labels, strict=True):
        if BALL_TYPES[option.ball_type].is_shot:
            restart = None if shots is None or not label.feasible else shot_restart_share(next(shots))
            out.append(shot_tags(scene, option, label, names, engine, restart))
        else:
            restart = 0.0
            if trees is not None and label.feasible:
                restart = pass_restart_share(trees, j)
                j += 1
            out.append(pass_tags(scene, option, names, engine.consts, restart))
    return out
