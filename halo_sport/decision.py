"""One decision as the model sees it and as the engine labels it (PRD §6.2): perception, answer key, prompt, mirror.

A ``Frame`` is the true state at the decision moment. ``perceive`` turns it into what the passer sees (exact in the
focus zone, uncertain in peripheral vision, remembered behind him). ``answer_key`` labels the options over hidden
states drawn inside the stated uncertainty, so the labels are what a player who sees only the prompt can know.
"""

from __future__ import annotations

import functools
import json
import math
from dataclasses import dataclass, field, replace

import numpy as np

from halo_sport import fit_keeper_prior as kp
from halo_sport.kscev import PITCH_Y, Engine, Option, OptionLabel, Scene, Team
from halo_sport.movement import Draw, MovementModel, PassFutures

ATTACKERS = "attackers"
DEFENDERS = "defenders"
MIRRORED_TYPES = {
    "curved:left": "curved:right",
    "curved:right": "curved:left",
    "lofted:cross:left": "lofted:cross:right",
    "lofted:cross:right": "lofted:cross:left",
}


@dataclass(frozen=True)
class PerceptionConstants:
    """Perception radii, the answer-key sample count, whether its hidden states come in antithetic pairs, and whether
    the hidden opposing keeper is drawn from the fitted keeper prior inside his stated radius (``keeper_offset``)
    rather than uniformly on it (all DEFAULT)."""

    focus_half_angle: float = 20.0
    peripheral_half_angle: float = 100.0
    pos_err_focus_edge: float = 0.5
    pos_err_peripheral_edge: float = 3.0
    pos_err_per_metre: float = 0.05
    vel_err_focus_edge: float = 0.3
    vel_err_peripheral_edge: float = 2.0
    memory_age: tuple[float, float] = (1.0, 2.0)
    memory_top_speed: float = 8.0
    still_speed: float = 1.0
    hidden_speed_share: float = 0.15
    hidden_speed_sigma: float = 2.5
    key_samples: int = 12
    antithetic: bool = False
    keeper_prior: bool = True

    def __post_init__(self):
        if self.antithetic and self.key_samples % 2:
            raise ValueError(f"antithetic hidden states come in pairs; key_samples={self.key_samples} is odd")


@dataclass(frozen=True)
class Frame:
    """The true state at a decision moment: both teams, the passer's index, goalkeepers, and where the ball came from.

    ``past_*_pos`` are the same players ``past_age`` seconds earlier, for players behind the passer; ``None`` means
    nobody behind him is remembered.
    """

    att_pos: np.ndarray
    att_vel: np.ndarray
    def_pos: np.ndarray
    def_vel: np.ndarray
    passer: int
    att_gk: int | None = None
    def_gk: int | None = None
    ball_from: tuple[float, float] | None = None
    past_att_pos: np.ndarray | None = None
    past_def_pos: np.ndarray | None = None
    past_age: float = 1.5
    past_att_vel: np.ndarray | None = None
    past_def_vel: np.ndarray | None = None

    def mirrored(self) -> Frame:
        """The left-right mirror ``y -> 68 - y``: a valid second state, because the physics is symmetric."""

        def flip(a):
            if a is None:
                return None
            out = np.array(a, float)
            out[..., 1] = PITCH_Y - out[..., 1]
            return out

        def flip_vel(a):
            out = np.array(a, float)
            out[..., 1] = -out[..., 1]
            return out

        return replace(
            self,
            att_pos=flip(self.att_pos),
            att_vel=flip_vel(self.att_vel),
            def_pos=flip(self.def_pos),
            def_vel=flip_vel(self.def_vel),
            ball_from=None if self.ball_from is None else (self.ball_from[0], PITCH_Y - self.ball_from[1]),
            past_att_pos=flip(self.past_att_pos),
            past_def_pos=flip(self.past_def_pos),
            past_att_vel=None if self.past_att_vel is None else flip_vel(self.past_att_vel),
            past_def_vel=None if self.past_def_vel is None else flip_vel(self.past_def_vel),
        )


@dataclass(frozen=True)
class SeenPlayer:
    """One listed player: shown position and velocity, and the three uncertainty columns of the prompt."""

    team: str
    index: int
    is_gk: bool
    x: float
    y: float
    vx: float
    vy: float
    pos_err: float
    vel_err: float
    age_s: float


@dataclass(frozen=True)
class Perception:
    """What the passer sees: his own state, the listed players, his view direction, and whether speeds are shown."""

    you: SeenPlayer
    players: tuple[SeenPlayer, ...]
    view_deg: float
    speeds_hidden: bool
    # Never printed: the (team, index, "pos" | "vel") of every printed disc that misses the tracked state (a remembered
    # player who outran top speed, or a tracking outlier). The generator drops such a decision (``drop_reason``)
    # instead of moving a printed number towards the hidden state.
    disc_misses: tuple[tuple[str, int, str], ...] = field(default=(), compare=False, repr=False)


# The drop reason of a decision whose prompt states a disc that misses the tracked state (``Perception.disc_misses``).
OUTSIDE_STATED_DISC = "tracked_state_outside_stated_disc"


def perception_drop_reason(perception: Perception) -> str | None:
    """``OUTSIDE_STATED_DISC`` when a printed disc of ``perception`` misses its tracked state, else ``None``."""
    return OUTSIDE_STATED_DISC if perception.disc_misses else None


def view_direction(frame: Frame, consts: PerceptionConstants) -> np.ndarray:
    """Unit view vector: the passer's direction of motion, blended towards where the ball came from when he is still.

    Tracking data has no head direction (ASSUMPTION); with no ball origin the still passer looks at the goal (+x).
    """
    pos = frame.att_pos[frame.passer]
    vel = frame.att_vel[frame.passer]
    speed = float(np.hypot(*vel))
    toward = np.array([1.0, 0.0])
    if frame.ball_from is not None:
        d = np.asarray(frame.ball_from, float) - pos
        if np.hypot(*d) > 1e-6:
            toward = d / np.hypot(*d)
    moving = vel / speed if speed > 1e-6 else toward
    w = min(1.0, speed / consts.still_speed)
    v = w * moving + (1 - w) * toward
    norm = np.hypot(*v)
    return v / norm if norm > 1e-9 else np.array([1.0, 0.0])


def _uniform_in_disk(rng: np.random.Generator, radius: float) -> np.ndarray:
    r = radius * math.sqrt(rng.random())
    a = rng.uniform(0, 2 * math.pi)
    return np.array([r * math.cos(a), r * math.sin(a)])


# The largest distance between a point and its one-decimal print (0.05 per axis), with a margin for float rounding.
SHOWN_ROUNDING = 0.0708


def _ceil1(x: float) -> float:
    """``x`` rounded up to one decimal: a printed radius is never smaller than the radius it states."""
    return math.ceil(x * 10 - 1e-9) / 10


def _shown(value) -> np.ndarray:
    """The one-decimal print of a shown 2-vector, as the prompt and the answer key read it."""
    return np.array([round(float(value[0]), 1), round(float(value[1]), 1)])


def _misses(true, shown_x: float, shown_y: float, radius: float) -> bool:
    """The printed disc of ``radius`` around the printed centre misses the tracked ``true``."""
    return bool(math.hypot(float(true[0]) - shown_x, float(true[1]) - shown_y) > radius + 1e-9)


def perceive(frame: Frame, rng: np.random.Generator, consts: PerceptionConstants | None = None) -> Perception:
    """The passer's perception of ``frame``. Every shown value is the true one plus an error inside its radius."""
    consts = consts or PerceptionConstants()
    me = frame.att_pos[frame.passer]
    view = view_direction(frame, consts)
    view_deg = math.degrees(math.atan2(view[1], view[0]))
    speeds_hidden = bool(rng.random() < consts.hidden_speed_share)
    my_vel = frame.att_vel[frame.passer]
    if not (np.isfinite(me).all() and np.isfinite(my_vel).all()):
        raise ValueError("the passer's position or velocity is not finite")
    # Every shown number is canonical (one decimal) once, and the answer key reads the same numbers as the prompt.
    you = SeenPlayer(
        ATTACKERS,
        frame.passer,
        frame.att_gk == frame.passer,
        round(float(me[0]), 1),
        round(float(me[1]), 1),
        round(float(my_vel[0]), 1),
        round(float(my_vel[1]), 1),
        0.0,
        0.0,
        0.0,
    )

    seen, misses = [], []
    teams = (
        (ATTACKERS, frame.att_pos, frame.att_vel, frame.past_att_pos, frame.past_att_vel, frame.att_gk),
        (DEFENDERS, frame.def_pos, frame.def_vel, frame.past_def_pos, frame.past_def_vel, frame.def_gk),
    )
    for team, pos, vel, past, past_vel, gk in teams:
        for i in range(len(pos)):
            if team == ATTACKERS and i == frame.passer:
                continue
            if not (np.isfinite(pos[i]).all() and np.isfinite(vel[i]).all()):
                continue  # a player without a complete tracked state is not perceived
            rel = pos[i] - me
            dist = float(np.hypot(*rel))
            angle = abs(math.degrees(math.atan2(view[0] * rel[1] - view[1] * rel[0], view @ rel))) if dist > 0 else 0
            if angle <= consts.focus_half_angle:
                p_err, v_err, age = 0.0, 0.0, 0.0
                shown_pos, shown_vel = pos[i], vel[i]
            elif angle <= consts.peripheral_half_angle:
                share = (angle - consts.focus_half_angle) / (consts.peripheral_half_angle - consts.focus_half_angle)
                # The stated radii are printed rounded up; the error is drawn inside them less the print's own
                # rounding, so the printed disc around the printed centre always contains the tracked state.
                p_err = _ceil1(
                    consts.pos_err_focus_edge
                    + share * (consts.pos_err_peripheral_edge - consts.pos_err_focus_edge)
                    + consts.pos_err_per_metre * dist
                )
                v_err = _ceil1(
                    consts.vel_err_focus_edge + share * (consts.vel_err_peripheral_edge - consts.vel_err_focus_edge)
                )
                age = 0.0
                shown_pos = pos[i] + _uniform_in_disk(rng, max(p_err - SHOWN_ROUNDING, 0.0))
                shown_vel = vel[i] + _uniform_in_disk(rng, max(v_err - SHOWN_ROUNDING, 0.0))
            else:
                if past is None or not consts.memory_age[0] <= frame.past_age <= consts.memory_age[1]:
                    continue
                age = frame.past_age
                # The radius is the farthest he can have run since the scan at top speed, so it is honest by
                # physics; the shown position is the scan itself and never looks at where he is now. A player who
                # ran faster than top speed (or a tracking error) leaves that disc: ``disc_misses`` records it and the
                # generator drops the decision, so no printed number depends on the hidden state.
                p_err = _ceil1(age * consts.memory_top_speed)
                shown_pos = np.asarray(past[i], float)
                if not np.isfinite(shown_pos).all():
                    continue
                # The velocity of the same scan, never the hidden current one; with no measured scan velocity, the
                # still prior inside the stated radius.
                scan_vel = None if past_vel is None else np.asarray(past_vel[i], float)
                shown_vel = _shown(scan_vel if scan_vel is not None and np.isfinite(scan_vel).all() else np.zeros(2))
                # His speed now is at most top speed, so his velocity now is within |shown| + top speed of the shown
                # one: honest by physics like the position radius, read from the shown numbers only, rounded up.
                v_err = _ceil1(math.hypot(*shown_vel) + consts.memory_top_speed)
            q = SeenPlayer(
                team,
                i,
                gk == i,
                round(float(shown_pos[0]), 1),
                round(float(shown_pos[1]), 1),
                round(float(shown_vel[0]), 1),
                round(float(shown_vel[1]), 1),
                round(p_err, 1),
                round(v_err, 1),
                round(age, 1),
            )
            if q.pos_err > 0 and _misses(pos[i], q.x, q.y, q.pos_err):
                misses.append((team, i, "pos"))
            if q.vel_err > 0 and not speeds_hidden and _misses(vel[i], q.vx, q.vy, q.vel_err):
                misses.append((team, i, "vel"))
            seen.append(q)
    return Perception(you, tuple(seen), view_deg, speeds_hidden, tuple(misses))


# ---------------------------------------------------------------------------------------------------------------------
# Answer key
# ---------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class KeyLabel:
    """The answer key of one option: expectations over the hidden-state samples, and the per-sample spread of EV."""

    p: float
    v: float
    c: float
    ev: float
    is_shot: bool
    ev_samples: tuple[float, ...] = field(default=(), repr=False)
    feasible: bool = True  # the engine can play the option in every hidden-state sample


def aggregate_samples(p_i, v_i, c_i, is_shot: bool) -> KeyLabel:
    """``P`` = mean ``P_i``; ``V`` weighted by ``P_i``; ``C`` weighted by ``1 - P_i``; ``EV`` = mean ``EV_i``.

    With these weights ``EV = P V - (1 - P) C`` holds exactly. A zero weight sum falls back to the plain mean, whose
    weight in ``EV`` is then 0; any positive sum, however small, keeps the weighted mean and the exact identity.
    """
    p_i, v_i, c_i = (np.asarray(x, float) for x in (p_i, v_i, c_i))
    ev_i = p_i * v_i - (1 - p_i) * c_i
    w_ok, w_fail = p_i.sum(), (1 - p_i).sum()
    v = float((p_i * v_i).sum() / w_ok) if w_ok > 0 else float(v_i.mean())
    c = float(((1 - p_i) * c_i).sum() / w_fail) if w_fail > 0 else float(c_i.mean())
    if not np.isfinite([p_i.mean(), v, c, ev_i.mean()]).all():
        raise ValueError("a hidden-state sample gave a non-finite label")
    return KeyLabel(float(p_i.mean()), v, c, float(ev_i.mean()), is_shot, tuple(float(x) for x in ev_i))


def _listed(perception: Perception) -> tuple[list[SeenPlayer], list[SeenPlayer]]:
    """The passer and his listed teammates, and the listed opponents, in perception order."""
    att, dfn = [perception.you], []
    for player in perception.players:
        (att if player.team == ATTACKERS else dfn).append(player)
    return att, dfn


KEEPER_GRID = 48  # cells per axis of the numerical inverse CDF of the restricted keeper prior


@functools.cache
def keeper_prior() -> tuple[np.ndarray, float]:
    """The fitted keeper prior (``fit_keeper_prior``): weights and degrees of freedom."""
    fitted = json.loads(kp.FITTED.read_text())
    return np.asarray(fitted["weights"], float), math.inf if fitted["nu"] is None else float(fitted["nu"])


def _inverse_cdf(edges: np.ndarray, mass: np.ndarray, q: float) -> float:
    """The point of quantile ``q`` of the piecewise-uniform law with cell ``mass`` on ``edges``."""
    cdf = np.concatenate([[0.0], np.cumsum(mass)])
    return float(np.interp(q, cdf / cdf[-1], edges))


def keeper_offset(ball: tuple[float, float], shown: tuple[float, float], radius: float, latent) -> np.ndarray:
    """The hidden opposing keeper's offset from his ``shown`` position: a draw of the keeper prior at ``ball``
    restricted to the disc of the stated ``radius`` (Bayes with a uniform perception error), driven by ``latent``
    in ``(-1, 1)^2``.

    A conditional inverse CDF (x at quantile ``(latent_0 + 1) / 2``, then y given x at ``(latent_1 + 1) / 2``) on a
    ``KEEPER_GRID`` grid maps ``latent`` into the disc. A uniform ``latent`` gives an exact draw of the restricted
    prior; ``-latent`` is uniform as well, so the antithetic partner is a valid draw too, at the mirrored quantiles
    ``1 - q`` (the classic antithetic pair, which cancels the part of the label that is monotone in the keeper's
    position). A latent of exactly 0 is "no hidden offset": the shown position, so a zero noise is the perceived
    scene (``causal_tags.perceived_scene``); a uniform latent is never exactly 0. Reads only shown numbers: the ball
    (the passer), the shown keeper and his radius.
    """
    latent = np.asarray(latent, float)
    if radius <= 0 or not latent.any():
        return np.zeros(2)
    weights, nu = keeper_prior()
    b, (sx, sy) = np.asarray(ball, float), shown
    q = np.clip((latent + 1) / 2, 0.0, 1.0)
    mid = (np.arange(KEEPER_GRID) + 0.5) / KEEPER_GRID * 2 - 1

    def log_pdf(xy):
        return kp.log_density(weights, nu, b, kp.keeper_coords(b, xy))

    x_edges = sx + radius * np.linspace(-1, 1, KEEPER_GRID + 1)
    xm = (x_edges[:-1] + x_edges[1:]) / 2
    half = np.sqrt(np.maximum(radius**2 - (xm - sx) ** 2, 0.0))
    grid = np.stack([np.broadcast_to(xm[:, None], (KEEPER_GRID, KEEPER_GRID)), sy + half[:, None] * mid], -1)
    logd = log_pdf(grid)
    x = _inverse_cdf(x_edges, np.exp(logd - logd.max()).sum(1) * half + 1e-12 * radius, q[0])
    h = math.sqrt(max(radius**2 - (x - sx) ** 2, 0.0))
    if h < 1e-9:
        return np.array([x - sx, 0.0])
    y_edges = sy + h * np.linspace(-1, 1, KEEPER_GRID + 1)
    logd = log_pdf(np.stack([np.full(KEEPER_GRID, x), sy + h * mid], -1))
    y = _inverse_cdf(y_edges, np.exp(logd - logd.max()) + 1e-12, q[1])
    return np.array([x - sx, y - sy])


def _opposing_keeper_row(perception: Perception) -> int | None:
    """The noise row of the listed opposing goalkeeper (passer first, then teammates, then opponents)."""
    att, dfn = _listed(perception)
    return next((len(att) + k for k, pl in enumerate(dfn) if pl.is_gk), None)


def scene_noise(perception: Perception, rng: np.random.Generator, consts: PerceptionConstants) -> np.ndarray:
    """The hidden-state draw of one sample: per listed player (passer first, then teammates, then opponents), the
    position offset inside the stated radius and the velocity offset (inside the radius, or the hidden-speed prior),
    ``(players, 4)``. With ``keeper_prior`` the opposing keeper's position columns hold a latent uniform on
    ``(-1, 1)^2`` instead, which ``scene_from_noise`` maps into his disc (``keeper_offset``). Every law is symmetric
    about 0, so ``-noise`` is an equally likely draw."""
    att, dfn = _listed(perception)
    gk_row = _opposing_keeper_row(perception) if consts.keeper_prior else None
    rows = []
    for k, pl in enumerate(att + dfn):
        if k == gk_row and pl.pos_err:
            pos = rng.uniform(-1.0, 1.0, 2)
        else:
            pos = _uniform_in_disk(rng, pl.pos_err) if pl.pos_err else np.zeros(2)
        if perception.speeds_hidden:
            vel = rng.normal(0.0, consts.hidden_speed_sigma, 2)
        else:
            vel = _uniform_in_disk(rng, pl.vel_err) if pl.vel_err else np.zeros(2)
        rows.append(np.concatenate([pos, vel]))
    return np.array(rows).reshape(-1, 4)


def scene_from_noise(perception: Perception, noise: np.ndarray, keeper_prior: bool = True) -> Scene:
    """The true state of one sample: shown positions plus the position offsets, and shown velocities plus the
    velocity offsets (with hidden speeds the shown velocity is 0, so the offset is the speed itself). With
    ``keeper_prior`` (as ``scene_noise`` drew it) the opposing keeper's position columns are his latent, mapped by
    ``keeper_offset``; a zero noise is the perceived scene either way."""
    att, dfn = _listed(perception)
    noise = np.array(noise, float).reshape(-1, 4)
    gk_row = _opposing_keeper_row(perception) if keeper_prior else None
    if gk_row is not None:
        gk, you = (att + dfn)[gk_row], perception.you
        noise[gk_row, :2] = keeper_offset((you.x, you.y), (gk.x, gk.y), gk.pos_err, noise[gk_row, :2])

    def build(players, rows) -> Team:
        pos = np.array([[pl.x, pl.y] for pl in players]).reshape(-1, 2) + rows[:, :2]
        shown = np.zeros((len(players), 2)) if perception.speeds_hidden else [[pl.vx, pl.vy] for pl in players]
        vel = np.asarray(shown, float).reshape(-1, 2) + rows[:, 2:]
        gk = next((k for k, pl in enumerate(players) if pl.is_gk), None)
        return Team.build(pos, vel, gk=gk)

    return Scene(build(att, noise[: len(att)]), build(dfn, noise[len(att) :]), passer=0)


def sample_scene(perception: Perception, rng: np.random.Generator, consts: PerceptionConstants) -> Scene:
    """One plausible true state given the perception: positions and speeds drawn inside the stated radii.

    Unlisted players are unknown to the passer and are not in the sample. With hidden speeds, every speed (his own
    too) is drawn from a broad prior, since the prompt shows none.
    """
    return scene_from_noise(perception, scene_noise(perception, rng, consts), consts.keeper_prior)


def hidden_scenes(perception: Perception, rng: np.random.Generator, consts: PerceptionConstants) -> list[Scene]:
    """The ``key_samples`` hidden states of one answer key; with ``antithetic`` they come as pairs ``noise``,
    ``-noise`` (samples ``2j`` and ``2j + 1``), which cancels the part of the label noise that is odd in the draw."""
    if not consts.antithetic:
        return [sample_scene(perception, rng, consts) for _ in range(consts.key_samples)]
    scenes = []
    for _ in range(consts.key_samples // 2):
        noise = scene_noise(perception, rng, consts)
        scenes += [scene_from_noise(perception, noise, consts.keeper_prior),
                   scene_from_noise(perception, -noise, consts.keeper_prior)]  # fmt: skip
    return scenes


def movement_draw(scene: Scene, rng: np.random.Generator) -> Draw:
    """One hidden-state draw of the learned movement model for ``scene``: the scene mode ``u`` and the per-player
    noise ``z``."""
    n = len(scene.attackers.pos) + len(scene.defenders.pos)
    return Draw(float(rng.random()), rng.standard_normal((n, 2)))


def with_draw(engine: Engine, draw: Draw) -> Engine:
    """``engine`` with ``draw`` in its learned-model pass futures, shared by every option it labels; an engine
    without learned-model futures has nothing to draw and comes back unchanged."""
    futures = engine.futures
    if not (isinstance(futures, PassFutures) and isinstance(futures.source, MovementModel)):
        return engine
    return Engine(engine.consts, engine.model, engine.trees, replace(futures, draw=draw))


def answer_key(
    perception: Perception,
    options: list[Option],
    engine: Engine,
    rng: np.random.Generator,
    consts: PerceptionConstants | None = None,
    offside: bool = True,
) -> list[KeyLabel]:
    """Labels of ``options``: true physics on ``key_samples`` hidden states drawn from the perception. Each hidden
    state draws its own scene and movement draw; the options of one hidden state share both. Without ``offside`` (the
    no-offside rule) no receiver is offside."""
    consts = consts or PerceptionConstants()
    per_sample: list[list[OptionLabel]] = []
    for scene in hidden_scenes(perception, rng, consts):
        if not offside:
            scene = replace(scene, offside_line=math.inf)
        per_sample.append(with_draw(engine, movement_draw(scene, rng)).label(scene, options))
    keys = []
    for j in range(len(options)):
        labels = [s[j] for s in per_sample]
        key = aggregate_samples([lab.p for lab in labels], [lab.v for lab in labels], [lab.c for lab in labels],
                                labels[0].is_shot)  # fmt: skip
        # An option the engine cannot play in some sample has no defined outcome there (its label is four zeros):
        # the key says so, and the generator drops the decision instead of ranking it.
        keys.append(replace(key, feasible=all(lab.feasible for lab in labels)))
    return keys


def decision_gap(keys: list[KeyLabel], antithetic: bool = False, se_mult: float = 3.0) -> tuple[float, float]:
    """``g = (EV_best - EV_second) / (max EV - min EV)`` and its label-noise floor ``g_min`` (PRD §6.4).

    ``g_min`` is the larger of 0.08 and ``se_mult`` (3, Task 1A) x the Monte Carlo standard error of
    ``EV_best - EV_second`` over the hidden-state samples, as a share of the EV range. Antithetic samples are not independent, so their standard
    error comes from the pair means. Fewer than 2 samples (or pairs) raise ``ValueError``: no standard error exists.
    """
    evs = np.array([k.ev for k in keys])
    order = np.argsort(evs)[::-1]
    spread = evs.max() - evs.min()
    if spread <= 1e-12:
        return 0.0, 1.0
    diff = np.array(keys[order[0]].ev_samples) - np.array(keys[order[1]].ev_samples)
    if antithetic:
        diff = diff.reshape(-1, 2).mean(axis=1)
    if len(diff) < 2:
        # One sample (or one antithetic pair) has no spread to estimate the standard error from; a zero would let
        # any gap pass the floor.
        unit = "antithetic pairs" if antithetic else "hidden-state samples"
        raise ValueError(f"the standard error of the decision gap needs at least 2 {unit}; got {len(diff)}")
    se = diff.std(ddof=1) / math.sqrt(len(diff))
    return float((evs[order[0]] - evs[order[1]]) / spread), float(max(0.08, se_mult * se / spread))


# ---------------------------------------------------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PromptOption:
    """One option row of the prompt: target word, aim point, ball type and distance."""

    target: str
    aim: tuple[float, float] | None
    ball_type: str


SPORT_LINE = "Sport: football (offside applies)"
NO_OFFSIDE_LINE = "Sport: football (no offside)"
LAYOUTS = ("compact", "reordered", "summary")
PLAYER_COLUMNS = ("role", "x", "y", "vx", "vy", "pos_err", "vel_err", "age_s")
OPTION_COLUMNS = ("target", "aim_x", "aim_y", "type", "dist_m")


def _num(x: float, signed: bool = False) -> str:
    return f"{x:+.1f}" if signed else f"{x:.1f}"


def assign_ids(perception: Perception, rng: np.random.Generator) -> dict[str, SeenPlayer]:
    """Prompt IDs ``T1``... and ``O1``... in a random order per team, so an ID says nothing about the player."""
    ids: dict[str, SeenPlayer] = {}
    for team, prefix in ((ATTACKERS, "T"), (DEFENDERS, "O")):
        members = [p for p in perception.players if p.team == team]
        for k, m in enumerate(rng.permutation(len(members)), start=1):
            ids[f"{prefix}{k}"] = members[m]
    return ids


def _player_fields(p: SeenPlayer, hidden: bool) -> dict[str, str]:
    return {
        "role": "GK" if p.is_gk else "-",
        "x": _num(p.x),
        "y": _num(p.y),
        "vx": "?" if hidden else _num(p.vx, True),
        "vy": "?" if hidden else _num(p.vy, True),
        "pos_err": _num(p.pos_err),
        "vel_err": "?" if hidden else _num(p.vel_err),
        "age_s": _num(p.age_s),
    }


def _option_fields(opt: PromptOption, you: SeenPlayer) -> dict[str, str]:
    if opt.aim is None:
        return {"target": opt.target, "aim_x": "-", "aim_y": "-", "type": opt.ball_type,
                "dist_m": f"{_shot_distance(you):.1f}"}  # fmt: skip
    dist = math.hypot(opt.aim[0] - you.x, opt.aim[1] - you.y)
    return {"target": opt.target, "aim_x": _num(opt.aim[0]), "aim_y": _num(opt.aim[1]), "type": opt.ball_type,
            "dist_m": f"{dist:.1f}"}  # fmt: skip


def _zone(p: SeenPlayer) -> str:
    if p.age_s > 0:
        return "REMEMBERED"
    return "FOCUS" if p.pos_err == 0 else "PERIPHERAL"


def render_layout(
    perception: Perception,
    options: list[PromptOption],
    ids: dict[str, SeenPlayer],
    layout: str = "compact",
    offside: bool = True,
    rng: np.random.Generator | None = None,
) -> str:
    """The decision prompt in one of the 3 layouts of PRD §6.2, all with the same perceived facts and IDs:
    ``compact`` (the canonical table), ``reordered`` (permuted columns from ``rng``, opponents first on half the
    rows) and ``summary`` (key-value records grouped by perception zone). The prompt never holds ``P``, ``V``, ``C``,
    ``EV``, a causal tag or their definitions."""
    if layout not in LAYOUTS:
        raise ValueError(f"layout {layout!r} is not one of {LAYOUTS}")
    hidden = perception.speeds_hidden
    you = perception.you
    you_speed = "? ?" if hidden else f"{_num(you.vx, True)} {_num(you.vy, True)}"
    lines = [
        SPORT_LINE if offside else NO_OFFSIDE_LINE,
        "Pitch 105x68 m. You attack left to right. Coordinates in m, speeds in m/s.",
        f"You have the ball and pass or shoot now. View direction {round(perception.view_deg):d} deg.",
        f"YOU {_num(you.x)} {_num(you.y)} {you_speed}" + (" GK" if you.is_gk else ""),
    ]
    sections = [("TEAMMATES", "T"), ("OPPONENTS", "O")]
    player_cols, option_cols = list(PLAYER_COLUMNS), list(OPTION_COLUMNS)
    if layout == "reordered":
        if rng is None:
            raise ValueError("the reordered layout needs an rng")
        player_cols = [player_cols[i] for i in rng.permutation(len(player_cols))]
        option_cols = [option_cols[i] for i in rng.permutation(len(option_cols))]
        if rng.random() < 0.5:
            sections.reverse()
    if layout == "summary":
        for zone in ("FOCUS", "PERIPHERAL", "REMEMBERED"):
            members = [(name, p) for name, p in ids.items() if _zone(p) == zone]
            if not members:
                continue
            lines.append({"FOCUS": "FOCUS (exact)", "PERIPHERAL": "PERIPHERAL", "REMEMBERED": "REMEMBERED"}[zone])
            for name, p in members:
                f = _player_fields(p, hidden)
                keys = ["x", "y", "vx", "vy"] + ([] if zone == "FOCUS" else ["pos_err", "vel_err"])
                keys += ["age_s"] if zone == "REMEMBERED" else []
                role = " GK" if p.is_gk else ""
                lines.append(f"{name}{role} " + " ".join(f"{k}={f[k]}" for k in keys))
        lines.append("OPTIONS")
        for k, opt in enumerate(options, start=1):
            f = _option_fields(opt, you)
            aim = "-" if opt.aim is None else f"{f['aim_x']},{f['aim_y']}"
            lines.append(f"{k} target={f['target']} aim={aim} type={f['type']} dist_m={f['dist_m']}")
    else:
        for title, prefix in sections:
            lines += [title, " ".join(["id", *player_cols])]
            for name, p in ids.items():
                if name.startswith(prefix):
                    f = _player_fields(p, hidden)
                    lines.append(" ".join([name, *(f[c] for c in player_cols)]))
        lines += ["OPTIONS", " ".join(["id", *option_cols])]
        for k, opt in enumerate(options, start=1):
            f = _option_fields(opt, you)
            lines.append(" ".join([str(k), *(f[c] for c in option_cols)]))
    lines.append("Choose the best option.")
    return "\n".join(lines)


def render_prompt(perception: Perception, options: list[PromptOption], rng: np.random.Generator) -> tuple[str, dict]:
    """The canonical (compact) decision prompt, and the map from prompt player IDs (``T1``, ``O1``...) to perception
    entries."""
    ids = assign_ids(perception, rng)
    return render_layout(perception, options, ids), ids


def _shot_distance(you: SeenPlayer) -> float:
    return math.hypot(105.0 - you.x, 34.0 - you.y)


def mirror_option(option: PromptOption) -> PromptOption:
    """The option in the mirrored frame: ``y -> 68 - y`` and every sidespin flipped."""
    aim = None if option.aim is None else (option.aim[0], round(PITCH_Y - option.aim[1], 1))
    return PromptOption(option.target, aim, MIRRORED_TYPES.get(option.ball_type, option.ball_type))
