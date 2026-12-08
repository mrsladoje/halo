"""Tracking and pass loaders for IDSSE (DFL, 25 fps) and SkillCorner Open Data (10 fps) in one common format.

Raw files stay outside the repository: ``HALO_SPORT_DATA`` (default ``~/Projects/white/data``) holds ``idsse/`` and
``skillcorner/repo/data/``; parsed tracking is cached as ``.npz`` in ``$HALO_SPORT_DATA/cache``.

Pitch coordinates are metres with the origin at a corner: ``x`` in ``[0, 105]`` along the length, ``y`` in ``[0, 68]``.
Tracking keeps the stadium frame; ``scene_at`` turns a frame so the team in possession attacks towards ``x = 105``
(a half-turn, which keeps left and right, so curved balls keep their side).
"""

from __future__ import annotations

import csv
import json
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from halo_sport.kscev import PITCH_X, PITCH_Y, EngineConstants, Scene, Team, in_own_box, playable_heights

DATA = Path(os.environ.get("HALO_SPORT_DATA", Path.home() / "Projects/white/data"))
CACHE = DATA / "cache"
SKILLCORNER = DATA / "skillcorner/repo/data"
IDSSE = DATA / "idsse"

IDSSE_MATCHES = ("J03WMX", "J03WN1", "J03WOH", "J03WOY", "J03WPY", "J03WQQ", "J03WR9")
# SkillCorner matches by date (PRD §6.1 Gate 1a). 1996436 and 1996435 share a date; the split does not depend on it.
SC_CALIBRATION = (
    "1874553",
    "1886347",
    "1899585",
    "1925299",
    "1927964",
    "1953632",
    "1959846",
    "1986691",
    "1996436",
    "1996435",
    "2006229",
)
SC_DEVELOPMENT = ("2006363", "2007448", "2007721")
SC_HELD_OUT = ("2010085", "2011166", "2013725", "2015213", "2016236", "2017461")

# Position groups shared by both sources; SkillCorner players get the IDSSE kinematics of their group.
GROUPS = ("goalkeeper", "centre_back", "full_back", "midfield", "wide", "forward")
_IDSSE_GROUP = {
    "TW": "goalkeeper",
    "IVL": "centre_back",
    "IVR": "centre_back",
    "IVZ": "centre_back",
    "LV": "full_back",
    "RV": "full_back",
    "DML": "midfield",
    "DMR": "midfield",
    "DMZ": "midfield",
    "ZD": "midfield",
    "ZO": "midfield",
    "LM": "wide",
    "RM": "wide",
    "OLM": "wide",
    "ORM": "wide",
    "LA": "wide",
    "RA": "wide",
    "STL": "forward",
    "STR": "forward",
    "STZ": "forward",
    "HST": "forward",
}
_SC_GROUP = {
    "Central Defender": "centre_back",
    "Full Back": "full_back",
    "Midfield": "midfield",
    "Wide Attacker": "wide",
    "Center Forward": "forward",
}


@dataclass
class Tracking:
    """One match. ``pos`` is ``(frames, players, 2)`` with NaN where a player is not on the pitch.

    ``detected`` is False for SkillCorner's extrapolated (off-camera) positions; IDSSE sees every player.
    """

    source: str
    match_id: str
    fps: float
    period: np.ndarray
    ball: np.ndarray
    pos: np.ndarray
    detected: np.ndarray
    player_ids: np.ndarray
    team: np.ndarray
    is_gk: np.ndarray
    group: np.ndarray

    def save(self, path: Path) -> None:
        """Write through a private temporary file and a rename, so a concurrent reader never opens half a file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")
        np.savez_compressed(tmp, **{k: np.asarray(v) for k, v in self.__dict__.items()})
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: Path) -> Tracking:
        with np.load(path, allow_pickle=False) as z:
            d = {k: z[k] for k in z.files}
        return cls(
            source=str(d.pop("source")),
            match_id=str(d.pop("match_id")),
            fps=float(d.pop("fps")),
            **d,
        )

    def velocity(self, frame: int, window_s: float = 0.3, fill: bool = True) -> np.ndarray:
        """Velocities ``(players, 2)`` at ``frame`` from the positions over the past ``window_s`` in the same period.

        Only past frames: the frames after a pass already show the players reacting to it. With ``fill`` a missing
        component is 0; without it, NaN.
        """
        k = max(1, round(window_s * self.fps))
        lo = max(0, frame - k)
        while self.period[lo] != self.period[frame]:
            lo += 1
        if lo == frame:
            return np.zeros(self.pos.shape[1:])
        vel = (self.pos[frame] - self.pos[lo]) * self.fps / (frame - lo)
        return np.nan_to_num(vel) if fill else vel

    def present(self, frame: int) -> np.ndarray:
        """Per player, whether he is on the pitch at ``frame``: finite x and y, and finite x and y velocity
        (``velocity`` without ``fill``). A player with any missing value is absent at that frame."""
        return np.isfinite(self.pos[frame]).all(axis=1) & np.isfinite(self.velocity(frame, fill=False)).all(axis=1)


@dataclass(frozen=True)
class RealPass:
    """A real pass. ``frame`` is the release frame; ``target`` is the intended receiver's player column.

    ``aim`` is where the target will be when a typical pass reaches him (``lead_aim``), in the frame where the
    passing team attacks towards ``x = 105``. It uses only the release frame, so it does not leak the outcome.
    ``played_aim`` keeps that distance but takes the direction the ball really left in (``played_aim``): the pass
    that was played, read from the first 0.3 s of ball flight.
    """

    match_id: str
    frame: int
    passer: int
    target: int
    completed: bool
    high: bool
    attack_sign: int
    aim: tuple[float, float]
    played_aim: tuple[float, float]


# --------------------------------------------------------------------------------------------------------------------
# SkillCorner
# --------------------------------------------------------------------------------------------------------------------


def _sc_dir(match_id: str) -> Path:
    return SKILLCORNER / "matches" / match_id


def skillcorner_pitch(match_id: str) -> tuple[float, float]:
    """The match's pitch length and width in metres (104 to 106 by 68 across the SkillCorner matches)."""
    meta = json.loads((_sc_dir(match_id) / f"{match_id}_match.json").read_text())
    return float(meta["pitch_length"]), float(meta["pitch_width"])


def skillcorner_xy(match_id: str, x, y) -> tuple[np.ndarray, np.ndarray]:
    """SkillCorner coordinates (metres from the centre spot, on the match's own pitch) on the ``PITCH_X`` by
    ``PITCH_Y`` pitch: each axis is scaled so the goal lines and touchlines land on its edges."""
    length, width = skillcorner_pitch(match_id)
    return (np.asarray(x, float) / length + 0.5) * PITCH_X, (np.asarray(y, float) / width + 0.5) * PITCH_Y


def skillcorner_tracking(match_id: str) -> Tracking:
    """SkillCorner tracking from the cache, parsing ``*_tracking_extrapolated.jsonl`` on the first call. Positions
    are scaled to the ``PITCH_X`` by ``PITCH_Y`` pitch (``skillcorner_xy``), so velocities taken from them are too."""
    cached = CACHE / f"skillcorner_{match_id}_{PITCH_X:g}x{PITCH_Y:g}.npz"
    if cached.exists():
        return Tracking.load(cached)
    meta = json.loads((_sc_dir(match_id) / f"{match_id}_match.json").read_text())
    length, width = skillcorner_pitch(match_id)
    sx, sy = PITCH_X / length, PITCH_Y / width
    half_x, half_y = length / 2, width / 2
    home = meta["home_team"]["id"]
    players = list(meta["players"])
    rows = [json.loads(line) for line in (_sc_dir(match_id) / f"{match_id}_tracking_extrapolated.jsonl").open()]
    # A few tracked IDs are missing from the roster; they keep no team and are left out of every scene.
    known = {p["id"] for p in players}
    for pid in sorted({p["player_id"] for row in rows for p in row["player_data"]} - known):
        players.append({"id": pid, "team_id": None, "player_role": {"acronym": "", "position_group": ""}})
    col = {p["id"]: i for i, p in enumerate(players)}
    n, m = len(rows), len(players)
    pos = np.full((n, m, 2), np.nan, np.float32)
    detected = np.zeros((n, m), bool)
    ball = np.full((n, 3), np.nan, np.float32)
    period = np.zeros(n, np.int8)
    for i, row in enumerate(rows):
        assert row["frame"] == i, "frames must be contiguous from 0"
        period[i] = row["period"] or 0
        b = row["ball_data"]
        if b["x"] is not None:
            ball[i] = ((b["x"] + half_x) * sx, (b["y"] + half_y) * sy, b["z"] or 0.0)
        for p in row["player_data"]:
            j = col[p["player_id"]]
            pos[i, j] = ((p["x"] + half_x) * sx, (p["y"] + half_y) * sy)
            detected[i, j] = bool(p["is_detected"])
    acronym = [p["player_role"]["acronym"] for p in players]
    track = Tracking(
        source="skillcorner",
        match_id=match_id,
        fps=10.0,
        period=period,
        ball=ball,
        pos=pos,
        detected=detected,
        player_ids=np.array([str(p["id"]) for p in players]),
        team=np.array([-1 if p["team_id"] is None else 0 if p["team_id"] == home else 1 for p in players], np.int8),
        is_gk=np.array([a == "GK" for a in acronym]),
        group=np.array(
            [
                "goalkeeper" if a == "GK" else _SC_GROUP.get(p["player_role"]["position_group"], "")
                for a, p in zip(acronym, players, strict=True)
            ]
        ),
    )
    track.save(cached)
    return track


def skillcorner_possessions(match_id: str) -> list[dict]:
    """The ``player_possession`` rows of a SkillCorner dynamic-events file, in time order."""
    with (_sc_dir(match_id) / f"{match_id}_dynamic_events.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["event_type"] == "player_possession"]
    return sorted(rows, key=lambda r: int(r["frame_start"]))


def skillcorner_passes(match_id: str, track: Tracking) -> list[RealPass]:
    """Every pass in the dynamic events with a target and an outcome (successful, unsuccessful, or offside)."""
    col = {pid: i for i, pid in enumerate(track.player_ids)}
    seen: set[str] = set()
    out = []
    with (_sc_dir(match_id) / f"{match_id}_dynamic_events.csv").open() as f:
        for row in csv.DictReader(f):
            if row["event_type"] != "player_possession" or row["end_type"] != "pass":
                continue
            if row["event_id"] in seen or row["pass_outcome"] not in ("successful", "unsuccessful", "offside"):
                continue
            seen.add(row["event_id"])
            if not row["player_targeted_x_pass"] or {row["player_id"], row["player_targeted_id"]} - col.keys():
                continue
            sign = 1 if row["attacking_side"] == "left_to_right" else -1
            frame = int(row["frame_end"])
            passer, target = col[row["player_id"]], col[row["player_targeted_id"]]
            if frame >= len(track.pos) or not track.present(frame)[[passer, target]].all():
                continue
            out.append(
                RealPass(
                    match_id=match_id,
                    frame=frame,
                    passer=passer,
                    target=target,
                    completed=row["pass_outcome"] == "successful",
                    high=row["high_pass"] == "True",
                    attack_sign=sign,
                    aim=(aim := lead_aim(track, frame, passer, target, sign)),
                    played_aim=played_aim(track, frame, passer, sign, aim),
                )
            )
    return out


LEAD_BALL_SPEED = 13.0  # m/s, a typical mean speed of a played pass
LEAD_DELAY = 0.1  # s, from the decision to the kick


# A player this close to a ball he can play (``kscev.playable_heights``) reaches it.
REACH_RADIUS = 1.5


def reaching(track: Tracking, f: int, defending: int, sign: int, consts: EngineConstants) -> np.ndarray:
    """Per player, whether he reaches the ball at frame ``f``: within ``REACH_RADIUS`` of it, and the ball no higher
    than he can play by the engine's rule (``kscev.playable_heights``: the keeper of ``defending``, whose opponents
    attack with ``sign``, plays higher inside his box). An aerial ball over a player is not reached, so a header won
    over the ball counts as a loose ball, as the engine's unclaimed branch counts it. An official (team -1) never
    reaches it."""
    b = track.ball[f]
    if np.isnan(b).any():
        return np.zeros(len(track.team), bool)
    x, y = (b[:2] - (PITCH_X / 2, PITCH_Y / 2)) * sign + (PITCH_X / 2, PITCH_Y / 2)
    keeper = track.is_gk & (track.team == defending)
    d = np.linalg.norm(track.pos[f] - b[:2], axis=1)
    return (d <= REACH_RADIUS) & (b[2] <= playable_heights(keeper, in_own_box(x, y), consts)) & (track.team >= 0)


def turned(track: Tracking, frame: int, attack_sign: int) -> tuple[np.ndarray, np.ndarray]:
    """Positions and velocities at ``frame`` turned so the team with ``attack_sign`` attacks towards ``x = 105``."""
    centre = np.array([PITCH_X / 2, PITCH_Y / 2])
    return (track.pos[frame].astype(float) - centre) * attack_sign + centre, track.velocity(frame) * attack_sign


def lead_aim(track: Tracking, frame: int, passer: int, target: int, attack_sign: int) -> tuple[float, float]:
    """The target's position plus his velocity times the time a typical pass needs to reach him (two fixed-point
    steps), kept on the pitch. Passers play the ball ahead of a running receiver, not to where he stood."""
    xy, vel = turned(track, frame, attack_sign)
    aim = xy[target]
    for _ in range(2):
        t = LEAD_DELAY + float(np.hypot(*(aim - xy[passer]))) / LEAD_BALL_SPEED
        aim = xy[target] + vel[target] * t
    return float(np.clip(aim[0], 0.0, PITCH_X)), float(np.clip(aim[1], 0.0, PITCH_Y))


PLAYED_WINDOW_S = 0.3
AIM_MARGIN = 0.5  # m inside the touchlines, so the aimed ball does not leave the pitch at the aim


def played_aim(
    track: Tracking, frame: int, passer: int, attack_sign: int, lead: tuple[float, float]
) -> tuple[float, float]:
    """The lead aim's distance along the direction the ball moved over the first ``PLAYED_WINDOW_S`` after the
    release; the lead aim when the ball track is missing or the ball barely moved."""
    later = min(frame + round(PLAYED_WINDOW_S * track.fps), len(track.ball) - 1)
    move = (track.ball[later, :2].astype(float) - track.ball[frame, :2]) * attack_sign
    xy, _ = turned(track, frame, attack_sign)
    norm = float(np.hypot(*move))
    if not np.isfinite(norm) or norm < 1.0 or track.period[later] != track.period[frame]:
        aim = np.array(lead)
    else:
        aim = xy[passer] + move / norm * float(np.hypot(*(np.array(lead) - xy[passer])))
    return (
        float(np.clip(aim[0], AIM_MARGIN, PITCH_X - AIM_MARGIN)),
        float(np.clip(aim[1], AIM_MARGIN, PITCH_Y - AIM_MARGIN)),
    )


# --------------------------------------------------------------------------------------------------------------------
# IDSSE
# --------------------------------------------------------------------------------------------------------------------


def _idsse_file(kind: str, match: str) -> Path:
    return next(IDSSE.glob(f"DFL_{kind}_*{match}.xml"))


def _idsse_roster(match: str) -> tuple[str, dict[str, tuple[str, str]]]:
    """The home team ID and ``PersonId -> (TeamId, PlayingPosition)`` of every rostered player; referees are not in
    it."""
    info = ET.parse(_idsse_file("02_01", match)).getroot()
    roster = {
        p.get("PersonId"): (t.get("TeamId"), p.get("PlayingPosition", ""))
        for t in info.iter("Team")
        for p in t.iter("Player")
    }
    return info.find(".//General").get("HomeTeamId"), roster


def _idsse_teams(people, home: str, roster: dict[str, tuple[str, str]]) -> np.ndarray:
    """0 home, 1 away, -1 for a tracked person who is not rostered (a referee)."""
    return np.array([-1 if p not in roster else 0 if roster[p][0] == home else 1 for p in people], np.int8)


def idsse_tracking(match: str) -> Tracking:
    """IDSSE positions from the cache, parsing the raw position XML (about 400 MB) with ``iterparse`` on first use.
    Teams always come from the roster, so referees keep team -1 also in a cache written before that rule."""
    cached = CACHE / f"idsse_{match}.npz"
    home, roster = _idsse_roster(match)
    if cached.exists():
        track = Tracking.load(cached)
        track.team = _idsse_teams(track.player_ids.tolist(), home, roster)
        return track

    sets: list[tuple[str, str, str, np.ndarray, np.ndarray]] = []
    frames: list[tuple[int, float, float, float]] = []
    section = team = person = ""
    for event, el in ET.iterparse(_idsse_file("04_03", match), events=("start", "end")):
        if event == "start" and el.tag == "FrameSet":
            section, team, person = el.get("GameSection"), el.get("TeamId"), el.get("PersonId")
            frames = []
        elif event == "end" and el.tag == "Frame":
            frames.append((int(el.get("N")), float(el.get("X")), float(el.get("Y")), float(el.get("Z", "0"))))
            el.clear()
        elif event == "end" and el.tag == "FrameSet":
            arr = np.array(frames, np.float64)
            sets.append((section, team, person, arr[:, 0].astype(np.int64), arr[:, 1:].astype(np.float32)))
            el.clear()

    first = min(int(s[3][0]) for s in sets)
    last = max(int(s[3][-1]) for s in sets)
    n = last - first + 1
    people = sorted({s[2] for s in sets if s[1] != "BALL"})
    col = {p: i for i, p in enumerate(people)}
    pos = np.full((n, len(people), 2), np.nan, np.float32)
    ball = np.full((n, 3), np.nan, np.float32)
    period = np.zeros(n, np.int8)
    for section, team, person, idx, xyz in sets:
        rows = idx - first
        period[rows] = 1 if section == "firstHalf" else 2
        xyz = xyz + np.array([PITCH_X / 2, PITCH_Y / 2, 0], np.float32)
        if team == "BALL":
            ball[rows] = xyz
        else:
            pos[rows, col[person]] = xyz[:, :2]
    group = np.array([_IDSSE_GROUP.get(roster.get(p, ("", ""))[1], "") for p in people])
    track = Tracking(
        source="idsse",
        match_id=match,
        fps=25.0,
        period=period,
        ball=ball,
        pos=pos,
        detected=~np.isnan(pos[..., 0]),
        player_ids=np.array(people),
        team=_idsse_teams(people, home, roster),
        is_gk=group == "goalkeeper",
        group=group,
    )
    track.save(cached)
    return track


def idsse_signs(track: Tracking) -> dict[tuple[int, int], int]:
    """``(period, team) -> sign``, known at the period's kick-off and never read from later frames: at the first
    frame of the period where the team is tracked (the kick-off, where every player stands in his own half), a team
    whose players' mean x lies in the left half attacks towards ``x = 105``. A period without such a frame takes the
    other period's side reversed (teams change ends at half time)."""
    out = {}
    for period in (1, 2):
        rows = np.flatnonzero(track.period == period)
        for team in (0, 1):
            cols = np.flatnonzero(track.team == team)
            x = track.pos[rows][:, cols, 0] if len(rows) and len(cols) else np.empty((0, 0))
            seen = np.flatnonzero(np.isfinite(x).any(axis=1)) if x.size else np.array([], int)
            if len(seen):
                out[(period, team)] = 1 if float(np.nanmean(x[seen[0]])) < PITCH_X / 2 else -1
    for period, other in ((1, 2), (2, 1)):
        for team in (0, 1):
            if (period, team) not in out:
                out[(period, team)] = -out.get((other, team), -1)
    return out


# --------------------------------------------------------------------------------------------------------------------
# Kinematics
# --------------------------------------------------------------------------------------------------------------------


def savgol_coefficients(window: int, order: int, deriv: int, dt: float) -> np.ndarray:
    """Savitzky-Golay filter weights for the ``deriv``-th derivative at the window centre (NumPy only)."""
    half = window // 2
    t = np.arange(-half, half + 1, dtype=float)
    basis = np.vander(t, order + 1, increasing=True)
    pinv = np.linalg.pinv(basis)
    fact = float(np.prod(np.arange(1, deriv + 1))) if deriv else 1.0
    return pinv[deriv] * fact / dt**deriv


def _filter(x: np.ndarray, coef: np.ndarray) -> np.ndarray:
    """Valid-mode correlation of each column of ``x`` with ``coef``; NaN where the window holds a NaN."""
    w = len(coef)
    if len(x) < w:
        return np.empty((0,) + x.shape[1:])
    windows = np.lib.stride_tricks.sliding_window_view(x, w, axis=0)
    return windows @ coef


@dataclass(frozen=True)
class Kinematics:
    """Per player: top speed, maximum acceleration, maximum deceleration (m/s, m/s^2)."""

    top_speed: float
    max_acc: float
    max_dec: float
    minutes: float


def smoothed_series(
    track: Tracking, window_s: float = 0.4, min_minutes: float = 20, max_step_speed: float = 12.5
) -> dict[str, tuple[list[np.ndarray], list[np.ndarray], float]]:
    """Per player with at least ``min_minutes`` of tracked play: his smoothed speed and acceleration series (one array
    per continuous run inside one period) and his tracked minutes.

    Speed and its time derivative come from a Savitzky-Golay filter (order 2) over ``window_s`` on each continuous
    run of positions. A frame-to-frame step faster than ``max_step_speed`` (a tracking jump) cuts the run, so no
    filter window spans one.
    """
    fps = track.fps
    w = int(round(window_s * fps)) | 1
    d1 = savgol_coefficients(w, 2, 1, 1 / fps)
    out = {}
    for j, pid in enumerate(track.player_ids):
        if track.team[j] < 0:
            continue
        xy = track.pos[:, j].astype(float)
        ok = np.isfinite(xy).all(axis=1) & (track.period > 0)
        if ok.sum() / fps / 60 < min_minutes:
            continue
        step = np.linalg.norm(np.diff(xy, axis=0), axis=1) * fps
        jump = np.concatenate([[False], np.nan_to_num(step, nan=0.0) > max_step_speed])
        ok &= ~jump
        speeds, accs = [], []
        breaks = np.flatnonzero(np.diff(ok.astype(int)) | np.diff(track.period.astype(int)))
        starts = np.concatenate([[0], breaks + 1])
        ends = np.concatenate([breaks + 1, [len(xy)]])
        for s, e in zip(starts, ends, strict=True):
            if not ok[s] or e - s < 3 * w:
                continue
            vel = _filter(xy[s:e], d1)
            speed = np.linalg.norm(vel, axis=1)
            speeds.append(speed)
            accs.append(_filter(speed[:, None], d1)[:, 0])
        if speeds:
            out[str(pid)] = (speeds, accs, float(ok.sum() / fps / 60))
    return out


def player_kinematics(
    track: Tracking,
    window_s: float = 0.4,
    peak_window_s: float = 1.0,
    quantile: float = 99.9,
    min_minutes: float = 20,
    max_step_speed: float = 12.5,
) -> dict[str, Kinematics]:
    """Per player, the ``quantile`` percentile of his per-second peaks of smoothed speed, acceleration, deceleration
    (``smoothed_series``). A diagnostic of individual players: labels and fits use ``population_kinematics``.

    The 99.9th percentile of per-second peaks is a value a player reaches in about 5 seconds of a full match: near
    his limit, but not a single tracking spike. A low percentile measures jogging instead (the 95th gives a median
    top speed of 5.1 m/s on IDSSE).
    """
    peak = int(round(peak_window_s * track.fps))

    def peaks(series: list[np.ndarray], sign: float) -> np.ndarray:
        got = [(sign * x[: len(x) // peak * peak]).reshape(-1, peak).max(axis=1) for x in series if len(x) >= peak]
        return np.concatenate(got) if got else np.zeros(1)

    return {
        pid: Kinematics(
            top_speed=float(np.percentile(peaks(speeds, 1.0), quantile)),
            max_acc=float(np.percentile(peaks(accs, 1.0), quantile)),
            max_dec=float(np.percentile(peaks(accs, -1.0), quantile)),
            minutes=minutes,
        )
        for pid, (speeds, accs, minutes) in smoothed_series(track, window_s, min_minutes, max_step_speed).items()
    }


POPULATION_PERCENTILE = 95.0


def smoothed_maxima(track: Tracking) -> list[tuple[float, float, float]]:
    """Per player of one match: the maximum of his smoothed speed, acceleration and deceleration series."""
    return [
        (
            float(max(x.max() for x in speeds)),
            float(max(x.max() for x in accs)),
            float(max((-x).max() for x in accs)),
        )
        for speeds, accs, _ in smoothed_series(track).values()
    ]


def population_kinematics(matches=IDSSE_MATCHES) -> tuple[Kinematics, int]:
    """The IDSSE population player limits (PRD §4 "Player kinematics"): top speed, maximum acceleration, maximum
    deceleration, each the 95th percentile across players of each player's smoothed maximum.

    The PRD reads "95th percentile of smoothed values"; read here as: per player-match, the maximum of his smoothed
    (``smoothed_series``) speed, acceleration and deceleration series; then the 95th percentile of those maxima across
    all player-matches of the 7 IDSSE matches. The answer key and every fit give every player these values. Returns
    the limits and the number of player-matches behind them.
    """
    rows = np.array([row for m in matches for row in smoothed_maxima(idsse_tracking(m))])
    top, acc, dec = (float(np.percentile(rows[:, j], POPULATION_PERCENTILE)) for j in range(3))
    return Kinematics(top, acc, dec, minutes=float("nan")), len(rows)


def _sha256(path: Path) -> str:
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fit_player_limits(path: Path | None = None) -> dict:
    """Measure ``population_kinematics`` on the 7 IDSSE matches and write it with its provenance to
    ``halo_sport/fitted/player_limits.json``, which ``kscev.EngineConstants`` reads for every player."""
    from halo_sport.kscev import PLAYER_LIMITS

    limits, n = population_kinematics()
    here = Path(__file__).parent
    fitted = {
        "top_speed": round(limits.top_speed, 4),
        "max_acc": round(limits.max_acc, 4),
        "max_dec": round(limits.max_dec, 4),
        "reading": "95th percentile across players of each player's smoothed maximum (per player-match, the maximum "
        "of the 0.4 s Savitzky-Golay speed, acceleration and deceleration series; then the 95th percentile of those "
        "maxima across player-matches)",
        "matches": list(IDSSE_MATCHES),
        "player_matches": n,
        "sha256": {
            "inputs": {f"idsse_{m}.npz": _sha256(CACHE / f"idsse_{m}.npz") for m in IDSSE_MATCHES},
            "code": {"tracking_data.py": _sha256(here / "tracking_data.py")},
        },
    }
    Path(path or PLAYER_LIMITS).write_text(json.dumps(fitted, indent=1) + "\n")
    return fitted


# --------------------------------------------------------------------------------------------------------------------
# Scenes
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SceneMap:
    """A scene plus the player columns of its attackers and defenders, in scene order."""

    scene: Scene
    att_cols: np.ndarray
    def_cols: np.ndarray


def scene_at(
    track: Tracking,
    frame: int,
    passer: int,
    attack_sign: int,
    consts: EngineConstants | None = None,
    kinematics: dict[str, tuple[float, float, float]] | None = None,
) -> SceneMap:
    """The engine scene at ``frame``: the passer's team attacks towards ``x = 105``.

    ``kinematics`` maps a position group (or a player ID) to ``(top_speed, max_acc, max_dec)``; others keep
    ``consts``.
    """
    consts = consts or EngineConstants()
    here = track.present(frame)
    xy, v = turned(track, frame, attack_sign)
    # A passer on or over the line (a throw-in, or tracking error) plays the ball from just inside the pitch.
    xy[passer] = np.clip(xy[passer], AIM_MARGIN, [PITCH_X - AIM_MARGIN, PITCH_Y - AIM_MARGIN])
    own = track.team == track.team[passer]
    att_cols = np.flatnonzero(here & own)
    def_cols = np.flatnonzero(here & ~own & (track.team >= 0))

    def build(cols: np.ndarray) -> Team:
        gk = np.flatnonzero(track.is_gk[cols])
        team = Team.build(xy[cols], v[cols], gk=int(gk[0]) if len(gk) else None, consts=consts)
        if kinematics:
            for i, c in enumerate(cols):
                k = kinematics.get(str(track.player_ids[c])) or kinematics.get(str(track.group[c]))
                if k is not None:
                    team.top_speed[i], team.max_acc[i], team.max_dec[i] = k
        return team

    if not here[passer]:
        raise ValueError(
            f"player column {passer} has no finite position and velocity at frame {frame}: the passer is off the pitch"
        )
    attackers, defenders = build(att_cols), build(def_cols)
    return SceneMap(Scene(attackers, defenders, int(np.flatnonzero(att_cols == passer)[0])), att_cols, def_cols)


if __name__ == "__main__":
    print(json.dumps(fit_player_limits(), indent=1))
