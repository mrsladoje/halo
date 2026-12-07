"""Kicks and contacts from the ball track (PRD §6.1, Training and Contact physics), plus the IDSSE event clock.

A **contact** is a change of the ball's horizontal velocity over ``CONTACT_JUMP`` (3 m/s) across ``CONTACT_WINDOW``
(0.08 s) with a player within ``CONTACT_RADIUS`` (1.5 m) of the ball. A **kick** is a contact whose ball speed rises by
over ``CONTACT_JUMP``. Only the horizontal velocity counts: a bounce flips the vertical velocity with no player
involved. At 10 Hz (SkillCorner) the shortest window is one frame, 0.1 s.

API: ``detect(track, alive=None) -> list[BallEvent]``; ``idsse_events(match, track)`` reads the IDSSE event file onto
tracking rows; ``match_labels`` pairs labelled events with detections within ``±window`` seconds.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from halo_sport import tracking_data as td

CONTACT_JUMP = 3.0
CONTACT_WINDOW = 0.08
CONTACT_RADIUS = 1.5
# Velocity changes closer together than this belong to one touch; the largest one marks it.
MERGE_S = 0.2
LABEL_WINDOW = 2.0
CONTACT_LABELS = ("BlockedShot", "SavedShot", "ShotWoodWork", "TacklingGame")


@dataclass(frozen=True)
class BallEvent:
    """One touch: tracking row, ``"kick"`` or ``"contact"``, the nearest player's column, and ball speeds (m/s)."""

    frame: int
    kind: str
    player: int
    distance: float
    speed_in: float
    speed_out: float


def window_frames(fps: float) -> int:
    return max(1, round(CONTACT_WINDOW * fps))


def ball_velocities(track: td.Tracking, alive: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Horizontal ball velocity into and out of every row ``(frames, 2)`` over one window; NaN unless the ball is
    tracked and alive on every row of the window, in one period."""
    w = window_frames(track.fps)
    xy = track.ball[:, :2].astype(float)
    ok = ~np.isnan(xy[:, 0]) & (track.period > 0)
    if alive is not None:
        ok &= alive
    xy = np.where(ok[:, None], xy, np.nan)
    whole = ok.copy()
    for k in range(1, w + 1):
        whole[k:] &= ok[:-k] & (track.period[k:] == track.period[:-k])
        whole[:k] = False
    v_in = np.full_like(xy, np.nan)
    v_in[w:] = (xy[w:] - xy[:-w]) * track.fps / w
    v_in[~whole] = np.nan
    v_out = np.full_like(xy, np.nan)
    v_out[:-w] = v_in[w:]
    return v_in, v_out


def detect(track: td.Tracking, alive: np.ndarray | None = None) -> list[BallEvent]:
    """Every kick and contact in the match, in time order. ``alive`` masks rows where the ball is in play."""
    v_in, v_out = ball_velocities(track, alive)
    jump = np.linalg.norm(v_out - v_in, axis=1)
    cand = np.flatnonzero(np.nan_to_num(jump, nan=0.0) > CONTACT_JUMP)
    # Nearness is tested on every candidate before the peak choice, so a run whose largest jump has no player near
    # still yields its touch.
    ball = track.ball[cand, :2].astype(float)
    dist = np.hypot(*(track.pos[cand].astype(float) - ball[:, None]).transpose(2, 0, 1))
    dist[:, track.team < 0] = np.inf
    dist = np.nan_to_num(dist, nan=np.inf)
    keep = dist.min(axis=1, initial=np.inf) <= CONTACT_RADIUS
    cand, dist = cand[keep], dist[keep]
    if len(cand) == 0:
        return []
    merge = max(1, round(MERGE_S * track.fps))
    runs = np.split(np.arange(len(cand)), np.flatnonzero(np.diff(cand) > merge) + 1)
    rows = np.array([run[np.argmax(jump[cand[run]])] for run in runs])
    peaks, dist = cand[rows], dist[rows]
    who = np.argmin(dist, axis=1)
    near = dist[np.arange(len(peaks)), who]
    s_in = np.linalg.norm(v_in[peaks], axis=1)
    s_out = np.linalg.norm(v_out[peaks], axis=1)
    out = []
    for f, j, d, a, b in zip(peaks, who, near, s_in, s_out, strict=True):
        if d <= CONTACT_RADIUS:
            kind = "kick" if b - a > CONTACT_JUMP else "contact"
            out.append(BallEvent(int(f), kind, int(j), float(d), float(a), float(b)))
    return out


@dataclass(frozen=True)
class BallContact:
    """A contact on the ball track: the frame, the nearest player column, the ball position, and the ball velocity
    before and after (m/s, 3D)."""

    frame: int
    player: int
    ball: np.ndarray
    v_in: np.ndarray
    v_out: np.ndarray


def detect_contacts(track, frames=None) -> list[BallContact]:
    """Contacts with their 3D ball velocity in and out, for the contact fit (``detect`` gives the touch times): a ball
    velocity change over 3 m/s within 0.08 s with a player within 1.5 m (a deflection can turn the ball without
    slowing it).

    Velocities are mean differences over 0.12 s before the first and after the last frame of the jump, on a window
    tracked on every row in one period. Each run of consecutive frames over the jump is one contact: the frames within
    1 % of its largest jump mark it, and ``frame`` (where the ball and the nearest player are read) is their centre
    plus half the jump. A run counts only with an independent incoming flight: its incoming window starts after the
    previous run's jump, so the end of a kick is never a touch. ``frames`` limits the contacts reported to those rows;
    the search starts earlier, so a kick just before them is seen as the kick it is.
    """
    ball = np.asarray(track.ball, float)
    fps = track.fps
    step = max(1, round(CONTACT_WINDOW * fps))
    span = max(1, round(0.12 * fps))
    vel = np.full_like(ball, np.nan)
    vel[1:] = (ball[1:] - ball[:-1]) * fps
    same = np.r_[False, track.period[1:] == track.period[:-1]]
    vel[~same] = np.nan
    lo, hi = span + 1, len(ball) - step - span - 1
    wanted = None
    if frames is not None:
        wanted = np.asarray(frames, int)
        if len(wanted) == 0:
            return []
        lo, hi = max(lo, int(wanted.min()) - 2 * (step + span)), min(hi, int(wanted.max()) + step + span + 1)
    f = np.arange(lo, hi)
    if len(f) == 0:
        return []
    window = f[:, None] + np.arange(-span + 1, step + span + 1)
    tracked = ~np.isnan(vel[window]).any(axis=(1, 2))
    v_in = vel[window[:, :span]].mean(axis=1)
    v_out = vel[window[:, -span:]].mean(axis=1)
    jump = np.where(tracked, np.linalg.norm(np.nan_to_num(v_out - v_in), axis=1), 0.0)
    over = np.flatnonzero(jump >= CONTACT_JUMP)
    out: list[BallContact] = []
    jump_end = -(10**9)
    for run in np.split(over, np.flatnonzero(np.diff(over) > 1) + 1) if len(over) else []:
        independent = f[run[0]] - span >= jump_end
        jump_end = int(f[run[-1]]) + step
        if not independent:
            continue
        plateau = run[jump[run] >= 0.99 * jump[run].max()]
        centre = float(f[plateau].mean())
        frame = int(round(centre + step / 2))
        if wanted is not None and not np.isin(frame, wanted):
            continue
        k = plateau[np.argmin(np.abs(f[plateau] - centre))]
        d = np.linalg.norm(track.pos[frame] - ball[frame, :2], axis=1)
        d[track.team < 0] = np.nan
        if not np.isfinite(d).any() or np.nanmin(d) > CONTACT_RADIUS:
            continue
        out.append(BallContact(frame, int(np.nanargmin(d)), ball[frame].copy(), v_in[k], v_out[k]))
    return out


# --------------------------------------------------------------------------------------------------------------------
# IDSSE clock and events
# --------------------------------------------------------------------------------------------------------------------

_FRAME = re.compile(r'<Frame N="(\d+)" T="([^"]+)"[^>]*?BallPossession="(\d)" BallStatus="(\d)"')


@dataclass(frozen=True)
class IdsseClock:
    """Tracking row of each half's first frame and its UTC time; per-row ball status (in play) and possession (1 home,
    2 away, 0 unknown)."""

    half_row: dict[int, int]
    half_time: dict[int, float]
    alive: np.ndarray
    possession: np.ndarray

    def row(self, epoch: float, half: int) -> int:
        return self.half_row[half] + int(round((epoch - self.half_time[half]) * 25.0))


def _epoch(stamp: str) -> float:
    return datetime.fromisoformat(stamp).timestamp()


def idsse_clock(match: str, track: td.Tracking) -> IdsseClock:
    """Read from the raw position XML once (the ball frames only), then from an ``.npz`` cache."""
    cached = td.CACHE / f"idsse_{match}_clock.npz"
    if not cached.exists():
        n, alive, poss = [], [], []
        starts: dict[int, tuple[int, float]] = {}
        half, in_ball = 0, False
        with td._idsse_file("04_03", match).open() as f:
            for line in f:
                if line.startswith("<FrameSet"):
                    in_ball = 'TeamId="BALL"' in line
                    half = 1 if 'GameSection="firstHalf"' in line else 2
                    continue
                if not in_ball:
                    continue
                m = _FRAME.match(line)
                if m:
                    k = int(m.group(1))
                    starts.setdefault(half, (k, _epoch(m.group(2))))
                    n.append(k)
                    poss.append(int(m.group(3)))
                    alive.append(int(m.group(4)))
        np.savez_compressed(
            cached,
            n=np.array(n),
            alive=np.array(alive, np.int8),
            poss=np.array(poss, np.int8),
            half_n=np.array([starts[1][0], starts[2][0]]),
            half_t=np.array([starts[1][1], starts[2][1]]),
        )
    with np.load(cached) as z:
        n, alive_v, poss_v, half_n, half_t = z["n"], z["alive"], z["poss"], z["half_n"], z["half_t"]
    first = int(half_n[0])
    rows = n - first
    alive = np.zeros(len(track.period), bool)
    possession = np.zeros(len(track.period), np.int8)
    alive[rows] = alive_v == 1
    possession[rows] = poss_v
    second = int(np.flatnonzero(track.period == 2)[0])
    assert second == int(half_n[1]) - first, "IDSSE clock rows do not line up with the cached tracking"
    return IdsseClock({1: 0, 2: second}, {1: float(half_t[0]), 2: float(half_t[1])}, alive, possession)


@dataclass(frozen=True)
class IdsseEvent:
    """One IDSSE event on the tracking clock. ``tags`` lists the element names inside it (outer first); ``attrs``
    merges their attributes; ``team`` is 0 home, 1 away, -1 none."""

    row: int
    half: int
    tags: tuple[str, ...]
    attrs: dict
    team: int


def idsse_events(match: str, track: td.Tracking, clock: IdsseClock) -> list[IdsseEvent]:
    """Every event of the IDSSE event file, mapped to tracking rows by its time stamp, in time order."""
    info = ET.parse(td._idsse_file("02_01", match)).getroot()
    home = info.find(".//General").get("HomeTeamId")
    out = []
    for ev in ET.parse(td._idsse_file("03_02", match)).getroot().iter("Event"):
        tags, attrs = [], {}
        for el in ev.iter():
            if el is ev:
                continue
            tags.append(el.tag)
            for k, v in el.attrib.items():
                attrs.setdefault(k, v)
        epoch = _epoch(ev.get("EventTime"))
        half = 2 if epoch >= clock.half_time[2] - 60 else 1
        team_id = attrs.get("Team") or attrs.get("WinnerTeam")
        team = -1 if team_id is None else 0 if team_id == home else 1
        row = clock.row(epoch, half)
        if 0 <= row < len(track.period):
            out.append(IdsseEvent(row, half, tuple(tags), attrs, team))
    out.sort(key=lambda e: e.row)
    return out


def column_of(track: td.Tracking) -> dict[str, int]:
    return {str(p): i for i, p in enumerate(track.player_ids)}


# --------------------------------------------------------------------------------------------------------------------
# Matching labels to detections
# --------------------------------------------------------------------------------------------------------------------


def nearest_event(frames: np.ndarray, row: int, max_rows: int) -> int | None:
    """Index into the sorted ``frames`` of the one nearest to ``row`` within ``max_rows``; ``None`` if none."""
    if len(frames) == 0:
        return None
    i = int(np.searchsorted(frames, row))
    near = [j for j in (i - 1, i) if 0 <= j < len(frames) and abs(int(frames[j]) - row) <= max_rows]
    return min(near, key=lambda j: abs(int(frames[j]) - row)) if near else None


def match_labels(
    detections: list[BallEvent], label_rows: np.ndarray, fps: float, window: float = LABEL_WINDOW
) -> np.ndarray:
    """Per label row: the signed offset in seconds (detection minus label) to the nearest detection within
    ``±window``, NaN where none lies inside."""
    frames = np.array([d.frame for d in detections], int)
    out = np.full(len(label_rows), np.nan)
    for i, row in enumerate(label_rows):
        j = nearest_event(frames, int(row), round(window * fps))
        if j is not None:
            out[i] = (frames[j] - int(row)) / fps
    return out


# --------------------------------------------------------------------------------------------------------------------
# Report: python -m halo_sport.ball_events [--out FILE]
# --------------------------------------------------------------------------------------------------------------------

# Labels are also matched after this shift, so the report shows how often a detection falls in the window by chance.
NULL_SHIFT_S = 37.0


def _offsets(detections: list[BallEvent], rows: np.ndarray, fps: float) -> dict:
    off = match_labels(detections, rows, fps)
    null = match_labels(detections, rows + round(NULL_SHIFT_S * fps), fps)
    hit = off[np.isfinite(off)]
    return {
        "labels": int(len(rows)),
        "matched": int(len(hit)),
        "matched_by_chance": int(np.isfinite(null).sum()),
        "offset_median_s": float(np.median(hit)) if len(hit) else None,
        "offset_iqr_s": [float(x) for x in np.percentile(hit, [25, 75])] if len(hit) else None,
    }


def _skillcorner_rows(match_id: str) -> dict[str, np.ndarray]:
    with (td._sc_dir(match_id) / f"{match_id}_dynamic_events.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["event_type"] == "player_possession"]
    return {
        "pass_release": np.array([int(r["frame_end"]) for r in rows if r["end_type"] == "pass"]),
        "pass_reception": np.array([int(r["frame_start"]) for r in rows if r["start_type"] == "pass_reception"]),
        "pass_interception": np.array([int(r["frame_start"]) for r in rows if r["start_type"] == "pass_interception"]),
    }


def report() -> dict:
    """Detection counts per calibration match, and the offset of each labelled event to its nearest detection."""
    out = {}
    for match in td.IDSSE_MATCHES:
        track = td.idsse_tracking(match)
        clock = idsse_clock(match, track)
        found = detect(track, clock.alive)
        events = idsse_events(match, track, clock)
        labels = {tag: np.array([e.row for e in events if tag in e.tags], int) for tag in CONTACT_LABELS}
        labels["Play"] = np.array([e.row for e in events if "Play" in e.tags], int)
        out[f"idsse:{match}"] = {
            "kicks": sum(e.kind == "kick" for e in found),
            "contacts": sum(e.kind == "contact" for e in found),
            "minutes_in_play": float(clock.alive.sum() / track.fps / 60),
            "labels": {tag: _offsets(found, rows, track.fps) for tag, rows in labels.items()},
        }
    for match in td.SC_CALIBRATION:
        track = td.skillcorner_tracking(match)
        found = detect(track)
        out[f"skillcorner:{match}"] = {
            "kicks": sum(e.kind == "kick" for e in found),
            "contacts": sum(e.kind == "contact" for e in found),
            "ball_missing_share": float(np.isnan(track.ball[track.period > 0, 0]).mean()),
            "labels": {k: _offsets(found, rows, track.fps) for k, rows in _skillcorner_rows(match).items()},
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Kick and contact detection report on the calibration matches.")
    ap.add_argument("--out", type=Path, default=td.CACHE / "oracle" / "ball_events.json")
    path = ap.parse_args().out
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report(), indent=1))


if __name__ == "__main__":
    main()
