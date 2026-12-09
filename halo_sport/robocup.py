"""M8 RoboCup Small Size League (SSL) zero-shot transfer benchmark (PRD §6.5 "Robot soccer set").

Pure Python stdlib + NumPy, reusing ``halo_sport.kscev`` reach-time and logistic primitives unchanged (zero edits to
``kscev.py``). Zero rows of this module ever enter training; generated datasets live only under ``data/eval/m8/``.

Official RoboCup SSL Rulebook verification (https://robocup-ssl.github.io/ssl-rules):
- Section 2.1.1 / 2.1.3 (Field & Defense Areas):
  * Division A playing field: 12.0 x 9.0 m (11 vs 11, Section 3.1); goal width 1.80 m, crossbar height 0.16 m;
    defense areas 3.60 m wide x 1.80 m deep centered on each goal line.
  * Division B playing field: 9.0 x 6.0 m (6 vs 6, Section 3.1); goal width 1.00 m; defense areas 2.00 x 1.00 m.
- Section 3.2 (Robot Dimensions): max robot diameter 0.18 m, max height 0.15 m.
- Section 8.1.6 (Ball Speed): "A robot must not accelerate the ball faster than 6.5 meters per second in 3D space."
  Both flat (``ground``) and lofted (``chip``) kicks are permitted up to 6.5 m/s; chip kicks loft the orange golf
  ball over field robots (height > 0.16 m).
- Section 8.2.2 / 8.2.3 (Defense Area Rules): only the defending goalkeeper may enter/touch the ball inside its own
  defense area. Accordingly, the generator never offers pass aim points inside either defense area, and the engine
  never lets a non-goalkeeper defender intercept inside either defense area.
- Offside: RoboCup SSL has NO offside rule (omitted from the SSL rulebook). Sport line:
  ``Sport: robot soccer (RoboCup Small Size League, no offside)``.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import struct
import sys
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from functools import cache
from pathlib import Path

import numpy as np

from halo_sport import kscev
from halo_sport.causal_tags import CLEAR_MARGIN, OPEN_CONTROL, format_dt
from halo_sport.nonsport import (
    MIN_EV_GAP,
    cv_depth3_tree_probe,
    ev_gap_share,
    git_commit_hash,
    prompt_leaks,
    sha256_file,
)
from halo_sport.reward import (
    SYSTEM_PROMPT,
    OptionTruth,
    audit_fields,
    best_index,
    choice_reward,
    engine_answer,
    engine_answer_is_exact,
    printed_estimate,
    score,
)
from halo_sport.shortcut_rules import option_skill

# ---------------------------------------------------------------------------------------------------------------------
# Official RoboCup SSL Division A constants (Rulebook Sections 2.1, 3.1, 3.2, 8.1.6, 8.2.2)
# ---------------------------------------------------------------------------------------------------------------------

SPORT_LINE = "Sport: robot soccer (RoboCup Small Size League, no offside)"
FIELD_X = 12.0  # m, Division A playing length (Section 2.1.1)
FIELD_Y = 9.0  # m, Division A playing width (Section 2.1.1)
GOAL_Y = FIELD_Y / 2.0  # 4.5 m
GOAL_HALF_WIDTH = 0.90  # m, Division A 1.8 m goal mouth (Section 2.1.3)
DEF_AREA_DEPTH = 1.80  # m, Division A defense area depth (Section 2.1.3)
DEF_AREA_HALF_W = 1.80  # m, Division A 3.6 m defense area width (Section 2.1.3)
ROBOT_RADIUS = 0.09  # m, max diameter 0.18 m (Section 3.2)
MAX_KICK_SPEED = 6.5  # m/s, 3D ball speed cap (Section 8.1.6)

# Orange golf ball physical properties (SSL official ball: standard 42.7 mm golf ball, 45.9 g)
GOLF_MASS = 0.0459  # kg
GOLF_RADIUS = 0.02135  # m
GOLF_AREA = math.pi * GOLF_RADIUS**2
GOLF_CD = 0.28
GOLF_BOUNCE_RESTITUTION = 0.55
GOLF_BOUNCE_KEEP = 0.75

# SSL binary log header & message types (RoboCup-SSL/ssl-logtools & ssl-go-tools)
SSL_LOG_MAGIC = b"SSL_LOG_FILE"
MSG_VISION_2014 = 4
MSG_REFBOX_2013 = 3
MSG_TRACKER_2020 = 5
LIVE_REF_COMMANDS = frozenset({2, 3, 8, 9, 10, 11})  # NORMAL_START, FORCE_START, DIRECT/INDIRECT FREE kicks
SSL_TRAP_MARGIN = 0.25  # matches football generate_dataset.TRAP_MARGIN (Opus §3.4 Critical 2 & D5)
SSL_CONTACT_RADIUS = 0.13  # m: robot 0.09 m + golf ball 0.021 m + ~0.02 m tracker tolerance (Opus §3.4 Critical 1)
SSL_HOLDER_MAX_DIST = 0.16  # m: clean ball holder distance (Opus §3.4 High 5)
SSL_HOLDER_MIN_OPP_DIST = 0.35  # m: no opponent contesting the holder (Opus §3.4 High 5)
SSL_HOLDER_MAX_BALL_SPEED = 1.0  # m/s: true possession, not mid-flight (Opus §3.4 High 5)
SSL_SET_PIECE_MOVE_M = 0.10  # m: ball must move >= 0.10 m after command change before live (Opus §3.4 High 4)


@dataclass(frozen=True)
class SSLConstants:
    """Robot kinematics and golf-ball flight constants (measured from official SSL match logs where available)."""

    field_x: float = FIELD_X
    field_y: float = FIELD_Y
    max_kick_speed: float = MAX_KICK_SPEED  # Section 8.1.6
    # Kinematics defaults (overridden by measure_log_kinematics on real logs)
    top_speed: float = 3.0  # m/s (measured p99 from Div-A logs)
    max_acc: float = 4.5  # m/s^2 (measured from Div-A logs)
    max_dec: float = 5.5  # m/s^2 (measured from Div-A logs)
    speed_clamp: float = 4.5  # m/s
    reaction: float = 0.10  # s vision + wireless + planner latency (measured from logs)
    recv_reaction: float = 0.0  # s same-team AI planner coordinates receiver simultaneously (ASSUMPTION)
    def_reach: float = 0.11  # m robot radius 0.09 m + golf ball radius 0.021 m (Section 3.2)
    recv_reach: float = 0.13  # m robot radius 0.09 m + ball 0.021 m + dribbler capture margin (Section 3.2)
    playable_height: float = 0.16  # m robot max height 0.15 m + ball tolerance (Section 3.2)
    timing_scale: float = 0.08  # s logistic timing scale on 12 x 9 m field (calibrated on train logs)
    mu_roll: float = 0.045  # golf ball rolling friction on SSL carpet (measured from logs)
    spread_base: float = 0.05  # m kicker aim spread (ASSUMPTION)
    spread_per_metre: float = 0.020  # m/m distance growth (ASSUMPTION)
    ground_control: float = 0.94  # active dribbler capture base rate (calibrated on train logs)
    chip_control: float = 0.84  # lofted chip capture base rate (ASSUMPTION)
    # Shot parameters
    block_reach: float = 0.14  # m robot effective intercept radius (0.09 m body + 0.05 m margin)
    block_reaction: float = 0.08  # s
    block_lunge_speed: float = 2.8  # m/s
    block_timing_scale: float = 0.08  # s
    keeper_reaction: float = 0.08  # s
    keeper_reach: float = 0.14  # m robot radius + margin
    keeper_timing_scale: float = 0.07  # s
    # Value/cost scaling (same structure as kscev.py, scaled to 12 x 9 m)
    beta_v: float = 0.25
    beta_c: float = 0.25
    value_cap: float = 95.0
    z_v: float = 1.35
    z_c: float = 1.35
    goal_side_margin: float = 0.70  # m
    pc_disc_radius: float = 0.90  # m
    recover_window: float = 1.5  # s
    threat_x: float = 8.0  # m (2/3 of 12 m field, matching football 70/105 m)

    def to_engine_constants(self) -> kscev.EngineConstants:
        """Map SSL constants into ``kscev.EngineConstants`` for unchanged ``kscev`` calls."""
        return kscev.EngineConstants(
            reaction=self.reaction,
            top_speed=self.top_speed,
            max_acc=self.max_acc,
            max_dec=self.max_dec,
            speed_clamp=self.speed_clamp,
            playable_height=self.playable_height,
            keeper_playable_height=self.playable_height,
            offside_tolerance=0.0,
            timing_scale=self.timing_scale,
            mu_roll=self.mu_roll,
            control_speed_free=6.5,
            control_speed_loss=0.04,
            control_height_free=0.08,
            control_height_loss=0.10,
            control_bounce_factor=0.90,
            control_runner_free=2.8,
            control_runner_loss=0.02,
            control_floor=0.45,
            pass_p_map=(1.0, 1.0, 0.0),
        )


# ---------------------------------------------------------------------------------------------------------------------
# Pure-Python Protobuf Wire Decoder & Official SSL Log Parser (stdlib only)
# ---------------------------------------------------------------------------------------------------------------------


def decode_proto_fields(buf: bytes) -> list[tuple[int, int, int | float | bytes]]:
    """Decode top-level protobuf wire fields ``(field_number, wire_type, value)`` with zero dependencies."""
    i = 0
    n = len(buf)
    out: list[tuple[int, int, int | float | bytes]] = []
    while i < n:
        tag = 0
        shift = 0
        while i < n:
            b = buf[i]
            i += 1
            tag |= (b & 0x7F) << shift
            if not (b & 0x80):
                break
            shift += 7
        fn, wt = tag >> 3, tag & 7
        if wt == 0:
            val = 0
            shift = 0
            while i < n:
                b = buf[i]
                i += 1
                val |= (b & 0x7F) << shift
                if not (b & 0x80):
                    break
                shift += 7
            out.append((fn, wt, val))
        elif wt == 1:
            if i + 8 > n:
                break
            out.append((fn, wt, struct.unpack("<d", buf[i : i + 8])[0]))
            i += 8
        elif wt == 2:
            ln = 0
            shift = 0
            while i < n:
                b = buf[i]
                i += 1
                ln |= (b & 0x7F) << shift
                if not (b & 0x80):
                    break
                shift += 7
            if i + ln > n:
                break
            out.append((fn, wt, buf[i : i + ln]))
            i += ln
        elif wt == 5:
            if i + 4 > n:
                break
            out.append((fn, wt, struct.unpack("<f", buf[i : i + 4])[0]))
            i += 4
        else:
            break
    return out


def _proto_varint(fn: int, val: int) -> bytes:
    """Encode one protobuf varint field (used by tests to build synthetic SSL logs)."""
    out = bytearray()
    for x in ((fn << 3) | 0, val):
        while x > 0x7F:
            out.append((x & 0x7F) | 0x80)
            x >>= 7
        out.append(x & 0x7F)
    return bytes(out)


def _proto_float(fn: int, val: float) -> bytes:
    tag = (fn << 3) | 5
    out = bytearray()
    while tag > 0x7F:
        out.append((tag & 0x7F) | 0x80)
        tag >>= 7
    out.append(tag)
    out.extend(struct.pack("<f", val))
    return bytes(out)


def _proto_double(fn: int, val: float) -> bytes:
    tag = (fn << 3) | 1
    out = bytearray()
    while tag > 0x7F:
        out.append((tag & 0x7F) | 0x80)
        tag >>= 7
    out.append(tag)
    out.extend(struct.pack("<d", val))
    return bytes(out)


def _proto_bytes(fn: int, payload: bytes) -> bytes:
    out = bytearray()
    tag = (fn << 3) | 2
    for x in (tag, len(payload)):
        while x > 0x7F:
            out.append((x & 0x7F) | 0x80)
            x >>= 7
        out.append(x)
    out.extend(payload)
    return bytes(out)


def encode_ssl_log_messages(messages: Sequence[tuple[int, int, bytes]]) -> bytes:
    """Serialize ``(timestamp_ns, msg_type, payload)`` records into official ``SSL_LOG_FILE`` v1 format."""
    chunks = [SSL_LOG_MAGIC, struct.pack(">i", 1)]
    for ts_ns, mtype, payload in messages:
        chunks.append(struct.pack(">qii", ts_ns, mtype, len(payload)))
        chunks.append(payload)
    return b"".join(chunks)


def encode_tracker_frame(
    frame_num: int,
    timestamp_s: float,
    ball: tuple[float, float, float, float, float, float] | None,
    robots: Sequence[tuple[int, int, float, float, float, float]],
) -> bytes:
    """Encode a minimal ``TrackerWrapperPacket`` (msg_type 5) for unit testing the binary parser."""
    parts = [_proto_varint(1, frame_num), _proto_double(2, timestamp_s)]
    if ball is not None:
        bpos = _proto_float(1, ball[0]) + _proto_float(2, ball[1]) + _proto_float(3, ball[2])
        bvel = _proto_float(1, ball[3]) + _proto_float(2, ball[4]) + _proto_float(3, ball[5])
        parts.append(_proto_bytes(3, _proto_bytes(1, bpos) + _proto_bytes(2, bvel)))
    for team, rid, x, y, vx, vy in robots:
        rid_b = _proto_varint(1, rid) + _proto_varint(2, team)
        rpos = _proto_float(1, x) + _proto_float(2, y)
        rvel = _proto_float(1, vx) + _proto_float(2, vy)
        parts.append(_proto_bytes(4, _proto_bytes(1, rid_b) + _proto_bytes(2, rpos) + _proto_bytes(4, rvel)))
    tracked_frame = b"".join(parts)
    return _proto_bytes(2, b"TEST") + _proto_bytes(3, tracked_frame)


def encode_referee_packet(command: int, blue_pos_half: int, yellow_gk: int, blue_gk: int) -> bytes:
    """Encode a minimal ``Referee`` packet (msg_type 3) for unit testing the binary parser."""
    yellow_info = _proto_bytes(1, b"Yellow") + _proto_varint(8, yellow_gk)
    blue_info = _proto_bytes(1, b"Blue") + _proto_varint(8, blue_gk)
    return (
        _proto_varint(4, command)
        + _proto_bytes(7, yellow_info)
        + _proto_bytes(8, blue_info)
        + _proto_varint(10, blue_pos_half)
    )


@dataclass(frozen=True)
class SSLRobotState:
    """One tracked robot in SSL centered field coordinates (metres, m/s)."""

    team: int  # 1=yellow, 2=blue
    robot_id: int
    x: float
    y: float
    vx: float
    vy: float


@dataclass(frozen=True)
class SSLFrame:
    """One synchronized live-play SSL frame parsed from an official match log."""

    match: str
    timestamp_s: float
    ref_command: int
    blue_on_positive_half: bool
    yellow_gk: int
    blue_gk: int
    ball_pos: tuple[float, float, float]
    ball_vel: tuple[float, float, float]
    robots: tuple[SSLRobotState, ...]
    tracker_source: str = ""


def iter_ssl_log(
    path: Path,
    *,
    min_dt_s: float = 0.05,
    live_only: bool = True,
    max_frames: int | None = None,
    tracker_source: str = "auto",
    require_ball_moved: bool = True,
) -> Iterator[SSLFrame]:
    """Stream ``SSLFrame`` records from an official ``.log`` or ``.log.gz`` RoboCup SSL match log.

    Enforces two critical data-hygiene filters (Opus §3.4 High 4 & Critical 1):
    - Single tracker source: locks to ``tracker_source`` (or the first non-empty ``source_name`` when ``"auto"``)
      so interleaved ER-FORCE and TIGERs tracker streams are NEVER mixed.
    - No pre-kick set pieces: after any referee command transition into a live command, suppresses frames until
      the ball has moved at least ``SSL_SET_PIECE_MOVE_M`` (0.10 m) from its position at command start.
    """
    path = Path(path)
    match_name = path.name.removesuffix(".gz").removesuffix(".log")
    opener = gzip.open if path.suffix == ".gz" else open
    cur_cmd = -1
    blue_pos = False
    gk = {1: 0, 2: 0}
    last_ts_ns: int | None = None
    min_dt_ns = int(min_dt_s * 1e9)
    emitted = 0
    locked_source: str | None = None if tracker_source == "auto" else tracker_source
    cmd_start_ball: tuple[float, float] | None = None
    cmd_ball_moved = not require_ball_moved

    with opener(path, "rb") as f:
        magic = f.read(12)
        if magic != SSL_LOG_MAGIC:
            raise ValueError(f"{path.name}: bad SSL log magic {magic!r}")
        ver_raw = f.read(4)
        if len(ver_raw) < 4:
            return
        (ver,) = struct.unpack(">i", ver_raw)
        if ver != 1:
            raise ValueError(f"{path.name}: unsupported SSL log version {ver}")
        while True:
            hdr = f.read(16)
            if len(hdr) < 16:
                break
            ts_ns, mtype, size = struct.unpack(">qii", hdr)
            if size < 0 or size > 10_000_000:
                break
            payload = f.read(size)
            if len(payload) < size:
                break
            if mtype == MSG_REFBOX_2013:
                new_cmd = cur_cmd
                for fn, wt, val in decode_proto_fields(payload):
                    if fn == 4 and wt == 0:
                        new_cmd = int(val)
                    elif fn == 10 and wt == 0:
                        blue_pos = bool(val)
                    elif fn == 7 and wt == 2 and isinstance(val, bytes):
                        for a, awt, av in decode_proto_fields(val):
                            if a == 8 and awt == 0:
                                gk[1] = int(av)
                    elif fn == 8 and wt == 2 and isinstance(val, bytes):
                        for a, awt, av in decode_proto_fields(val):
                            if a == 8 and awt == 0:
                                gk[2] = int(av)
                if new_cmd != cur_cmd:
                    cur_cmd = new_cmd
                    cmd_start_ball = None
                    cmd_ball_moved = not require_ball_moved
            elif mtype == MSG_TRACKER_2020:
                if live_only and cur_cmd not in LIVE_REF_COMMANDS:
                    continue
                top_fields = decode_proto_fields(payload)
                src_name = ""
                tracked_bytes: bytes | None = None
                for fn, wt, val in top_fields:
                    if fn == 2 and wt == 2 and isinstance(val, bytes):
                        src_name = val.decode("utf-8", "replace")
                    elif fn == 3 and wt == 2 and isinstance(val, bytes):
                        tracked_bytes = val
                if locked_source is None and src_name:
                    locked_source = src_name
                if locked_source is not None and src_name and src_name != locked_source:
                    continue
                if tracked_bytes is None:
                    continue
                ball_pos: tuple[float, float, float] | None = None
                ball_vel: tuple[float, float, float] = (0.0, 0.0, 0.0)
                robots: list[SSLRobotState] = []
                for a, awt, av in decode_proto_fields(tracked_bytes):
                    if a == 3 and awt == 2 and isinstance(av, bytes) and ball_pos is None:
                        bx = by = bz = bvx = bvy = bvz = 0.0
                        for x, y, z in decode_proto_fields(av):
                            if x == 1 and y == 2 and isinstance(z, bytes):
                                d = {k: float(v) for k, _, v in decode_proto_fields(z)}
                                bx, by, bz = d.get(1, 0.0), d.get(2, 0.0), d.get(3, 0.0)
                            elif x == 2 and y == 2 and isinstance(z, bytes):
                                d = {k: float(v) for k, _, v in decode_proto_fields(z)}
                                bvx, bvy, bvz = d.get(1, 0.0), d.get(2, 0.0), d.get(3, 0.0)
                        ball_pos = (bx, by, bz)
                        ball_vel = (bvx, bvy, bvz)
                    elif a == 4 and awt == 2 and isinstance(av, bytes):
                        rid = rteam = 0
                        rx = ry = rvx = rvy = 0.0
                        for x, y, z in decode_proto_fields(av):
                            if x == 1 and y == 2 and isinstance(z, bytes):
                                d = {k: int(v) for k, _, v in decode_proto_fields(z)}
                                rid, rteam = d.get(1, 0), d.get(2, 0)
                            elif x == 2 and y == 2 and isinstance(z, bytes):
                                d = {k: float(v) for k, _, v in decode_proto_fields(z)}
                                rx, ry = d.get(1, 0.0), d.get(2, 0.0)
                            elif x == 4 and y == 2 and isinstance(z, bytes):
                                d = {k: float(v) for k, _, v in decode_proto_fields(z)}
                                rvx, rvy = d.get(1, 0.0), d.get(2, 0.0)
                        if rteam in (1, 2):
                            robots.append(SSLRobotState(rteam, rid, rx, ry, rvx, rvy))
                if ball_pos is None or len(robots) < 6:
                    continue
                if require_ball_moved and not cmd_ball_moved:
                    if cmd_start_ball is None:
                        cmd_start_ball = (ball_pos[0], ball_pos[1])
                    if (
                        math.hypot(ball_pos[0] - cmd_start_ball[0], ball_pos[1] - cmd_start_ball[1])
                        < SSL_SET_PIECE_MOVE_M
                    ):
                        continue
                    cmd_ball_moved = True
                if last_ts_ns is not None and (ts_ns - last_ts_ns) < min_dt_ns:
                    continue
                last_ts_ns = ts_ns
                yield SSLFrame(
                    match=match_name,
                    timestamp_s=ts_ns * 1e-9,
                    ref_command=cur_cmd,
                    blue_on_positive_half=blue_pos,
                    yellow_gk=gk[1],
                    blue_gk=gk[2],
                    ball_pos=ball_pos,
                    ball_vel=ball_vel,
                    robots=tuple(robots),
                    tracker_source=src_name or (locked_source or ""),
                )
                emitted += 1
                if max_frames is not None and emitted >= max_frames:
                    break


def measure_log_kinematics(frames: Sequence[SSLFrame]) -> tuple[SSLConstants, dict[str, float | int]]:
    """Measure robot top speed, acc/dec, reaction lag after kicks, kick speed, and golf-ball rolling friction."""
    r_speeds: list[float] = []
    r_accs: list[float] = []
    r_decs: list[float] = []
    b_speeds: list[float] = []
    mu_samples: list[float] = []
    reaction_samples: list[float] = []
    prev_r: dict[tuple[int, int], tuple[float, float, float]] = {}
    prev_b: tuple[float, float, float, float] | None = None
    prev_match = ""

    n = len(frames)
    for idx, fr in enumerate(frames):
        if fr.match != prev_match:
            prev_r.clear()
            prev_b = None
            prev_match = fr.match
        t = fr.timestamp_s
        bs = math.hypot(fr.ball_vel[0], fr.ball_vel[1])
        b_speeds.append(bs)
        # Free-rolling ball deceleration -> mu_roll = -dv/dt / g
        min_rb = min((math.hypot(r.x - fr.ball_pos[0], r.y - fr.ball_pos[1]) for r in fr.robots), default=99.0)
        if prev_b is not None and min_rb > 0.45 and fr.ball_pos[2] < 0.03:
            dt = t - prev_b[0]
            if 0.04 <= dt <= 0.15 and 1.2 <= prev_b[1] <= 5.5 and 0.8 <= bs < prev_b[1]:
                decel = (prev_b[1] - bs) / dt
                mu = decel / kscev.GRAVITY
                if 0.01 <= mu <= 0.20:
                    mu_samples.append(mu)
        # Measure robot reaction lag after sharp ball kicks (time until nearby slow robot accelerates >= 1.5 m/s^2)
        if prev_b is not None and 0.02 <= (t - prev_b[0]) <= 0.15 and (bs - prev_b[1]) >= 1.8 and bs >= 2.2:
            watched: dict[tuple[int, int], float] = {}
            for r in fr.robots:
                d_b = math.hypot(r.x - fr.ball_pos[0], r.y - fr.ball_pos[1])
                if 0.5 <= d_b <= 4.0 and math.hypot(r.vx, r.vy) < 1.0:
                    watched[(r.team, r.robot_id)] = math.hypot(r.vx, r.vy)
            if watched:
                for j in range(idx + 1, min(n, idx + 10)):
                    fj = frames[j]
                    if fj.match != fr.match:
                        break
                    lag = fj.timestamp_s - t
                    if lag > 0.40:
                        break
                    if lag < 0.04:
                        continue
                    for rj in fj.robots:
                        k_r = (rj.team, rj.robot_id)
                        if k_r in watched:
                            dv_r = (math.hypot(rj.vx, rj.vy) - watched[k_r]) / max(lag, 1e-6)
                            if dv_r >= 1.5:
                                reaction_samples.append(lag)
                                del watched[k_r]
                    if not watched:
                        break

        prev_b = (t, bs, fr.ball_pos[0], fr.ball_pos[1])

        for r in fr.robots:
            sp = math.hypot(r.vx, r.vy)
            r_speeds.append(sp)
            key = (r.team, r.robot_id)
            if key in prev_r:
                pt, pvx, pvy = prev_r[key]
                dt = t - pt
                if 0.04 <= dt <= 0.15:
                    psp = math.hypot(pvx, pvy)
                    dv = (sp - psp) / dt
                    if dv > 0.3:
                        r_accs.append(dv)
                    elif dv < -0.3:
                        r_decs.append(-dv)
            prev_r[key] = (t, r.vx, r.vy)

    top_speed = float(np.clip(np.percentile(r_speeds, 99), 2.4, 4.2)) if r_speeds else 3.0
    max_acc = float(np.clip(np.percentile(r_accs, 95), 2.5, 6.5)) if r_accs else 4.5
    max_dec = float(np.clip(np.percentile(r_decs, 95), 3.0, 7.5)) if r_decs else 5.5
    mu_roll = float(np.clip(np.median(mu_samples), 0.02, 0.10)) if mu_samples else 0.045
    reaction = float(np.clip(np.median(reaction_samples), 0.06, 0.22)) if reaction_samples else 0.10
    max_obs_ball = float(max(b_speeds)) if b_speeds else 0.0
    consts = SSLConstants(
        top_speed=round(top_speed, 2),
        max_acc=round(max_acc, 2),
        max_dec=round(max_dec, 2),
        mu_roll=round(mu_roll, 4),
        reaction=round(reaction, 3),
    )
    stats = {
        "frames_measured": len(frames),
        "robot_speed_p50_mps": round(float(np.percentile(r_speeds, 50)), 3) if r_speeds else 0.0,
        "robot_speed_p99_mps": round(top_speed, 3),
        "robot_acc_p95_mps2": round(max_acc, 3),
        "robot_dec_p95_mps2": round(max_dec, 3),
        "robot_reaction_median_s": round(reaction, 3),
        "robot_reaction_samples": len(reaction_samples),
        "golf_ball_mu_roll_median": round(mu_roll, 4),
        "golf_ball_mu_samples": len(mu_samples),
        "ball_speed_max_observed_mps": round(max_obs_ball, 3),
    }
    return consts, stats


# ---------------------------------------------------------------------------------------------------------------------
# Defense areas, golf-ball flight tables, and SSL engine (reusing kscev.py unchanged)
# ---------------------------------------------------------------------------------------------------------------------


def in_own_defense_area(x: np.ndarray | float, y: np.ndarray | float) -> np.ndarray:
    """Attacking team's own defense area at ``x <= 1.8 m, |y - 4.5| <= 1.8 m`` (Section 2.1.3)."""
    xa, ya = np.asarray(x, float), np.asarray(y, float)
    return (xa <= DEF_AREA_DEPTH) & (np.abs(ya - GOAL_Y) <= DEF_AREA_HALF_W)


def in_opp_defense_area(x: np.ndarray | float, y: np.ndarray | float) -> np.ndarray:
    """Defending team's defense area at ``x >= 10.2 m, |y - 4.5| <= 1.8 m`` (Section 2.1.3)."""
    xa, ya = np.asarray(x, float), np.asarray(y, float)
    return (xa >= FIELD_X - DEF_AREA_DEPTH) & (np.abs(ya - GOAL_Y) <= DEF_AREA_HALF_W)


def in_any_defense_area(x: np.ndarray | float, y: np.ndarray | float) -> np.ndarray:
    """True when ``(x, y)`` lies inside either Division A defense area."""
    return in_own_defense_area(x, y) | in_opp_defense_area(x, y)


def integrate_golf_flight(
    speeds: np.ndarray,
    angles_deg: np.ndarray,
    mu_roll: float,
) -> kscev.Trajectories:
    """Integrate orange golf-ball launches (capped <= 6.5 m/s) on the exact ``kscev`` sample grid."""
    speeds = np.minimum(np.asarray(speeds, float), MAX_KICK_SPEED)
    angles = np.radians(np.asarray(angles_deg, float))
    n = len(speeds)
    pos = np.zeros((n, 3))
    vel = np.stack([speeds * np.cos(angles), np.zeros(n), speeds * np.sin(angles)], axis=1)
    airborne = vel[:, 2] > 0.0
    bounced = np.zeros(n, bool)
    rolling = ~airborne
    count = np.zeros(n, int)
    landing = np.full(n, np.nan)
    k_air = 0.5 * kscev.AIR_DENSITY * GOLF_AREA / GOLF_MASS

    out_pos = np.zeros((n, kscev.N_SAMPLES, 3))
    out_speed = np.zeros((n, kscev.N_SAMPLES))
    out_bounce = np.zeros((n, kscev.N_SAMPLES), bool)
    out_count = np.zeros((n, kscev.N_SAMPLES), int)
    steps_per_sample = int(round(kscev.DT_SAMPLE / kscev.DT_FLIGHT))
    total_steps = (kscev.N_SAMPLES - 1) * steps_per_sample

    for step in range(total_steps + 1):
        if step % steps_per_sample == 0:
            s = step // steps_per_sample
            out_pos[:, s] = pos
            out_speed[:, s] = np.linalg.norm(vel, axis=1)
            out_bounce[:, s] = bounced & ~rolling
            out_count[:, s] = count
        if step == total_steps:
            break
        speed = np.linalg.norm(vel, axis=1)
        safe = np.maximum(speed, 1e-9)
        acc = -(k_air * GOLF_CD * speed)[:, None] * vel
        acc[:, 2] -= np.where(airborne, kscev.GRAVITY, 0.0)
        roll = rolling & (speed > 1e-6)
        acc -= np.where(roll[:, None], (mu_roll * kscev.GRAVITY / safe)[:, None] * vel, 0.0)
        new_vel = vel + acc * kscev.DT_FLIGHT
        rev = rolling & (np.sum(new_vel * vel, axis=1) <= 0)
        new_vel[rev] = 0.0
        new_vel[rolling, 2] = 0.0
        pos = pos + new_vel * kscev.DT_FLIGHT
        vel = new_vel
        hit = airborne & (pos[:, 2] <= 0.0) & (vel[:, 2] < 0)
        if hit.any():
            first = hit & np.isnan(landing)
            landing[first] = np.hypot(pos[first, 0], pos[first, 1])
            pos[hit, 2] = 0.0
            vel[hit, 2] = -GOLF_BOUNCE_RESTITUTION * vel[hit, 2]
            vel[hit, :2] *= GOLF_BOUNCE_KEEP
            bounced |= hit
            count += hit
            settle = hit & (vel[:, 2] < 0.4)
            vel[settle, 2] = 0.0
            airborne &= ~settle
            rolling |= settle
    return kscev.Trajectories(out_pos, out_speed, out_bounce, landing, out_count)


@cache
def ssl_launch_table(ball_type: str, mu_roll: float) -> tuple[np.ndarray, kscev.Trajectories]:
    """Cached unstretched launch table (strictly <= 6.5 m/s per Section 8.1.6) for ``ground``, ``chip``, ``shot``."""
    if ball_type == "ground":
        speeds = np.arange(2.0, MAX_KICK_SPEED + 1e-9, 0.5)
        angles = np.array([0.0])
    elif ball_type == "chip":
        # Fine unstretched grid so chips hit arbitrary reachable distances without ever scaling past 6.5 m/s
        speeds = np.arange(2.5, MAX_KICK_SPEED + 1e-9, 0.25)
        angles = np.arange(15.0, 50.0 + 1e-9, 2.5)
    elif ball_type == "shot":
        speeds = np.arange(4.0, MAX_KICK_SPEED + 1e-9, 0.5)
        angles = np.array([0.0])
    else:
        raise ValueError(f"unknown SSL ball type {ball_type!r}")
    grid = np.array([(s, a) for s in speeds for a in angles], float)
    return grid, integrate_golf_flight(grid[:, 0], grid[:, 1], mu_roll)


def _ssl_xt(x: np.ndarray | float, y: np.ndarray | float) -> np.ndarray:
    """Football xT grid (``kscev.fitted_xt_grid()``) scaled linearly to the 12 x 9 m SSL field (PRD §6.5)."""
    sx = np.asarray(x, float) * (kscev.PITCH_X / FIELD_X)
    sy = np.asarray(y, float) * (kscev.PITCH_Y / FIELD_Y)
    return kscev.xt_at(kscev.fitted_xt_grid(), sx, sy)


def _ssl_xt_opp(x: np.ndarray | float, y: np.ndarray | float) -> np.ndarray:
    return _ssl_xt(FIELD_X - np.asarray(x, float), FIELD_Y - np.asarray(y, float))


@dataclass(frozen=True)
class SSLOption:
    """One SSL decision option: ``ground`` or ``chip`` pass to a teammate outside defense areas, or ``shot``."""

    target: str  # 'T1'..'T10' or 'goal'
    ball_type: str  # 'ground' | 'chip' | 'shot'
    aim: tuple[float, float] | None = None
    receiver_row: int | None = None


@dataclass(frozen=True)
class SSLEval:
    """Engine evaluation for one SSL option."""

    truth: OptionTruth
    margin: float


def _ssl_disc_offsets(radius: float) -> tuple[np.ndarray, np.ndarray]:
    rings = [(0.0, 1, 0.25 * radius), (0.5 * radius, 6, 0.75 * radius), (radius, 12, radius)]
    pts, w = [], []
    prev = 0.0
    for r, n, outer in rings:
        ang = np.arange(n) * 2 * math.pi / n
        pts.append(np.column_stack([r * np.cos(ang), r * np.sin(ang)]))
        w.append(np.full(n, (outer**2 - prev**2) / n))
        prev = outer
    weights = np.concatenate(w)
    return np.concatenate(pts), weights / weights.sum()


_SSL_DISC, _SSL_DISC_W = _ssl_disc_offsets(SSLConstants().pc_disc_radius)


def _ssl_pitch_control(scene: kscev.Scene, point: np.ndarray, consts: SSLConstants) -> float:
    if len(scene.defenders) == 0:
        return 1.0
    pts = np.clip(np.asarray(point, float) + _SSL_DISC, (0.0, 0.0), (FIELD_X, FIELD_Y))
    times = kscev.reach_time(scene.attackers + scene.defenders, pts, consts.reaction)
    n_att = len(scene.attackers)
    t_att, t_def = times[:n_att].min(axis=0), times[n_att:].min(axis=0)
    return float(_SSL_DISC_W @ kscev._logistic(t_def - t_att, consts.timing_scale))


def _ssl_defenders_beaten(
    scene: kscev.Scene,
    arrival: np.ndarray,
    time_budget: float,
    consts: SSLConstants,
    *,
    bypassed_only: bool = False,
) -> int:
    dfn = scene.defenders
    if len(dfn) == 0:
        return 0
    if bypassed_only and arrival[0] <= scene.ball[0]:
        return 0
    goal = np.array([FIELD_X, GOAL_Y])
    to_g = goal - arrival
    norm = max(float(np.hypot(*to_g)), 1e-9)
    unit = to_g / norm
    rel = dfn.pos - arrival
    proj = rel @ unit
    perp = np.abs(rel[:, 0] * unit[1] - rel[:, 1] * unit[0])
    already = (proj >= 0.0) & (proj <= norm + 0.2) & (perp <= consts.goal_side_margin)
    target = arrival + min(0.5, 0.5 * norm) * unit
    targets = np.broadcast_to(target, dfn.pos.shape)
    times = np.where(already, 0.0, kscev.reach_time_pairs(dfn, np.arange(len(dfn)), targets, consts.reaction))
    mask = ~dfn.is_gk & (times > time_budget)
    if bypassed_only:
        mask &= (dfn.pos[:, 0] > scene.ball[0]) & (dfn.pos[:, 0] < arrival[0])
    return int(np.sum(mask))


def _ssl_oop(scene: kscev.Scene, loss_pt: np.ndarray, consts: SSLConstants) -> int:
    att = scene.attackers
    ahead = (att.pos[:, 0] > loss_pt[0]) & ~att.is_gk
    if not ahead.any():
        return 0
    who = np.flatnonzero(ahead)
    target = np.array([max(0.2, float(loss_pt[0]) - 0.8), float(loss_pt[1])])
    targets = np.broadcast_to(target, (len(who), 2))
    times = kscev.reach_time_pairs(att, who, targets, consts.reaction)
    return int(np.sum(times > consts.recover_window))


def _place_ssl_paths(
    ball_type: str, idx: np.ndarray, origin: np.ndarray, aims: np.ndarray, mu_roll: float
) -> kscev.PlacedPaths:
    """Rotate unstretched golf-ball trajectories into world coordinates (ZERO horizontal scaling past 6.5 m/s)."""
    _, traj = ssl_launch_table(ball_type, mu_roll)
    local = traj.pos[idx].copy()
    speed = traj.speed[idx].copy()
    bouncing = traj.bouncing[idx].copy()
    delta = np.broadcast_to(np.asarray(aims, float) - origin, (len(local), 2))
    rot = np.arctan2(delta[:, 1], delta[:, 0])
    c, s = np.cos(rot)[:, None], np.sin(rot)[:, None]
    world = np.empty_like(local)
    world[..., 0] = origin[0] + c * local[..., 0] - s * local[..., 1]
    world[..., 1] = origin[1] + s * local[..., 0] + c * local[..., 1]
    world[..., 2] = local[..., 2]
    return kscev.PlacedPaths(world, speed, bouncing)


def _ssl_reach_time_with_radius(
    team: kscev.Team,
    points: np.ndarray,
    reaction: float,
    reach_radius: float,
) -> np.ndarray:
    """Vectorized ``kscev.reach_time_pairs`` crediting a robot's finite body/intercept radius ``reach_radius``."""
    pts = np.asarray(points, float)
    orig_shape = pts.shape[:-1]
    flat = pts.reshape(-1, 2)
    n_p = len(team)
    m = len(flat)
    if n_p == 0 or m == 0:
        return np.zeros((n_p, *orig_shape), float)
    diff = flat[None, :, :] - team.pos[:, None, :]  # (n_p, m, 2)
    dist = np.hypot(diff[..., 0], diff[..., 1])  # (n_p, m)
    scale = np.where(dist > reach_radius, (dist - reach_radius) / np.maximum(dist, 1e-9), 0.0)
    eff = team.pos[:, None, :] + diff * scale[..., None]  # (n_p, m, 2)
    who = np.repeat(np.arange(n_p, dtype=int), m)
    t_flat = kscev.reach_time_pairs(team, who, eff.reshape(n_p * m, 2), reaction).reshape(n_p, m)
    out = np.where(dist <= reach_radius, reaction, t_flat)
    return out.reshape((n_p, *orig_shape))


def _eval_ssl_paths(
    scene: kscev.Scene,
    placed: kscev.PlacedPaths,
    control_base: float,
    receiver_row: int,
    consts: SSLConstants,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate SSL pass paths using ``kscev.reach_time`` while enforcing the defense-area rule (Section 8.2.2).

    Non-goalkeeper defenders NEVER intercept inside either defense area.
    Returns ``(p, arrival_k, intercept_weights, def_margins_per_path_def)``.
    """
    econsts = consts.to_engine_constants()
    samples = kscev.PASS_SAMPLES
    pos = placed.pos[:, samples]
    spd = placed.speed[:, samples]
    bnc = placed.bouncing[:, samples]
    n, s = pos.shape[:2]
    xy = pos[..., :2]
    z = pos[..., 2]
    t_ball = kscev.SAMPLE_TIMES[samples]  # (S,)

    on_field = (xy[..., 0] >= 0.0) & (xy[..., 0] <= FIELD_X) & (xy[..., 1] >= 0.0) & (xy[..., 1] <= FIELD_Y)
    in_play = np.logical_and.accumulate(on_field, axis=1)
    in_play[:, 0] = False

    dfn = scene.defenders
    att = scene.attackers
    n_def = len(dfn)
    in_any_da = in_any_defense_area(xy[..., 0], xy[..., 1])
    in_opp_da = in_opp_defense_area(xy[..., 0], xy[..., 1])

    if n_def > 0:
        t_def = _ssl_reach_time_with_radius(dfn, xy, consts.reaction, consts.def_reach)  # (n_def, n, S)
        # Non-GK cannot play inside EITHER defense area; GK can play inside own (opp) defense area + field
        gk_mask = dfn.is_gk[:, None, None]
        legal_da = np.where(gk_mask, ~in_own_defense_area(xy[..., 0], xy[..., 1])[None], ~in_any_da[None])
        _ = in_opp_da
        def_can = (z[None] <= consts.playable_height) & in_play[None] & legal_da
        pi_def = np.where(def_can, kscev._logistic(t_ball[None, None, :] - t_def, consts.timing_scale), 0.0)
        reach_before = np.maximum.accumulate(pi_def, axis=2)
        clear_before = np.ones((n, s))
        clear_before[:, 1:] = np.prod(1.0 - reach_before[:, :, :-1], axis=0)
    else:
        t_def = np.zeros((0, n, s))
        def_can = np.zeros((0, n, s), bool)
        pi_def = np.zeros((0, n, s))
        clear_before = np.ones((n, s))

    # Receiver arrival: same-team AI planner coordinates receiver (recv_reaction=0) with dribbler reach
    att_ok = (z <= consts.playable_height) & in_play & (~in_any_da)
    rec_team = kscev.Team(
        att.pos[receiver_row : receiver_row + 1],
        att.vel[receiver_row : receiver_row + 1],
        att.top_speed[receiver_row : receiver_row + 1],
        att.max_acc[receiver_row : receiver_row + 1],
        att.max_dec[receiver_row : receiver_row + 1],
        att.is_gk[receiver_row : receiver_row + 1],
    )
    t_rec = _ssl_reach_time_with_radius(rec_team, xy, consts.recv_reaction, consts.recv_reach)[0]  # (n, S)
    pi_rec = np.where(att_ok, kscev._logistic(t_ball[None, :] - t_rec, consts.timing_scale), 0.0)
    if n_def > 0:
        t_def_c = np.maximum(t_def, t_ball[None, None, :] - 0.05)
        t_rec_c = np.maximum(t_rec, t_ball[None, :] - 0.05)
        beaten_at = np.prod(
            np.where(def_can, kscev._logistic(t_def_c - t_rec_c[None], consts.timing_scale), 1.0),
            axis=0,
        )
    else:
        beaten_at = np.ones((n, s))
    score_arr = clear_before * pi_rec * beaten_at
    arr_idx = np.argmax(score_arr, axis=1)
    rows = np.arange(n)
    reach_p = score_arr[rows, arr_idx]

    runner_speed = float(np.hypot(*att.vel[receiver_row]))
    ctrl = kscev.control_chance(
        control_base,
        spd[rows, arr_idx],
        z[rows, arr_idx],
        bnc[rows, arr_idx],
        runner_speed,
        econsts,
    )
    p = np.clip(reach_p * ctrl, 0.0, 1.0)
    # Interception mass along path samples
    after = np.concatenate([clear_before[:, 1:], clear_before[:, -1:]], axis=1)
    k_grid = np.arange(s)[None]
    intercept = np.where(k_grid < arr_idx[:, None], clear_before - after, 0.0)
    return p, samples[arr_idx], intercept, np.where(def_can, t_def - t_ball[None, None, :], math.inf)


def _eval_ssl_shot(
    scene: kscev.Scene,
    def_names: Sequence[str],
    consts: SSLConstants,
) -> SSLEval | None:
    """Evaluate a flat SSL shot (<= 6.5 m/s) at the 1.8 m Division A goal mouth."""
    origin = scene.ball.astype(float)
    if origin[0] >= FIELD_X - 0.15:
        return None
    aims = [GOAL_Y - 0.55, GOAL_Y, GOAL_Y + 0.55]
    grid, _ = ssl_launch_table("shot", consts.mu_roll)
    # Pick fastest kick speed (6.5 m/s) and best aim across the 3 goal-mouth targets
    fast_idx = np.array([len(grid) - 1], int)
    best_p = -1.0
    best_path = None
    best_sigma = 0.1
    best_aim_y = GOAL_Y
    for ay in aims:
        target = np.array([[FIELD_X, ay]])
        dist = float(math.hypot(FIELD_X - origin[0], ay - origin[1]))
        path = _place_ssl_paths("shot", fast_idx, origin, target, consts.mu_roll).pos[0]
        p_nom, _ = _ssl_shot_path_prob(scene, path, consts)
        sigma = consts.spread_base + consts.spread_per_metre * dist
        on_t = float(
            kscev.normal_cdf((GOAL_Y + GOAL_HALF_WIDTH - GOLF_RADIUS - ay) / sigma)
            - kscev.normal_cdf((GOAL_Y - GOAL_HALF_WIDTH + GOLF_RADIUS - ay) / sigma)
        )
        if p_nom * on_t > best_p:
            best_p = p_nom * on_t
            best_path = path
            best_sigma = sigma
            best_aim_y = ay
    if best_path is None:
        return None

    # Average over 3-node Gauss-Hermite lateral spread across the goal mouth
    lo = GOAL_Y - GOAL_HALF_WIDTH + GOLF_RADIUS
    hi = GOAL_Y + GOAL_HALF_WIDTH - GOLF_RADIUS
    ys, on_mass = kscev.truncated_nodes(np.array([best_aim_y]), best_sigma, np.array([lo]), np.array([hi]))
    on_share = float(on_mass[0])
    p_total = 0.0
    for y_node, w in zip(ys[0], kscev.GH_WEIGHTS, strict=True):
        pt = np.array([[FIELD_X, float(y_node)]])
        node_path = _place_ssl_paths("shot", fast_idx, origin, pt, consts.mu_roll).pos[0]
        p_n, _ = _ssl_shot_path_prob(scene, node_path, consts)
        p_total += float(w) * on_share * p_n

    _, margins = _ssl_shot_path_prob(scene, best_path, consts)
    if len(margins) == 0 or not np.isfinite(margins).any() or float(margins.min()) > CLEAR_MARGIN:
        obstacle, margin = "clear", math.inf
    else:
        j = int(np.argmin(margins))
        margin = float(margins[j])
        obstacle = f"{def_names[j]}:{format_dt(margin)}s"

    gk_pos = (
        scene.defenders.pos[np.argmax(scene.defenders.is_gk)]
        if scene.defenders.is_gk.any()
        else np.array([FIELD_X - 0.3, GOAL_Y])
    )
    c = float(min(consts.value_cap, 100.0 * float(_ssl_xt_opp(gk_pos[0], gk_pos[1]))))
    v = kscev.GOAL_VALUE
    ev = p_total * v - (1.0 - p_total) * c
    downside = "dead" if (1.0 - on_share) >= 0.5 else "loss"
    truth = OptionTruth(
        p=float(np.clip(p_total, 0.0, 1.0)),
        v=v,
        c=c,
        ev=ev,
        is_shot=True,
        obstacle=obstacle,
        upside="direct_win",
        downside=downside,
    )
    return SSLEval(truth=truth, margin=margin)


def _ssl_shot_path_prob(scene: kscev.Scene, path: np.ndarray, consts: SSLConstants) -> tuple[float, np.ndarray]:
    """Block + GK save probability via ``kscev.reach_time`` (measured acc/dec/top_speed) and per-defender margins."""
    xy = path[:, :2]
    past = np.flatnonzero(xy[:, 0] >= FIELD_X)
    if len(past) == 0:
        return 0.0, np.full(len(scene.defenders), math.inf)
    cross_k = int(past[0])
    k0 = max(cross_k - 1, 0)
    frac = np.clip((FIELD_X - xy[k0, 0]) / max(xy[cross_k, 0] - xy[k0, 0], 1e-9), 0.0, 1.0)
    y_goal = float(xy[k0, 1] + frac * (xy[cross_k, 1] - xy[k0, 1]))
    if abs(y_goal - GOAL_Y) > GOAL_HALF_WIDTH - GOLF_RADIUS:
        return 0.0, np.full(len(scene.defenders), math.inf)

    dfn = scene.defenders
    margins = np.full(len(dfn), math.inf)
    ks = np.arange(1, cross_k)
    block = 0.0
    if len(dfn) > 0 and len(ks) > 0:
        outfield = np.flatnonzero(~dfn.is_gk)
        if len(outfield):
            # Outfield defenders CANNOT block inside either defense area (Section 8.2.2)
            legal_ks = ks[~in_any_defense_area(xy[ks, 0], xy[ks, 1])]
            if len(legal_ks):
                out_team = kscev.Team(
                    dfn.pos[outfield],
                    dfn.vel[outfield],
                    dfn.top_speed[outfield],
                    dfn.max_acc[outfield],
                    dfn.max_dec[outfield],
                    dfn.is_gk[outfield],
                )
                t_need = _ssl_reach_time_with_radius(out_team, xy[legal_ks], consts.block_reaction, consts.block_reach)
                dt_blk = t_need - kscev.SAMPLE_TIMES[legal_ks][None]
                margins[outfield] = dt_blk.min(axis=1)
                ch = kscev._logistic(-dt_blk, consts.block_timing_scale)
                block = float(1.0 - np.prod(1.0 - ch.max(axis=1)))

    save = 0.0
    if dfn.is_gk.any():
        g = int(np.argmax(dfn.is_gk))
        gk_p = dfn.pos[g]
        if xy[0, 0] < gk_p[0] <= FIELD_X:
            past_g = np.flatnonzero(xy[:, 0] >= gk_p[0])
            if len(past_g):
                gk1 = int(past_g[0])
                gk0 = max(gk1 - 1, 0)
                fg = float(np.clip((gk_p[0] - xy[gk0, 0]) / max(xy[gk1, 0] - xy[gk0, 0], 1e-9), 0.0, 1.0))
                at = xy[gk0] + fg * (xy[gk1] - xy[gk0])
                t_cross = float(kscev.SAMPLE_TIMES[gk0] + fg * (kscev.SAMPLE_TIMES[gk1] - kscev.SAMPLE_TIMES[gk0]))
                gk_team = kscev.Team(
                    dfn.pos[g : g + 1],
                    dfn.vel[g : g + 1],
                    dfn.top_speed[g : g + 1],
                    dfn.max_acc[g : g + 1],
                    dfn.max_dec[g : g + 1],
                    dfn.is_gk[g : g + 1],
                )
                t_need_gk = float(
                    _ssl_reach_time_with_radius(gk_team, at[None, :], consts.keeper_reaction, consts.keeper_reach)[
                        0, 0
                    ]
                )
                margins[g] = t_need_gk - t_cross
                save = float(kscev._logistic(np.array(t_cross - t_need_gk), consts.keeper_timing_scale))

    return float((1.0 - block) * (1.0 - save)), margins


def evaluate_ssl_option(
    scene: kscev.Scene,
    option: SSLOption,
    def_names: Sequence[str],
    consts: SSLConstants | None = None,
) -> SSLEval | None:
    """Evaluate one SSL option (``ground``, ``chip``, or ``shot``) under official SSL rules."""
    consts = consts or SSLConstants()
    if option.ball_type == "shot":
        return _eval_ssl_shot(scene, def_names, consts)
    assert option.aim is not None and option.receiver_row is not None
    aim = np.asarray(option.aim, float)
    # Rulebook Section 8.2.2: no pass aim point inside either defense area
    if bool(in_any_defense_area(aim[0], aim[1])):
        return None
    origin = scene.ball.astype(float)
    dist = float(np.hypot(*(aim - origin)))
    if dist < 0.6:
        return None
    grid, traj = ssl_launch_table(option.ball_type, consts.mu_roll)
    if option.ball_type == "chip":
        # Strictly obey Section 8.1.6 (<= 6.5 m/s): reject chip distances beyond unstretched landing range
        err = np.abs(traj.landing - dist)
        idx = np.where(np.isfinite(err) & (err <= max(0.50, 0.14 * dist)))[0]
    else:
        d_along = np.hypot(traj.pos[..., 0], traj.pos[..., 1])
        idx = np.where((d_along >= dist).any(axis=1))[0]
    if len(idx) == 0:
        return None
    ctrl_base = consts.ground_control if option.ball_type == "ground" else consts.chip_control
    placed = _place_ssl_paths(option.ball_type, idx, origin, aim, consts.mu_roll)
    p_nom, arr_k, intercept, _ = _eval_ssl_paths(scene, placed, ctrl_base, option.receiver_row, consts)
    pick = kscev.pick_launch(placed.pos, p_nom, origin, dist)

    # 9-point Gauss-Hermite execution spread
    sigma = consts.spread_base + consts.spread_per_metre * dist
    along = (aim - origin) / max(dist, 1e-9)
    lateral = np.array([-along[1], along[0]])
    targets = aim + kscev.QUAD_OFFSETS[:, :1] * sigma * lateral + kscev.QUAD_OFFSETS[:, 1:] * sigma * along
    targets = np.clip(targets, (0.1, 0.1), (FIELD_X - 0.1, FIELD_Y - 0.1))
    q_placed = _place_ssl_paths(
        option.ball_type, np.full(len(targets), int(idx[pick]), int), origin, targets, consts.mu_roll
    )
    q_p, _, _, _ = _eval_ssl_paths(scene, q_placed, ctrl_base, option.receiver_row, consts)
    p = float(np.clip(q_p @ kscev.QUAD_WEIGHTS, 0.0, 1.0))

    path = placed.pos[pick]
    k_a = int(arr_k[pick])
    arrival = path[k_a, :2] if k_a > 0 else aim
    t_arr = float(kscev.SAMPLE_TIMES[k_a])

    # Value V and Cost C (scaled football xT grid, PRD §6.5)
    pc = _ssl_pitch_control(scene, arrival, consts)
    db = _ssl_defenders_beaten(scene, arrival, t_arr, consts, bypassed_only=False)
    v = float(
        min(
            consts.value_cap,
            100.0 * float(_ssl_xt(arrival[0], arrival[1])) * pc * math.exp(consts.beta_v * db) / consts.z_v,
        )
    )

    # Interception-mass weighted turnover cost C across failure points (Opus §3.4 Medium, matching kscev.py)
    samples = kscev.PASS_SAMPLES
    int_row = intercept[pick]
    w_sum = float(int_row.sum())
    nz = np.flatnonzero(int_row > 1e-9)
    c_acc = 0.0
    for s_idx in nz:
        pt_s = np.clip(path[int(samples[s_idx]), :2], (0.0, 0.0), (FIELD_X, FIELD_Y))
        oop_s = _ssl_oop(scene, pt_s, consts)
        c_s = float(
            min(
                consts.value_cap,
                100.0 * float(_ssl_xt_opp(pt_s[0], pt_s[1])) * math.exp(consts.beta_c * oop_s) / consts.z_c,
            )
        )
        c_acc += float(int_row[s_idx]) * c_s
    arr_clip = np.clip(arrival, (0.0, 0.0), (FIELD_X, FIELD_Y))
    oop_arr = _ssl_oop(scene, arr_clip, consts)
    c_arr = float(
        min(
            consts.value_cap,
            100.0 * float(_ssl_xt_opp(arr_clip[0], arr_clip[1])) * math.exp(consts.beta_c * oop_arr) / consts.z_c,
        )
    )
    if w_sum > 1e-6:
        rem_w = max(0.0, 1.0 - w_sum)
        c = float((c_acc + rem_w * c_arr) / (w_sum + rem_w))
    else:
        c = c_arr
    at_s = int(samples[int(np.argmax(int_row))]) if w_sum > 0 else k_a
    loss_pt = np.clip(path[at_s, :2], (0.0, 0.0), (FIELD_X, FIELD_Y))
    oop = _ssl_oop(scene, loss_pt, consts)
    ev = p * v - (1.0 - p) * c

    # Causal tags (same rules as causal_tags.py, honoring SSL defense-area non-GK rule)
    if k_a > 0:
        xy = path[: k_a + 1, :2]
        z = path[: k_a + 1, 2]
        t_contest = kscev.SAMPLE_TIMES[: k_a + 1].copy()
        rec_team = kscev.Team(
            scene.attackers.pos[option.receiver_row : option.receiver_row + 1],
            scene.attackers.vel[option.receiver_row : option.receiver_row + 1],
            scene.attackers.top_speed[option.receiver_row : option.receiver_row + 1],
            scene.attackers.max_acc[option.receiver_row : option.receiver_row + 1],
            scene.attackers.max_dec[option.receiver_row : option.receiver_row + 1],
            scene.attackers.is_gk[option.receiver_row : option.receiver_row + 1],
        )
        t_rec = float(_ssl_reach_time_with_radius(rec_team, xy[-1:], consts.recv_reaction, consts.recv_reach)[0, 0])
        t_contest[-1] = max(t_contest[-1], t_rec)
    else:
        xy = path[:, :2]
        z = path[:, 2]
        t_contest = kscev.SAMPLE_TIMES[: len(path)]
    on_f = (xy[:, 0] >= 0.0) & (xy[:, 0] <= FIELD_X) & (xy[:, 1] >= 0.0) & (xy[:, 1] <= FIELD_Y)
    in_pl = np.logical_and.accumulate(on_f)
    in_pl[0] = False
    if len(scene.defenders):
        t_d = _ssl_reach_time_with_radius(scene.defenders, xy, consts.reaction, consts.def_reach)
        gk_m = scene.defenders.is_gk[:, None]
        legal = np.where(
            gk_m, ~in_own_defense_area(xy[:, 0], xy[:, 1])[None], ~in_any_defense_area(xy[:, 0], xy[:, 1])[None]
        )
        can = (z[None] <= consts.playable_height) & in_pl[None] & legal
        margins = np.where(can, t_d - t_contest[None], math.inf).min(axis=1)
        min_m = float(margins.min()) if np.isfinite(margins).any() else math.inf
        if min_m > CLEAR_MARGIN:
            obstacle = "clear"
        else:
            j = int(np.argmin(margins))
            obstacle = f"{def_names[j]}:{format_dt(min_m)}s"
    else:
        min_m = math.inf
        obstacle = "clear"

    beaten_pack = _ssl_defenders_beaten(scene, arrival, t_arr, consts, bypassed_only=True)
    upside = f"high:{beaten_pack}" if beaten_pack >= 1 else ("open" if pc >= OPEN_CONTROL else "low")
    downside = f"exposed:{oop}" if (oop >= 1 and loss_pt[0] < consts.threat_x) else "loss"
    truth = OptionTruth(p=p, v=v, c=c, ev=ev, is_shot=False, obstacle=obstacle, upside=upside, downside=downside)
    return SSLEval(truth=truth, margin=min_m)


# ---------------------------------------------------------------------------------------------------------------------
# Normalization of real SSL frames, real-pass extraction (Brier / AUC), and prompt rendering/verification
# ---------------------------------------------------------------------------------------------------------------------


def _r2(x: float) -> float:
    return float(f"{x:.2f}")


def normalize_ssl_frame(
    frame: SSLFrame,
    poss_team: int,
    holder_id: int,
    rng: np.random.Generator,
    consts: SSLConstants,
) -> tuple[kscev.Scene, list[str], list[str]] | None:
    """Normalize ``frame`` to attacking left-to-right on ``[0, 12] x [0, 9]`` with 2-decimal exact coords."""
    # Determine attacking sign: if poss_team defends positive half, it attacks -x -> flip (-x, -y)
    team_on_pos = frame.blue_on_positive_half if poss_team == 2 else (not frame.blue_on_positive_half)
    sign = -1.0 if team_on_pos else 1.0

    def to_field(rx: float, ry: float, rvx: float, rvy: float) -> tuple[float, float, float, float]:
        fx = float(np.clip(sign * rx + FIELD_X / 2.0, 0.05, FIELD_X - 0.05))
        fy = float(np.clip(sign * ry + FIELD_Y / 2.0, 0.05, FIELD_Y - 0.05))
        return _r2(fx), _r2(fy), _r2(sign * rvx), _r2(sign * rvy)

    # Drop off-field / sidelined robots instead of clipping them onto the touchline (Opus §3.4 Low)
    on_field_robots = [
        r for r in frame.robots if abs(r.x) <= FIELD_X / 2.0 + 0.15 and abs(r.y) <= FIELD_Y / 2.0 + 0.15
    ]
    att_list = [r for r in on_field_robots if r.team == poss_team]
    def_list = [r for r in on_field_robots if r.team != poss_team]
    holder_idx = next((i for i, r in enumerate(att_list) if r.robot_id == holder_id), None)
    if holder_idx is None or len(att_list) < 4 or len(def_list) < 4:
        return None
    holder = att_list[holder_idx]
    mates = [r for i, r in enumerate(att_list) if i != holder_idx]
    # Permute teammate and opponent ordering so prompt IDs T1.. and O1.. carry no slot bias
    mates = [mates[int(i)] for i in rng.permutation(len(mates))]
    opps = [def_list[int(i)] for i in rng.permutation(len(def_list))]

    att_gk_id = frame.blue_gk if poss_team == 2 else frame.yellow_gk
    def_gk_id = frame.yellow_gk if poss_team == 2 else frame.blue_gk
    att_ordered = [holder, *mates]
    att_gk = next((i for i, r in enumerate(att_ordered) if r.robot_id == att_gk_id), None)
    def_gk = next((i for i, r in enumerate(opps) if r.robot_id == def_gk_id), None)

    att_rows = [to_field(r.x, r.y, r.vx, r.vy) for r in att_ordered]
    def_rows = [to_field(r.x, r.y, r.vx, r.vy) for r in opps]
    ec = consts.to_engine_constants()
    scene = kscev.Scene(
        kscev.Team.build(
            np.array([[a[0], a[1]] for a in att_rows], float),
            np.array([[a[2], a[3]] for a in att_rows], float),
            gk=att_gk,
            consts=ec,
        ),
        kscev.Team.build(
            np.array([[d[0], d[1]] for d in def_rows], float),
            np.array([[d[2], d[3]] for d in def_rows], float),
            gk=def_gk,
            consts=ec,
        ),
        passer=0,
        offside_line=math.inf,
    )
    return scene, [f"T{k}" for k in range(1, len(mates) + 1)], [f"O{k}" for k in range(1, len(opps) + 1)]


def render_ssl_prompt(
    scene: kscev.Scene,
    t_names: Sequence[str],
    d_names: Sequence[str],
    options: Sequence[SSLOption],
) -> str:
    """Render one M8 robot soccer prompt in the football compact-table layout (2-decimal metres)."""
    you_p, you_v = scene.attackers.pos[0], scene.attackers.vel[0]
    lines = [
        SPORT_LINE,
        f"Field {FIELD_X:.1f}x{FIELD_Y:.1f} m (Division A). You attack left to right. Max kick {MAX_KICK_SPEED:.1f} m/s. Defense areas 1.8x3.6 m. Coordinates in m, speeds in m/s.",
        "You have the ball and pass or shoot now.",
        f"YOU {you_p[0]:.2f} {you_p[1]:.2f} {you_v[0]:+.2f} {you_v[1]:+.2f}"
        + (" GK" if scene.attackers.is_gk[0] else ""),
        "TEAMMATES",
        "id role x y vx vy pos_err vel_err age_s",
    ]
    for row_idx, name in enumerate(t_names, start=1):
        p, v = scene.attackers.pos[row_idx], scene.attackers.vel[row_idx]
        role = "GK" if scene.attackers.is_gk[row_idx] else "-"
        lines.append(f"{name} {role} {p[0]:.2f} {p[1]:.2f} {v[0]:+.2f} {v[1]:+.2f} 0.0 0.0 0.0")
    lines += ["OPPONENTS", "id role x y vx vy pos_err vel_err age_s"]
    for row_idx, name in enumerate(d_names):
        p, v = scene.defenders.pos[row_idx], scene.defenders.vel[row_idx]
        role = "GK" if scene.defenders.is_gk[row_idx] else "-"
        lines.append(f"{name} {role} {p[0]:.2f} {p[1]:.2f} {v[0]:+.2f} {v[1]:+.2f} 0.0 0.0 0.0")
    lines += ["OPTIONS", "id target aim_x aim_y type dist_m"]
    for k, opt in enumerate(options, start=1):
        if opt.aim is None:
            dist = math.hypot(FIELD_X - float(you_p[0]), GOAL_Y - float(you_p[1]))
            lines.append(f"{k} {opt.target} - - {opt.ball_type} {dist:.2f}")
        else:
            dist = math.hypot(opt.aim[0] - float(you_p[0]), opt.aim[1] - float(you_p[1]))
            lines.append(f"{k} {opt.target} {opt.aim[0]:.2f} {opt.aim[1]:.2f} {opt.ball_type} {dist:.2f}")
    lines.append("Choose the best option.")
    return "\n".join(lines)


def parse_ssl_prompt(
    prompt: str,
    consts: SSLConstants | None = None,
) -> tuple[kscev.Scene, list[str], list[str], list[SSLOption]]:
    """Parse an M8 prompt text back into exact scene objects for independent cross-verification."""
    consts = consts or SSLConstants()
    ec = consts.to_engine_constants()
    lines = prompt.strip().splitlines()
    if len(lines) < 10 or lines[0] != SPORT_LINE or lines[-1] != "Choose the best option.":
        raise ValueError("not a valid M8 SSL prompt")
    m_you = re.fullmatch(r"YOU (-?\d+\.\d\d) (-?\d+\.\d\d) ([+-]\d+\.\d\d) ([+-]\d+\.\d\d)( GK)?", lines[3])
    if m_you is None:
        raise ValueError(f"bad YOU line: {lines[3]!r}")
    att_pos = [[float(m_you.group(1)), float(m_you.group(2))]]
    att_vel = [[float(m_you.group(3)), float(m_you.group(4))]]
    att_gk: int | None = 0 if m_you.group(5) is not None else None
    def_pos: list[list[float]] = []
    def_vel: list[list[float]] = []
    def_gk: int | None = None
    t_names: list[str] = []
    d_names: list[str] = []

    idx_opp = lines.index("OPPONENTS")
    idx_opt = lines.index("OPTIONS")
    for line in lines[6:idx_opp]:
        toks = line.split(" ")
        if toks[1] == "GK":
            att_gk = len(att_pos)
        t_names.append(toks[0])
        att_pos.append([float(toks[2]), float(toks[3])])
        att_vel.append([float(toks[4]), float(toks[5])])
    for line in lines[idx_opp + 2 : idx_opt]:
        toks = line.split(" ")
        if toks[1] == "GK":
            def_gk = len(def_pos)
        d_names.append(toks[0])
        def_pos.append([float(toks[2]), float(toks[3])])
        def_vel.append([float(toks[4]), float(toks[5])])

    t_row = {name: i for i, name in enumerate(t_names, start=1)}
    options: list[SSLOption] = []
    for k, line in enumerate(lines[idx_opt + 2 : -1], start=1):
        toks = line.split(" ")
        if int(toks[0]) != k:
            raise ValueError(f"option id {toks[0]} != {k}")
        target, ax, ay, btype = toks[1], toks[2], toks[3], toks[4]
        if btype == "shot":
            options.append(SSLOption(target, "shot", None, None))
        else:
            options.append(SSLOption(target, btype, (float(ax), float(ay)), t_row[target]))

    scene = kscev.Scene(
        kscev.Team.build(np.array(att_pos, float), np.array(att_vel, float), gk=att_gk, consts=ec),
        kscev.Team.build(np.array(def_pos, float), np.array(def_vel, float), gk=def_gk, consts=ec),
        passer=0,
        offside_line=math.inf,
    )
    return scene, t_names, d_names, options


def verify_ssl_row(row: dict, consts: SSLConstants | None = None) -> list[str]:
    """Recompute every M8 label, causal tag, and defense-area invariant strictly from the printed prompt."""
    consts = consts or SSLConstants()
    errs: list[str] = []
    leaks = prompt_leaks(row["prompt"])
    if leaks:
        errs.append(f"{row['id']}: prompt leaks {leaks}")
    truth = [OptionTruth(**t) for t in row["truth"]]
    if not engine_answer_is_exact(truth):
        errs.append(f"{row['id']}: engine_answer_is_exact is False")
    if row["target"] != engine_answer(truth):
        errs.append(f"{row['id']}: target != engine_answer(truth)")
    bd = score(row["target"], truth, frozenset(row["listed_ids"]))
    if not bd.valid or bd.r_arith != 1.0 or bd.r_audit != 1.0 or bd.r_why != 1.0:
        errs.append(f"{row['id']}: score failed: {bd}")
    scene, _, d_names, options = parse_ssl_prompt(row["prompt"], consts)
    if len(options) != len(truth):
        errs.append(f"{row['id']}: parsed option count mismatch")
        return errs
    for k, (opt, t) in enumerate(zip(options, truth, strict=True), start=1):
        if opt.aim is not None and bool(in_any_defense_area(opt.aim[0], opt.aim[1])):
            errs.append(f"{row['id']} opt {k}: pass aim {opt.aim} inside defense area")
        ev = evaluate_ssl_option(scene, opt, d_names, consts)
        if ev is None:
            errs.append(f"{row['id']} opt {k}: infeasible on parsed scene")
            continue
        wt = ev.truth
        if (
            abs(t.p - wt.p) > 1e-9
            or abs(t.v - wt.v) > 1e-9
            or abs(t.c - wt.c) > 1e-9
            or abs(t.ev - wt.ev) > 1e-9
            or (t.obstacle, t.upside, t.downside) != (wt.obstacle, wt.upside, wt.downside)
        ):
            errs.append(f"{row['id']} opt {k}: recomputed {wt} != stored {t}")
    return errs


def extract_real_passes(
    frames: Sequence[SSLFrame],
    consts: SSLConstants,
    seed: int = 20261211,
) -> list[dict]:
    """Extract played passes with real received/not outcomes from official SSL match frames for P Brier/AUC."""
    rng = np.random.default_rng(seed)
    real_passes: list[dict] = []
    n = len(frames)
    i = 1
    while i < n - 8:
        f_prev, f_cur = frames[i - 1], frames[i]
        dt = f_cur.timestamp_s - f_prev.timestamp_s
        if not (0.02 <= dt <= 0.20):
            i += 1
            continue
        v_prev = math.hypot(f_prev.ball_vel[0], f_prev.ball_vel[1])
        v_cur = math.hypot(f_cur.ball_vel[0], f_cur.ball_vel[1])
        # Kick release: ball accelerates by >= 1.5 m/s to >= 2.2 m/s while a robot is within 0.35 m at f_prev
        if v_cur - v_prev < 1.5 or v_cur < 2.2 or v_cur > MAX_KICK_SPEED + 0.5:
            i += 1
            continue
        dists_prev = [(math.hypot(r.x - f_prev.ball_pos[0], r.y - f_prev.ball_pos[1]), r) for r in f_prev.robots]
        if not dists_prev:
            i += 1
            continue
        d_min, passer = min(dists_prev, key=lambda x: x[0])
        if d_min > 0.35:
            i += 1
            continue
        # Follow ball up to 3.0 s to find real outcome (teammate reception vs opponent interception vs out)
        origin_b = f_prev.ball_pos[:2]
        received: int | None = None
        outcome = "unknown"
        end_pos = origin_b
        max_z = f_cur.ball_pos[2]
        for j in range(i + 1, min(n, i + 45)):
            fj = frames[j]
            if fj.match != f_cur.match or fj.timestamp_s - f_cur.timestamp_s > 3.0:
                break
            max_z = max(max_z, fj.ball_pos[2])
            bx, by = fj.ball_pos[0], fj.ball_pos[1]
            pbx, pby = frames[j - 1].ball_pos[0], frames[j - 1].ball_pos[1]
            # Out of field
            if abs(bx) > FIELD_X / 2.0 + 0.05 or abs(by) > FIELD_Y / 2.0 + 0.05:
                if math.hypot(bx - origin_b[0], by - origin_b[1]) >= 1.0:
                    received = 0
                    outcome = "out_of_play"
                    end_pos = (bx, by)
                break
            travel = math.hypot(bx - origin_b[0], by - origin_b[1])
            if travel < 0.7:
                continue
            # Continuous segment-to-robot distance between frames j-1 and j catches fast 5 m/s contacts at exact 0.13 m radius
            seg_a = np.array([pbx, pby], float)
            seg_b = np.array([bx, by], float)
            near = [
                (_ssl_point_to_seg_dist(np.array([r.x, r.y], float), seg_a, seg_b), r)
                for r in fj.robots
                if not (r.team == passer.team and r.robot_id == passer.robot_id)
            ]
            if near:
                dn, toucher = min(near, key=lambda x: x[0])
                if dn <= SSL_CONTACT_RADIUS:
                    received = 1 if toucher.team == passer.team else 0
                    outcome = "received" if received == 1 else "intercepted"
                    end_pos = (toucher.x, toucher.y)
                    break
        if received is None:
            i += 2
            continue
        # Identify intended teammate along kick ray in normalized scene
        norm = normalize_ssl_frame(f_prev, passer.team, passer.robot_id, rng, consts)
        if norm is None:
            i += 4
            continue
        scene, t_names, d_names = norm
        team_on_pos = f_prev.blue_on_positive_half if passer.team == 2 else (not f_prev.blue_on_positive_half)
        sign = -1.0 if team_on_pos else 1.0
        kv = np.array([sign * f_cur.ball_vel[0], sign * f_cur.ball_vel[1]], float)
        kv_n = kv / max(float(np.hypot(*kv)), 1e-9)
        # Skip obvious shots aimed right at the goal mouth
        if kv_n[0] > 0.3:
            t_g = (FIELD_X - float(scene.ball[0])) / kv_n[0]
            y_at_g = float(scene.ball[1]) + t_g * kv_n[1]
            if abs(y_at_g - GOAL_Y) <= GOAL_HALF_WIDTH + 0.3 and float(scene.ball[0]) > 5.0:
                i += 5
                continue
        # Best teammate aligned within 25 deg of kick direction and outside defense areas
        best_mate = None
        best_align = 0.90  # cos(25.8 deg)
        for row_idx in range(1, len(scene.attackers)):
            mp = scene.attackers.pos[row_idx]
            if bool(in_any_defense_area(mp[0], mp[1])):
                continue
            dv = mp - scene.ball
            d_m = float(np.hypot(*dv))
            if d_m < 0.8:
                continue
            cos_a = float((dv @ kv_n) / d_m)
            if cos_a > best_align:
                best_align = cos_a
                best_mate = row_idx
        if best_mate is None:
            i += 4
            continue
        aim = (float(scene.attackers.pos[best_mate, 0]), float(scene.attackers.pos[best_mate, 1]))
        btype = "chip" if max_z > 0.18 else "ground"
        opt = SSLOption(t_names[best_mate - 1], btype, aim, best_mate)
        ev = evaluate_ssl_option(scene, opt, d_names, consts)
        if ev is not None:
            real_passes.append(
                {
                    "match": f_prev.match,
                    "timestamp_s": round(f_prev.timestamp_s, 3),
                    "passer_team": "blue" if passer.team == 2 else "yellow",
                    "passer_id": passer.robot_id,
                    "ball_type": btype,
                    "aim_x": aim[0],
                    "aim_y": aim[1],
                    "dist_m": round(
                        float(math.hypot(aim[0] - float(scene.ball[0]), aim[1] - float(scene.ball[1]))), 2
                    ),
                    "engine_p": round(ev.truth.p, 4),
                    "received": received,
                    "outcome": outcome,
                    "end_x": round(sign * end_pos[0] + FIELD_X / 2.0, 2),
                    "end_y": round(sign * end_pos[1] + FIELD_Y / 2.0, 2),
                }
            )
        i += 6  # step past this kick event
    return real_passes


def brier_and_auc(probs: Sequence[float], labels: Sequence[int]) -> tuple[float | None, float | None]:
    """Compute Brier score and exact ROC-AUC (Mann-Whitney U) without external dependencies."""
    if len(probs) == 0:
        return None, None
    p = np.asarray(probs, float)
    y = np.asarray(labels, int)
    brier = float(np.mean((p - y) ** 2))
    pos = p[y == 1]
    neg = p[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return round(brier, 4), None
    diff = pos[:, None] - neg[None, :]
    auc = float(np.mean((diff > 0).astype(float) + 0.5 * (diff == 0).astype(float)))
    return round(brier, 4), round(auc, 4)


def brier_ci_vs_constant(
    probs: Sequence[float],
    labels: Sequence[int],
    *,
    n_boot: int = 2000,
    seed: int = 20261211,
) -> dict[str, float | None]:
    """Compute Brier score, constant base-rate Brier, AUC, and 95% bootstrap CI of (brier - brier_base)."""
    brier, auc = brier_and_auc(probs, labels)
    if brier is None or len(probs) == 0:
        return {
            "brier": None,
            "brier_base_rate": None,
            "brier_delta_vs_base": None,
            "brier_delta_ci_low": None,
            "brier_delta_ci_high": None,
            "auc": None,
        }
    p = np.asarray(probs, float)
    y = np.asarray(labels, int)
    p_bar = float(y.mean())
    brier_base = float(np.mean((p_bar - y) ** 2))
    diffs = (p - y) ** 2 - (p_bar - y) ** 2
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    boot = diffs[idx].mean(axis=1)
    return {
        "brier": brier,
        "brier_base_rate": round(brier_base, 4),
        "brier_delta_vs_base": round(float(diffs.mean()), 4),
        "brier_delta_ci_low": round(float(np.quantile(boot, 0.025)), 4),
        "brier_delta_ci_high": round(float(np.quantile(boot, 0.975)), 4),
        "auc": auc,
    }


def _ssl_point_to_seg_dist(pt: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    denom = float(ab @ ab)
    if denom <= 1e-12:
        return float(np.hypot(*(pt - a)))
    t = float(np.clip(((pt - a) @ ab) / denom, 0.0, 1.0))
    return float(np.hypot(*(pt - (a + t * ab))))


def _ssl_printed_option_features(scene: kscev.Scene, options: Sequence[SSLOption]) -> np.ndarray:
    """Extract 8 purely prompt-visible features per SSL option for shortcut rules & CV depth-3 tree probe."""
    origin = scene.ball.astype(float)
    def_pos = scene.defenders.pos
    rows = []
    for opt in options:
        is_shot = 1.0 if opt.ball_type == "shot" else 0.0
        is_chip = 1.0 if opt.ball_type == "chip" else 0.0
        pt = np.array([FIELD_X, GOAL_Y], float) if opt.aim is None else np.array(opt.aim, float)
        dist = float(np.hypot(*(pt - origin)))
        aim_x = float(pt[0])
        aim_y_off = abs(float(pt[1]) - GOAL_Y)
        xt_val = float(_ssl_xt(pt[0], pt[1]))
        if len(def_pos) > 0:
            near_def = float(np.hypot(*(def_pos - pt).T).min())
            lane_clr = min(_ssl_point_to_seg_dist(def_pos[i], origin, pt) for i in range(len(def_pos)))
        else:
            near_def = 12.0
            lane_clr = 12.0
        rows.append([aim_x, aim_y_off, dist, xt_val, near_def, lane_clr, is_shot, is_chip])
    return np.asarray(rows, float)


def _ssl_rule_picks(row: dict, consts: SSLConstants | None = None) -> tuple[dict[str, int | None], np.ndarray]:
    """Compute all 11 audited SSL shortcut picks (truth + printed features matching football shortcut_rules.py)."""
    consts = consts or SSLConstants()
    truth = [OptionTruth(**t) for t in row["truth"]]
    k = len(truth)
    ps = [t.p for t in truth]
    vs = [t.v for t in truth]
    shots = [i for i, t in enumerate(truth) if t.is_shot]
    scene, _, _, opts = parse_ssl_prompt(row["prompt"], consts)
    feats = _ssl_printed_option_features(scene, opts)
    # feats: 0=aim_x, 1=aim_y_off, 2=dist, 3=xt, 4=near_def, 5=lane_clr, 6=is_shot, 7=is_chip
    picks: dict[str, int | None] = {
        "safest": int(np.argmax(ps)),
        "riskiest": int(np.argmin(ps)),
        "highest_v": int(np.argmax(vs)),
        "always_shoot": shots[0] if shots else None,
        "most_forward": int(np.argmax(feats[:, 0])),
        "highest_target_xt": int(np.argmax(feats[:, 3])),
        "most_open": int(np.argmax(feats[:, 4])),
        "nearest": int(np.argmin(feats[:, 2])),
        "farthest": int(np.argmax(feats[:, 2])),
        "first": 0,
        "last": k - 1,
    }
    return picks, feats


def ssl_shortcut_audit(
    rows: Sequence[dict],
    consts: SSLConstants | None = None,
) -> dict[str, dict[str, float | int | None]]:
    """Measure all 11 named SSL shortcut rules + possession-grouped 5-fold CV depth-3 decision tree probe."""
    consts = consts or SSLConstants()
    rules = (
        "safest",
        "riskiest",
        "highest_v",
        "always_shoot",
        "most_forward",
        "highest_target_xt",
        "most_open",
        "nearest",
        "farthest",
        "first",
        "last",
    )
    acc: dict[str, list[float]] = {r: [0.0, 0.0, 0.0, 0.0] for r in rules}
    feats_list: list[np.ndarray] = []
    truth_list: list[list[OptionTruth]] = []
    groups: list[int] = []
    for i_row, row in enumerate(rows):
        truth = [OptionTruth(**t) for t in row["truth"]]
        k = len(truth)
        evs = [t.ev for t in truth]
        sk = option_skill(evs)
        best = best_index(truth)
        cr = np.array([choice_reward(i, truth) for i in range(k)])
        picks, feats = _ssl_rule_picks(row, consts)
        feats_list.append(feats)
        truth_list.append(truth)
        groups.append(int(row.get("possession_id", i_row)))
        for r, idx in picks.items():
            if idx is None:
                continue
            a = acc[r]
            a[0] += 1.0
            a[1] += float(sk[idx])
            a[2] += float(idx == best)
            a[3] += float(cr[idx] - cr.mean())
    out: dict[str, dict[str, float | int | None]] = {
        r: {
            "n": int(a[0]),
            "skill": round(a[1] / a[0], 4) if a[0] else None,
            "top1": round(a[2] / a[0], 4) if a[0] else None,
            "credit": round(a[3] / a[0], 4) if a[0] else None,
        }
        for r, a in acc.items()
    }
    probe = cv_depth3_tree_probe(feats_list, truth_list, groups=groups)
    out["cv_depth3_tree_probe"] = {"n": len(rows), "skill": probe["skill"], "top1": probe["top1"], "credit": None}
    return out


def _classify_ssl(truth: Sequence[OptionTruth]) -> str:
    """Classify SSL items with ``SSL_TRAP_MARGIN = 0.25`` (Opus §3.4 Critical 2 & D5) and exact audit-verdict match."""
    p = np.array([o.p for o in truth])
    ev = np.array([o.ev for o in truth])
    p_disp = [round(float(x), 2) for x in p]
    if max(p_disp) - min(p_disp) < 0.05:
        return "neither"
    order = np.argsort(p, kind="stable")
    risky, safe = set(order[: len(truth) // 2].tolist()), set(order[len(truth) // 2 :].tolist())
    top2_safe = set(order[-2:].tolist())
    best = best_index(truth)
    spread = float(ev.max() - ev.min())
    if spread <= 1e-9:
        return "neither"
    est = [printed_estimate(o.p, o.v, o.c) for o in truth]
    aud = audit_fields(est)
    if (
        best in risky
        and aud.verdict == "chal"
        and p_disp[best] <= max(p_disp[i] for i in safe) - 0.02
        and ev[best] - max(ev[i] for i in safe) >= SSL_TRAP_MARGIN * spread
    ):
        return "trap"
    if (
        best in top2_safe
        and risky
        and p_disp[best] >= min(p_disp[i] for i in risky) + 0.02
        and ev[best] - max(ev[i] for i in risky) >= SSL_TRAP_MARGIN * spread
    ):
        return "safe"
    return "neither"


def _select_balanced_ssl(traps: list[dict], safes: list[dict], n_each: int, consts: SSLConstants) -> list[dict]:
    """Greedy balance + 1-for-1 swap polish driving all 11 rules and feature gradients near 0."""
    rules = (
        "safest",
        "riskiest",
        "highest_v",
        "always_shoot",
        "most_forward",
        "highest_target_xt",
        "most_open",
        "nearest",
        "farthest",
        "first",
        "last",
    )

    def vec(row: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        truth = [OptionTruth(**t) for t in row["truth"]]
        sk = option_skill([t.ev for t in truth])
        best = best_index(truth)
        picks, feats = _ssl_rule_picks(row, consts)
        sv, tv, nv = np.zeros(len(rules)), np.zeros(len(rules)), np.zeros(len(rules))
        for j, rname in enumerate(rules):
            idx = picks[rname]
            if idx is not None:
                sv[j], tv[j], nv[j] = float(sk[idx]), float(idx == best), 1.0
        f_scale = np.array([3.0, 2.5, 2.5, 0.05, 1.5, 1.5, 0.5, 0.5], float)
        z = (feats - feats.mean(axis=0)) / f_scale
        hi_x = (feats[:, 0] > 3.7).astype(float)
        mid_x = (feats[:, 0] > 6.5).astype(float)
        hi8_x = (feats[:, 0] > 8.0).astype(float)
        deep_x = (feats[:, 0] > 9.5).astype(float)
        open_d = (feats[:, 4] > 1.2).astype(float)
        open8_d = (feats[:, 4] > 0.8).astype(float)
        clr_hi = (feats[:, 5] > 0.6).astype(float)
        far_d = (feats[:, 2] > 4.6).astype(float)
        short_d = (feats[:, 2] < 2.8).astype(float)
        xt_hi = (feats[:, 3] > 0.025).astype(float)
        quads = np.column_stack(
            [
                hi_x,
                mid_x,
                hi8_x,
                deep_x,
                open_d,
                open8_d,
                clr_hi,
                xt_hi,
                short_d,
                hi_x * open_d,
                deep_x * open_d,
                hi8_x * open8_d,
                mid_x * clr_hi,
                xt_hi * clr_hi,
                hi_x * (1.0 - open_d) * far_d,
                hi_x * (1.0 - open_d) * (1.0 - far_d),
                (1.0 - hi_x) * feats[:, 7],
                feats[:, 6] * open_d,
                (1.0 - mid_x) * short_d,
                mid_x * short_d,
            ]
        )
        all_q = np.column_stack(
            [
                z,
                z[:, 0] * z[:, 5],
                z[:, 3] * z[:, 5],
                z[:, 3] * z[:, 4],
                z[:, 0] * z[:, 4],
                z[:, 5] ** 2,
                z[:, 4] ** 2,
                quads,
            ]
        )
        f_diff = (sk @ (all_q - all_q.mean(axis=0))) / max(len(sk), 1)
        return sv, tv, nv, f_diff

    tv_list = [vec(r) for r in traps]
    sv_list = [vec(r) for r in safes]

    def loss(s_sum: np.ndarray, t_sum: np.ndarray, n_sum: np.ndarray, f_sum: np.ndarray, n_cur: int) -> float:
        dn = np.maximum(n_sum, 1.0)
        m_sk = s_sum / dn
        m_t1 = t_sum / dn
        m_f = f_sum / max(n_cur, 1)
        return float(
            250000.0 * np.sum(np.maximum(0.0, np.abs(m_sk) - 0.075) ** 2)
            + 20.0 * np.sum(np.maximum(0.0, np.abs(m_sk) - 0.03))
            + 12.0 * np.sum(np.maximum(0.0, m_t1 - 0.28))
            + 6.0 * np.sum(m_sk * m_sk)
            + 1800.0 * np.sum(m_f * m_f)
        )

    picked: list[dict] = []
    used_t: set[int] = set()
    used_s: set[int] = set()
    used_poss: set[int] = set()
    s_tot, t_tot, n_tot = np.zeros(len(rules)), np.zeros(len(rules)), np.zeros(len(rules))
    f_tot = np.zeros(34)
    for _ in range(n_each):
        bi = min(
            (i for i in range(len(traps)) if i not in used_t and traps[i]["possession_id"] not in used_poss),
            key=lambda i: loss(
                s_tot + tv_list[i][0],
                t_tot + tv_list[i][1],
                n_tot + tv_list[i][2],
                f_tot + tv_list[i][3],
                len(picked) + 1,
            ),
        )
        used_t.add(bi)
        used_poss.add(traps[bi]["possession_id"])
        s_tot += tv_list[bi][0]
        t_tot += tv_list[bi][1]
        n_tot += tv_list[bi][2]
        f_tot += tv_list[bi][3]
        picked.append(traps[bi])
        bj = min(
            (j for j in range(len(safes)) if j not in used_s and safes[j]["possession_id"] not in used_poss),
            key=lambda j: loss(
                s_tot + sv_list[j][0],
                t_tot + sv_list[j][1],
                n_tot + sv_list[j][2],
                f_tot + sv_list[j][3],
                len(picked) + 1,
            ),
        )
        used_s.add(bj)
        used_poss.add(safes[bj]["possession_id"])
        s_tot += sv_list[bj][0]
        t_tot += sv_list[bj][1]
        n_tot += sv_list[bj][2]
        f_tot += sv_list[bj][3]
        picked.append(safes[bj])

    # Local 1-for-1 swap polish within traps and within safes, strictly preserving 1 decision per possession_id
    picked_t = list(used_t)
    picked_s = list(used_s)
    unused_t = [i for i in range(len(traps)) if i not in used_t]
    unused_s = [j for j in range(len(safes)) if j not in used_s]
    cur_l = loss(s_tot, t_tot, n_tot, f_tot, len(picked))
    for _ in range(8):
        improved = False
        for p_idx, cur_i in enumerate(picked_t):
            cur_pid = traps[cur_i]["possession_id"]
            bs, bt, bn, bf = (
                s_tot - tv_list[cur_i][0],
                t_tot - tv_list[cur_i][1],
                n_tot - tv_list[cur_i][2],
                f_tot - tv_list[cur_i][3],
            )
            best_u, best_l = None, cur_l - 1e-6
            for u_pos, cand_i in enumerate(unused_t):
                cpid = traps[cand_i]["possession_id"]
                if cpid != cur_pid and cpid in used_poss:
                    continue
                ll = loss(
                    bs + tv_list[cand_i][0],
                    bt + tv_list[cand_i][1],
                    bn + tv_list[cand_i][2],
                    bf + tv_list[cand_i][3],
                    len(picked),
                )
                if ll < best_l:
                    best_l, best_u = ll, u_pos
            if best_u is not None:
                cand_i = unused_t[best_u]
                used_poss.discard(cur_pid)
                used_poss.add(traps[cand_i]["possession_id"])
                unused_t[best_u] = cur_i
                picked_t[p_idx] = cand_i
                s_tot, t_tot, n_tot, f_tot = (
                    bs + tv_list[cand_i][0],
                    bt + tv_list[cand_i][1],
                    bn + tv_list[cand_i][2],
                    bf + tv_list[cand_i][3],
                )
                cur_l = best_l
                improved = True
        for p_idx, cur_j in enumerate(picked_s):
            cur_pid = safes[cur_j]["possession_id"]
            bs, bt, bn, bf = (
                s_tot - sv_list[cur_j][0],
                t_tot - sv_list[cur_j][1],
                n_tot - sv_list[cur_j][2],
                f_tot - sv_list[cur_j][3],
            )
            best_u, best_l = None, cur_l - 1e-6
            for u_pos, cand_j in enumerate(unused_s):
                cpid = safes[cand_j]["possession_id"]
                if cpid != cur_pid and cpid in used_poss:
                    continue
                ll = loss(
                    bs + sv_list[cand_j][0],
                    bt + sv_list[cand_j][1],
                    bn + sv_list[cand_j][2],
                    bf + sv_list[cand_j][3],
                    len(picked),
                )
                if ll < best_l:
                    best_l, best_u = ll, u_pos
            if best_u is not None:
                cand_j = unused_s[best_u]
                used_poss.discard(cur_pid)
                used_poss.add(safes[cand_j]["possession_id"])
                unused_s[best_u] = cur_j
                picked_s[p_idx] = cand_j
                s_tot, t_tot, n_tot, f_tot = (
                    bs + sv_list[cand_j][0],
                    bt + sv_list[cand_j][1],
                    bn + sv_list[cand_j][2],
                    bf + sv_list[cand_j][3],
                )
                cur_l = best_l
                improved = True
        if not improved:
            break
    return [traps[i] for i in picked_t] + [safes[j] for j in picked_s]


def _match_next_planner_kick(
    frames: Sequence[SSLFrame],
    frame_idx: int,
    poss_team: int,
    scene: kscev.Scene,
    options: Sequence[SSLOption],
) -> int | None:
    """Look ahead <= 2.0 s for the robot team's next kick and match its direction to a listed option (PRD §5.1)."""
    fr0 = frames[frame_idx]
    team_on_pos = fr0.blue_on_positive_half if poss_team == 2 else (not fr0.blue_on_positive_half)
    sign = -1.0 if team_on_pos else 1.0
    n = len(frames)
    kick_vec: np.ndarray | None = None
    for j in range(frame_idx + 1, min(n, frame_idx + 45)):
        fj = frames[j]
        if fj.match != fr0.match or (fj.timestamp_s - fr0.timestamp_s) > 2.0:
            break
        fp = frames[j - 1]
        dt = fj.timestamp_s - fp.timestamp_s
        if not (0.02 <= dt <= 0.25):
            continue
        vp = math.hypot(fp.ball_vel[0], fp.ball_vel[1])
        vc = math.hypot(fj.ball_vel[0], fj.ball_vel[1])
        if vc - vp >= 1.5 and vc >= 2.0:
            d_team = min(
                (math.hypot(r.x - fp.ball_pos[0], r.y - fp.ball_pos[1]) for r in fp.robots if r.team == poss_team),
                default=99.0,
            )
            if d_team <= 0.28:
                kv = np.array([sign * fj.ball_vel[0], sign * fj.ball_vel[1]], float)
                norm = float(np.hypot(*kv))
                if norm > 1e-6:
                    kick_vec = kv / norm
                break
    if kick_vec is None:
        return None

    origin = scene.ball.astype(float)
    best_idx: int | None = None
    best_cos = 0.927  # cos(22 deg)
    for idx, opt in enumerate(options):
        tgt = np.array([FIELD_X, GOAL_Y], float) if opt.aim is None else np.array(opt.aim, float)
        dv = tgt - origin
        dn = float(np.hypot(*dv))
        if dn < 1e-6:
            continue
        cos_a = float((dv @ kick_vec) / dn)
        if cos_a > best_cos:
            best_cos = cos_a
            best_idx = idx
    return best_idx


def generate_ssl_items_from_frames(
    frames: Sequence[SSLFrame],
    consts: SSLConstants,
    *,
    n: int = 200,
    seed: int = 20261211,
) -> list[dict]:
    """Generate ``n`` balanced M8 RoboCup SSL decisions: clean holder, 1 decision per possession, & planner match."""
    if n < 2 or n % 2 != 0:
        raise ValueError(f"n must be an even positive integer, got {n}")
    rng = np.random.default_rng(seed)
    n_each = n // 2

    # Clean possession frames (Opus §3.4 High 5):
    # - ball speed <= 1.0 m/s
    # - holder within 0.16 m, NO opponent within 0.35 m
    # - group into distinct possessions (possession_id) and keep ONE representative moment per possession!
    poss_moments: list[tuple[int, SSLFrame, int, int, int]] = []
    cur_poss_id = 0
    last_poss_key: tuple[str, int] | None = None
    last_poss_t = -1e9
    last_poss_xy = (0.0, 0.0)
    used_poss_in_moments: set[int] = set()

    for f_idx, fr in enumerate(frames):
        if math.hypot(fr.ball_vel[0], fr.ball_vel[1]) > SSL_HOLDER_MAX_BALL_SPEED:
            continue
        on_f = [r for r in fr.robots if abs(r.x) <= FIELD_X / 2.0 + 0.15 and abs(r.y) <= FIELD_Y / 2.0 + 0.15]
        if len(on_f) < 6:
            continue
        dists = [(math.hypot(r.x - fr.ball_pos[0], r.y - fr.ball_pos[1]), r) for r in on_f]
        d_min, holder = min(dists, key=lambda x: x[0])
        if d_min > SSL_HOLDER_MAX_DIST:
            continue
        opp_min = min((d for d, r in dists if r.team != holder.team), default=99.0)
        if opp_min < SSL_HOLDER_MIN_OPP_DIST:
            continue
        key = (fr.match, holder.team)
        if (
            last_poss_key != key
            or (fr.timestamp_s - last_poss_t) >= 4.0
            or math.hypot(fr.ball_pos[0] - last_poss_xy[0], fr.ball_pos[1] - last_poss_xy[1]) >= 3.0
        ):
            cur_poss_id += 1
        last_poss_key = key
        last_poss_t = fr.timestamp_s
        last_poss_xy = (fr.ball_pos[0], fr.ball_pos[1])
        if cur_poss_id not in used_poss_in_moments:
            used_poss_in_moments.add(cur_poss_id)
            poss_moments.append((f_idx, fr, holder.team, holder.robot_id, cur_poss_id))

    perm_m = [int(i) for i in rng.permutation(len(poss_moments))]
    traps_pass: list[dict] = []
    traps_shot: list[dict] = []
    safes: list[dict] = []
    trap_pass_cap = max(int(n_each * 4.5), 60)
    trap_shot_cap = max(int(n_each * 2.0), 30)
    safe_cap = max(n_each * 6, n_each + 100)

    for idx_m in perm_m:
        if len(traps_pass) >= trap_pass_cap and len(traps_shot) >= trap_shot_cap and len(safes) >= safe_cap:
            break
        f_idx, fr, pteam, hid, poss_id = poss_moments[idx_m]
        norm = normalize_ssl_frame(fr, pteam, hid, rng, consts)
        if norm is None:
            continue
        scene, t_names, d_names = norm
        origin = scene.ball.astype(float)
        pool: list[tuple[SSLOption, SSLEval]] = []
        if math.hypot(FIELD_X - float(origin[0]), GOAL_Y - float(origin[1])) <= 8.5:
            s_opt = SSLOption("goal", "shot", None, None)
            s_ev = evaluate_ssl_option(scene, s_opt, d_names, consts)
            if s_ev is not None:
                pool.append((s_opt, s_ev))
        for row_idx, name in enumerate(t_names, start=1):
            aim = (float(scene.attackers.pos[row_idx, 0]), float(scene.attackers.pos[row_idx, 1]))
            if bool(in_any_defense_area(aim[0], aim[1])):
                continue
            if math.hypot(aim[0] - float(origin[0]), aim[1] - float(origin[1])) < 1.0:
                continue
            btypes = ["ground", "chip"] if rng.random() < 0.65 else ["chip", "ground"]
            added = 0
            for btype in btypes:
                opt = SSLOption(name, btype, aim, row_idx)
                ev = evaluate_ssl_option(scene, opt, d_names, consts)
                if ev is not None and 0.005 <= ev.truth.p <= 0.99:
                    pool.append((opt, ev))
                    added += 1
                    if added >= 1 and rng.random() < 0.70:
                        break
        if len(pool) < 3:
            continue
        shot_items = [x for x in pool if x[0].ball_type == "shot"]
        pass_items = [x for x in pool if x[0].ball_type != "shot"]
        # Generate up to 3 distinct candidate option-set menus per possession (matching football RESAMPLES);
        # _select_balanced_ssl strictly enforces at most ONE decision per possession_id in the final output.
        added_this_poss = 0
        for _ in range(18):
            if added_this_poss >= 3:
                break
            k = int(rng.choice([3, 4, 5, 6], p=[0.20, 0.35, 0.30, 0.15]))
            k = min(k, len(pool))
            if k < 3:
                continue
            include_shot = bool(shot_items) and rng.random() < 0.75
            if include_shot and len(pass_items) >= k - 1:
                pick_p = [pass_items[int(i)] for i in rng.choice(len(pass_items), size=k - 1, replace=False)]
                subset = [shot_items[0], *pick_p]
            elif len(pass_items) >= k:
                subset = [pass_items[int(i)] for i in rng.choice(len(pass_items), size=k, replace=False)]
            else:
                subset = [pool[int(i)] for i in rng.choice(len(pool), size=k, replace=False)]
            perm = [int(i) for i in rng.permutation(len(subset))]
            subset = [subset[i] for i in perm]
            opts = [x[0] for x in subset]
            evals = [x[1] for x in subset]
            truth = [e.truth for e in evals]
            gap = ev_gap_share(truth)
            if gap < MIN_EV_GAP or not engine_answer_is_exact(truth):
                continue
            kind = _classify_ssl(truth)
            if kind == "neither":
                continue
            best_i = best_index(truth)
            best_is_shot = truth[best_i].is_shot
            if kind == "trap":
                if best_is_shot and len(traps_shot) >= trap_shot_cap:
                    continue
                if not best_is_shot and len(traps_pass) >= trap_pass_cap:
                    continue
            elif len(safes) >= safe_cap:
                continue
            prompt = render_ssl_prompt(scene, t_names, d_names, opts)
            target = engine_answer(truth)
            bd = score(target, truth, frozenset(d_names))
            if not (bd.valid and bd.r_arith == 1.0 and bd.r_audit == 1.0 and bd.r_why == 1.0):
                continue
            played_idx = _match_next_planner_kick(frames, f_idx, pteam, scene, opts)
            sk_vec = option_skill([t.ev for t in truth])
            feats_r = _ssl_printed_option_features(scene, opts)
            row = {
                "id": "",
                "domain": "robocup_ssl",
                "match": fr.match,
                "possession_id": poss_id,
                "timestamp_s": round(fr.timestamp_s, 3),
                "possessing_team": "blue" if pteam == 2 else "yellow",
                "kind": kind,
                "num_options": len(truth),
                "has_shot": any(t.is_shot for t in truth),
                "gap": gap,
                "played_option_idx": played_idx,
                "played_ev": round(truth[played_idx].ev, 4) if played_idx is not None else None,
                "played_skill": round(float(sk_vec[played_idx]), 4) if played_idx is not None else None,
                "system": SYSTEM_PROMPT,
                "prompt": prompt,
                "target": target,
                "truth": [asdict(t) for t in truth],
                "listed_ids": sorted(d_names),
                "option_types": [o.ball_type for o in opts],
                "_best_is_mf": best_i == int(np.argmax(feats_r[:, 0])),
                "_best_is_xt": best_i == int(np.argmax(feats_r[:, 3])),
            }
            if kind == "trap":
                (traps_shot if best_is_shot else traps_pass).append(row)
            else:
                safes.append(row)
            added_this_poss += 1

    traps = traps_pass + traps_shot
    if len(traps) < n_each or len(safes) < n_each:
        raise RuntimeError(f"insufficient M8 candidates: traps={len(traps)}, safes={len(safes)}, need {n_each} each")
    selected = _select_balanced_ssl(traps, safes, n_each, consts)
    order = [int(i) for i in rng.permutation(len(selected))]
    rows = []
    for idx, i in enumerate(order):
        r = {k_r: v_r for k_r, v_r in selected[i].items() if not k_r.startswith("_")}
        r["id"] = f"m8:{idx:04d}"
        rows.append(r)
    return rows


def write_ssl_dataset(
    log_paths: Sequence[Path],
    out_dir: Path,
    *,
    n: int = 200,
    seed: int = 20261211,
    tracker_source: str = "ER-FORCE",
) -> dict:
    """Parse official SSL match logs (single tracker source), measure kinematics, build & gate M8 + real_passes."""
    out_dir = Path(out_dir)
    from halo_sport.eval.sealed import refuse_sealed_overwrite  # noqa: PLC0415

    refuse_sealed_overwrite(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames: list[SSLFrame] = []
    used_logs: list[str] = []
    sources_seen: set[str] = set()
    for lp in log_paths:
        lp_frames = list(iter_ssl_log(Path(lp), min_dt_s=0.05, live_only=True, tracker_source=tracker_source))
        if not lp_frames and tracker_source != "auto":
            lp_frames = list(iter_ssl_log(Path(lp), min_dt_s=0.05, live_only=True, tracker_source="auto"))
        if lp_frames:
            used_logs.append(Path(lp).name)
            sources_seen.update(f.tracker_source for f in lp_frames if f.tracker_source)
            frames.extend(lp_frames)
    if not frames:
        raise RuntimeError(f"no live-play frames decoded from {log_paths}")

    consts, kin_stats = measure_log_kinematics(frames)
    rows = generate_ssl_items_from_frames(frames, consts, n=n, seed=seed)
    errs = [e for r in rows for e in verify_ssl_row(r, consts)]
    if errs:
        raise RuntimeError(f"M8 verification failed ({len(errs)} errors): {errs[:5]}")

    audit = ssl_shortcut_audit(rows, consts)
    chance_top1 = round(float(np.mean([1.0 / r["num_options"] for r in rows])), 4)
    if n >= 100:
        for rule, stats in audit.items():
            if rule == "cv_depth3_tree_probe":
                if stats["top1"] is not None and float(stats["top1"]) > chance_top1 + 0.12:
                    raise RuntimeError(f"M8 CV tree probe gate failed: {stats} (chance={chance_top1}); audit={audit}")
            elif stats["n"] and stats["skill"] is not None and abs(float(stats["skill"])) > 0.10:
                raise RuntimeError(f"M8 shortcut gate failed: {rule}={stats}; cv={audit.get('cv_depth3_tree_probe')}")

    real_passes = extract_real_passes(frames, consts, seed=seed)
    cal = brier_ci_vs_constant([p["engine_p"] for p in real_passes], [p["received"] for p in real_passes], seed=seed)

    items_path = out_dir / "items.jsonl"
    passes_path = out_dir / "real_passes.jsonl"
    items_path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    passes_path.write_text("".join(json.dumps(p, sort_keys=True) + "\n" for p in real_passes))

    opt_counts = dict(sorted(Counter(r["num_options"] for r in rows).items()))
    type_counts = dict(sorted(Counter(bt for r in rows for bt in r["option_types"]).items()))
    match_counts = dict(sorted(Counter(r["match"] for r in rows).items()))
    played_rows = [r for r in rows if r["played_option_idx"] is not None]
    planner_summary = {
        "matched_decisions": len(played_rows),
        "match_rate": round(len(played_rows) / len(rows), 4) if rows else 0.0,
        "mean_skill": round(float(np.mean([r["played_skill"] for r in played_rows])), 4) if played_rows else None,
        "top1_rate": round(
            float(
                np.mean(
                    [r["played_option_idx"] == best_index([OptionTruth(**t) for t in r["truth"]]) for r in played_rows]
                )
            ),
            4,
        )
        if played_rows
        else None,
    }
    manifest = {
        "benchmark": "M8_robocup_ssl",
        "generator": "halo_sport/robocup.py",
        "commit": git_commit_hash(),
        "seed": seed,
        "trap_margin": SSL_TRAP_MARGIN,
        "tracker_sources_used": sorted(sources_seen),
        "log_files": used_logs,
        "rulebook_citations": {
            "source": "Official RoboCup Small Size League Rules (https://robocup-ssl.github.io/ssl-rules)",
            "division_a_field": "Section 2.1.1 & 3.1: 12.0 x 9.0 m playing area, 11 vs 11 robots",
            "division_b_field": "Section 2.1.1 & 3.1: 9.0 x 6.0 m playing area, 6 vs 6 robots",
            "goal_and_defense_areas": "Section 2.1.3: Div-A goal 1.80 m wide x 0.16 m high; defense areas 3.60 m wide x 1.80 m deep",
            "defense_area_rule": "Section 8.2.2 / 8.2.3: only defending goalkeeper may touch ball inside own defense area; no pass aims inside either defense area and no non-GK interception inside either defense area",
            "kick_speed_and_chips": "Section 8.1.6: max 3D ball speed 6.5 m/s; both flat (ground) and unstretched chip kicks <= 6.5 m/s",
            "robot_size": "Section 3.2: max diameter 0.18 m, max height 0.15 m",
            "offside": "No offside rule in RoboCup SSL (omitted from rulebook)",
        },
        "xt_grid_source": "Football Wyscout xT grid (kscev.fitted_xt_grid()) scaled linearly to 12.0 x 9.0 m (PRD §6.5 fallback: 6 matches hold too few shots/goals to fit a 96-cell Markov xT grid without sparsity)",
        "measured_kinematics": kin_stats,
        "constants": asdict(consts),
        "counts": {
            "total": len(rows),
            "unique_possessions": len({r["possession_id"] for r in rows}),
            "trap": sum(r["kind"] == "trap" for r in rows),
            "safe": sum(r["kind"] == "safe" for r in rows),
            "option_counts": {str(k): v for k, v in opt_counts.items()},
            "option_types": type_counts,
            "matches": match_counts,
            "items_with_shot_option": sum(r["has_shot"] for r in rows),
        },
        "planner_comparison": planner_summary,
        "real_passes_calibration": {
            "count": len(real_passes),
            "contact_radius_m": SSL_CONTACT_RADIUS,
            "received_count": sum(p["received"] for p in real_passes),
            "received_rate": round(sum(p["received"] for p in real_passes) / len(real_passes), 4)
            if real_passes
            else None,
            **cal,
        },
        "invariants": {
            "min_ev_gap_share": round(min(r["gap"] for r in rows), 4),
            "prompt_leaks": sum(len(prompt_leaks(r["prompt"])) for r in rows),
            "verifier_disagreements": len(errs),
            "chance_top1": chance_top1,
            "one_decision_per_possession": len({r["possession_id"] for r in rows}) == len(rows),
        },
        "shortcut_audit": audit,
        "sha256": {
            "items.jsonl": sha256_file(items_path),
            "real_passes.jsonl": sha256_file(passes_path),
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point for generating the M8 RoboCup SSL transfer benchmark from official match logs."""
    ap = argparse.ArgumentParser(description="Generate M8 RoboCup SSL zero-shot transfer set")
    ap.add_argument("--logs", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261211)
    args = ap.parse_args(argv)
    manifest = write_ssl_dataset(args.logs, args.out, n=args.n, seed=args.seed)
    sys.stdout.write(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
