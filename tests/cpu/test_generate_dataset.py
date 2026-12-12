"""The decision generator (PRD §6.2): ball-carry moments, option order, filter counts and the trap/safe balance."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from halo_sport import generate_dataset as gd
from halo_sport import hidden_fact_sweep as hfs
from halo_sport import tag_verifier
from halo_sport import tracking_data as td
from halo_sport.decision import PerceptionConstants


def test_carry_frames_every_step_from_first_touch_to_before_the_kick():
    fps = 10.0
    controlled = np.zeros(100, bool)
    controlled[20:60] = True  # first touch at frame 20, kick at frame 60
    period = np.ones(100, int)
    step = max(1, int(round(gd.CARRY_STEP_S * fps)))
    assert gd.carry_frames(controlled, period, 60, fps) == list(range(20, int(60 - gd.CARRY_END_S * fps) + 1, step))
    assert gd.carry_frames(controlled, period, 60, fps)[-1] <= 60 - gd.CARRY_END_S * fps


def test_carry_frames_need_the_minimum_control_time_and_one_period():
    fps = 25.0
    controlled = np.zeros(200, bool)
    controlled[100:109] = True  # 0.36 s of control: too short
    period = np.ones(200, int)
    assert gd.carry_frames(controlled, period, 109, fps) == []
    controlled[50:109] = True
    period[80:] = 2  # the carry starts at the period change
    step = max(1, int(round(gd.CARRY_STEP_S * fps)))
    assert gd.carry_frames(controlled, period, 109, fps) == list(range(80, int(109 - gd.CARRY_END_S * fps) + 1, step))


def test_carry_moments_have_their_own_key():
    kick = gd.Moment("m", 30, 4, 1)
    carry = gd.Moment("m", 30, 4, 1, kind="carry")
    assert kick.key != carry.key
    assert gd.moment_counts([kick, carry, carry]) == {"skillcorner": {"kick": 1, "carry": 2}}


needs_data = pytest.mark.skipif(not (td.IDSSE / "").exists() or not td.SKILLCORNER.exists(),
                                reason="tracking data not available")  # fmt: skip


@needs_data
def test_option_order_is_shuffled_with_the_labels():
    found = gd.moments(gd.CALIBRATION, carries=False)
    consts = PerceptionConstants(key_samples=2)
    slots = []
    for k in np.random.default_rng(3).choice(len(found), 120, replace=False):
        d = gd.label(found[int(k)], int(k), consts)
        if d is None:
            continue
        for opt, po, key in zip(d.options, d.prompt_options, d.keys, strict=True):
            assert (po.target == "goal") == key.is_shot == (opt.aim is None)
        slots += [i for i, po in enumerate(d.prompt_options, start=1) if po.target == "goal"]
    assert len(slots) >= 5
    assert set(slots) != {1}


def test_scan_velocity_is_nan_where_a_player_is_missing():
    pos = np.zeros((10, 2, 2))
    pos[:, 0, 0] = np.arange(10.0)  # player 0 runs at 1 unit per frame
    pos[5, 1] = np.nan  # player 1 is missing at the window start
    tr = td.Tracking("idsse", "m", 10.0, np.ones(10, int), np.zeros((10, 3)), pos, np.ones((10, 2), bool),
                     np.zeros(2), np.zeros(2, int), np.zeros(2, bool), np.zeros(2))  # fmt: skip
    vel = gd.scan_velocity(tr, 8)
    assert np.allclose(vel[0], [10.0, 0.0])
    assert np.isnan(vel[1]).all()


@needs_data
def test_remembered_players_show_the_velocity_of_their_scan():
    found = gd.moments(gd.CALIBRATION, carries=False)
    consts = PerceptionConstants(key_samples=2)
    remembered = moving = 0
    for k in np.random.default_rng(5).choice(len(found), 30, replace=False):
        m = found[int(k)]
        frame = gd.true_frame(m)
        d = gd.label(m, int(k), consts)
        if d is None or frame.past_att_vel is None:
            continue
        for p in d.perception.players:
            if p.age_s > 0:
                scan = (frame.past_att_vel if p.team == "attackers" else frame.past_def_vel)[p.index]
                remembered += 1
                moving += p.vx != 0 or p.vy != 0
                if np.isfinite(scan).all():
                    assert (p.vx, p.vy) == (round(float(scan[0]), 1), round(float(scan[1]), 1))
    assert remembered > 0 and moving > remembered // 2


def test_drop_counts_per_filter_with_shares():
    reasons = [None, "fewer_than_2_options", "infeasible_option", "g_below_g_min", "g_below_g_min", "class_neither", None,
               "engine_answer_not_exact"]  # fmt: skip
    counts = gd.drop_counts(reasons, balance_dropped=1)
    assert [counts[f]["count"] for f in (*gd.FILTERS, gd.BALANCE_CAP)] == [1, 0, 1, 2, 1, 1, 1]
    assert counts["g_below_g_min"]["share"] == 2 / 8
    assert gd.drop_reason(None) == "fewer_than_2_options"


def test_a_printed_disc_that_misses_the_tracked_state_drops_the_decision():
    """decision.perceive records a disc that misses its tracked state; such a prompt states a wrong fact."""
    miss = SimpleNamespace(perception=SimpleNamespace(disc_misses=(("T3", 0, "position"),)))
    assert gd.drop_reason(miss) == gd.OUTSIDE_STATED_DISC == "tracked_state_outside_stated_disc"
    assert gd.OUTSIDE_STATED_DISC in gd.FILTERS
    counts = gd.drop_counts([None, gd.OUTSIDE_STATED_DISC])
    assert counts[gd.OUTSIDE_STATED_DISC] == {"unit": "moment", "count": 1, "share": 0.5}


def _rows(n: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        band = ("easy", "medium", "hard")[int(rng.integers(3))]
        trap_share = {"easy": 0.2, "medium": 0.5, "hard": 0.8}[band]  # the class depends on the band
        hidden = bool(rng.random() < (0.3 if band == "hard" else 0.1))
        out.append({"id": f"r{i}", "band": band, "kind": "trap" if rng.random() < trap_share else "safe",
                    "speeds_hidden": hidden, "offside": bool(rng.random() >= 0.15)})  # fmt: skip
    return out


def test_balance_is_50_50_in_every_band_and_keeps_the_shares():
    rows = _rows(4000, 1)
    for k in range(0, 200, 2):  # 100 counterfactual pairs
        rows[k]["pair_id"] = rows[k + 1]["pair_id"] = f"p{k}"
    kept, dropped = gd.balance(rows)
    assert dropped == len(rows) - len(kept) > 0
    report = gd.balance_report(kept)
    for band in ("easy", "medium", "hard"):
        assert abs(report[band]["trap"] - report[band]["safe"]) <= 1
        assert abs(report[band]["no_offside_share"] - 0.15) < 0.03
    assert report["all"]["trap"] == report["all"]["safe"] or abs(report["all"]["trap"] - report["all"]["safe"]) <= 3
    assert abs(report["all"]["hidden_speed_share"] - 0.15) < 0.03
    pairs = {}
    for r in kept:
        if "pair_id" in r:
            pairs[r["pair_id"]] = pairs.get(r["pair_id"], 0) + 1
    assert set(pairs.values()) <= {2}


@needs_data
def test_hidden_fact_sweep_moves_remembered_players_without_changing_the_texts():
    found = gd.moments(gd.CALIBRATION, carries=False)
    rows = [hfs._job((found[int(k)], 7919 * int(k))) for k in np.random.default_rng(2).choice(len(found), 6)]
    rows = [r for r in rows if r and "differs" in r]
    assert sum(hfs._moved(r) for r in rows) >= len(rows) - 1 >= 4
    assert all(r["differs"] == [] for r in rows)


# ---------------------------------------------------------------------------------------------------------------------
# Sharded generation: shards label disjoint jobs, the merge balances them into the corpus of one unsharded run
# ---------------------------------------------------------------------------------------------------------------------


def _fake_job(args) -> dict:
    """A stand-in for ``_job``: labels drawn from the job seed, a kept row and sometimes a counterfactual pair."""
    m, seed, _ = args
    rng = np.random.default_rng(seed)
    kept = bool(rng.random() < 0.7)
    out = {"moment": m.key, "seconds": 0.0, "kept": kept, "dropped": None if kept else "g_below_g_min",
           "kind": ("trap", "safe")[int(rng.integers(2))], "band": ("easy", "medium", "hard")[int(rng.integers(3))],
           "g": 0.5, "g_min": 0.08, "hidden": bool(rng.random() < 0.15), "offside": bool(rng.random() >= 0.15)}  # fmt: skip
    if kept:
        row = {"id": f"{m.key}:{seed}", "band": out["band"], "kind": out["kind"], "speeds_hidden": out["hidden"],
               "offside": out["offside"]}  # fmt: skip
        out["rows"] = [row]
        if rng.random() < 0.2:
            flips = bool(rng.random() < 0.6)
            out["pair"] = {"intervention": "blocker_shift", "flips": flips}
            twin = dict(row, id=f"{row['id']}:cf", kind=("trap", "safe")[int(rng.integers(2))])
            for r, role in ((row, "base"), (twin, "twin")):
                r |= {"pair_id": f"{row['id']}:pair", "pair_role": role, "choice_flips": flips}
            out["rows"].append(twin)
    return out


@pytest.fixture
def fake_generator(monkeypatch):
    found = [gd.Moment(m, 100 + 7 * k, k % 11, 1, kind=("kick", "carry")[k % 2])
             for k, m in enumerate(["J03WMX", "1874553"] * 60)]  # fmt: skip
    monkeypatch.setattr(gd, "moments", lambda matches, carries=True: found)
    monkeypatch.setattr(gd, "_job", _fake_job)
    monkeypatch.setattr(gd.shortcut_rules, "row_rules", _neutral_rules)


def _neutral_rules(row: dict):
    """The fake rows have no prompt: every rule scores the average option and never picks the best."""
    rules = gd.shortcut_rules
    skill = dict.fromkeys(rules.RULES, 0.0) | {"shoot": None}
    top1 = dict.fromkeys(rules.RULES, False) | {"shoot": None}
    return rules.RowRules(skill, top1, dict(skill), ("all", "pass_only", row["band"]))


def _strip(path) -> list[dict]:
    return [{k: v for k, v in json.loads(line).items() if k != "seconds"} for line in path.open()]


def _same_corpus(a, b) -> None:
    assert (a / "rows.jsonl").read_text() == (b / "rows.jsonl").read_text()
    assert _strip(a / "decisions.jsonl") == _strip(b / "decisions.jsonl")
    ma, mb = (json.loads((d / "manifest.json").read_text()) for d in (a, b))
    for m in (ma, mb):
        m.pop("cpu_seconds_per_moment")
        m.pop("shards")
    assert ma == mb


def test_two_shards_merged_equal_one_unsharded_run(fake_generator, tmp_path):
    consts = PerceptionConstants(key_samples=4, antithetic=True)
    one = gd.run(gd.CALIBRATION, 40, 1, tmp_path, consts, 3, True, commit="abc")
    shards = []
    for i in range(2):
        d = tmp_path / f"s{i}"
        d.mkdir()
        gd.run_shard(gd.CALIBRATION, 40, 1, d, consts, 3, True, i, 2, commit="abc")
        shards.append(d)
    merged = gd.merge(shards[::-1], tmp_path / "merged")  # the order of the directories does not matter
    _same_corpus(tmp_path, tmp_path / "merged")
    assert one["rows_written"] == merged["rows_written"] > 0
    assert one["pairs"]["written"] > 0 and one["drops"]["balance_cap"]["count"] > 0
    assert (merged["engine_commit"], merged["key_samples"], merged["antithetic"], merged["se_mult"]) == ("abc", 4, True,
                                                                                                         3.0)  # fmt: skip
    assert [s["shard"] for s in merged["shards"]] == [0, 1] and sum(s["jobs"] for s in merged["shards"]) == 80
    jobs = [[json.loads(line)["job"] for line in (d / gd.LABELLED_FILE).open()] for d in shards]
    assert not set(jobs[0]) & set(jobs[1])
    for part in jobs:  # a base moment (even job) and its mirror (the next job) share a shard
        assert all((k ^ 1) in part for k in part)


def test_merge_refuses_a_missing_shard_another_run_and_duplicate_ids(fake_generator, tmp_path):
    consts = PerceptionConstants(key_samples=4, antithetic=True)
    dirs = [tmp_path / f"s{i}" for i in range(3)]
    for i, d in enumerate(dirs):
        d.mkdir()
        gd.run_shard(gd.CALIBRATION, 30, 1, d, consts, 3, True, i, 3, commit="abc")
    with pytest.raises(ValueError, match="not exactly"):
        gd.merge(dirs[:2], tmp_path / "m")
    with pytest.raises(ValueError, match="not exactly"):
        gd.merge([dirs[0], dirs[0], dirs[1]], tmp_path / "m")
    info = json.loads((dirs[2] / gd.SHARD_FILE).read_text())
    (dirs[2] / gd.SHARD_FILE).write_text(json.dumps(info | {"engine_commit": "other"}))
    with pytest.raises(ValueError, match="engine_commit"):
        gd.merge(dirs, tmp_path / "m")
    (dirs[2] / gd.SHARD_FILE).write_text(json.dumps(info))
    lines = [json.loads(x) for x in (dirs[1] / gd.LABELLED_FILE).open()]
    with_rows = [r for r in lines if r.get("rows")]
    with_rows[1]["rows"][0]["id"] = with_rows[0]["rows"][0]["id"]
    (dirs[1] / gd.LABELLED_FILE).write_text("".join(json.dumps(r) + "\n" for r in lines))
    with pytest.raises(ValueError, match="duplicate row ids"):
        gd.merge(dirs, tmp_path / "m")


@needs_data
def test_two_shards_equal_one_run_on_real_moments(tmp_path):
    consts = PerceptionConstants(key_samples=4, antithetic=True)
    gd.run(gd.CALIBRATION, 6, 1, tmp_path, consts, 5, True, commit="abc")
    dirs = [tmp_path / f"s{i}" for i in range(2)]
    for i, d in enumerate(dirs):
        d.mkdir()
        gd.run_shard(gd.CALIBRATION, 6, 1, d, consts, 5, True, i, 2, commit="abc")
    gd.merge(dirs, tmp_path / "merged")
    _same_corpus(tmp_path, tmp_path / "merged")


def test_moments_keep_only_frames_where_the_kicker_is_present():
    """A carry frame with the kicker off the pitch crashed a whole shard (1959846:58045:c)."""
    found = gd.moments(["1959846"])
    assert found
    assert all(gd.track(m.match).present(m.frame)[m.kicker] for m in found)
    assert not any(m.frame == 58045 and m.kicker == 13 for m in found)


# ---------------------------------------------------------------------------------------------------------------------
# Codex round 2: one physical group per shard, no repeated scene
# ---------------------------------------------------------------------------------------------------------------------


def test_unique_moments_keep_one_moment_per_scene_and_prefer_the_kick():
    carry = gd.Moment("m", 30, 4, 1, kind="carry")
    kick = gd.Moment("m", 30, 7, 1)
    other = gd.Moment("m", 40, 4, 1)
    assert gd.unique_moments([carry, other, kick, other]) == [other, kick]


def test_every_group_falls_in_one_shard_even_with_repeated_scenes(monkeypatch):
    """At seed 3 two J03WPY scenes (41756, 41786) were found twice and fell in two shards (Codex round 2)."""
    found = [gd.Moment("J03WPY", 41756, 3, 1), gd.Moment("J03WPY", 41756, 3, 1, kind="carry")] * 3
    found += [gd.Moment("J03WPY", 1000 + k, 3, 1) for k in range(40)]
    monkeypatch.setattr(gd, "moments", lambda matches, carries=True: gd.unique_moments(found))
    _, jobs = gd.corpus_jobs(["J03WPY"], len(found), PerceptionConstants(), 3, True)
    groups = [(m.match, m.frame) for m, _, _ in jobs]
    assert len(groups) == 2 * len(set(groups))  # each scene once, with its mirror
    for shards in (2, 3, 64):
        owner: dict = {}
        for m, _, _ in jobs:
            owner.setdefault((m.match, m.frame), set()).add(gd.shard_of(m, shards))
        assert all(len(s) == 1 for s in owner.values())


@needs_data
def test_real_moments_repeat_no_scene():
    found = gd.moments(["J03WPY"])
    groups = [(m.match, m.frame) for m in found]
    assert len(groups) == len(set(groups))


def _unit(key: str, kind: str, n: int, band: str = "easy") -> list[dict]:
    rows = [{"id": f"{key}{i}", "band": band, "kind": kind, "offside": True, "speeds_hidden": False} for i in range(n)]
    if n == 2:
        for r in rows:
            r["pair_id"] = key
    return rows


def test_balance_is_exactly_50_50_when_only_pairs_hold_the_excess():
    """Codex round 2 fixture: pairs A, X (traps), Y (safe) and one safe single kept 4 traps and 3 safe cases."""
    rows = _unit("A", "trap", 2) + _unit("s", "safe", 1) + _unit("X", "trap", 2) + _unit("Y", "safe", 2)
    kept, dropped = gd.balance(rows)
    kinds = [r["kind"] for r in kept]
    assert kinds.count("trap") == kinds.count("safe") == 2 and dropped == 3
    pairs: dict = {}
    for r in kept:
        pairs[r.get("pair_id")] = pairs.get(r.get("pair_id"), 0) + 1
    assert all(n == 2 for k, n in pairs.items() if k)


def test_balance_does_not_depend_on_the_hash_seed():
    """The same rows kept pairs A and C under one PYTHONHASHSEED and B and C under another (Codex round 2)."""
    code = ("from halo_sport import generate_dataset as gd\n"
            "rows=[dict(id=k+str(i),pair_id=k,band='easy',kind=c,offside=True,speeds_hidden=False)"
            " for k,c in (('A','trap'),('B','trap'),('C','safe')) for i in range(2)]\n"
            "print([r['id'] for r in gd.balance(rows)[0]])")  # fmt: skip
    out = {subprocess.run([sys.executable, "-c", code], env={**os.environ, "PYTHONHASHSEED": str(h)},
                          capture_output=True, text=True, check=True).stdout for h in range(1, 7)}  # fmt: skip
    assert len(out) == 1


def test_balance_is_exact_in_every_band_on_random_pairs():
    for seed in range(20):
        rows = _rows(300, seed)
        rng = np.random.default_rng(seed)
        for k in range(0, 120, 2):
            rows[k]["pair_id"] = rows[k + 1]["pair_id"] = f"p{k}"
            rows[k + 1]["band"] = rows[k]["band"] if rng.random() < 0.7 else rows[k + 1]["band"]
        kept, _ = gd.balance(rows)
        report = gd.balance_report(kept)
        assert all(report[b]["trap"] == report[b]["safe"] for b in ("easy", "medium", "hard"))
        assert gd.balance(rows) == (kept, len(rows) - len(kept))


def test_drop_shares_count_moments_and_rows_separately():
    """Dropping four rows of two moments was reported as a 200% drop share (Codex round 2)."""
    counts = gd.drop_counts([None, None], balance_dropped=4, rows=4)
    assert counts[gd.BALANCE_CAP] == {"unit": "row", "count": 4, "share": 1.0}
    assert all(counts[f]["unit"] == "moment" for f in gd.FILTERS)
    assert all(c["share"] is None or 0 <= c["share"] <= 1 for c in counts.values())


def test_merge_refuses_shards_with_other_perception_constants(fake_generator, tmp_path):
    """Shards with hidden-speed priors of 1 and 5 m/s merged silently, and the manifest named neither (Codex round 2)."""
    dirs = [tmp_path / f"s{i}" for i in range(2)]
    for i, (d, sigma) in enumerate(zip(dirs, (1.0, 5.0), strict=True)):
        d.mkdir()
        consts = PerceptionConstants(key_samples=4, antithetic=True, hidden_speed_sigma=sigma)
        gd.run_shard(gd.CALIBRATION, 20, 1, d, consts, 3, True, i, 2, commit="abc")
    with pytest.raises(ValueError, match="perception"):
        gd.merge(dirs, tmp_path / "m")
    consts = PerceptionConstants(key_samples=4, antithetic=True, hidden_speed_sigma=5.0)
    (tmp_path / "one").mkdir()
    manifest = gd.run(gd.CALIBRATION, 20, 1, tmp_path / "one", consts, 3, True, commit="abc")
    assert manifest["perception"]["hidden_speed_sigma"] == 5.0


def test_dirty_check_covers_the_whole_label_path():
    root = Path(gd.__file__).resolve().parent.parent
    need = ["generate_dataset.py", "options.py", "reward.py", "tracking_data.py", "gate1a_movement.py", "decision.py",
            "causal_tags.py", "tag_verifier.py", "kscev.py", "event_trees.py", "movement.py", "fitted"]  # fmt: skip
    assert all(f"halo_sport/{n}" in gd.ENGINE_FILES for n in need)
    assert all((root / f).exists() for f in gd.ENGINE_FILES)


def _track_with(detected: np.ndarray, pos: np.ndarray, ball: np.ndarray) -> td.Tracking:
    n, m = detected.shape
    return td.Tracking("idsse", "m", 10.0, np.ones(n, int), ball, pos, detected, np.arange(m), np.zeros(m, int),
                       np.zeros(m, bool), np.zeros(m))  # fmt: skip


def test_detection_rule_needs_the_kicker_and_every_player_near_the_ball():
    pos = np.array([[[50.0, 30.0], [60.0, 30.0], [90.0, 30.0]]])
    ball = np.array([[50.5, 30.0, 0.0]])
    assert gd.detected_scene(_track_with(np.array([[True, True, False]]), pos, ball), 0, 0)  # far player off camera
    assert not gd.detected_scene(_track_with(np.array([[True, False, True]]), pos, ball), 0, 0)  # 10 m away
    assert not gd.detected_scene(_track_with(np.array([[False, True, True]]), pos, ball), 0, 0)  # the kicker


@needs_data
def test_skillcorner_moments_meet_the_detection_rule_and_rows_log_the_extrapolated_share():
    """2,816 kick and 2,969 carry SkillCorner moments failed the detection rule (Codex round 2)."""
    found = gd.moments(["1874553"])
    assert found and all(gd.detected_scene(gd.track(m.match), m.frame, m.kicker) for m in found)
    consts = PerceptionConstants(key_samples=2)
    shares = []
    for m in found[:40:4]:
        d = gd.label(m, 3, consts)
        if d is not None:
            shares.append(gd.render_row(d, "compact", 3)["extrapolated_share"])
    assert shares and all(0 <= s < 1 for s in shares)


def test_kick_is_the_ball_speed_jump_with_the_kicker_close():
    n = 60
    ball = np.zeros((n, 3))
    ball[:, 0] = 50.0
    ball[30:, 0] = 50.0 + 2.0 * np.arange(n - 30)  # the ball leaves at 20 m/s at frame 30
    pos = np.full((n, 2, 2), 80.0)
    pos[:, 0] = ball[:, :2]
    pos[30:, 0] = ball[30, :2]  # player 0 kicks and stays
    tr = _track_with(np.ones((n, 2), bool), pos, ball)
    rise = gd.ball_rise(tr)
    assert abs(gd._kick_near(tr, rise, 40, 0) - 30) <= 2  # the event time stamp is 1 s late
    assert gd._kick_near(tr, rise, 40, 1) is None  # player 1 is 30 m from the ball


@needs_data
def test_moments_come_from_every_real_pass_and_shot():
    """None of 455 real shot releases entered the moment list, which held only completed passes and clean
    interceptions (Codex round 2; PRD §6.2: the frame 0.2 s before a real pass or shot)."""
    releases = [r for m in gd.CALIBRATION for r in gd.real_releases(m)]
    shots = [r for r in releases if r.event == "shot"]
    assert len(shots) >= 200
    found = {(m.match, m.frame) for m in gd.moments(gd.CALIBRATION, carries=False)}
    lead = {m: int(round(gd.LEAD_S * gd.track(m).fps)) for m in gd.CALIBRATION}
    assert sum((r.match, r.frame - lead[r.match]) in found for r in shots) >= 100


def test_flip_quota_keeps_at_least_half_of_the_pairs_flipping():
    """The generator had no 50% choice-flip check (PRD §6.2; Codex round 2)."""
    rows = []
    for k, flips in enumerate([False, True, False, False, True, False]):
        for role in ("base", "twin"):
            rows.append({"id": f"r{k}{role}", "pair_id": f"p{k}", "pair_role": role, "choice_flips": flips,
                         "intervention": "blocker_shift", "moved_player": None})  # fmt: skip
    rows.append({"id": "single"})
    kept, dropped = gd.flip_quota(rows)
    twins = [r for r in kept if r.get("pair_role") == "twin"]
    assert dropped == 2 and len(twins) == 4 and sum(r["choice_flips"] for r in twins) == 2
    assert [r["id"] for r in kept if "pair_id" not in r] == ["r3base", "r5base", "single"]


@pytest.fixture(scope="module")
def offside_decisions():
    found = gd.moments(td.IDSSE_MATCHES[:2])
    out = []
    for k in np.random.default_rng(4).choice(len(found), 200, replace=False):
        d = gd.label(found[int(k)], int(k), PerceptionConstants(key_samples=2), offside=True)
        if d is not None:
            out.append((d, int(k)))
        if len(out) == 40:
            break
    return out


@needs_data
def test_offside_shift_moves_a_receiver_and_keeps_the_options(offside_decisions):
    """The offside shift moved a defender; PRD §6.2 shifts a receiver ~4 m across the offside line (Codex round 2)."""
    consts = PerceptionConstants(key_samples=2)
    shifted = 0
    for d, seed in offside_decisions:
        receivers = {(p.team, p.index) for p in gd._receivers(d)}
        frame = gd.true_frame(d.moment)
        for new, offside, player, keep_options, _ in gd.interventions(d, frame, "offside_line_shift",
                                                                   np.random.default_rng(0)):  # fmt: skip
            assert player in receivers and keep_options and offside
            twin = gd.label_frame(d.moment, new, seed, consts, offside, (d.options, d.prompt_options))
            assert twin.prompt_options == d.prompt_options and twin.options == d.options
            shifted += 1
    assert shifted > 0


@needs_data
def test_a_position_shift_must_not_change_the_other_shown_fields(offside_decisions):
    """One position shift also changed the shown velocity and uncertainty, and passed (Codex round 2)."""
    d = next(d for d, _ in offside_decisions if any(p.age_s == 0 for p in d.perception.players))
    i, p = next((i, p) for i, p in enumerate(d.perception.players) if p.age_s == 0)
    for change, ok in (({"x": p.x + 3}, True), ({"vx": p.vx + 1}, True), ({"x": p.x + 3, "pos_err": p.pos_err + 0.4},
                       False), ({"x": p.x + 3, "vx": p.vx + 1}, False)):  # fmt: skip
        players = list(d.perception.players)
        players[i] = replace(p, **change)
        twin = replace(d, perception=replace(d.perception, players=tuple(players)))
        assert gd.only_shown_change(d, twin, (p.team, p.index)) is ok


@needs_data
def test_every_written_row_passes_the_verifier_and_a_disagreement_drops_the_moment(monkeypatch):
    """No caller ran tag_verifier on written rows (Codex round 2)."""
    found = gd.moments(td.IDSSE_MATCHES[:1], carries=False)
    consts = PerceptionConstants(key_samples=4, antithetic=True)
    jobs = [(found[int(k)], int(k), consts) for k in np.random.default_rng(1).choice(len(found), 40, replace=False)]
    kept = None
    for job in jobs:
        out = gd._job(job)
        if out["kept"]:
            kept = job
            assert all(tag_verifier.verify_written(r["prompt"], r["target"]) == [] for r in out["rows"])
            break
    assert kept is not None
    monkeypatch.setattr(tag_verifier, "verify_written", lambda prompt, target: ["option 1: obstacle"])
    out = gd._job(kept)
    assert not out["kept"] and out["dropped"] == gd.VERIFIER and "rows" not in out
    assert gd.drop_counts([out["dropped"]])[gd.VERIFIER] == {"unit": "moment", "count": 1, "share": 1.0}


def _fake_decision(best: int, n: int = 4, moved: float = 0.0):
    keys = [SimpleNamespace(ev=float(j == best) + (0.01 * moved if j == n - 1 else 0.0)) for j in range(n)]
    return SimpleNamespace(keys=keys, options=[None] * n, prompt_options=[None] * n, moment=None)


def _fake_search(monkeypatch, flip_from: float | None):
    """``counterfactual`` over fake changes of sizes 1/3 .. 2: the twin flips from ``flip_from`` on (never: None)."""
    sizes = [1 / 3, 2 / 3, 1.0, 4 / 3, 2.0]
    labelled = []

    def fake_interventions(d, frame, kind, rng):
        if kind == "blocker_shift":
            yield from ((("frame", s), True, ("opponents", 1), False, s) for s in sizes)

    def fake_label(m, frame, seed, consts, offside=None, fixed=None):
        labelled.append((frame[1], consts.key_samples))
        flips = flip_from is not None and frame[1] >= flip_from
        return _fake_decision(1 if flips else 0, moved=frame[1])

    monkeypatch.setattr(gd, "true_frame", lambda m: None)
    monkeypatch.setattr(gd, "interventions", fake_interventions)
    monkeypatch.setattr(gd, "label_frame", fake_label)
    monkeypatch.setattr(gd, "only_shown_change", lambda base, twin, player: True)
    monkeypatch.setattr(gd, "keep", lambda d: True)
    twin = gd.counterfactual(_fake_decision(0), 5, PerceptionConstants(key_samples=48, antithetic=True),
                             np.random.default_rng(5))  # fmt: skip
    return twin, labelled


def test_twin_search_takes_the_smallest_flipping_size(monkeypatch):
    """Twins rarely flipped the best option, so the 50% flip quota left about no pairs."""
    twin, labelled = _fake_search(monkeypatch, 1.0)
    assert twin.flips and twin.size == 1.0 and twin.intervention == "blocker_shift"
    assert [k for _, k in labelled].count(48) == 1  # every candidate screened cheaply, one confirmed
    assert all(k == gd.SCREEN_SAMPLES for _, k in labelled[:-1])


def test_twin_search_falls_back_to_the_smallest_non_flip(monkeypatch):
    twin, _ = _fake_search(monkeypatch, None)
    assert not twin.flips and twin.size == 1 / 3


def test_a_downside_tag_against_the_sign_of_the_printed_c_drops_the_decision():
    """The shot downside tag reads C of the displayed scene; the printed c is the mean over hidden samples."""
    key = SimpleNamespace(c=0.04, is_shot=True)  # prints as c = 0.0
    tag = SimpleNamespace(downside="net_pos")
    assert not gd.tag_c_sign_ok(SimpleNamespace(keys=[key], tags=[tag]))
    assert gd.tag_c_sign_ok(SimpleNamespace(keys=[SimpleNamespace(c=-0.06, is_shot=True)], tags=[tag]))
    loss = SimpleNamespace(downside="loss")
    assert not gd.tag_c_sign_ok(SimpleNamespace(keys=[SimpleNamespace(c=-0.2, is_shot=True)], tags=[loss]))
    assert gd.tag_c_sign_ok(SimpleNamespace(keys=[SimpleNamespace(c=-0.2, is_shot=False)], tags=[loss]))
    assert gd.TAG_C_SIGN in gd.drop_counts([gd.TAG_C_SIGN])

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
