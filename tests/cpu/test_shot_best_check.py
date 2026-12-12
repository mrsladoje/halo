"""Gate 1a check 11, the shot-best share (PRD §6.1): the bar passes a planted realistic engine and fails each planted
defect (too many shots overall, too many far shots, a rise across bands, a flat curve, a failed always-shoot test);
records are recomputed from their own counts. Synthetic counts only."""

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from halo_sport import gate1a_movement as g
from halo_sport import shot_best_check as sb

CAL = ["J03WMX", "J03WN1", "J03WOH", "1874553", "1886347", "1899585", "1925299", "1927964"]


def _counts(shares: list[float], n_per_match: int = 12, seed: int = 0) -> dict[str, list[list[int]]]:
    """Per calibration match, ``n_per_match`` decisions in each band 5-10 to 30-35, shot best drawn at the given
    shares (matches differ by sampling noise, as real ones do)."""
    rng = np.random.default_rng(seed)
    out = {}
    for m in CAL:
        rows = [[0, 0]] + [[int(rng.binomial(n_per_match, s)), n_per_match] for s in shares]
        out[m] = rows + [[0, 0]] * (len(sb.BANDS) - len(rows))
    return out


GOOD = [0.6, 0.45, 0.3, 0.2, 0.12, 0.08]  # 5-10 ... 30-35 m


def test_bands_are_5m_from_0_to_35_and_one_open_band():
    assert sb.BANDS == ("0-5", "5-10", "10-15", "15-20", "20-25", "25-30", "30-35", "35+")
    assert [sb.band_index(d) for d in (0.0, 4.99, 5.0, 29.99, 30.0, 34.9, 35.0, 80.0)] == [0, 0, 1, 5, 6, 6, 7, 7]
    assert sb.band_index(sb.FAR_M) == 6


def test_a_realistic_engine_passes():
    state, numbers, lines = sb.decide(_counts(GOOD), True)
    assert state == "pass", lines
    assert numbers["overall"]["share_ci"][0] <= sb.OVERALL_MAX and numbers["far"]["share_ci"][0] <= sb.FAR_MAX
    assert numbers["decreasing"] and numbers["fall"]["significant"]
    assert not any(s["significant_rise"] for s in numbers["steps"])


def test_the_engine_that_always_shoots_fails_every_bar():
    state, numbers, _ = sb.decide(_counts([1.0] * 6), True)
    assert state == "fail"
    assert not numbers["overall_ok"] and not numbers["far_ok"] and not numbers["decreasing"]


def test_too_many_shots_overall_fails_alone():
    state, numbers, _ = sb.decide(_counts([0.95, 0.85, 0.7, 0.5, 0.2, 0.1]), True)
    assert state == "fail" and not numbers["overall_ok"] and numbers["far_ok"] and numbers["decreasing"]


def test_too_many_far_shots_fails_alone():
    state, numbers, _ = sb.decide(_counts([0.55, 0.45, 0.4, 0.35, 0.3, 0.3]), True)
    assert numbers["overall"]["share_ci"][0] <= sb.OVERALL_MAX and numbers["decreasing"]
    assert state == "fail" and not numbers["far_ok"]


def test_a_significant_rise_between_bands_fails_the_decrease():
    state, numbers, _ = sb.decide(_counts([0.6, 0.1, 0.6, 0.2, 0.1, 0.05]), True)
    assert state == "fail" and not numbers["decreasing"]
    assert [s["significant_rise"] for s in numbers["steps"]] == [False, True, False, False, False]


def test_a_flat_curve_is_not_decreasing():
    state, numbers, _ = sb.decide(_counts([0.15] * 6), True)
    assert numbers["overall_ok"] and numbers["far_ok"]
    assert state == "fail" and not numbers["decreasing"] and not numbers["fall"]["significant"]


def test_noise_between_neighbouring_bands_is_not_a_rise():
    for seed in range(5):  # equal true shares in 10-15 and 15-20: their sampled step is noise
        state, numbers, _ = sb.decide(_counts([0.5, 0.35, 0.35, 0.25, 0.15, 0.08], seed=seed), True)
        assert state == "pass" and not numbers["steps"][1]["significant_rise"]


def test_the_always_shoot_test_decides_too():
    assert sb.decide(_counts(GOOD), False)[0] == "fail"
    assert sb.decide(_counts(GOOD), None)[0] == g.INVALID


def test_too_few_bands_or_no_far_decision_cannot_decide():
    few = {m: [[0, 0], [5, 12], [3, 12], [1, 2], [0, 0], [0, 0], [0, 2], [0, 0]] for m in CAL}  # 2 tested
    state, numbers, _ = sb.decide(few, True)
    assert state == g.INVALID and any("bands" in p for p in numbers["invalid_input"])
    near = _counts(GOOD)
    for rows in near.values():
        rows[6] = [0, 0]
    assert sb.decide(near, True)[0] == g.INVALID


def test_counts_from_other_matches_or_malformed_cannot_decide():
    bad = _counts(GOOD) | {"2006363": [[0, 0]] * len(sb.BANDS)}  # a development match
    assert sb.decide(bad, True)[0] == g.INVALID
    bad = _counts(GOOD)
    bad["J03WMX"][2] = [13, 12]  # k > n
    assert sb.decide(bad, True)[0] == g.INVALID


def _rows(counts: dict) -> list[dict]:
    rows, seed = [], 0
    for m, bands in counts.items():
        for b, (k, n) in enumerate(bands):
            for i in range(n):
                dist = sb.BAND_EDGES[b] + 1.0
                rows.append({"moment": f"{m}:{seed}", "match": m, "kind": "kick", "seed": seed, "true_dist": dist,
                             "labelled": True, "offered": True, "dropped": None, "dist": dist, "shot_best": i < k})  # fmt: skip
                seed += 1
    rows.append({"moment": "J03WMX:x", "match": "J03WMX", "kind": "carry", "seed": seed, "true_dist": 60.0, "labelled": False})  # fmt: skip
    rows.append({"moment": "J03WMX:y", "match": "J03WMX", "kind": "kick", "seed": seed + 1, "true_dist": 20.0,
                 "labelled": True, "offered": True, "dropped": "g_below_g_min", "dist": 20.0, "shot_best": True})  # fmt: skip
    return rows


def test_counts_take_only_kept_shot_offering_decisions():
    rows = _rows(_counts(GOOD))
    assert sb.counts_of(rows) == _counts(GOOD)
    unfiltered = sb.counts_of(rows, kept_only=False)
    assert unfiltered["J03WMX"][4] == [_counts(GOOD)["J03WMX"][4][0] + 1, 13]


def test_a_record_recomputes_from_its_counts_and_refuses_tampering(monkeypatch):
    monkeypatch.setattr(sb.gd, "engine_commit", lambda: "abc")
    monkeypatch.setattr(sb.gm, "source_revision", lambda: "abc")
    rows = _rows(_counts(GOOD))
    rec = json.loads(json.dumps(sb.build_record(rows, True, None, {}), default=g._json_default))
    assert rec["state"] == "pass" and rec["counts"]["kept_offered"] == 6 * 12 * len(CAL)
    assert sb.record_problems(rec, "abc") == []
    assert sb.record_problems(rec, "def")  # another commit
    for tamper in (
        lambda r: r.update(state="fail"),
        lambda r: r["by_match_band"]["J03WMX"][3].__setitem__(0, 0),
        lambda r: r["decisions"][0].update(shot_best=not r["decisions"][0]["shot_best"]),
        lambda r: r["decisions"][0].update(seed=-1),
        lambda r: r["numbers"]["overall"]["share_ci"].__setitem__(0, 0.1),
        lambda r: r["hack_test"].update(passed=False),
        lambda r: r.update(engine_commit="abc-dirty"),
    ):
        bad = json.loads(json.dumps(rec))
        tamper(bad)
        assert sb.record_problems(bad), tamper


def test_the_scoreboard_reads_check_11_as_a_label_engine_record(tmp_path, monkeypatch):
    monkeypatch.setattr(sb.gd, "engine_commit", lambda: "abc")
    rec = sb.build_record(_rows(_counts(GOOD)), True, None, {})
    path = tmp_path / sb.RECORD
    path.write_text(json.dumps(rec, default=g._json_default))
    result = sb.check_result(rec, path)
    monkeypatch.setattr(g, "source_revision", lambda: "abc")
    result.write(tmp_path)
    assert g.gate_files(tmp_path, "learned", "abc")["11"]["state"] == "pass"
    failed = sb.check_result(rec | {"state": "fail"}, path)  # the PRD names no fallback for check 11
    assert failed.fallback and "no fallback" in failed.fallback


def test_a_job_out_of_range_is_not_labelled_and_a_kept_one_reads_the_generator(monkeypatch):
    frame = SimpleNamespace(att_pos=np.array([[60.0, 34.0]]), passer=0)
    monkeypatch.setattr(sb.gd, "true_frame", lambda m: frame)
    monkeypatch.setattr(sb.gd, "label_frame", lambda *a: pytest.fail("labelled out of range"))
    m = sb.gd.Moment("J03WMX", 100, 3, 1)
    assert sb._job((m, 7)) == {"moment": m.key, "match": "J03WMX", "kind": "kick", "seed": 7, "true_dist": 45.0,
                               "labelled": False}  # fmt: skip
    frame.att_pos = np.array([[85.0, 34.0]])
    keys = [SimpleNamespace(ev=1.0, is_shot=False), SimpleNamespace(ev=2.0, is_shot=True)]
    d = SimpleNamespace(keys=keys, perception=SimpleNamespace(you=SimpleNamespace(x=84.0, y=34.0)))
    monkeypatch.setattr(sb.gd, "label_frame", lambda *a: d)
    monkeypatch.setattr(sb.gd, "drop_reason", lambda d: None)
    monkeypatch.setattr(sb.gd, "render_row", lambda *a: {"prompt": "p", "target": "t"})
    monkeypatch.setattr(sb.tag_verifier, "verify_written", lambda p, t: [])
    got = sb._job((m, 7))
    assert got["offered"] and got["dropped"] is None and got["shot_best"] and math.isclose(got["dist"], 21.0)
    assert got["best"] == 1
    monkeypatch.setattr(sb.tag_verifier, "verify_written", lambda p, t: ["mismatch"])
    assert sb._job((m, 7))["dropped"] == sb.gd.VERIFIER

    def broken(p, t):
        raise ValueError("8 launches match the engine's label")

    monkeypatch.setattr(sb.tag_verifier, "verify_written", broken)
    got = sb._job((m, 7))
    assert got["dropped"] == sb.VERIFIER_ERROR and "8 launches" in got["verifier_error"]


class _InProcess:
    """A ``ProcessPoolExecutor`` stand-in that maps in this process (the tests patch module functions)."""

    def __init__(self, *a):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def map(self, fn, items, chunksize=1):
        return map(fn, items)


def _tiny_run(monkeypatch):
    """A tiny fixed order of 40 jobs over 3 matches; every third job is out of range, every other one offers a
    shot whose best option depends on its seed."""
    monkeypatch.setattr(sb, "ProcessPoolExecutor", _InProcess)
    monkeypatch.setattr(sb.gd, "engine_commit", lambda: "abc")
    monkeypatch.setattr(sb.gm, "source_revision", lambda: "abc")
    order = [(sb.gd.Moment(CAL[k % 3], 100 + k, 1, 1, mirrored=bool(k % 2)), 7 * 1_000_003 + k) for k in range(40)]
    monkeypatch.setattr(sb, "jobs", lambda seed: order)

    def job(args):
        m, seed = args
        out = {"moment": m.key, "match": m.match, "kind": m.kind, "seed": seed, "true_dist": 10.0 + seed % 30}
        if seed % 3 == 0:
            return out | {"labelled": False, "true_dist": 60.0}
        return out | {"labelled": True, "offered": seed % 2 == 0, "dropped": None if seed % 5 else "g_below_g_min",
                      "dist": 10.0 + seed % 25, "shot_best": seed % 7 < 3, "best": seed % 4}  # fmt: skip

    monkeypatch.setattr(sb, "_job", job)


def test_a_sharded_run_counts_the_same_decisions_and_writes_the_same_record(monkeypatch):
    _tiny_run(monkeypatch)
    target = 9

    def record(shards: int) -> str:
        parts = [json.loads(json.dumps(sb.run_shard(i, shards, 40, 7, 2, "abc"))) for i in range(shards)]
        rows, commit = sb.merge_shards(parts[::-1], target)  # any shard order
        assert commit == "abc"
        return json.dumps(sb.build_record(rows, True, None, {"seed": 7}), default=g._json_default)

    one, three = record(1), record(3)
    assert one == three
    plain = sb.generate(target, 7, 2)
    assert json.dumps(sb.build_record(plain, True, None, {"seed": 7}), default=g._json_default) == one
    rows = json.loads(one)["decisions"]
    assert sum(bool(r.get("offered")) for r in rows) == target and rows[-1]["offered"]  # truncated at the 9th


def test_a_merge_refuses_missing_repeated_or_mixed_shards(monkeypatch):
    _tiny_run(monkeypatch)
    parts = [sb.run_shard(i, 3, 40, 7, 2, "abc") for i in range(3)]
    with pytest.raises(ValueError, match="shards"):
        sb.merge_shards(parts[:2], 9)
    with pytest.raises(ValueError, match="different runs"):
        sb.merge_shards([parts[0], parts[1], parts[2] | {"engine_commit": "def"}], 9)
    lost = parts[1] | {"rows": parts[1]["rows"][1:]}
    with pytest.raises(ValueError, match="exactly once"):
        sb.merge_shards([parts[0], lost, parts[2]], 9)
    short = [sb.run_shard(i, 3, 6, 7, 2, "abc") for i in range(3)]
    with pytest.raises(ValueError, match="raise the prefix"):
        sb.merge_shards(short, 9)

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
