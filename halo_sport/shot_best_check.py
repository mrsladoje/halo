"""Gate 1a check 11, the shot-best share (PRD §6.1): on generated decisions from calibration moments that offer a
shot, the shot is the engine's best option in at most 40% of them overall, in at most 20% beyond 30 m, and its share
decreases with distance across 5 m bands; the always-shoot cheat test of the reward tests passes.

    python -m halo_sport.shot_best_check [--decisions N] [--seed S] [--workers W] [--skip-hack-test] [--out DIR]

The decisions are the corpus generator's: ``generate_dataset.moments`` of the 18 calibration matches in a fixed
random order (``seed``), each followed by its mirror, labelled by ``generate_dataset.label_frame`` with 48 hidden-state
samples in antithetic pairs, and kept by the generator's filters (``drop_reason``, then the written-row verifier).
A moment whose passer stands farther than ``SHOT_RANGE`` + ``RANGE_SLACK_M`` from the goal centre offers no shot and is
not labelled. Labelling stops once ``N`` labelled decisions offer a shot (a count that reads no label).

The bar, fixed before any result (``decide``):

- overall: the share of kept shot-offering decisions whose best option (highest ``EV``) is the shot is <= 0.40;
- far: the same share over the decisions whose passer is at least ``FAR_M`` (30 m) from the goal centre is <= 0.20;
- decreasing: bands of 5 m from 0 to 35 m and one band of 35 m and more. A band with at least ``MIN_BAND_N``
  decisions is tested. With at least ``MIN_TESTED_BANDS`` tested bands, the share decreases when (a) no step
  between two consecutive tested bands rises significantly: with ``K`` such steps, the match-cluster bootstrap
  ``1 - 0.05 / K`` CI (Bonferroni, so that noise fails a true decrease in at most 5% of runs) of
  ``share(farther) - share(nearer)`` has its lower end at or below 0, and (b) the whole curve falls significantly:
  the 95% CI of ``share(nearest tested) - share(farthest tested)`` has its lower end above 0. Both shares of a
  difference come from the same resampled matches (a paired cluster bootstrap);
- the test ``test_always_shoot_earns_no_choice_credit`` of ``tests/cpu/test_reward_hacks.py`` passes.

Point estimates decide the two ceilings; their CIs are reported. Every number of the verdict is recomputed from the
per-match, per-band counts the record holds (``record_problems``). The diagnostic (not a bar): per band, the real
players' shot share at the real kick moments of the same matches (passes and shots, ``real_releases``).
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import subprocess
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from halo_sport import gate1a_movement as gm
from halo_sport import generate_dataset as gd
from halo_sport import tag_verifier
from halo_sport import tracking_data as td
from halo_sport.decision import LAYOUTS
from halo_sport.options import SHOT_RANGE
from halo_sport.validation_stats import paired_bootstrap

CHECK = 11
NAME = "shot-best share"
BAR = "shot best in <= 40% of shot-offering generated decisions, <= 20% beyond 30 m, decreasing over 5 m bands; the always-shoot cheat test passes"  # noqa: E501
BAND_EDGES = (0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, math.inf)
BANDS = tuple(f"{lo:g}-{hi:g}" if math.isfinite(hi) else f"{lo:g}+" for lo, hi in itertools.pairwise(BAND_EDGES))
OVERALL_MAX = 0.40
FAR_M = 30.0
FAR_MAX = 0.20
MIN_BAND_N = 20  # decisions: a smaller band is reported, not tested for the decrease
MIN_TESTED_BANDS = 3
# m: a moment this far past SHOT_RANGE (true position) is still labelled; the perceived position decides the shot.
RANGE_SLACK_M = 1.0
DEFAULT_DECISIONS = 1500
DEFAULT_SEED = 0
HACK_TEST = "tests/cpu/test_reward_hacks.py::test_always_shoot_earns_no_choice_credit"
RECORD = "shot_best.json"
# A row the written-row verifier raises on (it cannot recompute its tags): dropped and counted, never kept.
VERIFIER_ERROR = "verifier_error"
FORBIDDEN = set(td.SC_DEVELOPMENT) | {"2010085", "2011166", "2013725", "2015213", "2016236", "2017461"}
MONOTONE_RULE = (
    f"bands {list(BANDS)}; a band with >= {MIN_BAND_N} decisions is tested; >= {MIN_TESTED_BANDS} tested bands; "
    "no consecutive tested step rises (lower end of the 1 - 0.05/K CI of share(farther) - share(nearer) <= 0, K "
    "steps) and the nearest "
    "tested band exceeds the farthest (95% CI lower end of the difference > 0); match-cluster paired bootstrap"
)


def band_index(dist: float) -> int:
    """The 5 m band of a distance to the goal centre (the last band is open)."""
    return int(np.searchsorted(BAND_EDGES, dist, side="right") - 1)


# --------------------------------------------------------------------------------------------------------------------
# Decision
# --------------------------------------------------------------------------------------------------------------------


def _rows(counts: dict[str, list[list[int]]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per decision: shot best (0/1), band, match; rebuilt from ``{match: [[k, n] per band]}`` in a fixed order."""
    y, band, group = [], [], []
    for m in sorted(counts):
        for b, (k, n) in enumerate(counts[m]):
            y += [1.0] * k + [0.0] * (n - k)
            band += [b] * n
            group += [m] * n
    return np.array(y, float), np.array(band, int), np.array(group)


def _share(y: np.ndarray, sel: np.ndarray) -> float:
    return float(y[sel].mean()) if sel.any() else math.nan


def _interval(stat, n: int, group: np.ndarray, confidence: float = 0.95) -> list[float]:
    ci = paired_bootstrap(stat, n, group, confidence=confidence)
    return [ci.estimate, ci.low, ci.high]


def count_problems(counts: dict) -> list[str]:
    """Why per-match band counts cannot decide the check."""
    out = []
    if not isinstance(counts, dict) or not counts:
        return ["no per-match counts"]
    for m, rows in counts.items():
        if m in FORBIDDEN or m not in gd.CALIBRATION:
            out.append(f"match {m} is not a calibration match")
        ok = isinstance(rows, list) and len(rows) == len(BANDS)
        ok = ok and all(isinstance(r, list) and len(r) == 2 and all(isinstance(x, int) for x in r) for r in rows)
        if not ok or not all(0 <= k <= n for k, n in rows):
            out.append(f"match {m}: counts {rows!r} are not {len(BANDS)} pairs [k, n] with 0 <= k <= n")
    return out


def decide(counts: dict[str, list[list[int]]], hack_passed: bool | None) -> tuple[str, dict, list[str]]:
    """The verdict of check 11 from the kept shot-offering decisions' counts ``{match: [[shot best, n] per band]}``
    and the always-shoot test's result (``None``: not run). See the module docstring for the rule."""
    problems = count_problems(counts)
    if problems:
        return gm.INVALID, {"invalid_input": problems}, [f"invalid input: {p}" for p in problems]
    y, band, group = _rows(counts)
    n = len(y)
    far_band = band_index(FAR_M)
    far = band >= far_band
    numbers: dict = {"n": n, "bands": list(BANDS), "rule": MONOTONE_RULE}
    numbers["overall"] = {"k": int(y.sum()), "n": n, "share_ci": _interval(lambda i: _share(y[i], np.ones(len(i), bool)), n, group)}  # fmt: skip
    numbers["far"] = {"k": int(y[far].sum()), "n": int(far.sum()),
                      "share_ci": _interval(lambda i: _share(y[i], band[i] >= far_band), n, group)}  # fmt: skip
    per_band = []
    for b in range(len(BANDS)):
        sel = band == b
        per_band.append({"band": BANDS[b], "k": int(y[sel].sum()), "n": int(sel.sum()), "tested": bool(sel.sum() >= MIN_BAND_N),
                         "share_ci": _interval(lambda i, b=b: _share(y[i], band[i] == b), n, group) if sel.any() else [math.nan] * 3})  # fmt: skip
    numbers["by_band"] = per_band
    tested = [b for b in range(len(BANDS)) if per_band[b]["tested"]]

    def diff(a: int, c: int):
        return lambda i: _share(y[i], band[i] == a) - _share(y[i], band[i] == c)

    steps = []
    pairs = list(itertools.pairwise(tested))
    for a, c in pairs:
        ci = _interval(diff(c, a), n, group, 1 - 0.05 / len(pairs))
        steps.append({"from": BANDS[a], "to": BANDS[c], "rise_ci": ci, "significant_rise": bool(ci[1] > 0)})
    numbers["steps"] = steps
    problems = []
    if len(tested) < MIN_TESTED_BANDS:
        problems.append(f"{len(tested)} bands with >= {MIN_BAND_N} decisions; the decrease needs {MIN_TESTED_BANDS}")
    if not far.any():
        problems.append(f"no shot-offering decision at {FAR_M:g} m or more")
    if hack_passed is None:
        problems.append(f"{HACK_TEST} not run")
    if problems:
        return gm.INVALID, {**numbers, "invalid_input": problems}, [f"invalid input: {p}" for p in problems]
    fall = _interval(diff(tested[0], tested[-1]), n, group)
    numbers["fall"] = {"from": BANDS[tested[0]], "to": BANDS[tested[-1]], "drop_ci": fall, "significant": bool(fall[1] > 0)}  # fmt: skip
    overall_ok = y.mean() <= OVERALL_MAX
    far_ok = y[far].mean() <= FAR_MAX
    decreasing = not any(s["significant_rise"] for s in steps) and fall[1] > 0
    numbers |= {"overall_ok": bool(overall_ok), "far_ok": bool(far_ok), "decreasing": bool(decreasing),
                "hack_test_passed": bool(hack_passed)}  # fmt: skip
    ov, fa = numbers["overall"]["share_ci"], numbers["far"]["share_ci"]
    lines = [
        f"overall: {ov[0]:.3f} [{ov[1]:.3f}, {ov[2]:.3f}] of {n} (bar <= {OVERALL_MAX}) {'ok' if overall_ok else 'OUT'}",
        f">= {FAR_M:g} m: {fa[0]:.3f} [{fa[1]:.3f}, {fa[2]:.3f}] of {int(far.sum())} (bar <= {FAR_MAX}) "
        f"{'ok' if far_ok else 'OUT'}",
        *(
            f"band {p['band']} m: {p['k']}/{p['n']}"
            + (f" = {p['share_ci'][0]:.3f} [{p['share_ci'][1]:.3f}, {p['share_ci'][2]:.3f}]" if p["n"] else "")
            + ("" if p["tested"] or not p["n"] else " (not tested)")
            for p in per_band
        ),  # fmt: skip
        *(
            f"step {s['from']} -> {s['to']}: rise {s['rise_ci'][0]:+.3f} [{s['rise_ci'][1]:+.3f}, "
            f"{s['rise_ci'][2]:+.3f}]{' SIGNIFICANT RISE' if s['significant_rise'] else ''}"
            for s in steps
        ),  # fmt: skip
        f"fall {BANDS[tested[0]]} -> {BANDS[tested[-1]]}: {fall[0]:+.3f} [{fall[1]:+.3f}, {fall[2]:+.3f}] "
        f"{'ok' if fall[1] > 0 else 'NOT SIGNIFICANT'}",
        f"decreasing: {'ok' if decreasing else 'NO'}; always-shoot test: {'pass' if hack_passed else 'FAIL'}",
    ]
    return gm._state(bool(overall_ok and far_ok and decreasing and hack_passed)), numbers, lines


# --------------------------------------------------------------------------------------------------------------------
# Generated decisions
# --------------------------------------------------------------------------------------------------------------------


def _distance(x: float, y: float) -> float:
    return math.hypot(105.0 - x, 34.0 - y)


def _job(args) -> dict:
    """One generator job: the moment's true passer distance; if within range, its label, whether it offers a shot,
    the generator's drop reason (``None``: kept), the passer's perceived distance and whether the best option is the
    shot (in the kept and in the unfiltered label)."""
    m, seed = args
    frame = gd.true_frame(m)
    true_dist = _distance(*frame.att_pos[frame.passer])
    out = {"moment": m.key, "match": m.match, "kind": m.kind, "seed": int(seed), "true_dist": true_dist}
    if true_dist > SHOT_RANGE + RANGE_SLACK_M:
        return out | {"labelled": False}
    d = gd.label_frame(m, frame, seed, gm.corpus_key_constants())
    out["labelled"] = True
    if d is None:
        return out | {"offered": False, "dropped": gd.FILTERS[0]}
    reason = gd.drop_reason(d)
    if reason is None:
        row = gd.render_row(d, LAYOUTS[seed % len(LAYOUTS)], seed)
        try:
            if tag_verifier.verify_written(row["prompt"], row["target"]):
                reason = gd.VERIFIER
        except ValueError as e:  # the verifier cannot recompute the row: the generator writes no such row
            reason, out["verifier_error"] = VERIFIER_ERROR, str(e)
    best = int(np.argmax([k.ev for k in d.keys]))
    return out | {
        "offered": any(k.is_shot for k in d.keys),
        "dropped": reason,
        "dist": _distance(d.perception.you.x, d.perception.you.y),
        "shot_best": bool(d.keys[best].is_shot),
        "best": best,
    }


def jobs(seed: int) -> list[tuple[gd.Moment, int]]:
    """Every calibration moment in the fixed random order of ``seed``, each followed by its mirror, seeded as the
    corpus seeds its jobs (``seed * 1_000_003 + k``)."""
    found = gd.moments(gd.CALIBRATION)
    order = np.random.default_rng(seed).permutation(len(found))
    picked = [x for i in order for x in (found[int(i)], replace(found[int(i)], mirrored=True))]
    return [(m, seed * 1_000_003 + k) for k, m in enumerate(picked)]


def truncate(rows: list[dict], target: int) -> list[dict]:
    """The rows in job order up to and including the ``target``-th that offers a shot (all of them if fewer)."""
    out, offered = [], 0
    for r in rows:
        if offered >= target:
            break
        out.append(r)
        offered += bool(r.get("offered"))
    return out


def generate(target: int, seed: int, workers: int) -> list[dict]:
    """Run ``_job`` over ``jobs(seed)`` in order until ``target`` labelled decisions offer a shot."""
    todo = jobs(seed)
    got: list[dict] = []
    start, step = 0, 16 * workers
    with ProcessPoolExecutor(workers) as ex:
        while sum(bool(r.get("offered")) for r in got) < target and start < len(todo):
            got += ex.map(_job, todo[start : start + step], chunksize=2)
            start += step
            _say(f"check 11: {sum(bool(r.get('offered')) for r in got)} shot-offering decisions from {len(got)} jobs")
    return truncate(got, target)


# Sharded runs (Hugging Face jobs): shard ``i`` of ``n`` labels the jobs ``k < prefix`` with ``k % n == i``; the merge
# puts every job back in order and truncates as ``generate`` does, so the decisions that count are the same.
DEFAULT_PREFIX = 20_000  # jobs; the run of 89d2a1ab reached 1,500 shot-offering decisions at job 12,614
SHARD_FILE = "shard.json"


def run_shard(shard: int, shards: int, prefix: int, seed: int, workers: int, commit: str) -> dict:
    """The rows of shard ``shard`` of ``shards`` over the first ``prefix`` jobs, each with its job index."""
    todo = jobs(seed)[:prefix]
    mine = list(range(shard, len(todo), shards))
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(_job, [todo[k] for k in mine], chunksize=2))
    return {"engine_commit": commit, "seed": seed, "prefix": len(todo), "shard": shard, "shards": shards,
            "rows": [{"job": k} | r for k, r in zip(mine, rows, strict=True)]}  # fmt: skip


def merge_shards(parts: list[dict], target: int) -> tuple[list[dict], str]:
    """Every job of the shards back in the fixed order, truncated at the ``target``-th shot-offering decision, and
    the shards' engine commit. Refuses shards of different runs, a missing or repeated job, and a prefix too short
    to reach ``target``."""
    keys = {(p["engine_commit"], p["seed"], p["prefix"], p["shards"]) for p in parts}
    if len(keys) != 1:
        raise ValueError(f"shards of different runs: {sorted(keys)}")
    commit, _, prefix, shards = keys.pop()
    if sorted(p["shard"] for p in parts) != list(range(shards)):
        raise ValueError(f"shards {sorted(p['shard'] for p in parts)} of {shards}")
    rows = sorted((r for p in parts for r in p["rows"]), key=lambda r: r["job"])
    if [r["job"] for r in rows] != list(range(prefix)):
        raise ValueError("the shards do not hold every job of the prefix exactly once")
    if sum(bool(r.get("offered")) for r in rows) < target and prefix < len(jobs(parts[0]["seed"])):
        raise ValueError(f"the first {prefix} jobs offer fewer than {target} shots: raise the prefix")
    return [{k: v for k, v in r.items() if k != "job"} for r in truncate(rows, target)], commit


def counts_of(rows: list[dict], kept_only: bool = True) -> dict[str, list[list[int]]]:
    """``{match: [[shot best, n] per band]}`` of the shot-offering decisions (kept ones only with ``kept_only``)."""
    out: dict[str, list[list[int]]] = {}
    for r in rows:
        if not r.get("offered") or (kept_only and r.get("dropped") is not None):
            continue
        c = out.setdefault(r["match"], [[0, 0] for _ in BANDS])[band_index(r["dist"])]
        c[0] += int(r["shot_best"])
        c[1] += 1
    return out


def band_shares(counts: dict[str, list[list[int]]]) -> list[dict]:
    """Per band, the pooled ``k / n`` of ``counts``."""
    out = []
    for b, name in enumerate(BANDS):
        k = sum(c[b][0] for c in counts.values())
        n = sum(c[b][1] for c in counts.values())
        out.append({"band": name, "k": k, "n": n, "share": k / n if n else None})
    return out


def _real_job(match: str) -> list[list]:
    """``[distance, shot]`` of every real kick moment of ``match`` (``real_releases`` at ``LEAD_S`` before the kick,
    the frames ``moments`` keeps)."""
    tr = gd.track(match)
    out = []
    for r in gd.real_releases(match):
        f = r.frame - int(round(gd.LEAD_S * tr.fps))
        if f < 0 or tr.period[f] != tr.period[r.frame] or not gd.eligible(tr, f, r.kicker):
            continue
        frame = gd.true_frame(gd.Moment(match, int(f), r.kicker, r.sign))
        out.append([_distance(*frame.att_pos[frame.passer]), r.event == "shot"])
    return out


def real_shot_shares(workers: int) -> list[dict]:
    """Per band, the share of real kick moments of the calibration matches where the player shot (the diagnostic)."""
    with ProcessPoolExecutor(workers) as ex:
        per_match = dict(zip(gd.CALIBRATION, ex.map(_real_job, gd.CALIBRATION), strict=True))
    counts = {m: [[0, 0] for _ in BANDS] for m in per_match}
    for m, rows in per_match.items():
        for dist, shot in rows:
            c = counts[m][band_index(dist)]
            c[0] += int(shot)
            c[1] += 1
    return band_shares(counts)


# --------------------------------------------------------------------------------------------------------------------
# Record
# --------------------------------------------------------------------------------------------------------------------


def input_digest(rows: list[dict], label_inputs: dict[str, str]) -> str:
    """SHA-256 of the jobs (moment, seed, in order) and of the fitted files the label engine reads."""
    ident = [[r["moment"], r["seed"]] for r in rows]
    return hashlib.sha256(json.dumps([ident, sorted(label_inputs.items())]).encode()).hexdigest()


def run_hack_test(workers: int) -> bool:
    """Run the always-shoot test on rows of this engine: its row cache is keyed by the engine files, and without a
    matching file it redraws (``HALO_SPORT_HACK_REGENERATE``) instead of reading an older engine's rows."""
    root = Path(__file__).resolve().parent.parent
    env = {k: v for k, v in os.environ.items() if k != "HALO_SPORT_HACK_ROWS"}
    env |= {"HALO_SPORT_HACK_REGENERATE": "1", "HALO_SPORT_HACK_WORKERS": str(workers)}
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", HACK_TEST], cwd=root,
                          capture_output=True, text=True, env=env)  # fmt: skip
    _say(done.stdout[-2000:])
    return done.returncode == 0 and "1 passed" in done.stdout  # a skipped test is no pass


def build_record(rows: list[dict], hack_passed: bool | None, real: list[dict] | None, setting: dict) -> dict:
    counts = counts_of(rows)
    state, numbers, lines = decide(counts, hack_passed)
    label_inputs = gm.label_input_hashes(None)
    dropped: dict[str, int] = {}
    for r in rows:
        if r.get("offered") and r.get("dropped") is not None:
            dropped[r["dropped"]] = dropped.get(r["dropped"], 0) + 1
    kick = counts_of([r for r in rows if r["kind"] == "kick"])
    return {
        "check": CHECK,
        "name": NAME,
        "bar": BAR,
        "state": state,
        "engine_commit": gd.engine_commit(),
        "revision": gm.source_revision(),
        "input_digest": input_digest(rows, label_inputs),
        "label_inputs": label_inputs,
        "setting": setting,
        "counts": {
            "jobs": len(rows),
            "out_of_range": sum(not r["labelled"] for r in rows),
            "labelled": sum(r["labelled"] for r in rows),
            "offered": sum(bool(r.get("offered")) for r in rows),
            "kept_offered": sum(bool(r.get("offered")) and r.get("dropped") is None for r in rows),
            "dropped_offered": dict(sorted(dropped.items())),
        },
        "by_match_band": counts,
        "hack_test": {"node": HACK_TEST, "passed": hack_passed},
        "numbers": numbers,
        "log": lines,
        "diagnostic": {
            "engine_kept": band_shares(counts),
            "engine_kept_kick_moments": band_shares(kick),
            "engine_unfiltered": band_shares(counts_of(rows, kept_only=False)),
            "real_kick_shot_share": real,
        },
        "decisions": rows,
    }


def record_problems(rec: dict, revision: str | None = None) -> list[str]:
    """Why a record is not evidence for check 11: fields missing, a dirty or other engine commit (``revision``: the
    commit it must match), counts that its decision rows do not give, an input digest its rows and label inputs do
    not give, or a state and numbers that ``decide`` does not recompute from its counts."""
    need = ("state", "engine_commit", "input_digest", "label_inputs", "counts", "by_match_band", "hack_test",
            "numbers", "decisions")  # fmt: skip
    missing = [k for k in need if k not in rec]
    if missing:
        return [f"missing {missing}"]
    out = []
    commit = str(rec["engine_commit"])
    if commit.endswith("-dirty") or commit == "unknown":
        out.append(f"engine commit {commit!r} is not a clean checkout")
    if revision is not None and commit != revision:
        out.append(f"engine commit {commit!r}, this checkout is {revision!r}")
    rows = rec["decisions"]
    if counts_of(rows) != rec["by_match_band"]:
        out.append("per-match band counts are not the counts of the decision rows")
    if sum(bool(r.get("offered")) and r.get("dropped") is None for r in rows) != rec["counts"].get("kept_offered"):
        out.append("kept_offered is not the number of kept shot-offering rows")
    if input_digest(rows, rec["label_inputs"]) != rec["input_digest"]:
        out.append("input digest is not the digest of the decision rows and label inputs")
    if revision is not None and rec["label_inputs"] != gm.label_input_hashes(None):
        out.append("label inputs are not the fitted files of this checkout")
    state, numbers, _ = decide(rec["by_match_band"], rec["hack_test"].get("passed"))
    if state != rec["state"]:
        out.append(f"state {rec['state']!r}, its counts give {state!r}")
    if json.dumps(numbers, sort_keys=True, default=float) != json.dumps(rec["numbers"], sort_keys=True, default=float):
        out.append("numbers are not the ones its counts give")
    return out


def check_result(rec: dict, path: Path) -> gm.CheckResult:
    """The scoreboard's ``check_11.json`` of a record."""
    numbers = {k: rec["numbers"].get(k) for k in ("overall", "far", "by_band", "steps", "fall", "decreasing")}
    return gm.CheckResult(
        CHECK, NAME, rec["state"], BAR, numbers, rec["log"],
        provenance={"model": "label_engine", "scope": list(gd.CALIBRATION), "engine_commit": rec["engine_commit"],
                    "inputs": {**rec["label_inputs"], "decisions": rec["input_digest"], path.name: gm.file_hash(path)}},
    )  # fmt: skip


def _say(text: str) -> None:
    sys.stderr.write(f"{text}\n")
    sys.stderr.flush()


def write_record(rows: list[dict], args, start: float) -> None:
    real = None if args.no_real else real_shot_shares(args.workers)
    hack = None if args.skip_hack_test else run_hack_test(args.workers)
    setting = {"decisions": args.decisions, "seed": args.seed, "key_samples": gd.CORPUS_KEY_SAMPLES,
               "antithetic": True, "se_mult": gd.SE_MULT, "mirror": True, "matches": list(gd.CALIBRATION),
               "smoke": args.decisions < DEFAULT_DECISIONS}  # fmt: skip
    rec = build_record(rows, hack, real, setting)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / (RECORD if not setting["smoke"] else RECORD.replace(".json", "_smoke.json"))
    path.write_text(json.dumps(rec, indent=1, default=gm._json_default) + "\n")
    problems = record_problems(rec)
    if problems:
        _say(f"record problems: {problems}")
    written = check_result(rec, path).write(args.out, smoke=setting["smoke"])
    _say(
        f"check 11 {NAME}: {rec['state']} at {rec['engine_commit']} ({time.time() - start:.0f}s) -> {path}, {written}"
    )
    for line in rec["log"]:
        _say(f"  {line}")
    for b, (e, r) in enumerate(zip(rec["diagnostic"]["engine_kept"], real or [None] * len(BANDS), strict=True)):
        _say(f"  diagnostic {BANDS[b]} m: engine {e['k']}/{e['n']}" + (f", real {r['k']}/{r['n']}" if r else ""))


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--decisions", type=int, default=DEFAULT_DECISIONS, help="labelled shot-offering decisions")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--skip-hack-test", action="store_true", help="do not run the always-shoot test (state invalid)")
    ap.add_argument("--no-real", action="store_true", help="skip the real-shot diagnostic")
    ap.add_argument("--shard", type=int, help="label shard i of --shards (writes shard.json to --out, no record)")
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--prefix", type=int, default=DEFAULT_PREFIX, help="jobs of the fixed order the shards share")
    ap.add_argument("--engine-commit", help="the commit a shard records (the jobs run without git)")
    ap.add_argument("--merge", type=Path, nargs="+", help="shard directories to merge into the record")
    ap.add_argument("--out", type=Path, default=gm.OUT)
    args = ap.parse_args(argv)
    start = time.time()
    if args.shard is not None:
        part = run_shard(args.shard, args.shards, args.prefix, args.seed, args.workers,
                         args.engine_commit or gd.engine_commit())  # fmt: skip
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / SHARD_FILE).write_text(json.dumps(part, default=gm._json_default) + "\n")
        offered = sum(bool(r.get("offered")) for r in part["rows"])
        _say(f"check 11 shard {args.shard}/{args.shards}: {len(part['rows'])} jobs, {offered} offer a shot "
             f"({time.time() - start:.0f}s)")  # fmt: skip
        return
    if args.merge:
        parts = [json.loads((d / SHARD_FILE).read_text()) for d in args.merge]
        if {p["seed"] for p in parts} != {args.seed}:
            raise SystemExit(f"the shards ran seed {sorted({p['seed'] for p in parts})}, --seed is {args.seed}")
        rows, commit = merge_shards(parts, args.decisions)
        here = gd.engine_commit()
        if commit != here:
            raise SystemExit(f"the shards ran {commit}, this checkout is {here}: merge from a clean checkout of it")
    else:
        rows = generate(args.decisions, args.seed, args.workers)
    write_record(rows, args, start)


if __name__ == "__main__":
    main()
