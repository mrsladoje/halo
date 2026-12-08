"""SFT v5 football augmentation (PRD §6.4 Stage 1): every football SFT scene in all three layouts, the two new views
under fresh random agent IDs and option order (``scene_text.permuted_row``).

    python -m halo_sport.jobs.augment_sft views --sft <data dir>/sft.jsonl --corpus <corpus>/rows.jsonl --out <file>
    python -m halo_sport.jobs.augment_sft tags --data <data dir> --corpus <corpus>/rows.jsonl --n 12000 --out <file>

Only the football rows of ``--sft`` are used (their full rows, with the answer key, come from ``--corpus`` by ID).
Each row stays as it is (one view) and gains the other two layouts. Every output row is checked and any failure
stops the run: ``tag_verifier.verify_written`` (0 disagreements), ``reward.score`` of the target (valid, R_why,
R_arith and R_audit = 1), and ``reward.engine_answer_is_exact``.

``tags``: causal-tag drill rows on calibration moments the corpus did not keep. Each moment goes through the same
perception (``perceive``: hidden speeds, uncertainty, memory), the 15% no-offside draw, random prompt IDs, the
options (``decision_options``) and the prompt targets of the generator, in a uniformly drawn layout. The target is
``option_tags`` of the displayed scene only (one engine label call, no hidden-state samples, no answer key, so no
``P V C EV`` and no choice): ``<tags>`` lines ``id target obstacle upside downside``. A moment is skipped when it has
fewer than 2 options, a printed disc misses the tracked state, an option is infeasible on the displayed scene, or the
prompt targets fail. Disjointness: no moment shares ``(match, frame)`` with a football SFT scene of ``--data``; none
is in the same match and period within ``GUARD_S`` seconds of a GRPO pool scene; none is in a development or held-out
match. Every row is checked with ``tag_verifier.verify_tags`` (0 disagreements) and any failure stops the run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from halo_sport import generate_dataset as gd
from halo_sport import tag_verifier
from halo_sport import tracking_data as td
from halo_sport.causal_tags import displayed_option, displayed_perception, option_tags, perceived_scene
from halo_sport.decision import LAYOUTS, PerceptionConstants, assign_ids, perceive, render_layout
from halo_sport.gate1a_movement import label_engine, track
from halo_sport.options import decision_options
from halo_sport.reward import (
    TAGS_CLOSE,
    TAGS_OPEN,
    TAGS_SYSTEM_PROMPT,
    OptionTruth,
    engine_answer_is_exact,
    score,
)
from halo_sport.scene_text import permuted_row

SEED = 20261210
TAGS_SEED = 20261211
GUARD_S = 5.0  # s: no drill moment this close to a GRPO pool scene in the same match and period


def _rng(row_id: str, layout: str) -> np.random.Generator:
    digest = hashlib.sha256(f"{SEED}:{row_id}:{layout}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def check_row(row: dict) -> list[str]:
    """Every failure of one decision row (empty = pass)."""
    truth = [OptionTruth(**t) for t in row["truth"]]
    out = [f"verifier: {e}" for e in tag_verifier.verify_written(row["prompt"], row["target"])]
    b = score(row["target"], truth, frozenset(row["listed_ids"]))
    if not b.valid or (b.r_why, b.r_arith, b.r_audit) != (1.0, 1.0, 1.0):
        out.append(f"score: valid={b.valid} r_why={b.r_why} r_arith={b.r_arith} r_audit={b.r_audit} {b.reason}")
    if not engine_answer_is_exact(truth):
        out.append("engine answer not exact")
    return out


def _views(row: dict) -> list[dict]:
    out = [{**row, "view": "original"}]
    for layout in LAYOUTS:
        if layout != row["layout"]:
            new = permuted_row(row, layout, _rng(row["id"], layout))
            out.append({**new, "id": f"{row['id']}:v{layout[0]}", "view": f"permuted:{layout}"})
    return out


def _check(row: dict) -> tuple[str, list[str]]:
    return row["id"], check_row(row)


def views(args) -> None:
    ids = []
    for line in args.sft.open():
        r = json.loads(line)
        if r["source"] == "football":
            ids.append(r["id"])
    corpus = {}
    for line in args.corpus.open():
        r = json.loads(line)
        corpus[r["id"]] = r
    missing = [i for i in ids if i not in corpus]
    if missing:
        sys.exit(f"{len(missing)} football SFT rows are not in the corpus, first {missing[0]}")
    rows = [v for i in ids for v in _views(corpus[i])]
    bad = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for n, (rid, errs) in enumerate(pool.map(_check, rows, chunksize=32), start=1):
            if errs:
                bad[rid] = errs
            if n % 2000 == 0:
                print(f"checked {n}/{len(rows)}, failures {len(bad)}", flush=True)  # noqa: T201
    if bad:
        sys.exit(f"{len(bad)} rows fail, first {next(iter(bad.items()))}")
    with args.out.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(json.dumps({"scenes": len(ids), "rows": len(rows), "checked": len(rows), "failures": 0,  # noqa: T201
                      "layouts": {k: sum(r["layout"] == k for r in rows) for k in LAYOUTS}}))  # fmt: skip


def _seed(key: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{TAGS_SEED}:{key}".encode()).digest()[:8], "little")


def tag_row(m: gd.Moment) -> dict | None:
    """One causal-tag drill row of moment ``m``, or ``None`` when the generator's perception filters drop it."""
    seed = _seed(m.key)
    rng = np.random.default_rng(seed)
    offside = bool(rng.random() >= gd.NO_OFFSIDE_SHARE)
    perception = perceive(gd.true_frame(m), rng, PerceptionConstants())
    if perception.disc_misses:
        return None
    ids = assign_ids(perception, rng)
    scene = perceived_scene(perception, offside)
    options, who = decision_options(scene, m.match, m.frame)
    if len(options) < 2:
        return None
    try:
        shown = gd.prompt_options(perception, ids, options, who)
    except ValueError:
        return None
    engine = label_engine()
    displayed = perceived_scene(displayed_perception(perception), offside)
    if not all(lab.feasible for lab in engine.label(displayed, [displayed_option(o) for o in options])):
        return None
    tags = option_tags(perception, ids, options, None, engine, offside)
    layout = LAYOUTS[int(rng.integers(len(LAYOUTS)))]
    prompt = render_layout(perception, shown, ids, layout, offside, rng)
    lines = [f"{k} {o.target} {t.obstacle} {t.upside} {t.downside}"
             for k, (o, t) in enumerate(zip(shown, tags, strict=True), start=1)]  # fmt: skip
    return {"id": f"tags:{m.key}:{seed % 10**8}", "group": f"{m.match}:{m.frame}", "match": m.match, "frame": m.frame,
            "mirrored": m.mirrored, "moment_kind": m.kind, "layout": layout, "offside": offside,
            "speeds_hidden": perception.speeds_hidden, "system": TAGS_SYSTEM_PROMPT, "prompt": prompt,
            "target": "\n".join([TAGS_OPEN, *lines, TAGS_CLOSE]), "source": "football_tags"}  # fmt: skip


def _tag_job(m: gd.Moment) -> tuple[str, dict | None, list[str]]:
    try:
        row = tag_row(m)
    except ValueError as exc:  # an engine or option error on one moment drops that moment
        return m.key, None, [f"skipped: {exc}"]
    if row is None:
        return m.key, None, []
    return m.key, row, tag_verifier.verify_tags(row["prompt"], row["target"])


def tags(args) -> None:
    corpus = {}
    for line in args.corpus.open():
        r = json.loads(line)
        corpus[r["id"]] = r
    sft_ids = [json.loads(x)["id"] for x in (args.data / "sft.jsonl").open()]
    sft_scenes = {(corpus[i]["match"], corpus[i]["frame"]) for i in sft_ids if i in corpus}
    pool = [corpus[json.loads(x)["id"]] for x in (args.data / "grpo.jsonl").open()]
    guard: dict[tuple[str, int], list[int]] = {}
    for r in pool:
        tr = track(r["match"])
        guard.setdefault((r["match"], int(tr.period[r["frame"]])), []).append(r["frame"])
    sealed = set(td.SC_HELD_OUT) | set(gd.DEVELOPMENT)
    candidates, excluded = [], {"sft_scene": 0, "grpo_guard": 0}
    for m in gd.moments(gd.CALIBRATION):
        assert m.match not in sealed, m.match
        tr = track(m.match)
        if (m.match, m.frame) in sft_scenes:
            excluded["sft_scene"] += 1
            continue
        near = guard.get((m.match, int(tr.period[m.frame])), [])
        if any(abs(m.frame - f) <= GUARD_S * tr.fps for f in near):
            excluded["grpo_guard"] += 1
            continue
        candidates.append(m)
    order = np.random.default_rng(TAGS_SEED).permutation(len(candidates))
    picked = [candidates[i] for i in order]
    rows, dropped, bad, start = [], 0, {}, 0
    with ProcessPoolExecutor(args.workers) as pool_ex:
        while len(rows) < args.n and start < len(picked) and not bad:
            chunk = picked[start : start + 2000]
            start += len(chunk)
            for key, row, errs in pool_ex.map(_tag_job, chunk, chunksize=16):
                if errs and row is not None:
                    bad[key] = errs
                elif row is None:
                    dropped += 1
                else:
                    rows.append(row)
            print(f"moments tried {start}, rows {len(rows)}, dropped {dropped}", flush=True)  # noqa: T201
    rows = rows[: args.n]
    if bad:
        sys.exit(f"tag_verifier disagrees on {len(bad)} drill rows, first {next(iter(bad.items()))}")
    if len(rows) < args.n:
        sys.exit(f"only {len(rows)} drill rows from {len(candidates)} candidate moments")
    pool_scenes = {(r["match"], r["frame"]) for r in pool}
    assert not {(r["match"], r["frame"]) for r in rows} & (sft_scenes | pool_scenes)
    assert not {r["match"] for r in rows} & sealed
    with args.out.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(json.dumps({"rows": len(rows), "candidates": len(candidates), "excluded": excluded,  # noqa: T201
                      "dropped_by_filters_before_n": dropped, "verifier_failures": 0,
                      "layouts": {k: sum(r["layout"] == k for r in rows) for k in LAYOUTS},
                      "hidden_speed_share": sum(r["speeds_hidden"] for r in rows) / len(rows),
                      "no_offside_share": sum(not r["offside"] for r in rows) / len(rows),
                      "kinds": {k: sum(r["moment_kind"] == k for r in rows) for k in ("kick", "carry")}}))  # fmt: skip


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("views")
    v.add_argument("--sft", type=Path, required=True)
    v.add_argument("--corpus", type=Path, required=True)
    v.add_argument("--out", type=Path, required=True)
    v.add_argument("--workers", type=int, default=8)
    t = sub.add_parser("tags")
    t.add_argument("--data", type=Path, required=True)
    t.add_argument("--corpus", type=Path, required=True)
    t.add_argument("--n", type=int, default=12000)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)
    {"views": views, "tags": tags}[args.cmd](args)


if __name__ == "__main__":
    main()
