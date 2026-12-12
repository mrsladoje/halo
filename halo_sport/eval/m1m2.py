"""M1 and M2: decisions and real passes generated from a match list, and their scoring (PRD §5.1, §6.5).

    # CPU: M1 decisions (every layout rendered), the M1 sets, and the M2 real-pass prompts of a match list
    python -m halo_sport.eval.m1m2 build --matches development --seed 7177 --moments 600 --workers 14 --out DIR
    # CPU: score the completions of one model (3 seeds) on the sets in DIR
    python -m halo_sport.eval.m1m2 score --items DIR --completions RAW_DIR --out summary.json

Held-out matches are sealed (``sealed.py``): ``build`` refuses them without ``--final-sealed-run`` and
``HALO_FINAL_EVAL=1``. The labelling is the corpus labelling (``generate_dataset.label`` at the corpus setting, the
g_min filter, 50/50 per band, no Gate 1b row selection: the Gate 2 development recipe); each kept decision is rendered
in all 3 layouts, so one item can be asked in its own layout, in both alternate layouts, and in plain words.

Item sets written by ``build``:
- ``m1.jsonl``: the M1 decisions (at most ``--n-m1``, DEFAULT 1,000), each in its generator layout, system prompt on.
  Slices: hidden speeds, no offside, alternate layout, difficulty band (the per-band diagnostic).
- ``m1_layout.jsonl``: 200 of them (fixed draw) in each of the 2 alternate layouts (400 items, layout invariance).
- ``m1_plain.jsonl``: the same 200 asked in plain words without the system prompt; the choice is read from prose.
- ``m2.jsonl``: every real pass of the matches whose target is a listed teammate, as a decision prompt (compact
  layout, offside applies) that holds the played pass as one option; ``completed`` and ``shot_within_10s`` are the
  real outcomes. M2 needs no engine labels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from halo_sport import evaluate as core
from halo_sport.eval import prompts, sealed
from halo_sport.eval import stats as st
from halo_sport.reward import SYSTEM_PROMPT, InvalidAnswer, OptionTruth, parse_answer

M1_N = 1000
SUBSET_N = 200
SUBSET_SEED = 2026_1210
ALT = core.ALT_LAYOUTS
PLAIN_MAX_TOKENS = 200
SHOT_WINDOW_S = 10.0
SETS = ("m1", "m1_layout", "m1_plain", "m2")


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def _write(path: Path, rows: Sequence[Mapping]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def read_jsonl(path: Path | str) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


# ---------------------------------------------------------------------------------------------------------------------
# M1 generation
# ---------------------------------------------------------------------------------------------------------------------


def m1_job(args) -> dict:
    """``generate_dataset._job`` without twins and re-sampled option sets, with the kept decision rendered in every
    layout (``renders``); the row's own layout is ``LAYOUTS[seed % 3]`` as in the corpus. Every rendered prompt
    passes ``tag_verifier.verify_written`` or the moment drops (``verifier_disagreement``)."""
    from halo_sport import generate_dataset as gd  # noqa: PLC0415 (the engine; the vLLM image never imports it)
    from halo_sport import tag_verifier  # noqa: PLC0415

    m, seed, consts = args
    start = time.perf_counter()
    d = gd.label(m, seed, consts)
    reason = gd.drop_reason(d)
    out = {"moment": m.key, "seconds": 0.0, "kept": reason is None, "dropped": reason}
    if d is not None:
        out |= {"kind": d.kind, "band": d.band, "g": d.g, "g_min": d.g_min, "hidden": d.perception.speeds_hidden,
                "offside": d.offside, "options": len(d.options)}  # fmt: skip
    if out["kept"]:
        layout = gd.LAYOUTS[seed % len(gd.LAYOUTS)]
        renders = {lay: gd.render_row(d, lay, seed) for lay in gd.LAYOUTS}
        bad = [x for r in renders.values() for x in tag_verifier.verify_written(r["prompt"], r["target"])]
        if bad:
            out |= {"kept": False, "dropped": gd.VERIFIER, "verifier": bad[:5]}
        else:
            row = renders[layout] | {"renders": {lay: r["prompt"] for lay, r in renders.items()}, "job_seed": seed}
            out["rows"] = [row]
    out["seconds"] = time.perf_counter() - start
    return out


def label_matches(matches: Sequence[str], n: int, seed: int, workers: int, out: Path, mirror: bool = True,
                  final_sealed_run: bool = False) -> dict:  # fmt: skip
    """Label ``n`` moments of ``matches`` (a fixed random order, each with its mirror) with ``m1_job`` and merge them
    with ``generate_dataset.merge`` (50/50 per band, no Gate 1b row selection). Writes ``out/rows.jsonl``,
    ``decisions.jsonl``, ``manifest.json``."""
    matches = sealed.check_matches(matches, final_sealed_run)
    from dataclasses import asdict, replace  # noqa: PLC0415

    from halo_sport import generate_dataset as gd  # noqa: PLC0415
    from halo_sport.decision import PerceptionConstants  # noqa: PLC0415

    out.mkdir(parents=True, exist_ok=True)
    consts = PerceptionConstants(key_samples=gd.CORPUS_KEY_SAMPLES, antithetic=True)
    t0 = time.perf_counter()
    found = gd.moments(matches)
    order = np.random.default_rng(seed).permutation(len(found))[:n]
    picked = [found[int(i)] for i in order]
    if mirror:
        picked = [x for m in picked for x in (m, replace(m, mirrored=True))]
    jobs = [(m, seed * 1_000_003 + k, consts) for k, m in enumerate(picked)]
    results = []
    if workers <= 1:
        it = map(m1_job, jobs)
        ex = None
    else:
        ex = ProcessPoolExecutor(workers)
        it = ex.map(m1_job, jobs, chunksize=2)
    try:
        for k, r in enumerate(it):
            results.append({"job": k} | r)
            if len(results) % 50 == 0:
                (out / "progress.txt").write_text(f"{len(results)} of {len(jobs)}\n")
    finally:
        if ex is not None:
            ex.shutdown()
    with (out / gd.LABELLED_FILE).open("w") as f:
        f.writelines(json.dumps(r) + "\n" for r in results)
    info = {"shard": 0, "shards": 1, "engine_commit": _engine_commit(), "key_samples": consts.key_samples,
            "antithetic": consts.antithetic, "perception": asdict(consts), "se_mult": gd.SE_MULT, "seed": seed,
            "mirror": mirror, "matches": list(matches), "moments_requested": n, "jobs_total": len(jobs),
            "jobs": len(jobs), "moments_by_source": gd.moment_counts([j[0] for j in jobs]),
            "moments_found_by_source": gd.moment_counts(found), "labelled": sum("kind" in r for r in results),
            "rows_before_balance": sum(len(r.get("rows", [])) for r in results),
            "drops": gd.drop_counts([r["dropped"] for r in results]), "workers": workers,
            "wall_seconds": time.perf_counter() - t0}  # fmt: skip
    (out / gd.SHARD_FILE).write_text(json.dumps(info, indent=1) + "\n")
    manifest = gd.merge([out], out, "rows-only", allow_unbalanced=True, rule_select=False)
    manifest["moments_found"] = len(found)
    manifest["wall_seconds_label"] = info["wall_seconds"]
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def _engine_commit() -> str:
    try:
        from halo_sport import generate_dataset as gd  # noqa: PLC0415

        return gd.engine_commit()
    except Exception:  # noqa: BLE001 (a job checkout without git)
        return "unknown"


def subset(rows: Sequence[Mapping], n: int = SUBSET_N, seed: int = SUBSET_SEED) -> list[dict]:
    """A fixed draw of ``n`` rows, stratified by band and trap/safe (largest remainder), in id order."""
    cells: dict[tuple, list] = {}
    for r in sorted(rows, key=lambda r: r["id"]):
        cells.setdefault((r["band"], r["kind"]), []).append(r)
    n = min(n, len(rows))
    quota = {c: n * len(v) / len(rows) for c, v in cells.items()}
    take = {c: int(q) for c, q in quota.items()}
    for c in sorted(quota, key=lambda c: (quota[c] - take[c], c), reverse=True)[: n - sum(take.values())]:
        take[c] += 1
    rng = np.random.default_rng(seed)
    out = []
    for c in sorted(cells):
        idx = sorted(rng.choice(len(cells[c]), take[c], replace=False))
        out += [cells[c][i] for i in idx]
    return sorted(out, key=lambda r: r["id"])


def plain_prompt(row: Mapping) -> str:
    """The plain-words question of a row (``make_replay``: the compact prompt, its last line replaced by a question)."""
    from halo_sport.jobs import make_replay as mr  # noqa: PLC0415

    base = dict(row) | {"prompt": row["renders"]["compact"]}
    q = mr.plain_question(base, mr.parse_options(base["prompt"]), SUBSET_SEED)
    return mr.plain_prompt(base, q)


def m1_sets(rows: Sequence[Mapping], n_m1: int = M1_N) -> dict[str, list[dict]]:
    """The M1 item sets from the merged rows (rows in their merged order; the first ``n_m1``)."""
    m1 = [dict(r) | {"set": "m1", "max_tokens": core.MAX_TOKENS} for r in rows[:n_m1]]
    sub = subset(m1)
    layout = [{k: v for k, v in r.items() if k != "renders"} | {
        "id": f"{r['id']}|{lay}", "base_id": r["id"], "set": "m1_layout", "layout": lay, "prompt": r["renders"][lay]}
        for r in sub for lay in ALT]  # fmt: skip
    plain = [{k: v for k, v in r.items() if k != "renders"} | {
        "id": f"{r['id']}|plain", "base_id": r["id"], "set": "m1_plain", "system": None, "prompt": plain_prompt(r),
        "max_tokens": PLAIN_MAX_TOKENS, "layout": "plain"} for r in sub]  # fmt: skip
    return {"m1": m1, "m1_layout": layout, "m1_plain": plain}


# ---------------------------------------------------------------------------------------------------------------------
# M2 generation: real passes as decision prompts
# ---------------------------------------------------------------------------------------------------------------------


def _played_type(dist: float, high: bool) -> str:
    from halo_sport.options import DRIVEN_MAX, GROUND_MAX  # noqa: PLC0415

    if high:
        return "lofted:long"
    return "ground" if dist <= GROUND_MAX else "driven" if dist <= DRIVEN_MAX else "lofted:long"


def m2_job(args) -> dict:
    """One real pass -> one prompt with the played pass as an option, or the reason it is dropped."""
    from halo_sport import generate_dataset as gd  # noqa: PLC0415
    from halo_sport.causal_tags import perceived_scene  # noqa: PLC0415
    from halo_sport.decision import (  # noqa: PLC0415
        ATTACKERS,
        PromptOption,
        assign_ids,
        perceive,
        perception_drop_reason,
    )
    from halo_sport.gate1a_movement import query_at, track  # noqa: PLC0415
    from halo_sport.options import MAX_OPTIONS, decision_options, pass_option  # noqa: PLC0415

    p, shots, seed, consts = args
    tr = track(p["match"])
    f = p["frame"] - int(round(gd.LEAD_S * tr.fps))
    base = {"match": p["match"], "release_frame": p["frame"], "completed": p["completed"], "high": p["high"]}
    if f < 0 or tr.period[f] != tr.period[p["frame"]] or not gd.eligible(tr, f, p["passer"]):
        return base | {"dropped": "not_eligible"}
    m = gd.Moment(p["match"], int(f), p["passer"], p["sign"])
    rng = np.random.default_rng(seed)
    frame = gd.true_frame(m)
    perception = perceive(frame, rng, consts)
    why = perception_drop_reason(perception)
    if why:
        return base | {"dropped": why}
    ids = assign_ids(perception, rng)
    query = query_at(m.match, m.frame, m.kicker, m.sign)
    mates = [q for q in perception.players if q.team == ATTACKERS]
    target = [q for q in mates if int(query.att_cols[q.index]) == p["target"]]
    if not target:
        return base | {"dropped": "target_not_listed"}
    tgt = target[0]
    name = next(n for n, q in ids.items() if q is tgt)
    scene = perceived_scene(perception, True)
    try:
        options, who = decision_options(scene, m.match, m.frame)
        shown = gd.prompt_options(perception, ids, options, who)
    except ValueError as e:
        return base | {"dropped": f"options: {e}"}
    you = np.array([perception.you.x, perception.you.y])
    aim = pass_option(np.zeros(2), np.array([tgt.x, tgt.y])).aim
    played = PromptOption(name, aim, _played_type(float(np.hypot(*(np.array(aim) - you))), p["high"]))
    at = [k for k, o in enumerate(shown) if o.target == name]
    if at:
        k = at[0]
        shown[k] = played
    elif len(shown) >= MAX_OPTIONS:
        k = int(rng.integers(len(shown)))
        while shown[k].target == "goal" and len(shown) > 1:
            k = (k + 1) % len(shown)
        shown[k] = played
    else:
        k = int(rng.integers(len(shown) + 1))
        shown.insert(k, played)
    prompt = gd.render_layout(perception, shown, ids, "compact", True, np.random.default_rng(seed))
    team = int(tr.team[p["passer"]])
    window = int(round(SHOT_WINDOW_S * tr.fps))
    shot = any(team == t and p["frame"] < sf <= p["frame"] + window and tr.period[sf] == tr.period[p["frame"]]
               for sf, t in shots)  # fmt: skip
    return base | {"dropped": None, "item": {
        "id": f"{p['match']}:{p['frame']}:pass", "match": p["match"], "frame": int(f), "release_frame": p["frame"],
        "set": "m2", "system": SYSTEM_PROMPT, "prompt": prompt, "max_tokens": core.MAX_TOKENS,
        "played_option": k + 1, "n_options": len(shown), "is_shot": [o.target == "goal" for o in shown],
        "listed_ids": sorted(ids), "completed": bool(p["completed"]), "shot_within_10s": bool(shot),
        "real_high": bool(p["high"]), "speeds_hidden": perception.speeds_hidden, "layout": "compact",
        "offside": True}}  # fmt: skip


def build_m2(
    matches: Sequence[str], seed: int, workers: int, final_sealed_run: bool = False
) -> tuple[list[dict], dict]:
    """Every real pass of ``matches`` with a target and an outcome (``tracking_data.skillcorner_passes``) as an M2
    item, and the drop counts. A real shot by the passer's team within 10 s after the release sets
    ``shot_within_10s``."""
    matches = sealed.check_matches(matches, final_sealed_run)
    from halo_sport import generate_dataset as gd  # noqa: PLC0415
    from halo_sport import tracking_data as td  # noqa: PLC0415
    from halo_sport.decision import PerceptionConstants  # noqa: PLC0415
    from halo_sport.gate1a_movement import track  # noqa: PLC0415

    consts = PerceptionConstants()
    jobs = []
    for match in matches:
        tr = track(match)
        shots = [(r.frame, int(tr.team[r.kicker])) for r in gd.real_releases(match) if r.event == "shot"]
        for k, rp in enumerate(td.skillcorner_passes(match, tr)):
            p = {"match": match, "frame": rp.frame, "passer": rp.passer, "target": rp.target, "sign": rp.attack_sign,
                 "completed": rp.completed, "high": rp.high}  # fmt: skip
            jobs.append((p, shots, seed * 1_000_003 + int(_sha(match)[:6], 16) * 10_000 + k, consts))
    if workers <= 1:
        res = list(map(m2_job, jobs))
    else:
        with ProcessPoolExecutor(workers) as ex:
            res = list(ex.map(m2_job, jobs, chunksize=8))
    items = [r["item"] for r in res if r["dropped"] is None]
    seen, uniq = set(), []
    for it in items:
        if it["id"] not in seen:
            seen.add(it["id"])
            uniq.append(it)
    info = {"passes": len(jobs), "items": len(uniq), "drops": dict(Counter(r["dropped"] for r in res if r["dropped"])),
            "completed_share": st.nanmean(i["completed"] for i in uniq),
            "shot_within_10s_share": st.nanmean(i["shot_within_10s"] for i in uniq)}  # fmt: skip
    return uniq, info


# ---------------------------------------------------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------------------------------------------------


def _estimates(row: Mapping, text: str) -> list | None:
    truth, listed = core.truth_of(row)
    try:
        return list(parse_answer(text, truth, listed).estimates)
    except (InvalidAnswer, ArithmeticError, ValueError):
        return None


def grade_factored(row: Mapping, comp: Mapping) -> dict:
    """A factored-prompt answer (``prompts.parse_factored``) graded like ``evaluate.grade``: skill (0 when invalid),
    top-1, the written ``p`` and the model's own ``ev``; reward parts are NaN (no ``<decision>`` contract)."""
    truth, _ = core.truth_of(row)
    ev_true = [o.ev for o in truth]
    cut = comp.get("finish_reason") == "length"
    got = None if cut else prompts.parse_factored(comp["text"], len(truth))
    g = {"id": row["id"], "valid": got is not None, "cut": cut, "reason": None if got else "factored format",
         "choice": None, **dict.fromkeys(core.PARTS, math.nan), "skill": 0.0, "top1": False, "p": None, "ev": None,
         "true_p": [o.p for o in truth], "true_ev": ev_true, "slices": core.slices_of(row),
         "brier_p": math.nan, "mae_v": math.nan, "mae_c": math.nan}  # fmt: skip
    if got:
        k = got["choice"]
        g |= {"choice": k, "skill": st.skill_of(k - 1, ev_true), "top1": bool(st.top1_of(k - 1, ev_true)),
              "p": [got["est"][i][0] for i in range(1, len(truth) + 1)],
              "ev": [got["ev"][i] for i in range(1, len(truth) + 1)]}  # fmt: skip
        g["brier_p"] = float(np.mean([(a - o.p) ** 2 for a, o in zip(g["p"], truth, strict=True)]))
    return g


def grade_m1(row: Mapping, comp: Mapping, mode: str = "decision") -> dict:
    """The core grade plus the Brier of ``P`` (mean over options of ``(p_hat - P)^2``) and the MAE of ``V`` and ``C``
    (mean over options), on valid answers (NaN on an invalid one)."""
    if mode == "factored":
        return grade_factored(row, comp)
    g = core.grade(row, comp["text"], comp.get("finish_reason"))
    g |= {"brier_p": math.nan, "mae_v": math.nan, "mae_c": math.nan}
    if g["valid"]:
        truth, _ = core.truth_of(row)
        est = _estimates(row, comp["text"])
        if est:
            g["brier_p"] = float(np.mean([(float(e.p) - o.p) ** 2 for e, o in zip(est, truth, strict=True)]))
            g["mae_v"] = float(np.mean([abs(float(e.v) - o.v) for e, o in zip(est, truth, strict=True)]))
            g["mae_c"] = float(np.mean([abs(float(e.c) - o.c) for e, o in zip(est, truth, strict=True)]))
    return g


def parse_options(prompt: str) -> list[dict]:
    """``make_replay.parse_options`` (copied: the vLLM venv scores without the engine) that also reads a plain-words
    prompt: the printed options of a prompt in any of the 3 layouts, ``id``, ``target``, ``type``."""
    lines = prompt.split("\nOPTIONS\n", 1)[1].splitlines()
    lines = [ln for ln in lines if ln.strip() and not ln.startswith("Choose")]
    out = []
    if "=" in lines[0]:
        for ln in [x for x in lines if x.split()[0].isdigit()]:  # a plain-words question ends the list
            head, *kv = ln.split()
            d = dict(x.split("=", 1) for x in kv)
            out.append({"id": int(head), "target": d["target"], "type": d["type"]})
    else:
        cols = lines[0].split()
        for ln in [x for x in lines[1:] if x.split()[0].isdigit()]:
            d = dict(zip(cols, ln.split(), strict=False))
            out.append({"id": int(d["id"]), "target": d["target"], "type": d["type"]})
    return out


_OPTION_WORD = re.compile(r"\boption\s*#?\s*(\d+)", re.I)


def prose_choice(prompt: str, text: str) -> int | None:
    """The 1-based option a plain-words answer picks: the only option number it names, else the only printed target
    (``T5``, ``ahead:T5`` by its player, ``goal`` by shoot/shot) it names; ``None`` when it names none or several."""
    text = re.sub(r"<\|channel>.*?<channel\|>|<think>.*?</think>", "", text, flags=re.S)
    opts = parse_options(prompt)
    named = {int(k) for k in _OPTION_WORD.findall(text)} & {o["id"] for o in opts}
    if len(named) == 1:
        return named.pop()
    if named:
        return None
    hits = set()
    for o in opts:
        t = o["target"]
        if o["type"].startswith("shot") or t == "goal":
            pat = r"\b(shoot|shot|shooting)\b"
        else:
            pat = rf"\b{re.escape(t.split(':', 1)[-1])}\b"
        if re.search(pat, text, re.I):
            hits.add(o["id"])
    return hits.pop() if len(hits) == 1 else None


def grade_plain(row: Mapping, comp: Mapping, mode: str = "decision") -> dict:
    truth, _ = core.truth_of(row)
    ev = [o.ev for o in truth]
    k = prose_choice(row["prompt"], comp["text"])
    valid = k is not None and 1 <= k <= len(ev)
    return {"id": row["id"], "valid": valid, "choice": k, "skill": st.skill_of(k - 1, ev) if valid else 0.0,
            "top1": st.top1_of(k - 1, ev) if valid else 0.0, "leak": bool(core.leaks(comp["text"]))}  # fmt: skip


def grade_m2(item: Mapping, comp: Mapping, mode: str = "decision") -> dict:
    """The model's ``p`` and ``v`` of the played option (``None`` on an invalid answer)."""
    truth = [OptionTruth(0.0, 0.0, 0.0, 0.0, is_shot=s) for s in item["is_shot"]]
    out = {"id": item["id"], "valid": False, "p": None, "v": None}
    if comp.get("finish_reason") == "length":
        return out
    if mode == "factored":
        got = prompts.parse_factored(comp["text"], len(truth))
        if got is None:
            return out
        p, v, _ = got["est"][item["played_option"]]
        return out | {"valid": True, "p": p, "v": v}
    try:
        est = parse_answer(comp["text"], truth, frozenset(item["listed_ids"])).estimates
    except (InvalidAnswer, ArithmeticError, ValueError):
        return out
    e = est[item["played_option"] - 1]
    return out | {"valid": True, "p": float(e.p), "v": float(e.v)}


METRICS_M1 = ("skill", "top1", "valid", "brier_p", "mae_v", "mae_c", "r_why", "r_audit", "r_arith", "reward")


def _per_item(grades_by_seed: Mapping[int, Sequence[Mapping]], key: str) -> dict[str, float]:
    per = {s: {g["id"]: (float(g[key]) if g[key] is not None else math.nan) for g in gs}
           for s, gs in grades_by_seed.items()}  # fmt: skip
    return st.seed_mean(per)


def summarize_m1(rows: Mapping[str, Mapping], grades_by_seed: Mapping[int, Sequence[Mapping]]) -> dict:
    """Seed means per item, then means with 95% bootstrap CIs; slices and the per-band diagnostic on skill."""
    out: dict = {"n_items": len(rows), "seeds": sorted(grades_by_seed), "metrics": {}, "per_item": {}}
    for key in METRICS_M1:
        vals = _per_item(grades_by_seed, key)
        out["per_item"][key] = vals
        out["metrics"][key] = st.boot_ci(list(vals.values()))
    skill = out["per_item"]["skill"]
    slices: dict[str, list] = {}
    for i, r in rows.items():
        names = core.slices_of(r) + [f"band_{r.get('band')}", f"kind_{r.get('kind')}", f"layout_{r.get('layout')}"]
        for s in names:
            slices.setdefault(s, []).append(skill.get(i, math.nan))
    out["slices_skill"] = {s: (*st.boot_ci(v), len(v)) for s, v in sorted(slices.items())}
    flat = [g for gs in grades_by_seed.values() for g in gs]
    out["rho_p_ev"] = core.rho_report(flat)
    out["cut_share"] = st.nanmean(float(g["cut"]) for g in flat)
    return out


def summarize_simple(grades_by_seed: Mapping[int, Sequence[Mapping]], keys=("skill", "top1", "valid")) -> dict:
    out: dict = {"metrics": {}, "per_item": {}}
    for key in keys:
        vals = _per_item(grades_by_seed, key)
        out["per_item"][key] = vals
        out["metrics"][key] = st.boot_ci(list(vals.values()))
    return out


def summarize_m2(items: Mapping[str, Mapping], grades_by_seed: Mapping[int, Sequence[Mapping]]) -> dict:
    """Per pass: the seed mean of the valid ``p`` and ``v``; Brier and AUC of ``p`` vs completion, AUC of ``v`` vs a
    shot within 10 s, with 95% bootstrap CIs over passes; the valid share."""
    p = _per_item(grades_by_seed, "p")
    v = _per_item(grades_by_seed, "v")
    valid = _per_item(grades_by_seed, "valid")
    ids = [i for i in items if math.isfinite(p.get(i, math.nan))]
    y = np.array([items[i]["completed"] for i in ids], float)
    s = np.array([items[i]["shot_within_10s"] for i in ids], float)
    pp = np.array([p[i] for i in ids])
    vv = np.array([v[i] for i in ids])
    idx = np.arange(len(ids))

    def ci(f):
        return st.boot_ci(idx, stat=lambda j: f(j.astype(int))) if len(ids) else (math.nan,) * 3

    return {
        "n_passes": len(items), "n_scored": len(ids), "valid_share": st.boot_ci(list(valid.values())),
        "completed_share": float(y.mean()) if len(y) else math.nan,
        "brier_p": ci(lambda j: st.brier(pp[j], y[j])), "auc_p": ci(lambda j: st.auc(pp[j], y[j])),
        "auc_v_shot10": ci(lambda j: st.auc(vv[j], s[j])),
        "per_item": {"p": p, "v": v, "sq_err": {i: (p[i] - float(items[i]["completed"])) ** 2 for i in ids}},
    }  # fmt: skip


def load_sets(items_dir: Path, final_sealed_run: bool = False) -> dict[str, list[dict]]:
    """The item sets in ``items_dir``; every match they hold must pass the seal."""
    out = {}
    for name in SETS:
        path = items_dir / f"{name}.jsonl"
        if path.exists():
            out[name] = read_jsonl(path)
            sealed.check_matches({r["match"] for r in out[name]}, final_sealed_run)
    return out


def score_all(sets: Mapping[str, Sequence[Mapping]], comps: Mapping[str, Mapping[int, Sequence[Mapping]]],
              mode: str = "decision") -> dict:  # fmt: skip
    """``comps[set][seed]`` = completions -> the M1 and M2 summaries (``mode``: the prompt mode they answered)."""
    out = {}
    for name, rows in sets.items():
        by_id = {r["id"]: r for r in rows}
        got = comps.get(name, {})
        if not got:
            continue
        grader = {"m1": grade_m1, "m1_layout": grade_m1, "m1_plain": grade_plain, "m2": grade_m2}[name]
        grades = {s: [grader(by_id[c["id"]], c, mode) for c in cs if c["id"] in by_id] for s, cs in got.items()}
        if name == "m1":
            out[name] = summarize_m1(by_id, grades)
        elif name == "m2":
            out[name] = summarize_m2(by_id, grades)
        else:
            out[name] = summarize_simple(grades)
            if name == "m1_layout":
                for lay in ALT:
                    sub = {s: [g for g in gs if g["id"].endswith("|" + lay)] for s, gs in grades.items()}
                    out[name][lay] = summarize_simple(sub)["metrics"]
    return out


def fake_completions(rows: Sequence[Mapping], kind: str = "engine") -> list[dict]:
    """Dry-run answers with no model: the engine's own answer (``target``) or an invalid one."""
    out = []
    for r in rows:
        text = r.get("target", "") if kind == "engine" else "I cannot answer."
        out.append({"id": r["id"], "text": text, "finish_reason": "stop"})
    return out


def _build(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    matches = sealed.matches_from_args(args)
    gen = out / "_m1_labelled"
    report: dict = {"matches": list(matches), "seed": args.seed}
    if args.moments:
        man = label_matches(matches, args.moments, args.seed, args.workers, gen, not args.no_mirror,
                            args.final_sealed_run)  # fmt: skip
        rows = read_jsonl(gen / "rows.jsonl")
        sets = m1_sets(rows, args.n_m1)
        for name, items in sets.items():
            _write(out / f"{name}.jsonl", items)
        report["m1"] = {"rows_merged": len(rows), "m1_items": len(sets["m1"]), "short_of": max(0, args.n_m1 - len(rows)),
                        "layout_items": len(sets["m1_layout"]), "plain_items": len(sets["m1_plain"]),
                        "drops": man["drops"], "bands": man["balance"], "labelled_jobs": man["moments"],
                        "kept_jobs": man["kept"], "wall_seconds": man["wall_seconds_label"],
                        "cpu_seconds_per_job": man["cpu_seconds_per_moment"]}  # fmt: skip
    if not args.no_m2:
        items, info = build_m2(matches, args.seed, args.workers, args.final_sealed_run)
        _write(out / "m2.jsonl", items)
        report["m2"] = info
    report["sha256"] = {p.name: _sha(p.read_text()) for p in sorted(out.glob("*.jsonl"))}
    (out / "build_manifest.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
    sys.stdout.write(json.dumps({k: v for k, v in report.items() if k != "sha256"}, indent=1, default=str) + "\n")


def read_completions(raw: Path) -> dict[str, dict[int, list[dict]]]:
    """``raw/<set>.seed<k>.jsonl`` -> ``{set: {seed: completions}}``."""
    out: dict[str, dict[int, list[dict]]] = {}
    for p in sorted(Path(raw).glob("*.seed*.jsonl")):
        name, seed = p.name[: -len(".jsonl")].rsplit(".seed", 1)
        out.setdefault(name, {})[int(seed)] = read_jsonl(p)
    return out


def _score(args) -> None:
    sets = load_sets(Path(args.items), args.final_sealed_run)
    summary = score_all(sets, read_completions(Path(args.completions)), args.mode)
    Path(args.out).write_text(json.dumps(summary, indent=1, default=float) + "\n")
    brief = {k: {m: v for m, v in s.items() if m != "per_item"} for k, s in summary.items()}
    sys.stdout.write(json.dumps(brief, indent=1, default=float) + "\n")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    sealed.add_args(b)
    b.add_argument("--seed", type=int, required=True, help="the generator seed (held-out: the unseen M1 seed)")
    b.add_argument("--moments", type=int, default=0, help="moments to label for M1 (0: no M1)")
    b.add_argument("--n-m1", type=int, default=M1_N)
    b.add_argument("--workers", type=int, default=8)
    b.add_argument("--no-mirror", action="store_true")
    b.add_argument("--no-m2", action="store_true")
    b.add_argument("--out", required=True)
    s = sub.add_parser("score")
    s.add_argument("--items", required=True)
    s.add_argument("--completions", required=True, help="dir of <set>.seed<k>.jsonl")
    s.add_argument("--out", required=True)
    s.add_argument("--mode", choices=prompts.MODES, default="decision")
    s.add_argument(sealed.CLI_FLAG, dest="final_sealed_run", action="store_true")
    args = ap.parse_args(argv)
    {"build": _build, "score": _score}[args.cmd](args)


if __name__ == "__main__":
    main()
