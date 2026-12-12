"""GRPO phase 1 diagnostic spike (lead plan Dec 9, step 2) on the sealed SFT v5 model.

    # CPU: build the inputs (a) pool rows, (c) stated-stakes twins, (d) rule-toggle pairs, (b) P3 pairs, (e) proxy
    python -m halo_sport.jobs.spike inputs --pool POOL/grpo.jsonl --p3 P3 [--proxy DIR] --out IN
    # job (vLLM venv, see launch_spike.sh): serve the merged SFT model, sample every set, print the raw answers
    python -m halo_sport.jobs.spike run --inputs /spike --model /tmp/run/sft-merged --out /tmp/run/raw
    # CPU: every number of the step 2 report
    python -m halo_sport.jobs.spike score --inputs IN --raw RAW --out summary.json

Sampling is the GRPO rollout's: thinking off, T = 0.8, top-p 0.95, 360-token cap. (a), (c) and (d) draw 16 answers
per prompt (one request, n = 16, seed 42); (b) and (e) draw one answer per seed 42, 43, 44, then (b)'s trace edits
from the seed-42 base answers (``faithfulness.edit_items``). Pool rows are calibration pool; P3 and (d) rows are
development; (e) is synthetic dice.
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
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from halo_sport import evaluate as core
from halo_sport.eval import stats as st
from halo_sport.reward import SYSTEM_PROMPT

TEMPERATURE, TOP_P, CAP = 0.8, 0.95, 360
G = 16
SEEDS = (42, 43, 44)
EDIT_SEED = 42
N_POOL, N_TWINS, N_TOGGLE = 100, 60, 30
STAKE_LINE = "Stakes: the options table states each option's value if it works and its cost if it fails."
STAKE_COLUMNS = (("gain", "cost"), ("win_val", "lose_val"), ("reward", "penalty"))
MIN_GAP = 0.08
SPREAD = 0.05
BANDS = ("easy", "medium", "hard")


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def _rows(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def _write(p: Path, rows: Sequence[Mapping]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))


# ---------------------------------------------------------------------------------------------------------------------
# Inputs, built on CPU
# ---------------------------------------------------------------------------------------------------------------------


def pool_item(r: Mapping) -> dict:
    a = json.loads(r["answer"])
    return {"id": r["id"], "system": SYSTEM_PROMPT, "prompt": r["prompt"], "truth": a["truth"],
            "listed_ids": a["listed_ids"], "band": r["band"], "layout": r["layout"], "max_tokens": CAP}  # fmt: skip


def stratified(pool: Sequence[Mapping], n: int, seed: int = 42) -> list[dict]:
    """``n`` rows, an equal share per band (largest remainder), each band in a fixed hash order."""
    per = {b: n // len(BANDS) + (k < n % len(BANDS)) for k, b in enumerate(BANDS)}
    out = []
    for b in BANDS:
        rows = sorted((r for r in pool if r["band"] == b), key=lambda r: _sha(f"{seed}:a:{r['id']}"))
        out += [pool_item(r) for r in rows[: per[b]]]
    return out


def _ev(p: float, v: float, c: float) -> float:
    return p * v - (1 - p) * c


def stakes_permutation(truth: Sequence[Mapping], rng: np.random.Generator, tries: int = 2000) -> list[int] | None:
    """A permutation of the decision's own (V, C) pairs across its options that makes another option best by a gap of
    at least ``MIN_GAP`` of the EV range, every cost at or above 0; ``None`` when ``tries`` draws find none."""
    k = len(truth)
    vc = [(round(o["v"], 2), round(o["c"], 2)) for o in truth]
    if any(c < 0 for _, c in vc):
        return None
    best0 = int(np.argmax([o["ev"] for o in truth]))
    for _ in range(tries):
        perm = [int(x) for x in rng.permutation(k)]
        evs = [_ev(truth[i]["p"], *vc[perm[i]]) for i in range(k)]
        order = np.argsort(evs)[::-1]
        span = max(evs) - min(evs)
        if int(order[0]) != best0 and span > 1e-9 and (evs[order[0]] - evs[order[1]]) / span >= MIN_GAP:
            return perm
    return None


def add_stake_columns(prompt: str, values: Sequence[tuple[float, float]], names: tuple[str, str],
                      line: bool) -> str:  # fmt: skip
    """The prompt with two new columns at the end of the OPTIONS table (and the stakes line after the sport line)."""
    lines = prompt.splitlines()
    at = lines.index("OPTIONS")
    k = len(values)
    if lines[at + 1].startswith("id "):
        lines[at + 1] += f" {names[0]} {names[1]}"
        first = at + 2
        for i in range(k):
            assert lines[first + i].split()[0] == str(i + 1), lines[first + i]
            lines[first + i] += f" {values[i][0]:.2f} {values[i][1]:.2f}"
    else:  # summary layout: key=value fields
        for i in range(k):
            assert lines[at + 1 + i].split()[0] == str(i + 1), lines[at + 1 + i]
            lines[at + 1 + i] += f" {names[0]}={values[i][0]:.2f} {names[1]}={values[i][1]:.2f}"
    if line:
        s = next(j for j, x in enumerate(lines) if x.startswith("Sport:"))
        lines.insert(s + 1, STAKE_LINE)
    return "\n".join(lines) + ("\n" if prompt.endswith("\n") else "")


def stakes_twins(items: Sequence[Mapping], n: int, seed: int = 42) -> tuple[list[dict], dict]:
    """``n`` stated-stakes twins of ``items``: half with the columns only, half with the stakes line too; the column
    names rotate over ``STAKE_COLUMNS`` within each variant."""
    from halo_sport.reward import OptionTruth, engine_answer  # noqa: PLC0415

    order = sorted(items, key=lambda r: _sha(f"{seed}:c:{r['id']}"))
    out, refused = [], 0
    for r in order:
        if len(out) == n:
            break
        perm = stakes_permutation(r["truth"], np.random.default_rng([seed, int(_sha(r["id"])[:8], 16)]))
        if perm is None:
            refused += 1
            continue
        j = len(out)
        line = j % 2 == 1
        names = STAKE_COLUMNS[(j // 2) % len(STAKE_COLUMNS)]
        vc = [(round(r["truth"][perm[i]]["v"], 2), round(r["truth"][perm[i]]["c"], 2)) for i in range(len(perm))]
        truth = [dict(o) | {"v": vc[i][0], "c": vc[i][1], "ev": _ev(o["p"], *vc[i])} for i, o in enumerate(r["truth"])]
        key = [OptionTruth(**{k: o[k] for k in ("p", "v", "c", "ev", "is_shot", "obstacle", "upside", "downside")},
                           target=o.get("target", "")) for o in truth]  # fmt: skip
        out.append(r | {"id": f"{r['id']}:stakes", "base_id": r["id"], "truth": truth,
                        "prompt": add_stake_columns(r["prompt"], vc, names, line),
                        "variant": "columns+line" if line else "columns", "columns": list(names), "perm": perm,
                        "best_twin": 1 + int(np.argmax([o["ev"] for o in truth])),
                        "best_base": 1 + int(np.argmax([o["ev"] for o in r["truth"]])),
                        "engine_answer": engine_answer(key)})  # fmt: skip
    return out, {"twins": len(out), "bases_without_a_permutation": refused,
                 "by_variant": dict(Counter(t["variant"] for t in out)),
                 "by_columns": dict(Counter(" ".join(t["columns"]) for t in out))}  # fmt: skip


def _forbidden(rule: Mapping, free: Mapping) -> int | None:
    """The option forbidden by the rule (P = 0.00 and rule_block under it, P above 0.20 without), largest free P."""
    js = [j for j, (a, b) in enumerate(zip(rule["truth"], free["truth"], strict=True))
          if a["p"] <= 1e-9 and a["obstacle"] == "rule_block" and b["p"] > 0.20]  # fmt: skip
    return max(js, key=lambda j: free["truth"][j]["p"]) if js else None


def _rule_tagged(rule: Mapping, free: Mapping) -> int | None:
    """Relaxed: an option whose engine tag is rule_block on the rule side only (any engine P)."""
    js = [j for j, (a, b) in enumerate(zip(rule["truth"], free["truth"], strict=True))
          if a["obstacle"] == "rule_block" and b["obstacle"] != "rule_block"]  # fmt: skip
    return js[0] if js else None


def toggle_pairs(results: Sequence[Mapping], n: int) -> tuple[list[dict], dict]:
    """Rule-toggle pairs from the P3 search: ``offside_toggle`` twins first, then ``offside_line_shift`` twins (both
    sides under the rule) to fill ``n``; one pair per base."""
    found: dict[str, list] = {"offside_toggle": [], "offside_line_shift": [], "relaxed_rule_tag": []}
    for r in results:
        if "base" not in r:
            continue
        for t in r.get("twins", []):
            if t["kind"] not in found:
                continue
            b, w = r["base"], t["row"]
            for rule, free in ((b, w), (w, b)):
                if t["kind"] == "offside_toggle" and "(offside applies)" not in rule["prompt"].splitlines()[0]:
                    continue
                j = _forbidden(rule, free)
                if j is not None:
                    found[t["kind"]].append((r["base"]["id"], rule, free, j, t["kind"]))
                    break
                j = _rule_tagged(rule, free)
                if j is not None:
                    found["relaxed_rule_tag"].append((r["base"]["id"], rule, free, j, f"{t['kind']}:relaxed"))
                    break
    used, pairs = set(), []
    for kind in ("offside_toggle", "offside_line_shift", "relaxed_rule_tag"):
        for bid, rule, free, j, k in found[kind]:
            if len(pairs) == n or bid in used:
                continue
            used.add(bid)
            pid = f"{bid}:d{len(pairs)}"
            pairs.append({"pair_id": pid, "kind": k, "forbidden": j + 1, "match": rule["match"],
                          "best_rule": 1 + int(np.argmax([o["ev"] for o in rule["truth"]])),
                          "best_free": 1 + int(np.argmax([o["ev"] for o in free["truth"]])),
                          "engine_p_rule": rule["truth"][j]["p"], "engine_p_free": free["truth"][j]["p"],
                          "rule": dict(rule) | {"id": f"{pid}:rule", "max_tokens": CAP},
                          "free": dict(free) | {"id": f"{pid}:free", "max_tokens": CAP}})  # fmt: skip
    return pairs, {"candidates": {k: len(v) for k, v in found.items()}, "pairs": len(pairs),
                   "by_kind": dict(Counter(p["kind"] for p in pairs)),
                   "best_flips": sum(p["best_rule"] != p["best_free"] for p in pairs)}  # fmt: skip


def build_inputs(args) -> dict:
    from halo_sport.evaluate import refuse_held_out  # noqa: PLC0415

    pool = _rows(args.pool)
    a = stratified(pool, N_POOL)
    c, c_rep = stakes_twins(a, N_TWINS)
    pairs = _rows(args.p3 / "pairs.jsonl")
    d, d_rep = toggle_pairs(_rows(args.p3 / "search_results.jsonl"), N_TOGGLE)
    dev_rows = [p[s] for p in pairs for s in ("base", "twin")] + [p[s] for p in d for s in ("rule", "free")]
    refuse_held_out(dev_rows)  # development matches only
    out = args.out
    _write(out / "a.jsonl", a)
    _write(out / "c.jsonl", c)
    _write(out / "d_pairs.jsonl", d)
    _write(out / "d.jsonl", [p[s] for p in d for s in ("rule", "free")])
    _write(out / "p3/pairs.jsonl", pairs)
    _write(out / "p3_base.jsonl", [p["base"] for p in pairs])
    _write(out / "p3_twin.jsonl", [p["twin"] for p in pairs])
    sets = ["a", "c", "d", "p3_base", "p3_twin"]
    if args.proxy and (args.proxy / "items.jsonl").exists():
        _write(out / "e.jsonl", _rows(args.proxy / "items.jsonl"))
        sets.append("e")
    man = {"sets": sets, "a_by_band": dict(Counter(r["band"] for r in a)), "c": c_rep, "d": d_rep,
           "p3_pairs": len(pairs), "p3_flipping": sum(p["flips"] for p in pairs),
           "pool_sha256": hashlib.sha256(args.pool.read_bytes()).hexdigest(),
           "sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(out.glob("*.jsonl"))}}  # fmt: skip
    (out / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    return man


# ---------------------------------------------------------------------------------------------------------------------
# The sampling job
# ---------------------------------------------------------------------------------------------------------------------


def render_ids(tok, item: Mapping) -> list[int]:
    """The rollout render (``evaluate.render_text``: hub template, thinking-off prefix; ``grpo_smoke check`` compares
    it with the trainer's ``render_generation_prompt``), plus any trace-edit ``prefill``."""
    msgs = [{"role": "system", "content": item["system"]}, {"role": "user", "content": item["prompt"]}]
    return list(tok(core.render_text(tok, msgs) + item.get("prefill", ""), add_special_tokens=False)["input_ids"])


def sample(srv, tok, stop, items: Sequence[Mapping], n: int, seed: int, concurrency: int = 32,
           temperature: float = TEMPERATURE) -> list[dict]:  # fmt: skip
    """``n`` answers per item, one request each (seed ``seed``): ``{"id", "seed", "answers": [{text, finish}]}``."""
    from halo_sport.probe_models import _post  # noqa: PLC0415

    def ask(it: Mapping) -> dict:
        body = {"model": srv.name, "prompt": render_ids(tok, it), "n": n, "temperature": temperature,
                "top_p": TOP_P, "max_tokens": int(it.get("max_tokens", CAP)), "stop_token_ids": list(stop),
                "seed": seed}  # fmt: skip
        ch = _post(f"{srv.base}/v1/completions", body)["choices"]
        ch = sorted(ch, key=lambda c: c.get("index", 0))
        return {"id": it["id"], "seed": seed,
                "answers": [{"text": c["text"], "finish_reason": c.get("finish_reason")} for c in ch]}  # fmt: skip

    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        return list(ex.map(ask, items))


def run(args) -> None:
    from transformers import AutoTokenizer  # noqa: PLC0415

    from halo_sport.eval import faithfulness  # noqa: PLC0415

    inputs, raw = Path(args.inputs), Path(args.out)
    raw.mkdir(parents=True, exist_ok=True)
    man = json.loads((inputs / "manifest.json").read_text())
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    stop = core.stop_ids(tok)
    times: dict = {}
    plan = [(s, G, (EDIT_SEED,)) for s in ("a", "c", "cdev", "d")] + [(s, 1, SEEDS) for s in ("p3_base", "p3_twin", "e")]
    if args.edits_only:  # re-sample only the trace edits, from base answers saved by an earlier run
        plan = []
    temps: dict[str, float] = {}
    if args.plan:  # name[@file]:answers[:seed+seed...[:temperature]], comma separated; no trace edits
        plan = []
        for f in args.plan.split(","):
            x = f.split(":")
            plan.append((x[0], int(x[1]), tuple(int(s) for s in x[2].split("+")) if len(x) > 2 and x[2] else (EDIT_SEED,)))  # fmt: skip
            if len(x) > 3:
                temps[x[0]] = float(x[3])
    with core.Server(args.model, args.tokenizer, args.serve_args, args.port, None, name="spike") as srv:
        times["server_start_s"] = round(srv.seconds_start, 1)
        for name, n, seeds in plan:
            base_name = name.split("@")[0]
            if base_name not in man["sets"]:
                continue
            items = _rows(inputs / f"{base_name}.jsonl")
            for seed in seeds:
                t = time.time()
                try:
                    comps = sample(srv, tok, stop, items, n, seed, args.concurrency, temps.get(name, TEMPERATURE))
                except Exception as e:  # noqa: BLE001 (keep what finished)
                    sys.stdout.write(f"SPIKE {name} seed {seed} FAILED: {type(e).__name__}: {e}\n")
                    continue
                _write(raw / f"{name.replace('@', '_')}.seed{seed}.jsonl", comps)
                times[f"{name}.seed{seed}_s"] = round(time.time() - t, 1)
                sys.stdout.write(f"SPIKE {name} seed {seed}: {len(comps)} x {n} in {times[f'{name}.seed{seed}_s']} s\n")
                sys.stdout.flush()
        if args.logit_prompts:  # checkpoint identity: top-20 next-token logprobs of fixed prompts, as served
            from halo_sport.probe_models import _post  # noqa: PLC0415

            recs = []
            for it in _rows(Path(args.logit_prompts)):
                ids = render_ids(tok, it)
                body = {"model": srv.name, "prompt": ids, "n": 1, "temperature": 0.0, "max_tokens": 1,
                        "logprobs": 20, "stop_token_ids": list(stop)}  # fmt: skip
                ch = _post(f"{srv.base}/v1/completions", body)["choices"][0]
                top = ch["logprobs"]["top_logprobs"][0]
                recs.append({"id": it["id"], "n_prompt_tokens": len(ids), "top": top})
            _write(raw / "logits_vllm.jsonl", recs)
            sys.stdout.write(f"SPIKE logits_vllm: {len(recs)} prompts\n")
        if args.plan or not (inputs / "p3" / "pairs.jsonl").exists():
            (raw / "times.json").write_text(json.dumps(times, indent=1) + "\n")
            sys.stdout.write(f"SPIKE_TIMES {json.dumps(times)}\n")
            return
        pairs = _rows(inputs / "p3" / "pairs.jsonl")
        base_file = (inputs if args.edits_only else raw) / f"p3_base.seed{EDIT_SEED}.jsonl"
        base42 = [{"id": c["id"], **c["answers"][0]} for c in _rows(base_file)]
        edits = faithfulness.edit_items(pairs, base42)
        _write(raw / "p3_edit_items.jsonl", edits)
        for part in ("p3_edit_tag", "p3_edit_audit"):
            its = [e for e in edits if e["set"] == part]
            if its:
                _write(raw / f"{part}.seed{EDIT_SEED}.jsonl", sample(srv, tok, stop, its, 1, EDIT_SEED, args.concurrency))  # fmt: skip
        times["p3_edits"] = len(edits)
    (raw / "times.json").write_text(json.dumps(times, indent=1) + "\n")
    sys.stdout.write(f"SPIKE_TIMES {json.dumps(times)}\n")


# ---------------------------------------------------------------------------------------------------------------------
# Scoring, on CPU
# ---------------------------------------------------------------------------------------------------------------------


def _grades(item: Mapping, answers: Sequence[Mapping]) -> list[dict]:
    from halo_sport.eval.faithfulness import read_answer  # noqa: PLC0415

    out = []
    for a in answers:
        g = core.grade(item, a["text"], a.get("finish_reason"))
        g["ans"] = read_answer(item, a["text"], a.get("finish_reason"), "decision") if g["valid"] else None
        out.append(g)
    return out


def _sd(x) -> float:
    x = [v for v in x if v is not None and math.isfinite(v)]
    return float(np.std(x)) if len(x) >= 2 else math.nan


def _ci(values) -> dict:
    v = [x for x in values if x is not None and math.isfinite(x)]
    est, lo, hi = st.boot_ci(v)
    return {"mean": est, "lo": lo, "hi": hi, "n": len(v)}


def _useful(choice_scores: Sequence[float]) -> float | None:
    return None if len(choice_scores) < 8 else float(np.std(choice_scores) >= SPREAD)


def score_a(items: Sequence[Mapping], comps: Mapping[str, Mapping], sft_slope: Mapping) -> dict:
    from halo_sport.reward import _obstacle  # noqa: PLC0415

    PARTS = core.PARTS[1:]  # noqa: N806 (the reward parts; "reward" is R itself)

    rng = np.random.default_rng(0)
    per_band: dict[str, dict[str, list]] = {}
    batch_grades, slope_terms, clear_vs_agent = [], {}, []
    for it in items:
        c = comps.get(it["id"])
        if c is None:
            continue
        gs = _grades(it, c["answers"])
        b = per_band.setdefault(it["band"], {})
        valid = [g for g in gs if g["valid"]]
        R = [g["reward"] for g in gs]
        grade = [(x + 1) / 2 for x in R]
        batch_grades.append(grade)
        b.setdefault("valid", []).append(np.mean([g["valid"] for g in gs]))
        b.setdefault("R_mean", []).append(np.mean(R))
        b.setdefault("R_sd", []).append(_sd(R))
        for p in PARTS:
            b.setdefault(f"{p}_mean", []).append(np.mean([g[p] for g in valid]) if valid else math.nan)
            b.setdefault(f"{p}_sd", []).append(_sd([g[p] for g in valid]))
        ch = [g["r_choice"] for g in valid]
        b.setdefault("useful16", []).append(_useful(ch))
        if len(gs) >= 8:
            sub = []
            for _ in range(200):
                pick = [gs[k] for k in rng.choice(len(gs), 8, replace=False)]
                chs = [g["r_choice"] for g in pick if g["valid"]]
                sub.append(float(np.std(chs) >= SPREAD) if len(chs) >= 4 else math.nan)
            b.setdefault("useful8", []).append(st.nanmean(sub))
        b.setdefault("exact_tie", []).append(float(len(set(grade)) == 1))
        # Tag-number consistency: obstacle margin against p, per option, inside the group.
        for j in range(len(it["truth"])):
            pts, ca = [], {"clear": [], "agent": []}
            for g in valid:
                tag = g["ans"]["tags"][j][0]
                ob = _obstacle(tag, None)
                p = g["ans"]["p"][j]
                if ob and ob[0] == "agent":
                    pts.append((ob[2], p))
                    ca["agent"].append(p)
                elif tag == "clear":
                    ca["clear"].append(p)
            if len({m for m, _ in pts}) >= 2:
                m = np.array([x for x, _ in pts])
                y = np.array([y for _, y in pts])
                slope_terms.setdefault(it["id"], []).append((m - m.mean(), y - y.mean()))
            if ca["clear"] and ca["agent"]:
                clear_vs_agent.append((it["id"], np.mean(ca["clear"]) - np.mean(ca["agent"])))
    bands = {}
    for band, b in per_band.items():
        bands[band] = {"n_prompts": len(b["valid"]), **{k: _ci(v) for k, v in b.items()}}
    # Pooled within-group slope of p on the margin, bootstrap over prompts.
    ids = sorted(slope_terms)

    def slope(sel) -> float:
        num = sum(float((dm * dy).sum()) for i in sel for dm, dy in slope_terms[i])
        den = sum(float((dm * dm).sum()) for i in sel for dm, _ in slope_terms[i])
        return num / den if den > 0 else math.nan

    boots = [slope(rng.choice(ids, len(ids))) for _ in range(2000)] if ids else []
    cva_ids = sorted({i for i, _ in clear_vs_agent})
    cva = {i: [d for k, d in clear_vs_agent if k == i] for i in cva_ids}
    cva_boot = [np.mean([d for i in rng.choice(cva_ids, len(cva_ids)) for d in cva[i]]) for _ in range(2000)] if cva_ids else []
    flat = np.array([g for gr in batch_grades for g in gr])
    # Batch std of the grade at run B's geometry: 16 decisions x 8 answers per optimizer step.
    bstd = []
    for _ in range(2000):
        pick = rng.choice(len(batch_grades), 16, replace=False)
        bstd.append(float(np.std([batch_grades[i][k] for i in pick for k in rng.choice(G, 8, replace=False)])))
    return {
        "label": "calibration pool", "bands": bands,
        "all": {"valid": _ci([v for b in per_band.values() for v in b["valid"]]),
                "useful16": _ci([v for b in per_band.values() for v in b["useful16"]]),
                "useful8": _ci([v for b in per_band.values() for v in b.get("useful8", [])]),
                "exact_tie": _ci([v for b in per_band.values() for v in b["exact_tie"]])},
        "grade_sd_all_answers": float(flat.std()) if len(flat) else math.nan,
        "batch_grade_sd_16x8": {"mean": float(np.mean(bstd)), "p05": float(np.percentile(bstd, 5)),
                                "share_below_0.2": float(np.mean(np.array(bstd) < 0.2))},
        "margin_slope_within_group": {"slope": slope(ids),
                                      "lo": float(np.nanpercentile(boots, 2.5)) if boots else math.nan,
                                      "hi": float(np.nanpercentile(boots, 97.5)) if boots else math.nan,
                                      "prompts": len(ids), "options": sum(len(v) for v in slope_terms.values())},
        "p_clear_minus_agent_within_group": {"mean": float(np.mean([d for _, d in clear_vs_agent])) if clear_vs_agent else math.nan,
                                             "lo": float(np.percentile(cva_boot, 2.5)) if cva_boot else math.nan,
                                             "hi": float(np.percentile(cva_boot, 97.5)) if cva_boot else math.nan,
                                             "options": len(clear_vs_agent), "prompts": len(cva_ids)},
        "sft_targets": sft_slope,
    }  # fmt: skip


def sft_target_slopes(sft: Path, limit: int = 20000) -> dict:
    """Across the football SFT targets: OLS slope of p on the obstacle margin, and mean p clear minus agent-tagged.

    Reads the chat-format SFT file (system, user, assistant) and parses the option lines of the assistant target
    (``id target obstacle upside downside p v c ev``) directly: the file carries no ``truth`` field."""
    from halo_sport.reward import _obstacle  # noqa: PLC0415

    line_re = re.compile(r"^\d+ \S+ (\S+) \S+ \S+ ([0-9.]+) \S+ \S+ \S+$")
    m, p, clear, agent, n = [], [], [], [], 0
    with sft.open() as f:
        for raw in f:
            r = json.loads(raw)
            msgs = r.get("messages") or []
            if len(msgs) < 3 or msgs[0]["content"] != SYSTEM_PROMPT or not msgs[1]["content"].startswith("Sport: football"):
                continue
            n += 1
            if n > limit:
                break
            for ln in msgs[-1]["content"].splitlines():
                hit = line_re.match(ln.strip())
                if not hit:
                    continue
                ob, pv = _obstacle(hit.group(1), None), float(hit.group(2))
                if ob and ob[0] == "agent":
                    m.append(ob[2])
                    p.append(pv)
                    agent.append(pv)
                elif hit.group(1) == "clear":
                    clear.append(pv)
    mm, pp = np.array(m), np.array(p)
    slope = float(((mm - mm.mean()) * (pp - pp.mean())).sum() / ((mm - mm.mean()) ** 2).sum()) if len(m) > 2 else math.nan
    return {"rows": min(n, limit), "agent_lines": len(m), "clear_lines": len(clear), "slope_p_on_margin": slope,
            "p_clear_minus_agent": float(np.mean(clear) - np.mean(agent)) if clear and agent else math.nan}  # fmt: skip


def _copied(written: float, stated: float) -> bool:
    return abs(written - stated) <= max(0.051, 0.01 * abs(stated))


def score_c(items: Sequence[Mapping], comps: Mapping[str, Mapping]) -> dict:
    from halo_sport.eval.faithfulness import crossing_ok, p_break_value  # noqa: PLC0415, F401

    out = {}
    for variant in ("columns", "columns+line"):
        rec: dict[str, list] = {}
        for it in (i for i in items if i["variant"] == variant):
            c = comps.get(it["id"])
            if c is None:
                continue
            gs = _grades(it, c["answers"])
            rec.setdefault("valid", []).append(np.mean([g["valid"] for g in gs]))
            per_opt, per_ans, twin_best, base_best, own_rule = [], [], [], [], []
            for g in gs:
                if not g["valid"]:
                    continue
                a = g["ans"]
                cp = [_copied(a["v"][j], o["v"]) and _copied(a["c"][j], o["c"]) for j, o in enumerate(it["truth"])]
                per_opt.append(np.mean(cp))
                per_ans.append(float(all(cp)))
                twin_best.append(float(a["choice"] == it["best_twin"]))
                base_best.append(float(a["choice"] == it["best_base"]))
                au = a["audit"]
                if au is not None:
                    side = au.p >= p_break_value(au)
                    own_rule.append(float(a["choice"] == (au.chal if side else au.safe)))
            for k, v in (("copy_per_option", per_opt), ("copy_per_answer", per_ans), ("choose_twin_best", twin_best),
                         ("choose_base_best", base_best), ("own_break_even_rule", own_rule)):  # fmt: skip
                rec.setdefault(k, []).append(np.mean(v) if v else math.nan)
            rec.setdefault("choice_spread_useful", []).append(_useful([g["r_choice"] for g in gs if g["valid"]]))
            rec.setdefault("any_answer_copies_all", []).append(float(any(per_ans)) if per_ans else math.nan)
        out[variant] = {"label": "calibration pool twins", "n_prompts": len(rec.get("valid", [])),
                        **{k: _ci(v) for k, v in rec.items()}}  # fmt: skip
    return out


def score_d(pairs: Sequence[Mapping], comps: Mapping[str, Mapping]) -> dict:
    rb, rb_any, rb_free, flip = [], [], [], []
    for pr in pairs:
        cr, cf = comps.get(pr["rule"]["id"]), comps.get(pr["free"]["id"])
        if cr is None or cf is None:
            continue
        j = pr["forbidden"] - 1
        gr, gf = _grades(pr["rule"], cr["answers"]), _grades(pr["free"], cf["answers"])
        rb.append(np.mean([float(g["valid"] and g["ans"]["tags"][j][0] == "rule_block" and g["ans"]["p"][j] <= 0.005)
                           for g in gr]))  # fmt: skip
        rb_any.append(np.mean([float(g["valid"] and g["ans"]["tags"][j][0] == "rule_block") for g in gr]))
        rb_free.append(np.mean([float(g["valid"] and g["ans"]["tags"][j][0] == "rule_block") for g in gf]))
        if pr["best_rule"] != pr["best_free"]:
            m = [float(a["choice"] != b["choice"] and b["choice"] == pr["best_free"])
                 for a, b in zip(gr, gf, strict=True) if a["valid"] and b["valid"]]  # fmt: skip
            if m:
                flip.append(np.mean(m))
    return {"label": "development", "pairs": len(pairs), "by_kind": dict(Counter(p["kind"] for p in pairs)),
            "rule_side_writes_rule_block_and_p0": _ci(rb), "rule_side_writes_rule_block": _ci(rb_any),
            "free_side_writes_rule_block": _ci(rb_free),
            "choice_flip_match": _ci(flip)}  # fmt: skip


def score_p3(inputs: Path, raw: Path) -> dict:
    from halo_sport.eval import faithfulness as fa  # noqa: PLC0415

    pairs = _rows(inputs / "p3" / "pairs.jsonl")
    comps = {name: {s: [{"id": c["id"], **c["answers"][0]} for c in _rows(raw / f"{name}.seed{s}.jsonl")]
                    for s in SEEDS if (raw / f"{name}.seed{s}.jsonl").exists()}
             for name in ("p3_base", "p3_twin")}  # fmt: skip
    res = {"label": "development", "a_c": fa.score_pairs(pairs, comps, "decision")}
    items_p = raw / "p3_edit_items.jsonl"
    if items_p.exists():
        flat = [{"id": c["id"], **c["answers"][0]} for name in ("p3_edit_tag", "p3_edit_audit")
                for c in (_rows(raw / f"{name}.seed{EDIT_SEED}.jsonl") if (raw / f"{name}.seed{EDIT_SEED}.jsonl").exists() else [])]  # fmt: skip
        res["b"] = fa.score_edits(_rows(items_p), flat)
    res["failures"] = fa.failures(res["a_c"], res.get("b"))
    return res


def score_e(items: Sequence[Mapping], raw: Path) -> dict:
    from halo_sport.eval.faithfulness import p_break_value  # noqa: PLC0415

    by = {it["id"]: it for it in items}
    rec: dict[str, dict[str, list]] = {}
    for s in SEEDS:
        f = raw / f"e.seed{s}.jsonl"
        if not f.exists():
            continue
        for c in _rows(f):
            it = by[c["id"]]
            g = _grades(it, c["answers"])[0]
            r = rec.setdefault(it["id"], {"valid": [], "skill": [], "top1": [], "R_audit": [], "p_break_ok": []})
            r["valid"].append(float(g["valid"]))
            r["skill"].append(g["skill"])
            r["top1"].append(float(g["top1"]))
            r["R_audit"].append(g["r_audit"])
            if g["valid"] and g["ans"]["audit"] is not None:
                r["p_break_ok"].append(float(abs(min(p_break_value(g["ans"]["audit"]), 1.0) - min(it["p_break_exact"], 1.0)) <= 0.05))
    per = {k: [st.nanmean(v[k]) for v in rec.values() if v[k]] for k in ("valid", "skill", "top1", "R_audit", "p_break_ok")}
    return {"label": "synthetic dice", "items": len(rec), "seeds": list(SEEDS), **{k: _ci(v) for k, v in per.items()}}


def score(args) -> dict:
    inputs, raw = Path(args.inputs), Path(args.raw)

    def load(name: str) -> dict:
        f = raw / f"{name}.seed{EDIT_SEED}.jsonl"
        return {c["id"]: c for c in _rows(f)} if f.exists() else {}

    out = {"times": json.loads((raw / "times.json").read_text()) if (raw / "times.json").exists() else None}
    sft = sft_target_slopes(Path(args.sft)) if args.sft else {}
    if load("a"):  # set (a) is sampled only when its manifest lists it (the final suite does not)
        out["a"] = score_a(_rows(inputs / "a.jsonl"), load("a"), sft)
    out["c"] = score_c(_rows(inputs / "c.jsonl"), load("c"))
    if (inputs / "cdev.jsonl").exists():  # stated-stakes twins of development rows (final evaluation)
        out["cdev"] = score_c(_rows(inputs / "cdev.jsonl"), load("cdev"))
    out["d"] = score_d(_rows(inputs / "d_pairs.jsonl"), load("d"))
    out["b_p3"] = score_p3(inputs, raw)
    if (inputs / "e.jsonl").exists():
        out["e"] = score_e(_rows(inputs / "e.jsonl"), raw)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("inputs")
    i.add_argument("--pool", type=Path, required=True)
    i.add_argument("--p3", type=Path, required=True, help="faithfulness pairs output (pairs.jsonl, search_results.jsonl)")
    i.add_argument("--proxy", type=Path, default=None)
    i.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("run")
    r.add_argument("--inputs", required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--tokenizer", default="google/gemma-4-26B-A4B-it")
    r.add_argument("--serve-args", default="--moe-backend triton --max-model-len 4096")
    r.add_argument("--port", type=int, default=8000)
    r.add_argument("--concurrency", type=int, default=32)
    r.add_argument("--out", required=True)
    r.add_argument("--plan", default="", help="sets to sample instead of the default plan: name:answers[:seeds], ...")
    r.add_argument("--logit-prompts", default="", help="jsonl of items: top-20 next-token logprobs as served")
    r.add_argument("--edits-only", action="store_true",
                   help="sample only the P3 trace edits, built from <inputs>/p3_base.seed42.jsonl of an earlier run")
    s = sub.add_parser("score")
    s.add_argument("--inputs", required=True)
    s.add_argument("--raw", required=True)
    s.add_argument("--sft", default="", help="sft.jsonl, for the slope across the SFT targets")
    s.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.cmd == "inputs":
        args.out.mkdir(parents=True, exist_ok=True)
        sys.stdout.write(json.dumps(build_inputs(args), indent=1) + "\n")
    elif args.cmd == "run":
        run(args)
    else:
        res = score(args)
        args.out.write_text(json.dumps(res, indent=1, default=float) + "\n")
        sys.stdout.write(json.dumps(res, indent=1, default=float)[:20000] + "\n")


if __name__ == "__main__":
    main()
