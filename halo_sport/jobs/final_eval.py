"""The single final frozen evaluation (PRD §5.3 invariant 6, §6.5; analysis_plan P1-P4): one model per H200 job.

    # CPU, this machine: what a run would sample (items, tokens, time); refuses sealed inputs without the final flag
    python -m halo_sport.jobs.final_eval plan --inputs DIR
    # job (vLLM venv): serve one model, sample every item set with seeds 42, 43, 44, the P3 trace edits, then score;
    # the summary goes to the log between FINAL_EVAL_<NAME>_BEGIN / _END
    python -m halo_sport.jobs.final_eval run --inputs /inputs --model DIR --tokenizer ID --name sft --mode decision \
        --out /tmp/run/raw
    # CPU: score a raw directory again; compare the models (paired bootstrap, Holm; P1, P2, P3 failures)
    python -m halo_sport.jobs.final_eval score --inputs DIR --raw RAW --mode decision --out summary.json
    python -m halo_sport.jobs.final_eval compare --summary base=a.json --summary sft=b.json ... --out compare.json

Inputs directory (built on the CPU by ``launch_final_eval.sh prepare``): ``inputs_manifest.json`` (the matches, the
seeds, the sha256 of every file), ``m1.jsonl``, ``m1_layout.jsonl``, ``m1_plain.jsonl``, ``m2.jsonl``,
``p3/pairs.jsonl`` (+ ``p3_base``, ``p3_twin``), ``sportd/m3.jsonl``, ``sportd/m4.jsonl``, ``general/items.jsonl``.
A manifest naming any held-out match is sealed: ``plan``, ``run`` and ``score`` refuse it without
``--final-sealed-run`` and ``HALO_FINAL_EVAL=1``.

Sampling: temperature 0.8 (the probe and GRPO sampling temperature, DEFAULT) for the decision sets, T = 0 once for
M6 (``GREEDY_SETS``, copied to every seed file), seed ``s + k`` for item ``k``, the
item's own token cap; the chat render and the thinking-off assistant prefix are ``evaluate.render_text`` (the SFT and
GRPO render). Prompt modes: ``decision`` (our system prompt and contract) for SFT and both GRPO arms, ``factored``
(base, PRD §5.2 item 8) for the base model (``eval/prompts.py``).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from collections.abc import Mapping, Sequence
from pathlib import Path

from halo_sport import evaluate as core
from halo_sport.eval import prompts, sealed
from halo_sport.eval import stats as st

SEEDS = (42, 43, 44)
TEMPERATURE = 0.8
# M6 (MMLU, GSM8K, IFEval, leakage) is greedy, as Gate 2: sampled once at T = 0 with the first seed, and that file is
# reused for the other seeds (identical by construction). Lead decision Dec 8: T = 0.8 x 3 seeds for the decision
# sets (the GRPO rollout temperature), T = 0 for M6 and Gate 2.
GREEDY_SETS = frozenset({"general"})
EDIT_SEED = 42
SET_FILES = {
    "m1": "m1.jsonl",
    "m1_layout": "m1_layout.jsonl",
    "m1_plain": "m1_plain.jsonl",
    "m2": "m2.jsonl",
    "p3_base": "p3/p3_base.jsonl",
    "p3_twin": "p3/p3_twin.jsonl",
    "m3": "sportd/m3.jsonl",
    "m4": "sportd/m4.jsonl",
    "general": "general/items.jsonl",
    # The 3 sealed transfer sets, re-rendered to the current contract by ``prepare-transfer`` INSIDE the final run
    # (the path keeps the ``eval/<set>`` shape, so the seal applies to the prepared copy too). M10b (drones) is retired
    # before unblinding (analysis_plan amendment, Dec 11): no set name, no prepare step and no path here reads it.
    "t_m5": "eval/m5/items_v4.jsonl",
    "t_m8": "eval/m8/items_v4.jsonl",
    "t_m10a": "eval/m10a/items_v4.jsonl",
    # The paired counterfactual rows (M10a pairs, M5 offside twins), flattened to one item per side (``<k>:a``/``:b``).
    "t_m5_pairs": "eval/m5/pairs_items_v4.jsonl",
    "t_m10a_pairs": "eval/m10a/pairs_items_v4.jsonl",
}
TRANSFER = {"t_m5": "m5", "t_m8": "m8", "t_m10a": "m10a"}
PAIRS = {"t_m5_pairs": ("m5", "offside_twins.jsonl"), "t_m10a_pairs": ("m10a", "counterfactual_pairs.jsonl")}
RETIRED = ("m10b",)  # never prepared, opened or scored
TRANSFER_CAP = 1024  # D-7: decision and factored caps of the sealed transfer items
assert not set(TRANSFER.values()) & set(RETIRED) and not {v[0] for v in PAIRS.values()} & set(RETIRED)
assert not any(f"/{r}/" in f for r in RETIRED for f in SET_FILES.values())
MODELS = {  # the rows of the final run: name -> prompt mode. Phase 4 Step 3 rows (launch_final_eval.sh MODEL_TABLE).
    "base": "factored",
    "sft-v5g": "decision",
    "f101": "decision",
    "f202": "decision",
    "f303": "decision",
    "c101": "decision",
    "c202": "decision",
    "c303": "decision",
    "soup": "decision",
    "na101": "decision",
}
P1_PAIRS = (("f101", "c101"), ("f202", "c202"), ("f303", "c303"))  # registered P1: v3-full-s vs v3-choice-s
BEGIN, END = "FINAL_EVAL_{}_BEGIN", "FINAL_EVAL_{}_END"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def check_inputs(inputs: Path, final_sealed_run: bool) -> dict:
    """The inputs manifest, after the seal check on its matches (and on every match an item names)."""
    man = json.loads((inputs / "inputs_manifest.json").read_text())
    sealed.check_matches(man.get("matches", []), final_sealed_run)
    return man


def load_sets(inputs: Path, final_sealed_run: bool, only: Sequence[str] | None = None) -> dict[str, list[dict]]:
    out = {}
    for name, rel in SET_FILES.items():
        if only and name not in only:
            continue
        path = inputs / rel
        if name in TRANSFER or name in PAIRS:
            if not only and not sealed.final_run_allowed(final_sealed_run):
                continue  # a development run never touches a transfer path
            sealed.check_transfer_path(path, final_sealed_run)  # asked for: the seal before any stat or open
        if path.exists():
            rows = read_jsonl(path)
            sealed.check_matches({r["match"] for r in rows if "match" in r}, final_sealed_run)
            out[name] = rows
    return out


def render_ids(tok, item: Mapping, mode: str, prefill: str = "") -> tuple[list[int], int]:
    """Token ids of an item (chat render + thinking-off assistant prefix + ``prefill``) and its token cap."""
    system, user, cap = prompts.render(item, mode)
    msgs = ([{"role": "system", "content": system}] if system is not None else []) + [
        {"role": "user", "content": user}
    ]
    text = core.render_text(tok, msgs) + prefill
    return list(tok(text, add_special_tokens=False)["input_ids"]), cap


def sample_set(srv, tok, stop, items: Sequence[Mapping], mode: str, seed: int, concurrency: int,
               temperature: float = TEMPERATURE) -> list[dict]:  # fmt: skip
    """One completion per item at ``seed``, grouped by token cap (``Server.complete`` takes one cap per call)."""
    rendered = [render_ids(tok, it, mode, it.get("prefill", "")) for it in items]
    out: list[dict | None] = [None] * len(items)
    for cap in sorted({c for _, c in rendered}):
        idx = [k for k, (_, c) in enumerate(rendered) if c == cap]
        comps = srv.complete([rendered[k][0] for k in idx], stop, cap, temperature, seed * 100_000, concurrency)
        for k, c in zip(idx, comps, strict=True):
            out[k] = c | {"id": items[k]["id"], "seed": seed, "prompt_tokens": len(rendered[k][0])}
    return out  # type: ignore[return-value]


def _write(path: Path, rows: Sequence[Mapping]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


# ---------------------------------------------------------------------------------------------------------------------
# Scoring (CPU or job; numpy only, plus the IFEval checker for M6)
# ---------------------------------------------------------------------------------------------------------------------


def _guard(name: str, fn, *a, **k):
    try:
        return fn(*a, **k)
    except Exception as e:  # noqa: BLE001 (one scorer's failure must not lose the others' numbers)
        return {"NOT_SCORED": f"{name}: {type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]}


def score_raw(inputs: Path, raw: Path, mode: str, final_sealed_run: bool = False) -> dict:
    from halo_sport.eval import faithfulness, m1m2, sportd  # noqa: PLC0415

    check_inputs(inputs, final_sealed_run)
    sets = load_sets(inputs, final_sealed_run)
    comps = m1m2.read_completions(raw)
    out: dict = {"mode": mode}
    mm = {k: v for k, v in sets.items() if k in m1m2.SETS}
    out["m1m2"] = _guard("m1m2", m1m2.score_all, mm, comps, mode)
    if "m3" in sets and "m3" in comps:
        out["m3"] = _guard("m3", sportd.score_m3, sets["m3"], comps["m3"], mode)
        if isinstance(out["m3"], dict) and "NOT_SCORED" not in out["m3"]:
            out["m3"]["baselines"] = sportd.baselines(sets["m3"])
    if "m4" in sets and "m4" in comps:
        out["m4"] = _guard("m4", sportd.score_m4, sets["m4"], comps["m4"])
    pairs_path = inputs / "p3" / "pairs.jsonl"
    if pairs_path.exists() and "p3_base" in comps:
        pairs = read_jsonl(pairs_path)
        out["p3"] = {"a_c": _guard("p3", faithfulness.score_pairs, pairs, comps, mode)}
        edits = raw / "p3_edit_items.jsonl"
        if edits.exists():
            flat = [c for n in ("p3_edit_tag", "p3_edit_audit") for cs in comps.get(n, {}).values() for c in cs]
            out["p3"]["b"] = _guard("p3b", faithfulness.score_edits, read_jsonl(edits), flat)
        if all(isinstance(v, dict) and "NOT_SCORED" not in v for v in out["p3"].values()):
            out["p3"]["failures"] = faithfulness.failures(out["p3"]["a_c"], out["p3"].get("b"))
    for name in TRANSFER:
        if name in sets and name in comps:
            out[name] = _guard(name, score_transfer, sets[name], comps[name], mode)
    for name in PAIRS:
        if name in sets and name in comps:
            out[name] = _guard(name, score_pairs_set, sets[name], comps[name], mode)
    if "general" in sets and "general" in comps:
        from halo_sport.eval import general  # noqa: PLC0415

        flat = [c for cs in comps["general"].values() for c in cs]
        out["m6"] = _guard("m6", general.score, sets["general"], flat)
    return out


def score_transfer(rows: Sequence[Mapping], comps: Mapping, mode: str) -> dict:
    """One transfer set: ``transfer_eval.evaluate_predictions`` per seed (compact base answers parsed leniently for a
    non-decision prompt mode); a missing completion is an empty answer (it stays in the primary denominator); per-item
    strict and free-choice skill averaged over seeds for paired comparisons."""
    from halo_sport import transfer_eval as te  # noqa: PLC0415

    # comps is m1m2.read_completions' {seed: [completion]} for this set (each completion carries its item "id").
    # Dec 10: this loop read the outer keys as item ids, so every transfer answer counted as missing.
    by_seed: dict[int, dict[str, str]] = {}
    for seed, cs in comps.items():
        for c in cs:
            by_seed.setdefault(int(seed), {})[c["id"]] = c.get("text", "")
    per_seed, per_item = {}, {}
    for seed, texts in sorted(by_seed.items()):
        res = te.evaluate_predictions(rows, [texts.get(r["id"], "") for r in rows], allow_base_format=mode != "decision")
        per_seed[seed] = {k: v for k, v in res.items() if k != "per_item"}
        per_seed[seed]["missing_completions"] = sum(r["id"] not in texts for r in rows)
        for rec in res["per_item"]:
            d = per_item.setdefault(rec["id"], {"strict_skill": [], "lenient_skill": [], "free_choice": [],
                                                "valid": [], "echo_stripped": [], "p_break_hit": []})  # fmt: skip
            d["strict_skill"].append(rec["strict_skill"])
            d["lenient_skill"].append(rec["lenient_skill"])
            d["free_choice"].append(rec["free_choice"])
            d["valid"].append(float(rec["valid"]))
            d["echo_stripped"].append(float(rec["echo_stripped"]))
            if rec.get("p_break_hit") is not None:
                d["p_break_hit"].append(float(rec["p_break_hit"]))
    heads = ("valid_rate", "valid_rate_no_echo_rule", "echo_stripped_answers", "strict_skill", "strict_top1", "lenient_top1", "free_choice_top1", "free_choice_skill",
             "rule_following_rate", "nontrivial_brier_p", "p_break_pos_evs_acc_005")  # fmt: skip
    mean = {h: (sum(v[h] for v in per_seed.values() if v.get(h) is not None) / max(1, sum(v.get(h) is not None
            for v in per_seed.values()))) for h in heads}  # fmt: skip
    from halo_sport.shortcut_rules import option_skill  # noqa: PLC0415

    sk = {r["id"]: option_skill([t["ev"] for t in r["truth"]]) for r in rows}
    skill = {k: {"skill": sum(v["strict_skill"]) / len(v["strict_skill"]),
                 "free_choice_skill": sum(float(sk[k][c - 1]) if c else 0.0 for c in v["free_choice"]) / len(v["free_choice"]),
                 "free_choice": v["free_choice"], "valid": sum(v["valid"]) / len(v["valid"]),
                 "echo_stripped": sum(v["echo_stripped"]) / len(v["echo_stripped"]),
                 "p_break_hit": (sum(v["p_break_hit"]) / len(v["p_break_hit"])) if v["p_break_hit"] else None}
             for k, v in per_item.items()}  # fmt: skip
    return {"n_items": len(rows), "seeds": sorted(per_seed), "mean_over_seeds": mean, "per_seed": per_seed,
            "per_item": skill}  # fmt: skip


def _transfer_item(r: Mapping, name: str, s: str) -> dict:
    from halo_sport import transfer_eval as te  # noqa: PLC0415

    sys_n, user_n = te.build_baseline_prompt(dict(r), mode="neutral")
    return dict(r) | {"set": name, "transfer": s, "system_neutral": sys_n, "prompt_neutral": user_n,
                      "max_tokens": TRANSFER_CAP, "max_tokens_factored": TRANSFER_CAP}  # fmt: skip


def pair_sides(pair: Mapping) -> tuple[Mapping, Mapping]:
    """The two rows of a counterfactual pair (``a``/``b``) or an offside twin (``offside``/``onside``)."""
    return (pair["offside"], pair["onside"]) if "offside" in pair and "onside" in pair else (pair["a"], pair["b"])


def prepare_transfer(inputs: Path, out: Path, final_sealed_run: bool) -> dict:
    """Inside the single final run only: load each sealed transfer set (seal, SHA-256, in-memory v4 re-render) and
    write the items the sampler reads (``eval/<set>/items_v4.jsonl``) with the neutral base prompt beside them, and the
    flattened pair items (``pairs_items_v4.jsonl``, id ``<k>:a`` / ``<k>:b``). Retired sets are never touched."""
    from halo_sport import transfer_eval as te  # noqa: PLC0415

    rep = {}
    pair_of = {v[0]: (k, v[1]) for k, v in PAIRS.items()}
    for name, s in TRANSFER.items():
        assert s not in RETIRED
        src = inputs / "eval" / s
        sealed.check_transfer_path(src, final_sealed_run)
        rows, man, extras = te.load_transfer_dataset(src, final_sealed_run=final_sealed_run)
        items = [_transfer_item(r, name, s) for r in rows]
        _write(out / "eval" / s / "items_v4.jsonl", items)
        for k, v in extras.items():
            _write(out / "eval" / s / k.replace(".jsonl", "_v4.jsonl"), v)
        rep[name] = {"benchmark": man.get("benchmark"), "items": len(items), "source_sha256": man.get("sha256"),
                     "extras": {k: len(v) for k, v in extras.items()}}  # fmt: skip
        if s in pair_of and pair_of[s][1] in extras:
            pname, fname = pair_of[s]
            flat = []
            for k, pair in enumerate(extras[fname]):
                for side, row in zip("ab", pair_sides(pair), strict=True):
                    flat.append(_transfer_item(row, pname, s) | {"id": f"{k}:{side}", "pair_index": k, "side": side})
            _write(out / "eval" / s / "pairs_items_v4.jsonl", flat)
            rep[pname] = {"pairs": len(extras[fname]), "items": len(flat)}
    return rep


def score_pairs_set(items: Sequence[Mapping], comps: Mapping, mode: str) -> dict:
    """Counterfactual pairs per seed (``transfer_eval.score_counterfactual_pairs``, echoed-cell rule on); a missing
    side is an empty answer. Means over seeds."""
    from halo_sport import transfer_eval as te  # noqa: PLC0415

    by_k: dict[int, dict[str, Mapping]] = {}
    for it in items:
        by_k.setdefault(int(it["pair_index"]), {})[it["side"]] = it
    ks = sorted(by_k)
    pairs = [{"a": by_k[k]["a"], "b": by_k[k]["b"]} for k in ks]
    per_seed = {}
    for seed, cs in sorted(comps.items()):
        tx = {c["id"]: c.get("text", "") for c in cs}
        per_seed[int(seed)] = te.score_counterfactual_pairs(
            pairs, [tx.get(f"{k}:a", "") for k in ks], [tx.get(f"{k}:b", "") for k in ks],
            allow_base_format=mode != "decision")  # fmt: skip
    keys = ("both_correct_rate", "flip_accuracy", "invariance_rate", "delta_p_direction_acc",
            "offside_carryover_error_rate")  # fmt: skip
    mean = {k: (sum(v[k] for v in per_seed.values() if v.get(k) is not None) /
                max(1, sum(v.get(k) is not None for v in per_seed.values()))) for k in keys}  # fmt: skip
    return {"n_pairs": len(pairs), "mean_over_seeds": mean, "per_seed": per_seed}


def brief(summary: Mapping) -> Mapping:
    """The summary without per-item tables (the log copy)."""
    if not isinstance(summary, Mapping):
        return summary
    return {k: brief(v) for k, v in summary.items() if k not in ("per_item", "trace")}


# ---------------------------------------------------------------------------------------------------------------------
# Comparisons (CPU): analysis_plan "Common statistics", P1, P2, P3
# ---------------------------------------------------------------------------------------------------------------------


def _items(summary: Mapping, *path: str) -> dict | None:
    cur = summary
    for p in path:
        if not isinstance(cur, Mapping) or p not in cur:
            return None
        cur = cur[p]
    return cur


def compare(summaries: Mapping[str, Mapping], specialist: Mapping | None = None) -> dict:
    """Paired bootstrap differences of the trained models against base (Holm within each metric), P1 (full vs
    choice-only arm) and P2 (each model vs the tabular specialist, when its per-item file is given)."""
    paths = {"m1_skill": ("m1m2", "m1", "per_item", "skill"), "m1_top1": ("m1m2", "m1", "per_item", "top1"),
             "m1_brier_p": ("m1m2", "m1", "per_item", "brier_p"), "m2_sq_err": ("m1m2", "m2", "per_item", "sq_err"),
             "m3_skill": ("m3", "per_item", "skill"), "m4_rho": ("m4", "per_item", "rho"),
             "plain_skill": ("m1m2", "m1_plain", "per_item", "skill")}  # fmt: skip
    out: dict = {"vs_base": {}, "p1_full_vs_choice": {}, "p2_vs_specialist": {}}
    for metric, path in paths.items():
        base = _items(summaries.get("base", {}), *path)
        fam = {}
        for name, s in summaries.items():
            mine = _items(s, *path)
            if name != "base" and mine and base:
                fam[name] = st.paired_diff(mine, base)
        adj = st.holm({k: v["p"] for k, v in fam.items()})
        out["vs_base"][metric] = {k: v | {"p_holm": adj[k]} for k, v in fam.items()}
        full, choice = _items(summaries.get("grpo_full", {}), *path), _items(summaries.get("grpo_choice", {}), *path)
        if full and choice:
            out["p1_full_vs_choice"][metric] = st.paired_diff(full, choice)
    if specialist:
        for name, s in summaries.items():
            for metric, key, path in (
                ("m1_skill", "skill", paths["m1_skill"]),
                ("m2_sq_err", "sq_err", paths["m2_sq_err"]),
            ):
                spec = (
                    _items(specialist, "m1", "per_item", "skill")
                    if key == "skill"
                    else _items(specialist, "m2", "per_item", "sq_err_p")
                )
                mine = _items(s, *path)
                if mine and spec:
                    d = st.paired_diff(mine, spec)
                    out["p2_vs_specialist"].setdefault(name, {})[metric] = d | {
                        "failure4_ci_inside_0.03": bool(metric == "m1_skill" and d["lo"] >= -0.03 and d["hi"] <= 0.03)
                    }
    return out


# ---------------------------------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------------------------------


def plan(inputs: Path, final_sealed_run: bool) -> dict:
    man = check_inputs(inputs, final_sealed_run)
    sets = load_sets(inputs, final_sealed_run)
    counts = {k: len(v) for k, v in sets.items()}
    caps = {k: sum(int(r.get("max_tokens", 360)) for r in v) for k, v in sets.items()}
    n = sum(counts.values())
    return {"matches": man.get("matches"), "items": counts, "items_total": n, "completions_per_model": n * len(SEEDS),
            "max_new_tokens_upper_bound_per_model": sum(caps.values()) * len(SEEDS),
            "p3_trace_edits_upper_bound": 2 * counts.get("p3_base", 0), "models": MODELS, "seeds": SEEDS,
            "temperature": TEMPERATURE, "greedy_sets_T0": sorted(GREEDY_SETS)}  # fmt: skip


RESUME_KEYS = ("name", "model", "mode", "seeds", "sets", "inputs_sha256")


def expected_manifest(name: str, model: str, mode: str, sets: Mapping, seeds, inputs: Path) -> dict:
    """What one model's run must produce: its sets, seeds and item IDs (hashed), and the hash of every input file."""
    import hashlib  # noqa: PLC0415

    ids = {k: hashlib.sha256("\n".join(r["id"] for r in v).encode()).hexdigest() for k, v in sets.items()}
    files = {}
    for k in sets:
        f = inputs / SET_FILES[k]
        files[k] = hashlib.sha256(f.read_bytes()).hexdigest()
    return {"name": name, "model": model, "mode": mode, "seeds": list(seeds), "sets": ids,
            "inputs_sha256": files, "n_items": {k: len(v) for k, v in sets.items()}}  # fmt: skip


def complete(path: Path, items: Sequence[Mapping]) -> bool:
    """A (set, seed) file holds one completion with text for every item ID."""
    if not path.exists():
        return False
    try:
        got = {r["id"] for r in read_jsonl(path) if isinstance(r.get("text"), str)}
    except (ValueError, KeyError):
        return False
    return got >= {r["id"] for r in items}


def run(args) -> None:
    from transformers import AutoTokenizer  # noqa: PLC0415

    from halo_sport.eval import faithfulness  # noqa: PLC0415

    inputs, raw = Path(args.inputs), Path(args.out)
    check_inputs(inputs, args.final_sealed_run)
    sets = load_sets(inputs, args.final_sealed_run, args.sets.split(",") if args.sets else None)
    seeds = [int(s) for s in args.seeds.split(",")]
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    stop = core.stop_ids(tok)
    raw.mkdir(parents=True, exist_ok=True)
    times: dict = {}
    t0 = time.time()
    try:
        with core.Server(args.model, args.tokenizer, args.serve_args, args.port, None, name="final") as srv:
            times["server_start_s"] = srv.seconds_start
            run_man = expected_manifest(args.name, args.model, args.mode, sets, seeds, inputs)
            man_path = raw / "run_manifest.json"
            if man_path.exists():
                old = json.loads(man_path.read_text())
                if {k: old.get(k) for k in RESUME_KEYS} != {k: run_man[k] for k in RESUME_KEYS}:
                    raise SystemExit("run_manifest.json differs from this run (model, mode, sets, seeds, items, "
                                     "inputs): refusing to resume into it")  # fmt: skip
            man_path.write_text(json.dumps(run_man, indent=1) + "\n")
            for name, items in sets.items():
                greedy = None
                for seed in seeds:
                    t = time.time()
                    done = raw / f"{name}.seed{seed}.jsonl"
                    if complete(done, items):  # a resumed run keeps every finished (set, seed) file as it is
                        sys.stdout.write(f"FE {args.name} {name} seed {seed}: kept (complete)\n")
                        if name in GREEDY_SETS and greedy is None:
                            greedy = read_jsonl(done)
                        continue
                    if name in GREEDY_SETS and greedy is not None:
                        comps = [c | {"seed": seed, "greedy_copy_of_seed": seeds[0]} for c in greedy]
                    else:
                        temp = 0.0 if name in GREEDY_SETS else args.temperature
                        comps = sample_set(srv, tok, stop, items, args.mode, seed, args.concurrency, temp)
                        greedy = comps if name in GREEDY_SETS else None
                    _write(raw / f"{name}.seed{seed}.jsonl", comps)
                    times[f"{name}.seed{seed}_s"] = round(time.time() - t, 1)
                    sys.stdout.write(
                        f"FE {args.name} {name} seed {seed}: {len(comps)} in {times[f'{name}.seed{seed}_s']} s\n"
                    )
                    sys.stdout.flush()
            if args.mode == "decision" and "p3_base" in sets and (inputs / "p3" / "pairs.jsonl").exists():
                pairs = read_jsonl(inputs / "p3" / "pairs.jsonl")
                base42 = read_jsonl(raw / f"p3_base.seed{EDIT_SEED}.jsonl")
                edits = faithfulness.edit_items(pairs, base42)
                _write(raw / "p3_edit_items.jsonl", edits)
                for part in ("p3_edit_tag", "p3_edit_audit"):
                    its = [e for e in edits if e["set"] == part]
                    if its:
                        _write(raw / f"{part}.seed{EDIT_SEED}.jsonl",
                               sample_set(srv, tok, stop, its, "decision", EDIT_SEED, args.concurrency, args.temperature))  # fmt: skip
                times["p3_edits"] = len(edits)
    except (Exception, SystemExit) as e:  # noqa: BLE001 (score and print whatever finished)
        times["error"] = f"{type(e).__name__}: {e}"
        sys.stdout.write(f"FE {args.name} SAMPLING FAILED: {times['error']}\n")
    times["wall_s"] = round(time.time() - t0, 1)
    summary = {"name": args.name, "model": args.model, "mode": args.mode, "times": times, "seeds": seeds,
               "temperature": args.temperature, "greedy_sets_T0": sorted(GREEDY_SETS), "scores": score_raw(inputs, raw, args.mode, args.final_sealed_run)}  # fmt: skip
    (raw.parent / f"summary_{args.name}.json").write_text(json.dumps(summary, indent=1, default=float) + "\n")
    tag = args.name.upper()
    sys.stdout.write(f"{BEGIN.format(tag)}\n{json.dumps(brief(summary), default=float)}\n{END.format(tag)}\n")
    sys.stdout.flush()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "run", "score"):
        p = sub.add_parser(name)
        p.add_argument("--inputs", type=Path, required=True)
        p.add_argument(sealed.CLI_FLAG, dest="final_sealed_run", action="store_true")
        if name == "run":
            p.add_argument("--model", required=True)
            p.add_argument("--tokenizer", default=core.CANDIDATES["gemma4"]["model"])
            p.add_argument("--name", required=True, choices=sorted(MODELS))
            p.add_argument("--mode", choices=prompts.MODES, default=None)
            p.add_argument("--seeds", default=",".join(map(str, SEEDS)))
            p.add_argument("--sets", default="", help="comma list of sets (default: every set in --inputs)")
            p.add_argument("--temperature", type=float, default=TEMPERATURE)
            p.add_argument("--serve-args", default="--moe-backend triton --max-model-len 4096")
            p.add_argument("--port", type=int, default=8000)
            p.add_argument("--concurrency", type=int, default=128)
            p.add_argument("--out", required=True)
        if name == "score":
            p.add_argument("--raw", type=Path, required=True)
            p.add_argument("--mode", choices=prompts.MODES, default="decision")
            p.add_argument("--out", type=Path, required=True)
    pt = sub.add_parser("prepare-transfer")
    pt.add_argument("--inputs", type=Path, required=True, help="dir holding eval/<m5|m8|m10a|m10b>")
    pt.add_argument("--out", type=Path, required=True)
    pt.add_argument(sealed.CLI_FLAG, dest="final_sealed_run", action="store_true")
    c = sub.add_parser("compare")
    c.add_argument("--summary", action="append", required=True, help="name=path of a run summary (score output)")
    c.add_argument("--specialist", type=Path, default=None, help="specialist per-item JSON (skill, sq_err by id)")
    c.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.cmd == "prepare-transfer":
        sys.stdout.write(json.dumps(prepare_transfer(args.inputs, args.out, args.final_sealed_run), indent=1) + "\n")
    elif args.cmd == "plan":
        sys.stdout.write(json.dumps(plan(args.inputs, args.final_sealed_run), indent=1) + "\n")
    elif args.cmd == "run":
        args.mode = args.mode or MODELS[args.name]
        run(args)
    elif args.cmd == "score":
        res = score_raw(args.inputs, args.raw, args.mode, args.final_sealed_run)
        args.out.write_text(json.dumps(res, indent=1, default=float) + "\n")
        sys.stdout.write(json.dumps(brief(res), indent=1, default=float)[:30000] + "\n")
    else:
        sums = {}
        for s in args.summary:
            name, path = s.split("=", 1)
            d = json.loads(Path(path).read_text())
            sums[name] = d.get("scores", d)
        spec = json.loads(args.specialist.read_text()) if args.specialist else None
        res = compare(sums, spec)
        args.out.write_text(json.dumps(res, indent=1, default=float) + "\n")
        sys.stdout.write(json.dumps(res, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
