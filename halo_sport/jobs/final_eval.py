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
}
MODELS = {  # the 4 rows of the final run (PRD §5.2, §6.4): name -> prompt mode
    "base": "factored",
    "sft": "decision",
    "grpo_full": "decision",
    "grpo_choice": "decision",
}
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
    if "general" in sets and "general" in comps:
        from halo_sport.eval import general  # noqa: PLC0415

        flat = [c for cs in comps["general"].values() for c in cs]
        out["m6"] = _guard("m6", general.score, sets["general"], flat)
    return out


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
            for name, items in sets.items():
                greedy = None
                for seed in seeds:
                    t = time.time()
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
    c = sub.add_parser("compare")
    c.add_argument("--summary", action="append", required=True, help="name=path of a run summary (score output)")
    c.add_argument("--specialist", type=Path, default=None, help="specialist per-item JSON (skill, sq_err by id)")
    c.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.cmd == "plan":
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
