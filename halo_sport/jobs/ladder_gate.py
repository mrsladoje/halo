"""The transfer ladder's blind gate (Step 4; design docs/phase4/eval_ladder_design.md §6): one warm H200 job.

    # CPU: gate inputs from the development splits only (refuses every sealed path)
    python -m halo_sport.jobs.ladder_gate inputs --data-root /Users/admin/Projects/white/data --out IN
    # job (vLLM venv): one model per call; base first (its stage-1 letters are the shared R3 candidates)
    python -m halo_sport.jobs.ladder_gate run --inputs /ev --model google/gemma-4-26B-A4B-it --name base --out RAW
    python -m halo_sport.jobs.ladder_gate run --inputs /ev --model MERGED --name sft --candidates RAW/base --out RAW
    # CPU: the gate table (base and rules; sft-v5g parse coverage and length on 30 items per rung, nothing else)
    python -m halo_sport.jobs.ladder_gate score --inputs IN --raw RAW --out gate.json
    python -m halo_sport.jobs.ladder_gate scan --data-root DATA --out scan.json        # training-row contamination
    python -m halo_sport.jobs.ladder_gate price --inputs IN --raw RAW --out price.json # sealed-run cost from tok/s

Sampling follows ``final_eval``: decision prompts at T = 0.8 with seed ``s * 100000 + k`` for item ``k``, R3 stage 1
greedy. Every completion records its token counts, every set its wall time, so the job measures tokens per second.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from halo_sport import evaluate as core
from halo_sport import transfer_eval as te
from halo_sport.eval import ladder_common as lc
from halo_sport.eval import ladder_poker as lp
from halo_sport.eval import ladder_r1 as r1
from halo_sport.eval import ladder_r3 as r3
from halo_sport.eval import ladder_score as ls
from halo_sport.eval import sealed
from halo_sport.nonsport import POKER_DOMAIN_LINE
from halo_sport.reward import printed_estimate

TEMPERATURE = 0.8
SEEDS = (42, 43, 44)
N_GATE = 30
PRICE_PER_HOUR = 5.0
FEWSHOT_MATCH = "2006363"
# (set, mode, seeds) per model; r3_s2_* are built in the job from stage-1 letters
PLAN = {
    "base": [("r3_s1", "plain", (42,)), *((s, "factored", SEEDS) for s in ("r3_s2_shared", "r1", "r2", "ladder")),
             *((s, m, (42,)) for m in ("few_shot", "reasoning") for s in ("r3_s2_shared", "r1", "r2", "ladder")),
             ("prefix", "decision", SEEDS)],
    "sft": [("r3_s1", "plain", (42,)), *((s, "decision", SEEDS) for s in ("r3_s2_shared", "r3_s2_own", "r1", "r2",
                                                                          "prefix", "ladder"))],
}  # fmt: skip
RUNG = {"r1": "R1", "r2": "R2", "prefix": "R2", "ladder": "R2", "r3_s2_shared": "R3", "r3_s2_own": "R3", "r3_s1": "R3"}


def _rows(p: Path) -> list[dict]:
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def _write(p: Path, rows: Sequence[Mapping]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(lc.jsonl_bytes(rows))


# ------------------------------------------------------------------------------------------------- inputs, CPU


def fewshot_rows(dev_rows: Sequence[Mapping]) -> list[tuple[str, str]]:
    """The 8 football examples of Control 1 (design D-2): development match ``FEWSHOT_MATCH`` only, at most 4 options,
    the 4 shortest ``safe`` and the 4 shortest ``trap`` prompts (ties by id), alternating; answers in the compact
    ``<id> p= v= c=`` form of the factored prompt with the engine's printed numbers, then ``choice <best>``."""
    rows = [r for r in dev_rows if r["match"] == FEWSHOT_MATCH and len(r["truth"]) <= 4]
    sealed.check_matches({r["match"] for r in rows})
    pick = {k: sorted((r for r in rows if r["kind"] == k), key=lambda r: (len(r["prompt"]), r["id"]))[:4]
            for k in ("safe", "trap")}  # fmt: skip
    out = []
    for a, b in zip(pick["safe"], pick["trap"], strict=True):
        for r in (a, b):
            est = [printed_estimate(t["p"], t["v"], t["c"]) for t in r["truth"]]
            best = int(np.argmax([t["ev"] for t in r["truth"]])) + 1
            ans = "\n".join(
                [*(f"{i} p={e.p:.2f} v={e.v:.1f} c={e.c:.1f}" for i, e in enumerate(est, 1)), f"choice {best}"]
            )
            out.append((r["prompt"], ans))
    return out


def build_inputs(data_root: Path, out: Path, fewshot_src: Path) -> dict:
    ev = Path(data_root) / "eval"
    sets = {"r1": lc.read_dev(ev / "r1_dev" / "items.jsonl") + lc.read_dev(ev / "r1_dev" / "twins.jsonl"),
            "r2": lc.read_dev(ev / "r2_dev" / "items.jsonl"), "prefix": lc.read_dev(ev / "r2_dev" / "prefix_items.jsonl"),
            "ladder": lc.read_dev(ev / "m10a_ladder_dev" / "items.jsonl"),
            "r3_questions": lc.read_dev(ev / "r3_dev" / "questions.jsonl")}  # fmt: skip
    fs = fewshot_rows(_rows(fewshot_src))
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in sets.items():
        _write(out / f"{name}.jsonl", rows)
    (out / "fewshot.json").write_text(json.dumps(fs, indent=1) + "\n")
    rng = np.random.default_rng(20261211)
    pairs = [it for it in sets["r1"] if not it.get("variant")]
    gate30 = {"r1": sorted(it["id"] for it in rng.permutation(np.array(pairs, dtype=object))[:N_GATE]),
              "r2": sorted(it["id"] for it in sets["r2"][:N_GATE]),
              "prefix": sorted(it["id"] for it in sets["prefix"] if it["scene"] in {r["scene"] for r in sets["prefix"][:30:5]}),
              "ladder": sorted(it["id"] for it in sets["ladder"] if it["spot"] in {s["spot"] for s in sets["ladder"][::24]}),
              "r3_s2_shared": sorted(f"r3s2:shared:{q['question_id']}:{r3.LEVELS[j % 5]:.2f}"
                                     for j, q in enumerate(sets["r3_questions"][:N_GATE]))}  # fmt: skip
    man = {"sets": {k: len(v) for k, v in sets.items()}, "fewshot": {"n": len(fs), "match": FEWSHOT_MATCH,
           "sha256": lc.sha256_bytes(json.dumps(fs).encode())}, "gate30": {k: len(v) for k, v in gate30.items()},
           "plan": PLAN, "temperature": TEMPERATURE,
           "sha256": {f"{k}.jsonl": lc.sha256_bytes((out / f"{k}.jsonl").read_bytes()) for k in sets}}  # fmt: skip
    (out / "gate30.json").write_text(json.dumps(gate30, indent=1) + "\n")
    (out / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    return man


# ------------------------------------------------------------------------------------------------- run, job


def render(item: Mapping, mode: str, fewshot) -> tuple[str | None, str, int, str]:
    """``(system, user, cap, prefill)`` of one item in one mode (``plain``: the item's own text, no system)."""
    if mode == "plain":
        return item.get("system"), item["prompt"], int(item["max_tokens"]), ""
    if item.get("prefill"):
        return item["system"], item["prompt"], int(item["max_tokens"]), item["prefill"]
    s, u, cap = lc.render_mode(item, mode, fewshot)
    return s, u, cap, ""


def sample(srv, tok, stop, items: Sequence[Mapping], mode: str, seed: int, temperature: float, fewshot,
           concurrency: int) -> tuple[list[dict], dict]:  # fmt: skip
    """One completion per item (seed ``seed * 100000 + k``), with token counts; and the set's timing."""
    from halo_sport.probe_models import _post  # noqa: PLC0415

    rendered = []
    for it in items:
        s, u, cap, pre = render(it, mode, fewshot)
        msgs = ([{"role": "system", "content": s}] if s is not None else []) + [{"role": "user", "content": u}]
        rendered.append((list(tok(core.render_text(tok, msgs) + pre, add_special_tokens=False)["input_ids"]), cap))

    def ask(k: int) -> dict:
        ids, cap = rendered[k]
        body = {"model": srv.name, "prompt": ids, "n": 1, "temperature": temperature, "max_tokens": cap,
                "stop_token_ids": list(stop), "seed": seed * 100_000 + k}  # fmt: skip
        try:
            r = _post(f"{srv.base}/v1/completions", body)
        except Exception as e:  # noqa: BLE001 (one failed request is an empty answer; it counts against coverage)
            return {"id": items[k]["id"], "seed": seed, "mode": mode, "text": "", "finish_reason": "error",
                    "error": f"{type(e).__name__}: {e}"[:300], "prompt_tokens": len(ids), "completion_tokens": 0}  # fmt: skip
        c = r["choices"][0]
        u = r.get("usage") or {}
        return {"id": items[k]["id"], "seed": seed, "mode": mode, "text": c["text"],
                "finish_reason": c.get("finish_reason"), "prompt_tokens": len(ids),
                "completion_tokens": int(u.get("completion_tokens", 0))}  # fmt: skip

    t = time.time()
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        out = list(ex.map(ask, range(len(items))))
    wall = time.time() - t
    toks = sum(c["completion_tokens"] for c in out)
    return out, {"n": len(out), "wall_s": round(wall, 2), "completion_tokens": toks,
                 "errors": sum(c["finish_reason"] == "error" for c in out),
                 "truncated": sum(c["finish_reason"] == "length" for c in out),
                 "prompt_tokens": sum(c["prompt_tokens"] for c in out),
                 "tok_per_s": round(toks / wall, 1) if wall > 0 else None}  # fmt: skip


def letters(raw_file: Path, questions: Sequence[Mapping]) -> dict[str, str | None]:
    texts = {c["id"]: c["text"] for c in _rows(raw_file)}
    return {q["id"]: r3.parse_letter(texts.get(f"r3s1:{q['question_id']}", ""), len(q["options"])) for q in questions}


def run(args) -> None:
    from transformers import AutoTokenizer  # noqa: PLC0415

    inputs, raw = Path(args.inputs), Path(args.out) / args.name
    raw.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    stop = core.stop_ids(tok)
    fewshot = [tuple(x) for x in json.loads((inputs / "fewshot.json").read_text())]
    qs = _rows(inputs / "r3_questions.jsonl")
    sets = {k: _rows(inputs / f"{k}.jsonl") for k in ("r1", "r2", "prefix", "ladder")}
    sets["r3_s1"] = [r3.stage1_item(q) for q in qs]
    times: dict = {}
    t0 = time.time()
    try:
        with core.Server(args.model, args.tokenizer, args.serve_args, args.port, None, name="gate") as srv:
            times["server_start_s"] = round(srv.seconds_start, 1)
            sys.stdout.write(f"GATE {args.name} server up {times['server_start_s']} s\n")
            for name, mode, seeds in PLAN[args.name]:
                if args.only and f"{name}.{mode}" not in args.only.split(","):
                    continue
                if name == "r3_s2_shared":
                    src = Path(args.candidates) if args.candidates else raw
                    sets[name] = r3.stage2_items(qs, letters(src / "r3_s1.plain.seed42.jsonl", qs), "shared")
                elif name == "r3_s2_own":
                    sets[name] = r3.stage2_items(qs, letters(raw / "r3_s1.plain.seed42.jsonl", qs), "own")
                for seed in seeds:
                    temp = 0.0 if mode == "plain" else TEMPERATURE
                    comps, tm = sample(srv, tok, stop, sets[name], mode, seed, temp, fewshot, args.concurrency)
                    _write(raw / f"{name}.{mode}.seed{seed}.jsonl", comps)
                    times[f"{name}.{mode}.seed{seed}"] = tm
                    sys.stdout.write(f"GATE {args.name} {name} {mode} seed {seed}: {tm['n']} in {tm['wall_s']} s, "
                                     f"{tm['completion_tokens']} tok, {tm['tok_per_s']} tok/s\n")  # fmt: skip
                    sys.stdout.flush()
    except (Exception, SystemExit) as e:  # noqa: BLE001 (keep the finished sets and the timing)
        times["error"] = f"{type(e).__name__}: {e}"
        sys.stdout.write(f"GATE {args.name} FAILED: {times['error']}\n")
    times["wall_s"] = round(time.time() - t0, 1)
    (raw / "times.json").write_text(json.dumps(times, indent=1) + "\n")
    sys.stdout.write(
        f"GATE_TIMES {args.name} {json.dumps({k: v for k, v in times.items() if not isinstance(v, dict)})}\n"
    )


# ------------------------------------------------------------------------------------------------- score, CPU


def texts_of(raw: Path, name: str, mode: str, ids: set[str] | None = None) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for f in sorted(raw.glob(f"{name}.{mode}.seed*.jsonl")):
        for c in _rows(f):
            if ids is None or c["id"] in ids:
                out.setdefault(c["id"], []).append(c["text"])
    return out


def _sd_contrib(a: Mapping[str, float], b: Mapping[str, float], scale: Mapping[str, float]) -> float:
    ids = sorted(set(a) & set(b))
    return float(np.std([(a[i] - b[i]) * scale[i] for i in ids], ddof=1))


def score_gate(inputs: Path, raw: Path, data_root: Path) -> dict:
    """The gate table. Base (factored, few-shot, reasoning) and rules only; sft-v5g: parse coverage and answer length
    on the gate30 items, read from those items' completions only (``texts_of`` with the id filter)."""
    ev = Path(data_root) / "eval"
    g30 = {k: set(v) for k, v in json.loads((inputs / "gate30.json").read_text()).items()}
    qs = _rows(inputs / "r3_questions.jsonl")
    w = r3.weights(qs)
    b = raw / "base"
    out: dict = {"R1": {}, "R2": {}, "R3": {}}
    # ---- R3
    s1 = ls.stage1_accuracy(qs, texts_of(b, "r3_s1", "plain"), w)
    items = r3.stage2_items(qs, letters(b / "r3_s1.plain.seed42.jsonl", qs), "shared")
    r3_modes = {
        m: ls.r3_score(items, texts_of(b, "r3_s2_shared", m), w) for m in ("factored", "few_shot", "reasoning")
    }
    pq = r3_modes["factored"]["per_question"]
    const = [float(sum(w[q] * (v["y"] - p) for q, v in pq.items()) > 0) for p in r3.LEVELS]
    zero = {"per_question": {k: {"y": v["y"], "a": const} for k, v in pq.items()}}  # the best constant per level
    sd_pair = float(np.std(ls.r3_item_deltas(r3_modes["few_shot"], r3_modes["factored"], w, r3.LEVELS), ddof=1))
    sd_base = float(np.std(ls.r3_item_deltas(r3_modes["factored"], zero, w, r3.LEVELS), ddof=1)) * np.sqrt(2)
    out["R3"] = {"stage1_base": {k: v for k, v in s1.items() if k != "per_question"},
                 "candidate_fallbacks": sum(it["candidate_source"] == "fallback" for it in items) // 5,
                 "base": {m: {k: v for k, v in r.items() if k not in ("per_question",)} for m, r in r3_modes.items()},
                 "rules": ls.r3_rule_audit(items, w, r3.LEVELS),
                 "headroom": round(1.0 - (r3_modes["factored"]["skill"] or 0.0), 4),
                 "mde": {"sd_pair_fewshot": round(sd_pair, 4), "sd_sqrt2_base": round(sd_base, 4),
                         "n_sealed": r3.N_SEALED,
                         "mde_at_n_sealed": round(ls.mde(max(sd_pair, sd_base), r3.N_SEALED), 4),
                         "n_needed_for_0.08": int(np.ceil(((ls.Z_HOLM2 + ls.Z_POWER) * max(sd_pair, sd_base) / 0.08) ** 2))}}  # fmt: skip
    # ---- R1
    r1_items = _rows(inputs / "r1.jsonl")
    r1_modes = {m: ls.r1_score(r1_items, texts_of(b, "r1", m)) for m in ("factored", "few_shot", "reasoning")}
    pairs = [it for it in r1_items if not it.get("variant")]
    n_conf, n_non = r1.N_SEALED
    scale = {it["id"]: (n_conf + n_non) / (n_conf if it["conflict"] else n_non) for it in pairs}
    sd1 = max(
        _sd_contrib(r1_modes["few_shot"]["per_item"], r1_modes["factored"]["per_item"], scale),
        float(np.std([r1_modes["factored"]["per_item"][i] * scale[i] for i in scale], ddof=1)) * np.sqrt(2),
    )
    man1 = json.loads((ev / "r1_dev" / "manifest.json").read_text())
    out["R1"] = {"base": {m: {k: v for k, v in r.items() if k != "per_item"} for m, r in r1_modes.items()},
                 "rules": man1["audit"], "headroom": round(1.0 - r1_modes["factored"]["skill"], 4),
                 "saturated_for_reasoning": bool(r1_modes["reasoning"]["balanced_top1"] >= 0.95),
                 "mde": {"sd": round(sd1, 4), "n_sealed": n_conf + n_non, "mde_at_n_sealed": round(ls.mde(sd1, n_conf + n_non), 4)}}  # fmt: skip
    # ---- R2: development poker decision items (M10a generator, new seed), the prefix probe, the ladder
    r2_items = _rows(inputs / "r2.jsonl")
    r2 = {}
    per_skill = {}
    for m in ("factored", "few_shot", "reasoning"):
        tx = texts_of(b, "r2", m)
        n_seed = max((len(v) for v in tx.values()), default=0)
        by_seed = {
            k: [tx[it["id"]][k] if k < len(tx.get(it["id"], [])) else "" for it in r2_items] for k in range(n_seed)
        }
        res = [te.evaluate_predictions(r2_items, preds, allow_base_format=True) for preds in by_seed.values()]
        keys = (
            "strict_skill",
            "free_choice_skill",
            "free_choice_top1",
            "p_break_pos_evs_acc_005",
            "p_break_reconstructed_acc_005",
            "free_choice_missing",
        )
        r2[m] = {k: round(float(np.mean([x[k] for x in res if x[k] is not None])), 4) if res else None for k in keys}
        r2[m]["coverage"] = ls.coverage(r2_items, tx, k=4)
        per_skill[m] = {it["id"]: float(np.mean([(_fc_skill(it, x["per_item"][j]["free_choice"])
                                                   if x["per_item"][j]["free_choice"] is not None else 0.0) for x in res]))
                        for j, it in enumerate(r2_items)}  # fmt: skip
    one = dict.fromkeys(per_skill["factored"], 1.0)
    sd2 = max(
        _sd_contrib(per_skill["few_shot"], per_skill["factored"], one),
        float(np.std(list(per_skill["factored"].values()), ddof=1)) * np.sqrt(2),
    )
    man2 = json.loads((ev / "r2_dev" / "manifest.json").read_text())
    pref = _rows(inputs / "prefix.jsonl")
    from halo_sport.eval import shared_prefix  # noqa: PLC0415

    pcomps = texts_of(b, "prefix", "decision")
    lad = _rows(inputs / "ladder.jsonl")
    lad_modes = {m: {k: v for k, v in ls.ladder_score(lad, texts_of(b, "ladder", m), lp.LEVELS).items() if k != "per_spot"}
                 for m in ("factored", "few_shot", "reasoning")}  # fmt: skip
    out["R2"] = {"m10a_dev": {"base": r2, "rules": man2["audit"],
                              "chance": round(float(np.mean([1 / len(it["truth"]) for it in r2_items])), 4),
                              "headroom_strict": round(1.0 - r2["factored"]["strict_skill"], 4),
                              "headroom_free_choice": round(1.0 - r2["factored"]["free_choice_skill"], 4),
                              "mde": {"sd": round(sd2, 4), "n_sealed": 200, "mde_at_n_sealed": round(ls.mde(sd2, 200), 4)}},
                 "prefix_base_halo_prompt": shared_prefix.score(pref, pcomps) | {"coverage": _prefix_cov(pref, pcomps)},
                 "ladder": {"base": lad_modes, "rules": json.loads((ev / "m10a_ladder_dev" / "manifest.json").read_text())["audit"]}}  # fmt: skip
    # ---- sft-v5g: parse coverage and answer length on 30 development items per rung, nothing else
    s = raw / "sft"
    cov = {}
    for name, key in (("r1", "r1"), ("r2", "r2"), ("ladder", "ladder"), ("r3_s2_shared", "r3_s2_shared")):
        its = [
            it for it in ({"r1": r1_items, "r2": r2_items, "ladder": lad}.get(name) or items) if it["id"] in g30[key]
        ]
        cov[name] = ls.coverage(
            its, texts_of(s, name, "decision", g30[key]), k=max(len(it.get("truth", [0, 0])) for it in its)
        )
    pc = texts_of(s, "prefix", "decision", g30["prefix"])
    cov["prefix"] = _prefix_cov([it for it in pref if it["id"] in g30["prefix"]], pc)
    out["sft_v5g_gate30"] = cov
    out["gate"] = gate_table(out)
    return out


def _fc_skill(item: Mapping, choice: int) -> float:
    from halo_sport.shortcut_rules import option_skill  # noqa: PLC0415

    return float(option_skill([t["ev"] for t in item["truth"]])[choice - 1])


def _prefix_cov(items: Sequence[Mapping], comps: Mapping[str, Sequence[str]]) -> dict:
    from halo_sport.eval.shared_prefix import read_choice  # noqa: PLC0415

    got = [read_choice(it["prefill"], t) is not None for it in items for t in comps.get(it["id"], [])]
    lens = [len(t) for it in items for t in comps.get(it["id"], [])]
    return {"answers": len(got), "parse_coverage": round(float(np.mean(got)), 4) if got else None,
            "mean_chars": round(float(np.mean(lens)), 1) if lens else None}  # fmt: skip


def gate_table(g: Mapping) -> dict:
    """The four conditions per rung (design §6)."""
    sft = g["sft_v5g_gate30"]

    def cov_ok(base_cov, names):
        return bool(base_cov >= 0.95 and all((sft[n]["parse_coverage"] or 0) >= 0.95 for n in names))

    r3g = g["R3"]
    r2g = g["R2"]["m10a_dev"]
    r1g = g["R1"]
    rules_r2 = r2g["rules"]["shortcut"]
    named_r2 = {k: v["skill"] for k, v in rules_r2.items() if k != "rule_of_4_and_2"}
    return {
        "R3": {"1_rules": r3g["rules"]["pass"], "2_headroom": bool(r3g["headroom"] >= 0.15),
               "3_coverage": cov_ok(r3g["base"]["factored"]["coverage"]["parse_coverage"], ["r3_s2_shared"]),
               "4_mde": bool(r3g["mde"]["mde_at_n_sealed"] <= 0.08)},
        "R2": {"1_rules": bool(all(v <= 0.10 for v in named_r2.values())
                               and r2g["rules"]["cardless"]["cardless_overall_top1"] <= r2g["chance"] + 0.10),
               "2_headroom": bool(r2g["headroom_free_choice"] >= 0.15),
               "3_coverage": cov_ok(r2g["base"]["factored"]["coverage"]["parse_coverage"], ["r2", "prefix", "ladder"]),
               "4_mde": bool(r2g["mde"]["mde_at_n_sealed"] <= 0.08), "named_rule_skills": named_r2},
        "R1_diagnostic": {"1_rules": bool(all(v["skill"] <= 0.10 for k, v in r1g["rules"].items()
                                              if k in ("likelier", "higher_payoff", "cost_blind_pV"))
                                          and r1g["rules"]["tree_cv"]["pass"]),
                          "2_headroom": bool(r1g["headroom"] >= 0.15),
                          "3_coverage": cov_ok(r1g["base"]["factored"]["coverage"]["parse_coverage"], ["r1"]),
                          "4_mde": bool(r1g["mde"]["mde_at_n_sealed"] <= 0.08)},
    }  # fmt: skip


# ------------------------------------------------------------------------------------------------- scan and price, CPU


def scan(data_root: Path) -> dict:
    """Training, pool and replay rows that contain an R1, R2 or R3 frame string, column word or option name."""
    strings = (*r1.SCAN_STRINGS, r3.DOMAIN, r3.RULES, "proposed_answer_correct", "PROPOSED ANSWER", POKER_DOMAIN_LINE,
               "pot_before_bet", "id target chance payout stake")  # fmt: skip
    paths = lc.training_corpus(Path(data_root))
    res = lc.scan_corpus(paths, {}, strings)
    return {"files": res["files"], "rows": res["rows"], "hits": res["substring_hits"],
            "r3_question_text": "excluded at build (ladder_r3 manifest: m6_hits, training_hits)"}  # fmt: skip


def price(inputs: Path, raw: Path, setup_s: float = 300.0) -> dict:
    """Sealed-run cost per model and set: completions x mean completion tokens per item (development, same mode) /
    measured tokens per second at the job's concurrency, plus one server start per model, at ``PRICE_PER_HOUR``."""
    n_sealed = {"r1": sum(r1.N_SEALED) + 2 * r1.N_TWIN_SEALED, "r2": 200, "prefix": 5 * 200, "ladder": 6 * lp.N_SEALED,
                "r3_s1": r3.N_SEALED, "r3_s2_shared": 5 * r3.N_SEALED, "r3_s2_own": 5 * r3.N_SEALED}  # fmt: skip
    out: dict = {"assumptions": {"price_per_hour": PRICE_PER_HOUR, "setup_and_merge_s": setup_s,
                                 "sealed_prompts": n_sealed, "seeds": 3}}  # fmt: skip
    for model in ("base", "sft"):
        tm = json.loads((raw / model / "times.json").read_text())
        rows = {}
        for key, v in tm.items():
            if not isinstance(v, dict):
                continue
            name, mode, _ = key.split(".")
            r = rows.setdefault(f"{name}.{mode}", {"n": 0, "tok": 0, "wall": 0.0})
            r["n"] += v["n"]
            r["tok"] += v["completion_tokens"]
            r["wall"] += v["wall_s"]
        per = {}
        total = 0.0
        for k, r in rows.items():
            name, mode = k.split(".")
            seeds = 1 if mode in ("plain", "reasoning") else 3
            n = n_sealed[name] * seeds
            sec = n * (r["wall"] / r["n"]) * 1.0
            per[k] = {"dev_completions": r["n"], "mean_tokens": round(r["tok"] / r["n"], 1),
                      "tok_per_s": round(r["tok"] / max(r["wall"], 1e-9), 1), "sealed_completions": n,
                      "seconds": round(sec, 1), "dollars": round(sec / 3600 * PRICE_PER_HOUR, 3)}  # fmt: skip
            total += sec
        start = tm.get("server_start_s", 120.0)
        out[model] = {"sets": per, "server_start_s": start,
                      "dollars_total": round((total + start + setup_s) / 3600 * PRICE_PER_HOUR, 3)}  # fmt: skip
    return out


FREEZE_SETS = ("r1", "r3", "m10a_ladder", "r1_dev", "r3_dev", "r2_dev", "m10a_ladder_dev", "ladder_gate/inputs")


def freeze(data_root: Path, extra: Mapping | None = None) -> dict:
    """SHA-256 of every file of every ladder set (bytes only; no row is parsed or printed) and a ``FROZEN`` marker in
    each set directory, so ``ladder_common.write_set`` refuses to rebuild it."""
    ev = Path(data_root) / "eval"
    out: dict = {"sets": {}}
    for name in FREEZE_SETS:
        d = ev / name
        files = sorted(f for f in d.iterdir() if f.is_file() and f.name != lc.FROZEN_MARKER)
        h = {f.name: lc.sha256_bytes(f.read_bytes()) for f in files}
        out["sets"][name] = h
        (d / lc.FROZEN_MARKER).write_text(json.dumps(h, indent=1, sort_keys=True) + "\n")
    return out | dict(extra or {})


def dev_evidence(inputs: Path, raw: Path) -> dict:
    """sft-v5g against base (factored) on the development splits, after the freeze commit. Development evidence only:
    these items chose no design parameter after the freeze and are not the sealed result."""
    qs = _rows(inputs / "r3_questions.jsonl")
    w = r3.weights(qs)
    b, s = raw / "base", raw / "sft"
    shared = r3.stage2_items(qs, letters(b / "r3_s1.plain.seed42.jsonl", qs), "shared")
    own = r3.stage2_items(qs, letters(s / "r3_s1.plain.seed42.jsonl", qs), "own")
    r3b = ls.r3_score(shared, texts_of(b, "r3_s2_shared", "factored"), w)
    r3s = ls.r3_score(shared, texts_of(s, "r3_s2_shared", "decision"), w)
    r3o = ls.r3_score(own, texts_of(s, "r3_s2_own", "decision"), w)
    r3bo = ls.r3_score(shared, texts_of(b, "r3_s2_shared", "factored"), w)  # base own arm = shared arm
    drop = ("per_question",)
    r1_items = _rows(inputs / "r1.jsonl")
    r1b, r1s = (
        ls.r1_score(r1_items, texts_of(b, "r1", "factored")),
        ls.r1_score(r1_items, texts_of(s, "r1", "decision")),
    )
    r2_items = _rows(inputs / "r2.jsonl")

    def r2(tx):
        n = max((len(v) for v in tx.values()), default=0)
        res = [te.evaluate_predictions(r2_items, [tx[it["id"]][k] if k < len(tx.get(it["id"], [])) else ""
                                                  for it in r2_items], allow_base_format=True) for k in range(n)]  # fmt: skip
        keys = ("strict_skill", "free_choice_skill", "free_choice_top1", "p_break_pos_evs_acc_005")
        return {k: round(float(np.mean([x[k] for x in res if x[k] is not None])), 4) for k in keys}

    lad = _rows(inputs / "ladder.jsonl")
    pref = _rows(inputs / "prefix.jsonl")
    from halo_sport.eval import shared_prefix  # noqa: PLC0415

    def short(r):
        return {k: v for k, v in r.items() if k not in ("per_question", "per_item", "per_spot")}

    return {"label": "DEVELOPMENT EVIDENCE (after freeze; not the sealed result)",
            "R3_shared": {"base_factored": short(r3b), "sft_v5g": short(r3s),
                          "delta_skill": ls.r3_paired(r3s, r3b, w, r3.LEVELS)},
            "R3_own": {"sft_v5g": short(r3o), "base": {"money": r3bo["money"]},
                       "agreement_with_shared": round(float(np.mean([a["candidate"] == c["candidate"]
                                                                     for a, c in zip(own, shared, strict=True)])), 4)},
            "R1": {"base_factored": short(r1b), "sft_v5g": short(r1s)},
            "R2_m10a_dev": {"base_factored": r2(texts_of(b, "r2", "factored")), "sft_v5g": r2(texts_of(s, "r2", "decision"))},
            "ladder": {"base_factored": short(ls.ladder_score(lad, texts_of(b, "ladder", "factored"), lp.LEVELS)),
                       "sft_v5g": short(ls.ladder_score(lad, texts_of(s, "ladder", "decision"), lp.LEVELS))},
            "prefix": {"base_halo_prompt": shared_prefix.score(pref, texts_of(b, "prefix", "decision")),
                       "sft_v5g": shared_prefix.score(pref, texts_of(s, "prefix", "decision"))}}  # fmt: skip


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("inputs")
    i.add_argument("--data-root", type=Path, required=True)
    i.add_argument("--fewshot-src", type=Path, required=True, help="football development rows (gate2 dev_rows.jsonl)")
    i.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("run")
    r.add_argument("--inputs", type=Path, required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--tokenizer", default=core.CANDIDATES["gemma4"]["model"])
    r.add_argument("--name", choices=sorted(PLAN), required=True)
    r.add_argument("--candidates", default=None, help="raw dir of base (its r3_s1 letters), for sft")
    r.add_argument("--serve-args", default="--moe-backend triton --max-model-len 12288")
    r.add_argument("--port", type=int, default=8000)
    r.add_argument("--concurrency", type=int, default=128)
    r.add_argument("--only", default="", help="comma list of <set>.<mode> to run (default: the whole plan)")
    r.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("score")
    s.add_argument("--inputs", type=Path, required=True)
    s.add_argument("--raw", type=Path, required=True)
    s.add_argument("--data-root", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("scan")
    c.add_argument("--data-root", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    d = sub.add_parser("dev")
    d.add_argument("--inputs", type=Path, required=True)
    d.add_argument("--raw", type=Path, required=True)
    d.add_argument("--out", type=Path, required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--data-root", type=Path, required=True)
    f.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("price")
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "inputs":
        res = build_inputs(a.data_root, a.out, a.fewshot_src)
        sys.stdout.write(json.dumps(res, indent=1) + "\n")
        return
    elif a.cmd == "run":
        run(a)
        return
    elif a.cmd == "score":
        res = score_gate(a.inputs, a.raw, a.data_root)
    elif a.cmd == "scan":
        res = scan(a.data_root)
    elif a.cmd == "dev":
        res = dev_evidence(a.inputs, a.raw)
    elif a.cmd == "freeze":
        res = freeze(a.data_root)
    else:
        res = price(a.inputs, a.raw)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1, default=float) + "\n")
    sys.stdout.write(json.dumps(res.get("gate", res), indent=1, default=float)[:20000] + "\n")


if __name__ == "__main__":
    main()
