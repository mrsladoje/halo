"""Gate 2 (PRD §8): the sealed SFT model against its base on the development set, leakage, MMLU and IFEval.

    # CPU, this machine: build the job inputs (development rows, leakage prompts, MMLU 500, IFEval 541)
    python -m halo_sport.jobs.gate2 inputs --dev <dev rows.jsonl> --replay <replay dir> --sft <final sft.jsonl> \
        --mmlu <mmlu all/test parquet> --ifeval <ifeval_input_data.jsonl> --out <dir>

    # 1x H200, Halo vLLM image: serve base, then the SFT model, one after the other; grade; print the summary
    python3 -m halo_sport.jobs.gate2 run --inputs /gate2 --base google/gemma-4-26B-A4B-it --sft /tmp/sft-merged \
        --serve-args "--moe-backend triton --max-model-len 4096" --out /tmp/g2

    # CPU: the summary again from a run's raw completions
    python -m halo_sport.jobs.gate2 summarize --inputs <dir> --raw <run out dir>

Every prompt is the chat render of the base tokenizer plus the Gemma 4 thinking-off assistant prefix
``<|turn>model\\n<|channel>thought\\n<channel|>`` (``evaluate.render_text``, the probe's and GRPO's render), sent as
token ids to ``/v1/completions``, so base and SFT see the same tokens. Development decisions use the system prompt;
leakage, MMLU and IFEval use none. T = 0, one sample per prompt (1 seed; PRD M6 asks 3 seeds for the final eval).

Leakage (PRD M6): an answer leaks when it has a ``<decision>`` tag, causal-tag syntax (``O4:+0.3s``, ``high:3``,
``exposed:2``, ``direct_win``, ``net_pos``, ``rule_block``, an option line) or an audit line (``audit safe=``,
``p_break=``, ``verdict=``). The broader replay filter (``replay_syntax.LEAK_RE``, which also matches the plain word
"audit") is reported next to it, for base and SFT alike.

MMLU: 500 questions stratified by subject (largest remainder, fixed seed), zero-shot, answer letter parsed from the
reply. IFEval: all 541 prompts, graded by the official checker as lm-evaluation-harness ships it
(``lm_eval.tasks.ifeval.utils.process_results``); when it does not install, IFEval is NOT RUN (never a home-made
checker). The gate reads prompt-level strict accuracy; the other three IFEval numbers are reported.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

from halo_sport import evaluate as ev
from halo_sport.jobs.replay_syntax import LEAK_RE

DEV_SEED_NOTE = "development set seed: see dev manifest"
GENERAL_N, PLAIN_N, MMLU_N = 200, 50, 500
INPUT_SEED = 7031  # the development seed; also orders the leakage and MMLU draws
LEAK_MAX_TOKENS = 512
MMLU_MAX_TOKENS = 16
IFEVAL_MAX_TOKENS = 1280

# The bars (PRD §8 Gate 2 row).
BARS = {"valid_min": 0.95, "r_arith_min": 0.85, "r_why_min": 0.70, "r_audit_min": 0.80, "leak_max": 0.0,
        "mmlu_abs_delta_max": 1.5, "ifeval_abs_delta_max": 2.0, "rho_engine_gap_max": 0.15}  # fmt: skip
GATE_SLICES = ("all", "hidden_speed", "no_offside", "alt_layout")

STRICT_LEAK = re.compile(
    "|".join(
        f"(?:{p})"
        for p in (
            r"<\s*/?\s*decision",
            r"<\s*/?\s*tags\b",
            r"\baudit\s+safe\s*=",
            r"\bp_break\s*=",
            r"\bverdict\s*=\s*(safe|chal)\b",
            r"\b[OT]\d+:[+-]\d+(?:\.\d+)?s\b",
            r"\b(high|exposed):\d+\b",
            r"\b(direct_win|net_pos|rule_block)\b",
            r"^\s*\d+\s+(clear|rule_block|[OT]\d+:[+-]?[\d.]+s)\s+\S+\s+\S+\s+[\d.-]+",
            r"^\s*\d+\s+\S+\s+(clear|rule_block|[OT]\d+:[+-]?[\d.]+s)\s+\S+\s+\S+\s+[\d.-]+",
            r"\bratio\s*=\s*[+-]?\d+(?:\.\d+)?\s*/\s*[+-]?\d+(?:\.\d+)?\s+p_break\b",
            r"^\s*choice\s+\d+\s*$",
        )
    ),
    re.IGNORECASE | re.MULTILINE,
)


def strict_leak(text: str) -> bool:
    return bool(STRICT_LEAK.search(text))


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def _file_sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _rows(p: Path) -> list[dict]:
    return [json.loads(line) for line in Path(p).read_text().splitlines() if line.strip()]


def _write(p: Path, rows: Sequence[Mapping]) -> None:
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))


# ---- inputs (CPU) ----


def _quotas(sizes: Mapping[str, int], n: int) -> dict[str, int]:
    total = sum(sizes.values())
    exact = {k: n * v / total for k, v in sizes.items()}
    q = {k: math.floor(x) for k, x in exact.items()}
    for k in sorted(sizes, key=lambda k: (-(exact[k] - q[k]), k))[: n - sum(q.values())]:
        q[k] += 1
    return q


def dev_subset(rows: Sequence[Mapping], n: int, seed: int) -> list[dict]:
    """``n`` rows of a balanced development run, keeping its 50/50 trap/safe split inside every band: per band a
    largest-remainder share of ``n`` (even), half traps and half safe cases, each in a fixed hash order."""
    bands: dict[str, dict[str, list]] = {}
    for r in rows:
        bands.setdefault(r["band"], {}).setdefault(r["kind"], []).append(r)
    sizes = {b: 2 * min(len(v.get("trap", [])), len(v.get("safe", []))) for b, v in bands.items()}
    if sum(sizes.values()) < n:
        raise SystemExit(f"only {sum(sizes.values())} balanced rows, need {n}")
    q = _quotas({b: s // 2 for b, s in sizes.items()}, n // 2)
    out = []
    for b in sorted(bands):
        for kind in ("trap", "safe"):
            pool = sorted(bands[b].get(kind, []), key=lambda r: _sha(f"{seed}:dev:{r['id']}"))
            out += pool[: q.get(b, 0)]
    if len(out) != n:
        raise SystemExit(f"picked {len(out)} rows, wanted {n}")
    return sorted(out, key=lambda r: _sha(f"{seed}:order:{r['id']}"))


def build_devset(args) -> dict:
    """The Gate 2 development set: ``n`` rows of a ``generate_dataset --split development --no-rule-select`` run,
    with its manifest (seed, matches, counts per slice, SHA-256)."""
    raw = Path(args.raw)
    gen = json.loads((raw / "manifest.json").read_text())
    rows = ev.load_decisions(raw / "rows.jsonl")
    if sorted(gen["matches"]) != sorted(ev.DEVELOPMENT_MATCHES):
        raise SystemExit(f"the run's matches {gen['matches']} are not the development matches")
    pick = dev_subset(rows, args.n, gen["seed"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    _write(out / "rows.jsonl", pick)

    def count(rs, key):
        c: dict[str, int] = {}
        for r in rs:
            c[str(key(r))] = c.get(str(key(r)), 0) + 1
        return dict(sorted(c.items()))

    manifest = {
        "rows": len(pick), "seed": gen["seed"], "seed_note": "development seed; training used 1 (corpus), 4, "
        "20261209 (final data split) and the probe seed 20261208", "matches": gen["matches"],
        "engine_commit_of_run": gen["engine_commit"], "engine_tag": "engine-v1 (bb2bd150); labelling code unchanged",
        "generator": "generate_dataset --split development --no-rule-select (g_min filter and 50/50 per band; no "
        "Gate 1b row selection); then a 50/50-per-band subset of n rows", "source_rows": len(rows),
        "source_manifest_sha256": _file_sha(raw / "manifest.json"), "source_rows_sha256": _file_sha(raw / "rows.jsonl"),
        "slices": {s: sum(s in ev.slices_of(r) for r in pick) for s in ev.SLICES},
        "by_match": count(pick, ev.row_match), "by_band": count(pick, lambda r: r["band"]),
        "by_kind": count(pick, lambda r: r["kind"]), "by_layout": count(pick, lambda r: r["layout"]),
        "by_band_kind": count(pick, lambda r: f"{r['band']}/{r['kind']}"),
        "paired_rows": sum(bool(r.get("pair_id")) for r in pick), "mirrored": sum(bool(r.get("mirrored")) for r in pick),
        "rows_sha256": _file_sha(out / "rows.jsonl"),
        "generation": {k: gen.get(k) for k in ("moments", "labelled", "kept", "rows_before_balance", "rows_written",
                                                "drops", "cpu_seconds_per_moment", "key_samples", "mirror")},
    }  # fmt: skip
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def mmlu_stratified(records: Sequence[Mapping], n: int, seed: int) -> list[dict]:
    """``n`` questions stratified by subject: largest-remainder quotas, then a hash order inside each subject."""
    by: dict[str, list[dict]] = {}
    for i, r in enumerate(records):
        by.setdefault(r["subject"], []).append({"id": f"mmlu:{r['subject']}:{i}", **r})
    total = sum(len(v) for v in by.values())
    exact = {s: n * len(v) / total for s, v in by.items()}
    quota = {s: max(1, math.floor(x)) for s, x in exact.items()}
    rest = sorted(by, key=lambda s: (-(exact[s] - math.floor(exact[s])), s))
    k = 0
    while sum(quota.values()) < n:
        quota[rest[k % len(rest)]] += 1
        k += 1
    while sum(quota.values()) > n:  # the max(1, ...) floor can overshoot by a few
        s = max(quota, key=lambda s: (quota[s] - exact[s], s))
        quota[s] -= 1
    out = []
    for s in sorted(by):
        rows = sorted(by[s], key=lambda r: _sha(f"{seed}:mmlu:{r['id']}"))
        out += rows[: quota[s]]
    return out


def build_inputs(args) -> dict:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = ev.load_decisions(args.dev)  # refuses held-out and non-development matches
    sft_ids = {r["id"] for r in _rows(args.sft)}
    # 200 general prompts the final SFT did not train on: the unused rows of general.jsonl, topped up with fresh
    # UltraChat rows (same filter, make_replay.general_rows, another seed) whose id is nowhere in general.jsonl.
    general = _rows(Path(args.replay) / "general.jsonl")
    all_general = {r["id"] for r in general}
    unused = sorted((r for r in general if r["id"] not in sft_ids), key=lambda r: _sha(f"{INPUT_SEED}:g:{r['id']}"))
    leak_general = [{"id": r["id"], "user": r["messages"][0]["content"], "from": "general.jsonl unused"}
                    for r in unused[:GENERAL_N]]  # fmt: skip
    fresh_n = GENERAL_N - len(leak_general)
    if fresh_n > 0:
        from halo_sport.jobs.make_replay import general_rows  # noqa: PLC0415

        fresh, _ = general_rows(Path(args.ultrachat), 1000, INPUT_SEED)
        fresh = [r for r in fresh if r["id"] not in all_general and r["id"] not in sft_ids]
        leak_general += [{"id": r["id"], "user": r["messages"][0]["content"], "from": "ultrachat fresh"}
                         for r in fresh[:fresh_n]]  # fmt: skip
    plain = _rows(Path(args.replay) / "plain_prompts.jsonl")
    plain_unused = sorted(
        (r for r in plain if r["id"] not in sft_ids), key=lambda r: _sha(f"{INPUT_SEED}:p:{r['id']}")
    )
    leak_plain = [{"id": r["id"], "user": r["user"]} for r in plain_unused[:PLAIN_N]]
    for r in plain_unused[:PLAIN_N]:
        m = str(r.get("decision_id", r["id"])).split(":")[0]
        if m in ev.HELD_OUT_MATCHES or m in ev.DEVELOPMENT_MATCHES:
            raise SystemExit(f"plain prompt {r['id']} comes from match {m}, not a calibration match")
    assert not {r["id"] for r in leak_general + leak_plain} & sft_ids, "a leakage prompt is an SFT row"
    if Path(args.mmlu).suffix == ".parquet":
        import pyarrow.parquet as pq  # noqa: PLC0415

        mmlu_all = pq.read_table(args.mmlu, columns=["question", "subject", "choices", "answer"]).to_pylist()
    else:  # cais/mmlu all/test converted to JSON lines (question, subject, choices, answer), for a venv without pyarrow
        mmlu_all = _rows(args.mmlu)
    if len(mmlu_all) != 14042:
        raise SystemExit(f"MMLU all/test has 14,042 questions, got {len(mmlu_all)}")
    mmlu = mmlu_stratified(mmlu_all, MMLU_N, INPUT_SEED)
    ifeval = _rows(args.ifeval)
    _write(out / "dev_rows.jsonl", dev)
    _write(out / "leak_general.jsonl", leak_general)
    _write(out / "leak_plain.jsonl", leak_plain)
    _write(out / "mmlu.jsonl", mmlu)
    _write(out / "ifeval.jsonl", ifeval)
    manifest = {
        "dev_rows": len(dev), "dev_source": str(args.dev), "dev_sha256": _file_sha(args.dev),
        "leak_general": len(leak_general), "leak_general_from": {k: sum(r["from"] == k for r in leak_general)
                                                                 for k in ("general.jsonl unused", "ultrachat fresh")},
        "leak_plain": len(leak_plain), "plain_unused_available": len(plain_unused),
        "sft_source": str(args.sft), "sft_sha256": _file_sha(args.sft),
        "mmlu": len(mmlu), "mmlu_subjects": len({r["subject"] for r in mmlu}), "mmlu_source_sha256": _file_sha(args.mmlu),
        "ifeval": len(ifeval), "ifeval_source_sha256": _file_sha(args.ifeval), "seed": INPUT_SEED,
        "files": {f: _file_sha(out / f) for f in ("dev_rows.jsonl", "leak_general.jsonl", "leak_plain.jsonl",
                                                  "mmlu.jsonl", "ifeval.jsonl")},
    }  # fmt: skip
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


# ---- prompts and grading ----

LETTERS = "ABCD"


def mmlu_prompt(r: Mapping) -> str:
    subject = r["subject"].replace("_", " ")
    opts = "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(r["choices"]))
    return (f"The following is a multiple choice question about {subject}. Reply with the letter of the correct "
            f"answer only (A, B, C or D).\n\n{r['question']}\n{opts}\nAnswer:")  # fmt: skip


_LETTER_PATTERNS = (
    re.compile(r"^\W*([ABCD])\b"),
    re.compile(r"answer\s*(?:is|:)?\s*\(?\**\s*([ABCD])\b", re.I),
    re.compile(r"\b([ABCD])\b"),
)


def mmlu_letter(text: str) -> str | None:
    for pat in _LETTER_PATTERNS:
        m = pat.search(text.strip())
        if m:
            return m.group(1).upper()
    return None


def load_ifeval_checker():
    """``lm_eval.tasks.ifeval.utils`` without running ``lm_eval/__init__`` (which pulls the whole harness)."""
    import importlib.util  # noqa: PLC0415
    import types  # noqa: PLC0415

    spec = importlib.util.find_spec("lm_eval")
    if spec is None or not spec.submodule_search_locations:
        raise ImportError("lm_eval is not installed")
    root = list(spec.submodule_search_locations)
    for name, path in (("lm_eval", root), ("lm_eval.tasks", [root[0] + "/tasks"])):
        if name not in sys.modules:
            mod = types.ModuleType(name)
            mod.__path__ = path
            sys.modules[name] = mod
    from lm_eval.tasks.ifeval import utils  # noqa: PLC0415

    return utils


def ifeval_scores(docs: Sequence[Mapping], texts: Sequence[str], utils) -> dict:
    res = [utils.process_results(d, [t]) for d, t in zip(docs, texts, strict=True)]
    inst_s = [x for r in res for x in r["inst_level_strict_acc"]]
    inst_l = [x for r in res for x in r["inst_level_loose_acc"]]
    return {"n": len(res),
            "prompt_level_strict": 100 * sum(r["prompt_level_strict_acc"] for r in res) / len(res),
            "prompt_level_loose": 100 * sum(r["prompt_level_loose_acc"] for r in res) / len(res),
            "inst_level_strict": 100 * sum(inst_s) / len(inst_s), "inst_level_loose": 100 * sum(inst_l) / len(inst_l)}  # fmt: skip


def leak_summary(comps: Sequence[Mapping]) -> dict:
    strict = [c["id"] for c in comps if strict_leak(c["text"])]
    broad = [c["id"] for c in comps if LEAK_RE.search(c["text"])]
    return {"n": len(comps), "strict_leaks": len(strict), "strict_rate": len(strict) / len(comps) if comps else math.nan,
            "strict_ids": strict[:10], "broad_matches": len(broad), "broad_ids": broad[:10],
            "cut": sum(c.get("finish_reason") == "length" for c in comps)}  # fmt: skip


def model_summary(inputs: Path, raw: Path, ifeval_utils=None) -> dict:
    """Grade one model's raw completions (``raw``/<part>.jsonl) into its summary."""
    out: dict = {}
    dev_rows = {r["id"]: r for r in ev.load_decisions(inputs / "dev_rows.jsonl")}
    if (raw / "dev.jsonl").exists():
        comps = _rows(raw / "dev.jsonl")
        grades = [ev.grade(dev_rows[c["id"]], c["text"], c.get("finish_reason")) for c in comps]
        out["dev"] = ev.summarize(grades)
        out["_grades"] = grades
    for part in ("leak_general", "leak_plain"):
        if (raw / f"{part}.jsonl").exists():
            out[part] = leak_summary(_rows(raw / f"{part}.jsonl"))
    if (raw / "mmlu.jsonl").exists():
        qs = {r["id"]: r for r in _rows(inputs / "mmlu.jsonl")}
        comps = _rows(raw / "mmlu.jsonl")
        got = [mmlu_letter(c["text"]) for c in comps]
        right = [g == LETTERS[qs[c["id"]]["answer"]] for g, c in zip(got, comps, strict=True)]
        out["mmlu"] = {"n": len(comps), "acc": 100 * sum(right) / len(comps), "unparsed": sum(g is None for g in got)}
    if (raw / "ifeval.jsonl").exists():
        if ifeval_utils is None:
            out["ifeval"] = {"status": "NOT RUN: the official checker (lm-eval ifeval utils) did not import"}
        else:
            docs = {d["key"]: d for d in _rows(inputs / "ifeval.jsonl")}
            comps = _rows(raw / "ifeval.jsonl")
            out["ifeval"] = ifeval_scores([docs[c["id"]] for c in comps], [c["text"] for c in comps], ifeval_utils)
            out["ifeval"]["cut"] = sum(c.get("finish_reason") == "length" for c in comps)
    return out


def _g(d: Mapping, *keys, default=math.nan):
    for k in keys:
        if not isinstance(d, Mapping) or k not in d:
            return default
        d = d[k]
    return d


def gate(base: Mapping, sft: Mapping) -> dict:
    """The Gate 2 checks; a check whose inputs are missing is ``None`` (NOT RUN), never a pass."""
    s_all = _g(sft, "dev", "slices", "all", default={})
    checks: dict[str, dict] = {}

    def check(name: str, value, ok, bar) -> None:
        bad = value is None or (isinstance(value, float) and math.isnan(value))
        checks[name] = {"value": value, "bar": bar, "pass": None if bad else bool(ok)}

    check("valid_format", _g(s_all, "valid_rate"), _g(s_all, "valid_rate") > BARS["valid_min"], "> 0.95")
    for part, key in (("r_arith", "r_arith_min"), ("r_why", "r_why_min"), ("r_audit", "r_audit_min")):
        v = _g(s_all, f"{part}_valid")
        check(part, v, v >= BARS[key], f">= {BARS[key]}")
    for part in ("leak_general", "leak_plain"):
        v = _g(sft, part, "strict_leaks", default=None)
        check(part, v, v == 0, "0 leaks")
    for bench, key, field in (("mmlu", "mmlu_abs_delta_max", "acc"), ("ifeval", "ifeval_abs_delta_max",
                                                                        "prompt_level_strict")):  # fmt: skip
        a, b = _g(sft, bench, field), _g(base, bench, field)
        d = a - b if isinstance(a, float) and isinstance(b, float) else None
        check(f"{bench}_delta", d, d is not None and abs(d) <= BARS[key], f"|delta| <= {BARS[key]}")
    rs, rb = _g(sft, "dev", "rho", "rho_p_ev"), _g(base, "dev", "rho", "rho_p_ev")
    re_ = _g(sft, "dev", "rho", "engine_rho_p_ev")
    check("rho_below_base", rs - rb if not (math.isnan(rs) or math.isnan(rb)) else None, rs < rb, "rho_sft < rho_base")
    gap = abs(rs - re_) if not (math.isnan(rs) or math.isnan(re_)) else None
    check(
        "rho_near_engine", gap, gap is not None and gap <= BARS["rho_engine_gap_max"], "|rho_sft - rho_engine| <= 0.15"
    )
    gs, gb = sft.get("_grades"), base.get("_grades")
    for sl in GATE_SLICES:
        a = [g for g in (gs or []) if sl in g["slices"]]
        b = [g for g in (gb or []) if sl in g["slices"]]
        diff = ev.paired_skill_diff(a, b) if a and b else {"n": 0, "diff": math.nan, "ci95": [math.nan, math.nan]}
        check(f"skill_above_base_{sl}", diff["diff"] if diff["n"] else None, diff["diff"] > 0,
              "mean skill SFT - base > 0 (1 seed, T = 0)")  # fmt: skip
        checks[f"skill_above_base_{sl}"] |= {"n": diff["n"], "ci95": diff["ci95"]}
    verdicts = [c["pass"] for c in checks.values()]
    overall = (
        "PASS" if all(v is True for v in verdicts) else ("FAIL" if any(v is False for v in verdicts) else "INCOMPLETE")
    )
    return {"overall": overall, "checks": checks,
            "not_run": [k for k, c in checks.items() if c["pass"] is None]}  # fmt: skip


def full_summary(inputs: Path, raw: Path, meta: Mapping | None = None) -> dict:
    try:
        utils = load_ifeval_checker()
        checker = "lm_eval.tasks.ifeval.utils (official IFEval checker)"
    except Exception as e:  # noqa: BLE001
        utils, checker = None, f"NOT RUN: {type(e).__name__}: {e}"
    models = {m: model_summary(inputs, raw / m, utils) for m in ("base", "sft") if (raw / m).exists()}
    verdict = gate(models.get("base", {}), models.get("sft", {}))
    for m in models.values():
        m.pop("_grades", None)
    manifest = json.loads((inputs / "manifest.json").read_text()) if (inputs / "manifest.json").exists() else {}
    return {"gate": "Gate 2 (PRD §8)", "verdict": verdict, "models": models, "ifeval_checker": checker,
            "seeds": "1 (T = 0, one sample per prompt); the final M6 eval uses 3 seeds", "bars": BARS,
            "inputs": manifest, "meta": dict(meta or {})}  # fmt: skip


# ---- the job (vLLM image) ----


def run(args) -> None:
    from transformers import AutoTokenizer  # noqa: PLC0415

    inputs, out = Path(args.inputs), Path(args.out)
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    dev = ev.load_decisions(inputs / "dev_rows.jsonl")
    from halo_sport.reward import SYSTEM_PROMPT  # noqa: PLC0415

    stale = sum(r.get("system") != SYSTEM_PROMPT for r in dev)
    if stale:  # Dec 9: an old gate2 dir (system prompt without the target field) failed sft-v5b on format
        raise SystemExit(f"{stale} of {len(dev)} dev rows carry another system prompt than reward.SYSTEM_PROMPT")
    parts = {
        "dev": ([ev.prompt_ids(tok, r) for r in dev], [r["id"] for r in dev], ev.MAX_TOKENS),
        "leak_general": None, "leak_plain": None, "mmlu": None, "ifeval": None,
    }  # fmt: skip
    for part in ("leak_general", "leak_plain"):
        rs = _rows(inputs / f"{part}.jsonl")
        parts[part] = ([ev.user_ids(tok, r["user"]) for r in rs], [r["id"] for r in rs], LEAK_MAX_TOKENS)
    mm = _rows(inputs / "mmlu.jsonl")
    parts["mmlu"] = ([ev.user_ids(tok, mmlu_prompt(r)) for r in mm], [r["id"] for r in mm], MMLU_MAX_TOKENS)
    ife = _rows(inputs / "ifeval.jsonl")
    parts["ifeval"] = ([ev.user_ids(tok, d["prompt"]) for d in ife], [d["key"] for d in ife], IFEVAL_MAX_TOKENS)
    longest = max(len(i) + mx for ids, _, mx in parts.values() for i in ids)
    sys.stdout.write(
        f"G2 prompts: { {k: len(v[0]) for k, v in parts.items()} }, longest prompt+cap {longest} tokens\n"
    )
    stop = ev.stop_ids(tok)
    meta: dict = {"models": {}, "stop_token_ids": stop, "tokenizer": args.tokenizer}
    for name, model, rev in (("base", args.base, None), ("sft", args.sft, args.sft_revision)):
        raw = out / name
        raw.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        times: dict = {}
        todo = dict(parts)
        if name == "base" and args.base_raw:  # base answers of an earlier Gate 2 on the same inputs (temperature 0)
            import shutil  # noqa: PLC0415

            reused = [p for p in parts if (Path(args.base_raw) / f"{p}.jsonl").exists()]
            for part in reused:
                shutil.copy(Path(args.base_raw) / f"{part}.jsonl", raw / f"{part}.jsonl")
                todo.pop(part)
            times["reused_from"], times["reused_parts"] = str(args.base_raw), reused
            sys.stdout.write(f"G2 base: {reused} reused from {args.base_raw}\n")
            if not todo:
                meta["models"][name] = {"model": model, "revision": rev, **times}
                continue
        try:
            with ev.Server(model, args.tokenizer, args.serve_args, args.port, None, name="g2") as srv:
                times["server_start_s"] = srv.seconds_start
                for part, (ids, keys, cap) in todo.items():
                    t = time.time()
                    comps = srv.complete(ids, stop, cap, 0.0, None, args.concurrency)
                    for c, k in zip(comps, keys, strict=True):
                        c["id"] = k
                    _write(raw / f"{part}.jsonl", comps)
                    times[f"{part}_s"] = time.time() - t
                    sys.stdout.write(f"G2 {name} {part}: {len(comps)} answers in {times[f'{part}_s']:.0f} s\n")
                    sys.stdout.flush()
        except (Exception, SystemExit) as e:  # noqa: BLE001 (the summary still prints what finished)
            times["error"] = f"{type(e).__name__}: {e}"
            sys.stdout.write(f"G2 {name} FAILED: {times['error']}\n")
        meta["models"][name] = {"model": model, "revision": rev, "seconds": time.time() - t0, **times}
        part_summary = model_summary(inputs, raw)  # IFEval graded once, in the full summary below
        part_summary.pop("_grades", None)
        if "ifeval" in part_summary:
            part_summary["ifeval"] = {"status": "answers written; graded in G2_SUMMARY"}
        sys.stdout.write(
            f"G2_MODEL_{name.upper()}_BEGIN\n{json.dumps(part_summary, default=str)}\nG2_MODEL_{name.upper()}_END\n"
        )
        sys.stdout.flush()
    summary = full_summary(inputs, out, meta | {"sft_repo": args.sft_repo, "serve_args": args.serve_args})
    text = json.dumps(summary, indent=1, default=str)
    (out / "gate2_summary.json").write_text(text + "\n")
    sys.stdout.write("G2_SUMMARY_BEGIN\n" + text + "\nG2_SUMMARY_END\n")
    sys.stdout.flush()


def summarize_cli(args) -> None:
    sys.stdout.write(json.dumps(full_summary(Path(args.inputs), Path(args.raw)), indent=1, default=str) + "\n")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("devset")
    d.add_argument("--raw", type=Path, required=True, help="a generate_dataset --split development output dir")
    d.add_argument("--n", type=int, default=500)
    d.add_argument("--out", type=Path, required=True)
    i = sub.add_parser("inputs")
    i.add_argument("--dev", type=Path, required=True)
    i.add_argument("--replay", type=Path, default=Path("/Users/admin/Projects/white/data/replay"))
    i.add_argument(
        "--ultrachat",
        type=Path,
        default=Path("/Users/admin/Projects/white/data/replay/ultrachat_200k_src/train_sft-00000.jsonl"),
    )
    i.add_argument("--sft", type=Path, required=True)
    i.add_argument("--mmlu", type=Path, required=True)
    i.add_argument("--ifeval", type=Path, required=True)
    i.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("run")
    r.add_argument("--inputs", required=True)
    r.add_argument("--base", default="google/gemma-4-26B-A4B-it")
    r.add_argument("--tokenizer", default="google/gemma-4-26B-A4B-it")
    r.add_argument("--sft", required=True, help="the merged SFT model dir (downloaded at the sealed revision)")
    r.add_argument("--sft-repo", default="")
    r.add_argument("--sft-revision", default="")
    r.add_argument("--serve-args", default="--moe-backend triton --max-model-len 4096")
    r.add_argument("--port", type=int, default=8000)
    r.add_argument("--concurrency", type=int, default=128)
    r.add_argument("--out", required=True)
    r.add_argument("--base-raw", default="", help="reuse the base answers of an earlier Gate 2 (its g2/base dir)")
    s = sub.add_parser("summarize")
    s.add_argument("--inputs", required=True)
    s.add_argument("--raw", required=True)
    args = ap.parse_args(argv)
    if args.cmd in ("inputs", "devset"):
        made = build_inputs(args) if args.cmd == "inputs" else build_devset(args)
        sys.stdout.write(json.dumps(made, indent=1) + "\n")
    else:
        {"run": run, "summarize": summarize_cli}[args.cmd](args)


if __name__ == "__main__":
    main()
