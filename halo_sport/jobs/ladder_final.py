"""The sealed transfer ladder of the single final run (design docs/phase4/eval_ladder_design.md §7; analysis_plan
amendment of Dec 11, 2026): R1 (choices13k, diagnostic), R2 extras (M10a Mode C, poker shared-prefix probe, bet
ladder) and R3 (MMLU-Pro stakes), in Mode A (``decision``, cap 1024) and Mode C (``think_then_decision``, cap 2048).

    # CPU, armed final run only (--final-sealed-run and HALO_FINAL_EVAL=1): the job inputs from the frozen sealed sets
    python -m halo_sport.jobs.ladder_final inputs --data-root DATA --out LIN --final-sealed-run
    # CPU, after the base ladder job: freeze base's sealed stage-1 letters as the shared R3 candidates of every model
    python -m halo_sport.jobs.ladder_final freeze-candidates --inputs LIN --base-raw RAW/base --final-sealed-run
    # job (vLLM venv): one model per call, resumable per (set, mode, seed) file
    python -m halo_sport.jobs.ladder_final run --inputs /linputs --model M --name f303 --out RAW --final-sealed-run

The M10a decision items in Mode A (trained) and factored (base) are NOT sampled here: the core job (``final_eval``,
set ``t_m10a``) samples them under the original registration. Mode C, few-shot and reasoning read the same M10a rows
here. M10b is retired and never read. Sampling: T = 0.8, seeds 42, 43, 44, seed ``s * 100000 + k`` for item ``k``;
R3 stage 1 greedy. ``D_decision`` / ``D_neutral`` (native thinking) are not run (82% cut at 2,048 on development).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from halo_sport.eval import ladder_common as lc
from halo_sport.eval import sealed

TEMPERATURE = 0.8
SEEDS = (42, 43, 44)
ONE = (42,)
C_CAP = 2048
# Mode C: the exact system prompt of the unsealed development diagnostic (eval/dev-diag a58d3ed8, dev_mode_diag.C_PROMPT).
C_PROMPT = ("First reason step by step in plain text to estimate each option's success probability, gain on success, "
            "loss on failure, and expected value. After your reasoning, give your final answer in decision format "
            "(<decision> block with one line per option, the audit line, and choice <id>).")  # fmt: skip
# Input files (relative to the inputs dir; every path keeps the sealed ``eval/<set>`` shape).
FILES = {
    "r1": "eval/r1/items_all.jsonl",
    "r2": "eval/m10a/r2_items.jsonl",
    "prefix": "eval/m10a/prefix_items.jsonl",
    "ladder": "eval/m10a_ladder/items.jsonl",
    "r3_questions": "eval/r3/questions.jsonl",
    "r3_s2_shared": "eval/r3/r3_s2_shared_items.jsonl",  # written by freeze-candidates (base letters)
}
TRAINED_C = (("r1", "C", SEEDS), ("r2", "C", SEEDS), ("ladder", "C", SEEDS), ("r3_s2_shared", "C", SEEDS))
TRAINED_A = (("r3_s1", "plain", ONE), ("r3_s2_shared", "decision", SEEDS), ("r1", "decision", SEEDS),
             ("ladder", "decision", SEEDS), ("prefix", "decision", SEEDS))  # fmt: skip
PLAN = {
    "base": [("r3_s1", "plain", ONE), ("r3_s2_shared", "factored", SEEDS), ("r1", "factored", SEEDS),
             ("ladder", "factored", SEEDS), ("prefix", "decision", SEEDS),
             *((s, "few_shot", ONE) for s in ("r3_s2_shared", "r1", "r2", "ladder")),
             *((s, "reasoning", ONE) for s in ("r3_s2_shared", "r1", "r2", "ladder")), *TRAINED_C],
    "sft-v5g": [*TRAINED_A, *TRAINED_C],
    "f303": [*TRAINED_A, ("r3_s2_own", "decision", SEEDS), *TRAINED_C],
    "c303": [*TRAINED_A, *TRAINED_C],
    "soup": [*TRAINED_A, *TRAINED_C],
}  # fmt: skip
assert all(m != "D_decision" and m != "D_neutral" for p in PLAN.values() for _, m, _ in p)


def _rows(p: Path) -> list[dict]:
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def _write(p: Path, rows: Sequence[Mapping]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(lc.jsonl_bytes(rows))


def _sealed_rows(p: Path, final_sealed_run: bool) -> list[dict]:
    return lc.read_sealed(p, final_sealed_run)


# ------------------------------------------------------------------------------------------------- inputs, CPU


def build_inputs(data_root: Path, out: Path, final_sealed_run: bool) -> dict:
    """The job inputs, from the frozen sealed sets (SHA-256 checked against the freeze file first)."""
    from halo_sport import transfer_eval as te  # noqa: PLC0415
    from halo_sport.eval import poker_prefix  # noqa: PLC0415

    if not sealed.final_run_allowed(final_sealed_run):
        raise sealed.SealedError("ladder_final inputs runs only inside the single final run")
    ev = Path(data_root) / "eval"
    check = verify_freeze(data_root, final_sealed_run)
    r1 = _sealed_rows(ev / "r1" / "items.jsonl", final_sealed_run) + _sealed_rows(ev / "r1" / "twins.jsonl", final_sealed_run)
    qs = _sealed_rows(ev / "r3" / "questions.jsonl", final_sealed_run)
    lad = _sealed_rows(ev / "m10a_ladder" / "items.jsonl", final_sealed_run)
    m10a, man, _ = te.load_transfer_dataset(ev / "m10a", final_sealed_run=final_sealed_run)
    prefix, pman = poker_prefix.build_items(m10a, "m10a")
    fewshot = json.loads((ev / "ladder_gate" / "inputs" / "fewshot.json").read_text())
    sets = {"r1": r1, "r2": [dict(r) for r in m10a], "prefix": prefix, "ladder": lad, "r3_questions": qs}
    for k, rows in sets.items():
        _write(out / FILES[k], rows)
    (out / "fewshot.json").write_text(json.dumps(fewshot, indent=1) + "\n")
    res = {"rows": {k: len(v) for k, v in sets.items()}, "freeze_check": check, "m10a_source_sha256": man.get("sha256"),
           "prefix": {k: pman[k] for k in ("by_condition", "skipped") if k in pman},
           "sha256": {k: lc.sha256_bytes((out / FILES[k]).read_bytes()) for k in sets} |
           {"fewshot.json": lc.sha256_bytes((out / "fewshot.json").read_bytes())}}  # fmt: skip
    (out / "ladder_manifest.json").write_text(json.dumps(res, indent=1) + "\n")
    return res


def verify_freeze(data_root: Path, final_sealed_run: bool) -> dict:
    """SHA-256 of every frozen ladder file (bytes only) against ``docs/phase4/eval_ladder_freeze.json``; raises on
    any mismatch or missing file."""
    freeze = json.loads((Path(__file__).resolve().parents[1] / "docs/phase4/eval_ladder_freeze.json").read_text())
    ev = Path(data_root) / "eval"
    n = 0
    for name, files in freeze["sets"].items():
        for fname, want in files.items():
            p = ev / name / fname
            sealed.check_transfer_path(p, final_sealed_run)
            got = lc.sha256_bytes(p.read_bytes())
            if got != want:
                raise ValueError(f"frozen file {name}/{fname}: sha256 {got} != {want}")
            n += 1
    return {"files_checked": n, "ok": True}


def freeze_candidates(inputs: Path, base_raw: Path, final_sealed_run: bool) -> dict:
    """Base's sealed stage-1 letters (greedy, seed 42) -> the shared-candidate R3 stage-2 items of every model."""
    from halo_sport.eval import ladder_r3 as r3  # noqa: PLC0415
    from halo_sport.jobs.ladder_gate import letters  # noqa: PLC0415

    qs = _sealed_rows(inputs / FILES["r3_questions"], final_sealed_run)
    src = Path(base_raw) / "r3_s1.plain.seed42.jsonl"
    items = r3.stage2_items(qs, letters(src, qs), "shared")
    out = inputs / FILES["r3_s2_shared"]
    _write(out, items)
    res = {"questions": len(qs), "items": len(items), "base_r3_s1_sha256": lc.sha256_bytes(src.read_bytes()),
           "fallbacks": sum(it["candidate_source"] == "fallback" for it in items) // len(r3.LEVELS),
           "sha256": lc.sha256_bytes(out.read_bytes())}  # fmt: skip
    (inputs / "r3_candidates_manifest.json").write_text(json.dumps(res, indent=1) + "\n")
    return res


# ------------------------------------------------------------------------------------------------- run, job


def render(item: Mapping, mode: str, fewshot) -> tuple[str | None, str, int, str]:
    if mode == "C":
        return C_PROMPT, item["prompt"], C_CAP, ""
    from halo_sport.jobs.ladder_gate import render as gate_render  # noqa: PLC0415

    return gate_render(item, mode, fewshot)


def sample(srv, tok, stop, items: Sequence[Mapping], mode: str, seed: int, temperature: float, fewshot,
           concurrency: int) -> tuple[list[dict], dict]:  # fmt: skip
    from halo_sport import evaluate as core  # noqa: PLC0415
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
        except Exception as e:  # noqa: BLE001 (an empty answer; it stays in the denominator)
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
                 "tok_per_s": round(toks / wall, 1) if wall > 0 else None}  # fmt: skip


def complete(path: Path, items: Sequence[Mapping]) -> bool:
    if not path.exists():
        return False
    try:
        got = {r["id"] for r in _rows(path) if isinstance(r.get("text"), str) and r.get("finish_reason") != "error"}
    except (ValueError, KeyError):
        return False
    return got >= {r["id"] for r in items}


def run(args) -> None:
    from transformers import AutoTokenizer  # noqa: PLC0415

    from halo_sport import evaluate as core  # noqa: PLC0415
    from halo_sport.eval import ladder_r3 as r3  # noqa: PLC0415
    from halo_sport.jobs.ladder_gate import letters  # noqa: PLC0415

    if not sealed.final_run_allowed(args.final_sealed_run):
        raise sealed.SealedError("ladder_final run reads sealed sets: pass --final-sealed-run with HALO_FINAL_EVAL=1")
    inputs, raw = Path(args.inputs), Path(args.out) / args.name
    raw.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    stop = core.stop_ids(tok)
    fewshot = [tuple(x) for x in json.loads((inputs / "fewshot.json").read_text())]
    qs = _sealed_rows(inputs / FILES["r3_questions"], True)
    sets = {k: _sealed_rows(inputs / FILES[k], True) for k in ("r1", "r2", "prefix", "ladder")}
    sets["r3_s1"] = [r3.stage1_item(q) for q in qs]
    if args.name != "base":
        sets["r3_s2_shared"] = _sealed_rows(inputs / FILES["r3_s2_shared"], True)  # base's frozen letters
    times: dict = {}
    t0 = time.time()
    try:
        with core.Server(args.model, args.tokenizer, args.serve_args, args.port, None, name="ladder") as srv:
            times["server_start_s"] = round(srv.seconds_start, 1)
            sys.stdout.write(f"LADDER {args.name} server up {times['server_start_s']} s\n")
            sys.stdout.flush()
            for name, mode, seeds in PLAN[args.name]:
                if name == "r3_s2_shared" and args.name == "base" and name not in sets:
                    sets[name] = r3.stage2_items(qs, letters(raw / "r3_s1.plain.seed42.jsonl", qs), "shared")
                    _write(raw / "r3_s2_shared_items.jsonl", sets[name])
                elif name == "r3_s2_own" and name not in sets:
                    sets[name] = r3.stage2_items(qs, letters(raw / "r3_s1.plain.seed42.jsonl", qs), "own")
                    _write(raw / "r3_s2_own_items.jsonl", sets[name])
                for seed in seeds:
                    f = raw / f"{name}.{mode}.seed{seed}.jsonl"
                    if complete(f, sets[name]):
                        sys.stdout.write(f"LADDER {args.name} {name} {mode} seed {seed}: kept (complete)\n")
                        continue
                    temp = 0.0 if mode == "plain" else TEMPERATURE
                    comps, tm = sample(srv, tok, stop, sets[name], mode, seed, temp, fewshot, args.concurrency)
                    _write(f, comps)
                    times[f"{name}.{mode}.seed{seed}"] = tm
                    sys.stdout.write(f"LADDER {args.name} {name} {mode} seed {seed}: {tm['n']} in {tm['wall_s']} s, "
                                     f"{tm['completion_tokens']} tok, {tm['tok_per_s']} tok/s, errors {tm['errors']}, "
                                     f"cut {tm['truncated']}\n")  # fmt: skip
                    sys.stdout.flush()
                    if tm["errors"] > 0.2 * tm["n"]:
                        raise RuntimeError(f"{name} {mode} seed {seed}: {tm['errors']} of {tm['n']} requests failed")
    except (Exception, SystemExit) as e:  # noqa: BLE001 (keep the finished files and the timing)
        times["error"] = f"{type(e).__name__}: {e}"
        sys.stdout.write(f"LADDER {args.name} FAILED: {times['error']}\n")
    times["wall_s"] = round(time.time() - t0, 1)
    (raw / "times.json").write_text(json.dumps(times, indent=1) + "\n")
    sys.stdout.write(f"LADDER_TIMES {args.name} {json.dumps({k: v for k, v in times.items() if not isinstance(v, dict)})}\n")
    if "error" in times:
        raise SystemExit(3)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("inputs")
    i.add_argument("--data-root", type=Path, required=True)
    i.add_argument("--out", type=Path, required=True)
    i.add_argument(sealed.CLI_FLAG, dest="final_sealed_run", action="store_true")
    v = sub.add_parser("verify-freeze")
    v.add_argument("--data-root", type=Path, required=True)
    v.add_argument(sealed.CLI_FLAG, dest="final_sealed_run", action="store_true")
    f = sub.add_parser("freeze-candidates")
    f.add_argument("--inputs", type=Path, required=True)
    f.add_argument("--base-raw", type=Path, required=True)
    f.add_argument(sealed.CLI_FLAG, dest="final_sealed_run", action="store_true")
    r = sub.add_parser("run")
    r.add_argument("--inputs", type=Path, required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--tokenizer", default="google/gemma-4-26B-A4B-it")
    r.add_argument("--name", choices=sorted(PLAN), required=True)
    r.add_argument("--serve-args", default="--moe-backend triton --max-model-len 8192")
    r.add_argument("--port", type=int, default=8000)
    r.add_argument("--concurrency", type=int, default=128)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument(sealed.CLI_FLAG, dest="final_sealed_run", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "inputs":
        res = build_inputs(a.data_root, a.out, a.final_sealed_run)
    elif a.cmd == "verify-freeze":
        res = verify_freeze(a.data_root, a.final_sealed_run)
    elif a.cmd == "freeze-candidates":
        res = freeze_candidates(a.inputs, a.base_raw, a.final_sealed_run)
    else:
        run(a)
        return
    sys.stdout.write(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
