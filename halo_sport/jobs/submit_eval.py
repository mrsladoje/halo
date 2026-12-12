"""Submission evaluation (finetune.eval_command): ONE command that scores any model in the stock Halo image.

    python -m halo_sport.jobs.submit_eval --model google/gemma-4-26B-A4B-it --out /tmp/halo_eval/base
    python -m halo_sport.jobs.submit_eval --model mrsladoje/halo-sport-gemma4-ev-grpo --out /tmp/halo_eval/ev-grpo

It installs nothing. The stock image (public.ecr.aws/whitecircle/halo:hopper-1.3.0) has torch, transformers, peft and
datasets but no vLLM, so sampling uses batched ``transformers.generate`` in bf16 on one GPU. If ``vllm`` is already
importable, it is used instead (``--backend auto``); nothing is ever installed. No external logging is used.

- ``--model``: a Hub repo ID or a local directory. A full checkpoint loads as it is. A PEFT adapter (``adapter_config.json``
  at its root) is merged on its ``base_model_name_or_path``. ``--adapter`` (repeatable, ``repo[@revision][:subfolder]``)
  merges more adapters on top, in order, for a multi-hop chain.
- ``--mode auto``: ``factored`` (the base model's prompt, PRD §5.2 item 8) for the base model, ``decision`` (our system
  prompt and answer contract) for every trained model.
- ``--eval-data``: a Hub dataset repo or a local directory with the item files (``m1.jsonl``, ``m1_layout.jsonl``,
  ``m1_plain.jsonl``, ``m2.jsonl``, ``general/items.jsonl``). Judges' fresh items in the same format go here.
  ``--fresh-seed`` draws a fresh random subset of ``--limit`` items per set.
- ``--sportd-items``: M3 and M4 (SportD) are built from StatsBomb data, which may not be redistributed, so the public
  eval dataset does not hold them. Build them locally (``python -m halo_sport.eval.sportd build --repo SPORTD
  --statsbomb SB --out DIR``) and pass ``--sportd-items DIR``. Without them, M3 and M4 are reported as SKIPPED.
- Sampling: seeds 42, 43, 44 at T = 0.8 for the decision sets; M6 (``general``) once at T = 0 (copied to every seed).
- Scores: M1 (headline: mean option skill over seeds), M1 layout and plain-words controls, M2 (real-pass Brier), M3
  (SportD skill), M4 (SportD rho(p, EV)), M6 (MMLU, GSM8K, leakage; IFEval only when ``lm_eval`` is installed: it is
  not in the stock image, so IFEval is reported as SKIPPED and never crashes the run).
- Output (``--out``, keep it outside the repository): ``raw/<set>.seed<k>.jsonl`` completions, ``summary.json``, and
  ``headline.json`` (the numbers the manifest reports).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

os.environ.setdefault("WANDB_DISABLED", "true")
os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

BASE = "google/gemma-4-26B-A4B-it"
EVAL_DATA = "mrsladoje/halo-sport-eval"
SEEDS = (42, 43, 44)
TEMPERATURE = 0.8
GREEDY_SETS = frozenset({"general"})
SET_FILES = {
    "m1": "m1.jsonl",
    "m1_layout": "m1_layout.jsonl",
    "m1_plain": "m1_plain.jsonl",
    "m2": "m2.jsonl",
    "m3": "sportd/m3.jsonl",
    "m4": "sportd/m4.jsonl",
    "general": "general/items.jsonl",
}
DEFAULT_SETS = tuple(SET_FILES)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def write_jsonl(path: Path, rows: Sequence[Mapping]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def log(msg: str) -> None:
    sys.stdout.write(f"[submit_eval {time.strftime('%H:%M:%S')}] {msg}\n")
    sys.stdout.flush()


# --------------------------------------------------------------------------------------------------------------- data


def resolve_eval_data(spec: str, revision: str | None) -> Path:
    if Path(spec).is_dir():
        return Path(spec)
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    return Path(snapshot_download(spec, repo_type="dataset", revision=revision,
                                  allow_patterns=[*SET_FILES.values(), "*.json", "README.md"]))  # fmt: skip


def has_ifeval_checker() -> bool:
    try:
        from lm_eval.tasks.ifeval import utils  # noqa: F401, PLC0415
    except Exception:  # noqa: BLE001 (absent or broken: IFEval is skipped, never fatal)
        return False
    return True


def load_sets(root: Path, names: Sequence[str], limit: int | None, fresh_seed: int | None,
              sportd_items: Path | None = None) -> tuple[dict, dict]:
    """The item sets (the stock image has no IFEval checker: IFEval items are dropped and reported as skipped)."""
    sets, notes = {}, {}
    ifeval_ok = has_ifeval_checker()
    for name in names:
        path = root / SET_FILES[name]
        if name in ("m3", "m4") and sportd_items is not None:
            path = sportd_items / f"{name}.jsonl"  # the `sportd build --out DIR` layout
        if not path.exists():
            notes[name] = (f"SKIPPED: {SET_FILES[name]} not in the eval data (SportD/StatsBomb items are not "
                           "redistributed; build them with `python -m halo_sport.eval.sportd build` and pass "
                           "--sportd-items DIR)" if name in ("m3", "m4") else
                           f"SKIPPED: {SET_FILES[name]} not in the eval data")
            continue
        rows = read_jsonl(path)
        if name == "general" and not ifeval_ok:
            n = sum(r.get("set") == "ifeval" for r in rows)
            rows = [r for r in rows if r.get("set") != "ifeval"]
            notes["ifeval"] = f"SKIPPED: lm_eval (the official IFEval checker) is not installed; {n} items not run"
        if limit:  # per set; for M6 per sub-set (mmlu, gsm8k, leak_general, ...), so a smoke run covers each one
            groups: dict[str, list[dict]] = {}
            for r in rows:
                groups.setdefault(r.get("set", name) if name == "general" else name, []).append(r)
            rows = []
            for g, rs in groups.items():
                if fresh_seed is not None:
                    rows += random.Random(f"{fresh_seed}:{g}").sample(rs, min(limit, len(rs)))
                else:
                    rows += rs[:limit]
        sets[name] = rows
    return sets, notes


# -------------------------------------------------------------------------------------------------------------- model


def parse_adapter(spec: str) -> tuple[str, str | None, str | None]:
    """``repo[@revision][:subfolder]``."""
    repo, sub = (spec.split(":", 1) + [None])[:2] if ":" in spec and not Path(spec).exists() else (spec, None)
    repo, rev = (repo.split("@", 1) + [None])[:2] if "@" in repo else (repo, None)
    return repo, rev, sub


def _local(repo: str, revision: str | None, subfolder: str | None = None) -> Path:
    if Path(repo).is_dir():
        return Path(repo) / (subfolder or "")
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    pats = [f"{subfolder}/*"] if subfolder else None
    return Path(snapshot_download(repo, revision=revision, allow_patterns=pats)) / (subfolder or "")


def is_adapter(repo: str, revision: str | None) -> bool:
    if Path(repo).is_dir():
        return (Path(repo) / "adapter_config.json").exists()
    from huggingface_hub import HfApi  # noqa: PLC0415

    return "adapter_config.json" in HfApi().list_repo_files(repo, revision=revision)


def auto_mode(model: str, adapters: Sequence[str]) -> str:
    return "factored" if model.rstrip("/") == BASE and not adapters else "decision"


def _load_full(path: str, revision: str | None):
    import torch  # noqa: PLC0415
    import transformers as tf  # noqa: PLC0415

    kw = {"dtype": torch.bfloat16, "device_map": "cuda", "attn_implementation": "sdpa", "revision": revision}
    try:
        return tf.AutoModelForCausalLM.from_pretrained(path, **kw)
    except (ValueError, KeyError):
        return tf.AutoModelForImageTextToText.from_pretrained(path, **kw)


def load_hf_model(model: str, revision: str | None, adapters: Sequence[str]):
    """The model in bf16 on the GPU, every adapter merged in order (merge_and_unload)."""
    chain = list(adapters)
    if is_adapter(model, revision):
        chain.insert(0, f"{model}@{revision}" if revision else model)
        cfg = json.loads((_local(model, revision) / "adapter_config.json").read_text())
        model, revision = cfg["base_model_name_or_path"], None
    log(f"loading {model} (revision {revision or 'main'}) in bf16")
    m = _load_full(model, revision)
    if chain:
        from peft import PeftModel  # noqa: PLC0415

        for spec in chain:
            repo, rev, sub = parse_adapter(spec)
            path = _local(repo, rev, sub)
            log(f"merging adapter {spec} ({path})")
            m = PeftModel.from_pretrained(m, str(path)).merge_and_unload()
    m.eval()
    return m


class HFBackend:
    """Batched sampling with ``transformers.generate`` (left padding, length-sorted batches under a token budget).
    Seeds: ``torch.manual_seed(seed + first item index)`` per batch, so a rerun with the same batches is repeatable."""

    def __init__(self, model, tok, batch_tokens: int, max_batch: int):
        self.m, self.tok, self.batch_tokens, self.max_batch = model, tok, batch_tokens, max_batch
        self.pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    def complete(self, prompts: Sequence[list[int]], stop: Sequence[int], max_tokens: int, temperature: float = 0.0,
                 seed: int | None = None, concurrency: int = 0) -> list[dict]:  # fmt: skip
        import torch  # noqa: PLC0415

        order = sorted(range(len(prompts)), key=lambda k: len(prompts[k]))
        out: list[dict | None] = [None] * len(prompts)
        i = 0
        while i < len(order):
            j = i + 1
            while (j < len(order) and j - i < self.max_batch
                   and (j - i + 1) * (len(prompts[order[j]]) + max_tokens) <= self.batch_tokens):  # fmt: skip
                j += 1
            idx = order[i:j]
            width = max(len(prompts[k]) for k in idx)
            ids = torch.full((len(idx), width), self.pad, dtype=torch.long)
            att = torch.zeros((len(idx), width), dtype=torch.long)
            for r, k in enumerate(idx):
                p = prompts[k]
                ids[r, width - len(p):] = torch.tensor(p)
                att[r, width - len(p):] = 1
            if seed is not None:
                torch.manual_seed(seed + idx[0])
            gen = {"do_sample": temperature > 0, "max_new_tokens": max_tokens, "eos_token_id": list(stop),
                   "pad_token_id": self.pad}  # fmt: skip
            if temperature > 0:  # plain sampling at T, as the sealed vLLM run (no top-k / top-p cut)
                gen |= {"temperature": temperature, "top_k": 0, "top_p": 1.0}
            else:
                gen |= {"temperature": None, "top_k": None, "top_p": None}
            with torch.inference_mode():
                seqs = self.m.generate(input_ids=ids.to(self.m.device), attention_mask=att.to(self.m.device), **gen)
            for r, k in enumerate(idx):
                new = seqs[r, width:].tolist()
                cut = next((n for n, t in enumerate(new) if t in stop), None)
                body = new if cut is None else new[:cut]
                body = [t for t in body if t != self.pad] if cut is None else body
                out[k] = {"text": self.tok.decode(body, skip_special_tokens=False),
                          "finish_reason": "stop" if cut is not None else "length"}  # fmt: skip
            i = j
        return out  # type: ignore[return-value]


class VLLMBackend:
    """Offline ``vllm.LLM`` when vLLM is already installed (never installed here); per-request seed ``seed + k``."""

    def __init__(self, path: str, tokenizer: str, max_model_len: int):
        from vllm import LLM  # noqa: PLC0415

        self.llm = LLM(model=path, tokenizer=tokenizer, dtype="bfloat16", max_model_len=max_model_len, seed=0)

    def complete(self, prompts, stop, max_tokens, temperature=0.0, seed=None, concurrency=0) -> list[dict]:
        from vllm import SamplingParams, TokensPrompt  # noqa: PLC0415

        params = [SamplingParams(n=1, temperature=temperature, max_tokens=max_tokens, stop_token_ids=list(stop),
                                 seed=None if seed is None else seed + k) for k in range(len(prompts))]  # fmt: skip
        res = self.llm.generate([TokensPrompt(prompt_token_ids=list(p)) for p in prompts], params, use_tqdm=False)
        return [{"text": r.outputs[0].text, "finish_reason": r.outputs[0].finish_reason} for r in res]


class FakeBackend:
    """No model (CPU pipeline check): the engine's own answer when the item has one, else an empty answer."""

    def __init__(self, items_by_prompt: Mapping):
        self.items_by_prompt = items_by_prompt

    def complete(self, prompts, stop, max_tokens, temperature=0.0, seed=None, concurrency=0) -> list[dict]:
        return [{"text": self.items_by_prompt.get(tuple(p), ""), "finish_reason": "stop"} for p in prompts]


def vllm_available() -> bool:
    try:
        import vllm  # noqa: F401, PLC0415
    except Exception:  # noqa: BLE001
        return False
    return True


# ------------------------------------------------------------------------------------------------------------ scoring


def _guard(name: str, fn, *a, **k):
    import traceback  # noqa: PLC0415

    try:
        return fn(*a, **k)
    except Exception as e:  # noqa: BLE001 (one scorer's failure must not lose the others' numbers)
        return {"NOT_SCORED": f"{name}: {type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]}


def score(sets: Mapping[str, list[dict]], raw: Path, mode: str) -> dict:
    from halo_sport.eval import m1m2, sportd  # noqa: PLC0415

    comps = m1m2.read_completions(raw)
    out: dict = {"mode": mode}
    mm = {k: v for k, v in sets.items() if k in m1m2.SETS}
    if mm:
        out["m1m2"] = _guard("m1m2", m1m2.score_all, mm, comps, mode)
    if "m3" in sets and "m3" in comps:
        out["m3"] = _guard("m3", sportd.score_m3, sets["m3"], comps["m3"], mode)
    if "m4" in sets and "m4" in comps:
        out["m4"] = _guard("m4", sportd.score_m4, sets["m4"], comps["m4"])
    if "general" in sets and "general" in comps:
        from halo_sport.eval import general  # noqa: PLC0415

        flat = [c for cs in comps["general"].values() for c in cs]
        out["m6"] = _guard("m6", general.score, sets["general"], flat)
    return out


def _get(d, *path):
    for p in path:
        if not isinstance(d, Mapping) or p not in d:
            return None
        d = d[p]
    return d


def headline(scores: Mapping) -> dict:
    """The few numbers the manifest reports (None where a set was not run or not scored)."""
    # Each value is [estimate, 95% CI low, 95% CI high] over items (seed means), as in the sealed report.
    return {
        "M1_skill": _get(scores, "m1m2", "m1", "metrics", "skill"),
        "M1_top1": _get(scores, "m1m2", "m1", "metrics", "top1"),
        "M1_valid": _get(scores, "m1m2", "m1", "metrics", "valid"),
        "M1_layout_skill": _get(scores, "m1m2", "m1_layout", "metrics", "skill"),
        "M1_plain_skill": _get(scores, "m1m2", "m1_plain", "metrics", "skill"),
        "M2_brier_p": _get(scores, "m1m2", "m2", "brier_p"),
        "M3_skill": _get(scores, "m3", "all", "skill"),
        "M4_rho_p_ev": _get(scores, "m4", "all", "rho"),
        "M6_mmlu_accuracy": _get(scores, "m6", "sets", "mmlu", "accuracy"),
        "M6_gsm8k_accuracy": _get(scores, "m6", "sets", "gsm8k", "accuracy"),
        "M6_ifeval_prompt_strict": _get(scores, "m6", "sets", "ifeval", "prompt_strict"),
        "M6_leak_share": _get(scores, "m6", "leakage", "share"),
    }


def brief(x):
    if not isinstance(x, Mapping):
        return x
    return {k: brief(v) for k, v in x.items() if k not in ("per_item", "trace", "examples")}


# headline key prefix -> the set (or skip note) it comes from; the first matching prefix wins
HEADLINE_SETS = (("M1_layout", "m1_layout"), ("M1_plain", "m1_plain"), ("M1", "m1"), ("M2", "m2"), ("M3", "m3"),
                 ("M4", "m4"), ("M6_ifeval", "ifeval"), ("M6", "general"))


def report_lines(summary: Mapping) -> list[str]:
    """A short readable table of headline.json: one line per number, SKIPPED with its reason where a set did not run."""
    notes = summary.get("notes", {})
    lines = [f"model {summary['model']} | mode {summary['mode']} | backend {summary['backend']} | "
             f"seeds {','.join(map(str, summary['seeds']))} | items {summary['n_items']}"]  # fmt: skip
    for key, val in summary["headline"].items():
        if isinstance(val, Sequence) and len(val) == 3 and all(isinstance(v, (int, float)) for v in val):
            text = f"{val[0]:+.3f}  [95% CI {val[1]:+.3f}, {val[2]:+.3f}]"
        elif isinstance(val, (int, float)):
            text = f"{val:+.3f}"
        else:
            source = next((s for prefix, s in HEADLINE_SETS if key.startswith(prefix)), "")
            text = notes.get(source) or "not scored"
        lines.append(f"  {key:<24} {text}")
    return lines


# ---------------------------------------------------------------------------------------------------------------- run


def render_ids(tok, item: Mapping, mode: str) -> tuple[list[int], int]:
    from halo_sport import evaluate as core  # noqa: PLC0415
    from halo_sport.eval import prompts  # noqa: PLC0415

    system, user, cap = prompts.render(item, mode)
    msgs = ([{"role": "system", "content": system}] if system is not None else []) + [{"role": "user", "content": user}]
    text = core.render_text(tok, msgs) + item.get("prefill", "")
    return list(tok(text, add_special_tokens=False)["input_ids"]), cap


def sample_set(backend, tok, stop, items, mode: str, seed: int, temperature: float) -> list[dict]:
    rendered = [render_ids(tok, it, mode) for it in items]
    out: list[dict | None] = [None] * len(items)
    for cap in sorted({c for _, c in rendered}):
        idx = [k for k, (_, c) in enumerate(rendered) if c == cap]
        comps = backend.complete([rendered[k][0] for k in idx], stop, cap, temperature, seed * 100_000)
        for k, c in zip(idx, comps, strict=True):
            out[k] = c | {"id": items[k]["id"], "seed": seed, "prompt_tokens": len(rendered[k][0])}
    return out  # type: ignore[return-value]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, help="Hub repo ID or local dir (full checkpoint or PEFT adapter)")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--adapter", action="append", default=[], help="repo[@revision][:subfolder], merged in order")
    ap.add_argument("--tokenizer", default=BASE)
    ap.add_argument("--mode", choices=("auto", "decision", "factored"), default="auto")
    ap.add_argument("--eval-data", default=EVAL_DATA, help="Hub dataset repo or local dir of item files")
    ap.add_argument("--eval-revision", default=None)
    ap.add_argument("--sportd-items", type=Path, default=None,
                    help="local dir with m3.jsonl and m4.jsonl from `halo_sport.eval.sportd build` (not redistributed)")
    ap.add_argument("--sets", default=",".join(DEFAULT_SETS))
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--temperature", type=float, default=TEMPERATURE)
    ap.add_argument("--limit", type=int, default=None, help="at most this many items per set (smoke runs)")
    ap.add_argument("--fresh-seed", type=int, default=None, help="with --limit: a fresh random subset per set")
    ap.add_argument("--backend", choices=("auto", "hf", "vllm", "fake"), default="auto")
    ap.add_argument("--batch-tokens", type=int, default=262_144, help="HF backend: padded tokens per batch")
    ap.add_argument("--max-batch", type=int, default=128)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--report_to", "--report-to", dest="report_to", default="none", choices=("none",))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    t0 = time.time()
    out, raw = args.out, args.out / "raw"
    if Path(__file__).resolve().parents[2] in [*out.resolve().parents, out.resolve()]:
        raise SystemExit(f"--out {out} is inside the repository: write outputs outside it (for example /tmp/halo_eval)")
    raw.mkdir(parents=True, exist_ok=True)
    mode = auto_mode(args.model, args.adapter) if args.mode == "auto" else args.mode
    seeds = [int(s) for s in args.seeds.split(",")]
    names = [s for s in args.sets.split(",") if s]
    bad = [s for s in names if s not in SET_FILES]
    if bad:
        raise SystemExit(f"unknown sets {bad}; known: {list(SET_FILES)}")
    root = resolve_eval_data(args.eval_data, args.eval_revision)
    sets, notes = load_sets(root, names, args.limit, args.fresh_seed, args.sportd_items)
    log(f"model {args.model} mode {mode} seeds {seeds} T {args.temperature}; eval data {root}; "
        f"items {{{', '.join(f'{k}: {len(v)}' for k, v in sets.items())}}}")  # fmt: skip

    from transformers import AutoTokenizer  # noqa: PLC0415

    from halo_sport import evaluate as core  # noqa: PLC0415

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    stop = core.stop_ids(tok)
    backend_name = args.backend
    if backend_name == "auto":
        backend_name = "vllm" if vllm_available() and not args.adapter and not is_adapter(args.model, args.revision) \
            else "hf"  # fmt: skip
    if backend_name == "vllm":
        backend = VLLMBackend(args.model, args.tokenizer, args.max_model_len)
    elif backend_name == "fake":
        table = {}
        for items in sets.values():
            for it in items:
                ids, _ = render_ids(tok, it, mode)
                table[tuple(ids)] = it.get("target", "")
        backend = FakeBackend(table)
    else:
        backend = HFBackend(load_hf_model(args.model, args.revision, args.adapter), tok, args.batch_tokens,
                            args.max_batch)  # fmt: skip
    log(f"backend {backend_name} ready in {time.time() - t0:.0f} s")

    times = {}
    for name, items in sets.items():
        greedy = None
        for seed in seeds:
            t = time.time()
            if name in GREEDY_SETS and greedy is not None:
                comps = [c | {"seed": seed, "greedy_copy_of_seed": seeds[0]} for c in greedy]
            else:
                temp = 0.0 if name in GREEDY_SETS else args.temperature
                comps = sample_set(backend, tok, stop, items, mode, seed, temp)
                greedy = comps if name in GREEDY_SETS else None
            write_jsonl(raw / f"{name}.seed{seed}.jsonl", comps)
            times[f"{name}.seed{seed}_s"] = round(time.time() - t, 1)
            log(f"{name} seed {seed}: {len(comps)} completions in {times[f'{name}.seed{seed}_s']} s")
    scores = score(sets, raw, mode)
    ids_sha = {k: hashlib.sha256("\n".join(r["id"] for r in v).encode()).hexdigest() for k, v in sets.items()}
    summary = {"model": args.model, "revision": args.revision, "adapters": args.adapter, "mode": mode,
               "backend": backend_name, "eval_data": args.eval_data, "eval_revision": args.eval_revision,
               "seeds": seeds, "temperature": args.temperature, "greedy_sets_T0": sorted(GREEDY_SETS),
               "limit": args.limit, "fresh_seed": args.fresh_seed, "n_items": {k: len(v) for k, v in sets.items()},
               "item_ids_sha256": ids_sha, "notes": notes, "times": times, "wall_s": round(time.time() - t0, 1),
               "headline": headline(scores), "scores": scores}  # fmt: skip
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float) + "\n")
    (out / "headline.json").write_text(json.dumps(summary["headline"], indent=1, default=float) + "\n")
    sys.stdout.write("SUBMIT_EVAL_BEGIN\n" + json.dumps(brief(summary), default=float) + "\nSUBMIT_EVAL_END\n")
    sys.stdout.write("\n".join(report_lines(summary)) + "\n")
    log(f"done in {summary['wall_s']} s -> {out}/summary.json")


if __name__ == "__main__":
    main()
