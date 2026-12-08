"""Evaluation core (PRD §6.5): decision rows -> prompts -> a vLLM server -> ``reward.score`` grades -> metrics.

The final M1-M4 harness builds on this module; Gate 2 (``halo_sport/jobs/gate2.py``) uses it on the development set.

    # in the vLLM image: serve a model, answer every development decision at T = 0, write completions and grades
    python3 -m halo_sport.evaluate decisions --model <dir or hub id> --tokenizer google/gemma-4-26B-A4B-it \
        --rows /data/dev/rows.jsonl --serve-args "--moe-backend triton --max-model-len 4096" --out /tmp/eval/sft

    # CPU: grade and summarize again from a completions file
    python -m halo_sport.evaluate summarize --rows rows.jsonl --completions completions.jsonl

API (stable; the final harness imports these):
  ``load_decisions(path)``            rows of a corpus ``rows.jsonl``; refuses every held-out match (PRD §6.5)
  ``prompt_ids(tok, row, cand)``      the token ids the model sees: chat render of (system, prompt) + the SFT
                                      assistant prefix (thinking off), exactly as SFT, GRPO and the probe render it
  ``Server``                          a ``vllm serve`` process (context manager) with ``complete(...)``
  ``grade(row, text, finish)``        one completion's reward parts (``reward.score``), skill, top-1, ρ inputs
  ``summarize(rows, grades)``         means over all rows and over the Gate 2 slices, ρ(p, ev) of the model and engine
  ``leaks(text)``                     the M6 format-leakage patterns (``jobs/replay_syntax.LEAK_RE``)

Skill is the SportD skill of the chosen option, ``(EV_choice - mean EV) / (max EV - mean EV)`` on the true EVs
(``shortcut_rules.option_skill``); an invalid or cut answer gets the skill of an average option, 0, so a model cannot
gain skill by refusing hard rows (``skill_valid`` reports the valid answers alone). ρ(p, ev) is the Spearman
correlation of the written ``p`` and ``ev`` pooled over every option of every valid answer (``rho_p_ev``); the engine's
ρ uses the true ``p`` and ``ev`` on the same decisions. The per-decision mean ρ is reported next to it.
"""

from __future__ import annotations

import argparse
import json
import math
import shlex
import subprocess
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from halo_sport.env import answer_key
from halo_sport.jobs.replay_syntax import leaks  # noqa: F401 (re-exported)
from halo_sport.reward import best_index, option_targets, parse_answer, score

# Standard library + numpy only, so the vLLM image imports this module (tracking_data and shortcut_rules pull the
# engine). tests/test_evaluate.py checks these against tracking_data.SC_DEVELOPMENT / SC_HELD_OUT and
# shortcut_rules.option_skill.
DEVELOPMENT_MATCHES = ("2006363", "2007448", "2007721")
HELD_OUT_MATCHES = ("2010085", "2011166", "2013725", "2015213", "2016236", "2017461")


def option_skill(ev: Sequence[float]) -> np.ndarray:
    """SportD skill of every option, ``(EV - mean) / (max - mean)``; 0 for every option when all EVs are equal."""
    ev = np.asarray(ev, dtype=float)
    span = ev.max() - ev.mean()
    return np.zeros_like(ev) if span <= 1e-12 else (ev - ev.mean()) / span


MAX_TOKENS = 360  # PRD §6.3 completion cap; a cut answer scores R = -1
ALT_LAYOUTS = ("reordered", "summary")  # the two alternate prompt layouts (§6.2); "compact" is the default one
SLICES = ("all", "hidden_speed", "no_offside", "alt_layout")
PARTS = ("reward", "r_choice", "r_p", "r_vc", "r_why", "r_arith", "r_audit")

# The SFT assistant prefix and turn-end token of each candidate: the same as halo_sport/probe_models.CANDIDATES.
from halo_sport.probe_models import CANDIDATES  # noqa: E402


class HeldOutRefused(AssertionError):
    """A held-out match reached the evaluation core: it is sealed until the final run (PRD §6.5, invariant 6)."""


def row_match(row: Mapping) -> str:
    return str(row.get("match") or str(row["id"]).split(":")[0])


def refuse_held_out(rows: Iterable[Mapping], allow: Sequence[str] = DEVELOPMENT_MATCHES) -> None:
    """Raise ``HeldOutRefused`` when a row comes from a held-out match, or from a match outside ``allow``."""
    for r in rows:
        m = row_match(r)
        if m in HELD_OUT_MATCHES or any(h in str(r.get("id", "")) for h in HELD_OUT_MATCHES):
            raise HeldOutRefused(f"row {r.get('id')} is from held-out match {m}: refused")
        if allow and m not in allow:
            raise HeldOutRefused(f"row {r.get('id')} is from match {m}, not one of {list(allow)}")


def load_decisions(path: Path | str, allow: Sequence[str] = DEVELOPMENT_MATCHES) -> list[dict]:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    refuse_held_out(rows, allow)
    return rows


def truth_of(row: Mapping):
    """The answer key of one row. A key stored without option targets (rows written before the target echo, PRD §6.3)
    takes them from the row's own prompt, so every football row checks the echoed ``target`` on each option line."""
    if "truth" not in row:  # a probe or GRPO row: the answer key is one JSON cell
        truth, listed = answer_key(row["answer"])
    else:
        key, listed = row["truth"], row["listed_ids"]
        if isinstance(key, str):
            key = json.loads(key)
        if isinstance(listed, str):
            listed = json.loads(listed)
        truth, listed = answer_key({"truth": key, "listed_ids": listed})
    if row.get("prompt") and "\nOPTIONS\n" in row["prompt"] and not all(o.target for o in truth):
        targets = option_targets(row["prompt"])  # a prompt without the option table (Task 1C factored) keeps none
        if len(targets) != len(truth):
            raise ValueError(f"row {row.get('id')}: {len(targets)} prompt options for {len(truth)} key options")
        truth = [o if o.target else replace(o, target=t) for o, t in zip(truth, targets, strict=True)]
    return truth, listed


def slices_of(row: Mapping) -> list[str]:
    out = ["all"]
    if row.get("speeds_hidden"):
        out.append("hidden_speed")
    if row.get("offside") is False:
        out.append("no_offside")
    if row.get("layout") in ALT_LAYOUTS:
        out.append("alt_layout")
    return out


def grade(row: Mapping, text: str, finish_reason: str | None = None) -> dict:
    """One completion's grade: reward parts from ``reward.score``, skill, top-1, and the written p and ev."""
    truth, listed = truth_of(row)
    cut = finish_reason == "length"
    b = score(text, truth, listed, truncated=cut)
    skills = option_skill([o.ev for o in truth])
    g = {"id": row["id"], "valid": b.valid, "cut": cut, "reason": b.reason, "choice": b.choice,
         **{k: getattr(b, k) for k in PARTS}, "skill": 0.0, "top1": False, "p": None, "ev": None,
         "true_p": [o.p for o in truth], "true_ev": [o.ev for o in truth], "slices": slices_of(row)}  # fmt: skip
    if b.valid and b.choice is not None:
        g["skill"] = float(skills[b.choice - 1])
        g["top1"] = b.choice - 1 == best_index(truth)
        est = parse_answer(text, truth, listed).estimates
        g["p"] = [float(e.p) for e in est]
        g["ev"] = [float(e.ev) for e in est]
    return g


def _rank(x: Sequence[float]) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    order = a.argsort(kind="mergesort")
    ranks = np.empty(len(a))
    ranks[order] = np.arange(len(a))
    for v in np.unique(a):  # average ranks on ties
        idx = a == v
        ranks[idx] = ranks[idx].mean()
    return ranks


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    if len(x) < 3:
        return math.nan
    rx, ry = _rank(x), _rank(y)
    if rx.std() == 0 or ry.std() == 0:
        return math.nan
    return float(np.corrcoef(rx, ry)[0, 1])


def rho_report(grades: Sequence[Mapping]) -> dict:
    """ρ(p, ev) of the model's written numbers and of the engine's true numbers, on the model's valid answers."""
    valid = [g for g in grades if g["valid"] and g["p"] is not None]
    mp = [x for g in valid for x in g["p"]]
    me = [x for g in valid for x in g["ev"]]
    tp = [x for g in valid for x in g["true_p"]]
    te = [x for g in valid for x in g["true_ev"]]
    per_m = [spearman(g["p"], g["ev"]) for g in valid]
    per_e = [spearman(g["true_p"], g["true_ev"]) for g in valid]
    per_m = [r for r in per_m if not math.isnan(r)]
    per_e = [r for r in per_e if not math.isnan(r)]
    return {"decisions": len(valid), "rho_p_ev": spearman(mp, me), "engine_rho_p_ev": spearman(tp, te),
            "rho_p_ev_per_decision_mean": float(np.mean(per_m)) if per_m else math.nan,
            "engine_rho_p_ev_per_decision_mean": float(np.mean(per_e)) if per_e else math.nan}  # fmt: skip


def _mean(xs) -> float:
    xs = list(xs)
    return float(np.mean(xs)) if xs else math.nan


def slice_summary(grades: Sequence[Mapping]) -> dict:
    n = len(grades)
    valid = [g for g in grades if g["valid"]]
    out = {"n": n, "valid_rate": len(valid) / n if n else math.nan,
           "cut_rate": _mean(g["cut"] for g in grades),
           "skill": _mean(g["skill"] for g in grades), "skill_valid": _mean(g["skill"] for g in valid),
           "top1": _mean(float(g["top1"]) for g in grades)}  # fmt: skip
    for k in PARTS:  # reward parts: mean over valid answers (an invalid answer has no parts; R = -1 is in "reward")
        out[k + "_valid"] = _mean(g[k] for g in valid)
    out["reward"] = _mean(g["reward"] for g in grades)
    return out


def summarize(grades: Sequence[Mapping]) -> dict:
    """Means over every row and per Gate 2 slice, the invalid reasons, and ρ(p, ev) of the model and the engine."""
    by = {s: [g for g in grades if s in g["slices"]] for s in SLICES}
    reasons: dict[str, int] = {}
    for g in grades:
        if not g["valid"]:
            key = (g["reason"] or "?").split(":")[0][:60]
            reasons[key] = reasons.get(key, 0) + 1
    return {"slices": {s: slice_summary(gs) for s, gs in by.items()}, "rho": rho_report(grades),
            "invalid_reasons": dict(sorted(reasons.items(), key=lambda kv: -kv[1])[:10])}  # fmt: skip


def paired_skill_diff(a: Sequence[Mapping], b: Sequence[Mapping], seed: int = 0, n_boot: int = 2000) -> dict:
    """Mean skill of ``a`` minus ``b`` on the same rows (matched by id), with a 95% paired-bootstrap interval."""
    bb = {g["id"]: g["skill"] for g in b}
    d = np.array([g["skill"] - bb[g["id"]] for g in a if g["id"] in bb])
    if not len(d):
        return {"n": 0, "diff": math.nan, "ci95": [math.nan, math.nan]}
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(axis=1)
    return {"n": len(d), "diff": float(d.mean()), "ci95": [float(np.quantile(boots, 0.025)),
                                                           float(np.quantile(boots, 0.975))]}  # fmt: skip


# ---- prompts and the vLLM server (the server half runs in the Halo vLLM image) ----


def render_text(tok, messages: Sequence[Mapping], cand: str = "gemma4", template: str | None = None) -> str:
    """Chat render of ``messages`` plus the candidate's SFT assistant prefix (thinking off): probe_models.render_ids."""
    text = tok.apply_chat_template(list(messages), chat_template=template, tokenize=False, add_generation_prompt=False)
    return text + CANDIDATES[cand]["prefix"]


def prompt_ids(tok, row: Mapping, cand: str = "gemma4", template: str | None = None, system: bool = True) -> list[int]:
    """Token ids of a decision row: (system, prompt) as SFT and GRPO see them; ``system=False`` drops the system turn."""
    msgs = ([{"role": "system", "content": row["system"]}] if system else []) + [
        {"role": "user", "content": row["prompt"]}
    ]
    return list(tok(render_text(tok, msgs, cand, template), add_special_tokens=False)["input_ids"])


def user_ids(tok, user: str, cand: str = "gemma4", template: str | None = None) -> list[int]:
    """Token ids of one user turn with no system prompt (leakage, MMLU, IFEval), with the same thinking-off prefix."""
    return list(
        tok(render_text(tok, [{"role": "user", "content": user}], cand, template), add_special_tokens=False)[
            "input_ids"
        ]
    )


def stop_ids(tok, cand: str = "gemma4") -> list[int]:
    return sorted({tok.convert_tokens_to_ids(CANDIDATES[cand]["end"]),
                   *([tok.eos_token_id] if tok.eos_token_id is not None else [])})  # fmt: skip


class Server:
    """``vllm serve`` as a context manager (the probe's start and health wait); ``complete`` sends token-id prompts."""

    def __init__(self, model: str, tokenizer: str, serve_args: str = "", port: int = 8000, revision: str | None = None,
                 health_timeout: float = 1800.0, name: str = "eval"):  # fmt: skip
        self.cmd = ["vllm", "serve", model, "--port", str(port), "--dtype", "bfloat16", "--tokenizer", tokenizer,
                    "--served-model-name", name, *(["--revision", revision] if revision else []),
                    *shlex.split(serve_args)]  # fmt: skip
        self.base, self.name, self.health_timeout = f"http://localhost:{port}", name, health_timeout
        self.proc = None
        self.seconds_start = math.nan

    def __enter__(self) -> Server:
        from halo_sport.probe_models import _wait  # noqa: PLC0415

        t0 = time.time()
        sys.stdout.write("$ " + " ".join(self.cmd) + "\n")
        sys.stdout.flush()
        self.proc = subprocess.Popen(self.cmd)
        _wait(f"{self.base}/health", self.proc, self.health_timeout)
        self.seconds_start = time.time() - t0
        return self

    def __exit__(self, *exc) -> None:
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=300)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def complete(self, prompts: Sequence[list[int]], stop: Sequence[int], max_tokens: int = MAX_TOKENS,
                 temperature: float = 0.0, seed: int | None = None, concurrency: int = 64) -> list[dict]:  # fmt: skip
        """One completion per prompt: ``{"text", "finish_reason"}``; ``seed`` + k seeds prompt k when given."""
        from halo_sport.probe_models import _post  # noqa: PLC0415

        def ask(k: int) -> dict:
            body = {"model": self.name, "prompt": list(prompts[k]), "n": 1, "temperature": temperature,
                    "max_tokens": max_tokens, "stop_token_ids": list(stop)}  # fmt: skip
            if seed is not None:
                body["seed"] = seed + k
            c = _post(f"{self.base}/v1/completions", body)["choices"][0]
            return {"text": c["text"], "finish_reason": c.get("finish_reason")}

        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            return list(ex.map(ask, range(len(prompts))))


def evaluate_decisions(server: Server, tok, rows: Sequence[Mapping], cand: str = "gemma4", template: str | None = None,
                       temperature: float = 0.0, seed: int | None = None) -> tuple[list[dict], list[dict]]:  # fmt: skip
    """Answer every row under the system prompt and grade it: ``(completions, grades)``."""
    refuse_held_out(rows, ())
    ids = [prompt_ids(tok, r, cand, template) for r in rows]
    comps = server.complete(ids, stop_ids(tok, cand), MAX_TOKENS, temperature, seed)
    grades = [grade(r, c["text"], c["finish_reason"]) for r, c in zip(rows, comps, strict=True)]
    for c, r, i in zip(comps, rows, ids, strict=True):
        c["id"], c["prompt_tokens"] = r["id"], len(i)
    return comps, grades


def _cli_decisions(args) -> None:
    from transformers import AutoTokenizer  # noqa: PLC0415

    rows = load_decisions(args.rows)
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with Server(args.model, args.tokenizer, args.serve_args, args.port, args.revision) as srv:
        comps, grades = evaluate_decisions(srv, tok, rows, args.candidate, None, args.temperature, args.seed)
    (out / "completions.jsonl").write_text("".join(json.dumps(c) + "\n" for c in comps))
    summary = summarize(grades) | {
        "model": args.model,
        "revision": args.revision,
        "seconds_server_start": srv.seconds_start,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    sys.stdout.write(json.dumps(summary, indent=1) + "\n")


def _cli_summarize(args) -> None:
    rows = {r["id"]: r for r in load_decisions(args.rows)}
    comps = [json.loads(line) for line in Path(args.completions).read_text().splitlines() if line.strip()]
    grades = [grade(rows[c["id"]], c["text"], c.get("finish_reason")) for c in comps]
    sys.stdout.write(json.dumps(summarize(grades), indent=1) + "\n")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("decisions")
    d.add_argument("--model", required=True)
    d.add_argument("--revision", default=None)
    d.add_argument("--tokenizer", default=CANDIDATES["gemma4"]["model"])
    d.add_argument("--candidate", choices=sorted(CANDIDATES), default="gemma4")
    d.add_argument("--rows", type=Path, required=True)
    d.add_argument("--serve-args", default="--moe-backend triton --max-model-len 4096")
    d.add_argument("--port", type=int, default=8000)
    d.add_argument("--temperature", type=float, default=0.0)
    d.add_argument("--seed", type=int, default=None)
    d.add_argument("--out", required=True)
    s = sub.add_parser("summarize")
    s.add_argument("--rows", type=Path, required=True)
    s.add_argument("--completions", type=Path, required=True)
    args = ap.parse_args(argv)
    {"decisions": _cli_decisions, "summarize": _cli_summarize}[args.cmd](args)


if __name__ == "__main__":
    main()
