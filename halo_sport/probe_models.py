"""Model probe (PRD §6.4 Stage 0, §8 Gate 1d): G = 16 answers per decision on a vLLM server, graded with
``reward.score``, and the useful-group share that picks the model.

    # Halo vLLM image (vllm and transformers ship in it): serve one model, sample, grade, summarize
    python3 -m halo_sport.probe_models run --model <merged dir or hub id> --tokenizer <hub id> --candidate qwen36 \
        --questions /data/probe.jsonl --serve-args "--moe-backend triton --max-model-len 4096" --out /outputs/.../probe

    # CPU: summarize again from the completions, then apply the model-choice rule to two or more summaries
    python -m halo_sport.probe_models summarize --completions <dir>/completions.jsonl --questions probe.jsonl
    python -m halo_sport.probe_models choose <dir a>/summary.json <dir b>/summary.json

The prompt is the chat render of (system, user) plus the candidate's SFT ``assistant_message_template``, so a probe
after a short SFT sees the exact prefix the SFT loss started after (thinking off). Sampling: T = 0.8, top-p = 0.95,
cap 360 tokens, a fixed seed per question. A cut answer (``finish_reason == "length"``) scores ``R = -1``.

Useful-group share (PRD §6.4): the share of the probe questions whose choice spread, the population standard
deviation of ``R_choice`` over the valid answers, is >= 0.05, counted only on questions with >= 8 valid answers. The
denominator is every probe question, so a question with fewer than 8 valid answers counts as not useful; the share
over the eligible questions alone is reported next to it. 95% intervals are Wilson intervals.
"""

from __future__ import annotations

import argparse
import json
import math
import shlex
import subprocess
import sys
import time
import urllib.request
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from halo_sport.env import answer_key
from halo_sport.reward import best_index, score

G = 16
TEMPERATURE = 0.8
TOP_P = 0.95
MAX_TOKENS = 360
SPREAD_MIN = 0.05
MIN_VALID = 8
PROBE_SEED = 20261208
CHOICE_MARGIN = 0.05  # PRD §6.4: within 5 points, the tie-break order decides

# The SFT assistant prefix of each candidate (halo_sport/jobs/sft_gate1d_<candidate>.yaml) and its chat template.
# ``end`` is the turn-end token the SFT render puts after the target (checked on CPU against the tokenizers): sampling
# stops on it, whatever the merged model's generation config lists as EOS.
CANDIDATES = {
    "gemma4": {
        "model": "google/gemma-4-26B-A4B-it",
        "prefix": "<|turn>model\n<|channel>thought\n<channel|>",
        "template": None,
        "end": "<turn|>",
    },
    "qwen36": {
        "model": "Qwen/Qwen3.6-35B-A3B",
        "prefix": "<|im_start|>assistant\n<think>\n\n</think>\n\n",
        "template": "jinja-templates/qwen3/qwen3.6-reasoning-effort.jinja",
        "end": "<|im_end|>",
    },  # fmt: skip
}
# PRD §6.4 tie-break within 5 points, in order: the less crowded track (§2.3: HF likes as the crowding signal,
# Gemma 4 1,808 against Qwen3.6 3,225), then on-policy GRPO support (both have a Halo environmental example), then the
# lower GPU cost per round (both ~2 h, §2.3; Gate 1c SFT step 7.2 s Gemma 4 against 8.0 s Qwen3.6).
TIE_BREAK = ("gemma4", "qwen36")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def pstdev(xs: Sequence[float]) -> float:
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))


def grade(text: str, finish_reason: str | None, answer: str | Mapping) -> dict:
    """One answer's grade: ``R``, ``R_choice``, valid, cut, and the EV regret of the chosen option (valid only)."""
    truth, listed = answer_key(answer)
    cut = finish_reason == "length"
    b = score(text, truth, listed, truncated=cut)
    regret = None
    if b.valid and b.choice is not None:
        regret = truth[best_index(truth)].ev - truth[b.choice - 1].ev
    return {"reward": b.reward, "r_choice": b.r_choice, "valid": b.valid, "cut": cut, "reason": b.reason,
            "choice": b.choice, "regret": regret}  # fmt: skip


def question_stats(grades: Sequence[Mapping]) -> dict:
    valid = [g for g in grades if g["valid"]]
    spread = pstdev([g["r_choice"] for g in valid]) if valid else math.nan
    eligible = len(valid) >= MIN_VALID
    return {"answers": len(grades), "valid": len(valid), "spread": spread, "eligible": eligible,
            "useful": eligible and spread >= SPREAD_MIN}  # fmt: skip


def summarize(groups: Iterable[Mapping]) -> dict:
    """The probe measurements over question groups ``{"id", "kind", "grades": [grade(...) x G]}``."""
    groups = list(groups)
    per_q = [question_stats(g["grades"]) | {"id": g["id"], "kind": g.get("kind")} for g in groups]
    answers = [a for g in groups for a in g["grades"]]
    n_q, n_a = len(per_q), len(answers)
    useful = sum(q["useful"] for q in per_q)
    eligible = sum(q["eligible"] for q in per_q)
    valid = [a for a in answers if a["valid"]]
    regrets = [a["regret"] for a in valid if a["regret"] is not None]

    def share(k, n):
        return {"k": k, "n": n, "share": k / n if n else math.nan, "ci95": wilson(k, n)}

    by_kind = {}
    for kind in sorted({q["kind"] for q in per_q if q["kind"]}):
        qs = [q for q in per_q if q["kind"] == kind]
        by_kind[kind] = share(sum(q["useful"] for q in qs), len(qs))
    reasons: dict[str, int] = {}
    for a in answers:
        if not a["valid"]:
            key = (a["reason"] or "?").split(":")[0][:60]
            reasons[key] = reasons.get(key, 0) + 1
    return {
        "questions": n_q,
        "answers": n_a,
        "useful_group_share": share(useful, n_q),
        "useful_share_of_eligible": share(useful, eligible),
        "eligible_questions": eligible,
        "useful_by_kind": by_kind,
        "valid_format_rate": share(len(valid), n_a),
        "cut_rate": sum(a["cut"] for a in answers) / n_a if n_a else math.nan,
        "mean_reward": sum(a["reward"] for a in answers) / n_a if n_a else math.nan,
        "mean_reward_valid": sum(a["reward"] for a in valid) / len(valid) if valid else math.nan,
        "mean_r_choice_valid": sum(a["r_choice"] for a in valid) / len(valid) if valid else math.nan,
        "mean_ev_regret_valid": sum(regrets) / len(regrets) if regrets else math.nan,
        "mean_spread_eligible": (sum(q["spread"] for q in per_q if q["eligible"]) / eligible)
        if eligible
        else math.nan,
        "invalid_reasons": dict(sorted(reasons.items(), key=lambda kv: -kv[1])[:10]),
        "rule": {
            "G": G,
            "spread_min": SPREAD_MIN,
            "min_valid": MIN_VALID,
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "max_tokens": MAX_TOKENS,
        },  # fmt: skip
    }


def choose(summaries: Mapping[str, Mapping]) -> dict:
    """PRD §6.4: the highest useful-group share; candidates within 5 points of it go to the tie-break order."""
    shares = {c: s["useful_group_share"]["share"] for c, s in summaries.items()}
    top = max(shares.values())
    close = [c for c, v in shares.items() if top - v <= CHOICE_MARGIN + 1e-12]
    pick = min(close, key=lambda c: TIE_BREAK.index(c) if c in TIE_BREAK else len(TIE_BREAK))
    leader = max(shares, key=shares.get)
    why = (
        "highest useful-group share"
        if len(close) == 1
        else (f"within {CHOICE_MARGIN:.0%} of the leader ({leader}); tie-break order {list(TIE_BREAK)}")
    )
    gate = {c: s["useful_group_share"]["share"] >= 0.85 for c, s in summaries.items()}
    return {"shares": shares, "within_margin": close, "choice": pick, "why": why, "gate1d_85pct": gate}


# ---- the vLLM half (runs in the Halo vLLM image) ----


def render_ids(tokenizer, system: str, prompt: str, prefix: str, template: str | None) -> list[int]:
    """Token ids of the chat render of (system, user) plus the SFT assistant prefix, with no added special tokens."""
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(msgs, chat_template=template, tokenize=False, add_generation_prompt=False)
    return list(tokenizer(text + prefix, add_special_tokens=False)["input_ids"])


def _post(url: str, body: dict, timeout: float = 1800) -> dict:
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def _wait(url: str, proc: subprocess.Popen, timeout_s: float) -> None:
    start = time.time()
    while time.time() - start < timeout_s:
        if proc.poll() is not None:
            raise SystemExit(f"vllm serve exited with {proc.returncode} before /health answered")
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                if resp.status == 200:
                    return
        except OSError:
            pass
        time.sleep(10)
    raise SystemExit(f"no /health from {url} after {timeout_s:.0f} s")


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def run(args) -> None:
    from transformers import AutoTokenizer  # noqa: PLC0415 (the vLLM image has it; the CPU engine venv does not)

    cand = CANDIDATES[args.candidate]
    tokenizer_id = args.tokenizer or cand["model"]
    tok = AutoTokenizer.from_pretrained(tokenizer_id)
    template = Path(args.template_root, cand["template"]).read_text() if cand["template"] else None
    questions = _rows(args.questions)
    ids = [render_ids(tok, q["system"], q["prompt"], cand["prefix"], template) for q in questions]
    stop_ids = sorted(
        {tok.convert_tokens_to_ids(cand["end"]), *([tok.eos_token_id] if tok.eos_token_id is not None else [])}
    )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cmd = ["vllm", "serve", args.model, "--port", str(args.port), "--dtype", "bfloat16", "--tokenizer", tokenizer_id,
           "--served-model-name", "probe", *shlex.split(args.serve_args)]  # fmt: skip
    sys.stdout.write("$ " + " ".join(cmd) + "\n")
    sys.stdout.flush()
    proc = subprocess.Popen(cmd)
    base = f"http://localhost:{args.port}"
    try:
        _wait(f"{base}/health", proc, args.health_timeout)
        t_ready = time.time()

        def ask(k: int) -> list[dict]:
            body = {"model": "probe", "prompt": ids[k], "n": G, "temperature": TEMPERATURE, "top_p": TOP_P,
                    "max_tokens": MAX_TOKENS, "seed": PROBE_SEED + k, "stop_token_ids": stop_ids}  # fmt: skip
            return _post(f"{base}/v1/completions", body)["choices"]

        with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            choices = list(ex.map(ask, range(len(questions))))
        t_done = time.time()
    finally:
        proc.terminate()
        proc.wait(timeout=300)

    groups, lines = [], []
    for q, ch, pid in zip(questions, choices, ids, strict=True):
        grades = [grade(c["text"], c.get("finish_reason"), q["answer"]) for c in ch]
        groups.append({"id": q["id"], "kind": q.get("kind"), "grades": grades})
        lines.append({"id": q["id"], "kind": q.get("kind"), "prompt_tokens": len(pid),
                      "completions": [{"text": c["text"], "finish_reason": c.get("finish_reason")} for c in ch],
                      "grades": grades})  # fmt: skip
    (out / "completions.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    summary = summarize(groups) | {
        "candidate": args.candidate,
        "model": args.model,
        "tokenizer": tokenizer_id,
        "stop_token_ids": stop_ids,
        "prompt_tokens_mean": sum(len(i) for i in ids) / len(ids),
        "prompt_tokens_max": max(len(i) for i in ids),
        "seconds_server_start": t_ready - t0,
        "seconds_sampling": t_done - t_ready,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    sys.stdout.write(json.dumps(summary, indent=1) + "\n")


def resummarize(args) -> None:
    answers = {q["id"]: q["answer"] for q in _rows(args.questions)}
    groups = []
    for line in _rows(args.completions):
        grades = [grade(c["text"], c.get("finish_reason"), answers[line["id"]]) for c in line["completions"]]
        groups.append({"id": line["id"], "kind": line.get("kind"), "grades": grades})
    sys.stdout.write(json.dumps(summarize(groups), indent=1) + "\n")


def choose_cli(args) -> None:
    summaries = {}
    for p in args.summaries:
        s = json.loads(Path(p).read_text())
        summaries[s["candidate"]] = s
    sys.stdout.write(json.dumps(choose(summaries), indent=1) + "\n")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--tokenizer", default=None)
    r.add_argument("--candidate", choices=sorted(CANDIDATES), required=True)
    r.add_argument("--questions", type=Path, required=True)
    r.add_argument("--serve-args", default="")
    r.add_argument("--template-root", default=".")
    r.add_argument("--port", type=int, default=8000)
    r.add_argument("--concurrency", type=int, default=64)
    r.add_argument("--health-timeout", type=float, default=1800.0)
    r.add_argument("--out", required=True)
    s = sub.add_parser("summarize")
    s.add_argument("--completions", type=Path, required=True)
    s.add_argument("--questions", type=Path, required=True)
    c = sub.add_parser("choose")
    c.add_argument("summaries", nargs="+")
    args = ap.parse_args(argv)
    {"run": run, "summarize": resummarize, "choose": choose_cli}[args.cmd](args)


if __name__ == "__main__":
    main()
