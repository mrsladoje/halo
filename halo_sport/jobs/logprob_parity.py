"""Gate 1c: trainer-vs-vLLM log-prob parity of the SFT-merged model against the base model's own gap (PRD §8).

Two halves, one per Halo image, joined by a JSON file in the job bucket:

    # Halo training image (transformers): token ids and per-token log-probs of base and merged
    python halo_sport/jobs/logprob_parity.py trainer --rows /data/parity20.jsonl --base <hub id> \
        --merged /outputs/.../sft-merged --chat-template jinja-templates/... --attn sdpa --out trainer.json

    # Halo vLLM image (vllm, torch and transformers ship in it): serve each model in turn, score the same ids, compare
    python3 halo_sport/jobs/logprob_parity.py engine --trainer-json trainer.json --serve-args "--moe-backend triton" \
        --out parity.json

The scored tokens are the target's: ids = generation prompt (thinking off) + target tokens. The gap is the mean
absolute difference per target token, in nats. Pass: gap(merged) <= gap(base) + 0.05 (DEFAULT), on at least
``MIN_PROMPTS`` distinct prompts (Gate 1c: 20 prompts), each with at least one target token, every log-prob finite,
and the trainer and engine scoring the same number of tokens per row. Anything less is ``pass: false``.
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
from pathlib import Path

import torch
import transformers
from transformers import AutoTokenizer

MARGIN_NATS = 0.05
MIN_PROMPTS = 20  # Gate 1c: "on 20 prompts"


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def trainer(args) -> None:
    tok = AutoTokenizer.from_pretrained(args.base)
    template = Path(args.chat_template).read_text() if args.chat_template else None
    rows = []
    for r in _rows(args.rows):
        msgs = [{"role": "system", "content": r["system"]}, {"role": "user", "content": r["prompt"]}]
        prompt = tok.apply_chat_template(
            msgs, chat_template=template, add_generation_prompt=True, tokenize=True, enable_thinking=False
        )
        prompt = list(prompt["input_ids"] if hasattr(prompt, "keys") else prompt)
        target = tok(r["target"], add_special_tokens=False)["input_ids"]
        rows.append({"id": r["id"], "layout": r["layout"], "ids": prompt + target, "start": len(prompt), "logps": {}})

    for name, path in (("base", args.base), ("merged", args.merged)):
        model = None
        for cls in ("AutoModelForImageTextToText", "AutoModelForCausalLM"):
            try:
                model = getattr(transformers, cls).from_pretrained(
                    path, dtype=torch.bfloat16, device_map="cuda", attn_implementation=args.attn
                )
                break
            except (ValueError, KeyError) as error:
                sys.stderr.write(f"{cls} cannot load {path}: {error}" + "\n")
        if model is None:
            raise SystemExit(f"no transformers class loads {path}")
        model.eval()
        with torch.no_grad():
            for row in rows:
                ids = torch.tensor([row["ids"]], device="cuda")
                logits = model(input_ids=ids).logits[0].float()
                logp = torch.log_softmax(logits[:-1], dim=-1).gather(1, ids[0, 1:, None])[:, 0]
                row["logps"][name] = logp[row["start"] - 1 :].tolist()
        del model
        torch.cuda.empty_cache()
    Path(args.out).write_text(json.dumps({"base": args.base, "merged": args.merged, "rows": rows}))
    sys.stdout.write(f"wrote {len(rows)} rows -> {args.out}" + "\n")


def _post(url: str, body: dict) -> dict:
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as resp:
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


def parity_verdict(rows: list[dict]) -> dict:
    """The Gate 1c verdict over rows holding ``ids``, ``start``, and trainer ``logps`` and ``engine`` log-probs for
    ``base`` and ``merged``. ``reasons`` lists every failed precondition; a pass needs none and the gap within the margin.
    """
    reasons = []
    prompts = {r.get("id") for r in rows}
    if len(rows) < MIN_PROMPTS or len(prompts) < len(rows):
        reasons.append(f"{len(prompts)} distinct prompts in {len(rows)} rows, need {MIN_PROMPTS}")
    gaps, tokens = {}, sum(len(r["ids"]) - r["start"] for r in rows)
    for name in ("base", "merged"):
        diffs = []
        for r in rows:
            n = len(r["ids"]) - r["start"]
            trainer, served = r["logps"].get(name, []), r.get("engine", {}).get(name, [])
            if n < 1 or len(trainer) != n or len(served) != n:
                reasons.append(f"row {r.get('id')} {name}: {len(trainer)} trainer and {len(served)} engine "
                               f"log-probs for {n} target tokens")  # fmt: skip
                continue
            if not all(math.isfinite(x) for x in (*trainer, *served)):
                reasons.append(f"row {r.get('id')} {name}: a non-finite log-prob")
                continue
            diffs += [abs(a - b) for a, b in zip(trainer, served, strict=True)]
        gaps[name] = sum(diffs) / len(diffs) if diffs else math.nan
    ok = not reasons and gaps["merged"] <= gaps["base"] + MARGIN_NATS
    return {"tokens": tokens, "prompts": len(prompts), "min_prompts": MIN_PROMPTS, "gap_base_nats": gaps["base"],
            "gap_merged_nats": gaps["merged"], "margin_nats": MARGIN_NATS, "reasons": reasons, "pass": ok}  # fmt: skip


def engine(args) -> None:
    data = json.loads(Path(args.trainer_json).read_text())
    base_url = f"http://localhost:{args.port}"
    for name in ("base", "merged"):
        path = data[name]
        cmd = ["vllm", "serve", path, "--port", str(args.port), "--dtype", "bfloat16", "--tokenizer", data["base"],
               *shlex.split(args.serve_args)]  # fmt: skip
        sys.stdout.write("$ " + " ".join(cmd) + "\n")
        sys.stdout.flush()
        proc = subprocess.Popen(cmd)
        try:
            _wait(f"{base_url}/health", proc, args.health_timeout)
            for row in data["rows"]:
                body = {"model": path, "prompt": row["ids"], "max_tokens": 1, "temperature": 1.0, "prompt_logprobs": 0}
                out = _post(f"{base_url}/v1/completions", body)["choices"][0]["prompt_logprobs"]
                row.setdefault("engine", {})[name] = [
                    out[i][str(row["ids"][i])]["logprob"] for i in range(row["start"], len(row["ids"]))
                ]
        finally:
            proc.terminate()
            proc.wait(timeout=300)

    verdict = parity_verdict(data["rows"])
    Path(args.out).write_text(json.dumps({"verdict": verdict, "rows": data["rows"]}))
    sys.stdout.write(json.dumps(verdict, indent=1) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="half", required=True)
    t = sub.add_parser("trainer")
    t.add_argument("--rows", type=Path, required=True)
    t.add_argument("--base", required=True)
    t.add_argument("--merged", required=True)
    t.add_argument("--chat-template", default=None)
    t.add_argument("--attn", default="sdpa")
    t.add_argument("--out", required=True)
    e = sub.add_parser("engine")
    e.add_argument("--trainer-json", required=True)
    e.add_argument("--serve-args", default="")
    e.add_argument("--port", type=int, default=8000)
    e.add_argument("--health-timeout", type=float, default=1800.0)
    e.add_argument("--out", required=True)
    args = ap.parse_args()
    (trainer if args.half == "trainer" else engine)(args)


if __name__ == "__main__":
    main()
