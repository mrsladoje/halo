"""Plain football answers by the base model (PRD §6.4 Stage 1): the model reads the plain question with the engine's
best option as a hint and writes a short prose answer, so the prose style stays its own.

    python -m halo_sport.jobs.plain_answers generate --model M --prompts plain_prompts.jsonl --out answers.jsonl
    python -m halo_sport.jobs.plain_answers filter   --prompts plain_prompts.jsonl --answers answers.jsonl \
        --out plain_answers.jsonl [--summary summary.json]

``generate`` needs vLLM and a GPU (launch_final.sh plain). ``filter`` is plain Python: it keeps an answer only when
it names the hinted option (``option K`` or its printed target), names no other option number, has no
``<decision>`` block and no tag or audit syntax (replay_syntax.LEAK_RE), and contains no number of the hidden labels.
Kept rows are SFT conversations (user, assistant), no system prompt, ``source: plain_football``, in the order of
``plain_prompts.jsonl``; the hint is never in the kept user message.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from halo_sport.jobs.replay_syntax import leaks  # noqa: E402

MAX_TOKENS = 160
TEMPERATURE = 0.7
TOP_P = 0.95


def hinted(p: dict) -> str:
    """The user message the base model sees: the plain question, then the hint."""
    return (
        p["user"]
        + "\n\n(Coach's note, for you only: the best choice here is "
        + p["best_label"]
        + f", mainly because {p['hint_reason']}. Answer the question above in one or two short, natural sentences. "
        "Name that option by its number and target. Do not use any numbers other than the option number and player "
        "IDs, and do not use lists, tables or tags.)"
    )


def target_names(p: dict) -> list[str]:
    t, kind = p["best_target"], p["best_type"]
    if kind.startswith("shot"):
        return [r"\bshoot", r"\bshot\b"]
    if ":" in t:
        t = t.split(":", 1)[1]
    return [rf"\b{re.escape(t)}\b"]


def check(p: dict, answer: str) -> str | None:
    """None when the answer is kept, else the reason it is dropped."""
    a = answer.strip()
    if not a:
        return "empty"
    if len(a) > 600:
        return "too_long"
    if leaks(a) or re.search(r"\b(obstacle|upside|downside|coach'?s note)\b", a, re.I):
        return "format_syntax"
    named = {int(k) for k in re.findall(r"\boption\s*#?\s*(\d+)", a, re.I)}
    if named - {p["best_option"]}:
        return "names_other_option"
    if p["best_option"] not in named and not any(re.search(n, a, re.I) for n in target_names(p)):
        return "hinted_option_not_named"
    nums = set(re.findall(r"\d+(?:\.\d+)?", a))
    if nums & set(p["hidden_numbers"]):
        return "hidden_number"
    if any("." in n for n in nums):
        return "decimal_number"
    return None


def generate(args) -> None:
    from vllm import LLM, SamplingParams  # noqa: PLC0415

    prompts = [json.loads(ln) for ln in args.prompts.read_text().splitlines() if ln.strip()]
    llm = LLM(model=args.model, max_model_len=4096, seed=args.seed, **json.loads(args.llm_kwargs))
    sp = SamplingParams(temperature=TEMPERATURE, top_p=TOP_P, max_tokens=MAX_TOKENS, seed=args.seed)
    convs = [[{"role": "user", "content": hinted(p)}] for p in prompts]
    outs = llm.chat(convs, sp, chat_template_kwargs={"enable_thinking": False})
    with args.out.open("w") as f:
        for p, o in zip(prompts, outs, strict=False):
            c = o.outputs[0]
            f.write(json.dumps({"id": p["id"], "answer": c.text, "finish_reason": c.finish_reason}) + "\n")
    sys.stdout.write(f"generated {len(prompts)} answers -> {args.out}\n")


def filter_answers(prompts: list[dict], answers: dict[str, dict], model: str | None = None):
    kept, why = [], Counter()
    for p in prompts:
        a = answers.get(p["id"])
        reason = "missing" if a is None else ("cut" if a.get("finish_reason") == "length" else check(p, a["answer"]))
        why[reason or "kept"] += 1
        if reason:
            continue
        kept.append(
            {
                "messages": [{"role": "user", "content": p["user"]}, {"role": "assistant", "content": a["answer"].strip()}],
                "id": p["id"],
                "decision_id": p["decision_id"],
                "group": p["group"],
                "pair_id": p.get("pair_id"),
                "layout": p["layout"],
                "source": "plain_football",
                "answer_by": model or "base_model",
            }
        )
    return kept, dict(why)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--model", required=True)
    g.add_argument("--prompts", type=Path, required=True)
    g.add_argument("--out", type=Path, required=True)
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--llm-kwargs", default="{}", help='JSON, e.g. {"tensor_parallel_size": 1}')
    f = sub.add_parser("filter")
    f.add_argument("--prompts", type=Path, required=True)
    f.add_argument("--answers", type=Path, required=True)
    f.add_argument("--out", type=Path, required=True)
    f.add_argument("--summary", type=Path, default=None)
    f.add_argument("--model", default=None)
    args = ap.parse_args(argv)
    if args.cmd == "generate":
        generate(args)
        return
    prompts = [json.loads(ln) for ln in args.prompts.read_text().splitlines() if ln.strip()]
    answers = {a["id"]: a for a in map(json.loads, filter(str.strip, args.answers.read_text().splitlines()))}
    kept, why = filter_answers(prompts, answers, args.model)
    args.out.write_text("".join(json.dumps(r) + "\n" for r in kept))
    summary = {"prompts": len(prompts), "kept": len(kept), "reasons": why, "model": args.model}
    if args.summary:
        args.summary.write_text(json.dumps(summary, indent=1) + "\n")
    sys.stdout.write(json.dumps(summary) + "\n")


if __name__ == "__main__":
    main()
