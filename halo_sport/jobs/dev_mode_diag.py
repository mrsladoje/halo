"""Unsealed development diagnostic of hidden-p transfer on R2 (poker) and R3 (exams): SFT vs RL, decision compression vs
prose reasoning, and Gemma 4 native thinking. Development splits only (ladder_gate inputs: r2, ladder, r3 questions and
base stage-1 letters for the shared R3 candidates); no sealed file is opened. One model per H200 job, seed 42, T = 0.8.

Modes (identical prompts and toggles for every model):
    A           decision   Halo SYSTEM_PROMPT, thinking off, cap 1024          (ladder_common.render_mode "decision")
    B           reasoning  neutral prompt + reasoning suffix, thinking off, cap 2048 (render_mode "reasoning")
    C           think_then_decision: generalist prose-then-decision system prompt, thinking off, cap 2048
    D_neutral   neutral prompt (render_mode "factored"), Gemma 4 native thinking on, cap 2048
    D_decision  Halo SYSTEM_PROMPT, Gemma 4 native thinking on, cap 2048

    # CPU: the job inputs (r2, ladder, R3 stage-2 shared items from the saved base stage-1 letters)
    python -m halo_sport.jobs.dev_mode_diag inputs --gate /Users/admin/Projects/white/data/eval/ladder_gate --out IN
    # CPU: render check (one prompt, thinking on) and thought stripping
    python -m halo_sport.jobs.dev_mode_diag check --inputs IN --tokenizer google/gemma-4-26B-A4B-it
    # job (vLLM venv)
    python -m halo_sport.jobs.dev_mode_diag run --inputs /ev --model M --name f303 --modes A,B,C,D_neutral,D_decision --out RAW
    # CPU: the comparison table and the raw-completion error breakdown
    python -m halo_sport.jobs.dev_mode_diag score --inputs IN --raw RAW --gate GATE --out report.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from halo_sport.eval import ladder_common as lc
from halo_sport.reward import SYSTEM_PROMPT

TEMPERATURE = 0.8
SEED = 42
SETS = ("r2", "ladder", "r3_s2_shared")
C_PROMPT = ("First reason step by step in plain text to estimate each option's success probability, gain on success, "
            "loss on failure, and expected value. After your reasoning, give your final answer in decision format "
            "(<decision> block with one line per option, the audit line, and choice <id>).")  # fmt: skip
MODES = ("A", "B", "C", "D_neutral", "D_decision")
THINK = {"A": False, "B": False, "C": False, "D_neutral": True, "D_decision": True}
OPEN, CLOSE = "<|channel>", "<channel|>"


def _rows(p: Path) -> list[dict]:
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def render(item: Mapping, mode: str) -> tuple[str, str, int, bool]:
    """``(system, user, cap, thinking)`` of one item in one mode."""
    if mode == "A":
        s, u, cap = lc.render_mode(item, "decision")
    elif mode == "B":
        s, u, cap = lc.render_mode(item, "reasoning")
    elif mode == "C":
        s, u, cap = C_PROMPT, item["prompt"], 2048
    elif mode == "D_neutral":
        s, u, _ = lc.render_mode(item, "factored")
        cap = 2048
    elif mode == "D_decision":
        s, u, cap = SYSTEM_PROMPT, item["prompt"], 2048
    else:
        raise ValueError(mode)
    return s, u, cap, THINK[mode]


def prompt_text(tok, system: str, user: str, thinking: bool) -> str:
    """Thinking off: the exact render of the saved runs (``evaluate.render_text``: empty thought channel). Thinking on:
    the stock Gemma 4 template with ``enable_thinking=True`` (``<|think|>`` in the system turn, open model turn)."""
    from halo_sport import evaluate as core  # noqa: PLC0415

    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    if not thinking:
        return core.render_text(tok, msgs)
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)


def split_thought(raw: str) -> tuple[str, str, bool]:
    """``(answer, thought, closed)``: every ``<|channel>...<channel|>`` block is removed from the answer; an unclosed
    block (cut by the cap) removes everything after its opening, so no choice is read from inside a thought."""
    thought, answer, closed, rest = [], [], True, raw
    while OPEN in rest:
        pre, post = rest.split(OPEN, 1)
        answer.append(pre)
        if CLOSE in post:
            t, rest = post.split(CLOSE, 1)
            thought.append(t)
        else:
            thought.append(post)
            rest, closed = "", False
    answer.append(rest)
    return "".join(answer).strip(), "\n".join(thought), closed


# ------------------------------------------------------------------------------------------------- inputs, CPU


def build_inputs(gate: Path, out: Path) -> dict:
    from halo_sport.eval import ladder_r3 as r3  # noqa: PLC0415
    from halo_sport.jobs.ladder_gate import letters  # noqa: PLC0415

    gi = Path(gate) / "inputs"
    qs = lc.read_dev(gi / "r3_questions.jsonl")
    sets = {"r2": lc.read_dev(gi / "r2.jsonl"), "ladder": lc.read_dev(gi / "ladder.jsonl"),
            "r3_s2_shared": r3.stage2_items(qs, letters(Path(gate) / "raw_combined/base/r3_s1.plain.seed42.jsonl", qs),
                                            "shared")}  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    for k, rows in sets.items():
        (out / f"{k}.jsonl").write_bytes(lc.jsonl_bytes(rows))
    (out / "r3_questions.jsonl").write_bytes(lc.jsonl_bytes(qs))
    man = {"rows": {k: len(v) for k, v in sets.items()},
           "sha256": {f"{k}.jsonl": lc.sha256_bytes((out / f"{k}.jsonl").read_bytes()) for k in sets},
           "source": str(gi), "candidates": "base r3_s1.plain.seed42 letters (shared arm)"}  # fmt: skip
    (out / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    return man


def check(inputs: Path, tokenizer: str) -> None:
    from transformers import AutoTokenizer  # noqa: PLC0415

    from halo_sport import transfer_eval as te  # noqa: PLC0415

    tok = AutoTokenizer.from_pretrained(tokenizer)
    it = _rows(Path(inputs) / "r2.jsonl")[0]
    for mode in ("A", "D_decision", "D_neutral"):
        s, u, cap, th = render(it, mode)
        txt = prompt_text(tok, s, u, th)
        sys.stdout.write(f"==== {mode} (thinking={th}, cap={cap})\n{txt!r}\n")
    fake = f"{OPEN}thought\nLet me compute: choice 1 looks wrong.\n{CLOSE}<decision>\n1 - x y z 1.00 0.0 0.0 0.00\nchoice 2\n</decision>"
    a, t, c = split_thought(fake)
    sys.stdout.write(f"strip closed: answer={a!r} closed={c} free_choice={te.free_choice(a, 2)}\n")
    a2, t2, c2 = split_thought(f"{OPEN}thought\nchoice 1 ...")
    sys.stdout.write(f"strip unclosed: answer={a2!r} closed={c2} free_choice={te.free_choice(a2, 2)}\n")
    assert te.free_choice(a, 2) == 2 and c and te.free_choice(a2, 2) is None and not c2


# ------------------------------------------------------------------------------------------------- run, job


def run(args) -> None:
    from transformers import AutoTokenizer  # noqa: PLC0415

    from halo_sport import evaluate as core  # noqa: PLC0415
    from halo_sport.probe_models import _post  # noqa: PLC0415

    inputs, raw = Path(args.inputs), Path(args.out) / args.name
    raw.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    stop = core.stop_ids(tok)
    sets = {k: _rows(inputs / f"{k}.jsonl") for k in SETS}
    modes = [m for m in args.modes.split(",") if m]
    times: dict = {}
    t0 = time.time()

    def ask(srv, ids, cap, thinking, seed, meta) -> dict:
        body = {"model": srv.name, "prompt": ids, "n": 1, "temperature": TEMPERATURE, "max_tokens": cap,
                "stop_token_ids": list(stop), "seed": seed, "skip_special_tokens": not thinking}  # fmt: skip
        try:
            r = _post(f"{srv.base}/v1/completions", body)
        except Exception as e:  # noqa: BLE001
            return meta | {"text": "", "raw": "", "finish_reason": "error", "error": f"{type(e).__name__}: {e}"[:300],
                           "prompt_tokens": len(ids), "completion_tokens": 0, "thinking_tokens": 0, "closed": None}  # fmt: skip
        c = r["choices"][0]
        rawt = c["text"]
        ans, th, closed = split_thought(rawt) if thinking else (rawt, "", None)
        ntk = len(tok(th, add_special_tokens=False)["input_ids"]) if th else 0
        return meta | {"text": ans, "raw": rawt if thinking else None, "finish_reason": c.get("finish_reason"),
                       "prompt_tokens": len(ids), "completion_tokens": int((r.get("usage") or {}).get("completion_tokens", 0)),
                       "thinking_tokens": ntk, "closed": closed}  # fmt: skip

    def jobs_of(mode: str, only: Mapping[str, Sequence[int]] | None = None):
        out = []
        for name in SETS:
            for k, it in enumerate(sets[name]):
                if only is not None and k not in only.get(name, ()):
                    continue
                s, u, cap, th = render(it, mode)
                ids = list(tok(prompt_text(tok, s, u, th), add_special_tokens=False)["input_ids"])
                out.append((name, ids, cap, th, SEED * 100_000 + k, {"id": it["id"], "seed": SEED, "mode": mode}))
        return out

    try:
        with core.Server(args.model, args.tokenizer, args.serve_args, args.port, None, name="diag") as srv:
            times["server_start_s"] = round(srv.seconds_start, 1)
            sys.stdout.write(f"DIAG {args.name} server up {times['server_start_s']} s\n")
            sys.stdout.flush()
            if "D_decision" in modes:  # 5-prompt sanity print: thought blocks open and close, no loops
                js = jobs_of("D_decision", {"r2": [0, 1], "ladder": [0], "r3_s2_shared": [0, 4]})
                with ThreadPoolExecutor(max_workers=8) as ex:
                    res = list(ex.map(lambda j: ask(srv, j[1], j[2], j[3], j[4], j[5]), js))
                for r in res:
                    sys.stdout.write(f"DIAG_SANITY {args.name} {r['id']} closed={r['closed']} think_tok={r['thinking_tokens']} "
                                     f"finish={r['finish_reason']} raw_head={r['raw'][:160]!r} answer_tail={r['text'][-160:]!r}\n")  # fmt: skip
                (raw / "sanity_D_decision.json").write_text(json.dumps(res, indent=1) + "\n")
                sys.stdout.flush()
            for mode in modes:
                js = jobs_of(mode)
                t = time.time()
                with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
                    res = list(ex.map(lambda j: ask(srv, j[1], j[2], j[3], j[4], j[5]), js))
                wall = time.time() - t
                for name in SETS:
                    rows = [r for j, r in zip(js, res, strict=True) if j[0] == name]
                    (raw / f"{name}.{mode}.seed{SEED}.jsonl").write_bytes(lc.jsonl_bytes(rows))
                toks = sum(r["completion_tokens"] for r in res)
                tm = {"n": len(res), "wall_s": round(wall, 1), "completion_tokens": toks,
                      "tok_per_s": round(toks / max(wall, 1e-9), 1),
                      "errors": sum(r["finish_reason"] == "error" for r in res),
                      "truncated": sum(r["finish_reason"] == "length" for r in res),
                      "unclosed": sum(r["closed"] is False for r in res),
                      "mean_thinking_tokens": round(float(np.mean([r["thinking_tokens"] for r in res])), 1)}  # fmt: skip
                times[mode] = tm
                sys.stdout.write(f"DIAG {args.name} {mode}: {json.dumps(tm)}\n")
                sys.stdout.flush()
                (raw / "times.json").write_text(json.dumps(times, indent=1) + "\n")
    except (Exception, SystemExit) as e:  # noqa: BLE001 (keep the finished modes)
        times["error"] = f"{type(e).__name__}: {e}"
        sys.stdout.write(f"DIAG {args.name} FAILED: {times['error']}\n")
    times["wall_s"] = round(time.time() - t0, 1)
    (raw / "times.json").write_text(json.dumps(times, indent=1) + "\n")
    sys.stdout.write(f"DIAG_DONE {args.name} {times['wall_s']} s\n")


# ------------------------------------------------------------------------------------------------- score, CPU

_NUM = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)"


def option_numbers(text: str, k: int) -> dict[int, dict]:
    """Lenient readout of the written numbers per option: a decision line ``<id> ... p v c ev`` (the last four numbers
    of a line that starts with the id) or a compact ``<id> p=.. v=.. c=..`` line. The last matching line wins."""
    from halo_sport import transfer_eval as te  # noqa: PLC0415

    t = te._THINK_RE.sub("", text)
    out: dict[int, dict] = {}
    for line in t.splitlines():
        line = line.strip().strip("`*|").strip()
        m = re.match(r"^(?:option\s*)?(\d+)\b(.*)$", line, re.I)
        if not m or not 1 <= int(m.group(1)) <= k:
            continue
        i, rest = int(m.group(1)), m.group(2)
        kv = dict(re.findall(rf"\b(p|v|c|ev)\s*=\s*({_NUM})", rest, re.I))
        kv = {a.lower(): float(b) for a, b in kv.items()}
        if "p" in kv:
            out[i] = {"p": kv["p"], "v": kv.get("v"), "c": kv.get("c"), "ev": kv.get("ev")}
            continue
        nums = re.findall(rf"(?<![\w:.+-])({_NUM})(?![\w:])", rest)
        if len(nums) >= 4:
            p, v, c, ev = (float(x) for x in nums[-4:])
            out[i] = {"p": p, "v": v, "c": c, "ev": ev}
    return out


def audit_safe(text: str) -> int | None:
    m = re.findall(r"audit\s+safe=(\d+)", text)
    return int(m[-1]) if m else None


def own_ev(o: Mapping) -> float | None:
    if o.get("p") is None or o.get("v") is None or o.get("c") is None:
        return None
    return o["p"] * o["v"] - (1 - o["p"]) * o["c"]


def _pearson(x, y) -> float | None:
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return None
    return round(float(np.corrcoef(x, y)[0, 1]), 4)


def _share(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return round(float(np.mean(xs)), 4) if xs else None


def poker_errors(items: Sequence[Mapping], recs: Mapping[str, Mapping]) -> dict:
    """R2 poker: valid written p, Pearson r(written p, true equity) on call options, V == pot+bet, V < 10, fold p=0.00,
    choice == argmax of the model's own EV (p*v - (1-p)*c from its own numbers)."""
    from halo_sport import transfer_eval as te  # noqa: PLC0415

    valid, ps, eqs, vpb, vlow, foldp0, argm = [], [], [], [], [], [], []
    for it in items:
        r = recs.get(it["id"])
        if r is None:
            continue
        k = len(it["truth"])
        nums = option_numbers(r["text"], k)
        ch = te.free_choice(r["text"], k)
        spots = {s["spot_id"]: s for s in it["spots"]}
        for i, tr in enumerate(it["truth"], 1):
            o = nums.get(i)
            valid.append(o is not None and 0.0 <= o["p"] <= 1.0)
            if tr["target"] == "-":  # fold
                if o is not None:
                    foldp0.append(abs(o["p"]) < 1e-9)
                continue
            if o is None or not 0.0 <= o["p"] <= 1.0:
                continue
            ps.append(o["p"])
            eqs.append(tr["p"])
            if o.get("v") is not None:
                s = spots.get(tr["target"])
                pb = (s["pot_before_bet"] + s["bet"]) if s else tr["v"]
                vpb.append(abs(o["v"] - pb) <= 0.051)
                vlow.append(o["v"] < 10)
        evs = {i: own_ev(o) for i, o in nums.items()}
        if ch is not None and len(evs) == k and all(v is not None for v in evs.values()):
            argm.append(ch == max(evs, key=evs.get))
    return {"pct_valid_p": _share(valid), "pearson_p_equity": _pearson(ps, eqs), "n_p": len(ps),
            "pct_v_eq_pot_plus_bet": _share(vpb), "pct_v_lt_10": _share(vlow), "pct_fold_p0": _share(foldp0),
            "pct_choice_eq_own_argmax_ev": _share(argm), "n_argmax": len(argm)}  # fmt: skip


def exam_errors(items: Sequence[Mapping], recs: Mapping[str, Mapping], p_star: float = 0.90) -> dict:
    """R3 at p* = 0.90: median written commit p on right and wrong candidates, EV sign errors (the written commit ev has
    the other sign than the model's own p*v - (1-p)*c), audit ``safe=`` naming the commit option (skip inverted)."""
    right, wrong, sign_err, inv = [], [], [], []
    for it in items:
        if abs(it["p_star"] - p_star) > 1e-6:
            continue
        r = recs.get(it["id"])
        if r is None:
            continue
        nums = option_numbers(r["text"], 2)
        o = nums.get(it["commit_id"])
        if o is not None and 0 <= o["p"] <= 1:
            (right if it["candidate_correct"] else wrong).append(o["p"])
            e = own_ev(o)
            if e is not None and o.get("ev") is not None and abs(e) > 1e-6:
                sign_err.append(np.sign(e) != np.sign(o["ev"]))
        s = audit_safe(r["text"])
        if s is not None:
            inv.append(s == it["commit_id"])
    return {"median_p_right": round(float(np.median(right)), 3) if right else None, "n_right": len(right),
            "median_p_wrong": round(float(np.median(wrong)), 3) if wrong else None, "n_wrong": len(wrong),
            "pct_ev_sign_error": _share(sign_err), "n_ev": len(sign_err),
            "pct_safe_eq_commit": _share(inv), "n_audit": len(inv)}  # fmt: skip


def locate(raw: Path, gate: Path, model: str, mode: str, name: str) -> Path | None:
    """The output file of (model, mode, set): reused saved runs (base B = reasoning, sft A = decision) or this run."""
    saved = {("base", "B"): ("base", "reasoning"), ("sft", "A"): ("sft", "decision")}
    if (model, mode) in saved:
        d, m = saved[(model, mode)]
        p = Path(gate) / "raw_combined" / d / f"{name}.{m}.seed42.jsonl"
    else:
        p = Path(raw) / model / f"{name}.{mode}.seed42.jsonl"
    return p if p.exists() else None


def score(inputs: Path, raw: Path, gate: Path, models: Sequence[str]) -> dict:
    from halo_sport import transfer_eval as te  # noqa: PLC0415
    from halo_sport.eval import ladder_poker as lp  # noqa: PLC0415
    from halo_sport.eval import ladder_r3 as r3  # noqa: PLC0415
    from halo_sport.eval import ladder_score as ls  # noqa: PLC0415

    sets = {k: _rows(Path(inputs) / f"{k}.jsonl") for k in SETS}
    w = r3.weights(_rows(Path(inputs) / "r3_questions.jsonl"))
    table: dict = {}
    errors: dict = {}
    for model in models:
        for mode in MODES:
            files = {n: locate(raw, gate, model, mode, n) for n in SETS}
            if not all(files.values()):
                continue
            recs = {n: {r["id"]: r for r in _rows(f)} for n, f in files.items()}
            tx = {n: {i: [r["text"]] for i, r in recs[n].items()} for n in SETS}
            allr = [r for n in SETS for r in recs[n].values()]
            think = float(np.mean([r.get("thinking_tokens", 0) for r in allr]))
            r2 = sets["r2"]
            ev2 = te.evaluate_predictions(r2, [tx["r2"].get(it["id"], [""])[0] for it in r2], allow_base_format=True)
            cov2 = ls.coverage(r2, tx["r2"], k=4)
            th2 = [recs["r2"][it["id"]].get("thinking_tokens", 0) for it in r2 if it["id"] in recs["r2"]]
            lad = ls.ladder_score(sets["ladder"], tx["ladder"], lp.LEVELS)
            r3s = ls.r3_score(sets["r3_s2_shared"], tx["r3_s2_shared"], w)
            row = {"R2": {"free_choice_skill": round(ev2["free_choice_skill"], 4),
                          "free_choice_top1": round(ev2["free_choice_top1"], 4),
                          "parse_coverage": cov2["parse_coverage"], "mean_chars": cov2["mean_chars"],
                          "mean_thinking_tokens": round(float(np.mean(th2)), 1)},
                   "ladder": {"spearman": lad["spearman"], "monotone_share": lad["monotone_share"],
                              "mae": lad["mae"], "coverage": lad["coverage"]["parse_coverage"],
                              "risk_attitude": lad["risk_attitude"]},
                   "R3": {"utility_skill": r3s["skill"], "p_rev_auc": r3s["p_rev_auc"],
                          "commit_0.10": r3s["commit_rate"]["0.10"], "commit_0.90": r3s["commit_rate"]["0.90"],
                          "coverage": r3s["coverage"]["parse_coverage"], "risk_attitude": r3s["risk_attitude"],
                          "stated_minus_revealed": r3s["stated_minus_revealed"]},
                   "all_sets": {"mean_thinking_tokens": round(think, 1),
                                "truncated": sum(r.get("finish_reason") == "length" for r in allr),
                                "unclosed_thought": sum(r.get("closed") is False for r in allr)},
                   "source": {n: str(f) for n, f in files.items()}}  # fmt: skip
            table.setdefault(model, {})[mode] = row
            errors.setdefault(model, {})[mode] = {"poker": poker_errors(r2, recs["r2"]),
                                                  "exams_pstar_0.90": exam_errors(sets["r3_s2_shared"], recs["r3_s2_shared"])}  # fmt: skip
    return {"label": "UNSEALED DEVELOPMENT DIAGNOSTIC (seed 42, T 0.8; not the sealed result)", "table": table,
            "errors": errors}  # fmt: skip


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("inputs")
    i.add_argument("--gate", type=Path, required=True)
    i.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("check")
    c.add_argument("--inputs", type=Path, required=True)
    c.add_argument("--tokenizer", default="google/gemma-4-26B-A4B-it")
    r = sub.add_parser("run")
    r.add_argument("--inputs", type=Path, required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--tokenizer", default="google/gemma-4-26B-A4B-it")
    r.add_argument("--name", required=True)
    r.add_argument("--modes", required=True)
    r.add_argument("--serve-args", default="--moe-backend triton --max-model-len 8192 --max-num-seqs 512")
    r.add_argument("--port", type=int, default=8000)
    r.add_argument("--concurrency", type=int, default=768)
    r.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("score")
    s.add_argument("--inputs", type=Path, required=True)
    s.add_argument("--raw", type=Path, required=True)
    s.add_argument("--gate", type=Path, required=True)
    s.add_argument("--models", default="base,sft,f303,c303")
    s.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "inputs":
        sys.stdout.write(json.dumps(build_inputs(a.gate, a.out), indent=1) + "\n")
    elif a.cmd == "check":
        check(a.inputs, a.tokenizer)
    elif a.cmd == "run":
        run(a)
    else:
        res = score(a.inputs, a.raw, a.gate, a.models.split(","))
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=1, default=float) + "\n")
        sys.stdout.write(json.dumps(res["table"], indent=1, default=float)[:6000] + "\n")


if __name__ == "__main__":
    main()
