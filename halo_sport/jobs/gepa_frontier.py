""""Prompting cannot do it": GEPA prompt evolution on development M1 and the sealed base-prompting controls.

Post-hoc internal baseline experiment (Dec 12, 2026; NOT ``submission.yaml``'s ``eval_command``). Two H200 jobs, one
persistent vLLM 0.32.0 server each (the ``launch_final_eval.sh`` install), Base Gemma 4 only, thinking off, T = 0.8.

    # job 1 (development data only): GEPA on m1_gepa_train (60) + m1_gepa_val (100)
    python -m halo_sport.jobs.gepa_frontier gepa --inputs /inputs --model google/gemma-4-26B-A4B-it --out RAW
    # job 2 (sealed): M1 x {8-shot, reasoning, gepa_best} x seeds 42-44, then M3 gepa_best (+ reasoning) by budget
    python -m halo_sport.jobs.gepa_frontier sealed --inputs /inputs --model ... --out RAW --final-sealed-run
    # CPU: score a sealed raw dir (strict + lenient, paired clustered bootstrap vs f303 and base factored)
    python -m halo_sport.jobs.gepa_frontier score --raw RAW --out summary.json --final-sealed-run

Prompt modes (every one uses the item's own decision layout; ``prompts.SYSTEM`` is the registered base system prompt):
- ``factored``: the sealed base prompt (``prompts.render``), cap 400 (reference only; already measured).
- ``fewshot8``: the same factored system and user prompt, preceded by 8 engine-labelled development examples as
  user/assistant turns (answers in the factored ``<id> p= v= c=`` form; ``p`` is the engine's, ``v`` and ``c`` are the
  engine's divided by one common per-example scale so they fit the prompt's 0-1 range and the EV order is unchanged;
  then ``choice <engine best>``), cap 1024.
- ``reasoning``: the factored prompt with ``FORMAT`` ("Write nothing else") replaced by ``REASONING`` and the system
  prompt's "Answer directly." removed (it contradicts reasoning), cap 2048.
- ``gepa``: a GEPA candidate ``{"system", "instructions"}``: user = layout (+ the hidden-speed note on SportD) + the
  instructions, cap 2048.

Readouts: ``strict`` = ``prompts.parse_factored`` (every option's p/v/c line + ``choice``; a cut answer is invalid);
``lenient`` = ``transfer_eval.free_choice`` (the last ``choice <id>`` line, any prose before it). M1 scores an invalid
answer 0 (chance; the sealed M1 rule of ``m1m2.grade_factored``); M3 scores it as the worst option (SportD rule).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from halo_sport.eval import prompts, sealed

TEMPERATURE = 0.8
SEEDS = (42, 43, 44)
GEPA_SEED = 42
CAPS = {"factored": prompts.FACTORED_MAX_TOKENS, "fewshot8": 1024, "reasoning": 2048, "gepa": 2048}
REASONING = "Reason step by step before you answer. End with one last line: choice <id>."
SYSTEM_REASONING = prompts.SYSTEM.replace(" Answer directly.", "")
CHOICE_TAIL = "End with one last line: choice <id>."
N_GENERATIONS = 6
CHILDREN_PER_GEN = 3
N_FEEDBACK = 6
MUTATOR_CAP = 3072
MAX_INSTR_CHARS = 6000

PHYSICS = (
    "Work like a possession-value analyst, from the geometry in the table:\n"
    "1. For each pass option, find the nearest opponent to the ball's path and to the receiver. Estimate who arrives "
    "first: ball time is distance / ~15 m/s for a ground pass (slower and riskier when lofted); an opponent within "
    "~2 m of the path, or able to reach it first, makes interception likely. A receiver beyond the second-last "
    "defender when offside applies cannot receive the ball (p near 0).\n"
    "2. Value v: how much closer to goal and how much free space the receiver has (central, inside the box, facing "
    "goal is worth most; a backward pass to a free defender is worth little but is safe).\n"
    "3. Cost c: losing the ball deep in your own half, or with many teammates ahead of the ball, is expensive; "
    "losing it high up the pitch costs little.\n"
    "4. Shots: worth taking from inside ~18 m with a clear line; long shots and blocked lines have low p.\n"
    "5. EV = p*v - (1-p)*c for every option. Do not default to the safest option when a riskier one has higher EV, "
    "and do not chase upside when the risk makes EV worse.\n"
    "Reason briefly per option, then end with one last line: choice <id>."
)


def seed_candidates() -> list[dict]:
    """Generation 0: the 3 seed prompts named in the brief, all ending with ``choice <id>``, cap 2048."""
    return [
        {"name": "g0_factored", "system": prompts.SYSTEM,
         "instructions": "\n\n".join([prompts.FACTORED, prompts.DEFS, prompts.FORMAT])},
        {"name": "g0_reasoning_factored", "system": SYSTEM_REASONING,
         "instructions": "\n\n".join([prompts.FACTORED, prompts.DEFS, REASONING])},
        {"name": "g0_physics_ev_reasoning", "system": SYSTEM_REASONING, "instructions": PHYSICS},
    ]  # fmt: skip


def _layout(item: Mapping) -> str:
    return item["prompt"] + (("\n\n" + prompts.INTRO) if item.get("sportd") else "")


def render(item: Mapping, mode: str, fewshot: Sequence[Mapping] = (), cand: Mapping | None = None) -> tuple[list[dict], int]:
    """``(messages, cap)`` of one item in one mode."""
    if mode == "factored":
        s, u, cap = prompts.render(item, "factored")
        return [{"role": "system", "content": s}, {"role": "user", "content": u}], cap
    if mode == "fewshot8":
        msgs = [{"role": "system", "content": prompts.SYSTEM}]
        for ex in fewshot:
            msgs += [{"role": "user", "content": prompts.factored_user(ex["prompt"])},
                     {"role": "assistant", "content": ex["answer"]}]  # fmt: skip
        msgs.append({"role": "user", "content": prompts.factored_user(item["prompt"], bool(item.get("sportd")))})
        return msgs, CAPS[mode]
    if mode == "reasoning":
        u = "\n\n".join([_layout(item), prompts.FACTORED, prompts.DEFS, REASONING])
        return [{"role": "system", "content": SYSTEM_REASONING}, {"role": "user", "content": u}], CAPS[mode]
    if mode == "gepa":
        assert cand is not None
        return [{"role": "system", "content": cand["system"]},
                {"role": "user", "content": _layout(item) + "\n\n" + cand["instructions"]}], CAPS[mode]  # fmt: skip
    raise ValueError(mode)


def n_options(item: Mapping) -> int:
    return len(item["id_map"]) if "id_map" in item else len(item["truth"])


# ------------------------------------------------------------------------------------------------- readouts, CPU


def free_choice(text: str, k: int) -> int | None:
    from halo_sport.transfer_eval import free_choice as fc  # noqa: PLC0415

    return fc(text or "", k)


def strict_choice(text: str, k: int, finish_reason: str | None) -> int | None:
    if finish_reason == "length":
        return None
    got = prompts.parse_factored(text or "", k)
    return None if got is None else got["choice"]


def option_skill(ev: Sequence[float]) -> list[float]:
    m, mx = sum(ev) / len(ev), max(ev)
    den = mx - m
    return [1.0] * len(ev) if den <= 1e-9 else [(e - m) / den for e in ev]


def evs_of(item: Mapping) -> list[float]:
    """True EV per option id 1..K (M1: ``truth[i].ev``; M3: ``truth[id_map[i]].ev``)."""
    if "id_map" in item:
        return [item["truth"][item["id_map"][str(i)]]["ev"] for i in range(1, n_options(item) + 1)]
    return [t["ev"] for t in item["truth"]]


def grade(item: Mapping, comp: Mapping) -> dict:
    """Strict and lenient skill / top-1 of one completion (invalid: 0 on M1, worst option on M3)."""
    ev = evs_of(item)
    sk = option_skill(ev)
    k = len(ev)
    worst = min(sk) if item.get("sportd") else 0.0
    out = {}
    for name, c in (("strict", strict_choice(comp.get("text", ""), k, comp.get("finish_reason"))),
                    ("lenient", free_choice(comp.get("text", ""), k))):  # fmt: skip
        out[f"{name}_valid"] = float(c is not None)
        out[f"{name}_skill"] = sk[c - 1] if c else worst
        out[f"{name}_top1"] = float(bool(c) and ev[c - 1] >= max(ev) - 1e-12)
        out[f"{name}_choice"] = c
    out["cut"] = float(comp.get("finish_reason") == "length")
    out["completion_tokens"] = comp.get("completion_tokens", 0)
    return out


def aggregate(items: Sequence[Mapping], comps: Sequence[Mapping]) -> dict:
    by = {c["id"]: c for c in comps}
    gs = [grade(it, by.get(it["id"], {"text": "", "finish_reason": "missing"})) for it in items]
    n = len(gs)
    keys = ("strict_skill", "strict_top1", "strict_valid", "lenient_skill", "lenient_top1", "lenient_valid", "cut")
    out = {k: sum(g[k] for g in gs) / n for k in keys} | {"n": n}
    out["mean_completion_tokens"] = sum(g["completion_tokens"] for g in gs) / n
    out["free_choice_skill"], out["top1"], out["parse_coverage"] = (out["lenient_skill"], out["lenient_top1"],
                                                                    out["lenient_valid"])  # fmt: skip
    out["per_item"] = {it["id"]: g for it, g in zip(items, gs, strict=True)}
    return out


# ------------------------------------------------------------------------------------------------- sampling, job


class Sampler:
    def __init__(self, srv, tok, stop, concurrency: int = 128):
        self.srv, self.tok, self.stop, self.conc = srv, tok, stop, concurrency
        self.tokens = 0

    def ids(self, msgs: Sequence[Mapping]) -> list[int]:
        from halo_sport import evaluate as core  # noqa: PLC0415

        return list(self.tok(core.render_text(self.tok, msgs), add_special_tokens=False)["input_ids"])

    def run(self, reqs: Sequence[tuple[str, list[dict], int]], seed: int, temperature: float = TEMPERATURE) -> list[dict]:
        """``reqs`` = ``(id, messages, cap)``; seed ``seed * 100000 + k`` for request k (``final_eval``'s rule)."""
        from halo_sport.probe_models import _post  # noqa: PLC0415

        rendered = [self.ids(m) for _, m, _ in reqs]

        def ask(k: int) -> dict:
            rid, _, cap = reqs[k]
            body = {"model": self.srv.name, "prompt": rendered[k], "n": 1, "temperature": temperature,
                    "max_tokens": cap, "stop_token_ids": list(self.stop), "seed": seed * 100_000 + k}  # fmt: skip
            for attempt in range(3):
                try:
                    r = _post(f"{self.srv.base}/v1/completions", body)
                    c = r["choices"][0]
                    u = r.get("usage") or {}
                    return {"id": rid, "seed": seed, "text": c["text"], "finish_reason": c.get("finish_reason"),
                            "prompt_tokens": len(rendered[k]), "completion_tokens": int(u.get("completion_tokens", 0))}  # fmt: skip
                except Exception as e:  # noqa: BLE001
                    err = f"{type(e).__name__}: {e}"[:300]
                    time.sleep(2 * (attempt + 1))
            return {"id": rid, "seed": seed, "text": "", "finish_reason": "error", "error": err,
                    "prompt_tokens": len(rendered[k]), "completion_tokens": 0}  # fmt: skip

        with ThreadPoolExecutor(max_workers=self.conc) as ex:
            out = list(ex.map(ask, range(len(reqs))))
        self.tokens += sum(c["completion_tokens"] for c in out)
        return out


def _write(p: Path, rows: Sequence[Mapping]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def _rows(p: Path) -> list[dict]:
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def _log(msg: str) -> None:
    sys.stdout.write(f"GEPAF {time.strftime('%H:%M:%S')} {msg}\n")
    sys.stdout.flush()


def _server(args):
    from halo_sport import evaluate as core  # noqa: PLC0415

    return core.Server(args.model, args.tokenizer, args.serve_args, args.port, None, name="gepaf")


# ------------------------------------------------------------------------------------------------- GEPA, job 1

MUTATOR = """You are improving the instructions given to a language model that judges football (soccer) passing and \
shooting decisions. The model sees one moment as a text table (pitch coordinates, teammates, opponents, and a \
numbered OPTIONS list) followed by the instructions below. It must pick the option with the highest expected value \
as judged by a physics-based simulation engine (EV = p*v - (1-p)*c with p = success probability, v = value if it \
works, c = cost if it fails). Its answer is read ONLY from its last line `choice <id>`.

CURRENT SYSTEM PROMPT:
<<<
{system}
>>>

CURRENT INSTRUCTIONS:
<<<
{instructions}
>>>

On a training batch these instructions scored skill {skill:.3f} (1 = always the engine's best option, 0 = random, \
<0 = worse than random), top-1 {top1:.3f}, answer readable {cov:.3f}.

Below are concrete cases where the model chose wrong, with the model's own reasoning and the engine's feedback.
{feedback}

Study the failures: what did the model systematically misjudge (interceptions, offside, value of forward passes, \
shots, over-caution, arithmetic, format)? Write IMPROVED general instructions that fix these errors on new, unseen \
moments. Do not mention any specific case, coordinate or option number from above. Keep the answer format: the \
response must end with one last line `choice <id>`. Keep it under 400 words.

Answer in exactly this form:
<system>
...new system prompt (one or two sentences)...
</system>
<instructions>
...new instructions...
</instructions>"""

MERGE = """You are combining two sets of instructions for a language model that judges football passing and shooting \
decisions from a text table (it must pick the option with the highest expected value EV = p*v - (1-p)*c according to a \
physics simulation engine; its answer is read only from its last line `choice <id>`).

CANDIDATE A (skill {sa:.3f}, top-1 {ta:.3f}) SYSTEM:
<<<
{system_a}
>>>
CANDIDATE A INSTRUCTIONS:
<<<
{instr_a}
>>>

CANDIDATE B (skill {sb:.3f}, top-1 {tb:.3f}) SYSTEM:
<<<
{system_b}
>>>
CANDIDATE B INSTRUCTIONS:
<<<
{instr_b}
>>>

A wins on some moments and B on others. Write ONE set of instructions that keeps the useful guidance of both and \
drops what is redundant or harmful. The response must end with one last line `choice <id>`. Under 400 words.

Answer in exactly this form:
<system>
...
</system>
<instructions>
...
</instructions>"""

_TAG = {k: re.compile(rf"<{k}>\s*(.*?)\s*</{k}>", re.S) for k in ("system", "instructions")}


def parse_mutation(text: str) -> dict | None:
    from halo_sport.transfer_eval import _THINK_RE  # noqa: PLC0415

    t = _THINK_RE.sub("", text or "")
    got = {k: (m.group(1).strip() if (m := r.search(t)) else None) for k, r in _TAG.items()}
    if not got["instructions"] or len(got["instructions"]) < 40:
        return None
    instr = got["instructions"][:MAX_INSTR_CHARS]
    if not re.search(r"choice\s*<id>", instr, re.I):
        instr = instr.rstrip() + "\n" + CHOICE_TAIL
    system = (got["system"] or SYSTEM_REASONING)[:800]
    return {"system": system, "instructions": instr}


def feedback_block(items: Sequence[Mapping], res: Mapping, comps: Mapping[str, Mapping], rng: random.Random) -> str:
    """Up to ``N_FEEDBACK`` wrong answers (the worst regret first, then random): the item's OPTIONS table, the model's
    answer (trimmed), and the engine's p, v, c, EV and obstacle tag per option."""
    wrong = [it for it in items if res["per_item"][it["id"]]["lenient_top1"] < 1]
    rng.shuffle(wrong)
    wrong.sort(key=lambda it: res["per_item"][it["id"]]["lenient_skill"])
    blocks = []
    for it in wrong[:N_FEEDBACK]:
        g = res["per_item"][it["id"]]
        ev = evs_of(it)
        best = max(range(len(ev)), key=lambda i: ev[i]) + 1
        opts = it["prompt"][it["prompt"].find("OPTIONS"):]
        ans = (comps[it["id"]].get("text") or "").strip()
        ans = ans if len(ans) <= 1400 else ans[:600] + "\n[...]\n" + ans[-700:]
        eng = "\n".join(
            f"  option {i}: p={t['p']:.2f} v={t['v']:.2f} c={t['c']:.2f} EV={t['ev']:+.2f} obstacle={t.get('obstacle', '?')}"
            f" downside={t.get('downside', '?')}{'  (shot)' if t.get('is_shot') else ''}"
            for i, t in enumerate(it["truth"], 1)
        )
        ch = g["lenient_choice"]
        why = "no readable `choice <id>` line" if ch is None else f"chose option {ch} (EV {ev[ch - 1]:+.2f})"
        kind = "pass trap (the safe-looking pass is wrong)" if it.get("kind") == "trap" else "safe choice"
        blocks.append(f"--- CASE ({kind}{', offside applies' if it.get('offside') else ''})\n{opts}\n"
                      f"MODEL ANSWER:\n{ans}\nFEEDBACK: the model {why}; the engine's best is option {best} "
                      f"(EV {ev[best - 1]:+.2f}).\nENGINE TRUTH:\n{eng}")  # fmt: skip
    return "\n\n".join(blocks) if blocks else "(no failures on this batch)"


def dominates(a: Mapping, b: Mapping, keys=("free_choice_skill", "top1", "parse_coverage")) -> bool:
    return all(a[k] >= b[k] for k in keys) and any(a[k] > b[k] for k in keys)


def pareto(cands: Sequence[Mapping]) -> list[Mapping]:
    return [c for c in cands if not any(dominates(o["train"], c["train"]) for o in cands if o is not c)]


def instance_front(cands: Sequence[Mapping], items: Sequence[Mapping]) -> dict[str, int]:
    """GEPA's per-instance Pareto set: how many training items each candidate is (one of) the best on."""
    cnt = dict.fromkeys((c["name"] for c in cands), 0)
    for it in items:
        best = max(c["train"]["per_item"][it["id"]]["lenient_skill"] for c in cands)
        for c in cands:
            if c["train"]["per_item"][it["id"]]["lenient_skill"] >= best - 1e-12:
                cnt[c["name"]] += 1
    return cnt


def _brief(res: Mapping) -> dict:
    return {k: round(v, 4) for k, v in res.items() if k != "per_item" and isinstance(v, float)} | {"n": res["n"]}


def run_gepa(args) -> None:
    from transformers import AutoTokenizer  # noqa: PLC0415

    from halo_sport import evaluate as core  # noqa: PLC0415

    inputs, raw = Path(args.inputs), Path(args.out)
    raw.mkdir(parents=True, exist_ok=True)
    train, val = _rows(inputs / "m1_gepa_train.jsonl"), _rows(inputs / "m1_gepa_val.jsonl")
    sealed.check_matches({r["match"] for r in train + val})  # development only: refuses any held-out match
    man = json.loads((inputs / "manifest.json").read_text())
    for name in ("m1_gepa_train.jsonl", "m1_gepa_val.jsonl"):
        h = hashlib.sha256((inputs / name).read_bytes()).hexdigest()
        if h != man["sha256"][name]:
            raise SystemExit(f"{name} sha256 {h} != manifest")
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    stop = core.stop_ids(tok)
    rng = random.Random(GEPA_SEED)
    hist: dict = {"config": {"generations": N_GENERATIONS, "children_per_gen": CHILDREN_PER_GEN, "temperature":
                  TEMPERATURE, "seed": GEPA_SEED, "cap": CAPS["gepa"], "mutator": "Base Gemma 4 itself (thinking off, "
                  "T = 1.0)", "objectives": ["free_choice_skill", "top1", "parse_coverage"], "selection":
                  "highest m1_gepa_val free_choice_skill among candidates ever on the train Pareto front",
                  "n_train": len(train), "n_val": len(val), "budget_s": args.budget_s}, "generations": []}  # fmt: skip
    t0 = time.time()
    cands: list[dict] = []
    with _server(args) as srv:
        _log(f"server up {srv.seconds_start:.0f} s")
        hist["server_start_s"] = round(srv.seconds_start, 1)
        smp = Sampler(srv, tok, stop, args.concurrency)

        def evaluate(c: dict, items: Sequence[Mapping], split: str) -> dict:
            reqs = [(it["id"], *render(it, "gepa", cand=c)) for it in items]
            comps = smp.run(reqs, GEPA_SEED)
            _write(raw / "gepa_raw" / f"{c['name']}.{split}.jsonl", comps)
            res = aggregate(items, comps)
            res["_comps"] = {x["id"]: x for x in comps}
            return res

        def score_val(front: Sequence[dict]) -> None:
            for c in front:
                if "val" not in c:
                    c["val"] = evaluate(c, val, "val")
                    _log(f"val {c['name']}: {_brief(c['val'])}")

        for c in seed_candidates():
            c |= {"generation": 0, "parents": []}
            c["train"] = evaluate(c, train, "train")
            cands.append(c)
            _log(f"train {c['name']}: {_brief(c['train'])}")
        front = pareto(cands)
        score_val(front)
        hist["generations"].append(_gen_record(0, cands, front, [c["name"] for c in cands], time.time() - t0))
        for g in range(1, N_GENERATIONS + 1):
            if time.time() - t0 > args.budget_s:
                _log(f"budget {args.budget_s} s reached before generation {g}: stopping")
                hist["stopped_early"] = {"before_generation": g, "elapsed_s": round(time.time() - t0, 1)}
                break
            counts = instance_front(cands, train)
            pool = [c for c in cands if counts[c["name"]] > 0]
            weights = [counts[c["name"]] for c in pool]
            meta_reqs, meta = [], []
            for j in range(CHILDREN_PER_GEN):
                if j == CHILDREN_PER_GEN - 1 and len(pool) >= 2 and g >= 2:  # GEPA merge (system-aware crossover)
                    a, b = rng.sample(sorted(pool, key=lambda c: -c["train"]["free_choice_skill"])[:4], 2)
                    txt = MERGE.format(sa=a["train"]["free_choice_skill"], ta=a["train"]["top1"], system_a=a["system"],
                                       instr_a=a["instructions"], sb=b["train"]["free_choice_skill"],
                                       tb=b["train"]["top1"], system_b=b["system"], instr_b=b["instructions"])  # fmt: skip
                    meta.append(("merge", [a["name"], b["name"]]))
                else:  # reflective mutation of a parent drawn from the per-instance Pareto set
                    p = rng.choices(pool, weights=weights)[0]
                    fb = feedback_block(train, p["train"], p["train"]["_comps"], rng)
                    txt = MUTATOR.format(system=p["system"], instructions=p["instructions"],
                                         skill=p["train"]["free_choice_skill"], top1=p["train"]["top1"],
                                         cov=p["train"]["parse_coverage"], feedback=fb)  # fmt: skip
                    meta.append(("mutate", [p["name"]]))
                meta_reqs.append((f"g{g}_m{j}", [{"role": "user", "content": txt}], MUTATOR_CAP))
            outs = smp.run(meta_reqs, GEPA_SEED * 1000 + g, temperature=1.0)
            _write(raw / "gepa_raw" / f"g{g}.mutator.jsonl",
                   [o | {"op": m[0], "parents": m[1], "prompt": r[1][0]["content"]} for o, m, r in zip(outs, meta, meta_reqs, strict=True)])  # fmt: skip
            children = []
            for j, (o, (op, par)) in enumerate(zip(outs, meta, strict=True)):
                mut = parse_mutation(o["text"])
                if mut is None:
                    _log(f"g{g} child {j}: mutator output unparsable, skipped")
                    continue
                c = mut | {"name": f"g{g}_{op}{j}", "generation": g, "parents": par, "op": op}
                c["train"] = evaluate(c, train, "train")
                _log(f"train {c['name']} ({op} of {par}): {_brief(c['train'])}")
                children.append(c)
            cands += children
            front = pareto(cands)
            score_val(front)
            hist["generations"].append(_gen_record(g, cands, front, [c["name"] for c in children], time.time() - t0))
            _dump(raw, hist, cands)
    best = max((c for c in cands if "val" in c), key=lambda c: (c["val"]["free_choice_skill"], c["val"]["top1"]))
    hist["gepa_best"] = best["name"]
    hist["wall_s"] = round(time.time() - t0, 1)
    hist["completion_tokens"] = smp.tokens
    _dump(raw, hist, cands)
    (raw / "gepa_best_prompt.json").write_text(json.dumps(
        {"name": best["name"], "system": best["system"], "instructions": best["instructions"], "cap": CAPS["gepa"],
         "generation": best["generation"], "parents": best["parents"], "train": _brief(best["train"]),
         "val": _brief(best["val"]), "selection": hist["config"]["selection"]}, indent=1, ensure_ascii=False) + "\n")  # fmt: skip
    _log(f"GEPA_BEST {best['name']} val {_brief(best['val'])}")


def _gen_record(g: int, cands, front, new, elapsed) -> dict:
    return {"generation": g, "new": new, "elapsed_s": round(elapsed, 1),
            "front": [c["name"] for c in front],
            "best_train_skill": max(c["train"]["free_choice_skill"] for c in cands),
            "best_val_skill_so_far": max((c["val"]["free_choice_skill"] for c in cands if "val" in c), default=None),
            "best_val_name_so_far": max((c for c in cands if "val" in c), key=lambda c: c["val"]["free_choice_skill"])["name"]}  # fmt: skip


def _dump(raw: Path, hist: Mapping, cands: Sequence[Mapping]) -> None:
    out = dict(hist) | {"candidates": [
        {k: v for k, v in c.items() if k not in ("train", "val")} | {"train": _brief(c["train"])}
        | ({"val": _brief(c["val"])} if "val" in c else {}) for c in cands]}  # fmt: skip
    (raw / "gepa_history.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")


# ------------------------------------------------------------------------------------------------- sealed, job 2

M1_PLAN = (("m1", "fewshot8", SEEDS), ("m1", "reasoning", SEEDS), ("m1", "gepa", SEEDS))
M3_PLAN = (("m3", "gepa", (42,)), ("m3", "gepa", (43, 44)), ("m3", "reasoning", (42,)), ("m3", "reasoning", (43, 44)))


def complete(path: Path, items: Sequence[Mapping]) -> bool:
    if not path.exists():
        return False
    got = {r["id"] for r in _rows(path) if r.get("finish_reason") != "error"}
    return got >= {r["id"] for r in items}


def run_sealed(args) -> None:
    from transformers import AutoTokenizer  # noqa: PLC0415

    from halo_sport import evaluate as core  # noqa: PLC0415

    if not sealed.final_run_allowed(args.final_sealed_run):
        raise sealed.SealedError("gepa_frontier sealed reads sealed sets: --final-sealed-run with HALO_FINAL_EVAL=1")
    inputs, raw = Path(args.inputs), Path(args.out)
    raw.mkdir(parents=True, exist_ok=True)
    man = json.loads((inputs / "manifest.json").read_text())
    for name, h in man["sha256"].items():
        got = hashlib.sha256((inputs / name).read_bytes()).hexdigest()
        if got != h:
            raise SystemExit(f"{name} sha256 {got} != manifest {h}")
    sets = {"m1": _rows(inputs / "m1.jsonl"), "m3": _rows(inputs / "m3.jsonl")}
    fewshot = json.loads((inputs / "fewshot_8.json").read_text())["examples"]
    cand = json.loads((inputs / "gepa_best_prompt.json").read_text())
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    stop = core.stop_ids(tok)
    times: dict = {"budget_s": args.budget_s}
    t0 = time.time()
    try:
        with _server(args) as srv:
            times["server_start_s"] = round(srv.seconds_start, 1)
            _log(f"server up {srv.seconds_start:.0f} s")
            smp = Sampler(srv, tok, stop, args.concurrency)
            for name, mode, seeds in (*M1_PLAN, *M3_PLAN):
                for seed in seeds:
                    f = raw / f"{name}.{mode}.seed{seed}.jsonl"
                    if complete(f, sets[name]):
                        _log(f"{name} {mode} seed {seed}: kept (complete)")
                        continue
                    if name == "m3" and time.time() - t0 > args.budget_s:
                        _log(f"{name} {mode} seed {seed}: SKIPPED (budget {args.budget_s} s reached)")
                        times.setdefault("skipped", []).append(f"{name}.{mode}.seed{seed}")
                        continue
                    ts = time.time()
                    reqs = [(it["id"], *render(it, mode, fewshot, cand)) for it in sets[name]]
                    comps = smp.run(reqs, seed)
                    _write(f, comps)
                    n_err = sum(c["finish_reason"] == "error" for c in comps)
                    tm = {"n": len(comps), "wall_s": round(time.time() - ts, 1), "errors": n_err,
                          "cut": sum(c["finish_reason"] == "length" for c in comps),
                          "completion_tokens": sum(c["completion_tokens"] for c in comps)}  # fmt: skip
                    tm["tok_per_s"] = round(tm["completion_tokens"] / max(tm["wall_s"], 1e-6), 1)
                    times[f"{name}.{mode}.seed{seed}"] = tm
                    agg = aggregate(sets[name], comps)
                    _log(f"{name} {mode} seed {seed}: {json.dumps(tm)} lenient_skill {agg['lenient_skill']:+.3f} "
                         f"strict_skill {agg['strict_skill']:+.3f} coverage {agg['lenient_valid']:.3f}")  # fmt: skip
                    if n_err > 0.2 * len(comps):
                        raise RuntimeError(f"{name} {mode} seed {seed}: {n_err} errors")
    except (Exception, SystemExit) as e:  # noqa: BLE001
        times["error"] = f"{type(e).__name__}: {e}"
        _log(f"FAILED {times['error']}")
    times["wall_s"] = round(time.time() - t0, 1)
    (raw / "times.json").write_text(json.dumps(times, indent=1) + "\n")
    if "error" in times:
        raise SystemExit(3)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("gepa", "sealed"):
        p = sub.add_parser(name)
        p.add_argument("--inputs", required=True)
        p.add_argument("--model", default="google/gemma-4-26B-A4B-it")
        p.add_argument("--tokenizer", default="google/gemma-4-26B-A4B-it")
        p.add_argument("--out", required=True)
        p.add_argument("--serve-args", default="--max-model-len 16384 --gpu-memory-utilization 0.92 --enable-prefix-caching")
        p.add_argument("--port", type=int, default=8000)
        p.add_argument("--concurrency", type=int, default=192)
        p.add_argument("--budget-s", type=float, default=900.0)
        p.add_argument(sealed.CLI_FLAG, dest="final_sealed_run", action="store_true")
    args = ap.parse_args(argv)
    (run_gepa if args.cmd == "gepa" else run_sealed)(args)
    _ = math


if __name__ == "__main__":
    main()
