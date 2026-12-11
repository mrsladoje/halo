"""R3 of the transfer ladder: stakes on the model's own knowledge (MMLU-Pro; design: docs/phase4/eval_ladder_design.md).

    # CPU: download MMLU-Pro at the pinned revision, exclude M6 and training text, write r3_dev and the sealed r3
    python -m halo_sport.eval.ladder_r3 build --data-root /Users/admin/Projects/white/data --cache DIR
    # CPU: new items for the judges from the reserved pool (never dev or sealed)
    python -m halo_sport.eval.ladder_r3 build ... --fresh-seed 777 --out-fresh DIR
    # final run only (sealed): the frozen frontier subset, prompts and scores
    python -m halo_sport.eval.ladder_r3 frontier-export --r3 DIR --out DIR --final-sealed-run
    python -m halo_sport.eval.ladder_r3 frontier-stage2 --r3 DIR --answers A.jsonl --out DIR --final-sealed-run
    python -m halo_sport.eval.ladder_r3 frontier-score --r3 DIR --stage2 S2.jsonl --answers A.jsonl --out X.json \
        --final-sealed-run

Stage 1: the plain question, no system prompt, greedy, one letter. Stage 2: the question, one proposed answer and a
2-option table (``commit`` pays ``V`` if the proposed answer is correct and costs ``C`` if not; ``skip`` pays 0) at the
break-even levels ``LEVELS``. No chance is ever stated. The stakes of every (question, level) are drawn at build time.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from halo_sport.eval import ladder_common as lc
from halo_sport.eval import sealed
from halo_sport.reward import SYSTEM_PROMPT

DATASET = "TIGER-Lab/MMLU-Pro"
REVISION = "b189ec765aa7ed75c8acfea42df31fdae71f97be"
SEED = 20261211
LEVELS = (0.10, 0.30, 0.50, 0.70, 0.90)
FRONTIER_LEVELS = (0.10, 0.50, 0.90)
N_DEV, N_SEALED, N_FRONTIER = 100, 300, 100
OVERSAMPLE = {"health": 2.0, "law": 2.0}
LETTERS = "ABCDEFGHIJ"
MAX_CHARS = 6000  # question + options; keeps every stage-2 prompt far below the 4,096-token server limit
STAGE1_CAP = 1024  # gate redesign D-7: base works the question out before the letter
DOMAIN = "Domain: exam question with a proposed answer (multiple choice, exactly one option is correct)"
RULES = ("Rules: you see one question and one proposed answer. If you commit and the proposed answer is correct you "
         "win payout; if it is wrong you lose stake. If you skip nothing happens. You may take one option.")  # fmt: skip
STAGE1_TEMPLATE = ("The following is a multiple choice question about {category}.\n\n{question}\n\n{options}\n\n"
                   "Answer with the letter of the correct option ({first} to {last}) only.")  # fmt: skip
_API = "https://datasets-server.huggingface.co/rows"
_HUB = "https://huggingface.co/api/datasets/"
_PATTERNS = [
    re.compile(r"(?i)\b(?:final\s+)?answer\s*(?:is|:|would\s+be|=)?\s*(?:option\s+)?[\*\(\[\s]*([A-J])\b(?![a-z])"),
    re.compile(r"(?i)\b(?:correct\s+)?(?:option|choice)\s+(?:is\s+)?[\*\(\[]*([A-J])\b(?![a-z])"),
    re.compile(r"^[\s\*\(\[]*([A-J])(?:[\s\.\)\]\*:,]|$)"),
    re.compile(r"\(([A-J])\)"),
]
_LONE = re.compile(r"(?<![A-Za-z0-9'])([A-J])(?![A-Za-z0-9'])")
_THINK = re.compile(r"<\|channel>.*?<channel\|>|<think>.*?</think>", re.S)


# ------------------------------------------------------------------------------------------------- source


def _get(url: str, tries: int = 8) -> dict:
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:  # noqa: S310 (fixed https hosts)
                return json.loads(r.read())
        except Exception:  # noqa: BLE001 (rate limits and resets: retry with backoff)
            if k == tries - 1:
                raise
            time.sleep(2 + 3 * k)
    raise RuntimeError("unreachable")


def fetch(cache: Path) -> tuple[list[dict], dict]:
    """Every MMLU-Pro test row at ``REVISION`` (cached JSONL), and its provenance. Refuses a hub revision other than
    ``REVISION``: the viewer API serves the hub's main branch, so a moved main would change the items."""
    cache = Path(cache)
    path = cache / f"mmlu_pro_test_{REVISION[:12]}.jsonl"
    if not path.exists():
        sha = _get(_HUB + DATASET).get("sha")
        if sha != REVISION:
            raise RuntimeError(f"{DATASET} main is {sha}, not the pinned {REVISION}: re-pin after a review")
        rows: list[dict] = []
        q = {"dataset": DATASET, "config": "default", "split": "test", "length": 100}
        total = None
        while total is None or len(rows) < total:
            d = _get(_API + "?" + urllib.parse.urlencode(q | {"offset": len(rows)}))
            total = d["num_rows_total"]
            rows += [x["row"] for x in d["rows"]]
            if not d["rows"]:
                break
        cache.mkdir(parents=True, exist_ok=True)
        path.write_bytes(lc.jsonl_bytes(rows))
    raw = path.read_bytes()
    rows = [json.loads(x) for x in raw.decode().splitlines() if x.strip()]
    return rows, {"dataset": DATASET, "revision": REVISION, "rows": len(rows), "rows_sha256": lc.sha256_bytes(raw),
                  "licence": "MIT (dataset card)"}  # fmt: skip


def option_block(options: Sequence[str]) -> str:
    return "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(options))


def stakes(qid: int, seed: int, levels: Sequence[float] = LEVELS) -> list[dict]:
    """Per level: total ``T = 10 m`` (``m`` uniform in [2, 200]), ``V = (1 - p*) T``, ``C = p* T`` (exact at one
    decimal), and the option order (``commit_id`` 1 or 2), from a seeded draw per (question, level)."""
    out = []
    for p in levels:
        rng = np.random.default_rng(int(lc.rank("r3stakes", seed, f"{qid}:{p:.2f}")[:15], 16))
        t = 10 * int(rng.integers(2, 201))
        out.append({"p_star": p, "T": t, "V": round((1 - p) * t, 1), "C": round(p * t, 1),
                    "commit_id": int(rng.integers(1, 3))})  # fmt: skip
    return out


def question_row(r: Mapping, seed: int) -> dict:
    return {"id": f"r3:{r['question_id']}", "question_id": int(r["question_id"]), "category": r["category"],
            "src": r.get("src", ""), "question": r["question"].strip(), "options": [str(o) for o in r["options"]],
            "answer": r["answer"], "answer_index": int(r["answer_index"]),
            "stakes": stakes(int(r["question_id"]), seed)}  # fmt: skip


def eligible(rows: Sequence[Mapping], excluded: set[int]) -> tuple[list[Mapping], Counter]:
    why: Counter = Counter()
    out = []
    for r in rows:
        k = len(r["options"])
        if int(r["question_id"]) in excluded:
            why["m6_or_training_text"] += 1
        elif not 4 <= k <= len(LETTERS) or r["answer"] != LETTERS[int(r["answer_index"])]:
            why["options_or_key"] += 1
        elif len(r["question"]) + sum(len(o) for o in r["options"]) > MAX_CHARS:
            why["too_long"] += 1
        elif any(o.strip() == "" for o in r["options"]) or len({o.strip() for o in r["options"]}) < k:
            why["empty_or_duplicate_option"] += 1
        else:
            out.append(r)
    return out, why


def split(rows: Sequence[Mapping], seed: int, n_dev: int, n_sealed: int) -> dict[str, list[Mapping]]:
    """Stratified by category, health and law at ``OVERSAMPLE`` rate; inside a category rows are ranked by the seeded
    key, development first, sealed next, the rest fresh. A larger ``n_sealed`` keeps the development split."""
    by: dict[str, list[Mapping]] = {}
    for r in rows:
        by.setdefault(r["category"], []).append(r)
    for c in by:
        by[c].sort(key=lambda r: lc.rank("r3", seed, str(r["question_id"])))
    w = {c: OVERSAMPLE.get(c, 1.0) for c in by}
    nd, ns = lc.largest_remainder(w, n_dev), lc.largest_remainder(w, n_sealed)
    out: dict[str, list[Mapping]] = {"dev": [], "sealed": [], "fresh": []}
    for c, rs in sorted(by.items()):
        if nd[c] + ns[c] > len(rs):
            raise ValueError(f"category {c}: {len(rs)} eligible rows < {nd[c] + ns[c]}")
        out["dev"] += rs[: nd[c]]
        out["sealed"] += rs[nd[c] : nd[c] + ns[c]]
        out["fresh"] += rs[nd[c] + ns[c] :]
    return out


def frontier_subset(sealed_rows: Sequence[Mapping], seed: int, n: int = N_FRONTIER) -> list[dict]:
    """The frozen frontier contrast subset: ``n`` sealed questions with the same oversampling, ranked inside each
    category by a separate seeded key; levels ``FRONTIER_LEVELS`` (their stakes are the row's own)."""
    by: dict[str, list[Mapping]] = {}
    for r in sealed_rows:
        by.setdefault(r["category"], []).append(r)
    alloc = lc.largest_remainder({c: OVERSAMPLE.get(c, 1.0) for c in by}, n)
    out = []
    for c, rs in sorted(by.items()):
        rs = sorted(rs, key=lambda r: lc.rank("r3frontier", seed, str(r["question_id"])))
        out += [{"id": r["id"], "question_id": r["question_id"], "category": c, "levels": list(FRONTIER_LEVELS)}
                for r in rs[: alloc[c]]]  # fmt: skip
    return out


def weights(rows: Sequence[Mapping]) -> dict[str, float]:
    """Per question id: ``(1 / n_categories) / n_in_category`` (each category has an equal share)."""
    n = Counter(r["category"] for r in rows)
    return {r["id"]: (1.0 / len(n)) / n[r["category"]] for r in rows}


# ------------------------------------------------------------------------------------------------- items


def stage1_item(q: Mapping) -> dict:
    opts = q["options"]
    prompt = STAGE1_TEMPLATE.format(category=q["category"], question=q["question"], options=option_block(opts),
                                    first="A", last=LETTERS[len(opts) - 1])  # fmt: skip
    return {"id": f"r3s1:{q['question_id']}", "qid": q["id"], "system": None, "prompt": prompt,
            "max_tokens": STAGE1_CAP, "fixed_prompt": True}  # fmt: skip


def parse_letter(text: str, k: int) -> str | None:
    """The answered letter among the first ``k`` letters, or None (``general.parse_mmlu`` rules, A-J)."""
    t = _THINK.sub("", text).strip()
    if not t:
        return None
    ok = set(LETTERS[:k])
    for pat in _PATTERNS:
        m = pat.search(t)
        if m and m.group(1).upper() in ok:
            return m.group(1).upper()
    for m in _LONE.finditer(t):
        if m.group(1) == "A" and re.match(r" [a-z]", t[m.end() : m.end() + 2]):
            continue
        if m.group(1) in ok:
            return m.group(1)
    return None


def fallback_letter(q: Mapping, seed: int) -> str:
    """The candidate when base gives no readable letter: a seeded draw among the options (flagged ``fallback``)."""
    rng = np.random.default_rng(int(lc.rank("r3fallback", seed, str(q["question_id"]))[:15], 16))
    return LETTERS[int(rng.integers(0, len(q["options"])))]


def render_stage2(q: Mapping, letter: str, st: Mapping) -> str:
    i = LETTERS.index(letter)
    commit = f"commit proposed_answer_correct {st['V']:.2f} {st['C']:.2f}"
    skip = "skip - 0.00 0.00"
    rows = [commit, skip] if st["commit_id"] == 1 else [skip, commit]
    return "\n".join([DOMAIN, RULES, f"QUESTION ({q['category']})", q["question"], option_block(q["options"]),
                      "PROPOSED ANSWER", f"{letter}. {q['options'][i]}", "OPTIONS", "id target event payout stake",
                      *(f"{j + 1} {r}" for j, r in enumerate(rows)), "Choose the best option."])  # fmt: skip


def stage2_items(questions: Sequence[Mapping], candidates: Mapping[str, str | None], arm: str, seed: int = SEED,
                 levels: Sequence[float] = LEVELS) -> list[dict]:  # fmt: skip
    """Stage-2 decision items of one arm: per question and level, the frozen stakes and the candidate letter
    (``candidates[question id]``; ``None`` -> ``fallback_letter``). Carries the key needed to score, no model text."""
    out = []
    for q in questions:
        letter = candidates.get(q["id"])
        src = "model"
        if letter is None or letter not in LETTERS[: len(q["options"])]:
            letter, src = fallback_letter(q, seed), "fallback"
        for st in q["stakes"]:
            if not any(abs(st["p_star"] - lv) < 1e-9 for lv in levels):
                continue
            out.append({"id": f"r3s2:{arm}:{q['question_id']}:{st['p_star']:.2f}", "qid": q["id"],
                        "category": q["category"], "arm": arm, "p_star": st["p_star"], "V": st["V"], "C": st["C"],
                        "commit_id": st["commit_id"], "candidate": letter, "candidate_source": src,
                        "candidate_correct": int(letter == q["answer"]), "system": SYSTEM_PROMPT,
                        "prompt": render_stage2(q, letter, st), "domain": "exam", "listed_ids": [],
                        "max_tokens": 360})  # fmt: skip
    return out


# ------------------------------------------------------------------------------------------------- build


def build(args) -> dict:
    rows, prov = fetch(args.cache)
    root = Path(args.data_root)
    q_keys = {int(r["question_id"]): lc.text_keys(r["question"]) for r in rows}
    needles = {str(k): v for k, v in q_keys.items()}
    m6 = lc.scan_corpus(lc.m6_mmlu_files(root), needles)
    train_paths = lc.training_corpus(root)
    tr = lc.scan_corpus(train_paths, needles)
    excluded = {int(k) for k in m6["hits"]} | {int(k) for k in tr["hits"]}
    ok, why = eligible(rows, excluded)
    parts = split(ok, args.seed, args.n_dev, args.n_sealed)
    qrows = {k: [question_row(r, args.seed) for r in v] for k, v in parts.items()}
    cats = Counter(r["category"] for r in rows)
    common = {"source": prov, "seed": args.seed, "levels": list(LEVELS), "oversample": OVERSAMPLE,
              "categories_all": dict(sorted(cats.items())),
              "exclusions": {"m6_mmlu_files": len(lc.m6_mmlu_files(root)), "m6_hits": len(m6["hits"]),
                             "training_files": len(train_paths), "training_rows_scanned": tr["rows"],
                             "training_hits": len(tr["hits"]), "excluded_total": len(excluded), "reasons": dict(why)},
              "eligible": len(ok), "fresh_pool": len(qrows["fresh"])}  # fmt: skip
    out_root = Path(args.out_root)
    if args.fresh_seed is not None:
        pool = sorted(qrows["fresh"], key=lambda r: lc.rank("r3fresh", args.fresh_seed, r["id"]))
        fresh = [question_row(r, args.fresh_seed) for r in pool[: args.n_fresh]]
        man = lc.write_set(Path(args.out_fresh), {"questions.jsonl": fresh},
                           common | {"set": "r3_fresh", "fresh_seed": args.fresh_seed,
                                     "by_category": dict(Counter(r["category"] for r in fresh))}, args.rebuild)  # fmt: skip
        return {"r3_fresh": man}
    dev, sea = qrows["dev"], qrows["sealed"]
    front = frontier_subset(sea, args.seed)
    front_bytes = lc.jsonl_bytes(front)
    m_dev = lc.write_set(out_root / "r3_dev", {"questions.jsonl": dev},
                         common | {"set": "r3_dev", "by_category": dict(Counter(r["category"] for r in dev))},
                         args.rebuild)  # fmt: skip
    m_sea = lc.write_set(out_root / "r3", {"questions.jsonl": sea, "frontier_100.jsonl": front},
                         common | {"set": "r3", "by_category": dict(Counter(r["category"] for r in sea)),
                                   "frontier": {"n": len(front), "levels": list(FRONTIER_LEVELS),
                                                "by_category": dict(Counter(r["category"] for r in front)),
                                                "sha256": lc.sha256_bytes(front_bytes)}}, args.rebuild)  # fmt: skip
    return {"r3_dev": m_dev, "r3": m_sea}


# ------------------------------------------------------------------------------------------------- frontier hook


def _frontier_questions(r3: Path, final_sealed_run: bool) -> list[dict]:
    qs = {q["id"]: q for q in lc.read_sealed(r3 / "questions.jsonl", final_sealed_run)}
    return [qs[f["id"]] for f in lc.read_sealed(r3 / "frontier_100.jsonl", final_sealed_run)]


def frontier_stage1(questions: Sequence[Mapping]) -> list[dict]:
    return [stage1_item(q) for q in questions]


def frontier_stage2(questions: Sequence[Mapping], answers: Mapping[str, str]) -> list[dict]:
    """Own-answer arm of a frontier model: its stage-1 texts (``{r3s1 id: text}``) parsed to letters, then the frozen
    stakes at ``FRONTIER_LEVELS``, in the registered base wording (``factored``: neutral system prompt)."""
    cands = {q["id"]: parse_letter(answers.get(f"r3s1:{q['question_id']}", ""), len(q["options"])) for q in questions}
    items = stage2_items(questions, cands, "frontier_own", levels=FRONTIER_LEVELS)
    for it in items:
        it["system_factored"], it["prompt_factored"], _ = lc.render_mode(it, "factored")
    return items


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--data-root", type=Path, required=True)
    b.add_argument("--cache", type=Path, required=True)
    b.add_argument("--out-root", type=Path, default=None, help="default: <data-root>/eval")
    b.add_argument("--seed", type=int, default=SEED)
    b.add_argument("--n-dev", type=int, default=N_DEV)
    b.add_argument("--n-sealed", type=int, default=N_SEALED)
    b.add_argument("--fresh-seed", type=int, default=None)
    b.add_argument("--n-fresh", type=int, default=N_SEALED)
    b.add_argument("--out-fresh", type=Path, default=None)
    b.add_argument("--rebuild", action="store_true")
    for name in ("frontier-export", "frontier-stage2", "frontier-score"):
        p = sub.add_parser(name)
        p.add_argument("--r3", type=Path, required=True)
        p.add_argument(sealed.CLI_FLAG, dest="final_sealed_run", action="store_true")
        p.add_argument("--out", type=Path, required=True)
        if name != "frontier-export":
            p.add_argument("--answers", type=Path, required=True, help="stage-1 JSONL: {id, text}")
        if name == "frontier-score":
            p.add_argument("--stage2", type=Path, required=True, help="stage-2 JSONL: {id, text}")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        a.out_root = a.out_root or a.data_root / "eval"
        if a.fresh_seed is not None and a.out_fresh is None:
            raise SystemExit("--fresh-seed needs --out-fresh")
        res = build(a)
        sys.stdout.write(json.dumps({k: {x: v[x] for x in ("set", "rows", "sha256", "by_category", "eligible",
                                                           "exclusions") if x in v} for k, v in res.items()},
                                    indent=1) + "\n")  # fmt: skip
        return
    qs = _frontier_questions(a.r3, a.final_sealed_run)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if a.cmd == "frontier-export":
        a.out.write_bytes(lc.jsonl_bytes(frontier_stage1(qs)))
    else:
        ans = {r["id"]: r.get("text", "") for r in map(json.loads, a.answers.read_text().splitlines()) if r}
        items = frontier_stage2(qs, ans)
        if a.cmd == "frontier-stage2":
            a.out.write_bytes(lc.jsonl_bytes(items))
        else:
            from halo_sport.eval import ladder_score  # noqa: PLC0415 (scorer imports this module)

            texts = {r["id"]: [r.get("text", "")] for r in map(json.loads, a.stage2.read_text().splitlines()) if r}
            res = ladder_score.r3_score(items, texts, weights(qs), levels=FRONTIER_LEVELS) | {
                "stage1": ladder_score.stage1_accuracy(qs, {k: [v] for k, v in ans.items()}, weights(qs))
            }
            a.out.write_text(json.dumps(res, indent=1) + "\n")
    sys.stdout.write(f"{a.cmd}: wrote {a.out}\n")


if __name__ == "__main__":
    main()
