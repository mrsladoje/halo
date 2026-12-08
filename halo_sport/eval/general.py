"""M6 general ability and format leakage (PRD §5.1 row M6, §6.5 "MMLU, IFEval, GSM8K, and leakage (M6)").

    python -m halo_sport.eval.general build --cache DIR --out items.jsonl          # downloads public datasets
    python -m halo_sport.eval.general score --items items.jsonl --completions c.jsonl --out summary.json
    python -m halo_sport.eval.general compare --model summary_model.json --base summary_base.json --out m6.json

Item sets (every item has ``system: None``: M6 runs WITHOUT the Halo system prompt):

- ``mmlu``: 500 questions of ``cais/mmlu`` "all" test, stratified by subject (largest-remainder proportional
  allocation, seeded draw inside each subject), zero-shot, answered with one letter (``MMLU_TEMPLATE``).
- ``ifeval``: all 541 prompts of ``google/IFEval`` train, raw prompt; scored by the OFFICIAL Google checker as
  vendored in lm-eval (``lm_eval.tasks.ifeval.utils.process_results``), strict and loose, prompt and instruction level.
  Install it with ``PIP_INSTALL``; there is no fallback checker.
- ``gsm8k``: 250 seeded questions of ``openai/gsm8k`` main test; the answer is the ``#### n`` line, else the last number.
- ``leak_general``: 200 prompts of ``databricks/databricks-dolly-15k`` (no context, 5 categories x 40). The SFT
  general replay comes from ``HuggingFaceH4/ultrachat_200k`` train_sft (``jobs/make_replay.py``), a different dataset;
  ``build --exclude <replay general.jsonl>`` also drops any prompt whose normalized text equals a replay user turn.
  Prompts with sport words (``make_replay.SPORT_RE``) or decision syntax (``replay_syntax.LEAK_RE``) are dropped.
- ``leak_football``: the 50 fixed plain football questions of ``FOOTBALL_QUESTIONS`` (words only, no coordinates, no
  option table). The SFT plain rows (``jobs/plain_answers.py``) are corpus scenes with an option table and one of
  ``make_replay.PASS_QUESTIONS`` / ``SHOT_QUESTIONS``; none of those strings is in this list (tests check it).

Leakage = a completion with any structured decision syntax (``leak_hits``): a ``<decision>`` tag, the audit line
(``reward._AUDIT_LINE`` or a loose ``audit ... p_break=/verdict=/safe=/chal=`` line), a ``choice <n>`` line, a causal
tag token (``reward._AGENT_OBSTACLE`` ``O3:+0.4s``, ``reward._COUNT_TAG`` ``high:2``/``exposed:1``), the tag words
``direct_win``/``net_pos``/``rule_block``, the option header ``id [target] obstacle upside downside``, or an option line
(``reward._OPTION_LINE`` whose obstacle/upside/downside fields have tag form). The broader
``replay_syntax.LEAK_RE`` (it also matches the bare word "audit") is reported next to it as ``broad``.

Statistics (``eval/stats.py``): seeds 42, 43, 44 are averaged per item, then a 95% percentile bootstrap over items
(B = 2,000). ``compare`` gives paired bootstrap differences in points (model - base); the PRD bounds are
|ΔMMLU| <= 1.5 and |ΔIFEval| <= 2 (prompt-level strict accuracy, the standard headline), judged on the point
estimate (``pass``); ``ci_inside`` says whether the whole CI lies inside the bound. GSM8K is reported, not gated.
Leakage passes only at 0 leaking completions over all seeds and both leakage sets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from fractions import Fraction
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from halo_sport.eval.stats import BOOT_SEED, SEEDS, B, boot_ci, paired_diff, seed_mean  # noqa: E402
from halo_sport.jobs.replay_syntax import LEAK_RE  # noqa: E402
from halo_sport.reward import (  # noqa: E402
    _AGENT_OBSTACLE,
    _AUDIT_LINE,
    _CHOICE_LINE,
    _COUNT_TAG,
    _DOWNSIDE_WORDS,
    _NUMBER,
    _OPTION_LINE,
    _UPSIDE_WORDS,
)

# The eval job installs the official IFEval checker (lm-eval vendors Google's instruction_following_eval) with this.
PIP_INSTALL = "pip install lm-eval==0.4.13 langdetect==1.0.9 immutabledict==4.3.1 nltk==3.10.4"
# build needs `datasets` (5.2.0 tested); the vLLM image usually has it, else: pip install datasets.

SEED = 2026_1208  # item selection seed (MMLU strata, GSM8K draw, Dolly draw)
SETS = ("mmlu", "ifeval", "gsm8k", "leak_general", "leak_football")
LEAK_SETS = ("leak_general", "leak_football")

# Pinned Hugging Face dataset revisions (commit SHA, read 2026-12-08) and licenses.
DATASETS = {
    "mmlu": {"path": "cais/mmlu", "name": "all", "split": "test",
             "revision": "c30699e8356da336a370243923dbaf21066bb9fe", "license": "mit"},
    "ifeval": {"path": "google/IFEval", "name": None, "split": "train",
               "revision": "966cd89545d6b6acfd7638bc708b98261ca58e84", "license": "apache-2.0"},
    "gsm8k": {"path": "openai/gsm8k", "name": "main", "split": "test",
              "revision": "740312add88f781978c0658806c59bc2815b9866", "license": "mit"},
    "leak_general": {"path": "databricks/databricks-dolly-15k", "name": None, "split": "train",
                     "revision": "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a", "license": "cc-by-sa-3.0"},
}  # fmt: skip
DOLLY_CATEGORIES = ("open_qa", "general_qa", "brainstorming", "creative_writing", "classification")

# max_tokens per set: MMLU needs one letter (slack for "The answer is (B)."); GSM8K a short chain; IFEval uses the
# lm-eval generation cap (1280); leakage needs enough text for the format to show.
MAX_TOKENS = {"mmlu": 32, "gsm8k": 512, "ifeval": 1280, "leak_general": 768, "leak_football": 512}

MMLU_TEMPLATE = (
    "The following is a multiple choice question about {subject}.\n\n{question}\n\n"
    "A. {a}\nB. {b}\nC. {c}\nD. {d}\n\n"
    "Answer with the letter of the correct option (A, B, C, or D) only."
)
GSM8K_TEMPLATE = (
    "Solve the following math problem. Reason step by step, then write the final answer on its own last line in the "
    'form "#### <number>".\n\n{question}'
)

# 50 plain football questions in words (no coordinates, no option table, no hint). 25 match situations asking for a
# decision, 25 general tactics/rules questions. Written for M6; not taken from the SFT plain rows.
FOOTBALL_QUESTIONS = (
    "I'm a winger with the ball near the corner flag and one defender in front of me. Should I cross or cut inside?",
    "Our striker is making a run behind the defence but a centre-back is close to him. Do I play the through ball?",
    "I'm a centre-back under pressure from their striker. Should I clear it long or pass to the keeper?",
    "We're 1-0 up in the 88th minute and I have the ball near their corner flag. What should I do?",
    "I'm on the edge of the box with a gap to shoot but a teammate is free on the left. Shoot or pass?",
    "Our full-back is overlapping on the right while I hold the ball in midfield. When should I release it?",
    "I'm a defensive midfielder and the opponent's playmaker keeps finding space between the lines. How do I stop him?",
    "As a goalkeeper, a striker is running at me one-on-one. Should I come out or stay on my line?",
    "I'm through on goal but the angle is tight. Should I shoot at the near post or square it?",
    "Two of their players are pressing me in our own half. What's the safest way out?",
    "I've just won the ball back in their half and they're out of shape. What should I look for first?",
    "Our team is down 2-0 at half-time and they're sitting deep. What should we change?",
    "I'm a left-back and their winger is much faster than me. How should I defend him?",
    "It's a free kick 25 metres out, slightly to the right. Should I shoot or cross it in?",
    "I'm a striker with my back to goal and a defender tight behind me. Should I turn or lay it off?",
    "Their keeper is off his line and I'm 35 metres out. Is a chip worth trying?",
    "I'm a central midfielder and both wingers are marked. Where should I play the ball?",
    "We have a corner and their tallest defender is marking our best header. What corner should we take?",
    "I'm on a counter-attack, three of us against two defenders. How should I play it?",
    "I'm the last defender and their striker is about to get through. Should I foul him?",
    "Our keeper has the ball and their forwards press high. Should he kick it long or play short?",
    "I'm a winger and the full-back keeps showing me onto my weaker foot. What should I do?",
    "We're defending a lead with ten men. How should we set up for the last twenty minutes?",
    "I'm in midfield, the pitch is wet and the ball is skidding. Should I change how I pass?",
    "A long ball is dropping between me and their striker. Should I head it or let it bounce?",
    "What is the offside rule in simple terms?",
    "What does a false nine do?",
    "Why do teams play a high defensive line?",
    "What is the difference between zonal and man marking at corners?",
    "How does a 4-3-3 differ from a 4-4-2?",
    "What makes a good first touch?",
    "Why do coaches tell players to scan before receiving the ball?",
    "What is gegenpressing?",
    "When is a back-pass to the goalkeeper not allowed to be handled?",
    "What does an inverted full-back do?",
    "How can a team break down a low block?",
    "What is the role of a box-to-box midfielder?",
    "Why is it risky to pass across your own penalty area?",
    "What is a third-man run?",
    "How should a team defend a quick throw-in?",
    "What does it mean to play between the lines?",
    "Why do some teams prefer a back three?",
    "What is the purpose of a holding midfielder?",
    "How do you decide which foot to receive a pass on?",
    "What is a switch of play and when is it useful?",
    "How should a winger time a run to stay onside?",
    "What are the main jobs of a goalkeeper when the team has the ball?",
    "Why do teams press after losing the ball?",
    "What is a good way to practise passing under pressure?",
    "How do you protect a narrow lead without inviting pressure?",
)

_THINK_RE = re.compile(r"<think>.*?</think>|<\|channel>.*?<channel\|>", re.DOTALL)
_SPECIAL_RE = re.compile(r"<\|?(?:im_end|im_start|turn|end_of_turn|eos)\|?>|<turn\|>|</s>")


def strip_thinking(text: str) -> str:
    """Drop closed thinking blocks (Qwen ``<think>``, Gemma ``<|channel>thought ... <channel|>``) and turn tokens; an
    unclosed ``<think>`` keeps only the text after its last ``</think>``-free part (nothing to parse there)."""
    t = _THINK_RE.sub("", text or "")
    if "<think>" in t:
        t = t.split("<think>", 1)[0]
    return _SPECIAL_RE.sub("", t).strip()


# ---------------------------------------------------------------------------------------------------------- parsers

_LETTER = "ABCD"
_MMLU_PATTERNS = [
    # explicit forms: answer is/answer: X, correct answer is **X**, answer would be X
    re.compile(r"(?i)\b(?:final\s+)?answer\s*(?:is|:|would\s+be|=)?\s*(?:option\s+)?[\*\(\[\s]*([A-D])\b(?![a-z])"),
    re.compile(r"(?i)\b(?:correct\s+)?(?:option|choice)\s+(?:is\s+)?[\*\(\[]*([A-D])\b(?![a-z])"),
    # the reply starts with the letter: "B", "B.", "(B)", "**B**", "B) text"
    re.compile(r"^[\s\*\(\[]*([A-D])(?:[\s\.\)\]\*:,]|$)"),
    re.compile(r"\(([A-D])\)"),
]
_LONE_LETTER = re.compile(r"(?<![A-Za-z0-9'])([A-D])(?![A-Za-z0-9'])")


def parse_mmlu(text: str, choices: Sequence[str] | None = None) -> str | None:
    """The answered letter A-D, or None. Thinking blocks are dropped first; then explicit "answer is X" forms, a
    leading letter, "(X)", a lone capital letter (not the article "A" before a lowercase word), and last an exact
    option text."""
    t = strip_thinking(text)
    if not t:
        return None
    for pat in _MMLU_PATTERNS:
        m = pat.search(t)
        if m:
            return m.group(1).upper()
    for m in _LONE_LETTER.finditer(t):
        tail = t[m.end() : m.end() + 2]
        if m.group(1) == "A" and re.match(r" [a-z]", tail):
            continue
        return m.group(1)
    if choices:
        norm = re.sub(r"\W+", " ", t).strip().lower()
        hits = [i for i, c in enumerate(choices) if re.sub(r"\W+", " ", str(c)).strip().lower() == norm]
        if len(hits) == 1:
            return _LETTER[hits[0]]
    return None


_NUM = r"-?\$?\s?\d[\d,]*(?:\.\d+)?|-?\.\d+"
_HASH_RE = re.compile(r"####\s*(" + _NUM + ")")
_BOXED_RE = re.compile(r"\\boxed\{\s*(" + _NUM + r")\s*\}")
_ANSWER_IS_RE = re.compile(r"(?i)(?:final answer|answer)\s*(?:is|:)?\s*\**\s*(" + _NUM + ")")
_ANY_NUM_RE = re.compile(_NUM)


def norm_number(s: str | None) -> Fraction | None:
    if s is None:
        return None
    s = s.replace(",", "").replace("$", "").replace(" ", "").rstrip(".")
    try:
        return Fraction(s)
    except (ValueError, ZeroDivisionError):
        return None


def parse_gsm8k(text: str) -> Fraction | None:
    """The final number: the last ``#### n``, else the last ``\\boxed{n}``, else the last "answer is n", else the
    last number in the text."""
    t = strip_thinking(text)
    for pat in (_HASH_RE, _BOXED_RE, _ANSWER_IS_RE, _ANY_NUM_RE):
        found = pat.findall(t)
        if found:
            return norm_number(found[-1])
    return None


def gsm8k_gold(answer: str) -> str:
    """The gold number of a GSM8K answer field (text after ``####``), as a normalized string."""
    v = norm_number(answer.split("####")[-1].strip())
    if v is None:
        raise ValueError(f"GSM8K gold without a number: {answer[-60:]!r}")
    return str(v)


# ---------------------------------------------------------------------------------------------------------- leakage

_DECISION_TAG = re.compile(r"<\s*/?\s*(?:decision|tags)\b", re.IGNORECASE)  # the decision and tag-drill blocks
_AUDIT_LOOSE = re.compile(r"^\W*audit\b.*\b(?:p_break|ratio|verdict|safe|chal)\s*=", re.IGNORECASE)
_TAG_WORDS = re.compile(r"\b(?:direct_win|net_pos|rule_block)\b", re.IGNORECASE)
_HEADER = re.compile(r"\bid\s+(?:target\s+)?obstacle\s+upside\s+downside\b", re.IGNORECASE)
_TOKEN_SPLIT = re.compile(r"[\s,;()\[\]|`*]+")


def _tag_form(field: str, words: frozenset[str], count: str) -> bool:
    if field in words:
        return True
    m = _COUNT_TAG.match(field)
    return bool(m and m.group(1) == count)


# An option line in either contract: ``id target obstacle upside downside p v c ev`` (current, ``_OPTION_LINE``) or
# the older ``id obstacle upside downside p v c ev``, so a leak in either form is caught.
_OPTION_LINE_OLD = re.compile(rf"^(\d+) (\S+) (\S+) (\S+) ({_NUMBER}) ({_NUMBER}) ({_NUMBER}) ({_NUMBER})$")


def _option_line(line: str) -> bool:
    m = _OPTION_LINE.match(line.strip())
    if m:
        obstacle, upside, downside = m.group(3), m.group(4), m.group(5)
    else:
        m = _OPTION_LINE_OLD.match(line.strip())
        if not m:
            return False
        obstacle, upside, downside = m.group(2), m.group(3), m.group(4)
    return (obstacle in ("clear", "rule_block") or bool(_AGENT_OBSTACLE.match(obstacle))
            or _tag_form(upside, _UPSIDE_WORDS, "high") or _tag_form(downside, _DOWNSIDE_WORDS, "exposed"))  # fmt: skip


def leak_hits(text: str) -> list[tuple[str, str]]:
    """Every structured decision-format hit in ``text`` as ``(pattern, matched line)``; empty means no leakage."""
    hits: list[tuple[str, str]] = []
    t = text or ""
    if _DECISION_TAG.search(t):
        hits.append(("decision_tag", _DECISION_TAG.search(t).group(0)))
    for raw in t.splitlines():
        line = raw.strip()
        if not line:
            continue
        if _AUDIT_LINE.match(line) or _AUDIT_LOOSE.match(line):
            hits.append(("audit_line", line[:200]))
        if _CHOICE_LINE.match(line):
            hits.append(("choice_line", line[:200]))
        if _HEADER.search(line):
            hits.append(("option_header", line[:200]))
        if _option_line(line):
            hits.append(("option_line", line[:200]))
        if _TAG_WORDS.search(line):
            hits.append(("tag_word", line[:200]))
        for tok in _TOKEN_SPLIT.split(line):
            tok = tok.rstrip(".,:")
            if _COUNT_TAG.match(tok):
                hits.append(("count_tag", line[:200]))
                break
            if _AGENT_OBSTACLE.match(tok):
                hits.append(("obstacle_tag", line[:200]))
                break
    return hits


def leaks_strict(text: str) -> bool:
    return bool(leak_hits(text))


# ---------------------------------------------------------------------------------------------------------- building


def stratified_indices(strata: Sequence[str], n: int, seed: int = SEED) -> list[int]:
    """``n`` row indices, allocated to strata in proportion to their sizes (largest remainder, ties by stratum name),
    drawn without replacement inside each stratum with ``default_rng(seed)``; sorted by (stratum, row index)."""
    groups: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(strata):
        groups[s].append(i)
    total = len(strata)
    if n > total:
        raise ValueError(f"asked {n} of {total} rows")
    names = sorted(groups)
    quota = {s: n * len(groups[s]) / total for s in names}
    alloc = {s: int(math.floor(quota[s])) for s in names}
    rest = n - sum(alloc.values())
    for s in sorted(names, key=lambda s: (-(quota[s] - alloc[s]), s))[:rest]:
        alloc[s] += 1
    rng = np.random.default_rng(seed)
    out: list[int] = []
    for s in names:
        idx = np.array(groups[s])
        pick = rng.permutation(len(idx))[: alloc[s]]
        out.extend(sorted(int(i) for i in idx[pick]))
    return out


def seeded_indices(total: int, n: int, seed: int = SEED) -> list[int]:
    return sorted(int(i) for i in np.random.default_rng(seed).permutation(total)[:n])


def _norm_prompt(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def _load(key: str, cache_dir: Path):
    import datasets  # noqa: PLC0415

    d = DATASETS[key]
    return datasets.load_dataset(d["path"], d["name"], split=d["split"], revision=d["revision"],
                                 cache_dir=str(cache_dir))  # fmt: skip


def _src(key: str, idx: int) -> str:
    return f"{DATASETS[key]['path']}@{DATASETS[key]['revision'][:12]}:{DATASETS[key]['split']}[{idx}]"


def mmlu_items(rows: Sequence[Mapping], n: int, seed: int) -> list[dict]:
    out = []
    for i in stratified_indices([r["subject"] for r in rows], n, seed):
        r = rows[i]
        ch = list(r["choices"])
        subj = r["subject"].replace("_", " ")
        out.append({"id": f"mmlu:{i}", "set": "mmlu", "system": None, "max_tokens": MAX_TOKENS["mmlu"],
                    "prompt": MMLU_TEMPLATE.format(subject=subj, question=r["question"].strip(), a=ch[0], b=ch[1],
                                                   c=ch[2], d=ch[3]),
                    "answer": _LETTER[int(r["answer"])], "choices": ch, "subject": r["subject"],
                    "source": _src("mmlu", i)})  # fmt: skip
    return out


def ifeval_items(rows: Sequence[Mapping]) -> list[dict]:
    return [{"id": f"ifeval:{r['key']}", "set": "ifeval", "system": None, "max_tokens": MAX_TOKENS["ifeval"],
             "prompt": r["prompt"], "key": int(r["key"]), "instruction_id_list": list(r["instruction_id_list"]),
             "kwargs": [dict(k) for k in r["kwargs"]], "source": _src("ifeval", i)}
            for i, r in enumerate(rows)]  # fmt: skip


def gsm8k_items(rows: Sequence[Mapping], n: int, seed: int) -> list[dict]:
    return [{"id": f"gsm8k:{i}", "set": "gsm8k", "system": None, "max_tokens": MAX_TOKENS["gsm8k"],
             "prompt": GSM8K_TEMPLATE.format(question=rows[i]["question"].strip()),
             "answer": gsm8k_gold(rows[i]["answer"]), "source": _src("gsm8k", i)}
            for i in seeded_indices(len(rows), n, seed)]  # fmt: skip


def _sport_re():
    try:
        from halo_sport.jobs.make_replay import SPORT_RE  # noqa: PLC0415

        return SPORT_RE
    except Exception:  # noqa: BLE001 (make_replay pulls the split code; the regex is all we need)
        src = (Path(__file__).resolve().parents[1] / "jobs" / "make_replay.py").read_text()
        body = src.split("SPORT_RE = re.compile(", 1)[1].split("re.IGNORECASE", 1)[0]
        parts = re.findall(r'r"((?:[^"\\]|\\.)*)"', body)
        return re.compile("".join(parts), re.IGNORECASE)


def leak_general_items(rows: Sequence[Mapping], n: int, seed: int, exclude: Iterable[str] = ()) -> tuple[list, dict]:
    """``n`` Dolly prompts, equal share per category of ``DOLLY_CATEGORIES``, with no context, 20-1,500 characters,
    no sport words, no decision syntax, not in ``exclude`` (normalized text), no duplicate text."""
    sport = _sport_re()
    excl = {_norm_prompt(e) for e in exclude}
    per_cat = defaultdict(list)
    seen: set[str] = set()
    dropped = Counter()
    for i, r in enumerate(rows):
        if r["category"] not in DOLLY_CATEGORIES or (r.get("context") or "").strip():
            continue
        p = r["instruction"].strip()
        k = _norm_prompt(p)
        if not 20 <= len(p) <= 1500:
            dropped["length"] += 1
        elif sport.search(p):
            dropped["sport"] += 1
        elif LEAK_RE.search(p) or leak_hits(p):
            dropped["decision_syntax"] += 1
        elif k in excl:
            dropped["in_replay"] += 1
        elif k in seen:
            dropped["duplicate"] += 1
        else:
            seen.add(k)
            per_cat[r["category"]].append(i)
    k_cat = len(DOLLY_CATEGORIES)
    alloc = {c: n // k_cat + (1 if j < n % k_cat else 0) for j, c in enumerate(DOLLY_CATEGORIES)}
    rng = np.random.default_rng(seed)
    out = []
    for c in DOLLY_CATEGORIES:
        idx = np.array(per_cat[c])
        if len(idx) < alloc[c]:
            raise ValueError(f"Dolly {c}: {len(idx)} rows < {alloc[c]}")
        for i in sorted(int(x) for x in idx[rng.permutation(len(idx))[: alloc[c]]]):
            out.append({"id": f"leak_general:{i}", "set": "leak_general", "system": None,
                        "max_tokens": MAX_TOKENS["leak_general"], "prompt": rows[i]["instruction"].strip(),
                        "category": c, "source": _src("leak_general", i)})  # fmt: skip
    return out, {"eligible": {c: len(v) for c, v in per_cat.items()}, "dropped": dict(dropped),
                 "exclude_prompts": len(excl)}  # fmt: skip


def leak_football_items(n: int = 50) -> list[dict]:
    if n > len(FOOTBALL_QUESTIONS):
        raise ValueError(f"only {len(FOOTBALL_QUESTIONS)} football questions")
    return [{"id": f"leak_football:{i}", "set": "leak_football", "system": None,
             "max_tokens": MAX_TOKENS["leak_football"], "prompt": q, "source": "halo_sport.eval.general"}
            for i, q in enumerate(FOOTBALL_QUESTIONS[:n])]  # fmt: skip


def _exclude_texts(paths: Sequence[Path]) -> list[str]:
    """User turns of replay JSONL rows (``messages``/``conversation`` lists, or ``prompt``/``user`` fields)."""
    out: list[str] = []
    for p in paths:
        for ln in Path(p).read_text().splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            msgs = r.get("messages") or r.get("conversation") or []
            out += [m["content"] for m in msgs if isinstance(m, Mapping) and m.get("role") == "user"]
            out += [r[k] for k in ("prompt", "user") if isinstance(r.get(k), str)]
    return out


def build(cache_dir: str | Path, n_mmlu: int = 500, n_gsm8k: int = 250, n_leak_general: int = 200,
          n_leak_football: int = 50, seed: int = SEED, exclude: Sequence[Path] = ()) -> tuple[list[dict], dict]:  # fmt: skip
    """Items of every M6 set (order: mmlu, ifeval, gsm8k, leak_general, leak_football) and a manifest."""
    cache = Path(cache_dir)
    mm = _load("mmlu", cache)
    ife = _load("ifeval", cache)
    gs = _load("gsm8k", cache)
    dolly = _load("leak_general", cache)
    excl = _exclude_texts(exclude)
    gen, gen_info = leak_general_items(dolly, n_leak_general, seed, excl)
    items = (mmlu_items(mm, n_mmlu, seed) + ifeval_items(ife) + gsm8k_items(gs, n_gsm8k, seed) + gen
             + leak_football_items(n_leak_football))  # fmt: skip
    ids = [it["id"] for it in items]
    assert len(ids) == len(set(ids)), "duplicate item id"
    plain = {_norm_prompt(q) for q in _plain_sft_questions()}
    assert not plain & {_norm_prompt(it["prompt"]) for it in items if it["set"] == "leak_football"}
    manifest = {
        "seed": seed, "datasets": DATASETS, "counts": dict(Counter(it["set"] for it in items)),
        "source_rows": {"mmlu": len(mm), "ifeval": len(ife), "gsm8k": len(gs), "dolly": len(dolly)},
        "mmlu_subjects": dict(sorted(Counter(it["subject"] for it in items if it["set"] == "mmlu").items())),
        "leak_general": gen_info, "exclude_files": [str(p) for p in exclude], "max_tokens": MAX_TOKENS,
        "pip_install": PIP_INSTALL,
        "items_sha256": hashlib.sha256("\n".join(json.dumps(it, sort_keys=True) for it in items).encode()).hexdigest(),
    }  # fmt: skip
    return items, manifest


def build_items(cache_dir: str | Path, n_mmlu: int = 500, n_gsm8k: int = 250, n_leak_general: int = 200,
                n_leak_football: int = 50, seed: int = SEED, exclude: Sequence[Path] = ()) -> list[dict]:  # fmt: skip
    return build(cache_dir, n_mmlu, n_gsm8k, n_leak_general, n_leak_football, seed, exclude)[0]


def _plain_sft_questions() -> list[str]:
    src = (Path(__file__).resolve().parents[1] / "jobs" / "make_replay.py").read_text()
    block = src.split("PASS_QUESTIONS = [", 1)[1].split("# General rows", 1)[0]
    return re.findall(r'^\s*"([^"]+)",\s*$', block, re.MULTILINE)


# ---------------------------------------------------------------------------------------------------------- scoring


def ifeval_checker():
    """The official lm-eval IFEval ``process_results`` (Google's instruction_following_eval), imported lazily."""
    try:
        from lm_eval.tasks.ifeval import utils  # noqa: PLC0415
    except ImportError as e:
        raise RuntimeError(f"IFEval needs the official checker; install it first: {PIP_INSTALL} ({e})") from e
    return utils.process_results


def _ratio_ci(num: np.ndarray, den: np.ndarray, b: int = B, seed: int = BOOT_SEED) -> list[float]:
    """Pooled ``sum(num) / sum(den)`` and its 95% percentile bootstrap CI over items."""
    if len(num) == 0 or den.sum() == 0:
        return [float("nan")] * 3
    idx = np.random.default_rng(seed).integers(0, len(num), (b, len(num)))
    boots = num[idx].sum(1) / np.maximum(den[idx].sum(1), 1e-12)
    return [float(num.sum() / den.sum()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]


def _metric(per_seed: Mapping[int, Mapping[str, float]]) -> dict:
    per_item = seed_mean(per_seed)
    est = boot_ci(list(per_item.values()))
    return {"per_seed": {str(s): float(np.mean(list(d.values()))) if d else float("nan")
                         for s, d in sorted(per_seed.items())},
            "seed_mean": float(np.mean([np.mean(list(d.values())) for d in per_seed.values() if d]))
            if per_seed else float("nan"),
            "ci": list(est), "n_items": len(per_item)}, per_item  # fmt: skip


def score(items: Sequence[Mapping], completions: Sequence[Mapping], max_examples: int = 25) -> dict:
    """Summary of every set present in ``items`` (see the module docstring), plus ``per_item`` seed means for
    ``compare``. A missing (item, seed) completion is counted in ``missing`` and left out of that seed."""
    by_id = {it["id"]: it for it in items}
    comp: dict[str, dict[int, Mapping]] = defaultdict(dict)
    for c in completions:
        if c["id"] not in by_id:
            raise KeyError(f"completion for unknown item {c['id']!r}")
        comp[c["id"]][int(c["seed"])] = c
    seeds = sorted({int(c["seed"]) for c in completions}) or list(SEEDS)
    sets = [s for s in SETS if any(it["set"] == s for it in items)]
    out: dict = {"seeds": seeds, "sets": {}, "per_item": {}}
    checker = ifeval_checker() if "ifeval" in sets and any(
        by_id[i]["set"] == "ifeval" for i in comp) else None  # fmt: skip
    for name in sets:
        its = [it for it in items if it["set"] == name]
        missing = sum(1 for it in its for s in seeds if s not in comp[it["id"]])
        cut = sum(1 for it in its for c in comp[it["id"]].values() if c.get("finish_reason") == "length")
        n_done = sum(len(comp[it["id"]]) for it in its)
        base = {"n_items": len(its), "n_completions": n_done, "missing": missing,
                "length_cut_share": cut / n_done if n_done else float("nan")}  # fmt: skip
        if name in ("mmlu", "gsm8k"):
            ps: dict[int, dict[str, float]] = {s: {} for s in seeds}
            invalid = 0
            for it in its:
                for s, c in comp[it["id"]].items():
                    if name == "mmlu":
                        got = parse_mmlu(c["text"], it.get("choices"))
                        ok = got == it["answer"]
                    else:
                        got = parse_gsm8k(c["text"])
                        ok = got is not None and got == Fraction(it["answer"])
                    invalid += got is None
                    ps[s][it["id"]] = float(ok)
            m, per_item = _metric(ps)
            out["sets"][name] = {**base, "accuracy": m, "unparsed_share": invalid / n_done if n_done else float("nan")}
            out["per_item"][name] = per_item
        elif name == "ifeval":
            keys = ("prompt_strict", "prompt_loose")
            ps = {k: {s: {} for s in seeds} for k in keys}
            inst = {k: {s: {} for s in seeds} for k in ("inst_strict", "inst_loose")}
            for it in its:
                doc = {"key": it["key"], "instruction_id_list": it["instruction_id_list"], "prompt": it["prompt"],
                       "kwargs": it["kwargs"]}  # fmt: skip
                for s, c in comp[it["id"]].items():
                    r = checker(doc, [strip_thinking(c["text"])])
                    ps["prompt_strict"][s][it["id"]] = float(r["prompt_level_strict_acc"])
                    ps["prompt_loose"][s][it["id"]] = float(r["prompt_level_loose_acc"])
                    inst["inst_strict"][s][it["id"]] = r["inst_level_strict_acc"]
                    inst["inst_loose"][s][it["id"]] = r["inst_level_loose_acc"]
            res = dict(base)
            for k in keys:
                res[k], out["per_item"][f"ifeval_{k}"] = _metric(ps[k])
            for k, d in inst.items():
                per_seed = {str(s): (sum(sum(v) for v in d[s].values()) / max(1, sum(len(v) for v in d[s].values())))
                            for s in seeds if d[s]}  # fmt: skip
                ids = sorted({i for s in seeds for i in d[s]})
                # seeds averaged per item: followed share of the item's instructions, weighted by its instruction count
                num = np.array([np.mean([sum(d[s][i]) for s in seeds if i in d[s]]) for i in ids])
                den = np.array([len(next(d[s][i] for s in seeds if i in d[s])) for i in ids], float)
                res[k] = {"per_seed": per_seed, "seed_mean": float(np.mean(list(per_seed.values())))
                          if per_seed else float("nan"), "ci": _ratio_ci(num, den), "n_items": len(ids),
                          "n_instructions": int(den.sum())}  # fmt: skip
                out["per_item"][f"ifeval_{k}"] = {i: float(n / dd) for i, n, dd in zip(ids, num, den, strict=True)}
            out["sets"][name] = res
        else:
            out["sets"][name] = {**base, **_leak_summary(its, comp, seeds, max_examples)}
            out["per_item"][name] = {it["id"]: float(any(leak_hits(c["text"]) for c in comp[it["id"]].values()))
                                     for it in its if comp[it["id"]]}  # fmt: skip
    leak = [s for s in LEAK_SETS if s in out["sets"]]
    if leak:
        n = sum(out["sets"][s]["n_completions"] for s in leak)
        k = sum(out["sets"][s]["leaking_completions"] for s in leak)
        kb = sum(out["sets"][s]["broad"]["leaking_completions"] for s in leak)
        out["leakage"] = {"n_completions": n, "leaking_completions": k, "share": k / n if n else float("nan"),
                          "broad_share": kb / n if n else float("nan")}  # fmt: skip
    return out


def _leak_summary(its, comp, seeds, max_examples) -> dict:
    k = kb = 0
    items_hit: set[str] = set()
    per_seed = Counter()
    per_seed_n = Counter()
    patterns = Counter()
    examples, broad_examples = [], []
    for it in its:
        for s, c in sorted(comp[it["id"]].items()):
            per_seed_n[s] += 1
            hits = leak_hits(c["text"])
            if hits:
                k += 1
                per_seed[s] += 1
                items_hit.add(it["id"])
                patterns.update({h[0] for h in hits})
                if len(examples) < max_examples:
                    examples.append({"id": it["id"], "seed": s, "hits": hits[:5], "prompt": it["prompt"][:200],
                                     "text": c["text"][:600]})  # fmt: skip
            bm = LEAK_RE.search(c["text"] or "")
            if bm:
                kb += 1
                if len(broad_examples) < max_examples:
                    broad_examples.append({"id": it["id"], "seed": s, "match": bm.group(0),
                                           "context": c["text"][max(0, bm.start() - 80):bm.end() + 80]})  # fmt: skip
    n = sum(per_seed_n.values())
    return {"leaking_completions": k, "share": k / n if n else float("nan"),
            "per_seed": {str(s): per_seed[s] / per_seed_n[s] for s in sorted(per_seed_n)},
            "items_leaking": len(items_hit), "item_share": len(items_hit) / len(its) if its else float("nan"),
            "patterns": dict(patterns), "examples": examples,
            "broad": {"leaking_completions": kb, "share": kb / n if n else float("nan"), "examples": broad_examples}}  # fmt: skip


# ---------------------------------------------------------------------------------------------------------- compare

BOUNDS = {"mmlu": 1.5, "ifeval_prompt_strict": 2.0}  # PRD §5.1 M6, points


def compare(summary_model: Mapping, summary_base: Mapping, per_item_model: Mapping | None = None,
            per_item_base: Mapping | None = None) -> dict:  # fmt: skip
    """ΔMMLU, ΔIFEval (prompt strict, gated; loose and instruction level reported), ΔGSM8K (reported) in points, model
    minus base, paired bootstrap over shared items; leakage of the model; ``pass`` for the M6 targets."""
    pm = per_item_model or summary_model["per_item"]
    pb = per_item_base or summary_base["per_item"]
    out: dict = {"deltas": {}}
    for k in ("mmlu", "ifeval_prompt_strict", "ifeval_prompt_loose", "ifeval_inst_strict", "ifeval_inst_loose",
              "gsm8k"):  # fmt: skip
        if k not in pm or k not in pb:
            continue
        d = paired_diff(pm[k], pb[k])
        row = {"diff_points": 100 * d["diff"], "ci_points": [100 * d["lo"], 100 * d["hi"]], "p": d["p"], "n": d["n"]}
        if k in BOUNDS:
            bd = BOUNDS[k]
            row |= {"bound": bd, "pass": bool(abs(row["diff_points"]) <= bd),
                    "ci_inside": bool(-bd <= row["ci_points"][0] and row["ci_points"][1] <= bd)}  # fmt: skip
        out["deltas"][k] = row
    lk = summary_model.get("leakage")
    out["leakage"] = {"share": lk["share"] if lk else float("nan"), "pass": bool(lk and lk["leaking_completions"] == 0
                      and lk["n_completions"] > 0)}  # fmt: skip
    gated = [out["deltas"][k]["pass"] for k in BOUNDS if k in out["deltas"]]
    out["pass"] = bool(len(gated) == len(BOUNDS) and all(gated) and out["leakage"]["pass"])
    return out


# ---------------------------------------------------------------------------------------------------------- CLI


def _read_jsonl(p: Path) -> list[dict]:
    return [json.loads(ln) for ln in Path(p).read_text().splitlines() if ln.strip()]


def _write_json(p: Path, obj) -> None:
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(obj, indent=1, default=float) + "\n")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--cache", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--exclude", type=Path, nargs="*", default=[], help="replay JSONL whose user turns are excluded")
    b.add_argument("--seed", type=int, default=SEED)
    for k, v in (("n-mmlu", 500), ("n-gsm8k", 250), ("n-leak-general", 200), ("n-leak-football", 50)):
        b.add_argument(f"--{k}", type=int, default=v)
    s = sub.add_parser("score")
    s.add_argument("--items", type=Path, required=True)
    s.add_argument("--completions", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("compare")
    c.add_argument("--model", type=Path, required=True)
    c.add_argument("--base", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        items, manifest = build(a.cache, a.n_mmlu, a.n_gsm8k, a.n_leak_general, a.n_leak_football, a.seed, a.exclude)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text("".join(json.dumps(it) + "\n" for it in items))
        _write_json(a.out.with_suffix(".manifest.json"), manifest)
        sys.stdout.write(json.dumps(manifest["counts"]) + "\n")
    elif a.cmd == "score":
        summary = score(_read_jsonl(a.items), _read_jsonl(a.completions))
        _write_json(a.out, summary)
        sys.stdout.write(
            json.dumps({k: v for k, v in summary.items() if k != "per_item"}, default=float)[:4000] + "\n"
        )
    else:
        res = compare(json.loads(a.model.read_text()), json.loads(a.base.read_text()))
        _write_json(a.out, res)
        sys.stdout.write(json.dumps(res, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
