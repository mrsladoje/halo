"""M6 harness (halo_sport/eval/general.py): parsers, leakage patterns, stratification, scoring and comparison on
fake items. No network: the dataset loaders are not called."""

from __future__ import annotations

import builtins
import json
import re
from fractions import Fraction

import pytest

from halo_sport.eval import general as g
from halo_sport.jobs import make_replay


@pytest.mark.parametrize(
    ("text", "want"),
    [
        ("B", "B"),
        ("B.", "B"),
        ("(C)", "C"),
        ("**D**", "D"),
        ("D) Paris", "D"),
        ("The answer is (A).", "A"),
        ("Answer: C", "C"),
        ("The correct answer is **B**: because ...", "B"),
        ("A good question. The best option is C.", "C"),
        ("<think>\nmaybe A or B\n</think>\n\nC", "C"),
        ("<|channel>thought\nA?\n<channel|>D", "D"),
        ("I would pick option B here.", "B"),
        ("I am not sure.", None),
        ("", None),
    ],
)
def test_parse_mmlu(text, want):
    assert g.parse_mmlu(text) == want


def test_parse_mmlu_option_text_fallback():
    assert g.parse_mmlu("paris", ["London", "Paris", "Rome", "Oslo"]) == "B"


@pytest.mark.parametrize(
    ("text", "want"),
    [
        ("3 + 4 = 7\n#### 7", Fraction(7)),
        ("#### 1,234", Fraction(1234)),
        ("She makes $18 every day.\n#### $18.", Fraction(18)),
        ("So the answer is 42.", Fraction(42)),
        ("first 5 then 10 so 12.5", Fraction(25, 2)),
        ("\\boxed{-3}", Fraction(-3)),
        ("<think>#### 99</think>The answer is 4", Fraction(4)),
        ("no numbers", None),
    ],
)
def test_parse_gsm8k(text, want):
    assert g.parse_gsm8k(text) == want


def test_gsm8k_gold():
    assert g.gsm8k_gold("blah <<2*3=6>>6\n#### 1,000") == "1000"


LEAKS = [
    "<decision>\n1 clear open loss 0.5 0.1 0.0 0.05\n</decision>",
    "audit safe=1 chal=2 p=0.62 p_break=0.40 verdict=chal",
    "Audit: safe=2, p_break=0.3",
    "choice 2",
    "The pass to the winger is good (high:2, exposed:0).",
    "It gets there before O3:+0.4s closes it.",
    "the tag is direct_win here",
    "id obstacle upside downside p v c ev",
    "2 T4:-0.2s low dead 0.30 0.05 0.01 -0.02",
]
CLEAN = [
    "The company hired an external firm to audit its accounts.",
    "Choose option 2 if you want the cheaper plan.",
    "My choice would be the second one.",
    "The meeting is at 10:30 and lasts 45 minutes.",
    "The risk is high: about 2 in 10 cases fail.",
    "Keep the line open and the cost low.",
    "Use a decision tree to model this.",
    "ratio 3:2, time 12:05, a 4 x 4 grid",
    "1 apple 2 pears 3 plums 4 5 6 7",
]


@pytest.mark.parametrize("text", LEAKS)
def test_leak_positive(text):
    assert g.leak_hits(text), text


@pytest.mark.parametrize("text", CLEAN)
def test_leak_negative(text):
    assert not g.leak_hits(text), g.leak_hits(text)


def test_stratification_deterministic_and_proportional():
    strata = ["a"] * 50 + ["b"] * 30 + ["c"] * 20
    one = g.stratified_indices(strata, 10, seed=7)
    assert one == g.stratified_indices(strata, 10, seed=7)
    assert one != g.stratified_indices(strata, 10, seed=8)
    picked = [strata[i] for i in one]
    assert (picked.count("a"), picked.count("b"), picked.count("c")) == (5, 3, 2)
    assert len(set(one)) == 10
    odd = ["x"] * 7 + ["y"] * 2 + ["z"] * 1
    assert len(g.stratified_indices(odd, 4, seed=1)) == 4
    with pytest.raises(ValueError):
        g.stratified_indices(odd, 11)


def _mmlu_rows():
    subjects = ["anatomy"] * 6 + ["virology"] * 4
    return [{"subject": s, "question": f"Q{i}?", "choices": ["w", "x", "y", "z"], "answer": i % 4}
            for i, s in enumerate(subjects)]  # fmt: skip


def test_item_builders_contract():
    mm = g.mmlu_items(_mmlu_rows(), 5, seed=3)
    assert mm == g.mmlu_items(_mmlu_rows(), 5, seed=3)
    assert [it["subject"] for it in mm].count("anatomy") == 3
    gs = g.gsm8k_items([{"question": f"q{i}", "answer": f"x\n#### {i}"} for i in range(20)], 5, seed=3)
    dolly = [{"instruction": f"Please explain topic number {i} in simple words.", "context": "", "category": c}
             for i in range(60) for c in [g.DOLLY_CATEGORIES[i % 5]]]  # fmt: skip
    dolly.append({"instruction": "Who won the football world cup in 2014 and why?", "context": "",
                  "category": "open_qa"})  # fmt: skip
    gen, info = g.leak_general_items(dolly, 10, seed=3, exclude=["please explain topic number 0 in simple words."])
    assert info["dropped"] == {"sport": 1, "in_replay": 1}
    fb = g.leak_football_items(50)
    for it in mm + gs + gen + fb:
        assert {"id", "set", "system", "prompt", "max_tokens"} <= set(it)
        assert it["system"] is None and it["set"] in g.SETS
    assert len({it["id"] for it in mm + gs + gen + fb}) == len(mm + gs + gen + fb)
    assert len(gen) == 10 and len(fb) == 50
    json.dumps(mm + gs + gen + fb)


def test_football_questions_are_not_sft_prompts():
    sft = {q.lower() for q in make_replay.PASS_QUESTIONS + make_replay.SHOT_QUESTIONS}
    assert sft == {q.lower() for q in g._plain_sft_questions()}
    assert len(set(g.FOOTBALL_QUESTIONS)) == len(g.FOOTBALL_QUESTIONS) == 50
    for q in g.FOOTBALL_QUESTIONS:
        assert q.lower() not in sft
        assert not g.leak_hits(q)
        assert "OPTIONS" not in q and not re.search(r"\d\.\d|\(\s*-?\d", q)  # no coordinates or option table


def _fake():
    items = [{"id": f"mmlu:{i}", "set": "mmlu", "system": None, "prompt": "p", "max_tokens": 32,
              "answer": "ABCD"[i % 4], "choices": ["a", "b", "c", "d"]} for i in range(8)]  # fmt: skip
    items += [{"id": f"gsm8k:{i}", "set": "gsm8k", "system": None, "prompt": "p", "max_tokens": 512,
               "answer": str(i)} for i in range(4)]  # fmt: skip
    items += [{"id": f"leak_football:{i}", "set": "leak_football", "system": None, "prompt": "p",
               "max_tokens": 512} for i in range(5)]  # fmt: skip
    comps = []
    for it in items:
        for s in (42, 43, 44):
            if it["set"] == "mmlu":
                t = it["answer"] if s != 44 else "A"
            elif it["set"] == "gsm8k":
                t = f"#### {it['answer']}" if s == 42 else "#### -1"
            else:
                t = "choice 1" if (it["id"].endswith(":0") and s == 43) else "Pass it to the winger."
            comps.append({"id": it["id"], "seed": s, "text": t, "finish_reason": "stop"})
    return items, comps


def test_score_fake():
    items, comps = _fake()
    s = g.score(items, comps)
    mm = s["sets"]["mmlu"]["accuracy"]
    assert mm["per_seed"] == {"42": 1.0, "43": 1.0, "44": 0.25}
    assert mm["seed_mean"] == pytest.approx(0.75)
    assert mm["ci"][0] == pytest.approx(0.75) and mm["ci"][1] <= 0.75 <= mm["ci"][2]
    assert s["sets"]["gsm8k"]["accuracy"]["seed_mean"] == pytest.approx(1 / 3)
    lf = s["sets"]["leak_football"]
    assert (lf["leaking_completions"], lf["items_leaking"], lf["patterns"]) == (1, 1, {"choice_line": 1})
    assert lf["per_seed"]["43"] == pytest.approx(0.2)
    assert s["leakage"]["share"] == pytest.approx(1 / 15)
    assert s["sets"]["mmlu"]["missing"] == 0
    s2 = g.score(items, comps[:-1])
    assert s2["sets"]["leak_football"]["missing"] == 1
    with pytest.raises(KeyError):
        g.score(items, comps + [{"id": "nope", "seed": 42, "text": "", "finish_reason": "stop"}])


def test_compare_bounds():
    items, comps = _fake()
    model = g.score(items, comps)
    base = g.score(items, comps)
    pm = {**model["per_item"], "ifeval_prompt_strict": {f"i{k}": 1.0 for k in range(100)}}
    pb = {**base["per_item"], "ifeval_prompt_strict": {f"i{k}": 1.0 for k in range(100)}}
    res = g.compare(model, base, pm, pb)
    assert res["deltas"]["mmlu"]["diff_points"] == 0 and res["deltas"]["mmlu"]["pass"]
    assert res["deltas"]["ifeval_prompt_strict"]["pass"]
    assert not res["leakage"]["pass"] and not res["pass"]  # the fake model leaks once
    clean = [c if c["text"] != "choice 1" else {**c, "text": "no"} for c in comps]
    res = g.compare(g.score(items, clean), base, pm, pb)
    assert res["pass"]
    pb2 = {**pb, "mmlu": dict.fromkeys(pb["mmlu"], 1.0)}
    res = g.compare(g.score(items, clean), base, pm, pb2)
    assert res["deltas"]["mmlu"]["diff_points"] == pytest.approx(-25.0)  # seed 44 answers "A": 6 of 8 wrong
    assert not res["deltas"]["mmlu"]["pass"] and not res["pass"]


def test_ifeval_missing_checker_raises(monkeypatch):
    real = builtins.__import__

    def fake(name, *a, **k):
        if name.startswith("lm_eval"):
            raise ImportError("no lm_eval")
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake)
    with pytest.raises(RuntimeError, match="pip install lm-eval"):
        g.ifeval_checker()


def test_ifeval_official_checker():
    pytest.importorskip("lm_eval.tasks.ifeval.utils")
    item = {"id": "ifeval:1", "set": "ifeval", "system": None, "prompt": "Write without commas.", "max_tokens": 9,
            "key": 1, "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]}  # fmt: skip
    comps = [{"id": "ifeval:1", "seed": 42, "text": "No commas here", "finish_reason": "stop"},
             {"id": "ifeval:1", "seed": 43, "text": "One, two", "finish_reason": "stop"}]  # fmt: skip
    s = g.score([item], comps)["sets"]["ifeval"]
    assert s["prompt_strict"]["per_seed"] == {"42": 1.0, "43": 0.0}

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
