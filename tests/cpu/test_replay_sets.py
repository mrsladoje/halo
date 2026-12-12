"""Leakage guard for the final-SFT replay sets (PRD §6.4 Stage 1, M6 format leakage): checks the built files in
REPLAY_DIR (default /Users/admin/Projects/white/data/replay), the plain-answer filter, and the splice into sft.jsonl.
The file checks skip when the files are not on this machine."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest

from halo_sport.jobs.make_final_data import SEED as SPLIT_SEED
from halo_sport.jobs.make_final_data import main as make_final_main
from halo_sport.jobs.make_final_data import pool_size, splice, split
from halo_sport.jobs.plain_answers import check, filter_answers, hinted
from halo_sport.jobs.replay_syntax import leaks, scaled

REPLAY = Path(os.environ.get("REPLAY_DIR", "/Users/admin/Projects/white/data/replay"))
CORPUS = Path(
    os.environ.get("REPLAY_CORPUS", "/Users/admin/Projects/white/data/corpus/corpus-bb2bd150/optionB-v4/rows.jsonl")
)
PROBE = Path(os.environ.get("REPLAY_PROBE", "/Users/admin/Projects/white/data/gate1d/bb2bd150/probe.jsonl"))
OPTION_LINE = re.compile(r"^\s*\d+\s+(clear|rule_block|[OT]\d+:[+-]?[\d.]+s)\s", re.M)
SPORT_WORDS = re.compile(r"\b(basketball|robot\w*|nba|hoop)\b", re.I)

need_files = pytest.mark.skipif(
    not (REPLAY / "manifest.json").exists() or not CORPUS.exists() or not PROBE.exists(),
    reason="replay files or corpus not on this machine",
)


def jl(p: Path) -> list[dict]:
    return [json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()]


def texts(r: dict) -> list[str]:
    return [m["content"] for m in r["messages"]]


# ------------------------------------------------------------------------------------------ unit tests, no files


def test_leak_patterns():
    bad = [
        "<decision>\n1 clear open loss 0.9 1.0 0.2 0.5\n</decision>",
        "audit safe=2 chal=4 p=0.92 p_break=0.87 verdict=chal",
        "1 O10:-0.3s high:5 exposed:3 0.44 1.2 2.3 -0.76",
        "It is high:2 and exposed:1.",
        "id obstacle upside downside p v c ev",
    ]
    assert all(leaks(t) for t in bad)
    good = ["Play option 4, the ground pass to T5: it finds a teammate in open space.", "Use bullet points."]
    assert not any(leaks(t) for t in good)


def test_scaled_proportions():
    assert scaled(24_000) == (1_200, 3_400)
    assert scaled(6_382) == (319, 904)


PROMPT = {
    "id": "plain:X:1:m:1",
    "decision_id": "X:1:m:1",
    "group": "X:1",
    "layout": "compact",
    "user": "Sport: football (offside applies)\nOPTIONS\n...\nWhere should I pass?",
    "best_option": 4,
    "best_label": "option 4, the ground pass to T5",
    "best_target": "T5",
    "best_type": "ground",
    "hint_reason": "it finds a teammate in open space",
    "hidden_numbers": ["0.92", "0.34"],
}


def test_plain_filter():
    assert check(PROMPT, "Go with option 4, the ground pass to T5. He is in space.") is None
    assert check(PROMPT, "Pass it to T5, he has room.") is None
    assert check(PROMPT, "Option 2 looks better than option 4.") == "names_other_option"
    assert check(PROMPT, "Pass to T3.") == "hinted_option_not_named"
    assert check(PROMPT, "Option 4: it works 0.92 of the time.") == "hidden_number"
    assert check(PROMPT, "<decision>\n4\n</decision> option 4") == "format_syntax"
    assert check(PROMPT, "Option 4 to T5, upside is clear.") == "format_syntax"
    kept, why = filter_answers([PROMPT], {PROMPT["id"]: {"answer": "Option 4 to T5.", "finish_reason": "stop"}})
    assert len(kept) == 1 and why == {"kept": 1}
    assert [m["role"] for m in kept[0]["messages"]] == ["user", "assistant"]
    assert "Coach" not in kept[0]["messages"][0]["content"] and "Coach" in hinted(PROMPT)


def test_splice_keeps_order_and_spreads():
    main = [{"id": f"f{i}"} for i in range(100)]
    extra = [{"id": f"r{i}"} for i in range(10)]
    out = splice(main, extra, 1)
    assert len(out) == 110 and [r for r in out if r["id"].startswith("f")] == main
    pos = [i for i, r in enumerate(out) if r["id"].startswith("r")]
    assert pos[0] > 0 and pos[-1] < 109 and max(b - a for a, b in zip(pos, pos[1:], strict=False)) <= 12


# ------------------------------------------------------------------------------------------ built files


@need_files
def test_replay_files_no_format_syntax_no_other_sports():
    for name in ("plain_template.jsonl", "general.jsonl"):
        for r in jl(REPLAY / name):
            for t in texts(r):
                assert "<decision>" not in t and not leaks(t), (name, r["id"])
                assert not re.search(r"^\s*audit\b", t, re.M | re.I), (name, r["id"])
                assert not OPTION_LINE.search(t), (name, r["id"])
                assert not SPORT_WORDS.search(t), (name, r["id"])
    for p in jl(REPLAY / "plain_prompts.jsonl"):
        assert not leaks(p["user"]) and not SPORT_WORDS.search(p["user"]), p["id"]


@need_files
def test_replay_no_system_prompt_and_general_has_no_football():
    for name in ("plain_template.jsonl", "general.jsonl"):
        for r in jl(REPLAY / name):
            assert all(m["role"] in ("user", "assistant") for m in r["messages"]), (name, r["id"])
            assert r["messages"][0]["role"] == "user" and r["messages"][-1]["role"] == "assistant"
    for r in jl(REPLAY / "general.jsonl"):
        assert not re.search(r"\b(football|soccer|sport\w*|offside|goal\w*|match\w*)\b", " ".join(texts(r)), re.I)


@need_files
def test_plain_templates_pass_the_gpu_filter():
    prompts = jl(REPLAY / "plain_prompts.jsonl")
    answers = {r["id"]: {"answer": r["messages"][1]["content"], "finish_reason": "stop"} for r in jl(REPLAY / "plain_template.jsonl")}
    kept, why = filter_answers(prompts, answers)
    assert len(kept) == len(prompts), why
    assert [p["user"] for p in prompts] == [r["messages"][0]["content"] for r in jl(REPLAY / "plain_template.jsonl")]


@need_files
def test_counts_match_scaled_proportions():
    m = json.loads((REPLAY / "manifest.json").read_text())
    rows = jl(CORPUS)
    need_plain = need_general = 0
    for steps, c in m["counts_needed_by_steps"].items():
        _, sft, _ = split(rows, SPLIT_SEED, pool_size(int(steps)))
        assert c["N_football_sft"] == len(sft)
        assert (c["plain"], c["general"]) == scaled(len(sft))
        need_plain, need_general = max(need_plain, c["plain"]), max(need_general, c["general"])
    assert len(jl(REPLAY / "plain_prompts.jsonl")) >= need_plain
    assert len(jl(REPLAY / "plain_template.jsonl")) >= need_plain
    assert len(jl(REPLAY / "general.jsonl")) >= need_general
    for name, f in m["files"].items():
        assert f["rows"] == len(jl(REPLAY / name))


@need_files
def test_no_overlap_with_any_grpo_pool_or_the_probe():
    rows = jl(CORPUS)
    by_id = {r["id"]: r for r in rows}
    m = json.loads((REPLAY / "manifest.json").read_text())
    plain = jl(REPLAY / "plain_prompts.jsonl")
    ids = {p["decision_id"] for p in plain}
    groups = {p["group"] for p in plain}
    pairs = {p["pair_id"] for p in plain if p.get("pair_id")}
    assert ids <= set(by_id)
    for steps in range(1, m["plain"]["max_feasible_steps"] + 1):
        pool, _, _ = split(rows, SPLIT_SEED, pool_size(steps))
        pr = [rows[i] for i in pool]
        assert not ids & {r["id"] for r in pr}, steps
        assert not groups & {r["group"] for r in pr}, steps
        assert not pairs & {r["pair_id"] for r in pr if r.get("pair_id")}, steps
    probe = jl(PROBE)
    assert not ids & {p["id"] for p in probe}
    assert not groups & {":".join(p["id"].split(":")[:2]) for p in probe}
    assert len({p["group"] for p in plain}) == len(plain)  # one row per scene


@need_files
def test_make_final_data_splices_replay(tmp_path):
    steps = 100
    out = tmp_path / "final"
    make_final_main(
        ["--rows", str(CORPUS), "--steps", str(steps), "--out", str(out),
         "--plain", str(REPLAY / "plain_template.jsonl"), "--general", str(REPLAY / "general.jsonl")]
    )  # fmt: skip
    m = json.loads((out / "final_manifest.json").read_text())
    sft = jl(out / "sft.jsonl")
    p, g = scaled(m["sft_rows"])
    assert m["sft_sources"] == {"football": m["sft_rows"], "plain_football": p, "general": g}
    assert len(sft) == m["sft_rows_total"] == m["sft_rows"] + p + g
    assert m["replay"]["plain"]["rows_used"] == p and m["replay"]["general"]["rows_used"] == g
    pool_ids = {r["id"] for r in jl(out / "grpo.jsonl")}
    assert not {r["id"].removeprefix("plain:") for r in sft if r["source"] == "plain_football"} & pool_ids
    for r in sft:
        has_sys = r["messages"][0]["role"] == "system"
        assert has_sys == (r["source"] == "football")

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
