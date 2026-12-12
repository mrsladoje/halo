"""Lossless prompt parsing, the symmetry-equivariant re-render, and the causal-tag drill rows (PRD §6.4 Stage 1)."""

import json
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from halo_sport import generate_dataset as gd
from halo_sport.decision import LAYOUTS, render_layout
from halo_sport.eval.general import leak_hits
from halo_sport.jobs import gate2
from halo_sport.jobs.augment_sft import check_row, tag_row
from halo_sport.jobs.replay_syntax import leaks
from halo_sport.reward import TAGS_SYSTEM_PROMPT, engine_answer
from halo_sport.scene_text import parse_layout, permuted_row, render_scene
from halo_sport.tag_verifier import verify_tags
from tests.cpu.test_decision import _frame
from tests.cpu.test_tag_verifier import KEYS, MOMENT

CORPUS = Path("/Users/admin/Projects/white/data/corpus/corpus-bb2bd150/optionB-v4/rows.jsonl")


@pytest.fixture(scope="module")
def decision():
    return gd.label_frame(MOMENT, _frame(), 23, KEYS)


def test_parse_round_trips_compact_and_summary_byte_for_byte(decision):
    for layout in ("compact", "summary"):
        prompt = render_layout(decision.perception, decision.prompt_options, decision.ids, layout, decision.offside)
        scene = parse_layout(prompt)
        assert scene.layout == layout
        assert render_scene(scene) == prompt


def test_parse_reads_every_reordered_field(decision):
    compact = render_layout(decision.perception, decision.prompt_options, decision.ids, "compact", decision.offside)
    for seed in range(8):
        shuffled = render_layout(decision.perception, decision.prompt_options, decision.ids, "reordered",
                                 decision.offside, np.random.default_rng(seed))  # fmt: skip
        assert render_scene(parse_layout(shuffled), "compact") == compact


@pytest.mark.skipif(not CORPUS.exists(), reason="the v4 corpus is not on this machine")
def test_corpus_rows_round_trip_and_permute():
    rows = [json.loads(line) for line, _ in zip(CORPUS.open(), range(60), strict=False)]
    rng = np.random.default_rng(5)
    for r in rows:
        scene = parse_layout(r["prompt"])
        if scene.layout != "reordered":
            assert render_scene(scene) == r["prompt"]
        for layout in LAYOUTS:
            new = permuted_row(r, layout, rng)
            assert new["layout"] == layout and parse_layout(new["prompt"]).layout in (layout, "compact")
            assert check_row(new) == [], (r["id"], layout)
            # the same options in a new order: the true numbers move with their option
            assert sorted(t["ev"] for t in new["truth"]) == sorted(t["ev"] for t in r["truth"])
            assert [r["truth"][i]["ev"] for i in new["option_order"]] == [t["ev"] for t in new["truth"]]


def test_permuted_row_renames_every_id(decision):
    truth = decision.truth()
    prompt = render_layout(decision.perception, decision.prompt_options, decision.ids, "compact", decision.offside)
    row = {"id": "t", "layout": "compact", "prompt": prompt, "target": engine_answer(truth),
           "truth": [asdict(t) for t in truth], "listed_ids": sorted(decision.ids)}  # fmt: skip
    for seed in range(6):
        new = permuted_row(row, "summary", np.random.default_rng(seed))
        assert sorted(new["id_map"]) == row["listed_ids"]
        assert sorted(new["id_map"].values()) == new["listed_ids"]
        inverse = {v: k for k, v in new["id_map"].items()}
        for t_new, i in zip(new["truth"], new["option_order"], strict=True):
            old = row["truth"][i]
            for field in ("target", "obstacle"):
                back = re.sub(r"\b[TO]\d+\b", lambda m: inverse.get(m.group(0), m.group(0)), t_new[field])
                assert back == old[field]
        assert check_row(new) == []


def test_tag_drill_row_verifies_and_a_wrong_tag_disagrees():
    m = gd.moments(["1886347"])[3]
    row = tag_row(m)
    assert row is not None and row["system"] == TAGS_SYSTEM_PROMPT
    assert row["target"].startswith("<tags>\n") and row["target"].endswith("\n</tags>")
    assert verify_tags(row["prompt"], row["target"]) == []
    lines = row["target"].split("\n")
    f = lines[1].split(" ")
    f[3] = "low" if f[3] != "low" else "open"
    assert any("upside" in e for e in verify_tags(row["prompt"], "\n".join([lines[0], " ".join(f), *lines[2:]])))
    assert verify_tags(row["prompt"], row["target"].replace("<tags>", "<decision>"))


@pytest.mark.parametrize("text", ["<tags>\n1 T4 clear low loss\n</tags>", "Here: </tags>", "< tags >"])
def test_tags_block_is_a_leak(text):
    assert gate2.strict_leak(text)
    assert leaks(text)
    assert leak_hits(text)


def test_tags_word_alone_is_not_a_leak():
    assert not gate2.strict_leak("Add tags to the post.")
    assert not leaks("Add tags to the post.")

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
