"""The target echo + ratio contract (PRD §6.3) on stored rows: reading option targets from every prompt layout,
re-rendering an old-contract row, and the leak detectors on new-format lines."""

import json
from pathlib import Path

import numpy as np
import pytest

from halo_sport import generate_dataset as gd
from halo_sport.decision import ATTACKERS, DEFENDERS, LAYOUTS, Perception, PromptOption, SeenPlayer, render_layout
from halo_sport.eval.general import leak_hits
from halo_sport.jobs import gate2
from halo_sport.jobs.replay_syntax import leaks
from halo_sport.jobs.rerender_targets import old_format, rerender, upgrade_text
from halo_sport.reward import OptionTruth, engine_answer, option_targets, score
from tests.cpu.test_decision import _frame
from tests.cpu.test_tag_verifier import KEYS, MOMENT

OLD_CORPUS = Path("/Users/admin/Projects/white/data/corpus/corpus-bb2bd150/optionB/rows.jsonl")


@pytest.fixture(scope="module")
def decision():
    return gd.label_frame(MOMENT, _frame(), 23, KEYS)


def test_option_targets_reads_every_layout(decision):
    want = [o.target for o in decision.prompt_options]
    assert [o.target for o in decision.truth()] == want
    for layout in LAYOUTS:
        for seed in range(6):
            prompt = render_layout(decision.perception, decision.prompt_options, decision.ids, layout,
                                   decision.offside, np.random.default_rng(seed))  # fmt: skip
            assert option_targets(prompt) == want, (layout, seed)


def test_option_targets_refuses_a_prompt_without_options():
    with pytest.raises(ValueError):
        option_targets("Sport: football\nOPTIONS\nChoose the best option.")


def test_engine_answer_echoes_each_target(decision):
    text = engine_answer(decision.truth())
    lines = text.splitlines()[1 : 1 + len(decision.prompt_options)]
    assert [line.split(" ")[1] for line in lines] == [o.target for o in decision.prompt_options]
    assert " ratio=" in text and text.index(" ratio=") < text.index(" p_break=")


@pytest.mark.skipif(not OLD_CORPUS.exists(), reason="the frozen engine-v1 corpus is not on this machine")
def test_rerender_changes_only_the_format():
    rows = [json.loads(line) for line, _ in zip(OLD_CORPUS.open(), range(200), strict=False)]
    for r in rows:
        new = rerender(r)
        assert old_format(new["target"]) == r["target"]
        assert upgrade_text(r["prompt"], r["target"]) == new["target"]
        assert {k: v for k, v in new.items() if k not in ("system", "truth", "target")} == {
            k: v for k, v in r.items() if k not in ("system", "truth", "target")
        }
        truth = [OptionTruth(**t) for t in new["truth"]]
        result = score(new["target"], truth, frozenset(new["listed_ids"]))
        assert result.valid and (result.r_why, result.r_arith, result.r_audit) == (1.0, 1.0, 1.0)


def test_upgrade_text_keeps_written_errors():
    prompt = render_layout_for_two()
    old = "\n".join(["<decision>", "1 clear low loss 0.90 2.0 1.0 1.70", "2 O1:+0.2s high:2 loss 0.40 9.0 2.0 2.40",
                     "audit safe=1 chal=2 p=0.40 p_break=0.99 verdict=safe", "choice 1", "</decision>"])  # fmt: skip
    new = upgrade_text(prompt, old)
    assert new.splitlines()[1] == "1 T1 clear low loss 0.90 2.0 1.0 1.70"
    # ratio = (1.70 + 2.0) / (9.0 + 2.0); the wrong p_break and verdict stay as written
    assert new.splitlines()[3] == "audit safe=1 chal=2 p=0.40 ratio=3.70/11.00 p_break=0.99 verdict=safe"


def render_layout_for_two() -> str:
    you = SeenPlayer(ATTACKERS, 0, False, 50.0, 34.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    mate = SeenPlayer(ATTACKERS, 1, False, 60.0, 30.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    opp = SeenPlayer(DEFENDERS, 0, False, 70.0, 34.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    ids = {"T1": mate, "O1": opp}
    options = [PromptOption("T1", (60.0, 30.0), "ground"), PromptOption("ahead:T1", (66.0, 30.0), "ground")]
    return render_layout(Perception(you, (mate, opp), 0.0, False), options, ids)


NEW_FORMAT_LEAKS = [
    "1 T4 O10:+0.2s direct_win dead 0.01 100.0 0.0 1.00",
    "2 ahead:T4 rule_block high:4 dead 0.38 3.0 0.5 0.83",
    "3 space:box clear open loss 0.87 2.1 0.7 1.74",
    "audit safe=4 chal=1 p=0.01 ratio=1.74/100.00 p_break=0.02 verdict=safe",
    "id target obstacle upside downside p v c ev",
]


@pytest.mark.parametrize("line", NEW_FORMAT_LEAKS)
def test_leak_detectors_catch_new_format_lines(line):
    assert leaks(line)
    assert leak_hits(line)
    if not line.startswith("id "):
        assert gate2.strict_leak(line)


@pytest.mark.parametrize("text", ["The ratio of 3/4 is 0.75.", "Mix flour and water at a ratio=2:1.", "goal T4"])
def test_leak_detectors_ignore_plain_ratio_text(text):
    assert not gate2.strict_leak(text)
    assert not leaks(text)

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
