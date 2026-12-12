"""SFT v3 on-policy general replay: evaluation-overlap rules and the answer filter."""

import pytest

from halo_sport.jobs.general_onpolicy import Exclusions, filter_rows, select_prompts

EXCL = Exclusions([
    {"set": "ifeval", "text": "Write a 300+ word summary of the wikipedia page about Raymond III, Count of Tripoli. Do not use any commas."},
    {"set": "mmlu", "text": "What is the capital of France?"},
])


def test_overlap_rules():
    assert EXCL.hit("write a 300+ WORD summary of the Wikipedia page about Raymond III, count of Tripoli!! Also...") == "ifeval"
    assert EXCL.hit("What is the capital of France? Answer in one word.") == "mmlu"  # short eval prompt as a prefix
    assert EXCL.hit("What is the capital of Francesca's novel?") is None  # whole words only
    assert EXCL.hit("Describe photosynthesis.") is None


def test_select_drops_overlap_and_sport():
    shard = [
        {"prompt_id": "a", "messages": [{"role": "user", "content": "What is the capital of France? Be brief."}]},
        {"prompt_id": "b", "messages": [{"role": "user", "content": "Who scored the goal in the final match?"}]},
        {"prompt_id": "c", "messages": [{"role": "user", "content": "Explain photosynthesis in 3 sentences."}]},
        {"prompt_id": "d", "messages": [{"role": "user", "content": "Write a poem about rivers."}]},
    ]
    recs, facts = select_prompts(shard, EXCL, n=1, seed=1)
    assert facts["dropped"] == {"eval_overlap": 1, "sport": 1}
    assert all(r["id"] in ("general:c", "general:d") for r in recs)


def test_filter_rows():
    prompts = [{"id": f"general:{i}", "kind": "other", "prompt": "q"} for i in range(5)]
    raw = {
        "general:0": {"text": "A fine answer.", "finish_reason": "stop"},
        "general:1": {"text": "loop loop", "finish_reason": "length"},
        "general:2": {"text": "<decision>\nchoice 1\n</decision>", "finish_reason": "stop"},
        "general:3": {"text": "The striker had a great season.", "finish_reason": "stop"},
    }
    rows, facts = filter_rows(prompts, raw, "m")
    assert [r["id"] for r in rows] == ["general:0"]
    assert rows[0]["messages"][1]["content"] == "A fine answer." and rows[0]["source"] == "general"
    assert facts["dropped"] == {"finish_length": 1, "strict_leak": 1, "sport_in_answer": 1, "no_answer": 1}

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
