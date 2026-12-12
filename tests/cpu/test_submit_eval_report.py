"""submit_eval prints one readable line per headline number, and SKIPPED with its reason for a set that did not run."""

import pytest

from halo_sport.jobs.submit_eval import headline, report_lines


def test_report_lines_numbers_and_skips():
    scores = {"m1m2": {"m1": {"metrics": {"skill": [0.744, 0.719, 0.770], "top1": [0.735, 0.7, 0.77],
                                          "valid": [0.994, 0.99, 1.0]}}}}  # fmt: skip
    notes = {"m3": "SKIPPED: sportd/m3.jsonl not in the eval data", "ifeval": "SKIPPED: lm_eval is not installed"}
    summary = {"model": "m", "mode": "decision", "backend": "fake", "seeds": [42, 43, 44], "n_items": {"m1": 3},
               "notes": notes, "headline": headline(scores)}  # fmt: skip
    lines = report_lines(summary)
    by_key = {ln.split()[0]: ln for ln in lines[1:]}
    assert len(by_key) == len(summary["headline"])
    assert "+0.744  [95% CI +0.719, +0.770]" in by_key["M1_skill"]
    assert by_key["M3_skill"].endswith(notes["m3"])
    assert by_key["M6_ifeval_prompt_strict"].endswith(notes["ifeval"])
    assert by_key["M1_layout_skill"].endswith("not scored")

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
