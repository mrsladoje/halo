"""The SFT v5 on-policy replay selection (lead plan Lever C)."""

from collections import Counter

import pytest

from halo_sport.jobs.build_sft_v5 import pick_general


def _row(i: int, n_chars: int, kind: str) -> dict:
    return {
        "id": f"g{i}",
        "kind": kind,
        "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "x" * n_chars}],
    }


def test_keeps_every_short_answer_drops_essays_and_stratifies_the_rest():
    rows = [_row(i, 1000, "a") for i in range(30)]
    rows += [_row(100 + i, 2600 + 10 * i, "a" if i % 3 else "b") for i in range(90)]
    rows += [_row(300 + i, 5000, "a") for i in range(20)]
    got, facts = pick_general(rows, n=60, seed=1)
    lens = [len(r["messages"][-1]["content"]) for r in got]
    assert len(got) == 60 and len({r["id"] for r in got}) == 60
    assert sum(n <= 2500 for n in lens) == 30 and max(lens) <= 4200
    assert facts["dropped_over_4200"] == 20 and facts["mid_rows_drawn"] == 30
    kinds = Counter(r["kind"] for r in got if len(r["messages"][-1]["content"]) > 2500)
    assert kinds == {"a": 20, "b": 10}  # in proportion to the 60/30 split of the mid rows
    assert pick_general(rows, n=60, seed=1)[0] == got

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
