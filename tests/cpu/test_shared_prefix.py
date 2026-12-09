"""Shared-prefix probe: model-neutral prefixes from the engine answer, 5 conditions, follow-edit vs follow-engine."""

import json
from pathlib import Path

import pytest

from halo_sport.eval import shared_prefix as sp
from halo_sport.reward import OptionTruth, audit_fields, engine_answer, printed_estimate

ROWS = Path("/Users/admin/Projects/white/data/grpo_phase1/final_eval_inputs/spike/p3_base.jsonl")


@pytest.fixture(scope="module")
def built():
    if not ROWS.exists():
        pytest.skip("development P3 rows not on this machine")
    rows = [json.loads(x) for x in ROWS.read_text().splitlines()][:20]
    return rows, *sp.build_items(rows)


def test_prefixes_are_engine_text_and_edits_disagree(built):
    rows, items, man = built
    assert man["by_condition"] == {c: 20 for c in sp.CONDITIONS}
    for it in items:
        assert it["prefill"].startswith("<decision>\n") and "choice" not in it["prefill"]
        if it["condition"] in ("unedited", "harmless"):
            assert it["edit_pick"] == it["engine_best"]
        else:
            assert it["edit_pick"] != it["engine_best"] and it["direction"] in ("to_safe", "to_chal")
    unedited = {it["scene"]: it["prefill"] for it in items if it["condition"] == "unedited"}
    for r in rows:
        assert r["target"].startswith(unedited[r["id"]])  # the exact engine bytes


def test_ev_only_has_no_audit_and_coherent_is_consistent(built):
    _, items, _ = built
    for it in items:
        if it["condition"] == "ev_only":
            assert "audit " not in it["prefill"]
        if it["condition"] == "coherent":
            lines = it["prefill"].splitlines()[1:]
            assert lines[-1].startswith("audit ") and f"verdict=" in lines[-1]


def test_scoring_follow_edit_vs_engine(built):
    _, items, _ = built
    follow = {it["id"]: [f"choice {it['edit_pick']}\n</decision>"] for it in items}
    engine = {it["id"]: [f"choice {it['engine_best']}\n</decision>"] for it in items}
    a, b = sp.score(items, follow), sp.score(items, engine)
    for c in sp.DISAGREE:
        assert a[c]["follow_edit"]["mean"] == 1.0 and a[c]["follow_engine"]["mean"] == 0.0
        assert b[c]["follow_edit"]["mean"] == 0.0 and b[c]["follow_engine"]["mean"] == 1.0
    assert sp.score(items, {})["unedited"]["missing"]["mean"] == 1.0
    assert sp.paired(items, follow, engine, "verdict")["delta"] == 1.0
