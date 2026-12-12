"""Gate 2 core (halo_sport/evaluate.py, halo_sport/jobs/gate2.py): parser path on the Gate 1d probe targets, the
held-out refusal, and the summary and gate math on fake completions. CPU only."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from halo_sport import evaluate as ev
from halo_sport import generate_dataset as gd
from halo_sport import tracking_data as td
from halo_sport.jobs import gate2
from halo_sport.jobs.rerender_targets import rerender
from halo_sport.reward import engine_answer
from halo_sport.shortcut_rules import option_skill

PROBE = Path("/Users/admin/Projects/white/data/gate1d/bb2bd150-optB/probe.jsonl")
# the probe's source corpus (gate1d/bb2bd150/run.json); optionB reuses some ids with re-sampled option sets
CORPUS = Path("/Users/admin/Projects/white/data/corpus/corpus-bb2bd150/merged_unbalanced/rows.jsonl")


def _probe() -> list[dict]:
    if not PROBE.exists():
        pytest.skip("no Gate 1d probe file on this machine")
    return [json.loads(line) for line in PROBE.read_text().splitlines() if line.strip()]


def test_constants_match_the_engine():
    assert tuple(td.SC_DEVELOPMENT) == ev.DEVELOPMENT_MATCHES
    assert tuple(td.SC_HELD_OUT) == ev.HELD_OUT_MATCHES
    for evs in ([1.0, 2.0, 3.0], [0.5, 0.5], [-1.0, 4.0, 0.2, 0.3]):
        assert np.allclose(ev.option_skill(evs), option_skill(evs))


def test_probe_targets_all_grade_valid():
    rows = _probe()
    assert len(rows) == 150
    targets = {}
    if CORPUS.exists():
        ids = {r["id"] for r in rows}
        with CORPUS.open() as f:
            for line in f:
                r = json.loads(line)
                if r["id"] in ids:
                    targets[r["id"]] = r
    for r in rows:
        truth, _ = ev.truth_of(r)
        src = targets.get(r["id"])
        assert src is None or src["prompt"] == r["prompt"]
        if src is not None and not all("target" in t for t in src["truth"]):
            src = rerender(src)  # a corpus written before the target echo + ratio contract (PRD §6.3)
        for text in filter(None, (src and src["target"], engine_answer(truth))):
            g = ev.grade(r, text, "stop")
            assert g["valid"], (r["id"], g["reason"])
            assert g["r_arith"] == pytest.approx(1.0) and g["r_audit"] == pytest.approx(1.0)
            assert g["r_why"] == pytest.approx(1.0)
            assert gate2.strict_leak(text)  # a decision block is a leak when no system prompt asked for it
    assert len(targets) in (0, 150)


def test_held_out_refused():
    for m in td.SC_HELD_OUT:
        with pytest.raises(ev.HeldOutRefused):
            ev.refuse_held_out([{"id": f"{m}:1:c:1", "match": m}])
        with pytest.raises(ev.HeldOutRefused):
            ev.refuse_held_out([{"id": f"{m}:1:c:1", "match": m}], allow=())
    with pytest.raises(ev.HeldOutRefused):  # a calibration match is not a development row
        ev.refuse_held_out([{"id": "J03WMX:1:c:1", "match": "J03WMX"}])
    ev.refuse_held_out([{"id": "2006363:1:c:1", "match": "2006363"}])

    assert gd.split_matches("development") == tuple(td.SC_DEVELOPMENT)
    assert not set(gd.split_matches("calibration")) & set(td.SC_HELD_OUT)
    gd.SPLITS["bad"] = td.SC_HELD_OUT[:1]
    try:
        with pytest.raises(AssertionError):
            gd.split_matches("bad")
        with pytest.raises(AssertionError):
            gd.corpus_jobs(td.SC_HELD_OUT[:1], 1, None, 1, False)
    finally:
        del gd.SPLITS["bad"]


def _fake_runs():
    rows = _probe()[:60]
    for i, r in enumerate(rows):  # give the probe rows the slice fields of a development row
        r["offside"] = i % 3 != 0
        r["layout"] = ("compact", "reordered", "summary")[i % 3]
    sft, base = [], []
    for i, r in enumerate(rows):
        truth, _ = ev.truth_of(r)
        good = engine_answer(truth)
        sft.append(ev.grade(r, good, "stop") if i % 10 else ev.grade(r, "no answer", "stop"))  # 90% valid
        base.append(ev.grade(r, good, "length") if i % 2 else ev.grade(r, "<decision>\nbad\n</decision>", "stop"))
    return rows, sft, base


def test_summary_math_on_fake_completions():
    rows, sft, base = _fake_runs()
    s = ev.summarize(sft)
    a = s["slices"]["all"]
    assert a["n"] == 60 and a["valid_rate"] == pytest.approx(54 / 60)
    assert a["r_arith_valid"] == pytest.approx(1.0) and a["r_why_valid"] == pytest.approx(1.0)
    exp_skill = np.mean([g["skill"] for g in sft])
    assert a["skill"] == pytest.approx(exp_skill)
    assert all(g["skill"] == 0.0 for g in sft if not g["valid"])
    assert s["slices"]["no_offside"]["n"] == 20 and s["slices"]["alt_layout"]["n"] == 40
    assert s["slices"]["hidden_speed"]["n"] == sum(bool(r.get("speeds_hidden")) for r in rows)
    # the engine answer writes the true numbers at printed precision: its ρ is the engine's within rounding
    assert abs(s["rho"]["rho_p_ev"] - s["rho"]["engine_rho_p_ev"]) < 0.02
    b = ev.summarize(base)["slices"]["all"]
    assert b["valid_rate"] == 0.0 and b["cut_rate"] == pytest.approx(0.5) and b["skill"] == 0.0
    d = ev.paired_skill_diff(sft, base)
    assert d["n"] == 60 and d["diff"] == pytest.approx(exp_skill) and d["ci95"][0] <= d["diff"] <= d["ci95"][1]
    assert ev.spearman([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)
    assert math.isnan(ev.spearman([1, 1, 1], [1, 2, 3]))


def test_gate_verdict_math():
    rows, sft, base = _fake_runs()

    def model(grades, mmlu, ife, leaks):
        return {"dev": ev.summarize(grades), "_grades": grades, "mmlu": {"acc": mmlu},
                "ifeval": {"prompt_level_strict": ife}, "leak_general": {"strict_leaks": leaks},
                "leak_plain": {"strict_leaks": 0}}  # fmt: skip

    v = gate2.gate(model(base, 70.0, 80.0, 0), model(sft, 69.0, 79.0, 0))
    c = v["checks"]
    assert c["valid_format"]["pass"] is False  # 0.90 is not > 0.95
    assert c["r_arith"]["pass"] and c["r_why"]["pass"] and c["r_audit"]["pass"]
    assert c["mmlu_delta"]["value"] == pytest.approx(-1.0) and c["mmlu_delta"]["pass"]
    assert c["ifeval_delta"]["pass"]
    assert c["rho_near_engine"]["pass"]
    assert c["rho_below_base"]["pass"] is None  # base has no valid answer: no ρ, NOT RUN, never a pass
    assert c["skill_above_base_all"]["pass"]
    assert v["overall"] == "FAIL"
    v = gate2.gate(model(base, 70.0, 80.0, 0), model(sft, 68.0, 79.0, 1))
    assert v["checks"]["mmlu_delta"]["pass"] is False and v["checks"]["leak_general"]["pass"] is False
    no_ife = model(sft, 70.0, 80.0, 0)
    no_ife["ifeval"] = {"status": "NOT RUN"}
    v = gate2.gate(model(base, 70.0, 80.0, 0), no_ife)
    assert v["checks"]["ifeval_delta"]["pass"] is None and "ifeval_delta" in v["not_run"]


def test_leak_patterns_and_mmlu_parse():
    assert not gate2.strict_leak("The audit committee reviews the financial statements.")
    assert not gate2.strict_leak("Pass to T3: he is open on the right, so play it now.")
    assert gate2.strict_leak("1 O4:+0.3s high:2 loss 0.55 1.2 0.4 0.48")
    assert gate2.strict_leak("audit safe=1 chal=2 p=0.40 p_break=0.31 verdict=chal")
    assert gate2.strict_leak("<decision>")
    assert gate2.mmlu_letter("B") == "B"
    assert gate2.mmlu_letter("**C**. Because ...") == "C"
    assert gate2.mmlu_letter("The answer is D.") == "D"
    assert gate2.mmlu_letter("none") is None


def test_mmlu_stratified():
    recs = [{"subject": s, "question": f"q{i}", "choices": ["a", "b", "c", "d"], "answer": i % 4}
            for s, k in (("x", 700), ("y", 200), ("z", 100)) for i in range(k)]  # fmt: skip
    got = gate2.mmlu_stratified(recs, 100, 1)
    assert len(got) == 100 and len({r["id"] for r in got}) == 100
    assert {s: sum(r["subject"] == s for r in got) for s in "xyz"} == {"x": 70, "y": 20, "z": 10}
    assert gate2.mmlu_stratified(recs, 100, 1) == got

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
