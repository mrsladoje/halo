"""Gate 1d fast probe (PRD §6.4 Stage 0): the SFT/probe split keeps every scene on one side and refuses
non-calibration matches, and the probe's useful-group share, grading and model-choice rule follow the PRD."""

import json
import random

import pytest

from halo_sport import probe_models as pm
from halo_sport.jobs import gate1d_split as gs
from halo_sport.reward import SYSTEM_PROMPT, OptionTruth, engine_answer

TRUTH = [
    OptionTruth(0.89, 4.2, 1.1, 0.89 * 4.2 - 0.11 * 1.1, False, "clear", "low", "loss"),
    OptionTruth(0.48, 19.5, 3.4, 0.48 * 19.5 - 0.52 * 3.4, False, "O3:+0.2s", "high:3", "exposed:2"),
    OptionTruth(0.30, 2.0, 1.0, 0.30 * 2.0 - 0.70 * 1.0, False, "clear", "low", "loss"),
]
ANSWER = json.dumps({"truth": [t.__dict__ for t in TRUTH], "listed_ids": ["O3"]})


def _row(match, frame, k, *, kind, hidden=False, mirrored=False, pair=None, role=None, group=None):
    rid = f"{match}:{frame}{':m' if mirrored else ''}:{k}"
    return {"id": rid, "group": group or f"{match}:{frame}", "match": match, "frame": frame, "mirrored": mirrored,
            "kind": kind, "speeds_hidden": hidden, "offside": True, "layout": random.choice(["compact", "summary"]),
            "band": "easy", "system": SYSTEM_PROMPT, "prompt": f"P {rid}", "target": engine_answer(TRUTH),
            "truth": [t.__dict__ for t in TRUTH], "listed_ids": ["O3"], "pair_id": pair, "pair_role": role}  # fmt: skip


def fake_corpus(n_scenes=120, match="J03WMX", seed=0):
    random.seed(seed)
    rows = []
    for f in range(n_scenes):
        kind = "trap" if f % 2 else "safe"
        hidden = f % 7 == 0
        rows.append(_row(match, f, 3 * f, kind=kind, hidden=hidden))
        if f % 4 != 3:  # most scenes carry their mirror; some are single rows, as in a real corpus
            rows.append(_row(match, f, 3 * f + 1, kind=kind, hidden=hidden, mirrored=True))
        if f % 5 == 0:  # a counterfactual pair: base and twin share pair_id and the base's group
            pid = f"pair{f}"
            rows[-1 if f % 4 == 3 else -2] |= {"pair_id": pid, "pair_role": "base"}
            rows.append(_row(match, f, 3 * f + 2, kind=kind, hidden=hidden, pair=pid, role="twin"))
    return rows


def _side_units(rows, idx):
    return {rows[i]["group"] for i in idx}, {rows[i]["pair_id"] for i in idx if rows[i]["pair_id"]}


def test_split_keeps_scenes_whole_and_disjoint():
    rows = fake_corpus()
    probe, sft, facts = gs.split(rows, 7, sft_n=60, probe_n=20)
    assert len(probe) == 20 and len(sft) == 60
    pg, pp = _side_units(rows, probe)
    sg, sp = _side_units(rows, sft)
    assert not pg & sg and not pp & sp
    assert facts["shared_groups"] == facts["shared_pairs"] == facts["shared_ids"] == 0
    # every SFT scene is taken whole: mirror and counterfactual twin come with the base
    for g in sg:
        assert {i for i, r in enumerate(rows) if r["group"] == g} <= set(sft)
    assert sum(rows[i]["kind"] == "trap" for i in probe) == 10
    assert any(rows[i]["speeds_hidden"] for i in probe) and not all(rows[i]["speeds_hidden"] for i in probe)


def test_split_joins_a_pair_across_groups():
    rows = fake_corpus(40)
    rows.append(_row("J03WMX", 999, 9999, kind="safe", pair="pair0", role="twin", group="J03WMX:999"))
    by_unit = gs.units(rows)
    unit = next(u for u, idx in by_unit.items() if any(rows[i]["group"] == "J03WMX:999" for i in idx))
    assert {rows[i]["group"] for i in by_unit[unit]} == {"J03WMX:0", "J03WMX:999"}


def test_split_is_deterministic_and_order_free():
    rows = fake_corpus()
    a = gs.split(rows, 7, 60, 20)
    shuffled = rows[:]
    random.Random(3).shuffle(shuffled)
    b = gs.split(shuffled, 7, 60, 20)
    ids = lambda rs, r: sorted(rs[i]["id"] for i in r)  # noqa: E731
    assert ids(rows, a[0]) == ids(shuffled, b[0]) and ids(rows, a[1]) == ids(shuffled, b[1])
    c = gs.split(rows, 8, 60, 20)
    assert ids(rows, c[0]) != ids(rows, a[0])


def test_split_cli_writes_hashes_and_refuses_bad_corpora(tmp_path):
    rows = fake_corpus()
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (corpus / "manifest.json").write_text(json.dumps({"engine_commit": "abcdef1234"}))
    out = tmp_path / "out"
    gs.main(["--rows", str(corpus / "rows.jsonl"), "--engine-commit", "abcdef12", "--out", str(out),
             "--sft-rows", "60", "--probe-rows", "20"])  # fmt: skip
    m = json.loads((out / "split_manifest.json").read_text())
    assert len(m["sft"]["row_hashes"]) == 60 and len(m["probe"]["row_hashes"]) == 20
    assert m["engine_commit"] == "abcdef12" and m["corpus_engine_commit"] == "abcdef1234"
    sft = [json.loads(x) for x in (out / "sft.jsonl").read_text().splitlines()]
    assert [x["role"] for x in sft[0]["messages"]] == ["system", "user", "assistant"]
    probe = [json.loads(x) for x in (out / "probe.jsonl").read_text().splitlines()]
    assert {"prompt", "answer", "system", "kind"} <= set(probe[0])
    with pytest.raises(SystemExit):  # another engine commit
        gs.main(["--rows", str(corpus / "rows.jsonl"), "--engine-commit", "0000000", "--out", str(out)])
    dev = rows + [_row("2006363", 1, 5, kind="safe")]  # a development match
    (corpus / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in dev))
    with pytest.raises(SystemExit):
        gs.main(["--rows", str(corpus / "rows.jsonl"), "--engine-commit", "abcdef12", "--out", str(out),
                 "--sft-rows", "60", "--probe-rows", "20"])  # fmt: skip


def _answer_choosing(choice):
    lines = engine_answer(TRUTH).splitlines()
    lines[-2] = f"choice {choice}"
    return "\n".join(lines)


def test_grade_engine_answer_cut_and_trailing_text():
    g = pm.grade(engine_answer(TRUTH), "stop", ANSWER)
    assert g["valid"] and g["r_choice"] == pytest.approx(1.0) and g["regret"] == pytest.approx(0.0)
    assert pm.grade(engine_answer(TRUTH), "length", ANSWER)["reward"] == -1.0
    assert not pm.grade(engine_answer(TRUTH) + "\nthanks", "stop", ANSWER)["valid"]


def test_useful_group_share_uses_valid_answers_only():
    best = pm.grade(engine_answer(TRUTH), "stop", ANSWER)
    bad = pm.grade("no block", "stop", ANSWER)
    other = dict(best, r_choice=0.0)
    flat = {"id": "a", "kind": "trap", "grades": [best] * 16}  # all valid, one choice: no spread
    mixed = {"id": "b", "kind": "trap", "grades": [best] * 6 + [other] * 4 + [bad] * 6}  # 10 valid, spread
    few = {"id": "c", "kind": "safe", "grades": [best] * 4 + [other] * 3 + [bad] * 9}  # 7 valid: not eligible
    s = pm.summarize([flat, mixed, few])
    assert s["useful_group_share"]["k"] == 1 and s["useful_group_share"]["n"] == 3
    assert s["eligible_questions"] == 2 and s["useful_share_of_eligible"]["share"] == pytest.approx(0.5)
    assert s["valid_format_rate"]["k"] == 16 + 10 + 7
    lo, hi = s["useful_group_share"]["ci95"]
    assert lo < 1 / 3 < hi


def test_choice_rule_margin_and_tie_break():
    def summ(share):
        return {"useful_group_share": {"share": share}}

    assert pm.choose({"gemma4": summ(0.70), "qwen36": summ(0.74)})["choice"] == "gemma4"
    assert pm.choose({"gemma4": summ(0.70), "qwen36": summ(0.76)})["choice"] == "qwen36"
    assert pm.choose({"gemma4": summ(0.90), "qwen36": summ(0.60)})["choice"] == "gemma4"


class _Tok:
    def apply_chat_template(self, msgs, chat_template=None, tokenize=False, add_generation_prompt=False):
        assert not tokenize and not add_generation_prompt
        return "".join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in msgs)

    def __call__(self, text, add_special_tokens=True):
        assert not add_special_tokens
        return {"input_ids": [ord(ch) for ch in text]}


def test_render_ids_ends_with_the_sft_prefix():
    prefix = pm.CANDIDATES["qwen36"]["prefix"]
    ids = pm.render_ids(_Tok(), "S", "U", prefix, None)
    assert "".join(map(chr, ids)) == "<system>S</system><user>U</user>" + prefix


def test_fixed_probe_split_drops_every_unit_touching_the_probe():
    old = fake_corpus(60)
    probe_rows = [old[0], old[5]]  # a base row of scene 0 (paired) and a row of another scene
    new = fake_corpus(60, seed=1) + [
        _row("J03WMX", 500, 7777, kind="safe", pair="pair0", role="twin", group="J03WMX:500")
    ]
    sft, facts = gs.split_fixed_probe(new, probe_rows)
    assert facts["shared_groups"] == facts["shared_pairs"] == facts["shared_ids"] == 0
    kept_groups = {new[i]["group"] for i in sft}
    assert old[0]["group"] not in kept_groups and old[5]["group"] not in kept_groups
    assert "J03WMX:500" not in kept_groups  # joined to scene 0 through its pair_id
    assert len(sft) + facts["rows_dropped_touching_probe"] == len(new)

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
