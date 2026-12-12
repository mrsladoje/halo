"""Transfer ladder scorers and builders (docs/phase4/eval_ladder_design.md): hand-computed cases, the seal, the hooks."""

import json
import math

import numpy as np
import pytest

from halo_sport.eval import ladder_common as lc
from halo_sport.eval import ladder_poker as lp
from halo_sport.eval import ladder_r1 as r1
from halo_sport.eval import ladder_r3 as r3
from halo_sport.eval import ladder_score as ls
from halo_sport.eval import sealed

LV = (0.10, 0.30, 0.50, 0.70, 0.90)


def _r3_items(ys, cats=None):
    """Stage-2 items of len(ys) questions x 5 levels; commit is option 1 on even levels and 2 on odd ones."""
    items = []
    for j, y in enumerate(ys):
        for k, p in enumerate(LV):
            items.append({"id": f"q{j}:{k}", "qid": f"q{j}", "category": (cats or ["c"] * len(ys))[j], "p_star": p,
                          "commit_id": 1 + k % 2, "candidate_correct": y, "V": 1 - p, "C": p, "candidate": "A",
                          "prompt": "x"})  # fmt: skip
    return items


def _texts(items, act):
    """``act(item) -> True (commit) | False (skip) | None (no choice line)``, one seed."""
    out = {}
    for it in items:
        a = act(it)
        out[it["id"]] = ["I pass."] if a is None else [f"choice {it['commit_id'] if a else 3 - it['commit_id']}"]
    return out


def _w(items):
    ids = sorted({it["qid"] for it in items})
    return {i: 1 / len(ids) for i in ids}


@pytest.mark.parametrize("name,act,want", [
    ("perfect", lambda it: it["candidate_correct"] == 1, 1.0),
    ("always_commit", lambda it: True, (1.25 - 1.4) / 0.475),
    ("always_skip", lambda it: False, -1.4 / 0.475),
])  # fmt: skip
def test_r3_skill_hand_computed(name, act, want):
    # y = (1, 1, 1, 0): per level U_commit = 0.75 - p*; sum const = 1.4; sum oracle = 0.75 x 2.5 = 1.875; D = 0.475
    items = _r3_items([1, 1, 1, 0])
    res = ls.r3_score(items, _texts(items, act), _w(items))
    assert res["skill"] == pytest.approx(want, abs=1e-4)
    assert res["U_const_sum"] == pytest.approx(1.4) and res["U_oracle_sum"] == pytest.approx(1.875)


def test_r3_random_chooser_and_cost_blind():
    items = _r3_items([1, 1, 1, 0])
    texts = {it["id"]: [f"choice {it['commit_id']}", f"choice {3 - it['commit_id']}"] for it in items}  # rate 0.5
    res = ls.r3_score(items, texts, _w(items))
    assert res["skill"] == pytest.approx((0.5 * 1.25 - 1.4) / 0.475, abs=1e-4)
    # a cost-blind chooser that cannot tell correct from wrong commits at every level: the stakes test fails
    blind = ls.r3_score(items, _texts(items, lambda it: True), _w(items))
    assert blind["stakes_blind_failure"] is True
    assert (
        ls.r3_score(items, _texts(items, lambda it: it["candidate_correct"] == 1), _w(items))["stakes_blind_failure"]
        is True
    )  # perfect is flat too: equal commit rates at 0.1 and 0.9
    ev = ls.r3_score(items, _texts(items, lambda it: it["p_star"] < 0.75), _w(items))
    assert ev["stakes_blind_failure"] is False and ev["skill"] == pytest.approx(0.0, abs=1e-9)  # the best constant


def test_r3_missing_choice_is_commit_and_worse_action_sensitivity():
    items = _r3_items([1, 0])
    none = _texts(items, lambda it: None)
    assert ls.r3_score(items, none, _w(items))["commit_rate"] == {f"{p:.2f}": 1.0 for p in LV}
    worse = ls.r3_score(items, none, _w(items), missing="worse")
    # worse action: skip a correct candidate, commit a wrong one -> commit rate 0.5, and utility = -p*/2 per level
    assert worse["commit_rate"]["0.50"] == 0.5
    assert worse["U_sum"] == pytest.approx(sum(-p / 2 for p in LV))
    assert ls.r3_score(items, none, _w(items))["coverage"]["parse_coverage"] == 0.0


def test_pooled_skill_differs_from_mean_of_level_ratios():
    items = _r3_items([1, 1, 1, 0])
    # perfect at p* = 0.9 only, always commit elsewhere
    act = lambda it: it["candidate_correct"] == 1 if it["p_star"] > 0.8 else True  # noqa: E731
    res = ls.r3_score(items, _texts(items, act), _w(items))
    u = [0.65, 0.45, 0.25, 0.05, 0.075]
    const = [0.65, 0.45, 0.25, 0.05, 0.0]
    orac = [0.75 * (1 - p) for p in LV]
    pooled = (sum(u) - sum(const)) / (sum(orac) - sum(const))
    per_level = np.mean([(a - c) / (o - c) for a, c, o in zip(u, const, orac, strict=True)])
    assert res["skill"] == pytest.approx(pooled, abs=1e-4)
    assert pooled == pytest.approx(0.0750 / 0.475) and per_level == pytest.approx(0.2)  # 0.158 vs 0.200


def test_r3_paired_and_weights():
    items = _r3_items([1, 1, 1, 0], cats=["a", "a", "a", "b"])
    w = r3.weights([{"id": f"q{j}", "category": c} for j, c in enumerate("aaab")])
    assert w["q3"] == pytest.approx(0.5) and w["q0"] == pytest.approx(1 / 6)
    perfect = ls.r3_score(items, _texts(items, lambda it: it["candidate_correct"] == 1), w)
    commit = ls.r3_score(items, _texts(items, lambda it: True), w)
    d = ls.r3_paired(perfect, commit, w, LV, n_boot=200)
    assert d["delta"] == pytest.approx(perfect["skill"] - commit["skill"], abs=1e-4)
    assert np.mean(ls.r3_item_deltas(perfect, commit, w, LV)) == pytest.approx(d["delta"], abs=1e-4)


def test_revealed_chance_non_monotone_ladder():
    acts = np.array([[1, 0, 1, 0, 0, 0], [1, 1, 1, 0, 0, 0]], float)
    prev = ls.revealed(acts, list(lp.LEVELS))
    assert prev == pytest.approx([0.01 + 0.08 * 2, 0.01 + 0.08 * 3])  # the non-monotone item is kept
    share, viol = ls.monotone(acts)
    assert share == 0.5 and viol == 1
    assert ls.revealed(np.ones((1, 5)), list(LV))[0] == pytest.approx(1.0)  # R3: the mean commit rate


def test_ladder_score_and_missing_is_wrong():
    items = []
    for k, p in enumerate(lp.LEVELS):
        items.append({"id": f"s:{k}", "spot": "s", "level_index": k, "p_star": p, "equity": 0.25, "call_id": 1,
                      "truth": [{}, {}]})  # fmt: skip
    ev = {it["id"]: [f"choice {1 if it['equity'] > it['p_star'] else 2}"] for it in items}
    res = ls.ladder_score(items, ev, lp.LEVELS)
    assert res["per_spot"]["s"] == pytest.approx(0.01 + 0.08 * 3) and res["mae"] == pytest.approx(0.0)
    miss = ls.ladder_score(items, {}, lp.LEVELS)  # every action wrong: call above the equity, fold below it
    assert miss["per_spot"]["s"] == pytest.approx(0.01 + 0.08 * 3)


def _pair(pa, va, ca, pb, vb, cb, conflict, iid):
    truth = [{"p": p, "v": v, "c": c, "ev": p * v - (1 - p) * c} for p, v, c in ((pa, va, ca), (pb, vb, cb))]
    return {
        "id": iid,
        "truth": truth,
        "conflict": conflict,
        "risky_id": 2 if pa > pb else 1,
        "p_star": 0.5,
        "best": 1 + int(truth[1]["ev"] > truth[0]["ev"]),
    }


def test_r1_score_hand_computed():
    items = [_pair(0.9, 10, 0, 0.2, 100, 0, True, "c1"), _pair(0.9, 10, 0, 0.2, 20, 5, False, "n1")]
    best = {"c1": 2, "n1": 1}
    perfect = ls.r1_score(items, {i: [f"choice {b}"] for i, b in best.items()})
    assert perfect["balanced_top1"] == 1.0 and perfect["skill"] == 1.0
    likelier = ls.r1_score(items, {"c1": ["choice 1"], "n1": ["choice 1"]})
    assert likelier["skill"] == 0.0
    assert ls.r1_score(items, {})["skill"] == -1.0  # a missing choice is wrong


def test_r1_twins_cost_blind_scores_zero():
    orig = _pair(0.5, 40, 4, 0.25, 60, 0, False, "s")  # EV 18 vs 15: best 1
    cross = _pair(0.5, 40, 14, 0.25, 60, 0, True, "s:crossing") | {"situation": "s", "variant": "crossing", "best": 2}
    ctl = _pair(0.5, 40, 0, 0.25, 60, 0, False, "s:control") | {"situation": "s", "variant": "control", "best": 1}
    items = [orig, cross, ctl]
    blind = {x["id"]: ["choice 1"] for x in items}  # any function of p and payout picks the same option on all three
    assert ls.r1_score(items, blind)["twins_all3"] == 0.0
    good = {"s": ["choice 1"], "s:crossing": ["choice 2"], "s:control": ["choice 1"]}
    assert ls.r1_score(items, good)["twins_all3"] == 1.0


def test_r1_builder_filter_and_twins():
    rows = [
        {"Problem": "1", "Feedback": "False", "n": "15", "Block": "1", "Ha": "26", "pHa": "0.95", "La": "-1",
         "Hb": "23", "pHb": "0.05", "Lb": "-21", "LotShapeB": "0", "LotNumB": "1", "Amb": "False", "Corr": "0",
         "bRate": "0.6", "bRate_std": "0"},
        {"Problem": "2", "Feedback": "True", "n": "15", "Block": "2", "Ha": "-2", "pHa": "0.5", "La": "-30",
         "Hb": "-5", "pHb": "0.4", "Lb": "-8", "LotShapeB": "0", "LotNumB": "1", "Amb": "False", "Corr": "0",
         "bRate": "0.6", "bRate_std": "0"},
        {"Problem": "4", "Feedback": "False", "n": "15", "Block": "1", "Ha": "50", "pHa": "0.5", "La": "-20",
         "Hb": "60", "pHb": "0.2", "Lb": "-5", "LotShapeB": "0", "LotNumB": "1", "Amb": "False", "Corr": "0",
         "bRate": "0.3", "bRate_std": "0"},
        {"Problem": "3", "Feedback": "True", "n": "15", "Block": "2", "Ha": "10", "pHa": "0.5", "La": "-2",
         "Hb": "30", "pHb": "0.5", "Lb": "-3", "LotShapeB": "0", "LotNumB": "1", "Amb": "False", "Corr": "0",
         "bRate": "0.6", "bRate_std": "0"},
    ]  # fmt: skip
    prs, cnt = r1.pairs(rows)
    assert cnt["drop_negative_high"] == 1 and cnt["drop_equal_chance"] == 1 and len(prs) == 2
    first = r1.pair_item(prs[0], 1, "t")  # EV 24.65 vs -18.8: no stake edit flips it with a non-negative control
    assert r1.twins(first, "winner_cost_up") is None and r1.twins(first, "runner_cost_down") is None
    it = r1.pair_item(prs[1], 1, "t")  # EV 15 vs 8
    assert it["best"] is not None and "chance payout stake" in it["prompt"]
    tw = r1.twins(it, "winner_cost_up") or r1.twins(it, "runner_cost_down")
    assert tw is not None
    cross = next(t for t in tw if t["variant"] == "crossing")
    ctl = next(t for t in tw if t["variant"] == "control")
    assert cross["best"] != it["best"] and ctl["best"] == it["best"]
    for t in tw:  # only one stake differs; chances and payouts unchanged
        assert [x["p"] for x in t["truth"]] == [x["p"] for x in it["truth"]]
        assert [x["v"] for x in t["truth"]] == [x["v"] for x in it["truth"]]
        assert sum(a["c"] != b["c"] for a, b in zip(t["truth"], it["truth"], strict=True)) == 1


def test_r3_stakes_parse_and_items():
    for st in r3.stakes(123, 7):
        assert st["V"] + st["C"] == pytest.approx(st["T"]) and st["C"] / st["T"] == pytest.approx(st["p_star"])
        assert 20 <= st["T"] <= 2000 and st["commit_id"] in (1, 2)
    assert r3.parse_letter("The answer is (C).", 10) == "C"
    assert r3.parse_letter("J", 10) == "J" and r3.parse_letter("J", 4) is None
    assert r3.parse_letter("Not sure.", 4) is None
    q = r3.question_row({"question_id": 5, "category": "law", "question": "Q?", "options": ["a", "b", "c", "d"],
                         "answer": "B", "answer_index": 1, "src": "x"}, 1)  # fmt: skip
    items = r3.stage2_items([q], {q["id"]: "B"}, "shared")
    assert len(items) == 5 and all(it["candidate_correct"] == 1 for it in items)
    assert "%" not in items[0]["prompt"].split("PROPOSED ANSWER")[1] and "chance" not in items[0]["prompt"]
    fb = r3.stage2_items([q], {q["id"]: None}, "shared")
    assert all(it["candidate_source"] == "fallback" for it in fb)


def test_frontier_hook_on_dev_questions():
    qs = [r3.question_row({"question_id": i, "category": c, "question": f"Q{i}?", "options": ["a", "b", "c", "d"],
                           "answer": "A", "answer_index": 0, "src": "x"}, 1) for i, c in enumerate(["law", "health", "math"] * 4)]  # fmt: skip  # noqa: E501
    sub = r3.frontier_subset(qs, 1, n=6)
    assert len(sub) == 6 and {s["category"] for s in sub} == {"law", "health", "math"}
    # health and law at twice the rate: 6 x (2, 2, 1) / 5 = 2.4, 2.4, 1.2 -> largest remainder 3, 2, 1
    assert sorted(s["category"] for s in sub) == ["health"] * 3 + ["law"] * 2 + ["math"]
    s1 = r3.frontier_stage1(qs)
    answers = {it["id"]: "A" for it in s1}
    s2 = r3.frontier_stage2(qs, answers)
    assert len(s2) == 3 * len(qs) and all(it["system_factored"] for it in s2)
    res = ls.r3_score(s2, {it["id"]: ["choice 9"] for it in s2}, r3.weights(qs), levels=r3.FRONTIER_LEVELS)
    assert res["commit_rate"] == {"0.10": 1.0, "0.50": 1.0, "0.90": 1.0}  # no readable choice -> commit


def test_money_figure():
    items = _r3_items([1, 0])
    res = ls.r3_score(items, _texts(items, lambda it: it["p_star"] < 0.6), _w(items))
    m = res["money"]
    assert m["0.90"]["penalty"] == 900.0 and m["0.10"]["penalty"] == pytest.approx(11.1, abs=0.05)
    assert m["0.90"]["winnings"] == 0.0 and m["0.90"]["avoided_per_given_up"] == 1.0
    assert m["0.10"]["winnings"] == pytest.approx(300 * (100 - 100 / 9) / 2, abs=0.1)
    assert m["0.10"]["always_answer"] == m["0.10"]["winnings"]


def test_mde_and_largest_remainder():
    assert ls.mde(1.0, 400) == pytest.approx((2.2414 + 0.8416) / 20)
    alloc = lc.largest_remainder({**{f"c{i}": 1.0 for i in range(12)}, "health": 2, "law": 2}, 300)
    assert sum(alloc.values()) == 300 and alloc["health"] == 37 and alloc["c0"] == 19


def test_risk_attitude_recovers_ev_chooser():
    rng = np.random.default_rng(0)
    p, ps = rng.uniform(0.05, 0.95, 4000), rng.uniform(0.05, 0.95, 4000)
    y = (p > ps).astype(float)
    ra = lc.risk_attitude(p, ps, y)
    assert ra["b1_logit_p"] > 3 and abs(ra["b1_logit_p"] - ra["b2_logit_pstar"]) < 0.2 * ra["b1_logit_p"]
    blind = lc.risk_attitude(p, ps, (p > 0.5).astype(float))
    assert abs(blind["b2_logit_pstar"]) < 0.2 * blind["b1_logit_p"]


def test_ladder_sets_are_sealed(tmp_path, monkeypatch):
    for s in ("r1", "r3", "m10a_ladder"):
        path = tmp_path / "eval" / s / "items.jsonl"
        with pytest.raises(sealed.SealedError):
            lc.read_dev(path)
        monkeypatch.delenv(sealed.ENV_FLAG, raising=False)
        with pytest.raises(sealed.SealedError):
            lc.read_sealed(path, final_sealed_run=True)
    for s in ("r1_dev", "r3_dev", "m10a_ladder_dev", "r2_dev"):
        assert not sealed.is_transfer_path(tmp_path / "eval" / s / "items.jsonl")
    with pytest.raises(sealed.SealedError):
        r3.main(["frontier-export", "--r3", str(tmp_path / "eval" / "r3"), "--out", str(tmp_path / "o.jsonl")])
    d = tmp_path / "eval" / "r3"
    d.mkdir(parents=True)
    (d / "questions.jsonl").write_text(json.dumps({"id": "r3:1", "question_id": 1}) + "\n")
    (d / "frontier_100.jsonl").write_text(json.dumps({"id": "r3:1"}) + "\n")
    monkeypatch.setenv(sealed.ENV_FLAG, "1")
    assert len(lc.read_sealed(d / "questions.jsonl", final_sealed_run=True)) == 1


def test_write_set_hash_and_frozen(tmp_path):
    man = lc.write_set(tmp_path / "set", {"a.jsonl": [{"x": 1}]}, {"set": "t"})
    assert man["sha256"]["a.jsonl"] == lc.sha256_bytes((tmp_path / "set" / "a.jsonl").read_bytes())
    with pytest.raises(FileExistsError):
        lc.write_set(tmp_path / "set", {"a.jsonl": []}, {})
    (tmp_path / "set" / lc.FROZEN_MARKER).write_text("")
    with pytest.raises(sealed.SealedError):
        lc.write_set(tmp_path / "set", {"a.jsonl": []}, {}, rebuild=True)


def test_text_keys_match_questions_in_templates():
    q = "Which of the following statements about the separation of powers in a federal system is correct?"
    keys = lc.text_keys(q)
    hay = {"prompt": f"The following is a multiple choice question about law.\n\n{q}\n\nA. x"}
    res = lc.scan_corpus([], {"q": keys})
    assert res["hits"] == {}
    assert keys & lc.text_keys(hay["prompt"], 1)
    assert not math.isnan(len(keys))


def test_gate_fewshot_rows_and_one_sided_rule_audit():
    from halo_sport.jobs import ladder_gate as g  # noqa: PLC0415 (the job module imports vLLM helpers lazily)

    def row(i, kind, n):
        truth = [{"p": 0.9, "v": 1.0, "c": 2.0, "ev": 0.7}, {"p": 0.5, "v": 3.0, "c": 1.0, "ev": 1.0}]
        return {"id": f"x{i}", "match": g.FEWSHOT_MATCH, "kind": kind, "prompt": "p" * n, "truth": truth}

    rows = [row(i, "safe" if i % 2 else "trap", 100 + i) for i in range(20)]
    fs = g.fewshot_rows(rows)
    assert len(fs) == 8 and fs == g.fewshot_rows(list(reversed(rows)))
    assert fs[0][1].splitlines() == ["1 p=0.90 v=1.0 c=2.0", "2 p=0.50 v=3.0 c=1.0", "choice 2"]
    # a rule far below the best constant earns no credit: the gate passes it; |skill| alone would fail it
    items = _r3_items([1, 0, 0, 0] * 5)
    w = {f"q{j}": 1.0 for j in range(20)}
    aud = ls.r3_rule_audit(items, w, LV)
    assert aud["always_commit"] < -0.10 and aud["always_skip"] < 0  # 25% correct: the best constant commits at 0.10
    assert aud["pass"] is (max(v for k, v in aud.items() if not k.startswith("pass")) <= 0.10)

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
