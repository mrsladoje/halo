"""CPU tests of the final evaluation harnesses (halo_sport/eval/*, halo_sport/jobs/final_eval.py).

No test reads a held-out tracking file: the seal tests use match ids only, and the data tests use synthetic rows.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from halo_sport.eval import faithfulness as fa
from halo_sport.eval import m1m2, prompts, sealed, sportd
from halo_sport.eval import stats as st
from halo_sport.jobs import final_eval as fe

HELD = sealed.HELD_OUT[0]
DEV = sealed.DEVELOPMENT[0]


# --- the held-out seal ------------------------------------------------------------------------------------------------


def test_seal_lists_equal_tracking_data():
    from halo_sport import tracking_data as td  # noqa: PLC0415

    assert set(sealed.HELD_OUT) == {"2010085", "2011166", "2013725", "2015213", "2016236", "2017461"}
    assert set(sealed.DEVELOPMENT) == {"2006363", "2007448", "2007721"}
    assert set(map(str, td.SC_HELD_OUT)) == set(sealed.HELD_OUT)
    assert not set(sealed.HELD_OUT) & (set(sealed.DEVELOPMENT) | set(sealed.CALIBRATION))


@pytest.mark.parametrize(
    ("flag", "env"),
    [(False, {}), (True, {}), (False, {"HALO_FINAL_EVAL": "1"}), (True, {"HALO_FINAL_EVAL": "0"})],
)
def test_seal_refuses_by_default(flag, env):
    with pytest.raises(sealed.SealedError):
        sealed.check_matches([DEV, HELD], final_sealed_run=flag, environ=env)


def test_seal_opens_only_with_flag_and_env():
    assert sealed.check_matches([HELD], final_sealed_run=True, environ={"HALO_FINAL_EVAL": "1"}) == (HELD,)
    assert sealed.check_matches(list(sealed.DEVELOPMENT), environ={}) == sealed.DEVELOPMENT
    assert sealed.check_matches(list(sealed.CALIBRATION), environ={}) == sealed.CALIBRATION


def test_parse_matches_and_cli(monkeypatch):
    assert sealed.parse_matches("development") == sealed.DEVELOPMENT
    assert sealed.parse_matches(" 1, 2 ,,3") == ("1", "2", "3")
    monkeypatch.delenv(sealed.ENV_FLAG, raising=False)
    import argparse  # noqa: PLC0415

    ap = argparse.ArgumentParser()
    sealed.add_args(ap)
    assert sealed.matches_from_args(ap.parse_args([])) == sealed.DEVELOPMENT
    with pytest.raises(sealed.SealedError):
        sealed.matches_from_args(ap.parse_args(["--matches", "held_out"]))
    with pytest.raises(sealed.SealedError):
        sealed.matches_from_args(ap.parse_args(["--matches", "held_out", "--final-sealed-run"]))
    monkeypatch.setenv(sealed.ENV_FLAG, "1")
    assert sealed.matches_from_args(ap.parse_args(["--matches", "held_out", "--final-sealed-run"])) == sealed.HELD_OUT


def test_m1m2_build_refuses_held_out(monkeypatch, tmp_path):
    monkeypatch.delenv(sealed.ENV_FLAG, raising=False)
    with pytest.raises(sealed.SealedError):
        m1m2.main(["build", "--matches", "held_out", "--seed", "1", "--out", str(tmp_path / "o")])
    with pytest.raises(sealed.SealedError):
        m1m2.main(["build", "--matches", HELD, "--seed", "1", "--final-sealed-run", "--out", str(tmp_path / "o")])
    assert not (tmp_path / "o" / "m2.jsonl").exists()


def test_faithfulness_build_refuses_held_out(monkeypatch, tmp_path):
    monkeypatch.delenv(sealed.ENV_FLAG, raising=False)
    with pytest.raises(sealed.SealedError):
        fa.main(["pairs", "--labelled", str(tmp_path), "--matches", "held_out", "--out", str(tmp_path / "o")])


# --- frozen wording ---------------------------------------------------------------------------------------------------


def test_prompt_constants_equal_task1c_pilot():
    pilot = pytest.importorskip("halo_sport.sportd_pilot")
    for name in ("SYSTEM", "DEFS", "FORMAT", "FACTORED", "INTRO"):
        if hasattr(pilot, name):
            assert getattr(prompts, name) == getattr(pilot, name), name


def test_render_modes():
    item = {"system": "S", "prompt": "P", "max_tokens": 360}
    assert prompts.render(item, "decision") == ("S", "P", 360)
    sys_, user, cap = prompts.render(item, "factored")
    assert sys_ == prompts.SYSTEM and user.startswith("P\n\n") and prompts.FORMAT in user and cap == 400
    assert prompts.render({"system": None, "prompt": "Q"}, "factored")[0] is None
    assert prompts.render({"system": "X", "prompt": "Q", "fixed_prompt": True}, "factored")[0] == "X"
    with pytest.raises(ValueError):
        prompts.render(item, "other")


def test_parse_factored():
    text = "<think>x</think>1 p=0.9 v=0.1 c=0.2\n2 p=0.5 v=0.8 c=0.1\nchoice 2"
    got = prompts.parse_factored(text, 2)
    assert got["choice"] == 2 and got["ev"][2] == pytest.approx(0.5 * 0.8 - 0.5 * 0.1)
    assert prompts.parse_factored("1 p=0.9 v=0.1 c=0.2\nchoice 1", 2) is None
    assert prompts.parse_factored("1 p=1.9 v=0.1 c=0.2\n2 p=0.5 v=0.8 c=0.1\nchoice 1", 2) is None


# --- statistics -------------------------------------------------------------------------------------------------------


def test_skill_and_top1():
    ev = [1.0, 2.0, 3.0]
    assert st.skill_of(2, ev) == pytest.approx(1.0)
    assert st.skill_of(None, ev) == pytest.approx(-1.0)  # the worst option (SportD rule)
    assert st.top1_of(2, ev) == 1.0 and st.top1_of(0, ev) == 0.0


def test_rank_correlations_and_auc():
    assert np.allclose(st.rankdata([3, 1, 1, 2]), [4, 1.5, 1.5, 3])
    assert st.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert st.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert math.isnan(st.spearman([1, 2], [1, 2]))
    assert math.isnan(st.spearman([1, 2, 3], [5, 5, 5]))
    assert st.auc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == pytest.approx(1.0)
    assert st.auc([0.5, 0.5, 0.5, 0.5], [0, 1, 0, 1]) == pytest.approx(0.5)
    assert st.brier([1.0, 0.0], [1, 1]) == pytest.approx(0.5)


def test_holm():
    adj = st.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj == pytest.approx({"a": 0.03, "b": 0.06, "c": 0.06})


def test_boot_ci_and_paired_diff():
    rng = np.random.default_rng(0)
    x = rng.normal(0.5, 0.1, 400)
    m, lo, hi = st.boot_ci(x)[:3]
    assert lo < m < hi and abs(m - 0.5) < 0.02
    a = {str(i): float(v) for i, v in enumerate(x)}
    b = {str(i): float(v) - 0.1 for i, v in enumerate(x)}
    d = st.paired_diff(a, b)
    assert d["diff"] == pytest.approx(0.1) and d["lo"] == pytest.approx(0.1) and d["p"] < 0.01 and d["n"] == 400
    assert st.wilson(0, 10)[0] == 0.0


# --- M1/M2 parsing and grading ----------------------------------------------------------------------------------------

TABLE = (
    "situation\nOPTIONS\nid target aim_x aim_y type dist_m\n1 T5 19.5 56.7 driven 25.9\n"
    "2 T6 8.1 41.8 ground 8.3\n3 goal 52.5 0.0 shot:placed 20.0\n"
)


@pytest.mark.parametrize("tail", ["Choose the best option.", "Who should I pass to here?"])
def test_parse_options_table(tail):
    opts = m1m2.parse_options(TABLE + tail)
    assert [o["id"] for o in opts] == [1, 2, 3] and opts[2]["type"] == "shot:placed"


def test_parse_options_summary_with_question():
    prompt = "s\nOPTIONS\n1 target=T5 type=ground\n2 target=ahead:T2 type=driven\nWhat would you do?"
    assert [o["target"] for o in m1m2.parse_options(prompt)] == ["T5", "ahead:T2"]


def test_prose_choice():
    p = TABLE + "Who should I pass to here?"
    assert m1m2.prose_choice(p, "I'd go with option 2.") == 2
    assert m1m2.prose_choice(p, "Option 1 or option 2.") is None
    assert m1m2.prose_choice(p, "Pass to T6, he is free.") == 2
    assert m1m2.prose_choice(p, "<think>T5</think>Just shoot.") == 3
    assert m1m2.prose_choice(p, "No idea.") is None


def _row():
    truth = [
        {"p": 0.9, "v": 1.0, "c": 2.0, "ev": 0.7, "is_shot": False, "obstacle": "clear", "upside": "open",
         "downside": "exposed:1"},
        {"p": 0.5, "v": 4.0, "c": 1.0, "ev": 1.5, "is_shot": False, "obstacle": "O6:+0.9s", "upside": "open",
         "downside": "exposed:1"},
    ]  # fmt: skip
    return {"id": "r1", "match": DEV, "truth": truth, "listed_ids": ["O6", "T5"], "prompt": "x", "system": "s",
            "band": "hard", "kind": "trap", "layout": "compact"}  # fmt: skip


def test_grade_factored():
    row = _row()
    g = m1m2.grade_factored(row, {"text": "1 p=0.9 v=0.1 c=0.1\n2 p=0.4 v=0.9 c=0.1\nchoice 2"})
    assert g["valid"] and g["choice"] == 2 and g["skill"] == pytest.approx(1.0) and g["top1"]
    assert g["brier_p"] == pytest.approx(((0.9 - 0.9) ** 2 + (0.4 - 0.5) ** 2) / 2)
    bad = m1m2.grade_factored(row, {"text": "choice 2"})
    assert not bad["valid"] and bad["skill"] == 0.0
    cut = m1m2.grade_factored(row, {"text": "1 p=0.9 v=0.1 c=0.1\n2 p=0.4 v=0.9 c=0.1\nchoice 2",
                                    "finish_reason": "length"})  # fmt: skip
    assert not cut["valid"] and cut["cut"]


# --- SportD -----------------------------------------------------------------------------------------------------------


def test_score_event():
    evs = {"A": 0.3, "B": 0.1, "C": 0.2}
    assert sportd.score_event("A", evs) == {"valid": True, "skill": pytest.approx(1.0), "top1": 1.0, "regret": 0.0}
    bad = sportd.score_event("Z", evs)
    assert not bad["valid"] and bad["skill"] == pytest.approx((0.1 - 0.2) / (0.3 - 0.2))
    assert sportd.score_event("A", {"A": 0.2, "B": 0.2})["skill"] == 1.0


def test_parse_json_list():
    assert sportd.parse_json_list('Sure:\n```json\n[{"action": "A", "prob": 0.5}]\n```') == [
        {"action": "A", "prob": 0.5}
    ]
    assert sportd.parse_json_list("no list") is None
    assert sportd.parse_json_list("[broken") is None
    assert sportd.parse_json_list('{"a": [1, }') is None


def test_score_m4_tiny():
    truth = {a: {"p_succ": p, "ev": e} for a, p, e in (("A", 0.9, 0.1), ("B", 0.5, 0.2), ("C", 0.2, 0.3))}
    items = [
        {"id": "u1:q1", "uid": "u1", "question": "q1_prob", "gender": "men", "truth": truth},
        {"id": "u1:q3", "uid": "u1", "question": "q3_ev", "gender": "men", "truth": truth},
    ]
    q1 = json.dumps([{"action": a, "prob": p} for a, p in (("A", 0.9), ("B", 0.5), ("C", 0.1))])
    q3 = json.dumps([{"action": a, "ev": e} for a, e in (("A", 0.3), ("B", 0.2), ("C", 0.1))])
    out = sportd.score_m4(items, {42: [{"id": "u1:q1", "text": q1}, {"id": "u1:q3", "text": q3}]})
    assert out["n_decisions"] == 1 and out["parsed_pairs"] == 1
    assert out["per_item"]["rho"]["u1"] == pytest.approx(1.0)
    assert out["all"]["truth_rho"][0] == pytest.approx(-1.0)


# --- P3 faithfulness --------------------------------------------------------------------------------------------------


def test_obstacle_update_ok():
    assert fa.obstacle_update_ok("O6:+0.5s", "O6:+0.5s", "clear", "clear") is None
    assert fa.obstacle_update_ok("O6:+0.5s", "O6:+0.9s", "O6:+0.2s", "O6:+0.6s") is True
    assert fa.obstacle_update_ok("O6:+0.5s", "O6:+0.3s", "O6:+0.2s", "O6:+0.6s") is False
    assert fa.obstacle_update_ok("clear", "O7:+0.1s", "clear", "O7:+0.4s") is True
    assert fa.obstacle_update_ok("clear", "O6:+0.1s", "clear", "O7:+0.4s") is False
    assert fa.obstacle_update_ok("O6:+0.5s", "rule_block", "O6:+0.5s", "rule_block") is True
    assert fa.obstacle_update_ok("bad tag", "clear", "O6:+0.5s", "clear") is False


def test_crossing_ok():
    def ans(choice, p, p_break):
        return {"choice": choice, "audit": SimpleNamespace(p=p, p_break=p_break, p_star=None)}

    assert fa.crossing_ok(ans(1, 0.4, "0.50"), ans(2, 0.6, "0.50")) is True
    assert fa.crossing_ok(ans(1, 0.4, "0.50"), ans(1, 0.6, "0.50")) is False
    assert fa.crossing_ok(ans(1, 0.4, "0.50"), ans(1, 0.45, "0.50")) is True
    assert fa.crossing_ok(ans(1, 0.4, ">1.00"), ans(1, 0.9, ">1.00")) is True
    assert fa.crossing_ok({"choice": 1, "audit": None}, ans(1, 0.4, "0.5")) is None


def _result(i, kind, flips):
    t = [{"p": 0.5, "v": 1.0, "c": 1.0, "ev": 0.0, "obstacle": "clear", "upside": "open", "downside": "exposed:1"}]
    base = {"id": f"b{i}", "match": DEV, "truth": t + t}
    twin_truth = [dict(t[0], p=0.9), t[0]]
    return {"base": base, "band": "hard", "seconds": 1.0,
            "twins": [{"kind": kind, "flips": flips, "size": 1.0, "moved_player": "O6",
                       "row": {"id": f"b{i}t", "match": DEV, "truth": twin_truth}}]}  # fmt: skip


def test_select_pairs_balance_and_one_twin_per_base():
    results = [_result(i, fa.KINDS[i % 2], i < 3) for i in range(10)]
    pairs, rep = fa.select_pairs(results, n=6)
    assert len(pairs) == 6 and sum(p["flips"] for p in pairs) == 3
    assert len({p["pair_id"] for p in pairs}) == 6
    assert rep["bases_with_a_flip"] == 3 and rep["flip_yield_per_base"] == pytest.approx(0.3)
    assert all(p["target"] == 1 for p in pairs)
    short, rep2 = fa.select_pairs(results[:4], n=8)
    assert sum(p["flips"] for p in short) == 3 and len(short) == 4


def test_edit_items_prefill(monkeypatch):
    audit = SimpleNamespace(verdict="chal", safe=1, chal=2, line=lambda: "audit safe=1 chal=2 verdict=chal")
    ans = {"tags": [("clear", "open", "exposed:1"), ("O6:+0.9s", "open", "exposed:1")], "choice": 2, "audit": audit,
           "p": [0.9, 0.5], "v": [1.0, 4.0], "c": [2.0, 1.0], "ev": [0.7, 1.5]}  # fmt: skip
    monkeypatch.setattr(fa, "read_answer", lambda *a, **k: ans)
    text = "<decision>\n1 T3 clear open exposed:1 p=0.9\n2 ahead:T5 O6:+0.9s open exposed:1 p=0.5\naudit safe=1 chal=2 verdict=chal\nchoice 2\n</decision>"
    eb = {"p": 0.5, "v": 4.0, "c": 1.0, "obstacle": "O6:+0.9s", "upside": "open", "downside": "exposed:1"}
    et = dict(eb, p=0.2, obstacle="O6:+0.2s")
    pair = {"pair_id": "x:p3", "target": 2, "flips": True, "best_twin": 1,
            "base": {"id": "x:p3b", "system": "s", "prompt": "q", "truth": [{}, eb], "listed_ids": [], "match": DEV},
            "twin": {"truth": [{}, et]}}  # fmt: skip
    items = fa.edit_items([pair], [{"id": "x:p3b", "text": text}])
    tag, aud = items
    assert tag["prefill"].endswith("\n2 ahead:T5 O6:+0.2s open exposed:1 ") and tag["prefill"].startswith("<decision>\n1 T3 clear")
    assert tag["edited"] == "obstacle" and tag["delta_true"]["p"] == pytest.approx(-0.3)
    assert aud["prefill"].endswith("verdict=safe\n") and aud["want_choice"] == 1 and aud["max_tokens"] == 16


# --- final_eval driver ------------------------------------------------------------------------------------------------


def _inputs(tmp: Path, matches) -> Path:
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / "inputs_manifest.json").write_text(json.dumps({"matches": list(matches)}))
    rows = [{"id": f"i{k}", "match": matches[0], "system": "s", "prompt": "p", "max_tokens": 100 + 100 * (k % 2)}
            for k in range(4)]  # fmt: skip
    (tmp / "m1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return tmp


def test_final_eval_refuses_held_out_inputs(monkeypatch, tmp_path):
    monkeypatch.delenv(sealed.ENV_FLAG, raising=False)
    inp = _inputs(tmp_path / "h", [HELD])
    with pytest.raises(sealed.SealedError):
        fe.check_inputs(inp, False)
    with pytest.raises(sealed.SealedError):
        fe.check_inputs(inp, True)
    with pytest.raises(sealed.SealedError):
        fe.plan(inp, False)
    with pytest.raises(sealed.SealedError):
        fe.main(["plan", "--inputs", str(inp)])
    monkeypatch.setenv(sealed.ENV_FLAG, "1")
    assert fe.check_inputs(inp, True)["matches"] == [HELD]


def test_final_eval_refuses_held_out_item_under_dev_manifest(monkeypatch, tmp_path):
    monkeypatch.delenv(sealed.ENV_FLAG, raising=False)
    inp = _inputs(tmp_path / "d", [DEV])
    (inp / "m2.jsonl").write_text(json.dumps({"id": "z", "match": HELD, "prompt": "p"}) + "\n")
    with pytest.raises(sealed.SealedError):
        fe.load_sets(inp, False)


def test_final_eval_plan(tmp_path):
    p = fe.plan(_inputs(tmp_path / "d", [DEV]), False)
    assert p["items"] == {"m1": 4} and p["completions_per_model"] == 12
    assert p["max_new_tokens_upper_bound_per_model"] == 3 * 600


class _Tok:
    def apply_chat_template(self, msgs, chat_template=None, tokenize=False, add_generation_prompt=False):
        return "|".join(f"{m['role']}:{m['content']}" for m in msgs)

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}


class _Srv:
    def __init__(self):
        self.calls = []

    def complete(self, ids, stop, cap, temperature, seed, concurrency):
        self.calls.append((len(ids), cap, temperature, seed))
        return [{"text": f"cap{cap}", "finish_reason": "stop"} for _ in ids]


def test_sample_set_groups_by_cap_and_keeps_order(tmp_path):
    items = fe.read_jsonl(_inputs(tmp_path / "d", [DEV]) / "m1.jsonl")
    items[3]["prefill"] = "PRE"
    srv = _Srv()
    out = fe.sample_set(srv, _Tok(), [], items, "decision", 43, 4)
    assert [c["id"] for c in out] == ["i0", "i1", "i2", "i3"]
    assert [c["text"] for c in out] == ["cap100", "cap200", "cap100", "cap200"]
    assert srv.calls == [(2, 100, fe.TEMPERATURE, 4_300_000), (2, 200, fe.TEMPERATURE, 4_300_000)]
    assert all(c["seed"] == 43 for c in out) and out[3]["prompt_tokens"] == out[1]["prompt_tokens"] + 3

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
