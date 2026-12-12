"""The Gate 1b simple-rule check (``shortcut_rules``) and its fallback in the generator (``rule_balance``, PRD §8):
re-sample the option set of a decision a rule wins, else select rows, never change a label."""

from __future__ import annotations

import json

import numpy as np
import pytest

from halo_sport import generate_dataset as gd
from halo_sport import shortcut_rules as sr
from halo_sport import tracking_data as td
from halo_sport.decision import PerceptionConstants


def test_skill_is_zero_for_the_average_option_and_one_for_the_best():
    s = sr.option_skill([1.0, 2.0, 6.0])
    assert s.mean() == pytest.approx(0.0) and s[2] == pytest.approx(1.0)
    assert list(sr.option_skill([2.0, 2.0])) == [0.0, 0.0]


def test_rule_picks_read_p_aims_and_the_shot():
    p = [0.9, 0.4, 0.7]
    aims = [(30.0, 34.0), None, (60.0, 10.0)]  # option 2 is the shot: it aims at the goal
    picks = sr.rule_picks(p, aims, [False, True, False])
    assert {r: picks[r] for r in sr.RULES} == {"safest": 0, "riskiest": 1, "most_forward": 1,
                                               "highest_target_xt": 1, "shoot": 1, "first": 0, "last": 2}  # fmt: skip
    assert (picks["forward_2"], picks["forward_3"], picks["safest_2"]) == (2, 0, 2)  # by x: shot 105, 60, 30
    assert sr.rule_picks(p, [(30.0, 34.0), (50.0, 34.0), (40.0, 34.0)], [False] * 3)["shoot"] is None


def _outcome(row: dict) -> sr.RowRules:
    """Rule outcomes of a synthetic row: ``fwd`` is the most-forward rule's (skill, top-1); every other rule is
    neutral (skill 0, never the best). Pass-only rows only, so "always shoot" does not apply."""
    skill = dict.fromkeys(sr.RULES, 0.0) | {"shoot": None, "most_forward": row["fwd"][0]}
    top1 = dict.fromkeys(sr.RULES, False) | {"shoot": None, "most_forward": row["fwd"][1]}
    return sr.RowRules(skill, top1, dict(skill), ("all", "pass_only", row["band"]))


def _corpus(n: int, win: float, variants: int, seed: int) -> tuple[list[dict], dict[str, list[dict]]]:
    """``n`` balanced rows where "most forward" picks the best option with probability ``win``; each row has
    ``variants`` re-sampled option sets of its class and band where it wins with probability 0.15."""
    rng = np.random.default_rng(seed)

    def fwd(p_win: float) -> tuple[float, bool]:
        w = bool(rng.random() < p_win)
        return (1.0, True) if w else (float(rng.uniform(-0.6, 0.2)), False)

    rows, alts = [], {}
    for i in range(n):
        band = ("easy", "medium", "hard")[i % 6 // 2]
        row = {"id": f"r{i}", "band": band, "kind": ("trap", "safe")[i % 2], "speeds_hidden": False, "offside": True,
               "truth": [{"ev": float(i)}], "fwd": fwd(win)}  # fmt: skip
        rows.append(row)
        alts[row["id"]] = [dict(row, fwd=fwd(0.15), options_variant=a) for a in range(1, variants + 1)]
    return rows, alts


@pytest.fixture
def synthetic(monkeypatch):
    monkeypatch.setattr(sr, "row_rules", _outcome)


def _check_kept(rows, alts, out):
    by_id = {r["id"]: r for r in rows}
    assert len({r["id"] for r in out}) == len(out)
    for r in out:  # every kept row is the written row or one of its variants: no label changes
        assert any(r is x for x in [by_id[r["id"]], *alts.get(r["id"], [])])
        assert r["truth"] == by_id[r["id"]]["truth"]
    for band in ("easy", "medium", "hard"):
        kinds = [r["kind"] for r in out if r["band"] == band]
        assert kinds.count("trap") == kinds.count("safe")


def test_a_rule_that_wins_too_often_is_fixed_by_resampling_options(synthetic):
    rows, alts = _corpus(600, 0.45, 3, 1)
    before = sr.failures(sr.report(rows))
    assert any("most_forward: top-1" in f for f in before)
    out, info = gd.rule_balance(rows, alts)
    assert sr.failures(sr.report(out)) == [] == info["failures_after"]
    assert info["swaps"] > 0 and info["dropped"] == 0 and len(out) == len(rows)
    _check_kept(rows, alts, out)
    again, _ = gd.rule_balance(rows, alts)
    assert [id(r) for r in again] == [id(r) for r in out]  # deterministic


def test_without_variants_rows_are_selected_and_each_band_stays_50_50(synthetic):
    rows, _ = _corpus(600, 0.45, 0, 2)
    out, info = gd.rule_balance(rows, {})
    assert info["swaps"] == 0 and info["dropped"] > 0 and info["dropped"] % 2 == 0
    assert sr.failures(sr.report(out)) == []
    _check_kept(rows, {}, out)


def test_counterfactual_pairs_are_never_resampled_or_dropped(synthetic):
    rows, alts = _corpus(300, 0.6, 2, 3)
    for k in range(0, 40, 2):
        rows[k]["pair_id"] = rows[k + 1]["pair_id"] = f"p{k}"
    out, _ = gd.rule_balance(rows, alts)
    kept = {r["id"]: r for r in out}
    for r in rows[:40]:
        assert kept[r["id"]] is r


def test_variants_of_another_class_or_band_are_not_used(synthetic):
    rows, alts = _corpus(300, 0.6, 2, 4)
    for r in rows:
        for v in alts[r["id"]]:
            v["kind"] = "safe" if r["kind"] == "trap" else "trap"
    _, info = gd.rule_balance(rows, alts)
    assert info["swaps"] == 0


needs_data = pytest.mark.skipif(not (td.IDSSE / "").exists() or not td.SKILLCORNER.exists(),
                                reason="tracking data not available")  # fmt: skip


@needs_data
def test_resampled_option_sets_carry_the_labels_the_engine_gives_them():
    """A variant's keys and tags equal a fresh labelling of its option set on the same moment and seed."""
    consts = PerceptionConstants(key_samples=4, antithetic=True)
    found = gd.moments(gd.CALIBRATION[:1], carries=False)
    checked = 0
    for k in np.random.default_rng(5).choice(len(found), 20, replace=False):
        m, seed = found[int(k)], 1000 + int(k)
        d = gd.label(m, seed, consts)
        if d is None:
            continue
        for _, v in gd.resampled_decisions(d, seed, consts, 2):
            assert len(v.options) == len(d.options)
            assert any(o.ball_type.startswith("shot") for o in v.options) == any(
                o.ball_type.startswith("shot") for o in d.options)
            fresh = gd.label_frame(m, gd.true_frame(m), seed, consts, d.offside, (v.options, v.prompt_options))
            assert fresh.keys == v.keys and fresh.tags == v.tags
            assert (fresh.g, fresh.g_min, fresh.kind, fresh.band) == (v.g, v.g_min, v.kind, v.band)
            checked += 1
        if checked >= 2:
            break
    assert checked >= 2


def _fixed(rows, variants, win: float, seed: int):
    """Set the most-forward outcome of every row (``win`` = chance it picks the best) and make every variant a loss
    for the rule (skill -0.6): a minimizing balancer would swap them all in and push the rule far below uniform."""
    rng = np.random.default_rng(seed)
    for r in rows:
        r["fwd"] = (1.0, True) if rng.random() < win else (-0.2, False)
        for v in variants[r["id"]]:
            v["fwd"] = (-0.6, False)


def test_a_rule_in_bounds_keeps_the_original_option_sets(synthetic):
    rows, alts = _corpus(600, 0.0, 3, 5)
    _fixed(rows, alts, 1 / 6, 5)  # mean skill near 0: inside the bounds
    assert sr.failures(sr.report(rows)) == []
    out, info = gd.rule_balance(rows, alts)
    assert info["swaps"] == 0 and info["dropped"] == 0
    assert all(a is b for a, b in zip(out, rows, strict=True))


def test_balance_is_two_sided_a_rule_never_ends_below_the_bound(synthetic):
    """A rule far above uniform is pulled to the bound, never past it to "never pick it"."""
    rows, alts = _corpus(600, 0.0, 3, 6)
    _fixed(rows, alts, 0.45, 6)
    out, info = gd.rule_balance(rows, alts)
    x = sr.report(out)["all"]["most_forward"]
    assert info["swaps"] > 0 and -0.05 <= x["skill"] <= 0.05 and -0.05 <= x["credit"] <= 0.05
    assert sr.failures(sr.report(out)) == []


def test_a_rule_below_uniform_is_raised(synthetic):
    """'Never X' is a shortcut too: a rule that never picks the best is lifted into the bounds by variants it wins."""
    rows, alts = _corpus(600, 0.0, 3, 7)
    for r in rows:
        r["fwd"] = (-0.4, False)
    assert any("most_forward: skill -" in f for f in sr.failures(sr.report(rows)))
    out, info = gd.rule_balance(rows, alts)
    assert info["swaps"] > 0 and sr.failures(sr.report(out)) == []


def test_rank_k_rules_are_reported_not_gated():
    aims = [(30.0, 34.0), (80.0, 30.0), (60.0, 10.0), (50.0, 34.0)]
    picks = sr.rule_picks([0.9, 0.4, 0.7, 0.8], aims, [False] * 4)
    assert (picks["forward_2"], picks["forward_3"], picks["safest_2"]) == (2, 3, 3)
    assert sr.rule_picks([0.9, 0.4], aims[:2], [False] * 2)["forward_3"] is None
    tab = {s: {r: {"n": 10, "skill": 0.0, "top1": 0.1, "credit": 0.0} for r in sr.ALL_RULES} for s in sr.SCOPES}
    tab["all"]["forward_2"] |= {"skill": 0.4, "top1": 0.5}
    assert sr.failures(tab) == [] and "forward_2" in sr.format_table(tab)


def test_rows_only_merge_never_swaps_and_refuses_an_unbalanced_corpus(synthetic, tmp_path, monkeypatch):
    rows, alts = _corpus(300, 0.45, 3, 8)
    out, info = gd.rule_balance(rows, {})
    assert info["swaps"] == 0 and all(any(r is x for x in rows) for r in out)
    monkeypatch.setattr(gd, "rule_balance", lambda rows, variants: (rows, {"failures_after": ["all x: bad"],
                                                                            "dropped": 0}))  # fmt: skip
    monkeypatch.setattr(gd, "flip_quota", lambda rows: (rows, 0))
    monkeypatch.setattr(gd, "balance", lambda rows: (rows, 0))
    shard = tmp_path / "s0"
    shard.mkdir()
    (shard / gd.SHARD_FILE).write_text(json.dumps({"shard": 0, "shards": 1, "jobs_total": 1}))
    (shard / gd.LABELLED_FILE).write_text(json.dumps({"job": 0, "rows": [rows[0]], "kept": True}) + "\n")
    with pytest.raises(gd.UnbalancedCorpus):
        gd.merge([shard], tmp_path / "out")
    assert not (tmp_path / "out" / "rows.jsonl").exists()


def _feature_rows(n: int, leak: bool, seed: int):
    """Rows whose option features either mark the best option (a printed shortcut) or are noise."""
    rng = np.random.default_rng(seed)
    rows, feats = [], {}
    for i in range(n):
        k = int(rng.integers(4, 9))
        ev = rng.normal(size=k)
        x = rng.normal(size=(k, 3))
        if leak:
            x[:, 0] = (ev == ev.max()) + 0.3 * rng.normal(size=k)
        rows.append({"id": f"r{i}", "match": f"m{i % 10}", "band": "easy",
                     "truth": [{"ev": float(e), "is_shot": False} for e in ev]})  # fmt: skip
        feats[f"r{i}"] = x
    return rows, feats


@pytest.mark.parametrize("leak", [True, False])
def test_learned_check_finds_a_printed_shortcut_on_held_out_matches(monkeypatch, leak):
    rows, feats = _feature_rows(400, leak, 9)
    monkeypatch.setattr(sr, "option_features", lambda row: feats[row["id"]])
    out = sr.learned_check(rows)
    if leak:
        assert out["all"]["skill"] > 0.5 and not out["pass"] and len(out["confident_correct"]) == 50
    else:
        assert abs(out["all"]["skill"]) < 0.10 and out["pass"]

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
