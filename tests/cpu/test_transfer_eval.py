"""Unit tests for the additive zero-shot transfer evaluation harness (halo_sport/transfer_eval.py)."""

from __future__ import annotations

from pathlib import Path

import pytest

from halo_sport.nonsport import write_poker_dataset
from halo_sport.reward import OptionTruth, engine_answer
from halo_sport.transfer_eval import (
    build_baseline_prompt,
    evaluate_predictions,
    load_transfer_dataset,
    paired_bootstrap_ci,
    parse_base_answer,
    score_counterfactual_pairs,
    spearman_rho,
)


def test_load_transfer_dataset_sha_verification_and_train_isolation(tmp_path: Path):
    eval_dir = tmp_path / "fx" / "m10a"
    write_poker_dataset(eval_dir, n=20, seed=1234, write_counterfactuals=False)
    rows, manifest, extras = load_transfer_dataset(eval_dir)
    assert len(rows) == 20
    assert manifest["benchmark"] == "M10a_poker"
    assert "base_check_40.jsonl" in extras

    # Tampering with items.jsonl MUST fail SHA-256 verification
    (eval_dir / "items.jsonl").write_text((eval_dir / "items.jsonl").read_text() + "\n")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_transfer_dataset(eval_dir)

    # Loading from any training-like directory name MUST be refused
    bad_dir = tmp_path / "train" / "m10a"
    bad_dir.mkdir(parents=True)
    with pytest.raises(ValueError, match="training-like"):
        load_transfer_dataset(bad_dir)


def test_baseline_prompts_base_parser_and_pre_registered_metrics(tmp_path: Path):
    eval_dir = tmp_path / "fx" / "m10a"
    write_poker_dataset(eval_dir, n=20, seed=42, write_counterfactuals=False)
    rows, _, _ = load_transfer_dataset(eval_dir)

    # Check all 4 baseline prompt modes + few-shot wrapper
    for mode in ("halo_contract", "neutral", "risk_steered", "factored"):
        sys_p, user_p = build_baseline_prompt(rows[0], mode=mode)
        assert rows[0]["prompt"] in user_p
        if mode != "halo_contract":
            assert "chips" in sys_p

    _, fs_user = build_baseline_prompt(rows[0], mode="neutral", few_shot_examples=[("EX_IN", "EX_OUT")])
    assert "Example 1:\nEX_IN\nAnswer:\nEX_OUT" in fs_user

    # Oracle Halo targets -> 100% valid, skill=1.0, rule_following=1.0, brier=0.0, p_break acc=1.0
    oracle_preds = [r["target"] for r in rows]
    res_oracle = evaluate_predictions(rows, oracle_preds)
    assert res_oracle["valid_rate"] == 1.0
    assert res_oracle["strict_skill"] == 1.0
    assert res_oracle["lenient_skill"] == 1.0
    assert res_oracle["rule_following_rate"] == 1.0
    assert res_oracle["nontrivial_brier_p"] == pytest.approx(0.0, abs=1e-3)
    assert res_oracle["p_break_pos_evs_n"] > 0
    assert res_oracle["p_break_pos_evs_acc_005"] == 1.0

    # Compact base-model format: invalid under strict Halo contract, but parsed cleanly with allow_base_format=True
    base_preds = []
    for r in rows:
        lines = []
        best_i = max(range(len(r["truth"])), key=lambda i: r["truth"][i]["ev"]) + 1
        for k, t in enumerate(r["truth"], start=1):
            lines.append(f"{k} p={t['p']:.3f} v={t['v']:.1f} c={t['c']:.1f}")
        lines.append(f"choice {best_i}")
        base_preds.append("\n".join(lines))

    parsed0 = parse_base_answer(base_preds[0], [OptionTruth(**t) for t in rows[0]["truth"]])
    assert parsed0.source_format == "base_pvc" and not parsed0.strict_valid
    res_base = evaluate_predictions(rows, base_preds, allow_base_format=True)
    assert res_base["valid_rate"] == 0.0
    assert res_base["strict_skill"] == 0.0
    assert res_base["lenient_skill"] == 1.0
    assert res_base["rule_following_rate"] is None  # no written audit: no rule-following credit
    assert res_base["choice_is_own_argmax_reconstructed"] == 1.0
    assert res_base["nontrivial_brier_p"] == pytest.approx(0.0, abs=1e-4)

    # Confirm poker fold (P=1, V=0, C=0) is excluded from nontrivial_p_count
    total_opts = sum(len(r["truth"]) for r in rows)
    fold_opts = sum(1 for r in rows for t in r["truth"] if t["p"] == 1.0 and t["v"] == 0.0 and t["c"] == 0.0)
    assert res_base["nontrivial_p_count"] == total_opts - fold_opts


def test_paired_bootstrap_item_and_cluster_and_counterfactual_scorer():
    assert spearman_rho([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert spearman_rho([1, 2, 3, 4], [40, 30, 20, 10]) == pytest.approx(-1.0)

    a = [0.8, 0.9, 0.7, 0.85, 0.95, 0.75, 0.88, 0.92]
    b = [0.1, 0.2, 0.0, 0.15, 0.25, 0.05, 0.18, 0.22]
    ci_item = paired_bootstrap_ci(a, b, n_boot=500, seed=7)
    assert ci_item["delta"] == pytest.approx(0.7, abs=1e-4)
    assert ci_item["ci_low"] > 0.6 and ci_item["p_value"] < 0.05

    ci_clust = paired_bootstrap_ci(a, b, clusters=[0, 0, 1, 1, 2, 2, 3, 3], n_boot=500, seed=7)
    assert ci_clust["n_units"] == 4
    assert ci_clust["delta"] == pytest.approx(0.7, abs=1e-4)

    # Counterfactual scorer on a flip pair and an offside-invariance twin
    t_a = [
        OptionTruth(p=1.0, v=0.0, c=0.0, ev=0.0, obstacle="clear", upside="low", downside="loss"),
        OptionTruth(p=0.45, v=150.0, c=50.0, ev=40.0, obstacle="clear", upside="open", downside="loss"),
    ]
    t_b = [
        OptionTruth(p=1.0, v=0.0, c=0.0, ev=0.0, obstacle="clear", upside="low", downside="loss"),
        OptionTruth(p=0.15, v=150.0, c=50.0, ev=-20.0, obstacle="clear", upside="open", downside="loss"),
    ]
    row_a = {"truth": [vars(x) for x in t_a], "listed_ids": []}
    row_b = {"truth": [vars(x) for x in t_b], "listed_ids": []}
    cf_flip = {"a": row_a, "b": row_b}
    cf_twin = {"offside": row_a, "onside": row_a}

    res = score_counterfactual_pairs(
        [cf_flip, cf_twin],
        [engine_answer(t_a), engine_answer(t_a)],
        [engine_answer(t_b), engine_answer(t_a)],
    )
    assert res["both_correct_rate"] == 1.0
    assert res["flip_accuracy"] == 1.0
    assert res["invariance_rate"] == 1.0
    assert res["offside_carryover_error_rate"] == 0.0
    assert res["delta_p_direction_acc"] == 1.0

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
