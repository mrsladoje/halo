"""Pool v4: the within-group variance shares of the reward parts, the part-scale solver, the matched choice-only
weight, and the selection that keeps pairs together and inside one split (synthetic data only)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from halo_sport.jobs import build_pool_v4 as p4

W = np.asarray(p4.PRD_WEIGHTS)


def _groups(sds, n_groups=400, g=8, seed=0, mix=None):
    """Synthetic groups: independent parts with the given within-group SDs (``mix`` correlates them)."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_groups):
        x = rng.normal(size=(g, len(sds))) * np.asarray(sds)
        if mix is not None:
            x = x @ mix
        out.append(x + rng.uniform(0, 1, size=len(sds)))  # group means do not matter
    return out


def test_shares_diag_formula_and_sum():
    gs = _groups([0.4, 0.1, 0.05, 0.02, 0.03, 0.2])
    sh = p4.variance_shares(gs, W)
    v = np.mean([np.var(g, axis=0) for g in gs], axis=0)
    want = (W**2 * v) / (W**2 * v).sum()
    assert np.allclose(sh, want)
    assert sh.sum() == pytest.approx(1.0)


def test_shares_cov_sum_to_one_and_equal_diag_without_correlation():
    gs = _groups([0.4, 0.1, 0.05, 0.02, 0.03, 0.2], n_groups=50)
    # exactly uncorrelated columns inside every group: diag and cov shares agree
    rng = np.random.default_rng(1)
    exact = []
    for _ in range(50):
        q, _ = np.linalg.qr(rng.normal(size=(8, 6)) - rng.normal(size=(8, 6)).mean(0))
        q = q - q.mean(axis=0)
        q, _ = np.linalg.qr(q)
        exact.append(q * np.array([0.4, 0.1, 0.05, 0.02, 0.03, 0.2]))
    c = p4.variance_shares(exact, W, cov=True)
    assert c.sum() == pytest.approx(1.0)
    assert np.allclose(c, p4.variance_shares(exact, W), atol=1e-6)
    assert p4.variance_shares(gs, W, cov=True).sum() == pytest.approx(1.0)


def test_cov_share_is_decomposition_of_total_variance():
    mix = np.eye(6) + 0.3 * np.ones((6, 6))
    gs = _groups([0.4, 0.1, 0.05, 0.02, 0.03, 0.2], mix=mix)
    sh = p4.variance_shares(gs, W, cov=True)
    tot = np.mean([np.var(g @ W) for g in gs])
    contrib = np.mean([[np.mean((g[:, k] * W[k] - (g[:, k] * W[k]).mean()) * (g @ W - (g @ W).mean()))
                        for k in range(6)] for g in gs], axis=0)  # fmt: skip
    assert np.allclose(sh, contrib / tot)


def test_solve_scales_diag_hits_targets_exactly():
    gs = _groups([0.45, 0.2, 0.15, 0.1, 0.1, 0.3])
    s, info = p4.solve_scales(gs, W)
    assert s[0] == pytest.approx(1.0)
    assert np.allclose(p4.variance_shares(gs, W * s), W / W.sum(), atol=1e-9)
    assert info["max_abs_error"] < 1e-9
    # closed form: (w_k s_k)^2 V_k proportional to w_k
    v = np.diag(p4.mean_cov(gs))
    r = (W * s) ** 2 * v / W
    assert np.allclose(r, r[0])


def test_solve_scales_custom_target_and_anchor():
    gs = _groups([0.2, 0.2, 0.2, 0.2, 0.2, 0.2])
    t = [0.5, 0.1, 0.1, 0.1, 0.1, 0.1]
    s, info = p4.solve_scales(gs, W, target=t, anchor=2)
    assert s[2] == pytest.approx(1.0)
    assert np.allclose(info["realized"], t, atol=1e-9)


def test_solve_scales_cov_converges_on_correlated_parts():
    mix = np.eye(6) + 0.25 * np.ones((6, 6))
    gs = _groups([0.45, 0.2, 0.15, 0.1, 0.1, 0.3], mix=mix, seed=3)
    s, info = p4.solve_scales(gs, W, cov=True)
    assert info["max_abs_error"] < 1e-4, info
    assert np.allclose(p4.variance_shares(gs, W * s, cov=True), W / W.sum(), atol=1e-4)


def test_solve_scales_part_without_variance_is_reported_and_clipped():
    gs = _groups([0.4, 0.1, 0.05, 0.0, 0.03, 0.2])
    s, info = p4.solve_scales(gs, W)
    assert "r_why" in info["parts_without_variance"]
    assert s[3] == pytest.approx(1.0)
    live = np.array([1, 1, 1, 0, 1, 1], dtype=bool)
    want = np.where(live, W, 0) / W[live].sum()
    assert np.allclose(info["realized"], want, atol=1e-9)


def test_choice_only_matched_weight():
    gs = _groups([0.4, 0.1, 0.05, 0.02, 0.03, 0.2])
    m = p4.choice_only_matched(gs, W)
    w = m["w_choice_mean_sd"]
    one = [w, 0, 0, 0, 0, 0]
    assert p4.total_sd(gs, one)["mean_sd"] == pytest.approx(m["full"]["mean_sd"])
    assert p4.total_sd(gs, [m["w_choice_rms_sd"], 0, 0, 0, 0, 0])["rms_sd"] == pytest.approx(m["full"]["rms_sd"])


def test_share_report_shapes():
    gs = _groups([0.4, 0.1, 0.05, 0.02, 0.03, 0.2], n_groups=30)
    rep = p4.share_report(gs)
    assert rep["groups"] == 30
    assert sum(rep["scaled_diag"]["effective_weights_normalized"].values()) == pytest.approx(1.0)
    assert sum(rep["scaled_diag"]["shares_diag"].values()) == pytest.approx(1.0)
    for k, w in zip(p4.PARTS, W, strict=True):
        assert rep["scaled_diag"]["shares_diag"][k] == pytest.approx(w, abs=1e-9)
    sdm = list(rep["scaled_diag"]["effective_weights_sd_matched"].values())
    assert p4.total_sd(gs, sdm)["mean_sd"] == pytest.approx(p4.total_sd(gs, W)["mean_sd"])
    m = rep["scaled_diag"]["choice_only_vs_sd_matched"]
    assert m["full"]["mean_sd"] == pytest.approx(p4.total_sd(gs, W)["mean_sd"])


# ---------------------------------------------------------------------------------------------------------------------
# Selection: pairs stay together and in one split; quotas
# ---------------------------------------------------------------------------------------------------------------------


def _cands():
    cands = {}
    k = 0
    for split in ("train", "val"):
        for band in p4.BANDS:
            for kind in ("trap", "safe"):
                for j in range(20):
                    i = f"p{k}"
                    k += 1
                    cands[i] = {"id": i, "type": "plain", "family": "plain", "band": band, "kind": kind,
                                "split": split}  # fmt: skip
        for fam in p4.FAMILIES:
            for h in (False, True):
                for j in range(20):
                    pid = f"{fam}:{h}:{split}:{j}"
                    for m in (0, 1):
                        i = f"{pid}:{m}"
                        cands[i] = {"id": i, "type": "stakes", "family": fam, "band": "medium", "kind": "safe",
                                    "split": split, "pair_id": pid, "member": m, "hint": h}  # fmt: skip
    return cands


def _grp(valid, spread):
    return {"valid": valid, "choice_spread": spread}


def test_select_keeps_pairs_and_split():
    cands = _cands()
    groups = {}
    for i, c in cands.items():
        # only member 1 of each pair is useful; member 0 has no spread
        groups[i] = _grp(8, 0.2 if c["type"] == "plain" or c.get("member") == 1 else 0.0)
    pick, rep = p4.select_rows(cands, groups, 160, "train")
    assert all(cands[i]["split"] == "train" for i in pick)
    pairs = {}
    for i in pick:
        if cands[i]["type"] == "stakes":
            pairs.setdefault(cands[i]["pair_id"], []).append(i)
    assert pairs and all(len(v) == 2 for v in pairs.values())
    st = [i for i in pick if cands[i]["type"] == "stakes"]
    assert len(st) == 80
    assert np.mean([cands[i]["hint"] for i in st]) == pytest.approx(0.5)
    assert {cands[i]["family"] for i in st} == set(p4.FAMILIES)
    plain = [i for i in pick if cands[i]["type"] == "plain"]
    assert len(plain) == 80
    for b in p4.BANDS:
        kinds = [cands[i]["kind"] for i in plain if cands[i]["band"] == b]
        assert abs(kinds.count("trap") - kinds.count("safe")) <= 1


def test_select_drops_groups_without_spread_or_valid_answers():
    cands = _cands()
    groups = {i: _grp(5 if c["type"] == "plain" else 8, 0.5) for i, c in cands.items()}  # plain: too few valid
    pick, rep = p4.select_rows(cands, groups, 100, "val")
    assert not [i for i in pick if cands[i]["type"] == "plain"]
    assert rep["shortfall"]
    assert all(cands[i]["split"] == "val" for i in pick)


def test_split_of_is_deterministic_and_near_share():
    ids = [f"m:1:{k}" for k in range(4000)]
    a = [p4.split_of(i) for i in ids]
    assert a == [p4.split_of(i) for i in ids]
    assert abs(a.count("val") / len(a) - p4.VAL_SHARE) < 0.03


def test_group_parts_scores_answers():
    truth = [{"p": 0.9, "v": 1.0, "c": 1.0, "ev": 0.8, "is_shot": False, "obstacle": "clear", "upside": "open",
              "downside": "exposed:1", "target": "T1"},
             {"p": 0.5, "v": 1.0, "c": 1.0, "ev": 0.0, "is_shot": False, "obstacle": "clear", "upside": "open",
              "downside": "exposed:1", "target": "T2"}]  # fmt: skip
    from halo_sport.reward import OptionTruth, engine_answer  # noqa: PLC0415

    target = engine_answer([OptionTruth(**o) for o in truth])
    item = {"id": "x", "truth": truth, "listed_ids": [], "prompt": ""}
    m, nv, n = p4.group_parts(item, [{"text": target}, {"text": "nonsense"}, {"text": target, "finish_reason": "length"}])
    assert (nv, n) == (1, 3)
    assert m.shape == (1, 6) and m[0, 0] == pytest.approx(1.0)
    json.dumps(m.tolist())

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
