"""The final report's statistics on synthetic numbers (no sealed data)."""

from __future__ import annotations

import numpy as np
import pytest

from halo_sport.jobs import final_report as fr


def test_scene_key():
    assert fr.scene("2010085:1234:c:m:777") == "2010085:1234"
    assert fr.scene("2010085:1234:777|summary") == "2010085:1234"


def test_cluster_paired_moves_clusters_together():
    a = {f"m:{s}:{k}": 1.0 for s in range(30) for k in range(2)}
    b = {k: 0.0 for k in a}
    d = fr.cluster_paired(a, b, fr.scene, n_boot=500)
    assert d["diff"] == 1.0 and d["lo"] == 1.0 and d["hi"] == 1.0 and d["clusters"] == 30 and d["n"] == 60
    assert fr.cluster_paired({}, {})["n"] == 0


def test_mcnemar_and_holm():
    a = {str(i): 1.0 for i in range(10)}
    b = {str(i): 0.0 for i in range(10)}
    m = fr.mcnemar(a, b)
    assert m["a_only"] == 10 and m["b_only"] == 0 and abs(m["p_exact"] - 2 / 1024) < 1e-6
    h = fr.holm({"x": 0.01, "y": 0.04, "z": None})
    assert h["x"] == 0.02 and h["y"] == 0.04 and h["z"] is None


def test_two_level_verdicts():
    rng = np.random.default_rng(0)
    zero = [{f"s{j}": list(rng.normal(0, 0.01, 2)) for j in range(200)} for _ in range(3)]
    assert fr.two_level(zero, draws=300)["verdict"] == "equivalent"
    up = [{f"s{j}": [0.2, 0.2] for j in range(50)} for _ in range(3)]
    r = fr.two_level(up, draws=300)
    assert r["verdict"] == "higher" and r["sign_count_pos"] == 3 and r["n_seeds"] == 3


def test_figure1_svg(tmp_path):
    lv = {f"{p:.2f}": {"penalty": 100 * p / (1 - p), "winnings": 1000 * (1 - p), "always_answer": 500 - 1000 * p}
          for p in (0.1, 0.3, 0.5, 0.7, 0.9)}  # fmt: skip
    out = tmp_path / "f.svg"
    fr.figure1_svg(lv, lv, out, "t")
    assert out.read_text().startswith("<svg") and out.read_text().count("<polyline") == 3

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
