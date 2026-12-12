import json
from pathlib import Path

import pytest

from halo_sport.eval import schema_suite as ss

SUITE = Path("/Users/admin/Projects/white/data/phase3/stage2/devsuite")
pytestmark = pytest.mark.skipif(not (SUITE / "pairs5d.jsonl").exists(), reason="development suite not built here")


def _raw(tmp: Path, fn) -> Path:
    for name in ("pairs5d", "copy5d"):
        rows = [json.loads(x) for x in (SUITE / f"{name}.jsonl").read_text().splitlines() if x.strip()]
        with (tmp / f"{name}.seed42.jsonl").open("w") as f:
            for r in rows:
                f.write(json.dumps({"id": r["id"], "answers": [{"text": fn(r), "finish_reason": "stop"}]}) + "\n")
    return tmp


def test_engine_answers_score_perfect(tmp_path):
    res = ss.score(SUITE, _raw(tmp_path, lambda r: r["target"]))
    assert res["pairs5d"]["all"]["both_correct"]["mean"] == 1.0
    assert res["pairs5d"]["all"]["copy"]["mean"] == 1.0
    assert res["copy5d"]["all"]["copy_complete"]["mean"] == 1.0


def test_empty_answers_count_as_misses(tmp_path):
    res = ss.score(SUITE, _raw(tmp_path, lambda r: ""))
    assert res["pairs5d"]["all"]["both_correct"]["mean"] == 0.0
    assert res["pairs5d"]["all"]["valid"]["mean"] == 0.0
    assert res["copy5d"]["all"]["copy_complete"]["mean"] == 0.0


def test_missing_rows_count_as_misses(tmp_path):
    (tmp_path / "pairs5d.seed42.jsonl").write_text("")
    (tmp_path / "copy5d.seed42.jsonl").write_text("")
    res = ss.score(SUITE, tmp_path)
    assert res["pairs5d"]["all"]["both_correct"]["mean"] == 0.0
    assert res["copy5d"]["all"]["valid"]["mean"] == 0.0


def test_mcnemar_exact():
    assert ss.mcnemar_exact([1, 1, 1, 0], [1, 1, 1, 0])["p_exact"] == 1.0
    r = ss.mcnemar_exact([1] * 10 + [0] * 5, [0] * 10 + [0] * 5)
    assert r["a_only"] == 10 and r["b_only"] == 0 and r["p_exact"] == float(f"{2 / 2**10:.3g}")

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
