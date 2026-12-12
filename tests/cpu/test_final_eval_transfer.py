"""final_eval with the sealed transfer sets: refusal before open, prepare in the armed run, resume, scoring."""

import json
import shutil

import pytest

from halo_sport.eval import sealed
from halo_sport.jobs import final_eval as fe
from halo_sport.nonsport import write_poker_dataset


@pytest.fixture()
def armed(monkeypatch):
    monkeypatch.setenv("HALO_FINAL_EVAL", "1")


def test_load_sets_refuses_transfer_before_open(tmp_path, monkeypatch):
    monkeypatch.delenv("HALO_FINAL_EVAL", raising=False)
    monkeypatch.setattr(fe.Path, "exists", lambda self: (_ for _ in ()).throw(AssertionError("stat before seal")))
    with pytest.raises(sealed.SealedError):
        fe.load_sets(tmp_path, False, ["t_m8"])
    with pytest.raises(sealed.SealedError):
        fe.load_sets(tmp_path, True, ["t_m10a"])  # the flag alone is not enough


def test_prepare_resume_and_score(tmp_path, monkeypatch, armed):
    fx = tmp_path / "fx" / "m10a"
    write_poker_dataset(fx, n=12, seed=5, write_counterfactuals=False)
    shutil.copytree(fx, tmp_path / "in" / "eval" / "m10a")
    monkeypatch.setattr(fe, "TRANSFER", {"t_m10a": "m10a"})
    with pytest.raises(sealed.SealedError):
        fe.prepare_transfer(tmp_path / "in", tmp_path / "prep", False)
    rep = fe.prepare_transfer(tmp_path / "in", tmp_path / "prep", True)
    assert rep["t_m10a"]["items"] == 12
    sets = fe.load_sets(tmp_path / "prep", True, ["t_m10a"])
    items = sets["t_m10a"]
    assert all(it["prompt_neutral"] and "ratio=" in it["target"] for it in items)
    # resume: a complete (set, seed) file is kept; a partial one is not
    f = tmp_path / "raw" / "t_m10a.seed42.jsonl"
    fe._write(f, [{"id": it["id"], "text": it["target"], "seed": 42} for it in items])
    assert fe.complete(f, items)
    fe._write(f, [{"id": it["id"], "text": it["target"], "seed": 42} for it in items[:-1]])
    assert not fe.complete(f, items)
    m1 = fe.expected_manifest("sft", "m", "decision", sets, [42, 43], tmp_path / "prep")
    m2 = fe.expected_manifest("sft", "m", "decision", sets, [42, 44], tmp_path / "prep")
    assert {k: m1[k] for k in fe.RESUME_KEYS} != {k: m2[k] for k in fe.RESUME_KEYS}
    # scoring through the real reader (m1m2.read_completions: {seed: [completion]}): perfect answers on seed 42,
    # one missing completion on seed 43 (Dec 10: the scorer read the seed keys as item ids and lost every answer)
    from halo_sport.eval import m1m2  # noqa: PLC0415

    raw = tmp_path / "raw2"
    fe._write(raw / "t_m10a.seed42.jsonl", [{"id": it["id"], "text": it["target"], "seed": 42} for it in items])
    fe._write(raw / "t_m10a.seed43.jsonl", [{"id": it["id"], "text": it["target"], "seed": 43} for it in items[1:]])
    comps = m1m2.read_completions(raw)["t_m10a"]
    res = fe.score_transfer(items, comps, "decision")
    assert res["per_seed"][42]["valid_rate"] == 1.0 and res["per_seed"][43]["missing_completions"] == 1
    assert res["per_seed"][43]["valid_rate"] < 1.0
    assert json.dumps(res)

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
