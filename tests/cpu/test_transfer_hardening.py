"""Stage 1 hardening of the transfer scorer: the seal refuses before any open, written vs reconstructed vs missing
audits, the common free-choice readout, the in-memory v4 re-render, and fixture answers through the public entry
point (``evaluate_predictions``). Every fixture set is generated into ``tmp_path``; no sealed file is read."""

from __future__ import annotations

import builtins
import json
import shutil
from pathlib import Path

import pytest

from halo_sport import transfer_eval as te
from halo_sport.eval import sealed
from halo_sport.nonsport import write_poker_dataset
from halo_sport.reward import SYSTEM_PROMPT


@pytest.fixture(scope="module")
def poker(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("fx") / "m10a"
    write_poker_dataset(d, n=24, seed=77, write_counterfactuals=False)
    return d


def test_seal_refuses_before_any_open(monkeypatch, tmp_path):
    touched = []

    def boom(*a, **k):
        touched.append(a)
        raise AssertionError("a sealed file was opened")

    for name in ("read_text", "read_bytes", "exists", "open", "is_file", "stat"):
        monkeypatch.setattr(Path, name, boom)
    monkeypatch.setattr(builtins, "open", boom)
    monkeypatch.setattr(te, "sha256_file", boom)
    for s in sealed.TRANSFER_SETS:
        for env in ({}, {"HALO_FINAL_EVAL": "1"}):
            with pytest.raises(sealed.SealedError):
                te.load_transfer_dataset(tmp_path / "data" / "eval" / s, environ=env)
        with pytest.raises(sealed.SealedError):  # the flag without the environment is not enough
            te.load_transfer_dataset(tmp_path / "eval" / s.upper(), final_sealed_run=True, environ={})
    assert touched == []


def test_seal_opens_in_the_armed_final_run(poker, tmp_path):
    sealed_dir = tmp_path / "eval" / "m10a"
    shutil.copytree(poker, sealed_dir)
    rows, man, _ = te.load_transfer_dataset(sealed_dir, final_sealed_run=True, environ={"HALO_FINAL_EVAL": "1"})
    assert len(rows) == 24 and man["benchmark"].startswith("M10a_")


def test_generators_refuse_to_write_into_a_sealed_dir(tmp_path):
    with pytest.raises(sealed.SealedError):
        write_poker_dataset(tmp_path / "eval" / "m10a", n=4, seed=1, write_counterfactuals=False)


def test_rerender_is_format_only(poker):
    rows, _, _ = te.load_transfer_dataset(poker)
    r = rows[0]
    assert r["system"] == SYSTEM_PROMPT and "ratio=" in r["target"]
    v3 = dict(r, target=te._strip_v4(r["target"]), system="old")
    again = te._rerender_row(v3)
    assert again["target"] == r["target"] and again["target_v3"] == v3["target"]
    bad = v3["target"].replace(v3["target"].splitlines()[-2], "choice 9")
    with pytest.raises(ValueError, match="beyond the format change"):
        te._rerender_row(dict(v3, target=bad))


def _compact(r: dict) -> str:
    best = max(range(len(r["truth"])), key=lambda i: r["truth"][i]["ev"]) + 1
    lines = [f"{k} p={t['p']:.3f} v={t['v']:.1f} c={t['c']:.1f}" for k, t in enumerate(r["truth"], start=1)]
    return "\n".join([*lines, f"choice {best}"])


def test_perfect_engine_answers(poker):
    rows, _, _ = te.load_transfer_dataset(poker)
    res = te.evaluate_predictions(rows, [r["target"] for r in rows])
    assert res["valid_rate"] == 1.0 and res["strict_top1"] == 1.0
    assert res["audit_sources"] == {"written": len(rows)}
    assert res["p_break_pos_evs_n"] > 0 and res["p_break_pos_evs_acc_005"] == 1.0
    assert res["free_choice_top1"] == 1.0 and res["free_choice_missing"] == 0


def test_compact_base_answers_get_no_written_audit_credit(poker):
    rows, _, _ = te.load_transfer_dataset(poker)
    res = te.evaluate_predictions(rows, [_compact(r) for r in rows], allow_base_format=True)
    assert res["valid_rate"] == 0.0 and res["lenient_top1"] == 1.0 and res["free_choice_top1"] == 1.0
    assert res["audit_sources"] == {"reconstructed": len(rows)}
    assert res["rule_following_rate"] is None  # needs a written audit
    assert res["p_break_pos_evs_n"] > 0 and res["p_break_pos_evs_acc_005"] == 0.0  # primary: no written audit
    assert res["p_break_reconstructed_acc_005"] == 1.0  # diagnostic only
    assert res["choice_is_own_argmax_reconstructed"] == 1.0


def test_malformed_omitted_and_wrong_audits(poker):
    rows, _, _ = te.load_transfer_dataset(poker)
    n = len(rows)
    garbage = te.evaluate_predictions(rows, ["I would rather not say."] * n)
    assert garbage["valid_rate"] == 0.0 and garbage["free_choice_missing"] == n
    assert garbage["audit_sources"] == {"missing": n} and garbage["p_break_pos_evs_acc_005"] == 0.0

    no_audit = [("\n".join(x for x in r["target"].splitlines() if not x.startswith("audit "))) for r in rows]
    res = te.evaluate_predictions(rows, no_audit)
    assert res["valid_rate"] == 0.0 and res["audit_sources"].get("written", 0) == 0
    assert res["free_choice_top1"] == 1.0  # the choice line is still read by the common readout

    def wrong(t: str) -> str:
        out = []
        for x in t.splitlines():
            if x.startswith("audit ") and "p_break=>1.00" not in x:
                head, pb = x.split("p_break=")
                val, rest = pb.split(" ", 1)
                x = f"{head}p_break={min(0.99, float(val) + 0.30):.2f} {rest}"
            out.append(x)
        return "\n".join(out)

    res = te.evaluate_predictions(rows, [wrong(r["target"]) for r in rows])
    assert res["audit_sources"] == {"written": n}
    assert res["p_break_pos_evs_acc_005"] == 0.0


def test_free_choice_readout_rule():
    assert te.free_choice("x\nchoice 2\n", 3) == 2
    assert te.free_choice("Choice: option #3", 3) == 3
    assert te.free_choice("choice 1\n...\nchoice 2", 2) == 2  # the last line wins
    assert te.free_choice("choice 7", 3) is None
    assert te.free_choice("I choose 2", 3) is None  # no other number is read
    assert te.free_choice("<think>choice 1</think>no line", 2) is None


def test_manifest_has_no_hidden_answers(poker):
    rows, _, _ = te.load_transfer_dataset(poker)
    assert all("prompt" in r and "truth" in r for r in rows)
    assert json.loads((poker / "manifest.json").read_text())["sha256"]["items.jsonl"]

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
