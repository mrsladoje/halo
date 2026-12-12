"""The echoed-OPTIONS-cell rule of the transfer grader (analysis_plan Amendment 1, A6). Synthetic rows only."""

from __future__ import annotations

import pytest

from halo_sport import reward as rw
from halo_sport import transfer_eval as te
from halo_sport.nonsport import generate_poker_items
from halo_sport.reward import InvalidAnswer, OptionTruth, engine_answer, option_cells, parse_answer


def _rows(n=6, seed=4242):
    return [te._rerender_row(dict(r)) for r in generate_poker_items(n=8, seed=seed, id_prefix="echo")][:n]


def _truth(row):
    return [OptionTruth(**t) for t in row["truth"]]


def _echo(answer: str, option_id: int, extra: list[str]) -> str:
    """Insert ``extra`` fields right after the target of option ``option_id``'s line."""
    out = []
    for line in answer.splitlines():
        f = line.split(" ")
        if f and f[0] == str(option_id) and len(f) == 9:
            line = " ".join([*f[:2], *extra, *f[2:]])
        out.append(line)
    return "\n".join(out)


def test_option_cells_reads_poker_rows():
    for row in _rows():
        cells = option_cells(row["prompt"])
        assert len(cells) == len(row["truth"])
        assert all(c and all(" " not in x for x in c) for c in cells)
        # the type column (call / fold) is the first printed cell after the target
        assert {c[0] for c in cells} <= {"call", "fold"}


def test_nine_field_lines_unchanged():
    for row in _rows():
        tr = _truth(row)
        ans = engine_answer(tr)
        cells = option_cells(row["prompt"])
        a = parse_answer(ans, tr)
        b = parse_answer(ans, tr, echo_cells=cells)
        assert a.estimates == b.estimates and a.tags == b.tags and a.choice == b.choice
        assert b.echo_dropped == 0


def test_echo_one_cell_after_target_is_parsed():
    row = _rows()[0]
    tr, cells = _truth(row), option_cells(row["prompt"])
    ans = engine_answer(tr)
    canon = parse_answer(ans, tr)
    for j in range(len(cells[0])):
        echoed = _echo(ans, 1, [cells[0][j]])
        with pytest.raises(InvalidAnswer):
            parse_answer(echoed, tr)  # default: strict contract, no rule
        got = parse_answer(echoed, tr, echo_cells=cells)
        assert got.estimates == canon.estimates and got.tags == canon.tags and got.echo_dropped == 1


def test_echo_two_cells_in_order_is_parsed_out_of_order_invalid():
    row = _rows()[0]
    tr, cells = _truth(row), option_cells(row["prompt"])
    ans = engine_answer(tr)
    if len(cells[0]) < 2 or cells[0][0] == cells[0][1]:
        pytest.skip("row has fewer than 2 distinct cells")
    ok = _echo(ans, 1, cells[0][:2])
    assert parse_answer(ok, tr, echo_cells=cells).echo_dropped == 1
    bad = _echo(ans, 1, [cells[0][1], cells[0][0]])
    with pytest.raises(InvalidAnswer):
        parse_answer(bad, tr, echo_cells=cells)


def test_extra_token_not_in_row_is_invalid():
    row = _rows()[0]
    tr, cells = _truth(row), option_cells(row["prompt"])
    ans = engine_answer(tr)
    for extra in (["banana"], ["99999.5"]):
        with pytest.raises(InvalidAnswer):
            parse_answer(_echo(ans, 1, extra), tr, echo_cells=cells)
    other = [c for c in cells[1] if c not in cells[0]]
    if other:  # a cell printed only on ANOTHER option's row
        with pytest.raises(InvalidAnswer):
            parse_answer(_echo(ans, 1, other[:1]), tr, echo_cells=cells)


def test_echo_replacing_a_tag_is_invalid():
    row = _rows()[0]
    tr, cells = _truth(row), option_cells(row["prompt"])
    ans = engine_answer(tr)
    lines = ans.splitlines()
    for k, line in enumerate(lines):
        f = line.split(" ")
        if f[0] == "1" and len(f) == 9:
            f[2] = cells[0][0]  # 9 fields, a cell in the obstacle slot
            lines[k] = " ".join(f)
    with pytest.raises(InvalidAnswer):
        parse_answer("\n".join(lines), tr, echo_cells=cells)


def test_evaluate_predictions_echo_counts():
    rows = _rows(n=2)
    preds = []
    for i, row in enumerate(rows):
        ans = engine_answer(_truth(row))
        preds.append(_echo(ans, 1, [option_cells(row["prompt"])[0][0]]) if i == 0 else ans)
    res = te.evaluate_predictions(rows, preds)
    assert res["valid_rate"] == 1.0
    assert res["valid_rate_no_echo_rule"] == 0.5
    assert res["echo_stripped_answers"] == 1
    assert [r["echo_stripped"] for r in res["per_item"]] == [True, False]


def test_score_default_keeps_rejecting_echo():
    row = _rows()[0]
    tr, cells = _truth(row), option_cells(row["prompt"])
    echoed = _echo(engine_answer(tr), 1, [cells[0][0]])
    assert not rw.score(echoed, tr).valid
    assert rw.score(echoed, tr, echo_cells=cells).valid


def test_counterfactual_pairs_use_echo_cells():
    rows = _rows(n=4)
    pairs = [{"a": rows[0], "b": rows[1]}, {"a": rows[2], "b": rows[3]}]
    clean_a = [engine_answer(_truth(p["a"])) for p in pairs]
    clean_b = [engine_answer(_truth(p["b"])) for p in pairs]
    echo_a = [_echo(t, 1, [option_cells(p["a"]["prompt"])[0][0]]) for t, p in zip(clean_a, pairs, strict=True)]
    assert te.score_counterfactual_pairs(pairs, echo_a, clean_b) == te.score_counterfactual_pairs(pairs, clean_a, clean_b)


def test_score_transfer_reports_echo_keys():
    from halo_sport.jobs import final_eval as fe  # noqa: PLC0415

    rows = _rows(n=2)
    comps = {42: [{"id": r["id"], "text": _echo(engine_answer(_truth(r)), 1, [option_cells(r["prompt"])[0][0]])}
                  for r in rows]}  # fmt: skip
    out = fe.score_transfer(rows, comps, "decision")
    m = out["mean_over_seeds"]
    assert m["valid_rate"] == 1.0 and m["valid_rate_no_echo_rule"] == 0.0 and m["echo_stripped_answers"] == 2
    assert all("free_choice_skill" in v for v in out["per_item"].values())


def test_final_eval_never_names_m10b():
    from halo_sport.jobs import final_eval as fe  # noqa: PLC0415

    assert "t_m10b" not in fe.SET_FILES and "m10b" not in fe.TRANSFER.values()
    assert not any("m10b" in f for f in fe.SET_FILES.values())
    assert set(fe.MODELS) == {"base", "sft-v5g", "f101", "f202", "f303", "c101", "c202", "c303", "soup", "na101"}


def test_ladder_final_plan_has_no_native_thinking_and_mode_c():
    from halo_sport.jobs import ladder_final as lf  # noqa: PLC0415

    assert set(lf.PLAN) == {"base", "sft-v5g", "f303", "c303", "soup"}
    for name, plan in lf.PLAN.items():
        modes = {m for _, m, _ in plan}
        assert "C" in modes and not modes & {"D_decision", "D_neutral"}
        assert ("r3_s2_own", "decision", lf.SEEDS) in plan if name == "f303" else all(s != "r3_s2_own" for s, _, _ in plan)
    s, u, cap, pre = lf.render({"prompt": "X"}, "C", [])
    assert cap == 2048 and s == lf.C_PROMPT and pre == ""


def test_ladder_final_refuses_unarmed():
    from halo_sport.eval import sealed  # noqa: PLC0415
    from halo_sport.jobs import ladder_final as lf  # noqa: PLC0415

    with pytest.raises(sealed.SealedError):
        lf.build_inputs(__import__("pathlib").Path("/nonexistent"), __import__("pathlib").Path("/nonexistent2"), False)

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
