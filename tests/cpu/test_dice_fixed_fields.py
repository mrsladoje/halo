"""The fixed-field proxy_dice diagnostic: fixed positions only, coverage, omissions, and the error split."""

import pytest

from halo_sport.jobs.dice_lenient import cost_critical, fixed_fields, score_fixed

ITEM = {"truth": [{"p": 2 / 3, "v": 45.0, "c": 21.5, "ev": 22.8333}, {"p": 0.625, "v": 49.0, "c": 11.5, "ev": 26.3125}],
        "p_break_exact": 0.5712}  # fmt: skip
GOOD = ("<decision>\n1 bet:A clear direct_win loss 0.67 45.0 21.5 23.06\n2 bet:B clear direct_win loss 0.62 49.0 11.5 "
        "26.01\naudit safe=1 chal=2 p=0.62 ratio=34.56/60.50 p_break=0.57 verdict=chal\nchoice 2\n</decision>")  # fmt: skip


def test_fixed_positions_and_perfect_answer():
    ff = fixed_fields(GOOD, 2)
    assert ff["block"] and ff["choice"] == 2 and ff["opts"][1]["v"] == 45.0 and ff["p_break"] == "0.57"
    s = score_fixed(ITEM, GOOD)
    assert s["top1"] == 1 and s["coverage"] == 1 and s["error"] is None and s["p_break_ok"] == 1.0


def test_echoed_numbers_are_not_hunted():
    echo = GOOD.replace("clear direct_win loss 0.62 49.0 11.5 26.01", "sum<=11 49.00 11.50 0.62 49.0 11.5 26.01 x")
    s = score_fixed(ITEM, echo.replace("choice 2", "choice 1"))
    assert s["coverage"] == 0.5 and s["error"] == "format"


def test_error_classes_and_omission():
    s = score_fixed(ITEM, GOOD.replace("49.0 11.5", "49.0 0.0").replace("choice 2", "choice 1"))
    assert s["error"] == "stake_copy"
    s = score_fixed(ITEM, GOOD.replace("0.62 49.0", "0.30 49.0").replace("choice 2", "choice 1"))
    assert s["error"] == "chance"
    plain = GOOD.replace("<decision>\n", "").replace("</decision>", "")
    assert score_fixed(ITEM, plain)["block_omitted"] == 1.0
    kv = "1 p=0.67 v=45 c=21.5\n2 p=0.62 v=49 c=11.5\nchoice 2"
    assert score_fixed(ITEM, kv)["top1"] == 1 and score_fixed(ITEM, kv)["coverage"] == 1


def test_cost_critical():
    assert not cost_critical(ITEM)
    assert cost_critical({"truth": [{"p": 0.5, "v": 10, "ev": 4.0}, {"p": 0.6, "v": 10, "ev": -1.0}]})  # p x payout picks 2, EV picks 1
    assert cost_critical({"truth": [{"p": 0.9, "v": 10, "ev": -2.0}, {"p": 0.5, "v": 10, "ev": 4.0}]})

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
