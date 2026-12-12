"""Proxy dice set: exact chances on hand-checked events, labels through the reward's own engine answer."""

from fractions import Fraction

import pytest

from halo_sport.eval import proxy_dice as pd
from halo_sport.reward import OptionTruth, engine_answer, score


def _event(name: str) -> pd.Event:
    return next(e for e in pd.events() if e.name == name)


@pytest.mark.parametrize(
    ("name", "want"),
    [
        ("sum_of_2_dice>=10", Fraction(6, 36)),  # (4,6) (5,5) (6,4) (5,6) (6,5) (6,6)
        ("at_least_one_six_in_2_dice", Fraction(11, 36)),  # 1 - (5/6)^2
        ("all_3_dice_different", Fraction(120, 216)),  # 6 * 5 * 4
        ("doubles_with_2_dice", Fraction(1, 6)),
        ("sum_of_1_dice<=4", Fraction(4, 6)),
        ("no_one_in_3_dice", Fraction(125, 216)),
    ],
)
def test_exact_chances(name, want):
    assert pd.chance(_event(name)) == want


def test_hand_checked_engine_answer():
    # bet A: p 2/3, win 45, lose 21.5 -> EV 23.17; bet B: p 0.62, win 49, lose 11.5 -> B best on printed numbers
    truth = pd._truth([("bet:A", "e1", 2 / 3, 45.0, 21.5), ("bet:B", "e2", 0.62, 49.0, 11.5)])
    ans = engine_answer(truth)
    assert ans.splitlines()[-2] == "choice 2"
    assert "safe=1 chal=2" in ans and "verdict=chal" in ans
    assert score(ans, truth).reward == pytest.approx(1.0, abs=1e-3)


def test_built_set_properties():
    rows, man = pd.build(40, 7)
    assert man["traps"] == man["safe_best"] == 20 and man["safe_option_ev_above_0"] >= 10
    for r in rows:
        truth = [OptionTruth(**t) for t in r["truth"]]
        best = max(range(len(truth)), key=lambda i: truth[i].ev)
        likeliest = max(range(len(truth)), key=lambda i: truth[i].p)
        assert (best != likeliest) == (r["kind"] == "trap")
        assert score(r["target"], truth).reward == pytest.approx(1.0, abs=1e-3)
        low = r["prompt"].lower()
        assert not any(w in low for w in ("football", "basketball", "soccer", "poker", "drone", "offside"))

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
