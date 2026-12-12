"""The hidden-fact sweep (PRD §6.2 ``test_no_hidden_fact_leakage`` at corpus scale): it runs the production path,
compares every field and catches every injected leak (Codex round 2 probes ``round2.py`` and ``sweep_exit.py``)."""

from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

from halo_sport import generate_dataset as gd
from halo_sport import hidden_fact_sweep as hfs
from halo_sport.decision import Frame

MOMENT = gd.Moment("synthetic", 42, 0, 1)
SEED = 23
HIDDEN = replace(hfs.PRODUCTION, hidden_speed_share=1.0)  # every speed hidden: the passer's speed is a hidden fact


def _frame() -> Frame:
    """The test_decision fixture with no remembered scan: 5 players stand outside the passer's view."""
    att = np.array([(60, 34), (70, 25), (72, 45), (80, 34), (50, 20), (45, 50), (40, 34), (5, 34)], float)
    dfn = np.array([(66, 32), (75, 30), (76, 40), (82, 25), (85, 34), (52, 36), (103, 34)], float)
    return Frame(att_pos=att, att_vel=np.tile([[2.0, 0.0]], (8, 1)), def_pos=dfn,
                 def_vel=np.tile([[-1.0, 0.5]], (7, 1)), passer=0, att_gk=7, def_gk=6)  # fmt: skip


@pytest.fixture
def synthetic(monkeypatch):
    monkeypatch.setattr(gd, "true_frame", lambda m: _frame())
    if hasattr(gd, "extrapolated_share"):  # row metadata read from the tracking files: none for a synthetic match
        monkeypatch.setattr(gd, "extrapolated_share", lambda d: 0.0)


def _mutant(kind: str):
    """Codex's round 2 mutations of ``label_frame``: each reads one hidden fact."""
    orig = gd.label_frame
    ref = _frame()

    def label_frame(m, frame, seed, consts, *args, **kwargs):
        d = orig(m, frame, seed, consts, *args, **kwargs)
        if d is None:
            return None
        k, hidden = d.keys[0], float(frame.att_pos[7, 1])
        if kind == "production_only" and consts.antithetic:
            k = replace(k, c=k.c + hidden)
        elif kind == "feasibility":
            k = replace(k, feasible=bool(hidden == ref.att_pos[7, 1]))
        elif kind == "passer_hidden_speed" and d.perception.speeds_hidden:
            k = replace(k, c=k.c + float(frame.att_vel[frame.passer, 0]))
        return replace(d, keys=[k, *d.keys[1:]])

    return label_frame


def test_the_sweep_labels_on_the_production_setting():
    assert hfs.PRODUCTION.key_samples == gd.CORPUS_KEY_SAMPLES == 48
    assert hfs.PRODUCTION.antithetic


@pytest.mark.parametrize("consts", [hfs.PRODUCTION, HIDDEN], ids=["shown_speeds", "hidden_speeds"])
def test_a_clean_decision_shows_no_difference_and_every_applicable_control_is_caught(synthetic, consts):
    row = hfs._job((MOMENT, SEED, consts))
    assert row["unperceived_moved"] == 5 and row["labelled"]
    assert row["differs"] == []
    shown = row["speeds_hidden"] is False
    assert shown == (consts is hfs.PRODUCTION)  # this seed draws shown speeds in production
    assert set(row["controls"]) == set(hfs.CONTROLS) - ({"passer_hidden_speed"} if shown else set())
    assert all(row["controls"].values())


@pytest.mark.parametrize("kind", ["production_only", "feasibility", "passer_hidden_speed"])
def test_the_sweep_catches_codex_mutations(synthetic, kind):
    with patch.object(gd, "label_frame", _mutant(kind)):
        row = hfs._job((MOMENT, SEED, HIDDEN, ()))
    assert row["differs"], kind


def test_the_passer_speed_changes_only_when_speeds_are_hidden():
    frame = _frame()
    for consts, changed in ((replace(hfs.PRODUCTION, hidden_speed_share=0.0), False), (HIDDEN, True)):
        perception = hfs.production_perception(frame, SEED, consts)
        moved, _, _, passer = hfs.changed_frame(frame, perception, np.random.default_rng(1), consts)
        assert passer == changed
        before, after = frame.att_vel[0], moved.att_vel[0]
        assert np.isclose(before[0] * after[1] - before[1] * after[0], 0.0)  # same direction: same view
        assert (np.hypot(*after) > np.hypot(*before)) == changed


def test_differences_names_every_changed_or_missing_field():
    a = {"kept": True, "rows": [{"prompt": "x", "target": "y"}], "keys": [{"c": 1.0, "feasible": True}]}
    b = {"kept": True, "rows": [{"prompt": "x", "target": "z"}], "keys": [{"c": 1.0, "feasible": False}]}
    assert hfs.differences(a, a) == []
    assert hfs.differences(a, b) == ["keys[0].feasible", "rows[0].target"]
    assert hfs.differences(a, {"kept": False}) == ["kept", "keys[0].c", "keys[0].feasible", "rows[0].prompt",
                                                   "rows[0].target"]  # fmt: skip


@pytest.mark.parametrize(
    ("report", "code"),
    [
        ({"decisions_with_any_difference": 1, "controls_all_detected": True}, 1),
        ({"decisions_with_any_difference": 0, "controls_all_detected": False}, 1),
        ({"decisions_with_any_difference": 0, "controls_all_detected": True}, None),
    ],
)
def test_the_command_exits_nonzero_on_any_difference_or_missed_control(tmp_path, monkeypatch, report, code):
    monkeypatch.setattr("sys.argv", ["sweep", "--decisions", "1", "--out", str(tmp_path)])
    monkeypatch.setattr(hfs, "run", lambda *a, **k: report)
    if code is None:
        hfs.main()
    else:
        with pytest.raises(SystemExit) as exit_:
            hfs.main()
        assert exit_.value.code == code

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
