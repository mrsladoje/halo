"""The value-shape fit (``fit_value_shape``): a planted dataset gives a finite beta near the truth; the fit reads
every calibration match, one shot window from the reception, and contest players picked live."""

from dataclasses import replace

import numpy as np
import pytest

from halo_sport import oracle
from halo_sport import tracking_data as td
from halo_sport.fit_value_shape import SAMPLES, engine_constants, fit_shape, load_samples, real_scene, sample_event


def test_planted_shape_is_recovered():
    rng = np.random.default_rng(0)
    n = 40000
    counts = rng.integers(0, 6, n).astype(float)
    counts -= counts.mean()
    offset = np.log(rng.uniform(0.005, 0.2, n))
    y = (rng.random(n) < 1 / (1 + np.exp(-(0.5 + offset + 0.2 * counts)))).astype(float)
    a, beta = fit_shape(counts, offset, y)
    assert np.isfinite(beta)
    assert abs(beta - 0.2) < 0.05
    assert abs(a - 0.5) < 0.15


def test_rare_outcomes_in_a_separable_cell_stay_finite():
    """Only events with a high count ever succeed: the old full-step Newton fit ran away to 1e11."""
    rng = np.random.default_rng(1)
    counts = rng.integers(0, 3, 5000).astype(float)
    counts[:5] = 8.0
    y = np.zeros(5000)
    y[:5] = 1.0
    a, beta = fit_shape(counts - counts.mean(), np.full(5000, np.log(0.05)), y)
    assert np.isfinite(a) and np.isfinite(beta)


def test_non_finite_offsets_and_constant_counts_are_refused():
    y = np.array([0.0, 1.0, 0.0, 1.0])
    with pytest.raises(ValueError, match="not finite"):
        fit_shape(np.arange(4.0), np.array([0.0, -np.inf, 0.0, 0.0]), y)
    with pytest.raises(ValueError, match="not identified"):
        fit_shape(np.zeros(4), np.zeros(4), y)


def test_shot_window_starts_at_the_reception_and_stays_in_its_period():
    period = np.ones(300, np.int8)
    period[200:] = 2
    shots = [(105, 0), (99, 1), (210, 0)]
    assert oracle.shot_within(shots, 0, 100, 10, period)
    assert not oracle.shot_within(shots, 0, 106, 10, period)
    assert not oracle.shot_within(shots, 1, 100, 10, period)
    assert not oracle.shot_within(shots, 0, 195, 20, period)


@pytest.mark.skipif(not SAMPLES.exists(), reason="oracle samples not present")
def test_value_samples_cover_every_calibration_match_without_referees():
    samples = load_samples()
    assert {s.match_id for s in samples} == set(td.IDSSE_MATCHES) | set(td.SC_CALIBRATION)
    for s in samples[::500]:
        team = oracle.load_track(s.source, s.match_id).team
        assert team[s.passer] >= 0 and team[s.end_col] >= 0


@pytest.mark.skipif(not SAMPLES.exists(), reason="oracle samples not present")
def test_contest_players_are_picked_live_not_from_the_real_taker():
    consts, kin = engine_constants()
    samples = load_samples()
    checked = 0
    for s in [x for x in samples if x.source == "idsse"][::300][:2] + [x for x in samples if x.kind == "turnover"][
        ::150
    ][:2]:
        ev = sample_event(s)
        rs = real_scene(ev, consts, kin)
        if rs is None:
            continue
        cols = td.scene_at(oracle.load_track(s.source, s.match_id), s.kick_row, s.passer, s.sign, consts, kin)
        other = (cols.att_cols if ev.completed else cols.def_cols)[(rs.taker + 1) % 9]
        moved = real_scene(replace(ev, taker=int(other)), consts, kin)
        assert moved.contest == rs.contest
        assert moved.taker != rs.taker
        checked += 1
    assert checked >= 3
