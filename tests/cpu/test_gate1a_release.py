"""``gate1a.release_only``: the engine's option at the release is the lead aim that xPass uses."""

from halo_sport import gate1a
from halo_sport import tracking_data as td


def test_release_only_gives_the_engine_the_lead_aim():
    rp = td.RealPass("m", 10, 1, 2, True, False, 1, (40.0, 30.0), (52.0, 20.0))
    (got,) = gate1a.release_only([rp])
    assert got.played_aim == rp.aim == (40.0, 30.0)
    assert (got.match_id, got.frame, got.passer, got.target, got.completed) == ("m", 10, 1, 2, True)
