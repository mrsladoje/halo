"""IDSSE referees are tracked but belong to neither team: they get team -1, so no engine scene holds them."""

import xml.etree.ElementTree as ET

import numpy as np
import pytest

from halo_sport import tracking_data as td
from halo_sport.kscev import EngineConstants

MATCH = td.IDSSE_MATCHES[0]


@pytest.mark.skipif(not any(td.IDSSE.glob(f"DFL_02_01_*{MATCH}.xml")), reason="IDSSE data not present")
def test_referees_have_no_team_and_stay_out_of_every_scene():
    info = ET.parse(next(td.IDSSE.glob(f"DFL_02_01_*{MATCH}.xml"))).getroot()
    referees = {r.get("PersonId") for r in info.iter("Referee")}
    track = td.idsse_tracking(MATCH)
    tracked = np.isin(track.player_ids, list(referees))
    assert tracked.sum() >= 3
    assert (track.team[tracked] == -1).all()
    assert set(np.unique(track.team[~tracked])) == {0, 1}
    rows = np.flatnonzero(track.period > 0)[::5000]
    for row in rows:
        on = np.flatnonzero(~np.isnan(track.pos[row, :, 0]) & (track.team >= 0))
        sm = td.scene_at(track, int(row), int(on[0]), 1, EngineConstants())
        assert not tracked[np.concatenate([sm.att_cols, sm.def_cols])].any()
