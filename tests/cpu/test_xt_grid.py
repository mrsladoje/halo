"""The shipped xT grid (PRD: xT): fitted offline with socceraction on the Wyscout open events of the five 2017/18
league seasons (no World Cup 2018, no Euro 2016), read by ``kscev`` in its own orientation, and no runtime code
imports socceraction."""

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pytest

from halo_sport import kscev

ROOT = Path(kscev.__file__).parent
SCRIPT = ROOT / "offline" / "fit_xt_wyscout.py"
LEAGUES = ("England", "France", "Germany", "Italy", "Spain")


def _data() -> dict:
    return json.loads(kscev.XT_GRID_FILE.read_text())


def test_grid_comes_from_socceraction_on_the_five_wyscout_leagues():
    src = _data()["source"]
    assert "Wyscout open events" in src["dataset"]
    assert re.fullmatch(r"\d+\.\d+\.\d+", src["socceraction_version"])
    assert [c.split()[0] for c in src["competitions"]] == list(LEAGUES)
    text = json.dumps(src["competitions"])
    assert "World Cup" not in text and "Euro" not in text
    assert {"events.zip", "matches.zip"} <= set(src["urls"])


def test_provenance_names_the_script_and_every_input_file():
    data = _data()
    assert data["source"]["script_sha256"] == hashlib.sha256(SCRIPT.read_bytes()).hexdigest()
    names = set(data["input_sha256"])
    assert {f"events_{c}.json" for c in LEAGUES} | {f"matches_{c}.json" for c in LEAGUES} <= names
    assert not any("World_Cup" in n or "European" in n for n in names)
    assert all(re.fullmatch(r"[0-9a-f]{64}", h) for h in data["input_sha256"].values())


def test_grid_reads_in_kscev_orientation():
    """``xt[ix][iy]``, ``ix`` along the attacking +x: the threat rises towards the opponent's goal, peaks in front
    of it, and is a goal probability."""
    grid = kscev.fitted_xt_grid()
    assert grid.shape == kscev.XT_SHAPE == tuple(_data()["shape"])
    np.testing.assert_array_equal(grid, grid[:, ::-1])
    assert np.all(np.diff(grid.mean(axis=1)) > 0)
    assert np.unravel_index(grid.argmax(), grid.shape) in {(11, 3), (11, 4)}
    assert grid.min() > 0 and grid.max() < 1
    # kscev.xt_at: 5 m from the opponent's goal line, centrally, is the peak cell; the own box is near zero.
    assert kscev.xt_at(grid, kscev.PITCH_X - 5, kscev.PITCH_Y / 2) == grid.max()
    assert kscev.xt_at(grid, 11, kscev.PITCH_Y / 2) < 0.02


def test_no_runtime_code_imports_socceraction():
    offenders = [
        p.relative_to(ROOT).as_posix()
        for p in ROOT.rglob("*.py")
        if "offline" not in p.parts and re.search(r"^\s*(import|from)\s+socceraction", p.read_text(), re.M)
    ]
    assert offenders == []

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
