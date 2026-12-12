"""The xT fit (``xt_fit``): the grid is fitted on the actions pooled with their exact left-right reflection, so it
equals its reflection, and the artifact records the SHA-256 of every input file."""

import hashlib
import json

import numpy as np
import pytest

from halo_sport import xt_fit
from halo_sport.kscev import PITCH_Y, XT_GRID_FILE, XT_SHAPE, fitted_xt_grid


def _lopsided_actions(seed: int) -> xt_fit.Actions:
    """Moves and shots crowded on one touchline, some exactly on cell edges, so an unpooled fit is asymmetric."""
    rng = np.random.default_rng(seed)
    n = 3000
    x0 = rng.uniform(0, 105, n)
    y0 = np.where(rng.random(n) < 0.8, rng.uniform(0, 25, n), rng.uniform(0, 68, n))
    y0[::17] = PITCH_Y / 8 * rng.integers(1, 8, len(y0[::17]))
    x1 = np.clip(x0 + rng.normal(8, 10, n), 0, 105)
    y1 = np.clip(y0 + rng.normal(3, 8, n), 0, 68)
    failed = rng.random(n) < 0.2
    x1[failed], y1[failed] = np.nan, np.nan
    shots = np.column_stack([rng.uniform(85, 104, 200), rng.uniform(18, 45, 200)])
    goals = rng.random(200) < np.where(shots[:, 1] < 34, 0.2, 0.05)
    return xt_fit.Actions(np.column_stack([x0, y0, x1, y1]), shots, goals)


def test_xt_grid_equals_its_reflection():
    acts = _lopsided_actions(5)
    grid, info = xt_fit.fit_grid(acts)
    np.testing.assert_array_equal(grid, grid[:, ::-1])
    assert info["moves"] == len(acts.moves) and info["shots"] == len(acts.shots)
    # Off the cell edges, the reflected actions give the same grid.
    on_edge = np.isclose(np.mod(acts.moves[:, 1], PITCH_Y / 8), 0)
    inner = xt_fit.Actions(acts.moves[~on_edge], acts.shots, acts.goals)
    np.testing.assert_allclose(xt_fit.fit_grid(xt_fit.mirror_actions(inner))[0], xt_fit.fit_grid(inner)[0], rtol=1e-9)


def test_xt_artifact_records_input_hashes(monkeypatch, tmp_path):
    inputs = {name: tmp_path / name for name in ("a.xml", "b.csv")}
    for name, path in inputs.items():
        path.write_text(name)
    acts = _lopsided_actions(6)
    monkeypatch.setattr(xt_fit, "calibration_actions", lambda: acts)
    monkeypatch.setattr(xt_fit, "input_files", lambda: inputs)
    out = tmp_path / "xt.json"
    monkeypatch.setattr("sys.argv", ["xt_fit", "--out", str(out)])
    xt_fit.main()
    data = json.loads(out.read_text())
    assert data["input_sha256"] == {n: hashlib.sha256(n.encode()).hexdigest() for n in inputs}
    grid = np.array(data["xt"])
    np.testing.assert_array_equal(grid, grid[:, ::-1])


def test_shipped_xt_grid_equals_its_reflection_and_names_its_inputs():
    """The engine's grid (PRD §6.1) is the socceraction fit on the Wyscout open events of the five 2017/18 leagues,
    World Cup 2018 and Euro 2016 excluded: it equals its reflection, was pooled with it, and names the SHA-256 of each
    Wyscout file it read."""
    data = json.loads(XT_GRID_FILE.read_text())
    grid = np.array(data["xt"])
    assert grid.shape == XT_SHAPE
    np.testing.assert_array_equal(grid, grid[:, ::-1])
    np.testing.assert_array_equal(fitted_xt_grid(), grid)
    assert data["fit"]["pooled_with_reflection"] is True
    leagues = ("England", "France", "Germany", "Italy", "Spain")
    want = {f"{kind}_{lg}.json" for kind in ("events", "matches") for lg in leagues} | {"events.zip", "matches.zip"}
    assert set(data["input_sha256"]) == want
    assert all(len(h) == 64 and int(h, 16) >= 0 for h in data["input_sha256"].values())
    assert "socceraction" in data["fit"]["method"]
    assert any("World Cup 2018" in e for e in data["source"]["excluded"])
    assert any("Euro 2016" in e for e in data["source"]["excluded"])


def test_the_calibration_xt_fit_never_writes_over_the_shipped_grid(monkeypatch):
    assert xt_fit.OUT.resolve() != XT_GRID_FILE.resolve()
    monkeypatch.setattr("sys.argv", ["xt_fit", "--out", str(XT_GRID_FILE)])
    with pytest.raises(SystemExit, match="Wyscout"):
        xt_fit.main()

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
