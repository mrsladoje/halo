"""Fit the 12 x 8 expected-threat grid with socceraction on the Wyscout open events (PRD: xT).

OFFLINE ONLY. This script runs once, outside the Halo environment, in its own venv that holds socceraction:

    python3.11 -m venv ~/.venvs/xt-offline && ~/.venvs/xt-offline/bin/pip install socceraction "multimethod<2"
    ~/.venvs/xt-offline/bin/python -I halo_sport/offline/fit_xt_wyscout.py \
        --root $HALO_SPORT_DATA/wyscout/open --out halo_sport/fitted/xt_grid.json

No runtime code imports socceraction or this script; Halo reads only the static grid in ``fitted/xt_grid.json``.

Data: Pappalardo et al. 2019, "A public data set of spatio-temporal match events in soccer competitions",
Scientific Data 6, 236 (figshare collection 4415000). Only the five 2017/18 league seasons are used (England,
France, Germany, Italy, Spain); World Cup 2018 and Euro 2016 are left out. The JSON files are parsed as data only.

Procedure (socceraction's standard xT): Wyscout events -> SPADL with ``socceraction.spadl.wyscout.convert_to_actions``,
``play_left_to_right`` per game, then ``ExpectedThreat(l=12, w=8).fit`` on all actions. As in ``halo_sport.xt_fit``,
the actions are pooled with their left-right reflection (``y -> 68 - y``). Points on an inner cell edge fall in
different cells after reflection (the cell index truncates), so the pooled grid is averaged with its reflection to
make it exactly symmetric; ``fit.max_reflection_gap`` records how far apart the two were.

Orientation: socceraction stores ``xT[row, col]`` with ``col = int(x / 105 * l)`` and ``row = w - 1 - int(y / 68 * w)``.
Halo reads ``xt[ix][iy]`` with ``ix = int(x / 105 * 12)`` (attacking +x) and ``iy = int(y / 68 * 8)``
(``kscev.xt_cell``), so ``xt[ix][iy] = xT[w - 1 - iy, ix]``. Units are the same: a probability of a goal.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import socceraction.spadl as spadl
from socceraction.data.wyscout import PublicWyscoutLoader
from socceraction.xthreat import ExpectedThreat

L, W = 12, 8  # cells along x (length) and along y (width), as kscev.XT_SHAPE
FIELD_WIDTH = 68.0
LEAGUES = {  # (competition_id, season_id) -> name, the five 2017/18 league seasons in the public release
    (364, 181150): "England",
    (412, 181189): "France",
    (426, 181137): "Germany",
    (524, 181248): "Italy",
    (795, 181144): "Spain",
}
EXCLUDED = ("World Cup 2018 (competition 28)", "Euro 2016 (competition 102)")
SOURCES = {
    "paper": "https://doi.org/10.1038/s41597-019-0247-7",
    "collection": "https://doi.org/10.6084/m9.figshare.c.4415000",
    "events.zip": "https://ndownloader.figshare.com/files/14464685",
    "matches.zip": "https://ndownloader.figshare.com/files/14464622",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def league_actions(loader: PublicWyscoutLoader, competition_id: int, season_id: int) -> pd.DataFrame:
    games = loader.games(competition_id, season_id)
    out = []
    for game in games.itertuples():
        actions = spadl.wyscout.convert_to_actions(loader.events(game.game_id), game.home_team_id)
        out.append(spadl.play_left_to_right(actions, game.home_team_id))
    return pd.concat(out, ignore_index=True)


def reflect(actions: pd.DataFrame) -> pd.DataFrame:
    out = actions.copy()
    out["start_y"] = FIELD_WIDTH - out["start_y"]
    out["end_y"] = FIELD_WIDTH - out["end_y"]
    return out


def to_halo(xt: np.ndarray) -> np.ndarray:
    """socceraction ``(w, l)``, row 0 at the largest y -> Halo ``(l, w)`` indexed ``[ix, iy]``."""
    return np.asarray(xt)[::-1, :].T


def fit(actions: pd.DataFrame) -> np.ndarray:
    model = ExpectedThreat(l=L, w=W)
    model.fit(actions)
    return to_halo(model.xT)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, required=True, help="folder with events_<league>.json, matches_<league>.json")
    ap.add_argument("--zips", type=Path, default=None, help="folder with the downloaded events.zip and matches.zip")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    loader = PublicWyscoutLoader(root=str(args.root), download=False)
    per_league = {}
    for (cid, sid), name in LEAGUES.items():
        a = league_actions(loader, cid, sid)
        per_league[name] = a
        print(f"{name}: {a.game_id.nunique()} games, {len(a)} actions", flush=True)  # noqa: T201
    actions = spadl.add_names(pd.concat(per_league.values(), ignore_index=True))

    unpooled = fit(actions)
    pooled = fit(pd.concat([actions, reflect(actions)], ignore_index=True))
    grid = (pooled + pooled[:, ::-1]) / 2

    names = actions.type_name
    shots = actions[names.isin(["shot", "shot_penalty", "shot_freekick"])]
    moves = actions[names.isin(["pass", "cross", "dribble"])]
    inputs = sorted(args.root.glob("*.json"))
    if args.zips is not None:
        inputs += sorted(args.zips.glob("*.zip"))
    data = {
        "shape": [L, W],
        "xt": np.round(grid, 6).tolist(),
        "fit": {
            "method": "socceraction.xthreat.ExpectedThreat(l=12, w=8).fit on SPADL actions (play_left_to_right)",
            "games": int(actions.game_id.nunique()),
            "actions": len(actions),
            "moves": len(moves),
            "successful_moves": int((moves.result_name == "success").sum()),
            "shots": len(shots),
            "goals": int((shots.result_name == "success").sum()),
            "pooled_with_reflection": True,
            "max_reflection_gap": float(np.abs(pooled - pooled[:, ::-1]).max()),
            "xt_unpooled": np.round(unpooled, 6).tolist(),
        },
        "source": {
            "dataset": "Wyscout open events (Pappalardo et al. 2019, Scientific Data 6, 236)",
            "urls": SOURCES,
            "competitions": [f"{n} 2017/18 (competition {c}, season {s})" for (c, s), n in LEAGUES.items()],
            "excluded": list(EXCLUDED),
            "socceraction_version": version("socceraction"),
            "pandas_version": version("pandas"),
            "numpy_version": version("numpy"),
            "pandera_version": version("pandera"),
            "multimethod_version": version("multimethod"),
            "script": "halo_sport/offline/fit_xt_wyscout.py",
            "script_sha256": sha256(Path(__file__)),
        },
        "input_sha256": {p.name: sha256(p) for p in inputs},
    }
    args.out.write_text(json.dumps(data, indent=1) + "\n")
    print(f"wrote {args.out}: xT max {grid.max():.4f} at {np.unravel_index(grid.argmax(), grid.shape)}")  # noqa: T201


if __name__ == "__main__":
    main()
