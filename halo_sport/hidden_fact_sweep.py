"""The perception boundary on real decisions (PRD §6.2 ``test_no_hidden_fact_leakage``, at corpus scale): for each
seeded decision, every player the passer does not perceive is moved and given a new velocity at random (behind him,
never remembered), and with hidden speeds every true velocity but his own is redrawn. The prompt in all 3 layouts,
the target block (tags, numbers, audit line, choice) and the answer key must stay byte-identical.

``python -m halo_sport.hidden_fact_sweep --decisions 1000 --out DIR`` writes ``hidden_fact_sweep.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from halo_sport import generate_dataset as gd
from halo_sport.decision import ATTACKERS, LAYOUTS, Frame, PerceptionConstants, render_layout
from halo_sport.reward import engine_answer

KEY_SAMPLES = 4  # leakage does not depend on the sample count; few samples keep the sweep cheap


def changed_frame(frame: Frame, seen: set, view_deg: float, hidden_speeds: bool, rng) -> Frame:
    """``frame`` with every unperceived player moved behind the passer (more than 110 deg off his view) with a new
    velocity and no remembered position; with ``hidden_speeds`` also every perceived player's velocity redrawn."""
    me = frame.att_pos[frame.passer]
    back = math.atan2(-math.sin(math.radians(view_deg)), -math.cos(math.radians(view_deg)))
    out = {}
    for team, pos, vel, past in (
        ("attackers", frame.att_pos, frame.att_vel, frame.past_att_pos),
        ("defenders", frame.def_pos, frame.def_vel, frame.past_def_pos),
    ):
        pos, vel = pos.copy(), vel.copy()
        past = None if past is None else np.array(past, float)
        for i in range(len(pos)):
            if team == ATTACKERS and i == frame.passer:
                continue
            if (team, i) not in seen:
                a = back + rng.uniform(-1.2, 1.2)
                pos[i] = np.clip(me + rng.uniform(3, 30) * np.array([math.cos(a), math.sin(a)]), 0.5, (104.5, 67.5))
                vel[i] = rng.normal(0, 3, 2)
                if past is not None:
                    past[i] = np.nan
            elif hidden_speeds:
                vel[i] = rng.normal(0, 3, 2)
        out[team] = (pos, vel, past)
    return replace(frame, att_pos=out["attackers"][0], att_vel=out["attackers"][1], past_att_pos=out["attackers"][2],
                   def_pos=out["defenders"][0], def_vel=out["defenders"][1], past_def_pos=out["defenders"][2])  # fmt: skip


def _texts(d: gd.Decision, seed: int) -> list[str]:
    prompts = [render_layout(d.perception, d.prompt_options, d.ids, lay, d.offside, np.random.default_rng(seed))
               for lay in LAYOUTS]  # fmt: skip
    keys = json.dumps([[k.p, k.v, k.c, k.ev, list(k.ev_samples)] for k in d.keys])
    return [*prompts, engine_answer(d.truth()), keys]


def _job(args) -> dict | None:
    m, seed = args
    consts = PerceptionConstants(key_samples=KEY_SAMPLES)
    frame = gd.true_frame(m)
    base = gd.label(m, seed, consts)
    if base is None:
        return None
    seen = {(p.team, p.index) for p in base.perception.players}
    rng = np.random.default_rng(seed + 7)
    moved = changed_frame(frame, seen, base.perception.view_deg, base.perception.speeds_hidden, rng)
    other = gd.label_frame(m, moved, seed, consts)
    if other is None or {(p.team, p.index) for p in other.perception.players} != seen:
        return {"moment": m.key, "skipped": "a moved player entered the view", "hidden": len(seen)}
    a, b = _texts(base, seed), _texts(other, seed)
    names = [*LAYOUTS, "target", "answer_key"]
    return {"moment": m.key, "unperceived": int(len(frame.att_pos) + len(frame.def_pos) - 1 - len(seen)),
            "speeds_hidden": base.perception.speeds_hidden,
            "differs": [n for n, x, y in zip(names, a, b, strict=True) if x != y]}  # fmt: skip


def run(n: int, workers: int, out: Path, seed: int = 11) -> dict:
    found = gd.moments(gd.CALIBRATION)
    picks = np.random.default_rng(seed).choice(len(found), size=min(n, len(found)), replace=False)
    with ProcessPoolExecutor(workers) as ex:
        rows = [r for r in ex.map(_job, [(found[int(i)], 7919 * k) for k, i in enumerate(picks)], chunksize=4) if r]
    checked = [r for r in rows if "differs" in r]
    report = {
        "decisions_checked": len(checked),
        "skipped": len(rows) - len(checked),
        "with_hidden_speeds": sum(r["speeds_hidden"] for r in checked),
        "unperceived_players_changed": sum(r["unperceived"] for r in checked),
        "decisions_with_any_difference": sum(bool(r["differs"]) for r in checked),
        "differences": [r for r in checked if r["differs"]][:20],
    }
    (out / "hidden_fact_sweep.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--decisions", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sys.stdout.write(json.dumps(run(args.decisions, args.workers, args.out), indent=1) + "\n")


if __name__ == "__main__":
    main()
