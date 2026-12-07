"""The perception boundary on real decisions (PRD §6.2 ``test_no_hidden_fact_leakage``, at corpus scale): for each
seeded decision, every player the passer does not perceive is moved and given a new velocity at random (behind him,
never remembered), every remembered player gets a new true current position and velocity (behind him, inside the
memory radius of his scan, so the prompt still shows the scan), and with hidden speeds every true velocity but his
own is redrawn. The sweep runs until ``--decisions`` decisions had at least one such player moved. The prompt in all 3 layouts,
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
from halo_sport.decision import ATTACKERS, DEFENDERS, LAYOUTS, Frame, Perception, PerceptionConstants, render_layout
from halo_sport.reward import engine_answer

KEY_SAMPLES = 4  # leakage does not depend on the sample count; few samples keep the sweep cheap


def _behind(point: np.ndarray, me: np.ndarray, view_deg: float, consts: PerceptionConstants) -> bool:
    """``point`` is outside the passer's peripheral view (more than ``peripheral_half_angle`` off his view)."""
    rel = point - me
    off = abs(math.degrees(math.atan2(rel[1], rel[0])) - view_deg) % 360
    return min(off, 360 - off) > consts.peripheral_half_angle + 1.0


def changed_frame(frame: Frame, perception: Perception, rng, consts: PerceptionConstants | None = None
                  ) -> tuple[Frame, int, int]:  # fmt: skip
    """``frame`` with every hidden fact changed, and how many unperceived and remembered players it moved:

    - every unperceived player moved behind the passer (more than 110 deg off his view) with a new velocity and no
      remembered scan;
    - every remembered player (seen only in the last scan) at a new TRUE current position and velocity: still behind
      the passer and within the memory radius of his scan, so the prompt still shows the scan (a player whose scan is
      already clipped to that radius stays where he is);
    - with hidden speeds, every currently seen player's velocity redrawn."""
    consts = consts or PerceptionConstants()
    me = frame.att_pos[frame.passer]
    view_deg = perception.view_deg
    back = math.atan2(-math.sin(math.radians(view_deg)), -math.cos(math.radians(view_deg)))
    zone = {(p.team, p.index): p.age_s > 0 for p in perception.players}
    radius = frame.past_age * consts.memory_top_speed / 2
    moved_unseen = moved_remembered = 0
    out = {}
    for team, pos, vel, past, past_vel in (
        (ATTACKERS, frame.att_pos, frame.att_vel, frame.past_att_pos, frame.past_att_vel),
        (DEFENDERS, frame.def_pos, frame.def_vel, frame.past_def_pos, frame.past_def_vel),
    ):
        pos, vel = pos.copy(), vel.copy()
        past = None if past is None else np.array(past, float)
        past_vel = None if past_vel is None else np.array(past_vel, float)
        for i in range(len(pos)):
            if team == ATTACKERS and i == frame.passer:
                continue
            if (team, i) not in zone:
                a = back + rng.uniform(-1.2, 1.2)
                pos[i] = np.clip(me + rng.uniform(3, 30) * np.array([math.cos(a), math.sin(a)]), 0.5, (104.5, 67.5))
                vel[i] = rng.normal(0, 3, 2)
                if past is not None:
                    past[i] = np.nan
                if past_vel is not None:
                    past_vel[i] = np.nan
                moved_unseen += 1
            elif zone[team, i]:
                scan = past[i]
                if np.hypot(*(scan - pos[i])) > radius - 0.1:
                    continue
                for _ in range(20):
                    r, a = (radius - 0.1) * math.sqrt(rng.random()), rng.uniform(0, 2 * math.pi)
                    new = scan + r * np.array([math.cos(a), math.sin(a)])
                    if (
                        _behind(new, me, view_deg, consts)
                        and (new >= 0.5).all()
                        and new[0] <= 104.5
                        and new[1] <= 67.5
                    ):
                        pos[i], vel[i] = new, rng.normal(0, 3, 2)
                        moved_remembered += 1
                        break
            elif perception.speeds_hidden:
                vel[i] = rng.normal(0, 3, 2)
        out[team] = (pos, vel, past, past_vel)
    new_frame = replace(
        frame,
        att_pos=out[ATTACKERS][0], att_vel=out[ATTACKERS][1], past_att_pos=out[ATTACKERS][2],
        past_att_vel=out[ATTACKERS][3], def_pos=out[DEFENDERS][0], def_vel=out[DEFENDERS][1],
        past_def_pos=out[DEFENDERS][2], past_def_vel=out[DEFENDERS][3],
    )  # fmt: skip
    return new_frame, moved_unseen, moved_remembered


def _texts(d: gd.Decision, seed: int) -> list[str]:
    prompts = [render_layout(d.perception, d.prompt_options, d.ids, lay, d.offside, np.random.default_rng(seed))
               for lay in LAYOUTS]  # fmt: skip
    keys = json.dumps([[k.p, k.v, k.c, k.ev, list(k.ev_samples)] for k in d.keys])
    return [*prompts, engine_answer(d.truth()), keys]


def _job(args) -> dict | None:
    m, seed = args
    consts = PerceptionConstants(key_samples=KEY_SAMPLES)
    frame = gd.true_frame(m)
    base = gd.label_frame(m, frame, seed, consts)
    if base is None:
        return None
    seen = [(p.team, p.index, p.age_s > 0) for p in base.perception.players]
    rng = np.random.default_rng(seed + 7)
    moved, unseen, remembered = changed_frame(frame, base.perception, rng, consts)
    other = gd.label_frame(m, moved, seed, consts)
    if other is None or [(p.team, p.index, p.age_s > 0) for p in other.perception.players] != seen:
        return {"moment": m.key, "skipped": "a moved player changed perception zone"}
    a, b = _texts(base, seed), _texts(other, seed)
    names = [*LAYOUTS, "target", "answer_key"]
    return {"moment": m.key, "unperceived_moved": unseen, "remembered_moved": remembered,
            "speeds_hidden": base.perception.speeds_hidden,
            "differs": [n for n, x, y in zip(names, a, b, strict=True) if x != y]}  # fmt: skip


def run(n: int, workers: int, out: Path, seed: int = 11) -> dict:
    """Check decisions drawn in a fixed random order until ``n`` of them had at least one hidden player moved (or the
    moments run out)."""
    found = gd.moments(gd.CALIBRATION)
    order = np.random.default_rng(seed).permutation(len(found))
    rows, start, batch = [], 0, max(8 * workers, 32)
    with ProcessPoolExecutor(workers) as ex:
        while start < len(order) and sum(_moved(r) for r in rows) < n:
            picks = order[start : start + batch]
            jobs = [(found[int(i)], 7919 * (start + k)) for k, i in enumerate(picks)]
            rows += [r for r in ex.map(_job, jobs, chunksize=4) if r]
            start += batch
    checked = [r for r in rows if "differs" in r]
    report = {
        "decisions_checked": len(checked),
        "skipped": len(rows) - len(checked),
        "with_hidden_speeds": sum(r["speeds_hidden"] for r in checked),
        "decisions_with_hidden_player_moved": sum(_moved(r) for r in checked),
        "decisions_with_unperceived_moved": sum(r["unperceived_moved"] > 0 for r in checked),
        "decisions_with_remembered_moved": sum(r["remembered_moved"] > 0 for r in checked),
        "unperceived_players_changed": sum(r["unperceived_moved"] for r in checked),
        "remembered_players_changed": sum(r["remembered_moved"] for r in checked),
        "decisions_with_any_difference": sum(bool(r["differs"]) for r in checked),
        "differences": [r for r in checked if r["differs"]][:20],
    }
    (out / "hidden_fact_sweep.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


def _moved(r: dict) -> bool:
    return "differs" in r and r["unperceived_moved"] + r["remembered_moved"] > 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--decisions", type=int, default=1000, help="decisions with at least one hidden player moved")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sys.stdout.write(json.dumps(run(args.decisions, args.workers, args.out), indent=1) + "\n")


if __name__ == "__main__":
    main()
