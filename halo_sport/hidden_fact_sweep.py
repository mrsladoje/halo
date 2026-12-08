"""The perception boundary on real decisions (PRD §6.2 ``test_no_hidden_fact_leakage``, at corpus scale).

Each decision is labelled twice on the production path, exactly as the generator labels it (``generate_dataset._job``:
``CORPUS_KEY_SAMPLES`` antithetic samples, options from the perception, every filter, the counterfactual twin search,
the same label engine and the corpus job seeds): once on the true frame and once on the frame with every hidden fact
changed:

- every player the passer does not perceive is moved behind him with a new velocity (never remembered);
- every remembered player gets a new true current position and velocity (behind him, inside the memory radius of his
  scan, so the prompt still shows the scan);
- with hidden speeds, every true velocity is redrawn, the passer's own speed included (same direction, so his view
  stays the same).

The two outputs must be identical field by field: the job output (keep/drop decision, drop reason, class, band, gap,
every written row with its prompt, target and truth, the twin), the prompt in all 3 layouts, every answer-key field
(P, V, C, EV, the samples, feasibility), the tags, the options and the listed IDs.

Injected-leak controls prove the sweep can see a leak. Each wraps ``label_frame`` with a dependency on one hidden fact
and must be caught on every decision where that fact was changed:

- ``hidden_position``: C of the first option moves with the hidden players' true states;
- ``production_only``: the same, but only under the production setting (48 antithetic samples);
- ``feasibility``: the first option's feasibility flips when a hidden player's true state changes;
- ``passer_hidden_speed``: with hidden speeds, C of the first option moves with the passer's true speed.

``python -m halo_sport.hidden_fact_sweep --decisions 1000 --workers 12 --out DIR`` writes ``hidden_fact_sweep.json``
and exits nonzero when any decision differs or any control is missed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from halo_sport import generate_dataset as gd
from halo_sport.decision import (
    ATTACKERS,
    DEFENDERS,
    LAYOUTS,
    Frame,
    Perception,
    PerceptionConstants,
    perceive,
    render_layout,
)
from halo_sport.reward import engine_answer

PRODUCTION = PerceptionConstants(key_samples=gd.CORPUS_KEY_SAMPLES, antithetic=True)  # generate_dataset.main default
CONTROLS = ("hidden_position", "production_only", "feasibility", "passer_hidden_speed")
PASSER_SPEED_SCALE = (1.3, 2.0)  # the passer's hidden speed is scaled by a factor drawn in this range


def _behind(point: np.ndarray, me: np.ndarray, view_deg: float, consts: PerceptionConstants) -> bool:
    """``point`` is outside the passer's peripheral view (more than ``peripheral_half_angle`` off his view)."""
    rel = point - me
    off = abs(math.degrees(math.atan2(rel[1], rel[0])) - view_deg) % 360
    return min(off, 360 - off) > consts.peripheral_half_angle + 1.0


def changed_frame(frame: Frame, perception: Perception, rng, consts: PerceptionConstants | None = None
                  ) -> tuple[Frame, int, int, bool]:  # fmt: skip
    """``frame`` with every hidden fact changed; how many unperceived and remembered players it moved, and whether it
    changed the passer's hidden speed:

    - every unperceived player moved behind the passer (more than 110 deg off his view) with a new velocity and no
      remembered scan;
    - every remembered player (seen only in the last scan) at a new TRUE current position and velocity: still behind
      the passer and within the memory radius of his scan, so the prompt still shows the scan (a player whose scan is
      already clipped to that radius stays where he is);
    - with hidden speeds, every currently seen player's velocity redrawn, and the passer's speed scaled (his
      direction, and so his view, kept; only when he runs faster than ``still_speed``)."""
    consts = consts or PerceptionConstants()
    me = frame.att_pos[frame.passer]
    view_deg = perception.view_deg
    back = math.atan2(-math.sin(math.radians(view_deg)), -math.cos(math.radians(view_deg)))
    zone = {(p.team, p.index): p.age_s > 0 for p in perception.players}
    radius = frame.past_age * consts.memory_top_speed
    moved_unseen = moved_remembered = 0
    passer_speed = False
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
                if perception.speeds_hidden and np.hypot(*vel[i]) > consts.still_speed:
                    vel[i] = vel[i] * rng.uniform(*PASSER_SPEED_SCALE)
                    passer_speed = True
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
                        # A new current speed at most top speed: the stated velocity disc (shown scan speed plus
                        # top speed) then holds it, so ``perceive`` shows the same scan velocity uncapped.
                        v = rng.normal(0, 3, 2)
                        pos[i], vel[i] = new, v * min(1.0, consts.memory_top_speed / max(float(np.hypot(*v)), 1e-9))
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
    return new_frame, moved_unseen, moved_remembered, passer_speed


def production_perception(frame: Frame, seed: int, consts: PerceptionConstants) -> Perception:
    """The perception ``label_frame`` draws for ``frame`` with ``seed`` (also when the moment has too few options)."""
    rng = np.random.default_rng(seed)
    rng.random()  # the offside-rule draw comes first in label_frame
    return perceive(frame, rng, consts)


def _zones(p: Perception) -> tuple:
    return p.view_deg, p.speeds_hidden, [(q.team, q.index, q.age_s > 0) for q in p.players]


# ---------------------------------------------------------------------------------------------------------------------
# The production output of one moment, and its field-by-field comparison
# ---------------------------------------------------------------------------------------------------------------------
class _Labeller:
    """``label_frame`` memoised by its arguments (the clean pass and the controls share every engine call), with an
    optional injected leak applied to its result."""

    def __init__(self) -> None:
        self.cache: dict[str, gd.Decision | None] = {}
        self.leak = None
        self.inner = gd.label_frame

    def __call__(self, m, frame, seed, consts, *args, **kwargs):
        key = hashlib.sha256(pickle.dumps((m, frame, seed, consts, args, sorted(kwargs.items())))).hexdigest()
        if key not in self.cache:
            self.cache[key] = self.inner(m, frame, seed, consts, *args, **kwargs)
        d = self.cache[key]
        return d if d is None or self.leak is None else self.leak(d, frame, consts)


def _output(m: gd.Moment, frame: Frame, seed: int, consts: PerceptionConstants, labeller: _Labeller) -> dict:
    """Everything the generator writes or decides for moment ``m`` when ``frame`` is its true state."""
    labeller.inner = gd.label_frame  # the label_frame in force when the sweep runs (a caller may wrap it)
    with patch.object(gd, "true_frame", lambda _m: frame), patch.object(gd, "label_frame", labeller):
        out = gd._job((m, seed, consts))
        d = gd.label(m, seed, consts)
    out.pop("seconds", None)
    if d is not None:
        out["prompts"] = {lay: render_layout(d.perception, d.prompt_options, d.ids, lay, d.offside,
                                             np.random.default_rng(seed)) for lay in LAYOUTS}  # fmt: skip
        out["target"] = engine_answer(d.truth())
        out["keys"] = [asdict(k) for k in d.keys]
        out["tags"] = [asdict(t) for t in d.tags]
        out["options"] = [repr(o) for o in d.options]
        out["prompt_options"] = [repr(o) for o in d.prompt_options]
        out["ids"] = {k: (p.team, p.index) for k, p in d.ids.items()}
    return out


def _flat(x, path: str = "") -> dict[str, str]:
    if isinstance(x, dict):
        return {k: v for key, val in x.items() for k, v in _flat(val, f"{path}.{key}" if path else str(key)).items()}
    if isinstance(x, list | tuple):
        return {k: v for i, val in enumerate(x) for k, v in _flat(val, f"{path}[{i}]").items()} or {path: "[]"}
    return {path: repr(x)}


def differences(a: dict, b: dict) -> list[str]:
    """The fields (dotted paths) where two outputs differ, missing fields included."""
    fa, fb = _flat(a), _flat(b)
    return sorted(k for k in fa.keys() | fb.keys() if fa.get(k) != fb.get(k))


# ---------------------------------------------------------------------------------------------------------------------
# Injected leaks
# ---------------------------------------------------------------------------------------------------------------------
def _hidden_players(frame: Frame, perception: Perception) -> list[tuple[str, int]]:
    """Players the passer does not see now: unperceived, or only remembered from his last scan."""
    now = {(p.team, p.index) for p in perception.players if p.age_s == 0}
    teams = ((ATTACKERS, len(frame.att_pos)), (DEFENDERS, len(frame.def_pos)))
    return [(t, i) for t, n in teams for i in range(n)
            if (t, i) not in now and not (t == ATTACKERS and i == frame.passer)]  # fmt: skip


def _state(frame: Frame, team: str, i: int) -> np.ndarray:
    pos, vel = (frame.att_pos, frame.att_vel) if team == ATTACKERS else (frame.def_pos, frame.def_vel)
    return np.concatenate([pos[i], vel[i]])


def hidden_change(frame: Frame, ref: Frame, perception: Perception) -> float:
    """How far the hidden players' true states in ``frame`` are from those in ``ref``: 0 when unchanged, else at
    least 1."""
    total = 0.0
    for team, i in _hidden_players(ref, perception):
        a, b = _state(frame, team, i), _state(ref, team, i)
        if not np.array_equal(a, b, equal_nan=True):
            total += 1.0 + float(np.nansum(np.abs(a - b)))
    return total


def passer_speed_change(frame: Frame, ref: Frame) -> float:
    return float(abs(np.hypot(*frame.att_vel[frame.passer]) - np.hypot(*ref.att_vel[ref.passer])))


def control_leak(name: str, ref: Frame):
    """The injected leak ``name`` relative to the true frame ``ref``: a function of (decision, frame, consts)."""
    if name not in CONTROLS:
        raise ValueError(f"unknown control {name!r}")

    def leak(d: gd.Decision, frame: Frame, consts: PerceptionConstants) -> gd.Decision:
        k = d.keys[0]
        production = consts.antithetic and consts.key_samples == gd.CORPUS_KEY_SAMPLES
        if name == "hidden_position" or (name == "production_only" and production):
            k = replace(k, c=k.c + hidden_change(frame, ref, d.perception))
        elif name == "feasibility":
            k = replace(k, feasible=k.feasible != (hidden_change(frame, ref, d.perception) > 0))
        elif name == "passer_hidden_speed" and d.perception.speeds_hidden:
            k = replace(k, c=k.c + passer_speed_change(frame, ref))
        return replace(d, keys=[k, *d.keys[1:]])

    return leak


# ---------------------------------------------------------------------------------------------------------------------
# One decision, and the sweep
# ---------------------------------------------------------------------------------------------------------------------
def _job(args) -> dict | None:
    """Sweep one decision: ``(moment, seed)``, ``(moment, seed, consts)`` or ``(moment, seed, consts, controls)``."""
    m, seed, consts, controls = (*args, PRODUCTION, CONTROLS)[:4] if len(args) == 2 else (*args, CONTROLS)[:4]
    frame = gd.true_frame(m)
    perception = production_perception(frame, seed, consts)
    moved, unseen, remembered, passer = changed_frame(frame, perception, np.random.default_rng(seed + 7), consts)
    if _zones(production_perception(moved, seed, consts)) != _zones(perception):
        return {"moment": m.key, "skipped": "a moved player changed perception zone"}
    labeller = _Labeller()
    base = _output(m, frame, seed, consts, labeller)
    other = _output(m, moved, seed, consts, labeller)
    labelled = "keys" in base
    row = {"moment": m.key, "seed": seed, "unperceived_moved": unseen, "remembered_moved": remembered,
           "passer_speed_changed": passer, "speeds_hidden": perception.speeds_hidden, "labelled": labelled,
           "kept": base["kept"], "dropped": base["dropped"], "differs": differences(base, other)[:20],
           "controls": {}}  # fmt: skip
    for name in controls:
        reads = passer if name == "passer_hidden_speed" else unseen + remembered > 0
        if not (labelled and reads):
            continue  # the fact this leak reads was not changed (or the moment has too few options to label)
        labeller.leak = control_leak(name, frame)
        found = differences(_output(m, frame, seed, consts, labeller), _output(m, moved, seed, consts, labeller))
        row["controls"][name] = bool(found)
        labeller.leak = None
    return row


def _moved(r: dict) -> bool:
    return "differs" in r and (r["unperceived_moved"] + r["remembered_moved"] > 0 or r.get("passer_speed_changed"))


def _counted(r: dict) -> bool:
    """A labelled decision with at least one hidden fact changed: one decision of the sweep target."""
    return _moved(r) and r["labelled"]


def run(n: int, workers: int, out: Path, seed: int = 11, consts: PerceptionConstants = PRODUCTION,
        controls: tuple[str, ...] = CONTROLS) -> dict:  # fmt: skip
    """Sweep the corpus jobs (``generate_dataset.corpus_jobs``: the same moments, mirrors and seeds) in order until
    ``n`` labelled decisions had at least one hidden fact changed (or the moments run out)."""
    start_time = time.time()
    _, jobs = gd.corpus_jobs(gd.CALIBRATION, 10**9, consts, seed, mirror=True)  # every moment, in corpus order
    rows, start, batch = [], 0, max(4 * workers, 16)
    with ProcessPoolExecutor(workers) as ex:
        while start < len(jobs) and sum(_counted(r) for r in rows) < n:
            picks = [(m, s, c, controls) for m, s, c in jobs[start : start + batch]]
            rows += [r for r in ex.map(_job, picks) if r]
            start += batch
            (out / "progress.txt").write_text(
                f"{sum(_counted(r) for r in rows)} of {n} decisions, {time.time() - start_time:.0f} s\n"
            )
    checked = [r for r in rows if _counted(r)]
    detection = {}
    for name in controls:
        tried = [r["controls"][name] for r in checked if name in r["controls"]]
        detection[name] = {"applicable": len(tried), "detected": sum(tried),
                           "rate": sum(tried) / len(tried) if tried else None}  # fmt: skip
    report = {
        "engine_commit": gd.engine_commit(),
        "key_samples": consts.key_samples,
        "antithetic": consts.antithetic,
        "workers": workers,
        "jobs_run": len(rows),
        "skipped_zone_change": sum("skipped" in r for r in rows),
        "decisions_checked": len(checked),
        "kept": sum(r["kept"] for r in checked),
        "with_hidden_speeds": sum(r["speeds_hidden"] for r in checked),
        "decisions_with_unperceived_moved": sum(r["unperceived_moved"] > 0 for r in checked),
        "decisions_with_remembered_moved": sum(r["remembered_moved"] > 0 for r in checked),
        "decisions_with_passer_speed_changed": sum(bool(r["passer_speed_changed"]) for r in checked),
        "unperceived_players_changed": sum(r["unperceived_moved"] for r in checked),
        "remembered_players_changed": sum(r["remembered_moved"] for r in checked),
        "decisions_with_any_difference": sum(bool(r["differs"]) for r in checked),
        "controls": detection,
        "controls_all_detected": all(v["rate"] == 1.0 for v in detection.values()),
        "wall_seconds": round(time.time() - start_time, 1),
        "differences": [r for r in checked if r["differs"]][:20],
        "missed_controls": [r for r in checked if not all(r["controls"].values())][:20],
    }
    (out / "hidden_fact_sweep.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


def failed(report: dict) -> bool:
    """The sweep fails when any decision differs or any control is missed (or never applied)."""
    return bool(report["decisions_with_any_difference"]) or not report.get("controls_all_detected", False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--decisions", type=int, default=1000, help="labelled decisions with a hidden fact changed")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    report = run(args.decisions, args.workers, args.out)
    brief = {k: v for k, v in report.items() if k not in ("differences", "missed_controls")}
    sys.stdout.write(json.dumps(brief, indent=1) + "\n")
    if failed(report):
        sys.exit(1)


if __name__ == "__main__":
    main()
