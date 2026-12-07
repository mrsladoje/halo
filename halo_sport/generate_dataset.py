"""The decision generator of PRD §6.2: real tracking frames 0.2 s before a kick, perceived by the passer, labelled by
the frozen label engine over hidden states, tagged (``causal_tags``), audited, filtered by ``g_min`` and balanced into
traps and safe cases, and rendered as prompt and target rows.

``python -m halo_sport.generate_dataset --out DIR [--count-only]`` writes ``rows.jsonl`` and ``manifest.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from halo_sport import tracking_data as td
from halo_sport.causal_tags import OptionTags, option_tags, perceived_scene
from halo_sport.decision import (
    ATTACKERS,
    LAYOUTS,
    Frame,
    KeyLabel,
    Perception,
    PerceptionConstants,
    PromptOption,
    SeenPlayer,
    answer_key,
    assign_ids,
    decision_gap,
    perceive,
    render_layout,
)
from halo_sport.gate1a_movement import decision_frame, label_engine, load_events, metres_per_unit, query_at, track
from halo_sport.kscev import Option
from halo_sport.options import SHOT, SPACE, generate_options, option_count
from halo_sport.reward import SYSTEM_PROMPT, OptionTruth, engine_answer, engine_answer_is_exact

LEAD_S = 0.2  # s before the kick (DEFAULT)
CARRY_RADIUS = 1.5  # m: the ball this close to a player is under his control (DEFAULT)
CARRY_MIN_S = 0.4  # s of control before a carry gives decision frames (DEFAULT)
CARRY_STEP_S = 1.0  # s between the ball-carry frames of one carry (DEFAULT)
CARRY_END_S = 0.6  # s before the kick: the last ball-carry frame (DEFAULT)
NO_OFFSIDE_SHARE = 0.15
TRAP_MARGIN = 0.25  # share of the EV range between the classes (DEFAULT)
BANDS = (("easy", 0.40), ("medium", 0.20), ("hard", 0.0))
CALIBRATION = td.IDSSE_MATCHES + td.SC_CALIBRATION
ENGINE_FILES = ("halo_sport/kscev.py", "halo_sport/movement.py", "halo_sport/event_trees.py", "halo_sport/decision.py",
                "halo_sport/causal_tags.py", "halo_sport/fitted")  # fmt: skip


@dataclass(frozen=True)
class Moment:
    """A decision moment, optionally mirrored: the kicker's frame ``LEAD_S`` before a real kick (``kind="kick"``), or
    a frame of his ball carry before that kick (``kind="carry"``)."""

    match: str
    frame: int
    kicker: int
    sign: int
    mirrored: bool = False
    kind: str = "kick"

    @property
    def key(self) -> str:
        return f"{self.match}:{self.frame}{':c' if self.kind == 'carry' else ''}{':m' if self.mirrored else ''}"


@dataclass(frozen=True)
class Decision:
    """One labelled decision: what the prompt shows, the answer key, the tags and the balance class."""

    moment: Moment
    perception: Perception
    ids: dict[str, SeenPlayer]
    prompt_options: list[PromptOption]
    options: list[Option]
    keys: list[KeyLabel]
    tags: list[OptionTags]
    offside: bool
    g: float
    g_min: float
    kind: str  # trap | safe | neither
    band: str

    def truth(self) -> list[OptionTruth]:
        return [OptionTruth(k.p, k.v, k.c, k.ev, k.is_shot, t.obstacle, t.upside, t.downside)
                for k, t in zip(self.keys, self.tags, strict=True)]  # fmt: skip

    @property
    def listed_ids(self) -> frozenset[str]:
        return frozenset(self.ids)


def carry_frames(controlled: np.ndarray, period: np.ndarray, kick: int, fps: float) -> list[int]:
    """The ball-carry frames before the kick at frame ``kick`` (PRD §6.2): the carry is the run of frames up to the
    kick in which the ball is under the kicker's control (``controlled``, same period); if it lasts at least
    ``CARRY_MIN_S``, one frame every ``CARRY_STEP_S`` from its first touch to ``CARRY_END_S`` before the kick."""
    start = kick
    while start > 0 and controlled[start - 1] and period[start - 1] == period[kick]:
        start -= 1
    if (kick - start) / fps < CARRY_MIN_S:
        return []
    last = kick - int(round(CARRY_END_S * fps))
    step = max(1, int(round(CARRY_STEP_S * fps)))
    return list(range(start, last + 1, step))


def ball_control(tr: td.Tracking, player: int) -> np.ndarray:
    """Per frame, whether the ball is within ``CARRY_RADIUS`` metres of ``player`` (False where either is unknown)."""
    gap = (tr.ball[:, :2] - tr.pos[:, player]) * metres_per_unit(tr)
    dist = np.hypot(gap[:, 0], gap[:, 1])
    return np.where(np.isfinite(dist), dist, np.inf) <= CARRY_RADIUS


def moments(matches, carries: bool = True) -> list[Moment]:
    """Every kick of the oracle events (completed passes and clean interceptions) whose frame ``LEAD_S`` earlier is
    in the same period with the kicker tracked, and (``carries``) the ball-carry frames before each such kick."""
    out = []
    for e in load_events(matches):
        tr = track(e.rp.match_id)
        f = e.rp.frame - int(round(LEAD_S * tr.fps))
        if f < 0 or tr.period[f] != tr.period[e.rp.frame] or np.isnan(tr.pos[f, e.rp.passer, 0]):
            continue
        out.append(Moment(e.rp.match_id, int(f), int(e.rp.passer), int(e.rp.attack_sign)))
        if carries:
            control = ball_control(tr, e.rp.passer)
            out += [Moment(e.rp.match_id, int(c), int(e.rp.passer), int(e.rp.attack_sign), kind="carry")
                    for c in carry_frames(control, tr.period, e.rp.frame, tr.fps)]  # fmt: skip
    return out


def source_of(match: str) -> str:
    return "idsse" if match in td.IDSSE_MATCHES else "skillcorner"


def moment_counts(found: list[Moment]) -> dict[str, dict[str, int]]:
    """Moments per source and per moment kind."""
    out: dict[str, dict[str, int]] = {}
    for m in found:
        by_kind = out.setdefault(source_of(m.match), {"kick": 0, "carry": 0})
        by_kind[m.kind] += 1
    return out


def scan_velocity(tr: td.Tracking, frame: int, window_s: float = 0.3) -> np.ndarray:
    """Velocities ``(players, 2)`` at ``frame`` as ``Tracking.velocity`` measures them (past ``window_s``, same
    period), but NaN where a player is missing at either end, so a remembered player with no measured scan velocity
    gets the still prior of ``perceive``."""
    k = max(1, round(window_s * tr.fps))
    lo = max(0, frame - k)
    while tr.period[lo] != tr.period[frame]:
        lo += 1
    if lo == frame:
        return np.full(tr.pos.shape[1:], np.nan)
    return (tr.pos[frame] - tr.pos[lo]) * tr.fps / (frame - lo)


def past_frame(m: Moment, frame: Frame) -> int | None:
    """The tracking frame of the passer's last scan behind him (``decision_frame``'s ``past_*_pos``)."""
    if frame.past_att_pos is None:
        return None
    return m.frame - int(round(frame.past_age * track(m.match).fps))


def true_frame(m: Moment) -> Frame:
    """The true state at moment ``m``; the remembered players carry the positions and the velocities of the same
    past scan (NaN where the tracking has none)."""
    query = query_at(m.match, m.frame, m.kicker, m.sign)
    frame = decision_frame(query)
    pf = past_frame(m, frame)
    if pf is not None:
        vel = scan_velocity(query.track, pf) * m.sign
        frame = replace(frame, past_att_vel=vel[query.att_cols], past_def_vel=vel[query.def_cols])
    return frame.mirrored() if m.mirrored else frame


def extrapolated_memory(m: Moment, d: Decision) -> tuple[int, int]:
    """Remembered players of decision ``d``, and how many of them the provider extrapolated (off camera, SkillCorner
    ``is_detected = false``) at the scan."""
    tr = track(m.match)
    remembered = [p for p in d.perception.players if p.age_s > 0]
    pf = past_frame(m, true_frame(m)) if remembered else None
    if pf is None:
        return len(remembered), 0
    query = query_at(m.match, m.frame, m.kicker, m.sign)
    cols = [(query.att_cols if p.team == ATTACKERS else query.def_cols)[p.index] for p in remembered]
    return len(remembered), int(np.sum(~tr.detected[pf, cols]))


def prompt_options(perception: Perception, ids: dict[str, SeenPlayer], options: list[Option], who: list[int]
                   ) -> list[PromptOption]:  # fmt: skip
    """Each option's target word: ``T<k>`` at a listed teammate, ``ahead:T<k>`` into his run, ``space:box`` or
    ``goal``. Row ``r`` of the perceived scene's attackers is the passer (0) or the ``r``-th listed teammate."""
    mates = [p for p in perception.players if p.team == ATTACKERS]
    name_of = {id(p): n for n, p in ids.items()}
    out = []
    for opt, w in zip(options, who, strict=True):
        if w == SHOT:
            out.append(PromptOption("goal", None, opt.ball_type))
        elif w == SPACE:
            out.append(PromptOption("space:box", opt.aim, opt.ball_type))
        else:
            mate = mates[w - 1]
            at = math.hypot(opt.aim[0] - mate.x, opt.aim[1] - mate.y) <= 0.75
            name = name_of[id(mate)]
            out.append(PromptOption(name if at else f"ahead:{name}", opt.aim, opt.ball_type))
    return out


def balance_class(keys: list[KeyLabel]) -> str:
    """``trap`` (the best option is in the riskier half by ``P`` and beats the best safer-half option by
    ``TRAP_MARGIN`` of the EV range), ``safe`` (the best is the safest or second-safest and beats the best riskier
    option by the same margin), else ``neither``."""
    p = np.array([k.p for k in keys])
    ev = np.array([k.ev for k in keys])
    order = np.argsort(p, kind="stable")  # riskiest first
    risky, safe = order[: len(keys) // 2], order[len(keys) // 2 :]
    best = int(np.argmax(ev))
    margin = TRAP_MARGIN * (ev.max() - ev.min())
    if best in risky and ev[best] - ev[safe].max() >= margin:
        return "trap"
    if best in order[-2:] and len(risky) and ev[best] - ev[risky].max() >= margin:
        return "safe"
    return "neither"


def band_of(g: float) -> str:
    return next(name for name, lo in BANDS if g >= lo)


def label(m: Moment, seed: int, consts: PerceptionConstants, offside: bool | None = None) -> Decision | None:
    """Label one moment; ``None`` when it has fewer than 2 options. ``offside=None`` draws the rule (15% none)."""
    return label_frame(m, true_frame(m), seed, consts, offside)


def label_frame(m: Moment, frame: Frame, seed: int, consts: PerceptionConstants, offside: bool | None = None
                ) -> Decision | None:  # fmt: skip
    """``label`` of a given true ``frame`` at moment ``m`` (counterfactual twins and the hidden-fact sweep)."""
    rng = np.random.default_rng(seed)
    if offside is None:
        offside = bool(rng.random() >= NO_OFFSIDE_SHARE)
    perception = perceive(frame, rng, consts)
    ids = assign_ids(perception, rng)
    scene = perceived_scene(perception, offside)
    options, who = generate_options(scene, option_count(m.match, m.frame))
    if len(options) < 2:
        return None
    # The prompt shows the options in a uniform random order, so no slot (the shot first, the nearest pass next)
    # tells the answer; the option IDs 1..K follow this order.
    order = rng.permutation(len(options))
    options, who = [options[i] for i in order], [who[i] for i in order]
    engine = label_engine()
    keys = answer_key(perception, options, engine, rng, consts, offside)
    tags = option_tags(perception, ids, options, keys, engine, offside)
    g, g_min = decision_gap(keys, consts.antithetic)
    return Decision(m, perception, ids, prompt_options(perception, ids, options, who), options, keys, tags, offside,
                    g, g_min, balance_class(keys), band_of(g))  # fmt: skip


FILTERS = ("fewer_than_2_options", "g_below_g_min", "class_neither", "engine_answer_not_exact")
BALANCE_CAP = "balance_cap"


def drop_reason(d: Decision | None) -> str | None:
    """The first generator filter (``FILTERS``, in order) that drops ``d``, or ``None`` when ``d`` passes them all:
    at least 2 options, ``g >= g_min``, a trap or a safe case, and an engine answer whose printed numbers choose the
    true best option."""
    if d is None:
        return FILTERS[0]
    if d.g < d.g_min:
        return FILTERS[1]
    if d.kind == "neither":
        return FILTERS[2]
    if not engine_answer_is_exact(d.truth()):
        return FILTERS[3]
    return None


def keep(d: Decision | None) -> bool:
    """``d`` passes every generator filter (``drop_reason``)."""
    return drop_reason(d) is None


def drop_counts(reasons: list[str | None], balance_dropped: int = 0) -> dict[str, dict[str, float]]:
    """Per filter (``FILTERS``, then the balance cap), the decisions it drops and their share of all ``reasons``
    (one per labelled moment; ``None`` = passed the filters). Each decision counts at its first failing filter."""
    n = max(1, len(reasons))
    counts = {f: sum(r == f for r in reasons) for f in FILTERS} | {BALANCE_CAP: balance_dropped}
    return {f: {"count": c, "share": c / n} for f, c in counts.items()}


HIDDEN_SHARE = 0.15  # rows with hidden speeds (PerceptionConstants.hidden_speed_share)


def _cell_score(cell: tuple[bool, bool], kept: dict[tuple[bool, bool], int]) -> float:
    """How much dropping a row of ``cell`` (hidden speeds, no offside) moves the kept shares towards 15% and 15%."""
    n = max(1, sum(kept.values()))
    hidden = sum(c for (h, _), c in kept.items() if h) / n
    no_off = sum(c for (_, o), c in kept.items() if o) / n
    return (hidden - HIDDEN_SHARE if cell[0] else HIDDEN_SHARE - hidden) + (
        no_off - NO_OFFSIDE_SHARE if cell[1] else NO_OFFSIDE_SHARE - no_off
    )


def balance(rows: list[dict]) -> tuple[list[dict], int]:
    """The corpus writer's balance cap (PRD §6.2 Balance, §6.4 "Same balance in every band"): drop rows of the larger
    class until every difficulty band holds as many traps as safe cases, so the corpus is 50/50 overall too.

    A counterfactual pair (rows sharing ``pair_id``) is kept or dropped as a whole; single rows go first. Inside the
    larger class the dropped row is the one whose (hidden speeds, no offside) cell is most over its 15% share in that
    band, so both shares stay near 15%. Returns the kept rows in their input order and the number dropped."""
    units: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        units.setdefault(r.get("pair_id") or r["id"], []).append(i)
    alive = set(units)
    count = {(b, k): 0 for b, _ in BANDS for k in ("trap", "safe")}
    cells = {b: {(h, o): 0 for h in (False, True) for o in (False, True)} for b, _ in BANDS}
    singles: dict[tuple, list[str]] = {}

    def cell(r: dict) -> tuple[bool, bool]:
        return bool(r["speeds_hidden"]), not r["offside"]

    for key, idx in units.items():
        for i in idx:
            count[rows[i]["band"], rows[i]["kind"]] += 1
            cells[rows[i]["band"]][cell(rows[i])] += 1
        if len(idx) == 1:
            r = rows[idx[0]]
            singles.setdefault((r["band"], r["kind"], *cell(r)), []).append(key)

    def drop(key: str) -> None:
        alive.discard(key)
        for i in units[key]:
            count[rows[i]["band"], rows[i]["kind"]] -= 1
            cells[rows[i]["band"]][cell(rows[i])] -= 1

    def imbalance() -> int:
        return sum(abs(count[b, "trap"] - count[b, "safe"]) for b, _ in BANDS)

    for band, _ in BANDS:
        while count[band, "trap"] != count[band, "safe"]:
            excess = "trap" if count[band, "trap"] > count[band, "safe"] else "safe"
            options = [c for c in cells[band] if singles.get((band, excess, *c))]
            if not options:
                break
            best = max(options, key=lambda c: _cell_score(c, cells[band]))
            drop(singles[band, excess, *best].pop())
    progress = True
    while progress and imbalance():
        progress = False
        for key in [k for k in alive if len(units[k]) > 1]:
            before = imbalance()
            drop(key)
            if imbalance() < before:
                progress = True
            else:
                alive.add(key)
                for i in units[key]:
                    count[rows[i]["band"], rows[i]["kind"]] += 1
                    cells[rows[i]["band"]][cell(rows[i])] += 1
    kept = sorted(i for k in alive for i in units[k])
    return [rows[i] for i in kept], len(rows) - len(kept)


def balance_report(rows: list[dict]) -> dict:
    """Traps, safe cases and the hidden-speed and no-offside shares, per band and overall."""

    def summary(part: list[dict]) -> dict:
        n = max(1, len(part))
        return {"rows": len(part), "trap": sum(r["kind"] == "trap" for r in part),
                "safe": sum(r["kind"] == "safe" for r in part),
                "hidden_speed_share": sum(r["speeds_hidden"] for r in part) / n,
                "no_offside_share": sum(not r["offside"] for r in part) / n}  # fmt: skip

    return {"all": summary(rows)} | {b: summary([r for r in rows if r["band"] == b]) for b, _ in BANDS}


def render_row(d: Decision, layout: str, seed: int) -> dict:
    """One SFT row: system prompt, prompt in ``layout``, the engine answer as target, and the labels."""
    prompt = render_layout(d.perception, d.prompt_options, d.ids, layout, d.offside, np.random.default_rng(seed))
    return {
        "id": f"{d.moment.key}:{seed}",
        "group": f"{d.moment.match}:{d.moment.frame}",
        "match": d.moment.match,
        "frame": d.moment.frame,
        "mirrored": d.moment.mirrored,
        "moment_kind": d.moment.kind,
        "layout": layout,
        "offside": d.offside,
        "speeds_hidden": d.perception.speeds_hidden,
        "kind": d.kind,
        "band": d.band,
        "g": d.g,
        "g_min": d.g_min,
        "system": SYSTEM_PROMPT,
        "prompt": prompt,
        "target": engine_answer(d.truth()),
        "truth": [asdict(t) for t in d.truth()],
        "listed_ids": sorted(d.ids),
    }


def _job(args) -> dict:
    m, seed, consts = args
    start = time.perf_counter()
    d = label(m, seed, consts)
    reason = drop_reason(d)
    out = {"moment": m.key, "seconds": time.perf_counter() - start, "kept": reason is None, "dropped": reason}
    if d is not None:
        out |= {"kind": d.kind, "band": d.band, "g": d.g, "g_min": d.g_min, "hidden": d.perception.speeds_hidden,
                "offside": d.offside, "options": len(d.options)}  # fmt: skip
    if out["kept"]:
        out["row"] = render_row(d, LAYOUTS[seed % len(LAYOUTS)], seed)
    return out


def engine_commit() -> str:
    root = Path(__file__).resolve().parent.parent
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True)
    dirty = subprocess.run(["git", "status", "--porcelain", "--", *ENGINE_FILES], cwd=root, capture_output=True,
                           text=True, check=True)  # fmt: skip
    return head.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")


def run(matches, n: int, workers: int, out: Path, consts: PerceptionConstants, seed: int, mirror: bool) -> dict:
    """Label ``n`` moments drawn in a fixed random order (each with its mirror when ``mirror``) and write the kept
    rows and the yield."""
    found = moments(matches)
    order = np.random.default_rng(seed).permutation(len(found))[:n]
    picked = [found[int(i)] for i in order]
    if mirror:
        picked = [x for m in picked for x in (m, replace(m, mirrored=True))]
    jobs = [(m, seed * 1_000_003 + k, consts) for k, m in enumerate(picked)]
    results, rows = [], []
    with ProcessPoolExecutor(workers) as ex:
        for r in ex.map(_job, jobs, chunksize=4):
            if "row" in r:
                rows.append(r.pop("row"))
            results.append(r)
            if len(results) % 50 == 0:
                (out / "progress.txt").write_text(f"{len(results)} of {len(jobs)}\n")
    balanced, capped = balance(rows)
    with (out / "rows.jsonl").open("w") as f:
        f.writelines(json.dumps(row) + "\n" for row in balanced)
    (out / "decisions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))
    labelled = [r for r in results if "kind" in r]
    manifest = {
        "engine_commit": engine_commit(),
        "key_samples": consts.key_samples,
        "antithetic": consts.antithetic,
        "seed": seed,
        "matches": list(matches),
        "moments": len(picked),
        "moments_by_source": moment_counts(picked),
        "moments_found_by_source": moment_counts(found),
        "labelled": len(labelled),
        "kept": sum(r["kept"] for r in results),
        "kinds": {k: sum(r.get("kind") == k for r in results) for k in ("trap", "safe", "neither")},
        "passed_g_min": sum(r["g"] >= r["g_min"] for r in labelled),
        "bands_kept": {b: sum(r["kept"] and r.get("band") == b for r in results) for b, _ in BANDS},
        "drops": drop_counts([r["dropped"] for r in results], capped),
        "rows_written": len(balanced),
        "balance": balance_report(balanced),
        "cpu_seconds_per_moment": float(np.mean([r["seconds"] for r in results])),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--moments", type=int, default=200)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--key-samples", type=int, default=PerceptionConstants.key_samples)
    ap.add_argument("--antithetic", action="store_true")
    ap.add_argument("--no-mirror", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    consts = PerceptionConstants(key_samples=args.key_samples, antithetic=args.antithetic)
    report = run(CALIBRATION, args.moments, args.workers, args.out, consts, args.seed, not args.no_mirror)
    sys.stdout.write(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
