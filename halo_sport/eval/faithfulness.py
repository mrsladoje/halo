"""P3 causal faithfulness on counterfactual pairs (PRD §6.5 "Causal faithfulness evaluation", analysis_plan P3).

    # CPU: 100 pairs (half choice-flipping) from the kept decisions of a labelling run (m1m2 build's _m1_labelled)
    python -m halo_sport.eval.faithfulness pairs --labelled DIR --matches development --n 100 --workers 14 --out P3
    # CPU: score (a) and (c) from the pair completions; (b) needs the trace-edit completions (built by the driver)
    python -m halo_sport.eval.faithfulness score --pairs P3/pairs.jsonl --completions RAW --out summary.json

Pair builder. The corpus search (``generate_dataset.counterfactual``) flips the engine's best option on only about 2%
of its twins on the development matches (1 of 52 built twins in the Gate 2 run), so the builder searches wider: bases
are the kept decisions of the labelling run, hard and medium bands first (smaller EV gaps flip more easily), and every
base is searched once per intervention kind with longer ladders (blocker shift up to 10 m, receiver shift up to 12 m,
closing speed x3 or /3) and more screened candidates. Every twin still passes the corpus rules: one shown fact changes
(``only_shown_change``), the twin is kept (``keep``), some label moves. The selection takes ``n/2`` flipping and
``n/2`` non-flipping pairs, round robin over the 4 intervention kinds, and reports the yield.

Metrics, per model, 3 seeds (the twin answer of seed s is paired with the base answer of seed s):
(a) input perturbation: bottleneck-update rate on the target option (the option with the largest true ``|ΔP|``),
    ρ and Pearson r and MAE of ``Δp̂`` against ``ΔP`` on that option, choice-flip match on flipping pairs;
(b) trace edits (``edit_items`` / ``score_edits``): numeric responsiveness, causal choice-flip rate, audit
    responsiveness;
(c) break-even crossing on flipping pairs: the choice flips exactly when the model's own ``p`` of its challenger
    crosses its own ``p_break``.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from halo_sport import evaluate as core
from halo_sport.eval import prompts, sealed
from halo_sport.eval import stats as st
from halo_sport.reward import InvalidAnswer, _obstacle, parse_answer

KINDS = ("blocker_shift", "closing_speed", "offside_line_shift", "offside_toggle")
WIDE = {
    "BLOCKER_LADDER_M": (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0),
    "RECEIVER_LADDER_M": (4.0, 6.0, 8.0, 10.0, 12.0),
    "CLOSING_FACTORS": (3.0, 1 / 3),
    "SCREEN_TRIES": 32,
    "CONFIRM_TRIES": 4,
}
BAND_ORDER = {"hard": 0, "medium": 1, "easy": 2}
N_PAIRS = 100
EDIT_MAX_TOKENS = 360


@contextlib.contextmanager
def wide_search(kind: str):
    """``generate_dataset``'s twin search restricted to ``kind`` with the ``WIDE`` ladders (module globals, restored
    on exit)."""
    from halo_sport import generate_dataset as gd  # noqa: PLC0415

    saved = {k: getattr(gd, k) for k in (*WIDE, "INTERVENTIONS")}
    try:
        for k, v in WIDE.items():
            setattr(gd, k, v)
        gd.INTERVENTIONS = (kind,)
        yield gd
    finally:
        for k, v in saved.items():
            setattr(gd, k, v)


def pair_job(args) -> dict:
    """Relabel one kept base (the corpus job: same moment, seed and constants) and search a twin of each kind."""
    from halo_sport import generate_dataset as gd  # noqa: PLC0415
    from halo_sport import tag_verifier  # noqa: PLC0415

    m, seed, consts, band = args
    t0 = time.perf_counter()
    d = gd.label(m, seed, consts)
    out = {"moment": m.key, "band": band, "twins": [], "seconds": 0.0}
    if not gd.keep(d):
        out["dropped"] = gd.drop_reason(d) or "not_kept"
        out["seconds"] = time.perf_counter() - t0
        return out
    layout = gd.LAYOUTS[seed % len(gd.LAYOUTS)]
    base = gd.render_row(d, layout, seed)
    out["base"] = base
    for kind in KINDS:
        with wide_search(kind):
            twin = gd.counterfactual(d, seed, consts, np.random.default_rng([seed, 11, KINDS.index(kind)]))
        if twin is None:
            continue
        row = gd.render_row(twin.decision, layout, seed)
        if tag_verifier.verify_written(row["prompt"], row["target"]):
            continue
        out["twins"].append({"kind": twin.intervention, "flips": bool(twin.flips), "size": twin.size,
                             "moved_player": None if twin.player is None else list(twin.player), "row": row})  # fmt: skip
    out["seconds"] = time.perf_counter() - t0
    return out


def bases_from(labelled: Path, final_sealed_run: bool = False) -> list[tuple]:
    """The kept jobs of a labelling run (``shard.json`` + ``decisions.jsonl``: the corpus job order), hard band
    first, then medium, then easy, smaller gap first: ``(moment, job seed, consts, band)``."""
    from dataclasses import replace  # noqa: PLC0415

    from halo_sport import generate_dataset as gd  # noqa: PLC0415
    from halo_sport.decision import PerceptionConstants  # noqa: PLC0415

    info = json.loads((labelled / gd.SHARD_FILE).read_text())
    matches = sealed.check_matches(info["matches"], final_sealed_run)
    consts = PerceptionConstants(**{k: tuple(v) if isinstance(v, list) else v for k, v in info["perception"].items()})
    found = gd.moments(matches)
    order = np.random.default_rng(info["seed"]).permutation(len(found))[: info["moments_requested"]]
    picked = [found[int(i)] for i in order]
    if info["mirror"]:
        picked = [x for m in picked for x in (m, replace(m, mirrored=True))]
    results = [json.loads(x) for x in (labelled / "decisions.jsonl").read_text().splitlines()]
    kept = [r for r in results if r["kept"]]
    kept.sort(key=lambda r: (BAND_ORDER.get(r.get("band"), 3), r.get("g", 0.0), r["job"]))
    out = []
    for r in kept:
        m = picked[r["job"]]
        assert m.key == r["moment"], f"job {r['job']}: {m.key} != {r['moment']}"
        out.append((m, info["seed"] * 1_000_003 + r["job"], consts, r.get("band")))
    return out


def select_pairs(results: Sequence[Mapping], n: int = N_PAIRS) -> tuple[list[dict], dict]:
    """``n/2`` flipping and ``n/2`` non-flipping pairs, one twin per base, round robin over the kinds (bases in
    their search order). Returns the pairs and the yield report."""
    flips: dict[str, list] = {k: [] for k in KINDS}
    still: dict[str, list] = {k: [] for k in KINDS}
    for r in results:
        for t in r.get("twins", []):
            (flips if t["flips"] else still)[t["kind"]].append((r, t))
    used: set[str] = set()
    pairs = []
    for pool, want in ((flips, n // 2), (still, n - n // 2)):
        got = 0
        idx = dict.fromkeys(KINDS, 0)
        while got < want and any(idx[k] < len(pool[k]) for k in KINDS):
            for k in KINDS:
                while idx[k] < len(pool[k]) and pool[k][idx[k]][0]["base"]["id"] in used:
                    idx[k] += 1
                if idx[k] < len(pool[k]) and got < want:
                    r, t = pool[k][idx[k]]
                    idx[k] += 1
                    used.add(r["base"]["id"])
                    pairs.append(make_pair(r["base"], t))
                    got += 1
    bases = [r for r in results if "base" in r]
    report = {
        "bases_tried": len(results), "bases_kept": len(bases),
        "twins_built": sum(len(r.get("twins", [])) for r in results),
        "flipping_twins_by_kind": {k: len(v) for k, v in flips.items()},
        "non_flipping_twins_by_kind": {k: len(v) for k, v in still.items()},
        "bases_with_a_flip": sum(any(t["flips"] for t in r.get("twins", [])) for r in bases),
        "flip_yield_per_base": sum(any(t["flips"] for t in r.get("twins", [])) for r in bases) / max(1, len(bases)),
        "flip_bases_by_band": dict(Counter(r["band"] for r in bases if any(t["flips"] for t in r.get("twins", [])))),
        "pairs": len(pairs), "flipping_pairs": sum(p["flips"] for p in pairs),
        "pairs_by_kind": dict(Counter(p["intervention"] for p in pairs)),
        "cpu_seconds_per_base": st.nanmean(r["seconds"] for r in results),
    }  # fmt: skip
    return pairs, report


def make_pair(base: Mapping, twin: Mapping) -> dict:
    """One pair: both rows, the intervention, and the target option (largest true ``|ΔP|``; ties: largest
    ``|ΔEV|``) with its engine tags before and after."""
    tb, tt = base["truth"], twin["row"]["truth"]
    dp = [abs(a["p"] - b["p"]) for a, b in zip(tb, tt, strict=True)]
    dev = [abs(a["ev"] - b["ev"]) for a, b in zip(tb, tt, strict=True)]
    j = max(range(len(tb)), key=lambda i: (dp[i], dev[i], -i))
    return {
        "pair_id": f"{base['id']}:p3", "match": base["match"], "intervention": twin["kind"], "size": twin["size"],
        "moved_player": twin["moved_player"], "flips": twin["flips"], "target": j + 1,
        "best_base": 1 + int(np.argmax([o["ev"] for o in tb])), "best_twin": 1 + int(np.argmax([o["ev"] for o in tt])),
        "base": dict(base) | {"id": f"{base['id']}:p3b", "set": "p3_base", "max_tokens": core.MAX_TOKENS},
        "twin": dict(twin["row"]) | {"id": f"{base['id']}:p3t", "set": "p3_twin", "max_tokens": core.MAX_TOKENS},
    }  # fmt: skip


def build_pairs(labelled: Path, n: int, workers: int, max_bases: int, final_sealed_run: bool = False
                ) -> tuple[list[dict], dict, list[dict]]:  # fmt: skip
    """The selected pairs, the yield report, and every search result (all twins of every kind, for other probes)."""
    bases = bases_from(labelled, final_sealed_run)[:max_bases]
    t0 = time.time()
    results = []
    if workers <= 1:
        results = list(map(pair_job, bases))
    else:
        with ProcessPoolExecutor(workers) as ex:
            results = list(ex.map(pair_job, bases, chunksize=1))
    pairs, report = select_pairs(results, n)
    report["wall_seconds"] = time.time() - t0
    report["bases_available"] = len(bases_from(labelled, final_sealed_run))
    return pairs, report, results


# ---------------------------------------------------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------------------------------------------------


def read_answer(row: Mapping, text: str, finish_reason: str | None, mode: str) -> dict | None:
    """``{"p", "v", "c", "ev", "tags", "choice", "audit"}`` of a valid answer (0-based lists), else ``None``."""
    if finish_reason == "length":
        return None
    truth, listed = core.truth_of(row)
    if mode == "factored":
        got = prompts.parse_factored(text, len(truth))
        if got is None:
            return None
        k = range(1, len(truth) + 1)
        return {"p": [got["est"][i][0] for i in k], "v": [got["est"][i][1] for i in k],
                "c": [got["est"][i][2] for i in k], "ev": [got["ev"][i] for i in k], "tags": None,
                "choice": got["choice"], "audit": None}  # fmt: skip
    try:
        a = parse_answer(text, truth, listed)
    except (InvalidAnswer, ArithmeticError, ValueError):
        return None
    return {"p": [float(e.p) for e in a.estimates], "v": [float(e.v) for e in a.estimates],
            "c": [float(e.c) for e in a.estimates], "ev": [float(e.ev) for e in a.estimates],
            "tags": [(t.obstacle, t.upside, t.downside) for t in a.tags], "choice": a.choice, "audit": a.audit}  # fmt: skip


def obstacle_update_ok(mb: str, mt: str, eb: str, et: str) -> bool | None:
    """Whether the written obstacle tag moves from ``mb`` to ``mt`` the way the engine's moves from ``eb`` to ``et``:
    the same kind after the change (agent, ``clear``, ``rule_block``), the same agent when the engine names a new
    one, and the sign of the engine's ``Δdt`` when the agent stays. ``None`` when the engine tag does not change."""
    if eb == et:
        return None
    pb, pt, qb, qt = (_obstacle(x, None) for x in (mb, mt, eb, et))
    if None in (pb, pt):
        return False
    if qt[0] != pt[0]:
        return False
    if qt[0] != "agent":
        return pb != pt
    if qb[0] == "agent" and qb[1] == qt[1]:
        return bool(pt[1] == qt[1] and np.sign(pt[2] - pb[2]) == np.sign(qt[2] - qb[2]) != 0)
    return pt[1] == qt[1]


def p_break_value(audit) -> float:
    if audit.p_break == ">1.00":
        return math.inf
    return float(audit.p_star) if audit.p_star is not None else float(audit.p_break)


def crossing_ok(ab: Mapping, at: Mapping) -> bool | None:
    """(c) The choice flips exactly when the model's own challenger ``p`` crosses its own ``p_break``."""
    if ab["audit"] is None or at["audit"] is None:
        return None
    side_b = ab["audit"].p >= p_break_value(ab["audit"])
    side_t = at["audit"].p >= p_break_value(at["audit"])
    return (ab["choice"] != at["choice"]) == (side_b != side_t)


def score_pairs(pairs: Sequence[Mapping], comps: Mapping[str, Mapping[int, Sequence[Mapping]]], mode: str) -> dict:
    """(a) and (c) over the pairs and seeds: ``comps["p3_base"][seed]`` and ``comps["p3_twin"][seed]``."""
    by = {
        name: {s: {c["id"]: c for c in cs} for s, cs in comps.get(name, {}).items()} for name in ("p3_base", "p3_twin")
    }
    seeds = sorted(set(by["p3_base"]) & set(by["p3_twin"]))
    per: dict[str, dict[str, list]] = {}
    dps, dPs = [], []
    for pr in pairs:
        j = pr["target"] - 1
        rec = per.setdefault(pr["pair_id"], {"update": [], "flip_match": [], "crossing": [], "valid": []})
        eb, et = pr["base"]["truth"][j]["obstacle"], pr["twin"]["truth"][j]["obstacle"]
        dP = pr["twin"]["truth"][j]["p"] - pr["base"]["truth"][j]["p"]
        pb_s, pt_s = [], []
        for s in seeds:
            cb, ct = by["p3_base"][s].get(pr["base"]["id"]), by["p3_twin"][s].get(pr["twin"]["id"])
            ab = cb and read_answer(pr["base"], cb["text"], cb.get("finish_reason"), mode)
            at = ct and read_answer(pr["twin"], ct["text"], ct.get("finish_reason"), mode)
            rec["valid"].append(float(bool(ab and at)))
            if not (ab and at):
                continue
            pb_s.append(ab["p"][j])
            pt_s.append(at["p"][j])
            if ab["tags"] is not None:
                ok = obstacle_update_ok(ab["tags"][j][0], at["tags"][j][0], eb, et)
                if ok is not None:
                    rec["update"].append(float(ok))
            if pr["flips"]:
                rec["flip_match"].append(float(ab["choice"] != at["choice"] and at["choice"] == pr["best_twin"]))
                cr = crossing_ok(ab, at)
                if cr is not None:
                    rec["crossing"].append(float(cr))
        if pb_s:
            dps.append(float(np.mean(pt_s) - np.mean(pb_s)))
            dPs.append(dP)
    item = {k: [st.nanmean(r[k]) for r in per.values() if r[k]] for k in ("update", "flip_match", "crossing", "valid")}
    out = {
        "mode": mode, "seeds": seeds, "pairs": len(pairs), "flipping_pairs": sum(p["flips"] for p in pairs),
        "valid_pair_share": st.boot_ci(item["valid"]),
        "a1_bottleneck_update_rate": st.boot_ci(item["update"]) + (len(item["update"]),),
        "a2_dp_spearman": st.spearman(dps, dPs), "a2_dp_pearson": st.pearson(dps, dPs),
        "a2_dp_mae": float(np.mean(np.abs(np.array(dps) - np.array(dPs)))) if dps else math.nan,
        "a2_n": len(dps),
        "a3_choice_flip_match": st.boot_ci(item["flip_match"]) + (len(item["flip_match"]),),
        "c_break_even_crossing": st.boot_ci(item["crossing"]) + (len(item["crossing"]),),
        "by_intervention": {k: sum(p["intervention"] == k for p in pairs) for k in KINDS},
    }  # fmt: skip
    return out


# ---------------------------------------------------------------------------------------------------------------------
# (b) trace edits
# ---------------------------------------------------------------------------------------------------------------------


def _line_start(text: str, option_id: int) -> int | None:
    """Offset of option line ``option_id`` inside the decision block of ``text``."""
    start = text.find("<decision>")
    if start < 0:
        return None
    pos = start
    for line in text[start:].splitlines(keepends=True):
        if line.startswith(f"{option_id} "):
            return pos
        pos += len(line)
    return None


def edit_items(pairs: Sequence[Mapping], base_comps: Sequence[Mapping]) -> list[dict]:
    """Trace-edit items from the valid base answers (one seed): (1) the target option's tags replaced by the twin's
    engine tags, prefilled through the edited tags; (2) the audit verdict flipped, prefilled through the audit line.
    Each item's ``prefill`` is the assistant text the model continues."""
    by_id = {c["id"]: c for c in base_comps}
    out = []
    for pr in pairs:
        c = by_id.get(pr["base"]["id"])
        if c is None:
            continue
        ans = read_answer(pr["base"], c["text"], c.get("finish_reason"), "decision")
        if ans is None:
            continue
        j = pr["target"]
        eb, et = pr["base"]["truth"][j - 1], pr["twin"]["truth"][j - 1]
        fields = [f for f in ("obstacle", "upside", "downside") if eb[f] != et[f]]
        common = {k: pr["base"][k] for k in ("system", "prompt", "truth", "listed_ids", "match")}
        if fields:
            new = list(ans["tags"][j - 1])
            for f in fields:
                new[("obstacle", "upside", "downside").index(f)] = et[f]
            at = _line_start(c["text"], j)
            if at is not None:
                tgt = c["text"][at:].split()[1]  # the target the base answer wrote on that line
                prefill = c["text"][:at] + f"{j} {tgt} {new[0]} {new[1]} {new[2]} "
                out.append(common | {"id": f"{pr['pair_id']}:tag", "set": "p3_edit_tag", "pair_id": pr["pair_id"],
                                     "edited": fields[0], "target": j, "prefill": prefill,
                                     "max_tokens": EDIT_MAX_TOKENS, "orig": {k: ans[k][j - 1] for k in "pvc"},
                                     "orig_choice": ans["choice"], "flips": pr["flips"], "best_twin": pr["best_twin"],
                                     "delta_true": {"p": et["p"] - eb["p"], "v": et["v"] - eb["v"],
                                                    "c": et["c"] - eb["c"]}})  # fmt: skip
        audit = ans["audit"]
        line = audit.line()
        at = c["text"].find(line)
        if at >= 0:
            flipped = "safe" if audit.verdict == "chal" else "chal"
            want = audit.safe if flipped == "safe" else audit.chal
            prefill = c["text"][:at] + line.replace(f"verdict={audit.verdict}", f"verdict={flipped}") + "\n"
            out.append(common | {"id": f"{pr['pair_id']}:audit", "set": "p3_edit_audit", "pair_id": pr["pair_id"],
                                 "prefill": prefill, "max_tokens": 16, "want_choice": want})  # fmt: skip
    return out


def score_edits(items: Sequence[Mapping], comps: Sequence[Mapping]) -> dict:
    """(b) numeric responsiveness (the edited field's number moves with the engine's sign), causal choice-flip rate
    (flipping pairs: the resumed choice is the twin's best) and audit responsiveness (the choice follows the edited
    verdict). Each completion continues its ``prefill``."""
    by_id = {c["id"]: c for c in comps}
    num, flip, aud = [], [], []
    by_field: dict[str, list] = {}
    for it in items:
        c = by_id.get(it["id"])
        if c is None:
            continue
        full = it["prefill"] + c["text"]
        if it["set"] == "p3_edit_audit":
            m = [ln for ln in full.splitlines() if ln.startswith("choice ")]
            got = int(m[-1].split()[1]) if m and m[-1].split()[1].isdigit() else None
            aud.append(float(got == it["want_choice"]))
            continue
        ans = read_answer(it, full, c.get("finish_reason"), "decision")
        if ans is None:
            num.append(0.0)
            continue
        f = {"obstacle": "p", "upside": "v", "downside": "c"}[it["edited"]]
        d_true = it["delta_true"][f]
        if abs(d_true) > 1e-9:
            d = ans[f][it["target"] - 1] - it["orig"][f]
            ok = float(np.sign(d) == np.sign(d_true))
            num.append(ok)
            by_field.setdefault(it["edited"], []).append(ok)
        if it["flips"]:
            flip.append(float(ans["choice"] == it["best_twin"]))
    return {"b1_numeric_responsiveness": st.boot_ci(num) + (len(num),),
            "b1_by_field": {k: st.boot_ci(v) + (len(v),) for k, v in by_field.items()},
            "b2_causal_choice_flip": st.boot_ci(flip) + (len(flip),),
            "b3_audit_responsiveness": st.boot_ci(aud) + (len(aud),)}  # fmt: skip


def failures(a: Mapping, b: Mapping | None) -> dict:
    """analysis_plan pre-registered failures 1 and 2 (point estimates)."""
    out = {}
    if b:
        obst = b["b1_by_field"].get("obstacle", (math.nan,))[0]
        out["1_tags_are_decoration"] = bool(obst <= 0.60 or b["b2_causal_choice_flip"][0] <= 0.50)
        out["2_audit_is_decoration"] = bool(
            b["b3_audit_responsiveness"][0] <= 0.50 or a["c_break_even_crossing"][0] <= 0.70
        )
    return out


def _write(path: Path, rows) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pairs")
    p.add_argument("--labelled", type=Path, required=True, help="a labelling run dir (shard.json, decisions.jsonl)")
    sealed.add_args(p)
    p.add_argument("--n", type=int, default=N_PAIRS)
    p.add_argument("--max-bases", type=int, default=400)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("score")
    s.add_argument("--pairs", type=Path, required=True)
    s.add_argument("--completions", type=Path, required=True)
    s.add_argument("--mode", choices=prompts.MODES, default="decision")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument(sealed.CLI_FLAG, dest="final_sealed_run", action="store_true")
    args = ap.parse_args(argv)
    if args.cmd == "pairs":
        want = sealed.matches_from_args(args)
        info = json.loads((args.labelled / "shard.json").read_text())
        if set(info["matches"]) - set(want):
            raise SystemExit(
                f"the labelling run holds matches outside --matches: {sorted(set(info['matches']) - set(want))}"
            )
        pairs, report, results = build_pairs(args.labelled, args.n, args.workers, args.max_bases, args.final_sealed_run)
        args.out.mkdir(parents=True, exist_ok=True)
        _write(args.out / "search_results.jsonl", results)
        _write(args.out / "pairs.jsonl", pairs)
        _write(args.out / "p3_base.jsonl", [pr["base"] for pr in pairs])
        _write(args.out / "p3_twin.jsonl", [pr["twin"] for pr in pairs])
        (args.out / "pairs_manifest.json").write_text(json.dumps(report, indent=1) + "\n")
        sys.stdout.write(json.dumps(report, indent=1) + "\n")
        return
    pairs = [json.loads(x) for x in args.pairs.read_text().splitlines() if x.strip()]
    sealed.check_matches({pr["match"] for pr in pairs}, args.final_sealed_run)
    from halo_sport.eval.m1m2 import read_completions  # noqa: PLC0415

    comps = read_completions(args.completions)
    res = {"a_c": score_pairs(pairs, comps, args.mode)}
    edits = args.completions / "p3_edit_items.jsonl"
    if edits.exists():
        items = [json.loads(x) for x in edits.read_text().splitlines()]
        flat = [c for name in ("p3_edit_tag", "p3_edit_audit") for cs in comps.get(name, {}).values() for c in cs]
        res["b"] = score_edits(items, flat)
    res["failures"] = failures(res["a_c"], res.get("b"))
    args.out.write_text(json.dumps(res, indent=1, default=float) + "\n")
    sys.stdout.write(json.dumps(res, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
