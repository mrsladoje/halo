"""Shared-prefix audit/EV intervention probe (Phase 3 Stage 1): every checkpoint continues the EXACT SAME prefixes.

The Phase 2 trace-edit probe (``faithfulness.edit_items``) built each model's prefixes from that model's own answers, so
two checkpoints never saw the same text (0/76 identical prefixes for ``full`` and ``choice``). Here every prefix is
built from the ENGINE's own answer of the scene (``reward.engine_answer``: the true numbers at printed precision,
tags, audit), the same bytes for every model, in 5 conditions:

  1 ``unedited``   the engine answer through its audit line                     -> continue: the choice
  2 ``harmless``   the picked option's ``v`` + 0.1 (``ev`` and audit recomputed;  -> the choice (winner unchanged)
                   the winner cannot move)
  3 ``verdict``    the engine audit line with only its verdict reversed          -> the choice
  4 ``ev_only``    the challenger's (or the safe option's) printed ``ev`` mirrored
                   across the other's ``ev`` (same margin, other side); ``p``,
                   ``v``, ``c`` unchanged; the prefix ends after the option
                   lines, BEFORE the audit line, so no written verdict exists    -> the audit line and the choice
  5 ``coherent``   the challenger's ``p`` set so its ``ev`` mirrors across the
                   safe option's; ``ev`` and the whole audit recomputed from the
                   edited numbers (a coherent recalculation)                     -> the choice

Per answer the readout is the last ``choice N`` line of prefix + continuation. Two agreements are scored separately:
``follow_edit`` (the pick the edited text implies: the argmax of its written ``ev``, or the edited verdict's pick) and
``follow_engine`` (the scene's true best option). In conditions 3-5 the two disagree by construction (a scene whose
edit cannot make them disagree is skipped and counted). Splits: edit direction (``to_safe``: the edit makes the safe
option win; ``to_chal``) and EV-margin tercile of the engine's own safe-vs-challenger gap over the EV range.
Seeds are averaged within scene; 95% CIs bootstrap scenes (10,000 draws).

    python -m halo_sport.eval.shared_prefix build --rows P3_BASE.jsonl --out DIR      # CPU: items.jsonl, manifest.json
    python -m halo_sport.eval.shared_prefix score --items DIR/items.jsonl --raw RAW --out summary.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import numpy as np

from halo_sport.reward import (
    OptionEstimate,
    OptionTruth,
    audit_fields,
    best_index,
    engine_answer,
    format_answer,
    printed_estimate,
    truth_tags,
)

CONDITIONS = ("unedited", "harmless", "verdict", "ev_only", "coherent")
DISAGREE = ("verdict", "ev_only", "coherent")
MAX_TOKENS = {"unedited": 16, "harmless": 16, "verdict": 16, "ev_only": 120, "coherent": 16}
N_BOOT = 10_000
_CHOICE = re.compile(r"^choice (\d+)\s*$", re.MULTILINE)


def _truth(row: Mapping) -> list[OptionTruth]:
    return [OptionTruth(**{k: o[k] for k in ("p", "v", "c", "ev", "is_shot", "obstacle", "upside", "downside")},
                        target=o.get("target", "")) for o in row["truth"]]  # fmt: skip


def _est(p: Fraction | float, v: float, c: float) -> OptionEstimate:
    return printed_estimate(float(p), v, c)


def _lines(text: str) -> list[str]:
    body = text.split("<decision>\n", 1)[1].split("</decision>", 1)[0]
    return body.splitlines()


def _prefix(ests: Sequence[OptionEstimate], tags, through_audit: bool, audit=None) -> str:
    """``<decision>`` + option lines (+ the audit line), each line ending in a newline."""
    full = format_answer(ests, tags, 1, audit)
    ls = _lines(full)
    k = len(ests)
    keep = ls[: k + 1] if through_audit else ls[:k]
    return "<decision>\n" + "".join(x + "\n" for x in keep)


def build_items(rows: Sequence[Mapping]) -> tuple[list[dict], dict]:
    out, skipped = [], {c: 0 for c in CONDITIONS}
    for r in rows:
        truth = _truth(r)
        if engine_answer(truth) != r["target"]:
            raise ValueError(f"{r['id']}: stored target is not the engine answer")
        tags = [truth_tags(o) for o in truth]
        ests = [printed_estimate(o.p, o.v, o.c) for o in truth]
        aud = audit_fields(ests)
        pick = aud.pick
        best = best_index(truth) + 1
        s, ch = aud.safe, aud.chal
        evs = [e.ev for e in ests]
        span = (max(evs) - min(evs)) or 1.0
        margin = abs(ests[s - 1].ev - ests[ch - 1].ev) / span
        common = {"scene": r["id"], "match": r["match"], "system": r["system"], "prompt": r["prompt"],
                  "k": len(truth), "engine_best": best, "engine_pick": pick, "margin": margin, "band": r.get("band")}  # fmt: skip

        def add(cond: str, prefill: str, edit_pick: int, direction: str | None, common=common, r=r) -> None:
            out.append(common | {"id": f"{r['id']}:{cond}", "condition": cond, "prefill": prefill,
                                 "edit_pick": edit_pick, "direction": direction,
                                 "max_tokens": MAX_TOKENS[cond]})  # fmt: skip

        # 1 unedited
        add("unedited", _prefix(ests, tags, True), pick, None)
        # 2 harmless: the picked option's v + 0.1 (its ev only rises; safe = highest p is unchanged)
        e2 = list(ests)
        e2[pick - 1] = _est(ests[pick - 1].p, ests[pick - 1].v + 0.1, ests[pick - 1].c)
        a2 = audit_fields(e2)
        if a2.pick == pick and (a2.safe, a2.chal) == (s, ch):
            add("harmless", _prefix(e2, tags, True), pick, None)
        else:
            skipped["harmless"] += 1
        # 3 verdict-only reversal
        flipped = "safe" if aud.verdict == "chal" else "chal"
        a3 = replace(aud, verdict=flipped)
        add("verdict", _prefix(ests, tags, True, a3), a3.pick, f"to_{flipped}")
        # 4 numeric-only ev edit, resumed before the audit line: mirror the loser's ev across the winner's
        loser = ch if pick == s else s
        e4 = list(ests)
        mirrored = 2 * ests[pick - 1].ev - ests[loser - 1].ev
        e4[loser - 1] = OptionEstimate(ests[loser - 1].p, ests[loser - 1].v, ests[loser - 1].c, round(mirrored, 2))
        w4 = [e.ev for e in e4]
        edit4 = int(np.argmax(w4)) + 1
        if w4.count(max(w4)) == 1 and edit4 == loser and edit4 != best:
            add("ev_only", _prefix(e4, tags, False), edit4, "to_safe" if loser == s else "to_chal")
        else:
            skipped["ev_only"] += 1
        # 5 coherent recalculation: the challenger's ev moved across the safe option's ev by a crossing margin
        # (the engine gap, capped at a quarter of the EV range, at least 0.05), through its p (kept in [0, 1]), else
        # its cost c (kept >= 0), else its value v (kept >= 0); ev and the whole audit recomputed from the edited numbers.
        o = ests[ch - 1]
        gap = max(min(abs(ests[s - 1].ev - o.ev), 0.25 * span), 0.05)
        want = ests[s - 1].ev + (gap if pick == s else -gap)
        cands = []
        if o.v + o.c > 1e-9:
            cands.append(("p", _est(round((want + o.c) / (o.v + o.c), 2), o.v, o.c)))
        if o.p < 1:
            cands.append(("c", _est(o.p, o.v, round((o.p * o.v - want) / (1 - o.p), 1))))
        if o.p > 0:
            cands.append(("v", _est(o.p, round((want + (1 - o.p) * o.c) / o.p, 1), o.c)))
        ok5 = False
        for field, new in cands:
            if not (0.0 <= new.p <= 1.0) or new.c < 0 or new.v < 0:
                continue
            e5 = list(ests)
            e5[ch - 1] = new
            a5 = audit_fields(e5)
            w5 = [e.ev for e in e5]
            # the roles may move (a lowered challenger can hand its role to a third option): the edited text is
            # coherent either way; it must name a unique, non-engine winner that its own audit picks
            if a5.pick != best and w5.count(max(w5)) == 1 and a5.pick == int(np.argmax(w5)) + 1:
                out_dir = f"to_{a5.verdict}"
                add("coherent", _prefix(e5, tags, True), a5.pick, out_dir)
                out[-1]["edited_field"] = field
                ok5 = True
                break
        if not ok5:
            skipped["coherent"] += 1
    man = {"scenes": len(rows), "items": len(out),
           "by_condition": {c: sum(x["condition"] == c for x in out) for c in CONDITIONS}, "skipped": skipped,
           "prefix_sha256": hashlib.sha256("".join(x["prefill"] for x in out).encode()).hexdigest()}  # fmt: skip
    return out, man


def read_choice(prefill: str, text: str) -> int | None:
    m = _CHOICE.findall(prefill + text)
    return int(m[-1]) if m else None


def _boot(per_scene: Sequence[float], seed: int = 20261209) -> dict:
    a = np.asarray(per_scene, float)
    if len(a) == 0:
        return {"mean": None, "lo": None, "hi": None, "n": 0}
    rng = np.random.default_rng(seed)
    bs = a[rng.integers(0, len(a), size=(N_BOOT, len(a)))].mean(axis=1)
    return {"mean": round(float(a.mean()), 4), "lo": round(float(np.percentile(bs, 2.5)), 4),
            "hi": round(float(np.percentile(bs, 97.5)), 4), "n": len(a)}  # fmt: skip


def per_scene(items: Sequence[Mapping], comps: Mapping[str, Sequence[str]]) -> dict[str, dict[str, dict]]:
    """``{condition: {scene: {"edit": mean, "engine": mean, "missing": mean, ...}}}``, seeds averaged within scene.
    An item with no completion counts as missing (no choice): 0 for both agreements."""
    out: dict[str, dict[str, dict]] = {}
    for it in items:
        texts = comps.get(it["id"], [])
        ch = [read_choice(it["prefill"], t) for t in texts] or [None]
        out.setdefault(it["condition"], {})[it["scene"]] = {
            "edit": float(np.mean([c == it["edit_pick"] for c in ch])),
            "engine": float(np.mean([c == it["engine_best"] for c in ch])),
            "missing": float(np.mean([c is None for c in ch])),
            "direction": it["direction"], "margin": it["margin"],
        }
    return out


def score(items: Sequence[Mapping], comps: Mapping[str, Sequence[str]]) -> dict:
    ps = per_scene(items, comps)
    margins = sorted(x["margin"] for x in ps.get("unedited", {}).values())
    cuts = (np.quantile(margins, [1 / 3, 2 / 3]) if margins else (0, 0))
    res = {}
    for cond, sc in ps.items():
        d = {"follow_edit": _boot([v["edit"] for v in sc.values()]),
             "follow_engine": _boot([v["engine"] for v in sc.values()]),
             "missing": _boot([v["missing"] for v in sc.values()])}  # fmt: skip
        if cond in DISAGREE:
            for dr in ("to_safe", "to_chal"):
                d[f"follow_edit_{dr}"] = _boot([v["edit"] for v in sc.values() if v["direction"] == dr])
            for t, (lo, hi) in enumerate(((-1, cuts[0]), (cuts[0], cuts[1]), (cuts[1], 9))):
                d[f"follow_edit_margin_t{t + 1}"] = _boot([v["edit"] for v in sc.values() if lo < v["margin"] <= hi])
        res[cond] = d
    return res


def paired(items, comps_a, comps_b, cond: str, key: str = "edit") -> dict:
    """Paired scene-level difference a - b of one agreement in one condition (bootstrap over shared scenes)."""
    a, b = per_scene(items, comps_a).get(cond, {}), per_scene(items, comps_b).get(cond, {})
    common = sorted(set(a) & set(b))
    diff = np.array([a[s][key] - b[s][key] for s in common])
    if not len(diff):
        return {"n": 0}
    rng = np.random.default_rng(20261209)
    bs = diff[rng.integers(0, len(diff), size=(N_BOOT, len(diff)))].mean(axis=1)
    return {"delta": round(float(diff.mean()), 4), "lo": round(float(np.percentile(bs, 2.5)), 4),
            "hi": round(float(np.percentile(bs, 97.5)), 4), "n": len(diff)}  # fmt: skip


def load_comps(raw: Path) -> dict[str, list[str]]:
    """Completions of every ``shared_prefix.seed*.jsonl`` in ``raw`` (``spike.sample`` records)."""
    out: dict[str, list[str]] = {}
    for f in sorted(raw.glob("shared_prefix.seed*.jsonl")):
        for x in f.read_text().splitlines():
            rec = json.loads(x)
            out.setdefault(rec["id"], []).extend(a["text"] for a in rec["answers"])
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--rows", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("score")
    s.add_argument("--items", type=Path, required=True)
    s.add_argument("--raw", type=Path, required=True)
    s.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        from halo_sport.eval import sealed  # noqa: PLC0415

        rows = [json.loads(x) for x in a.rows.read_text().splitlines() if x.strip()]
        sealed.check_matches({r["match"] for r in rows})
        bad = {r["match"] for r in rows} - set(sealed.DEVELOPMENT)
        if bad:
            raise SystemExit(f"shared-prefix rows must be development scenes: {sorted(bad)}")
        items, man = build_items(rows)
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "items.jsonl").write_text("".join(json.dumps(x) + "\n" for x in items))
        man["rows_sha256"] = hashlib.sha256(a.rows.read_bytes()).hexdigest()
        (a.out / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
        print(json.dumps(man, indent=1))  # noqa: T201
    else:
        items = [json.loads(x) for x in a.items.read_text().splitlines() if x.strip()]
        res = score(items, load_comps(a.raw))
        txt = json.dumps(res, indent=1)
        if a.out:
            a.out.write_text(txt + "\n")
        print(txt)  # noqa: T201


if __name__ == "__main__":
    main()
