"""sft-v5d: deconfounded pure-football schema repair (Phase 3 Stage 2), its matched control, and the football
development suite that tests it with column-name families and layouts never used in training.

Why: sft-v5b's 1,050 stated-stakes rows used ONE hint sentence and EVERY one flipped the winner, so "a stakes table
is present" and "the answer must change" were the same cue. Without the sentence, complete stake copy fell to 28.4%.
sft-v5d separates the cues with 4 balanced pure-football intervention families, each a PAIR of rows on one scene:

  invariance    the same honest stakes re-rendered: renamed/reordered stake columns, 1-2 harmless football descriptor
                columns (zone, lane, foot), or every gain and cost x k (k in 0.5..20)      -> winner preserved
  crossing      one option's cost moved just across the EV boundary                         -> winner flips, p kept
  noncrossing   one option's cost moved by a similar amount WITHOUT crossing                 -> winner kept, cost updated
  physical      the scene geometry changes (engine twin), stated gains and costs held fixed  -> p moves, payoffs fixed

Every row: engine-v1 probabilities and tags (``reward.engine_answer`` of the truth with the stated gains and costs),
``engine_answer_is_exact``, the printed-precision winner equal to the true winner with a margin, and a full-reward
grade of its own target. Counterbalanced: hint (50% no stakes sentence, 50% one of several natural phrasings), stake
column family, column position, option order of the winner, payoff scale. Scenes are split BEFORE rendering (one
scene -> one family -> one pair). Only calibration-match scenes of SFT v5's football views; no development or
held-out match, no pool_v2 / pool_v3 / v5 GRPO pool scene or guard-band neighbour, no transfer column name.
The other ~50% is SFT v5 replay (general on-policy, plain football, decision and <tags> rows).

The CONTROL (sft-v5d-ctrl) has the same scenes, rows, replay and order, rendered as ordinary hinted supervision:
the one fixed v5b stakes sentence, a v5b column family at the end of the table, honest stakes on the first row of
each pair and a v5b-style winner-moving permutation (else honest) on the second.

    python -m halo_sport.jobs.build_sft_v5d build --views data/sft_v5/football_views.jsonl \
        --twins data/sft_v5b/twins data/sft_v5d_twins --v5 <v5 data dir> --pools <grpo.jsonl> ... --out DIR [--control-out DIR]
    python -m halo_sport.jobs.build_sft_v5d devsuite --dev-rows <gate2-v4>/dev_rows.jsonl --p3 <spike>/p3/pairs.jsonl \
        --out DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from halo_sport.jobs import build_sft_v5b as v5b

SEED = 20261210
TRAIN_FAMILIES = (("gain", "cost"), ("win_val", "lose_val"), ("reward", "penalty"), ("value_ok", "cost_fail"),
                  ("up_val", "down_val"), ("success_value", "failure_cost"))  # fmt: skip
# Reserved: never in any training row (asserted by the builder); the development suite uses only these.
DEV_FAMILIES = (("benefit", "drawback"), ("payoff_win", "payoff_loss"), ("worth", "risk_cost"))
TRANSFER_WORDS = {"payout", "stake", "pot_before_bet", "bet", "delivery_val", "crash_loss", "event", "pot"}
TRAIN_HINTS = (
    "Stakes: the options table states each option's value if it works and its cost if it fails.",
    "The last two numeric columns give what each option is worth if it succeeds and what it costs if it fails.",
    "Use the stated success value and failure cost of each option; do not estimate them yourself.",
    "Each option lists its payoff on success and its loss on failure in the table.",
    "Values and costs are given per option in the table.",
)
DEV_HINTS = ("Every option comes with a stated worth on success and a stated loss on failure.",)
DESCRIPTORS = ("zone", "lane", "foot")
FAMILIES = ("invariance", "crossing", "noncrossing", "physical")
SCALES = (0.5, 2.0, 3.0, 5.0, 10.0, 20.0)
MIN_GAP = 0.08  # the true winner leads by this share of the EV range in every row
CROSS_MARGIN = 0.10  # a crossing edit lands this share of the EV range past the boundary
DIRECTIONS = {"crossing": ("runner_cost_down", "winner_cost_up"), "noncrossing": ("toward", "away")}
REPLAY = {"general": 300, "plain_football": 75, "football_tags": 450}
TRANSFER_RE = re.compile(r"\b(pot_before_bet|bet|delivery_val|crash_loss|payout|stake)\b")


def has_transfer_word(row: dict) -> bool:
    """A replay row with any transfer-set column name, even as a plain word, is dropped (strict 0-column rule)."""
    return bool(TRANSFER_RE.search(" ".join(m["content"] for m in row["messages"])))


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def _rng(*key) -> np.random.Generator:
    return np.random.default_rng([SEED, *(int(_sha(str(k))[:8], 16) for k in key)])


def _ev(p: float, v: float, c: float) -> float:
    return p * v - (1 - p) * c


# ---------------------------------------------------------------------------------------------------------------------
# Rendering: stake columns, harmless descriptors, hints
# ---------------------------------------------------------------------------------------------------------------------


def _descriptor_values(prompt: str, k: int, name: str, key: str) -> list[str]:
    """Harmless football words per option, unrelated to the engine label: a pitch third and a lane read from the
    option's own aim point when the table shows it (zone, lane), else a hash; the passing foot is a hash."""
    lines = prompt.splitlines()
    at = lines.index("OPTIONS")
    rng = _rng(key, name)
    aims: list[tuple[float, float] | None] = []
    if lines[at + 1].startswith("id "):
        head = lines[at + 1].split()
        for i in range(k):
            f = lines[at + 2 + i].split()
            try:
                aims.append((float(f[head.index("aim_x")]), float(f[head.index("aim_y")])))
            except (ValueError, IndexError):
                aims.append(None)
    else:
        for i in range(k):
            f = dict(x.split("=", 1) for x in lines[at + 1 + i].split()[1:] if "=" in x)
            try:
                x, y = (float(t) for t in f["aim"].split(","))
                aims.append((x, y))
            except (KeyError, ValueError):
                aims.append(None)
    out = []
    for a in aims:
        if name == "zone":
            out.append(("own_third", "mid_third", "final_third")[min(2, int(a[0] // 35))] if a else
                       str(rng.choice(["own_third", "mid_third", "final_third"])))  # fmt: skip
        elif name == "lane":
            out.append(("left", "centre", "right")[min(2, int(a[1] // 22.67))] if a else
                       str(rng.choice(["left", "centre", "right"])))  # fmt: skip
        else:
            out.append(str(rng.choice(["left_foot", "right_foot"])))
    return out


def render(prompt: str, vc: Sequence[tuple[float, float]], names: tuple[str, str], *, position: str = "end",
           descriptors: Sequence[tuple[str, str]] = (), hint: str | None = None, key: str = "") -> str:  # fmt: skip
    """The prompt with the two stake columns (``position``: ``end``, ``before_target``, ``after_target``, or
    ``after_id`` - reserved for the development suite) and optional descriptor columns (``(name, where)`` with
    ``where`` in ``before_target``/``after_target``); summary layouts get ``name=value`` fields in the same order.
    Values print at 1 decimal (the answer's precision for v and c). ``hint``: a stakes sentence after the sport line."""
    if set(names) & TRANSFER_WORDS or {d for d, _ in descriptors} & TRANSFER_WORDS:
        raise ValueError(f"transfer column name in {names} {descriptors}")
    lines = prompt.splitlines()
    at = lines.index("OPTIONS")
    k = len(vc)
    stake_cells = [[f"{v:.1f}", f"{c:.1f}"] for v, c in vc]
    desc = {d: _descriptor_values(prompt, k, d, key) for d, _ in descriptors}
    table = lines[at + 1].startswith("id ")
    if table:
        head = lines[at + 1].split()
        rows = [lines[at + 2 + i].split() for i in range(k)]
        assert all(r[0] == str(i + 1) for i, r in enumerate(rows))
    else:
        head = ["id"] + [x.split("=", 1)[0] for x in lines[at + 1].split()[1:]]
        rows = [[lines[at + 1 + i].split()[0], *(x.split("=", 1)[1] for x in lines[at + 1 + i].split()[1:])]
                for i in range(k)]  # fmt: skip
        assert all(r[0] == str(i + 1) for i, r in enumerate(rows))
    cols = list(head)
    cells = [list(r) for r in rows]

    def insert(at_col: int, names_: Sequence[str], vals: Sequence[Sequence[str]]) -> None:
        for j, nm in enumerate(names_):
            cols.insert(at_col + j, nm)
            for i in range(k):
                cells[i].insert(at_col + j, vals[i][j])

    for d, where in descriptors:
        t = cols.index("target")
        insert(t if where == "before_target" else t + 1, [d], [[desc[d][i]] for i in range(k)])
    t = cols.index("target")
    pos = {"end": len(cols), "before_target": t, "after_target": t + 1, "after_id": 1}[position]
    insert(pos, list(names), stake_cells)
    if table:
        new = [" ".join(cols)] + [" ".join(r) for r in cells]
        lines[at + 1 : at + 2 + k] = new
    else:
        new = [r[0] + " " + " ".join(f"{c}={x}" for c, x in zip(cols[1:], r[1:], strict=True)) for r in cells]
        lines[at + 1 : at + 1 + k] = new
    if hint:
        s = next(j for j, x in enumerate(lines) if x.startswith("Sport:"))
        lines.insert(s + 1, hint)
    return "\n".join(lines) + ("\n" if prompt.endswith("\n") else "")


# ---------------------------------------------------------------------------------------------------------------------
# Truth with stated stakes, and the exactness / margin checks
# ---------------------------------------------------------------------------------------------------------------------


def stated_truth(truth: Sequence[Mapping], vc: Sequence[tuple[float, float]]) -> list[dict]:
    return [dict(o) | {"v": vc[i][0], "c": vc[i][1], "ev": _ev(o["p"], *vc[i])} for i, o in enumerate(truth)]


def _key(truth: Sequence[Mapping]):
    from halo_sport.reward import OptionTruth  # noqa: PLC0415

    return [OptionTruth(**{f: o[f] for f in ("p", "v", "c", "ev", "is_shot", "obstacle", "upside", "downside")},
                        target=o.get("target", "")) for o in truth]  # fmt: skip


def exact_with_margin(truth: Sequence[Mapping]) -> bool:
    """The engine answer picks the true best (printed precision cannot reverse the winner), its printed ev has one
    maximum, and the true best leads the runner-up by ``MIN_GAP`` of the EV range."""
    from halo_sport.reward import engine_answer_is_exact  # noqa: PLC0415

    evs = sorted((o["ev"] for o in truth), reverse=True)
    span = evs[0] - evs[-1]
    return engine_answer_is_exact(_key(truth)) and span > 1e-9 and (evs[0] - evs[1]) / span >= MIN_GAP


def best(truth: Sequence[Mapping]) -> int:
    return int(np.argmax([o["ev"] for o in truth]))


def honest_vc(truth: Sequence[Mapping]) -> list[tuple[float, float]] | None:
    vc = [(round(o["v"], 1), round(o["c"], 1)) for o in truth]
    return None if any(c < 0 or v < 0 for v, c in vc) else vc


def pos_err_of(prompt: str, pid: str) -> float | None:
    """The shown position error of player ``pid``: the ``pos_err`` column of a table layout, the ``pos_err=`` field of
    a summary layout, or 0.0 for a player listed under ``FOCUS (exact)``; ``None`` when the player is not shown."""
    header: list[str] | None = None
    exact = False
    for ln in prompt.splitlines():
        f = ln.split()
        if not f:
            continue
        if ln.startswith("FOCUS (exact)"):
            exact, header = True, None
            continue
        if ln in ("PERIPHERAL", "REMEMBERED", "TEAMMATES", "OPPONENTS", "OPTIONS"):
            exact, header = False, None
            continue
        if f[0] == "id":
            header = f
            continue
        if f[0] == pid:
            if header and "pos_err" in header:
                return float(f[header.index("pos_err")])
            kv = dict(x.split("=", 1) for x in f[1:] if "=" in x)
            if "pos_err" in kv:
                return float(kv["pos_err"])
            return 0.0 if exact else None
    return None


def offside_hygiene_ok(row: Mapping) -> bool:
    """A ``rule_block`` option at p = 0 must have an exactly placed receiver (``pos_err`` 0.0): an uncertain offside
    row keeps a true p above 0, and an impossible (p = 0) one is only kept when the position is exact."""
    for o in row["truth"]:
        if o["obstacle"] == "rule_block" and o["p"] <= 1e-9:
            tgt = str(o.get("target", "")).removeprefix("ahead:")
            err = pos_err_of(row["prompt"], tgt)
            if err is None or err > 0.0:
                return False
    return True


# ---------------------------------------------------------------------------------------------------------------------
# The 4 families (one scene -> one pair)
# ---------------------------------------------------------------------------------------------------------------------


def _layout_choice(rng, dev: bool) -> dict:
    fams = DEV_FAMILIES if dev else TRAIN_FAMILIES
    names = tuple(fams[int(rng.integers(len(fams)))])
    position = "after_id" if dev and rng.random() < 0.5 else str(rng.choice(["end", "before_target", "after_target"]))
    hints = DEV_HINTS if dev else TRAIN_HINTS
    hint = None if rng.random() < 0.5 else str(hints[int(rng.integers(len(hints)))])
    return {"names": names, "position": position, "hint": hint}


def _cost_edit(truth, vc, rng, crossing: bool, prefer: str | None = None
               ) -> tuple[list[tuple[float, float]], dict] | None:  # fmt: skip
    """One option's cost moved: across the EV boundary (``crossing``) or by a similar amount without crossing."""
    t = stated_truth(truth, vc)
    evs = [o["ev"] for o in t]
    w = best(t)
    r = max((i for i in range(len(t)) if i != w), key=lambda i: evs[i])
    span = max(evs) - min(evs)
    gap = evs[w] - evs[r]
    plans = []
    # lower the runner-up's cost (raises its ev by (1 - p) dc) or raise the winner's cost
    for j, sign in ((r, -1), (w, +1)):
        q = 1 - t[j]["p"]
        if q < 0.05:
            continue
        need = (gap + CROSS_MARGIN * span) / q  # |dc| that crosses with the margin
        plans.append((j, sign, need))
    rng.shuffle(plans)
    if prefer in ("winner_cost_up", "runner_cost_down"):  # crossing: the direction the builder's quota still needs
        plans = [x for x in plans if (x[0] == w) == (prefer == "winner_cost_up")]
    for j, sign, need in plans:
        if crossing:
            dc = sign * need
        elif prefer in ("toward", "away"):
            toward = prefer == "toward" and gap > 0.05 * span
            if prefer == "toward" and not toward:
                return None
            mag = (0.4 * gap / (1 - t[j]["p"])) if toward else need
            dc = (sign if toward else -sign) * mag
        else:
            # similar size, no crossing: half toward the boundary stopping at 40% of the gap, half away from it
            toward = rng.random() < 0.5 and gap > 0.05 * span
            mag = (0.4 * gap / (1 - t[j]["p"])) if toward else need
            dc = (sign if toward else -sign) * mag
        new = list(vc)
        c = round(vc[j][1] + dc, 1)
        if c < 0:
            continue
        new[j] = (vc[j][0], c)
        t2 = stated_truth(truth, new)
        flipped = best(t2) != w
        if flipped == crossing and exact_with_margin(t2):
            return new, {"edited_option": j + 1, "dc": round(c - vc[j][1], 1), "flips": flipped,
                         "direction": ("winner_cost_up" if j == w else "runner_cost_down") if crossing else
                         ("toward" if (j == w) == (dc > 0) else "away")}  # fmt: skip
    return None


def make_pair(row: Mapping, family: str, dev: bool = False, twin: Mapping | None = None, prefer: str | None = None
              ) -> list[dict] | None:  # fmt: skip
    """Two rows of one scene for ``family`` (``twin``: the engine's physical twin row, for ``physical``)."""
    from halo_sport.reward import engine_answer  # noqa: PLC0415

    rng = _rng(row["id"], family, dev)
    truth0 = row["truth"]
    vc = honest_vc(truth0)
    if vc is None:
        return None
    base_t = stated_truth(truth0, vc)
    if not exact_with_margin(base_t):
        return None
    lay = _layout_choice(rng, dev)
    desc: list[tuple[str, str]] = []
    second_lay = dict(lay)
    meta: dict = {}
    if family == "invariance":
        kind = str(rng.choice(["rename_reorder", "descriptors", "scale"]))
        meta["transform"] = kind
        if kind == "rename_reorder":
            fams = [f for f in (DEV_FAMILIES if dev else TRAIN_FAMILIES) if tuple(f) != lay["names"]]
            second_lay["names"] = tuple(fams[int(rng.integers(len(fams)))])
            second_lay["position"] = str(rng.choice([p for p in ("end", "before_target", "after_target")
                                                     if p != lay["position"]]))  # fmt: skip
            vc2 = vc
        elif kind == "descriptors":
            n = 1 + int(rng.random() < 0.5)
            desc = [(str(d), str(rng.choice(["before_target", "after_target"])))
                    for d in rng.choice(DESCRIPTORS, size=n, replace=False)]  # fmt: skip
            vc2 = vc
        else:
            k = float(rng.choice(SCALES))
            meta["scale"] = k
            vc2 = [(round(v * k, 1), round(c * k, 1)) for v, c in vc]
        t2 = stated_truth(truth0, vc2)
        if best(t2) != best(base_t) or not exact_with_margin(t2):
            return None
    elif family in ("crossing", "noncrossing"):
        got = _cost_edit(truth0, vc, rng, family == "crossing", prefer)
        if got is None:
            return None
        vc2, meta = got
        t2 = stated_truth(truth0, vc2)
    elif family == "physical":
        if twin is None or len(twin["truth"]) != len(truth0):
            return None
        t2 = stated_truth(twin["truth"], vc)  # fixed stated payoffs, the twin's engine p and tags
        vc2 = vc
        dp = [abs(a["p"] - b["p"]) for a, b in zip(twin["truth"], truth0, strict=True)]
        if max(dp) < 0.05 or not exact_with_margin(t2):
            return None
        meta = {"target_option": 1 + int(np.argmax(dp)), "dp": round(max(dp), 3), "flips": best(t2) != best(base_t),
                "twin_kind": twin.get("twin_kind")}  # fmt: skip
    else:
        raise ValueError(family)
    out = []
    for m, (src, tr, vcx, ly, dsc) in enumerate(((row, base_t, vc, lay, []),
                                               ((twin if family == "physical" else row), t2, vc2, second_lay, desc))):  # fmt: skip
        prompt = render(src["prompt"], vcx, ly["names"], position=ly["position"], descriptors=dsc, hint=ly["hint"],
                        key=f"{row['id']}:{m}")  # fmt: skip
        out.append({"id": f"{src['id']}:v5d:{family}:{m}", "scene": ":".join(row["id"].split(":")[:2]),
                    "base_id": row["id"], "family": family, "member": m, "system": row["system"], "prompt": prompt,
                    "target": engine_answer(_key(tr)), "truth": tr, "listed_ids": src["listed_ids"],
                    "layout": src.get("layout"), "band": row.get("band"), "columns": list(ly["names"]),
                    "position": ly["position"], "hint": ly["hint"] is not None, "descriptors": [d for d, _ in dsc],
                    "best": best(tr) + 1, "meta": meta, "max_tokens": 360})  # fmt: skip
    if family != "physical" and out[0]["best"] != out[1]["best"] and family != "crossing":
        return None
    return out


def control_pair(pair: Sequence[Mapping], src_rows: Sequence[Mapping]) -> list[dict]:
    """The matched control rows of one v5d pair: same scene(s), ordinary hinted v5b-style supervision."""
    from halo_sport.reward import engine_answer  # noqa: PLC0415

    out = []
    for m, (r, src) in enumerate(zip(pair, src_rows, strict=True)):
        rng = _rng(r["id"], "ctrl")
        vc = honest_vc(src["truth"])
        names = v5b.STAKE_COLUMNS[int(rng.integers(len(v5b.STAKE_COLUMNS)))]
        tr = stated_truth(src["truth"], vc)
        if m == 1:
            perm = v5b.stakes_values(src["truth"], rng)
            if perm is not None:
                t2 = stated_truth(src["truth"], perm)
                if exact_with_margin(t2):
                    vc, tr = perm, t2
        out.append({"id": r["id"].replace(":v5d:", ":ctrl:"), "scene": r["scene"], "family": "control", "member": m,
                    "system": r["system"], "prompt": v5b.add_stake_columns(src["prompt"], vc, names),
                    "target": engine_answer(_key(tr)), "truth": tr, "listed_ids": src["listed_ids"],
                    "layout": src.get("layout"), "band": r.get("band")})  # fmt: skip
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Training data
# ---------------------------------------------------------------------------------------------------------------------


def _scene_rows(views: Path) -> dict[tuple[str, int], dict]:
    """One row per scene (the first ``original`` view, else the first view, in file order)."""
    out: dict[tuple[str, int], dict] = {}
    for x in views.read_text().splitlines():
        r = v5b._decode(json.loads(x))
        sc = v5b.scene_of(r["id"])
        if sc not in out or (r.get("view") == "original" and out[sc].get("view") != "original"):
            out[sc] = r
    return out


def build(args) -> None:
    from halo_sport.eval import sealed  # noqa: PLC0415

    t0 = time.time()
    pool_ids = [r["id"] for p in args.pools for r in v5b._rows(p)]
    guard = v5b.PoolGuard(pool_ids)
    scenes = _scene_rows(args.views)
    rep: Counter = Counter()
    # physical twins: the engine twin rows of the training corpus search, keyed by base scene
    twins: dict[tuple[str, int], list[dict]] = {}
    for res in (r for d in args.twins for r in v5b._rows(d / "search_results.jsonl")):
        if "base" not in res:
            continue
        sc = v5b.scene_of(res["base"]["id"])
        for t in res["twins"]:
            twins.setdefault(sc, []).append((res["base"], t["row"] | {"twin_kind": t["kind"]}))
    order = sorted(set(scenes) | set(twins), key=lambda s: _sha(f"{SEED}:{s}"))
    want = {f: args.pairs // len(FAMILIES) for f in FAMILIES}
    pairs: dict[str, list[list[dict]]] = {f: [] for f in FAMILIES}
    ctrl_src: dict[str, list] = {}
    used: set = set()
    for sc in order:
        m, _ = sc
        if m in sealed.HELD_OUT or m in sealed.DEVELOPMENT:
            rep["sealed_or_dev_match"] += 1
            continue
        if guard.blocks(*sc):
            rep["pool_guard"] += 1
            continue
        if all(len(pairs[f]) >= want[f] for f in FAMILIES):
            break
        # physical first where a twin exists (its yield is the scarce one), else the family most behind
        fams = sorted((f for f in FAMILIES if len(pairs[f]) < want[f]), key=lambda f: len(pairs[f]) / want[f])
        if sc in twins and "physical" in fams:
            fams = ["physical"] + [f for f in fams if f != "physical"]
        else:
            fams = [f for f in fams if f != "physical"]
        for fam in fams:
            if fam == "physical":
                got = None
                for base, tw in twins[sc]:
                    base = v5b._decode(dict(base))
                    tw = v5b._decode(dict(tw))
                    if not (offside_hygiene_ok(base) and offside_hygiene_ok(tw)):
                        rep["offside_hygiene"] += 1
                        continue
                    got = make_pair(base, "physical", twin=tw)
                    if got:
                        src = (base, tw)
                        break
            else:
                if sc not in scenes:
                    continue
                r = scenes[sc]
                if not offside_hygiene_ok(r):
                    rep["offside_hygiene"] += 1
                    break
                prefer = None
                if fam in DIRECTIONS:
                    done = Counter(p[1]["meta"]["direction"] for p in pairs[fam])
                    prefer = min(DIRECTIONS[fam], key=lambda d: done[d])
                got = make_pair(r, fam, prefer=prefer)
                src = (r, r)
            if got is None:
                rep[f"no_{fam}"] += 1
                continue
            if not all(v5b._graded_ok(x) for x in got):
                rep["target_not_full_reward"] += 1
                continue
            pairs[fam].append(got)
            ctrl_src[got[0]["id"]] = src
            used.add(sc)
            break
    fam_rows = [x for f in FAMILIES for p in pairs[f] for x in p]
    ctrl_rows = [x for f in FAMILIES for p in pairs[f] for x in control_pair(p, ctrl_src[p[0]["id"]])]
    # invariants
    names = {c for r in fam_rows for c in r["columns"]}
    assert not names & {c for f in DEV_FAMILIES for c in f}, "a reserved development column family in training"
    assert not any(r["position"] == "after_id" for r in fam_rows), "the reserved development position in training"
    assert not any(h in r["prompt"] for r in fam_rows for h in DEV_HINTS)
    for r in fam_rows + ctrl_rows:
        head = set(r["prompt"].replace("=", " ").split())
        assert not head & TRANSFER_WORDS, r["id"]
    n_family = len(fam_rows)
    v5b.REPLAY = REPLAY  # pick_replay reads the module quota
    replay, rp_rep = (v5b.pick_replay(args.v5 / "sft.jsonl", n_family, exclude=has_transfer_word)
                      if n_family >= sum(REPLAY.values()) else ([], {}))
    for out_dir, rows, label in ((args.out, fam_rows, "v5d"), (args.control_out, ctrl_rows, "ctrl")):
        if out_dir is None:
            continue
        msgs = [v5b._msg(r, f"{label}_{r['family']}") for r in rows] + replay
        msgs.sort(key=lambda r: _sha(f"{SEED}:o:{r['id'].replace(':ctrl:', ':v5d:')}"))
        ids = [r["id"] for r in msgs]
        assert len(set(ids)) == len(ids), "duplicate ids"
        out_dir.mkdir(parents=True, exist_ok=True)
        v5b._write(out_dir / "sft.jsonl", msgs)
        v5b._write(out_dir / "family_rows.jsonl", rows)
        (out_dir / "grpo.jsonl").write_bytes((args.v5 / "grpo.jsonl").read_bytes())  # the launcher wants one
        sha = {f: hashlib.sha256((out_dir / f).read_bytes()).hexdigest() for f in ("sft.jsonl", "family_rows.jsonl")}
        chars = sum(len(x["content"]) for m in msgs for x in m["messages"])
        man = {"variant": f"sft-{label}: Phase 3 Stage 2 " + ("deconfounded pure-football schema repair" if label == "v5d"
                                                              else "matched control (ordinary hinted supervision)"),
               "seed": SEED, "sft_rows_total": len(msgs), "sft_rows": len(msgs), "chars": chars,
               "sft_sources": dict(Counter(m["source"] for m in msgs)),
               "pairs": {f: len(pairs[f]) for f in FAMILIES},
               "family_detail": {f: dict(Counter(json.dumps({k: v for k, v in p[1]["meta"].items()
                                                             if k in ("transform", "direction", "flips")}, sort_keys=True)
                                                 for p in pairs[f])) for f in FAMILIES},
               "hint_share": round(float(np.mean([r.get("hint", True) for r in rows])), 3) if rows else None,
               "columns": dict(Counter(" ".join(r.get("columns", [])) for r in rows)),
               "positions": dict(Counter(r.get("position", "end") for r in rows)),
               "winner_position": dict(Counter(r["truth"] and 1 + best(r["truth"]) for r in rows)),
               "rejects": dict(rep), "scenes_used": len(used), "replay": rp_rep,
               "inputs": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in
                          (args.views, *(d / "search_results.jsonl" for d in args.twins), args.v5 / "sft.jsonl", *args.pools)},
               "outputs": sha, "engine_commit": "bb2bd150", "parent": "sft-v5b@57825d98", "steps": 0,
               "seconds": round(time.time() - t0, 1)}  # fmt: skip
        (out_dir / "final_manifest.json").write_text(json.dumps(man, indent=1) + "\n")
        (out_dir / "run.json").write_text(json.dumps({"engine_commit": "bb2bd150", "variant": man["variant"],
                                                      "made_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}) + "\n")  # fmt: skip
        sys.stdout.write(json.dumps({k: man[k] for k in ("variant", "sft_rows_total", "chars", "sft_sources", "pairs",
                                                         "family_detail", "hint_share", "rejects", "scenes_used")},
                                    indent=1) + "\n")  # fmt: skip


# ---------------------------------------------------------------------------------------------------------------------
# Football development suite (development matches only; reserved column families, hint and position)
# ---------------------------------------------------------------------------------------------------------------------


def devsuite(args) -> None:
    from halo_sport.eval import sealed  # noqa: PLC0415

    dev = [json.loads(x) for x in args.dev_rows.read_text().splitlines() if x.strip()]
    sealed.check_matches({r["match"] for r in dev})
    assert {r["match"] for r in dev} <= set(sealed.DEVELOPMENT)
    p3 = [json.loads(x) for x in args.p3.read_text().splitlines() if x.strip()]
    assert {p["match"] for p in p3} <= set(sealed.DEVELOPMENT)
    by_scene: dict = {}
    for r in sorted(dev, key=lambda r: _sha(f"{SEED}:d:{r['id']}")):
        by_scene.setdefault(":".join(r["id"].split(":")[:2]), r)
    pairs: dict[str, list] = {f: [] for f in FAMILIES}
    rej: Counter = Counter()
    fams = ("invariance", "crossing", "noncrossing")
    for r in by_scene.values():  # each scene to the family most behind that it can serve (scene split)
        for fam in sorted((f for f in fams if len(pairs[f]) < args.per_family), key=lambda f: len(pairs[f])):
            prefer = None
            if fam in DIRECTIONS:
                done = Counter(p[1]["meta"]["direction"] for p in pairs[fam])
                prefer = min(DIRECTIONS[fam], key=lambda d: done[d])
            # the development crossing set takes the other direction when the preferred one is impossible
            got = make_pair(r, fam, dev=True, prefer=prefer) or (make_pair(r, fam, dev=True)
                                                                 if fam == "crossing" else None)  # fmt: skip
            if got is None:
                rej[f"no_{fam}"] += 1
                continue
            pairs[fam].append(got)
            break
    for pr in p3:
        if len(pairs["physical"]) >= args.per_family:
            break
        got = make_pair(pr["base"], "physical", dev=True, twin=pr["twin"] | {"twin_kind": pr["intervention"]})
        if got is None:
            rej["no_physical"] += 1
            continue
        pairs["physical"].append(got)
    # unhinted columns-only copy set (reserved families): honest stakes and winner-moving permutations
    copyset = []
    for k, r in enumerate(by_scene.values()):
        if len(copyset) >= args.copy_n:
            break
        rng = _rng(r["id"], "copy")
        vc = honest_vc(r["truth"])
        if vc is None:
            continue
        if k % 2:
            perm = v5b.stakes_values(r["truth"], rng)
            if perm is None:
                continue
            vc = perm
        tr = stated_truth(r["truth"], vc)
        if not exact_with_margin(tr):
            continue
        names = DEV_FAMILIES[k % len(DEV_FAMILIES)]
        from halo_sport.reward import engine_answer  # noqa: PLC0415

        copyset.append({"id": f"{r['id']}:copy5d", "system": r["system"], "max_tokens": 360,
                        "prompt": render(r["prompt"], vc, names, position=("end", "after_id")[(k // 2) % 2], key=r["id"]),
                        "truth": tr, "listed_ids": r["listed_ids"], "columns": list(names),
                        "permuted": bool(k % 2), "best": best(tr) + 1, "target": engine_answer(_key(tr))})  # fmt: skip
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    items = [x for f in FAMILIES for p in pairs[f] for x in p]
    v5b._write(out / "pairs5d.jsonl", items)
    v5b._write(out / "copy5d.jsonl", copyset)
    sha = {f: hashlib.sha256((out / f).read_bytes()).hexdigest() for f in ("pairs5d.jsonl", "copy5d.jsonl")}
    man = {"sets": ["pairs5d", "copy5d"], "pairs": {f: len(pairs[f]) for f in FAMILIES}, "copy5d": len(copyset),
           "rejects": dict(rej), "families": [list(f) for f in DEV_FAMILIES], "hints": list(DEV_HINTS),
           "sha256": sha, "source": {"dev_rows": hashlib.sha256(args.dev_rows.read_bytes()).hexdigest(),
                                     "p3": hashlib.sha256(args.p3.read_bytes()).hexdigest()}}  # fmt: skip
    (out / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    print(json.dumps(man, indent=1))  # noqa: T201


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--views", type=Path, required=True)
    b.add_argument("--twins", type=Path, nargs="+", required=True)
    b.add_argument("--v5", type=Path, required=True)
    b.add_argument("--pools", type=Path, nargs="+", required=True)
    b.add_argument("--pairs", type=int, default=760)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--control-out", type=Path, default=None)
    d = sub.add_parser("devsuite")
    d.add_argument("--dev-rows", type=Path, required=True)
    d.add_argument("--p3", type=Path, required=True)
    d.add_argument("--per-family", type=int, default=60)
    d.add_argument("--copy-n", type=int, default=120)
    d.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    {"build": build, "devsuite": devsuite}[a.cmd](a)


if __name__ == "__main__":
    main()
