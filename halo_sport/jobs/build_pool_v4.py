"""GRPO pool v4 for RL v3 on the repaired SFT parent sft-v5d (phase 4 Step 4 "Pool"): candidates, their prefilter
input, the pool validation split, and the selection by measured reward spread with the per-part variance shares.

Source: kept calibration-match corpus rows (``corpus-bb2bd150`` shards, engine-v1) of scenes that no earlier set used:
no SFT v5 / v5b / v5d / v5e row or family scene, no pool_v2 / pool_v3 / v5 GRPO pool scene or guard-band neighbour,
no development-suite scene, no development or held-out match. Rows are re-rendered to the current target contract
(``rerender_targets.rerender``). Physical twins come from the existing engine twin searches (v5b, v5d, v5e) on base
scenes that the same filters leave free (a searched scene that no set trained on is unused).

Types (one scene -> one type -> one row or one pair):

  plain       no stated stakes; band mix 20/50/30 (easy/medium/hard, as pool v3), half traps per band
  stakes      pairs on one scene with stated stakes (``build_sft_v5d`` / ``build_sft_v5e`` renderers):
                crossing     one cost moved across the EV boundary (winner flips)
                noncrossing  one cost moved by a similar amount without crossing (winner kept)
                physical     an engine twin, stated gains and costs held fixed (p moves)
                permuted     honest stakes and permuted stakes (winner moves)
              half the pairs carry a training hint sentence, half none (unhinted "columns-only"); training column
              families only; training positions only (never ``after_id`` or ``before_dist``, never a reserved slot)

Split: scenes are grouped into clusters (same match and period, chained within ``GUARD_S`` seconds), and a hash of
the cluster puts ``VAL_SHARE`` of them in the pool VALIDATION split, which never trains. Both members of a pair share
the scene, so they share the split.

    python -m halo_sport.jobs.build_pool_v4 candidates --corpus data/corpus/corpus-bb2bd150 \
        --twins data/sft_v5b/twins data/sft_v5d_twins data/sft_v5e_twins --sft <final>/*/sft.jsonl ... \
        --family-rows <v5d>/family_rows.jsonl [<v5e>/family_rows.jsonl] --pools <grpo/candidates.jsonl> ... \
        --suites data/phase3/stage2/devsuite/pairs5d.jsonl ... --out data/pool_v4
    (GPU: sft-v5d answers data/pool_v4/prefilter/prefilter.jsonl 8 times, T 0.8, top-p 0.95, 360 tokens, seed 42:
     spike.py run --plan prefilter:8:42:0.8)
    python -m halo_sport.jobs.build_pool_v4 select --dir data/pool_v4 --answers <raw>/prefilter.seed42.jsonl
    python -m halo_sport.jobs.build_pool_v4 leakcheck --dir data/pool_v4 --sft ... --family-rows ... (any time)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np

from halo_sport.jobs import build_pool_v2 as v2
from halo_sport.jobs import build_sft_v5b as v5b
from halo_sport.jobs import build_sft_v5d as v5d
from halo_sport.jobs import build_sft_v5e as v5e

SEED = 20261212
CAP = 360
FAMILIES = ("crossing", "noncrossing", "physical", "permuted")
POSITIONS = v5e.TRAIN_POSITIONS  # end, before_target, after_target, between_aim
BANDS = {"easy": 0.20, "medium": 0.50, "hard": 0.30}  # pool v3 band mix (plain rows)
STAKES_SHARE = 0.50
VAL_SHARE = 0.15
# Candidate counts (about 2x the final pool): pairs per stakes family and plain rows per (band, kind).
CAND_PAIRS = {"crossing": 250, "noncrossing": 250, "physical": 250, "permuted": 250}
CAND_PLAIN = 900  # safe plain candidates (band mix); every free trap scene is a candidate too
MIN_VALID = 6  # of 8 answers: a group's part SDs need at least this many valid answers
SPREAD = 0.05  # a group is useful when the SD of r_choice over its valid answers is at least this
PARTS = ("r_choice", "r_p", "r_vc", "r_why", "r_arith", "r_audit")
WEIGHT_NAMES = ("choice", "p", "vc", "why", "arith", "audit")  # env.reward_weights names, same order as PARTS
PRD_WEIGHTS = (0.45, 0.20, 0.13, 0.10, 0.08, 0.04)
TRANSFER_RE = re.compile(r"\b(pot_before_bet|bet|delivery_val|crash_loss|payout|stake)\b")
_sha, _rows, _write = v2._sha, v2._rows, v2._write  # noqa: SLF001


def _file_sha(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def scene_of(row_id: str) -> tuple[str, int]:
    return v2.scene_of(row_id)


def scene_key(row_id: str) -> str:
    m, f = scene_of(row_id)
    return f"{m}:{f}"


# ---------------------------------------------------------------------------------------------------------------------
# Variance shares of the reward parts inside groups, and the part scales that make each share near its weight
# ---------------------------------------------------------------------------------------------------------------------


def group_parts(item: Mapping, answers: Sequence[Mapping]) -> tuple[np.ndarray, int, int]:
    """The (valid answers x 6) part matrix of one group (``reward.score`` through ``evaluate.grade``; a ``length``
    finish is a cut answer), its valid count and its answer count."""
    from halo_sport import evaluate as core  # noqa: PLC0415

    rows = []
    for a in answers:
        g = core.grade(item, a["text"], a.get("finish_reason"))
        if g["valid"]:
            rows.append([float(g[p]) for p in PARTS])
    return np.asarray(rows, dtype=float).reshape(-1, len(PARTS)), len(rows), len(answers)


def _cov(x: np.ndarray) -> np.ndarray:
    """Population covariance (ddof 0, as the GRPO group statistics) of the columns of ``x``."""
    c = x - x.mean(axis=0, keepdims=True)
    return c.T @ c / len(x)


def mean_cov(groups: Sequence[np.ndarray]) -> np.ndarray:
    """Mean over groups of the within-group covariance matrix of the parts (unweighted parts)."""
    if not groups:
        return np.full((len(PARTS), len(PARTS)), np.nan)
    return np.mean([_cov(g) for g in groups], axis=0)


def variance_shares(groups: Sequence[np.ndarray], weights: Sequence[float], cov: bool = False) -> np.ndarray:
    """Within-group variance share of each part under ``weights``.

    ``cov=False``: share_k = mean_g Var(w_k r_k) / sum_j mean_g Var(w_j r_j) (covariances ignored; sums to 1).
    ``cov=True``:  share_k = mean_g Cov(w_k r_k, R) / mean_g Var(R), R = sum_j w_j r_j (the exact decomposition of
    the mean within-group reward variance; sums to 1, a share can be negative)."""
    w = np.asarray(weights, dtype=float)
    c = mean_cov(groups)
    wc = w[:, None] * c * w[None, :]
    if cov:
        tot = wc.sum()
        return wc.sum(axis=1) / tot if tot > 0 else np.full(len(w), np.nan)
    d = np.diag(wc)
    return d / d.sum() if d.sum() > 0 else np.full(len(w), np.nan)


def solve_scales(groups: Sequence[np.ndarray], weights: Sequence[float] = PRD_WEIGHTS,
                 target: Sequence[float] | None = None, cov: bool = False, anchor: int = 0,
                 bounds: tuple[float, float] = (0.05, 50.0), iters: int = 2000, tol: float = 1e-10
                 ) -> tuple[np.ndarray, dict]:  # fmt: skip
    """Part scales ``s`` (multipliers on each part, effective weight ``w_k s_k``) so that the realized within-group
    variance share of each part equals its target (default: the weights, normalized to sum 1); ``s[anchor] = 1``.

    Without covariances the solution is closed form: (w_k s_k)^2 V_k proportional to t_k, so s_k = c sqrt(t_k / V_k)
    / w_k. With covariances, a damped multiplicative fixed point from that start (s_k *= (t_k / share_k)^0.5 while
    the share is positive). Scales are clipped to ``bounds``; a part with no within-group variance keeps scale 1, is
    reported, and the other targets are renormalized to sum 1. Returns ``(s, info)`` with the realized shares and the largest share error."""
    w = np.asarray(weights, dtype=float)
    t = np.asarray(target if target is not None else w, dtype=float)
    t = t / t.sum()
    c = mean_cov(groups)
    v = np.diag(c).copy()
    v[v < 1e-12] = 0.0  # a part constant inside every group (round-off only)
    dead = [PARTS[k] for k in range(len(w)) if not (v[k] > 0 and w[k] > 0)]
    live = (w > 0) & (v > 0)
    if live.any():  # a part without within-group variance cannot take a share: the live targets share the total
        t = np.where(live, t, 0.0)
        t = t / t.sum()
    s = np.ones(len(w))
    s[live] = np.sqrt(t[live] / v[live]) / w[live]
    if live[anchor]:
        s[live] = s[live] / s[anchor]
    s = np.clip(s, *bounds)  # a dead part keeps scale 1: scaling it changes no advantage
    it = 0
    if cov:
        for it in range(1, iters + 1):  # noqa: B007
            sh = variance_shares(groups, w * s, cov=True)
            ratio = np.where((sh > 1e-12) & (t > 0), t / np.maximum(sh, 1e-12), 1.0)
            step = np.clip(ratio, 0.5, 2.0) ** 0.25  # damped: half the log step of the exact update
            new = np.clip(s * step, *bounds)
            if live[anchor]:
                new[live] = new[live] / new[anchor]
                new = np.clip(new, *bounds)
            if np.max(np.abs(np.log(new) - np.log(s))) < tol:
                s = new
                break
            s = new
    real = variance_shares(groups, w * s, cov=cov)
    err = float(np.nanmax(np.abs(real - t))) if np.all(np.isfinite(real)) else math.nan
    return s, {"target": t.tolist(), "realized": real.tolist(), "max_abs_error": err, "iterations": it,
               "parts_without_variance": dead,
               "clipped": [PARTS[k] for k in range(len(w)) if s[k] <= bounds[0] or s[k] >= bounds[1]]}  # fmt: skip


def total_sd(groups: Sequence[np.ndarray], weights: Sequence[float]) -> dict:
    """The within-group SD of the total reward R = sum w_k r_k: mean over groups of SD(R), and sqrt of the mean
    within-group variance."""
    w = np.asarray(weights, dtype=float)
    sds = [float(np.std(g @ w)) for g in groups]
    return {"mean_sd": float(np.mean(sds)) if sds else math.nan,
            "rms_sd": float(math.sqrt(np.mean(np.square(sds)))) if sds else math.nan}  # fmt: skip


def choice_only_matched(groups: Sequence[np.ndarray], weights: Sequence[float]) -> dict:
    """The choice-only weight that gives the choice-only arm (R = w_c r_choice) the same total within-group SD as
    the full arm under ``weights``. SD is linear in the weight, so w_c = SD_full / SD(r_choice), for each statistic."""
    full = total_sd(groups, weights)
    one = total_sd(groups, [1.0] + [0.0] * (len(PARTS) - 1))
    return {"full": full, "choice_unit": one,
            "w_choice_mean_sd": full["mean_sd"] / one["mean_sd"] if one["mean_sd"] > 0 else math.nan,
            "w_choice_rms_sd": full["rms_sd"] / one["rms_sd"] if one["rms_sd"] > 0 else math.nan}  # fmt: skip


def share_report(groups: Sequence[np.ndarray], weights: Sequence[float] = PRD_WEIGHTS) -> dict:
    """Shares before and after the part scales (both share definitions), the scales, the effective weights (raw and
    normalized to sum 1, the form ``environment_kwargs.weights`` takes), and the matched choice-only weights."""
    w = np.asarray(weights, dtype=float)
    out: dict = {"groups": len(groups), "weights": dict(zip(WEIGHT_NAMES, w.tolist(), strict=True)),
                 "part_sd_mean": dict(zip(PARTS, [float(np.mean([np.std(g[:, k]) for g in groups])) if groups
                                                  else math.nan for k in range(len(PARTS))], strict=True)),
                 "before": {"shares_diag": dict(zip(PARTS, variance_shares(groups, w).tolist(), strict=True)),
                            "shares_cov": dict(zip(PARTS, variance_shares(groups, w, cov=True).tolist(), strict=True)),
                            "choice_only": choice_only_matched(groups, w)}}  # fmt: skip
    for name, cv in (("diag", False), ("cov", True)):
        s, info = solve_scales(groups, w, cov=cv)
        eff = w * s
        norm = eff / eff.sum()
        sd0, sd1 = total_sd(groups, w)["mean_sd"], total_sd(groups, eff)["mean_sd"]
        sdm = eff * (sd0 / sd1) if sd1 > 0 else eff * math.nan  # the full arm keeps the PRD-weight total spread
        out[f"scaled_{name}"] = {
            "scales": dict(zip(PARTS, s.tolist(), strict=True)), "solver": info,
            "effective_weights": dict(zip(WEIGHT_NAMES, eff.tolist(), strict=True)),
            "effective_weights_normalized": dict(zip(WEIGHT_NAMES, norm.tolist(), strict=True)),
            "shares_diag": dict(zip(PARTS, variance_shares(groups, eff).tolist(), strict=True)),
            "shares_cov": dict(zip(PARTS, variance_shares(groups, eff, cov=True).tolist(), strict=True)),
            "effective_weights_sd_matched": dict(zip(WEIGHT_NAMES, sdm.tolist(), strict=True)),
            "choice_only_vs_normalized": choice_only_matched(groups, norm),
            "choice_only_vs_sd_matched": choice_only_matched(groups, sdm),
            "choice_only_vs_raw": choice_only_matched(groups, eff)}  # fmt: skip
    return out


def print_shares(rep: Mapping, title: str, out=sys.stdout) -> None:
    out.write(f"\n== {title}: {rep['groups']} groups with >= {MIN_VALID} valid answers ==\n")
    out.write(f"{'part':10} {'weight':>7} {'SD':>7} {'before':>8} {'before_cov':>10} {'scale':>7} {'eff_w':>7} "
              f"{'after':>8} {'after_cov':>9} | {'scale_c':>7} {'eff_w_c':>7} {'after_c':>8}\n")  # fmt: skip
    b, d, c = rep["before"], rep["scaled_diag"], rep["scaled_cov"]
    for p, wn in zip(PARTS, WEIGHT_NAMES, strict=True):
        out.write(f"{p:10} {rep['weights'][wn]:7.3f} {rep['part_sd_mean'][p]:7.4f} {b['shares_diag'][p]:8.4f} "
                  f"{b['shares_cov'][p]:10.4f} {d['scales'][p]:7.3f} {d['effective_weights_normalized'][wn]:7.4f} "
                  f"{d['shares_diag'][p]:8.4f} {d['shares_cov'][p]:9.4f} | {c['scales'][p]:7.3f} "
                  f"{c['effective_weights_normalized'][wn]:7.4f} {c['shares_cov'][p]:8.4f}\n")  # fmt: skip
    out.write("eff_w: effective weights w*s normalized to sum 1; SD-matched weights (same full-arm spread as the PRD "
              "weights): diag " + " ".join(f"{k}={v:.4f}" for k, v in d["effective_weights_sd_matched"].items()) +
              "; cov " + " ".join(f"{k}={v:.4f}" for k, v in c["effective_weights_sd_matched"].items()) + "\n")
    for name, x in (("PRD weights", b["choice_only"]), ("diag-scaled, normalized", d["choice_only_vs_normalized"]),
                    ("diag-scaled, SD-matched", d["choice_only_vs_sd_matched"]),
                    ("cov-scaled, normalized", c["choice_only_vs_normalized"]),
                    ("cov-scaled, SD-matched", c["choice_only_vs_sd_matched"])):  # fmt: skip
        out.write(f"{name:24}: full-arm within-group SD mean {x['full']['mean_sd']:.4f} (rms {x['full']['rms_sd']:.4f}); "
                  f"choice-only at w=1 {x['choice_unit']['mean_sd']:.4f}; at 0.45 {0.45 * x['choice_unit']['mean_sd']:.4f}; "
                  f"matched choice-only weight {x['w_choice_mean_sd']:.4f} (rms-matched {x['w_choice_rms_sd']:.4f})\n")  # fmt: skip


# ---------------------------------------------------------------------------------------------------------------------
# Exclusions: scenes of every earlier set, the pool guard band, the split clusters
# ---------------------------------------------------------------------------------------------------------------------


def _ids_of(p: Path) -> Iterable[str]:
    for r in _rows(p):
        for f in ("id", "base_id"):
            i = r.get(f)
            if isinstance(i, str) and i.count(":") >= 1:
                yield i


def used_scenes(paths: Sequence[Path]) -> tuple[set[tuple[str, int]], dict]:
    """Every scene a row of ``paths`` names (``id`` and ``base_id``; general rows have no scene)."""
    out, rep = set(), {}
    for p in paths:
        s = set()
        for i in _ids_of(p):
            if i.startswith("general"):
                continue
            try:
                s.add(scene_of(i))
            except (ValueError, IndexError):
                continue
        rep[str(p)] = len(s)
        out |= s
    return out, rep


def clusters(scenes: Iterable[tuple[str, int]]) -> dict[tuple[str, int], str]:
    """Scene -> cluster id: same match and period, frames chained within ``GUARD_S`` seconds."""
    from halo_sport.gate1a_movement import track  # noqa: PLC0415
    from halo_sport.jobs.augment_sft import GUARD_S  # noqa: PLC0415

    by: dict[tuple[str, int], list[int]] = {}
    for m, f in set(scenes):
        tr = track(m)
        by.setdefault((m, int(tr.period[f])), []).append(f)
    out = {}
    for (m, per), frames in by.items():
        gap = GUARD_S * track(m).fps
        frames.sort()
        start = frames[0]
        for k, f in enumerate(frames):
            if k and f - frames[k - 1] > gap:
                start = f
            out[m, f] = f"{m}:{per}:{start}"
    return out


def split_of(cluster_id: str, val_share: float = VAL_SHARE) -> str:
    return "val" if int(_sha(f"{SEED}:split:{cluster_id}")[:8], 16) / 16**8 < val_share else "train"


# ---------------------------------------------------------------------------------------------------------------------
# Rows: corpus source rows, twins, pairs with a chosen layout
# ---------------------------------------------------------------------------------------------------------------------


def corpus_rows(corpus: Path) -> tuple[dict[tuple[str, int], list[dict]], dict]:
    """Kept corpus rows by scene (all shards), with the engine commit of every shard checked."""
    from halo_sport.eval import sealed  # noqa: PLC0415

    by: dict[tuple[str, int], list[dict]] = {}
    commits = Counter()
    shards = sorted(corpus.glob("shard_*/labelled.jsonl"), key=lambda p: int(p.parent.name.split("_")[1]))
    for lab in shards:
        info = json.loads((lab.parent / "shard.json").read_text())
        commits[info["engine_commit"][:8]] += 1
        bad = set(info["matches"]) & (set(sealed.HELD_OUT) | set(sealed.DEVELOPMENT))
        if bad:
            raise SystemExit(f"{lab}: development or held-out matches {sorted(bad)}")
        for x in lab.read_text().splitlines():
            r = json.loads(x)
            if r.get("kept"):
                for row in r.get("rows", []):
                    by.setdefault(scene_of(row["id"]), []).append(row)
    if set(commits) != {"bb2bd150"}:
        raise SystemExit(f"corpus shards from engine commits {dict(commits)}, not only bb2bd150")
    return by, {"shards": len(shards), "engine_commits": dict(commits), "scenes": len(by),
                "rows": sum(map(len, by.values()))}  # fmt: skip


def v4_row(row: Mapping) -> dict | None:
    """A corpus row in the current target contract (re-rendered when it is older), or ``None`` when it does not
    re-render to a full-mark target or breaks the offside hygiene rule."""
    from halo_sport.jobs.rerender_targets import rerender  # noqa: PLC0415
    from halo_sport.reward import SYSTEM_PROMPT  # noqa: PLC0415

    r = v5b._decode(dict(row))  # noqa: SLF001
    if r["system"] != SYSTEM_PROMPT:
        try:
            r = rerender(r)
        except (ValueError, AssertionError):
            return None
    if not v5d.offside_hygiene_ok(r) or not v5b._graded_ok(r):  # noqa: SLF001
        return None
    return r


def twin_index(dirs: Sequence[Path]) -> tuple[dict[tuple[str, int], list[tuple[dict, dict]]], dict]:
    """(base, twin) rows of the engine twin searches by base scene (complete lines only: a search may still run)."""
    out: dict[tuple[str, int], list[tuple[dict, dict]]] = {}
    rep = {}
    for d in dirs:
        p = d / "search_results.jsonl"
        n = 0
        for x in p.read_text().splitlines():
            try:
                res = json.loads(x)
            except json.JSONDecodeError:
                continue  # a line still being written
            if "base" not in res:
                continue
            n += 1
            sc = scene_of(res["base"]["id"])
            for t in res["twins"]:
                out.setdefault(sc, []).append((res["base"], t["row"] | {"twin_kind": t["kind"]}))
        rep[str(p)] = {"bases": n, "sha256": _file_sha(p)}
    return out, rep


class Layouts:
    """Balanced layout per family: hint (exactly half of the pairs), column family and position (least used first)."""

    def __init__(self) -> None:
        self.n: Counter = Counter()

    def order(self, fam: str) -> tuple[bool, list[tuple[str, str]], list[str]]:
        hinted = self.n[fam, "hint", True] < self.n[fam, "hint", False]
        names = sorted(v5d.TRAIN_FAMILIES, key=lambda f: (self.n[fam, "names", f], v5d.TRAIN_FAMILIES.index(f)))
        pos = sorted(POSITIONS, key=lambda p: (self.n[fam, "pos", p], POSITIONS.index(p)))
        return hinted, names, pos

    def hint_text(self, fam: str) -> str:
        k = self.n[fam, "hint", True]
        return v5d.TRAIN_HINTS[k % len(v5d.TRAIN_HINTS)]

    def take(self, fam: str, hinted: bool, names: tuple[str, str], pos: str) -> None:
        self.n[fam, "hint", hinted] += 1
        self.n[fam, "names", names] += 1
        self.n[fam, "pos", pos] += 1


def relayout(pair: Sequence[Mapping], srcs: Sequence[Mapping], lay: Layouts, fam: str) -> list[dict] | None:
    """The pair re-rendered with this family's balanced layout (same stated values, truth and target): hint or none,
    a training column family, the least used training position whose slot is not a reserved validation slot."""
    hinted, names_order, pos_order = lay.order(fam)
    hint = lay.hint_text(fam) if hinted else None
    names = tuple(names_order[0])
    for pos in pos_order:
        out = []
        for m, (r, src) in enumerate(zip(pair, srcs, strict=True)):
            vc = [(o["v"], o["c"]) for o in r["truth"]]
            prompt = v5e.render(src["prompt"], vc, names, position=pos, hint=hint, key=f"{r['base_id']}:{m}")
            out.append(dict(r) | {"prompt": prompt, "position": pos, "columns": list(names), "hint": hinted,
                                  "descriptors": []})  # fmt: skip
        if all(v5e.train_slot_ok(x["prompt"], names) for x in out):
            lay.take(fam, hinted, names, pos)
            return out
    return None


def _cand(r: Mapping, typ: str, family: str, extra: Mapping | None = None) -> dict:
    truth = r["truth"]
    return {"id": r["id"], "prompt": r["prompt"],
            "answer": json.dumps({"truth": truth, "listed_ids": r["listed_ids"]}), "layout": r.get("layout"),
            "band": v2.band_of([o["ev"] for o in truth]) if typ == "stakes" else r["band"],
            "kind": v2.kind_of(truth), "type": typ, "family": family, "scene": scene_key(r["id"]),
            "best": 1 + int(np.argmax([o["ev"] for o in truth])), **(extra or {})}  # fmt: skip


def _pair_cands(pair: Sequence[Mapping], fam: str, srcs: Sequence[Mapping]) -> list[dict]:
    pid = f"{pair[0]['base_id']}:{fam}"
    out = []
    for m, (r, src) in enumerate(zip(pair, srcs, strict=True)):
        rid = f"{src['id']}{':' + src['twin_kind'] if fam == 'physical' and m == 1 else ''}:v4p:{fam}:{m}"
        meta = {k: v for k, v in (r.get("meta") or {}).items() if k in ("flips", "direction", "dp", "twin_kind",
                                                                        "stakes", "options_moved", "edited_option")}
        out.append(_cand(r | {"id": rid, "band": r.get("band")}, "stakes", fam,
                         {"scene": scene_key(pair[0]["base_id"]), "pair_id": pid, "member": m, "hint": r["hint"], "columns": r["columns"],
                          "position": r["position"], "slot": list(v5e.slot(r["prompt"], r["columns"])),
                          "meta": meta}))  # fmt: skip
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Candidates
# ---------------------------------------------------------------------------------------------------------------------


def plain_quota(n: int) -> dict[tuple[str, str], int]:
    q = {}
    for b, sb in BANDS.items():
        k = round(n * sb)
        q[b, "trap"], q[b, "safe"] = (k + 1) // 2, k // 2
    return q


def candidates(args) -> None:
    from halo_sport.eval import sealed  # noqa: PLC0415
    from halo_sport.reward import SYSTEM_PROMPT  # noqa: PLC0415

    t0 = time.time()
    out_dir = args.out
    by_scene, corpus_rep = corpus_rows(args.corpus)
    used, used_rep = used_scenes([*args.sft, *args.family_rows, *args.pools, *args.suites])
    guard = v5b.PoolGuard(i for p in args.pools for i in _ids_of(p))
    twins, twin_rep = twin_index(args.twins)
    rep: Counter = Counter()

    def free(sc) -> bool:
        if sc[0] in sealed.HELD_OUT or sc[0] in sealed.DEVELOPMENT or sc[0] not in sealed.CALIBRATION:
            rep["not_calibration"] += 1
            return False
        if sc in used:
            rep["used_scene"] += 1
            return False
        if guard.blocks(*sc):
            rep["pool_guard"] += 1
            return False
        return True

    free_scenes = sorted((s for s in set(by_scene) | set(twins) if free(s)), key=lambda s: _sha(f"{SEED}:{s}"))
    clus = clusters(free_scenes)
    split = {f"{m}:{f}": split_of(clus[m, f], args.val_share) for m, f in free_scenes}
    taken: set = set()
    cands: list[dict] = []
    # Trap scenes are scarce (after the pool guard band): every free trap scene becomes a plain candidate; safe
    # candidates follow the band mix of ``args.plain`` rows at half each band.
    want = {k: (10**9 if k[1] == "trap" else v) for k, v in plain_quota(2 * args.plain).items()}
    got: Counter = Counter()
    plain_src = {}
    for sc in free_scenes:
        rows = sorted(by_scene.get(sc, []), key=lambda r: (r.get("kind") != "trap", _sha(f"{SEED}:v:{r['id']}")))
        if rows:
            plain_src[sc] = rows
    trap_scene = {sc: any(r.get("kind") == "trap" for r in rows) for sc, rows in plain_src.items()}
    # 1. Physical pairs first (twins are the scarce input): twin scenes without a trap view (trap scenes are scarce
    # and stay for plain rows), the first valid twin per scene (flips first, larger dp).
    lay = Layouts()
    pairs: dict[str, list[list[dict]]] = {f: [] for f in FAMILIES}
    for sc in free_scenes:
        if len(pairs["physical"]) >= args.pairs["physical"]:
            break
        if sc in taken or sc not in twins or trap_scene.get(sc):
            continue
        opts = []
        for base, tw in twins[sc]:
            base, tw = v5b._decode(dict(base)), v5b._decode(dict(tw))  # noqa: SLF001
            if base["system"] != SYSTEM_PROMPT or tw["system"] != SYSTEM_PROMPT:
                rep["twin_old_contract"] += 1
                continue
            if not (v5d.offside_hygiene_ok(base) and v5d.offside_hygiene_ok(tw)):
                rep["offside_hygiene"] += 1
                continue
            p = v5d.make_pair(base, "physical", twin=tw)
            if p is not None:
                opts.append((p, (base, tw)))
        opts.sort(key=lambda x: (not x[0][1]["meta"]["flips"], -x[0][1]["meta"]["dp"]))
        for p, srcs in opts:
            if not all(v5b._graded_ok(x) for x in p):  # noqa: SLF001 (prompt-free: the key holds the targets)
                rep["target_not_full_reward"] += 1
                continue
            p = relayout(p, srcs, lay, "physical")
            if p is None:
                rep["no_training_slot"] += 1
                continue
            pairs["physical"].append(_pair_cands(p, "physical", srcs))
            taken.add(sc)
            break
        else:
            rep["no_physical"] += 1
    # 2. Plain rows: traps first, one row per scene (a trap view first), band mix and half traps per band.
    for kind in ("trap", "safe"):
        for sc in free_scenes:
            if sc in taken or sc not in plain_src:
                continue
            for r0 in plain_src[sc]:
                if r0.get("kind") != kind or r0.get("band") not in BANDS:
                    continue
                if got[r0["band"], kind] >= want[r0["band"], kind]:
                    break
                r = v4_row(r0)
                if r is None:
                    rep["plain_not_full_mark"] += 1
                    continue
                if v2.kind_of(r["truth"]) != kind:
                    rep["plain_kind_mismatch"] += 1
                    continue
                cands.append(_cand(r, "plain", "plain"))
                got[r["band"], kind] += 1
                taken.add(sc)
                break
    rep_plain_short = {f"{b}:{k}": want[b, k] - got[b, k] for b, k in want if k == "safe" and got[b, k] < want[b, k]}
    # 3. Crossing, non-crossing, permuted: other free scenes, the family most behind first, directions balanced.
    view_fams = ("crossing", "noncrossing", "permuted")
    for sc in free_scenes:
        if all(len(pairs[f]) >= args.pairs[f] for f in view_fams):
            break
        if sc in taken or sc not in plain_src:
            continue
        r = None
        for r0 in plain_src[sc][::-1]:  # safe views first (traps stay for plain rows)
            r = v4_row(r0)
            if r is not None:
                break
        if r is None:
            rep["stakes_source_not_full_mark"] += 1
            continue
        for fam in sorted((f for f in view_fams if len(pairs[f]) < args.pairs[f]),
                          key=lambda f: len(pairs[f]) / args.pairs[f]):  # fmt: skip
            if fam == "permuted":
                p = v5e.permuted_pair(r)
            else:
                done = Counter(x[1]["meta"]["direction"] for x in pairs[fam])
                prefer = min(v5d.DIRECTIONS[fam], key=lambda d: done[d])
                p = v5d.make_pair(r, fam, prefer=prefer)
            if p is None:
                rep[f"no_{fam}"] += 1
                continue
            if not all(v5b._graded_ok(x) for x in p):  # noqa: SLF001
                rep["target_not_full_reward"] += 1
                continue
            p = relayout(p, (r, r), lay, fam)
            if p is None:
                rep["no_training_slot"] += 1
                continue
            pairs[fam].append(_pair_cands(p, fam, (r, r)))
            taken.add(sc)
            break
    for f in FAMILIES:
        cands += [x for p in pairs[f] for x in p]
    for c in cands:
        c["split"] = split[c["scene"]]
        c["cluster"] = clus[scene_of(c["scene"])]
    cands.sort(key=lambda c: (c["type"], c["family"], c["id"]))
    ids = [c["id"] for c in cands]
    if len(set(ids)) != len(ids):
        raise SystemExit(f"duplicate candidate ids: {[i for i, n in Counter(ids).items() if n > 1][:5]}")
    if len({c["prompt"] for c in cands}) != len(cands):
        raise SystemExit("duplicate candidate prompts")
    leak = leak_report(cands, sft=args.sft, family_rows=args.family_rows, pools=args.pools, suites=args.suites)
    if not leak["ok"]:
        raise SystemExit(f"leak check failed: {json.dumps(leak)}")
    out_dir.mkdir(parents=True, exist_ok=True)
    _write(out_dir / "candidates.jsonl", cands)
    (out_dir / "split.json").write_text(json.dumps({"rule": f"cluster hash < {args.val_share} -> val (clusters: same "
                                                            "match and period, chained within GUARD_S s)",
                                                    "seed": SEED, "scenes": {c["scene"]: c["split"] for c in cands}},
                                                   indent=0, sort_keys=True) + "\n")  # fmt: skip
    pre = [{"id": c["id"], "system": SYSTEM_PROMPT, "prompt": c["prompt"], **json.loads(c["answer"]),
            "band": c["band"], "layout": c["layout"], "max_tokens": CAP} for c in cands]  # fmt: skip
    _write(out_dir / "prefilter" / "prefilter.jsonl", pre)
    (out_dir / "prefilter" / "manifest.json").write_text(json.dumps({
        "sets": ["prefilter"], "items": len(pre),
        "note": "pool v4 prefilter: sft-v5d (parent), 8 answers per prompt, T 0.8, top-p 0.95, 360 tokens, seed 42, "
                "GRPO system prompt (reward.SYSTEM_PROMPT), thinking off: the GRPO rollout sampling",
        "plan": "prefilter:8:42:0.8", "sha256": _file_sha(out_dir / "prefilter" / "prefilter.jsonl")}, indent=1) + "\n")
    man = {"variant": "GRPO pool v4 candidates (phase 4 Step 4): unused calibration scenes; plain rows + stated-stakes "
                      "pairs (crossing, noncrossing, physical, permuted), half unhinted; pool validation split by scene "
                      "cluster",
           "seed": SEED, "made_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "engine_commit": "bb2bd150",
           "candidates": len(cands), "pairs": {f: len(pairs[f]) for f in FAMILIES},
           "plain_quota": {f"{b}:{k}": (v if k == "safe" else "all") for (b, k), v in want.items()},
           "plain_shortfall": rep_plain_short,
           "counts": counts(cands), "free_scenes": len(free_scenes), "rejects": dict(rep), "corpus": corpus_rep,
           "excluded_scenes": {"total": len(used), "by_file": used_rep}, "twins": twin_rep, "leak_check": leak,
           "inputs": {str(p): _file_sha(p) for p in [*args.sft, *args.family_rows, *args.pools, *args.suites,
                                                     *sorted(args.corpus.glob("shard_*/labelled.jsonl")),
                                                     *sorted(args.corpus.glob("shard_*/shard.json"))]},
           "code": {n: _file_sha(Path(m.__file__)) for n, m in (("build_pool_v4.py", sys.modules[__name__]),
                                                                ("build_pool_v2.py", v2), ("build_sft_v5b.py", v5b),
                                                                ("build_sft_v5d.py", v5d), ("build_sft_v5e.py", v5e))},
           "outputs": {f: _file_sha(out_dir / f) for f in ("candidates.jsonl", "split.json", "prefilter/prefilter.jsonl")},
           "seconds": round(time.time() - t0, 1)}  # fmt: skip
    (out_dir / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    sys.stdout.write(json.dumps({k: man[k] for k in ("candidates", "pairs", "plain_shortfall", "counts", "free_scenes",
                                                     "rejects", "leak_check", "seconds")}, indent=1) + "\n")  # fmt: skip


def counts(cands: Sequence[Mapping]) -> dict:
    st = [c for c in cands if c["type"] == "stakes"]
    return {"by_type": dict(Counter(c["type"] for c in cands)),
            "by_family": dict(Counter(c["family"] for c in cands)),
            "by_split": dict(Counter(c["split"] for c in cands)),
            "by_type_split": dict(Counter(f"{c['type']}:{c['split']}" for c in cands)),
            "by_band": dict(Counter(c["band"] for c in cands)),
            "plain_by_band_kind": dict(sorted(Counter(f"{c['band']}:{c['kind']}" for c in cands
                                                      if c["type"] == "plain").items())),
            "stakes_by_family_hint": dict(sorted(Counter(f"{c['family']}:{'hint' if c['hint'] else 'unhinted'}"
                                                         for c in st).items())),
            "stakes_hint_share": round(float(np.mean([c["hint"] for c in st])), 4) if st else None,
            "stakes_by_position": dict(Counter(c["position"] for c in st)),
            "stakes_by_slot": dict(Counter("|".join(map(str, c["slot"])) for c in st)),
            "stakes_by_columns": dict(Counter(" ".join(c["columns"]) for c in st)),
            "stakes_by_family_band": dict(sorted(Counter(f"{c['family']}:{c['band']}" for c in st).items())),
            "stakes_flips": dict(Counter(f"{c['family']}:{'flip' if c['meta'].get('flips') else 'same'}"
                                         for c in st if c["member"] == 1)),
            "by_layout": dict(Counter(c["layout"] for c in cands)),
            "matches": len({c["scene"].split(":")[0] for c in cands}),
            "scenes": len({c["scene"] for c in cands}), "clusters": len({c["cluster"] for c in cands})}  # fmt: skip


# ---------------------------------------------------------------------------------------------------------------------
# Leak check
# ---------------------------------------------------------------------------------------------------------------------


def leak_report(rows: Sequence[Mapping], *, sft: Sequence[Path], family_rows: Sequence[Path], pools: Sequence[Path],
                suites: Sequence[Path]) -> dict:  # fmt: skip
    """Every count must be 0: development match IDs, held-out IDs anywhere in a row, transfer column names in a prompt
    or answer, non-calibration matches, scene overlap with each earlier set, pool guard band, reserved column
    families, reserved hint, reserved positions and slots, a pair split across train and val, a cluster in both."""
    from halo_sport.eval import sealed  # noqa: PLC0415

    text = [r["prompt"] + "\n" + r["answer"] for r in rows]
    scenes = {scene_of(r["id"]) for r in rows}
    overlap = {}
    for name, paths in (("sft", sft), ("family_rows", family_rows), ("pools", pools), ("suites", suites)):
        s, _ = used_scenes(paths)
        overlap[name] = len(scenes & s)
    guard = v5b.PoolGuard(i for p in pools for i in _ids_of(p))
    reserved = {c for f in (*v5d.DEV_FAMILIES, v5e.VAL_FAMILY) for c in f}
    st = [r for r in rows if r["type"] == "stakes"]
    by_pair: dict[str, set] = {}
    for r in st:
        by_pair.setdefault(r["pair_id"], set()).add(r["split"])
    by_cluster: dict[str, set] = {}
    for r in rows:
        by_cluster.setdefault(r["cluster"], set()).add(r["split"])
    rep = {"rows": len(rows),
           "dev_match_ids": sum(scene_of(r["id"])[0] in sealed.DEVELOPMENT for r in rows),
           # an ID as a whole number anywhere (a substring inside a full-precision float is not an ID)
           "heldout_ids_anywhere": sum(bool(re.search(rf"(?<![\d.])({'|'.join(sealed.HELD_OUT)})(?![\d.])", json.dumps(r)))
                                       for r in rows),
           "heldout_digits_inside_numbers": sum(any(x in json.dumps(r) for x in sealed.HELD_OUT) for r in rows),
           "non_calibration_matches": sum(scene_of(r["id"])[0] not in sealed.CALIBRATION for r in rows),
           "transfer_cols": {c: sum(bool(re.search(rf"\b{c}\b", t)) for t in text)
                             for c in ("pot_before_bet", "bet", "delivery_val", "crash_loss", "payout", "stake")},
           "scene_overlap": overlap,
           "pool_guard_band": sum(guard.blocks(*s) for s in scenes),
           "reserved_columns": sum(bool(reserved & set(v5e.option_columns(r["prompt"]))) for r in rows),
           "non_training_columns": sum(tuple(r["columns"]) not in {tuple(f) for f in v5d.TRAIN_FAMILIES} for r in st),
           "reserved_hint": sum(any(h in r["prompt"] for h in v5d.DEV_HINTS) for r in rows),
           "reserved_position": sum(r["position"] in v5e.VAL_POSITIONS for r in st),
           "reserved_slot": sum(not v5e.train_slot_ok(r["prompt"], r["columns"]) for r in st),
           "pairs_split_across": sum(len(v) > 1 for v in by_pair.values()),
           "pairs_incomplete": sum(n != 2 for n in Counter(r["pair_id"] for r in st).values()),
           "clusters_split_across": sum(len(v) > 1 for v in by_cluster.values()),
           "plain_with_stake_columns": sum(bool({c for f in v5d.TRAIN_FAMILIES for c in f}
                                                & set(v5e.option_columns(r["prompt"])))
                                           for r in rows if r["type"] == "plain")}  # fmt: skip
    rep["ok"] = not any(v for k, v in rep.items() if k not in ("rows", "transfer_cols", "scene_overlap",
                                                              "heldout_digits_inside_numbers")) and not any(
        rep["transfer_cols"].values()) and not any(overlap.values())
    return rep


def leakcheck(args) -> None:
    cands = _rows(args.dir / "candidates.jsonl")
    rep = leak_report(cands, sft=args.sft, family_rows=args.family_rows, pools=args.pools, suites=args.suites)
    rep["inputs"] = {str(p): _file_sha(p) for p in [*args.sft, *args.family_rows, *args.pools, *args.suites]}
    (args.dir / "leak_check.json").write_text(json.dumps(rep, indent=1) + "\n")
    sys.stdout.write(json.dumps(rep, indent=1) + "\n")
    if not rep["ok"]:
        raise SystemExit("leak check failed")


# ---------------------------------------------------------------------------------------------------------------------
# Selection after the prefilter
# ---------------------------------------------------------------------------------------------------------------------


def score_groups(cands: Mapping[str, Mapping], items: Mapping[str, Mapping], answers: Sequence[Mapping]) -> dict:
    """Per prompt: the part matrix over valid answers, the valid count, the part SDs and the choice spread."""
    out = {}
    for a in answers:
        i = a["id"]
        m, nv, n = group_parts(items[i], a["answers"])
        out[i] = {"parts": m, "valid": nv, "answers": n,
                  "sd": dict(zip(PARTS, (m.std(axis=0) if nv else np.zeros(len(PARTS))).tolist(), strict=True)),
                  "choice_spread": float(m[:, 0].std()) if nv >= 2 else 0.0}  # fmt: skip
    return out


def useful(g: Mapping | None, spread: float = SPREAD, min_valid: int = MIN_VALID) -> bool:
    return bool(g and g["valid"] >= min_valid and g["choice_spread"] >= spread)


def select_rows(cands: Mapping[str, Mapping], groups: Mapping[str, Mapping], n: int, split: str,
                spread: float = SPREAD, min_valid: int = MIN_VALID) -> tuple[list[str], dict]:  # fmt: skip
    """Rows of ``split`` by measured spread: a plain row when its group is useful; a stakes pair when any member's
    group is useful (both members enter). Quotas: ``STAKES_SHARE`` of ``n`` in pairs, equal per family and half
    hinted inside each family; the rest plain with the band mix and half traps per band. A family's shortfall is
    refilled from the other families with the same hint status, a plain cell's from the same kind in other bands,
    then plain and stakes refill each other."""
    ok = {i: useful(groups.get(i), spread, min_valid) for i in cands}
    pool = {i: c for i, c in cands.items() if c["split"] == split}
    pairs: dict[str, list[str]] = {}
    for i, c in pool.items():
        if c["type"] == "stakes":
            pairs.setdefault(c["pair_id"], []).append(i)
    upairs: dict[tuple[str, bool], list[str]] = {}
    for pid, mem in sorted(pairs.items(), key=lambda kv: _sha(f"{SEED}:sel:{kv[0]}")):
        if len(mem) == 2 and any(ok[m] for m in mem):
            c = pool[mem[0]]
            upairs.setdefault((c["family"], c["hint"]), []).append(pid)
    uplain: dict[tuple[str, str], list[str]] = {}
    for i in sorted((i for i, c in pool.items() if c["type"] == "plain" and ok[i]), key=lambda i: _sha(f"{SEED}:sel:{i}")):
        uplain.setdefault((pool[i]["band"], pool[i]["kind"]), []).append(i)
    n_pairs = round(n * STAKES_SHARE / 2)
    fam_q = {(f, h): n_pairs // (2 * len(FAMILIES)) + (k < n_pairs % (2 * len(FAMILIES)))
             for k, (f, h) in enumerate((f, h) for f in FAMILIES for h in (False, True))}  # fmt: skip
    plain_q = plain_quota(n - 2 * n_pairs)
    took_p: list[str] = []
    took_r: list[str] = []
    short: Counter = Counter()

    def take_pairs(key, k) -> int:
        lst = [p for p in upairs.get(key, []) if p not in took_p][:k]
        took_p.extend(lst)
        return len(lst)

    def take_plain(key, k) -> int:
        lst = [i for i in uplain.get(key, []) if i not in took_r][:k]
        took_r.extend(lst)
        return len(lst)

    for key, k in fam_q.items():
        short["pairs", *key] = k - take_pairs(key, k)
    for key, k in plain_q.items():
        short["plain", *key] = k - take_plain(key, k)
    for (t, a, b), miss in list(short.items()):
        if miss <= 0:
            continue
        if t == "pairs":
            for f2 in FAMILIES:
                if miss > 0 and f2 != a:
                    miss -= take_pairs((f2, b), miss)
        else:
            for b2 in BANDS:
                if miss > 0 and b2 != a:
                    miss -= take_plain((b2, b), miss)
        short[t, a, b] = miss
    rows_short = 2 * sum(v for k, v in short.items() if k[0] == "pairs" and v > 0)
    plain_short = sum(v for k, v in short.items() if k[0] == "plain" and v > 0)
    cross = {"plain_for_pairs": 0, "pairs_for_plain": 0}
    if rows_short:  # stakes short: plain rows fill (kinds alternate so the plain half-trap rule holds)
        for b in BANDS:
            for kd in ("trap", "safe"):
                got = take_plain((b, kd), max(0, (rows_short - cross["plain_for_pairs"]) // 2))
                cross["plain_for_pairs"] += got
    if plain_short:
        for key in fam_q:
            if 2 * cross["pairs_for_plain"] >= plain_short:
                break
            cross["pairs_for_plain"] += take_pairs(key, max(1, (plain_short - 2 * cross["pairs_for_plain"]) // 2))
    pick = list(took_r) + [m for p in took_p for m in sorted(pairs[p])]
    rep = {"split": split, "target": n, "rows": len(pick), "pairs": len(took_p),
           "useful_rows": sum(ok[i] for i in pool), "candidates": len(pool),
           "useful_pairs": sum(map(len, upairs.values())), "pairs_in_split": len(pairs),
           "shortfall": {":".join(map(str, k)): v for k, v in short.items() if v > 0}, "cross_refill": cross}  # fmt: skip
    return pick, rep


def select(args) -> None:
    d = args.dir
    cands = {c["id"]: c for c in _rows(d / "candidates.jsonl")}
    items = {r["id"]: r for r in _rows(d / "prefilter" / "prefilter.jsonl")}
    answers = [a for p in args.answers for a in _rows(p)]
    missing = set(cands) - {a["id"] for a in answers}
    groups = score_groups(cands, items, answers)
    train, rep_t = select_rows(cands, groups, args.n, "train", args.spread, args.min_valid)
    val, rep_v = select_rows(cands, groups, args.n_val, "val", args.spread, args.min_valid)
    assert not set(train) & set(val)
    weights = tuple(args.weights)
    shares = {}
    for name, ids in (("all_answered", list(groups)), ("selected_train", train), ("selected_val", val)):
        gs = [groups[i]["parts"] for i in ids if i in groups and groups[i]["valid"] >= args.min_valid]
        shares[name] = share_report(gs, weights)
        print_shares(shares[name], name)
    shares["per_type_selected_train"] = {}
    for t in ("plain", "stakes"):
        gs = [groups[i]["parts"] for i in train if cands[i]["type"] == t and groups.get(i, {}).get("valid", 0) >= args.min_valid]
        shares["per_type_selected_train"][t] = {"groups": len(gs), "before_diag": dict(zip(
            PARTS, variance_shares(gs, weights).tolist(), strict=True)) if gs else None}  # fmt: skip

    def rows_of(ids):
        out = [{k: cands[i][k] for k in ("prompt", "answer", "id", "layout", "band")} for i in ids]
        out.sort(key=lambda r: _sha(f"{SEED}:o:{r['id']}"))
        return out

    _write(d / "grpo.jsonl", rows_of(train))
    _write(d / "val.jsonl", rows_of(val))
    meta = [cands[i] | {"split_selected": s, "valid_answers": groups.get(i, {}).get("valid", 0),
                        "choice_spread": groups.get(i, {}).get("choice_spread", 0.0),
                        "part_sd": groups.get(i, {}).get("sd")} for s, ids in (("train", train), ("val", val))
            for i in ids]  # fmt: skip
    _write(d / "pool_meta.jsonl", meta)
    (d / "shares.json").write_text(json.dumps(shares, indent=1) + "\n")
    per_cand = {i: {"valid": g["valid"], "choice_spread": round(g["choice_spread"], 6),
                    "sd": {k: round(v, 6) for k, v in g["sd"].items()}} for i, g in groups.items()}  # fmt: skip
    (d / "prefilter_scores.json").write_text(json.dumps(per_cand) + "\n")
    leak = leak_report([cands[i] for i in train + val], sft=args.sft, family_rows=args.family_rows, pools=args.pools,
                       suites=args.suites) if args.sft else None  # fmt: skip
    if leak is not None and not leak["ok"]:
        raise SystemExit(f"leak check failed: {json.dumps(leak)}")

    def useful_share(pred):
        xs = [useful(groups.get(i), args.spread, args.min_valid) for i, c in cands.items() if pred(c)]
        return round(float(np.mean(xs)), 4) if xs else None

    man = {"variant": "GRPO pool v4 (phase 4 Step 4): selected by measured choice spread on sft-v5d prefilter answers",
           "seed": SEED, "train_rows": len(train), "val_rows": len(val), "answered": len(groups),
           "missing_answers": len(missing), "spread": args.spread, "min_valid": args.min_valid,
           "answers": {str(p): _file_sha(p) for p in args.answers},
           "useful_share": {"plain": useful_share(lambda c: c["type"] == "plain"),
                            **{f: useful_share(lambda c, f=f: c["family"] == f) for f in FAMILIES},
                            "hinted": useful_share(lambda c: c["type"] == "stakes" and c["hint"]),
                            "unhinted": useful_share(lambda c: c["type"] == "stakes" and not c["hint"])},
           "valid_share": round(float(np.mean([g["valid"] / max(1, g["answers"]) for g in groups.values()])), 4),
           "groups_ge_min_valid": sum(g["valid"] >= args.min_valid for g in groups.values()),
           "select_train": rep_t, "select_val": rep_v,
           "counts_train": counts([cands[i] for i in train]), "counts_val": counts([cands[i] for i in val]),
           "shares_summary": {k: {"before_diag": v["before"]["shares_diag"], "before_cov": v["before"]["shares_cov"],
                                  "scales_diag": v["scaled_diag"]["scales"],
                                  "weights_diag_normalized": v["scaled_diag"]["effective_weights_normalized"],
                                  "after_diag": v["scaled_diag"]["shares_diag"],
                                  "scales_cov": v["scaled_cov"]["scales"],
                                  "weights_cov_normalized": v["scaled_cov"]["effective_weights_normalized"],
                                  "after_cov": v["scaled_cov"]["shares_cov"],
                                  "weights_diag_sd_matched": v["scaled_diag"]["effective_weights_sd_matched"],
                                  "weights_cov_sd_matched": v["scaled_cov"]["effective_weights_sd_matched"],
                                  "choice_only_prd": v["before"]["choice_only"],
                                  "choice_only_diag_normalized": v["scaled_diag"]["choice_only_vs_normalized"],
                                  "choice_only_diag_sd_matched": v["scaled_diag"]["choice_only_vs_sd_matched"]}
                              for k, v in shares.items() if k.startswith(("all", "selected"))},
           "leak_check": leak, "candidates_manifest_sha256": _file_sha(d / "manifest.json"),
           "outputs": {f: _file_sha(d / f) for f in ("grpo.jsonl", "val.jsonl", "pool_meta.jsonl", "shares.json")}}  # fmt: skip
    (d / "pool_manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    sys.stdout.write(json.dumps({k: man[k] for k in ("train_rows", "val_rows", "answered", "missing_answers",
                                                     "useful_share", "valid_share", "select_train", "select_val")},
                                indent=1) + "\n")  # fmt: skip


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def excl(p):
        p.add_argument("--sft", type=Path, nargs="*", default=[], help="SFT sft.jsonl files (v5, v5b, v5d, v5e, ...)")
        p.add_argument("--family-rows", type=Path, nargs="*", default=[], help="v5d / v5e family_rows.jsonl")
        p.add_argument("--pools", type=Path, nargs="*", default=[], help="earlier GRPO pools and their candidates")
        p.add_argument("--suites", type=Path, nargs="*", default=[], help="development and validation suite files")

    c = sub.add_parser("candidates")
    c.add_argument("--corpus", type=Path, required=True)
    c.add_argument("--twins", type=Path, nargs="*", default=[])
    excl(c)
    c.add_argument("--plain", type=int, default=CAND_PLAIN)
    c.add_argument("--pairs-per-family", type=int, default=None)
    c.add_argument("--val-share", type=float, default=VAL_SHARE)
    c.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("select")
    s.add_argument("--dir", type=Path, required=True)
    s.add_argument("--answers", type=Path, nargs="+", required=True)
    excl(s)
    s.add_argument("--n", type=int, default=1450)
    s.add_argument("--n-val", type=int, default=260)
    s.add_argument("--spread", type=float, default=SPREAD)
    s.add_argument("--min-valid", type=int, default=MIN_VALID)
    s.add_argument("--weights", type=float, nargs=6, default=list(PRD_WEIGHTS))
    k = sub.add_parser("leakcheck")
    k.add_argument("--dir", type=Path, required=True)
    excl(k)
    a = ap.parse_args(argv)
    if a.cmd == "candidates":
        a.pairs = {f: a.pairs_per_family or CAND_PAIRS[f] for f in FAMILIES}
    {"candidates": candidates, "select": select, "leakcheck": leakcheck}[a.cmd](a)


if __name__ == "__main__":
    main()
