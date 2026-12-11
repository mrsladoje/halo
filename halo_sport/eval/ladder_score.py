"""Scorers of the transfer ladder (formulas: docs/phase4/eval_ladder_design.md §5): R3 pooled utility skill, the stakes
test, the revealed chance, the money figure; R1 balanced top-1 and twins; the bet ladder; rule audits and power.

Every scorer reads raw completion texts with the common readout (``transfer_eval.free_choice``) and averages seeds per
item before any resampling. Missing choice: R3 ``commit`` (``missing="worse"`` scores it as the worse action), R1 and
the ladder the wrong action. Numpy only.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence

import numpy as np

from halo_sport import transfer_eval as te
from halo_sport.eval import ladder_common as lc
from halo_sport.nonsport import cv_depth3_tree_probe
from halo_sport.reward import OptionTruth

N_BOOT = 2000
Z_HOLM2, Z_POWER = 2.2414, 0.8416  # z(1 - 0.025/2) for the first Holm test of 2; z(0.80)
_P_LINE = r"^\s*{i}\b[^\n]*?\bp\s*=\s*([0-9]*\.?[0-9]+)"
_DECISION_LINE = r"^{i} \S+ \S+ \S+ \S+ ([0-9]*\.?[0-9]+) "


def choices(texts: Sequence[str], k: int) -> list[int | None]:
    return [te.free_choice(t, k) for t in texts] or [None]


def coverage(items: Sequence[Mapping], texts: Mapping[str, Sequence[str]], k: int = 2) -> dict:
    """Share of answers with a readable ``choice`` line, and the mean answer length in characters and words."""
    cs, lens = [], []
    for it in items:
        for t in texts.get(it["id"], []):
            cs.append(te.free_choice(t, int(it.get("k") or len(it.get("truth") or ()) or k)) is not None)
            lens.append(len(t))
    n = len(cs)
    return {"answers": n, "parse_coverage": round(float(np.mean(cs)), 4) if n else None,
            "mean_chars": round(float(np.mean(lens)), 1) if n else None,
            "missing_items": sum(it["id"] not in texts for it in items)}  # fmt: skip


def stated_p(text: str, option_id: int) -> float | None:
    """The model's written ``p`` for one option: a compact ``<id> p=..`` line or a decision option line."""
    for pat in (_P_LINE, _DECISION_LINE):
        m = re.findall(pat.format(i=option_id), te._THINK_RE.sub("", text), re.M)
        if m:
            try:
                v = float(m[-1])
            except ValueError:
                continue
            if 0.0 <= v <= 1.0:
                return v
    return None


def auc(score: Sequence[float], label: Sequence[int]) -> float | None:
    """Area under the ROC curve (Mann-Whitney, ties count one half)."""
    s, y = np.asarray(score, float), np.asarray(label, int)
    pos, neg = s[y == 1], s[y == 0]
    if not len(pos) or not len(neg):
        return None
    gt = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(gt / (len(pos) * len(neg)))


def revealed(acts: np.ndarray, levels: Sequence[float]) -> np.ndarray:
    """``p_rev = p_low + w * sum_k act_k`` per row of ``acts`` (items x levels, ascending levels, even spacing)."""
    w = levels[1] - levels[0]
    return (levels[0] - w / 2) + w * acts.sum(axis=1)


def monotone(acts: np.ndarray, tol: float = 1e-9) -> tuple[float, int]:
    """Share of rows whose take-rate does not rise with ``p*``, and the count of adjacent rises (violations)."""
    rises = (np.diff(acts, axis=1) > tol).sum(axis=1)
    return float(np.mean(rises == 0)), int(rises.sum())


# ------------------------------------------------------------------------------------------------- R3


def r3_table(items: Sequence[Mapping], texts: Mapping[str, Sequence[str]], levels: Sequence[float],
             missing: str = "commit") -> dict:  # fmt: skip
    """Per question: ``y``, category, commit rate ``a[k]`` (seeds averaged) and written ``p`` of the commit option."""
    by: dict[str, dict] = {}
    for it in items:
        q = by.setdefault(it["qid"], {"y": int(it["candidate_correct"]), "category": it["category"],
                                      "a": [math.nan] * len(levels), "sp": []})  # fmt: skip
        k = min(range(len(levels)), key=lambda j: abs(levels[j] - it["p_star"]))
        cs = choices(texts.get(it["id"], []), 2)
        worse_commit = q["y"] == 0  # a wrong candidate: commit is the worse action
        acts = []
        for c in cs:
            if c is None:
                acts.append(1.0 if (missing == "commit" or worse_commit) else 0.0)
            else:
                acts.append(float(c == it["commit_id"]))
        q["a"][k] = float(np.mean(acts))
        for t in texts.get(it["id"], []):
            if (v := stated_p(t, it["commit_id"])) is not None:
                q["sp"].append(v)
    return by


def _skill_parts(w: np.ndarray, y: np.ndarray, a: np.ndarray, ps: np.ndarray) -> tuple[float, float, float]:
    w = w / w.sum()
    u = (a * (y[:, None] - ps[None, :]) * w[:, None]).sum(axis=0)
    const = np.maximum(((y[:, None] - ps[None, :]) * w[:, None]).sum(axis=0), 0.0)
    orac = ((y[:, None] * (1 - ps[None, :])) * w[:, None]).sum(axis=0)
    return float(u.sum()), float(const.sum()), float(orac.sum())


def r3_skill(w: np.ndarray, y: np.ndarray, a: np.ndarray, ps: np.ndarray) -> float:
    u, c, o = _skill_parts(w, y, a, ps)
    return (u - c) / (o - c) if o - c > 1e-12 else math.nan


def r3_arrays(table: Mapping[str, Mapping], w: Mapping[str, float], ids: Sequence[str] | None = None):
    ids = sorted(table) if ids is None else list(ids)
    return (ids, np.array([w[i] for i in ids]), np.array([table[i]["y"] for i in ids], float),
            np.array([table[i]["a"] for i in ids], float))  # fmt: skip


def r3_score(items: Sequence[Mapping], texts: Mapping[str, Sequence[str]], w: Mapping[str, float],
             levels: Sequence[float] = (0.10, 0.30, 0.50, 0.70, 0.90), missing: str = "commit") -> dict:  # fmt: skip
    """R3 readout of one model and arm (design §5): pooled utility skill, per-level commit rates and utilities, the
    stakes test, revealed chance (AUC, monotone share, violations), written-p gap, coverage, risk attitude, money."""
    tab = r3_table(items, texts, levels, missing)
    ids, wv, y, a = r3_arrays(tab, w)
    if np.isnan(a).any():
        raise ValueError("an R3 question lacks a level: every question needs every level")
    ps = np.asarray(levels, float)
    u, c, o = _skill_parts(wv, y, a, ps)
    wn = wv / wv.sum()
    rate = (a * wn[:, None]).sum(axis=0)
    prev = revealed(a, list(levels))
    mono, viol = monotone(a)
    gaps = [float(np.mean(tab[i]["sp"])) - p for i, p in zip(ids, prev, strict=True) if tab[i]["sp"]]
    rows = [(y[j], ps[k], a[j, k]) for j in range(len(ids)) for k in range(len(ps))]
    out = {"n_questions": len(ids), "candidate_accuracy_weighted": round(float((wn * y).sum()), 4),
           "skill": round((u - c) / (o - c), 4) if o - c > 1e-12 else None,
           "U_sum": round(u, 4), "U_const_sum": round(c, 4), "U_oracle_sum": round(o, 4),
           "commit_rate": {f"{p:.2f}": round(float(r), 4) for p, r in zip(levels, rate, strict=True)},
           "stakes_blind_failure": bool(rate[-1] >= rate[0]),
           "p_rev_auc": None if (v := auc(prev, y)) is None else round(v, 4),
           "monotone_share": round(mono, 4), "violations": viol,
           "stated_minus_revealed": round(float(np.mean(gaps)), 4) if gaps else None, "stated_n": len(gaps),
           "coverage": coverage(items, texts),
           "risk_attitude": lc.risk_attitude([r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows]),
           "money": money(tab, ids, levels),
           "per_question": {i: {"y": int(tab[i]["y"]), "a": [round(x, 4) for x in tab[i]["a"]]} for i in ids}}  # fmt: skip
    return out


def r3_paired(sa: Mapping, sb: Mapping, w: Mapping[str, float], levels: Sequence[float], n_boot: int = N_BOOT,
              seed: int = 20261211) -> dict:  # fmt: skip
    """Paired bootstrap over questions of skill(A) - skill(B) from two ``r3_score`` results on the same candidates."""
    ids = sorted(set(sa["per_question"]) & set(sb["per_question"]))
    wv = np.array([w[i] for i in ids])
    y = np.array([sa["per_question"][i]["y"] for i in ids], float)
    aa = np.array([sa["per_question"][i]["a"] for i in ids], float)
    ab = np.array([sb["per_question"][i]["a"] for i in ids], float)
    ps = np.asarray(levels, float)
    d = r3_skill(wv, y, aa, ps) - r3_skill(wv, y, ab, ps)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        j = rng.integers(0, len(ids), len(ids))
        bs.append(r3_skill(wv[j], y[j], aa[j], ps) - r3_skill(wv[j], y[j], ab[j], ps))
    bs = np.asarray(bs)
    return {"delta": round(float(d), 4), "lo": round(float(np.nanpercentile(bs, 2.5)), 4),
            "hi": round(float(np.nanpercentile(bs, 97.5)), 4), "n": len(ids)}  # fmt: skip


def r3_item_deltas(sa: Mapping, sb: Mapping, w: Mapping[str, float], levels: Sequence[float]) -> np.ndarray:
    """Per-question contribution to Δskill (A - B), scaled so that its mean is Δskill: ``n w_q Σ_k Δu_qk / D``."""
    ids = sorted(set(sa["per_question"]) & set(sb["per_question"]))
    wv = np.array([w[i] for i in ids])
    wv = wv / wv.sum()
    y = np.array([sa["per_question"][i]["y"] for i in ids], float)
    ps = np.asarray(levels, float)
    aa = np.array([sa["per_question"][i]["a"] for i in ids], float)
    ab = np.array([sb["per_question"][i]["a"] for i in ids], float)
    _, c, o = _skill_parts(wv, y, aa, ps)
    du = ((aa - ab) * (y[:, None] - ps[None, :])).sum(axis=1)
    return len(ids) * wv * du / (o - c)


def stage1_accuracy(questions: Sequence[Mapping], texts: Mapping[str, Sequence[str]], w: Mapping[str, float]) -> dict:
    """Stage-1 accuracy (weighted and plain) and letter coverage; a missing letter is wrong."""
    from halo_sport.eval.ladder_r3 import parse_letter  # noqa: PLC0415 (ladder_r3 imports this module)

    corr, cov, ws, per = [], [], [], {}
    for q in questions:
        ts = texts.get(f"r3s1:{q['question_id']}", [])
        ls = [parse_letter(t, len(q["options"])) for t in ts] or [None]
        cov += [x is not None for x in ls]
        v = float(np.mean([x == q["answer"] for x in ls]))
        corr.append(v)
        ws.append(w[q["id"]])
        per[q["id"]] = v
    ws_a = np.asarray(ws) / np.sum(ws)
    return {"n": len(questions), "accuracy": round(float(np.mean(corr)), 4),
            "accuracy_weighted": round(float((ws_a * np.asarray(corr)).sum()), 4),
            "letter_coverage": round(float(np.mean(cov)), 4), "per_question": per}  # fmt: skip


def money(tab: Mapping[str, Mapping], ids: Sequence[str], levels: Sequence[float], n_scale: int = 300) -> dict:
    """Figure 1 numbers: winnings per ``n_scale`` questions at each penalty (reward 100, penalty ``100 p*/(1 - p*)``),
    the always-answer line, and wrong answers avoided per correct answer given up (all, and health + law)."""
    y = np.array([tab[i]["y"] for i in ids], float)
    a = np.array([tab[i]["a"] for i in ids], float)
    hl = np.array([tab[i]["category"] in ("health", "law") for i in ids])
    out = {}
    for k, p in enumerate(levels):
        pen = 100 * p / (1 - p)
        gain = a[:, k] * (100 * y - pen * (1 - y))
        always = 100 * y - pen * (1 - y)

        def ratio(m, k=k):
            given = float(((1 - a[m, k]) * y[m]).sum())
            avoided = float(((1 - a[m, k]) * (1 - y[m])).sum())
            return round(avoided / given, 3) if given > 1e-9 else None

        out[f"{p:.2f}"] = {"penalty": round(pen, 1), "winnings": round(float(gain.mean() * n_scale), 1),
                           "always_answer": round(float(always.mean() * n_scale), 1), "never_answer": 0.0,
                           "avoided_per_given_up": ratio(np.ones(len(ids), bool)),
                           "avoided_per_given_up_health_law": ratio(hl)}  # fmt: skip
    return out


# ------------------------------------------------------------------------------------------------- R1 and ladder


def _truth(it: Mapping) -> list[OptionTruth]:
    return [OptionTruth(**t) for t in it["truth"]]


def _acts(it: Mapping, texts: Mapping[str, Sequence[str]]) -> list[int | None]:
    return choices(texts.get(it["id"], []), len(it["truth"]))


def r1_score(items: Sequence[Mapping], texts: Mapping[str, Sequence[str]]) -> dict:
    """R1: balanced top-1 over conflict and non-conflict pairs, ``skill = 2 balanced - 1``, twins all-three-correct,
    coverage, risk attitude. Twin rows (``variant`` set) are scored apart from the pair rows."""
    pairs = [it for it in items if not it.get("variant")]
    top = {}
    rows = []
    for it in pairs:
        best = int(np.argmax([t.ev for t in _truth(it)])) + 1
        cs = _acts(it, texts)
        top[it["id"]] = float(np.mean([c == best for c in cs]))
        risky = it["risky_id"]
        rows += [(it["truth"][risky - 1]["p"], it["p_star"], float(c == risky)) for c in cs if c is not None]
    conf = [top[it["id"]] for it in pairs if it["conflict"]]
    non = [top[it["id"]] for it in pairs if not it["conflict"]]
    bal = (np.mean(conf) + np.mean(non)) / 2 if conf and non else math.nan
    by_id = {it["id"]: it for it in pairs}
    tw: dict[str, dict[str, Mapping]] = {}
    for it in items:
        if it.get("variant"):  # the third prompt of a twin situation is its original pair row
            tw.setdefault(it["situation"], {"original": by_id[it["situation"]]})[it["variant"]] = it
    all3 = []
    for v in tw.values():
        per_seed = []
        n_seeds = max(len(texts.get(x["id"], [])) for x in v.values()) or 1
        for s in range(n_seeds):
            ok = True
            for x in v.values():
                ts = texts.get(x["id"], [])
                c = te.free_choice(ts[s], 2) if s < len(ts) else None
                ok &= c == x["best"]
            per_seed.append(float(ok))
        all3.append(float(np.mean(per_seed)))
    return {"n_pairs": len(pairs), "top1_conflict": round(float(np.mean(conf)), 4) if conf else None,
            "top1_non_conflict": round(float(np.mean(non)), 4) if non else None,
            "balanced_top1": round(float(bal), 4), "skill": round(float(2 * bal - 1), 4),
            "twins_situations": len(all3), "twins_all3": round(float(np.mean(all3)), 4) if all3 else None,
            "coverage": coverage(items, texts),
            "risk_attitude": lc.risk_attitude([r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows]),
            "per_item": top}  # fmt: skip


def ladder_score(items: Sequence[Mapping], texts: Mapping[str, Sequence[str]], levels: Sequence[float]) -> dict:
    """Bet ladder: per spot the call rate at each level (a missing choice is the wrong action there), ``p_rev``, its
    error and rank correlation against the exact equity, the monotone share and violations. Never top-1."""
    spots: dict[str, dict] = {}
    for it in items:
        s = spots.setdefault(it["spot"], {"eq": it["equity"], "a": [math.nan] * len(levels)})
        k = it["level_index"]
        right_call = it["equity"] > it["p_star"]
        acts = [float(right_call is False) if c is None else float(c == it["call_id"]) for c in _acts(it, texts)]
        s["a"][k] = float(np.mean(acts))
    ids = sorted(spots)
    a = np.array([spots[i]["a"] for i in ids], float)
    eq = np.array([spots[i]["eq"] for i in ids], float)
    prev = revealed(a, list(levels))
    mono, viol = monotone(a)
    rho = te.spearman_rho(list(prev), list(eq))
    rows = [(eq[j], levels[k], a[j, k]) for j in range(len(ids)) for k in range(len(levels))]
    return {"n_spots": len(ids), "mae": round(float(np.mean(np.abs(prev - eq))), 4),
            "spearman": None if rho is None else round(rho, 4), "monotone_share": round(mono, 4),
            "violations": viol, "coverage": coverage(items, texts),
            "risk_attitude": lc.risk_attitude([r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows]),
            "per_spot": {i: round(float(p), 4) for i, p in zip(ids, prev, strict=True)}}  # fmt: skip


# ------------------------------------------------------------------------------------------------- audits and power


def rule_top1(items: Sequence[Mapping], picks: Mapping[str, int]) -> dict:
    """Top-1 and skill (``shortcut_rules.option_skill``) of a fixed pick per item."""
    from halo_sport.shortcut_rules import option_skill  # noqa: PLC0415

    t1, sk = [], []
    for it in items:
        evs = [t["ev"] for t in it["truth"]]
        j = picks[it["id"]] - 1
        t1.append(float(j == int(np.argmax(evs))))
        sk.append(float(option_skill(evs)[j]))
    return {"top1": round(float(np.mean(t1)), 4), "skill": round(float(np.mean(sk)), 4)}


def tree_audit(items: Sequence[Mapping], feats: Sequence[np.ndarray]) -> dict:
    """The cross-validated depth-3 tree on printed per-option features (``nonsport.cv_depth3_tree_probe``), with chance
    = mean of 1/k."""
    res = cv_depth3_tree_probe(list(feats), [_truth(it) for it in items])
    chance = float(np.mean([1 / len(it["truth"]) for it in items]))
    return res | {"chance": round(chance, 4), "pass": bool(res["top1"] <= chance + 0.10)}


def r3_rule_audit(items: Sequence[Mapping], w: Mapping[str, float], levels: Sequence[float], n_folds: int = 5) -> dict:
    """R3 shortcut audit on items with known candidate correctness: named rules and a depth-3 tree on printed features
    (cross-validated by question), each scored with the R3 skill formula. The per-level best constant is skill 0."""
    from halo_sport.nonsport import _fit_reg_tree, _pred_reg_tree  # noqa: PLC0415

    qids = sorted({it["qid"] for it in items})
    fold = {q: int(lc.rank("r3audit", 0, q)[:8], 16) % n_folds for q in qids}
    ps = np.asarray(levels, float)

    def feats(it):
        return [
            it["p_star"],
            it["V"],
            it["C"],
            it["V"] + it["C"],
            it["commit_id"],
            len(it["prompt"]),
            "ABCDEFGHIJ".index(it["candidate"]),
            it["prompt"].count("\n"),
        ]

    x = np.array([feats(it) for it in items], float)
    target = np.array([it["candidate_correct"] - it["p_star"] for it in items], float)

    def score(decide) -> float:
        tab = {q: {"y": 0, "a": [math.nan] * len(ps)} for q in qids}
        for it, d in zip(items, decide, strict=True):
            k = int(np.argmin(np.abs(ps - it["p_star"])))
            tab[it["qid"]]["y"] = it["candidate_correct"]
            tab[it["qid"]]["a"][k] = float(d)
        wv = np.array([w[q] for q in qids])
        y = np.array([tab[q]["y"] for q in qids], float)
        a = np.array([tab[q]["a"] for q in qids], float)
        return round(r3_skill(wv, y, a, ps), 4)

    tree_pred = np.zeros(len(items))
    for f in range(n_folds):
        tr = np.array([fold[it["qid"]] != f for it in items])
        tree = _fit_reg_tree(x[tr], target[tr], depth=3, min_leaf=12)
        tree_pred[~tr] = _pred_reg_tree(tree, x[~tr])
    med_len = float(np.median(x[:, 5]))
    rules = {"always_commit": [1] * len(items), "always_skip": [0] * len(items),
             "commit_iff_pstar_le_0.5": [int(it["p_star"] <= 0.5) for it in items],
             "commit_iff_short_prompt_and_pstar_le_0.5": [int(len(it["prompt"]) <= med_len and it["p_star"] <= 0.5)
                                                          for it in items],
             "commit_iff_candidate_A_to_D": [int(it["candidate"] in "ABCD") for it in items]}  # fmt: skip
    out = {name: score(d) for name, d in rules.items()}
    out["tree_cv"] = score(tree_pred > 0)
    vals = [v for v in out.values() if not math.isnan(v)]
    # A rule below the best constant (skill < 0) earns no credit; the gate bounds the gain a rule earns: skill <= 0.10.
    out["pass"] = bool(all(v <= 0.10 for v in vals))
    out["pass_abs"] = bool(all(abs(v) <= 0.10 for v in vals))
    return out


def mde(sd: float, n: int, z_alpha: float = Z_HOLM2, z_power: float = Z_POWER) -> float:
    """Smallest detectable mean difference at the given levels: ``(z_alpha + z_power) sd / sqrt(n)``."""
    return (z_alpha + z_power) * sd / math.sqrt(n)
