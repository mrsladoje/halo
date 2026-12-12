"""Phase 4 Step 3, Step 1: prefilter report and locked weights for pools v4c and v4b on sft-v5g.

Reads the combined prefilter answers (ids 'v4b|<id>' for all 1,711 v4b rows, 'v4c|<id>' for the 900 re-rendered v4c
stakes rows; v4c plain rows are byte-identical to v4b plain rows and take the v4b answers). Per pool:
  - validity overall, per row type / family, descriptor and opaque rows separately;
  - useful share on the training split (choice spread >= 0.05 with >= 6 valid answers);
  - raw within-group variance shares of the 6 parts under the PRD weights (diag), 95% bootstrap CIs over groups;
  - invalid answers as a 7th part: their share of summed squared advantage under the solved full-arm R (R = -1 when
    invalid, dr_grpo advantage R - group mean, degenerate groups dropped);
  - group masking overlap between full and choice_only (a group trains when its R has spread, invalid -1 included);
  - eligibility (valid >= 0.99 on all rows, useful >= 0.60 on training rows) and the weights of the frozen rule
    (rlv3_design_v5g.md, Step 1), with the pilot 778 fallback.

  uv run --no-project --with numpy --with scipy python -m halo_sport.jobs.p4_prefilter_v5g \
      --answers <prefilter.seed42.jsonl> --items <prefilter_in/prefilter.jsonl> --v4b <data/pool_v4b> \
      --v4c <data/pool_v4c> --out <json>
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from halo_sport.jobs import build_pool_v4 as v4

PRD = np.array(v4.PRD_WEIGHTS)
PILOT778 = {"choice": 0.1187, "p": 0.2158, "vc": 0.3325, "why": 0.2190, "arith": 0.0674, "audit": 0.0466}
PILOT778_CHOICE = 0.2156
NB = 2000


def _load(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def grade_all(item: dict, answers: list[dict]) -> list[dict]:
    from halo_sport import evaluate as core  # noqa: PLC0415

    out = []
    for a in answers:
        g = core.grade(item, a["text"], a.get("finish_reason"))
        out.append({"valid": bool(g["valid"]), "parts": [float(g[p]) for p in v4.PARTS] if g["valid"] else None,
                    "reason": g.get("reason")})  # fmt: skip
    return out


def rewards(gr: list[dict], w: np.ndarray) -> np.ndarray:
    return np.array([float(np.dot(w, g["parts"])) if g["valid"] else -1.0 for g in gr])


def boot_shares(groups: list[np.ndarray], w: np.ndarray, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    n = len(groups)
    est = v4.variance_shares(groups, w)
    bs = []
    for _ in range(NB):
        idx = rng.integers(0, n, n)
        bs.append(v4.variance_shares([groups[i] for i in idx], w))
    bs = np.array(bs)
    lo, hi = np.nanpercentile(bs, 2.5, axis=0), np.nanpercentile(bs, 97.5, axis=0)
    return {p: {"share": round(float(e), 5), "lo": round(float(a), 5), "hi": round(float(b), 5)}
            for p, e, a, b in zip(v4.PARTS, est, lo, hi, strict=True)}  # fmt: skip


def solve(groups: list[np.ndarray]) -> dict:
    rep = v4.share_report(groups)
    d = rep["scaled_diag"]
    full = np.array([d["effective_weights_normalized"][k] for k in v4.WEIGHT_NAMES])
    choice = float(d["choice_only_vs_normalized"]["w_choice_mean_sd"])
    # minus-audit: audit 0, the other five at the PRD shares renormalized, normalized to sum 1, SD-matched if possible
    w5 = PRD.copy()
    w5[5] = 0.0
    s5, info5 = v4.solve_scales(groups, w5)
    e5 = w5 * s5
    e5 = e5 / e5.sum()
    sd_full = v4.total_sd(groups, full)["mean_sd"]
    sd5 = v4.total_sd(groups, e5)["mean_sd"]
    k = sd_full / sd5 if sd5 > 0 else math.nan
    if k <= 1.0:
        e5m, how = e5 * k, f"SD-matched (x{k:.4f}, sum {k:.4f})"
    else:
        e5m, how = e5, f"sum 1 (SD match needs x{k:.4f} > 1: SD ratio {sd5 / sd_full:.4f} of full)"
    return {"full": full, "choice": choice, "minus_audit": e5m, "minus_audit_how": how,
            "full_sd": sd_full, "minus_audit_sd": v4.total_sd(groups, e5m)["mean_sd"],
            "shares_after_diag": d["shares_diag"], "shares_after_cov": d["shares_cov"],
            "minus_audit_shares_diag": dict(zip(v4.PARTS, v4.variance_shares(groups, e5m).tolist(), strict=True)),
            "solver": d["solver"], "report": rep}  # fmt: skip


def pool_report(name: str, items: dict, grades: dict, meta: dict) -> dict:
    ids = list(meta)
    tr = [i for i in ids if meta[i]["split_selected"] == "train"]
    n_ans = sum(len(grades[i]) for i in ids)
    n_val = sum(g["valid"] for i in ids for g in grades[i])

    def vshare(pred) -> dict:
        xs = [g["valid"] for i in ids if pred(meta[i]) for g in grades[i]]
        return {"answers": len(xs), "valid": round(float(np.mean(xs)), 4) if xs else None}

    by_type = {"plain": vshare(lambda m: m["type"] == "plain")}
    for fam in sorted({m["family"] for m in meta.values() if m["type"] == "stakes"}):
        by_type[f"stakes:{fam}"] = vshare(lambda m, f=fam: m["type"] == "stakes" and m["family"] == f)
    by_type["stakes:descriptor_rows"] = vshare(lambda m: m["type"] == "stakes" and bool(m.get("descriptors")))
    by_type["stakes:no_descriptor"] = vshare(lambda m: m["type"] == "stakes" and not m.get("descriptors"))
    by_type["stakes:opaque"] = vshare(lambda m: m["type"] == "stakes" and bool(m.get("opaque")))
    by_type["stakes:scaled"] = vshare(lambda m: m["type"] == "stakes" and m.get("scale", 1.0) != 1.0)
    groups_info = {}
    for i in ids:
        gr = grades[i]
        m = np.array([g["parts"] for g in gr if g["valid"]], dtype=float).reshape(-1, len(v4.PARTS))
        nv = len(m)
        groups_info[i] = {"parts": m, "valid": nv, "answers": len(gr),
                          "choice_spread": float(m[:, 0].std()) if nv >= 2 else 0.0}  # fmt: skip
    useful_tr = float(np.mean([v4.useful(groups_info[i]) for i in tr]))
    gs_tr = [groups_info[i]["parts"] for i in tr if groups_info[i]["valid"] >= v4.MIN_VALID]
    raw = boot_shares(gs_tr, PRD)
    sol = solve(gs_tr)
    # invalid answers as a 7th part and masking overlap, under the solved full-arm R and the matched choice-only R
    wc = np.array([sol["choice"], 0, 0, 0, 0, 0])
    sq_all = sq_inv = 0.0
    mask = Counter()
    for i in tr:
        gr = grades[i]
        rf, rc = rewards(gr, sol["full"]), rewards(gr, wc)
        uf, uc = rf.std() > 1e-12, rc.std() > 1e-12
        mask["both" if uf and uc else "full_only" if uf else "choice_only" if uc else "neither"] += 1
        if uf:
            adv = rf - rf.mean()
            sq_all += float(np.sum(adv**2))
            sq_inv += float(np.sum(adv[[not g["valid"] for g in gr]] ** 2))
    fails = []
    fw = dict(zip(v4.WEIGHT_NAMES, sol["full"].tolist(), strict=True))
    if max(fw.values()) > 0.45:
        fails.append(f"max normalized weight {max(fw.values()):.4f} > 0.45 ({max(fw, key=fw.get)})")
    if fw["choice"] < 0.09:
        fails.append(f"choice {fw['choice']:.4f} < 0.09")
    for p in v4.PARTS:
        if raw[p]["lo"] <= 1e-6:
            fails.append(f"{p} raw-share CI includes 0 (lo {raw[p]['lo']})")
    fallback = bool(fails)
    if fallback:
        w778 = np.array([PILOT778[k] for k in v4.WEIGHT_NAMES])
        w778m = w778.copy()
        w778m[5] = 0.0
        weights = {"v3-full": PILOT778, "v3-choice": {"choice": PILOT778_CHOICE},
                   "v3-full-minus-audit": dict(zip(v4.WEIGHT_NAMES, w778m.tolist(), strict=True))}  # fmt: skip
        realized = {"full_diag": dict(zip(v4.PARTS, v4.variance_shares(gs_tr, w778).tolist(), strict=True)),
                    "full_cov": dict(zip(v4.PARTS, v4.variance_shares(gs_tr, w778, cov=True).tolist(), strict=True)),
                    "minus_audit_diag": dict(zip(v4.PARTS, v4.variance_shares(gs_tr, w778m).tolist(), strict=True))}  # fmt: skip
    else:
        weights = {"v3-full": fw, "v3-choice": {"choice": sol["choice"]},
                   "v3-full-minus-audit": dict(zip(v4.WEIGHT_NAMES, sol["minus_audit"].tolist(), strict=True))}  # fmt: skip
        realized = {"full_diag": sol["shares_after_diag"], "full_cov": sol["shares_after_cov"],
                    "minus_audit_diag": sol["minus_audit_shares_diag"]}  # fmt: skip
    weights = {a: {k: round(float(v), 4) for k, v in w.items()} for a, w in weights.items()}
    reasons = Counter(str(g["reason"]).split(":")[0][:60] for i in ids for g in grades[i] if not g["valid"])
    return {
        "pool": name, "rows": len(ids), "train_rows": len(tr), "answers": n_ans,
        "valid": round(n_val / n_ans, 4), "valid_by_type": by_type, "invalid_reasons": dict(reasons.most_common(12)),
        "useful_share_train": round(useful_tr, 4), "groups_train_ge6_valid": len(gs_tr),
        "eligible": bool(n_val / n_ans >= 0.99 and useful_tr >= 0.60),
        "raw_shares_prd_diag_ci": raw,
        "invalid_share_sq_adv_full": round(sq_inv / sq_all, 4) if sq_all else None,
        "masking_train_groups": dict(mask),
        "solved": {"full": dict(zip(v4.WEIGHT_NAMES, np.round(sol["full"], 4).tolist(), strict=True)),
                   "choice": round(sol["choice"], 4),
                   "minus_audit": dict(zip(v4.WEIGHT_NAMES, np.round(sol["minus_audit"], 4).tolist(), strict=True)),
                   "minus_audit_how": sol["minus_audit_how"], "full_mean_sd": round(sol["full_sd"], 5),
                   "minus_audit_mean_sd": round(sol["minus_audit_sd"], 5),
                   "shares_after_diag": {k: round(v, 4) for k, v in sol["shares_after_diag"].items()},
                   "shares_after_cov": {k: round(v, 4) for k, v in sol["shares_after_cov"].items()}},
        "fallback": fallback, "fallback_reasons": fails, "weights": weights,
        "realized_shares": {a: {k: round(v, 4) for k, v in s.items()} for a, s in realized.items()},
    }  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", type=Path, required=True)
    ap.add_argument("--items", type=Path, required=True)
    ap.add_argument("--v4b", type=Path, required=True)
    ap.add_argument("--v4c", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    items = {r["id"]: r for r in _load(a.items)}
    ans = {r["id"]: r["answers"] for r in _load(a.answers)}
    missing = sorted(set(items) - set(ans))
    assert not missing, f"{len(missing)} prompts without answers"
    grades = {i: grade_all(items[i], ans[i]) for i in items}
    out = {}
    for name, d in (("v4c", a.v4c), ("v4b", a.v4b)):
        meta = {m["id"]: m for m in _load(d / "pool_meta.jsonl")}
        g = {}
        for i, m in meta.items():
            key = f"v4c|{i}" if name == "v4c" and m["type"] == "stakes" else f"v4b|{i}"
            assert key in grades, key
            if name == "v4c" and m["type"] == "stakes":
                assert items[key]["prompt"] != items[f"v4b|{i}"]["prompt"], key
            g[i] = grades[key]
        out[name] = pool_report(name, items, g, meta)
    out["rule"] = "rlv3_design_v5g.md Step 1 (frozen before the prefilter result)"
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    for name in ("v4c", "v4b"):
        r = out[name]
        print(f"== {name}: valid {r['valid']} useful(train) {r['useful_share_train']} eligible {r['eligible']} "  # noqa: T201
              f"groups {r['groups_train_ge6_valid']} invalid share sq adv {r['invalid_share_sq_adv_full']}")
        print("   valid by type", {k: v["valid"] for k, v in r["valid_by_type"].items()})  # noqa: T201
        print("   raw shares (PRD w, diag)", {k: (v["share"], v["lo"], v["hi"]) for k, v in r["raw_shares_prd_diag_ci"].items()})  # noqa: T201
        print("   solved", r["solved"]["full"], "choice", r["solved"]["choice"], "minus_audit", r["solved"]["minus_audit"],  # noqa: T201
              r["solved"]["minus_audit_how"])
        print("   masking", r["masking_train_groups"], "fallback", r["fallback"], r["fallback_reasons"])  # noqa: T201
        print("   WEIGHTS", json.dumps(r["weights"]))  # noqa: T201
        print("   realized", r["realized_shares"])  # noqa: T201


if __name__ == "__main__":
    main()
