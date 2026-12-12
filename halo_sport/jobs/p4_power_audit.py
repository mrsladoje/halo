"""Phase 4 Step 3, Step 0 item 6: power / detectable-effect audit of the retention suites on the v5g parent.

The smallest drop a paired 95% CI detects with 80% power is MDE = (z_0.975 + z_0.80) x SD_d / sqrt(n_clusters), with
SD_d the cluster-level SD of the paired difference (candidate - parent). SD_d comes from the RL-vs-parent pairs we have
(pilot 777 checkpoint-60 and pilot 778 checkpoint-60 vs their parent sft-v5d, same scorers, scene-clustered bootstrap
SE x sqrt(clusters)); the larger of the two is used. n_clusters is the v5g suite's scene (or item) count:
  copy5d (scenes), copy5e (scenes), proxy_dice top-1 (items): their own RL SD_d;
  copy_fresh2 / copy_fresh3: no RL pair exists on these suites; the per-item RL SD_d of copy5e (the same scorer, a parent
  far from the floor) is used, with n = scenes (items of a scene fully correlated, the worst case) and n = items
  (independent, the best case); the worst case decides.
A suite whose MDE exceeds 0.10 is report-only for the retention rule.

  python -m halo_sport.jobs.p4_power_audit --out <json> [--cf3-man <copy_fresh3 manifest>]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from halo_sport.eval import schema_suite as ss
from halo_sport.jobs.p4_stop1_table import boot_scene_paired
from halo_sport.jobs.p4_v5g_table import dice_items

D = Path("/Users/admin/Projects/white/data")
P4 = D / "phase4"
EV = P4 / "ev_p4g"
Z = 1.959964 + 0.841621
REF = {"v5d": {"s2": D / "phase3/stage2/eval/s2eval-v5d-1209-175921/s2", "c5e": P4 / "step1/p4-step1-v5e-1210-110935/ev_v5d/c5e",
               "sp": D / "phase3/stage2/eval/s2eval-v5d-1209-175921/sp"},
       "777s60": {"s2": P4 / "stop1/p4-eval777-b-1210-140115/s60/s2", "c5e": P4 / "stop1/p4-eval777-b-1210-140115/s60/cp5e",
                  "sp": P4 / "stop1/p4-eval777-b-1210-140115/s60/sp"},
       "778s60": {"s2": P4 / "stop1/p4-eval778-b-1210-153434/t60/s2", "c5e": P4 / "stop1/p4-eval778-b-1210-153434/t60/cp5e",
                  "sp": P4 / "stop1/p4-eval778-b-1210-153434/t60/sp"}}  # fmt: skip


def _copy(suite: Path, raw: Path) -> dict:
    return {k: float(v["copy_complete"]) for k, v in ss.per_copy(suite, raw).items()}


def sd_from(pair: dict) -> float:
    se = (pair["hi"] - pair["lo"]) / (2 * 1.959964)
    return se * math.sqrt(pair["scenes"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cf2-man", type=Path, default=P4 / "copy_fresh2/manifest.json")
    ap.add_argument("--cf3-man", type=Path, default=None)
    a = ap.parse_args()
    ref = {"copy5d": _copy(EV / "s2", REF["v5d"]["s2"]), "copy5e": _copy(EV / "c5e", REF["v5d"]["c5e"]),
           "dice": {k: v["top1"] for k, v in dice_items(EV, REF["v5d"]["sp"]).items()}}  # fmt: skip
    pairs, sds = {}, {}
    for run in ("777s60", "778s60"):
        r = REF[run]
        c5d = boot_scene_paired(_copy(EV / "s2", r["s2"]), ref["copy5d"])
        c5e = boot_scene_paired(_copy(EV / "c5e", r["c5e"]), ref["copy5e"])
        di = {k: v["top1"] for k, v in dice_items(EV, r["sp"]).items()}
        dd = np.array([di[k] - ref["dice"][k] for k in sorted(ref["dice"])])
        bs = dd[np.random.default_rng(0).integers(0, len(dd), (10000, len(dd)))].mean(1)
        dice = {"delta": round(float(dd.mean()), 4), "lo": round(float(np.percentile(bs, 2.5)), 4),
                "hi": round(float(np.percentile(bs, 97.5)), 4), "n": len(dd), "scenes": len(dd)}  # fmt: skip
        pairs[run] = {"copy5d": c5d, "copy5e": c5e, "proxy_dice_top1": dice}
        for k, v in pairs[run].items():
            sds.setdefault(k, []).append(sd_from(v))
    sd = {k: max(v) for k, v in sds.items()}
    cf2 = json.loads(a.cf2_man.read_text())
    n = {"copy5d": 120, "copy5e": 120, "proxy_dice_top1": 200}
    out = {"method": __doc__.split("\n\n")[1], "z": Z, "ref_pairs_vs_v5d": pairs,
           "sd_d": {k: round(v, 4) for k, v in sd.items()}, "suites": {}}  # fmt: skip
    for k in ("copy5d", "copy5e", "proxy_dice_top1"):
        mde = Z * sd[k] / math.sqrt(n[k])
        out["suites"][k] = {"n_clusters": n[k], "sd_d": round(sd[k], 4), "mde80": round(mde, 4),
                            "retention": "kept" if mde <= 0.10 else "report-only"}  # fmt: skip
    cfs = [("copy_fresh2", cf2["scenes"], cf2["items"])]
    if a.cf3_man and a.cf3_man.exists():
        c3 = json.loads(a.cf3_man.read_text())
        cfs.append(("copy_fresh3", c3["scenes"], c3["items"]))
    for name, sc, it in cfs:
        worst, best = Z * sd["copy5e"] / math.sqrt(sc), Z * sd["copy5e"] / math.sqrt(it)
        out["suites"][name] = {"scenes": sc, "items": it, "sd_d_item_from": "copy5e RL pairs",
                               "mde80_worst_n_scenes": round(worst, 4), "mde80_best_n_items": round(best, 4),
                               "retention": "kept" if worst <= 0.10 else "report-only"}  # fmt: skip
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({"sd_d": out["sd_d"], "suites": out["suites"]}, indent=1))  # noqa: T201


if __name__ == "__main__":
    main()
