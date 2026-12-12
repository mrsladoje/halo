"""Phase 4 Step 3, Step 3: the scripted Pool Rule on checkpoint 60 of the seed-404 probes (rlv3_design_v5g.md).

Per probe, vs the parent sft-v5g (paired, same items, scene-clustered bootstrap):
  retention: no drop > 0.03 with the paired 95% CI excluding 0 on the suites the power audit keeps (copy5d, copy5e,
             copy_fresh3 if kept, proxy_dice top-1); copy_fresh2 (and any report-only suite) shown, not deciding;
  Gate 2 green (every measurable check; rho_below_base is not measurable on this base and is the documented exception);
  valid >= 0.99 (mean of the training-log valid over steps 1-60);
  verdict follow-edit > 0.60 (shared_prefix);
  NOT (paired dev skill diff < -0.02 with its 95% CI excluding 0).
Pool: v4c if its probe is acceptable, else v4b, else STOP (candidate v5g).

    python -m halo_sport.jobs.p4_pool_rule --ev data/phase4/ev_s3 --cf-man .. --cf2-man .. --cf3-man .. \
        --power data/phase4/step3/power_audit.json --parent "g2:..,s2:..,c5e:..,cf2:..,sp:..,cf3:..,dx:.." \
        --probe "v4c=g2:..,...;log=<trainer log>" --probe "v4b=..." --out pool_rule.json
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from halo_sport.eval import schema_suite as ss
from halo_sport.jobs import dice_lenient as dl
from halo_sport.jobs.p4_stop1_table import boot_scene_paired
from halo_sport.jobs.p4_v5g_table import model_row, paired_items

DROP = 0.03
VERDICT_MIN = 0.60
DEV_FLOOR = -0.02
VALID_MIN = 0.99


def _spec(s: str) -> dict:
    return {k: Path(v) for k, v in (x.split(":", 1) for x in s.split(",") if x)}


def train_valid(log: Path, upto: int = 60) -> dict:
    v = {}
    for m in re.finditer(r"^STEP (\d+) .*?\bvalid=([0-9.eE+-]+)", log.read_text(errors="ignore"), re.M):
        if int(m.group(1)) <= upto:
            v[int(m.group(1))] = float(m.group(2))
    return {"mean": round(float(np.mean(list(v.values()))), 4) if v else None, "steps": len(v),
            "min": min(v.values()) if v else None}  # fmt: skip


def dx_items(ev: Path, raw: Path, name: str) -> dict:
    items = {json.loads(x)["id"]: json.loads(x) for x in (ev / "dx" / f"{name}.jsonl").read_text().splitlines() if x}
    per: dict = {}
    for f in sorted(raw.glob(f"{name}.seed*.jsonl")):
        for x in f.read_text().splitlines():
            rec = json.loads(x)
            if rec["id"] in items:
                per.setdefault(rec["id"], []).extend(dl.score_fixed(items[rec["id"]], t) for t in dl._answers(rec))
    return {i: {"top1": float(np.mean([a["top1"] for a in per[i]])) if per.get(i) else 0.0,
                "readable": float(np.mean([a["full_coverage"] for a in per[i]])) if per.get(i) else 0.0}
            for i in items}  # fmt: skip


def extra(spec: dict, ev: Path) -> dict:
    out: dict = {}
    if "cf3" in spec:
        out["_cf3"] = {k: float(v["copy_complete"]) for k, v in ss.per_copy(ev / "cf3", spec["cf3"]).items()}
        out["cf3"] = round(float(np.mean(list(out["_cf3"].values()))), 4)
    if "dx" in spec:
        x = dx_items(ev, spec["dx"], "dicex")
        out["_dicex"] = {k: v["top1"] for k, v in x.items()}
        out["dicex_top1"] = round(float(np.mean(list(out["_dicex"].values()))), 4)
        out["dicex_readable"] = round(float(np.mean([v["readable"] for v in x.values()])), 4)
        c = dx_items(ev, spec["dx"], "dc32")
        by: dict = {}
        for k, v in c.items():
            sid, var = k.rsplit(":", 1)
            by.setdefault(sid, {})[var] = v["top1"]
        out["dc32"] = {"all3_correct": round(float(np.mean([all(x >= 0.5 for x in d.values()) for d in by.values()])), 4),
                       **{f"{var}_top1": round(float(np.mean([d[var] for d in by.values()])), 4)
                          for var in ("original", "crossing", "control")}, "cost_blind_all3": 0.0, "n": len(by)}  # fmt: skip
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ev", type=Path, required=True)
    ap.add_argument("--cf-man", type=Path, required=True)
    ap.add_argument("--cf2-man", type=Path, required=True)
    ap.add_argument("--cf3-man", type=Path, required=True)
    ap.add_argument("--power", type=Path, required=True)
    ap.add_argument("--parent", required=True)
    ap.add_argument("--probe", action="append", required=True, help="label=spec;log=<path>")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    power = json.loads(a.power.read_text())["suites"]
    kept = {s for s, v in power.items() if v["retention"] == "kept"}
    ps = _spec(a.parent)
    parent = model_row(ps, a, None) | extra(ps, a.ev)
    res = {"rule": __doc__.split("\n\n")[1], "kept_suites": sorted(kept), "parent": {}, "probes": {}}
    res["parent"] = {k: v for k, v in parent.items() if not k.startswith("_")}
    for p in a.probe:
        label, rest = p.split("=", 1)
        sp, log = rest.split(";log=")
        spec = _spec(sp)
        row = model_row(spec, a, parent) | extra(spec, a.ev)
        ret = {"copy5d": row.get("copy5d_vs_v5d"), "copy5e": row.get("copy5e_vs_v5d"),
               "proxy_dice_top1": row.get("dice_top1_vs_v5d")}  # fmt: skip
        if "_cf3" in row and "_cf3" in parent:
            ret["copy_fresh3"] = boot_scene_paired(row["_cf3"], parent["_cf3"])
        if "_cf2_copy_complete" in row:
            ret["copy_fresh2"] = row["cf2_vs_v5d"]["all:copy_complete"]
        if "_dicex" in row and "_dicex" in parent:
            ret["dicex_top1"] = paired_items(row["_dicex"], parent["_dicex"])
        fails = []
        for s, d in ret.items():
            if d is None:
                if s in kept:
                    fails.append(f"retention:{s}:missing")
                continue
            d["drop_fails"] = bool(d["delta"] < -DROP and d["hi"] < 0)
            d["decides"] = s in kept
            if d["decides"] and d["drop_fails"]:
                fails.append(f"retention:{s}")
        g2_fails = [f for f in row.get("gate2_fails", []) if f != "rho_below_base"]
        if row.get("gate2_green") is None or g2_fails:
            fails.append(f"gate2:{g2_fails}")
        tv = train_valid(Path(log))
        if tv["mean"] is None or tv["mean"] < VALID_MIN:
            fails.append(f"valid:{tv['mean']}")
        if not (row.get("verdict_follow_edit") or 0) > VERDICT_MIN:
            fails.append(f"verdict:{row.get('verdict_follow_edit')}")
        dv = row.get("dev_skill_vs_v5d")
        if dv is None or (dv["diff"] < DEV_FLOOR and dv["ci95"][1] < 0):
            fails.append(f"dev_skill:{dv}")
        res["probes"][label] = {"acceptable": not fails, "fails": fails, "train_valid": tv, "retention": ret,
                                **{k: v for k, v in row.items() if not k.startswith("_")}}  # fmt: skip
    ok = [x for x in ("v4c", "v4b") if res["probes"].get(x, {}).get("acceptable")]
    res["chosen_pool"] = ok[0] if ok else None
    res["action"] = f"Main Wave on pool_{ok[0]}" if ok else "STOP: no acceptable probe; candidate v5g"
    a.out.write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(json.dumps({"chosen_pool": res["chosen_pool"], "action": res["action"],  # noqa: T201
                      "probes": {k: {"acceptable": v["acceptable"], "fails": v["fails"]} for k, v in res["probes"].items()}},
                     indent=1))  # fmt: skip


if __name__ == "__main__":
    main()
