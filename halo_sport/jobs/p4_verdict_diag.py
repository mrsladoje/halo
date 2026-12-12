import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, "/Users/admin/halo-private")
from halo_sport.evaluate import truth_of
from halo_sport.reward import audit_fields, audit_score, parse_answer

comp, pool, lo, hi = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
items = {json.loads(ln)["id"]: json.loads(ln) for ln in Path(pool + "/prefilter/prefilter.jsonl").read_text().splitlines()}
meta = {json.loads(ln)["id"]: json.loads(ln) for ln in Path(pool + "/pool_meta.jsonl").read_text().splitlines()}
byp = {items[k]["prompt"].strip(): k for k in items}


def cells(m):
    if m["type"] != "stakes":
        return ["plain"]
    c = ["stakes_all"]
    sc = m.get("scale", 1) not in (1, 1.0, None)
    op = bool(m.get("opaque"))
    de = bool(m.get("descriptors"))
    if not (sc or op or de):
        c.append("stakes_clean")
    if sc:
        c.append("scaled")
    if op:
        c.append("opaque_hinted")
    if de:
        c.append("descriptor")
    if m.get("hint") and not op:
        c.append("named_hinted")
    return c


acc = defaultdict(lambda: defaultdict(list))
for f in sorted(glob.glob(comp + "/completions/*/rank*.parquet")):
    for r in pq.read_table(f).to_pylist():
        s = int(r["step"])
        if not lo <= s <= hi:
            continue
        c = r["completion"]
        k = c.rfind("[assistant]")
        i = byp.get(c[len("[user] ") : k].strip())
        if i is None:
            continue
        truth, listed = truth_of(items[i])
        try:
            a = parse_answer(c[k + len("[assistant]") :].strip(), truth, listed)
        except Exception:
            for cl in cells(meta[i]):
                acc[cl]["valid"].append(0)
            continue
        own = audit_fields(a.estimates)
        evs = [float(e.ev) for e in a.estimates]
        x = {
            "valid": 1,
            "r_audit": audit_score(a.audit, a.estimates, a.choice),
            "verdict_ne_choice": float(a.audit.pick != a.choice),
            "bestev_ne_verdict": float(int(np.argmax(evs)) + 1 != a.audit.pick),
            "bestev_ne_choice": float(int(np.argmax(evs)) + 1 != a.choice),
            "verdict_wrong_own": float(a.audit.verdict != own.verdict),
            "roles_wrong": float((a.audit.safe, a.audit.chal) != (own.safe, own.chal)),
            "ratio_wrong": float(not (abs(a.audit.num - own.num) <= 0.05 and abs(a.audit.den - own.den) <= 0.05)),
            "pbreak_wrong": float(
                not (
                    (
                        own.p_star is not None
                        and a.audit.p_star is not None
                        and abs(a.audit.p_star - own.p_star) <= 0.05
                    )
                    or (own.p_star is None and a.audit.p_break == own.p_break)
                )
            ),
            "top1": float(a.choice - 1 == max(range(len(truth)), key=lambda j: truth[j].ev)),
        }
        for cl in cells(meta[i]):
            for kk, v in x.items():
                acc[cl][kk].append(v)
keys = [
    "valid",
    "r_audit",
    "verdict_ne_choice",
    "bestev_ne_verdict",
    "bestev_ne_choice",
    "verdict_wrong_own",
    "roles_wrong",
    "ratio_wrong",
    "pbreak_wrong",
    "top1",
]
print("cell".ljust(14), "n".rjust(5), " ".join(k[:13].rjust(13) for k in keys))  # noqa: T201
for cl in ["plain", "stakes_all", "stakes_clean", "named_hinted", "scaled", "opaque_hinted", "descriptor"]:
    if cl not in acc:
        continue
    d = acc[cl]
    print(  # noqa: T201
        cl.ljust(14),
        str(len(d["valid"])).rjust(5),
        " ".join(f"{np.mean(d[k]):13.4f}" if d[k] else " " * 13 for k in keys),
    )  # noqa: T201
