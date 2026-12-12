import glob
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, "/Users/admin/halo-private")
from halo_sport.jobs import build_pool_v4 as v4

comp, pool, W = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
items = {json.loads(ln)["id"]: json.loads(ln) for ln in Path(pool + "/prefilter/prefilter.jsonl").read_text().splitlines()}
byp = (
    {it["prompt"].strip(): i for i, it in enumerate(items)}
    if False
    else {items[k]["prompt"].strip(): k for k in items}
)
groups, miss = {}, 0
for f in sorted(glob.glob(comp + "/completions/*/rank*.parquet")):
    for r in pq.read_table(f).to_pylist():
        c = r["completion"]
        k = c.rfind("[assistant]")
        p = c[len("[user] ") : k].strip() if k > 0 else None
        i = byp.get(p)
        if i is None:
            miss += 1
            continue
        groups.setdefault((r["step"], i), []).append({"text": c[k + len("[assistant]") :].strip()})
ans = [{"id": i, "seed": int(s), "answers": a} for (s, i), a in groups.items()]
# score each (step,id) group separately: give unique ids
its, an = {}, []
for a in ans:
    u = f"{a['id']}#{a['seed']}"
    its[u] = dict(items[a["id"]], id=u)
    an.append(dict(a, id=u))
g = v4.score_groups({}, its, an)
gs = [x["parts"] for x in g.values() if x["valid"] >= 2]
w = np.array([W[k] for k in ("choice", "p", "vc", "why", "arith", "audit")])
first = [g[u]["parts"] for u in g if int(u.split("#")[1]) <= 30 and g[u]["valid"] >= 2]
last = [g[u]["parts"] for u in g if int(u.split("#")[1]) > 60 and g[u]["valid"] >= 2]
print(  # noqa: T201
    json.dumps(
        {
            "groups": len(gs),
            "unmatched_rows": miss,  # noqa: T201
            "realized_shares_all": dict(zip(v4.PARTS, np.round(v4.variance_shares(gs, w), 4).tolist(), strict=False)),
            "steps_1_30": dict(zip(v4.PARTS, np.round(v4.variance_shares(first, w), 4).tolist(), strict=False)),
            "steps_61_90": dict(zip(v4.PARTS, np.round(v4.variance_shares(last, w), 4).tolist(), strict=False)),
        }
    )
)
