"""sft-v5f data (Phase 4, user-requested one-shot SFT test, Dec 10): ONE continuation hop from sealed sft-v5@b3f0f31f
(no earlier stakes hop), the v5e family recipe with 18 training column-name pairs instead of 6.

Hypothesis under test (user): v5e lost skill and unseen-column copy because it was a fourth chained LoRA hop and a
second pass over the same 6 column-name pairs. v5f: 5 families x 190 pairs (permuted, physical_large, invariance,
crossing, noncrossing; no small-dp physical refresh), 50% hinted, training positions end / before_target /
after_target / between_aim (never after_id or before_dist: both are copy5e validation positions), equal sft-v5 replay.

Scenes: v5d / v5e family scenes MAY be reused (the v5 parent never trained on them; pool v4 already excludes them).
Blocked: development and held-out matches, the development suite, copy5e scenes, and every GRPO pool incl. the pool v4
candidates and their guard band (so the RL pool stays disjoint from v5f).

Names: the 6 v5d training pairs + 12 new ordinary gain/cost pairs. Asserted: no name equals or contains a reserved
evaluation stem (copy5d benefit/drawback, payoff_win/payoff_loss, worth/risk_cost; copy5e if_won/if_lost; stems if_,
payoff, benefit, drawback, worth, risk, won, lost, loss) or a transfer-domain word (payout, stake, pot, bet, event,
delivery, crash), and none is an option column or descriptor name.

    python -m halo_sport.jobs.build_sft_v5f --views data/sft_v5/football_views.jsonl \
        --twins data/sft_v5b/twins data/sft_v5d_twins data/sft_v5e_twins --v5 data/final/bb2bd150-s138-gemma4-v5 \
        --pools <every grpo pool + data/pool_v4/candidates.jsonl> --devsuite data/phase3/stage2/devsuite \
        --val data/phase3/v5e_val --out data/final/bb2bd150-s138-gemma4-v5f
"""
from __future__ import annotations

import argparse
import json
import re
import tempfile
from collections import Counter
from pathlib import Path

from halo_sport.jobs import build_sft_v5d as v5d
from halo_sport.jobs import build_sft_v5e as v5e

SEED = 20261213
NEW_FAMILIES = (("plus", "minus"), ("upside", "downside"), ("score_gain", "miss_cost"), ("pro", "con"),
                ("ok_value", "fail_value"), ("hit_val", "miss_val"), ("yield", "toll"), ("succ_gain", "fail_cost"),
                ("return_val", "price_val"), ("prize", "fine"), ("credit", "debit"), ("v_success", "c_failure"))  # fmt: skip
TRAIN_FAMILIES = tuple(v5d.TRAIN_FAMILIES) + NEW_FAMILIES
RESERVED_STEMS = ("if_", "payoff", "benefit", "drawback", "worth", "risk", "won", "lost", "loss")
TRANSFER_STEMS = ("payout", "stake", "pot", "bet", "event", "delivery", "crash")
OTHER_COLUMNS = {"id", "type", "target", "aim", "aim_x", "aim_y", "dist_m", "zone", "lane", "foot", "p", "v", "c", "ev"}
PAIRS = {"permuted": 190, "physical_large": 190, "invariance": 190, "crossing": 190, "noncrossing": 190, "physical": 0}


def check_names(fams=TRAIN_FAMILIES) -> None:
    names = [c for f in fams for c in f]
    assert len(fams) == 18 and len(set(names)) == 36, "18 pairs, 36 distinct names"
    reserved = {c for f in (*v5d.DEV_FAMILIES, v5e.VAL_FAMILY) for c in f}
    for n in names:
        assert re.fullmatch(r"[a-z][a-z_]*", n), n
        assert n not in reserved, f"reserved name {n}"
        assert not any(s in n for s in RESERVED_STEMS), f"reserved stem in {n}"
        assert not any(s in n for s in TRANSFER_STEMS), f"transfer word in {n}"
        assert n not in OTHER_COLUMNS, f"column clash {n}"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--views", type=Path, required=True)
    ap.add_argument("--twins", type=Path, nargs="+", required=True)
    ap.add_argument("--v5", type=Path, required=True)
    ap.add_argument("--pools", type=Path, nargs="+", required=True)
    ap.add_argument("--devsuite", type=Path, required=True)
    ap.add_argument("--val", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    check_names()
    # the v5e recipe, re-parameterized (module globals are read at call time)
    v5d.TRAIN_FAMILIES = TRAIN_FAMILIES
    v5d.SEED = SEED
    v5e.SEED = SEED
    v5e.PAIRS = PAIRS
    with tempfile.TemporaryDirectory() as td:  # no v5d scene block, no v5d-replay exclusion (parent is v5)
        empty = Path(td)
        (empty / "family_rows.jsonl").write_text("")
        (empty / "sft.jsonl").write_text("")
        v5e.build(argparse.Namespace(views=a.views, twins=a.twins, v5=a.v5, pools=a.pools, v5d=empty,
                                     devsuite=a.devsuite, val=a.val, fresh_replay=False, out=a.out))  # fmt: skip
    fam = [json.loads(x) for x in (a.out / "family_rows.jsonl").read_text().splitlines() if x.strip()]
    used = Counter(tuple(r["columns"]) for r in fam)
    assert set(used) <= {tuple(f) for f in TRAIN_FAMILIES}
    check_names(tuple(used))  if len(used) == 18 else None
    assert not any(r["position"] in v5e.VAL_POSITIONS for r in fam)
    man = json.loads((a.out / "final_manifest.json").read_text())
    man.update({"variant": "sft-v5f: one hop from sft-v5@b3f0f31f; v5e families x 190 with 18 training column pairs",
                "parent": "sft-v5@b3f0f31f", "seed": SEED, "train_families": [list(f) for f in TRAIN_FAMILIES],
                "column_pairs_used": len(used), "builder": "build_sft_v5f.py (wraps build_sft_v5e.build)",
                "scene_reuse": "v5d/v5e family scenes allowed (parent v5); pools incl. pool v4 candidates blocked"})  # fmt: skip
    (a.out / "final_manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    print(json.dumps({"rows": man["sft_rows_total"], "pairs": man["pairs"], "column_pairs_used": len(used),  # noqa: T201
                      "physical_large": man["physical_large"], "positions": man["positions"],
                      "hint_share": man["hint_share"], "leak_ok": man["leak_check"]["ok"]}, indent=1))  # fmt: skip


if __name__ == "__main__":
    main()
