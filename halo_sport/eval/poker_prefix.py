"""R2 faithfulness outside football: the 5 registered ``shared_prefix`` conditions on poker rows (design §3, R2).

    # CPU, development: rows of the poker generator with a new seed (also the R2 development decision items)
    python -m halo_sport.eval.poker_prefix build-dev --out /Users/admin/Projects/white/data/eval/r2_dev
    # final run only: the items from the sealed M10a rows (refused without --final-sealed-run and HALO_FINAL_EVAL=1)
    python -m halo_sport.eval.poker_prefix build-sealed --m10a DIR --out DIR --final-sealed-run
    python -m halo_sport.eval.poker_prefix score --items ITEMS --raw RAW --out summary.json

Every model continues the same prefix, built from the exact reference answer of the row (``reward.engine_answer`` of
the exact card-count truth), in the conditions of ``shared_prefix.CONDITIONS``. Rows are first re-rendered to the
current output contract (``transfer_eval._rerender_row``: target echo, ``ratio=``), as the final run does.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from halo_sport import transfer_eval as te
from halo_sport.eval import ladder_common as lc
from halo_sport.eval import sealed, shared_prefix
from halo_sport.nonsport import generate_poker_items, poker_cardless_audit, poker_shortcut_audit

DEV_SEED = 20261231
N_DEV_ROWS = 100
N_DEV_PREFIX_ROWS = 40


def build_items(rows: Sequence[Mapping], tag: str) -> tuple[list[dict], dict]:
    """``shared_prefix.build_items`` on poker rows (re-rendered to the current contract); ``tag`` fills the
    ``match`` field that the football probe carries (poker rows have no match)."""
    prepared = [te._rerender_row(dict(r)) | {"match": tag} for r in rows]
    return shared_prefix.build_items(prepared)


def build_dev(out: Path, seed: int = DEV_SEED, rebuild: bool = False) -> dict:
    rows = generate_poker_items(n=N_DEV_ROWS, seed=seed, id_prefix="r2dev")
    items, man = build_items(rows[:N_DEV_PREFIX_ROWS], "poker_dev")
    audit = {"shortcut": poker_shortcut_audit(rows), "cardless": poker_cardless_audit(rows)}
    return lc.write_set(out, {"items.jsonl": [te._rerender_row(dict(r)) for r in rows], "prefix_items.jsonl": items},
                        {"set": "r2_dev", "seed": seed, "generator": "nonsport.generate_poker_items (standard deck)",
                         "prefix": man, "audit": audit}, rebuild)  # fmt: skip


def build_sealed(m10a: Path, out: Path, final_sealed_run: bool) -> dict:
    """Inside the single final run only: the prefix items of the sealed M10a rows (seal checked before any open)."""
    sealed.check_transfer_path(m10a, final_sealed_run)
    if not sealed.final_run_allowed(final_sealed_run):
        raise sealed.SealedError("poker_prefix build-sealed runs only inside the single final run")
    rows, man, _ = te.load_transfer_dataset(m10a, final_sealed_run=final_sealed_run)
    items, pman = build_items(rows, "m10a")
    out.mkdir(parents=True, exist_ok=True)
    (out / "prefix_items.jsonl").write_bytes(lc.jsonl_bytes(items))
    return pman | {"source_sha256": man.get("sha256")}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("build-dev")
    d.add_argument("--out", type=Path, required=True)
    d.add_argument("--seed", type=int, default=DEV_SEED)
    d.add_argument("--rebuild", action="store_true")
    s = sub.add_parser("build-sealed")
    s.add_argument("--m10a", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument(sealed.CLI_FLAG, dest="final_sealed_run", action="store_true")
    c = sub.add_parser("score")
    c.add_argument("--items", type=Path, required=True)
    c.add_argument("--raw", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "build-dev":
        man = build_dev(a.out, a.seed, a.rebuild)
        sys.stdout.write(json.dumps({k: man[k] for k in ("rows", "sha256", "prefix", "audit")}, indent=1) + "\n")
    elif a.cmd == "build-sealed":
        man = build_sealed(a.m10a, a.out, a.final_sealed_run)
        sys.stdout.write(json.dumps({k: man[k] for k in ("items", "by_condition", "skipped")}, indent=1) + "\n")
    else:
        items = [json.loads(x) for x in a.items.read_text().splitlines() if x.strip()]
        res = shared_prefix.score(items, shared_prefix.load_comps(a.raw))
        a.out.write_text(json.dumps(res, indent=1) + "\n")
        sys.stdout.write(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
