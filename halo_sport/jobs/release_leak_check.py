"""Release leak check: training data vs eval data, and no StatsBomb / SportD / World Cup data in training.

Run before the training and eval datasets go public, from the repository root. Standard library only. Every ``must_be_0`` count must be 0.

    python -m halo_sport.jobs.release_leak_check \
        --train sft_v5=TRAIN/lineage/sft_v5/sft.jsonl --train sft_v5g=TRAIN/sft.jsonl \
        --train grpo_v4c=TRAIN/lineage/grpo_v4c/grpo.jsonl --train grpo_v4c_val=TRAIN/lineage/grpo_v4c/val.jsonl \
        --eval EVAL [--sportd-items DIR] [--statsbomb-matches matches_72_107.json] --out leak_check.json

Checks, per training file:
- match level: the match ID of every football row (``id`` prefix) is a calibration match (``sealed.CALIBRATION``)
  or a SoccerTrack v2 match, never a development, held-out or StatsBomb match; a held-out or development ID as a whole
  number anywhere in a row;
- scene level: no (match, frame) of an eval item is a training scene;
- prompt level: no training prompt equals an eval prompt (every render of M1, M2, M6, and SportD M3/M4 when given);
- n-gram level (decontamination, 13 words): no 13-word span of an M6 or SportD M4 prompt appears in a training prompt or
  answer (template spans shared by 5+ eval items or by our own layout are dropped first);
- StatsBomb / SportD: the words ``statsbomb``, ``sportd``, ``three-sixty``, every SportD event ID and every StatsBomb
  match ID. ``World Cup`` in ordinary general chat is counted separately (it is not StatsBomb data).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

from halo_sport.eval import sealed

NGRAM = 13
WORD = re.compile(r"[a-z0-9]+")
SB_WORDS = re.compile(r"statsbomb|sportd|three[-_ ]sixty|freeze[-_ ]frame", re.I)
WORLD_CUP = re.compile(r"world\s+cup", re.I)
EVAL_FILES = ("m1.jsonl", "m1_layout.jsonl", "m1_plain.jsonl", "m2.jsonl", "general/items.jsonl")


def rows(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def norm(text: str) -> str:
    return " ".join(text.split())


def grams(text: str) -> set[tuple[str, ...]]:
    w = WORD.findall(text.lower())
    return {tuple(w[i : i + NGRAM]) for i in range(len(w) - NGRAM + 1)}


def train_text(r: dict) -> tuple[str, str]:
    """(prompt, answer): chat rows use the user and assistant turns, pool rows ``prompt`` and ``answer``."""
    if "messages" in r:
        user = "\n".join(m["content"] for m in r["messages"] if m["role"] == "user")
        asst = "\n".join(m["content"] for m in r["messages"] if m["role"] == "assistant")
        return user, asst
    return r.get("prompt", ""), r.get("answer", "")


def scene_of(rid: str) -> tuple[str, int | None] | None:
    """(match, frame) of a football row ID (``M:F:...``, ``tags:M:F:...``, ``plain:M:F:...``); None otherwise."""
    parts = rid.split(":")
    if parts and parts[0] in ("tags", "plain"):
        parts = parts[1:]
    if len(parts) < 2 or not re.fullmatch(r"[0-9A-Z]{5,8}", parts[0]):
        return None
    return parts[0], int(parts[1]) if parts[1].isdigit() else None


def match_of(rid: str) -> str | None:
    sc = scene_of(rid)
    return sc[0] if sc else None


def eval_prompts(item: dict) -> list[str]:
    out = [item.get("prompt", "")] + list((item.get("renders") or {}).values())
    return [norm(p) for p in out if p]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--train", action="append", required=True, help="name=path.jsonl")
    ap.add_argument("--eval", type=Path, required=True, help="eval dataset folder (the halo-sport-eval layout)")
    ap.add_argument("--sportd-items", type=Path, default=None, help="local `sportd build` folder (m3.jsonl, m4.jsonl)")
    ap.add_argument("--statsbomb-matches", type=Path, action="append", default=[], help="StatsBomb matches_*.json")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)

    ev: dict[str, list[dict]] = {f: rows(a.eval / f) for f in EVAL_FILES if (a.eval / f).exists()}
    if a.sportd_items:
        for f in ("m3.jsonl", "m4.jsonl"):
            if (a.sportd_items / f).exists():
                ev[f"sportd/{f}"] = rows(a.sportd_items / f)
    ev_prompts = {p for items in ev.values() for it in items for p in eval_prompts(it)}
    ev_scenes = {(str(it["match"]), int(it["frame"])) for f in ("m1.jsonl", "m1_layout.jsonl", "m1_plain.jsonl",
                                                                  "m2.jsonl") for it in ev.get(f, []) if "match" in it}
    ev_scenes |= {(str(it["match"]), int(it["release_frame"])) for it in ev.get("m2.jsonl", [])}
    # Free-text sets only. M3 is rendered in our own numeric layout, so a 13-word span there is a table header plus a
    # clock value, not item content; M3 is covered by the match, scene and exact-prompt checks.
    text_sets = [k for k in ev if k.startswith("general") or k == "sportd/m4.jsonl"]
    # Template spans (the shared layout header, SportD's fixed question text, MMLU's preamble) are not item content:
    # a span in 5 or more eval items, or in any M1/M2 prompt (our own layout), is dropped from the n-gram check.
    df: Counter = Counter()
    ev_grams: dict[tuple[str, ...], str] = {}
    for k in text_sets:
        for it in ev[k]:
            gs = grams(it.get("prompt", ""))
            df.update(gs)
            for g in gs:
                ev_grams.setdefault(g, k)
    layout = {g for f in ("m1.jsonl", "m2.jsonl") for it in ev.get(f, [])[:200] for g in grams(it.get("prompt", ""))}
    template = {g for g in ev_grams if df[g] >= 5 or g in layout}
    for g in template:
        del ev_grams[g]
    sportd_ids = {it["id"] for k in ev if k.startswith("sportd") for it in ev[k]}
    sb_matches: set[str] = set()
    for p in a.statsbomb_matches:
        sb_matches |= {str(m["match_id"]) for m in json.loads(p.read_text())}
    held = "|".join(sealed.HELD_OUT + sealed.DEVELOPMENT)
    whole_id = re.compile(rf"(?<![\d.])({held})(?![\d.])")
    sb_id = re.compile(rf"(?<![\d.])({'|'.join(sorted(sb_matches))})(?![\d.])") if sb_matches else None
    sportd_id_re = re.compile("|".join(re.escape(i) for i in sorted(sportd_ids))) if sportd_ids else None

    report: dict = {"eval": {k: len(v) for k, v in ev.items()}, "eval_prompts": len(ev_prompts),
                    "eval_scenes": len(ev_scenes), "eval_ngrams": len(ev_grams), "template_ngrams_dropped": len(template), "ngram": NGRAM,
                    "statsbomb_match_ids": len(sb_matches), "sportd_event_ids": len(sportd_ids), "train": {}}
    ok = True
    for spec in a.train:
        name, path = spec.split("=", 1)
        path = Path(path)
        rs = rows(path)
        matches = Counter(match_of(str(r.get("id", ""))) for r in rs)
        football = {m: n for m, n in matches.items() if m}
        m0 = {
            "heldout_match_rows": sum(n for m, n in football.items() if m in sealed.HELD_OUT),
            "development_match_rows": sum(n for m, n in football.items() if m in sealed.DEVELOPMENT),
            "statsbomb_match_rows": sum(n for m, n in football.items() if m in sb_matches),
            "heldout_or_dev_id_anywhere": 0, "scene_overlap": 0, "exact_prompt_overlap": 0,
            "ngram_hits": 0, "statsbomb_sportd_words": 0, "statsbomb_match_id_anywhere": 0, "sportd_event_id_anywhere": 0,
        }
        ngram_by_set: Counter = Counter()
        world_cup = 0
        for r in rs:
            blob = json.dumps(r, ensure_ascii=False)
            prompt, answer = train_text(r)
            m0["heldout_or_dev_id_anywhere"] += bool(whole_id.search(blob))
            sc = scene_of(str(r.get("id", "")))
            m0["scene_overlap"] += bool(sc and sc in ev_scenes)
            m0["exact_prompt_overlap"] += norm(prompt) in ev_prompts
            hits = {ev_grams[g] for g in grams(prompt + "\n" + answer) if g in ev_grams}
            m0["ngram_hits"] += bool(hits)
            ngram_by_set.update(hits)
            m0["statsbomb_sportd_words"] += bool(SB_WORDS.search(blob))
            m0["statsbomb_match_id_anywhere"] += bool(sb_id and sb_id.search(blob))
            m0["sportd_event_id_anywhere"] += bool(sportd_id_re and sportd_id_re.search(blob))
            world_cup += bool(WORLD_CUP.search(blob))
        other = sorted(m for m in football if m not in sealed.CALIBRATION)
        report["train"][name] = {
            "path": str(path), "sha256": sha(path), "rows": len(rs),
            "sources": dict(Counter(r.get("source", r.get("layout", "?")) for r in rs).most_common()),
            "football_rows": sum(football.values()), "non_football_rows": matches.get(None, 0),
            "matches": len(football), "calibration_match_rows": sum(n for m, n in football.items() if m in sealed.CALIBRATION),
            "other_match_ids": {m: football[m] for m in other},
            "must_be_0": m0, "ngram_hits_by_eval_set": dict(ngram_by_set),
            "world_cup_mentions_info": world_cup,
        }
        ok &= not any(m0.values())
    report["ok"] = ok
    a.out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    brief = {n: {"rows": t["rows"], "must_be_0": t["must_be_0"], "other_match_ids": t["other_match_ids"],
                 "world_cup_mentions_info": t["world_cup_mentions_info"]} for n, t in report["train"].items()}
    sys.stdout.write(json.dumps({"ok": ok, **{k: v for k, v in report.items() if k != "train"}, "train": brief},
                                indent=1, ensure_ascii=False) + "\n")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
