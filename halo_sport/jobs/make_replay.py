"""Final-SFT replay sets (PRD §6.4 Stage 1): plain football rows and general instruction rows, both without the
system prompt, to keep the decision format off normal prompts (M6 leakage, MMLU, IFEval).

    python -I halo_sport/jobs/make_replay.py --rows <corpus>/rows.jsonl --probe <gate1d>/probe.jsonl \
        --general-parquet <ultrachat train_sft shard> --out <replay dir>

(``python -I`` because the parquet is a downloaded file; the script adds the repo root to ``sys.path`` itself.)

Outputs in ``--out``:

- ``plain_prompts.jsonl``: football scenes as a plain question (the corpus prompt table, then e.g. "Where should I
  pass?") plus the engine's best option as a hint, for the GPU stage (``launch_final.sh plain``, plain_answers.py),
  where the base model writes the prose answer.
- ``plain_template.jsonl``: the same rows with a deterministic 1-2 sentence answer (the option by its printed label,
  the main reason from the best option's perceived-state tags in plain words). Fallback when the GPU stage fails.
- ``general.jsonl``: English instruction rows (single turn or 2 exchanges) with no sports content, sampled with a
  fixed seed in three strata: format constraints (IFEval-like), knowledge questions (MMLU-like), other.
- ``manifest.json``: sources, dataset revision and license, seed, counts, SHA-256 of every file.

Plain candidates come only from scenes that are on the SFT side for EVERY feasible GRPO step count of
make_final_data.py (the union of the pool scenes over steps 1..max is excluded), and never from a Gate 1d probe scene,
so one file serves any STEPS. Both files are ordered; make_final_data.py takes the first round(N x 1200/24000) plain and
round(N x 3400/24000) general rows, N = its football SFT rows (PRD 24,000 : 1,200 : 3,400).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from halo_sport.jobs.gate1d_split import units  # noqa: E402
from halo_sport.jobs.make_final_data import SEED as SPLIT_SEED  # noqa: E402
from halo_sport.jobs.make_final_data import pool_size, split  # noqa: E402
from halo_sport.jobs.replay_syntax import LEAK_RE, leaks, scaled  # noqa: E402,F401

SEED = 2026_1208
MAX_TOKENS = 4096
CHARS_PER_TOKEN = 3.5  # rough count, on the safe side for English
PLAIN_SPARE = 1.6  # plain candidates per needed row: the GPU filter drops some answers

GENERAL_DATASET = "HuggingFaceH4/ultrachat_200k"
GENERAL_REVISION = "8049631c405ae6576f93f445c6b8166f76f5505a"
GENERAL_LICENSE = "mit"  # dataset card front matter, `license: mit` (more permissive than Apache-2.0)
GENERAL_FILE = "data/train_sft-00000-of-00003-a3ecf92756993583.parquet"
GENERAL_MIX = {"constraint": 0.30, "knowledge": 0.30, "other": 0.40}

PASS_QUESTIONS = [
    "Where should I pass?",
    "Who should I pass to here?",
    "Which pass should I play?",
    "I've got the ball. What should I do?",
    "What's my best option here?",
    "What would you do with the ball here?",
    "Which of these options would you pick?",
    "Quick one: what's the best move here?",
    "Where should the ball go next?",
    "Which option gives us the best chance?",
]
SHOT_QUESTIONS = [
    "Should I shoot or pass?",
    "Is this a moment to shoot, or should I pass?",
    "Shoot or pass here?",
]

# General rows: no sports content at all (football, basketball, robots, any sport words).
SPORT_RE = re.compile(
    r"\b(football|soccer|futbol|basketball|robot\w*|sport\w*|match\w*|goal\w*|goalie|keeper|penalt\w*|offside|"
    r"striker|midfield\w*|defender\w*|dribbl\w*|nba|nfl|fifa|uefa|premier league|world cup|league\w*|tournament\w*|"
    r"championship\w*|stadium\w*|athlet\w*|olympi\w*|coach\w*|player\w*|team\w*|baseball|tennis|cricket|rugby|"
    r"hockey|golf|volleyball|handball|referee\w*|pitch|kick\w*|shoot\w*|scor\w*|quarterback|touchdown)\b",
    re.IGNORECASE,
)
CONSTRAINT_RE = re.compile(
    r"\b(in|under|within|at least|at most|no more than|exactly|maximum of|minimum of|limit(ed)? to)\s+"
    r"(\d+|one|two|three|four|five|six|seven|eight|nine|ten)[- ]?(words?|sentences?|paragraphs?|bullet|points?|lines?)|"
    r"\b\d+[- ]word\b|\bbullet(ed)? (points?|list)|\bnumbered list|\bjson\b|\btable format\b|\ball (caps|capital)|"
    r"\blowercase\b|\bin the form of a (list|table|poem|haiku)|\bhaiku\b|\bmarkdown\b|\bAPA\b|\bMLA\b",
    re.IGNORECASE,
)
KNOWLEDGE_RE = re.compile(r"^(what|who|when|where|why|how|which|explain|describe|define|is|are|can|does|do)\b", re.I)


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def file_sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------------------------- plain football rows


def parse_options(prompt: str) -> list[dict]:
    """The printed options of a corpus prompt (all 3 layouts): id, target, type."""
    lines = prompt.split("\nOPTIONS\n", 1)[1].splitlines()
    lines = [ln for ln in lines if ln.strip() and not ln.startswith("Choose")]
    out = []
    if "=" in lines[0]:  # summary layout: "1 target=T9 aim=60.1,32.8 type=ground dist_m=14.3"
        for ln in lines:
            head, *kv = ln.split()
            d = dict(x.split("=", 1) for x in kv)
            out.append({"id": int(head), "target": d["target"], "type": d["type"]})
    else:  # compact / reordered table with a header line
        cols = lines[0].split()
        for ln in lines[1:]:
            d = dict(zip(cols, ln.split(), strict=False))
            out.append({"id": int(d["id"]), "target": d["target"], "type": d["type"]})
    return out


def option_label(o: dict) -> str:
    """Plain words for a printed option, e.g. 'option 4, the ground pass to T5'."""
    t, kind = o["target"], o["type"]
    if kind.startswith("shot"):
        what = "the shot" + (" (placed)" if kind == "shot:placed" else "")
    else:
        style = {"ground": "ground pass", "driven": "driven pass", "lofted:long": "long lofted pass"}.get(kind, "pass")
        if t.startswith("ahead:"):
            what = f"the {style} into space ahead of {t.split(':', 1)[1]}"
        elif t.startswith("space:"):
            what = f"the {style} into space in the {t.split(':', 1)[1]}"
        else:
            what = f"the {style} to {t}"
    return f"option {o['id']}, {what}"


def reason(tags: dict, is_shot: bool) -> str:
    """The main reason for the best option, from its perceived-state tags, in plain words and without numbers."""
    ob, up, dn = tags["obstacle"], tags["upside"], tags["downside"]
    parts = []
    if up == "direct_win":
        parts.append("it gives a real chance to score")
    elif up.startswith("high:"):
        parts.append("it takes defenders out of the game" if up != "high:1" else "it takes a defender out of the game")
    elif up == "open":
        parts.append("it finds a teammate in open space")
    elif up == "low":
        parts.append("it keeps the ball safely")
    if ob == "clear":
        parts.append("no opponent can get to the ball in time")
    elif re.fullmatch(r"[OT]\d+:\+[\d.]+s", ob):
        parts.append(f"the ball gets there before {ob.split(':')[0]} can close it down")
    if dn == "net_pos" or (is_shot and dn in ("dead", "loss")):
        parts.append("even a miss is not costly")
    elif dn == "dead":
        parts.append("if it goes wrong, it only gives away a restart")
    elif dn == "loss" and len(parts) < 2:
        parts.append("losing it would not leave us badly exposed")
    elif dn.startswith("exposed:") and len(parts) < 2:
        parts.append("it is worth the risk, even though losing it would leave us exposed")
    if not parts:
        parts.append("the other options are worse")
    return " and ".join(parts[:2])


def plain_question(row: dict, options: list[dict], seed: int) -> str:
    h = int(sha(f"{seed}:q:{row['id']}"), 16)
    has_shot = any(o["type"].startswith("shot") for o in options)
    if has_shot and h % 2 == 0:
        return SHOT_QUESTIONS[(h // 2) % len(SHOT_QUESTIONS)]
    return PASS_QUESTIONS[(h // 2) % len(PASS_QUESTIONS)]


def plain_prompt(row: dict, question: str) -> str:
    body = row["prompt"]
    assert body.endswith("Choose the best option."), row["id"]
    return body[: -len("Choose the best option.")] + question


TEMPLATES = [
    "I'd go with {label}. {Reason}.",
    "Play {label}: {reason}.",
    "Go for {label}. {Reason}.",
    "Best is {label}, because {reason}.",
]


def template_answer(label: str, why: str, row_id: str, seed: int) -> str:
    t = TEMPLATES[int(sha(f"{seed}:t:{row_id}"), 16) % len(TEMPLATES)]
    return t.format(label=label, reason=why, Reason=why[0].upper() + why[1:])


def hidden_numbers(row: dict) -> list[str]:
    """Numbers of the hidden labels (target block, truth, gap) that the printed prompt does not show."""
    shown = set(re.findall(r"\d+(?:\.\d+)?", row["prompt"]))
    nums = set(re.findall(r"\d+\.\d+", row["target"]))
    for t in row.get("truth", []):
        for k in ("p", "v", "c", "ev"):
            v = t.get(k)
            if isinstance(v, (int, float)):
                nums |= {f"{v:.2f}", f"{v:.1f}"}
    return sorted(n for n in nums if n not in shown and n not in {"0.0", "1.0", "0.00", "1.00"})


def plain_candidates(rows: list[dict], probe: list[dict], seed: int) -> tuple[list[int], dict]:
    """Row indices usable for plain rows, in seeded order: one row per scene, outside every possible pool scene and
    every Gate 1d probe scene."""
    by_unit = units(rows)
    unit_of = {i: u for u, idx in by_unit.items() for i in idx}
    pool_units: set[str] = set()
    max_steps = 0
    for steps in range(1, 10_000):
        try:
            pool, _, _ = split(rows, SPLIT_SEED, pool_size(steps))
        except ValueError:
            break
        max_steps = steps
        pool_units |= {unit_of[i] for i in pool}
    probe_ids = {p["id"] for p in probe}
    probe_groups = {":".join(p["id"].split(":")[:2]) for p in probe}
    probe_units = {unit_of[i] for i, r in enumerate(rows) if r["id"] in probe_ids or r["group"] in probe_groups}
    allowed = [u for u in by_unit if u not in pool_units and u not in probe_units]
    picked = []
    for u in sorted(allowed, key=lambda u: sha(f"{seed}:plain:{u}")):
        i = min(by_unit[u], key=lambda i: sha(f"{seed}:row:{rows[i]['id']}"))
        if rows[i]["truth"][int(re.search(r"choice (\d+)", rows[i]["target"]).group(1)) - 1]["obstacle"] == "rule_block":
            continue
        picked.append(i)
    facts = {
        "split_seed": SPLIT_SEED,
        "max_feasible_steps": max_steps,
        "units": len(by_unit),
        "pool_units_any_steps": len(pool_units),
        "probe_units": len(probe_units),
        "allowed_units": len(allowed),
    }
    return picked, facts


def build_plain(rows, probe, n_needed: int, seed: int):
    picked, facts = plain_candidates(rows, probe, seed)
    want = min(len(picked), int(n_needed * PLAIN_SPARE) + 1)
    prompts, templates = [], []
    for i in picked[:want]:
        r = rows[i]
        opts = parse_options(r["prompt"])
        choice = int(re.search(r"choice (\d+)", r["target"]).group(1))
        best = next(o for o in opts if o["id"] == choice)
        tags = r["truth"][choice - 1]
        label = option_label(best)
        q = plain_question(r, opts, seed)
        user = plain_prompt(r, q)
        common = {
            "id": f"plain:{r['id']}",
            "decision_id": r["id"],
            "group": r["group"],
            "pair_id": r.get("pair_id"),
            "layout": r["layout"],
            "source": "plain_football",
        }
        prompts.append(
            common
            | {
                "user": user,
                "question": q,
                "best_option": choice,
                "best_label": label,
                "best_target": best["target"],
                "best_type": best["type"],
                "other_options": [o["id"] for o in opts if o["id"] != choice],
                "hint_reason": reason(tags, bool(tags.get("is_shot"))),
                "hidden_numbers": hidden_numbers(r),
            }
        )
        ans = template_answer(label, reason(tags, bool(tags.get("is_shot"))), r["id"], seed)
        templates.append(
            common
            | {"messages": [{"role": "user", "content": user}, {"role": "assistant", "content": ans}], "answer_by": "template"}
        )
    facts |= {"candidates": len(picked), "written": len(prompts), "needed_max": n_needed}
    return prompts, templates, facts


# ------------------------------------------------------------------------------------------------ general rows


def general_rows(parquet: Path, n: int, seed: int) -> tuple[list[dict], dict]:
    if parquet.suffix == ".parquet":
        import pyarrow.parquet as pq  # noqa: PLC0415

        table = pq.read_table(parquet, columns=["prompt_id", "messages"]).to_pylist()
    else:  # the same shard converted to JSON lines (prompt_id, messages), for a Python without pyarrow
        table = [json.loads(ln) for ln in parquet.read_text().splitlines() if ln.strip()]
    drop = Counter()
    strata: dict[str, list[dict]] = {k: [] for k in GENERAL_MIX}
    for rec in table:
        msgs = [m for m in rec["messages"] if m["role"] in ("user", "assistant")]
        if len(msgs) < 2 or msgs[0]["role"] != "user":
            drop["shape"] += 1
            continue
        keep = 4 if len(msgs) >= 4 and int(sha(f"{seed}:turns:{rec['prompt_id']}"), 16) % 4 == 0 else 2
        msgs = [{"role": m["role"], "content": m["content"].strip()} for m in msgs[:keep]]
        if [m["role"] for m in msgs] != ["user", "assistant"] * (keep // 2) or any(not m["content"] for m in msgs):
            drop["shape"] += 1
            continue
        text = "\n".join(m["content"] for m in msgs)
        if sum(c.isascii() for c in text) / len(text) < 0.98:
            drop["non_english"] += 1
            continue
        if len(text) / CHARS_PER_TOKEN > MAX_TOKENS - 200:
            drop["too_long"] += 1
            continue
        if SPORT_RE.search(text):
            drop["sport"] += 1
            continue
        if leaks(text) or re.search(r"\b(obstacle|upside|downside)\b", text, re.I):
            drop["format_syntax"] += 1
            continue
        first = msgs[0]["content"]
        if CONSTRAINT_RE.search(first):
            kind = "constraint"
        elif KNOWLEDGE_RE.match(first) and len(first) <= 400 and "\n" not in first:
            kind = "knowledge"
        else:
            kind = "other"
        strata[kind].append({"pid": rec["prompt_id"], "messages": msgs, "kind": kind})
    quota = {k: round(n * s) for k, s in GENERAL_MIX.items()}
    quota["other"] = n - quota["constraint"] - quota["knowledge"]
    out = []
    for k, rows in strata.items():
        rows.sort(key=lambda r: sha(f"{seed}:gen:{r['pid']}"))
        if len(rows) < quota[k]:
            raise SystemExit(f"general stratum {k}: {len(rows)} rows, need {quota[k]}")
        out += rows[: quota[k]]
    out.sort(key=lambda r: sha(f"{seed}:genorder:{r['pid']}"))
    recs = [
        {
            "messages": r["messages"],
            "id": f"general:{r['pid']}",
            "layout": None,
            "source": "general",
            "kind": r["kind"],
            "turns": len(r["messages"]) // 2,
        }
        for r in out
    ]
    facts = {
        "rows_in_shard": len(table),
        "dropped": dict(drop),
        "eligible": {k: len(v) for k, v in strata.items()},
        "quota": quota,
        "written": len(recs),
    }
    return recs, facts


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--probe", type=Path, required=True, help="Gate 1d probe.jsonl (never a plain row scene)")
    ap.add_argument("--general-parquet", type=Path, required=True, help="the UltraChat shard (.parquet, or .jsonl)")
    ap.add_argument("--general-source-parquet", type=Path, default=None, help="the original .parquet, for its hash")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--steps", type=int, default=None, help="planned GRPO steps: logs N and the scaled counts")
    args = ap.parse_args(argv)

    rows = [json.loads(ln) for ln in args.rows.read_text().splitlines() if ln.strip()]
    probe = [json.loads(ln) for ln in args.probe.read_text().splitlines() if ln.strip()]
    # Largest football SFT side (smallest pool): the most replay rows any feasible STEPS can need.
    _, sft_small, _ = split(rows, SPLIT_SEED, pool_size(1))
    plain_max, general_max = scaled(len(sft_small))
    prompts, templates, pfacts = build_plain(rows, probe, plain_max, args.seed)
    if len(prompts) < plain_max:
        raise SystemExit(f"only {len(prompts)} plain candidates, need {plain_max}")
    general, gfacts = general_rows(args.general_parquet, general_max, args.seed)

    leak = [r["id"] for r in templates + general if any(leaks(m["content"]) for m in r["messages"])]
    if leak:
        raise SystemExit(f"leakage in {len(leak)} replay rows, e.g. {leak[:3]}")
    args.out.mkdir(parents=True, exist_ok=True)
    files = {"plain_prompts.jsonl": prompts, "plain_template.jsonl": templates, "general.jsonl": general}
    for name, recs in files.items():
        (args.out / name).write_text("".join(json.dumps(r) + "\n" for r in recs))

    by_steps = {}
    for steps in sorted({1, 50, 100, pfacts["max_feasible_steps"], *( [args.steps] if args.steps else [])}):
        _, sft, _ = split(rows, SPLIT_SEED, pool_size(steps))
        p, g = scaled(len(sft))
        by_steps[str(steps)] = {"N_football_sft": len(sft), "plain": p, "general": g}
    manifest = {
        "prd": "6.4 Stage 1: 24,000 football : 1,200 plain : 3,400 general, scaled to the football SFT rows N",
        "seed": args.seed,
        "corpus": str(args.rows),
        "corpus_sha256": file_sha(args.rows),
        "probe": str(args.probe),
        "probe_sha256": file_sha(args.probe),
        "general_dataset": {
            "name": GENERAL_DATASET,
            "revision": GENERAL_REVISION,
            "file": GENERAL_FILE,
            "file_sha256": file_sha(args.general_source_parquet or args.general_parquet),
            "read_from": str(args.general_parquet),
            "read_from_sha256": file_sha(args.general_parquet),
            "license": GENERAL_LICENSE,
            "license_source": "dataset card README.md front matter (license: mit), read Dec 8",
            "split": "train_sft",
        },
        "counts_needed_by_steps": by_steps,
        "plain": pfacts,
        "general": gfacts | {"mix": GENERAL_MIX, "max_tokens_rough": MAX_TOKENS, "chars_per_token": CHARS_PER_TOKEN},
        "files": {n: {"rows": len(r), "sha256": file_sha(args.out / n)} for n, r in files.items()},
        "use": "make_final_data.py --plain <plain_answers.jsonl or plain_template.jsonl> --general general.jsonl "
        "takes the first round(N*1200/24000) and round(N*3400/24000) rows",
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    sys.stdout.write(json.dumps({"counts_needed_by_steps": by_steps, "files": manifest["files"]}, indent=1) + "\n")


if __name__ == "__main__":
    main()
