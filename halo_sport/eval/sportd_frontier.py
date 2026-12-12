"""Score the published SportD frontier answers (text mode and image mode) with the sealed M3 skill rule.

Reads only SportD's committed JSON / JSONL answer files and our sealed M3 items (which carry the options-table EVs),
never SportD code. Run with ``python -I``.

    python -I -m halo_sport.eval.sportd_frontier --out ~/Projects/white/data/gepa_frontier/sportd_frontier_summary.json

Conditions
- ``image``: SportD's default benchmark (``results/{anon,women_anon}_<model>_0.55s/results.jsonl``): run-up stills,
  masked decision frame and the anonymised pitch map, SportD's own ``ANSWER: <letter>`` prompt. All 726 + 695 events;
  an invalid answer takes the worst option (SportD rule).
- ``image_lastframe`` (women only): the decision frame and map, no run-up stills (``responses_women_*__lastframe``).
- ``text``: ``run_beliefs.py --modality text --qset action`` (``responses_*__text.json``): SportD's roster table as the
  whole observation, no images. SportD's runner stores ONLY valid answers, and the men's text run covered only the
  ~478 events that have prepped media; so the covered set is reported as is ("answered"), and also with every missing
  event scored as the worst option ("all, missing = worst") for a strict lower bound.
- Our M3 layout differs: ``sportd_text.render`` (compact, every speed ``?``, option ids ``T1..``/``O1``) vs SportD's
  letter roster. The EV table and the skill rule are identical.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from halo_sport.eval import stats as st
from halo_sport.eval.sportd import baselines, score_event

DATA = Path.home() / "Projects/white/data"
EVAL = DATA / "sportd/repo/eval"
M3 = DATA / "final_sealed_eval/inputs/sportd/m3.jsonl"
SEALED = DATA / "final_sealed_eval/final_eval"
MODELS = {
    "claude-opus-4-8": "Claude Opus 4.8",
    "gpt-5.6-sol": "GPT-5.6 Sol",
    "gemini-3.5-flash": "Gemini 3.5 Flash",
    "gemini-3.1-pro-preview": "Gemini 3.1 Pro",
}


def _items() -> dict[str, dict]:
    return {r["id"]: r for r in (json.loads(x) for x in M3.read_text().splitlines() if x.strip())}


def _answers(cond: str, gender: str, model: str) -> dict[str, str | None] | None:
    if cond == "image":
        tag = "anon" if gender == "men" else "women_anon"
        p = EVAL / "results" / f"{tag}_{model}_0.55s" / "results.jsonl"
        if not p.exists():
            return None
        rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
        return {r["uid"]: (r["answer"] if r.get("valid") and not r.get("errored") else None) for r in rows}
    suffix = {"text": "__text", "image_lastframe": "__lastframe"}[cond]
    w = "" if gender == "men" else "women_"
    p = EVAL / "responses" / f"responses_{w}{model}{suffix}.json"
    if not p.exists():
        return None
    return {u: (e.get("decision") if isinstance(e, dict) else None) for u, e in json.loads(p.read_text()).items()}


def _score(items: dict, uids: list[str], ans: dict) -> dict[str, dict]:
    out = {}
    for u in uids:
        evs = {a: o["ev"] for a, o in items[u]["truth"].items()}
        out[u] = score_event(ans.get(u), evs)
    return out


def _summ(per: dict[str, dict]) -> dict:
    return {"n": len(per), "skill": st.boot_ci([r["skill"] for r in per.values()]),
            "top1": st.boot_ci([r["top1"] for r in per.values()]),
            "valid": st.nanmean(float(r["valid"]) for r in per.values())}  # fmt: skip


def run() -> dict:
    items = _items()
    by_g = {g: sorted(u for u, r in items.items() if r["gender"] == g) for g in ("men", "women")}
    f303 = json.loads((SEALED / "f303/summary.json").read_text())["m3"]["per_item"]["skill"]
    base = json.loads((SEALED / "base/summary.json").read_text())["m3"]["per_item"]["skill"]
    res: dict = {"skill_rule": "SportD metrics.score_event options rule == halo_sport.eval.sportd.score_event",
                 "items": str(M3), "n": {g: len(v) for g, v in by_g.items()}, "conditions": {}}  # fmt: skip
    unmatched: dict = {}
    for cond in ("text", "image", "image_lastframe"):
        for model, name in MODELS.items():
            cell: dict = {"model": name, "condition": cond}
            per_all: dict[str, dict] = {}
            for g in ("men", "women"):
                ans = _answers(cond, g, model)
                if ans is None:
                    continue
                extra = sorted(set(ans) - set(by_g[g]))
                if extra:
                    unmatched[f"{cond}/{model}/{g}"] = len(extra)
                answered = [u for u in by_g[g] if u in ans]
                per_ans = _score(items, answered, ans)
                per_full = _score(items, by_g[g], ans)  # missing -> None -> worst option
                cell[g] = {"answered": _summ(per_ans), "all_missing_worst": _summ(per_full),
                           "coverage": len(answered) / len(by_g[g])}  # fmt: skip
                per_all |= per_full if cond != "text" else per_ans
            if len(cell) == 2:
                continue
            if "men" in cell and "women" in cell:
                key = "answered" if cond == "text" else "all_missing_worst"
                cell["combined"] = _summ(per_all) | {"basis": key}
                sk = {u: r["skill"] for u, r in per_all.items()}
                cell["paired_vs_f303"] = st.paired_diff(sk, f303, n_boot=10000)
                cell["paired_vs_base_factored"] = st.paired_diff(sk, base, n_boot=10000)
            res["conditions"][f"{cond}/{model}"] = cell
    allit = list(items.values())
    res["baselines"] = {"all": baselines(allit)} | {g: baselines([items[u] for u in by_g[g]]) for g in by_g}
    res["baselines_note"] = ("always_shoot is scored only on decisions that offer SHOOT (as SportD); its top-1 is the "
                             "~0.48-0.50 'always shoot' accuracy, its skill is lower.")  # fmt: skip
    res["sealed_reference"] = {
        k: {p: json.loads((SEALED / k / "summary.json").read_text())["m3"][p]["skill"] for p in ("all", "men", "women")}
        for k in ("f303", "sft-v5g", "base")
    }
    res["unmatched_uids"] = unmatched
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    res = run()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1, default=float) + "\n")
    for k, c in res["conditions"].items():
        row = [k]
        for g in ("men", "women", "combined"):
            if g in c:
                s = c[g]["answered"] if g != "combined" and k.startswith("text") else c[g] if g == "combined" else c[g]["all_missing_worst"]
                row.append(f"{g}: n={s['n']} skill={s['skill'][0]:+.3f} top1={s['top1'][0]:.3f}")
        print(" | ".join(row))  # noqa: T201
    for k, v in res["baselines"]["all"].items():
        print(k, {m: round(v[m][0], 3) for m in ("skill", "top1")}, v["n"])  # noqa: T201
    print("unmatched", res["unmatched_uids"])  # noqa: T201
    _ = math


if __name__ == "__main__":
    main()
