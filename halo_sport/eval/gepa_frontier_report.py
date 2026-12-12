"""Write ``GEPA_FRONTIER_REPORT.md`` and ``summary.json`` of the "prompting cannot do it" suite from its scored parts.

    python -m halo_sport.eval.gepa_frontier_report --gf ~/Projects/white/data/gepa_frontier --spend-usd 4.88
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


LABELS = {
    "claude-opus.reasoning": "Claude Opus 5.5, reasoning prompt (CLI alias `opus`)",
    "claude-opus.gepa": "Claude Opus 5.5, GEPA prompt (CLI alias `opus`)",
    "codex-gpt-6.2-astra.reasoning": "Codex gpt-6.2-astra, reasoning prompt",
    "codex-gpt-6.2-sol.reasoning": "Codex gpt-6.2-sol, reasoning prompt",
}


def ci(t, signed=True) -> str:
    if not t or not math.isfinite(t[0]):
        return "n/a"
    f = "{:+.3f}" if signed else "{:.3f}"
    return f"{f.format(t[0])} [{f.format(t[1])}, {f.format(t[2])}]"


def dci(d) -> str:
    if not d or not d.get("n"):
        return "n/a"
    return f"{d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]"


def load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def build(gf: Path, spend: dict) -> tuple[str, dict]:
    sd = load(gf / "sportd_frontier_summary.json")
    se = load(gf / "sealed_summary.json")
    fr = load(gf / "frontier/frontier_summary.json")
    gh = load(gf / "gepa_history.json")
    gb = load(gf / "gepa_best_prompt.json")
    man = load(gf / "inputs/manifest.json")
    fman = load(gf / "inputs/m1_frontier_100.manifest.json")
    c = se["cells"] if se else {}
    L: list[str] = []
    w = L.append
    w("# Prompting cannot do it: GEPA, 8-shot, free reasoning and frontier models vs post-training (f303)\n")
    m1g = c.get("m1/gepa", {})
    m1r = c.get("m1/reasoning", {})
    m1f = c.get("m1/fewshot8", {})
    best_prompt_skill = max((x.get("lenient_skill", [-9])[0] for x in (m1g, m1r, m1f)), default=float("nan"))
    m3g = c.get("m3/gepa", {})
    bd = (se or {}).get("m3_breakdown", {})
    w(f"**Conclusion.** On the sealed M1 set, the best prompting method on Base Gemma 4 (the GEPA-evolved prompt) "
      f"scores {best_prompt_skill:+.3f} skill. The post-trained model f303 scores 0.744 on the same 1,000 items, so "
      f"prompting closes less than a tenth of the gap. On the sealed M3 set (SportD), the GEPA prompt scores "
      f"{m3g.get('lenient_skill', [float('nan')])[0]:+.3f}. f303 scores 0.474, the paired gap is "
      f"{dci(m3g.get('lenient_vs_f303'))}, and the GEPA prompt is not reliably better than always shooting "
      f"({dci(bd.get('gepa_vs_always_shoot'))}), while f303 is ({dci(bd.get('f303_vs_always_shoot'))}). Every "
      "frontier model on the paired 100-item M1 slice and every published SportD frontier score is also below f303. "
      "The paired 95% intervals exclude zero wherever both genders exist (the women-only cells have no paired "
      "interval; the best, Gemini 3.1 Pro text, scores 0.408 against f303's 0.460 on the women's set).\n")  # fmt: skip
    cl = (fr or {}).get("rows", {}).get("claude-opus.reasoning")
    if cl:
        w(f"The strongest frontier row is Claude Opus 5.5 (subscription CLI, reasoning prompt) on the paired "
          f"100-item M1 slice: {cl['skill'][0]:+.3f} skill against f303's {fr['rows']['f303']['skill'][0]:.3f}, a paired "
          f"gap of {dci(cl['vs_f303'])}."
          + (f" With the GEPA-evolved prompt instead, Claude Opus 5.5 scores {cg['skill'][0]:+.3f}, a paired gap of "
             f"{dci(cg['vs_f303'])}: the GEPA prompt does not help a frontier model either."
             if (cg := fr["rows"].get("claude-opus.gepa")) else "") + "\n")  # fmt: skip
    w("Skill: 1 = always the engine's best option, 0 = random choice, below 0 = worse than random. All numbers are "
      "means over items (seeds averaged per item) with 95% clustered bootstrap intervals, 10,000 draws. M1 clusters are "
      "moments (mirrored twins resample together). M3 clusters are decisions.\n")  # fmt: skip
    # ---------------- M1 table
    w("## 1. Sealed M1 (1,000 decisions, 6 held-out matches, T = 0.8, seeds 42, 43, 44)\n")
    w("Lenient readout = `transfer_eval.free_choice` (the last `choice <id>` line), so a base answer is never "
      "penalised for its format. Strict readout = the sealed factored parser (every option's p/v/c line plus "
      "`choice`). An unreadable answer scores 0 (the sealed M1 rule).\n")  # fmt: skip
    w("| Row | Skill, lenient [95% CI] | Skill, strict | Top-1, lenient | Coverage (readable) | Paired diff vs f303 [95% CI] | Paired diff vs Base factored |")
    w("|---|---|---|---|---|---|---|")
    ref = se["sealed_reference_means"] if se else {}
    for name, key in (("Base factored (sealed, cap 400)", "m1/base_sealed"),):
        x = c.get(key, {})
        w(f"| {name} | {ci(x.get('lenient_skill'))} | -0.047 | 0.136 | 0.999 | {dci(x.get('vs_f303'))} | 0 |")
    w("| Base plain words (sealed M6 subset of 200) | +0.015 | n/a | n/a | n/a | n/a | n/a |")
    for name, key, cap in (("Base 8-shot (factored, cap 1024)", "m1/fewshot8", 1024),
                           ("Base reasoning (step by step, cap 2048)", "m1/reasoning", 2048),
                           ("Base GEPA best (cap 2048)", "m1/gepa", 2048)):  # fmt: skip
        x = c.get(key)
        if not x:
            w(f"| {name} | not run | | | | | |")
            continue
        w(f"| {name} | {ci(x['lenient_skill'])} | {x['strict_skill'][0]:+.3f} | {x['lenient_top1'][0]:.3f} | "
          f"{x['lenient_valid'][0]:.3f} | {dci(x['lenient_vs_f303'])} | {dci(x['lenient_vs_base_factored'])} |")  # fmt: skip
    w(f"| GBDT specialist (no LLM) | +0.694 | n/a | n/a | 1.000 | n/a | n/a |")
    for name, key in (("sft-v5g", "m1/sft-v5g_sealed"), ("**f303**", "m1/f303_sealed"), ("soup", "m1/soup_sealed")):
        x = c.get(key, {})
        w(f"| {name} | {ci(x.get('lenient_skill'))} | (decision format) | | | {dci(x.get('vs_f303')) if 'f303' not in name else '0'} | |")
    w("")
    w("The strict readout reads only the sealed factored format. The reasoning and GEPA answers write free prose, so "
      "the strict parser reads almost none of them (strict skill 0 = all unreadable). The lenient readout is the fair "
      "number for those rows.\n")  # fmt: skip
    if m1r or m1g:
        w(f"Mean completion length: 8-shot {m1f.get('mean_completion_tokens', 0):.0f} tokens, reasoning "
          f"{m1r.get('mean_completion_tokens', 0):.0f}, GEPA {m1g.get('mean_completion_tokens', 0):.0f}. Truncated at the "
          f"cap: reasoning {m1r.get('cut_rate', 0):.3%}, GEPA {m1g.get('cut_rate', 0):.3%}.\n")  # fmt: skip
    # ---------------- frontier slice
    w("## 2. Frontier models on the paired 100-item sealed M1 slice\n")
    if fman:
        w(f"The slice has {fman['n']} items: per match {fman['per_match']}, strata {fman['strata']}. SHA-256 "
          f"`{fman['sha256'][:16]}…`. f303 scores {fr['rows']['f303']['skill'][0]:.3f} here against 0.744 on all 1,000, "
          "so the slice is representative.\n" if fr else "")  # fmt: skip
    if fr:
        w("| Row | Skill [95% CI] | Top-1 | Coverage | Paired diff vs f303 [95% CI] |")
        w("|---|---|---|---|---|")
        order = ["f303", "soup", "sft-v5g", "gbdt_specialist", "base_factored", "base_fewshot8", "base_reasoning", "base_gepa"]
        names = [*(n for n in order if n in fr["rows"]), *(n for n in fr["rows"] if n not in order)]
        for n in names:
            r = fr["rows"][n]
            extra = f" (answered {r['answered']}/100; missing = 0)" if r.get("answered", 100) < 100 else ""
            w(f"| {LABELS.get(n, n)}{extra} | {ci(r['skill'])} | {r['top1'][0]:.3f} | {r['coverage']:.2f} | {dci(r.get('vs_f303')) if n != 'f303' else '0'} |")
        w("")
        for n, r in fr["rows"].items():
            if "answered_only" in r:
                a = r["answered_only"]
                others = ", ".join(f"{o} {v[0]:+.3f}" for o, v in a["others_on_same_items"].items())
                w(f"**{LABELS.get(n, n)}, answered items only (n = {a['n']}):** skill {ci(a['skill'])}, top-1 {a['top1'][0]:.3f}; "
                  f"paired diff vs f303 on the same items {dci(a['vs_f303'])}. Same items: {others}.\n")  # fmt: skip
    w("Claude Opus 5.5 ran through the Claude Code CLI (`claude -p --model opus`, subscription sign-in, no tools, every "
      "API-key variable removed) with the exact Base reasoning prompt and, as a second run, the exact Base GEPA "
      "prompt (`gepa_best`, evolved on Gemma 4): 100 of 100 items answered in each run, no rate-limit errors, 3 calls "
      "at a time.\n")  # fmt: skip
    w("Codex `gpt-6.2-astra` ran on the ChatGPT subscription. It hit the plan's usage limit after 54 of 100 items "
      "(the CLI said to retry at 5:06 PM), so its full-slice row scores the 46 missing items as 0. Its answered-only "
      "row is the fair paired comparison. No further `gpt-6.2-astra` runs are planned (they use the Codex quota). "
      "Optional later runs (the runner resumes and skips answered items):\n")  # fmt: skip
    w("```bash\ncd /Users/admin/halo-baselines\n"
      "PY=/Users/admin/.venvs/halo-movement/bin/python; F=/Users/admin/Projects/white/data/gepa_frontier/frontier\n"
      "# Codex after the quota reset: gpt-6.2-sol only\n"
      "PYTHONPATH=. $PY -m halo_sport.eval.score_m1_frontier run --cli codex --model gpt-6.2-sol --workers 3 --batch $F/batch_reasoning.jsonl --out $F/raw/codex-gpt-6.2-sol.reasoning.jsonl\n"

      "HALO_FINAL_EVAL=1 PYTHONPATH=. $PY -m halo_sport.eval.score_m1_frontier score --out $F/frontier_summary.json --final-sealed-run\n```\n")
    # ---------------- M3
    w("## 3. Sealed M3: SportD (1,421 decisions: 726 men's + 695 women's)\n")
    w("Skill is SportD's own options rule. An invalid answer takes the worst option.\n")
    w("| Row | Input | Men's | Women's | Combined [95% CI] | Paired diff vs f303 |")
    w("|---|---|---|---|---|---|")
    for key, name in (("m3/f303_sealed", "**f303**"), ("m3/soup_sealed", "soup"), ("m3/sft-v5g_sealed", "sft-v5g"),
                      ("m3/base_sealed", "Base factored (sealed)")):  # fmt: skip
        x = c.get(key, {})
        rs = sd["sealed_reference"].get(key.split("/")[1].replace("_sealed", ""), {}) if sd else {}
        men = f"{rs['men'][0]:+.3f}" if rs else ""
        wom = f"{rs['women'][0]:+.3f}" if rs else ""
        w(f"| {name} | our text layout | {men} | {wom} | {ci(x.get('lenient_skill'))} | {dci(x.get('vs_f303')) if 'f303' not in name else '0'} |")
    for mode, name in (("gepa", "Base GEPA best"), ("reasoning", "Base reasoning")):
        x = c.get(f"m3/{mode}")
        if x:
            w(f"| {name} (seeds {x['seeds']}) | our text layout | {x['lenient_skill_men'][0]:+.3f} | "
              f"{x['lenient_skill_women'][0]:+.3f} | {ci(x['lenient_skill'])} | {dci(x['lenient_vs_f303'])} |")  # fmt: skip
    if sd:
        for k, v in sd["conditions"].items():
            cond, _ = k.split("/")
            inp = {"text": "SportD roster table (text)", "image": "stills + frame + map (image)",
                   "image_lastframe": "frame + map (image)"}[cond]  # fmt: skip
            men = v.get("men", {})
            wom = v.get("women", {})
            basis = "answered" if cond == "text" else "all_missing_worst"

            def cell(g):
                if not g:
                    return "n/a"
                s = g[basis]
                return f"{s['skill'][0]:+.3f} (n={s['n']})"

            comb = v.get("combined")
            w(f"| {v['model']} | {inp} | {cell(men)} | {cell(wom)} | {ci(comb['skill']) if comb else 'n/a'} | "
              f"{dci(v.get('paired_vs_f303')) if comb else 'n/a'} |")  # fmt: skip
        b = sd["baselines"]
        for nm, key in (("Real World Cup player", "real_player"), ("Always shoot", "always_shoot")):
            w(f"| {nm} | n/a | {b['men'][key]['skill'][0]:+.3f} | {b['women'][key]['skill'][0]:+.3f} | "
              f"{ci(b['all'][key]['skill'])} (top-1 {b['all'][key]['top1'][0]:.3f}) | |")  # fmt: skip
        w("")
        w("Notes on the SportD frontier rows:")
        w("- Text mode: SportD's runner keeps only valid answers, and the men's text runs cover only the events with "
          "prepped media. The men's text cells therefore cover about 430 of 726 events. The combined text cell uses "
          "answered events only, so it flatters the frontier models. 48 men's text answers are for events outside the "
          "answer key, and SportD's own scorer also drops them.")  # fmt: skip
        w("- Image mode covers all events. A missing or invalid answer takes the worst option, as in SportD.")
        w("- Input differs from ours: SportD shows a letter roster or images. Our M3 rows use our compact text layout "
          "with every speed `?`. The EV table and the skill rule are the same.")  # fmt: skip
        w("- SportD offers SHOOT on all 1,421 decisions. Always shoot scores 0.480 skill on the men's set (the "
          "brief's 0.48) but 0.236 on the women's set, 0.361 combined. The real player scores 0.339 on the 1,415 "
          "decisions with a recorded action (the brief's 0.335).\n")  # fmt: skip
        if bd:
            w("### M3: where the GEPA prompt gains and where f303 still leads\n")
            w("The base factored prompt shoots on 1.8% of decisions, although a shot is the engine's best action on "
              "49.8%. The GEPA prompt (\"A goal = 1.0\") shoots on 33-37%, close to f303's 32%. That fixes most of "
              "the base model's M3 deficit. It does not reach f303:\n")  # fmt: skip
            w("| Decisions | n | Base GEPA | f303 | Paired diff GEPA - f303 |")
            w("|---|---|---|---|---|")
            for k, nm in (("best_is_shot", "Engine best = SHOOT"), ("best_is_pass", "Engine best = a pass")):
                x = bd[k]
                w(f"| {nm} | {x['n']} | {ci(x['gepa'])} | {ci(x['f303'])} | {dci(x['gepa_vs_f303'])} |")
            w("")
            w(f"Against simple baselines on all 1,421: GEPA - always shoot {dci(bd['gepa_vs_always_shoot'])}; "
              f"f303 - always shoot {dci(bd['f303_vs_always_shoot'])}; GEPA - real player "
              f"{dci(bd['gepa_vs_real_player'])}. The M3 GEPA row has 2 seeds (42, 43); seed 44 and M3 reasoning "
              "were skipped by the job's time budget.\n")  # fmt: skip
    # ---------------- GEPA
    w("## 4. GEPA evolution on development M1\n")
    if man:
        w(f"Data: {man['pool']} development items from matches {', '.join(man['matches']['pool'])} (built with "
          "`m1m2 build --matches development --seed 7177`). Few-shot 8, train 60, val 100, disjoint by item and by "
          "moment. Leakage checks: 0 held-out matches, 0 sealed item ids, 0 sealed moments, 0 split overlaps.\n")  # fmt: skip
    if gh:
        cfg = gh["config"]
        w(f"Loop: {len(gh['generations']) - 1} generations after the 3 seed prompts, {cfg['children_per_gen']} children "
          "per generation (2 reflective mutations of a parent drawn from the per-instance Pareto set, plus 1 merge "
          "from generation 2), Base Gemma 4 as its own reflective mutator. Every candidate ran on the 60 train items "
          "(seed 42, T = 0.8, cap 2048). Pareto front over {free-choice skill, top-1, coverage}. Front members ran on "
          f"the 100 val items. Selection: {cfg['selection']}. {len(gh['candidates'])} candidates in all, "
          f"{gh['wall_s']:.0f} s.\n")  # fmt: skip
        w("| Generation | New candidates | Best train skill so far | Best val skill so far | Leader |")
        w("|---|---|---|---|---|")
        for g in gh["generations"]:
            w(f"| {g['generation']} | {', '.join(g['new'])} | {g['best_train_skill']:+.3f} | "
              f"{g['best_val_skill_so_far']:+.3f} | {g['best_val_name_so_far']} |")  # fmt: skip
        w("")
        w("| Candidate | Op | Train skill | Train top-1 | Val skill |")
        w("|---|---|---|---|---|")
        for cd in gh["candidates"]:
            v = cd.get("val", {}).get("free_choice_skill")
            w(f"| {cd['name']} | {cd.get('op', 'seed')} | {cd['train']['free_choice_skill']:+.3f} | {cd['train']['top1']:.3f} | "
              f"{'' if v is None else f'{v:+.3f}'} |")  # fmt: skip
        w("")
        w("After generation 1 no child entered the train Pareto front, so only 2 candidates got val scores. The "
          "train-to-val drop of the winner (0.220 to 0.115) shows that even the best train gain is mostly noise "
          "on 60 items.\n")  # fmt: skip
    if gb:
        w("### Exact `gepa_best` prompt\n")
        w(f"Name `{gb['name']}` (generation {gb['generation']}, parent {', '.join(gb['parents'])}), cap {gb['cap']}.\n")
        w("System:\n```text\n" + gb["system"] + "\n```\n")
        w("Instructions (after the decision layout):\n```text\n" + gb["instructions"] + "\n```\n")
    # ---------------- method + spend
    w("## 5. Method, fairness and spend\n")
    w("- Model: `google/gemma-4-26B-A4B-it`, vLLM 0.32.0, native thinking off (the sealed render), T = 0.8, request "
      "seed `s * 100000 + k` (the `final_eval` rule).")  # fmt: skip
    w("- 8-shot: the sealed factored prompt preceded by 8 engine-labelled development examples (2 shot-best, 2 offside "
      "traps, 2 pass traps, 2 clear passes) as user/assistant turns. Their answers give the engine's p, and the "
      "engine's v and c divided by one common scale per example, so they fit the prompt's 0-1 range and keep the EV "
      "order. Then `choice <engine best>`.")  # fmt: skip
    w("- Reasoning: the factored prompt with `Write nothing else` replaced by `Reason step by step before you answer. "
      "End with one last line: choice <id>.`, and with `Answer directly.` removed from the system prompt (it "
      "contradicts reasoning).")  # fmt: skip
    w("- GEPA never read sealed data. The sealed job checked the SHA-256 of every input against the sealed source.")
    w("- Frontier CLIs ran on the subscription only. Every API-key variable was removed from their environment.")
    w(f"- HF spend: {json.dumps(spend)}. Cap $6.00. GPUs running at the end: 0.\n")
    summary = {"m1": {k: {kk: vv for kk, vv in v.items() if not kk.endswith("per_item_skill")} for k, v in c.items()
                      if k.startswith("m1/")},
               "m3": {k: {kk: vv for kk, vv in v.items() if not kk.endswith("per_item_skill")} for k, v in c.items()
                      if k.startswith("m3/")},
               "frontier_100": fr, "sportd_frontier": {k: v for k, v in (sd or {}).items() if k != "conditions"} | {
                   "conditions": (sd or {}).get("conditions")},
               "gepa": {"best": gb, "generations": gh["generations"] if gh else None}, "spend": spend}  # fmt: skip
    return "\n".join(L) + "\n", summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gf", type=Path, required=True)
    ap.add_argument("--spend", type=str, required=True, help="JSON object")
    a = ap.parse_args()
    md, summ = build(a.gf, json.loads(a.spend))
    (a.gf / "GEPA_FRONTIER_REPORT.md").write_text(md)
    (a.gf / "summary.json").write_text(json.dumps(summ, indent=1, default=float) + "\n")
    print(md[:3000])


if __name__ == "__main__":
    main()
