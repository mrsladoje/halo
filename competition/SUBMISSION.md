# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Best-use tracks: modal
- Team lead: @mrsladoje
- Branch of the public fork that holds the final code: work

## What changed and why

We post-trained Gemma 4 with Halo to pick the best pass or shot in a real football moment given as text. Our
simulator (`halo_sport/`, map in `halo_sport/README.md`) gives every option a success chance p, a gain v, a cost c
and EV. Two SFT stages (the second is Schema-SFT) teach a format that writes p, v, c and EV per option, an audit line
and the choice. Environment GRPO (seed 303) then rewards the choice and the written numbers against the simulator.
The submitted model is **Halo-Sport Gemma 4 (Full-EV GRPO)**, EV-GRPO below. Prompting cannot reach it: Base GEPA
(the best prompt on the base model) scores 0.073. On a paired 100-item slice where EV-GRPO scores 0.741, Claude
Opus 5.5 scores 0.468 (reasoning prompt) and 0.453 (GEPA prompt); Codex gpt-6.2-astra scores 0.422 on the 54 items
it answered, where EV-GRPO scores 0.720.

## Result

M1 option skill on 1,000 decisions from 6 held-out matches (1 = the simulator's best option, 0 = a random option):
**base -0.047, EV-GRPO 0.744**. 1x H200, seeds 42, 43, 44 at T = 0.8, mean over seeds; M6 greedy. Base / EV-GRPO unless named:

| Point | Values |
|---|---|
| M1 top-1 / valid / alternate layouts / plain words | 0.136 / 0.735; 0.999 / 0.994; 0.022 / 0.698; 0.015 / 0.090 |
| M1 vs Schema-SFT, GBDT specialist; 3-Run Model Soup (not submitted) | 0.698, 0.694 vs 0.744; soup 0.748 |
| M2 Brier (lower is better) / AUC on real passes | 0.224 / 0.119; 0.656 / 0.847 |
| M3 SportD all / men's / women's; Schema-SFT | 0.016 / 0.474; 0.014 / 0.487; 0.019 / 0.460; 0.423 |
| M4 rho(p, EV), target -0.16 to 0.00 | 0.690 / 0.493 (failure) |
| P1 Full-EV minus Choice-Only GRPO, pooled (p = 0.0098); seeds 101, 202, 303 | 0.014; 0.726 / 0.738, 0.726 / 0.746, 0.733 / 0.744 |
| M6 MMLU / IFEval / GSM8K / leaks of 750 | 0.806 / 0.794; 0.885 / 0.883; 0.956 / 0.956; 0 / 0 |
| M1 base 8-shot / reasoning / Base GEPA vs EV-GRPO | 0.029 / 0.022 / 0.073 vs 0.744 |
| M1 frontier slice (100) vs EV-GRPO 0.741: Claude Opus 5.5 reasoning / GEPA prompt; Base GEPA | 0.468, 0.453; 0.131 |
| M1 Codex gpt-6.2-astra: 54 answered vs EV-GRPO; 100 with misses as 0 | 0.422 vs 0.720; 0.228 vs 0.741 |
| M3 vs EV-GRPO 0.474: Base GEPA, always shoot, real players | 0.396, 0.361, 0.339 |
| M3 published text: Gemini 3.5 Flash, Claude Opus 4.8, GPT-5.6 Sol | 0.328, 0.274, 0.235 |
| M3 published images: GPT-5.6 Sol, Gemini 3.5 Flash, Claude Opus 4.8; women's Gemini 3.1 Pro | 0.298, 0.263, 0.156; 0.408 vs 0.460 |
| R1 balanced top-1, Mode A / B / C | 0.715 / 0.890; 1.000 / 1.000; 0.841 / 1.000 |
| R2 poker Mode A: strict, p_break, free choice, pair flips | 0.0 / 0.0; 0.0 / 0.0; 0.197 / -0.035; 0.267 / 0.227 |
| R2 poker Mode B free / p_break; Mode C strict / free | 0.272 / 0.277; null; 0.0 / 0.0; 0.267 / 0.261 |
| Bet ladder Spearman A / B / C; MAE B | 0.458 / -0.073; 0.680 / 0.443; 0.522 / 0.445; 0.083 / 0.113 |
| R3 utility skill A / B / C; commit at p* 0.90 (A) | 0.201 / -0.163; 0.267 / 0.001; -0.122 / 0.242; 0.799 / 0.861 |
| R3 winnings per 300 questions at penalty 900 (A) | -25967 / -40067 |
| M5 strict / free; M8 strict / free / valid (Tier C) | 0.0 / 0.110; -0.041 / 0.110; 0.0 / 0.114; 0.090 / 0.153; 0.0 / 0.750 |
| Failures 1 and 2 (EV-GRPO): choice-flip, audit crossing | 0.196, 0.674 |

## How to reproduce

```bash
hf download mrsladoje/halo-sport-training-data smoke_sft_gemma4.yaml --repo-type dataset --local-dir /tmp/halo_smoke_cfg && torchrun --nproc_per_node=1 scripts/training/sft.py /tmp/halo_smoke_cfg/smoke_sft_gemma4.yaml --report_to=none
python -m halo_sport.jobs.submit_eval --model mrsladoje/halo-sport-gemma4-ev-grpo --out /tmp/halo_eval/ev-grpo
python -m halo_sport.jobs.submit_eval --model google/gemma-4-26B-A4B-it --out /tmp/halo_eval/base
```

1 GPU, measured on H200, 2 minutes: a 10-step stock-Halo LoRA SFT on our data. The eval command installs nothing.
SportD M3/M4 come from StatsBomb data, which may not be redistributed: rebuild them with
`python -m halo_sport.eval.sportd build` and pass `--sportd-items DIR`; without it they are reported as SKIPPED.

## What it builds on

Halo at base_commit; Gemma 4 (base model); SportD (options tables, skill rule, published frontier scores) and the
StatsBomb open data behind its items; GEPA (reimplemented); SkillCorner Open Data and IDSSE tracking; Wyscout open
events (expected-threat grid); UltraChat 200k prompts; MMLU, IFEval, GSM8K and Dolly 15k items; choices13k and
MMLU-Pro (transfer tests). Same as `builds_on`.

## Limits

The skill needs the trained layout (plain words 0.090). It does not transfer to poker or to stakes on own knowledge
(R3 Mode B 0.001), and p still tracks EV (M4), so the claim "learns why" is not supported. Labels come from our simulator.
The manifest `notes` map these names to the lineage IDs of the archived reports (EV-GRPO = f303).

## Platforms used

- **Modal**: Phase 3 development on Dec 9, 2026, on H200 GPUs: the stage 1 probe, two diagnostic SFT runs (a schema
  run and its control), adapter joins and vLLM evaluation, through `halo_sport/jobs/modal_runner.py` with a persistent Hugging
  Face cache Volume and an outputs Volume. $14.00 metered at the Stage 2 stop gate, paid with credits. Why: isolated
  diagnostic runs with a warm model cache.
- **Hugging Face Jobs** (not a partner track): all three training stages of the submitted model, the merge, the sealed
  evaluation and the submission checks, on 1x H200. Hugging Face Hub hosts the model and the datasets.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @mrsladoje, 2026-12-04
