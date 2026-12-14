# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-26B-A4B-it`
- Team lead: @mrsladoje
- Branch of the public fork that holds the final code: `work`
- Writeup: https://huggingface.co/spaces/mrsladoje/halo-sport-gemma4

## What changed and why

Every pass or shot in football comes down to expected value: `EV = p*v - (1-p)*c` (success chance `p`, attacking gain `v`, turnover cost `c`). Given positions and speeds of all 22 players and the ball as text, off-the-shelf models struggle to weigh risk against reward from pitch geometry.

We built a football simulator (`halo_sport/`, map in `halo_sport/README.md`, fitted on 18 public tracking matches) that scores every option on the pitch, then post-trained `google/gemma-4-26B-A4B-it` in Halo across three LoRA stages merged into one bf16 model (**Halo-Sport Gemma 4**): a first SFT stage (32,665 rows, with general-chat replay) to teach a structured `p / v / c / EV` decision and audit format, a second layout-generalization SFT stage (4,465 rows) to break table shortcuts, and online environment GRPO (1,451 prompts, seed 303, 60 steps) rewarding both the choice and the written numbers against the simulator. Beyond football, we tested how far expected-value reasoning learned strictly on 18 matches transfers to unseen World Cup games, new table layouts, money gambles, poker, and high-stakes exam questions.

## Result

**Headline:** On 1,000 pass/shot decisions from 6 unseen matches (`1` = simulator's best option, `0` = random), option skill rises from **-0.047** (base Gemma 4) to **0.744** (**Halo-Sport Gemma 4**; top-1 accuracy 0.136 to 0.735). Measured on 1x H200 (vLLM 0.32.0, bf16), mean over 3 seeds (42, 43, 44) at T = 0.8; general benchmarks greedy (T = 0). Every measured point is recorded in `competition/submission.yaml`.

| Benchmark | Base / Control | Halo-Sport Gemma 4 |
|---|---|---|
| Held-out football skill (1,000 plays, 6 unseen matches) | -0.047 (Base) / 0.073 (Base GEPA) | **0.744** |
| Same 1,000 plays vs. specialist & two-stage SFT | 0.694 (boosted trees) / 0.698 (SFT) | **0.744** |
| Paired 100-play frontier slice | 0.468 (Opus 5.5) / 0.422 (Codex, 54 answered) | **0.741** (0.720 on 54) |
| Real executed passes (2,008 passes): Brier (lower better) / AUC | 0.224 / 0.656 | **0.119 / 0.847** |
| Zero-shot World Cup (SportD, 1,421 plays) | 0.016 (Base) / 0.339 (real players) / 0.328 (Gemini 3.5 Flash) | **0.474** |
| General benchmarks: MMLU / IFEval / GSM8K (0/750 format leaks) | 0.806 / 0.885 / 0.956 | **0.794 / 0.883 / 0.956** |

Key findings beyond the headline:
- **Weight-space RL beats prompting and choice-only RL:** Base Gemma 4 stays near zero with 8 examples (0.029), step-by-step reasoning (0.022), or GEPA prompt search (0.073), and frontier models trail on the paired slice (Claude Opus 5.5 reasoning 0.468, GEPA 0.453; Codex gpt-6.2-astra 0.422 on 54 answered plays). Across seeds 101, 202, and 303, rewarding the full EV breakdown beats choice-only GRPO on every seed (+0.014 pooled, p = 0.0098).
- **Selective zero-shot transfer:** Trained only on 18 football matches, Halo-Sport Gemma 4 leads the independent SportD World Cup benchmark (0.474 overall; 0.487 men's, 0.460 women's) ahead of real players (0.339), always-shoot (0.361), Base GEPA (0.396), and every published frontier model; holds up on unseen table layouts (0.698 vs. base 0.022); and improves default money gambles on choices13k (0.715 to 0.890; think-then-decide 0.841 to 1.000).
- **Prompt sign-reversal on exam stakes:** Because football forces an action on every play, an "always act" habit hurts high-stakes MMLU-Pro exam questions under a neutral step-by-step prompt (utility skill drops from 0.267 to 0.001; under the default prompt it commits at 0.861 even at a 0.90 break-even threshold), yet invoking the two-stage think-then-decide prompt flips utility above base (-0.122 to 0.242).

## How to reproduce

```bash
hf download mrsladoje/halo-sport-training-data smoke_sft_gemma4.yaml --repo-type dataset --local-dir /tmp/halo_smoke_cfg && torchrun --nproc_per_node=1 scripts/training/sft.py /tmp/halo_smoke_cfg/smoke_sft_gemma4.yaml --report_to=none
python -m halo_sport.jobs.submit_eval --model mrsladoje/halo-sport-gemma4-ev-grpo --out /tmp/halo_eval/ev-grpo
python -m halo_sport.jobs.submit_eval --model google/gemma-4-26B-A4B-it --out /tmp/halo_eval/base
```

1x H200, 2 minutes for the 10-step stock-Halo LoRA SFT smoke run. `submit_eval` installs nothing and needs no token. SportD World Cup checks use StatsBomb open data (not redistributed): rebuild with `python -m halo_sport.eval.sportd build` and pass `--sportd-items DIR` (otherwise reported as SKIPPED).

## What it builds on

Halo at `base_commit`; Gemma 4 (`google/gemma-4-26B-A4B-it`); SportD and StatsBomb open data; GEPA (reimplemented); SkillCorner Open Data, IDSSE tracking, and Wyscout open events (expected-threat grid); UltraChat 200k; MMLU, IFEval, GSM8K, and Dolly 15k; choices13k and MMLU-Pro. Same as `builds_on`.

## Limits

The skill depends on the trained table layout (plain prose drops to 0.090 vs. base 0.015), does not transfer to poker (strict skill 0.0; default free choice -0.035 vs. base 0.197), and hurts neutral-prompt exam abstention (0.001 vs. 0.267). When probed separately on SportD, chance estimates still track EV (correlation 0.493 vs. target -0.16 to 0.00), and counterfactual tag edits flip the final choice only 0.196 of the time (audit crossing 0.674), so the claim that the model "learns why" is not supported. Training labels come from our simulator (real executed passes and SportD provide external checks); other sports, live video, and other models were not tested.

## Platforms used

- **Hugging Face Jobs & Hub** (not a partner track): all three final training stages (~$43), merge, sealed evaluation (~$36), and submission checks on 1x H200; Hugging Face Hub hosts the model, datasets, and writeup Space.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @mrsladoje, 2026-12-04
