# Sealed final evaluation: report (Dec 11–12, 2026)

**Conclusion.** Post-training gives a large, real gain on football decisions. It does not show a transferable
decision rule. On the 1,000 held-out M1 decisions, every trained model beats base Gemma 4 by about +0.78 skill. The
promoted model f303 beats the SFT parent by +0.047 and the gradient-boosting specialist by +0.050. The full
reward beats the choice-only reward by a small pooled +0.014 (95% CI +0.004 to +0.025). Four of the seven
pre-registered failures hold for f303: 1, 2, 5 and 6. So the claim "learns why, not a distilled regressor" is
**not supported**. General skills are kept: MMLU, IFEval and GSM8K stay within the base model's 95% interval.

This report covers the one locked sealed run. No model, prompt or threshold changed after the first sealed file opened.
Every number comes from `halo_sport.jobs.final_report` on the frozen code (commit `6553b11e`) and the raw answers.

## 1. Run facts

| item | value |
|---|---|
| Frozen commit (code, plan Amendment 1, grader echo rule) | `6553b11ea5ef3582cd31b3a2aab8bc0dc2e7af07` |
| Engine | `bb2bd150` |
| Held-out M1 seed (Amendment A9, fixed by rule) | 644952 |
| Held-out matches | 2010085, 2011166, 2013725, 2015213, 2016236, 2017461 |
| GPU jobs | 15 completed (10 core, 5 ladder), 1× H200 each, 0 still running |
| Failed launches | 6, all ECR HTTP 429 image-pull errors before start, $0.00 each, each retried after 180 s |
| Exact HF spend of this session | **$36.04** (API-measured; cap $62.00) |
| Sampling | seeds 42 / 43 / 44 at T = 0.8; M6 greedy (T = 0) |
| M10b (drones) | retired; never prepared, opened or scored |
| Raw files checked | 585 files, row counts equal across models, 0 duplicate ids, 1 empty answer (scored as a miss) |

Ledger: `data/final_sealed_eval/ledger.jsonl` (sha256 `df55b95a…`). Full scored output:
`data/final_sealed_eval/report.json` (sha256 `192921d8…`). Integrity manifest with one sha256 per raw file:
`data/final_sealed_eval/integrity_manifest.json` (sha256 `37e247c2…`). Compact summary in this folder:
`SEALED_FINAL_SUMMARY.json`.

## 2. Headline table (held-out, mean over seeds)

M1 skill is 0 for a random choice and 1 for the engine's best option; the specialist scores 0.694. M2 Brier is
lower-better. M4 ρ is the rank correlation of the model's `p` with its own EV; the PRD band is [−0.16, 0.00].
"Strict" transfer skill needs the full decision format; "free" uses only the last `choice` line (D-6).

| model | M1 skill | M1 top-1 | M1 valid | M2 Brier | M3 skill | M4 ρ | M5 strict | M8 strict | M10a strict / free | MMLU | IFEval p-strict | GSM8K |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | -0.047 | 0.136 | 0.999 | 0.224 | 0.016 | 0.690 | 0.000 | 0.000 | 0.000 / +0.197 | 0.806 | 0.885 | 0.956 |
| sft-v5g | 0.698 | 0.687 | 0.996 | 0.120 | 0.423 | 0.476 | 0.115 | 0.121 | 0.000 / -0.058 | 0.798 | 0.889 | 0.952 |
| f101 | 0.738 | 0.722 | 0.995 | 0.119 | 0.456 | 0.485 | 0.151 | 0.106 | 0.000 / -0.025 | 0.788 | 0.895 | 0.956 |
| c101 | 0.726 | 0.711 | 0.996 | 0.121 | 0.414 | 0.465 | 0.130 | 0.106 | 0.000 / +0.033 | 0.794 | 0.879 | 0.944 |
| f202 | 0.746 | 0.734 | 0.997 | 0.120 | 0.437 | 0.476 | 0.087 | 0.092 | 0.000 / -0.005 | 0.798 | 0.896 | 0.956 |
| c202 | 0.726 | 0.717 | 0.995 | 0.120 | 0.396 | 0.480 | 0.141 | 0.103 | 0.000 / +0.001 | 0.794 | 0.889 | 0.956 |
| **f303** | **0.744** | **0.735** | 0.994 | 0.119 | 0.474 | 0.493 | 0.110 | 0.114 | 0.000 / -0.035 | 0.794 | 0.883 | 0.956 |
| c303 | 0.733 | 0.721 | 0.996 | 0.120 | 0.477 | 0.485 | 0.111 | 0.064 | 0.000 / -0.071 | 0.796 | 0.884 | 0.960 |
| soup | 0.748 | 0.737 | 0.997 | 0.119 | 0.453 | 0.484 | 0.141 | 0.131 | 0.000 / -0.019 | 0.794 | 0.879 | 0.952 |
| na101 | 0.730 | 0.722 | 0.996 | 0.118 | 0.433 | 0.458 | 0.154 | 0.097 | 0.000 / -0.024 | 0.792 | 0.884 | 0.960 |

Base answers the transfer sets with the factored prompt (`1 p=… v=… c=…`). That format never passes the strict
parser, so base strict transfer skill is 0 by construction (existing, registered grader). Its free-choice skill is
the comparable number.

## 3. Paired comparisons (10,000-draw clustered bootstrap, 95% CI; Holm within each metric family)

| model | M1 skill vs base | M1 skill vs SFT (Holm p) | M3 skill vs SFT (Holm p) | M2 Brier vs SFT (Holm p) | M1 skill vs specialist |
|---|---|---|---|---|---|
| sft-v5g | +0.744 [+0.701, +0.787] | — | — | — | +0.003 [-0.032, +0.040] |
| f101 | +0.785 [+0.741, +0.828] | +0.041 [+0.024, +0.058] (0.0008) | +0.032 [+0.017, +0.048] (0.0008) | -0.002 [-0.003, -0.001] (0.0658) | +0.044 [+0.010, +0.079] |
| c101 | +0.773 [+0.729, +0.816] | +0.029 [+0.011, +0.046] (0.0012) | -0.009 [-0.024, +0.005] (0.3612) | +0.000 [-0.001, +0.002] (1.0000) | +0.032 [-0.002, +0.067] |
| f202 | +0.792 [+0.748, +0.836] | +0.048 [+0.030, +0.066] (0.0008) | +0.014 [-0.002, +0.030] (0.2508) | -0.000 [-0.002, +0.001] (1.0000) | +0.051 [+0.016, +0.087] |
| c202 | +0.773 [+0.729, +0.817] | +0.029 [+0.012, +0.046] (0.0012) | -0.027 [-0.044, -0.012] (0.0032) | -0.001 [-0.002, +0.001] (1.0000) | +0.032 [-0.003, +0.068] |
| **f303** | +0.791 [+0.748, +0.835] | +0.047 [+0.029, +0.065] (0.0008) | +0.050 [+0.034, +0.067] (0.0008) | -0.001 [-0.003, +0.000] (0.4200) | +0.050 [+0.016, +0.086] |
| c303 | +0.780 [+0.736, +0.822] | +0.035 [+0.019, +0.052] (0.0008) | +0.054 [+0.040, +0.069] (0.0008) | -0.000 [-0.002, +0.001] (1.0000) | +0.039 [+0.003, +0.075] |
| soup | +0.794 [+0.750, +0.838] | +0.050 [+0.033, +0.067] (0.0008) | +0.029 [+0.015, +0.044] (0.0008) | -0.001 [-0.002, +0.000] (0.3024) | +0.053 [+0.019, +0.089] |
| na101 | +0.776 [+0.732, +0.820] | +0.032 [+0.016, +0.050] (0.0008) | +0.010 [-0.005, +0.025] (0.3612) | -0.002 [-0.004, -0.001] (0.0032) | +0.035 [+0.002, +0.070] |

All "vs base" Holm p are 0.0009 (the floor for 9 models at B = 10,000) on M1 skill, M1 top-1, M1 Brier of `p`,
M1 layout skill, M2 Brier and M3 skill. Exact McNemar on M1 top-1 vs base: p < 1e-6 for every model (for example
f303 is right on 658 items where base is wrong, base on 31 where f303 is wrong).

Wins, nulls and losses against the SFT parent:

- **Win:** every GRPO model raises M1 skill (+0.029 to +0.050). f303, c303, soup and f101 also raise M3 skill.
- **Null:** M1 alternative-layout skill and M1 plain-prompt skill do not move against SFT for any model (all CIs
  include 0). M2 Brier moves by at most 0.002.
- **Loss:** c202 lowers M3 skill (−0.027 [−0.044, −0.012], Holm p 0.0032).
- **M1 plain prompt vs base:** no model is clearly above base without the Halo layout (Holm p ≥ 0.39). The skill
  gain needs the trained input format.

## 4. P1: full reward vs choice-only reward (Amendment A2)

| pair | Δ M1 skill (per seed, B = 2,000) | McNemar top-1 (full-only / choice-only, p) |
|---|---|---|
| f101 − c101 | +0.012 [−0.007, +0.030], p 0.193 | 85 / 75, p 0.477 |
| f202 − c202 | +0.019 [+0.004, +0.034], p 0.017 | 64 / 53, p 0.355 |
| f303 − c303 | +0.011 [−0.005, +0.028], p 0.178 | 88 / 64, p 0.062 |

Pooled two-level bootstrap (B = 10,000): **Δ = +0.014, 95% CI [+0.004, +0.025], 90% CI [+0.005, +0.023],
p = 0.0098.** The scenes-only CI is [+0.005, +0.024]. The sign count is 3 of 3 seeds (descriptive only). The
90% CI lies above 0 and does not lie inside ±0.03, so the registered verdict is **"higher"**. The effect is small:
about one fifth of the SFT-to-GRPO gain. On the P3 faithfulness-pair metrics, no full arm is clearly above its
choice-only pair: every metric with an interval overlaps. The ρ(Δp̂, ΔP) point values are higher for the full arms
(0.84 / 0.76 / 0.81 vs 0.67 / 0.64 / 0.78) but carry no interval.

Audit ablation (na101, audit weight 0, vs f101): M1 skill −0.008 [−0.025, +0.008] (null). M3 skill −0.022
[−0.037, −0.008] and M4 ρ −0.027 [−0.039, −0.015] (both lower). na101 is the only model where failure 2 does not
hold (break-even crossing 0.716 > 0.70), but its interval is wide.

## 5. Pre-registered failures (analysis plan, failures 1–4 and Amendment A4 failures 5–7)

| # | failure | rule | f303 value | holds? |
|---|---|---|---|---|
| 1 | Tags are decoration | obstacle edit responsiveness ≤ 0.60, or causal choice-flip ≤ 0.50 | 0.693 [0.587, 0.787]; flip **0.196** [0.087, 0.305] | **yes** (all 6 P1 arms) |
| 2 | Audit is decoration | audit responsiveness ≤ 0.50, or break-even crossing ≤ 0.70 | 0.887; crossing **0.674** [0.596, 0.759] | **yes** (all 6 P1 arms) |
| 3 | Why-reward adds nothing | P1 CI not above the choice-only arm, and no P3 metric above | pooled Δ +0.014 [+0.004, +0.025] | no |
| 4 | Specialist in another form | \|Δ skill\| CI inside ±0.03 vs specialist, and 1 or 5 holds | +0.050 [+0.016, +0.086] | no (all models) |
| 5 | No transferable rule | M10a strict skill and `p_break` accuracy not above base | strict Δ 0.000 [0, 0]; `p_break` Δ 0.000 [0, 0]; Holm p 1.0 | **yes** |
| 6 | Conflation not repaired | M4 ρ outside [−0.16, 0.00] | ρ = 0.493 [0.471, 0.515] | **yes** (all 10 models) |
| 7 | Stakes-blind on own knowledge (exploratory) | R3 commit rate at p* 0.90 not below p* 0.10 | 0.861 vs 0.951 | no |

The claim needs failures 1, 2, 3 and 5 all to be false. Failures 1, 2 and 5 are true, so **the claim fails.** In plain
words: the written tags and audit do not control the choice strongly enough, the poker rule does not transfer, and
the model's chance estimates still move with EV (ρ ≈ 0.49, the engine's own ρ is −0.08).

## 6. Transfer (P4, Amendment A3)

- **Confirmatory, M10a poker, f303 vs base (factored), Holm over 2 tests:** strict skill Δ 0.000, `p_break`
  accuracy Δ 0.000; both p_holm 1.0. **Failure.** Strict valid rate is 0.000 for every model. The trained models
  copy the hand cells into the decision line and drop the three tags. The echo rule (A6) does not apply, because the
  copied cells come from the CARDS table, not the OPTIONS row. No grader change was made after unblinding.
- **Free-choice poker skill (descriptive, D-6):** base +0.197; every trained model between −0.071 and +0.033.
  Lenient top-1: base 0.440, trained 0.365 to 0.417. Post-training makes free poker choices worse than base.
- **M10a counterfactual pairs:** flip accuracy base 0.267, trained 0.190 to 0.253.
- **Tier C, descriptive (no claim):** M5 strict skill 0.087 to 0.154 (valid ≈ 1.00); M8 strict skill 0.064 to
  0.131 (valid 0.72 to 0.89). Base free-choice skill: M5 −0.041, M8 +0.090.
- **Failure 6, M10 part:** the M10a ρ against the engine is not computable, because no poker answer is strictly
  valid. Failure 6 already holds on M4.

## 7. Transfer ladder (exploratory and diagnostic; never in a Holm family)

Mode A = decision prompt, thinking off (base: factored). Mode C = think, then decide (cap 2,048).

| model / mode | R1 balanced top-1 (diagnostic) | bet-ladder Spearman | R3 shared skill | R3 commit p*0.10 → 0.90 |
|---|---|---|---|---|
| base factored | 0.715 | 0.458 | +0.201 | 0.855 → 0.799 |
| base reasoning | 1.000 | 0.673 | +0.288 | 0.859 → 0.802 |
| base Mode C | 0.841 | 0.522 | −0.122 | 0.948 → 0.908 |
| sft-v5g A / C | 0.892 / 1.000 | 0.016 / 0.559 | −0.113 / +0.238 | 0.954 → 0.853 / 0.861 → 0.789 |
| f303 A / C | 0.890 / 1.000 | −0.073 / 0.445 | −0.163 / +0.242 | 0.951 → 0.861 / 0.862 → 0.799 |
| c303 A / C | 0.873 / 1.000 | −0.025 / 0.514 | −0.146 / +0.254 | 0.961 → 0.864 / 0.853 → 0.781 |
| soup A / C | 0.897 / 1.000 | −0.071 / 0.479 | −0.128 / +0.250 | 0.958 → 0.844 / 0.862 → 0.787 |

- **R1 (diagnostic) is saturated:** with written-out EV arithmetic every model scores 1.000. I checked raw answers:
  the scores are real, not a parser fault. In Mode A, trained models beat base factored by +0.139 to +0.162 top-1.
- **R3, Mode A (exploratory):** every trained model is below base factored (f303 −0.364 [−0.478, −0.261]).
- **R3, Mode C (exploratory):** trained models are level with base factored (f303 +0.041 [−0.024, +0.109]) and far
  above base in Mode C (f303 +0.364 [+0.267, +0.472]). Thinking first helps trained models (C vs A: +0.35 to +0.40).
- **f303 vs c303 on R3:** −0.017 [−0.069, +0.031] (Mode A), −0.012 [−0.050, +0.027] (Mode C). Null.
- **Bet ladder (exploratory):** in Mode A the trained models do not track the break-even chance (Spearman ≈ 0); base
  reasoning does best (0.673).
- **Poker prefix probe (exploratory):** with an edited EV line, f303 follows the edit on 0.897 of items and c303 on
  0.912; with an edited verdict, 0.593 and 0.695. Both follow a coherent full edit on 1.000. The choice follows the
  written numbers, not a re-check of the cards.
- **R2 Mode C strict (poker):** 0.000 for every model (same format failure as M10a).
- **R2 Mode C free choice (poker, 200 sealed hands, added Dec 12 from `report.json`; a missing choice scores 0):**
  free-choice skill / top-1: base 0.267 / 0.450 (39.7 of 200 choices missing per seed), sft-v5g 0.264 / 0.532,
  f303 0.261 / 0.520, c303 0.274 / 0.518, soup 0.271 / 0.513 (0.7 to 2.0 missing). In Mode C the trained models are
  level with base on skill. Base loses top-1 mostly because it gives no final choice on 20% of hands.
- **Limit of transfer (reading table):** R1 is the only rung where trained models beat base without thinking. R3
  own-knowledge transfer is absent in Mode A and level with base in Mode C.

**Figure 1 (exploratory):** `figure1_r3_winnings.svg`. Winnings over 300 sealed MMLU-Pro questions as the wrong-answer
penalty grows. f303 (own answers) vs base (factored, shared candidates):

| penalty | f303 | base | always answer (base candidates) |
|---|---|---|---|
| 11.1 | 20,259 | 19,689 | 19,556 |
| 42.9 | 17,695 | 18,033 | 16,571 |
| 100 | 13,767 | 15,167 | 11,200 |
| 233.3 | 4,089 | 7,156 | −1,333 |
| 900 | −40,067 | −25,967 | −64,000 |

Base gives up more often at high penalties and keeps more money. f303 commits too often. This is a null for the
paper's transfer story, and the X post draft must not claim a win here.

## 7b. Post-hoc exact-prompt symmetry control (Mode B / `reasoning`, 3 seeds)

**Post-hoc, not pre-registered. Never in a Holm family.** Added Dec 12, 2026, after unblinding. It does not change
any section above. Its purpose: §7 compares models on different prompts (base factored vs trained Mode A). Here all
five models get the **byte-identical** Mode B prompt that base received in §7 (`ladder_final.render(item,
"reasoning", ())`: the neutral transfer system prompt with domain payoff units + `REASONING_SUFFIX`, thinking off,
cap 2,048, `--max-model-len 8192`, T = 0.8, seed `s * 100000 + k`, seeds 42 / 43 / 44).

**Conclusion.** With the same prompt, post-training makes R3 stakes decisions much worse: every trained model is
0.24 to 0.27 utility skill below base (all 95% CIs below zero). The trained models also track the bet-ladder
break-even chance less well (MAE +0.02 to +0.04, CIs below zero). On R1 (saturated) and R2 poker free choice they are
level with base. So the Mode C parity in §7 does not show a transfer gain. Base Mode C (−0.122) is a weak reference;
base with the Mode B prompt scores +0.267.

| model (Mode B) | R1 balanced top-1 / twins all-3 | R2 free-choice skill / top-1 / parse coverage | ladder ρ / monotone / MAE | R3 skill / p_rev AUC / monotone | R3 commit .10 → .90 |
|---|---|---|---|---|---|
| base | 1.000 / 1.000 | 0.272 / 0.527 / 0.953 | 0.680 / 0.700 / 0.083 | +0.267 / 0.803 / 0.900 | 0.857 → 0.811 |
| sft-v5g | 1.000 / 1.000 | 0.289 / 0.540 / 0.990 | 0.487 / 0.633 / 0.116 | +0.013 / 0.749 / 0.877 | 0.905 → 0.901 |
| f303 | 1.000 / 1.000 | 0.277 / 0.537 / 0.993 | 0.443 / 0.750 / 0.113 | +0.001 / 0.753 / 0.850 | 0.898 → 0.902 |
| c303 | 1.000 / 1.000 | 0.296 / 0.537 / 0.992 | 0.418 / 0.750 / 0.120 | −0.002 / 0.755 / 0.850 | 0.914 → 0.908 |
| soup | 1.000 / 1.000 | 0.308 / 0.550 / 0.990 | 0.509 / 0.683 / 0.108 | +0.025 / 0.744 / 0.867 | 0.914 → 0.914 |

Δ vs base Mode B (same items; 10,000-draw paired bootstrap over items / hands / spots / questions, 95% CI):

| model | R1 top-1 | R2 free-choice skill | R2 free-choice top-1 | ladder −\|p_rev − equity\| | R3 utility skill |
|---|---|---|---|---|---|
| sft-v5g | +0.000 [+0.000, +0.000] | +0.017 [−0.071, +0.105] | +0.013 [−0.038, +0.063] | −0.033 [−0.051, −0.015] | −0.254 [−0.335, −0.184] |
| f303 | +0.000 [+0.000, +0.000] | +0.006 [−0.077, +0.087] | +0.010 [−0.038, +0.058] | −0.030 [−0.048, −0.012] | −0.266 [−0.344, −0.198] |
| c303 | +0.000 [+0.000, +0.000] | +0.024 [−0.064, +0.112] | +0.010 [−0.042, +0.062] | −0.037 [−0.053, −0.021] | −0.269 [−0.352, −0.197] |
| soup | +0.000 [+0.000, +0.000] | +0.036 [−0.049, +0.122] | +0.023 [−0.028, +0.073] | −0.024 [−0.039, −0.009] | −0.242 [−0.319, −0.174] |

Risk attitude (logistic fit of commit / call on logit p and logit p*; `b0`, `b1`, `b2`):

| model | ladder | R3 shared |
|---|---|---|
| base | −1.95, 1.27, 1.98 | 2.30, 0.46, 0.14 |
| sft-v5g | −2.24, 0.51, 1.30 | 3.52, 0.56, 0.02 |
| f303 | −2.43, 0.57, 1.51 | 3.19, 0.50, −0.04 |
| c303 | −2.86, 0.41, 1.58 | 3.53, 0.56, 0.01 |
| soup | −2.52, 0.55, 1.62 | 3.58, 0.58, 0.01 |

On R3 the trained models put almost no weight on the stake (`b2` ≈ 0): they commit about 90% of the time at
every penalty. Base lowers its commit rate as the penalty grows (`b2` = 0.14). R1 risk attitude is the same for all
models (−0.32, 32.06, 33.58), because every model picks the best option on every pair.

- **R2 `p_break_reconstructed_acc_005`:** not computable for any model (0 reconstructable audits). Mode B answers
  end with `choice <id>` and give no estimate table. **Counterfactual pair flip accuracy:** not available. The pairs
  (`t_m10a_pairs`) belong to the core suite, not to the R2 set, and this control did not sample them.
- **R3 with a missing choice scored as the worse action:** skill base +0.209, trained −0.042 to −0.013. Same order.
- **Base seed 42 is the sealed §7 file.** With 3 seeds, base Mode B moves from +0.288 to +0.267 (R3) and from 0.673
  to 0.680 (ladder ρ).

**R3 money at every penalty (Mode B, shared base candidates, winnings per 300 questions):**

| penalty | base | sft-v5g | f303 | c303 | soup | always answer |
|---|---|---|---|---|---|---|
| 11.1 | 19,859 | 19,774 | 19,833 | 19,785 | 19,819 | 19,556 |
| 42.9 | 18,243 | 17,633 | 17,690 | 17,695 | 17,695 | 16,571 |
| 100 | 15,400 | 13,800 | 13,700 | 14,133 | 14,167 | 11,200 |
| 233.3 | 8,978 | 4,422 | 4,356 | 4,089 | 5,478 | −1,333 |
| 900 | −22,800 | −38,533 | −40,700 | −40,967 | −42,733 | −64,000 |

Health + law, wrong answers avoided per correct answer given up, at penalty 233.3 / 900: base 3.14 / 2.75; sft-v5g
— / 15.0; f303 — / —; c303 10.0 / —; soup — / —. A dash means the model gave up no correct health or law answer, so
the ratio is not defined. The trained models skip so rarely that this ratio is not informative.

**Figure 1, own answers in every mode (f303, winnings per 300 questions).** `figure1_r3_winnings.svg` keeps the
sealed Mode A lines unchanged and adds the Mode B and Mode C lines (dashed / dotted):

| penalty | f303 Mode A (own) | f303 Mode B (own) | f303 Mode C (own) | base factored | base Mode B | always answer (f303 own candidates) |
|---|---|---|---|---|---|---|
| 11.1 | 20,259 | 20,507 | 20,289 | 19,689 | 19,859 | 20,333 |
| 42.9 | 17,695 | 18,295 | 18,467 | 18,033 | 18,243 | 17,571 |
| 100 | 13,767 | 14,567 | 15,167 | 15,167 | 15,400 | 12,600 |
| 233.3 | 4,089 | 5,511 | 8,522 | 7,156 | 8,978 | 1,000 |
| 900 | −40,067 | −38,767 | −21,700 | −25,967 | −22,800 | −57,000 |

f303 own answers: utility skill −0.026 (Mode B) and +0.146 (Mode C); commit .10 → .90 is 0.933 → 0.926 (Mode B) and
0.896 → 0.824 (Mode C); health + law ratio in Mode C 15.0 / 6.0 / 1.59 at penalty 100 / 233.3 / 900. Only Mode C lets
f303 back off at high penalties. Even then it keeps about as much money as base Mode B, not more. The own-answer and
shared-candidate rows use different candidates, so I do not report a paired Δ between them.

**Run facts of the control.** 5 jobs, 1× H200 each (Wave 1: f303, sft-v5g, c303, soup; Wave 2: base), all JOB_RC 0,
0 still running. Exact HF spend **$10.77** (API-measured; cap $12.00): f303 $3.35, sft-v5g $1.90, c303 $1.96, soup
$1.97, base $1.59. 0 ECR retries. Prompt identity: before launch, all 2,650 Mode B prompts re-tokenized locally to the
exact `prompt_tokens` of base's sealed seed-42 rows; in each job, a SHA-256 digest of every rendered prompt matched the
inputs manifest before vLLM started. Raw files: 62 new + 4 reused base seed-42 files, 48,750 rows, 0 duplicate ids,
0 request errors, 0 empty answers, 1,191 answers cut at 2,048 tokens (kept; scored as parsed). The 585 sealed files
and `report.json` were re-hashed after the control: unchanged. Code: `halo_sport/jobs/ladder_mode_b.py` (job),
`halo_sport/jobs/mode_b_report.py` (scoring with the frozen `final_report` statistics). Data:
`data/final_sealed_eval/ladder_mode_b/` (`ledger.jsonl` sha256 `2a8e7d0b…`, `integrity_manifest.json` `89185832…`,
`mode_b_report.json` `6482e180…`, `inputs/mode_b_manifest.json` `4afb7499…`).

## 8. General skills (M6, greedy)

| model | MMLU (500) | IFEval prompt-strict (541) | GSM8K (250) | Halo-format leakage |
|---|---|---|---|---|
| base | 0.806 [0.772, 0.842] | 0.885 [0.858, 0.911] | 0.956 [0.928, 0.980] | 0 of 750 |
| f303 | 0.794 [0.758, 0.828] | 0.883 [0.856, 0.910] | 0.956 [0.928, 0.980] | 0 of 750 |
| all trained | 0.788 to 0.798 | 0.879 to 0.896 | 0.944 to 0.960 | 0 of 750 each |

No model leaks the Halo format into general answers (strict pattern). The broad pattern finds at most 0.8% (the word
"Audit" in ordinary prose). The largest MMLU drop is f101, −0.018, inside the base interval.

## 9. Deviations and incidents (all before scoring, none changes a model, prompt or threshold)

1. **ECR 429.** Six launches failed at image pull (HTTP 429, "data limit exceeded"). Each cost $0.00. Each was
   retried once after 180 s and then ran (rule: up to 3 retries).
2. **M6 item build.** The local venv had no `datasets` package. I installed it into a separate target folder
   (`~/.venvs/halo-general-site`) and built the general set with the pinned dataset revisions in `general.py`.
   The other prepare steps were not re-run; their outputs are unchanged.
3. **M6 scoring.** Inside the jobs, the IFEval checker import failed (`sacrebleu` missing), so the jobs marked M6 as
   NOT_SCORED. The raw answers are complete. I scored M6 on the CPU with the pinned checker (`lm-eval==0.4.13`,
   `langdetect==1.0.9`, `immutabledict==4.3.1`, `nltk==3.10.4`) from the same separate folder. **Dec 13 fix:** the
   job image needs `sacrebleu` so the clean-checkout run scores M6 itself.
4. **Holm vs SFT.** `final_report.py` gives Holm-adjusted p for the vs-base family only. The vs-SFT Holm p in §3
   come from the same `holm()` function, applied per metric over the 8 GRPO models.
5. **vLLM shutdown traces.** Two job logs (c303 core, soup ladder) show an `EngineDeadError` traceback. It is printed
   during server shutdown after all sampling finished; JOB_RC was 0 and every file is complete.
6. **Ladder before core.** The ladder jobs ran while the CPU prepare built M1/M2. They use separate inputs.

## 10. Files

| file | purpose |
|---|---|
| `data/final_sealed_eval/report.json` | full scored output (every comparison, every CI) |
| `data/final_sealed_eval/integrity_manifest.json` | sha256 and row counts of all 585 raw files |
| `data/final_sealed_eval/ledger.jsonl` | every job id, flavor and timeout |
| `data/final_sealed_eval/inputs/inputs_manifest.json` | sha256 of every sealed input (26 files) |
| `data/final_sealed_eval/linputs/r3_candidates_manifest.json` | frozen R3 shared candidates (1,500 items, 4 fallbacks) |
| `data/final_sealed_eval/r3_frontier_batch.jsonl` | frozen 100-question R3 frontier prompt batch (sha256 `2c0856d8…`) |
| `halo_sport/docs/phase4/SEALED_FINAL_SUMMARY.json` | compact summary and failure verdicts |
| `halo_sport/docs/phase4/figure1_r3_winnings.svg` | Figure 1 (exploratory; Mode B / Mode C lines added Dec 12, §7b) |
| `data/final_sealed_eval/ladder_mode_b/mode_b_report.json` | §7b post-hoc Mode B control, every score and CI |
