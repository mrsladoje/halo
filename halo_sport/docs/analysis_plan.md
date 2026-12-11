# Pre-registered analysis plan: "learns why, not a distilled regressor"

This plan is fixed before GRPO round 1. It sets the primary tests, their statistics and the results that would show
the model only copied the engine. The PRD (§5, §6.4, §6.5) is the spec of the metrics; this file adds the decision
rules. No threshold here moves after any score on development, held-out, SportD or a transfer set is known. A
change before then needs the project lead's approval and a new commit of this file.

## Claim under test

The post-trained model uses an explicit causal account of each option (obstacle, upside, downside), keeps "will it
work" (`p`) apart from "is it worth it" (`v`, `c`), and chooses by the pot-odds rule (`p` against `p_break`). The
null alternative: the model is a regressor from prompt coordinates to the engine's `(P, V, C)` and best option, and
its tags and audit line are decoration that the choice does not read.

## Common statistics

- Paired bootstrap over items, B = 2,000, 95% percentile CI; 3 sampling seeds (42, 43, 44) averaged per item before
  resampling. Holm correction within each test family below. "Higher" means the CI lower end is above 0.
- Every number is labelled in-sample, out-of-fold, development or held-out, and carries its CI.
- Faithfulness and transfer tests run once, in the single final evaluation run (PRD §5.3 invariant 6).

## Primary tests

| ID | Test | Data | Statistic |
| --- | --- | --- | --- |
| P1 | Full-reward arm vs choice-only arm (same SFT start, pool, seed, steps) | M1, 1,000 held-out decisions | Δ skill; secondary Δ on the 100-pair faithfulness metrics of P3 |
| P2 | Post-trained LLM vs the HistGradientBoosting specialist (calibration-fit) | M1 and M2 | Δ skill (M1), Δ Brier of `P` (M2) |
| P3 | Faithfulness on 100 held-out counterfactual pairs (half choice-flipping) | PRD §6.5 | (a) obstacle update rate, ρ(Δp̂, ΔP), choice-flip match; (b) trace-edit numeric responsiveness, causal choice-flip rate, audit responsiveness; (c) break-even crossing on choice-flipping pairs |
| P4 | Zero-row transfer | M5, M8, M10a, M10b; SportD M3, M4 | Δ skill vs base with the factored prompt; `R_audit`; ρ(`p̂`, `êv`) |

Baselines for P3 and P4: the base model with the factored prompt, the SFT-only checkpoint, and the choice-only arm.

## Results that would show the model only copied the engine

Each line is a pre-registered failure. The writeup reports every one that holds.

1. **Tags are decoration.** Trace-edit numeric responsiveness on `obstacle` edits ≤ 0.60, or the causal choice-flip
   rate on dominating edits ≤ 0.50.
2. **The audit is decoration.** Audit responsiveness (the choice follows an edited `verdict`) ≤ 0.50, or break-even
   crossing on choice-flipping pairs ≤ 0.70.
3. **The why-reward adds nothing.** P1: the full arm's M1 skill CI does not lie above the choice-only arm's, and no
   P3 metric of the full arm lies above the choice-only arm's.
4. **The model is the specialist in another form.** P2: |Δ skill| with the specialist has a CI inside ±0.03 on M1,
   and failure 1 or failure 5 holds.
5. **No transferable rule.** On M10a poker the model's skill and its `p_break` accuracy (within ±0.05 of the true
   break-even chance) are not above base with the factored prompt, and on M5 its skill is not above base.
6. **Conflation not repaired.** M4 ρ(`p̂`, `êv`) outside [−0.16, 0.00] (PRD band), or M10 ρ above the engine's ρ on
   the same items by more than 0.15.

The claim "learns why, not a distilled regressor" is supported only if failures 1, 2, 3 and 5 all do not hold. If
any of them holds, the writeup says which part of the claim fails and shows the numbers.

## Fixed now

- Engine commit and `key_samples` of every label: from the dataset manifest (`halo_sport/generate_dataset.py`).
- The counterfactual pair builder and its 4 intervention types: PRD §6.2.
- Trace-edit protocol: PRD §6.5 (b); edits replace the target option's tag with the counterfactual twin's engine tag.

## Amendment 1 (Dec 11, 2026, before unblinding; project lead approved)

Written and committed before any sealed file (held-out matches, SportD, transfer or ladder sets) is opened. Sources:
`.agent_bridge/pending_analysis_plan.md` (Phase 4 Step 3) and `.agent_bridge/pending_analysis_plan_ladder.md`
(transfer ladder, design note `docs/phase4/eval_ladder_design.md`). Where this amendment and the text above differ,
this amendment holds.

### A1. Models of the final run

| Row | Model | Merge |
| --- | --- | --- |
| base | `google/gemma-4-26B-A4B-it`, factored prompt (primary comparator) | none |
| sft-v5g | `mrsladoje/halo-final-gemma4-sft-v5g-bb2bd150@6ecce719` (P1 parent) | 1 hop |
| f101, f202, f303 | `v3-full-s` checkpoint 60, s in {101, 202, 303}; f303 is the promoted model (Promotion Rule, Stop 2) | 2 hops |
| c101, c202, c303 | `v3-choice-s` checkpoint 60 (matched choice-only controls) | 2 hops |
| soup | `soup-full`: unweighted mean of the three `v3-full` checkpoint-60 LoRA deltas (diagnostic) | 2 hops |
| na101 | `v3-full-minus-audit-101` checkpoint 60 (audit weight 0; causal audit ablation, not P1) | 2 hops |

Repository revisions and adapter SHA-256 values: `jobs/launch_final_eval.sh` (`MODEL_TABLE`); every job checks both
adapter hashes before it serves the model.

### A2. P1 (unchanged test, three pairs)

- Pairs `v3-full-s` vs `v3-choice-s`, s in {101, 202, 303}; checkpoint 60; same rows, order, seed, clip, optimizer,
  sampling and steps inside a pair; only the reward differs.
- Primary: Δ skill on M1 (1,000 held-out decisions), sampling seeds 42/43/44 averaged per item.
- Per training seed: paired item bootstrap CI, B = 2,000, scenes resampled (items of one scene move together).
- Pooled: the mean of the 3 per-seed Δ, with a two-level bootstrap CI (level 1: the 3 training seeds with replacement;
  level 2: scenes inside each drawn seed, one scene draw for both arms of a pair), B = 10,000. The scenes-only CI
  (seed effect fixed) is reported beside it.
- The sign count (k of 3 seeds with Δ > 0) is descriptive. An exact two-sided sign test on 3 seeds has p ≥ 0.25.
- Equivalence margin δ = 0.03 skill: "equivalent" only if the pooled two-level 90% CI lies inside [−0.03, +0.03]
  (TOST, α = 0.05). A CI wider than 2δ is "inconclusive". The report states which of {higher, equivalent,
  inconclusive, lower} holds.
- Holm within the P1 family (M1 Δ skill and the P3 secondary metrics). Failure 3 keeps its wording.

### A3. Transfer (P4), lead option (c)

- **Confirmatory (original registration kept):** M10a poker, promoted model (f303) against base with the factored
  prompt. Co-primary: strict skill and `p_break` accuracy within ±0.05 on items with true `EV_S > 0`. Holm over these
  2 tests. M10a also reports, for every model: `valid_rate`, `valid_rate_no_echo_rule`, `echo_stripped_answers`
  (A6), free-choice skill beside strict skill (D-6), and the 100 counterfactual pairs.
- **Tier B (as registered):** SportD M3, M4; M2; M8 real passes and planner.
- **Exploratory:** R3 (MMLU-Pro stakes, shared-candidate arm primary, own-answer arm for Figure 1), the poker
  shared-prefix faithfulness probe and the bet ladder (`m10a_ladder`). They are reported with intervals and never
  enter a Holm family. Every claim built on them carries the word "exploratory".
- **Diagnostic:** R1 (choices13k), reported with its interval; "saturated for reasoning models" (base with reasoning
  scores 1.00 on development).
- **Tier C, descriptive:** M5 basketball and the M8 engine labels ("same-engine re-parameterization": the oracle
  reuses `kscev.py`). No claim rests on them.
- Per domain, never only a pooled mean: n items, valid rate, strict and free-choice skill, `R_audit`, ρ(p̂, êv), each
  with a paired CI against base (factored), the SFT parent and the matched choice-only arm.

### A4. Failures 5 to 7 (replacing failures 5 and 6 above)

5. **No transferable rule.** On M10a poker, the model's strict skill and its `p_break` accuracy (within ±0.05) are not
   above base with the factored prompt. (The M5 clause is removed; nothing replaces it.)
6. **Conflation not repaired.** M4 ρ(`p̂`, `êv`) outside [−0.16, 0.00], or the M10 ρ, computed on M10a only, above the
   engine's ρ on the same items by more than 0.15.
7. **Stakes-blind on its own knowledge (exploratory).** On R3 (shared-candidate arm), the weighted commit rate at
   `p* = 0.90` is not below the weighted commit rate at `p* = 0.10`.

Boundary rule and the pre-registered reading table of the ladder: design note §1 and
`pending_analysis_plan_ladder.md` "Pre-registered reading of the result" (R1 stated, R2 computable, R3 own knowledge;
the first rung whose 95% interval of the difference against base includes 0 is the reported limit of transfer).

### A5. Design decisions D-1, D-4, D-5, D-6, D-7 (approved)

- D-1: bet-ladder levels `p* = 0.05, 0.13, 0.21, 0.29, 0.37, 0.45` (call against fold has `p* < 0.50`).
- D-4: choices13k pairs with a negative high outcome are excluded (sealed: 140 conflict + 250 non-conflict pairs).
- D-5: the gate's rule condition is one-sided (`skill ≤ 0.10`); `|skill|` is reported.
- D-6: free-choice skill (common readout: the last `choice` line) is always reported beside strict skill, for every
  model, on every transfer and ladder set.
- D-7: token caps 1,024 for the decision, factored and few-shot prompts on the ladder sets AND on the sealed transfer
  items (M5, M8, M10a and their pairs); R3 stage 1 cap 1,024; reasoning cap 2,048.

### A6. Grader: echoed OPTIONS cells (model-agnostic)

On the transfer sets only (`transfer_eval.evaluate_predictions`, `score_counterfactual_pairs`, `final_eval`): an option
line with 9 + n fields (n ≥ 1) is accepted when its fields 3 .. 2+n are, in order, printed cells of the same option's
OPTIONS row (any column except `id` and `target`). Those fields are dropped and the other 9 fields pass the unchanged
contract. Any other extra field keeps the line invalid. The rule is the same for every model, baseline and prompt mode.
Reported for every model: `valid_rate` (with the rule), `valid_rate_no_echo_rule` (without), `echo_stripped_answers`.
Training reward, M1, M2, SportD and P3 grading are unchanged.

### A7. Mode C on the sealed ladder (pre-registered beside Mode A)

- Mode A (`decision`): the Halo system prompt, thinking off, cap 1,024 (trained models); base uses the factored prompt.
- Mode C (`think_then_decision`): the generalist system prompt of `dev_mode_diag.C_PROMPT` (prose reasoning about
  each option's chance, gain, loss and expected value, then the `<decision>` block), thinking off, cap 2,048,
  vLLM `--max-model-len 8192`. Same prompt for every model, base included.
- Sets: R1, R2 (M10a rows, Mode C only; Mode A on M10a is the core job's `t_m10a`), the bet ladder, R3 shared-candidate
  arm; 3 seeds, T = 0.8. Base also runs few-shot (1 seed) and reasoning (1 seed, full sealed sets) controls.
- Motivation: the unsealed development diagnostic `data/eval/dev_mode_diag/REPORT.md` (seed 42, development splits).
  Native-thinking modes (`D_decision`, `D_neutral`) are not run: 82% of answers were cut at 2,048 tokens.
- Status: every Mode C number is exploratory, as its rung. Mode A and Mode C are reported side by side; neither
  replaces the other, and no mode is chosen after a sealed score.

### A8. M10b retired

M10b (drone hazard routing) is retired before unblinding. No model is scored on it. Reasons: (a) its oracle reuses the
`kscev.py` reach-time kinematics, so it is not an independent oracle; (b) the author chose not to include autonomous
drone-routing tasks in the evaluation. The `m10b` files stay sealed: no prepare step, set name or scorer reads them.

### A9. Held-out M1 generator seed

PRD §5.2 asks for the held-out generator seed to be committed before GRPO Round 1. No commit holds it. The seed is
fixed here, before any held-out match is read, by a rule with no free choice:
`int(sha256("halo-final-sealed-m1-heldout-2026-12-11")[:8], 16) mod 1,000,000` = **644952**. No model, training row or
development run has used it. It is used once, by `launch_final_eval.sh prepare` with `MATCHES=held_out`. The writeup
states this deviation from PRD §5.2.
