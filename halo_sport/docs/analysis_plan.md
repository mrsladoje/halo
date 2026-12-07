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
