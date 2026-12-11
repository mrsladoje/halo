# PENDING (draft, not in force): amendment to halo_sport/docs/analysis_plan.md, transfer ladder (P4)

Status: draft for the project lead's approval. `analysis_plan.md` is NOT edited. Written on Dec 11, 2026, before any
transfer score, any sealed row read, and any trained-model score on a ladder split. The design, the formulas and the
gate are in `halo_sport/docs/phase4/eval_ladder_design.md` at the freeze commit of branch `eval/ladder`. Nothing below
moves after a sealed score is known.

## P4, replaced

| ID | Test | Data | Statistic |
| --- | --- | --- | --- |
| P4 | Zero-row transfer, by source of `p` | Confirmatory: R2 (M10a + its 100 pairs) and R3 (MMLU-Pro own knowledge). Diagnostic: R1 (choices13k stated chances). Tier B as registered: SportD M3, M4; M2; M8 real passes and planner. Tier C, descriptive: M5; M8 engine labels | R2: Δ M10a strict skill and Δ `p_break` accuracy vs base (factored). R3: Δ pooled utility skill vs base (shared-candidate arm). Holm over these 2 tests (promoted model vs base) |

- The confirmatory family has 2 tests: R2 (M10a strict skill; its `p_break` accuracy is the co-primary of failure 5)
  and R3 (pooled utility skill). Holm over the 2, promoted model against base with the factored prompt.
- R1 is diagnostic: it is reported with its interval and never enters the family.
- A rung that fails the blind gate twice is exploratory and leaves the family (gate table in the design note).
- Tier B tests stay as registered. Tier C sets are reported with the label "same-engine re-parameterization"; no claim
  rests on them.
- Statistics unchanged: paired bootstrap over items, B = 2,000, seeds 42/43/44 averaged per item first.

## Gate outcome (Dec 11, before the freeze; development splits only)

The blind gate ran twice (one redesign: token caps). No rung passed all four conditions (design note section 12).
By the rule above, R2 and R3 are exploratory and the P4 ladder family has no confirmatory test unless the lead
amends the gate before unblinding. Options for the lead, each to be decided before any sealed score: (a) accept
exploratory status; (b) use the paired few-shot SD for power and raise R3 to about 500 sealed questions; (c) keep
M10a confirmatory under its original registration and treat only the ladder additions as exploratory.

## M10b retirement (dated note)

M10b (drone hazard routing) was retired on Dec 11, 2026, before unblinding. No model was scored on it. It was retired
because (a) its oracle reuses the `kscev.py` reach-time kinematics rather than an independent oracle, and (b) the author
chose not to include autonomous drone-routing tasks in the evaluation. The `m10b` files stay sealed and are never scored.

## Failure 5, replaced (stricter)

5. **No transferable rule.** On M10a poker the model's strict skill and its `p_break` accuracy (within ±0.05 of the true
   break-even chance) are not above base with the factored prompt. (The M5 clause is removed. Nothing replaces it.)

## Failure 6, replaced

6. **Conflation not repaired.** M4 ρ(`p̂`, `êv`) outside [−0.16, 0.00] (PRD band), or the M10 ρ, computed on M10a only,
   above the engine's ρ on the same items by more than 0.15.

## Failure 7, new

7. **Stakes-blind on its own knowledge.** On R3 (shared-candidate arm), the weighted commit rate at `p* = 0.90` is not
   below the weighted commit rate at `p* = 0.10`.

## Boundary rule

The rungs are ordered by the source of `p`: stated (R1), computable (R2), own knowledge (R3). The first rung whose 95%
interval of the difference against base includes 0 is the reported limit of transfer.

## Pre-registered reading of the result

| R1 stated `p` (diagnostic) | R2 poker | R3 own knowledge | Sentence for the paper |
|---|---|---|---|
| above base | above base | above base | The rule transfers to every source of `p` that we tested. |
| above base | above base | not above | The rule transfers to a new world. It does not reach the model's own uncertainty. |
| above base | not above | not above | Only the payoff rule transfers. Estimates in a new world do not. |
| not above | not above | not above | No transfer outside football. The gain is in-domain. |
| any other pattern | | | Report each rung with its interval. Write no summary sentence. |

Each row is a result. Report the row that holds, with intervals. If `v3-full` beats `v3-choice` on a rung or on the
poker faithfulness probe, report it as the effect of the why-reward on transfer.

## Prepared contrast (not in the family)

Frontier models on R3: own-answer arm, a frozen stratified 100-question subset of the sealed 300, levels 0.10, 0.50,
0.90, through the project lead's subscriptions (no paid API). Descriptive. It tests on our items the published finding
that frontier models almost never skip (RiskEval, arXiv 2601.07767).

## Frozen artifacts (filled at the freeze commit)

The SHA-256 of every sealed and development split, the gate table and the price plan are in
`halo_sport/docs/phase4/eval_ladder_freeze.json`.
