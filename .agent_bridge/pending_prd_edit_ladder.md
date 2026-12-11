# PENDING (draft, not in force): PRD edit for the transfer ladder

Status: draft for the project lead's approval. `halo_sport/docs/PRD.md` is NOT edited. Dec 11, 2026, before any
transfer score. Apply only together with `.agent_bridge/pending_analysis_plan_ladder.md`.

## §5.1 table: replace rows M5 and M10, add rows R1 and R3

- **M5** (Target column, append): "Tier C: same-engine re-parameterization (the oracle reuses `kscev.py`). Descriptive;
  no claim rests on it."
- **M8** (Target column, append): "The engine-label part is Tier C (same engine). The real robot passes and the planner
  comparison stay Tier B."
- **M10** (replace): "**Non-sport transfer, poker (R2):** (a) 200 poker pot-odds decisions with exact card-counting
  labels and their 100 counterfactual pairs; the 5-condition shared-prefix faithfulness probe on these rows; a bet
  ladder of 60 spots × 6 bet sizes graded on the revealed chance against the exact equity. Zero non-sport training rows.
  (b) M10b drone: retired Dec 11, 2026 before unblinding, never scored (analysis plan amendment)."
- **R1** (new): "**Stated-chance gambles (diagnostic):** 500 choices13k gamble pairs (250 where the likelier option is
  not the best), plus 100 one-stake twins. Balanced top-1. Baselines: likelier, higher payoff, cost-blind `p × V`,
  human choice rate. Diagnostic only."
- **R3** (new): "**Stakes on own knowledge (headline):** 300 MMLU-Pro questions (health and law at twice the rate),
  answer key grading, no judge. Commit or skip on a shared proposed answer at 5 break-even levels (0.10 to 0.90).
  Pooled utility skill; stakes test; revealed chance; money figure on the own-answer arm."

## §5.3 invariant 6: add

"The ladder sets `r1`, `r3` and `m10a_ladder` are sealed like the transfer sets (`sealed.TRANSFER_SETS`)."

## §6.5: add one paragraph

"Transfer ladder: the rungs differ only in the source of `p` (stated, computable, own knowledge). One instrument on every
rung: change only the stakes and read where the choice flips. Every model decides on identical inputs (shared
candidates in R3, shared prefixes in the faithfulness probe). Readout: the last `choice` line. Design note:
`halo_sport/docs/phase4/eval_ladder_design.md`."

## §5.1 Cost line: add

"The ladder's sealed-run price per model and set is measured by the blind gate job
(`halo_sport/docs/phase4/eval_ladder_price.json`)."

Gate outcome (Dec 11): no rung passed the blind gate after one redesign; every new ladder line in the PRD is
"exploratory" unless the lead amends the gate before unblinding (design note section 12).
