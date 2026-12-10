# Phase 4 Stop 1 — sft-v5d vs pilot 777 (pool v4) vs pilot 778 (pool v4b). Development evidence only.

Parent sft-v5d @ 3c9be5c1. One seed per arm. Paired deltas vs sft-v5d, 95% bootstrap CI (copy suites resample scenes).
Pool validation = PRD-weight total on the 260 v4b validation ids (G=4, T=0.8).

| model | dev skill | Δ skill [CI] | Gate2 | MMLU Δ | IFEval Δ | copy5d | copy5e | copy_fresh | proxy_dice (cost-crit) | verdict follow-edit | pairs5d | pool val v4b |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sft-v5d | 0.756 | — | green | 0.0 | 0.55 | 0.836 | 0.444 | 0.035 | 0.778 (0.540) | 0.851 | 0.633 | 0.756 |
| 777 s30 | 0.777 | +0.021 [−0.014, +0.056] | green | −0.8 | 0.74 | 0.819 | 0.403 | 0.025 | 0.773 (0.571) | 0.842 | 0.668 | — |
| 777 s60 | 0.804 | +0.048 [+0.012, +0.084] | green | −1.0 | 1.85 | 0.839 | 0.414 | 0.025 | 0.807 (0.683) | 0.842 | 0.668 | — |
| 777 s90 | 0.792 | +0.036 [−0.001, +0.074] | green | −1.0 | 0.55 | 0.825 | 0.386 [CI excl. 0] | 0.032 | 0.795 (0.571) | 0.851 | 0.662 | 0.769 |
| 778 s30 | 0.802 | +0.046 [+0.009, +0.082] | green | −0.4 | 1.11 | 0.831 | 0.439 | 0.028 | 0.792 (0.667) | 0.610 | 0.637 | 0.765 |
| 778 s60 | 0.781 | +0.025 [−0.009, +0.059] | green | −1.0 | 1.66 | 0.828 | 0.522 [+0.042, +0.117] | 0.042 | 0.790 (0.619) | 0.561 | 0.634 | 0.773 |
| 778 s90 | 0.782 | +0.026 [−0.014, +0.065] | green | −0.2 | 0.55 | 0.869 [+0.003, +0.069] | 0.517 [+0.036, +0.111] | 0.035 | 0.823 (0.683) | 0.561 | 0.636 | 0.768 |

copy_fresh cells: every model copies 0% of permuted items and 0% of scaled items (sft-v5f: 20% / 7.8%).

Realized within-group variance shares (re-graded training completions, PRD-weight target 0.45/0.20/0.13/0.10/0.08/0.04):
- 777: choice 0.431, p 0.171, vc 0.135, why 0.118, arith 0.096, audit 0.051
- 778: choice 0.468, p 0.154, vc 0.139, why 0.105, arith 0.086, audit 0.048

Training health: is_ess_frac 0.96-0.99 both runs; valid 1.0 every step; step 38 s (60 s on sync steps); KL ≤ 0.014.
Step lock on own pool validation: 777 → 90 (0.794 v4 val); 778 → 60 (0.773 v4b val).
