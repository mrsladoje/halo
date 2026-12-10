# Step 3 Probe table (seed 404, checkpoint 60; not P1)

Parent sft-v5g final. Probes: v3-full, seed 404, STEPS 90 / STOP 60 / SAVE 30, sync 3, max_grad_norm 0.010972.
Repos: `mrsladoje/halo-p4-rlv3-probe-v4c404-bb2bd150@44cbf705`, `...-v4b404-bb2bd150@7730690b`. Paired deltas vs v5g
with 95% scene-bootstrap CIs. Eval jobs p4s3-probe-eval-1210-205232 and p4s3-probe-eval-c5-1210-212956 (copy5e rerun:
the first job's suite list misnamed it).

| metric | v5g | probe v4c (unseen names) | probe v4b (seen names) |
|---|---|---|---|
| Gate 2 (13 measurable checks) | green | green | green |
| MMLU / IFEval delta vs base | -0.2 / +0.92 | -0.4 / +1.29 | -0.6 / +0.74 |
| training valid, steps 1-60 (mean / min) | - | 0.9935 / 0.875 | 0.9979 / 0.9375 |
| dev skill | 0.751 | 0.783 (+0.033, 0.007..0.059) | 0.798 (+0.047, 0.013..0.082) |
| copy5d complete (decides) | 0.867 | 0.906 (+0.039, 0.006..0.078) | 0.875 (+0.008, -0.014..0.036) |
| copy5e complete (decides) | 0.772 | 0.836 (+0.064, 0.025..0.108) | 0.781 (+0.008, -0.022..0.039) |
| copy_fresh3 complete (decides) | 0.710 | 0.796 (+0.086, 0.043..0.134) | 0.731 (+0.022, -0.013..0.059) |
| copy_fresh2 complete (report-only) | 0.861 | 0.852 (-0.009, -0.024..0.000) | 0.855 (-0.006, -0.015..0.000) |
| proxy_dice top-1 (decides) | 0.870 | 0.882 (+0.012, -0.013..0.038) | 0.858 (-0.012, -0.042..0.017) |
| proxy_dice cost-critical top-1 (21) | 0.635 | 0.667 | 0.619 |
| dicex top-1, 210 cost-critical | 0.633 | 0.635 (+0.002, -0.035..0.038) | 0.590 (-0.043, -0.081..-0.006) |
| dicex readable 9-field lines | 0.532 | 0.535 | 0.492 |
| dice_contrast32 all-3-correct (cost-blind 0.00) | 0.250 | 0.219 | 0.250 |
| dc32 original / crossing / control top-1 | 0.635 / 0.521 / 0.750 | 0.708 / 0.479 / 0.781 | 0.688 / 0.531 / 0.708 |
| verdict follow-edit (> 0.60) | 0.917 | 0.930 | 0.969 |
| verdict follow-edit, checkpoint 30 | - | 0.939 | 0.969 |
| verdict by abs(p - p_break) tercile (cuts 0.05, 0.13) | 1.00 / 0.89 / 0.83 | 1.00 / 0.87 / 0.89 | 1.00 / 0.97 / 0.93 |
| ev_only follow-edit | 0.461 | 0.504 | 0.513 |
| coherent | 1.00 | 1.00 | 1.00 |
| pairs5d both-correct | 0.650 | 0.668 | 0.634 |
| Pool Rule | - | acceptable | acceptable |

Deterministic baselines on the same shared_prefix items: printed-verdict rule 1.00 on verdict and coherent, 0.00 on
ev_only; max-ev rule 0.00 on verdict, 1.00 on ev_only and coherent.

Pool Rule result: pool v4c (its probe is acceptable). No retention suite that decides shows a drop. dicex is
report-only; the v4b probe loses 0.043 there (CI excludes 0).
