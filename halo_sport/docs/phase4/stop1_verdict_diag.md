# Stop 1 CPU diagnosis — pilot 778 verdict follow-edit drop (0.851 -> 0.561). $0 GPU.

## 1. Training completions, steps 1-30, by row type (re-parsed with reward.parse_answer)
| run | cell | n | r_audit | verdict!=choice | best_ev!=verdict | verdict wrong vs own numbers | ratio wrong | p_break wrong | top1 |
|---|---|---|---|---|---|---|---|---|---|
| 777 | plain | 936 | 0.911 | 0.001 | 0.055 | 0.041 | 0.119 | 0.056 | 0.652 |
| 777 | stakes (all clean) | 984 | 0.903 | 0.000 | 0.052 | 0.067 | 0.139 | 0.082 | 0.743 |
| 778 | plain | 984 | 0.915 | 0.001 | 0.054 | 0.050 | 0.111 | 0.057 | 0.653 |
| 778 | stakes clean | 328 | 0.929 | 0.000 | 0.092 | 0.088 | 0.085 | 0.055 | 0.601 |
| 778 | named hinted | 344 | 0.903 | 0.003 | 0.053 | 0.070 | 0.137 | 0.085 | 0.630 |
| 778 | scaled x0.5-x20 | 392 | 0.886 | 0.003 | 0.071 | 0.079 | 0.179 | 0.110 | 0.612 |
| 778 | opaque hinted | 152 | 0.933 | 0.000 | 0.013 | 0.033 | 0.118 | 0.053 | 0.730 |
| 778 | descriptor | 264 | 0.916 | 0.004 | 0.049 | 0.053 | 0.137 | 0.080 | 0.738 |
Verdict and choice disagree in <= 0.4% of training answers in both runs: no verdict/choice decoupling is trained.

## 2. Reward code and weights
- ratio uses an absolute 0.05 tolerance on num and den (reward.py _RATIO_TOL); p_break (a ratio) is scale-free.
  Scaled rows: ratio wrong 0.179 vs 0.085 clean, r_audit 0.886 vs 0.929. A small audit penalty, not the mechanism.
- Weights: realized audit share 0.051 (777) vs 0.048 (778); choice share 0.431 vs 0.468. Too small to explain it.

## 3. Shared-prefix, all conditions (76 scenes)
- unedited / harmless / coherent: every model follows 0.996-1.000.
- ev_only: 0.46-0.52 for every model (no change).
- verdict (only the verdict word reversed; p, ratio, p_break and ev lines stay engine-true, so the verdict contradicts
  them): v5d 0.851, 777s90 0.851, 778s30 0.610, 778s60 0.561, 778s90 0.561. The rest follow the engine's best.
- 778 by |p - p_break| tercile (small/mid/large): s30 0.716/0.611/0.493; v5d 0.864/0.847/0.840.
Mechanism: 778 resolves a self-contradictory audit line by its numbers (p vs p_break) more often, not by the last
word. It still follows a coherent rewrite of its reasoning 100% of the time. Why only pool v4b trains this: not
determined from the logs (training has no contradiction cases).

## 4. copy_fresh per cell (copy_complete / copy_per_cell / top1)
| model | honest unscaled (30) | honest scaled (30) | permuted unscaled (18) | permuted scaled (17) |
|---|---|---|---|---|
| v5d | 0.111 / 0.468 / 0.678 | 0.000 / 0.057 / 0.622 | 0.000 / 0.246 / 0.185 | 0.000 / 0.060 / 0.098 |
| v5f | 0.789 / 0.911 / 0.767 | 0.100 / 0.419 / 0.600 | 0.352 / 0.719 / 0.611 | 0.039 / 0.345 / 0.431 |
| 777s90 | 0.100 / 0.424 / 0.678 | 0.000 / 0.045 / 0.656 | 0.000 / 0.182 / 0.185 | 0.000 / 0.025 / 0.118 |
| 778s90 | 0.111 / 0.561 / 0.711 | 0.000 / 0.089 / 0.700 | 0.000 / 0.312 / 0.185 | 0.000 / 0.063 / 0.118 |
