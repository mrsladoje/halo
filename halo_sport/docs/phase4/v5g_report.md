# sft-v5g one-shot result (Phase 4, Dec 10)

sft-v5g is one SFT hop from sealed sft-v5@b3f0f31f (r32 + r32 = r64, 2 epochs), sealed at
mrsladoje/halo-final-gemma4-sft-v5g-bb2bd150@6ecce719 (sft-adapter = epoch 2, mid-adapter = epoch 1; adapters only,
SHA-256 at the destination equal to the job's). Job p4-step1c-v5g-1210-163130: 81 min, $6.75; Phase 4 total $43.37.
Data: build_sft_v5g.py (4,465 rows, 60% v5 replay, positions 25/25/25/25, scale 54% of pairs, shuffle 53%, extras 47%,
opaque 26% of hinted, leak check 0). New suite copy_fresh2: 115 items, 36 untouched dev scenes.

| metric (bar) | v5d | v5f | v5g mid | v5g final |
|---|---|---|---|---|
| Gate 2 green | yes | no (IFEval 2.03) | yes (IFEval 1.48) | yes (IFEval 0.92, MMLU -0.2, leaks 0/0, rho 0.087) |
| dev skill (>= 0.760) | 0.756 | 0.742 | 0.753 | 0.751 (vs v5d -0.005, CI -0.042..0.031) |
| coherent (1.00) / verdict follow-edit (>= 0.85) | 1.00 / 0.851 | 1.00 / 0.877 | 1.00 / 0.939 | 1.00 / 0.917 |
| pairs5d both correct | 0.633 | 0.608 | 0.646 | 0.650 |
| proxy_dice stake_copy_all (>= 0.88) | 0.488 | 0.505 | 0.577 | 0.597 (+0.108, CI 0.067..0.152, McNemar p 1.3e-4) |
| proxy_dice top-1 (>= 0.90) | 0.778 | 0.817 | 0.868 | 0.870 (+0.092, CI 0.053..0.132, p 0.0033) |
| proxy_dice cost-critical top-1 (>= 0.85, n 21) | 0.540 | 0.635 | 0.651 | 0.635 (+0.095, CI -0.064..0.238, p 0.45) |
| copy_fresh scaled-permuted complete / per-col / top-1 (0.70 / 0.90 / 0.80) | 0.00 / 0.06 / 0.10 | 0.04 / 0.34 / 0.43 | 0.88 / 0.98 / 0.84 | 0.80 / 0.96 / 0.84 (p 2.4e-4) |
| copy_fresh2 scaled-permuted complete / per-col / top-1 | 0.57 / 0.70 / 0.49 | 0.65 / 0.84 / 0.48 | 0.83 / 0.91 / 0.68 | 0.86 / 0.91 / 0.70 |
| copy_fresh2 all complete / top-1 | 0.66 / 0.73 | 0.72 / 0.74 | 0.85 / 0.82 | 0.86 / 0.81 (+0.200, CI 0.122..0.289, p 4.8e-7) |
| copy5d (>= 0.90) | 0.836 | 0.719 | 0.875 | 0.867 (+0.031, CI -0.017..0.081) |
| copy5e (>= 0.80) | 0.444 | 0.528 | 0.772 | 0.772 (+0.328, CI 0.250..0.403, p 1e-11) |

Bottlenecks behind the missed bars (raw completions, p4_fail_taxonomy):
- proxy_dice stake_copy_all: 223 of 600 final answers echo the prompt's `event` text into the option line, so the
  fixed 9-field line cannot be read (coverage 0.627). Of the readable answers, 358 of 376 (95%) copy v and c exactly.
- proxy_dice top-1: the first error of 39 of 78 wrong answers is a wrong dice probability (exact combinatorics, never
  trained); copy is the first error of 27. Without any copy or format error the top-1 ceiling is about 0.92.
- copy_fresh2 scaled-permuted top-1: summary-layout items copy at 0.98 and the wrong answers are p estimates (9 of 12);
  table-layout items (6 items) copy at 0.50 (the model takes aim_y / dist_m next to the reserved slot) but answer
  correctly every time the copy is complete.
- copy5e: the copy errors are row shifts (another option's value), 90 of 182 wrong cells. copy5d: p estimate errors
  are the first error of 27 of 44 wrong answers.
- dev skill: the bar 0.760 is above the reference (0.756); the paired difference to v5d is -0.005 with a CI over 0.
