# sft-v5f one-shot result (Phase 4, Dec 10) — FAIL, RL parent stays sft-v5d

Rule: halo_sport/jobs/p4_v5f_rule.py (fixed before the run, no retry). HF job p4-step1b-v5f-1210-115741.
Sealed: mrsladoje/halo-final-gemma4-sft-v5f-bb2bd150 @ 394a203e920d79ebd2641a1aacf02884edd5b0d3,
adapter r64 sha256 75b13ec73dd33069459b0cb1a2ebda851a23e8d1d17f17e36c2bb555a5fdc942 (verified at destination).
Data: 3472 rows (5 families, 18 column pairs; physical_large 108 pairs, 17 flips), 261 steps, loss 0.359 -> 0.225.

| test | bar | v5f | v5d | pass |
|---|---|---|---|---|
| Gate 2 | all bars | IFEval delta 2.03 (bar 2.0); all else pass | green | no |
| dev skill | >= 0.750, CI incl. 0 | 0.7416, diff -0.0143 [-0.0454, +0.0181] | 0.7559 | no |
| copy5d complete | > 0.836 | 0.719 (delta -0.117 [-0.181, -0.056], McNemar 3/18 p=0.0015) | 0.836 | no |
| copy5e complete | > 0.444 | 0.528 (delta +0.083 [+0.011, +0.156]) | 0.444 | yes |
| cdev unhinted copy | >= 0.95 | 0.954 | 0.994 | yes |

Other: pairs5d both-correct delta -0.024 [-0.063, +0.013]; invariance -0.078 [-0.144, -0.017]; shared-prefix 1.00 follow-edit.
Reading: one hop from v5 with 18 names raised copy on the reserved if_won/if_lost family but lost copy on the three
copy5d families and some skill. copy5e is now a development set used twice (v5e, v5f).
