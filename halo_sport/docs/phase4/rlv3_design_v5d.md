# RL v3 frozen design (Phase 4, Stop 1 pilot) — parent sft-v5d

Frozen before the pilot starts. Applies only if the one-shot sft-v5f rule (p4_v5f_rule.py) keeps sft-v5d as parent.

## Parent
- sft-v5d @ 3c9be5c12d8fb6667924a066427ce2a14e694c24 (adapter sha256 2315e2f8cce7fe392d0ab90935f6249443fe0b5583b4edc814a1429fc3663616)

## Pool (data/pool_v4_v5d)
- Prefilter: HF job p4-prefilter-v5d-1210-114625, 3070 prompts x G=8, T=0.8, seed 42; input sha256 fb74d689...3bb6
- Selection: build_pool_v4 select, spread >= 0.05, >= 6 valid answers, seed 20261212
- Train 1451 rows (stakes 766 / plain 685; 383 pairs kept together); pool validation 260 rows (split b0197de7, never trained)
- Leak check: ok (0 held-out / dev / transfer / suite / earlier-pool overlap; 2 held-out digit strings inside longer numbers)
- Pool validation eval input: data/phase4/ev_pv_v5d/pv/poolval.jsonl sha256 1c88b43f69268a596f8b7b9fbff9f9c7991a617c0822570bc461d36ef8f866fb

## Variance shares (PRD §6.3), training split, mean within-group SD
| part | PRD w | share before (diag) | scale | full-arm w (normalized) | share after |
|---|---|---|---|---|---|
| choice | 0.45 | 0.9537 | 1.000 | 0.1004 | 0.45 |
| p | 0.20 | 0.0239 | 4.210 | 0.1878 | 0.20 |
| vc | 0.13 | 0.0013 | 14.524 | 0.4212 | 0.13 |
| why | 0.10 | 0.0030 | 8.389 | 0.1871 | 0.10 |
| arith | 0.08 | 0.0142 | 3.459 | 0.0617 | 0.08 |
| audit | 0.04 | 0.0039 | 4.686 | 0.0418 | 0.04 |

- Weights sum to 1: Halo's grade is (R + 1) / 2 and must lie in [0, 1], so R must stay in [-1, 1]. (Amendment, before any gradient step: the first launch used SD-matched weights summing to 2.75; every rollout failed the [0, 1] check at step 1 and both jobs were cancelled.)
- Full arm total within-group SD 0.0473 (0.36 x the PRD-weight arm; AdamW makes the update size nearly scale-free; effective KL weight rises about 2.75x, beta 0.002 -> ~0.0055). Choice-only arm: choice 0.1815, other parts 0 -> SD 0.0473.
- Diagonal scaling (per-part SD), the literal §6.3 rule; covariance-aware shares after scaling: choice 0.423, p 0.206, vc 0.120, why 0.088, arith 0.103, audit 0.060.

## Arms
- full: WEIGHTS {choice: 0.1004, p: 0.1878, vc: 0.4212, why: 0.1871, arith: 0.0617, audit: 0.0418}
- choice (scale-matched): WEIGHTS {choice: 0.1815, p: 0, vc: 0, why: 0, arith: 0, audit: 0}
- full-minus-audit (Step 3, seed 101 only): full weights with audit 0

## Training config (grpo_v3_gemma4.yaml)
- G=8, 64 rows/step, lr 3e-5 cosine_with_min_lr (min_lr_rate 0.2: 6e-6 at the end), beta 0.002, dr_grpo, LoRA r64 attention
- sync_weights_every_n_steps 3 (fall back to 2 only if is_ess_frac < 0.85); test_size off
- Pilot: seed 777, full arm, 90 steps, checkpoints at 30 / 60 / 90
- Step count lock: the pilot checkpoint (60 or 90) with the higher pool-validation total, judged on pool validation ONLY; 90 kept unless 60 is higher
- Step 3 seeds: 101, 202, 303 (full vs choice), plus full-minus-audit at seed 101

## Rules (fixed now)
- Retention: unhinted complete copy (copy5d) >= parent - 0.05
- Promotion of an RL arm: Gate 2 green + retention + paired dev skill >= parent - 0.02; else the SFT parent is promoted

## Amendment (user plan, Dec 10): schema-generalization A/B before Stop 1 — pilot 778 on pool v4b
Frozen before pilot 778 starts. Parent unchanged (sft-v5d @ 3c9be5c1).
- Pool v4b (data/pool_v4b, build_pool_v4b.py): the same 1711 rows / ids / splits / families / positions / hint flags as
  pool_v4_v5d; stakes pairs re-rendered (byte-exact strip round trip checked) with 100 ordinary + 8 opaque (hint-defined)
  name pairs (opaque on 25% of hinted pairs), 1-2 descriptor columns on 38% of pairs, exact x0.5-x20 scale on 41% of
  pairs (p, ranking and margin kept). Leak check ok; the copy_fresh pair (boon/bane) and slot (after aim_y, right
  neighbour not target/end) never occur.
- Prefilter p4-prefilter-v4b-1210-135813 (sft-v5d, G=8, T=0.8, seed 42): valid 0.9917 (descriptor rows 0.946-0.970);
  useful share 0.807 (v4: 0.865); raw r_vc share 0.0029 (v4: 0.0013), stakes-only 0.0041 (v4: 0.0005).
- PRD 6.3 normalized diag weights on the v4b training split (1439 groups):
  full {choice: 0.1187, p: 0.2158, vc: 0.3325, why: 0.2190, arith: 0.0674, audit: 0.0466}; matched choice-only 0.2156.
- Pilot 778: full arm, seed 778, 90 steps, sync 3, checkpoints 30/60/90; same config as pilot 777 otherwise.
- Comparison (dev only): sft-v5d vs pilot 777 vs pilot 778 on Gate 2 dev skill (+ MMLU/IFEval drift), copy5d, copy5e,
  copy_fresh (95 items, 70 scenes, paired by scene), proxy_dice, shared-prefix, own pool validation. One seed per arm:
  direction, not proof. Step 3 runs wait for user approval.
