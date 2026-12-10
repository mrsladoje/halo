# RL v3 frozen design on sft-v5g (Phase 4 Step 3, united final)

Frozen before any training job of Step 3. Spec: `phase4_step3_v5g_united.md` (user, Dec 10). Every rule below is
applied by a committed script; no rule changes after a result is seen. All dev / copy / dice numbers are development
evidence. Held-out matches and transfer sets m5, m8, m10a, m10b stay unread (M8 test-read disclosure from Phase 3 kept).

## Parent (frozen)
- sft-v5g final: `mrsladoje/halo-final-gemma4-sft-v5g-bb2bd150@6ecce719901a2ec4010291b6ed44e396f186e2ca`
  (full revision checked in the HF API), `sft-adapter` sha256 `8cd74fc6dad308abc74836b8ceb9f8981ad9e14c646a9ad7c8f1e230d322c501`.
  No more SFT hops. v5g is the guaranteed fallback candidate.

## Signal audit and the matched clip (Step 0 item 1; `p4_signal_audit.py`, data/phase4/step3/signal_audit.json)
- Pilot 777: 5,760 answers, 11 invalid (R = -1) carry 0.4696 of summed squared advantage. Pilot 778: 5,760 answers,
  9 invalid, 0.4703. Pooled 0.470.
- Pre-clip grad_norm: median over steps with outcome/valid = 1: 777 0.002491 (84 steps), 778 0.003325 (83 steps),
  pooled 0.002743 (167 steps). Spikes: 778 step 41 15.85 (0 invalid answers in that step), 778 step 12 0.3151
  (1 invalid, 0.816 of that step's squared advantage), 777 step 17 0.0273 (6 invalid). Default max_grad_norm 1.0 never
  clipped a pilot step.
- Optimizer (TrainingArguments defaults, parsed in transformers 5.24.1 / trl 1.14.2): adamw_torch_fused, betas
  (0.9, 0.999), eps 1e-8, weight decay 0, lr 3e-5, cosine_with_min_lr (0.2), warmup 3.
- Invalid answers by row type: 777 plain 8, stakes 3; 778 plain 2, stakes 7. First parser errors: target text with a
  prefix ('target:T10', 'lane=centre'), audit lines with extra or missing '=', obstacle tags, p outside [0, 1].
- **max_grad_norm = 4 x 0.002743 = 0.010972** for every Step 3 run (`grpo_v3c_gemma4.yaml`). HF Trainer clips with
  `args.max_grad_norm` before `optimizer.step` and logs the pre-clip norm; `clip_check.py` asserts the parsed value and
  this code path in the container (exit 96 = STOP, Halo is not patched). STEP lines log grad_norm, clipped, invalid.

## Full-ancestry leak check (Step 0 item 2; `p4_ancestry_leak.py`, data/phase4/step3/ancestry_leak.json)
- Parent rows traced: sft-v5 (31,465 football rows: 19,146 scene ids + 12,000 tags: + 319 plain:; 17,275 scenes),
  sft-v5g (3,965 football rows, 2,650 scenes) and its families (1,786 rows, 893 scenes). 0 unresolved ids.
- Exact scene overlap 0 with: pool v4b/v4c grpo + val (1,261 scenes, 193 val), the 3,070 pool v4 candidates,
  copy5d, copy5e, pairs5d, shared_prefix, copy_fresh, copy_fresh2, Gate 2 dev rows; 0 development or held-out matches;
  0 transfer column names, 0 held-out id strings in parent rows; transfer sets by name/path guard only.
- 5-s guard (same match and period): 5,634 sft-v5 scenes (542 of them replayed in v5g; 0 from v5g families) lie within
  5 s of a pool scene; 178 of 193 pool-val scenes have such a neighbour (closest 0.12 s). This is inherited from
  sft-v5 (built before any pool) and is identical for v5g, both pilots and every Step 3 candidate; no candidate trains
  on a pool-val scene. It does not change which candidate ranks higher on pool val, so it is not a STOP; it is
  reported in Stop 2 as an absolute-level caveat on pool-val numbers.

## Pools (Step 0 item 3; `build_pool_v4c.py`)
- copy_fresh3 reserved first: names bloom/blight, slot dist_m|type (0 rows in v5d/v5e/v5f/v5g families and pools
  v4, v4b, v4c), scales x0.1 and x100.
- pool v4b: grpo.jsonl `89336c2e9629ac470bedf9f3a8b13e7a0ea18d1a7ebc9c19b5d42b8a7dc9a79c`,
  val.jsonl `45f2a40a9d301c9bab72c9e746b722ea22d7e7d75a71a3ecfc7240a43ebb1a21`. Names = the 108 v5g pairs (100 + 8
  opaque, 108/108 overlap), scales x0.5-x20 (inside v5g's x0.2-x50): the pilot 777 seen-name regime on v5g.
- pool v4c: grpo.jsonl `0a8cbbfb2d5c2e1589587ba4ca9f6bacf2565a9b9ba697fcfd46b6eeee1388b1`,
  val.jsonl `8931a79e1b452a41bc4cef01b06a7e2a04c9402666615d9c74cd1da634135637`. The same 1,711 rows (1,451 train /
  260 val), ids, splits, families, positions, hint flags, descriptor, opaque and scaled-pair choices as v4b; 811 plain
  prompts byte-identical; 900 stakes rows re-rendered (strip round trip byte-exact) with 100 brand-new name pairs and
  8 brand-new opaque pairs (0 name or underscore-token overlap with 246 earlier names / 118 tokens, transfer words,
  copy_fresh/2/3 names) and scales x0.25, x0.4, x2.5, x4, x8, x15, x30, x40 (disjoint from v4b). Leak and slot checks 0.

## Frozen suites, power audit and drafts (Step 0 items 5-8)
- dicex (`p4_dice_suites.py`, seed 20261216): 210 new cost-critical proxy_dice items (the cost-blind rule argmax
  p x payout picks a non-best option), same unsealed generator, renderer, key and scorer (dice_lenient.score_fixed);
  112 trap / 98 safe; 72/72/66 items with 2/3/4 options. sha256
  `b911ef0e9de1b46ce0e6c75de63a45e92085c50a0ebae7964dda8e41cb438fb8`. Reported with the 21 cost-critical items of
  the frozen 200-item proxy_dice set (231 in all).
- dice_contrast32 (dc32, seed 20261217, diagnostic only, outside model selection): 32 situations x 3 prompts
  (original / crossing / control) with identical events, exact probabilities, payouts and option order; only one
  stake changes (16 raise the winner's stake, 16 lower the runner-up's). Unique exact best with MIN_GAP, no
  printed-precision or audit reversal; original winners 8/8/8/8 by position. Cost-blind rule all-3-correct: 0/32.
  sha256 `486e5aba04dce069fd66d49d176da438611c0ae119dca6bd9361efd47fc65856`.
- copy_fresh3 (`build_copy_fresh3.py`, seed 20261218): 124 items on 124 development scenes from a new development run
  (generate_dataset seed 7032, 706 rows), none equal to or within 5 s (same match and period) of any scene of Gate 2
  dev rows, devset, copy5d, pairs5d, shared_prefix, copy5e, copy_fresh, copy_fresh2 or the spike suites (441 rows
  excluded). Names bloom/blight, slot dist_m|type on all 124, scales x0.1 (32) and x100 (30), 62 summary / 62 table,
  cells 32/32/30/30, no hint, no distractor. sha256 `a4dfb25db4b8fbba5313a80dd22a70aafe8486a3d2b9f2154a1fc699cb91fc3a`.
  Detectable drop 0.061 at 124 scenes: kept for retention.
- Power audit (`p4_power_audit.py`, data/phase4/step3/power_audit.json): 80%-power detectable drop = 2.80 x SD_d /
  sqrt(clusters), SD_d from the pilot 777/778 checkpoint-60 vs sft-v5d paired differences (scene-clustered). copy5d
  0.046 (kept), copy5e 0.062 (kept), proxy_dice top-1 0.052 (kept), copy_fresh2 0.112 at 36 scenes (report-only for
  retention), copy_fresh3 0.061 (kept).
- Drafts, nothing in force: `.agent_bridge/pending_analysis_plan.md` (P1 statistics); the transfer-grader echo check
  goes to `.agent_bridge/pending_grader_fix.md`. No grader and no analysis_plan.md line changes.

## Step 1: prefilter and weights (rule fixed now)
- One H200 job: sft-v5g, G = 8, T = 0.8, top-p 0.95, 360 tokens, seed 42, on all 1,711 v4b rows + the 900 v4c stakes
  rows (v4c plain rows reuse the identical v4b plain answers). Input sha256
  `0a424baedb4a86ec451e73f135fbfb823d5a0db3ee7aac3227b432dd5d69820d`.
- Per pool: validity overall and per row type (descriptor rows separately), useful share (spread >= 0.05, >= 6 valid),
  raw within-group variance shares of the 6 parts with bootstrap 95% CIs over groups, invalid answers as a 7th part
  (share of summed squared advantage under the full arm's R), full vs choice_only group-masking overlap.
  Weights use the training split only; val rows never enter weight fitting.
- Eligibility: valid >= 0.99 (all 1,711 rows) and useful share >= 0.60 (training rows).
- Weights per eligible pool (diagonal PRD 6.3 solve as in the pilots, normalized to sum 1 because Halo's grade
  (R + 1) / 2 must lie in [0, 1]):
  - v3-full: the six parts at PRD shares 0.45 / 0.20 / 0.13 / 0.10 / 0.08 / 0.04.
  - v3-choice: choice only, weight matched to v3-full's mean within-group SD.
  - v3-full-minus-audit: audit = 0, the other five re-solved at the PRD shares renormalized (sum 0.96), then scaled to
    v3-full's mean within-group SD if that keeps the weight sum <= 1 (else sum 1, SD ratio reported).
  - Fallback for a pool: if any normalized weight > 0.45, or choice < 0.09, or a required part's raw-share 95% CI
    includes 0, that pool uses pilot 778's frozen normalized weights {choice 0.1187, p 0.2158, vc 0.3325, why 0.2190,
    arith 0.0674, audit 0.0466}, choice-only 0.2156 (minus-audit: the same with audit 0), and the realized shares
    they produce on v5g are reported. Covariance-aware shares are reported too. Weights are committed before launch.

## Step 1 result: weights locked (prefilter job p4-prefilter-v5g-1210-193542, out.tgz sha256 63cba910...0cc8)
| pool | valid | useful (train) | invalid share of sq adv | fallback | v3-full {choice, p, vc, why, arith, audit} | v3-choice | minus-audit |
|---|---|---|---|---|---|---|---|
| v4c | 0.9960 | 0.7629 | 0.503 | no | 0.1092, 0.1971, 0.3929, 0.1938, 0.0646, 0.0424 | 0.2012 | 0.1140, 0.2059, 0.4103, 0.2023, 0.0674, 0 |
| v4b | 0.9955 | 0.7457 | 0.535 | no | 0.1027, 0.1837, 0.4324, 0.1838, 0.0581, 0.0394 | 0.1924 | 0.1069, 0.1912, 0.4501, 0.1913, 0.0604, 0 |
Both pools eligible (valid >= 0.99, useful >= 0.60); every raw-share CI excludes 0; max weight 0.43 <= 0.45; choice
>= 0.09. Minus-audit SD match would need a weight sum > 1, so sum 1 (SD ratio 0.999 v4c, 0.994 v4b). Full per-type
validity, shares and masking overlap: `prefilter_v5g.json` beside this note.

## Step 2: Probe Wave (not part of P1)
- One v3-full run per eligible pool: seed 404, STEPS 90, STOP 60, SAVE 30, sync 3, max_grad_norm 0.010972,
  LoRA adapters only, both started together.
- Health at 2 min and step 6: running, log grows, is_ess_frac >= 0.90 (sync 2 only if < 0.85), valid, KL, step time,
  pre-clip grad_norm, clipped count. Guard every 2 min; vLLM server cancelled when its trainer ends; adapter sha256
  checked at the destination.
- One warm H200 eval job: checkpoint-60 of both probes + v5g on Gate 2, copy5e, copy_fresh2, copy_fresh3, proxy_dice
  (with expanded cost-critical >= 210; readable coverage, event-echo rate, unconditional and readable-only),
  dice_contrast32, shared_prefix (5 conditions + |p - p_break| terciles + deterministic baselines); checkpoint-30 of
  both probes on shared_prefix only.

## Step 3: Pool Rule (scripted on checkpoint 60, no human wait)
- Retention (parent v5g; suites the power audit keeps): no drop > 0.03 with paired 95% CI excluding 0 on copy5d
  complete, copy5e complete, copy_fresh2 complete, copy_fresh3 complete, proxy_dice top-1. A report-only suite
  (copy_fresh2: detectable drop 0.112 > 0.10) is shown with its CI but does not decide.
- Acceptable probe: Gate 2 green (all 13 measurable checks; rho_below_base is the documented operational exception),
  valid >= 0.99 (training log, steps 1-60), retention holds on the evaluated suites, verdict follow-edit > 0.60, and
  NOT (paired dev skill diff < -0.02 with its 95% CI excluding 0).
- Pool: v4c if its probe is acceptable; else v4b if acceptable; else STOP (raw failure splits of both; candidate v5g).

## Step 4: Main Wave (P1)
- Pairs on the chosen pool: v3-full-{101,202,303} vs v3-choice-{101,202,303}; STEPS 90, STOP 60, SAVE 30, sync 3,
  max_grad_norm 0.010972, LoRA adapters only; within a pair only the reward weights differ. Both arms of a pair start
  together; pairs run in parallel as HF quota allows, else queue. Then v3-full-minus-audit-101 (same settings).
- All P1 runs start before any P1 result is read. One restart (same seed) only on a training-health failure
  (valid < 0.99, is_ess_frac < 0.85, crash). No dev result changes any arm, pool, weight or step count.
- Budget order: prefilter -> probes -> 101 pair -> 202 pair -> 303 pair -> soup eval -> v3-full-minus-audit-101.
  Before each item its measured cost estimate is added to the true spend (hf_spend.py, cancelled servers bounded by
  their trainer); cap $185 true Phase 4 spend; the $25 sealed-run reserve is separate and untouched.

## Step 5: evaluation, soup and Promotion Rule
- checkpoint-60 of every run (and checkpoint-30 on shared_prefix): Gate 2, copy5d, copy5e, copy_fresh, copy_fresh2,
  copy_fresh3, pairs5d, proxy_dice (expanded), dice_contrast32, shared_prefix, pool_val by part.
- soup-full = exact unweighted mean of the v3-full checkpoint-60 adapter deltas (2 if 303 is not run), relative error
  < 1e-5, sealed and evaluated identically.
- Promotion: Gate 2 green + retention + paired dev skill diff >= -0.02 + verdict follow-edit > 0.60. Candidates:
  v3-full checkpoint-60 runs and soup-full. Promote the passing candidate with the highest pool_val total (never dev).
  None passes -> the same rule on v3-full checkpoint-30. None again -> promote v5g.
- Directional hypotheses (not pass/fail): H1 v3-full raises dev skill over v5g; H2 v3-choice matches v3-full on dev
  skill; H3 v3-full keeps higher verdict follow-edit than v3-choice (pilot 778 is prior evidence against); H4 pool v4c
  holds or raises unseen-name copy while pool v4b holds verdict follow-edit. Aims (report only): dev skill >= 0.80;
  proxy_dice top-1 >= 0.90 (combinatorial ceiling about 0.92).

## Decision Table
| Condition | Action |
|---|---|
| Leak with a pool-val scene or unresolved provenance | STOP, report |
| Trainer does not honor max_grad_norm | STOP, report (do not patch Halo) |
| pool v4c not eligible | Probe pool v4b only |
| No eligible pool or no acceptable probe | STOP, report raw failure splits; candidate = v5g |
| v3-full-minus-audit-101 exceeds the $185 cap | Skip it, finish Step 5 + Stop 2, ask in Stop 2 |
| An earlier budget item exceeds the $185 cap | Finish evaluating completed runs, write Stop 2, then ask |
| Training-health failure in a P1 run | Restart once with the same seed, report |
| No candidate passes promotion | Promote v5g; report measured ceiling + error split |
