# PENDING (draft, not in force): amendment to halo_sport/docs/analysis_plan.md for Phase 4 Step 3 (sft-v5g parent)

Status: draft for the project lead's approval. `analysis_plan.md` is NOT edited. Written before any P1 run starts and
before any held-out, SportD or transfer number exists. Nothing below moves after a P1 development score is read.

## P1 pairs and seeds

- Parent: sft-v5g final (`mrsladoje/halo-final-gemma4-sft-v5g-bb2bd150@6ecce719901a2ec4010291b6ed44e396f186e2ca`).
- Pool: the one the Step 3 Pool Rule selects (pool_v4c, else pool_v4b), frozen before P1 starts.
- Pairs: `v3-full-s` vs `v3-choice-s` for training seeds s in {101, 202, 303}. Inside a pair: same rows, order, seed,
  clip (max_grad_norm 0.010972), optimizer, sampling, STEPS=90 / STOP=60 / SAVE=30, sync 3; only the reward differs.
- All 6 runs start before any P1 result is read (no optional stopping). The seed-404 probes are not P1.
- Evaluated checkpoint: 60 (pre-registered). Checkpoint 30 is a dose-curve diagnostic only.
- Secondary arm (not P1): `v3-full-minus-audit-101` (audit weight 0); `soup-full` = mean of the three v3-full LoRA
  deltas (diagnostic and promotion candidate, not P1).

## Statistic

- Primary: Δ skill = skill(v3-full) − skill(v3-choice) on M1 (1,000 held-out decisions), sampling seeds 42/43/44
  averaged per item (unchanged from analysis_plan "Common statistics").
- Per training seed: the paired item bootstrap CI of Δ skill for that pair (B = 2,000, scenes resampled; items of one
  scene move together), reported for each of 101, 202, 303.
- Pooled: the mean of the 3 per-seed Δ. CI by a two-level bootstrap: level 1 resamples the 3 training seeds with
  replacement, level 2 resamples scenes inside each drawn seed (same scene draw across arms of a pair), B = 10,000.
  "Higher" = the pooled CI lower end above 0. With 3 seeds the level-1 resample has only 10 distinct multisets, so the
  report also gives the scenes-only CI (seed effect fixed) and states both.
- Sign across seeds: reported as a count (k of 3 seeds with Δ > 0). An exact two-sided sign test on 3 seeds cannot
  give p < 0.25 (3 of 3 gives p = 2 × 1/8 = 0.25), so the sign count is descriptive and never a significance claim.
- Holm correction within the P1 family (M1 Δ skill; the P3 secondary metrics) as in analysis_plan.

## Equivalence margin (for "the why-reward adds nothing" vs "no detectable difference")

- Projected M1 CI: the development paired Δ skill CIs of RL checkpoints vs their parent (Stop 1, pilots 777/778,
  338 development decisions) have 95% width 0.068–0.080. Scaled to 1,000 decisions: width ≈ 0.074 × sqrt(338/1000)
  ≈ 0.043, half-width ≈ 0.022 (one seed). The two-level CI over 3 seeds is wider by the seed variance (unknown now).
- Margin δ = 0.03 skill (the same ±0.03 band as failure 4). Equivalence is claimed only if the pooled two-level 90% CI
  lies inside [−0.03, +0.03] (TOST at α = 0.05). If the CI is wider than 2δ the result is "inconclusive", not
  "equivalent" and not "adds nothing".
- Failure 3 (analysis_plan) wording stays: it holds when the pooled CI does not lie above 0 AND no P3 metric of the
  full arm lies above the choice-only arm's. The report adds which of {higher, equivalent, inconclusive, lower} holds.

## Per-domain transfer report (P4)

- Report M5, M8, M10a, M10b separately (never only a pooled transfer mean): n items, valid rate, strict skill,
  free-choice skill, `R_audit`, ρ(p̂, êv), and M10a `p_break` accuracy within ±0.05, each with its paired CI vs base
  (factored prompt), vs the SFT parent, and vs the choice-only arm.
- Per domain, also the parse-failure rate and the share of answers whose option lines carry extra echoed prompt
  columns (see `.agent_bridge/pending_grader_fix.md`), for every model and baseline alike.
- M8 keeps its test-read disclosure in every table.
- Holm within P4 over the 4 domains (plus SportD M3, M4 as in analysis_plan).
