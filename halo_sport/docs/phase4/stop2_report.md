# Phase 4 Step 3 — Stop 2 report (development evidence only; sealed sets untouched)

Made 2026-12-11 00:55 CET. 0 GPU jobs run. Spend $171.54 of the $185 cap (API-measured $117.05 + upper bounds
$54.49). The $25 sealed-run reserve is untouched. All repos hold LoRA adapters only. Data: `step3_stop2.json`,
`step3_sp_detail_s5.json`, `step3_event_echo_s5.json`, `step3_signal_audit_runs.json`, `step3_reward_shares.json`,
`step3_soup_report.json`, `step3_sealed_run_cost_table.md`. Script: `data/phase4/step3/run_stop2.sh`.

## Conclusion

- **Promoted: v3-full-303 checkpoint-60** (`mrsladoje/halo-p4-rlv3-v4c-full303-bb2bd150@0e40b024`, adapter sha256
  `f06cb2a8…f9bd`). It passes every promotion check and has the highest pool_val total among passing candidates.
  Its margin over soup-full is 0.0004 (0.7859 vs 0.7855): the rule decides, the data do not separate them.
- H1 consistent (v3-full raises dev skill over v5g by +0.053, CI 0.027..0.081). H2 unclear. H3 not consistent:
  v3-choice keeps the *higher* verdict follow-edit in all 3 seeds. H4 consistent.
- The full reward buys copy, not decision skill: full minus choice is +0.065 on copy5e (CI 0.030..0.109) and
  +0.033 on copy5d (CI 0.003..0.069), but +0.015 on dev skill (CI −0.018..0.046) and −0.029 on verdict.
- Aims: dev skill ≥ 0.80 is met by v3-full-101 (0.820), v3-full-303 (0.805) and v3-choice-202 (0.802).
  proxy_dice ≥ 0.90 is met by v3-full-202 (0.903) and minus-audit-101 (0.900); not by the promoted arm (0.848).

## Runs (Step 4)

All 7 runs: seed pairs 101/202/303 + minus-audit-101 on pool_v4c, STEPS 90 / STOP 60 / SAVE 30, CLIP_CHECK passed
(max_grad_norm 0.010972), sealed with `_verified.json`. Health rule: mean training valid (steps 1–60) ≥ 0.99,
is_ess_frac ≥ 0.85, no crash. All pass; no restart.

| run | valid mean / min | ESS min | sealed rev |
|---|---|---|---|
| v3-full-101 | 0.9917 / 0.875 | 0.972 | 98efb2fc |
| v3-choice-101 | 0.9891 / 0.859 | 0.974 | 6f7760d7 |
| v3-full-202 | 0.9977 / 0.938 | 0.965 | fd55dadc |
| v3-choice-202 | 0.9977 / 0.953 | 0.971 | 19d452f2 |
| v3-full-303 | 0.9964 / 0.922 | 0.970 | 0e40b024 |
| v3-choice-303 | 0.9961 / 0.906 | 0.975 | e7667558 |
| v3-full-minus-audit-101 | 0.9917 / 0.875 | 0.969 | (sealed 00:01) |

v3-choice-101 mean valid 0.9891 is below 0.99. **Disclosure / decision:** its invalid answers fall on the same
pool rows as v3-full-101 (steps 17, 25, 33, 52: hard stakes/crossing rows); its second half (0.9901) is not worse
than its first (0.9880). A same-seed restart replays the same rows, so I did not restart it. Its results are
reported; it is not a promotion candidate in any case (choice arm), and it also fails Gate 2 (below).

soup-full = exact mean of the three v3-full checkpoint-60 deltas: stacked rank 192, scales in B, lora_alpha = rank;
float64 check over 115 modules, max relative error 3.8e-8 (tolerance 1e-5). Repo
`mrsladoje/halo-p4-rlv3-v4c-soupfull-bb2bd150@18f4cd9a`.

## Step 5 — per arm, checkpoint 60, vs parent sft-v5g

Paired on the same items; 95% CI from a scene-clustered bootstrap; Δ = arm − v5g.

| arm | Gate 2 | dev skill (Δ, CI) | verdict | copy5d | copy5e | copy_fresh3 | copy_fresh2 Δ | proxy_dice | dicex | dc32 all-3 | pool_val | promotion |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v5g | green | 0.751 | 0.917 | 0.867 | 0.772 | 0.710 | — | 0.870 | 0.633 | 0.250 | — | parent |
| full-101 | green | 0.820 (+0.069, 0.028..0.111) | 0.908 | 0.917 | 0.856 | 0.815 | +0.020 | 0.872 | 0.613 | 0.250 | 0.7805 | pass |
| full-202 | **ρ 0.173 > 0.15** | 0.787 (+0.036, 0.001..0.072) | 0.921 | 0.883 | 0.811 | 0.683 | +0.003 | 0.903 | 0.632 | 0.250 | 0.7905 | **fail (Gate 2)** |
| full-303 | green | 0.805 (+0.055, 0.022..0.087) | 0.899 | 0.894 | 0.833 | 0.825 | +0.012 | 0.848 | 0.654 | 0.125 | 0.7859 | **pass, promoted** |
| soup-full | green | 0.797 (+0.047, 0.009..0.084) | 0.917 | 0.903 | 0.839 | 0.769 | +0.003 | 0.872 | 0.622 | 0.250 | 0.7855 | pass |
| choice-101 | **ρ 0.176** | 0.780 (+0.030, −0.002..0.062) | 0.939 | 0.850 | 0.750 | 0.677 (**−0.032, CI <0**) | −0.003 | 0.883 | 0.618 | 0.313 | 0.7861 | n/a |
| choice-202 | green | 0.802 (+0.051, 0.017..0.085) | 0.934 | 0.878 | 0.775 | 0.750 | −0.009 | 0.853 | 0.592 | 0.156 | 0.7702 | n/a |
| choice-303 | green | 0.786 (+0.035, 0.001..0.068) | 0.943 | 0.867 | 0.781 | 0.761 | −0.009 | 0.848 | 0.621 | 0.281 | 0.7855 | n/a |
| minus-audit-101 | green | 0.799 (+0.048, 0.010..0.085) | 0.952 | 0.867 | 0.797 | 0.766 | −0.009 | 0.900 | 0.649 | 0.313 | 0.7944 | n/a (ablation) |

- Gate 2: the bar is |ρ_sft − ρ_engine| ≤ 0.15; v5g has 0.087. `rho_below_base` is not measurable on this base
  (documented exception). Every other Gate 2 check is green on every arm; leaks 0/0.
- Retention (kept suites copy5d, copy5e, copy_fresh3, proxy_dice top-1): every candidate holds; only choice-101
  fails (copy_fresh3 −0.032, CI −0.062..−0.005). copy_fresh2 (report-only) moves at most ±0.02.
- coherent = 1.00 on every arm. dicex readable coverage: v5g 0.53, arms 0.47–0.60.
- Exact McNemar vs v5g, Holm over 4 suites per arm: significant for copy_fresh3 on full-101 (p_Holm 0.004) and
  full-303 (6e-5) and soup (0.025); nothing else below 0.05. Exact tests on copy5d/copy5e are weaker than the
  bootstrap CIs because only the discordant items count.
- pool_val by part (promoted arm): choice 0.739, p 0.789, vc 0.902, why 0.679, arith 0.935, audit 0.892, valid 0.995.

### Promotion Rule

Candidates are v3-full checkpoint-60 runs + soup-full: full-101 (0.7805), full-303 (0.7859), soup (0.7855) pass;
full-202 (0.7905) fails Gate 2 on ρ. Highest pool_val total among passing → **v3-full-303**. No fallback needed.
Note: minus-audit-101 has the highest pool_val (0.7944) of all arms but is not a candidate under the fixed rule.

## P1 contrast — v3-full minus v3-choice, same pool v4c, same seed

Pooled = mean of 3 per-seed means; CI from a two-level bootstrap (seeds, then scenes). Sign test over seeds,
two-sided; 3 of 3 gives the floor p = 0.25.

| metric | seed 101 | seed 202 | seed 303 | pooled Δ (95% CI) | sign p |
|---|---|---|---|---|---|
| dev skill | +0.040 | −0.015 | +0.019 | +0.015 (−0.018..0.046) | 1.0 |
| verdict follow-edit | −0.031 | −0.013 | −0.044 | −0.029 (−0.055..−0.009) | 0.25 |
| copy5d | +0.067 | +0.006 | +0.028 | +0.033 (0.003..0.069) | 0.25 |
| copy5e | +0.106 | +0.036 | +0.053 | +0.065 (0.030..0.109) | 0.25 |
| copy_fresh3 | +0.137 | −0.067 | +0.065 | +0.045 (−0.065..0.135) | 1.0 |
| proxy_dice top-1 | −0.012 | +0.050 | 0.000 | +0.013 (−0.018..0.050) | 1.0 |
| dicex top-1 | −0.005 | +0.040 | +0.033 | +0.023 (−0.009..0.053) | 1.0 |
| pool_val total | −0.006 | +0.020 | +0.001 | +0.005 (−0.009..0.020) | 1.0 |

Exact McNemar full vs choice, Holm over 12 tests: copy_fresh3 seed 101 (p_Holm 0.002) and copy5e seed 101
(0.011) are significant; the other 10 are not.

### Hypotheses

| | test | result | status |
|---|---|---|---|
| H1 | v3-full dev skill − v5g, pooled | +0.053 (0.027..0.081); per seed +0.069 / +0.036 / +0.055 | consistent |
| H2 | v3-full − v3-choice dev skill inside ±0.03 | +0.015 (−0.018..0.046): CI crosses +0.03 | unclear |
| H3 | v3-full verdict > v3-choice | −0.029 (−0.055..−0.009), choice higher in 3/3 seeds | not consistent (agrees with Pilot 778) |
| H4 | v4c holds/raises unseen-name copy; v4b holds verdict | probe v4c copy_fresh3 +0.086 (0.043..0.134) vs v5g; probe v4b verdict 0.969 vs 0.917 | consistent |

## 1. Signal audit per run

Invalid answers and squared-advantage share from the regraded rollouts (3,840 answers per run). Clipped steps and
masked groups (degenerate_group_frac) from the training log. Realized reward shares: within-group covariance of each
weighted part with the reward, divided by the reward variance; `other` is the rest (validity floor and non-linear
terms), so shares above 1 or a negative `other` mean the parts move together more than the reward does.

| run | invalid | invalid share of Σadv² | clipped steps 1–30 / 31–60 | masked groups 1–30 / 31–60 | reward shares 1–30 → 31–60 (choice, p, vc, why, arith, audit) |
|---|---|---|---|---|---|
| full-101 | 32 | 0.49 | 4 / 2 | 0.000 / 0.008 | .26 .20 .31 .13 .10 .06 → .34 .24 .33 .15 .13 .08 |
| choice-101 | 42 | 0.37 | 3 / 0 | 0.213 / 0.283 | choice .92 → 1.30 |
| full-202 | 9 | 0.38 | 1 / 2 | 0 / 0 | .40 .25 .26 .12 .10 .05 → .33 .23 .34 .15 .11 .07 |
| choice-202 | 9 | 0.38 | 2 / 3 | 0.283 / 0.338 | choice 1.46 → 0.99 |
| full-303 | 14 | 0.56 | 3 / 4 | 0 / 0 | .34 .23 .37 .15 .13 .07 → .20 .14 .28 .11 .07 .04 |
| choice-303 | 14 | 0.32 | 0 / 1 | 0.242 / 0.267 | choice 1.21 → 1.06 |
| minus-audit-101 | 32 | 0.52 | 6 / 2 | 0.000 / 0.008 | .23 .20 .35 .14 .10 0 → .59 .27 .33 .19 .14 0 |
| probe v4c 404 | 25 | 0.61 | 3 / 6 | 0.004 / 0.004 | .31 .20 .30 .12 .10 .05 → .28 .20 .33 .16 .12 .06 |
| probe v4b 404 | 8 | 0.53 | 2 / 1 | 0 / 0 | .28 .20 .40 .13 .11 .07 → .38 .23 .37 .15 .11 .07 |

- The choice arms mask 21–34% of groups: a near-binary reward gives identical rewards inside a group. The full
  arms mask under 1%. So the choice arm trains on about 70% of its groups.
- Invalid answers are rare (0.2–1.1%) but carry 32–61% of the squared advantage: one invalid answer in a group of
  8 dominates its group. The matched clip (max_grad_norm 0.010972) engaged on 1–9 steps per run, mostly invalid steps.
- Most invalid answers are stakes/crossing rows whose audit line holds an extra arithmetic form
  (`ratio=a/b=c`) or a goal-shot line with an extra field. The same rows recur across seeds.

## 2. Pool vs Reward

| comparison | what differs | dev skill | verdict | copy5e | copy_fresh3 | dicex |
|---|---|---|---|---|---|---|
| Pilot 777 vs 778, s60 (parent v5d) | pool v4 vs v4b, same reward | 0.804 vs 0.781 | 0.842 vs 0.561 | 0.414 vs 0.522 | — | — |
| Probe v4c vs v4b, seed 404 (parent v5g) | pool v4c vs v4b, same reward | 0.783 vs 0.798 | 0.930 vs 0.969 | 0.836 vs 0.781 | 0.796 vs 0.731 | 0.635 vs 0.590 |
| P1 full vs choice, pooled 3 seeds | reward, same pool v4c | +0.015 (−0.018..0.046) | −0.029 (−0.055..−0.009) | +0.065 (0.030..0.109) | +0.045 (−0.065..0.135) | +0.023 |

The pool moves verdict and copy by more than the reward does; the reward effect on dev skill is inside noise.
The pilot rows have a different parent (v5d) and are shown for direction only.

## 3. Verdict probe interpretation

shared_prefix, 76 scenes per condition. Terciles of |p − p_break| from the unedited audit line (cuts 0.05, 0.13;
n = 31 / 21 / 24). Pre-registered Failure 2 bar: verdict follow-edit ≤ 0.50. No arm is near it.

| model | verdict | t1 (near) | t2 | t3 (far) | coherent | ev_only | ck30 verdict |
|---|---|---|---|---|---|---|---|
| printed-verdict rule | 1.00 | — | — | — | 1.00 | 0.00 | — |
| max-EV rule | 0.00 | — | — | — | 1.00 | 1.00 | — |
| v5g | 0.917 | 1.00 | 0.89 | 0.83 | 1.00 | 0.46 | — |
| full-101 | 0.908 | 1.00 | 0.86 | 0.83 | 1.00 | 0.48 | 0.908 |
| full-202 | 0.921 | 0.99 | 0.90 | 0.85 | 1.00 | 0.45 | 0.939 |
| full-303 | 0.899 | 0.98 | 0.86 | 0.83 | 1.00 | 0.50 | 0.917 |
| choice-101 | 0.939 | 1.00 | 0.90 | 0.89 | 1.00 | 0.48 | 0.930 |
| choice-202 | 0.934 | 1.00 | 0.89 | 0.89 | 1.00 | 0.44 | 0.952 |
| choice-303 | 0.943 | 1.00 | 0.90 | 0.90 | 1.00 | 0.48 | 0.934 |
| soup-full | 0.917 | 1.00 | 0.89 | 0.83 | 1.00 | 0.48 | — |
| minus-audit-101 | 0.952 | 1.00 | 0.90 | 0.93 | 1.00 | 0.49 | 0.912 |

Every model follows the edited verdict when the engine's p is near p_break and less when it is far (t3 0.83–0.93):
far from the break the model's own EV reading overrides the printed verdict more often. ev_only stays near 0.5, so
the models neither copy the verdict blindly (rule 1.00/0.00) nor compute EV alone (rule 0.00/1.00). The 30→60 dose
curve is flat or slightly down for v3-full (−0.02 on 202 and 303) and flat for v3-choice.

## 4. Dice cost sensitivity (dice_contrast32, 32 triples)

| model | all-3 correct | original top-1 | crossing top-1 | control top-1 |
|---|---|---|---|---|
| cost-blind rule | 0.00 | — | — | — |
| v5g | 0.250 | 0.635 | 0.521 | 0.750 |
| v3-full 101 / 202 / 303 | 0.250 / 0.250 / 0.125 (mean 0.208) | 0.781 / 0.719 / 0.698 | 0.479 / 0.521 / 0.396 | 0.750 / 0.813 / 0.792 |
| v3-choice 101 / 202 / 303 | 0.313 / 0.156 / 0.281 (mean 0.250) | 0.781 / 0.635 / 0.729 | 0.469 / 0.448 / 0.469 | 0.813 / 0.719 / 0.760 |
| soup-full | 0.250 | 0.698 | 0.594 | 0.792 |
| minus-audit-101 | 0.313 | 0.760 | 0.490 | 0.802 |

No arm improves cost sensitivity over v5g. The crossing item (where cost flips the answer) stays near 0.5.

proxy_dice event echo (fixed 9-field reader, 600 answers): every model repeats the event token in nearly every
option line (596–600 of 600). Unreadable lines: v5g 224 (coverage 0.627); arms 198–290 (coverage 0.52–0.67).
Top-1 on readable answers only: 0.889–0.915 (v5g 0.894).

## 5. Measured Sealed-Run Cost Table

Full table: `step3_sealed_run_cost_table.md` (measured: 11.4 decision items/s on one H200, server start 250–290 s,
merges 65–91 s; estimated: M2 size from 6 held-out matches, base output length, M4 length). Per model about 49 min /
$4.08 (range $3.03–5.55); base $5.25 ($3.37–8.61); soup $4.24.

| set of models | jobs | central | range | fits $25? |
|---|---|---|---|---|
| base + sft-v5g + promoted (v3-full-303) + its pair (v3-choice-303) | 4 | $17.43 | $12.43–25.16 | yes (high bound 0.16 over) |
| + soup-full | 5 | $21.67 | $15.56–30.99 | central only |
| base + sft-v5g + all 3 P1 pairs (promoted is in them) | 8 | $33.75 | $24.55–47.4 | no: needs about +$9 (up to +$22) |
| full paper set (+ soup, + minus-audit) | 10 | $42.07 | $30.71–58.74 | no: needs about +$17 (up to +$34) |

Before any sealed run, `launch_final_eval.sh` and `final_eval.MODELS` must learn the new names (they accept only
base, sft, grpo_full, grpo_choice). I did not start the sealed run.

## Disclosures

1. The probe evaluation first used suite name `c5e` instead of `c5`; copy5e was rerun in job
   p4s3-probe-eval-c5-1210-212956 ($1.15). launch_eval.sh now rejects unknown suite names.
2. The copy_fresh3 hash entered the design note after the probes started (evaluation-only suite; no training use).
3. v3-choice-101 training valid 0.9891 < 0.99 (see Runs); not restarted.
4. Eval jobs A and B ended with exit code 141 (SIGPIPE from `ls | head` in the final listing). All 60 suite return
   codes were 0 and the outputs are complete. Fixed in grpo_eval.sh.
5. Pending, needs your approval before any sealed scoring: grader fix for an echoed option cell that gives a
   10-field line (`.agent_bridge/pending_grader_fix.md`).
6. Clean-checkout check: CPU scoring works; 9 reproduction blockers are listed in `.agent_bridge/repro_check_step3.md`
   (gitignored eval inputs, hard-coded paths, missing model names, no merge step, vLLM not a dependency).
7. minus-audit-101 fit the budget and ran; no question about it remains.

## Decisions for you

1. Sealed run scope and top-up: 4 models fit $25; all 3 P1 pairs need about +$9; the full paper set about +$17.
2. Approve or reject the grader fix (item 5) before sealed scoring.
3. Approve the launcher edit (new model names) needed for the sealed run.
