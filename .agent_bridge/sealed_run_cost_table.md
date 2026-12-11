# Sealed-Run Cost Table (final_eval run, one H200 job per model)

Made 2026-12-10 from code constants, docs and unsealed job logs. No sealed file was opened. No job was started.
Price: HF h200 = $5.00 per hour. Cells: minutes / dollars, central value. M = measured, E = estimated.

## Per model, per sealed set (central)

| model | prompt mode | fixed costs | M1 + layout + plain | M2 (E) | P3 incl. trace edits | M3 + M4 SportD (M3 M-rate, M4 E) | M6 general (T=0 once) | m5 | m8 | m10a | m10b | total | range (low-high) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | factored | 11.5 / $0.96 | 10.1 / $0.84 | 18.5 / $1.54 | 1.4 / $0.12 | 17.1 / $1.43 | 1.1 / $0.09 | 0.9 / $0.07 | 0.9 / $0.07 | 0.9 / $0.07 | 0.7 / $0.06 | **63.0 / $5.25** | 40.5-103.3 / $3.37-8.61 |
| sft-v5g | decision | 10.8 / $0.90 | 6.7 / $0.56 | 12.3 / $1.03 | 1.2 / $0.10 | 14.0 / $1.17 | 1.1 / $0.09 | 0.6 / $0.05 | 0.6 / $0.05 | 0.6 / $0.05 | 0.5 / $0.04 | **48.2 / $4.02** | 36.0-65.4 / $3.0-5.45 |
| v3-full-101 | decision | 11.5 / $0.96 | 6.7 / $0.56 | 12.3 / $1.03 | 1.2 / $0.10 | 14.0 / $1.17 | 1.1 / $0.09 | 0.6 / $0.05 | 0.6 / $0.05 | 0.6 / $0.05 | 0.5 / $0.04 | **49.0 / $4.08** | 36.4-66.6 / $3.03-5.55 |
| v3-full-202 | decision | 11.5 / $0.96 | 6.7 / $0.56 | 12.3 / $1.03 | 1.2 / $0.10 | 14.0 / $1.17 | 1.1 / $0.09 | 0.6 / $0.05 | 0.6 / $0.05 | 0.6 / $0.05 | 0.5 / $0.04 | **49.0 / $4.08** | 36.4-66.6 / $3.03-5.55 |
| v3-full-303 | decision | 11.5 / $0.96 | 6.7 / $0.56 | 12.3 / $1.03 | 1.2 / $0.10 | 14.0 / $1.17 | 1.1 / $0.09 | 0.6 / $0.05 | 0.6 / $0.05 | 0.6 / $0.05 | 0.5 / $0.04 | **49.0 / $4.08** | 36.4-66.6 / $3.03-5.55 |
| v3-choice-101 | decision | 11.5 / $0.96 | 6.7 / $0.56 | 12.3 / $1.03 | 1.2 / $0.10 | 14.0 / $1.17 | 1.1 / $0.09 | 0.6 / $0.05 | 0.6 / $0.05 | 0.6 / $0.05 | 0.5 / $0.04 | **49.0 / $4.08** | 36.4-66.6 / $3.03-5.55 |
| v3-choice-202 | decision | 11.5 / $0.96 | 6.7 / $0.56 | 12.3 / $1.03 | 1.2 / $0.10 | 14.0 / $1.17 | 1.1 / $0.09 | 0.6 / $0.05 | 0.6 / $0.05 | 0.6 / $0.05 | 0.5 / $0.04 | **49.0 / $4.08** | 36.4-66.6 / $3.03-5.55 |
| v3-choice-303 | decision | 11.5 / $0.96 | 6.7 / $0.56 | 12.3 / $1.03 | 1.2 / $0.10 | 14.0 / $1.17 | 1.1 / $0.09 | 0.6 / $0.05 | 0.6 / $0.05 | 0.6 / $0.05 | 0.5 / $0.04 | **49.0 / $4.08** | 36.4-66.6 / $3.03-5.55 |
| soup-full | decision | 13.4 / $1.12 | 6.7 / $0.56 | 12.3 / $1.03 | 1.2 / $0.10 | 14.0 / $1.17 | 1.1 / $0.09 | 0.6 / $0.05 | 0.6 / $0.05 | 0.6 / $0.05 | 0.5 / $0.04 | **50.9 / $4.24** | 37.6-69.9 / $3.13-5.83 |
| v3-full-minus-audit-101 | decision | 11.5 / $0.96 | 6.7 / $0.56 | 12.3 / $1.03 | 1.2 / $0.10 | 14.0 / $1.17 | 1.1 / $0.09 | 0.6 / $0.05 | 0.6 / $0.05 | 0.6 / $0.05 | 0.5 / $0.04 | **49.0 / $4.08** | 36.4-66.6 / $3.03-5.55 |
| promoted (if distinct) | decision | 11.5 / $0.96 | 6.7 / $0.56 | 12.3 / $1.03 | 1.2 / $0.10 | 14.0 / $1.17 | 1.1 / $0.09 | 0.6 / $0.05 | 0.6 / $0.05 | 0.6 / $0.05 | 0.5 / $0.04 | **49.0 / $4.08** | 36.4-66.6 / $3.03-5.55 |
## Totals

| set of models | jobs | central | range |
|---|---|---|---|
| Fits $25 even at the high bound: base, sft-v5g, 1 P1 pair (v3-full-101 + v3-choice-101), promoted = one of that pair | 4 | $17.43 | $12.43-25.16 |
| Fits $25 at central only: the 4 above + promoted (distinct) | 5 | $21.51 | $15.46-30.71 |
| P1 minimum, 1 pair | 2 | $8.16 | $6.06-11.10 |
| P1 all 3 pairs | 6 | $24.48 | $18.18-33.30 |
| Full paper set, promoted coincides with a row | 10 | $42.07 (8.4 GPU-h) | $30.71-58.74 |
| Full paper set, promoted distinct | 11 | $46.15 | $33.74-64.29 |

## Counts per model (from code and docs; never from sealed data)

| set | items per seed | seeds | max_tokens | source |
|---|---|---|---|---|
| m1 | 1,000 | 3 | 360 (base 400) | m1m2.M1_N; evaluate.MAX_TOKENS; prompts.FACTORED_MAX_TOKENS |
| m1_layout | 400 (200 x 2 layouts) | 3 | 360 (base 400) | SUBSET_N x ALT_LAYOUTS |
| m1_plain | 200 | 3 | 200 | PLAIN_MAX_TOKENS |
| m2 | ~2,808 E (range 2,100-3,500) | 3 | 360 (base 400) | dev build: 1,404 items / 3 matches x 6 held-out matches |
| p3_base + p3_twin | <=100 + <=100 | 3 | 360 (base 400) | faithfulness.N_PAIRS (pair yield can fall short) |
| p3 trace edits | <=200 (dev: 130) | 1 (seed 42), decision mode only | tag 360, audit 16 | final_eval.run |
| m3 | 1,421 | 3 | 360 (base 400) | PRD 2.1 (SportD 1,421 decisions) |
| m4 | 2,842 (1,421 x 2 questions) | 3 | 600 | sportd.QUESTIONS, BELIEF_MAX_TOKENS |
| general (M6) | 1,541 (MMLU 500, IFEval 541, GSM8K 250, leak 200 + 50) | 1 (T=0, copied) | 32 / 1,280 / 512 / 768 / 512 | general.build defaults, MAX_TOKENS |
| t_m5, t_m8, t_m10a, t_m10b | 200, 200, 200, 100 | 3 | 360 default (base 400) | PRD M5, M8, M10 rows; prepare_transfer default |

Completions per trained model: ~28,700 sampled (3 seeds) + 1,541 greedy + <=200 edits = ~30,450.
Upper bound of new tokens: ~13.4 M per trained model. Expected output: ~4.8 M tokens (E, characters / 4).
This agrees with the launcher comment "about 31,000 answers: 3 seeds of ~10,400 items".

## Rates and fixed costs (evidence)

Output tokens are characters / 4 (no tokenizer library on this machine). Sources: guard logs 6b1b030e..., 6b1b0bd0...,
outputs p4s3-probe-eval-1210-205232 and p4-step1c-v5g-1210-163130 (129 measured set-seed files), grpo_phase1 final_eval log.

- Decision items are prompt-bound, not token-bound: 410-item suite at 12.6-13.1 items/s on repeated seeds (M), 10.8 items/s on
  first seed (M). Central 11.4 items/s = cached rate less the measured 12% first-seed penalty. Low 12.8, high 10.0.
  Gate 2 dev (426 items, 18.5 items/s, M) was not used: a different prompt.
- Trained decision answers: 93-100 tokens (M). Base factored answers: 141 tokens, 12% cut at the cap (M, Gate 2 base dev).
  Base decision sets: x1.5 time (E, range x1.2-x2.0).
- Sets of 76-210 items finish in one or two waves: 7.5-12 s per seed (M).
- Free-text throughput: IFEval 5,570 tok/s, leak_general 6,440 tok/s (M). M4 answer length: 300 tokens (E, range 150-450).
- M6: MMLU 1.2 s, IFEval 31-32 s, leak_general 16.3 s (M); GSM8K ~10 s and leak_football ~5 s (E).
- Fixed per job: submit to script start 7 s (M, image cached); vLLM install in parallel, setup done at +155-180 s (M);
  SFT merge 82-91 s (M); checkpoint merge 65-69 s (M); cold vLLM server start 250-290 s (M, 4 jobs);
  first-call warm-up 12-23 s (M); scoring and upload 1-3 min (E); end `sleep 60` (code). Soup averaging +2-4 min (E).
  Base model weight download by vLLM: +0-1.5 min (E).
- Not in the table: hub queue time before the job starts, and a retry after a failure.
- Timeout check: the highest estimate (base, 103 min) is under the launcher default FE_TIMEOUT 150m.

## Notes

- The SportD sets (M3, M4) are in SET_FILES, so a default run samples them. M3 + M4 and M2 are ~55% of sampling time.
- launch_final_eval.sh `run` accepts only base|sft|grpo_full|grpo_choice, and MODELS has no v3/soup names. The P1 rows,
  soup-full and minus-audit need launcher and MODELS edits before the run. No source file was changed here.
