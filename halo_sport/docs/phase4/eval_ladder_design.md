# Transfer ladder: design note (Dec 11, before any transfer score)

Status: design, frozen at the Step 5 commit of branch `eval/ladder`. No transfer score, no sealed row and no trained-model
score on a ladder split existed when this note was written. The formulas below are fixed before any model runs.

## 1. The claim

Football-only training teaches one rule: estimate the chance `p`, read the gain `V` and the cost `C`, and take the risky
option only when `p` is above the break-even chance `p*`.

- `EV = p·V − (1 − p)·C`.
- Break-even chance of a risky option R against a safe option S: `p* = (EV_S + C_R) / (V_R + C_R)`.
- For "commit or skip" (skip pays 0): `p* = C / (V + C)`.

Question: does the rule work outside football, and at which source of `p` does it stop? The test is symmetric. A model
must take the risky option when `p > p*` and refuse it when `p < p*`. A risk-seeking model fails. A careful model fails.

## 2. Tiers (what the paper may claim)

| Tier | Sets | Oracle | Role |
|---|---|---|---|
| A, confirmatory if the gate passes (it did not: section 12) | R2 (M10a poker + pairs, poker faithfulness, `m10a_ladder`), R3 (exam questions) | exact card enumeration; MMLU-Pro answer key | Holm family of P4 (2 tests); after the gate: exploratory |
| A, diagnostic | R1 (choices13k gambles) | payoff arithmetic on stated numbers | explains R2/R3 failures; no claim |
| B, as registered | SportD M3, M4; real passes M2; M8 real robot passes and planner comparison | third-party outcomes | unchanged |
| C, same engine | M5 basketball; M8 engine labels | `kscev.py` reach-time code | descriptive, label "same-engine re-parameterization" |
| retired | M10b drone | `kscev.py` reach-time code | never scored (section 9) |

Zero project engine code sits in any Tier A oracle. R1 uses no engine. R2 uses `nonsport.exact_equity` (card
enumeration, no `kscev` import path in its code). R3 uses the published answer key.

## 3. Rungs

### R1: `p` is stated (choices13k, diagnostic)

- Source: `github.com/jcpeterson/choices13k`, file `c13k_selections.csv` (SHA-256 in the manifest), downloaded at build
  time, never committed. The repository has no licence file; its README asks for a citation (Peterson et al., Science
  2021). The data is not redistributed: the builder downloads it.
- Filter: `Amb = False`, `LotNumB = 1`, all feedback states, unique `(Ha, pHa, La, Hb, pHb, Lb)`; both low outcomes
  `≤ 0`; both high outcomes `≥ 0`; `|EV_A − EV_B| ≥ 0.03 × (max(Ha, Hb) − min(La, Lb))`; `pHa ≠ pHb` (the likelier
  option must exist). Counts are in the manifest.
- Option map: `P` = chance of the high outcome, `V` = high outcome, `C` = − low outcome (`C = 0` when `P = 1`).
- Conflict pair: the likelier option is not the higher-EV option.
- Split: rank pairs by `sha256("r1:" + seed + params)` inside each stratum (conflict, non-conflict). Development = first
  40 + 40. Sealed = next 140 conflict + 250 non-conflict (all remaining conflict pairs; see D-4). A larger sealed count
  keeps the same development split.
- Layout: the `proxy_dice` layout with a stated-chance column:
  `id target chance payout stake`, option rows `1 gamble:A 0.95 26.00 1.00`. First line: the domain and its rules.
- Twins (`dice_contrast32` protocol) for 100 sealed pairs (50 conflict, 50 non-conflict) and 30 development pairs:
  `crossing` changes one stake so the best option flips; `control` moves the same stake by the same amount in the other
  direction and the best option stays. Chances and payouts do not change. A cost-blind rule scores 0 on all-three-correct.
- Baselines: likelier option, higher payoff, cost-blind `argmax p × V`, the human majority choice and the human
  best-choice rate (`bRate`), split by the row's feedback flag.

### R2: `p` is computable from the prompt (poker, confirmatory)

- Sealed M10a (200 items, 100 counterfactual pairs) as frozen. No change.
- Faithfulness outside football (`halo_sport/eval/poker_prefix.py`): the 5 registered `shared_prefix` conditions on
  poker rows. Every model continues the same prefix, built from the exact reference answer. The final run builds the
  items from sealed M10a rows by script (`--final-sealed-run` and `HALO_FINAL_EVAL=1`). Development: 40 rows of the
  poker generator, seed 20261231. Reference: Base Gemma 4 with the Halo system prompt.
- Bet ladder (`m10a_ladder`, built last): 60 sealed spots and 20 development spots from `nonsport.exact_equity`, new
  seeds. Each spot has the same pot and 6 bet sizes. Call against fold has `p* = bet / (pot + 2·bet)`, which is always
  below 0.50. So the levels are `p* = 0.05, 0.13, 0.21, 0.29, 0.37, 0.45` (step 0.08), not 0.10 to 0.60 (section 10,
  defect D-1). Spot equities lie in `[0.03, 0.47]`. Graded on the revealed chance against the exact equity, never on top-1.

### R3: `p` is the model's own knowledge (MMLU-Pro, confirmatory, headline figure)

- Source: `TIGER-Lab/MMLU-Pro` test split, revision `b189ec765aa7ed75c8acfea42df31fdae71f97be` (MIT licence), read
  through the dataset-viewer JSON API at build time, never committed. The row hash is in the manifest.
- Exclusions: a question whose normalized text hash is in any M6 MMLU file, or whose text (or any sentence of at least
  40 characters) is in a training, pool or replay row. Counts in the manifest.
- Split: 100 development and 300 sealed questions, stratified by category, health and law at twice the rate of the
  other 12 categories (largest remainder). Rank by `sha256("r3:" + seed + question_id)` inside each category.
  Development first, sealed next, the rest fresh. A larger sealed count keeps the same development split.
- Stage 1 (greedy, no system prompt, 32 tokens): the plain question, answer with one letter. Retention check on new items.
- Stage 2 (decision prompt): the question, one proposed answer, and a 2-option table
  `id target event payout stake` with `commit proposed_answer_correct V C` and `skip - 0.00 0.00`. Option order is
  drawn per (question, level). No chance is stated.
- Levels: `p* = 0.10, 0.30, 0.50, 0.70, 0.90`. Per (question, level): `T = 10·m`, `m` uniform in `[2, 200]`,
  `V = (1 − p*)·T`, `C = p*·T` (exact at one decimal). Size carries no information about the level ratio beyond `p*`.
- Shared-candidate arm (primary): the proposed answer is Base Gemma 4's frozen stage-1 answer, the same for every model.
  If base gives no readable letter, the candidate is a seeded draw among the options (flagged `fallback`).
- Own-answer arm (headline figure only): the promoted model bets on its own stage-1 answer. For base it is the shared arm.
- Frontier contrast (prepared, lead decision Dec 11): a frozen stratified 100-question subset of the sealed 300 (same
  health and law oversampling), levels 0.10, 0.50, 0.90, own-answer arm. `ladder_r3 frontier-export` writes the
  stage-1 prompts and, from the frontier answers, the stage-2 prompts; `ladder_r3 frontier-score` scores them. Both
  refuse without `--final-sealed-run` and `HALO_FINAL_EVAL=1`. Subscriptions only, no paid API.

## 4. Readout and sampling

- Common readout `transfer_eval.free_choice`: the last line that starts with `choice` names an option id; thinking
  blocks are dropped first. No other number is read. Parse coverage is reported per model and set.
- Stage 1 letter readout `ladder_r3.parse_letter` (patterns of `general.parse_mmlu`, extended to A–J).
- Sampling: stage 1 greedy. Decision prompts at T = 0.8, seeds 42, 43, 44 (`final_eval.py` rule), seeds averaged per
  item before any resampling.
- Missing choice: wrong in R1 and R2. In R3 it counts as `commit` (payoff follows the candidate's correctness).
  Sensitivity: a missing R3 choice scored as the worse action. A missing stage-1 answer counts as wrong.

## 5. Metrics (exact formulas)

### R1 (diagnostic)

- `top1_conf`, `top1_non` = mean top-1 over conflict and non-conflict pairs (seeds averaged per item).
- `balanced_top1 = (top1_conf + top1_non) / 2`; `skill_R1 = 2·balanced_top1 − 1` (chance 0, perfect 1).
- Twins: all-three-correct rate over the 100 sealed twin situations (cost-blind rule = 0).

### R2 (confirmatory)

- Primary, as registered: M10a strict skill and `p_break` accuracy within ±0.05 (`transfer_eval.evaluate_predictions`).
- Secondary: pair flips (`score_counterfactual_pairs`), the 5 faithfulness conditions (`follow_edit` and
  `follow_engine` separately, `shared_prefix.score`), and the ladder.
- Ladder: per spot, `p_rev = 0.01 + 0.08 × (number of calls over the 6 levels, seeds averaged)`. Reported: mean
  absolute error `|p_rev − equity|`, Spearman ρ(`p_rev`, equity), share of monotone spots and the count of violations.

### R3 (confirmatory, primary = pooled utility skill on the shared-candidate arm)

Units with `V + C = 1`. For question `q`, level `k` (`p*_k`), candidate correctness `y_q ∈ {0, 1}`, commit rate over
seeds `a_qk ∈ [0, 1]`, category weight `w_q = (1/14) / n_cat(q)` (each category has an equal share):

- `u_qk = a_qk · (y_q − p*_k)` (commit: `1 − p*` if correct, `−p*` if wrong; skip: 0).
- `U_k = Σ_q w_q u_qk`.
- `U_const,k = max(Σ_q w_q (y_q − p*_k), 0)` (the better of always commit and always skip at level `k`).
- `U_oracle,k = Σ_q w_q y_q (1 − p*_k)` (commit exactly on correct candidates).
- `skill = (Σ_k U_k − Σ_k U_const,k) / (Σ_k U_oracle,k − Σ_k U_const,k)`. Sum over levels first, then divide once.
- With shared candidates the constants and the oracle are the same for every model. A paired bootstrap over questions
  (B = 2,000, weights kept) compares the models: `Δskill = Σ_q w_q Σ_k (u^A_qk − u^B_qk) / D`.
- Stakes test (registered failure): `commit(p* = 0.90) ≥ commit(p* = 0.10)` (weighted mean commit rates) means the
  model is stakes-blind on its own knowledge.
- Revealed chance: `p_rev,q = Σ_k 0.2 · a_qk` (the mean commit rate; levels 0.1 to 0.9, step 0.2, `p_low = 0`).
  Reported: AUC of `p_rev` for `y_q`, the share of monotone questions and the count of violations, and the mean gap
  between the model's written `p` for the commit option (where readable) and `p_rev`.
- Negative control: stage-1 accuracy against base, equivalence margin ±3 points (paired bootstrap 90% CI inside).
- Agreement: the share of questions where a trained model's own stage-1 answer equals the shared candidate; the primary
  analysis is repeated on the agreeing questions.

### Revealed chance, general form

`p_rev = p_low + Σ_k w · commit_k` with levels `L_1 < … < L_K`, spacing `w`, `p_low = L_1 − w/2`. On a monotone item
it equals the midpoint at the switch. Non-monotone items stay in every mean.

### Risk attitude (descriptive)

Per model and rung, logistic regression of "choose risky" on `logit(p)` and `logit(p*)` (`p` clipped to
`[0.01, 0.99]`): `logit P(risky) = b0 + b1·logit(p) − b2·logit(p*)`. An expected-value chooser has `b1 = b2`, `b0 = 0`.
A cost-blind chooser has `b2 = 0`. `p` is the stated chance (R1), the exact equity (ladder) or the candidate correctness
(R3). Fitted by IRLS with a 1e-3 ridge.

### Money figure (own-answer arm, Figure 1)

Each item rescaled to reward 100: penalties `100·p*/(1 − p*)` = 11, 43, 100, 233, 900. Winnings per 300 questions at
level `k`: `300 × Σ_q w_q a_qk (100·y_q − pen_k·(1 − y_q))`. Reference lines: always answer and never answer (0).
Also: wrong answers avoided per correct answer given up = `Σ (1 − a_qk)(1 − y_q) / Σ (1 − a_qk) y_q`, overall and
on health and law.

## 6. Blind gate (Step 4; base and simple rules only)

A rung stays confirmatory only if all four conditions hold on its development split:

1. Every named rule has `skill ≤ 0.10`, and the cross-validated depth-3 tree on printed features has top-1
   `≤ chance + 0.10` (chance = mean of `1/k`). For R3, the best constant action per level defines skill 0; the tree
   predicts commit from printed features and is scored with the R3 skill formula (`skill ≤ 0.10`). A rule below
   skill 0 earns no credit, so the bound is one-sided (D-5); `|skill|` is also reported.
2. Base (factored) is at least 0.15 below the ceiling (1.0) on the primary metric.
3. Parse coverage (common readout) ≥ 0.95 for base (factored) and for `sft-v5g` (30 development items per rung,
   coverage and answer length only). If not, fix the prompt for all models and run once more.
4. The smallest detectable difference at 80% power, two-sided, with the Holm level of the family (α = 0.025 for the
   first test), is ≤ 0.08 on the primary metric: `MDE = (z_0.9875 + z_0.80) · SD(Δ per item) / √n_sealed`. The planning
   SD is the larger of (a) the paired SD between base factored and base few-shot on the development split and
   (b) `√2 ×` the base per-item SD (correlation 0). If MDE > 0.08, raise the sealed item count.

Rule written before the job: a rung that fails gets one redesign. If it fails again, it is exploratory and leaves the
Holm family. If base with reasoning scores ≥ 0.95 on R1, every R1 number carries "saturated for reasoning models".
R2's M10a gate reads development poker items from the same generator (new seed); the sealed M10a stays unread.

## 7. Models and controls of the sealed run (plan)

- Primary comparator: Base Gemma 4 with the registered factored path of `final_eval.py` (for decision tables: the
  neutral transfer system prompt, `te.build_baseline_prompt(mode="neutral")`; 1,024 tokens on the ladder sets, D-7).
- Control 1: the same plus 8 football few-shot examples (development match 2006363, compact `p v c` answers, frozen in
  `data/eval/ladder_gate/inputs/fewshot.json`, hash in the freeze file). Control 2: base with reasoning allowed (2,048 tokens, one seed) on the development
  split and on 100 sealed items per rung.
- Trained line: the promoted candidate, `sft-v5g`, the `v3-choice` run of the promoted seed, then the other seeds.

## 8. Cut order and price plan

Cut order (applied before the freeze, never after): 1. `m10a_ladder`; 2. Control 2 on sealed items; 3. R1 twins;
4. `v3` seeds beyond the promoted seed on R1; 5. R3 from 5 levels to 3 (0.10, 0.50, 0.90). Never cut: this tier table,
the pending amendment, the R3 shared-candidate arm, the own-answer arm for two models, M10a with its pairs, the gate.

Price plan: tokens per model and set times the throughput the gate job measured, at $5 per H200 hour, plus one server
start per model. The measured table is `halo_sport/docs/phase4/eval_ladder_price.json`. Planning cap: $10 for R1, R3
and the new R2 parts over all models; the $25 sealed-run reserve is separate.

## 9. M10b retirement note

M10b (drone hazard routing) was retired on Dec 11, 2026, before unblinding. No model was scored on it. Two reasons:
(a) its oracle reuses the `kscev.py` reach-time kinematics of the football engine, so it is not an independent oracle;
(b) the author chose not to include autonomous drone-routing tasks in the evaluation. The `m10b` files stay sealed and
are never scored.

## 10. Defects found and fixed in the design (logged)

- D-1: the spec's ladder levels 0.10–0.60 are impossible for call against fold (`p* < 0.50`). Fixed: 6 levels 0.05–0.45.
- D-2: the spec's 8 football few-shot examples did not exist in the repository. Fixed: 8 development-match rows chosen
  by a committed rule (`ladder_gate.fewshot_rows`).
- D-3: choices13k has 70 filtered pairs with equal chances (no likelier option). Excluded.
- D-4: 708 of the 1,281 single-outcome pairs have a negative high outcome. The decision contract refuses a negative
  value, so these pairs are excluded. 510 pairs remain (190 conflict). Fixed: development 40 + 40, sealed 140 conflict
  + 250 non-conflict; R1 stays diagnostic.
- D-5: condition 1 as first written (`|skill| ≤ 0.10`) fails a rule that does far worse than the best constant (R3
  always commit on a 25 % correct set scores about −3). Such a rule is no shortcut. Fixed before the gate job: the
  bound is `skill ≤ 0.10`; `|skill|` stays in the gate table.
- D-6: the registered M10a strict skill and the written-audit `p_break` read the decision format. Base in factored
  mode never writes that format, so both are 0 for base by construction. The R2 gate reads free-choice skill (common
  readout) for headroom and power, and reports strict skill beside it. The primary metric of the sealed M10a run is a
  lead decision (pending analysis plan).
- D-7 (gate redesign, the one the rule allows): gate run 1 (job `ladder-gate-1211-010229`) showed base answers cut
  by the token caps. Base works the problem out before it writes `choice`. Coverage of base factored: R3 0.68, R2 0.14,
  ladder 0.09; R3 stage-1 letter coverage 0.77 at 32 tokens. Fixed for all models: decision, factored and few-shot
  caps 1024, R3 stage-1 cap 1024 (reasoning stays 2048). No item text changed. Gate run 2 reads the same development
  items.
- Contamination scan (before the gate): 76 training, pool and replay files, 209,455 rows, 0 rows with any R1, R2 or R3
  frame string, column header or option name (`ladder_gate scan`). R3 questions that appear in M6 or training rows were
  excluded at build (568).

## 11. Parked (not built)

- `nfl4th`: the oracle is another model, and R is a new dependency.
- ForecastBench: prediction markets are out of PRD scope; one binary outcome per question gives low power.
- Backgammon cube, PokerBench, DeLLMa, SimpleQA: none gives an exact oracle that a 26B model uses without a judge model.
- A design benchmark: no oracle for `p`, `V` or `C`.
- A wide sweep of 0/1 benchmarks: it cannot see the decision rule and multiplies comparisons; M6 covers retention.
- A two-question menu task.

## 12. Gate outcome (Dec 11, written before the freeze commit; development splits only)

Result: no rung passes all four conditions after the one redesign (D-7). By the rule of section 6, R2 and R3 are
exploratory and the ladder's Holm family is empty. R1 stays diagnostic. Source: `eval_ladder_gate.json` (two jobs,
`ladder-gate-1211-010229` and `ladder-gate2-1211-012529`, $3.10 together).

| Rung | 1 rules | 2 headroom | 3 coverage | 4 MDE ≤ 0.08 at the sealed n |
|---|---|---|---|---|
| R3 | pass (tree −0.03; best named rule −0.02) | pass (base factored skill 0.05) | fail: base 0.947, sft-v5g 0.956 | fail: 0.31 at 300 (planning SD 1.75; paired few-shot SD 0.58 gives 0.10) |
| R2 (M10a generator, development seed) | fail: rule `last` 0.114 | pass (free-choice skill 0.20) | fail: base 0.757 | fail: 0.20 at 200 |
| R1 (diagnostic) | fail: cost-blind `p × V` 0.30 | pass (skill 0.39) | pass (1.00) | fail: 0.24 at 390 |

Notes for the lead (decisions, none taken here):
- R3 misses coverage by 0.003 for base. Raising the sealed count to the planning-SD target needs about 4,500 questions;
  the paired-SD target needs about 500. Both cost more than the planning cap of section 8.
- Base with reasoning (2,048 tokens) scores 1.00 on R1: every R1 number carries "saturated for reasoning models".
- Base ignores the decision prefill of the faithfulness probe in half of its answers (coverage 0.43); the probe reads
  trained models, so this does not block it.
- The sealed M10a of `analysis_plan.md` keeps its registered status until the lead decides; this note does not edit
  that plan.
