# Critique of the Halo PRD

| Field | Value |
| --- | --- |
| Document reviewed | `docs/PRD.md` (dated 2026-12-03) |
| Review date | 2026-12-03 |
| Reviewer | Claude Code (Opus 5.5) |
| Sources compared | Halo 1.3.0 files in `/Users/admin/halo-private` (`README.md`, `AGENTS.md`, `competition/submission.yaml`, `agent-docs/models/inkling2.md`, `agent-docs/training-methods/grpo/offline.md`, `agent-docs/training-methods/grpo/rewards/whitecircle.md`, `scripts/before_training/score_offline_grpo.py`) |

## 1. Verdict

The core idea can win the `ft-inkling` track. The PRD as written will not finish by December 10, 2026.

The plan has enough ambition. It does not have enough focus.

Most of the problems below are design problems, not time problems. Faster implementation does not fix them. Fix them before the generator runs at scale.

## 2. What is strong

- **A named, measured failure.** The PRD attacks a published failure: frontier models treat "safe" as "valuable". SportD reports a Spearman correlation of +0.30 to +0.52 between perceived completion probability and perceived value. The ground-truth correlation is −0.08.
- **A verifiable, generated reward.** The physics engine gives an exact reward for every scenario. That is the current best practice for RL post-training.
- **Fresh items at no extra cost.** The competition README says that the judges "test on fresh items". The generator can make new scenarios from a new seed.
- **Correct Halo facts.** The Halo-side claims match the Halo 1.3.0 docs (section 8).
- **A study for the right audience.** The expert-LoRA study on the looped mixture-of-experts model shows Thinking Machines something about their own architecture.
- **Good discipline.** The PRD has kill gates, hard invariants, an honest floor and a leakage filter.

## 3. Summary of complaints

Severity levels:

- **Critical:** can lose the competition alone.
- **High:** can make the headline result wrong or unconvincing.
- **Medium:** costs days or credibility.
- **Low:** small fix.

| # | Complaint | Severity | PRD location | Fix |
| --- | --- | --- | --- | --- |
| 1 | Scope is about four weeks of work for one person in seven days | Critical | §5.1, §6.5, §7.3 | Tiers with freeze dates (§7.2 here) |
| 2 | No simple heuristic baselines | Critical | §5.2 | Add safest, most-forward and highest-xT rules on Day 1 |
| 3 | Hand-set line-break bonus makes the traps circular | High | REQ-PHYS-05 | Calibrate value on outcomes, or remove the bonus |
| 4 | Reward tolerances are the same size as the signal | High | REQ-OUT-02, REQ-DATA-02 | Rescale units; use relative tolerances |
| 5 | Training metric works against the headline metric | High | G2, M3, INV-2 | Pick one headline metric; report disagreements apart |
| 6 | 80/20 trap mix teaches a "riskier is better" prior | High | REQ-DATA-02, R2 | Balance the mix so both simple rules get near-chance results |
| 7 | Belief result is partly caused by the output format | Medium | M2, REQ-EVAL-02(d) | Make SportD's standalone belief prompt the headline |
| 8 | Fast rollout path is unproven | High | REQ-TRAIN-02, Gate 1(c), R4 | Budget on `model.generate`; treat vLLM as a bonus |
| 9 | Gate 1(a) compares unlike things | Medium | §1 Gate 1(a), M1 | Compare with a simple expected-pass model |
| 10 | Prediction-market set has no edge and noisy ground truth | Medium | REQ-EVAL-04, M5 | Remove; use synthetic gambles |
| 11 | CS2 ground truth is not defined | Medium | REQ-EVAL-04, M5 | Stretch only; write the grading rule first |
| 12 | Live 11v11 has no line in the GPU budget | High | REQ-EVAL-05, M6, §7.2 | Remove |
| 13 | Post-cutoff broadcast clips need legal video | Medium | REQ-EVAL-03, M4 | Remove, or stretch if legal video exists |
| 14 | StatsBomb 360 frames show only visible players | Medium | REQ-DATA-03 | Add visibility dropout |
| 15 | GPU buffer is thin and the price is assumed | Medium | §7.2, OQ-3 | Check prices today; short test runs first |
| 16 | Features are built only to enter partner tracks | Medium | G1, §7.1 | List a partner only where real use exists |
| 17 | White Circle reward term has no defined policies | Low | REQ-OUT-04 | Write concrete policies; small weight |
| 18 | Teacher rationales are not checked against the JSON | Low | REQ-TRAIN-01 | Check agreement, or use templates |
| 19 | Spearman trap filter is coarse at 4–6 candidates | Low | REQ-DATA-02 | Fixed candidate count, or a rank rule |
| 20 | Training data pushes the belief correlation past the target | Low | M2 | Report model and ground truth side by side |
| 21 | Self-audit marks gates "PASS" before they run | Low | §11 | Label them "defined" |

## 4. Complaints in detail

### 4.1 Scope and schedule

**Complaint 1: the scope is about four weeks of work for one person in seven days.**

- The plan has 8 headline metrics (M1–M8).
- It has 6 evaluation areas plus MMLU: SportD, post-cutoff clips, prediction markets, CS2-200, synthetic gambles and live 11v11.
- It has at least 5 ablations: advantage method, DPO comparison, expert LoRA, trap ratio, velocity dropout, and compute-versus-skill curves.
- It uses up to 7 platforms: Hugging Face Jobs, White Circle, OpenRouter, Firecrawl, Modal, Baseten and Tinker.
- Day 1 alone asks for these items:
  - the acknowledgment commit;
  - the GPU price check;
  - the Soccer Arena access check;
  - the K-SCEV engine and its tests;
  - calibration against VAEP on 200 passes;
  - a 50-trap evaluation of the base model;
  - a throughput benchmark;
  - all baselines, OpenRouter included.
- Live 11v11, broadcast-clip extraction, CS2 grading and the prediction-market set each need several days.
- The Halo rules say that judges mark filler down in the writeup. One sharp result with clean controls beats eight partial results.

### 4.2 Experimental design

**Complaint 2: there are no simple heuristic baselines.**

- §5.2 lists model baselines only. It has no rule-based baselines.
- SportD says that optimal passes advance about 9 m. So a "most forward pass" rule can get a high skill.
- Suppose that this rule gets about 0.40 skill. Then the 0.42 target (M3) proves almost nothing.
- I do not know the real number. Nobody does until it is measured.
- Add three rules:
  - always pick the safest pass;
  - always pick the most forward pass;
  - always pick the target with the highest expected threat (xT).
- Measure them on Day 1. They need no GPU time.

**Complaint 5: the training metric works against the headline metric.**

- The model trains on K-SCEV (Kinematic Skill-Conditioned Expected Value), through REQ-OUT-02.
- The headline SportD skill (M3) uses VAEP (Valuing Actions by Estimating Probabilities).
- By design (G2, §2.2), K-SCEV disagrees with VAEP on elite line-breaking passes.
- INV-2 blocks a checkpoint unless VAEP, K-SCEV, xT and the belief correlation all improve at p < 0.05.
- The model will lose VAEP skill on exactly the passes where K-SCEV is meant to be better. INV-2 can then block every checkpoint.
- Fix: pick one headline metric before training. Gate on VAEP and xT, which do not depend on the training signal. Report the K-SCEV-versus-VAEP disagreements as a separate analysis.

**Complaint 6: the 80/20 trap mix teaches a "riskier is better" prior.**

- REQ-DATA-02 makes 80% of the training rows traps. In a trap, the safest pass is wrong.
- A rule "pick a riskier pass" then gets high reward without reading the pitch.
- The ground-truth correlation in SportD is −0.08, which is close to zero. Real decisions do not punish the safest pass 80% of the time.
- Risk R2 in the PRD names this problem. A 20% share of neutral rows does not remove it.
- Fix: balance the mix. In the training data, the "safest" rule and the "riskiest" rule must both get near-chance results. Then only reading the state earns reward.

**Complaint 7: the belief result is partly caused by the output format.**

- The factored JSON teaches the model to give completion probability and value as separate numbers.
- M2 reads the belief correlation from those same JSON numbers (REQ-EVAL-02(d)).
- A judge can say that the format lowers the correlation, not a changed belief.
- Fix: make SportD's own standalone belief prompt the headline belief result. Report the JSON-based number second.

**Complaint 9: Gate 1(a) compares unlike things.**

- Gate 1(a) and M1 compare K-SCEV with VAEP on pass-completion AUC and Brier score.
- VAEP gives a value to actions. It does not predict whether a pass will arrive.
- So this comparison has no clear meaning.
- Fix: compare the K-SCEV completion probability with a simple expected-pass model. Use logistic regression on pass distance, angle and nearest-defender distance. That is the normal baseline for pass-completion models.

**Complaint 14: StatsBomb 360 frames show only the players in the camera view.**

- SportD's frames come from StatsBomb 360 freeze frames. Those frames hold only the players that the camera saw.
- The training data uses full tracking with all 22 players.
- Velocity dropout (REQ-DATA-03) fixes one input shift. It does not fix this one.
- Fix: add visibility dropout. On part of the rows, remove the players outside a simulated camera view.

### 4.3 Reward design

**Complaint 3: the hand-set line-break bonus makes the traps circular.**

- REQ-PHYS-05 sets `Value_if_complete = xT × PitchControl + 0.015 × LineBreakScore`.
- `LineBreakScore` has a cap of 4, so the bonus adds up to 0.06.
- Published xT grids put most midfield cells at about 0.01–0.03.
- In midfield, the bonus is therefore 2–6 times larger than the xT term. The bonus controls the value.
- The traps then favor line-breaking passes because of the constant, not because of physics.
- "Calibrated on Day 1" does not say against what.
- 30 matches hold about 80 goals. That is too few to calibrate a value term on goals alone.
- A football-analytics judge will see this.
- Fix: calibrate the value against possession outcomes, for example a shot within 10 seconds. Shots give many more events than goals. Or remove the bonus, and let xT at the reception point and pitch control carry the value.

**Complaint 4: the reward tolerances are the same size as the signal.**

- K-SCEV values are on the xT scale. Most gaps between options are a few hundredths.
- `R_arith` (REQ-OUT-02) accepts an expected-value error of up to 0.02. That accepts almost any number.
- The trap filter (REQ-DATA-02) needs a regret of at least 0.025. That is an absolute threshold.
- An absolute threshold selects scenarios by pitch zone. Near the goal, xT is large, so many scenarios pass.
- In midfield, few scenarios pass unless the line-break bonus adds the gap. This links complaint 4 to complaint 3.
- Small decimals such as 0.0316 are also harder for the model to read and compare.
- Fix: rescale the values, for example to goals per 100 possessions. Then 0.0316 becomes 3.16. Set each tolerance and threshold relative to its scenario's value range.

**Complaint 17: the White Circle reward term has no defined policies.**

- Halo's `whitecircle` term sends each completion to the White Circle API.
- The API returns "flagged" or "not flagged" for each policy. Halo turns those verdicts into a score from 0 to 1.
- REQ-OUT-04 says that the term grades "reasoning-trace coherence and anti-gaming compliance". It names no policies.
- A pass/fail policy score adds noise to an exact physics reward.
- The PRD does not state the cost of scoring 24,000–36,000 rollouts against the $500 credit.
- Fix: write one or two concrete policies, for example "the reasoning contradicts the chosen option". Give the term a small weight, or use it only as a filter.

**Complaint 18: the teacher rationales are not checked against the JSON.**

- REQ-TRAIN-01 uses a frontier model on OpenRouter to write 6,000 SFT rationales.
- Frontier models have the bias that this project wants to remove. Their rationales can argue for safety.
- `reward.py` checks the JSON. It does not check that the rationale agrees with the JSON.
- Fix: check that each rationale names the chosen option and makes no opposite claim. Or build the rationales from the K-SCEV features with templates.

**Complaint 19: the Spearman trap filter is coarse at 4–6 candidates.**

- REQ-DATA-02 keeps a trap only if Spearman(P_complete, K-SCEV) < −0.40.
- With 4 candidates, Spearman takes only 11 values, in steps of 0.2. The threshold then means "−0.6 or lower".
- With 6 candidates, the steps are about 0.06. The same threshold then selects a different difficulty.
- So the trap set's difficulty depends on the candidate count.
- Fix: use a fixed candidate count, or write the rule directly in ranks.

**Complaint 20: the training data pushes the belief correlation past the target.**

- Every trap has a Spearman correlation below −0.40 between completion probability and K-SCEV.
- A model trained on 80% traps can learn a strongly negative correlation. That overshoots the ground truth of −0.08. An overshoot is also a distortion.
- The M2 target would catch an overshoot. The PRD has no fallback for it.
- Fix: report the model's correlation next to the ground-truth correlation on the same items. The balanced mix from complaint 6 also lowers this risk.

### 4.4 Evaluation and transfer

**Complaint 10: the prediction-market set has no edge and noisy ground truth.**

- REQ-EVAL-04 builds 100 resolved prediction-market questions from after November 20, 2026, framed as expected-value decisions.
- The market odds already price each question. The model has no private information, so there is no edge to find.
- Grading uses the real outcome of 100 yes-or-no events. With 100 events, the standard error of an accuracy near 50% is about 5 percentage points. Small gains are therefore mostly luck.
- The PRD says that this set qualifies the project for the Firecrawl track. Judges can read it as contrived.
- Fix: remove it. Synthetic gambles with exact expected values are the clean transfer benchmark.

**Complaint 11: the CS2 ground truth is not defined.**

- REQ-EVAL-04 grades CS2 moments against "empirical round-win probability" and the "winning pro decision".
- The PRD does not say how to get completion probability, value and cost from CS2 metadata. That is a project of its own.
- Grading by the winning pro decision rewards outcomes, not good decisions.
- Fix: keep CS2 in the stretch tier. Write the grading rule before any build.

**Complaint 12: live 11v11 has no line in the GPU budget.**

- REQ-EVAL-05 plays 20 mirrored seeds against scripted and frontier opponents.
- The cost table in §7.2 has no line for it.
- Suppose that one match needs 300 model calls at the PRD's 3-second target. Then 20 seeds for 2 models take about 10 GPU-hours.
- That is one third of the 30-hour budget. The 300-call figure is my own estimate.
- Frontier opponents also use the $15 OpenRouter credit. That credit already pays for baselines and 6,000 rationales.
- Soccer Arena was HTTP 404 on December 1. The R2D-RL fallback also needs a new integration.
- Fix: remove it.

**Complaint 13: the post-cutoff broadcast clips need legal video.**

- REQ-EVAL-03 extracts 50–100 decisions from matches after November 20, 2026, with Broadcast2Pitch.
- That needs match video. The PRD does not say where legal video comes from.
- Broadcast tracking also shows only part of the pitch, and its velocities are noisy.
- Fix: remove it, or move it to the stretch tier if a legal video source exists.

### 4.5 Infrastructure and budget

**Complaint 8: the fast rollout path is unproven.**

- REQ-TRAIN-02 plans to benchmark a merged bf16 checkpoint on vLLM, with Baseten or Tinker as overflow.
- Halo's `agent-docs/models/inkling2.md` says that no engine run has served Mini's adapters. Halo refuses adapter sync for Mini.
- The same file says that under `model.generate`, each decode step runs eager attention.
- Tinker and Baseten need the Halo adapter in a format that they accept. The PRD does not show that path.
- So the PRD's sampling target (12,000 rollouts in 3 hours or less) can fail.
- Fix: budget on `model.generate`. Treat any vLLM speed-up as a bonus. Keep Gate 1(c).

**Complaint 15: the GPU buffer is thin and the price is assumed.**

- The cost table uses all 30 H200-hours that $150 buys at an assumed $5 per hour.
- Only 4 hours are spare. That is about one failed GRPO round.
- First runs on a new model often fail on configuration or memory.
- The price is an assumption (OQ-3).
- Fix: check the prices with `hf jobs hardware` today. Before each full run, do a short test run (`max_steps: 10`, as `offline.md` advises). Keep the spare hours for Tier 1.

### 4.6 Partner tracks

**Complaint 16: features are built only to enter partner tracks.**

- G1 aims at five or more partner tracks.
- The judges score each partner track on its own, as the best use of that platform.
- A small, real use, such as OpenRouter for baselines, is fine to disclose.
- A feature built only to qualify costs days and rarely wins. The prediction-market set is the main example.
- Fix: list a partner only where real use exists. Do not build a feature only to qualify.

### 4.7 Document quality

**Complaint 21: the self-audit marks gates "PASS" before they run.**

- §11 marks the Day 1 kill gate "Status: PASS". The gate has not run. It is only defined.
- §11 marks the budget gate "PASS" from an assumed price of $5 per hour.
- INV-5 forbids numbers without logs. The same standard applies to status labels.
- Fix: label these items "defined" or "planned".

## 5. Why AI agents do not remove these limits

Agents make the code-heavy parts fast. Those parts are the physics engine, the generator, the leakage filter, the evaluation harness and the Space. They take hours, not days. This review therefore moves CS2 and the interactive replay Space from "remove" to "stretch".

Agents do not change five limits:

1. **The GPU budget is fixed.** The $150 credit buys about 30 H200-hours. More agents do not buy more hours. Failed agent launches use hours too.
2. **The GRPO rounds must run in order.** Each round starts from the model of the round before it. Each sampling step takes up to 3 hours, by the PRD's own Gate 1.
3. **Agents build the spec exactly as written.** Complaints 2–7 are in the spec. Agents will build them faithfully, only faster.
4. **Some items are not time problems.** Prediction-market questions give no edge, however fast the agents work. Post-cutoff clips need legal video.
5. **Each number needs a check.** INV-5 says that every reported number must come from an archived log. Six evaluation areas give many numbers to audit. An agent can report success when its work did not run.

## 6. Urgent status (December 3)

- Gate 0 is not done.
- The `work` branch in `halo-private` has one uncommitted change: the `base_commit` line in `competition/submission.yaml`.
- The branch has no commits by the team yet.
- The GitHub App records only pushed commits. That record decides who had a method first.
- The acknowledgment commit needs the team lead to confirm the rules in `AGENTS.md` first.

## 7. Recommendations

### 7.1 Fix before the generator runs at scale

Complaints 2, 3, 4, 5, 6, 7, 9 and 14 are design problems. Fix each one in the PRD before any large data build or GPU run.

### 7.2 Keep the full scope as the target, in tiers with fixed dates

| Date | Work |
| --- | --- |
| Dec 3 (today) | Gate 0 commit and push. Fix the design gaps in the PRD. Check GPU prices. Measure the heuristic baselines and the sampling speed. |
| Dec 4 – Dec 6 (Tier 1) | K-SCEV engine, generator and leakage filter. All baselines. SFT. GRPO round 1. Core evaluation. No GPU credit on Tier 2 until Tier 1 passes. |
| Dec 7 | GRPO round 2. Start Tier 2 only with spare hours or the Modal credit. |
| Dec 8 | Freeze the model. Full 3-seed evaluation. Run `run.command` from a clean clone. |
| Dec 9 – Dec 10 | Writeup, packaging, public model and dataset, X post. Final push by Dec 10, 5:00 PM CET. |

### 7.3 Core, stretch and remove

| Tier | Items |
| --- | --- |
| Core | K-SCEV with physics-based completion and a simple value term; generator; leakage filter. Baselines: base model, risk-steered prompt, factored prompt only, three heuristic rules, two frontier models. SFT, then 2 rounds of offline GRPO. Evaluation: SportD skill, standalone belief correlation, fresh generated traps, synthetic gambles, MMLU and JSON leakage. Hugging Face Space with static pitch plots of 5–10 decisions. |
| Stretch, in this order | Expert-LoRA study; DPO comparison; CS2 (after the grading rule exists); interactive replay Space; GRPO round 3. |
| Remove | Live 11v11; post-cutoff broadcast clips (unless legal video exists); prediction markets; any feature built only to enter a partner track. |

### 7.4 The story that wins

"A model with 3.4B active parameters learns only from physics-generated passes. It beats frontier models on World Cup decisions it never saw. It wins because it learns to separate 'will this pass work' from 'is this pass worth it'. The same skill transfers to gambles with exact answers, and MMLU stays the same."

## 8. What this review compared, and what it did not

Compared with the Halo 1.3.0 files, and found correct in the PRD:

- Offline GRPO is text-only and refuses image columns (`offline.md`).
- The dataset schema is `prompt`, `completions` and `rewards` (`offline.md`).
- `dr_grpo` needs a finite `max_completion_length`, and `bnpo` is refused (`offline.md`).
- The `minmax` and `quantile_norm` advantage methods exist (`halo/trainers/grpo/objective/advantages.py`).
- `score_offline_grpo.py` accepts a `whitecircle` reward term (`offline.md`, `whitecircle.md`).
- Mini refuses PP, CP, TP, MTP, routing replay, adapter sync and `gradient_checkpointing_plan: auto` (`inkling2.md`).
- Mini memory on one card: about 49 GiB of weights, plus about 4.4 GiB per 1,000 tokens per row (`inkling2.md`).
- Judging rules: duplicate checks, fresh items, a regression check, and filler marked down in the writeup (`README.md`, `AGENTS.md`).

Not verified:

- The SportD numbers and data format. SportD was published after the reviewer's training data ends. It is not known whether SportD gives a value for every candidate pass.
- The contents and licenses of the Driblab and SkillCorner open data.
- Hugging Face Jobs prices.
- The xT magnitudes. They come from published xT grids in general, not from the PRD's `eval/xt_grid.npy`.
- The 300-calls-per-match estimate in complaint 12.
- The real SportD skill of the "most forward pass" rule in complaint 2.
