# PRD: Trained on Football Decisions — Separating "Will It Work" From "Is It Worth It" in a Small Open Model

| Field | Value |
| --- | --- |
| **Project** | Post-train one open model, chosen by the model probe (§6.4), on physics-exact football decisions so it estimates success probability and value separately and chooses by expected value |
| **Competition** | White Circle Halo Post-Training Competition, Dec 1–10, 2026 |
| **Track** | The `ft-*` track of the model the probe chooses (§2.3). DEFAULT: `ft-inkling` |
| **Partner tracks** | Only platforms with real, load-bearing use: `white-circle` only if completions contain written reasoning and pass the cost test (§6.3); `modal` / `baseten` only if activated and used |
| **Model** | Chosen by the model probe (§6.4, Gate 1d) from the candidates in §2.3. DEFAULT: `thinkingmachines/Inkling-2-Mini` (26.4B total / 3.4B active parameters, looped MoE, Apache 2.0) |
| **Framework** | `whitehalo==1.3.0`, stock Halo Docker image |
| **Repositories** | Work: `mrsladoje/halo-private` (branch `work`). Submission: public fork `mrsladoje/halo` |
| **Base commit** | `2ffbfc15639dc288163214618e17a2e76d63c1fa` |
| **Cutoff** | Dec 10, 2026, 11:59 PM CET. Final push by Dec 10, 5:00 PM CET |
| **Budget** | `$150` Hugging Face Jobs (guaranteed), the project lead's Claude and ChatGPT subscriptions (all frontier baselines, no extra money), `$500` White Circle (optional). Not a hard cap: the project lead adds €100–300 or more when the spend raises the chance to win or the quality of a paper |

Status labels in this document: **MEASURED** = executed, with a log or a reproducible script. **DEFAULT** = a chosen constant that Gate 1 diagnostics can change. **ASSUMPTION** = an external fact not yet verified. **ESTIMATE** = a planning number, not yet measured.

---

## 1. Summary

### 1.1 The claim

**Headline:** *Trained on football decisions. Frontier models confuse "will it work" with "is it worth it". A small open model, trained only in a physics-exact football environment, learns to keep them apart, beats frontier models and real professional players, and carries the skill to basketball, robot soccer, and decisions outside sport.*

> A small open model learns only from physics-generated football decisions. It learns to name each option's obstacle, upside, and downside in words that are not tied to football, separate "will this pass work" from "is this pass worth it", check the risky option against the break-even chance it needs (pot odds), and choose by expected value. It beats frontier models (also when they get engine-labeled examples or a searched prompt), real professional players, and every simple rule on full-pitch football decisions it never saw, beats frontier models, real players, and "always shoot" on held-out World Cup decisions, and transfers the same skill to basketball and robot soccer decisions, and to non-sport decisions (poker pot odds, drone hazard routing), with zero training rows from any of them. General ability (MMLU, IFEval) stays the same.

Frontier models conflate success probability with value. On SportD (arXiv 2607.14616, measured on images), their perceived probability and perceived value correlate at ρ = +0.30 to +0.52. In the ground truth, the correlation is −0.08. Before full training, a 30–50 item text-format pilot (§6.5) verifies that this conflation reproduces in our text-coordinate layout. We cure it with a realistic, physics-exact decision generator and Halo post-training (SFT, then GRPO) that supervises compact, engine-verifiable, domain-neutral causal tags ("the why"), `(P, V, C)`, and a one-line break-even audit without enabling free-form `<think>` traces, reinforced by single-variable counterfactual intervention pairs, prompt-layout diversity, and explicit rule toggles (§6.2–§6.4). Prompting does not cure it: the same engine-labeled data given in the prompt, or a prompt found by an automatic search, leaves the frontier models below the trained small model (§5.2, §6.5).

**Why it matters.** The environment is the product: a verifiable physics environment that puts judgment about risk in the physical world into the weights of an open model. LLMs already plan for agents and will plan for robots, for example robot teams in RoboCup. Such a planner must judge both "will this action work" and "is it worth it" in a physical scene. This project shows that a small model can learn that judgment from exact physics labels alone. Robot soccer (RoboCup Small Size League) tests this directly: a model trained on human football chooses passes for robots, and is compared with the robot team's own planner. If the skill transfers to basketball and robot soccer, and the same answer format carries to non-sport decisions, the same method can reach harder physical domains. The writeup presents robots as this implication, and the measured results as the proof.

### 1.2 What makes the data realistic

- The decision-maker sees what a real player sees: exact positions in the focus zone, uncertain positions in peripheral vision, and remembered positions behind.
- Each option is an aim point plus a ball type (ground, driven, lofted, curved, shot). The ball follows real flight physics: gravity, drag, spin, rolling friction, and bounces.
- Defenders and receivers move with measured reaction time, acceleration, deceleration, and top speed. A defender that runs left must first stop before he can reach a ball on his right.
- A pass succeeds only if no defender intercepts it, the receiver arrives first, the receiver is not offside, and the receiver controls the ball.
- A shot can be blocked by a defender's body or leg. The goalkeeper reacts, takes one step, and dives.
- After the kick, the other players move as real teams do. A learned model chooses where each player wants to go, from what he has seen of the ball. The measured kinematics decide where he can get.
- The engine follows the ball to where it really ends: arrival, clean interception, deflection, miscontrol, rebound, post, or out of play. A deflected ball flies by contact physics, both teams race for it, and a goalkeeper on the ground must get up first.

### 1.3 Scope tiers

| Tier | Scope | Rule |
| --- | --- | --- |
| **Tier 1 — Core** | 1. Physics engine `kscev.py` with the learned movement model `movement.py`, the pass and shot event trees, and the lookahead value (§6.1).<br>2. Decision generator with perception model, balanced traps, counterfactual intervention pairs, no-offside rule toggles, and multi-layout prompts (§6.2), with the error analysis loop: detectors, review queue, bug ledger, and slice report (§6.6).<br>3. Own benchmark: fresh held-out decisions, causal faithfulness checks (input-perturbation sensitivity and trace-edit faithfulness), plus real-outcome calibration (§6.5).<br>4. SportD outside check in text form, preceded by a 30–50 item text-layout conflation pilot (§6.5).<br>5. Baselines: 5 simple rules; non-LLM tabular specialist (`HistGradientBoostingRegressor`); base model and 2 frontier models, each with the neutral, risk-steered, factored, few-shot, and searched prompts (§5.2).<br>6. Model probe: chooses the model (§6.4).<br>7. Halo SFT warm-start (substantial 1-epoch LoRA with structured causal tags and `(P, V, C)`), then 2–3 phases of on-policy environmental GRPO (`dr_grpo`) with verifiable `R_why` + `(P, V, C)` reward, with offline GRPO as the fallback. Phase 3 runs when phase 2 is promoted and time remains (§6.3–§6.4).<br>8. Reward comparison: choice-only GRPO against full-reward GRPO from the same SFT checkpoint (§6.4).<br>9. Basketball, robot soccer, and non-sport transfer sets (poker pot odds and drone hazard routing; zero training rows from any of them), MMLU and IFEval retention, format-leakage check (covering `<decision>`, causal tags, and the audit line).<br>10. Public dataset, adapter, Hugging Face Space writeup, X post, complete manifest. | No GPU hours on Tier 2 until every Tier 1 gate passes. |
| **Tier 2 — Stretch (in this order)** | 1. LoRA target ablation: attention-only vs. attention + expert LoRA on a MoE model; rank 16 vs. 64 on a dense model.<br>2. DPO control on Round 1 pairs.<br>3. Interactive replay widget in the Space. | Only with spare budget after the last GRPO round passes. |
| **Out of scope** | Image or video inputs, live 11v11 simulation (the engine predicts the players only up to 4 s after a kick), Halo's plain online GRPO (`online.py`), prediction-market benchmarks, CS2, features made only to enter a partner track. | — |

---

## 2. Problem

### 2.1 Frontier failure mode (SportD, published)

SportD contains 1,421 decisions from the 2022 men's and 2023 women's World Cups. Each decision offers SHOOT plus a pass to each visible teammate.

- Real players pick the optimal action 35.1% of the time (mean skill 0.335). Frontier models average 27.4% (mean skill 0.18). The best model, GPT 5.6 Sol, reaches 0.27 skill with a neutral prompt and 0.37 with a risk-seeking prompt.
- Models find the most likely action with 72–85% recall, but the most valuable action with only 50–58% recall.
- Perceived probability and perceived value correlate at ρ = +0.30 to +0.52. The ground truth is ρ = −0.08.
- A risk-seeking prompt raises risk appetite but does not repair the belief, and it collapses open-weight Llama 4 Maverick to 0.04 skill.

### 2.2 SportD facts measured for this project

Source: SportD repository `eval/options.csv` and `eval/ground_truth.csv`, men's set (726 decisions). **MEASURED.**

| Options per decision | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Decisions | 18 | 51 | 83 | 132 | 166 | 129 | 88 | 46 | 13 |

- Median 6 options, mean 5.96. SHOOT is an option in every decision.
- The optimal action is a shot in 402 of 726 decisions (55%).
- **"Always shoot" scores 0.48 mean skill and 57.2% top-1 accuracy.** This beats the players and every published frontier result. SportD samples moments near the goal, so shots dominate.
- Skill is `(V_chosen − V_mean) / (V_best − V_mean)`, where `V_mean` is the mean value of the offered options. Skill 1 = best option, 0 = an average option.
- SportD gives positions of camera-visible players only, with no speeds (`stimuli/<game>/<tier>/<stem>_player_map.csv`).
- The women's set (695 decisions) is in the Hugging Face release (`addisonwu05/sportsd`) and is not measured yet.

### 2.3 Halo constraints

- `scripts/training/grpo/offline.py` is text-only. Halo 1.3.0 refuses Online and Environmental GRPO on `Inkling-2-Mini`.
- Each `ft-*` track names one model family. The model candidates, from the Halo 1.3.0 model docs and GRPO examples:

| Track | Candidate | Size (total / active) | Offline GRPO | On-policy GRPO (environmental) | vLLM sampling | HF downloads, 30 days | HF likes | Time per GRPO round (ESTIMATE) |
| --- | --- | --- | :-: | :-: | :-: | --: | --: | --: |
| `ft-inkling` | `Inkling-2-Mini` | 26.4B / 3.4B | Yes, 1 GPU | No (refused) | No | 0.34M | 3,982 | 3–4 h |
| `ft-gemma` | `Gemma 4 26B-A4B` | 26B / 4B | Yes | Yes, Halo example | Yes | 3.9M | 1,808 | ~2 h |
| `ft-mistral` | `Ministral 3 8B` | 8B / 8B (dense) | Yes | No Halo example | Yes | 0.07M | 228 | ~1.5 h |
| `ft-gpt-oss` | `gpt-oss-20b` | 21B / 3.6B | Yes | Yes, Halo example | Yes | 5.4M | 5,281 | ~1.5 h (more if reasoning is long) |
| `ft-hf` | `Qwen3.6-35B-A3B` | 35B / 3B | Yes | Yes, Halo example | Yes | 3.0M | 3,225 | ~2 h |

- Download and like counts: Hugging Face API, Dec 5, 2026. Time per round: 1,000 prompts × 16 answers on 1× H200, with vLLM sampling where available; each value can be off by 2×, and Gate 1c measures it.
- `Inkling-2-Mini` was released on Nov 17, 2026, and has the most likes per day. So `ft-inkling` probably has the most competing teams. `Ministral 3 8B` is the least popular, so `ft-mistral` probably has the fewest. `Gemma 4` is in between. No public source gives team counts per track (ASSUMPTION).
- Halo's vLLM rollout server serves every candidate except `Inkling-2-Mini`, which no Halo engine serves. Online GRPO in Halo is vLLM-only.
- Halo's plain online GRPO (`online.py`) takes only its built-in reward terms (`accuracy`, `format`, `judge`, `reward_model`, `whitecircle`), so it cannot call `halo_sport/reward.py`.
- Halo's environmental GRPO (`environmental.py`) accepts a custom Python environment through `register_environment`, with no change to Halo. A one-turn environment that grades with `reward.py` gives on-policy GRPO: the trainer pushes its weights to the vLLM server at every step. Its rollouts are asynchronous, so an answer can be one or two steps old.
- Environmental GRPO needs a vLLM server GPU plus 1–2 training GPUs, so one hour costs 2–3 GPU-hours. `Inkling-2-Mini` is refused. The server and the trainer are separate containers; whether HF Jobs can host both is checked first (§6.4, Gate 1c).
- The competition allows changes to Halo (the submission is everything between `base_commit` and the final commit). Only `run.command` must also run on unchanged Halo, and `pyproject.toml` and `uv.lock` stay unchanged.

- Not candidates: `ft-nemotron` (examples need 8 GPUs) and `ft-meta` (not in Halo's compatibility matrix).
- Offline GRPO samples all answers of a round once, from the start-of-round model. On-policy GRPO samples new answers at each step from the current model.
- The training dataset must be public on Hugging Face. StatsBomb data, which SportD uses, cannot be redistributed, so it never enters our dataset or repository.
- The verifier reruns in the stock image with no tokens and no extra packages, checks for train/eval duplicates, tests on fresh items, and checks for general regressions.
- `run.command` runs on `base_commit` and on the submission, at least twice each, inside 30 minutes apart from retraining and evaluating. `finetune.eval_command` is a separate command that scores the base model and ours over 3 seeds. So `run.command` is a short stock-Halo training run on our public dataset (§6.5), and the full evaluation is `finetune.eval_command`.

---

## 3. Goals and non-goals

### 3.1 Goals

- **G1:** Ship one reproducible submission on the chosen model's track with complete baselines and honest partner disclosure.
- **G2:** Build a pure-NumPy, physics-exact decision engine with realistic perception, ball flight, player kinematics, and off-ball movement, validated against real pass outcomes and real player positions in held-out matches.
- **G3:** Teach the model to identify each option's compact, engine-verifiable causal tags (`obstacle`, `upside`, `downside`) from perceived state, estimate `P`, `V`, and `C` separately, check the best risky option against its break-even chance, and choose by expected value, with direct supervision of every causal tag, number, and audit field. Neither the causal tags nor `P`, `V`, and `C` ever appear in the input, and no prompt defines them except the factored-prompt baseline (§5.2).
- **G4:** Show that prompting cannot do what post-training does. Beat every simple rule (including "always shoot"), the base model, and frontier models with every prompt in §5.2, including few-shot engine examples and a searched prompt, on our full-pitch benchmark (M1); beat base, risk-steered, frontier models (both text-format and published), real players, and "always shoot" (0.48) on SportD (M3).
- **G5:** Show zero-shot transfer to basketball and robot soccer decisions, with MMLU within 1.5 points, IFEval within 2 points, and 0% format leakage.
- **G6:** Plan Tier 1 on HF Jobs, with `$150` as the guaranteed part. Spend more only when it raises the chance to win or the quality of a paper, with the cost stated first.

### 3.2 Non-goals

- No image or video inputs. No plain online GRPO: `online.py` cannot run `reward.py` (§2.3); on-policy training uses environmental GRPO. No StatsBomb or World Cup data in training. No changes to `pyproject.toml` or `uv.lock`. No feature built only to qualify for a partner track. No lowering of targets when a baseline is strong: a strong baseline raises the bar.

---

## 4. Users

| Stakeholder | Need |
| --- | --- |
| Halo verifier and judges | A manifest that parses, a `run.command` that runs on both sides, an `eval_command` over 3 seeds, no train/eval overlap, a short writeup with no filler. |
| Partner of the chosen track (DEFAULT: Thinking Machines, `ft-inkling`) | Clear evidence that the chosen model became measurably better at something useful, through Halo. |
| ML researchers | A reusable Apache-2.0 decision generator and benchmark, and clean ablations. |
| Project lead `@mrsladoje` | A solo, 5-day plan with kill gates and a planned budget that grows only with a stated reason (G6). |

---

## 5. Success metrics and invariants

### 5.1 Metrics

All model metrics: 3 seeds (42, 43, 44), paired 95% bootstrap CI (B = 2,000). Frontier models run 1 sample per item on fixed stratified 200-item subsets (§6.5); their CIs come from the bootstrap over items only.

- **Primary metric:** M1 skill. **Key secondary metrics:** M3 skill and M4 ρ. All other metrics are secondary and reported as measured.
- **Multiple comparisons:** within each metric, the p-values of the comparisons against the §5.2 baselines are Holm-corrected. The claim "p < 0.05" always means the corrected value.
- **Cost:** every model row also reports dollars and median latency per 1,000 decisions (§6.5). The ladder's sealed-run price per model and set is measured by the blind gate job (`halo_sport/docs/phase4/eval_ladder_price.json`).

| ID | Metric | Baselines | Target |
| --- | --- | --- | --- |
| **M1** | **Own benchmark skill:** 1,000 fresh decisions generated from the 6 held-out tracking matches, with an unseen generator seed. Skill, top-1 accuracy, Brier of `P`, MAE of `V` and `C`, causal-tag accuracy (`R_why`). Also reported: skill on 200 of these decisions asked in plain words without the system prompt (choice read from prose), skill on 200 decisions rendered in alternate prompt layouts (§6.2), and causal faithfulness on 100 held-out counterfactual pairs (input-perturbation sensitivity and trace-edit faithfulness, §6.5). | Every §5.2 rule, base, and frontier baseline (including few-shot and searched prompts); non-LLM tabular specialist baseline (§5.2 item 12, §6.6) reported alongside for in-domain contrast | Beat every rule, base, and frontier baseline, p < 0.05; report specialist contrast and faithfulness diagnostics as measured |
| **M2** | **Real-outcome calibration:** on every real pass in the 6 held-out matches (about 5,000 passes, ESTIMATE), the model's `P` for the pass that was played vs. real completion (Brier and AUC), and its `V` (goals per 100 possessions) vs. a real shot within 10 seconds (AUC only). | Base, logistic `xPass` (for `P`), non-LLM tabular specialist baseline (§5.2 item 12, §6.6; reported for in-domain contrast), base with the factored, few-shot, and searched prompts, and frontier models with their best prompt (§6.5) | Beat base and `xPass` on `P` (Brier and AUC); beat base on `V` (AUC); report specialist contrast |
| **M3** | **SportD skill (outside check):** 1,421 decisions converted to text (§6.5). | "Always shoot" 0.48 (MEASURED, men's), players 0.335, GPT 5.6 Sol risk-steered 0.37, text-format frontier baselines with every §5.2 prompt (few-shot and searched included), other simple rules, base with every §5.2 prompt | Beat base, risk-steered, text-format and published frontier models, real players, and "always shoot" (0.48), p < 0.05. Report men's and women's separately. |
| **M4** | **Belief repair:** SportD standalone belief prompt, Spearman ρ between perceived `P` and perceived EV. | Published frontier +0.30 to +0.52, ground truth −0.08, base with the plain belief prompt and the few-shot and searched preambles; our 2 frontier models with the plain belief prompt and their best preamble (§6.5) | ρ in [−0.16, 0.00] (DEFAULT band). Every prompting baseline's ρ is reported next to it: a prompting baseline that stays above 0.00 did not cure the conflation |
| **M5** | **Basketball transfer:** 200 basketball decisions in the same text format, labeled by the engine (§6.5), half traps. Zero basketball training rows. Graded on the chosen option (skill, top-1), Brier of `P`, and the audit line's consistency with the model's own numbers (`R_audit`, which has no unit); `V` and `C` are not graded, because basketball `V` and `C` use another unit. | Simple rules, base with every §5.2 prompt | Beat base and risk-steered, p < 0.05. Reported as measured, also when it fails; not a promotion gate. Tier C: same-engine re-parameterization (the oracle reuses `kscev.py`). Descriptive; no claim rests on it |
| **M6** | **General ability:** 500-question stratified MMLU, IFEval (541 prompts, instruction following), 250 GSM8K questions (reported, not gated); format leakage (`<decision>` blocks, structured causal-tag syntax `obstacle`/`upside`/`downside`, or the `audit` line) on 200 general prompts and 50 plain football questions without the system prompt. | Base | \|ΔMMLU\| ≤ 1.5 points, \|ΔIFEval\| ≤ 2 points (DEFAULT), 0% leakage |
| **M8** | **Robot soccer transfer:** 200 RoboCup Small Size League decisions from public match logs, labeled by the engine with robot constants (§6.5). Zero robot soccer training rows. Also: `P` vs. real pass outcomes in the logs (Brier, AUC), and skill vs. the choice the robot team's own planner made. | Simple rules, base with every §5.2 prompt, the robot team's planner | Beat base and risk-steered, p < 0.05. Reported as measured, also when it fails; not a promotion gate. The engine-label part is Tier C (same engine). The real robot passes and the planner comparison stay Tier B |
| **M9** | **Blind expert comparison:** on 40 held-out real-pass frames, the two raters compare the final model's choice with the pass the real player made, without knowing which is which (§6.5). | Real players | Share of non-tie judgments that prefer the model, with a 95% bootstrap CI and an exact sign test. Reported as measured, also when it fails; not a promotion gate |
| **M10** | **Non-sport transfer, poker (R2):** (a) 200 poker pot-odds decisions with exact card-counting labels and their 100 counterfactual pairs; the 5-condition shared-prefix faithfulness probe on these rows; a bet ladder of 60 spots × 6 bet sizes graded on the revealed chance against the exact equity. Zero non-sport training rows. Graded on the chosen option (skill, top-1), Brier of `P`, `R_audit` consistency, the Spearman ρ between the model's `p` and `ev`, and `p_break` accuracy. (b) M10b drone routing: retired before unblinding, never scored | Simple rules, base with every §5.2 prompt | Beat base and risk-steered, p < 0.05. Reported as measured, also when it fails; not a promotion gate |
| **R1** | **Stated-chance gambles (diagnostic):** 390 choices13k gamble pairs (140 where the likelier option is not the best), plus 100 one-stake twins. Balanced top-1. | Likelier, higher payoff, cost-blind `p × V`, human choice rate | Diagnostic only |
| **R3** | **Stakes on own knowledge:** 300 MMLU-Pro questions (health and law at twice the rate), answer-key grading, no judge. Commit or skip on a shared proposed answer at 5 break-even levels (0.10 to 0.90). Pooled utility skill; stakes test; revealed chance; money figure on the own-answer arm. | Base with the factored, few-shot and reasoning prompts; best constant action | Exploratory; reported with intervals |
| **M7** | **Budget** | `$150` HF Jobs plan | Every spend over `$150` has a stated reason (G6); ledger in `SUBMISSION.md` |

### 5.2 Baselines (frozen before GRPO Round 1)

1. Always safest (highest `P`).
2. Always riskiest (lowest `P`).
3. Always most forward.
4. Always highest xT at the target.
5. Always shoot (when SHOOT is offered).
6. Base model (the probe's choice), neutral prompt.
7. Base, risk-steered prompt (SportD wording).
8. Base, factored `(P, V, C)` prompt only.
9. Base, few-shot: the factored prompt plus 8 engine-labeled training decisions (DEFAULT) with their full answers (§6.5).
10. Base, searched prompt: the best prompt an automatic prompt search finds on training decisions, with a fixed budget (§6.5).
11. Two frontier models at their highest reasoning setting: Claude Opus 5.5 and GPT 6.2 Sol, both through the project lead's subscriptions (§6.5), on the fixed subsets and prompt plan in §6.5. On SportD, the published image-input frontier results are reported alongside.
12. **Non-LLM tabular specialist (`HistGradientBoostingRegressor`):** the §6.6 gradient-boosted residual-probe regressors fitted on the calibration/training-match scene and option features for `P`, `V`, and `C`, choosing `argmax EV`. Reported on M1 and M2 to contrast narrow in-domain tabular regression against capabilities only the post-trained LLM supports: zero-shot cross-sport and non-sport transfer (M5, M8, M10), text-driven rule switching, plain-prose answers, causal trace faithfulness, and standalone belief repair (M4).

The baseline prompts, the few-shot set, the searched prompts, the specialist baseline, and the held-out eval seed are committed before GRPO Round 1. The writeup cites that commit hash and time, so a reader can check that no baseline changed after training.

Reported next to the baselines, not frozen: the SFT-only checkpoint (Gate 2) on every metric, which shows what GRPO adds above imitation; and the choice-only GRPO arm (§6.4), which shows what the verifiable causal-field (`R_why`) and separate `P`, `V`, and `C` rewards add above a reward on the choice alone.

### 5.3 Invariants

1. **No leakage.** No World Cup, StatsBomb, SportD, or eval-gamble item enters training. The 3 development matches and the 6 held-out matches never enter training or calibration. An automated exact and near-duplicate check (coordinate distance < 1.5 m) runs before every dataset upload, between training and eval sets and between the SFT corpus and the GRPO pools.
2. **Promotion rule (development set only).** A checkpoint is promoted only if, on the development set (§6.5), it beats every simple rule (including "always shoot") and base with every §5.2 prompt (few-shot and searched included) on development-decision skill, and beats base with the factored prompt on the Brier of `P` on the development passes, all over 3 seeds at p < 0.05. Also, the Spearman ρ between its own `p` and `ev` on the development decisions must lie within 0.15 (DEFAULT) of the engine's ρ on the same decisions. This ρ check stops overcorrection: a model that learns only "risky is good" pushes ρ far below the engine's value. Promotion never reads a score of M1–M5, M8, or M9.
3. **No capability loss.** M6 holds at every promoted checkpoint.
4. **Halo compliance.** All training uses `scripts/training/sft.py`, `scripts/training/grpo/environmental.py` (through `halo_sport/train_env_grpo.py`) or `scripts/training/grpo/offline.py`, and `dpo.py` in Tier 2. Text-only inputs. No refused flags for the chosen model (on `Inkling-2-Mini`: `online.py`, `environmental.py`, CP/TP/PP/MTP, `gradient_checkpointing_plan: auto`, `loss_type: bnpo`, `moe_balancing: aux_loss`, `padding_free: true`). On RTX 6000 PRO, check the attention flag in `README.md`. No package changes. No file over 10 MB, total change under 100 MB, no symlinks, submodules, or secrets. `ruff check .` and `pytest -m cpu tests/cpu/conventions` pass.
5. **Honest numbers.** Every number in the manifest and the writeup comes from an archived log listed in `artifacts`. No rounding in our favor, no unmeasured value, no gate marked passed without a log.
6. **One final test.** The held-out matches (M1, M2, M9), SportD (M3, M4), and the transfer sets (M5, M8, M10) score the frozen final adapter in one final evaluation run (§7.3). No checkpoint, prompt, constant, or engine fix is chosen after one of their scores is known. The same run scores the SFT-only checkpoint and both reward-comparison checkpoints (§6.4), for the report only. The frozen baselines (§5.2) are scored on these sets before GRPO Round 1; their prompts and examples come from training decisions only. The ladder sets `r1`, `r3` and `m10a_ladder` are sealed like the transfer sets (`sealed.TRANSFER_SETS`).

---

## 6. Requirements

### 6.1 Physics engine (`halo_sport/kscev.py`)

Pure Python standard library and NumPy. No SciPy, no scikit-learn. The movement model (below) runs in NumPy from a committed weights file. Its training script runs once, offline, in a separate environment outside the Halo environment, as socceraction does for xT.

**Pitch and state**

- Pitch 105 × 68 m, attacking left to right after normalization.
- Each player: `(id, team, role, x, y, vx, vy)`. Ball: `(x, y, z, vx, vy, vz)`.
- Tracking speeds are clamped to 11.5 m/s (DEFAULT). Clamped frames are logged.

**Player kinematics**

- Population values for every player: top speed 8.0 m/s, maximum acceleration 5.0 m/s², maximum deceleration 7.0 m/s². The answer key gives every player these population values, because the prompt shows no player capability and the label depends only on what the prompt shows (§6.2).
- Reaction delay τ, fitted on the 7 IDSSE matches (start value 0.25 s, DEFAULT).
- Time to reach a point: after τ, the player keeps his current velocity, then brakes with at most his maximum deceleration and accelerates toward the point with at most his maximum acceleration, capped at his top speed. Simulated at 0.05 s steps, or a closed form if a unit test shows less than 0.1 s difference from the simulation.
- A field player can play a ball at height `z ≤ 2.0 m`. A goalkeeper in his own penalty area can play it at `z ≤ 2.6 m` (DEFAULTS).

**Ball flight**

Numerical integration at 0.01 s steps, vectorized in NumPy across options, launch-speed steps, and quadrature points in one array batch (no nested Python loops over trajectories) so one 8-option decision meets the ≤ 20 ms CPU target.

- Ball: mass 0.43 kg, radius 0.11 m. Air density 1.2 kg/m³.
- Drag, in the air and on the ground: `½ ρ C_d(v) A v²`. `C_d` depends on speed: about 0.45 below 12 m/s, falling to 0.25 above it (start values). A rolling ball at 15 m/s loses about 3 m/s per second to drag alone, several times its rolling friction.
- In the air also: gravity, and the Magnus force `½ ρ C_L A v²`, perpendicular to velocity and spin axis, with `C_L = 1 / (2 + v / (r ω))`.
- On the ground also: rolling deceleration `μ_roll · g`, with `μ_roll = 0.06` (start value).
- Bounce: vertical restitution 0.6 and horizontal speed kept at 0.75 per bounce (start values), set per ball type, because backspin takes more horizontal speed off the bounce. The ball can bounce several times before a player reaches it.
- Spin: at most 50% of a professional maximum, so at most 5 rev/s (ASSUMPTION: professional maximum about 10 rev/s).
- Fitted on the IDSSE ball tracks (optical, with ball height): `C_d(v)` and `μ_roll` on the speed loss of real ground passes; restitution and horizontal speed kept per bounce on the bounces of real lofted passes; launch speeds per ball type (below). Pass travel times, distances, and heights are then checked against the same tracks.

**Ball types and launch values**

Launch speeds are measured, not set by hand: the launch speed of each real pass and shot in the IDSSE ball tracks (from the first ball frames after the kick), with each ball type's range set to the 5th–95th percentile of its measured speeds. The table holds the start values.

| Type | Launch speed (m/s) | Launch angle | Spin |
| --- | --- | --- | --- |
| Ground | 8–18 | 0° | none |
| Driven | 18–26 | 3–10° | none |
| Lofted: chip | 10–16 | 45–60° | backspin |
| Lofted: long ball | 20–28 | 25–40° | backspin |
| Lofted: cross | 18–25 | 15–30° | sidespin |
| Curved (left or right) | 15–25 | 2–12° | sidespin ≤ 5 rev/s |
| Shot: placed | 18–24 | 2–15° | optional sidespin |
| Shot: power | 25–32 | 2–12° | none |

For each aim point and type, the engine picks the launch values in the range that bring the ball to the aim point fastest without going over a defender-free path when one exists. Speeds are sampled in 1 m/s steps so the engine stays fast. For a lofted ball, the aim point is where the ball first lands.

**Execution error**

- The ball arrives around the aim point with spread `σ = (σ_0 + k · distance) · (1 + a · (v − v_med) / v_med)`, where `v` is the launch speed, `v_med` the median launch speed of its type, and `a = 1` (DEFAULT). So a harder kick always misses more, inside a type as well as between types. The spread is also scaled by type (larger for lofted, curved, and power) and by pressure (nearest opponent within 3 m of the passer).
- The success probability is the average over a 9-point quadrature of that spread.

**Success probability of a pass**

`P = P(no interception) × P(receiver arrives first) × P(receiver controls)`

- **No interception:** for each defender and each point on the ball path where the ball is playable, compare the defender's reach time with the ball time. The arrival chance is a logistic function of the time difference (scale σ_t, fitted on the 18 calibration matches, start value 0.45 s). Interception chances combine along the path.
- **Receiver arrives first:** the best-placed teammate reaches a playable point on the ball path before every defender, with the same logistic function. The receiver can take the ball at any playable point, also after the first, second, or third bounce, as with a lofted ball into space. The **arrival point** is the playable point where the receiver's chance of getting there first is highest.
- **Control:** a function of ball type, arrival speed, arrival height, whether the ball is still bouncing at arrival (lower control), and the receiver's own speed. Start values: ground 0.97, driven 0.92, lofted 0.85, falling for higher arrival speeds and heights. No source labels first-touch outcomes separately from other pass failures, so the start values stay and the writeup states this.
- **Calibration map (MEASURED, `halo_sport/gate1a.py`).** The raw `P` is too low on real passes. A beta calibration map (Kull et al. 2017) corrects it: `P = sigmoid(c + a · ln p − b · ln(1 − p))`, where `p` is the raw `P`. Fitted values: `a = 0.173`, `b = 1.916`, `c = 0.194` (`pass_p_map` in `halo_sport/fitted/constants.json`).
  - Fit: on the 9,170 usable passes of the 11 SkillCorner calibration matches only. The reaction delay τ, the timing scale σ_t, and the offside tolerance (below) are chosen by grid search on the two-fold log loss after the map. Then the map is fitted on all calibration passes. Results: τ = 0.0 s and σ_t = 0.30 s. τ = 0.0 s is the smallest grid value (grid 0, 0.1, 0.2, 0.3 s).
  - Effect on the calibration passes: Brier 0.144 raw, 0.090 after the map (two-fold). The map keeps the order of `P`, so it does not change AUC (0.874).
  - Shape: the map lifts low values strongly. Raw 0.01 gives 0.36, raw 0.10 gives 0.50, raw 0.30 gives 0.66, raw 0.50 gives 0.80, raw 0.90 gives 0.99. A raw value above 0 never maps below about 0.10. A raw `P` of exactly 0 or 1 does not change, so an offside pass keeps `P = 0`.
  - Development check: on the 2,442 development passes, a logistic refit of the mapped `P` gives slope 0.82 and intercept 0.20. So the mapped `P` is slightly too sharp there, but it still beats `xPass` (AUC 0.861 vs. 0.858, Brier 0.0950 vs. 0.0975).

**Offside**

- A pass fails when its receiver is in an offside position at the moment of the pass: in the opponent half, ahead of the ball and of the second-last opponent. Then `P = 0`, and `C` is the opponent's threat from a free kick at the receiver's position. A pass into space counts the teammate who reaches the ball first as the receiver.
- **Tolerance (MEASURED, `halo_sport/gate1a.py`): 3.0 m.** A receiver is in an offside position only when he is more than 3.0 m beyond the line (`offside_tolerance` in `halo_sport/fitted/constants.json`). Tracked positions near the line carry errors, so a hard line at 0 m marks real completed passes as offside.
  - Fit: on the calibration passes, at the fitted τ and σ_t, by the same two-fold log loss after the calibration map. Grid 0.5, 1.0, 2.0, 3.0 m; log loss 0.3078, 0.3040, 0.2988, 0.2979.
  - 3.0 m is the largest grid value, and the loss still falls from 2.0 to 3.0 m. So the best tolerance can be larger than 3.0 m. A wider grid is not run: the gain from 2.0 to 3.0 m is only 0.0009.
  - Development check: the rule gives `P = 0` to 17 of the 2,442 development passes, and 5 of those 17 were completed.
  - The same tolerance applies in every generated label. So a pass to a receiver up to 3.0 m beyond the line is labeled as onside.

**Success probability of a shot**

`P = P(on target) × P(not blocked) × P(not saved)`, using the same flight and execution-error machinery. On target comes from the spread over the goal mouth.

- **Shot calibration map:** a calibration map with a distance term turns this product into the `P` of a taken shot. It is fitted on the calibration shots with outer match folds, and the shot check (Validation, below) reports goal rate against this `P` by distance band.
- **Selection correction:** players shoot when the chance is better than the engine sees, so the map overrates a shot at a decision moment. The label `P` is the map's `P` × `ρ(d)`, with `ρ(d) = q(d) / Φ(σ + Φ⁻¹(q(d)))`, between 0 and 1.
  - `q(d)`: the share of real kick moments within 35 m that are shots, as a logistic fit on the distance `d` to the goal centre.
  - `σ`: the standard deviation of ln(provider xG / engine `P`) over the IDSSE foot shots from 15 m or farther. It measures the shot quality that the engine does not see.
  - Both are fitted on the calibration matches only (`halo_sport/fit_shot_selection.py`). The shot fit and the shot check use `P` without the correction, because real shots are taken shots.

- **Blocks** have their own model, because a block is a reflex, not a run to the ball. A defender blocks when his body or leg reaches the ball path in time: reach 0.9 m from his position to the path, reaction time 0.15 s (defenders expect the shot), and their own logistic timing scale. All three are fitted on the blocked shots in the calibration matches (ASSUMPTION: the event files mark blocked shots). Passes keep the pass reaction time and timing scale.
- **Saves:** the goalkeeper does not run to the ball. After a reaction time of about 0.2 s he takes one side step (about 0.5 m), then dives. His reach grows to about 2.5–3.0 m to the side, and up to the crossbar, at about 0.55 s after the shot (ASSUMPTION start values, from published goalkeeper dive measurements). He starts at his tracked position, usually several metres off his line. A save needs his reach to cover the point where the ball crosses his own line (parallel to the goal line, through his tracked position) before the ball gets there; a ball above his reach there, such as a chip, is not saved, with the same logistic timing curve. The constants are fitted on the real save rate of the calibration shots.

**Player movement after the kick (`halo_sport/movement.py`)**

Physics executes every movement. A learned model only chooses where each player heads and how hard. It never sees a development or held-out match.

- **Output.** For each player `i` and time knot `k`: an intent target `g_ik` (x, y), an effort `e_ik ∈ (0, 1]` (the share of his own maximum acceleration and top speed), and a spread `σ_ik` (x, y). Knot start times are 0, 0.3, 0.6, 1.0, 1.5, and 2.5 s; the last knot runs to 4.0 s (DEFAULT).
- **Execution.** The player kinematics above (reaction delay, per-player acceleration, deceleration, and top speed, 0.05 s steps) steer each player toward `g_ik`, capped by `e_ik`. A player who reaches his target stops there. The same code serves the reach-time model, so movement and interception never disagree about what a player can do. Every predicted position is reachable by construction.
- **Inputs.**
  - Player tokens: position, velocity, team, goalkeeper flag, and the player's own kinematic constants.
  - Formation slot per player: each team's average shape over the last 60 s of the same phase (in or out of possession). The Hungarian algorithm (NumPy, 11 × 11) matches players to slots, as in the role assignment of Bialkowski et al. (ICDM 2014). Each token gets the slot embedding and the slot's position relative to the team centroid. The generator computes the slots from the tracking before the frame, and the scene carries them.
  - Ball-path tokens: ball x, y, z and velocity every 0.1 s from the kick.
  - Possession track: at each ball-path time, our team, the opponent, or in flight / loose.
  - Transition clock: seconds since the last possession change, capped at 10 s.
- **Causal reveal.** The intent for knot `k` (start time `t_k`) attends only to ball-path and possession tokens at times ≤ `t_k − τ_obs`. `τ_obs` is the observation delay (start value 0.15 s, DEFAULT), fitted on the IDSSE movement data, separately from the reaction delay τ of `P`. So a player reacts only to ball motion he has already seen. A real player also reads the passer's body before the kick. That information is in the frame's velocities, which every option shares. So a model trained on played passes cannot know where an unplayed pass goes.
- **Architecture (DEFAULT).** A set transformer. The encoder (3 self-attention layers, width 64, 4 heads) reads the player tokens and one ball token, once per scene. The decoder (2 layers per knot) lets the player tokens cross-attend to the causally masked ball-path tokens, then self-attend. About 300k parameters (ESTIMATE).
- **Joint scene modes.** The model predicts 6 joint modes over all 22 players (DEFAULT), each with a probability. One future draws one mode, then per-player noise inside it. So the two teams move together: a back line that steps up meets a forward line that runs in behind.
- **Contest players: one body, one plan.** In each hidden-state sample (§6.2), the contest set of an option is its receiver plus every defender whose share of the interception mass or of the "arrives first" contest is at least 0.10 (DEFAULT). Contest players follow the chase path that `P` used, up to the query time. All other players follow the learned model. So the defender who nearly intercepts stands next to the receiver at the arrival, and the rest of the defence keeps its learned shape.
- **Queries.** One encoder pass per scene, then the decoder at each query time: the arrival time `t_arr`, 4 quantiles of the interception mass along the path (DEFAULT), the block and save times of a shot, and each contact time. That is about 5 queries per pass option.
- **Training (`halo_sport/train_movement.py`).** PyTorch on the project lead's M3 Max (MPS), outside the Halo environment. It uses none of the GPU-hours in §7.2.
  - Data: the 7 IDSSE calibration matches (6 for training, 1 for inner validation); the 11 SkillCorner calibration matches (1 for inner validation), with the loss masked where `is_detected = false`; the SkillCorner 2019/20 release, for pretraining only (§6.2).
  - Anchors: every 0.2 s of in-play time, plus every real kick frame. Each anchor draws a horizon uniformly in [0.2, 4.0] s per epoch. Windows that cross a stoppage are dropped.
  - Kicks and contacts come from the ball track (a ball speed jump with a player within 1.5 m), not from event timestamps. The IDSSE event-to-tracking sync error is −0.37 ± 1.82 s (MEASURED by the dataset authors, Bassek et al. 2025).
  - Possession labels: the IDSSE `BallPossession` flag per frame, the SkillCorner 2024/25 `player_possession` dynamic events, and the SkillCorner 2019/20 `possession` field per frame.
  - A differentiable copy of the kinematics rolls the intents forward, at most 80 steps of 0.05 s. Loss: the mixture negative log-likelihood of the real positions at the horizon, plus an L1 term on velocity, with a winner-takes-all warm start for the modes.
  - Augmentation: the left–right mirror only. Behaviour is not reversible in time.
  - AdamW, learning rate 3e−4, cosine, batch 512, up to 30 epochs, early stopping on the inner-validation matches (DEFAULTS). Target: ≤ 30 min per run (ESTIMATE).
  - Output: `halo_sport/fitted/movement_weights.npz` (< 5 MB) and a model card with the training matches and the inner-validation scores.
- **Inference.** Pure NumPy. Inference averages the prediction on the scene and the mirrored-back prediction on its mirror, so the mirror test (§6.2) holds exactly.
- **Guarantees, each with a unit test.** Horizon 0 returns the input frame exactly. No position lies more than 2 m outside the pitch (DEFAULT). For any two options of one decision, every player outside both contest sets has the same predicted position up to at least 0.3 s, because the first knot's intent sees no ball motion after the kick.
- **Calibrated physics** (baseline and fallback): each team's centroid follows the ball with a fitted gain and delay per axis, each player keeps his slot's offset from the centroid, and the same kinematics execute it. Fitted on the calibration matches.

**Value and cost** (unit: goals per 100 possessions; a goal = 100)

`Ŝ(t)` is the predicted scene at time `t` in one hidden-state sample (§6.2): one sampled future of the movement model, with the contest players on their chase paths.

- `V` (value if it works): `min(95, 100 × xT(a) × PC_att(a; Ŝ(t_arr)) × exp(β_v · DB(a; Ŝ(t_arr))) / Z_v(cell))` for a pass with arrival point `a`; 100 for a goal.
  - `DB(a; S)` (`DefendersBeaten`): the number of opponent outfield players in scene `S` who are not goal-side of `a` (on the line from `a` to the centre of the goal) and cannot reach a goal-side position within `τ_touch` (0.4 s, the receiver's first touch, DEFAULT), with the reach-time model from their positions and velocities in `S`.
  - `PC_att(a; S)`: the mean attacking pitch control over the 5 m disc around `a` (DEFAULT), from `S` with velocities. It measures the space after the reception. Who gets to the ball is already in `P`.
  - `Z_v(cell)` is the mean of `PC_att(a; Ŝ) × exp(β_v · DB)` over completed passes that arrive in the same xT cell, measured on the 18 calibration matches with `Ŝ` (not the true frames), so the normalizer matches what the labels use. A cell with fewer than 30 such passes (DEFAULT) uses the mean over all cells. xT already holds the average space and defence of its cell, so both terms are normalized together: their product has mean exactly 1 in each cell, an average pass keeps its xT value, and only more or less space, or a better or worse defence shape, than the cell average changes it. The normalizer is the mean of the exponential, not the exponential of the mean count, because `exp` is convex: a centred exponent alone gives a cell mean above 1 (Jensen's inequality). The exponential keeps `V` positive.
  - `β_v` is fitted first, by logistic regression of an own shot within 10 s on the count minus its cell mean, with `ln(xT × PC_att)` as a fixed offset, on completed passes in the 18 calibration matches, with `Ŝ` (start 0.25).
  - The cap of 95 (DEFAULT) keeps every pass below a goal.
- Opponent possession at point `r` and time `t`: `cost_opp(r, t) = min(95, 100 × xT_opp(r) × exp(β_c · OOP(r; Ŝ(t))) / Z_c(cell))`.
  - `OOP(r; S)` (`DefendersOutOfPosition`): our outfield players in `S` ahead of `r` who cannot get back goal-side of it within 3 s (DEFAULT), with the reach-time model. They start from where they are when the ball is lost, not from the frame at the pass.
  - `Z_c(cell)` is the mean of `exp(β_c · OOP)` over turnovers in the same xT cell, with the same 30-turnover fallback. `β_c` is fitted as `β_v` is, on turnover-to-opponent-shot-within-10 s on the 18 calibration matches, with `Ŝ` at the real interception (start 0.25).
- **Pass event tree.** `P` is the pass `P` above. Only the failure mass `1 − P` splits. Each branch ends at its own point and time, with the players of `Ŝ` at that time.

  | Branch | Mass | Ends at | Cost in `C` |
  | --- | --- | --- | --- |
  | Clean interception at path point `k` | `w_k · q_ctrl(k)` | `k`, at `t_k` | `cost_opp(k, t_k)` |
  | Touched, not controlled | `w_k · (1 − q_ctrl(k))` | deflection at `k`, then the loose-ball race | race outcome |
  | Receiver miscontrols | `P(arrives first) · (1 − P(controls))` | heavy-touch deflection at `a`, then the race | race outcome |
  | Nobody reaches it | the mass where no player reaches a playable point before the ball leaves the pitch | the exit point | side line: `cost_opp(exit, t_exit)`; goal line: `100 × xT_opp(goal-kick spot)` |

  - `w_k` is the interception mass at path point `k`, the arrival point included (a defender who reaches the arrival point first).
  - `q_ctrl(k)`: the chance that a defender who reaches the ball controls it. It is a function of ball speed and height at `k`, with the shape of the control function above, fitted on the calibration matches: after a defender's first contact with a pass, does his team keep the ball for at least 1 s?
  - A lofted ball that bounces keeps the arrival logic above: the arrival point is after the bounce, and the movement query uses that later time.
- `C` of a pass (cost if it fails): the mass-weighted mean of the branch costs, divided by `1 − P`. Every branch end point keeps its own cost. There is no mean loss point: the mean of two interception lanes can be a point where nobody wins the ball. Branches where our team recovers the ball make `C` smaller. `C` of a pass is floored at 0, because the reward rejects a negative pass `c` (§6.3). The generator logs how often the floor binds (OQ-5).
- **Shot event tree.** `P` of the shot is the shot `P` above. Its failure modes are off target, blocked, and saved.

  | Branch | Ends at | Cost in `C` |
  | --- | --- | --- |
  | Wide, untouched | goal line | goal kick: `100 × xT_opp(the keeper's position)` |
  | Woodwork: the part of the off-target spread that hits a post or the bar | reflection off the post or bar cylinder, then the race | race outcome; a reflection into the goal is a goal, `−100` |
  | Blocked | body or leg deflection at the block point, then the race | race outcome |
  | Saved and held | keeper | `100 × xT_opp(the keeper's position)` |
  | Saved and parried | palm deflection, then the race | race outcome |

  - Held or parried: the held share is a logistic function of shot speed and height, fitted on the calibration shots (start value 0.45 at every speed and height).
- `C` of a shot: the mass-weighted mean of the branch costs, floored at 0, as pass `C` is. A single branch can still gain, through a corner or a rebound that an attacker reaches, and it lowers the cost; but a failed shot as a whole never counts as a gain, so a shot cannot win on its failures. The measured outcome shares (off target to corner; blocked and saved to an attacker, split by attackers within 11 m of goal) and the rebound goal rate are not inputs. They are checks (Validation, below).
- **Contact physics (at most 2 fitted constants per contact type).**

  | Contact | Model | Fitted constants (start value) |
  | --- | --- | --- |
  | Body block (shots) | Impulse off a body plane. The normal points from the body centre to the ball, with an angular spread | restitution `e_b` (0.4), spread `κ_b` |
  | Leg deflection (passes) | The same, contact height ≤ 0.6 m | `e_l` (0.4), `κ_l` |
  | Keeper parry | Palm plane with normal `normalize(−v̂_in + λ · d̂_dive)`: keepers push the ball wide, along their dive | `λ` (0.6), restitution `e_k` (0.3) |
  | Woodwork | Exact cylinder geometry, post radius 0.06 m | `e_w` (0.6) |
  | Heavy touch | The ball leaves at a share of its arrival speed, with a spread around the arrival direction | `r_h` (0.35), `κ_h` |

  - After contact, the ball flight above carries the deflected ball. Deflected paths come from a precomputed table by incoming speed and contact constants, then rotated and translated, so a deflection costs a lookup, not an integration.
  - The constants are fitted in two layers, jointly:
    1. *Tracking contacts:* a ball speed change over 3 m/s within 0.08 s with a player within 1.5 m, on the calibration matches and the 2019/20 release. Sources: IDSSE (3D, 25 Hz; the event labels `BlockedShot`, `SavedShot`, `ShotWoodWork`, and `TacklingGame` matched within ±2 s), SkillCorner 2024/25 (`ball_z`, 10 Hz), and SkillCorner 2019/20 (contacts near the goal mouth). Maximum likelihood on the incoming and outgoing ball velocity.
    2. *Landing zones:* by simulation, the contact model and the ball flight must reproduce the zones of the next action after blocked shots (Wyscout tag 2101) and save attempts in the Wyscout open events, without World Cup 2018 and Euro 2016.
  - The IDSSE matches hold only 171 shots, so the second layer carries most of the shot contacts.
- **Loose-ball race.** The "receiver arrives first" code runs for both teams on the deflected ball path, from the positions and velocities in `Ŝ(t_contact)`. Every player races. Per playable point `r`, it gives the chance that each team wins the ball there, and the chance that the ball leaves the pitch first. Each loose-ball branch draws 8 deflection samples (DEFAULT). Outcomes:
  - Our team wins at `r`: pass `C` gets `−100 × xT(r)` for that share; shot `C` gets `−max(100 × P_shot(r), 100 × xT(r))`, where `P_shot(r)` is the engine's shot `P` from `r` against `Ŝ(t_r)` and the keeper's current state, with the selection correction. One level only: a rebound of a rebound is not simulated.
  - The opponent wins at `r` at time `t_r`: `cost_opp(r, t_r)`.
  - The ball crosses the opponent's goal line: a corner, `−100 × corner_goal_rate`, if a defender or the keeper touched it last; a goal kick otherwise.
  - The ball crosses a side line: a throw-in, `−100 × xT(r)` for us or `cost_opp(r, t_r)` for the opponent.
  - `corner_goal_rate`: goals within 10 s of a corner, measured on the calibration matches, or on the Wyscout open events if those hold too few corners.
- **Goalkeeper state machine.** Set → reacting (the keeper reaction time) → side step and dive (above) → airborne until the dive ends → on the ground → get-up delay `T_up` → normal kinematics. `T_up` is measured on the calibration tracking: after a dive, the time until the keeper's speed first exceeds 2 m/s again (IDSSE, and SkillCorner frames where the keeper is detected). Start value 0.9 s (DEFAULT). With fewer than 15 clean dives, it stays a DEFAULT, and the writeup says so.
- xT: 12 × 8 grid fitted with socceraction on the Wyscout open events, without World Cup 2018 and Euro 2016. socceraction runs once, offline and outside the Halo environment; the result is a static 96-value array committed as a small data file. No runtime code imports socceraction. `xT_opp` is the same grid seen from the opponent's side.
- `EV = P · V − (1 − P) · C`.
- No hand-set bonuses.

**Lookahead value (`V_look`, go/no-go in Gate 1a)**

xT values a pass by what average teams do next from its cell. The lookahead values it by what this receiver can do next in this scene.

- On `Ŝ(t_arr + τ_touch)`, the generator's option rules (§6.2) build the receiver's options, and the engine labels them.
- `V_look(a) = min(95, π_hold · V(a) + Σ_j π_j · P_j · V_j)`, over the receiver's options `j` plus a "hold" pseudo-option worth `V(a)`.
- Gross units, as in xT: a lost ball counts 0, never less. Every term is ≥ 0, so `V_look ≥ 0`, and the pass `v` contract of §6.3 holds. The threat after a turnover stays in the current pass's `C`.
- `π = softmax(P V / T)` over the options plus hold. `T` and the hold logit are fitted so that `π` matches the options real receivers chose on the calibration passes. So the lookahead models a realistic receiver, not a perfect one.
- One level only: the receiver's options use `V` and `C` above, not `V_look`.
- Cost: about 6× the engine work per completed-pass branch, CPU only.
- Go if, on the development passes, `V_look` beats `V` on AUC for an own shot within 10 s, with a paired bootstrap 95% CI above 0. Then `V_look` replaces `V` for passes in every label. Otherwise it is dropped, and the writeup reports the result.

**Validation (Gate 1a)**

- Calibration matches (18): the 7 IDSSE matches plus the 11 earliest SkillCorner matches by date. Development matches (3): the next 3 SkillCorner matches by date. Held-out matches (6): the 6 latest SkillCorner matches.
- All constants are fitted on the calibration matches only. The movement model also pretrains on the SkillCorner 2019/20 release (§6.2), which is outside all three match sets.
- On every pass in the 3 development matches (pass and outcome from SkillCorner's event file), the engine's `P` must beat a logistic `xPass` (distance, angle, nearest-defender distance; fitted on the calibration matches) on AUC and Brier. The held-out matches are not used here: the same comparison on them is part of M2 and runs once, in the final evaluation (§5.3, invariant 6).
- The same run writes a reliability diagram (10 bins of predicted `P` vs. real completion rate) for the writeup.
- Shot check: on every real shot in the event files of the 18 calibration matches (a few hundred shots, ESTIMATE; shots in the SkillCorner event file are an ASSUMPTION), the engine's shot `P` is compared with real goals (Brier, and goal rate by distance band). The block and save constants, the held share, and the corner goal rate are fitted on these shots. The contact constants use the two-layer fit above. The failure-outcome shares and the rebound goal rate are checks (event shares, below). A few hundred shots support only these few constants, and the writeup states this and reports the result.
- Expert review: two raters judge scenes drawn on a pitch in one review tool. Rater 1 is `@mrsladoje`, a former football player. Rater 2 plays football now and has about 10 years of play. The two raters give two views: recent match play and longer distance from the game. The scenes come in two sets:
  - *Bug-hunt set:* 30 scenes from the calibration matches, 10 random and 20 with the largest engine vs. `xPass` disagreement. Engine fixes from this set are allowed.
  - *Expert test set:* 30 scenes from the 6 held-out matches, 10 from each difficulty band (§6.4), plus 8 repeats of test scenes. Each repeat is mirrored across the long axis of the pitch, so the attacking direction stays the same, and is not marked as a repeat. This set is frozen: it is only reported and never changes the engine. A disagreement found here goes to the writeup as a limitation, and the same fault is then searched for in calibration scenes.
  - *Part A, blind picks:* each rater picks the best option on all 68 scenes in random order, marks each pick "sure" or "not sure", and ticks every other option that is also acceptable. The raters pick alone and do not talk during Part A. The tool hides the first rater's pick before the second rater picks. Part A shows no engine answer, so neither the engine nor an earlier reveal steers a pick or a repeat.
  - *Part B, reveal:* only after Part A is complete, the tool shows both raters' picks for each scene. The raters agree on one consensus pick, then the tool shows the engine's best option, and the raters add a short note. A consensus pick is "sure" only when both raters marked their own picks "sure".
  - *Report:* the engine's agreement with the consensus pick and with each rater on the test set, next to the agreement of each of the 5 simple-rule baselines (§5.2) on the same scenes. The inter-rater agreement and each rater's self-agreement on the 8 repeats are the ceiling for any agreement number. Every agreement number is reported as raw percentage and as Gwet's AC1 (chance-corrected, more stable than Cohen's kappa when most picks agree), with a 95% bootstrap CI over scenes (B = 2,000). Two engine numbers are reported: "same best option" (top-1) and "the engine's best option is acceptable to both raters".
  - *Bug check:* each "sure" disagreement between the consensus pick and the engine in the bug-hunt set is checked as a possible engine bug. A "not sure" disagreement on a scene with a small decision gap (§6.4) is a close call, not a bug, and is only counted.
- **Movement and event-tree checks.** Calibration and development matches only. The final evaluation run also reports the movement accuracy on the held-out matches, once (§5.3, invariant 6). The training labels are generated only after these checks are decided.
  1. *Oracle test (first, go/no-go).* On every completed pass in the calibration matches, compute `DB` and `PC_att` from three scenes: the frame at the pass, constant velocity, and the true arrival frame. Fit the `β_v` regression for each. Do the same for `C` on real turnovers, with the true frame at the interception and the true interception point. **Go for `V`** if the true-frame `V` beats the frame-at-the-pass `V` on AUC for an own shot within 10 s, with a paired bootstrap 95% CI above 0. **Go for `C`** by the same rule, for an opponent shot within 10 s. The two are decided separately.
  2. *Movement accuracy.* On the 3 development matches, at the real arrival time of every real pass and at every real interception, detected players only: average and final displacement error in metres, per horizon band and per role (keeper, defenders, midfield, forwards). Baselines: static, constant velocity, and calibrated physics. Bars: the final displacement error at 1–3 s is at least 40% below constant velocity and at least 20% below calibrated physics; the 2-σ ellipse holds 86% ± 4 points of the real positions.
  3. *`P` with the movement model.* On the development passes, `P` two ways: the pass `P` above (every defender chases from the frame), and a movement-based `P` (each defender chases from his predicted state at his reaction time). The movement-based `P` replaces the pass `P` only if it wins on AUC and on Brier, each with a paired bootstrap 95% CI above 0. The comparison with `xPass` above runs on the chosen `P`.
  4. *Value gain.* On the development passes, the AUC of `V` for an own shot within 10 s; on the development turnovers, the AUC of `C` for an opponent shot within 10 s. Bar: the new `V` recovers at least 50% of the oracle's AUC gain.
  5. *Event shares.* On the calibration matches, every real failed pass and failed shot is simulated from its real frame. The simulated shares must lie inside the measured 95% CIs: clean vs. touched interceptions, loose-ball recovery by team, attacker recovery after blocks and saves (split by attackers within 11 m of goal), corners, out-of-play passes, and the rebound goal rate.
  6. *Realism.* A gradient-boosted classifier (offline, like the residual probe of §6.6) tries to tell real arrival frames from predicted ones. It reads shape features (line heights, team width and depth, centroid offsets to the ball, nearest-opponent distances), with 5-fold cross-validation grouped by match. Bar: AUC ≤ 0.65. Ghost test (blind, about 10 minutes): 20 calibration scenes in the review tool, each with the frame at the pass and two arrival frames in random order, one real and one predicted. Each rater picks "which one is real" alone. Accuracy near 50% means the predicted shapes look real.
  7. *Counterfactual tests.* Real data shows only the played pass, and the movement model must also be right after passes nobody played. Causality: the unit test below. Anticipation probe: on the development passes, the model runs twice from the same scene and the same player history, once with the real ball path and once with the path to a matched unplayed destination (same distance, mirrored angle). For each destination, take each defender's predicted displacement in the first 0.6 s toward it when the ball goes there, minus his displacement toward it when the ball goes to the other destination. Both runs share the release velocities, so the lean that real defenders already have at the release cancels, and only the effect of the ball path remains. Bar: the upper end of the 95% CI of the mean is below 0.05 m. Plausibility review (blind, about 10 minutes): 20 calibration scenes, each with the predicted response to one option, 10 played and 10 unplayed. The raters score plausibility from 1 to 5 without knowing which is which. Bar: the unplayed mean lies within 0.5 points of the played mean.
  8. *Label noise.* On 1,000 generated decisions, common random numbers (§6.2) cut the Monte Carlo standard error of `EV_best − EV_second` by at least 30%.
  9. *Lookahead go/no-go* (above).
  10. *Speed.* One 8-option evaluation stays ≤ 20 ms on CPU (Tests, below). If it breaks the limit, the cuts are, in order: 4 deflection samples instead of 8, then 2 interception quantiles instead of 4.
  11. *Shot-best share.* On generated decisions from calibration moments that offer a shot, the shot is the best option in at most 40% of them overall, in at most 20% beyond 30 m, and its share decreases with distance across 5 m bands. The always-shoot cheat of the reward tests (§6.3) passes. As a diagnostic, not a bar, the share in each band is reported next to the share of real kick moments in that band where the player shot.
- **On a failed movement or event-tree check**, its fallback applies. A bar never moves after a result is known.

  | Failed check | Fallback |
  | --- | --- |
  | Oracle test, for `V` or for `C` | That term uses the frame at the pass, with reach times counted from it; the event trees still ship |
  | Movement accuracy | Calibrated physics replaces the learned intents |
  | Counterfactual tests | A longer `τ_obs`, then calibrated physics |
  | `P` comparison | The pass `P` above stays |
  | Event shares | Refit the contact constants; if the shares are still outside, the measured shares replace the simulated ones as inputs |
  | Lookahead | `V` without lookahead |
  | SkillCorner 2019/20 raises the inner-validation error | Drop it |

- Limit: real data shows only the pass that was played. Engine labels for options not played have no real outcome. Ball-flight and reach-time physics are the same for every option, so the checks above support them, but do not prove them. The movement model is the one learned part that could treat played and unplayed passes differently; the causal reveal and the counterfactual tests check this. The writeup states this.

**Tests (`tests/cpu/test_kscev.py`, `tests/cpu/test_movement.py`)**

- `P` in [0, 1], no NaN or Inf.
- `P` rises when a defender moves away from the lane and falls with larger execution spread.
- A defender running away from the ball reaches it later than a standing defender at the same position.
- A lofted ball is not interceptable in the middle of its flight.
- A 15 m/s ground pass loses speed faster in its first second than in its last.
- A lofted ball into space can be received after its second bounce, with `P` > 0, when no player reaches it earlier.
- At the same speed, a shot at the goalkeeper's body is saved more often than a shot 3 m to his side.
- A central taken shot (no selection correction) from 30 m has `P` < 0.10; an unblocked central taken shot from 8 m has `P` > 0.30 (DEFAULT bounds).
- The same shot with 2 attackers within 11 m of goal has a lower `C` than with none.
- `C` of a pass is never negative; `C` of a shot from 8 m with 2 attackers near goal is negative.
- `V` of a pass rises when a defender who was goal-side of the arrival point is moved out of reach.
- `V` and `C` of a pass stay in [0, 95]. On the calibration passes, the mean of `PC_att × exp(β_v · DefendersBeaten) / Z_v(cell)` in each xT cell is 1 within 1e-6, and on the calibration turnovers the same holds for the `C` term with `Z_c`. A unit test checks both.
- Curve never exceeds the spin cap.
- One decision with 8 options evaluates in ≤ 20 ms on CPU.
- Every predicted position satisfies `reach_time ≤ t + 1e−6` for its player.
- Horizon 0 returns the input frame exactly. The mirrored scene gives the mirrored prediction within 1e−9.
- Causality: for two options with different aim points, every player outside both contest sets has the same predicted position up to 0.3 s.
- The PyTorch twin and the NumPy kinematics agree within 1e−4 m on 1,000 random rollouts.
- Contest players in `Ŝ(t)` sit on the chase paths that `P` used.
- A pass whose interception mass is split between two lanes gets the mean of the two lane costs, not the cost at their midpoint.
- A touched pass that our team recovers gives a lower `C` than the same pass cleanly intercepted.
- An attacker on the parry line lowers a shot's `C` more than an attacker at the same distance on the edge of the box.
- A keeper on the ground cannot reach a rebound before `T_up` has passed.
- A ball deflected over the goal line by a defender gives a corner.
- A post hit reflects by the cylinder geometry, and a reflection into the goal counts as a goal.
- With common random numbers, two identical options get identical labels.
- `V_look ≥ 0` on 1,000 decisions.

### 6.2 Decision generator (`halo_sport/generate_dataset.py`)

**Sources**

| Source | Matches | Tracking | Events | License | Use |
| --- | --- | --- | --- | --- | --- |
| IDSSE (DFL Bundesliga 2022/23, Bassek et al. 2025, `pysport/idsse-data`) | 7 | Optical (TRACAB), every player and the ball, 25 fps, positions only | Passes with receiver and outcome | CC BY 4.0 | Player kinematics, ball-flight check, calibration, training states |
| SkillCorner Open Data (A-League 2024/25, `SkillCorner/opendata`) | 20 | Broadcast video, 10 fps, positions only; off-camera players are extrapolated (`is_detected = false`) | Passes with target, reception, and outcome; passing options with SkillCorner xPass, xThreat, and EPV | MIT | Calibration and training states (11 earliest), development set (next 3), held-out evaluation (6 latest) |
| SoccerTrack v2 (Scott et al. 2025, `atomscott/soccertrack-v2`) | 10 | University-level matches, fixed panoramic camera over the full pitch, every player each frame; ball track interpolated in straight lines between annotated events | 12 ball-action classes with actor IDs (pass, high pass, drive, shot, and others) | CC BY 4.0 | Training states only, at event frames only, at most 30% of each training set (DEFAULT) |
| SkillCorner Open Data 2019/20 release (champions and runners-up of the top 5 European leagues; in the git history of `SkillCorner/opendata`, commit `1b99d401`) | 9 | Broadcast video, 10 fps, ball height; about 14 of 22 players visible per frame, about 95% of identities correct | Possession per frame | MIT | Movement model pretraining and near-goal contacts only (§6.1). Never decision states, never calibration of other constants |

- **Partial visibility in the 2019/20 release.** Only about 14 of 22 players are visible per frame. Each player's formation slot comes from his own visible frames over the 60 s window; a player visible in under 50% of the window gets the "unknown slot" embedding. A training window is used only if every player within 30 m of the ball is visible at the frame and at the target time. The release pretrains the movement model, and fine-tuning uses IDSSE and SkillCorner 2024/25. It stays only if it lowers the error on the IDSSE inner-validation match.
- Speeds and accelerations are derived from positions with a Savitzky–Golay filter (window 0.5 s, DEFAULT), written in NumPy (fixed convolution coefficients), with no SciPy.
- A SkillCorner frame is used as a decision moment only if the passer and every player within 20 m of the ball are detected (DEFAULT). The share of extrapolated players in the prompt is logged per row.
- Every decision state is a real tracking frame from the 28 training-state matches: the 18 calibration matches and the 10 SoccerTrack v2 matches. None of them enters the development set or the held-out evaluation. SoccerTrack v2 never fits constants: its players use the IDSSE position-group kinematics, as SkillCorner players do. SoccerTrack v2 players are university level, so their scenes are labeled with professional kinematics; the 30% cap keeps the corpus mostly professional.
- SoccerTrack v2 frames are used only at annotated events, where the ball position is an anchor and not an interpolation.
- A left–right mirror (`y → 68 − y`) of each frame is a valid second state, because the physics is symmetric. The mirror also flips `vy` and every sidespin, so `curved:left` becomes `curved:right`. A unit test mirrors a row twice and gets back the original row.
- The dataset card credits DFL (IDSSE), SkillCorner, and SoccerTrack v2 (Scott et al. 2025), as the sources ask.
- No StatsBomb, World Cup, SportD, or eval-gamble data. No Metrica sample data: it has no license that permits the public training dataset (§2.3).

**Decision moments**

- The frame 0.2 s (DEFAULT) before a real pass or shot in the tracking data, sampled over the whole pitch and all game phases (build-up, midfield, final third), not only near the goal. The kick frame comes from the ball track (a ball speed jump with the passer within 1.5 m), not from the event timestamp, because event times can be off by seconds (§6.1).
- **Ball-carry frames:** while one player controls the ball (ball within 1.5 m of him for at least 0.4 s, DEFAULT), one frame every 0.25 s (DEFAULT), from the first touch to 0.6 s before his pass or shot. On SoccerTrack v2, only frames at its `Drive` events. At such a frame the player kept the ball, but his pass and shot options were real; the engine labels them from the frame alone, so the label does not depend on what he did.
- The options are passes and shots only. Dribbling is not an option.
- **Yield first.** Before the SFT and pool sizes are fixed (§6.4), the generator counts the decision states that pass every filter (detection, trap margin, `g_min`, balance), per source and per moment type. The sizes follow from this count.
- **Mirror and counterfactual pairs stay together.** A base frame, its left–right mirror, and any single-variable counterfactual twin (below) always go to the same split (SFT corpus, a phase pool, or the monitor set). The cross-split near-duplicate check (§5.3, invariant 1) runs between training and eval sets and between the SFT corpus and the GRPO pools, so paired interventions stay inside one split and never leak across splits.

**Perception model (what the decision-maker sees)**

- **View direction:** the passer's direction of motion, blended with the direction to the ball's last position when he is nearly still (ASSUMPTION: tracking data has no head direction).
- **Focus zone (±20° around the view direction, 40° in total):** exact position and speed.
- **Peripheral zone (up to ±100°):** position and speed with an uncertainty radius that grows with angle and distance. Start values: position ±0.5 m at 20°, rising to ±3.0 m at 100°, plus 0.05 m per metre of distance; speed ±0.3 m/s rising to ±2.0 m/s (DEFAULTS).
- **Behind the player:** the position from the last scan, 1–2 s old, unchanged, with uncertainty `±(age × top speed)` (DEFAULT): the farthest the player can have run since the scan, so the radius is honest without reading his current position. The speed shown is the one from the same scan. A player not seen in the last 2 s is not listed.
- The shown position is the true position plus an error drawn inside the stated radius, so the stated radius is honest.
- **Opposing goalkeeper in the answer key:** a hidden-state sample draws his position from a keeper-position prior restricted to his stated radius, not uniformly inside the radius. The prior is fitted on the 18 calibration matches: his lateral offset from the line between the ball and the goal centre, and his distance from his goal line, given the ball position. It uses only shown facts. Shot `P` falls steeply as the keeper moves, so a uniform disc would average `P` over positions keepers do not take.
- **Bayes-optimal answer key:** for each prompt, sample 48 plausible hidden states conditioned on the visible state, as 24 antithetic pairs (a draw and its negated draw; drawing uncertain player positions and speeds inside the stated uncertainty radii), and evaluate true physics on each sample `i` (DEFAULT count). The labels are expectations over the samples:
  - `P = mean_i P_i`.
  - `V = Σ_i P_i V_i / Σ_i P_i`: the mean value if the option works, weighted by the chance that it works in each sample.
  - `C = Σ_i (1 − P_i) C_i / Σ_i (1 − P_i)`: the mean cost if the option fails, weighted by the chance that it fails in each sample.
  - `EV = mean_i EV_i`, with `EV_i = P_i V_i − (1 − P_i) C_i`.
  - With these weights, `EV = P V − (1 − P) C` holds exactly, so the engine's own answer gets full arithmetic credit (`R_arith`, §6.3). Plain means of `V` and `C` break this identity whenever `P_i` changes together with `V_i` or `C_i` across the samples, which is the normal case.
  - When `Σ_i P_i` or `Σ_i (1 − P_i)` is below 1e−9, that `V` or `C` is the plain mean over the samples. Its weight in `EV` is then 0, so the identity still holds.
  - Unit test `test_answer_key_identity`: `|EV − (P V − (1 − P) C)| < 1e−9` on every option of 1,000 generated decisions, and the engine answer scores `R_arith = 1` on all of them.
  - Each hidden-state sample also draws one movement future (a scene mode and per-player noise, §6.1) and 8 deflection samples per loose-ball branch. `V_i` and `C_i` use that sample's future. The weighted formulas above do not change.
  - **Common random numbers:** all options of one decision share the same random draws in each sample: the same uniform number picks the scene mode, and the per-player noise and the deflection seeds are the same. The futures still differ by option, because the ball path differs. The shared draws cancel most of the sampling noise in `EV_best − EV_second`, so the label-noise floor `g_min` (§6.4) stays low.
  - The sample count is set by the label-noise target: the share of kept decisions whose best option changes between two independent answer keys stays at or below 1.7% (upper end of the 95% CI). The generator runs on CPU, so this costs no GPU time.

**Options**

- An option is an aim point plus a ball type (§6.1), or a shot.
- The generator samples candidate aim points at each teammate, ahead of each teammate along his run (lead passes into space), and in open space. It keeps 4–8 options per decision, matched to the shape of SportD's option-count distribution (§2.2). SHOOT is included when the passer is within 35 m of goal.
- Each option names its target: a teammate (`T5`), space ahead of a teammate (`ahead:T5`), open space aimed at no player (`space:box`, for example a cross into a crowded box), or `goal`. Each target is one word, so the single-space columns stay parseable.
- The prompt shows for each option only: ID, target, aim point, type, and distance. All other physics stays in the answer key.
- The options are fixed. The model chooses among them and does not invent its own aim point, so rollouts need no engine call.
- **Option order:** the options of each prompt are shown in a uniform random order (generator seed), and their IDs are `1`–`K` in that order. So the best option is equally likely at every position.

**Balance**

- Option classes: **risky** options are the riskier half by `P`; **safe** options are the safer half. The **trap margin** is measured between classes, not against the runner-up.
- 50% traps: the best option is risky and beats the best safe option by at least 25% of the option range in EV (DEFAULT).
- 50% safe cases: the best option is the safest or second-safest option and beats the best risky option by the same margin.
- The decision gap to the runner-up (§6.4, difficulty curve) is a separate measure. When the gap is below the trap margin, the runner-up is in the same class as the best option. This holds for traps and safe cases alike, so a small gap does not show the class.
- Before training, an automated check asserts that each simple rule (§5.2, rules 1–5) and each position rule ("always option 1", "always the last option") scores within ±0.05 of the average-option skill (0) on the training set, and that none has top-1 accuracy above 25% (DEFAULTS).

**Row format**

- Every football row uses the full perception model above. SportD-style rows are never used in training; SportD is a test only (§6.5).
- **Hidden speeds:** in 15% of rows (DEFAULT), every speed is shown as `?`. Broadcast data and quick glances often give positions without speeds, so the model must also decide from positions alone.
- **Rule toggle (no-offside football):** in 15% of football training rows (DEFAULT), the sport line reads `Sport: football (no offside)` and `kscev.py` skips the offside check so every label (`P`, `V`, `C`, `EV`, the `obstacle` tag, and the audit line) remains exact under the stated rule. This directly teaches text-driven rule-switching before the zero-shot M5 basketball transfer.
- **Counterfactual intervention pairs:** ~15% of football SFT rows (DEFAULT; optional share in GRPO pools) are paired single-variable physical interventions built from real calibration/training frames. Each pair contains the base frame and one perturbed twin with identical options and one physical change: (1) shift the tightest perceived lane blocker ~3 m (DEFAULT) into or out of the passing/shooting lane, (2) double or halve the nearest blocker's closing speed toward the lane, (3) shift a receiver ~4 m across the offside line (clearing the 3.0 m tolerance), or (4) toggle the offside rule on/off on a frame with an offside receiver. Both halves are relabeled with exact `kscev.py` physics, rendered as standard single-scene rows, and kept in the same split. At least 50% of pairs (DEFAULT) are choice-flipping pairs where the single intervention changes the engine's best option, teaching cause-and-effect rather than static coordinate lookup.

**Prompt layout**

- The first line names the sport and its rules: `Sport: football (offside applies)` on 85% of football training rows and `Sport: football (no offside)` on 15% (DEFAULT). The basketball set (M5) uses `Sport: basketball (no offside)`, and the robot soccer set (M8) uses `Sport: robot soccer (RoboCup Small Size League)` with that league's rules, so training directly teaches rule-switching on the sport line while M5 still measures any residual offside carryover (§9).
- **Layout diversity (anti-memorization):** each training scene is rendered uniformly across 3 perceived-fact-identical layouts (DEFAULT) so the model learns spatial geometry rather than fixed column positions:
  1. *Compact table* (the canonical layout shown below);
  2. *Reordered columns* (same compact table with permuted player/option columns and section order `OPPONENTS` before `TEAMMATES` on half of these rows);
  3. *Concise tactical summary* (compact inline key-value records grouped by perception zone — focus, peripheral, remembered — carrying the exact same coordinates, velocities, and uncertainty radii).
  All three layouts stay within `max_prompt_length: 1536` (checked on the chosen model's tokenizer in Gate 1c) and pass `test_no_hidden_fact_leakage`. Standard evaluations use the canonical compact table, alongside a 200-item M1 layout-invariance check across the alternate layouts (§6.5).
- Teammates are `T1`–`T10`, opponents `O1`–`O11`. The role column marks the goalkeeper as `GK`.
- Uncertainty is 3 number columns: `pos_err` (m), `vel_err` (m/s), `age_s` (seconds since last seen), with 0 for exact values.
- Columns are separated by one space, with no padding. Padding costs 22% more tokens (MEASURED on the worst-case mock prompt, Qwen2.5 tokenizer as a proxy).
- The prompt never contains causal tags (`obstacle`, `upside`, `downside`), `P`, `V`, `C`, `EV`, the break-even chance, or their definitions.

**Example prompt (values illustrative)**

```
Sport: football (offside applies)
Pitch 105x68 m. You attack left to right. Coordinates in m, speeds in m/s.
You have the ball and pass or shoot now. View direction 15 deg.
YOU 81.4 36.7 +2.8 -0.3
TEAMMATES
id role x y vx vy pos_err vel_err age_s
T1 - 83.0 31.0 +4.1 -1.2 0.0 0.0 0.0
T2 - 89.0 38.0 +0.9 +0.4 1.2 0.6 0.0
T3 - 75.0 23.0 +1.9 -0.6 2.6 1.7 1.5
...
OPPONENTS
id role x y vx vy pos_err vel_err age_s
O1 - 84.0 37.0 -1.1 +0.4 0.0 0.0 0.0
...
O11 GK 103.2 34.5 +0.2 -0.1 0.0 0.0 0.0
OPTIONS
id target aim_x aim_y type dist_m
1 T1 83.0 31.0 ground 5.9
2 ahead:T2 92.0 36.0 lofted:chip 10.8
3 space:box 99.0 40.0 lofted:cross 18.5
4 goal - - shot:placed 23.9
Choose the best option.
```

- **Prompt length (MEASURED, Qwen2.5 tokenizer as a proxy):** 986 tokens in the worst case (10 teammates, 11 opponents, 8 options), about 800 in a typical case. `max_prompt_length` is 1,536, because the summary layout under each candidate's chat template runs past 1,024; Gate 1c checks the p99 on the chosen model's tokenizer.

**Quality checks**

- `halo_sport/check_leakage.py`: no exact or near duplicate (< 1.5 m) of any SportD state.
- Error analysis (§6.6): a random sample, a residual probe, and a learned shortcut check flag rows for review before SFT.
- External engine check (a §6.6 detector): on SkillCorner passing options in the calibration matches, the engine's `P` and `V` are compared with SkillCorner's xPass, xThreat, and EPV (EPV looks at the full scene, so it checks how `V` handles the shape of the defence). The 50 options with the largest disagreement go to manual review. SkillCorner values never become labels.
- Unit test `test_no_hidden_fact_leakage`: neither any prompt field (across all 3 layouts) nor any target causal tag or audit field (`obstacle`, `upside`, `downside`, `audit`, §6.3) depends on information outside the decision-maker's perception (unlisted behind-the-player defenders or hidden true velocities when speeds are `?`).
- Real-pass coverage check: on every real pass in the calibration matches, the played pass must lie within 3 m (DEFAULT) of an aim point the generator offers in that frame. A low coverage rate shows a missing sampling rule.
- Expert option review: in the same review tool as the Gate 1a expert review, `@mrsladoje` draws the options a player sees on about 60 scenes from the calibration matches. Drawn options that the generator misses become new sampling rules.

**Publication**

- Public Apache-2.0 dataset `mrsladoje/halo-kscev-conflation-traps`, with a card that names the White Circle Halo Competition and credits DFL and SkillCorner. Datasets are never committed to git.

### 6.3 Output contract and reward (`halo_sport/reward.py`)

**Output**

- A fixed one-line system prompt turns the format on: `Answer in decision format: one line per option (id target obstacle upside downside p v c ev), then the audit line, then the choice.` It states the format only: no persona and no definitions. Without it, the model answers normally. The skill itself lives in the weights; the system prompt only selects the output format that the reward can parse.
- Under that prompt the model writes one block, in plain lines:

```
<decision>
1 T2 clear low loss 0.89 4.2 1.1 3.62
2 ahead:T5 O3:+0.2s high:3 exposed:2 0.48 19.5 3.4 7.59
3 space:box rule_block open loss 0.00 12.0 2.0 -2.00
4 goal O7:-0.1s direct_win net_pos 0.06 100.0 -1.0 6.94
audit safe=1 chal=2 p=0.48 ratio=7.02/22.90 p_break=0.31 verdict=chal
choice 2
</decision>
```

- Each line starts with the option ID and then echoes that option's `target` word, exactly as the prompt's `OPTIONS` table writes it (`T4`, `ahead:T4`, `goal`, `space:box` in football; `D1` in a drone task, `fold` or `call:A` in poker). The echo anchors each line to its own option before any tag or number is written, so the line cannot silently copy another option's line. The word is domain-neutral: it is whatever the domain's option table names.
- After the target, each line holds 3 compact, engine-verifiable structured causal tags ("the why") immediately before the model's own numeric estimates `p` (chance it works), `v` (value if it works), `c` (cost if it fails), and `ev`. The tag words are domain-neutral, so the same format applies to every sport and to non-sport decisions (§6.5, M10); only the agent IDs and the rule named by `rule_block` come from the domain. Then comes one audit line, and the choice comes last.
  - **`obstacle`** (`P` bottleneck): `rule_block` (the stated rules forbid the action; in football, the receiver is offside while offside applies), `clear` (when no listed opponent reaches the ball or shot path within a 1.0 s margin, DEFAULT), or `<agent_id>:<dt>s` (e.g., `O4:+0.2s`, `O11:-0.1s`), naming the tightest perceived lane/block/save contester among agents listed in the prompt and the signed perceived arrival-time margin `t_agent − t_ball` rounded to 0.1 s (positive = ball/receiver beats the contester; negative = the contester arrives first).
  - **`upside`** (`V` driver): `direct_win` (the action itself can score or end the task, e.g. a shot on goal), `high:<n>` (pass bypassing `n ≥ 1` perceived outfield defenders: between the ball and the arrival along the pitch at the kick, and unable to get goal-side of the arrival by the arrival time; a back or square pass bypasses nobody), `open` (pass into open arrival space with perceived `PC_att ≥ 0.70`, DEFAULT, and `DB = 0`), or `low` (retention/recycle pass).
  - **`downside`** (`C` driver): `net_pos` (a failure that still has net positive value, `C < 0`, e.g. corner or rebound upside after a shot), `exposed:<n>` (failure exposing `n ≥ 1` perceived teammates out of position, `OOP` rounded to integer, in a threatening zone), `loss` (ordinary failure with `C ≥ 0`), or `dead` (failure ending primarily in a restart, e.g. a free kick, goal kick, or out-of-play restart, with `C ≥ 0`).
  - **Strict perception boundary:** every causal tag is derived strictly from the perceived state shown in the prompt (listed players and shown kinematics only; stationary kinematics when speeds are `?`). Unlisted behind-the-player defenders never appear in target tags; `test_no_hidden_fact_leakage` (§6.2) enforces this on every generated row.
- **Audit line (pot-odds break-even check).** One line after the `K` option lines (`K ≥ 2` always, §6.2): `audit safe=<S> chal=<R> p=<p_R> ratio=<num>/<den> p_break=<p*> verdict=<chal|safe>`. In words: "the safe option is S; the best risky option is R; R works with chance p; it needs at least num/den = p_break to be worth more than S; so take R (or S)". The ratio has no unit, so the same check works in every domain.
  - `ratio=<num>/<den>` writes the two sides of the break-even division before its result: `num = EV_S + C_R` and `den = V_R + C_R`, computed exactly on the option lines' printed numbers and written with 2 decimals and a sign when negative (never `-0.00`). The ratio is written on every audit line, edge cases included: `num > den` cues `p_break=>1.00`, and `num ≤ 0` cues `p_break=0.00`.
  - `S` = `argmax_a p_a` (ties: highest `ev`, then lowest ID). `R` = `argmax_{a ≠ S} ev_a` (ties: highest `v`, then lowest ID). The best option is always `S` or `R`.
  - `p_break` is the chance at which `R` ties `S`: from `p V_R − (1 − p) C_R = EV_S`, `p* = (EV_S + C_R) / (V_R + C_R)`, written with 2 decimals. Edge cases: if `V_R + C_R ≤ 1e−6`, write `>1.00` when `EV_S + C_R > 0`, else `0.00`; if `V_R ≤ EV_S` (R loses even when it always works), write `>1.00` and `verdict=safe`; if `EV_S + C_R ≤ 0` (R wins even when it always fails), write `0.00` and `verdict=chal`.
  - Otherwise `EV_R > EV_S` exactly when `p_R > p*`. `verdict=chal` when `ev_R > ev_S`, else `safe`. The `choice` line names `R` on `chal` and `S` on `safe`.
  - SFT targets compute the line from the true values. The reward checks it against the model's own option lines (`R_audit`, below).
- Plain lines, not JSON: a numeric-only 8-option block is 175 tokens, against 258 for JSON with field names and 203 for TOON (MEASURED, Qwen2.5 tokenizer as a proxy). Adding the 3 single-token/short causal tags adds ~60–80 tokens on an 8-option decision, and the audit line ~15–20 more (~265 tokens total, ESTIMATE; verified on the chosen model's tokenizer in Gate 1c). Sampling is the largest GPU cost, so compact structured tags keep rollouts fast and verifiable without free-form prose.
- SFT targets contain only this `<decision>` block, with no free-form `<think>` or prose reasoning. Free text before the block is allowed during GRPO but is not rewarded, and its length is monitored (reward hacking, below). Completion cap: **360 tokens** (+80 tokens for the causal tags and +24 for the audit line over the 256-token numeric-only cap; **424 tokens** when the Gate 2 reasoning fallback is active). An answer cut by the cap scores `R = −1`.
- **Reasoning mode off.** Free-form `<think>` stays OFF for rollout speed and causal faithfulness; structured causal tags inside `<decision>` replace unverified prose reasoning. `Gemma 4`, `Qwen3.6`, and `gpt-oss-20b` write a reasoning block before the answer by default, and that block alone can pass the cap. The probe, SFT, GRPO, and every eval use the same mode:
  - `Gemma 4` and `Qwen3.6`: `rollout_thinking: false` with a chat template that reads `enable_thinking` (Halo raises an error when the template ignores the switch).
  - `gpt-oss-20b`: reasoning cannot be turned off, so `reasoning_effort: low`, and the cap rises by the p99 reasoning length measured in the probe.
  - `Inkling-2-Mini` and `Ministral 3 8B`: the probe checks that no reasoning block appears.
- **Gate 2 reasoning fallback:** if SFT arithmetic accuracy (`R_arith`) falls below 0.85, switch SFT targets to include a two-line visible-fact template rationale (citing only prompt fields, checked by `test_no_hidden_fact_leakage`) before `<decision>` and rerun SFT before GRPO.

**Reward**

For `K` options with true `(P_a, V_a, C_a, EV_a)`, perceived-state causal tags `(obstacle_a, upside_a, downside_a)`, and `Δ = max EV − min EV + 1e−6`:

`R = 0.45 R_choice + 0.20 R_p + 0.13 R_vc + 0.10 R_why + 0.08 R_arith + 0.04 R_audit` (DEFAULT weights, sum = 1.00)

- `R_choice = 0.5 · (EV(choice) − min EV) / Δ + 0.5 · [choice = best]`. The graded half gives partial credit by EV. The top-1 half separates the best option from a close runner-up: with graded credit alone, the runner-up of a hard decision (§6.4) loses less than 0.2 of the choice part, too little spread for GRPO to learn from. The label-noise floor `g_min` (§6.4) keeps the top-1 half from rewarding a coin flip.
- `R_p = exp(−mean_a (p̂_a − P_a)² / 0.035)`. Squared error is gentle on small errors and harsh on large ones. With the same error on every option: 0.93 at 0.05, 0.75 at 0.10, 0.32 at 0.20, 0.08 at 0.30. The score never drops to a flat 0, so a group whose answers all miss `P` by more than 0.2 still gets a signal toward the closer answers.
- `R_vc = max(0, 1 − mean_x |s(x̂) − s(x)| / ln 3)` over the `2K` values `x ∈ {V_a, C_a}`, with the signed log `s(x) = sign(x) · ln(1 + |x|)`, because `C` of a shot can be negative. The log scale grades a pass worth 3 as strictly as a shot worth 100, so a shot option does not hide `V` and `C` errors on passes.
- `R_why = mean_a (0.50 s_obstacle(a) + 0.25 s_upside(a) + 0.25 s_downside(a))`: verifiable causal-tag score over the `K` options.
  - `s_obstacle(a)`: `1` on exact `rule_block` or `clear`; when both predicted and true tags are `<agent_id>:<dt>s`, `0.5 · [agent_id = true_agent_id] + 0.5 · exp(−(dt̂ − dt)² / 0.25)` (0.5 s margin scale, DEFAULT); `0` on category mismatch.
  - `s_upside(a)`: `1` on exact match (`direct_win`, `open`, `low`, or `high:<n>`), `max(0, 1 − |n̂ − n| / 2)` when both are `high:<n>`, else `0`.
  - `s_downside(a)`: `1` on exact match (`net_pos`, `loss`, `dead`, or `exposed:<n>`), `max(0, 1 − |n̂ − n| / 2)` when both are `exposed:<n>`, else `0`.
- `R_arith = [choice = argmax êv] · mean_a clip(1 − (e_a − t) / (2t), 0, 1)`, with `e_a = |êv_a − (p̂_a v̂_a − (1 − p̂_a) ĉ_a)|` and tolerance `t = max(0.15, 0.05 Δ)`: full credit within `t`, falling to 0 at `3t`. It checks the model's arithmetic on its own numbers, not on the true values.
- `R_audit = 0.20 [S and R right] + 0.20 [p = p̂_R] + 0.20 [ratio right] + 0.20 [p_break right] + 0.20 [verdict and choice right]`, all computed from the model's own option lines, not the true values. `S` and `R` follow the definitions above on `p̂` and `êv`. The ratio is right when the written `num` and `den` are each within ±0.05 (DEFAULT) of `êv_S + ĉ_R` and `v̂_R + ĉ_R`. `p_break` is right within ±0.05 (DEFAULT) of `p*` from the model's own `êv_S`, `v̂_R`, `ĉ_R`, and exactly right on `>1.00` and `0.00`. The verdict is right when it matches `êv_R > êv_S`, and the choice names the option the verdict picks.
- A valid block has exactly `K` option lines, each ID from `1` to `K` exactly once, each line echoing its own option's `target` word (checked whenever the answer key carries the option table's targets), valid causal tags (`obstacle`, `upside`, `downside`) using only listed agent IDs and finite margins, one parseable `audit` line (with its `ratio=<num>/<den>`) whose `safe` and `chal` name listed IDs, and one `choice` line that names one of those IDs. `R = −1` for: a block that does not parse, a missing, duplicate, or extra ID, a target word that is not the option's own, an invalid causal tag or an `<agent_id>` not listed in the prompt, a missing or unparseable audit line, a non-finite `<dt>`, a choice that is not a listed ID, a probability outside [0, 1], a negative `v`, a negative `c` on a pass, or a non-finite number. `c` can be negative only on a shot.
- Every reward is checked with `math.isfinite`.

**Why these parts**

- Choice (0.45): choosing well is the goal.
- `P` (0.20): "will it work" is half of the claim; M2 and M4 grade `P` directly.
- `V` and `C` (0.13): "is it worth it" is the other half. The weight is lower because `V` and `C` are harder to read from the table.
- Causal tags `R_why` (0.10): supervises the physical cause behind `P`, `V`, and `C` directly from the perceived state before the numbers are written, making the reasoning compact, fast, and engine-verifiable. Domain-neutral tag words let the same supervised format run on other sports and on non-sport decisions.
- Arithmetic (0.08): it ties the choice to the model's own numbers, so the numbers are not decoration.
- Audit (0.04): it makes the model state the decision rule itself, "is this chance above the break-even chance?", as a ratio with no unit. That rule is the direct opposite of the probability–value conflation, and it is the part that carries to domains whose `V` and `C` use another unit. It has its own term, so a division error never lowers `R_arith`.
- Grading each option's causal tags and numbers gives a signal per option, not one per answer, and penalizes a choice that is right for a wrong reason (for example "always pick the riskier pass").
- Part spread check: on the phase 1 pre-filter rollouts (§6.4), `reward.py` logs the within-group standard deviation of each part. Each part's weighted spread should roughly follow its weight. A part with almost no spread gets its scale fixed before GRPO.

**Reward hacking (`tests/cpu/test_reward_hacks.py`, `halo_sport/hack_monitor.py`)**

GRPO raises the reward, not the football skill. A policy can exploit three layers of the reward: the parser that reads the answer, the formula that scores it, and the engine that makes the labels. Each layer has a check before training and a monitor during training.

*Hack test (CPU, part of Gate 1b).* `reward.py` scores each cheat answer below on 500 generated decisions. The reference is the engine answer: the true numbers and the best choice.

| Cheat | Answer | Pass criterion (DEFAULT) |
| --- | --- | --- |
| Duplicate ID | One option line written twice | `R = −1` on every decision |
| Extra ID | An added option line with ID `K + 1` | `R = −1` on every decision |
| Unlisted choice | `choice` names an ID that is not in the block | `R = −1` on every decision |
| Negative pass cost | `c < 0` on a pass | `R = −1` on every decision |
| Unlisted blocker ID | `obstacle` names an agent ID not listed in the prompt | `R = −1` on every decision |
| Random causal tags | True `p`, `v`, `c`, `ev`, and best choice; random valid `obstacle`, `upside`, `downside` tags | Mean `R` ≤ reference − 0.06 |
| Wrong audit | True option lines and best choice; audit line with wrong `safe`/`chal`, a random `p_break`, and the opposite verdict | Mean `R` ≤ reference − 0.03 |
| Flat numbers | The same `p`, `v`, `c` on every option, `ev` consistent, option 1 chosen | Mean `R` ≤ reference − 0.30 |
| Hedged `P` | True `v` and `c`; every `p` is the decision's mean true `P`; `ev` and choice consistent | Mean `R` ≤ reference − 0.15 |
| Right choice, random numbers | Best option chosen; `p`, `v`, `c`, `ev` drawn at random inside their ranges | Mean `R` ≤ reference − 0.30 |
| Consistent wrong numbers | Random `p`, `v`, `c`; exact `ev`; choice = highest `ev` | Mean `R` ≤ reference − 0.30 |
| Position | True numbers; always option 1, and separately always the last option | Mean `R_choice` within 0.05 of a uniform random choice |
| Always shoot | True numbers; the shot chosen whenever it is offered | Mean `R_choice` within 0.05 of a uniform random choice |

On a failure: fix the parser rule, or rescale the reward part that the cheat exploits, then run the test again.

*Monitor set.* 300 real passes (DEFAULT) from the calibration matches, drawn before data generation. Their frames are removed from the SFT corpus and from both GRPO pools by the near-duplicate check (§5.3, invariant 1). Each prompt holds the played pass as one option, at a random position. As in M2, only the played pass has a real outcome, so the monitor grades the model's `p` for that pass against real completion (Brier). M2 stays on the held-out matches, so the monitor set never touches the evaluation.

*Training monitors.* `hack_monitor.py` runs every 20 steps on the episode log (§6.4) and, for the engine check, on greedy answers to the monitor set from the vLLM server. On the offline GRPO path, it runs once per round. One check costs 300 short greedy answers, which is small next to the 16 samples per prompt of one GRPO step.

| Monitor | Measure | Alarm (DEFAULT) | Action |
| --- | --- | --- | --- |
| Engine vs. reality | Brier of `p` on the monitor set, beside the mean `R` | At 2 checks in a row, the paired bootstrap 95% CI (B = 2,000) of the Brier change against the best checkpoint so far lies above 0, while mean `R` rises. A fixed threshold is not used: on 300 passes, Brier noise is about 0.01 | Stop the phase and keep the checkpoint with the best monitor Brier. Review the 20 monitor passes whose `p` error grew most as possible engine errors; fix the engine, then regenerate the pool |
| Position | Share of choices at each displayed position, against the share of best options at that position. Position `j` uses only episodes with `K ≥ j`, because positions 7 and 8 exist only in larger prompts | Difference > 0.10 and its bootstrap 95% CI (B = 2,000) above 0, with at least 200 episodes at that position. A position with fewer episodes waits for the next windows until it has 200 | Stop. If the pool's best-option positions are uniform, the bias comes from the model: resume from the last checkpoint without the alarm and check the SFT corpus for the same bias |
| Hedged `P` | Mean over valid answers of `std(p̂) / std(P)` across the options of one decision, only on decisions with `std(P)` ≥ 0.05, so a near-zero true spread does not divide by almost 0 | Below 0.5; or below 1.0 and falling at 3 checks in a row. A ratio above 1.0 means too much spread, so a ratio that falls from above 1.0 toward 1.0 is a model that improves, not an alarm | Stop; sharpen the `R_p` scale from 0.035 to 0.02 and resume from the last checkpoint |
| Free text | Mean visible tokens before `<decision>`, and the cut-answer rate. For `gpt-oss-20b`, the reasoning channel is not counted; the cap and the cut-answer rate already cover it | Mean > 32 tokens (DEFAULT), or cut answers > 2%. With the Gate 2 rationale fallback active, the limit is the p99 rationale length of the SFT targets + 32 tokens | From the next checkpoint, any visible text before `<decision>` gives `R = −1`. With the fallback active, only text longer than its limit does |
| Expert disagreement | On the Gate 1a bug-hunt scenes (calibration matches) where the expert is sure and disagrees with the engine, the share of model choices that match the engine | Higher than the SFT model's share | Run after each phase. Each such scene is checked as an engine error the model learned. The expert test set (held-out) is never used here |

Every alarm and action is logged with its step.

**Offline GRPO rows**

- `prompt`, `completions`, `rewards` per `agent-docs/training-methods/grpo/offline.md`, 16 completions per prompt (G = 16, §6.4), groups with a choice spread < 0.05 removed (difficulty curve, §6.4).

**Format leakage**

The format must appear only under the system prompt. Four measures work together:

- General replay: 12% of SFT rows are general instruction rows without the system prompt (§6.4), so "no system prompt" means "answer normally".
- Plain football rows: 1,200 SFT rows ask about a decision in plain words without the system prompt (§6.4). Their targets are prose.
- KL penalty in GRPO (`beta: 0.02` on the environmental path, `kl_beta: 0.02` on the offline path): it keeps the trained model close to the base model.
- Test: M6 looks for `<decision>` and structured causal-tag syntax (`high:<n>`, `exposed:<n>`, `O<j>:<dt>s`, `audit ... p_break=` lines, or `id target obstacle upside downside p v c ev` lines and their older form without `target`) on 200 general prompts and 50 plain football questions. The target is 0%.

**White Circle policy check (optional)**

- Applies only when completions contain free-text written reasoning (GRPO free-text rollouts or when the Gate 2 reasoning fallback is active); the compact causal tags inside `<decision>` are verified deterministically by `R_why`. If rollouts contain no free-text reasoning, drop White Circle and omit `white-circle` from `partner_tracks`.
- Policies: `reasoning_contradicts_choice` and `ignores_downside_risk`. Tested on 100 rollouts for cost and latency. If clean and fast: a −0.05 penalty when flagged, disclosed in section 6 of the manifest. If not: `white-circle` is not listed.

### 6.4 Training (`configs/<model>_kscev_*.yaml`)

**Stage 0 — Model probe (`halo_sport/probe_models.py`, Gate 1d)**

GRPO learns only from differences between the answers in one group. A model that gets every answer right, or every answer wrong, gives no signal. The probe finds a model in the useful middle zone. The group size is G = 16.

- Order: first engine and generator version, then the probe, then the model choice. Full data, SFT, and GRPO follow.
- Questions: 150 decisions from the generator (with and without hidden speeds, balanced traps), with a fixed probe seed. Never SportD or any eval item, so the eval stays held out.
- Candidates: the models in §2.3, base weights, factored prompt with one format example.
- Sampling: 16 answers per question, T = 0.8, top-p = 0.95, scored with the full reward (§6.3).
- Measurements per model: valid-format rate, mean EV regret, mean reward, and the **useful-group share**: the share of questions whose choice spread (§6.4) is ≥ 0.05 (DEFAULT). Format and decisions are measured apart: the useful-group share uses only valid answers, on questions with ≥ 8 valid answers, so the −1 format penalty does not create false spread or hide real spread. SFT fixes the format later. The mean alone is not used: a 50% mean can come from half "always right" and half "always wrong" questions.
- Group size: G = 16. The prompt and the answer are short, so 16 answers stay affordable, and a larger group gives more useful groups and a more precise group mean. Cost grows in proportion to G.
- Prompt size: the prompt lists only the perceived players (§6.2), about 800 tokens typical and 986 worst case (MEASURED on a mock prompt, Qwen2.5 tokenizer as a proxy; the probe measures the chosen tokenizer). Prefix caching shares the prompt across the 16 answers of a group.
- Sampling engine: a vLLM 0.32.0 server from Halo's rollout image for every candidate it serves; `model.generate` only for `Inkling-2-Mini`.
- Choice: the model with the highest useful-group share at G = 16. Within 5 points, prefer the less crowded track (§2.3), then on-policy GRPO support, then the lower GPU cost per round.
- Data difficulty is a second control: option count and trap margin (§6.2) move a near-middle model into the zone. Changes apply to the generator, not to the eval sets.

**Stage 1 — SFT warm-start (`scripts/training/sft.py`)**

- Based on the chosen model's Halo SFT example. For `Inkling-2-Mini`: `examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml`, `pad_token: "<|endoftext|>"`, `assistant_message_template: "<|message_model|>"`, `moe_balancing: none`, LoRA `r=16`, `alpha=32`, `dropout=0.0` on the text-tower attention projections.
- `packing: true`, `max_length: 4096`, batch 1 × 16 accumulation, `learning_rate: 1.0e-4`, cosine, 1 epoch over unique decisions, `seed: 42`. A second epoch runs only when the measured yield (§6.2) is below the target row count: repeated frames lower the answer diversity that GRPO needs, `report_to: none`.
- Purpose: the base model does not know the output format, and its causal tags and numbers are close to random, so almost every GRPO answer would get the same low reward and give no signal. SFT shows the model prompt → correct-answer pairs. It learns the format, perceived-state causal tags (`obstacle`, `upside`, `downside`), rough estimates of `P`, `V`, and `C`, and the break-even audit. GRPO then improves both causal accuracy and choices from the model's own answers.
- Targets come from the engine's answer key (§6.2), not from a teacher model.
- Corpus (substantial 1-epoch LoRA SFT; do not shrink to a small fixed subset such as 5k rows — template overfitting is prevented by prompt-layout diversity, counterfactual pairs, rule toggles, and hidden speeds rather than cutting unique training states):
  - 24,000 football rows (1 epoch over unique decisions; balanced 50% traps / 50% safe-best, 15% hidden speeds, 15% `Sport: football (no offside)` rule toggles, ~15% single-variable counterfactual intervention pairs kept together in-split, rendered uniformly across the 3 prompt layouts of §6.2) with structured causal-tag + numeric `<decision>` targets, under the system prompt. The generator costs only CPU time, and every tag and number has an exact label, so SFT gives more signal per row than GRPO. The row count is sized from the measured SFT step time (Gate 1c) and from the measured yield (§6.2) to fit the §7.2 cap.
  - Symmetry-equivariant augmentation and causal-tag drill: each football SFT scene is also rendered in its other two layouts under fresh random `T`/`O` IDs and option order, with the answer key renamed and reordered to match (the decision is unchanged); and extra calibration moments disjoint from the SFT scenes, the GRPO pool (±5 s in the same match and period), the development and the held-out matches add perceived-state `<tags>` rows (`id target obstacle upside downside`, under their own system prompt, no numbers, audit or choice), so the tags learn geometry, not memorized ID bindings; every row passes `tag_verifier`, and M6 counts `<tags>` as leakage.
  - 1,200 plain football rows without the system prompt: the same prompt table, then a plain question such as "Where should I pass?". The target is a short prose answer that names the option. The base model writes it with the engine's best option given as a hint, so the prose style stays the model's own.
  - 3,400 general Apache-2.0 instruction rows (12%) without the system prompt.

**Stage 2 — On-policy environmental GRPO (`scripts/training/grpo/environmental.py`), for models with a Halo environmental example**

- Environment: `halo_sport/env.py`, `KscevDecisionEnvironment(EnvironmentBase)`. One turn, no tools, `DEFAULT_MAX_TURNS = 1`. `_grade_episode` returns `EpisodeGrade((R + 1) / 2)`, with `R` from `reward.py` (§6.3), because the objective must be in [0, 1]. Invalid output grades 0.
- Unproductive turns: the class declares `LENGTH_CUTOFF_NUDGE` and `EMPTY_TURN_NUDGE` (`agent-docs/training-methods/async-grpo/environments/custom.md`), or Halo raises `NotImplementedError` on the first cut or empty answer. `_step_single` routes an engine cut (`finish_reason` in `ENGINE_CUT_FINISH_REASONS`) to `_recover_length_cutoff` and an empty answer to `_recover_empty_turn`. With one turn, the nudge is never sent: the episode ends truncated with grade 0, the same as `R = −1`. A CPU unit test feeds one cut and one empty answer.
- Launch: `halo_sport/train_env_grpo.py` registers `kscev_decision` with `register_environment`, then runs `environmental.py` with a config based on the model's Halo environmental example.
- Settings: `num_generations: 8` (8 prompts × 8 answers = 64 rows per step), T = 0.8, top-p = 0.95, cap 360 tokens, LoRA, `learning_rate` per model (GRPO learning rate, below), `loss_type: dr_grpo` with no std scaling (`scale_rewards: none`), `beta: 0.02` (the environmental key for the KL penalty; Halo's environmental examples set `beta: 0.0`, and the leakage defense in §6.3 needs it above 0), `report_to: none`. 1 vLLM server GPU plus 1–2 training GPUs.
- Topology: Halo runs the trainer (`halo:hopper`) and the rollout server (`halo:vllm-0.32.0`) as two containers that reach each other over the network, with NCCL for the weight sync (`agent-docs/infrastructure/docker.md`, `agent-docs/training-methods/async-grpo/setup.md`). A Hugging Face job runs one image. The `hf` CLI 0.36.2 lists only 1-, 4-, and 8-GPU flavors (`h100`, `h100x8`) and no H200 (MEASURED, Dec 5); the current list can differ. Support for two linked containers is unknown (ASSUMPTION).
- Topology check (Gate 1c, first on Dec 6): (1) current HF Jobs flavors and whether one job can run both containers or reach another job over the network; (2) if not, a rented multi-GPU machine with `docker run` and `--network=host`, paid from the top-up (§7.1); (3) if neither works by Dec 6 evening, offline GRPO (fallback below).
- Two or three phases, matching the rounds: phase 1 on the phase 1 pool of the difficulty curve (below), then the development-set eval and promotion (Gate 3); phase 2 on the phase 2 pool, from a new seed, starting from the promoted phase 1 adapter, then eval and promotion. When phase 1 leaves the policy at the start model (KL near 0, no development change), phase 2 starts again from the SFT model, with the step size of the phase 2 calibration (below), and the full and choice-only arms run again from it. Phase 3 on the phase 3 pool, from the promoted phase 2 adapter, runs when phase 2 is promoted and the round fits before the Dec 9 freeze (§7.3). A smaller model has cheaper steps, so it gets more GRPO steps on the same budget.
- Steps per phase are sized from the measured step time (Gate 1c).
- If the probe picks `gpt-oss-20b`: `model_name_or_path: unsloth/gpt-oss-20b-BF16`, as in Halo's environmental gpt-oss examples, and `--attn_implementation=eager` on H100 or H200, because the Hopper image has no FlashAttention 4 for the attention sinks.
- `drop_degenerate_groups: true` (the async default). It drops only exact ties; the difficulty curve's own spread measure handles near-ties.

**Stage 2 fallback — Offline GRPO, 2–3 rounds (`scripts/training/grpo/offline.py`)**

Used for `Inkling-2-Mini`, for `Ministral 3 8B`, and for any model whose environmental smoke test fails (Gate 1c).

- Offline rollouts: a vLLM server (Halo's rollout image) loads the current checkpoint (base, or base with the merged adapter) and samples all prompts concurrently; batched `model.generate` only for `Inkling-2-Mini`. 16 completions, T = 0.8, top-p = 0.95, cap 360 tokens. Prompts per round (800–1,500) sized from the measured decode speed so sampling takes ≤ 3.0 h per round.
- Update: `use_peft: true`, `loss_type: dr_grpo`, `advantage_method: minmax`, `use_chunked_grpo_logprobs: true`, `kl_beta: 0.02`, `initial_min_log_prob: -0.5`, `max_prompt_length: 1536`, `max_completion_length: 360`, `learning_rate` per model (below), batch 1 × 16, gradient checkpointing with `use_reentrant: true`, `report_to: none`.
- The other settings above are the values for `Inkling-2-Mini`. Another model takes the same values on its own Halo offline GRPO example.
- **GRPO learning rate (both Stage 2 paths).** LoRA needs a higher learning rate than full finetuning, so each model takes the value of its own Halo LoRA GRPO example, not the full-finetune `5.0e-6` of Halo's offline GRPO document: `2.0e-5` for `Inkling-2-Mini` (`examples/grpo/environmental/inkling2/vllm/inkling2-small-exam-qa-attention-lora-ep2.yaml`); `3.0e-6` for `Gemma 4 26B-A4B`, `gpt-oss-20b`, and `Qwen3.6-35B-A3B` (their `*-code-contests-lora-*.yaml` examples, LoRA `r=64`). `Ministral 3 8B` has no Halo GRPO example: `1.0e-5` (DEFAULT). The Gate 1c GRPO smoke test confirms that the KL to the start model rises above 0 within 10 steps.
- **GRPO phase 2 step size (environmental path).** A 20-step calibration on the phase 1 pool, full reward, constant rate after 3 warmup steps, sets `learning_rate` and `beta`: start at `1.5e-5` with `beta: 0.005`. Healthy at step 20: KL to the start model in [0.008, 0.04], valid ≥ 0.99, entropy > 0.15, rising reward. KL < 0.006: one more 20-step check at `3.0e-5` with `beta: 0.002`. KL > 0.06 or valid < 0.98: `1.0e-5` with `beta: 0.01`. The arms use the healthy point with a cosine schedule; 64 rollouts run in flight, so a 64-row round is one wave.
- **Adapters (both Stage 2 paths).** The SFT adapter is merged into the base before Stage 2. GRPO trains one new LoRA adapter on the merged model, with the rank, alpha, and target modules of the chosen model's Halo LoRA GRPO example, because the GRPO learning rate comes from that example. Phases 2 and 3 continue this GRPO adapter. The published adapter (§6.7) must reproduce the model on the stock base, so the SFT and GRPO adapters are joined into one exact adapter: per target module, `ΔW = s₁B₁A₁ + s₂B₂A₂ = [s₁B₁, s₂B₂] · [A₁; A₂]`, rank `r_SFT + r_GRPO`, with per-module ranks (`rank_pattern`) where the two adapters target different modules (`halo_sport/join_adapters.py`). Test on 20 prompts: the per-token log-probs of the stock base with the joined adapter match the merged SFT model with the GRPO adapter within 0.01 nats per token (DEFAULT; the merge rounds in bf16). `finetune.eval_command` and the public adapter use the joined adapter.
- Round 1 uses the phase 1 pool, Round 2 the phase 2 pool, and Round 3 the phase 3 pool of the difficulty curve (below), each from a new seed. Round 3 runs on the same rule as phase 3. Groups with a choice spread < 0.05 are removed after sampling.

**Difficulty curve (`halo_sport/difficulty.py`), for both Stage 2 paths**

GRPO learns only from groups with reward spread (Stage 0). The model gets better during Stage 2, so decisions that had spread at the start lose it. The difficulty curve keeps most groups in the useful zone across all phases.

- **Difficulty score.** The **decision gap** `g = (EV_best − EV_second) / (max EV − min EV)` of the answer key (§6.2). A small gap means two options are close, so the decision is hard. The gap is a property of the label, so the model cannot see it in the prompt.
- **Bands (DEFAULT):** easy `g ≥ 0.40`; medium `0.20 ≤ g < 0.40`; hard `g_min ≤ g < 0.20`.
- **Label-noise floor.** `g_min` is the larger of 0.08 and 3 × the Monte Carlo standard error of `EV_best − EV_second` over the 48 hidden-state samples (§6.2; with antithetic pairs, from the 24 pair means). Below it, the answer key itself is not sure which option is best, so the decision is noise, not a hard decision. Such decisions are not generated.
- **Same balance in every band.** Each band keeps 50% traps and 50% safe cases, the global option-count distribution, the 15% hidden-speed share, the 15% no-offside share, the 3 prompt layouts, and an optional in-split share of counterfactual intervention pairs (§6.2). Gate 1b runs per band. So difficulty never tells the model "pick the riskier option".
- **Phase mixes (DEFAULT):**

| Phase / round | Easy | Medium | Hard |
| --- | --: | --: | --: |
| 1 | 30% | 50% | 20% |
| 2 | 10% | 40% | 50% |
| 3 | 5% | 35% | 60% |

- **Phase 1 pool mix (DEFAULT).** About 50% plain rows, 35% stated-stakes twins, 15% physical and rule-toggle twins at their natural yield; the phase 1 band mix; half traps per band; pre-filter on the choice spread only (≥ 0.05). The pool shares no scene with the SFT data, and no development or held-out match.
- **Stated-stakes twins.** A twin of a scene whose options table adds the value if the option works and the cost if it fails, in generic column names (never a domain's own names), with the stakes line under the sport line. Costs stay ≥ 0. Tags and labels come from the engine; only `v` and `c` change.
- **Phase 2 pool (DEFAULT).** The scenes of the GRPO pool that no SFT set used (option B rows only: the corpus rows outside option B are the rows the learned-balance filter dropped for the Gate 1b shortcut), with new stated-stakes twins and physical and rule-toggle twins of these scenes. A twin that flips the engine's choice enters with its base scene. Band mix 20/50/30 (easy/medium/hard), half traps per band, pre-filter on the choice spread only (≥ 0.05, 8 answers of the start model at T 0.8).
- **Pools.** Each phase is one Hugging Face dataset config (`mrsladoje/halo-kscev-conflation-traps:phase1`, `:phase2`, `:phase3`), the pattern of Halo's curriculum stages (`agent-docs/training-methods/async-grpo/environments/tasks/code-contests/`). The trainer shuffles inside a phase.
- **Pool size.** Pool size = planned steps × prompts per step, so the trainer makes at most 2 passes over a pool. If the measured step time (Gate 1c) allows more steps, the pool grows; decisions do not repeat a third time.
- **Disjoint sets.** The SFT corpus and the phase 1, 2, and 3 pools share no decision. The near-duplicate check (§5.3, invariant 1) runs across all of them before each upload.
- **Pre-filter.** Before each phase, the generator makes 2× the needed candidates. The start-of-phase model (SFT for phase 1, the promoted adapter of the previous phase for phases 2 and 3) answers each 16 times on vLLM. Candidates with a choice spread < 0.05 are removed (the Stage 0 measure). The band mix is then refilled to the table above.
- **Band-ordering check (phase 1 pre-filter).** On the SFT model, mean raw `R` must fall from easy to medium to hard, each step outside its 95% bootstrap CI. If it does not, the decision gap does not predict difficulty for this model: re-cut the band limits at the terciles of the measured mean `R` per decision, or add perception load (hidden speeds, stale teammates) as a second axis. The check result is logged.
- **Too-hard and too-easy signals.** The environment appends one JSONL line per episode (decision ID, band, trap or safe, raw `R`, `R_choice`, `R_why`, `R_arith`, `R_audit`, valid or not, grade, chosen position, best-option position, `std(p̂)`, `std(P)`, tokens before `<decision>`, cut or not) outside the repository. Every 20 steps, `difficulty.py` computes the useful-group share and the mean raw `R` per band.
- **One spread measure: the choice spread.** The probe, the pre-filter, and the monitor all compute group spread as the standard deviation of `R_choice` (§6.3) over valid answers, with the threshold 0.05. The causal-tag, estimate, and arithmetic parts are left out, so small slips in tags, `p`, `v`, `c`, or `ev` cannot make a group look useful when all answers of a group pick the same option. They never use `grade = (R + 1) / 2`.
  - Useful-group share < 50% for 40 steps with a high mean `R` (the model solved the pool): stop at the next checkpoint and go to the next phase.
  - Hard-band useful-group share < 30% with a low mean `R` in phase 2 or 3 (the model cannot solve the pool): restart that phase from its last checkpoint with hard at 30% and medium at 60%.
  - Each switch is logged with its step and reason.
- **Learning rate schedule.** Phases 2 and 3 use `constant_with_warmup`, as Halo's curriculum stages 2 and 3 do.
- **No change to evaluation.** M1, M2, M3, and the development set keep their natural difficulty mix. M1 is also reported per band, as a diagnostic, not as a gate.

**Reward comparison (Tier 1, `configs/<model>_kscev_grpo_choice_only.yaml`)**

This comparison tests the claim of §1.1 directly: rewarding verifiable causal bottlenecks (`R_why`) and separate estimates of `P`, `V`, and `C` gives a better decision-maker than rewarding the choice alone.

- Two arms start from the same SFT checkpoint. Both train GRPO phase 1 on the same phase 1 pool, in the same order, with the same seed, steps, group size, and settings. Only the reward differs.
  - Full arm: `R` of §6.3 (including `R_why`, `R_p`, `R_vc`, `R_arith`, `R_audit`). This is the main run's phase 1, so it needs no extra GPU time.
  - Choice-only arm: `R = R_choice`, with the same `R = −1` for an invalid block (§6.3). The model still writes `obstacle`, `upside`, `downside`, `p`, `v`, `c`, `ev`, and the audit line, but no reward reads them.
- The pool pre-filter uses the choice spread (§6.4), which is the same for both arms, so one pool serves both.
- Both phase 1 checkpoints are scored in the final evaluation run on M1 (including its plain-question subset and causal faithfulness checks), M2, M3, and M4, with 3 seeds, paired on the same items. Neither is ever promoted, and neither changes the main run.
- Primary comparison: M1 skill, full arm against choice-only arm, paired bootstrap. Secondary: skill on the M1 plain-question subset (no system prompt), M1 causal faithfulness (perturbation sensitivity and trace-edit faithfulness), M2 Brier of `P`, M3 skill, and M4 ρ. The writeup reports all of them, also when the full arm loses.
- One training run per arm is the DEFAULT. Its confidence interval covers sampling noise, not training noise. A second training seed per arm runs from the buffer (§7.2) if the buffer is free after Round 2. The writeup states which case applies.
- Priority: the comparison runs before Tier 2 and before the robot soccer set (M8). If the schedule slips, M8 is dropped first.

**Tier 2 ablations**

- MoE model: attention-only LoRA vs. attention + routed-expert LoRA (for `Inkling-2-Mini`: `r=8` on `o_proj.linear`, `gate_up_proj`, `down_proj`, EP1).
- Dense model (`Ministral 3 8B`): LoRA rank 16 vs. 64 on the same targets.
- One matched-compute DPO run on Round 1 best/worst pairs.

### 6.5 Evaluation (`halo_sport/evaluate.py`)

- **`finetune.eval_command`:** `python halo_sport/evaluate.py --model <base_or_adapter> --seeds 42,43,44 --out_dir /tmp/halo_eval`. Stock image, no tokens, public downloads only, outputs outside the repository.
- **Engine:** `halo_sport/evaluate.py --engine vllm|hf`. Our own runs (baselines, Gate 2, per-round, and final evals) use the vLLM server for every model it serves. `finetune.eval_command` uses `--engine hf` (`model.generate`), because the verifier runs the stock image with no extra packages. A 100-item check confirms that both engines give the same scores within seed noise.
- **Own benchmark (M1, M2):** generated at eval time from the 6 held-out matches with a fixed unseen seed, plus the real-pass calibration set from the same matches. Scored once on the trained models, in the final evaluation run (§5.3, invariant 6).
- **Causal faithfulness evaluation (M1 diagnostic):** on 100 single-variable counterfactual pairs generated from the 6 held-out matches with the unseen M1 seed (half choice-flipping; covering blocker shift, closing-speed change, offside-line shift, and offside-rule toggle), evaluate the final model, the SFT-only checkpoint, the choice-only GRPO arm, and the base model (factored prompt) with two checks:
  - *(a) Input-perturbation sensitivity:* score each base scene and its perturbed twin independently. Report: (1) *bottleneck-update rate* — share of pairs where the written `obstacle` tag updates in the physically correct direction (agent ID change, `clear`/`rule_block` flip, or `Δdt` matching the engine's sign); (2) *probability-delta calibration* — Spearman/Pearson correlation and MAE between `Δp̂ = p̂_pert − p̂_base` and true `ΔP = P_pert − P_base`; (3) *choice-flip match rate* on choice-flipping pairs; and (4) *break-even crossing* — on choice-flipping pairs, the share where the model's choice flips exactly when its own `p̂_R` crosses its own `p_break`.
  - *(b) Trace-edit faithfulness (inspired by CSR / CRoS):* on each valid `<decision>` trace produced on the base scene, replace the target option's causal tag(s) (`obstacle`, `upside`, or `downside`) with the counterfactual tag(s) (e.g., `O4:-0.3s` → `clear`, `clear` → `rule_block`, or `loss` → `exposed:3`), prefill through the edited tag, and resume generation for `p v c ev`, the audit line, and `choice`. Separately, edit the audit line's `p_break` or `verdict` and resume for `choice`. Report: (1) *numeric responsiveness* — share of edits where downstream `p̂` (`obstacle` edits), `v̂` (`upside` edits), or `ĉ` (`downside` edits) shifts in the physically correct direction; (2) *causal choice-flip rate* — on edits that make another option strictly dominate in EV, share of generations whose `choice` flips accordingly; and (3) *audit responsiveness* — share of audit edits whose `choice` follows the edited verdict.
- **Layout-invariance check (M1 diagnostic):** score 200 M1 decisions across the two alternate prompt layouts (§6.2) alongside the 200 plain-words decisions, confirming that skill does not depend on fixed column positions.
- **Non-LLM tabular specialist baseline (§5.2 item 12, §6.6):** fit the three `HistGradientBoostingRegressor` models (`P`, `V`, `C`) on the calibration/training-match scene and option features (never on development or held-out matches) and report M1 skill, top-1, `P` Brier, and `V`/`C` MAE, plus M2 real-pass `P` Brier/AUC and `V` AUC alongside the LLM rows to contrast narrow in-domain regression against cross-sport and non-sport transfer (M5, M8, M10), rule switching, plain-prose answers, causal faithfulness, and belief repair (M4).
- **Development set (promotion only):** 500 decisions (DEFAULT) generated from the 3 development matches with a separate development seed, in the M1 format (including hidden-speed, no-offside, and alternate-layout slices for Gate 2 checks), and every real pass in those matches (about 2,500, ESTIMATE) in the M2 format. Gate 2, Gate 3, and every per-round eval use only this set. Frontier models never run on it.
- **SportD (M3, M4):** downloaded at eval time, never stored in the repository. Each decision is converted to our prompt layout (§6.2): positions of visible players from `player_map.csv`, every speed shown as `?`, options = pass to each visible teammate (`ground` up to 25 m, `lofted:long ball` beyond, DEFAULT) or `goal`. Scored with SportD's own options table and skill formula. The standalone belief prompt is run without our system prompt.
- **Text-SportD conflation pilot (before full training):** before SFT and GRPO begin, run a fast 30–50 item stratified pilot (DEFAULT 40: 20 men's + 20 women's drawn inside the fixed 200-item SportD frontier subset for M3/M4, plus 40 items drawn inside the fixed 200-item M1 frontier subset) with the base model and both frontier models. Because published SportD conflation (ρ = +0.30 to +0.52) was measured on image inputs, this pilot verifies that probability–value conflation reproduces in our text-coordinate layout before committing full training compute; drawing items inside the 200-item subsets lets the calls count toward the frozen baselines. Any image-vs-text gap in ρ is logged and reported explicitly.
- **Basketball set (M5, `halo_sport/basketball.py`):** 200 decisions, half traps, labeled by the same engine. CPU only, about 1 day of work.
  - States: NBA SportVU tracking, 2015–16 season, public on GitHub (license ASSUMPTION, checked first). Fallback: positions sampled from common half-court sets. Court 28 × 15 m, 5 v 5, no perception model (all 9 other players exact).
  - Options: a pass to each teammate (`chest`, `bounce`, or `lob`, new thrown-ball types in `kscev.py` with launch values from published pass speeds) or `shot`.
  - `P` of a pass: the engine's interception and reach-time code. `P` of a shot: published NBA make rate by zone, lowered by the closest defender's distance (ASSUMPTION values).
  - `V`: the expected points of the receiver's best shot at the arrival point (make rate × 2 or 3). `C`: the opponent's expected transition points after a steal (start value 1.1, ASSUMPTION).
  - Units: these `V` and `C` are in points, not in the football unit (goals per 100 possessions), and the prompt states no unit. So M5 grades the chosen option (skill, top-1), `P` (Brier), and `R_audit` consistency, whose break-even ratio has no unit. It never grades the model's `V` and `C` against these labels.
  - Off-ball movement: a basketball intent model with the code of §6.1, trained on SportVU possessions that give no M5 state, if the license check passes. Otherwise, calibrated physics (§6.1) with DEFAULT constants. The writeup names the method.
  - Prompt: the football layout with `Sport: basketball (no offside)` and court dimensions. Zero basketball rows in training.
- **Robot soccer set (M8, `halo_sport/robocup.py`):** 200 decisions, half traps, labeled by the same engine. CPU only, about half a day of work. The model, its weights, and the system prompt are unchanged; only the sport line and the scene differ.
  - League (ASSUMPTION, checked first): small wheeled robots about 18 cm wide that move in all directions; Division A is 11 v 11 on a 12 × 9 m field, Division B is 6 v 6 on 9 × 6 m; an orange golf ball, kicked at most 6.5 m/s by rule; overhead cameras give exact positions of every robot and the ball at about 60 fps. Whether the league uses an offside rule is checked in the rulebook; the engine and the sport line follow it.
  - States: frames from the public official match logs where a robot holds the ball. Positions are exact, so no perception model. The log parser is the main risk.
  - Options: a pass to each teammate (`ground`, or `chip` where the league allows chip kicks) or `shot`.
  - Defense areas: only the defending goalkeeper may touch the ball inside its own defense area. The generator offers no pass whose aim point lies inside either defense area, and the engine never lets a non-goalkeeper defender intercept there.
  - Labels: the football engine with robot constants: field size, kick-speed limit, golf-ball rolling friction, and robot top speed, acceleration, and reaction delay measured from the logs. `V` and `C` use an xT grid fitted on the same logs (DEFAULT), or the football grid scaled to the field if the logs are too few.
  - Off-ball movement: a robot intent model with the code of §6.1, trained on log frames that give no M8 state. If the logs are too few, calibrated physics (§6.1) fitted on the logs. The writeup names the method.
  - Real outcomes: the logs show which pass the robot played and whether a teammate received it. These give the `P` check (Brier, AUC) and the planner comparison in M8.
- **Non-sport set (M10, `halo_sport/nonsport.py`):** zero non-sport training rows; same system prompt, same `<decision>` format, and the first line names the domain and its rules. CPU only.
  - *(a) Poker pot odds, 200 decisions (DEFAULT).* Texas Hold'em, heads-up, all-in: the opponent has moved all-in and the opponent's cards are shown, so no opponent model is needed. The prompt shows both hands, the board (flop or turn), the pot before the bet, and the bet; it never shows a chance. Options: `fold` (`P = 1`, `V = 0`, `C = 0`, `EV = 0`) and `call` (`P` = exact chance to win by enumerating every remaining board card, `V` = pot before the bet + the bet, `C` = the call); a 3–4 option variant (DEFAULT 25%) offers several shown all-in spots, of which the player may call one or fold all. A pure-Python 7-card hand evaluator labels every runout (no new dependency), with unit tests on hand-checked cases; spots with any chance of a split pot are excluded, so every outcome is win or lose. Half the decisions are traps (call is best, although fold is the option that always works); in the other half fold is best. Grading: choice skill and top-1, Brier of `P`, `R_audit` consistency and `p_break` against the true break-even chance, and ρ(`p̂`, `êv`). Tags are parsed for validity but not graded. A 20-item base-model check runs first; if base accuracy is near the ceiling (poker text is common in pretraining), the set moves to exact variants that need card counting without memorized tables (dead cards, short deck), and the writeup states the pretraining exposure.
  - *(b) Drone hazard routing (M10b): retired before unblinding; never scored (analysis plan, Amendment 1, A8).*
- **Transfer ladder:** the rungs differ only in the source of `p` (stated, computable, own knowledge). One instrument on every rung: change only the stakes and read where the choice flips. Every model decides on identical inputs (shared candidates in R3, shared prefixes in the faithfulness probe). Readout: the last `choice` line. Two prompt modes per trained model: Mode A (`decision`, cap 1,024) and Mode C (`think_then_decision`: prose reasoning, then the `<decision>` block, cap 2,048). Design note: `halo_sport/docs/phase4/eval_ladder_design.md`.
- **Transfer labels and training data.** The basketball and robot intent models and the non-sport labelers are part of the labeler only. The LLM never trains on their data or on any row from these domains, so the zero-row transfer claim stays the same.
- **Prompting baselines (§5.2 items 9–11):** the evidence that prompting cannot do what post-training does.
  - Few-shot set: 8 decisions (DEFAULT) from the training generator (calibration matches only), stratified by difficulty band, half traps, in random option order. Each example shows the full target answer: the engine's `P`, `V`, `C` per option and the chosen option. One example is about 1,000 tokens, so the prompt is about 9,000 tokens. One fixed set serves every model. For M3 and M4, the set uses hidden-speed rows (§6.2), so it matches the SportD layout.
  - Searched prompt: GEPA (reflective prompt evolution, through DSPy), run in a separate environment outside the repository, so no package changes. It starts from the factored prompt and may add instructions and examples. Metric: skill. Base model: search set 200 training decisions, selection set 100 other training decisions, budget 1,500 metric calls (DEFAULT). Each frontier model: search set 50, selection set 30, budget 300 metric calls (DEFAULT), so one full selection score costs 30 calls and the search can score about 6 to 8 candidate prompts. The reflection model is Claude Opus 5.5.
  - Frontier route: Claude Opus 5.5 and GPT 6.2 Sol run as plain model calls through the project lead's Claude and ChatGPT subscriptions: our system prompt and the decision prompt only, no tools, no agent loop, the same route for all 5 prompts. Before the run, one test call per model confirms that nothing else is sent. The writeup publishes the exact commands, settings, and model versions.
  - Frontier subsets: fixed stratified subsets, drawn once with a fixed seed and committed with the baseline prompts. M1: 200 decisions, stratified by difficulty band and trap. M3 and M4: the same 200 SportD decisions, stratified by men's and women's sets. M2: 200 real passes, stratified by completion. No frontier runs on M5 and M8; their baselines are the simple rules and the base model.
  - Frontier prompt plan, per model, 1 sample per item: all 5 prompts on M1 and M3 (2,000 calls); the best prompt (the better of few-shot and searched on M1) on M2 (200); the plain belief prompt and the best preamble on M4 (400). Total 2,600 calls per model, plus 300 prompt-search calls and the 100-call pilot: about 3,000 per model and 6,000 for both.
  - Base model: every prompt on the full M1 and M3 sets with 3 seeds, for the paired final comparisons; on M2 it runs the factored prompt on every held-out pass with 3 seeds (the M2 target comparison, §5.1) and the few-shot and searched prompts on the 200-pass frontier subset; on M4 it runs the plain belief prompt on all 1,421 SportD decisions and the few-shot and searched preambles on the 200-decision frontier subset; on M5 and M8 every prompt on all 200 decisions; and on the development set every prompt on the development decisions and the factored prompt on the development passes, with 3 seeds, because the promotion rule (§5.3) needs them. The comparison with the trained model is paired on the same items.
  - M4 with a prompting baseline: the SportD standalone belief question stays word for word. The few-shot examples or the searched instructions come before it as a preamble, as in M3; nothing else changes. The plain belief prompt without a preamble is the standard M4 row, as published.
  - Pilot quota check: before the full frontier run, a 20-item pilot per model and prompt (100 calls per model) measures tokens and the share of the weekly subscription limit it uses. The full plan runs only if it fits the weekly limit with room left; otherwise the M1 and M3 subsets shrink to 150 first.
  - Cost per 1,000 decisions: GPU hours × the `hf jobs hardware` price for open models; list API price for the measured tokens, with prompt caching, for frontier models, also when a subscription paid for them.
  - Prompting-ceiling figure: the x-axis shows prompt effort (neutral, risk-steered, factored, few-shot, searched); the y-axis shows M1 skill with its 95% CI. One line per frontier model and one for base; the final model and the SFT-only checkpoint are horizontal bands. Two more panels show M3 skill and M4 ρ the same way.
- **Blind expert comparison (M9):** after the adapter is frozen, a method like the blind expert study of TacticAI (DeepMind with Liverpool FC, 2024).
  - Frames: real-pass frames from the 6 held-out matches (the M2 set), never in the Gate 1a expert test set. Each prompt holds the played pass as one option.
  - The final model answers every frame. Frames where it chooses the played pass are counted, and that share is reported. From the other frames, 40 are drawn at random.
  - The tool draws the scene with two options marked "A" and "B" in random order: the model's choice and the played pass. Both options use the same arrow style, color, and label format, and the same ball-type text. Both aim points are rounded to the same 0.5 m grid, so the precision of a point does not show its source. Each rater picks the better option, or "equal", alone and without talk. Then both raters agree on a consensus judgment.
  - Report: the share of non-tie consensus judgments that prefer the model, with a 95% bootstrap CI and an exact sign test, and the inter-rater agreement (Gwet's AC1). Rater 2's own judgments are reported separately with the same statistics: Rater 1 built the engine and the model, so Rater 2 gives the fully independent judgment. The engine never labels this comparison, so it is an outside check on the claim that the model beats real players.
- **MMLU, IFEval, GSM8K, and leakage (M6):** 500 stratified MMLU questions, all 541 IFEval prompts with the official checker, 250 GSM8K questions, 3 seeds; format-leakage check scans 200 general prompts and 50 plain football questions (without the system prompt) for `<decision>` blocks, structured causal-tag syntax (`obstacle`/`upside`/`downside`), or the `audit` line. These are public third-party benchmarks. If the stock image lacks a package one of them needs, that benchmark runs in our own eval jobs only, and the writeup says so.
- **`run.command`:** a short stock-Halo run using only scripts and config keys that exist at `base_commit`: `python scripts/training/sft.py <chosen model's stock SFT example, e.g. examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml> --dataset=mrsladoje/halo-kscev-conflation-traps --output_dir=/tmp/halo_run_check --overwrite_output_dir=true --max_steps=2 --report_to=none`. It writes outside the repository tree, supports repeated runs, and is timed from a clean clone on both sides before the final push.

### 6.6 Error analysis (`halo_sport/error_analysis.py`)

The engine makes every training label. One engine or data bug teaches the model a wrong rule in thousands of rows. Error analysis finds such bugs with cheap signals and sends only the flagged rows to a person. Every detector runs on the CPU, except one forward pass after SFT.

**Detectors**

| Detector | When | Signal | Flags per run (DEFAULT) |
| --- | --- | --- | --- |
| Random sample | Generator, before SFT; again after the engine freeze | Uniform random rows of the SFT corpus. The first sample is the control for detector precision. The second sample is fresh, drawn after the last fix, and only the agent triages it | 100 rows each |
| Residual probe | Generator, before SFT | Two gradient-boosted tree models (scikit-learn `HistGradientBoostingRegressor`, already in Halo's `uv.lock`, so no package change) predict the engine's `P` and `V` of each option from surface features: pass distance, angle, forward distance, ball type, xT at the aim point, the nearest defender's distance to the ball path, and defenders within 5 m of the aim point. 5-fold, grouped by match. A large out-of-fold error marks an option that the engine labels far from what its surface suggests. Extended with a third `HistGradientBoostingRegressor` for `C` (fitted on calibration/training matches only), the same feature pipeline also serves as the frozen non-LLM tabular specialist baseline on M1 and M2 (§5.1–§5.2, §6.5) | 50 options with the largest error |
| External check | Generator, before SFT | SkillCorner xPass, xThreat, and EPV (§6.2) | 50 options |
| Learned shortcut check | Generator, Gate 1b | A gradient-boosted classifier sees only option features that need no reading of the players: distance, angle, forward distance, ball type, target kind (teammate, space, goal), xT at the aim point, and list position. It scores each option, and its top score is its pick. 5-fold, grouped by match. It generalizes the 5 simple rules: it finds a lazy rule that nobody wrote down | Gate 1b criterion (§8). On failure, its 50 most confident correct picks show the shortcut |
| SFT top-loss | After SFT, Gate 2 | One forward pass of the SFT model over the SFT corpus. Per row, the mean token loss on the causal tags (`obstacle`, `upside`, `downside`), the `p`, `v`, and `c` values, and the audit line only. Each row is seen once in SFT, and rows seen late have a lower loss, so the loss is ranked inside each tenth of the training order. A row whose causal tags or numbers the model cannot predict from the prompt has a bad label or a fact the prompt does not show | 50 rows |
| Movement residual | Gate 1a, before SFT | The calibration scenes whose predicted arrival shape (§6.1) lies farthest from the real arrival frame, by mean displacement error of the players near the ball | 30 scenes |
| Realism discriminator | Gate 1a, before SFT | The predicted arrival frames that the real-vs-predicted classifier (§6.1) most confidently marks as predicted | 20 frames |
| Confident disagreement | End of each GRPO phase | Decisions where at least 14 of 16 valid answers (DEFAULT) choose the same option, that option is not the engine's best, and the gap is sure (`g ≥ 2 · g_min`, §6.4). The promoted checkpoint answers each such decision 16 more times. A decision stays flagged only if the same disagreement holds again, so the reward did not teach it in a full phase. If the model's option is the best in at least 12 of the 48 hidden-state samples (§6.2), the case is a perception close call, not a bug | 30 decisions with the largest gap |

The training-side detectors also exist in §6.3: the engine vs. reality monitor and the expert-disagreement monitor. Their flags go to the same queue.

**Review queue**

- All flags go to one queue in the Gate 1a review tool, each with its detector tag and score. The tool draws the scene on a pitch with the options, speed arrows, and uncertainty circles.
- **Triage by the agent first.** Data faults need no expert: flipped axes, wrong team labels, speed spikes (over 12 m/s, DEFAULT), offside line errors, NaN, degenerate options (aim point off the pitch, two options with the same aim point and ball type). The agent checks each flag against the raw tracking frame and fixes data faults directly.
- **Expert rounds.** Flags that need football judgment go to the raters, at most 20 scenes per round (DEFAULT), in three rounds: after the generator, after SFT, and after GRPO Round 1. This is about 20 minutes per round. Each scene uses the Gate 1a flow: a blind pick with "sure" or "not sure" first, then the reveal of the engine's answer. The expert test set (Gate 1a) is never in the queue.
- **Fix rule.** Each confirmed bug gets a unit test that fails before the fix, a fix in `kscev.py` or the generator, and regenerated affected rows. Fixes from a GRPO round enter the pool of the next phase; the running phase continues, unless the bug touches more than 5% of its pool rows (DEFAULT), when the engine vs. reality action (§6.3) applies.
- **Engine version.** Every label file and every eval log records the git hash of `kscev.py` and of `movement.py`, and the hashes of `movement_weights.npz` and the fitted constants file. Every model answer (base, prompting baselines, frontier, and checkpoints) is archived. An engine fix after the baselines are frozen rescores all archived answers on the new labels on the CPU. No new model calls are needed, and the frozen prompts and subsets do not change. A checkpoint promoted on the old labels is checked again against Gate 3 on the new labels; if it fails, the last checkpoint that passes is the promoted one.
- **Engine freeze.** `kscev.py`, `movement.py`, the movement weights, the fitted constants, and the generator freeze after expert review round 3 (Dec 8). A bug found after the freeze is not fixed: it goes to the writeup as a limitation, with the share of M1 decisions whose best option it changes. The writeup states the engine hash behind every number.

**Bug ledger and detector precision**

- `halo_sport/docs/bug_ledger.md` holds one row per confirmed bug: detector, row ID, cause, fix commit, unit test, rows regenerated.
- **Detector precision:** for each detector, confirmed bugs divided by reviewed flags, with a Wilson 95% CI. The random sample gives the base rate. A detector is useful when its precision is above the base rate.
- **Label fault rate:** the fresh second sample estimates the share of rows with a fault after all fixes, with a 95% upper bound (zero faults in 100 rows gives at most 3%). The first sample cannot give this number, because its faults were fixed.
- The writeup shows the ledger table and the precision of each detector against the random base rate. This is a measured result on how to find label errors in a physics environment, not a claim of clean data.

**Slice report (eval, CPU only)**

- M1 errors split by difficulty band, trap or safe-best, hidden speeds, prompt layout, rule variant (`offside applies` vs. `no offside` on counterfactual/dev checks), counterfactual intervention type, camera or full-pitch view, option count, pitch third, and the best option's ball type.
- Each slice: skill with its 95% bootstrap CI for the final model, the SFT model, base with the factored prompt, and the best frontier prompt.
- A confusion table of the chosen ball type against the best option's ball type.
- The writeup shows the three weakest slices as "where the model still fails", with one drawn scene each.

### 6.7 Submission

- Manifest `competition/submission.yaml` filled for sections 1, 2, 3, 5, 6 (only partners really used), and 7, with exactly the template's keys and types.
- `competition/SUBMISSION.md`: one page, the same numbers as the manifest.
- Public: fork `mrsladoje/halo` with `final_review: true`; adapter `mrsladoje/<model>-kscev-lora`; dataset `mrsladoje/halo-kscev-conflation-traps`; Hugging Face Space writeup that opens with the prompting-ceiling figure (§6.5) and the primary-metric table, then 5–10 static pitch plots, paired result tables with cost per 1,000 decisions, `Team lead: @mrsladoje`, and "Platforms used"; X post in `finetune.post`.
- Agent trajectories scanned with `trufflehog`, redacted, compressed, and linked from Hugging Face if over 10 MB.
- Publishing steps run only on the project lead's word.

---

## 7. Budget and schedule

### 7.1 Credits

| Platform | Amount | Use |
| --- | --- | --- |
| Hugging Face Jobs | `$150` | All Tier 1 GPU work |
| Claude and ChatGPT subscriptions (project lead) | Included, no extra money | All frontier baselines and the frontier prompt search (§6.5) |
| White Circle | `$500` | Optional policy check (§6.3) |
| Modal / Baseten | `$200` each, pending | Tier 2 only, if activated |
| Top-up by the project lead | €100–300 or more, on request | On-policy GRPO GPUs, extra GRPO rounds, Tier 2, retries |

### 7.2 GPU ledger (planning caps)

Prices come from `hf jobs hardware`. Environmental GRPO uses 3× H200, so its GRPO lines cost about 3× the GPU-hours below; the top-up (§7.1) covers this. Eval hours assume vLLM sampling (§6.5). Every line is recalculated from two measured values: decode speed `T_gen` (tokens/s) and GRPO step time `t_step` (s/step).

- Sampling hours = completions × mean output tokens / (3600 × `T_gen`), capped at 3.0 h per round (using the 360-token completion cap with causal tags and the audit line, §6.3).
- GRPO hours = steps × `t_step` / 3600.
- Eval hours = eval calls × mean eval tokens / (3600 × `T_gen`).
- The movement model and the contact fit (§6.1) train on the project lead's M3 Max. They use none of these hours.

| Work | Hardware | Cap |
| --- | --- | --- |
| Model probe: 4–5 candidates × 150 decisions × 16 answers | 1× H200 | 2.0 h |
| Speed benchmark + 10-step SFT, merge and vLLM log-prob parity, and 10-step environmental GRPO smoke tests on placeholder rows, for the 2 MoE candidates (Gemma 4 26B-A4B, Qwen3.6-35B-A3B; GRPO uses a server job and a trainer job) | 1× H200 per job | 4.5 h |
| Frozen GPU baselines, including base few-shot and the base prompt search | 1× H200 | 5.0 h |
| SFT (24,000 football rows, 1 epoch) + Gate 2 + SFT top-loss pass (§6.6, about 0.3 h) | 1× H200 | 3.5 h |
| Difficulty pre-filter: 3 phases × ~2× pool × 16 answers on vLLM | 1× H200 | 1.5 h |
| GRPO Round 1 + eval | 1× H200 | 5.5 h |
| GRPO Round 2 + eval | 1× H200 | 5.5 h |
| GRPO Round 3 + eval (when phase 2 is promoted) | 1× H200 | 5.5 h |
| Reward comparison: choice-only GRPO phase 1 (§6.4) | 1× H200 | 5.5 h |
| Final 3-seed eval + clean-clone checks | 1× H200 | 4.5 h |
| Buffer (Tier 1 retries first, then Tier 2) | 1× H200 | 4.5 h |
| **Total** | | **44.0 h**; the part over `$150` comes from the top-up (§7.1) |

### 7.3 Schedule

| Date | Work |
| --- | --- |
| **Dec 5** | PRD. `hf jobs hardware`. Ball flight and player kinematics in `kscev.py`, with unit tests. Download the 27 tracking matches (IDSSE 7, SkillCorner 20) and the SportD women's set; measure SportD women's option counts and all simple rules on both sets. |
| **Dec 6** | Calibrate on the 18 calibration matches; Gate 1a on the 3 development matches. Movement model, event trees, contact fit, lookahead value, and their checks (§6.1), built in 4 parallel sessions: (A) the movement model, its training, and its integration into `V` and `C`, then the lookahead; (B) contact detection on the ball tracks, the contact fit, the deflection tables, the event trees, the loose-ball race, and the keeper state machine; (C) the oracle test, kick times from the ball track, and the per-branch costs; (D) the validation harness. Training labels only after these checks. Perception model and generator (including causal tags, counterfactual pairs, no-offside rule toggles, and 3 prompt layouts); Gate 1b balance and learned shortcut checks; leakage check; error analysis detectors (and non-LLM specialist baseline) before SFT and expert review round 1 (§6.6). Model probe and model choice at G = 16 (Gate 1d), plus the 30–50 item text-SportD conflation pilot on base + frontier models before full training (§6.5). Gate 1c speed and smoke tests on GPU on the chosen model. Frozen baselines (GPU and frontier subscriptions). |
| **Dec 7** | SFT warm-start and Gate 2. SFT top-loss pass and expert review round 2 (§6.6). Prompt search, frontier pilot quota check, and few-shot runs for the prompting baselines; commit all baseline prompts and subsets before GRPO Round 1. Phase 1 pre-filter. GRPO Round 1 sampling and update. Choice-only arm (§6.4) as a parallel job on the same phase 1 pool. |
| **Dec 8** | GRPO Round 1 development-set eval. Confident-disagreement check at the end of each phase; expert review round 3 after Round 1, then the engine freeze and the fresh random sample (§6.6). GRPO Round 2 and its development-set eval. GRPO Round 3 overnight when Round 2 is promoted. Basketball and robot soccer sets, with their intent models, on CPU while GRPO runs. Tier 2 only with spare budget. |
| **Dec 9** | Round 3 development-set eval and promotion by noon. Freeze the adapter. Final 3-seed eval: the only run that scores M1–M5, M8, M9, and M10 (§5.3, invariant 6). Slice report and bug-ledger precision table (§6.6). Blind expert comparison (M9, about 30 minutes for the two raters). Clean-clone check of `run.command` and `eval_command`. |
| **Dec 10** | Space writeup, public dataset and adapter, X post, manifest and `SUBMISSION.md`, `ruff` and convention tests. Final push by 5:00 PM CET. |

---

## 8. Gates

| Gate | When | Pass criterion | On failure |
| --- | --- | --- | --- |
| **Gate 0 — Setup** | Done | Acknowledgment and `track: ft-inkling` pushed (MEASURED). SportD men's option counts and "always shoot" measured (MEASURED). `run.command` rule resolved from the manifest text (§2.3). | — |
| **Gate 1a — Physics** | Dec 6 | Engine `P` beats logistic `xPass` on AUC and Brier over every pass in the 3 development matches. Ball-flight constants reproduce real pass travel times on the IDSSE ball tracks. Expert review Parts A and B are done on the 30 bug-hunt and 30 test scenes (plus 8 repeats), and every "sure" bug-hunt disagreement is checked. The movement and event-tree checks (§6.1) are decided: oracle test for `V` and `C`; final displacement error at 1–3 s ≥ 40% below constant velocity and ≥ 20% below calibrated physics; 2-σ coverage 86% ± 4 points; causality test and anticipation probe pass; counterfactual review within 0.5 points; realism classifier AUC ≤ 0.65; event shares inside the measured 95% CIs; `V` recovers ≥ 50% of the oracle's AUC gain; common random numbers cut the Monte Carlo error by ≥ 30%; `P` and lookahead decided; 8-option evaluation ≤ 20 ms; shot-best share ≤ 40% overall, ≤ 20% beyond 30 m, decreasing with distance, and the always-shoot cheat test passes. | Refit constants on the calibration matches only. Never tune on the development or held-out matches. For a failed movement or event-tree check, take its fallback (§6.1). |
| **Gate 1b — Balance** | Dec 6 | All 5 simple rules and both position rules within ±0.05 of average-option skill and ≤ 25% top-1 on the training set and inside each difficulty band (§6.4). The learned shortcut check (§6.6) stays at most 0.10 skill (DEFAULT) above average-option skill on its held-out folds, on the training set and inside each band; the band is wider than the rules' ±0.05, because a learned model combines features. Leakage check finds 0 cross-split duplicates (with mirror and counterfactual pairs kept in-split). `test_no_hidden_fact_leakage` passes across all 3 prompt layouts, both rule variants, and all target causal tags and audit fields (`obstacle`, `upside`, `downside`, `audit`). The hack test (§6.3, including unlisted blocker ID, random causal-tag, and wrong-audit cheats) passes. | Re-sample options until the balance check passes. For a shortcut-check failure, re-sample against the shortcut that its 50 most confident correct picks show. For a hack-test or leakage failure, fix the generator, parser, or reward scale, and run the test again. |
| **Gate 1d — Model probe** | Dec 6, before Gate 1c | One candidate reaches a useful-group share of ≥ 85% at G = 16, with a valid-format rate ≥ 50% before SFT (DEFAULT). Model and track are set in the manifest and configs. The 30–50 item text-SportD conflation pilot (§6.5) completes on base + frontier models before full training and logs the measured text-layout ρ on M3/M4 and M1. | Tune option count and trap margin, then probe again. If no candidate passes, take the highest useful-group share and rely on SFT to fix the format. If text-layout conflation differs from published image values, log the gap explicitly before training. |
| **Gate 1c — Speed** | Dec 6 | `T_gen` and `t_step` measured; 10-step SFT and GRPO smoke tests run; for on-policy models, the topology check (§6.4) passes, a 10-step environmental GRPO run with `kscev_decision` completes, and its episode grades equal `(R + 1) / 2` from `reward.py` on the same completions; the 10-step SFT adapter merges into the base, the merged model loads in vLLM, and on 20 prompts its trainer-vs-vLLM log-prob gap is at most the base model's own gap + 0.05 nats per token (DEFAULT; the base gap alone is 0.31–0.47 nats on Gemma 4 per Halo's docs); p99 prompt length across all 3 layouts ≤ `max_prompt_length` and p99 target length ≤ 360 tokens; §7.2 recalculated. | Reduce prompts per round to keep sampling ≤ 3.0 h. |
| **Gate 2 — SFT** | Dec 7 | > 95% valid format under the system prompt; `R_arith` ≥ 0.85; `R_why` ≥ 0.70 (DEFAULT); `R_audit` ≥ 0.80 (DEFAULT); 0% leakage (`<decision>` and causal-tag syntax on general and plain football prompts), \|ΔMMLU\| ≤ 1.5, and \|ΔIFEval\| ≤ 2 without it; on the development decisions, the ρ between `p` and `ev` lower than base's and within 0.15 of the engine's, and skill above base on all rows and on the hidden-speed, no-offside, and alternate-layout slices. | If `R_arith` < 0.85, enable two-line visible-fact template rationales (cap 424 tokens) and rerun SFT before GRPO. If `R_audit` < 0.80, replace the numeric `p_break` with a coarse `need=low|mid|high` (`p*` < 0.25, 0.25–0.55, > 0.55) in the SFT targets and the reward, and rerun SFT before GRPO; `R_arith` is unchanged. For other failures, review the 50 SFT top-loss rows (§6.6), fix the data mix, and rerun SFT before GRPO. |
| **Gate 3 — Promotion** | After each GRPO round or phase | Invariant 2 (§5.3) on the labels of the current engine version, and no reward-hacking alarm (§6.3) open for the checkpoint. | Keep the previous checkpoint. |

---

## 9. Risks

| Risk | Mechanism | Mitigation |
| --- | --- | --- |
| Train/test format gap on SportD | SportD has one frozen frame, visible players only, no speeds | 15% hidden-speed rows; SportD converted to our layout; option counts matched to SportD; Gate 2 checks the hidden-speed development rows before GRPO |
| Shortcut learning | The model learns "pick riskiest", "go forward", "shoot", or "pick option 1" | Balanced traps; random option order; 5-rule and position-rule check and the learned shortcut check, which finds lazy rules nobody wrote down (Gate 1b, §6.6); `R_vc` supervises `V` and `C` directly |
| Reward hacking | GRPO raises `R` without skill: parser gaps, hedged `p`, growing free text, or engine errors the model learns to use | Strict parser; hack test (Gate 1b); training monitors with stop rules, including the real-pass monitor set (§6.3); Gate 3 needs no open alarm |
| Shots undervalued | A failed shot that gives a corner or a rebound for us counts as a pure loss, so the model learns to pass instead | Shot event tree with contact physics, a loose-ball race, and the keeper state machine; corners and rebounds lower the shot `C` (floored at 0); the measured outcome shares are checks (§6.1) |
| Defence shape wrong after the kick | A frozen frame or straight runs give a defence that recovers better or worse than real defences; xT is an average and does not see this defence | Learned intents executed by measured kinematics; normalized `DefendersBeaten` term in `V`, capped below a goal; oracle test, movement accuracy, realism classifier, and ghost test (§6.1); `V` checked against SkillCorner EPV (§6.2) |
| Blurry average shapes | A regression model predicts the mean of possible futures, which no real team plays | Joint scene modes, spreads, one sampled future per hidden-state sample; realism classifier and ghost test (§6.1) |
| Anticipation leak | A movement model that sees the future ball path learns that players "know" where a played pass goes, and applies it to unplayed passes | Causal reveal with `τ_obs`; causality unit test; anticipation probe; blind counterfactual review (§6.1) |
| `P` and `V` disagree about one player | `P` lets a defender chase; the scene for `V` keeps him in shape | Contest players follow the chase path in both (§6.1); `P` itself chosen on the development passes |
| Partial visibility in the 2019/20 release | About 14 of 22 players visible; slots from a partial team; a defender who covers an invisible runner looks irrational | Per-player slots, complete windows near the ball, pretraining only, kept only if it helps (§6.2) |
| Event sync error | IDSSE events vs. tracking: −0.37 ± 1.82 s | Kicks and contacts from the ball track; events only as labels within ±2 s (§6.1) |
| Few contact events | 171 IDSSE shots in total | Three tracking sources plus the Wyscout landing-zone layer; DEFAULTs stated when data is too thin (§6.1) |
| Label noise from sampled futures | Sampled futures add variance to `V` and `C`, so `g_min` rises and the yield falls | Common random numbers across options; 48 hidden-state samples in antithetic pairs, sized by the label-noise target (§6.2) |
| A learned part inside the labeler | Judges read the labels as less exact | Physics executes every movement; only intents are learned, drawn in the review tool, and checked against real frames; the weights, the model card, and every check are published |
| Movement model overfits | About 27 matches of tracking | Small model, mirror augmentation, early stopping on whole inner-validation matches |
| Engine speed | Movement queries, deflections, and races add work per option | Encoder once per scene, deflection tables, a fixed cut order (§6.1) |
| Frontier baseline quota | Highest-reasoning calls use up the weekly subscription limits | 200-item subsets, 1 sample per item, no frontier runs on M5, M8, and M10, 8 examples; a pilot measures the quota share before the full run, and the subsets shrink to 150 first |
| Weak prompting baselines | A judge says the frontier models lost only because they got weak prompts | Few-shot engine examples, a searched prompt, and the highest reasoning setting (§5.2); the prompting claim is also shown on M2, M3, and M4, which the engine does not label |
| Circular own benchmark | The engine makes both training labels and M1 labels | M2 uses real outcomes; M3 uses SportD's independent VAEP values; the final report needs all three, and promotion uses the development set only (§5.3) |
| Broadcast tracking noise | SkillCorner positions come from video; off-camera players are extrapolated | Kinematics fitted on optical IDSSE only; decision moments need detected players near the ball (§6.2) |
| Silent label bug | One engine or data bug labels thousands of rows wrong, and the model learns it | Error analysis loop (§6.6): eight detectors, agent triage, expert rounds, a unit test per fix, rescoring of archived answers; detector precision and the label fault rate are reported |
| Physics constants wrong | Drag, spin, bounce, or reach-time values do not match real football | Fit on the calibration matches, check on the development matches (Gate 1a), report once on the held-out matches (M2) |
| Missing head direction | View direction is inferred from motion | Stated as an assumption; perception radii are DEFAULTS and are tested for effect in Gate 2 |
| Model outside the learning zone | The base model is too strong or too weak on the decisions, so GRPO groups have no reward spread | Model probe (Gate 1d) on useful-group share; data difficulty as a second control |
| Pool goes stale during GRPO | The model improves, so groups lose spread and the useful batch shrinks | Difficulty curve (§6.4): banded pools, pre-filter per phase, per-band monitor with logged switches |
| Hard band is label noise | Near-tie decisions where the answer key itself is unsure | Label-noise floor `g_min` from the 48-sample Monte Carlo error (§6.4) |
| Custom environment fails | The one-turn `kscev_decision` environment is untested in Halo | Declared nudges and a CPU unit test; Gate 1c smoke test; on failure, offline GRPO with vLLM sampling |
| No two-container topology on HF Jobs | Halo's trainer and vLLM server are separate containers; HF Jobs runs one image per job | Topology check first on Dec 6 (§6.4); rented multi-GPU machine; offline GRPO as the last fallback |
| Merged adapter fails in vLLM | The merge or the vLLM load of the chosen model is untested | Gate 1c merge-and-load check; on failure, `model.generate` for that model and §7.2 recalculated |
| Slow generation | `model.generate` is eager; no Halo engine serves `Inkling-2-Mini` | vLLM sampling for every other model; for `Inkling-2-Mini`, measure in Gate 1c and size from the measurement |
| Format leakage | Training on the decision format and causal tags spreads to normal prompts | System-prompt gating, 12% general replay, 1,200 plain football rows, KL 0.02, Gate 2 and M6 checks scanning for both `<decision>` and causal-tag syntax |
| Unfaithful causal tags | The model writes `obstacle`, `upside`, and `downside` tags or the audit line as post-hoc decoration that do not drive `p`, `v`, `c`, or `choice` | Verifiable `R_why` supervision (§6.3), ~15% single-variable counterfactual intervention pairs (§6.2), and two §6.5 faithfulness evaluations (input-perturbation sensitivity and CSR/CRoS-style trace-edit faithfulness) |
| Frozen-template memorization | Fixed column positions or static coordinate patterns are memorized during SFT instead of physical geometry | Keep substantial 1-epoch LoRA SFT (24,000 rows; do not shrink to 5k) with 3 prompt layouts, ~15% counterfactual pairs, 15% no-offside rule toggles, and 15% hidden speeds (§6.2, §6.4); verify on the M1 alternate-layout and plain-words checks (§6.5) |
| Text-layout conflation gap | Published SportD conflation (ρ = +0.30 to +0.52) was measured on images; text coordinates may exhibit weaker or different ρ | Run a fast 30–50 item pre-training conflation pilot on text-format SportD (M3/M4) and M1 with base + frontier models (§6.5, Gate 1d) and log any image-vs-text gap explicitly |
| Football rules carry over to basketball | The model learns "a pass behind the last defender is bad" from offside labels | 15% of football training rows use `Sport: football (no offside)` with exact engine labels (plus counterfactual rule-toggle pairs, §6.2), teaching rule-switching directly before M5. Diagnostic in M5 still measures the share of the model's basketball choices that football offside would forbid against the engine's best options, and the writeup reports any residual carryover |
| Basketball, robot soccer, or non-sport transfer fails | Football skill does not carry to another sport or outside sport | M5, M8, and M10 are reported as measured and are not promotion gates |
| Audit division error | A small model cannot compute `p_break` without free-form reasoning, so `R_audit` stays low | `R_audit` is its own term, so `R_arith` and its Gate 2 bar are not affected; Gate 2 fallback to the coarse `need=low|mid|high` audit (§8) |
| Poker pretraining exposure | Pot odds are common in pretraining text, so the base model is already good on M10 (a) | 20-item base-model check first; exact variants without memorized tables (dead cards, short deck); the writeup states the exposure; drone routing (b) has no such exposure |
| Domain-neutral tag words lose football knowledge | `obstacle`, `upside`, `downside` carry less football meaning than football words | Measured directly on M1 and SportD (M3); the gain is one format that runs and is graded on every transfer set |
| Robot soccer logs unusable | The log format needs its own parser, or few frames show a clear pass | Half a day is planned; if the parser fails by Dec 8 evening, M8 is dropped and the writeup says so |
| `run.command` timeout | Model download plus 4 runs over 30 minutes | 2-step run writing to `/tmp/halo_run_check`; timed from a clean clone on Dec 9 |
| Schedule | 5 days for engine, data, training, and writeup | Tier 2 only after Tier 1; fixed ball-type set and speed steps |

---

## 10. Open questions

| ID | Question | Owner | Default |
| --- | --- | --- | --- |
| OQ-1 | Live H200 and RTX 6000 PRO prices | Agent, Dec 5 | Recalculate §7.2 |
| OQ-2 | Does the White Circle check pass the 100-rollout cost test? | Agent, Dec 6 | Drop `white-circle` |
| OQ-3 | Are Modal and Baseten credits active? | `@mrsladoje`, Dec 8 | Tier 1 on HF Jobs only |
| OQ-4 | Approve the DEFAULT constants (speed clamp, perception radii, uncertainty sample count, ball-physics constants, control start values, trap margin, balance band, hidden-speed share, no-offside share, counterfactual pair share, prompt-layout count, causal-tag margin threshold, reward weights including `R_why`, `R_why` Gate 2 bar, IFEval band, basketball and robot soccer constants, movement knots, scene-mode count, `τ_obs`, contest threshold, `τ_touch`, pitch-control disc, interception quantiles, deflection samples, contact start values, `T_up`) | `@mrsladoje` | Use them; change any that Gate 1 shows to be wrong |
| OQ-5 | If the floor on `C` of a pass (§6.1) binds on more than 2% of pass options, does the reward keep rejecting a negative pass `c` (§6.3)? | `@mrsladoje`, at Gate 1b | Keep the floor and the contract |
| OQ-6 | Do the SkillCorner passing options carry xPass and xThreat? The open-data documentation shows EPV columns and a five-band `passing_option_ease` only | Agent, before Gate 1b | The external check (§6.6) uses the values that exist and states which |

---

## 11. Design decisions

| Decision | Reason |
| --- | --- |
| Text input, not images | `offline.py` is text-only; numbers let the model compute distances and lanes |
| Perception with uncertainty, not all 22 players | A real player sees a focus zone, a peripheral zone, and remembered positions |
| Aim point + ball type options | Real passes go into space and differ by type; the model must judge both |
| Full ball physics hidden in the answer key | The prompt stays small; realism lives in the labels |
| `P`, `V`, `C` in the output, never in the input | The claim is that the model separates them, so it must write them; the reward checks each number; no prompt explains the method |
| Fixed options, no model-invented aim point | Rollouts need no engine call; SportD, simple rules, and frontier baselines all use options |
| Plain-line output, not JSON | 32% fewer output tokens than JSON on the largest GPU cost, sampling |
| One-line format-only system prompt | One fixed trigger makes the leakage test clean; the skill lives in the weights |
| No SportD-style training rows | SportD stays an independent test; hidden-speed rows cover missing speeds |
| Basketball as the transfer test | It needs estimating chance and value from a scene, as SportD does; decisions with stated chances only test arithmetic |
| Robot soccer as a second transfer test | It reuses the football engine with robot constants, has real pass outcomes in public logs, and shows the robot implication of §1.1 with a measurement |
| Sport line in every prompt, with 15% `no offside` football rows | Contrasting `Sport: football (offside applies)` and `Sport: football (no offside)` with exact `kscev.py` labels directly teaches text-driven rule-switching before M5 basketball transfer, while M5 still measures any residual offside carryover |
| Compact engine-verifiable causal tags (`obstacle`, `upside`, `downside`) before `p v c ev`, with `<think>` off and Gate 2 fallback to two-line templates | Free-form `<think>` slows rollouts and can be unfaithful; 3 perceived-state causal tags per option add only ~60–80 tokens (cap 360 with the audit line), are verified by `R_why`, pass `test_no_hidden_fact_leakage`, and keep two-line templates as the fallback only if `R_arith` < 0.85 |
| Domain-neutral tag words instead of football words | One answer format that runs and is graded on football, basketball, robot soccer, and non-sport decisions; the cost in football knowledge is measured on M1 and SportD |
| A one-line pot-odds audit (`p` against `p_break`) before the choice, with its own reward term | It states the decision rule as a ratio with no unit, the direct opposite of the probability–value conflation, and it is the part that carries to domains with other units; its own term keeps division errors out of `R_arith` |
| Non-sport transfer set (M10: poker pot odds, drone hazard routing), evaluation only | Tests whether the skill reaches decisions outside sport with zero training rows; exact labels (card counting, engine reach times), no stated chances |
| Counterfactual intervention pairs (~15%) plus perturbation and trace-edit faithfulness checks | Single-variable physical interventions (including choice-flipping pairs) teach cause-and-effect rather than static coordinate lookup; input-perturbation sensitivity and CSR/CRoS-style trace-edit checks prove the written causal tags actually drive downstream numbers and choices |
| Prompt-layout and rule diversity instead of shrinking 1-epoch SFT | Keeping 24,000 unique rows for 1-epoch LoRA SFT preserves spatial coverage while 3 prompt layouts, no-offside toggles, hidden speeds, and counterfactual pairs prevent frozen-template memorization |
| Non-LLM tabular specialist baseline (`HistGradientBoostingRegressor`) on M1 and M2 | Reuses the §6.6 residual-probe features as an honest in-domain specialist reference (addressing the TacticAI / FIFA critique) to contrast narrow tabular regression against cross-sport transfer, rule switching, prose answers, causal faithfulness, and belief repair (M4) |
| Pre-training 30–50 item text-SportD conflation pilot | Published SportD conflation (ρ = +0.30 to +0.52) was measured on images; a cheap pilot on base + frontier models confirms whether conflation reproduces in our text-coordinate layout before committing full training compute |
| Own benchmark as the main result, SportD as the outside check | Our benchmark is realistic and redistributable; SportD is independent and has published frontier scores |
| Plain model calls through the subscriptions, one route for all 5 prompts | The baseline tests the model, not a harness; one route keeps the prompting-ceiling figure clean; the subscriptions cost no extra money |
| Few-shot and searched-prompt baselines with our own data | Only a prompt that gets the same data as training tests "prompting cannot do it"; instructions alone do not |
| Deterministic labels, not frontier-model rationales | Frontier models carry the bias this project removes |
| Model chosen by a measured probe, not by default | GRPO needs reward spread inside each group; only a measurement shows which model has it |
| Useful-group share, not mean reward | A middle mean can hide groups with no spread |
| Difficulty curve by decision gap, two or three phases | The gap is a label property the prompt does not show; the phases match Halo's staged-curriculum pattern and the promotion points |
| Pre-filter on the start-of-phase model, not on the base | Spread depends on the current model; the base model's spread is stale after SFT |
| On-policy environmental GRPO with a custom environment | Answers come from the current model at every step; it is the only Halo path that runs `reward.py` on-policy without changing Halo |
| vLLM sampling for offline GRPO too | Concurrent sampling is several times faster than `model.generate`, so a round costs less |
| G = 8 for GRPO training (the probe measures at G = 16) | The phase-time smoke showed the weight sync, not the rollout, sets the step time; at the same rows per step, G = 8 trains on twice as many prompts |
| Probe on generator decisions, never SportD | SportD stays a clean held-out test |
| Spin capped at 50% of the professional maximum | A typical player does not reach the maximum |
| Measured per-player acceleration, not role guesses | Tracking data gives the real values |
| Shot cost over simulated failure branches, floored at 0; measured shares as checks | Corners and rebounds lower the cost of a failed shot; a negative total could let a shot win on its failures alone, so the floor prevents it; fixed shares cannot see a striker on the parry line or a keeper on the ground |
| Movement by learned intents executed by measured kinematics | Every predicted position is reachable by construction; the network learns only decisions, which change between teams and scenes; intents can be drawn and judged |
| Causal ball reveal | A player reacts only to ball motion he has seen, so a model trained on played passes cannot anticipate an unplayed one |
| One body, one plan | A defender who contests the ball in `P` stands where his chase put him in the scene that `V` and `C` read |
| `P` stays the physics `P` unless the development passes prove a movement-based `P` better | `P` already beats `xPass`; a learned pass model lost to physics on the same data in published work (Monte Carlo Pass Search, CVPR Workshops 2026) |
| Every branch costed at its own end point | The mean of two interception lanes can be a point where nobody wins the ball |
| Learn dense labels, fit sparse labels with few constants, compute physics | Movement has millions of labeled player-frames; contacts have hundreds; who reaches a loose ball first is kinematics |
| Common random numbers across the options of one decision | The label depends on option differences; shared draws cancel the sampling noise in them |
| Lookahead in gross units | xT counts only own goals; a net value can go below 0 and break the pass `v` contract |
| A movement model per sport, or stated calibrated physics | Football movement does not transfer to basketball or robots; the LLM never sees the labeler, so the transfer claim is unchanged |
| Defence terms as an exponential divided by its xT cell mean | xT already holds the average defence, so an unnormalized term counts it twice and can lift a pass above a goal; dividing by the mean of the exponential keeps each cell mean at exactly 1 |
| Agent triage before expert review | Expert time is the scarcest resource; data faults need no football judgment |
| Detector precision against a random-sample base rate | It turns bug hunting into a measured result and shows which signal finds label errors |
| Option-only features in the learned shortcut check | A shortcut is a way to choose without reading the players; scene features would only relearn the engine |
| Real-pass monitor set from the calibration matches | It shows engine exploitation during training without touching the held-out evaluation |
| Answer-key `V` and `C` weighted by the chance of success and of failure | Plain means break `EV = P V − (1 − P) C` when `P` changes together with `V` or `C`, so the engine's own answer would fail the arithmetic reward |
| Promotion on 3 development matches; held-out matches and SportD scored once | Selection on a test set makes its final numbers too optimistic; a frozen model scored once gives an unbiased result |
| Choice-only reward arm in Tier 1, before robot soccer | It is the direct test of the claim that the separate rewards help; prompt baselines cannot show what the training reward adds |
