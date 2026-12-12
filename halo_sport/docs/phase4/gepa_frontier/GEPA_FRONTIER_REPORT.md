# Prompting cannot do it: GEPA, 8-shot, free reasoning and frontier models vs post-training (f303)

**Conclusion.** On the sealed M1 set, the best prompting method on Base Gemma 4 (the GEPA-evolved prompt) scores +0.073 skill. The post-trained model f303 scores 0.744 on the same 1,000 items, so prompting closes less than a tenth of the gap. On the sealed M3 set (SportD), the GEPA prompt scores +0.396. f303 scores 0.474, the paired gap is -0.078 [-0.110, -0.045], and the GEPA prompt is not reliably better than always shooting (+0.035 [-0.008, +0.077]), while f303 is (+0.112 [+0.073, +0.153]). Every frontier model on the paired 100-item M1 slice and every published SportD frontier score is also below f303. The paired 95% intervals exclude zero wherever both genders exist (the women-only cells have no paired interval; the best, Gemini 3.1 Pro text, scores 0.408 against f303's 0.460 on the women's set).

The strongest frontier row is Claude Opus 5.5 (subscription CLI, reasoning prompt) on the paired 100-item M1 slice: +0.468 skill against f303's 0.741, a paired gap of -0.273 [-0.396, -0.152]. With the GEPA-evolved prompt instead, Claude Opus 5.5 scores +0.453, a paired gap of -0.288 [-0.407, -0.170]: the GEPA prompt does not help a frontier model either.

Skill: 1 = always the engine's best option, 0 = random choice, below 0 = worse than random. All numbers are means over items (seeds averaged per item) with 95% clustered bootstrap intervals, 10,000 draws. M1 clusters are moments (mirrored twins resample together). M3 clusters are decisions.

## 1. Sealed M1 (1,000 decisions, 6 held-out matches, T = 0.8, seeds 42, 43, 44)

Lenient readout = `transfer_eval.free_choice` (the last `choice <id>` line), so a base answer is never penalised for its format. Strict readout = the sealed factored parser (every option's p/v/c line plus `choice`). An unreadable answer scores 0 (the sealed M1 rule).

| Row | Skill, lenient [95% CI] | Skill, strict | Top-1, lenient | Coverage (readable) | Paired diff vs f303 [95% CI] | Paired diff vs Base factored |
|---|---|---|---|---|---|---|
| Base factored (sealed, cap 400) | -0.047 [-0.081, -0.013] | -0.047 | 0.136 | 0.999 | -0.791 [-0.834, -0.749] | 0 |
| Base plain words (sealed M6 subset of 200) | +0.015 | n/a | n/a | n/a | n/a | n/a |
| Base 8-shot (factored, cap 1024) | +0.029 [-0.004, +0.062] | +0.029 | 0.193 | 1.000 | -0.716 [-0.756, -0.676] | +0.075 [+0.041, +0.109] |
| Base reasoning (step by step, cap 2048) | +0.022 [-0.008, +0.052] | +0.000 | 0.180 | 0.998 | -0.722 [-0.760, -0.685] | +0.068 [+0.034, +0.103] |
| Base GEPA best (cap 2048) | +0.073 [+0.043, +0.103] | +0.000 | 0.211 | 0.999 | -0.672 [-0.710, -0.634] | +0.119 [+0.081, +0.158] |
| GBDT specialist (no LLM) | +0.694 | n/a | n/a | 1.000 | n/a | n/a |
| sft-v5g | +0.698 [+0.672, +0.723] | (decision format) | | | -0.047 [-0.065, -0.029] | |
| **f303** | +0.744 [+0.719, +0.770] | (decision format) | | | 0 | |
| soup | +0.748 [+0.722, +0.773] | (decision format) | | | +0.003 [-0.011, +0.017] | |

The strict readout reads only the sealed factored format. The reasoning and GEPA answers write free prose, so the strict parser reads almost none of them (strict skill 0 = all unreadable). The lenient readout is the fair number for those rows.

Mean completion length: 8-shot 121 tokens, reasoning 1020, GEPA 1409. Truncated at the cap: reasoning 0.167%, GEPA 0.133%.

## 2. Frontier models on the paired 100-item sealed M1 slice

The slice has 100 items: per match {'2010085': 17, '2011166': 17, '2013725': 17, '2015213': 17, '2016236': 16, '2017461': 16}, strata {'trap|medium': 16, 'trap|easy': 29, 'safe|easy': 29, 'safe|hard': 5, 'safe|medium': 18, 'trap|hard': 3}. SHA-256 `e2df3e49bf50d0af…`. f303 scores 0.741 here against 0.744 on all 1,000, so the slice is representative.

| Row | Skill [95% CI] | Top-1 | Coverage | Paired diff vs f303 [95% CI] |
|---|---|---|---|---|
| f303 | +0.741 [+0.662, +0.814] | 0.743 | 1.00 | 0 |
| soup | +0.713 [+0.626, +0.794] | 0.710 | 1.00 | -0.028 [-0.070, +0.014] |
| sft-v5g | +0.657 [+0.573, +0.733] | 0.667 | 1.00 | -0.084 [-0.149, -0.023] |
| gbdt_specialist | +0.697 [+0.583, +0.800] | 0.710 | 1.00 | -0.044 [-0.150, +0.061] |
| base_factored | -0.018 [-0.118, +0.084] | 0.143 | 1.00 | -0.758 [-0.880, -0.630] |
| base_fewshot8 | -0.025 [-0.116, +0.069] | 0.187 | 1.00 | -0.766 [-0.887, -0.640] |
| base_reasoning | +0.029 [-0.064, +0.120] | 0.197 | 1.00 | -0.712 [-0.821, -0.605] |
| base_gepa | +0.131 [+0.041, +0.220] | 0.253 | 1.00 | -0.610 [-0.718, -0.497] |
| Claude Opus 5.5, GEPA prompt (CLI alias `opus`) | +0.453 [+0.339, +0.566] | 0.460 | 1.00 | -0.288 [-0.407, -0.170] |
| Claude Opus 5.5, reasoning prompt (CLI alias `opus`) | +0.468 [+0.341, +0.589] | 0.510 | 1.00 | -0.273 [-0.396, -0.152] |
| Codex gpt-6.2-astra, reasoning prompt (answered 54/100; missing = 0) | +0.228 [+0.120, +0.332] | 0.270 | 0.54 | -0.513 [-0.633, -0.390] |

**Codex gpt-6.2-astra, reasoning prompt, answered items only (n = 54):** skill +0.422 [+0.239, +0.595], top-1 0.500; paired diff vs f303 on the same items -0.298 [-0.495, -0.109]. Same items: f303 +0.720, sft-v5g +0.629, base_factored -0.037, gbdt_specialist +0.618, base_reasoning -0.029, base_gepa +0.039.

Claude Opus 5.5 ran through the Claude Code CLI (`claude -p --model opus`, subscription sign-in, no tools, every API-key variable removed) with the exact Base reasoning prompt and, as a second run, the exact Base GEPA prompt (`gepa_best`, evolved on Gemma 4): 100 of 100 items answered in each run, no rate-limit errors, 3 calls at a time.

Codex `gpt-6.2-astra` ran on the ChatGPT subscription. It hit the plan's usage limit after 54 of 100 items (the CLI said to retry at 5:06 PM), so its full-slice row scores the 46 missing items as 0. Its answered-only row is the fair paired comparison. No further `gpt-6.2-astra` runs are planned (they use the Codex quota). Optional later runs (the runner resumes and skips answered items):

```bash
cd /Users/admin/halo-baselines
PY=/Users/admin/.venvs/halo-movement/bin/python; F=/Users/admin/Projects/white/data/gepa_frontier/frontier
# Codex after the quota reset: gpt-6.2-sol only
PYTHONPATH=. $PY -m halo_sport.eval.score_m1_frontier run --cli codex --model gpt-6.2-sol --workers 3 --batch $F/batch_reasoning.jsonl --out $F/raw/codex-gpt-6.2-sol.reasoning.jsonl
HALO_FINAL_EVAL=1 PYTHONPATH=. $PY -m halo_sport.eval.score_m1_frontier score --out $F/frontier_summary.json --final-sealed-run
```

## 3. Sealed M3: SportD (1,421 decisions: 726 men's + 695 women's)

Skill is SportD's own options rule. An invalid answer takes the worst option.

| Row | Input | Men's | Women's | Combined [95% CI] | Paired diff vs f303 |
|---|---|---|---|---|---|
| **f303** | our text layout | +0.487 | +0.460 | +0.474 [+0.448, +0.499] | 0 |
| soup | our text layout |  |  | +0.453 [+0.427, +0.477] | -0.021 [-0.034, -0.008] |
| sft-v5g | our text layout | +0.438 | +0.408 | +0.423 [+0.398, +0.448] | -0.050 [-0.067, -0.034] |
| Base factored (sealed) | our text layout | +0.014 | +0.019 | +0.016 [-0.009, +0.043] | -0.457 [-0.496, -0.418] |
| Base GEPA best (seeds [42, 43]) | our text layout | +0.411 | +0.380 | +0.396 [+0.370, +0.421] | -0.078 [-0.110, -0.045] |
| Claude Opus 4.8 | SportD roster table (text) | +0.209 (n=428) | +0.314 (n=695) | +0.274 [+0.239, +0.309] | -0.196 [-0.241, -0.153] |
| GPT-5.6 Sol | SportD roster table (text) | +0.211 (n=430) | +0.250 (n=695) | +0.235 [+0.199, +0.274] | -0.236 [-0.279, -0.192] |
| Gemini 3.5 Flash | SportD roster table (text) | +0.305 (n=430) | +0.343 (n=695) | +0.328 [+0.294, +0.362] | -0.143 [-0.185, -0.101] |
| Gemini 3.1 Pro | SportD roster table (text) | n/a | +0.408 (n=695) | n/a | n/a |
| Claude Opus 4.8 | stills + frame + map (image) | +0.085 (n=726) | +0.229 (n=695) | +0.156 [+0.122, +0.190] | -0.318 [-0.357, -0.278] |
| GPT-5.6 Sol | stills + frame + map (image) | +0.268 (n=726) | +0.329 (n=695) | +0.298 [+0.265, +0.331] | -0.175 [-0.212, -0.136] |
| Gemini 3.5 Flash | stills + frame + map (image) | +0.224 (n=726) | +0.304 (n=695) | +0.263 [+0.232, +0.295] | -0.210 [-0.247, -0.173] |
| Gemini 3.1 Pro | stills + frame + map (image) | n/a | +0.347 (n=695) | n/a | n/a |
| Claude Opus 4.8 | frame + map (image) | n/a | +0.264 (n=695) | n/a | n/a |
| GPT-5.6 Sol | frame + map (image) | n/a | +0.304 (n=695) | n/a | n/a |
| Gemini 3.5 Flash | frame + map (image) | n/a | +0.396 (n=695) | n/a | n/a |
| Gemini 3.1 Pro | frame + map (image) | n/a | +0.375 (n=695) | n/a | n/a |
| Real World Cup player | n/a | +0.320 | +0.360 | +0.339 [+0.307, +0.372] (top-1 0.353) | |
| Always shoot | n/a | +0.480 | +0.236 | +0.361 [+0.323, +0.401] (top-1 0.498) | |

Notes on the SportD frontier rows:
- Text mode: SportD's runner keeps only valid answers, and the men's text runs cover only the events with prepped media. The men's text cells therefore cover about 430 of 726 events. The combined text cell uses answered events only, so it flatters the frontier models. 48 men's text answers are for events outside the answer key, and SportD's own scorer also drops them.
- Image mode covers all events. A missing or invalid answer takes the worst option, as in SportD.
- Input differs from ours: SportD shows a letter roster or images. Our M3 rows use our compact text layout with every speed `?`. The EV table and the skill rule are the same.
- SportD offers SHOOT on all 1,421 decisions. Always shoot scores 0.480 skill on the men's set (the brief's 0.48) but 0.236 on the women's set, 0.361 combined. The real player scores 0.339 on the 1,415 decisions with a recorded action (the brief's 0.335).

### M3: where the GEPA prompt gains and where f303 still leads

The base factored prompt shoots on 1.8% of decisions, although a shot is the engine's best action on 49.8%. The GEPA prompt ("A goal = 1.0") shoots on 33-37%, close to f303's 32%. That fixes most of the base model's M3 deficit. It does not reach f303:

| Decisions | n | Base GEPA | f303 | Paired diff GEPA - f303 |
|---|---|---|---|---|
| Engine best = SHOOT | 707 | +0.491 [+0.456, +0.525] | +0.591 [+0.558, +0.623] | -0.100 [-0.142, -0.059] |
| Engine best = a pass | 714 | +0.302 [+0.267, +0.336] | +0.358 [+0.319, +0.395] | -0.056 [-0.104, -0.008] |

Against simple baselines on all 1,421: GEPA - always shoot +0.035 [-0.008, +0.077]; f303 - always shoot +0.112 [+0.073, +0.153]; GEPA - real player +0.056 [+0.020, +0.093]. The M3 GEPA row has 2 seeds (42, 43); seed 44 and M3 reasoning were skipped by the job's time budget.

## 4. GEPA evolution on development M1

Data: 262 development items from matches 2006363, 2007448, 2007721 (built with `m1m2 build --matches development --seed 7177`). Few-shot 8, train 60, val 100, disjoint by item and by moment. Leakage checks: 0 held-out matches, 0 sealed item ids, 0 sealed moments, 0 split overlaps.

Loop: 6 generations after the 3 seed prompts, 3 children per generation (2 reflective mutations of a parent drawn from the per-instance Pareto set, plus 1 merge from generation 2), Base Gemma 4 as its own reflective mutator. Every candidate ran on the 60 train items (seed 42, T = 0.8, cap 2048). Pareto front over {free-choice skill, top-1, coverage}. Front members ran on the 100 val items. Selection: highest m1_gepa_val free_choice_skill among candidates ever on the train Pareto front. 21 candidates in all, 766 s.

| Generation | New candidates | Best train skill so far | Best val skill so far | Leader |
|---|---|---|---|---|
| 0 | g0_factored, g0_reasoning_factored, g0_physics_ev_reasoning | +0.055 | +0.054 | g0_reasoning_factored |
| 1 | g1_mutate0, g1_mutate1, g1_mutate2 | +0.220 | +0.115 | g1_mutate1 |
| 2 | g2_mutate0, g2_mutate1, g2_merge2 | +0.220 | +0.115 | g1_mutate1 |
| 3 | g3_mutate0, g3_mutate1, g3_merge2 | +0.220 | +0.115 | g1_mutate1 |
| 4 | g4_mutate0, g4_mutate1, g4_merge2 | +0.220 | +0.115 | g1_mutate1 |
| 5 | g5_mutate0, g5_mutate1, g5_merge2 | +0.220 | +0.115 | g1_mutate1 |
| 6 | g6_mutate0, g6_mutate1, g6_merge2 | +0.220 | +0.115 | g1_mutate1 |

| Candidate | Op | Train skill | Train top-1 | Val skill |
|---|---|---|---|---|
| g0_factored | seed | -0.024 | 0.083 |  |
| g0_reasoning_factored | seed | +0.055 | 0.200 | +0.054 |
| g0_physics_ev_reasoning | seed | -0.015 | 0.183 |  |
| g1_mutate0 | mutate | +0.070 | 0.200 |  |
| g1_mutate1 | mutate | +0.220 | 0.300 | +0.115 |
| g1_mutate2 | mutate | -0.113 | 0.050 |  |
| g2_mutate0 | mutate | -0.011 | 0.167 |  |
| g2_mutate1 | mutate | +0.047 | 0.167 |  |
| g2_merge2 | merge | +0.119 | 0.217 |  |
| g3_mutate0 | mutate | +0.113 | 0.250 |  |
| g3_mutate1 | mutate | -0.011 | 0.083 |  |
| g3_merge2 | merge | +0.068 | 0.217 |  |
| g4_mutate0 | mutate | +0.070 | 0.150 |  |
| g4_mutate1 | mutate | +0.024 | 0.183 |  |
| g4_merge2 | merge | -0.029 | 0.150 |  |
| g5_mutate0 | mutate | +0.076 | 0.250 |  |
| g5_mutate1 | mutate | +0.090 | 0.217 |  |
| g5_merge2 | merge | +0.119 | 0.250 |  |
| g6_mutate0 | mutate | -0.093 | 0.083 |  |
| g6_mutate1 | mutate | -0.016 | 0.100 |  |
| g6_merge2 | merge | +0.113 | 0.183 |  |

After generation 1 no child entered the train Pareto front, so only 2 candidates got val scores. The train-to-val drop of the winner (0.220 to 0.115) shows that even the best train gain is mostly noise on 60 items.

### Exact `gepa_best` prompt

Name `g1_mutate1` (generation 1, parent g0_reasoning_factored), cap 2048.

System:
```text
You are an expert football tactical analyst and physics-based decision engine. Your goal is to identify the single option that maximizes Expected Value (EV) using the formula EV = p*v - (1-p)*c.
```

Instructions (after the decision layout):
```text
Analyze the provided moment to determine the optimal action. For each option, independently estimate three variables:

1. **p (Success Probability):** The probability the action reaches its target under control (for passes) or scores (for shots). Consider distance, speed, and whether an opponent is in the direct path/lane.
2. **v (Value of Success):** The increase in your team's scoring probability if successful. A goal = 1.0. A high-progression pass into the final third has high value; a backward/sideways pass has low value.
3. **c (Cost of Failure):** The increase in the opponent's scoring probability if the action fails (e.g., interception or missed shot). A turnover in your own defensive third has a massive cost; a turnover in the opponent's half has a lower cost.

**Critical Tactical Rules:**
- **Offside/Space:** Check if a target is positioned behind the last defender (offside) or if the "ahead" instruction implies a pass into space that might be intercepted by a defender's current trajectory.
- **Risk vs. Reward:** Do not default to "safe" options. If a high-value option (high v) has a high probability of success (high p), it will likely have a higher EV than a very safe, low-value option.
- **Physics & Geometry:** Use coordinates to detect if a pass path intersects with an opponent's position or velocity. Note if a "driven" pass increases speed but potentially lowers 'p'.
- **Mathematical Accuracy:** You must perform the calculation EV = (p * v) - ((1 - p) * c) for every option. Even if an option seems intuitively good, if its calculated EV is lower than another, you must choose the higher EV.

Show your step-by-step reasoning for p, v, and c for every option. End your response with exactly one last line: `choice <id>`.
```

## 5. Method, fairness and spend

- Model: `google/gemma-4-26B-A4B-it`, vLLM 0.32.0, native thinking off (the sealed render), T = 0.8, request seed `s * 100000 + k` (the `final_eval` rule).
- 8-shot: the sealed factored prompt preceded by 8 engine-labelled development examples (2 shot-best, 2 offside traps, 2 pass traps, 2 clear passes) as user/assistant turns. Their answers give the engine's p, and the engine's v and c divided by one common scale per example, so they fit the prompt's 0-1 range and keep the EV order. Then `choice <engine best>`.
- Reasoning: the factored prompt with `Write nothing else` replaced by `Reason step by step before you answer. End with one last line: choice <id>.`, and with `Answer directly.` removed from the system prompt (it contradicts reasoning).
- GEPA never read sealed data. The sealed job checked the SHA-256 of every input against the sealed source.
- Frontier CLIs ran on the subscription only. Every API-key variable was removed from their environment.
- HF spend: {"job1_gepa": {"id": "6b1d39ef83f78225c4a11cfa", "billed_s": 882, "usd": 1.23}, "job2_sealed": {"id": "6b1d3d9983f78225c4a12785", "billed_s": 2551, "usd": 3.54}, "total_usd": 4.77, "rate_usd_per_h": 5.0}. Cap $6.00. GPUs running at the end: 0.

