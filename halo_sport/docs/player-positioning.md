# Player positioning after a pass or a shot — proposed improvement to the PRD

| Field | Value |
| --- | --- |
| **Status** | Proposal for review. Not yet in `PRD.md`. |
| **Component** | Where the 21 other players are when the ball arrives, is intercepted, deflects, or rebounds; and how that position feeds `V` and `C` |
| **PRD sections it changes** | §6.1 (player movement, `V`, `C`, shot `C`, tests), §6.2 (sources), §6.6 (one detector), §7.2–7.3, §8 Gate 1a, §9, §11 |
| **What it never changes** | `P` of a pass and `P` of a shot, the reward (§6.3), the prompt (§6.2), the held-out data rules (§5.3) |
| **Owner** | `@mrsladoje` |
| **Date** | Dec 6, 2026 |

Status labels follow the PRD: **MEASURED**, **DEFAULT**, **ASSUMPTION**, plus **ESTIMATE** for planning numbers.

---

## 1. Summary

**Proposal:** replace the engine's "frozen scene plus reach time" view of the other players with a learned movement model whose output is physically feasible by construction. The model predicts where each player *wants to go*. The engine's own kinematics decide where he *can* get. A full event tree then follows the ball to where it really ends: arrival, interception, deflection, bounce, miscontrol, rebound, or out of play.

Five parts, one principle — **learn what has dense labels, fit what has sparse labels with a few constants, and compute what is physics**:

1. **Intent-then-physics movement model.** A small set transformer reads the frame and the ball's planned path. It outputs an intent (target point and effort) per player at 4 time knots. A differentiable copy of the engine's player kinematics turns intents into positions and velocities. Every predicted position is reachable, with no projection step.
2. **The ball is the action.** The model conditions only on the ball path, the possession track, and the time since the last possession change. So one model serves passes, shots, interceptions, deflections, and rebounds. It trains on every in-play frame, not only on passes.
3. **Full event tree.** A pass can complete, be intercepted cleanly, be touched and deflected, be miscontrolled, or run out of play. A shot can score, go wide, be blocked, be held, be parried, or hit the woodwork. Each branch ends at its own point and time, with the players predicted at that time.
4. **Contact physics and a loose-ball race.** Blocks, parries, woodwork, and heavy touches use impulse physics with 2 fitted constants each. The race to the loose ball reuses the engine's "who arrives first" code with both teams, and a goalkeeper state machine (a keeper on the ground cannot chase a rebound).
5. **Gate first.** An oracle test prices the idea before we build it: does `V` with the *true* arrival positions predict real shots better than today's `V`? If not, no movement model can help, and we stop.

One original stretch bet sits on top (§6): **engine lookahead value** — the engine values a completed pass by playing the receiver's next decision on the predicted scene.

**Cost (ESTIMATE):** about 1.5 days of agent work in 2 parallel sessions, under 1 GPU-hour (or the M3 Max), and SFT starts about 12 hours later than the PRD schedule. Cut lines are in §11.

### 1.1 Targets

| Target | Bar (DEFAULT) | Measured on |
| --- | --- | --- |
| Oracle test passes | `V` built from true arrival positions beats today's `V` on AUC for an own shot within 10 s, paired bootstrap 95% CI above 0 | Calibration matches |
| Position error at ball arrival | Final displacement error ≥ 40% below constant velocity and ≥ 20% below the calibrated-physics baseline, at 1–3 s | Every real pass in the 3 development matches, detected players only |
| Feasibility | 100% of predicted positions reachable under each player's measured kinematics | By construction, plus a unit test |
| Honest spread | The 2-σ ellipse holds 86% ± 4 points of real positions | Development matches |
| Value gain | The new `V` recovers ≥ 50% of the oracle's AUC gain | Development passes |
| Event shares | Simulated shares (deflected interceptions, loose-ball recovery by team, rebound recovery after blocks and saves, corners) inside the measured 95% CI | Calibration matches |
| Realism | A classifier that separates real from predicted arrival frames scores AUC ≤ 0.65 | Calibration matches, grouped by match |
| Speed | One 8-option evaluation stays ≤ 20 ms on CPU (PRD §6.1) | `tests/cpu/test_kscev.py` |
| `P` untouched | `P` labels on 1,000 generated decisions are bit-identical before and after | Unit test |

If a target fails, the plan reports the measured ceiling and falls back as in §11. It never lowers a bar after a result is known.

---

## 2. What the current PRD and engine do

### 2.1 The PRD text

- §6.1, *Player movement around the pass*: "during the ball flight, every player moves by the reach-time model … After the arrival, the engine simulates no further movement: xT holds what real teams do next on average, and `DefendersBeaten` holds the shape of this defence at the arrival."
- §6.1, `V`: `min(95, 100 × xT(a) × PitchControl_att(a) × exp(β_v · DefendersBeaten) / Z_v(cell))`.
- §6.1, `C` of a pass: interception points `k` weighted by `w_def(k)`, with `DefendersOutOfPosition` (our players ahead of the point who cannot get back goal-side within 3 s).
- §6.1, `C` of a shot: fixed outcome shares measured on the calibration shots, split only by the count of attackers within 11 m of goal.
- §11: "Defence shape through `DefendersBeaten`, not a formation model — a formation model needs its own validation."

### 2.2 The code (`halo_sport/kscev.py`, commit `451bfddb`)

| Function | What it assumes |
| --- | --- |
| `defenders_beaten` | Every defender starts from the frame at the pass and sprints alone, on the best path, to his own goal-side point. Nobody marks anyone. |
| `pitch_control` | Reach times from the frame at the pass to the arrival point. It ignores what defenders do with the other attackers during the flight. |
| `attackers_out_of_position` | Our players start from the frame at the pass, not from where they are when the ball is lost. |
| `_pass_label` → `lost_at` | `C` uses **one point**: the interception-weighted **mean** of all loss points. The mean of two lanes can be a point where nobody wins the ball. |
| `shot_cost` | Rebound to an opponent always happens at one fixed point, 11 m out in the centre. A rebound won by an attacker is worth a fixed 12% goal rate (`rebound_goal_rate`). The shares (`blocked_to_attacker`, `saved_to_attacker`) depend only on 0, 1, or 2+ attackers within 11 m. |

### 2.3 Cases the current engine gets wrong

1. **Switch of play.** A 40 m lofted pass takes about 2 s. In reality, the far-side defenders shuffle across as a unit and the near-side ones hold. Today each defender is assumed to run straight to his goal-side point, so the defence recovers better than any real defence.
2. **Pass intercepted in one of two places.** The loss mass is split between a defender at 12 m and one at 25 m. Today `C` is computed at the mean point, about 18 m, where no defender stands.
3. **Pass touched, not controlled.** A defender's leg deflects the ball into space. Today this is always the opponent's ball. In reality either team can win it.
4. **Heavy first touch.** The receiver arrives first but miscontrols. Today the ball is lost at the arrival point to the opponent. In reality it is a loose ball near the receiver.
5. **Overhit pass into space.** Nobody reaches it, and it leaves the pitch. Today this is a turnover at the arrival point. In reality it is a throw-in or a goal kick.
6. **Striker on the far post.** A parry to the far post is a classic rebound. Today a striker on the far post counts exactly like a striker on the edge of the box.
7. **Keeper on the ground.** After a dive, the keeper cannot reach a rebound for about a second. Today nothing models this.
8. **Woodwork.** IDSSE marks `ShotWoodWork`. Today a post hit is just "off target".

---

## 3. What others did, and where we go past it

The evidence below is a check, not a ceiling. Where nobody tried our idea, we try it and measure it.

| Work | What it does | Data | Result that matters here | What we take / where we differ |
| --- | --- | --- | --- | --- |
| Monte Carlo Pass Search (Kang & Narasimhan, CVPRW 2026) | Token-based autoregressive world model (SMART-style) rolls players and ball forward from a candidate kick to the first touch | IDSSE, 5/1/1 matches, 25 Hz | minADE₂₀ / minFDE₂₀: static 6.8 / 13.4, constant velocity 5.0 / 10.1, Sports-Traj 4.2 / 6.9, theirs 2.4 / 4.7 (units not stated). Their learned pass success: AUROC 0.799 vs. ~0.85 reported for Spearman physics. Their learned value: AUROC 0.73 vs. 0.78 for a ball-only EPV | Learned movement beats constant velocity on our exact data. Learned `P` and `V` did not beat physics and simple value on 7 matches, so we keep `P` physical and keep `V` structured. Repo has **no license** and checkpoint links are still `TODO`: ideas only, no code. |
| TacticGen (2026) | Multi-agent diffusion transformer; TacticGen-C conditions on the full ball trajectory | 1,432 matches, ~100M frames, not public | ADE 0.29 m / FDE 0.52 m over 5.4 s, best of 20 | Ball-path conditioning works. Diffusion at that scale needs 50× our data. |
| Sports-Traj / UniTraj (ICLR 2025) | CVAE with masked multi-agent trajectories | American football and SoccerTrack v1 (pixels) | 1.77M parameters, code public | Not usable as a checkpoint for us. |
| U2Diffine (2026) | Heteroscedastic diffusion, mean plus covariance per agent | NBA and others | 0.84 / 1.11 m minADE/minFDE on NBA | Predicting a spread per agent is worth it. |
| Data-driven ghosting (Le et al. 2017) | Imitation learning of league-average defenders | 100 games, proprietary | Counterfactual defending | Same goal; we add ball conditioning and physics. |
| Graph Imputer (DeepMind + Liverpool, 2022) | Fills off-screen players for pitch control | 105 matches, proprietary | Beats football-specific baselines | Confirms that pitch control needs all 22 players. |
| TacticAI (Nature Communications 2024) | GNN on corners; generates position changes; blind expert study | 7,176 corners | Experts preferred its suggestions 90% of the time (DeepMind blog) | Model for our blind "ghost test" (§9.6). |
| Fernández, Bornn, Cervone (2021) | EPV split into pass success, pass value, and selection surfaces | Proprietary tracking | Calibrated surfaces | Separating `P` and `V` is the PRD's claim too. |
| Brefeld, Lasek, Mair (2019) | Data-driven per-player movement models → zones of control | Tracking | More realistic than Voronoi | Per-player kinematics, already in the PRD. |
| Deep Kinematic Models (Cui et al., ICRA 2020) | Vehicle kinematics inside the network's output layer | Self-driving fleet | Feasible and more accurate | **Transplanted to football** as intent-then-physics (§5.1). |
| Second-ball model (Ontario Tech thesis) | Who wins a second ball | Event data | ROC-AUC 0.79 for the winning team; top-3 location accuracy 60% | A learned model for loose balls is only fair, so we use a physics race. |

**What we found nobody doing in football** (in our search): (1) a learned intent model executed by the engine's own kinematics, (2) one movement model conditioned only on the ball path and possession for all event types, (3) contact physics for blocks and parries feeding a loose-ball race with a keeper state machine, and (4) an engine that labels a pass by playing the receiver's next decision. These are the original parts of this proposal.

---

## 4. Design principles

1. **`P` stays physics.** The movement model never changes `P`. It changes only the *failure split* inside `1 − P` and the scene used by `V` and `C`. So Gate 1a, M2's `P` check, and the reward are untouched.
2. **Dense labels are learned. Sparse labels are fitted with few constants. Physics is computed.** Player movement has millions of labelled player-frames. Deflections have tens to hundreds of events. Who reaches a loose ball first is kinematics.
3. **Feasible by construction.** A learned position that a player cannot reach is a bug. The model outputs intents, and physics executes them.
4. **Every branch ends where the ball really ends.** The expected cost is an average over branch end points, never a cost at an average point.
5. **One future per hidden-state sample.** The answer key already draws 12 hidden states (§6.2). Each draws one future too. So the label is an expectation over futures, and `EV = P V − (1 − P) C` still holds exactly.
6. **Same split rules as the PRD.** The model trains on calibration matches only. The development matches select and check. The held-out matches are never touched.

---

## 5. Core design

### 5.1 Intent-then-physics movement model (`halo_sport/movement.py`)

**Output per player `i` and knot `k ∈ {0.5, 1.0, 2.0, 4.0 s}`:**

- intent target `g_ik` (x, y): where the player is heading during that interval;
- effort `e_ik ∈ (0, 1]`: share of his own maximum acceleration and top speed;
- spread `σ_ik` (x, y): uncertainty of the resulting position.

**Execution:** the engine's player kinematics (§6.1: reaction delay `τ`, per-player maximum acceleration, maximum deceleration, top speed, 0.05 s steps) steer each player toward `g_ik`, capped by `e_ik`. A player who reaches his target stops there (arrival behaviour). The same kinematics code serves `reach_time`, so the movement model and the interception model can never disagree about what a player can do.

**Why intents and not positions:**

- Every output is reachable by construction. No projection step, no clipping artefacts.
- The intent is football-readable. The review tool draws intent arrows, so a rater sees "the left back is heading to cover the far post" and can judge it.
- The kinematics are measured (IDSSE). The network learns only decisions, which is what changes between teams and scenes.

**Training (offline, `halo_sport/train_movement.py`, PyTorch outside the Halo environment, like socceraction for xT):** a differentiable twin of the kinematic integrator rolls the intents forward. The loss is the Gaussian negative log-likelihood of the real positions at random horizons in [0.2, 4.0] s, plus an L1 term on velocity. Gradients flow through the 0.05 s steps (at most 80 steps). A unit test checks that the PyTorch twin and the NumPy engine agree within 1e−4 m on 1,000 random rollouts.

**Inference:** pure NumPy, weights in `halo_sport/data/movement_weights.npz` (< 5 MB). This keeps the PRD rule "pure Python standard library and NumPy" for `kscev.py`.

**Exact guarantees:**

- horizon 0 returns the input frame exactly;
- the left–right mirror of a scene gives the mirrored prediction exactly, because inference averages the prediction on the scene and the mirrored-back prediction on its mirror (symmetrized inference). The PRD's mirror test (§6.2) keeps passing;
- no position is outside the pitch by more than 2 m (DEFAULT); a player off the pitch is a data fault.

### 5.2 Inputs and conditioning

| Input | Content | Why |
| --- | --- | --- |
| Player tokens (≤ 22) | position, velocity, team (in possession at the query start or not), goalkeeper flag, per-player kinematic constants | The frame |
| **Formation slot** per player | Each team's average shape over the last 60 s of the same phase (in or out of possession); players matched to slots by the Hungarian algorithm (role assignment as in Bialkowski et al. 2014). Token gets the slot embedding and the slot's position relative to the team centroid | The user's original idea: a 4-4-2 shifts differently from a 4-3-3. The model learns it from data, with no hand templates |
| Ball-path tokens (8) | ball x, y, z and speed at 8 times from the frame to the query time | **The ball is the action.** A pass, a shot, a deflection, and a rebound are all just ball paths |
| Possession track | at each ball-path time: team A has it, team B has it, or in flight / loose | Players react to who has the ball, not only to where it is |
| Transition clock | seconds since the last possession change, capped at 10 s | Counter-press and rest defence look different at 1 s and at 6 s |
| Query horizon | time from the frame to the query | — |

**Architecture (DEFAULT):** encoder of 3 self-attention layers, width 64, 4 heads, over player tokens and one ball-at-frame token, run **once per scene**. Decoder of 2 layers per query: player tokens cross-attend to the ball-path tokens, then self-attend. Head: intents, efforts, spreads for 4 knots, and 3 mixture modes (§5.3). About 250k parameters (ESTIMATE).

**Coordinates:** the team in possession at the frame attacks left to right, as in the PRD.

### 5.3 Coherent futures

Players do not move independently. A back line steps up together or drops together. So the model predicts **3 modes per team** (DEFAULT) with a mode probability each. One sample draws one mode per team, then per-player noise inside the mode. Training uses the mixture likelihood. This gives futures that are coherent as a team and still cheap: no diffusion, no iterative sampling.

### 5.4 Where the engine calls the model

| Call | Query time | Used by |
| --- | --- | --- |
| Pass arrival | `t_arr` of the chosen launch | `V` |
| Interception points | 4 quantiles of the interception mass along the path (DEFAULT) | `C` (controlled interceptions, deflections) |
| Miscontrol | `t_arr` (reused) | `C` |
| Shot contact | block time and save time from the shot model | shot `C` |
| Loose-ball race start | contact time (reused) | all loose balls |

That is about 5 queries per pass option, so about 40 per 8-option evaluation, each on the one encoder pass of the scene.

### 5.5 Event tree for a pass

`P` is the engine's current `P`. Only the failure mass `1 − P` is split. `w_k` is the existing interception weight at path point `k`.

| Branch | Mass | Ends at | Scene used | Value of the end state |
| --- | --- | --- | --- | --- |
| Complete | `P` | arrival point `a`, `t_arr` | `Ŝ(t_arr)` | `V` (§5.9) |
| Clean interception | `Σ_k w_k · q_ctrl(k)` | point `k`, `t_k` | `Ŝ(t_k)` | opponent possession at `k` |
| Touched, not controlled | `Σ_k w_k · (1 − q_ctrl(k))` | deflection from `k`, then loose-ball race | `Ŝ(t_k)` + race | the race outcome (§5.8) |
| Receiver miscontrols | `P_first · (1 − P_control)` | heavy-touch deflection at `a`, then race | `Ŝ(t_arr)` + race | the race outcome |
| Nobody reaches it | the engine's mass where no player reaches a playable point before the ball leaves the pitch | the exit point | — | restart for the right team (throw-in, goal kick, corner) |
| Offside | as today | — | — | as today |

`q_ctrl(k)`: chance that a defender who reaches the ball controls it. It is a function of ball speed and height at `k`, the same shape as `control_chance`, fitted on calibration matches: after a defender's first contact with a pass, does his team hold the ball for at least 1 s (IDSSE `BallPossession` flag per frame)?

A lofted pass that bounces keeps the engine's existing arrival logic: the arrival point is after the bounce, and the movement query uses that later time.

### 5.6 Event tree for a shot

`P` of the shot is unchanged. The failure modes are the engine's existing `off_target`, `blocked`, and `saved`.

| Branch | Ends at | Value of the end state |
| --- | --- | --- |
| Wide, untouched | goal line | goal kick: `100 × xT_opp(keeper position)` (as today) |
| Woodwork (part of the off-target spread that hits a post or the bar) | reflection off a cylinder, then race | race outcome; a reflection into the goal counts as a goal (`−100` in `C`) |
| Blocked | body-contact deflection at the block point, then race | race outcome |
| Saved and held | keeper | as today (`saved_held` share, now split by shot speed and height) |
| Saved and parried | palm-contact deflection, then race | race outcome; over the goal line → corner |

### 5.7 Contact physics for deflections (2 fitted constants per contact type)

| Contact | Model | Fitted constants (start value) |
| --- | --- | --- |
| Body block (shots) | Impulse off a body plane. The normal points from the body centre to the ball, with angular spread `κ_b` | restitution `e_b` (0.4), spread `κ_b` |
| Leg deflection (passes) | Same as the body block, contact height ≤ 0.6 m | `e_l` (0.4), `κ_l` |
| Keeper parry | Palm plane. Normal `n = normalize(−v̂_in + λ · d̂_dive)`: keepers push wide, along their dive | `λ` (0.6), restitution `e_k` (0.3) |
| Woodwork | Exact cylinder geometry, post radius 0.06 m | `e_w` (0.6) |
| Heavy touch | Ball leaves at a share `r_h` of its arrival speed, direction spread `κ_h` around the arrival direction | `r_h` (0.35), `κ_h` |

After contact, the engine's existing ball physics (drag, bounce, rolling) flies the deflected ball. Deflected trajectories are precomputed in a table by incoming speed and contact constants, as `launch_table` already does for kicks, then rotated and translated. So a deflection costs a lookup, not an integration.

**Fit (calibration matches):** IDSSE ball tracks (3D, 25 Hz). Contacts come from the ball track, not from event times: a ball speed change over 3 m/s within 0.08 s with a player within 1.5 m. Event types label the contact (`BlockedShot`, `SavedShot`, `ShotWoodWork`, `TacklingGame`) within ±2 s, because the event-to-tracking sync error is −0.37 ± 1.82 s (MEASURED by the dataset authors). Maximum likelihood on incoming vs. outgoing velocity. IDSSE has 171 shots in total, so blocks and parries are few: that is why each type has only 2 constants.

**Check at scale:** the landing zones of simulated deflections are compared with the location of the next action after blocked shots (Wyscout tag 2101) and save attempts in the Wyscout open events (CC BY 4.0, without World Cup 2018 and Euro 2016). That is thousands of events. They show where the next action happened, not the exact landing point, so the check is on zones, not points.

### 5.8 Loose-ball race and the goalkeeper state machine

- **Race:** the existing "receiver arrives first" code runs for both teams on the deflected ball path, from `Ŝ(t_contact)` positions **and velocities**. It returns, per playable point, the chance that each team wins the ball there, and the chance that the ball leaves the pitch first.
- **Goalkeeper state machine:** set → reacting (`keeper_reaction`) → step and dive (existing) → airborne until the dive ends → on the ground → get-up delay `T_up` → normal kinematics. We found no published measurement of `T_up`. Start value 0.9 s (DEFAULT, ASSUMPTION). It is fitted on IDSSE parries when at least 15 parries have a clean track; otherwise it stays a DEFAULT and the writeup says so.
- **Race outcomes:**
  - our team wins at `r`: pass `C` gets `−100 × xT(r)` for that share (we keep the ball); shot `C` gets `−max(100 × P_shot(r), 100 × xT(r))`, where `P_shot(r)` is the engine's own shot `P` from `r` against `Ŝ(t_r)` and the keeper's current state. One level only: the rebound shot's own `C` uses the measured averages, so there is no recursion;
  - the opponent wins at `r`: opponent possession at `r` (§5.9);
  - the ball leaves over the goal line off a defender or the keeper: corner, `−100 × corner_goal_rate` (as today);
  - the ball leaves over a side line: throw-in, `±100 × xT` of the throw-in point for the right team.

### 5.9 New `V` and `C`

`Ŝ(t)` is the predicted scene at time `t` (one sampled future per hidden-state sample).

- **`V` of a pass:**
  `V = min(95, 100 × xT(a) × PC_att(a; Ŝ(t_arr)) × exp(β_v · DB(a; Ŝ(t_arr))) / Z_v(cell))`
  - `DB(a; S)`: defenders in `S` who are not goal-side of `a` and cannot reach the goal-side line within `τ_touch` (DEFAULT 0.4 s, the time of the receiver's first touch).
  - `PC_att(a; S)`: mean attacking pitch control over the 5 m disc around `a`, from `S` with velocities. It measures **space after the reception**, not who gets to the ball (that is already in `P`).
  - `β_v` and `Z_v` are refit on the calibration passes with the same procedure as today, using `Ŝ` (not the true frames), so the normalizer matches what the labels use.
- **Opponent possession at point `r` and time `t`:**
  `cost_opp(r, t) = min(95, 100 × xT_opp(r) × exp(β_c · OOP(r; Ŝ(t))) / Z_c(cell))`
  - `OOP(r; S)`: our outfield players in `S` ahead of `r` who cannot get goal-side of it within 3 s. They start from where they really are when the ball is lost, not from the frame at the pass.
- **`C` of a pass:** the mass-weighted average of the branch values in §5.5, divided by `1 − P`. **Each branch end point keeps its own cost.** There is no mean loss point.
  - The PRD contract says the `c` of a pass is never negative (§6.3: a negative `c` on a pass is an invalid answer). Branches where we keep the ball make `C` smaller and, in rare cases, below 0. Proposal: floor the pass `C` at 0, log how often the floor binds, and raise the contract question (§13) if it binds on more than 2% of pass options.
- **`C` of a shot:** the mass-weighted average of the branch values in §5.6, as today allowed to be negative. The `ShotOutcomes` shares and `rebound_goal_rate` stop being inputs. They become calibration checks (§9.4).

### 5.10 Answer-key integration

- Each of the 12 hidden-state samples (§6.2) draws one movement future (team modes and per-player noise) and 8 deflection samples per loose-ball branch (DEFAULT).
- `P_i` is unchanged. `V_i` and `C_i` use that sample's future. The weighted formulas of §6.2 are unchanged, so `test_answer_key_identity` holds.
- More label variance raises the label-noise floor `g_min` (§6.4) for some decisions. "Yield first" (§6.2) measures the effect before pool sizes are fixed.

### 5.11 Speed budget (ESTIMATE, measured in Gate 1c's CPU part)

| Part | Work per 8-option evaluation | Time |
| --- | --- | --- |
| Encoder | 1 pass over ≤ 23 tokens, about 7M FLOPs | < 1 ms |
| Decoder | about 40 queries, about 5M FLOPs each, one batch | 2–4 ms |
| Kinematic execution | 22 players × 40 queries × 80 steps, vectorized | 1–2 ms |
| Deflections and races | table lookups plus reach-time on about 300 deflected paths | 3–6 ms |

If the total breaks the 20 ms limit, the order of cuts is: 4 deflection samples instead of 8, then 2 interception quantiles instead of 4. The test reports the measured number either way.

---

## 6. Original stretch bet: engine lookahead value

**Idea:** xT values a pass by what average teams do next from that cell. The engine can do better: on the predicted arrival scene `Ŝ(t_arr + τ_touch)`, the generator builds the receiver's own options, and the engine labels them.

`V_look(a) = Σ_j π_j · EV_j`, over the receiver's options `j` plus a "hold" pseudo-option worth today's `V(a)`. `π = softmax(EV / T)`, with the temperature `T` fitted so that `π` matches the options real receivers chose on calibration passes. So this is a realistic receiver, not a perfect one.

- One level only: the receiver's options use the §5.9 formulas, not `V_look`.
- Cost: about 6× engine work per completed-pass branch. On the M3 Max (16 cores), the generator stays inside a few CPU-hours for the full corpus (ESTIMATE, measured on 1,000 decisions first).
- **Go / no-go:** on the development passes, `V_look` must beat §5.9's `V` on AUC for an own shot within 10 s (paired bootstrap 95% CI above 0). Otherwise it is dropped, and the writeup reports the result.
- Why it is worth trying: for a pass into a crowded box, xT is high, but the receiver's real next options may all be poor. The engine can see that. xT cannot.

This bet runs only if the core (§5) passes its checks by Dec 7, 18:00.

---

## 7. Data

### 7.1 Sources

| Source | Matches | Rate | All 22 players? | Ball height | License | Movement model | Contact fit | Checks |
| --- | --: | --- | --- | --- | --- | --- | --- | --- |
| IDSSE (Bassek et al. 2025), DFL Bundesliga 1 and 2, 2022/23 | 7 | 25 Hz optical (TRACAB Gen5) | Yes | Yes | CC BY 4.0 | Train (6) + inner validation (1) | Yes | Shares |
| SkillCorner Open Data, A-League 2024/25 | 20 folders (README text still says 10) | 10 Hz broadcast | Extrapolated off-camera players, flagged `is_detected` | Yes (`ball_z`) | MIT | Train on the 11 calibration matches, loss masked where `is_detected = false`; 1 of them as inner validation | No (10 Hz) | Development check on the 3 development matches |
| **SkillCorner Open Data 2019/20 release** (new for the PRD) | 9: champions vs. runners-up of the top 5 European leagues | 10 Hz broadcast | No: about 14 of 22 visible on average; about 95% of identities correct | Yes | MIT | Train, masked to visible players | No | — |
| Wyscout open events (Pappalardo et al.), without WC 2018 and Euro 2016 | ~1,800 | Events | — | — | CC BY 4.0 | No | No | Landing zones after blocks and saves |

The SkillCorner 2019/20 release was deleted from the repository's `master` on 2025-10-06. It is still in the git history (commit `1b99d401`, Oct 2020) under the same MIT license. Its 9 matches add elite top-5-league football to the movement model. Training on visible players only is safe for a set model. If it lowers the inner-validation score, it is dropped.

**Volume (ESTIMATE):** IDSSE has 1,002,644 position frames (MEASURED by the dataset authors), about 6.7 h of play in motion. With the SkillCorner sets, the movement model sees about 27 matches, about 460k anchors at 0.2 s spacing, and about 8M player targets. That is about 4× the 5 training matches of Monte Carlo Pass Search.

### 7.2 Excluded on purpose

| Source | Why it is excluded |
| --- | --- |
| PFF FC / Gradient Sports World Cup 2022 tracking (64 matches) | It would triple our data, but it breaks invariant 1: World Cup data never enters training, and SportD uses the 2022 men's World Cup |
| Metrica sample data (3 matches) | No license file; the README only asks for acknowledgement (as in the PRD) |
| SoccerTrack v2 (10 university matches) | The ball is interpolated in straight lines between annotated events, so the ball-path conditioning would be wrong between anchors. It stays a training-state source as in the PRD |
| TacticGen's 1,432 matches; Ghosting's 100 games; Graph Imputer's 105 matches | Not public |
| Monte Carlo Pass Search code and checkpoints | No license; checkpoint links are `TODO` |

---

## 8. Training plan

- **Windows:** every 0.2 s of in-play time is an anchor frame. A horizon is drawn uniformly in [0.2, 4.0] s per anchor and epoch. The ball path and the possession track come from the tracking data of that window. Windows that cross a stoppage are dropped.
- **Possession track labels:** IDSSE has a `BallPossession` flag per frame. SkillCorner 2024/25 uses its `player_possession` dynamic events. SkillCorner 2019/20 has a `possession` field per frame.
- **Augmentation:** the left–right mirror only (exactly valid). No time reversal: behaviour is not reversible.
- **Optimizer (DEFAULT):** AdamW, learning rate 3e−4, cosine schedule, batch 512, up to 30 epochs, early stopping on the inner-validation matches.
- **Hardware:** the M3 Max (PyTorch MPS) or one H100 Hugging Face job. Target ≤ 30 min (ESTIMATE). The cost is under 1 GPU-hour in either case.
- **Artifacts:** `movement_weights.npz`, a model card with the training matches, and the inner-validation scores. Every label file records the weights' hash next to the `kscev.py` hash (§6.6).

---

## 9. Validation

All of it uses calibration and development matches. The held-out matches are never used (invariant 6).

### 9.1 Step 0 — oracle test (go / no-go, about 3 h)

On every completed pass in the calibration matches, compute `DB` and `PC_att` three ways: today's method, constant velocity, and the **true arrival frame** from tracking. Fit the `β_v` logistic regression (own shot within 10 s, offset `ln(xT × PC)`) for each. Do the same for `C` on real turnovers (opponent shot within 10 s) with the true frame at the interception.

- **Go** if the true-frame `V` beats today's `V` with a paired bootstrap 95% CI above 0.
- **No-go:** positions at arrival do not carry shot information beyond today's terms. Then the movement model is dropped for `V`, and only the event tree (§5.5–5.8) goes ahead, on today's movement.

### 9.2 Movement accuracy

On the 3 development matches, at the real arrival time of every real pass and at every real interception, for detected players only: average and final displacement error in metres, per horizon band, per role (keeper, defenders, midfield, forwards). Baselines: static, constant velocity, today's reach-time movement, and calibrated physics (a fitted off-ball reaction delay and effort share, with no learning). Bars as in §1.1.

### 9.3 Value gain

On the development passes: AUC of `V` for an own shot within 10 s; on development turnovers: AUC of `C` for an opponent shot within 10 s. Report the share of the oracle gain recovered.

### 9.4 Event-share calibration

On the calibration matches, simulate every real failed pass and real failed shot from its real frame. Compare the simulated shares with the measured shares: clean vs. touched interceptions, loose-ball recovery by team, attacker recovery after blocks and saves (split by attackers within 11 m, the old `ShotOutcomes` table), corners, and out-of-play passes. Each must lie inside the measured 95% CI.

### 9.5 Realism discriminator

A gradient-boosted classifier (offline, like the §6.6 residual probe) gets shape features of an arrival frame: line heights, team width and depth, centroid offsets to the ball, nearest-opponent distances. It tries to tell real frames from predicted frames, with 5-fold cross-validation grouped by match. Bar: AUC ≤ 0.65. Its 20 most confident "fake" frames go to the review queue.

### 9.6 Ghost test (blind expert check, about 10 minutes)

In the Gate 1a review tool, 20 calibration scenes. Each shows the frame at the pass and two arrival frames, A and B, in random order: the real one and the predicted one. Each rater picks "which one is real" alone. Rater accuracy near 50% means the predicted shapes look real. A rater who is sure and right flags a shape bug for §6.6. This runs inside expert review round 2.

### 9.7 Unit tests (`tests/cpu/test_movement.py`, additions to `test_kscev.py`)

- Every predicted position satisfies `reach_time ≤ t + 1e−6` for its player.
- Horizon 0 returns the input frame exactly.
- The mirrored scene gives the mirrored prediction within 1e−9.
- The PyTorch twin and the NumPy kinematics agree within 1e−4 m.
- `P` labels on 1,000 decisions are bit-identical before and after this change.
- `test_answer_key_identity` still passes.
- A pass whose interception mass is split between two lanes gets the average of the two lane costs, not the cost at the midpoint.
- A touched pass that our team recovers gives a lower `C` than the same pass cleanly intercepted.
- An attacker on the parry line lowers a shot's `C` more than an attacker at the same distance on the edge of the box.
- A keeper on the ground cannot reach a rebound before `T_up` has passed.
- A ball deflected over the goal line by a defender gives a corner.
- A post hit reflects by the cylinder geometry; a reflection into the goal counts as a goal.
- One 8-option evaluation stays ≤ 20 ms (the existing test).

### 9.8 Error analysis (§6.6)

One new detector: **movement residual**. The calibration scenes whose predicted arrival shape is farthest from the real one go to the review queue with the realism discriminator's flags. Every confirmed bug gets a unit test, as the PRD's fix rule says.

---

## 10. Changes to the PRD

| PRD section | Change |
| --- | --- |
| §1.2 | Add: "After a pass or a shot, the other players move as real teams do: a learned model chooses where each wants to go, and physics decides where he can get. The engine follows the ball to where it really ends: arrival, interception, deflection, rebound, or out of play." |
| §6.1 *Player movement around the pass* | Replace with §5.1–5.4 of this document. |
| §6.1 `V`, `C` of a pass | Replace with §5.5 and §5.9. |
| §6.1 `C` of a shot | Replace the fixed shares and the fixed rebound point with §5.6–5.8; the shares become checks. |
| §6.1 Tests | Add §9.7. |
| §6.1 Validation (Gate 1a) | Add the oracle test (§9.1), movement accuracy (§9.2), value gain (§9.3), and event shares (§9.4). |
| §6.2 Sources | Add the SkillCorner 2019/20 release (movement model only). |
| §6.6 | Add the movement-residual detector and the realism discriminator. |
| §7.2 | Add 0.5 h for movement-model training (or 0 on the M3 Max). |
| §7.3 | Dec 7: oracle test, movement model, event tree; SFT moves to Dec 8 morning. |
| §8 Gate 1a | Add the bars of §1.1. |
| §9 Risks | Replace "Defence shape ignored after the pass" and "Shots undervalued"; add the risks in §12. |
| §11 | Replace "Defence shape through `DefendersBeaten`, not a formation model" with "Movement by learned intents executed by measured kinematics: dense movement labels are learned, the kinematics stay physical, and every position is reachable". Add "`P` stays physics; the movement model changes only `V`, `C`, and the failure split". |

---

## 11. Schedule, sessions, and cut lines

It is Dec 6, evening. The engine freezes after expert review round 3 on Dec 8 (§6.6).

| When | Session A | Session B |
| --- | --- | --- |
| Dec 7, 08:00–11:00 | Oracle test (§9.1) | Contact detection on IDSSE ball tracks; contact physics fit (§5.7) |
| Dec 7, 11:00–16:00 | Training windows, PyTorch twin, training, NumPy port (§5.1–5.3, §8) | Event trees, loose-ball race, keeper state machine (§5.5–5.8) |
| Dec 7, 16:00–20:00 | Integration in `V` and `C`, refit `β` and `Z`, tests (§5.9, §9.7) | Event-share calibration (§9.4), realism discriminator (§9.5) |
| Dec 7, 20:00 | Expert round 2 with the ghost test (§9.6) | — |
| Dec 8, morning | Labels regenerated; SFT starts (about 12 h later than the PRD plan) | Lookahead value (§6) only if the core passed by Dec 7, 18:00 |

**Cut lines, dropped first to last:**

1. Lookahead value (§6).
2. SkillCorner 2019/20 data.
3. Team modes (one mode instead of 3).
4. Formation slots.
5. Heavy-touch and out-of-play branches.
6. Pass deflections (clean interceptions stay, with movement).

The oracle test, movement for `V` and `C`, per-point interception costs, and shot rebounds are never cut. If the oracle test says no-go, the event tree still ships on today's movement.

**Ownership:** the other session is implementing the PRD in `kscev.py` now. This change lives in a new module `halo_sport/movement.py` and touches only the value and cost functions of `kscev.py`. One session owns those functions at a time.

---

## 12. Risks

| Risk | Mechanism | Mitigation |
| --- | --- | --- |
| Blurry "average" shapes | A regression model predicts the mean of possible futures, which no real team plays | Spreads, 3 team modes, sampling per hidden state; realism discriminator and ghost test |
| Counterfactual shift | Training futures follow passes that were played; labels need futures after passes that were not played | Conditioning on the ball path only, trained on all frames, so any ball path is in range; feasibility by construction; the writeup states the limit, as the PRD already does for options not played |
| Broadcast noise | SkillCorner positions come from video; off-camera players are extrapolated | Masked loss; optical IDSSE as the reference; inner validation picks the data mix |
| Event sync error | IDSSE events vs. tracking: −0.37 ± 1.82 s (max 27 s) | Contacts and pass times from the ball track, events only as labels within ±2 s |
| Few contact events | 171 IDSSE shots in total | 2 constants per contact type; Wyscout landing-zone check; DEFAULTs stated when data is too thin |
| Speed | More work per option | Encoder once per scene, deflection tables, measured cut order (§5.11) |
| Label variance | Sampled futures add noise to `V` and `C` | Measured by "yield first"; `g_min` adapts per decision |
| Overfitting | About 27 matches | Small model, mirror augmentation, early stopping on whole held-aside calibration matches |
| Schedule | About 1.5 days of work, 2 sessions | Cut lines in §11; the oracle test fails fast |
| Edit conflicts | Another session edits `kscev.py` now | New module; one owner for the value functions |

---

## 13. Side findings outside this component

1. **SkillCorner count.** The repository holds 20 match folders, which agrees with the PRD. The README text still says 10. The tracking files are Git LFS pointers, so download them with LFS.
2. **SkillCorner model values.** The PRD (§6.2, §6.6) says SkillCorner passing options carry "xPass, xThreat, and EPV". The README documents EPV columns (`pass_epv_total` and others) and a five-band `passing_option_ease`. We could not confirm xPass or xThreat; the specification PDF did not decode. Check before Gate 1b.
3. **Decision moments.** The PRD takes "the frame 0.2 s before a real pass". With an event sync error of −0.37 ± 1.82 s in IDSSE, take pass times from the ball track, not from the event file.
4. **Pass `c` contract.** If the floor in §5.9 binds on more than 2% of pass options, the contract "the `c` of a pass is never negative" (§6.3) needs a decision.

---

## 14. Questions for the reviewer

1. Is intent-then-physics worth its complexity over predicting positions directly and projecting them into the reachable set?
2. Is the oracle test (§9.1) the right go / no-go, or can a movement model help `C` even if it does not help `V`?
3. Are 3 team modes enough to capture "the line steps up" against "the line drops"?
4. Is the formation-slot input (60 s average shape and Hungarian matching) sound when a team changes shape inside the window?
5. Is impulse physics with 2 constants per contact type enough for parries and blocks, given only tens of IDSSE events?
6. Should a deflection that our team recovers count against `P` (as proposed: `P` unchanged, the branch lowers `C`), or should it count as a completed pass?
7. Is the lookahead value (§6) a real improvement over xT or a source of new label noise?
8. Is the schedule realistic, and is the cut order right?
9. Is the SkillCorner 2019/20 release a sound addition, given partial visibility and older seasons?

---

## 15. Sources

- Kang, Narasimhan. *Monte Carlo Pass Search: Using Trajectory Generation for 3D Counterfactual Pass Evaluation in Football.* CVPR Workshops 2026. [arXiv 2606.11120](https://arxiv.org/html/2606.11120); [repository](https://github.com/andrewkang12345/monteCarloPassSearch)
- *TacticGen: Grounding Adaptable and Scalable Generation of Football Tactics.* [arXiv 2604.18210](https://arxiv.org/html/2604.18210v1)
- *Heteroscedastic Diffusion for Multi-Agent Trajectory Modeling.* [arXiv 2605.10717](https://arxiv.org/html/2605.10717)
- Xu, Fu. *Sports-Traj / UniTraj.* ICLR 2025. [arXiv 2405.17680](https://arxiv.org/abs/2405.17680)
- Le, Carr, Yue, Lucey. *Data-Driven Ghosting using Deep Imitation Learning.* MIT Sloan 2017. [CaltechAUTHORS](https://authors.library.caltech.edu/records/74xh3-ysx85)
- Omidshafiei et al. *Multiagent off-screen behavior prediction in football.* Scientific Reports 2022. [Nature](https://www.nature.com/articles/s41598-022-12547-0)
- Wang et al. *TacticAI.* Nature Communications 2024. [Nature](https://www.nature.com/articles/s41467-024-45965-x); [DeepMind blog](https://deepmind.google/discover/blog/tacticai-ai-assistant-for-football-tactics/)
- Fernández, Bornn, Cervone. *A framework for the fine-grained evaluation of the instantaneous expected value of soccer possessions.* Machine Learning 2021. [arXiv 2011.09426](https://arxiv.org/abs/2011.09426v1)
- Brefeld, Lasek, Mair. *Probabilistic movement models and zones of control.* Machine Learning 2019. [Springer](https://link.springer.com/10.1007/s10994-018-5725-1)
- Cui et al. *Deep Kinematic Models for Kinematically Feasible Vehicle Trajectory Predictions.* ICRA 2020. [arXiv 1908.00219](https://arxiv.org/abs/1908.00219)
- Bialkowski, Lucey, Carr, Yue, Sridharan, Matthews. *Large-Scale Analysis of Soccer Matches Using Spatiotemporal Tracking Data.* ICDM 2014 (role assignment). [CaltechAUTHORS](https://authors.library.caltech.edu/79274/)
- Robberechts et al. *un-xPass: Measuring Soccer Player's Creativity.* KDD 2023. [PDF](https://lirias.kuleuven.be/retrieve/715497)
- Bekkers. *Pressing Intensity.* [arXiv 2501.04712](https://arxiv.org/abs/2501.04712)
- *Interplay between pitch control and top speed in soccer.* [arXiv 2504.18250](https://arxiv.org/html/2504.18250v1)
- *Quantification and analysis of second balls in soccer.* Ontario Tech thesis. [Record](https://ontariotechu.scholaris.ca/items/a899d89d-bfc1-4ce0-b2f3-2c1e36bf6742)
- *Generalized Action-based Ball Recovery Model using 360° data.* [arXiv 2307.04215](https://arxiv.org/pdf/2307.04215)
- *A Machine Learning Framework for Off Ball Defensive Role and Performance Evaluation.* [arXiv 2601.00748](https://arxiv.org/pdf/2601.00748)
- Frencken et al. *Oscillations of centroid position and surface area of soccer teams in small-sided games.* European Journal of Sport Science 2011. [Record](https://lida.sport-iat.de/dfb/Record/4022059?lng=en)
- Bassek, Rein, Weber, Memmert. *An integrated dataset of spatiotemporal and event data in elite soccer.* Scientific Data 2025. [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC11787359/); [Hugging Face](https://huggingface.co/datasets/pysport/idsse-data)
- SkillCorner Open Data. [Repository](https://github.com/SkillCorner/opendata); [docs](https://skillcorner.github.io/opendata/)
- Scott et al. *SoccerTrack v2.* [arXiv 2508.01802](https://arxiv.org/abs/2508.01802); [repository](https://github.com/AtomScott/SoccerTrack-v2)
- Metrica Sports sample data. [Repository](https://github.com/metrica-sports/sample-data)
- PFF FC / Gradient Sports World Cup 2022 data. [Announcement](https://www.blog.fc.pff.com/blog/pff-fc-release-2022-world-cup-data)
- Open football data map. [withqwerty/open-football](https://github.com/withqwerty/open-football); [kloppy](https://github.com/PySport/kloppy)
- Wyscout data glossary: [shot](https://dataglossary.wyscout.com/shot), [save](https://dataglossary.wyscout.com/save)
