# Player positioning after a pass or a shot — proposed improvement to the PRD

| Field | Value |
| --- | --- |
| **Status** | In `PRD.md` (§6.1, §6.2, §6.5, §6.6, §7–§11). The PRD is the source of truth for the design; where the two differ, the PRD wins. This file keeps the evidence, the data survey, and the review record (§16). |
| **Component** | Where the 21 other players are when the ball arrives, is intercepted, deflects, or rebounds; and how that position feeds `V` and `C` |
| **PRD sections it changes** | §6.1 (player movement, `V`, `C`, shot `C`, tests), §6.2 (sources, answer key), §6.5 (transfer-set labels), §6.6 (detectors), §7.2–7.3, §8 Gate 1a, §9, §11 |
| **What it never changes** | The reward formula (§6.3), the prompt (§6.2), the held-out data rules (§5.3). `P` changes only if the development passes prove the change (§9.3) |
| **Owner** | `@mrsladoje` |
| **Date** | Dec 6, 2026 |

Status labels follow the PRD: **MEASURED**, **DEFAULT**, **ASSUMPTION**, plus **ESTIMATE** for planning numbers.

---

## 1. Summary

**Proposal:** replace the engine's "frozen scene plus reach time" view of the other players with a learned movement model whose output is physically feasible by construction. The model predicts where each player *wants to go*, from what he *has seen* of the ball. The engine's own kinematics decide where he *can* get. A full event tree then follows the ball to where it really ends: arrival, interception, deflection, bounce, miscontrol, rebound, or out of play.

Six parts, one principle — **learn what has dense labels, fit what has sparse labels with a few constants, and compute what is physics**:

1. **Intent-then-physics movement model.** A small set transformer reads the frame and the ball's path *as far as each player has seen it*. It outputs an intent (target point and effort) per player at 6 time knots. A differentiable copy of the engine's player kinematics turns intents into positions and velocities. Every predicted position is reachable, with no projection step.
2. **The ball is the action, revealed causally.** The model conditions on the ball path, the possession track, and the time since the last possession change. A player reacts only to ball motion he has already seen, so a model trained on played passes cannot "know" where an unplayed pass will go. One model serves passes, shots, interceptions, deflections, and rebounds, and it trains on every in-play frame.
3. **One body, one plan.** The defenders who contest the ball in `P` follow the same chase path in the scene that `V` and `C` read. Everyone else follows the learned model. No player is in two places.
4. **Full event tree.** A pass can complete, be intercepted cleanly, be touched and deflected, be miscontrolled, or run out of play. A shot can score, go wide, be blocked, be held, be parried, or hit the woodwork. Each branch ends at its own point and time, with the players predicted at that time.
5. **Contact physics and a loose-ball race.** Blocks, parries, woodwork, and heavy touches use impulse physics with 2 fitted constants each. The race to the loose ball reuses the engine's "who arrives first" code with both teams, and a goalkeeper state machine (a keeper on the ground cannot chase a rebound).
6. **Same method in every sport.** Robot soccer and basketball get their own movement models with the same code, trained on their own tracking data, where the license allows it.

**Gate first.** An oracle test prices the idea before it enters the labels: does `V` or `C` with the *true* positions predict real shots better than today's `V` and `C`?

**Stretch bet** (§6): **engine lookahead value** — the engine values a completed pass by playing the receiver's next decision on the predicted scene.

**Cost:** 0 of the 44 planned GPU-hours. The movement model trains on the M3 Max. The build runs in 4 parallel sessions before the GPU runs start (§11).

### 1.1 Targets

| Target | Bar (DEFAULT) | Measured on |
| --- | --- | --- |
| Oracle test passes | `V` (or `C`) built from true positions beats today's `V` (or `C`) on AUC for a shot within 10 s, paired bootstrap 95% CI above 0 | Calibration matches |
| Position error at ball arrival | Final displacement error ≥ 40% below constant velocity and ≥ 20% below the calibrated-physics baseline, at 1–3 s | Every real pass in the 3 development matches, detected players only |
| Feasibility | 100% of predicted positions reachable under each player's measured kinematics | By construction, plus a unit test |
| Causality | For two options with different aim points, every player's predicted position is identical up to `τ_obs + τ` after the kick | Unit test |
| Counterfactual plausibility | Raters score predicted responses to unplayed passes within 0.5 points (1–5 scale) of predicted responses to played passes | Blind review (§9.7) |
| Honest spread | The 2-σ ellipse holds 86% ± 4 points of real positions | Development matches |
| Value gain | The new `V` recovers ≥ 50% of the oracle's AUC gain | Development passes |
| Event shares | Simulated shares (deflected interceptions, loose-ball recovery by team, rebound recovery after blocks and saves, corners) inside the measured 95% CI | Calibration matches |
| Realism | A classifier that separates real from predicted arrival frames scores AUC ≤ 0.65 | Calibration matches, grouped by match |
| Label noise | Common random numbers cut the Monte Carlo error of `EV_best − EV_second` by ≥ 30% | 1,000 generated decisions |
| Speed | One 8-option evaluation stays ≤ 20 ms on CPU (PRD §6.1) | `tests/cpu/test_kscev.py` |

If a target fails, the plan reports the measured ceiling and takes the fallback in §11. It never lowers a bar after a result is known.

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
| `_pass_label`, lines 1091–1099 → `lost_at` | `C` uses **one point**: the interception-weighted **mean** of all loss points. The mean of two lanes can be a point where nobody wins the ball. |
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

### 2.4 Why `V` and `C` drive the decision labels

`V` and `C` carry only 0.15 of the reward weight directly. But the engine's `EV = P V − (1 − P) C` decides which option is best, and that decides `R_choice` (0.50) and `R_arith`'s choice check (0.10). `V` and `C` also decide the trap and safe balance (§6.2) and the difficulty bands (§6.4). Outside the engine, M2 grades the model's `V` against real shots, M3 grades its choices against SportD's VAEP values from real matches, and M9 grades its choices against real players. A `V` and `C` closer to real football moves all of them.

---

## 3. What others did, and where we go past it

The evidence below is a check, not a ceiling. Where nobody tried our idea, we try it and measure it.

| Work | What it does | Data | Result that matters here | What we take / where we differ |
| --- | --- | --- | --- | --- |
| Monte Carlo Pass Search (Kang & Narasimhan, CVPRW 2026) | Token-based autoregressive world model (SMART-style) rolls players and ball forward from a candidate kick to the first touch | IDSSE, 5/1/1 matches, 25 Hz | minADE₂₀ / minFDE₂₀: static 6.8 / 13.4, constant velocity 5.0 / 10.1, Sports-Traj 4.2 / 6.9, theirs 2.4 / 4.7 (units not stated). Their learned pass success: AUROC 0.799 vs. ~0.85 reported for Spearman physics. Their learned value: AUROC 0.73 vs. 0.78 for a ball-only EPV | Learned movement beats constant velocity on our exact data. Their learned `P` lost to physics, so our `P` stays physics unless the development passes say otherwise. Repo has **no license** and checkpoint links are still `TODO`: ideas only, no code. |
| TacticGen (2026) | Multi-agent diffusion transformer; TacticGen-C conditions on the full ball trajectory | 1,432 matches, ~100M frames, not public | ADE 0.29 m / FDE 0.52 m over 5.4 s, best of 20 | Ball-path conditioning works. It reveals the full future ball path, which leaks anticipation into counterfactuals; we reveal it causally. |
| Sports-Traj / UniTraj (ICLR 2025) | CVAE with masked multi-agent trajectories | American football and SoccerTrack v1 (pixels) | 1.77M parameters, code public | Not usable as a checkpoint for us. |
| U2Diffine (2026) | Heteroscedastic diffusion, mean plus covariance per agent | NBA and others | 0.84 / 1.11 m minADE/minFDE on NBA | Predicting a spread per agent is worth it. |
| Data-driven ghosting (Le et al. 2017) | Imitation learning of league-average defenders | 100 games, proprietary | Counterfactual defending | Same goal; we add causal ball conditioning and physics. |
| Graph Imputer (DeepMind + Liverpool, 2022) | Fills off-screen players for pitch control | 105 matches, proprietary | Beats football-specific baselines | Confirms that pitch control needs all 22 players. |
| TacticAI (Nature Communications 2024) | GNN on corners; generates position changes; blind expert study | 7,176 corners | Experts preferred its suggestions 90% of the time (DeepMind blog) | Model for our blind tests (§9.6–9.7). |
| Fernández, Bornn, Cervone (2021) | EPV split into pass success, pass value, and selection surfaces | Proprietary tracking | Calibrated surfaces | Separating `P` and `V` is the PRD's claim too. |
| Brefeld, Lasek, Mair (2019) | Data-driven per-player movement models → zones of control | Tracking | More realistic than Voronoi | Per-player kinematics, already in the PRD. |
| Bialkowski et al. (ICDM 2014) | Role assignment per frame from tracking | One league season | Formations detected from data | Formation slots (§5.2). |
| Deep Kinematic Models (Cui et al., ICRA 2020) | Vehicle kinematics inside the network's output layer | Self-driving fleet | Feasible and more accurate | **Transplanted to football** as intent-then-physics (§5.1). |
| Second-ball model (Ontario Tech thesis) | Who wins a second ball | Event data | ROC-AUC 0.79 for the winning team; top-3 location accuracy 60% | A learned model for loose balls is only fair, so we use a physics race. |

**What we found nobody doing in football** (in our search): (1) a learned intent model executed by the engine's own kinematics, (2) causal ball reveal, so that one movement model serves played and unplayed passes alike, (3) contact physics for blocks and parries feeding a loose-ball race with a keeper state machine, (4) one physical movement engine with per-sport learned behaviour for football, robot soccer, and basketball, and (5) an engine that labels a pass by playing the receiver's next decision. These are the original parts of this proposal.

---

## 4. Design principles

1. **Physics executes, data decides intent.** Every movement obeys measured kinematics. The network only chooses where a player heads and how hard.
2. **Causal.** A player reacts only to ball motion he has seen, after his observation delay `τ_obs` and his reaction delay `τ`. Nothing in the model sees the ball's future.
3. **One body, one plan.** A player who contests the ball in `P` follows the same path in the scene that `V` and `C` read.
4. **`P` stays physics until data says otherwise.** The development passes decide (§9.3). The PRD's Gate 1a check stays as it is.
5. **Dense labels are learned. Sparse labels are fitted with few constants. Physics is computed.** Player movement has millions of labelled player-frames. Deflections have hundreds of events. Who reaches a loose ball first is kinematics.
6. **Every branch ends where the ball really ends.** The expected cost is an average over branch end points, never a cost at an average point.
7. **One future per hidden-state sample, shared across options.** The answer key already draws 12 hidden states (§6.2). Each draws one future too, and all options of the decision share that draw. So the label is an expectation over futures, `EV = P V − (1 − P) C` still holds exactly, and option differences carry less noise.
8. **Same split rules as the PRD.** The model trains on calibration matches only. The development matches select and check. The held-out matches are never touched.

---

## 5. Core design

### 5.1 Intent-then-physics movement model (`halo_sport/movement.py`)

**Output per player `i` and knot `k` (knot start times 0, 0.3, 0.6, 1.0, 1.5, 2.5 s; the last knot runs to 4.0 s; DEFAULT):**

- intent target `g_ik` (x, y): where the player is heading during that interval;
- effort `e_ik ∈ (0, 1]`: share of his own maximum acceleration and top speed;
- spread `σ_ik` (x, y): uncertainty of the resulting position.

**Execution:** the engine's player kinematics (§6.1: reaction delay `τ`, per-player maximum acceleration, maximum deceleration, top speed, 0.05 s steps) steer each player toward `g_ik`, capped by `e_ik`. A player who reaches his target stops there (arrival behaviour). The same kinematics code serves `reach_time`, so the movement model and the interception model can never disagree about what a player can do.

**Why intents and not positions:**

- Every output is reachable by construction. No projection step, no clipping artefacts.
- The intent is football-readable. The review tool draws intent arrows, so a rater sees "the left back is heading to cover the far post" and can judge it.
- The kinematics are measured (IDSSE). The network learns only decisions, which is what changes between teams and scenes.

**Training (offline, `halo_sport/train_movement.py`, PyTorch outside the Halo environment, like socceraction for xT):** a differentiable twin of the kinematic integrator rolls the intents forward. The loss is the mixture negative log-likelihood (§5.3) of the real positions at random horizons in [0.2, 4.0] s, plus an L1 term on velocity. Gradients flow through the 0.05 s steps (at most 80 steps). A unit test checks that the PyTorch twin and the NumPy engine agree within 1e−4 m on 1,000 random rollouts.

**Inference:** pure NumPy, weights in `halo_sport/data/movement_weights.npz` (< 5 MB). This keeps the PRD rule "pure Python standard library and NumPy" for `kscev.py`.

**Exact guarantees:**

- horizon 0 returns the input frame exactly;
- the left–right mirror of a scene gives the mirrored prediction exactly, because inference averages the prediction on the scene and the mirrored-back prediction on its mirror (symmetrized inference). The PRD's mirror test (§6.2) keeps passing;
- causality (§5.2): positions up to `τ_obs + τ` after the kick do not depend on the option;
- no position is outside the pitch by more than 2 m (DEFAULT); a player off the pitch is a data fault.

### 5.2 Inputs and causal conditioning

| Input | Content | Why |
| --- | --- | --- |
| Player tokens (≤ 22) | position, velocity, team (in possession at the frame or not), goalkeeper flag, per-player kinematic constants | The frame. The real pre-kick velocities are the same for every option, so they carry no option-specific anticipation |
| **Formation slot** per player | Each team's average shape over the last 60 s of the same phase (in or out of possession); players matched to slots by the Hungarian algorithm (role assignment as in Bialkowski et al. 2014). Token gets the slot embedding and the slot's position relative to the team centroid | A 4-4-2 shifts differently from a 4-3-3. The model learns it from data, with no hand templates |
| Ball-path tokens | ball x, y, z and velocity every 0.1 s from the frame on | **The ball is the action.** A pass, a shot, a deflection, and a rebound are all just ball paths |
| Possession track | at each ball-path time: team A has it, team B has it, or in flight / loose | Players react to who has the ball, not only to where it is |
| Transition clock | seconds since the last possession change, capped at 10 s | Counter-press and rest defence look different at 1 s and at 6 s |

**Causal reveal.** The intent for knot `k` (start time `t_k`) may attend only to ball-path and possession tokens with time ≤ `t_k − τ_obs` (`τ_obs` DEFAULT 0.15 s, fitted with `τ` on IDSSE). So in the first interval a player knows only that the ball was struck and its launch velocity. He learns the destination as the flight shows it, exactly as a real player does. Real players also read body shape *before* the kick; that information is in the frame's velocities, which every option shares. So nothing about the played pass leaks into an unplayed one.

**Architecture (DEFAULT):** encoder of 3 self-attention layers, width 64, 4 heads, over player tokens and one ball-at-frame token, run **once per scene**. Decoder of 2 layers per knot: player tokens cross-attend to the causally masked ball-path tokens, then self-attend. Head: intents, efforts, spreads per knot, and the joint modes of §5.3. About 300k parameters (ESTIMATE).

**Coordinates:** the team in possession at the frame attacks left to right, as in the PRD.

### 5.3 Coherent futures: joint scene modes

Players do not move independently, and the two teams do not move independently of each other: a back line that steps up meets a forward line that runs in behind. So the model predicts **6 joint modes over all 22 players** (DEFAULT), each with a probability. One sample draws one scene mode, then per-player noise inside it. Training uses the mixture likelihood with a winner-takes-all warm start. This gives futures that are coherent across both teams and still cheap: no diffusion, no iterative sampling.

### 5.4 Where the engine calls the model

| Call | Query time | Used by |
| --- | --- | --- |
| Pass arrival | `t_arr` of the chosen launch | `V` |
| Interception points | 4 quantiles of the interception mass along the path (DEFAULT) | `C` (controlled interceptions, deflections) |
| Miscontrol | `t_arr` (reused) | `C` |
| Shot contact | block time and save time from the shot model | shot `C` |
| Loose-ball race start | contact time (reused) | all loose balls |

That is about 5 queries per pass option, so about 40 per 8-option evaluation, on one encoder pass of the scene.

### 5.5 One body, one plan: the contest players

`P` lets every defender chase the ball on his best path; the logistic timing scale `σ_t` (fitted on real completions) calibrates how often that chase succeeds. The scene that `V` and `C` read must agree with it:

- In each hidden-state sample, the **contest set** is the receiver plus every defender whose share of the interception mass or of the "arrives first" contest is at least 0.10 (DEFAULT).
- Contest players follow the physics chase path that `P` used, up to the query time.
- All other players follow the learned model.

So the defender who nearly intercepts is next to the receiver at arrival, as in reality, and the rest of the defence holds its learned shape.

### 5.6 Event tree for a pass

`P` is the engine's `P`. Only the failure mass `1 − P` is split. `w_k` is the engine's interception weight at path point `k`.

| Branch | Mass | Ends at | Scene used | Value of the end state |
| --- | --- | --- | --- | --- |
| Complete | `P` | arrival point `a`, `t_arr` | `Ŝ(t_arr)` | `V` (§5.10) |
| Clean interception | `Σ_k w_k · q_ctrl(k)` | point `k`, `t_k` | `Ŝ(t_k)` | opponent possession at `k` |
| Touched, not controlled | `Σ_k w_k · (1 − q_ctrl(k))` | deflection from `k`, then loose-ball race | `Ŝ(t_k)` + race | the race outcome (§5.9) |
| Receiver miscontrols | `P_first · (1 − P_control)` | heavy-touch deflection at `a`, then race | `Ŝ(t_arr)` + race | the race outcome |
| Nobody reaches it | the engine's mass where no player reaches a playable point before the ball leaves the pitch | the exit point | — | restart for the right team (throw-in, goal kick, corner) |
| Offside | as today | — | — | as today |

`q_ctrl(k)`: chance that a defender who reaches the ball controls it. It is a function of ball speed and height at `k`, the same shape as `control_chance`, fitted on calibration matches: after a defender's first contact with a pass, does his team hold the ball for at least 1 s (IDSSE `BallPossession` flag per frame)?

A lofted pass that bounces keeps the engine's existing arrival logic: the arrival point is after the bounce, and the movement query uses that later time.

### 5.7 Event tree for a shot

`P` of the shot is unchanged. The failure modes are the engine's existing `off_target`, `blocked`, and `saved`.

| Branch | Ends at | Value of the end state |
| --- | --- | --- |
| Wide, untouched | goal line | goal kick: `100 × xT_opp(keeper position)` (as today) |
| Woodwork (part of the off-target spread that hits a post or the bar) | reflection off a cylinder, then race | race outcome; a reflection into the goal counts as a goal (`−100` in `C`) |
| Blocked | body-contact deflection at the block point, then race | race outcome |
| Saved and held | keeper | as today (`saved_held` share, now split by shot speed and height) |
| Saved and parried | palm-contact deflection, then race | race outcome; over the goal line → corner |

### 5.8 Contact physics for deflections (2 fitted constants per contact type)

| Contact | Model | Fitted constants (start value) |
| --- | --- | --- |
| Body block (shots) | Impulse off a body plane. The normal points from the body centre to the ball, with angular spread `κ_b` | restitution `e_b` (0.4), spread `κ_b` |
| Leg deflection (passes) | Same as the body block, contact height ≤ 0.6 m | `e_l` (0.4), `κ_l` |
| Keeper parry | Palm plane. Normal `n = normalize(−v̂_in + λ · d̂_dive)`: keepers push wide, along their dive | `λ` (0.6), restitution `e_k` (0.3) |
| Woodwork | Exact cylinder geometry, post radius 0.06 m | `e_w` (0.6) |
| Heavy touch | Ball leaves at a share `r_h` of its arrival speed, direction spread `κ_h` around the arrival direction | `r_h` (0.35), `κ_h` |

After contact, the engine's existing ball physics (drag, bounce, rolling) flies the deflected ball. Deflected trajectories are precomputed in a table by incoming speed and contact constants, as `launch_table` already does for kicks, then rotated and translated. So a deflection costs a lookup, not an integration.

**Fit, in two layers:**

1. **Tracking contacts (direct, hundreds of events).** Contacts come from the ball track, not from event times: a ball speed change over 3 m/s within 0.08 s with a player within 1.5 m. Three sources on calibration matches: IDSSE (3D, 25 Hz, with event labels `BlockedShot`, `SavedShot`, `ShotWoodWork`, `TacklingGame` matched within ±2 s, because the event-to-tracking sync error is −0.37 ± 1.82 s, MEASURED by the dataset authors); SkillCorner 2024/25 calibration matches (`ball_z`, 10 Hz, with dynamic events); SkillCorner 2019/20 (`z`, 10 Hz, contacts near the goal mouth from the ball track alone). Maximum likelihood on incoming vs. outgoing velocity.
2. **Landing zones (indirect, thousands of events).** The contact model plus ball physics must reproduce, by simulation, the zones of the next action after blocked shots (Wyscout tag 2101) and save attempts in the Wyscout open events (CC BY 4.0, without World Cup 2018 and Euro 2016). The constants are fitted jointly to both layers.

With only 171 shots in IDSSE, blocks and parries alone would leave the constants as rough priors. The two layers make them measured.

### 5.9 Loose-ball race and the goalkeeper state machine

- **Race:** the existing "receiver arrives first" code runs for both teams on the deflected ball path, from `Ŝ(t_contact)` positions **and velocities**. Every player races, so the contest set of §5.5 is all players here. It returns, per playable point, the chance that each team wins the ball there, and the chance that the ball leaves the pitch first.
- **Goalkeeper state machine:** set → reacting (`keeper_reaction`) → step and dive (existing) → airborne until the dive ends → on the ground → get-up delay `T_up` → normal kinematics. We found no published measurement of `T_up`. It is measured on calibration tracking: after a dive, the time until the keeper's speed first exceeds 2 m/s again (IDSSE 25 Hz, plus SkillCorner frames where the keeper is detected). Start value 0.9 s (DEFAULT). If fewer than 15 clean dives exist, it stays a DEFAULT and the writeup says so.
- **Race outcomes:**
  - our team wins at `r`: pass `C` gets `−100 × xT(r)` for that share (we keep the ball); shot `C` gets `−max(100 × P_shot(r), 100 × xT(r))`, where `P_shot(r)` is the engine's own shot `P` from `r` against `Ŝ(t_r)` and the keeper's current state. One level only: the rebound shot's own `C` uses the measured averages, so there is no recursion;
  - the opponent wins at `r`: opponent possession at `r` (§5.10);
  - the ball leaves over the goal line off a defender or the keeper: corner, `−100 × corner_goal_rate` (as today);
  - the ball leaves over a side line: throw-in, `±100 × xT` of the throw-in point for the right team.

### 5.10 New `V` and `C`

`Ŝ(t)` is the predicted scene at time `t` (one sampled future per hidden-state sample, with the contest players of §5.5 on their chase paths).

- **`V` of a pass:**
  `V = min(95, 100 × xT(a) × PC_att(a; Ŝ(t_arr)) × exp(β_v · DB(a; Ŝ(t_arr))) / Z_v(cell))`
  - `DB(a; S)`: defenders in `S` who are not goal-side of `a` and cannot reach the goal-side line within `τ_touch` (DEFAULT 0.4 s, the time of the receiver's first touch).
  - `PC_att(a; S)`: mean attacking pitch control over the 5 m disc around `a`, from `S` with velocities. It measures **space after the reception**, not who gets to the ball (that is already in `P`).
  - `β_v` and `Z_v` are refit on the calibration passes with the same procedure as today, using `Ŝ` (not the true frames), so the normalizer matches what the labels use.
- **Opponent possession at point `r` and time `t`:**
  `cost_opp(r, t) = min(95, 100 × xT_opp(r) × exp(β_c · OOP(r; Ŝ(t))) / Z_c(cell))`
  - `OOP(r; S)`: our outfield players in `S` ahead of `r` who cannot get goal-side of it within 3 s. They start from where they really are when the ball is lost, not from the frame at the pass.
- **`C` of a pass:** the mass-weighted average of the branch values in §5.6, divided by `1 − P`. **Each branch end point keeps its own cost.** There is no mean loss point.
  - `reward.py` rejects a negative `c` on a pass (line 139). Branches where we keep the ball make `C` smaller and, in rare cases, below 0. The pass `C` is floored at 0, and the generator logs how often the floor binds. If it binds on more than 2% of pass options, the contract question in §13 is raised.
- **`C` of a shot:** the mass-weighted average of the branch values in §5.7, as today allowed to be negative. The `ShotOutcomes` shares and `rebound_goal_rate` stop being inputs. They become calibration checks (§9.5).

### 5.11 Answer-key integration and label noise

- Each of the 12 hidden-state samples (§6.2) draws one movement future (scene mode and per-player noise) and 8 deflection samples per loose-ball branch (DEFAULT).
- **Common random numbers:** all options of one decision share the same random draws in each hidden-state sample: the same uniform number picks the scene mode, the same per-player noise, the same deflection seeds. The futures still differ by option, because the ball path differs. The shared draws cancel most of the sampling noise in `EV_best − EV_second`, so the label-noise floor `g_min` (§6.4) stays low and the yield stays high.
- `P_i` follows §9.3. `V_i` and `C_i` use that sample's future. The weighted formulas of §6.2 are unchanged, so `test_answer_key_identity` holds.
- If the yield still drops by more than 10% against the engine without movement, the hidden-state sample count rises from 12 to 24. The generator runs on CPU, so this costs no GPU time.

### 5.12 Speed budget (ESTIMATE, measured in Gate 1c's CPU part)

| Part | Work per 8-option evaluation | Time |
| --- | --- | --- |
| Encoder | 1 pass over ≤ 23 tokens, about 7M FLOPs | < 1 ms |
| Decoder | 6 knots × about 40 queries, one batch | 3–5 ms |
| Kinematic execution | 22 players × 40 queries × 80 steps, vectorized | 1–2 ms |
| Deflections and races | table lookups plus reach-time on about 300 deflected paths | 3–6 ms |

If the total breaks the 20 ms limit, the order of cuts is: 4 deflection samples instead of 8, then 2 interception quantiles instead of 4. The test reports the measured number either way.

---

## 6. Stretch bet: engine lookahead value

**Idea:** xT values a pass by what average teams do next from that cell. The engine can do better: on the predicted scene `Ŝ(t_arr + τ_touch)`, the generator builds the receiver's own options, and the engine labels them.

**Units.** xT counts only our own goals: a lost ball is worth 0 to us, never less. So the lookahead uses the same gross convention:

`V_look(a) = π_hold · V(a) + Σ_j π_j · P_j · V_j`

over the receiver's options `j` plus a "hold" pseudo-option worth §5.10's `V(a)`. `P_j V_j` is the gross value of option `j`: its chance of working times its value if it works. Every term is ≥ 0, so `V_look ≥ 0` and the pass `V` contract in `reward.py` (line 137) holds. The opponent's threat after a turnover stays where it belongs: in the current pass's `C`.

- `π = softmax(P V / T)` over the options plus hold, with `T` and the hold logit fitted so that `π` matches the options real receivers chose on calibration passes. So this is a realistic receiver, not a perfect one.
- One level only: the receiver's options use §5.10's `V` and `C`, not `V_look`.
- Position error compounds over two horizons. The go/no-go measures the result with that error inside it.
- Cost: about 6× engine work per completed-pass branch, on CPU only.
- **Go / no-go:** on the development passes, `V_look` must beat §5.10's `V` on AUC for an own shot within 10 s (paired bootstrap 95% CI above 0). Otherwise it is dropped, and the writeup reports the result.
- Why it is worth trying: for a pass into a crowded box, xT is high, but the receiver's real next options may all be poor. The engine can see that. xT cannot.

---

## 7. Data

### 7.1 Football sources

| Source | Matches | Rate | All 22 players? | Ball height | License | Movement model | Contact fit | Checks |
| --- | --: | --- | --- | --- | --- | --- | --- | --- |
| IDSSE (Bassek et al. 2025), DFL Bundesliga 1 and 2, 2022/23 | 7 | 25 Hz optical (TRACAB Gen5) | Yes | Yes | CC BY 4.0 | Train (6) + inner validation (1) | Yes | Shares, `T_up` |
| SkillCorner Open Data, A-League 2024/25 | 20 folders (README text still says 10) | 10 Hz broadcast | Extrapolated off-camera players, flagged `is_detected` | Yes (`ball_z`) | MIT | Train on the 11 calibration matches, loss masked where `is_detected = false`; 1 of them as inner validation | Yes | Development check on the 3 development matches |
| **SkillCorner Open Data 2019/20 release** (new for the PRD) | 9: champions vs. runners-up of the top 5 European leagues | 10 Hz broadcast | No: about 14 of 22 visible on average; about 95% of identities correct | Yes | MIT | Pretraining only (§7.2) | Near-goal contacts | — |
| Wyscout open events (Pappalardo et al.), without WC 2018 and Euro 2016 | ~1,800 | Events | — | — | CC BY 4.0 | No | Landing zones | Rebound shares |

The SkillCorner 2019/20 release was deleted from the repository's `master` on 2025-10-06. It is still in the git history (commit `1b99d401`, Oct 2020) under the same MIT license.

**Volume (ESTIMATE):** IDSSE has 1,002,644 position frames (MEASURED by the dataset authors), about 6.7 h of play in motion. With the SkillCorner sets, the movement model sees about 27 matches, about 460k anchors at 0.2 s spacing, and about 8M player targets. That is about 4× the 5 training matches of Monte Carlo Pass Search.

### 7.2 Partial visibility in the 2019/20 release

Only about 14 of 22 players are visible per frame, so two things can go wrong: formation slots computed from a partial team, and a defender who covers an invisible runner looks irrational. The rules:

- **Slots per player, not per frame.** A player's slot comes from his own visible frames over the 60 s window (identity from `trackable_object`). A player visible in under 50% of the window gets the "unknown slot" embedding.
- **Windows near the ball must be complete.** A window is used only if every player within 30 m of the ball is visible at the frame and at the target time.
- **Pretrain, then fine-tune.** The 2019/20 data pretrains the model. Fine-tuning uses IDSSE and SkillCorner 2024/25. The 2019/20 data stays only if it lowers the error on the full-visibility IDSSE inner-validation match.

### 7.3 Robot soccer and basketball: same method, own data

The transfer sets (PRD §6.5, M5 and M8) are labeled by the same engine. With this proposal, the engine's movement has two layers: measured kinematics (already per sport in the PRD) and learned intents. Each sport gets its own intent model from the same code:

| Sport | Data | License | Movement in its labels |
| --- | --- | --- | --- |
| Robot soccer (RoboCup Small Size League) | Official match logs (timestamped protobuf from ssl-vision, the game controller, and the vision tracker), the same logs the PRD already parses for M8 | Checked first (ASSUMPTION) | Own intent model, trained on logs not used for the M8 decisions |
| Basketball | NBA SportVU 2015–16 (public GitHub mirrors) | Not verified: no license file found (ASSUMPTION, already in the PRD) | Own intent model if the license check passes; else the calibrated-physics fallback |

If a sport's model cannot be trained, its transfer set uses the calibrated-physics fallback (a fitted off-ball reaction delay and effort share, no learning), and the writeup names the movement method per set. The LLM never sees any of this: it sees only the prompt. So the transfer claim stays the same claim.

### 7.4 Excluded on purpose

| Source | Why it is excluded |
| --- | --- |
| PFF FC / Gradient Sports World Cup 2022 tracking (64 matches) | It would triple our data, but it breaks invariant 1: World Cup data never enters training, and SportD uses the 2022 men's World Cup |
| Metrica sample data (3 matches) | No license file; the README only asks for acknowledgement (as in the PRD) |
| SoccerTrack v2 (10 university matches) | The ball is interpolated in straight lines between annotated events, so the ball-path conditioning would be wrong between anchors. It stays a training-state source as in the PRD |
| TacticGen's 1,432 matches; Ghosting's 100 games; Graph Imputer's 105 matches | Not public |
| Monte Carlo Pass Search code and checkpoints | No license; checkpoint links are `TODO` |

---

## 8. Training plan

- **Windows:** every 0.2 s of in-play time is an anchor frame, and every real kick frame is an anchor too. A horizon is drawn uniformly in [0.2, 4.0] s per anchor and epoch. The ball path and the possession track come from the tracking data of that window. Windows that cross a stoppage are dropped.
- **Kick times from the ball track:** a kick is a ball speed jump with a player within 1.5 m, not an event timestamp (sync error above).
- **Possession track labels:** IDSSE has a `BallPossession` flag per frame. SkillCorner 2024/25 uses its `player_possession` dynamic events. SkillCorner 2019/20 has a `possession` field per frame.
- **Augmentation:** the left–right mirror only (exactly valid). No time reversal: behaviour is not reversible.
- **Optimizer (DEFAULT):** AdamW, learning rate 3e−4, cosine schedule, batch 512, up to 30 epochs, early stopping on the inner-validation matches.
- **Hardware:** the M3 Max (PyTorch MPS, 128 GB). Target ≤ 30 min per run (ESTIMATE). 0 of the 44 planned GPU-hours.
- **Artifacts:** `movement_weights.npz`, a model card with the training matches, and the inner-validation scores. Every label file records the weights' hash next to the `kscev.py` hash (§6.6).

---

## 9. Validation

All of it uses calibration and development matches. The held-out matches are never used (invariant 6).

### 9.1 Step 0 — oracle test (go / no-go)

On every completed pass in the calibration matches, compute `DB` and `PC_att` three ways: today's method, constant velocity, and the **true arrival frame** from tracking. Fit the `β_v` logistic regression (own shot within 10 s, offset `ln(xT × PC)`) for each. Do the same for `C` on real turnovers (opponent shot within 10 s) with the true frame at the interception, and with the true interception point instead of the mean loss point.

- **Go for `V`** if the true-frame `V` beats today's `V` with a paired bootstrap 95% CI above 0. **Go for `C`** on the same rule for `C`. The two are decided separately: interception positions may matter more than arrival positions.
- **No-go on both:** positions do not carry shot information beyond today's terms. Then the movement model is not used for labels, and the event tree (§5.6–5.9) ships on today's movement.

### 9.2 Movement accuracy

On the 3 development matches, at the real arrival time of every real pass and at every real interception, for detected players only: average and final displacement error in metres, per horizon band, per role (keeper, defenders, midfield, forwards). Baselines: static, constant velocity, today's reach-time movement, and calibrated physics. Bars as in §1.1.

### 9.3 `P` with the movement model (decided by data)

On the development passes, compute `P` two ways: today's physics (every defender chases from the frame) and model-based (each defender chases from his predicted state at his reaction time). Compare both with real completion (AUC and Brier). The model-based `P` replaces today's `P` only if it wins on both with paired bootstrap 95% CIs above 0. Otherwise `P` stays physics, and the result goes into the writeup as the measured reason. Either way, Gate 1a (engine `P` against logistic `xPass`) runs on the chosen `P`.

### 9.4 Value gain

On the development passes: AUC of `V` for an own shot within 10 s; on development turnovers: AUC of `C` for an opponent shot within 10 s. Report the share of the oracle gain recovered.

### 9.5 Event-share calibration

On the calibration matches, simulate every real failed pass and real failed shot from its real frame. Compare the simulated shares with the measured shares: clean vs. touched interceptions, loose-ball recovery by team, attacker recovery after blocks and saves (split by attackers within 11 m, the old `ShotOutcomes` table), corners, and out-of-play passes. Each must lie inside the measured 95% CI.

### 9.6 Realism: discriminator and ghost test

- **Discriminator:** a gradient-boosted classifier (offline, like the §6.6 residual probe) gets shape features of an arrival frame: line heights, team width and depth, centroid offsets to the ball, nearest-opponent distances. It tries to tell real frames from predicted frames, with 5-fold cross-validation grouped by match. Bar: AUC ≤ 0.65. Its 20 most confident "fake" frames go to the review queue.
- **Ghost test (blind, about 10 minutes):** in the Gate 1a review tool, 20 calibration scenes. Each shows the frame at the pass and two arrival frames, A and B, in random order: the real one and the predicted one. Each rater picks "which one is real" alone. Accuracy near 50% means the predicted shapes look real.

### 9.7 Counterfactual tests

Real data shows only the played pass. The movement model must also be right after passes nobody played.

- **Causality unit test:** for any two options of one decision, every player's predicted position is identical up to `τ_obs + τ` after the kick.
- **Anticipation probe:** on development passes, measure each defender's predicted displacement toward the real destination and toward a matched unplayed destination (same distance, mirrored angle) in the first 0.6 s. The two must be equal within their 95% CI. A difference shows a leak through the data pipeline.
- **Counterfactual plausibility (blind, about 10 minutes):** 20 calibration scenes, each with the predicted response to one option. For 10 scenes the option is the played pass; for 10 it is an unplayed option. Raters score plausibility from 1 to 5 without knowing which is which. Bar: the unplayed mean is within 0.5 points of the played mean.

### 9.8 Unit tests (`tests/cpu/test_movement.py`, additions to `test_kscev.py`)

- Every predicted position satisfies `reach_time ≤ t + 1e−6` for its player.
- Horizon 0 returns the input frame exactly.
- The mirrored scene gives the mirrored prediction within 1e−9.
- Causality, as in §9.7.
- The PyTorch twin and the NumPy kinematics agree within 1e−4 m.
- Contest players in `Ŝ(t)` sit on the chase paths that `P` used.
- `test_answer_key_identity` still passes.
- A pass whose interception mass is split between two lanes gets the average of the two lane costs, not the cost at the midpoint.
- A touched pass that our team recovers gives a lower `C` than the same pass cleanly intercepted.
- An attacker on the parry line lowers a shot's `C` more than an attacker at the same distance on the edge of the box.
- A keeper on the ground cannot reach a rebound before `T_up` has passed.
- A ball deflected over the goal line by a defender gives a corner.
- A post hit reflects by the cylinder geometry; a reflection into the goal counts as a goal.
- With common random numbers, two identical options get identical labels.
- `V_look ≥ 0` on 1,000 decisions.
- One 8-option evaluation stays ≤ 20 ms (the existing test).

### 9.9 Error analysis (§6.6)

Two new detectors: **movement residual** (the calibration scenes whose predicted arrival shape is farthest from the real one) and the realism discriminator's flags. Both feed the review queue. Every confirmed bug gets a unit test, as the PRD's fix rule says.

---

## 10. Changes to the PRD

| PRD section | Change |
| --- | --- |
| §1.2 | Add: "After a pass or a shot, the other players move as real teams do: a learned model chooses where each wants to go from what he has seen, and physics decides where he can get. The engine follows the ball to where it really ends: arrival, interception, deflection, rebound, or out of play." |
| §6.1 *Player movement around the pass* | Replace with §5.1–5.5 of this document. |
| §6.1 `V`, `C` of a pass | Replace with §5.6 and §5.10. |
| §6.1 `C` of a shot | Replace the fixed shares and the fixed rebound point with §5.7–5.9; the shares become checks. |
| §6.1 Tests | Add §9.8. |
| §6.1 Validation (Gate 1a) | Add the oracle test (§9.1), movement accuracy (§9.2), the `P` comparison (§9.3), value gain (§9.4), event shares (§9.5), and the counterfactual tests (§9.7). |
| §6.2 Sources and answer key | Add the SkillCorner 2019/20 release (movement pretraining only). Add common random numbers (§5.11). Take kick times from the ball track. |
| §6.5 Transfer sets | Add §7.3: per-sport intent models or the stated physics fallback. |
| §6.6 | Add the movement-residual detector and the realism discriminator. |
| §7.2 | No change in GPU-hours: training runs on the M3 Max. |
| §7.3 | Dec 6–7 night: build in 4 parallel sessions (§11). |
| §8 Gate 1a | Add the bars of §1.1. |
| §9 Risks | Replace "Defence shape ignored after the pass" and "Shots undervalued"; add the risks in §12. |
| §11 | Replace "Defence shape through `DefendersBeaten`, not a formation model" with "Movement by learned intents executed by measured kinematics, revealed causally: every position is reachable, and no player anticipates a pass nobody played". Add "One body, one plan: contest players follow the chase path that `P` uses". |

---

## 11. Build plan

GPU time is the only hard budget, and this component uses none of it. The build runs before the GPU runs start, in 4 parallel sessions:

| Session | Work |
| --- | --- |
| **A — movement model** | Training windows and causal masks, PyTorch twin of the kinematics, training on the M3 Max, NumPy port, symmetrized inference, contest-player override, unit tests (§5.1–5.5, §8) |
| **B — event trees** | Contact detection on the ball tracks, two-layer contact fit, deflection tables, pass and shot event trees, loose-ball race, keeper state machine (§5.6–5.9) |
| **C — oracle and fixes** | Oracle test for `V` and `C` (§9.1); kick times from the ball track; the per-point interception cost in `_pass_label` (lines 1091–1099), which is right in every version of this plan, so it goes in first |
| **D — validation harness** | Movement accuracy and the `P` comparison (§9.2–9.3), event shares, discriminator, ghost and counterfactual review scenes, common-random-number check (§9.5–9.7) |

Session A integrates the parts into `V` and `C` (§5.10) when B and C are done; D then runs every check. Labels are generated only after the checks pass. The robot soccer and basketball intent models (§7.3) and the lookahead value (§6) follow, on CPU, while the first GPU runs train.

**Fallbacks (triggered by a failed check, never by the clock):**

| Failed check | Fallback |
| --- | --- |
| Oracle test, `V` and `C` | Event trees ship on today's movement |
| Movement accuracy | Calibrated physics replaces the learned intents |
| Counterfactual tests | Longer `τ_obs`, then the calibrated-physics fallback |
| `P` comparison | `P` stays physics |
| Event shares | Refit the contact constants; if still off, the measured shares stay as inputs |
| Lookahead go/no-go | `V` without lookahead |
| 2019/20 data hurts inner validation | Drop it |

**Ownership:** the other session is implementing the PRD in `kscev.py` now. This change lives in a new module `halo_sport/movement.py` and touches only the value and cost functions of `kscev.py`. One session owns those functions at a time.

---

## 12. Risks

| Risk | Mechanism | Mitigation |
| --- | --- | --- |
| Blurry "average" shapes | A regression model predicts the mean of possible futures, which no real team plays | Joint scene modes, spreads, sampling per hidden state; discriminator and ghost test |
| Anticipation leak | A model that sees the future ball path learns that players "know" where a played pass goes, and applies it to unplayed passes | Causal reveal with `τ_obs`; causality unit test; anticipation probe; blind counterfactual review |
| `P` and `V` disagree about one player | `P` lets a defender chase; the scene for `V` had him hold shape | Contest players follow the chase path in both (§5.5); `P` itself chosen by data (§9.3) |
| Broadcast noise and partial visibility | SkillCorner positions come from video; off-camera players are extrapolated or missing | Masked loss; per-player slots; complete windows near the ball; 2019/20 only for pretraining, kept only if it helps |
| Event sync error | IDSSE events vs. tracking: −0.37 ± 1.82 s (max 27 s) | Kicks and contacts from the ball track, events only as labels within ±2 s |
| Few contact events | 171 IDSSE shots in total | Three tracking sources plus the Wyscout landing-zone layer; DEFAULTs stated when data is too thin |
| Label noise | Sampled futures add variance to `V` and `C` | Common random numbers; 24 hidden-state samples if the yield drops by more than 10% |
| A learned part inside the labeler | Judges may read the labels as less exact | Physics executes every movement; intents are drawn and checked against real frames; weights, model card, and every check are published |
| Speed | More work per option | Encoder once per scene, deflection tables, measured cut order (§5.12) |
| Overfitting | About 27 matches | Small model, mirror augmentation, early stopping on whole held-aside calibration matches |
| Edit conflicts | Another session edits `kscev.py` now | New module; one owner for the value functions |

---

## 13. Side findings outside this component

1. **SkillCorner count.** The repository holds 20 match folders, which agrees with the PRD. The README text still says 10. The tracking files are Git LFS pointers, so download them with LFS.
2. **SkillCorner model values.** The PRD (§6.2, §6.6) says SkillCorner passing options carry "xPass, xThreat, and EPV". The README documents EPV columns (`pass_epv_total` and others) and a five-band `passing_option_ease`. We could not confirm xPass or xThreat; the specification PDF did not decode. Check before Gate 1b.
3. **Decision moments.** The PRD takes "the frame 0.2 s before a real pass". With an event sync error of −0.37 ± 1.82 s in IDSSE, take pass times from the ball track, not from the event file.
4. **Pass `c` contract.** If the floor in §5.10 binds on more than 2% of pass options, the contract "the `c` of a pass is never negative" (`reward.py` line 139) needs a decision.

---

## 14. Questions for review round 2

1. Is `τ_obs` plus the reaction delay `τ` the right causal model, or do players also react to the passer's body before the kick in a way the frame's velocities miss?
2. Is the 0.10 threshold for the contest set (§5.5) right, or should every player race in a sampled way, so that the set is not a hard cut?
3. Are 6 joint scene modes enough?
4. Is the two-layer contact fit (tracking contacts plus simulated Wyscout landing zones) sound, given that Wyscout gives the next action, not the landing point?
5. Should a deflection that our team recovers count against `P` (as proposed: `P` unchanged, the branch lowers `C`), or as a completed pass?
6. Is the gross-value lookahead (§6) the right unit, or should the whole engine move to a net possession value?
7. Is a per-sport intent model the right answer to "same engine in every sport", or should the transfer sets keep one physics-only movement for all three sports?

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
- Bialkowski, Lucey, Carr, Yue, Sridharan, Matthews. *Large-Scale Analysis of Soccer Matches Using Spatiotemporal Tracking Data.* ICDM 2014. [CaltechAUTHORS](https://authors.library.caltech.edu/79274/)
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
- RoboCup Small Size League game logs. [ssl.robocup.org/game-logs](https://ssl.robocup.org/game-logs/)
- NBA SportVU 2015–16 mirror. [NBA-Player-Movements](https://www.github.com/linouk23/NBA-Player-Movements)
- Open football data map. [withqwerty/open-football](https://github.com/withqwerty/open-football); [kloppy](https://github.com/PySport/kloppy)
- Wyscout data glossary: [shot](https://dataglossary.wyscout.com/shot), [save](https://dataglossary.wyscout.com/save)

---

## 16. Review round 1 (Neon / Gemini, Dec 6) and the response

| Review point | Verdict | Change in this version |
| --- | --- | --- |
| Not enough schedule margin for the build | Not a technical point. GPU time is the hard budget, and this component uses 0 GPU-hours; the build runs in parallel sessions before the GPU runs | §11 rewritten as a parallel build; fallbacks trigger on failed checks, not on the clock |
| `V` and `C` carry only 15% of the reward | Wrong. `EV` decides the best option, so `V` and `C` drive `R_choice` (0.50) and the choice check in `R_arith`; they also drive balance, difficulty bands, M2's `V` check, M3, and M9 | §2.4 added |
| `P` unchanged, so real-pass calibration does not improve | Partly right | §9.3: a model-based `P` is measured against physics on the development passes and replaces it only if it wins |
| SportD uses external labels, so a better labeler helps little | Wrong. SportD's VAEP values come from real matches; a labeler closer to real football teaches choices closer to them. Measured by M3 | §2.4 |
| Stochastic futures raise label variance and lower yield | Right | §5.11: common random numbers across options; 24 hidden-state samples if the yield drops by more than 10% |
| A learned labeler weakens the "auditable ground truth" story | Partly right. The labeler already contains data-fitted parts (xT from Wyscout events, fitted `β`, fitted constants). Movement stays physical; only intents are learned, and they are drawn and checked | §4 principle 1; §12 risk row |
| Football movement weights do not apply to basketball and robot soccer | Right | §7.3: per-sport intent models from the same code, or a stated physics fallback |
| Flaw 1: non-causal ball conditioning leaks anticipation | Right, and the most important point | §5.2 causal reveal with `τ_obs`; §9.7 causality test, anticipation probe, blind counterfactual review |
| Flaw 2: frozen `P` contradicts learned movement | Right | §5.5 one body, one plan; §9.3 `P` decided by data |
| Flaw 3a: independent team modes create fake gaps | Right | §5.3 joint scene modes over all 22 players |
| Flaw 3b: partial visibility in 2019/20 distorts slots | Right | §7.2 per-player slots, complete windows near the ball, pretraining only, kept only if it helps |
| Flaw 3c: thin contact data | Right | §5.8 two-layer fit: three tracking sources plus simulated Wyscout landing zones; `T_up` measured from keeper tracks |
| Flaw 4: lookahead mixes net `EV` with gross xT and can go negative | Right | §6 gross units throughout: `V_look ≥ 0`, unit test added |
| Fix the midpoint loss bug now | Right; it was in the proposal | §11 session C, first item |
| Take pass times from the ball track | Right; it was in the proposal | §8, §11 session C |
| Check `C` as well as `V` in the oracle test | It was in the proposal; now decided separately | §9.1 separate go rules for `V` and `C` |
| Defer the movement model until after Dec 10 | Rejected by the project lead | — |
