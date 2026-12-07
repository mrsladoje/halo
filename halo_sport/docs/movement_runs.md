# Movement model runs

Every training attempt of the learned movement model and its inner-validation score. Fit data: the 6 IDSSE and 10
SkillCorner calibration matches. Inner validation: IDSSE J03WR9 and SkillCorner 2006229, whole matches (every
anchor every 1 s plus every kick). Development matches are a checkpoint only, once per candidate; held-out matches are
never read.

Score: `python -m halo_sport.validate_movement --weights <npz>`. FDE 1-3 s is the mean displacement error over every
0.1 s horizon from 1.1 s to 3.0 s, detected players only. `model` is the most likely mode (what `at(t)` returns);
`mean` is the probability-weighted mean of the 6 modes.

## Bars (fixed before any learned result)

PRD Gate 1a: FDE 1-3 s at least 40% below constant velocity and at least 20% below calibrated physics. On the
inner-validation matches that is at most 0.6 x 2.60 = 1.56 m and at most 0.8 x 2.21 = 1.77 m, so 1.56 m binds. On
the development matches session D's bar is at most 1.36 m (constant velocity there is 2.27 m).

## Baselines (inner validation, all 8,452 anchors)

| Source | FDE 1-3 s | ADE 0-3 s | Attackers FDE | Defenders FDE | Goalkeepers FDE |
|---|---|---|---|---|---|
| Static | 4.42 | 3.36 | 4.45 | 4.69 | 2.10 |
| Constant velocity | 2.60 | 1.85 | 2.53 | 2.83 | 1.43 |
| Calibrated physics (lead 2.0 s, pull 0, shift 1.0) | 2.21 | 1.60 | 2.21 | 2.31 | 1.48 |

The first calibrated physics (players run at full effort to their 60 s slot) scored 6.12 m on the kick anchors, worse
than static. Commit 83c648e7 replaced it.

## Session D's inner scope (Gate 1a check 2 harness)

Oracle passes and clean interceptions within 4 s on the same two matches (1,180 events, 14,998 detected-player
positions at 1-3 s): FDE 1-3 s static 3.689, constant velocity 2.073, calibrated physics 1.732. Bar: at most
1.244 m. This scope has fewer open-play runs than all anchors, so its errors are lower.

| Run | FDE 1-3 s | Cut vs constant velocity | ADE 1-3 s | Bands 0-1 / 1-2 / 2-3 / 3-4 s | GK / Def / Mid / Fwd | 2-sigma coverage | Realism AUC | Anticipation gap (95% CI) |
|---|---|---|---|---|---|---|---|---|
| 1 | 1.237 | 40.3% (bar 40%) | 0.551 | 0.440 / 1.024 / 2.147 / 3.313 | 0.879 / 1.205 / 1.285 / 1.301 | 0.881 (bar 0.86 +/- 0.04) | 0.523 (bar 0.541) | -0.0019 m (-0.0039, +0.0001) |

## Runs

| Run | Change | Epochs | FDE 1-3 s model | FDE 1-3 s mean | ADE 0-3 s mean | Att / Def / GK FDE (mean) | Verdict |
|---|---|---|---|---|---|---|---|
| 1 | Width 64, 3+2 layers, 6 modes, tau_obs 0.15 s, NLL + 0.1 velocity L1, WTA epoch 1, lr 3e-4 cosine, batch 512, checkpoint by NLL | 30 | 1.638 | 1.603 | 1.161 | 1.664 / 1.632 / 0.945 | Mode: 26% below physics (bar 20%, pass), 37% below constant velocity (bar 40%, fail). Mean: 27% and 38%. Committed as the first weights |
| 2 | Clean labels (empty horizons skipped, two-detection velocity, exact-row resampling, referees out, 105 x 68 m SkillCorner pitch), loss through the rollout at 5 sigma points plus 0.15 m tracking noise, event windows and involved players weighted 3x, 1 s player history, checkpoint by the most likely mode's 1-3 s FDE on the 2,879 inner event windows (1.581 m at epoch 28) | 30 | see below | see below | see below | see below | Development check 2: passes both FDE bars, fails coverage (0.907, bar 0.86 +/- 0.04). Weights 08497a08 |

Run 1 trained on labels with leaks and false labels that later fixes removed; its numbers do not compare with run 2.
Run 2's inner numbers chose its checkpoint, so they are selection scores, not clean scores.

## Inner validation (run 2)

The 2 inner matches chose run 2's checkpoint, so these are selection scores. FDE 1-3 s and ADE 0-3 s, in metres.

| Anchors | Model | Model mean | Calibrated physics | Constant velocity | Static | ADE model / physics / constant velocity |
|---|---|---|---|---|---|---|
| All (8,453) | 1.559 | 1.512 | 2.210 | 2.601 | 4.418 | 1.121 / 1.604 / 1.851 |
| Kick (1,913) | 1.629 | 1.575 | 2.382 | 2.836 | 4.443 | 1.171 / 1.722 / 2.015 |

The model's FDE is 40.1% below constant velocity and 29.5% below physics on all anchors. 2-sigma coverage of the
mixture covariance (nominal 0.865) at 1 / 2 / 3 / 4 s:

| Covariance | 1 s | 2 s | 3 s | 4 s |
|---|---|---|---|---|
| Reported | 0.915 | 0.911 | 0.845 | 0.779 |
| Simulated (96 draws) | 0.882 | 0.894 | 0.840 | 0.776 |

The ellipses are too wide up to 2 s and too narrow at 4 s, so one scale factor cannot correct them.

### Per-horizon covariance scale

`python -m halo_sport.fit_movement_spread` fits one covariance factor per 0.1 s step on the same inner anchors
(`fitted/movement_spread.json`, tied to the weights by SHA-256): the factor that puts 0.865 of the detected players
inside the 2-sigma ellipse around `at(t)`. It is linear between the steps; the mean predictions do not change. The
factor runs from 0.02 at 0.1 s through 0.70-0.85 at 1-2 s to 1.40 at 4 s. Fitted on one inner match and read on the
other, the coverage at 1-4 s stays between 0.840 and 0.880; below 1 s the two providers differ (0.78 against 0.93 at
0.3 s).

## Development check 2 (run 2)

Session D's check-2 player errors on the 3 development matches (2,043 events, 19,781 detected-player positions at
1-3 s), physics refitted without empty-team horizons (3b13f168). Intervals: 95% match-cluster bootstrap; with 3
matches they span the per-match values.

| Source | FDE 1-3 s | ADE 1-3 s | FDE per match 2006363 / 2007448 / 2007721 |
|---|---|---|---|
| Model (most likely mode) | 1.160 (1.107, 1.233) | 0.521 (0.483, 0.560) | 1.162 / 1.233 / 1.107 |
| Constant velocity | 2.184 (2.092, 2.322) | 0.938 (0.882, 1.007) | 2.174 / 2.322 / 2.092 |
| Calibrated physics | 1.752 (1.675, 1.866) | 0.846 (0.787, 0.912) | 1.745 / 1.866 / 1.675 |

FDE cut: 46.9% (46.6, 47.1) against constant velocity (bar 40%, pass) and 33.8% (33.4, 33.9) against physics (bar
20%, pass). ADE cut: 44.5% and 38.5%. 2-sigma coverage: 0.907 (0.901, 0.915), per match 0.903 / 0.901 / 0.915; bar
0.86 +/- 0.04, fail: the ellipses are too wide.

## Movement-based pass P (check 3 input)

`python -m halo_sport.movement_p --step 2`: every defender starts from his learned-model state at the delay, and the
engine's reaction equals the delay. Two-fold log loss by match on every second SkillCorner calibration pass (4,585
passes), after the fitted pass `P` map.

| Delay (s) | 0.10 | 0.15 | 0.20 | 0.25 | 0.30 | Frame pass P |
|---|---|---|---|---|---|---|
| Mean log loss | 0.306 | 0.310 | 0.311 | 0.312 | 0.312 | 0.300 |

Both folds choose 0.10 s, the edge of the grid. On calibration the movement `P` is worse than the frame pass `P` at
every delay. Fitted value: `fitted/movement_p.json`.

## Run 5 (`arch=v2`, Asymmetric Relational Net, `tau_obs=0.21`, shipped)

Asymmetric Relational Net (`enc=128x4` w/ 22x22 pairwise spatial bias + 42 causal player features + attention mode
pooling; causal ball-path encoder `w=64` + 21 causal player-to-ball relative features + 2-hop decoder spatial
self-attention & causal knot mixing; 705,556 params, 2.66 MB `.npz`), fixed `run_through=1` with `goal_lead=0.0` under
closed-form kinematics, trained in MLX (`multi_horizon` across 8 knot-aligned horizons, `bf16` matmuls, EMA):
- Stage 1 pretrain: 12 epochs on 16 cal + 9 SC2019 matches (327,792 windows) -> inner event FDE 1.398 m.
- Stage 2 clean fine-tune: 16 epochs on 16 cal matches (269,472 windows) -> inner event FDE 1.353 m (`tau_obs=0.15`, dev FDE 0.974 m, Check 7 0.0535 m).
- Stage 3 PRD Check 7 fallback (`tau_obs=0.21` s): 10 epochs on 16 cal matches, epoch-3 checkpoint -> inner event FDE **1.355 m** (`val_nll 2.981`, involved 1-3 s **1.859 m** vs Run 2's 2.270 m).

### Inner validation (`validate_movement`, 8,453 anchors, pure NumPy mirror-averaged)

| Anchors | Model | Model mean | Calibrated physics | Constant velocity | Static | ADE 0-3 s model / physics / CV |
|---|---|---|---|---|---|---|
| All (8,453) | **1.347** | **1.343** | 2.197 | 2.601 | 4.418 | **0.970** / 1.610 / 1.851 |
| Kick (1,913) | **1.394** | **1.393** | 2.354 | 2.836 | 4.443 | — |

2-sigma coverage at 1 / 2 / 3 / 4 s (per-horizon `fitted/movement_spread.json` fitted on inner-val only):
reported `0.865 / 0.865 / 0.865 / 0.865`; simulated 96 draws `0.882 / 0.873 / 0.857 / 0.836`.

### Development Gate 1a checks & downstream utility (clean eval, zero dev fitting)

- **Check 2 (PASS):** Dev FDE 1-3 s = **0.967 m** (vs Run 2's 1.160 m; **55.7%** below CV 2.184 m [bar >= 40%], **45.0%** below physics 1.760 m [bar >= 20%]); bands `0-1 / 1-2 / 2-3 / 3-4 s`: `0.367 / 0.812 / 1.732 / 3.103 m`; 2-sigma coverage = **0.853** (bar `0.86 +/- 0.04`).
- **Check 7 (PASS):** Ball-path response = **`7.1e-22 m`** (`[-4.7e-21, +6.4e-21] m`, bar `< 0.05 m`).
- **Check 3 (FAIL — PRD fallback plain pass P stays):** `delay=0.10` (`movement_p.json` cal log-loss 0.2964 vs 0.2928): `-0.0057 AUC`, `-0.00184 Brier` (halved vs Run 2's `-0.0102 / -0.0027`). Cal-refitting the beta map at `delay=0.10` trims Brier by `0.0001` only (`AUC` unchanged), confirming the gap is intrinsic to backing up defenders at `delay=0.10`.
- **Pass-P stack (OOF):**
  - Calibration LOMO (9,163 passes): `learned` over recal `frame_p` `+0.00468` log-loss (`[+0.00221, +0.00700]`), `+0.00379` AUC (`[+0.00158, +0.00608]`, 2.87x true log-loss gain); `frame+CV+learned` over `frame+CV` `+0.00372` log-loss (`[+0.00176, +0.00560]`), `+0.00201` AUC (`[+0.00004, +0.00382]`).
  - Dev-scored OOF lofted `z > 2 m` (509 passes): `+0.00853` Brier (`[+0.00187, +0.01159]`, 75.1% of true oracle), `+0.00987` AUC (74.7% of true oracle).
- **Scene-value oracle (`scene_value.py`, 18 cal matches, LOMO + 2,000 match-cluster draws):**
  - **V (Added Geometry, Own Shot 10 s):** learned share of true = **`+0.380 [+0.086, +0.695]`** (CI strictly > 0; vs Run 2 `-0.08 [-1.10, +0.34]`, CV `-0.160`).
  - **C (End-Scene, Opp xT Gain 10 s):** learned share of true = **`+0.338 [+0.059, +0.667]`** (CI strictly > 0; vs Run 2 `0.36 [-0.05, +0.80]`).
  - **C (Added Geometry, Opp xT Gain 10 s):** learned share of true = **`+0.291 [+0.025, +0.504]`** (CI strictly > 0).
  - **`fit_value_shape` refit (`closed` + v2):** `beta_v = 0.1806` (+34% vs Run 2's 0.135; beats `frame 0.138` & `physics 0.119`), `beta_c = 0.3561`.
- **Pure-NumPy idle inference latency (8 options x 2 mirror):** `encode = 1.28 ms`, `decode = 7.06 ms`, `encode+decode = 8.34 ms`, `futures (dec + closed rollout) = 8.74 ms` (vs Run 2's `12.68 ms`).
