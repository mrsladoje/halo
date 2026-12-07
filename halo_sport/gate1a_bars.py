"""The bars of the Gate 1a movement and event-tree checks (PRD §6.1 "Movement and event-tree checks", §8).

Fixed from the PRD text before any result was measured. The PRD is a fixed spec and this module is the one home of
the bars. A bar never moves after a result is known: change one only by the project lead's decision, recorded here
with its reason, never after a run. Checks 6 and 7 were redesigned on 2026-12-06 by the project
lead's decision, because constant velocity passed the absolute realism bar and real frame velocities failed the first
anticipation probe; neither bar has been measured on a learned model.
"""

from __future__ import annotations

# Shared statistics.
BOOTSTRAP_DRAWS = 2000
CONFIDENCE = 0.95

# Check 2, movement accuracy. Horizon bands in seconds (lower bound exclusive, upper inclusive).
HORIZON_BANDS = ((0.0, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 4.0))
FDE_BAR_BAND = (1.0, 3.0)
FDE_CUT_VS_CONSTANT_VELOCITY = 0.40  # the model's FDE at 1-3 s is at most 60% of constant velocity's
FDE_CUT_VS_CALIBRATED_PHYSICS = 0.20  # ... and at most 80% of calibrated physics'
COVERAGE_TARGET = 0.86  # share of real positions inside the 2-sigma ellipse
COVERAGE_TOLERANCE = 0.04
ELLIPSE_MAHALANOBIS_SQ = 4.0  # 2 sigma
MAX_HORIZON_S = 4.0

# Check 3, P with the movement model: AUC gain and Brier cut each with a paired bootstrap CI above 0.
# Check 4, value gain: the new V recovers at least this share of the oracle's AUC gain.
VALUE_GAIN_SHARE = 0.50
SHOT_WINDOW_S = 10.0

# Check 6, realism: grouped 5-fold classifier AUC, real arrival frames against predicted ones, on the matches no
# movement model trains on (the 2 inner-validation and the 3 development matches), one fold per match.
REALISM_FOLDS = 5
REALISM_MAX_AUC = 0.65
REALISM_MIN_MARGIN_VS_CONSTANT_VELOCITY = 0.05  # the model's AUC is also at least this far below constant velocity's
GHOST_SCENES = 20

# Check 7, counterfactual tests. Anticipation probe: from one frame, each defender's predicted displacement over the
# window under the played ball path and under the mirrored unplayed path (same distance, mirrored angle); his reaction
# to an option is his displacement minus the mean of the two, projected toward that option's destination. Bar: the
# 95% CI of the mean (played reaction minus unplayed reaction) contains 0.
ANTICIPATION_WINDOW_S = 0.6
PLAUSIBILITY_SCENES = 20  # 10 played, 10 unplayed
PLAUSIBILITY_MAX_GAP = 0.5  # points on the 1-5 scale

# Check 8, label noise: common random numbers cut the Monte Carlo standard error of EV_best - EV_second.
CRN_DECISIONS = 1000
CRN_MIN_CUT = 0.30

# Check 10, speed: mean wall time of one 8-option evaluation on CPU.
SPEED_OPTIONS = 8
SPEED_BUDGET_S = 0.020

# The fallback for each failed check, from the PRD §6.1 table, and the cuts of check 10 in order. ``None``: the PRD
# table names no fallback for that check, so a failure goes to the project lead with the log.
FALLBACKS: dict[int, str | None] = {
    2: "Calibrated physics replaces the learned intents.",
    3: "The pass P (every defender chases from the frame) stays.",
    4: None,
    5: "Refit the contact constants; if the shares are still outside, the measured shares replace the simulated ones.",
    6: None,
    7: "A longer tau_obs, then calibrated physics.",
    8: None,
    9: "V without lookahead.",
    10: "Cut 1: 4 deflection samples instead of 8. Cut 2: 2 interception quantiles instead of 4.",
}
