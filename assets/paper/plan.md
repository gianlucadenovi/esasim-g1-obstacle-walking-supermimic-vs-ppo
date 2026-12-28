# Study plan, frozen before the tests of seeds 2 to 5

Written on 24 December 2026, while seed 2 was training and before any policy of seeds 2 to 5 was tested.

## What was already seen
Seed 1 of both methods was trained and tested first. Its results shaped the hypotheses, the strength range of the balls and the levels
of the moving ground, so seed 1 is **exploratory**. Seeds 2 to 5 are **confirmatory**. Every table shows them apart.

## Design
- Two methods (PPO, SuperMimic re-implemented), 60 minutes of training each on one RTX 3070, seeds 1 to 5, one after another. The method
  that goes first alternates from seed 2 on. Nothing else runs on the GPU during a training.
- The policy tested is the best one seen by the 128 test robots during training, for both methods.
- The unit of analysis is the **training seed**, not the walk.

## Hypotheses (direction expected from seed 1)
- H1 Efficiency: SuperMimic's test robots pass 90 % in fewer minutes and fewer simulated steps.
- H2 Impacts: J50 (the ball half survive) is higher for SuperMimic.
- H3 Moving ground: mean finish rate over levels 2 to 4 is higher for SuperMimic.
- H4 Delay: at 40 ms of extra delay the share of the course walked is higher for PPO.
- H5 Energy: positive mechanical work per metre in the trained condition is lower for PPO; with copper loss added, no direction is expected.
- H6 Decision: choosing a policy from the forecast for a mission loses less success than choosing from the trained condition alone.

## Analysis
- For each measure: every seed's value, the mean paired difference (SuperMimic minus PPO) over seeds 2 to 5, a 95 % bootstrap interval
  resampling seeds and then attempts, and in how many seeds the direction held.
- With four confirmatory pairs the smallest two-sided p of an exact sign-flip test is 0.125: no claim of statistical significance is made.
- A hypothesis is called **supported** when the direction holds in all four confirmatory seeds, **mixed** in two or three, **not supported** otherwise.
- All seeds and conditions are reported. A training that ends below 90 % counts as it is and is not repeated.

## Traps and moving ground
Traps fire by place on the course, not by time: same spot, direction, strength and projectile for both policies in the same attempt.
Moving parts start when the robot reaches them, with the same motion for both.

## Energy
Per metre walked, motors only: positive mechanical work, plus copper loss from each motor's torque-speed envelope (R/Kt² = (w0 - wk)/peak).
Braking energy is not recovered. Because the copper coefficient is an estimate, the ranking is also given with it at 0.25, 0.5 and 1.5 times.

## Decision method
Forecast of a policy's success on a mission = its success in the trained condition x the product, over the conditions the mission changes, of the
mean of its measured one-condition curve over the mission's range, relative to the trained condition. No constant is fitted to the missions.
Compared with: choosing by the trained condition, by training time, and by the mean robustness score.
