# Plan 3: Compensated SuperMimic and a faster model-free method

Written on 25 December 2026, before any energy training or FastSAC training. Starts only after the tests of seeds 6 to 11 (plan2.md) are finished and written up. The present paper's data, tests and conclusions do not change.

## Question

Each method has a weakness: PPO learns slowly; our SuperMimic does more mechanical work per metre. Can each weakness be reduced without losing the method's strengths?

## Methods compared

1. PPO, as in the paper.
2. SuperMimic, as in the paper (our re-implementation, not the authors' code).
3. Compensated SuperMimic (C-SuperMimic): the same, with energy added to the reward.
4. FastSAC: model-free like PPO, but it reuses its data.

Same robot, course, observations, actor network, 60 minutes of training on the same RTX 3070, and the same frozen stress tests.

## The compensation

- Cost: motor power as the paper defines it, positive mechanical power plus copper loss at kappa = 1. Not mechanical power alone, which could reward stiff, hot motors.
- Price: the cost of SuperMimic's present power (about 520 W) equals 10, 20 or 40 % of the largest positive reward (4.75 per second).
- Schedule: zero until 95 % of training walks finish, then raised in steps over 10 minutes; lowered while fewer than 90 % finish.
- Nothing else changes. The gait clock and the 14 cm foot lift stay. Loosening them is a separate, labelled variant, tried only if the chosen price saves less than 10 %.

## Pilot (exploratory, seed 1, not used for claims)

Three trainings, one for each price. Chosen: the price with the lowest total energy per metre among those that finish at least 95 % of calm walks and keep at least 90 % of SuperMimic's J50 (seed 1). If none qualifies, the smallest price is used and this is reported.

FastSAC: at most six one-hour trainings on seed 1 to make it work on this course. The number of tunings of every method is reported. If it does not reach 90 % finishes, that is reported as a result of this budget, not of the method in general.

## Confirmation (seeds 6 to 11, paired with the existing PPO and SuperMimic policies)

Exact one-sided sign-flip test over the six pairs, in this fixed order, stopping at the first that fails at 0.05:

- C1: C-SuperMimic uses less total energy per metre (kappa = 1) than SuperMimic.
- C2: C-SuperMimic does less mechanical work per metre than SuperMimic.
- C3: its J50 is not lower than 90 % of SuperMimic's.
- C4: on moving ground, levels 2 to 4, it finishes no more than 5 points fewer walks than SuperMimic.
- C5: it reaches 90 % finishes in no more than 1.5 times SuperMimic's time.

FastSAC against PPO, separately: F1, less time to 90 % finishes; F2, J50 not lower than 90 % of PPO's.

Everything else (delay, grip, load, unseen course, missions) is reported without claims. The energy against resilience curve uses the pilot's prices and is labelled exploratory.

## What may not be concluded

Only SuperMimic is given the energy goal. The study can say whether the compensation improves SuperMimic. It cannot say that SuperMimic is more energy-efficient than PPO as a method, since PPO never had that goal. All results are in simulation and the copper loss is an estimate.

No test result of the confirmation is looked at before all six seeds are tested.
