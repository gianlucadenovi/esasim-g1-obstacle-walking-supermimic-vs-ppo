# Second study plan, frozen before training seeds 6 to 11

Written on 24 December 2026, after the results of seeds 1 to 5 were known and before any policy of seeds 6 to 11 was trained.
It adds to paper/plan.md and changes nothing in it.

## Why, and what is known already
Seeds 2 to 5 supported H1 to H6 in direction, but four pairs cannot reach p < 0.05. We decided to add trainings after seeing those
results. To keep that from biasing the test, **seeds 6 to 11 are analysed on their own**: no p-value uses seeds 1 to 5.
The number of pairs, six, is fixed here. There is no look at the test results before all six pairs are tested, and no pair is added
or left out because of its result.

## Design
As in the first plan: 60 minutes per training on one RTX 3070, nothing else on that GPU, the first method alternating, the same
training code settings, the same tests and test seed (flow 4's block, size 1, seed 2000). A training that ends below 90 % counts as
it is. A training or test that stops for a technical reason (worker, power, driver) is run again with the same seed, and that is reported.

## Tests
Exact sign-flip test on the six paired differences, two-sided, 5 % level (the smallest possible p is 0.031). To limit false positives over
several hypotheses they are tested in this fixed order, each only if the one before passed; after the first failure the rest are descriptive.
1. H2: J50 of random hits is higher for SuperMimic.
2. H3: mean finish rate on moving ground, levels 2 to 4, is higher for SuperMimic.
3. H1: minutes until the test robots pass 90 % are fewer for SuperMimic.
4. H5: positive mechanical work per metre in the trained condition is lower for PPO.
5. H4: share of the course walked with 40 ms of extra delay is higher for PPO.
6. H7 (new, from an unplanned look at seeds 2 to 5): J50 is lower in the policy finally tested than in the policy's snapshot at its first
   pass of 90 %, averaged over the two methods of a pair.

A training that never passes 90 % counts as 60 minutes in H1; a pair with one has no snapshot and H7 is then descriptive.

H6 (the decision method) is reported as before, on its own: share of right choices and mean loss over 36 cases (six pairs, six missions),
against the same rules, "always SuperMimic" included, with a bootstrap interval over pairs.

## Also reported
All values of all pairs, 95 % bootstrap intervals over seeds 6 to 11 alone, and, marked as descriptive, over seeds 2 to 11 together.

## Planned separately
A control in which SuperMimic gets PPO's two training aids (single-support bonus, flat-ground start). Its plan is written before it runs.
