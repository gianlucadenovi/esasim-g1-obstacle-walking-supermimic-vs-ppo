# Plan 5: FastSAC, the fourth method

Written on 26 December 2026, about 10:30 PM Eastern, on the author's go-ahead and before any FastSAC training on the RTX 3070. It fills in the FastSAC part of plan3.md; everything plan3.md says about FastSAC still holds. All results of PPO, SuperMimic and C-SuperMimic were known when this was written.

## The method

Our re-implementation (lib/g1fast.py) of FastSAC (Seo et al., arXiv 2512.01996), not the authors' code. From them: a replay buffer filled by many robots, batches of 8,192, several updates per control step, two distributional critics with layer normalization whose average is used, a learned temperature that starts at 0.001, target entropy 0, discount 0.97, AdamW.

Equal to the other methods: robot, course, observations, the critic's view, actor network, common reward, 60 minutes on the same RTX 3070 with nothing else on it. Like PPO, FastSAC gets the flat start and the single-support bonus. Different from the authors: no mirrored data, actions without a tanh bound.

## Tuning (seed 1, exploratory, at most six trainings of one hour)

First three, fixed now:

- A: the authors' settings, 2,048 robots.
- B: as A with 4,096 robots, and 200 steps of each in the buffer instead of 400, so that the buffer holds the same number of transitions and fits the 8 GB of the card.
- C: as A with discount 0.99, as PPO here.

Up to three more, only if none of A to C reaches 90 % finishes, or to try one clear lesson of the first three. Runs of a few minutes to find programming errors are not trainings and are not counted; they are reported.

Chosen: among the settings whose last test robots finish at least 95 % of the walks, the one that first passes 90 %. If none does, the one that walks furthest, and FastSAC is reported as not having learned the course within this budget.

PPO and SuperMimic were also tuned on seed 1, by short trials; the number of trials of each method is reported.

## Confirmation (seeds 6 to 11)

Six trainings of 60 minutes with the chosen settings, then the same frozen tests (test seed 2000). No test result is looked at before all six are tested. Exact one-sided sign-flip test over the six pairs with the final PPO policies, in this order, stopping at the first that fails at 0.05:

- F1: FastSAC needs less time than PPO to 90 % finishes. A training that never gets there counts as 60 minutes.
- F2: its J50 is not lower than 90 % of PPO's.

Everything else, including any comparison with SuperMimic and C-SuperMimic, is descriptive. If FastSAC does not learn the course in the tuning, the six trainings are not run.

A training counts as undisturbed if nothing else used the GPU; a disturbed one is repeated and that is reported.

## Checks before the tuning (26 December, 10:22 to 10:32 PM)

Two runs of 4 and 3 minutes (run 2155) to find programming errors and to see speed and memory; none were found. They are not trainings and their settings were A and B. In the first, the reward was already positive after 3 minutes. During it another program began to use the GPU: a control step went from 0.15 s to 0.38 s and at the end to 4 s, and the memory in use from 3.6 to 6.9 GB. The buffer of B was halved after this check, before any training. A training is undisturbed if its median time per control step stays within 25 % of the first minutes'.

First start of the tuning (run 2156, 10:36 PM): stopped after about 3 minutes, because another program was slowing the GPU from the first step (0.27 s a control step instead of 0.15 s). The author announced that the card would soon be free. A starts again from zero; this start is not counted as a training.

## Switching between SuperMimic and C-SuperMimic (seeds 6 to 11, exploratory)

Written before these trials. The trials made on seed 1 in the browser's copy of the simulation, repeated for each of seeds 6 to 11 with that seed's own two policies and the same attempts: 30 walks changing from C-SuperMimic to SuperMimic and 30 the other way, at places spread over the course; and 15 walks with 8 kg picked up at 10 m, keeping C-SuperMimic or changing to SuperMimic at that moment. Reported: walks that finish, falls within 1.5 m of the change. No hypothesis test.

Second start of the tuning (run 2160, 10:49 PM): A ran its hour, but another program held the GPU from 10:56 to 11:00 PM, before A had learned the course, and again from 11:32 PM. A had passed 90 % at 16.7 minutes and ended at 100 %. Its median time per step was within the 25 % above, but the lost minutes fall in the very time that is compared, so A is repeated. Decided at midnight, on the author's word that the card is now free, after seeing A's result and before any result of C; of B only the first minutes had been seen. B was stopped there. A, B and C start again from zero; the first A is kept in policies/fastsac-A, is reported, and counts as one of the six trainings.

## Outcome of the tuning (27 December, 3:16 AM), written before any training of seeds 6 to 11

Run 2161, nothing else on the GPU. First 90 % / finishes at the end: A 12.6 min / 100 %; B 14.3 min / 100 %; C 28.3 min / 99.2 %. Chosen by the rule above: A, the authors' settings with 2,048 robots. Four trainings used of the six allowed (the disturbed first A included); no more are made. No stress test of any FastSAC policy has been run.

Confirmation: flow 11, seeds 6 to 11 with A, one after another, then the frozen tests one after another (paper/final/fastsac-N). F1 and F2 as above, by paper/confirm_fast.py, saved before the tests.

## Blending the weights of SuperMimic and C-SuperMimic (seeds 6 to 11, exploratory)

Asked for by the author on 27 December, 8:38 AM; written before these trials. On seed 1 a plain blend of the weights had failed in 36 walks of 36. Now for each of seeds 6 to 11, with that seed's own two policies, 10 walks of the course per setting in the browser build of MuJoCo (trial seeds 500 to 509), no extra load:

- plain blend: every weight, bias and normalisation value is (1 - s) SuperMimic + s C-SuperMimic, s = 0.1, 0.25, 0.5, 0.75, 0.9;
- matched blend: the same after C-SuperMimic's hidden neurons are put in the order that best matches SuperMimic's (permutations only, by weight matching; the policy itself is unchanged, which is checked);
- s = 0 and 1 as controls;
- for comparison, a blend of the two policies' commands instead of their weights, s = 0.25, 0.5, 0.75, without load and with 8 kg.

Reported: walks that finish, distance. The blend is called workable at a setting if at least 90 % of the 60 walks finish. No hypothesis test.
