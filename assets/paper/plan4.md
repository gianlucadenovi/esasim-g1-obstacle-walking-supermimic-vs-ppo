# Plan 4: the disturbed PPO trainings and one test run of all policies

Written on 25 December 2026, about 8 PM Eastern, on the author's decision, before any of this was run. The results of the six pairs were already known (paper draft of the same day), so this is a repair, reported as such, not a new confirmation.

## Why

During three trainings of seeds 6 to 11 another program shared the GPU. PPO seed 7 got 189 million steps and PPO seed 8 158 million, where the undisturbed PPO trainings got 259 to 306 million. SuperMimic seed 7 got 26 million instead of 39 to 47.

## What is trained again

PPO seeds 7 and 8, from scratch, with the same seeds, code, settings and 60 minutes on the same RTX 3070 with nothing else on it. They go to policies/seed-7-rerun and policies/seed-8-rerun; the first versions are kept.

SuperMimic seed 7 is not trained again: it learned the course all the same, and keeping a SuperMimic policy that had less training can only work against SuperMimic.

A repeated training counts as undisturbed if it reaches at least 250 million steps. If not, it is started again and that is reported. Whether it learns the course plays no part in this.

## The one test run

When the C-SuperMimic trainings of plan3.md are finished, all policies sit the same frozen tests again (test seed 2000): PPO and SuperMimic of seeds 1 to 11, with the repeated PPO 7 and 8, and C-SuperMimic. The conclusions use this run only. The earlier test results stay in the project, and any claim that differs between the two is named in the paper.

## Analysis

confirm.py as it is, on seeds 6 to 11 (H2, H3, H1, H5, H4 in that order). The paper reports it twice: with the repeated PPO trainings (main) and as first run (in full, next to it). If a hypothesis passes only one of the two, it is not called confirmed.

C-SuperMimic: chosen price, criteria and order of tests as in plan3.md.
