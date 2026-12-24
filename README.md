<!-- esasim: cover -->
![G1 obstacle walking: SuperMimic vs PPO](assets/cover.jpg)
<!-- /esasim: cover -->

# G1 obstacle course: SuperMimic vs PPO

A **Unitree G1** learns to walk a 25 m course of stairs and obstacles in **MuJoCo**, twice, on the same GPU for the same time: once with **PPO** (model-free) and once with a **SuperMimic-style learned world model** (model-based). Then both policies sit the same exam, and a dashboard shows the race and the comparison.

## See it

Open **1 · Train and compare**, press **View**. While a run goes on, the dashboard shows test walks and learning curves live; when it ends, the final race. **Sound on** plays each robot's footsteps and falls. The robot, its motors and every object come from the **EsaSim marketplace** (Unitree G1 1.6, Robot training objects 1.1).

## The course

Speed bump, rough tiles, ramp bridge (40 cm up), 10 cm hurdle, stair bridge (4 steps of 15 cm up and down), 15 cm kerb, stepping stones, step pyramid (4 steps of 12 cm). Finish at 25 m.

## What is the same, what is not

| | PPO | SuperMimic |
|---|---|---|
| Learns from | the return of tries with random variation | gradients through a learned model of the robot's dynamics |
| Robots at once | 4,096 | 2,048 |
| Policy network, inputs, robot, motors, course, exam, training time | same | same |
| Reward | common reward + a bonus for standing on one foot at a time | common reward |
| Where it starts | flat ground first, obstacles once it steps in rhythm | all along the course from the first second |

PPO's two extras are the marketplace's own way of training the G1 with PPO. Without them it only learned to shuffle in our trials. SuperMimic did not need them.

The policies read the robot's own sensors and a 45-point map of the ground around it (with noise). 128 more robots always run the test from the start line and draw the learning curves.

**This is a re-implementation**, not the authors' code. The method of Liao et al., *SuperMimic* ([arXiv 2610.28480](https://arxiv.org/abs/2610.28480)), was made for imitating motion capture. Here it follows a speed command over obstacles, so the ground under the feet was added to the world model, reward and falls are computed from the imagined state, and networks and batches are smaller to fit 8 GB.

## Run it

1. **Compute**: select a worker with an NVIDIA GPU (8 GB is enough).
2. Run **1 · Train and compare**. PPO learns first, then SuperMimic, then the exam. **Minutes of learning** on each Learn block sets how long; keep them equal for a fair comparison. Set the run's **Stop after** above the total.
3. The policies are kept in `policies/`.

**Lab · Quick trials** is for trying settings.

## Reading the result

One training of each method with one seed: small differences may be luck. Change **Seed** on both Learn blocks and run again to see how much the result moves. Simulation only: nothing here was tried on a real G1.

## Files

- `lib/g1race.py`: course, reward, PPO loop, world model and exam. The other `lib/*.py` are Robot Lab's.
- Blocks: *G1 course · Learn*, *G1 course · Final exam*, *G1 course · Dashboard*.

## Credits

Unitree G1 by Unitree Robotics (BSD-3-Clause), via MuJoCo Menagerie. Objects by EsaSim (CC0). MuJoCo and MuJoCo Warp by Google DeepMind (Apache-2.0).

<!-- esasim: files of the project -->

---

An [EsaSim](https://esacode.com/) project of the workspace Gianluca De Novi's workspace (Robotics & manipulation).

### Blueprints in this repository

- [1 · Train and compare (SuperMimic vs PPO)](blueprints/1-train-and-compare-supermimic-vs-ppo.json) · 8 blocks · version 2
- [2 · Exam and stress tests (saved policies)](blueprints/2-exam-and-stress-tests-saved-policies.json) · 6 blocks · version 1
- [Lab · Quick trials](blueprints/lab-quick-trials.json) · 2 blocks · version 6

### Workspace blocks it uses

- [G1 course · Learn](blocks/ws-g1-course-learn) · version 1
- [G1 course · Final exam](blocks/ws-g1-course-final-exam) · version 1
- [G1 course · Stress tests](blocks/ws-g1-course-stress-tests) · version 1
- [G1 course · Dashboard](blocks/ws-g1-course-dashboard) · version 11

### Assets

The files the project's views draw with (3D models, textures, sounds), in [assets/](assets/):

- [LICENSE_357564211](assets/LICENSE_357564211) · 1.5 KB
- [armchair_413536033.glb](assets/armchair_413536033.glb) · 3.9 KB
- [armchair_413536033.prop.json](assets/armchair_413536033.prop.json) · 2.2 KB
- [armchair_413536033.webp](assets/armchair_413536033.webp) · 44 KB
- [armchair_413536033.xml](assets/armchair_413536033.xml) · 1.0 KB
- [balance-beam_413536033.glb](assets/balance-beam_413536033.glb) · 4.7 KB
- [balance-beam_413536033.prop.json](assets/balance-beam_413536033.prop.json) · 2.2 KB
- [balance-beam_413536033.webp](assets/balance-beam_413536033.webp) · 54 KB
- [balance-beam_413536033.xml](assets/balance-beam_413536033.xml) · 1017 B
- [barrel-drum_413536033.glb](assets/barrel-drum_413536033.glb) · 19 KB
- [barrel-drum_413536033.prop.json](assets/barrel-drum_413536033.prop.json) · 1.3 KB
- [barrel-drum_413536033.webp](assets/barrel-drum_413536033.webp) · 46 KB
- [barrel-drum_413536033.xml](assets/barrel-drum_413536033.xml) · 522 B
- [bench-park_413536033.glb](assets/bench-park_413536033.glb) · 4.1 KB
- [bench-park_413536033.prop.json](assets/bench-park_413536033.prop.json) · 1.9 KB
- [bench-park_413536033.webp](assets/bench-park_413536033.webp) · 43 KB
- [bench-park_413536033.xml](assets/bench-park_413536033.xml) · 820 B
- [block-obstacle-30-cm_413536033.glb](assets/block-obstacle-30-cm_413536033.glb) · 1.8 KB
- [block-obstacle-30-cm_413536033.prop.json](assets/block-obstacle-30-cm_413536033.prop.json) · 1.4 KB
- [block-obstacle-30-cm_413536033.webp](assets/block-obstacle-30-cm_413536033.webp) · 21 KB
- [block-obstacle-30-cm_413536033.xml](assets/block-obstacle-30-cm_413536033.xml) · 511 B
- [bollard_413536033.glb](assets/bollard_413536033.glb) · 11 KB
- [bollard_413536033.prop.json](assets/bollard_413536033.prop.json) · 1.3 KB
- [bollard_413536033.webp](assets/bollard_413536033.webp) · 54 KB
- [bollard_413536033.xml](assets/bollard_413536033.xml) · 448 B
- [box-cardboard-30_413536033.glb](assets/box-cardboard-30_413536033.glb) · 3.4 KB
- [box-cardboard-30_413536033.prop.json](assets/box-cardboard-30_413536033.prop.json) · 1.3 KB
- [box-cardboard-30_413536033.webp](assets/box-cardboard-30_413536033.webp) · 24 KB
- [box-cardboard-30_413536033.xml](assets/box-cardboard-30_413536033.xml) · 553 B
- [box-cardboard-50_413536033.glb](assets/box-cardboard-50_413536033.glb) · 3.3 KB
- [box-cardboard-50_413536033.prop.json](assets/box-cardboard-50_413536033.prop.json) · 1.4 KB
- [box-cardboard-50_413536033.webp](assets/box-cardboard-50_413536033.webp) · 26 KB
- [box-cardboard-50_413536033.xml](assets/box-cardboard-50_413536033.xml) · 566 B
- [bucket_413536033.glb](assets/bucket_413536033.glb) · 11 KB
- [bucket_413536033.prop.json](assets/bucket_413536033.prop.json) · 1.6 KB
- [bucket_413536033.webp](assets/bucket_413536033.webp) · 25 KB
- [bucket_413536033.xml](assets/bucket_413536033.xml) · 681 B
- [cabinet-drawers_413536033.glb](assets/cabinet-drawers_413536033.glb) · 9.2 KB
- [cabinet-drawers_413536033.prop.json](assets/cabinet-drawers_413536033.prop.json) · 1.4 KB
- [cabinet-drawers_413536033.webp](assets/cabinet-drawers_413536033.webp) · 48 KB
- [cabinet-drawers_413536033.xml](assets/cabinet-drawers_413536033.xml) · 550 B
- [chair-office_413536033.glb](assets/chair-office_413536033.glb) · 35 KB
- [chair-office_413536033.prop.json](assets/chair-office_413536033.prop.json) · 5.0 KB
- [chair-office_413536033.webp](assets/chair-office_413536033.webp) · 54 KB
- [chair-office_413536033.xml](assets/chair-office_413536033.xml) · 2.8 KB
- [chair-wood_413536033.glb](assets/chair-wood_413536033.glb) · 6.7 KB
- [chair-wood_413536033.prop.json](assets/chair-wood_413536033.prop.json) · 3.3 KB
- [chair-wood_413536033.webp](assets/chair-wood_413536033.webp) · 54 KB
- [chair-wood_413536033.xml](assets/chair-wood_413536033.xml) · 1.8 KB
- [cinder-blocks-row_413536033.glb](assets/cinder-blocks-row_413536033.glb) · 4.6 KB
- [cinder-blocks-row_413536033.prop.json](assets/cinder-blocks-row_413536033.prop.json) · 2.7 KB
- [cinder-blocks-row_413536033.webp](assets/cinder-blocks-row_413536033.webp) · 40 KB
- [cinder-blocks-row_413536033.xml](assets/cinder-blocks-row_413536033.xml) · 1.3 KB
- [covers/52c3bb64-04c6-40c2-99a8-bb46561cfb6f.png](assets/covers/52c3bb64-04c6-40c2-99a8-bb46561cfb6f.png) · 147 KB
- [crate-plastic_413536033.glb](assets/crate-plastic_413536033.glb) · 4.6 KB
- [crate-plastic_413536033.prop.json](assets/crate-plastic_413536033.prop.json) · 2.5 KB
- [crate-plastic_413536033.webp](assets/crate-plastic_413536033.webp) · 27 KB
- [crate-plastic_413536033.xml](assets/crate-plastic_413536033.xml) · 1.2 KB
- [desk-office_413536033.glb](assets/desk-office_413536033.glb) · 7.8 KB
- [desk-office_413536033.prop.json](assets/desk-office_413536033.prop.json) · 2.2 KB
- and 283 more

Keys pasted in blocks (secret settings) are not saved here, nor are the team and the results of runs.
