<!-- esasim: cover -->
![G1 Obstacle Course: Four Ways to Learn to Walk](assets/cover.jpg)
<!-- /esasim: cover -->

# G1 Obstacle Course: Four Ways to Learn to Walk

A **Unitree G1** learns to walk a 25 m course of stairs and obstacles in **MuJoCo**, one hour for each method on the same RTX 3070:

- **PPO**: trial and error in the simulator (model-free).
- **FastSAC**: trial and error too, but it reuses what thousands of robots have lived through (model-free).
- **SuperMimic**: learns a model of the robot's dynamics and trains the policy inside it.
- **C-SuperMimic**: SuperMimic with the motors' energy in its goal.

Then all four are tested where none was trained: an unseen course, ground that moves, thrown balls, a trap that learns, bad conditions and six whole jobs.

## The flows

- **0 · TRY IT LIVE**: open the **View**. The four robots walk in the page, on the obstacle course, the unseen course or the moving ground. Throw balls, change grip, motors, delay or weight. No run needed.
- **1 · TRAIN all four methods**: 60 minutes each, one after another (about 4 h 10 min), with a live view. New policies go to `policies/new`; the paper's are not touched. Run nothing else on the GPU meanwhile.
- **2 · RESULTS: every method on every track**: tests the four saved policies of seed 1 on all tracks. Its **View** replays them side by side with every score.
- **Lab · Pack the policies for live tests**: turns policies into the files flow 0 uses. No GPU.

## Results: six trainings of each method (seeds 6 to 11)

| | PPO | FastSAC | SuperMimic | C-SuperMimic |
|---|---|---|---|---|
| Minutes until 90% of test robots finish | 40.2 | **12.1** | 16.5 | 15.1 |
| Hit that half survive (N·s) | 32.3 | 30.8 | 54.9 | **56.8** |
| Moving ground, levels 2 to 4 | 52% | 29% | 89% | **95%** |
| Unseen course | 57% | 37% | 68% | **87%** |
| Commands 40 ms late: course walked | 46% | 3% | 11% | **47%** |
| 8 kg extra: course walked | 56% | 35% | **87%** | 47% |
| Very slippery ground (grip 0.35): course walked | 53% | 33% | **65%** | 30% |
| Motor energy per metre, estimated | 924 J | 984 J | 923 J | **386 J** |

- All of them finish the training course at least 97% of the time. They differ outside it.
- Learning fast is not the same as being hard to topple: FastSAC learns soonest and falls most easily.
- C-SuperMimic saves 58% of SuperMimic's motor energy without losing resilience to hits. It walks 9% slower and copes worse with heavy loads and very slippery ground.
- No method is best at everything. A forecast from the one-condition tests picked the best of the four in 27 of 36 simulated jobs.

What was tested as a hypothesis, and what is only described, is in the paper.

## What is the same, what is not

Same robot, motors, course, inputs, policy network, common reward, tests and training time. Different: PPO learns with 4,096 robots, the others with 2,048. PPO and FastSAC start on flat ground and get a bonus for standing on one foot at a time; without these PPO only learned to shuffle. Only C-SuperMimic is asked to save energy.

SuperMimic (Liao et al., [arXiv 2610.28480](https://arxiv.org/abs/2610.28480)) and FastSAC (Seo et al., [arXiv 2512.01996](https://arxiv.org/abs/2512.01996)) are **re-implementations**, not the authors' code, on a task that is not theirs.

## Limits

Simulation only: nothing here was tried on a real G1. The copper loss is estimated from each motor's torque-speed curve, so use the energies to compare, not to predict battery life. The policies cannot see projectiles: the tests measure how they take a hit, not how they dodge.

## Files

- `lib/g1race.py`: course, reward, PPO, world model and exam. `lib/g1fast.py`: FastSAC. `lib/g1eco.py`: the energy price. `lib/g1stress.py`: the tests. `lib/g1ground.py`: the moving ground. The other `lib/*.py` are Robot Lab's.
- `policies/`: the trained policies. `paper/`: the plans, the results of each seed, the analysis and the draft paper. `paper/flows-a.json` and `flows-b.json`: the flows behind each run of the paper.
- Blocks: *G1 course · Learn*, *Final exam*, *Stress tests*, *Live kit*, *Dashboard*.

## Credits

Unitree G1 by Unitree Robotics (BSD-3-Clause), via MuJoCo Menagerie. Objects by EsaSim (CC0). MuJoCo and MuJoCo Warp by Google DeepMind (Apache-2.0).

<!-- esasim: files of the project -->

---

An [EsaSim](https://esacode.com/) project of the workspace Gianluca De Novi's workspace (Robotics & manipulation).

### Blueprints in this repository

- [0 · TRY IT LIVE: the four robots on every track](blueprints/0-try-it-live-the-four-robots-on-every-track.json) · 1 block
- [1 · TRAIN all four methods](blueprints/1-train-all-four-methods.json) · 7 blocks
- [2 · RESULTS: every method on every track (seed 1)](blueprints/2-results-every-method-on-every-track-seed-1.json) · 8 blocks · version 3
- [Lab · Pack the policies for live tests](blueprints/lab-pack-the-policies-for-live-tests.json) · 8 blocks · version 5

### Workspace blocks it uses

- [G1 course · Dashboard](blocks/ws-g1-course-dashboard) · version 19
- [G1 course · Learn](blocks/ws-g1-course-learn) · version 4
- [G1 course · Final exam](blocks/ws-g1-course-final-exam) · version 3
- [G1 course · Stress tests](blocks/ws-g1-course-stress-tests) · version 3
- [G1 course · Live kit](blocks/ws-g1-course-live-kit) · version 7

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
- [browser/g1-live.json.gz](assets/browser/g1-live.json.gz) · 5.6 MB
- [browser/mujoco.js.gz](assets/browser/mujoco.js.gz) · 67 KB
- [browser/mujoco.wasm.gz](assets/browser/mujoco.wasm.gz) · 2.6 MB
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
- [covers/5ff4cc6a-158e-4adf-b012-d17bed5d227a.png](assets/covers/5ff4cc6a-158e-4adf-b012-d17bed5d227a.png) · 166 KB
- [crate-plastic_413536033.glb](assets/crate-plastic_413536033.glb) · 4.6 KB
- [crate-plastic_413536033.prop.json](assets/crate-plastic_413536033.prop.json) · 2.5 KB
- and 467 more

Keys pasted in blocks (secret settings) are not saved here, nor are the team and the results of runs.
