# G1 course · Learn

A Unitree G1 learns to walk a course of stairs and obstacles in MuJoCo, with PPO (model-free) or a SuperMimic-style learned world model; same robot, reward and tests for both

Wire the project's assets (lib/*.py, the G1 and the objects) to Files. Method chooses how it learns. After: wire the other method's Learning curve here so they take turns on one GPU instead of sharing it. Live telemetry: race (learning figures), clip (a test robot, for the dashboard), course.

An [EsaSim](https://esacode.com/) blueprint block: it runs on a worker, in Python (`backend.py`, `def run(ctx)`).

| | |
|---|---|
| Block | `ws-g1-course-learn` · version 1 |
| Workspace | Gianluca De Novi's workspace |
| Author | Gianluca De Novi |
| Runs on | Any worker, NVIDIA GPU |

## Inputs

| Port | Type | Description |
|---|---|---|
| `files` Files | Files | lib/*.py, the G1's model, profile, motors and meshes, the objects' .prop.json Several connections. |
| `after` After | Anything | Only an order: this block starts when what is wired here is done Several connections. Optional. |

## Outputs

| Port | Type | Description |
|---|---|---|
| `policy` Policy | Files (pt) | g1_<method>.pt: the best and the last policy (and the world model) |
| `curve` Learning curve | Files (json) | curve_<method>.json |

## Settings

| Key | Type | Default | Description |
|---|---|---|---|
| `method` Method | select | `"PPO"` |  |
| `minutes` Minutes of learning | number | `45` |  |
| `robots` Robots learning at once | number | `0` | 0: 4,096 for PPO, 2,048 for SuperMimic (on a GPU) |
| `seed` Seed | number | `1` |  |
| `backend` Backend | select | `"NVIDIA"` |  |
| `settings` SuperMimic settings | textarea | `""` | JSON, on top of the defaults: lr, horizon, batch, wm_width, wm_batch, wm_steps, wm_updates, pi_updates, env_steps, buffer_steps |

## Use it in EsaSim

In a workspace, open **Projects > Blocks > New block**, choose this kind of block, copy the ports and settings above and paste the code; or ask an AI assistant connected to EsaSim (MCP) to create it from this folder.
