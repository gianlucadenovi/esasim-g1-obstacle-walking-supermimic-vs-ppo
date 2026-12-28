# G1 course · Live kit

Packs trained G1 policies, the robot, its three tracks and MuJoCo for the browser, so the dashboard can simulate them live in the page

Wire the project's assets to Files (library, G1, objects, projectiles) and each training's policies to an input of its own: files of the same name overwrite each other within one input. Keep both outputs in the project's folder "browser": the dashboard's "Try it live" finds them there. No GPU.

An [EsaSim](https://esacode.com/) blueprint block: it runs on a worker, in Python (`backend.py`, `def run(ctx)`).

| | |
|---|---|
| Block | `ws-g1-course-live-kit` · version 7 |
| Workspace | Gianluca De Novi's workspace |
| Author | Gianluca De Novi |
| Runs on | Any worker |

## Inputs

| Port | Type | Description |
|---|---|---|
| `files` Files | Files | Several connections. |
| `policies` Pair 1 | Files (pt) | Several connections. |
| `pair2` Pair 2 | Files (pt) | Several connections. Optional. |
| `pair3` Pair 3 | Files (pt) | Several connections. Optional. |
| `pair4` Pair 4 | Files (pt) | Several connections. Optional. |
| `pair5` Pair 5 | Files (pt) | Several connections. Optional. |
| `pair6` Pair 6 | Files (pt) | Several connections. Optional. |
| `pair7` Pair 7 | Files (pt) | Several connections. Optional. |
| `pair8` Pair 8 | Files (pt) | Several connections. Optional. |
| `pair9` Pair 9 | Files (pt) | Several connections. Optional. |

## Outputs

| Port | Type | Description |
|---|---|---|
| `kit` Kit | Files (gz) | g1-live.json.gz: models, tracks and policies |
| `engine` Engine | Files (gz) | MuJoCo for browsers: mujoco.js.gz, mujoco.wasm.gz |

## Use it in EsaSim

In a workspace, open **Projects > Blocks > New block**, choose this kind of block, copy the ports and settings above and paste the code; or ask an AI assistant connected to EsaSim (MCP) to create it from this folder.
