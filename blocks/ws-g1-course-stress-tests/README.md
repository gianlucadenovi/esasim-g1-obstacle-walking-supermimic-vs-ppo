# G1 course · Stress tests

How trained G1 policies cope with what they never met: balls thrown at them, a trap that learns to topple them, slippery ground, weak motors, noise, delay, speed, load, and an unseen course

Wire the project's assets to Files (with the projectiles: trap-ball.prop.json and the cardboard box) and the policies of the Learn blocks to Policies. Nothing is trained. stress.json feeds the dashboard's Results; stress.csv has every condition.

An [EsaSim](https://esacode.com/) blueprint block: it runs on a worker, in Python (`backend.py`, `def run(ctx)`).

| | |
|---|---|
| Block | `ws-g1-course-stress-tests` · version 1 |
| Workspace | Gianluca De Novi's workspace |
| Author | Gianluca De Novi |
| Runs on | Any worker, NVIDIA GPU |

## Inputs

| Port | Type | Description |
|---|---|---|
| `files` Files | Files | Several connections. |
| `policies` Policies | Files (pt) | Several connections. |

## Outputs

| Port | Type | Description |
|---|---|---|
| `results` Results | Files (json) | stress.json |
| `table` Every condition | Table (csv) | stress.csv: method, test, level, measure, value, interval |

## Settings

| Key | Type | Default | Description |
|---|---|---|---|
| `which` Policy tested | select | `"Best in training"` |  |
| `size` Attempts, times the usual | number | `1` | 1: about 4,000 single balls, 96 walks a condition and 512 walks of the new course for each policy |
| `seed` Seed | number | `2000` |  |
| `backend` Backend | select | `"NVIDIA"` |  |

## Use it in EsaSim

In a workspace, open **Projects > Blocks > New block**, choose this kind of block, copy the ports and settings above and paste the code; or ask an AI assistant connected to EsaSim (MCP) to create it from this folder.
