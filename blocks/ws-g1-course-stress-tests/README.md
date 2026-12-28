# G1 course · Stress tests

How trained G1 policies cope with what they never met: thrown balls, a trap that learns, bad conditions, ground that moves, an unseen course and whole missions, with the energy the motors take

Wire the project's assets to Files (with the projectiles: trap-ball.prop.json and the cardboard box) and the policies of the Learn blocks to Policies. SuperMimic and C-SuperMimic save files of the same name, so C-SuperMimic goes to More policies. Nothing is trained. Traps fire by place: every policy is hit at the same spots, from the same directions. stress.json feeds the dashboard's Results; summary.json is the same without the films; stress.csv has every condition. After: an order only.

An [EsaSim](https://esacode.com/) blueprint block: it runs on a worker, in Python (`backend.py`, `def run(ctx)`).

| | |
|---|---|
| Block | `ws-g1-course-stress-tests` · version 3 |
| Workspace | Gianluca De Novi's workspace |
| Author | Gianluca De Novi |
| Runs on | Any worker, NVIDIA GPU |

## Inputs

| Port | Type | Description |
|---|---|---|
| `files` Files | Files | Several connections. |
| `policies` Policies | Files (pt) | Several connections. |
| `more` More policies | Files (pt) | C-SuperMimic: its file has the same name as SuperMimic's Several connections. Optional. |
| `more2` More policies 2 | Files (pt) | Several connections. Optional. |
| `after` After | Anything | Only an order: this block starts when what is wired here is done Several connections. Optional. |

## Outputs

| Port | Type | Description |
|---|---|---|
| `results` Results | Files (json) | stress.json |
| `summary` Summary | Files (json) | summary.json: every number, no films |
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
