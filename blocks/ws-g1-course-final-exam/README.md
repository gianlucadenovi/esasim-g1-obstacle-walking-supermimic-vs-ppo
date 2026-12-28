# G1 course · Final exam

Trained G1 policies walk the same obstacle course hundreds of times under the same held-out conditions; scores per obstacle, a replay of each and a written comparison

Wire the project's assets to Files, the policies of the Learn blocks to Policies and their learning curves to Curves. SuperMimic and C-SuperMimic save files of the same name, so C-SuperMimic's policy and curve go to More. results.json feeds the dashboard; report.md says it in words.

An [EsaSim](https://esacode.com/) blueprint block: it runs on a worker, in Python (`backend.py`, `def run(ctx)`).

| | |
|---|---|
| Block | `ws-g1-course-final-exam` · version 3 |
| Workspace | Gianluca De Novi's workspace |
| Author | Gianluca De Novi |
| Runs on | Any worker, NVIDIA GPU |

## Inputs

| Port | Type | Description |
|---|---|---|
| `files` Files | Files | Several connections. |
| `policies` Policies | Files (pt) | Several connections. |
| `curves` Learning curves | Files (json) | Several connections. Optional. |
| `more` More policies and curves | Files (pt, json) | C-SuperMimic: its files have the same names as SuperMimic's Several connections. Optional. |
| `more2` More policies and curves 2 | Files (pt, json) | Several connections. Optional. |

## Outputs

| Port | Type | Description |
|---|---|---|
| `results` Results | Files (json) | results.json: scores, curves and replays |
| `table` Score table | Table (csv) |  |
| `report` Report | Text (md) |  |

## Settings

| Key | Type | Default | Description |
|---|---|---|---|
| `attempts` Attempts each | number | `512` |  |
| `which` Policy tested | select | `"Best in training"` |  |
| `seed` Seed | number | `1000` |  |
| `backend` Backend | select | `"NVIDIA"` |  |

## Use it in EsaSim

In a workspace, open **Projects > Blocks > New block**, choose this kind of block, copy the ports and settings above and paste the code; or ask an AI assistant connected to EsaSim (MCP) to create it from this folder.
