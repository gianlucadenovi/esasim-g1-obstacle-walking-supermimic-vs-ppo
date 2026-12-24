# G1 course · Final exam

Both trained G1 policies walk the same obstacle course hundreds of times under the same held-out conditions; scores per obstacle, a replay of each and a written comparison

Wire the project's assets to Files, the policies of the two Learn blocks to Policies and their learning curves to Curves. results.json feeds the dashboard; report.md says it in words.

An [EsaSim](https://esacode.com/) blueprint block: it runs on a worker, in Python (`backend.py`, `def run(ctx)`).

| | |
|---|---|
| Block | `ws-g1-course-final-exam` · version 1 |
| Workspace | Gianluca De Novi's workspace |
| Author | Gianluca De Novi |
| Runs on | Any worker, NVIDIA GPU |

## Inputs

| Port | Type | Description |
|---|---|---|
| `files` Files | Files | Several connections. |
| `policies` Policies | Files (pt) | Several connections. |
| `curves` Learning curves | Files (json) | Several connections. Optional. |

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
