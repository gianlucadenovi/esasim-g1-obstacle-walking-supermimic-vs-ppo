# G1 course · Dashboard

Two G1s race side by side over the obstacle course in 3D, and take balls thrown at them, with sound; learning curves, scores per obstacle, stress tests and the verdict

Wire a Telemetry block (channels race, clip, stage) with the Learn, Final exam and Stress tests blocks to Live, and the Results of the exams and of the stress tests to Results (as many as you like: each shows as soon as it is there). The robot and the objects are drawn from the project's assets (marketplace models). Click an obstacle on the course map to jump to it; drag the 3D view to turn, Ctrl or Shift and the wheel to zoom. Sound on: footsteps, hits and falls (SuperMimic on the left, PPO on the right).

An [EsaSim](https://esacode.com/) blueprint block: a view that draws in the browser, in JavaScript (`frontend.js`, `function render(ctx)`).

| | |
|---|---|
| Block | `ws-g1-course-dashboard` · version 11 |
| Workspace | Gianluca De Novi's workspace |
| Author | Gianluca De Novi |

## Inputs

| Port | Type | Description |
|---|---|---|
| `live` Live | Stream | Several connections. Optional. |
| `results` Results | Files (json) | Several connections. Optional. |

## Use it in EsaSim

In a workspace, open **Projects > Blocks > New block**, choose this kind of block, copy the ports and settings above and paste the code; or ask an AI assistant connected to EsaSim (MCP) to create it from this folder.
