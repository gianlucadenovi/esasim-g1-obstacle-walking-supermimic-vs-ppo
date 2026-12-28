# G1 course · Dashboard

Trained G1s side by side, one lane for each method, on the obstacle course, an unseen course and moving ground: live in the page, while learning, in the exam and under stress, with every figure compar

Live: a Telemetry block wired to the Learn, Exam and Stress blocks (channels race, clip, stage). Results: results.json of the exam and stress.json of the stress tests. With neither, it opens "Try it live", which needs the live kit in the project's folder "browser" and no run. The coloured buttons choose which robots are shown.

An [EsaSim](https://esacode.com/) blueprint block: a view that draws in the browser, in JavaScript (`frontend.js`, `function render(ctx)`).

| | |
|---|---|
| Block | `ws-g1-course-dashboard` · version 19 |
| Workspace | Gianluca De Novi's workspace |
| Author | Gianluca De Novi |

## Inputs

| Port | Type | Description |
|---|---|---|
| `live` Live | Stream | Several connections. Optional. |
| `results` Results | Files (json) | Several connections. Optional. |

## Use it in EsaSim

In a workspace, open **Projects > Blocks > New block**, choose this kind of block, copy the ports and settings above and paste the code; or ask an AI assistant connected to EsaSim (MCP) to create it from this folder.
