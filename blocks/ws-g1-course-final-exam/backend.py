# ── EsaSim block ──────────────────────────────────────────────────────
# G1 course · Final exam (ws-g1-course-final-exam) · version 3 · worker block, Python: def run(ctx)
# Trained G1 policies walk the same obstacle course hundreds of times under the same held-out conditions; scores per obstacle, a replay of each and a written comparison
# Workspace: Gianluca De Novi's workspace · Author: Gianluca De Novi
# Saved: 2026-12-27
#
# Inputs   ctx.inputs["id"] is a list of files: .path .name .size .read_text() .read_json()
#   files       Files                     Files · several
#   policies    Files (pt)                Policies · several
#   curves      Files (json)              Learning curves · several · optional
#   more        Files (pt, json)          More policies and curves · several · optional · C-SuperMimic: its files have the same names as SuperMimic's
#   more2       Files (pt, json)          More policies and curves 2 · several · optional
# Outputs  ctx.output("id", "name.ext") is the path to write; ctx.write_json / ctx.write_text
#   results     Files (json)              Results · results.json: scores, curves and replays
#   table       Table (csv)               Score table
#   report      Text (md)                 Report
#   telemetry   Live telemetry            ctx.telemetry("channel", data) while it runs
# Settings ctx.params["key"]
#   attempts    number    Attempts each = 512
#   which       select    Policy tested = "Best in training" of Best in training | Last
#   seed        number    Seed = 1000
#   backend     select    Backend = "NVIDIA" of NVIDIA | CPU
# Runs on  Any worker, NVIDIA GPU. Return a dict to fill the "result" output.
# Packages torch, mujoco>=3.3,<4, mujoco-warp>=3.5,<4, warp-lang (installed by the worker with pip when missing)
# EsaSim rewrites these lines from the block's definition each time it is saved: change the definition, not them.
# ── end of EsaSim block header ────────────────────────────────────────

def _lib(ctx):
    """the project's library (assets/lib), as wired in for this run"""
    import importlib
    import os
    import sys
    files = [f.path for f in (ctx.inputs.get("files") or [])]
    lib = next((p for p in files if os.path.basename(p) == "g1race.py"), None)
    if not lib:
        raise RuntimeError("Wire a Project assets block with lib/*.py, the G1 and the objects to Files.")
    d = os.path.dirname(lib)
    if d not in sys.path:
        sys.path.insert(0, d)
    for m in [k for k in sys.modules if k.startswith("rl_") or k == "g1race"]:
        del sys.modules[m]
    return importlib.import_module("g1race"), files


NAMES = {"supermimic": "SuperMimic", "csupermimic": "C-SuperMimic", "ppo": "PPO", "fastsac": "FastSAC"}


def run(ctx):
    import torch
    G, files = _lib(ctx)
    p = ctx.params
    which = "last" if str(p.get("which") or "").startswith("Last") else "best"
    st = {}
    for f in [f for q in ("policies", "more", "more2") for f in (ctx.inputs.get(q) or [])]:
        if f.path.endswith(".pt"):
            s = torch.load(f.path, map_location="cpu", weights_only=False)
            if s.get("format") == G.FORMAT:
                if (s.get("eco") or {}).get("share"):          # C-SuperMimic: the same method with a price on energy
                    s["method"] = "csupermimic"
                if s["method"] in st:
                    raise RuntimeError("Two policies of %s came in. Files of the same name overwrite each other: test one training of each method at a time." % s["method"])
                st[s["method"]] = s
    if not st:
        raise RuntimeError("No policy of a G1 course · Learn block came to Policies.")
    ctx.telemetry("stage", {"exam": True})
    out, course = G.race_test(ctx, files, {m: s[which] for m, s in st.items()}, int(p.get("attempts") or 512), (p.get("backend") or "NVIDIA").lower(), int(p.get("seed") or 1000), ctx.log)
    curves = {}
    for f in [f for q in ("curves", "more", "more2") for f in (ctx.inputs.get(q) or [])]:
        if f.path.endswith(".json"):
            j = f.read_json()
            if isinstance(j, dict) and j.get("method"):
                curves["csupermimic" if (j.get("eco") or {}).get("share") else j["method"]] = j
    res = {"format": "g1race.results/1", "course": course, "methods": {}}
    for m, o in out.items():
        s = st[m]
        info = {k: s.get(k) for k in ("minutes", "env_steps_m", "updates", "device", "robots", "seed")}
        res["methods"][m] = {"scores": o["scores"], "replay": o["replay"], "info": info, "rows": (curves.get(m) or {}).get("rows") or []}
    ctx.write_json("results", "results.json", res)
    order = [m for m in NAMES if m in res["methods"]]
    S = [res["methods"][m]["scores"] for m in order]
    I = [res["methods"][m]["info"] for m in order]
    val = lambda x: "" if x is None else x   # noqa: E731
    lines = [("Finishes the course (%)", [s["finish_pct"] for s in S]), ("Average distance (m)", [s["distance_m"] for s in S]), ("Time to finish (s)", [s["finish_time_s"] for s in S]),
             ("Off the speed asked (m/s)", [s["speed_error_mps"] for s in S]), ("Motor energy per metre (J)", [s["energy_j_per_m"] for s in S]), ("Feet sliding (m/s)", [s["slide_mps"] for s in S]),
             ("Training time (min)", [round(i["minutes"], 1) for i in I]), ("Steps simulated (million)", [round(i["env_steps_m"], 1) for i in I]), ("Robots learning at once", [i["robots"] for i in I])]
    lines += [("Clears: " + S[0]["obstacles"][k]["title"] + " (% of attempts)", [s["obstacles"][k]["overall_pct"] for s in S]) for k in range(len(S[0]["obstacles"]))]
    with open(ctx.output("table", "scores.csv"), "w", encoding="utf-8") as f:
        f.write(",".join(["measure"] + [NAMES[m] for m in order]) + "\n")
        for t, v in lines:
            f.write(",".join([t] + [str(val(x)) for x in v]) + "\n")
    md = ["# G1 obstacle course: " + " vs ".join(NAMES[m] for m in order), "", "%d attempts each, from the start line, on held-out seeds, with noisy sensors, uneven motors and one shove." % S[0]["attempts"], "",
          "| | " + " | ".join(NAMES[m] for m in order) + " |", "|---|" + "---|" * len(order)] + ["| %s | %s |" % (t, " | ".join(str(val(x)) for x in v)) for t, v in lines]
    ctx.write_text("report", "report.md", "\n".join(md) + "\n")
    return {NAMES[m]: s["finish_pct"] for m, s in zip(order, S)}
