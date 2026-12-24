# ── EsaSim block ──────────────────────────────────────────────────────
# G1 course · Learn (ws-g1-course-learn) · version 1 · worker block, Python: def run(ctx)
# A Unitree G1 learns to walk a course of stairs and obstacles in MuJoCo, with PPO (model-free) or a SuperMimic-style learned world model; same robot, reward and tests for both
# Workspace: Gianluca De Novi's workspace · Author: Gianluca De Novi
# Saved: 2026-12-24
#
# Inputs   ctx.inputs["id"] is a list of files: .path .name .size .read_text() .read_json()
#   files       Files                     Files · several · lib/*.py, the G1's model, profile, motors and meshes, the objects' .prop.json
#   after       Anything                  After · several · optional · Only an order: this block starts when what is wired here is done
# Outputs  ctx.output("id", "name.ext") is the path to write; ctx.write_json / ctx.write_text
#   policy      Files (pt)                Policy · g1_<method>.pt: the best and the last policy (and the world model)
#   curve       Files (json)              Learning curve · curve_<method>.json
#   telemetry   Live telemetry            ctx.telemetry("channel", data) while it runs
# Settings ctx.params["key"]
#   method      select    Method = "PPO" of PPO | SuperMimic
#   minutes     number    Minutes of learning = 45
#   robots      number    Robots learning at once = 0
#   seed        number    Seed = 1
#   backend     select    Backend = "NVIDIA" of NVIDIA | CPU
#   settings    textarea  SuperMimic settings = ""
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


def run(ctx):
    import json
    import torch
    G, files = _lib(ctx)
    p = ctx.params
    method = "ppo" if str(p.get("method") or "PPO").upper() == "PPO" else "supermimic"
    cfg = json.loads(p["settings"]) if str(p.get("settings") or "").strip() else {}
    st, rows = G.train(ctx, files, method, float(p.get("minutes") or 45), int(p.get("robots") or 0), int(p.get("seed") or 1),
                       (p.get("backend") or "NVIDIA").lower(), cfg)
    torch.save(st, ctx.output("policy", "g1_%s.pt" % method))
    ctx.write_json("curve", "curve_%s.json" % method, {"method": method, "rows": rows, "info": {k: st[k] for k in ("minutes", "env_steps_m", "updates", "device", "robots", "seed", "stopped", "config", "best_in_training")}})
    r = rows[-1] if rows else {}
    ctx.log("Done: %s" % json.dumps(r))
    return {"method": method, "finish_pct": r.get("finish_pct"), "distance_m": r.get("distance_m"), "env_steps_m": r.get("env_steps_m")}
