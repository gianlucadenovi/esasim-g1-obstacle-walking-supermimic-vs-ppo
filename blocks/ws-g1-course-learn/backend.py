# ── EsaSim block ──────────────────────────────────────────────────────
# G1 course · Learn (ws-g1-course-learn) · version 4 · worker block, Python: def run(ctx)
# A Unitree G1 learns to walk a course of stairs and obstacles in MuJoCo, with PPO, FastSAC (both model-free) or a SuperMimic-style learned world model, optionally with energy in the goal; same robot, r
# Workspace: Gianluca De Novi's workspace · Author: Gianluca De Novi
# Saved: 2026-12-27
#
# Inputs   ctx.inputs["id"] is a list of files: .path .name .size .read_text() .read_json()
#   files       Files                     Files · several · lib/*.py, the G1's model, profile, motors and meshes, the objects' .prop.json
#   after       Anything                  After · several · optional · Only an order: this block starts when what is wired here is done
# Outputs  ctx.output("id", "name.ext") is the path to write; ctx.write_json / ctx.write_text
#   policy      Files (pt)                Policy · g1_<method>.pt: the best and the last policy (and the world model)
#   curve       Files (json)              Learning curve · curve_<method>.json
#   telemetry   Live telemetry            ctx.telemetry("channel", data) while it runs
# Settings ctx.params["key"]
#   method      select    Method = "PPO" of PPO | SuperMimic | FastSAC
#   minutes     number    Minutes of learning = 45
#   robots      number    Robots learning at once = 0
#   seed        number    Seed = 1
#   backend     select    Backend = "NVIDIA" of NVIDIA | CPU
#   energy      number    Energy price (SuperMimic) = 0
#   settings    textarea  Settings of SuperMimic or FastSAC = ""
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
    for m in [k for k in sys.modules if k.startswith("rl_") or k in ("g1race", "g1eco", "g1fast")]:
        del sys.modules[m]
    return importlib.import_module("g1race"), files


class _Named:
    """the block's context, with C-SuperMimic's live figures under its own name"""

    def __init__(self, ctx):
        self._c = ctx

    def __getattr__(self, k):
        return getattr(self._c, k)

    def telemetry(self, channel, data):
        if isinstance(data, dict) and data.get("method") == "supermimic":
            data = dict(data, method="csupermimic")
        return self._c.telemetry(channel, data)


def run(ctx):
    import importlib
    import json
    import torch
    G, files = _lib(ctx)
    p = ctx.params
    method = {"PPO": "ppo", "FASTSAC": "fastsac"}.get(str(p.get("method") or "PPO").upper(), "supermimic")
    cfg = json.loads(p["settings"]) if str(p.get("settings") or "").strip() else {}
    share = float(p.get("energy") or 0)
    eco = price = None
    if share > 0:
        if method != "supermimic":
            raise RuntimeError("The energy price is for SuperMimic only.")
        eco = importlib.import_module("g1eco")
        price = eco.install(G, share)
        ctx = _Named(ctx)
        ctx.log("C-SuperMimic: energy price %g of the largest reward, once 95 %% of the test robots finish." % share)
    if method == "fastsac":
        importlib.import_module("g1fast").install(G)
    st, rows = G.train(ctx, files, method, float(p.get("minutes") or 45), int(p.get("robots") or 0), int(p.get("seed") or 1),
                       (p.get("backend") or "NVIDIA").lower(), cfg)
    if eco:
        st = eco.finish(price, st)
        ctx.log("Energy: %s" % json.dumps(st["eco"]))
    torch.save(st, ctx.output("policy", "g1_%s.pt" % method))
    ctx.write_json("curve", "curve_%s.json" % method, {"method": method, "rows": rows, "eco": st.get("eco"), "info": {k: st[k] for k in ("minutes", "env_steps_m", "updates", "device", "robots", "seed", "stopped", "config", "best_in_training")}})
    r = rows[-1] if rows else {}
    ctx.log("Done: %s" % json.dumps(r))
    return {"method": method, "finish_pct": r.get("finish_pct"), "distance_m": r.get("distance_m"), "env_steps_m": r.get("env_steps_m"), "watts": r.get("watts")}
