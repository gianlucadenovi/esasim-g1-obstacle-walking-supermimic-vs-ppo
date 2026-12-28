# ── EsaSim block ──────────────────────────────────────────────────────
# G1 course · Stress tests (ws-g1-course-stress-tests) · version 3 · worker block, Python: def run(ctx)
# How trained G1 policies cope with what they never met: thrown balls, a trap that learns, bad conditions, ground that moves, an unseen course and whole missions, with the energy the motors take
# Workspace: Gianluca De Novi's workspace · Author: Gianluca De Novi
# Saved: 2026-12-27
#
# Inputs   ctx.inputs["id"] is a list of files: .path .name .size .read_text() .read_json()
#   files       Files                     Files · several
#   policies    Files (pt)                Policies · several
#   more        Files (pt)                More policies · several · optional · C-SuperMimic: its file has the same name as SuperMimic's
#   more2       Files (pt)                More policies 2 · several · optional
#   after       Anything                  After · several · optional · Only an order: this block starts when what is wired here is done
# Outputs  ctx.output("id", "name.ext") is the path to write; ctx.write_json / ctx.write_text
#   results     Files (json)              Results · stress.json
#   summary     Files (json)              Summary · summary.json: every number, no films
#   table       Table (csv)               Every condition · stress.csv: method, test, level, measure, value, interval
#   telemetry   Live telemetry            ctx.telemetry("channel", data) while it runs
# Settings ctx.params["key"]
#   which       select    Policy tested = "Best in training" of Best in training | Last
#   size        number    Attempts, times the usual = 1
#   seed        number    Seed = 2000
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
    lib = next((p for p in files if os.path.basename(p) == "g1stress.py"), None)
    if not lib:
        raise RuntimeError("Wire a Project assets block with lib/*.py, the G1, the objects and the projectiles to Files.")
    d = os.path.dirname(lib)
    if d not in sys.path:
        sys.path.insert(0, d)
    for m in [k for k in sys.modules if k.startswith("rl_") or k.startswith("g1")]:
        del sys.modules[m]
    return importlib.import_module("g1stress"), files


def _no_films(x):
    if isinstance(x, dict):
        return {k: _no_films(v) for k, v in x.items() if k not in ("film", "films", "fire_film", "frames")}
    return [_no_films(v) for v in x] if isinstance(x, list) else x


def run(ctx):
    import torch
    X, files = _lib(ctx)
    p = ctx.params
    which = "last" if str(p.get("which") or "").startswith("Last") else "best"
    st, shots, info = {}, {}, {}
    for f in [f for q in ("policies", "more", "more2") for f in (ctx.inputs.get(q) or [])]:
        if f.path.endswith(".pt"):
            s = torch.load(f.path, map_location="cpu", weights_only=False)
            if s.get("format") == X.G.FORMAT:
                if (s.get("eco") or {}).get("share"):          # C-SuperMimic: the same method with a price on energy
                    s["method"] = "csupermimic"
                if s["method"] in st:
                    raise RuntimeError("Two policies of %s came in. Files of the same name overwrite each other: test one training of each method at a time." % s["method"])
                st[s["method"]] = s[which]
                info[s["method"]] = {k: s.get(k) for k in ("seed", "minutes", "env_steps_m", "gpu_energy", "best_in_training", "device")}
                if s.get("snapshots"):
                    shots[s["method"]] = s["snapshots"]
    if not st:
        raise RuntimeError("No policy of a G1 course · Learn block came to Policies.")
    ctx.telemetry("stage", {"stress": True})
    r = X.stress(ctx, files, st, (p.get("backend") or "NVIDIA").lower(), int(p.get("seed") or 2000), float(p.get("size") or 1), ctx.log, shots)
    r["trained"] = info
    ctx.write_json("results", "stress.json", r)
    ctx.write_json("summary", "summary.json", _no_films(r))
    with open(ctx.output("table", "stress.csv"), "w", encoding="utf-8") as f:
        f.write("method,test,level,measure,value,low,high\n")

        def row(*v):
            f.write(",".join("" if x is None else str(x) for x in v) + "\n")

        def walked(m, test, level, x):
            row(m, test, level, "finish_pct", x["finish_pct"], *x["ci"])
            for k in ("progress_pct", "mech_j_m", "copper_j_m", "brake_j_m", "speed_mps"):
                if k in x:
                    row(m, test, level, k, x[k], "", "")
        for m, o in r["methods"].items():
            s = o["shots"]
            row(m, "single ball", "random", "J50_Ns", s["J50"], *(s["J50_ci"] or ["", ""]))
            row(m, "single ball", "random", "J80_Ns", s["J80"], *(s["J80_ci"] or ["", ""]))
            row(m, "single ball", "8 to 25 Ns", "recovery_s", s["recovery_s"], "", "")
            for d in s["by_direction"]:
                row(m, "single ball", "%d deg" % d["deg"], "J50_Ns", d["J50"], *(d["J50_ci"] or ["", ""]))
            for a, w in o["sweeps"].items():
                for x in w["rows"]:
                    walked(m, a, x["level"], x)
            row(m, "all axes", "", "robustness_pct", o["robustness"], *o["robustness_ci"])
            walked(m, "new course", "", o["new_course"])
            for x in o["moving_ground"]["levels"]:
                walked(m, "moving ground", x["level"], x)
            for k, x in o["missions"].items():
                walked(m, "mission", k, x)
        for k, c in r["cross"].items():
            a, m = k.split(">")
            row(m, "trap learned on " + a, "", "J50_Ns", c["J50"], *(c["J50_ci"] or ["", ""]))
    return {m + "_" + k: v for m, o in r["methods"].items() for k, v in (("J50", o["shots"]["J50"]), ("robustness", o["robustness"]), ("new_course", o["new_course"]["finish_pct"]))}
