# ── EsaSim block ──────────────────────────────────────────────────────
# G1 course · Live kit (ws-g1-course-live-kit) · version 7 · worker block, Python: def run(ctx)
# Packs trained G1 policies, the robot, its three tracks and MuJoCo for the browser, so the dashboard can simulate them live in the page
# Workspace: Gianluca De Novi's workspace · Author: Gianluca De Novi
# Saved: 2026-12-27
#
# Inputs   ctx.inputs["id"] is a list of files: .path .name .size .read_text() .read_json()
#   files       Files                     Files · several
#   policies    Files (pt)                Pair 1 · several
#   pair2       Files (pt)                Pair 2 · several · optional
#   pair3       Files (pt)                Pair 3 · several · optional
#   pair4       Files (pt)                Pair 4 · several · optional
#   pair5       Files (pt)                Pair 5 · several · optional
#   pair6       Files (pt)                Pair 6 · several · optional
#   pair7       Files (pt)                Pair 7 · several · optional
#   pair8       Files (pt)                Pair 8 · several · optional
#   pair9       Files (pt)                Pair 9 · several · optional
# Outputs  ctx.output("id", "name.ext") is the path to write; ctx.write_json / ctx.write_text
#   kit         Files (gz)                Kit · g1-live.json.gz: models, tracks and policies
#   engine      Files (gz)                Engine · MuJoCo for browsers: mujoco.js.gz, mujoco.wasm.gz
#   telemetry   Live telemetry            ctx.telemetry("channel", data) while it runs
# Settings ctx.params["key"]
#   (none)
# Runs on  Any worker. Return a dict to fill the "result" output.
# Packages torch, mujoco>=3.3,<4 (installed by the worker with pip when missing)
# EsaSim rewrites these lines from the block's definition each time it is saved: change the definition, not them.
# ── end of EsaSim block header ────────────────────────────────────────

"""Packs the trained policies, the G1 and its courses, and MuJoCo itself (WebAssembly), so the dashboard can simulate them live in the page."""


def _lib(ctx):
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
    return importlib.import_module("g1stress"), importlib.import_module("g1ground"), files


def _light(files):
    """the robot's display meshes (20 MB; they touch nothing and weigh nothing in the model) swapped for a tiny one: the page draws the G1 by itself"""
    import os
    import shutil
    import struct
    import tempfile
    d = tempfile.mkdtemp()
    V = [(0, 0, 0), (.01, 0, 0), (0, .01, 0), (0, 0, .01)]
    T = b"".join(struct.pack("<12fH", 0, 0, 0, *V[a], *V[b], *V[e], 0) for a, b, e in ((0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)))
    out = []
    for p in files:
        n = os.path.basename(p)
        if n.lower().endswith((".stl", ".obj")):
            p = os.path.join(d, n)
            with open(p, "wb") as f:
                f.write(b"\0" * 80 + struct.pack("<I", 4) + T if n.lower().endswith(".stl") else b"v 0 0 0\nv .01 0 0\nv 0 .01 0\nv 0 0 .01\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n")
        elif not n.endswith(".py"):          # (the robot's XML looks for its meshes beside itself)
            p = shutil.copy(p, d)
        out.append(p)
    return out


def _engine(version, log):
    """MuJoCo for browsers (Apache 2.0), the very version that wrote the models, checked against npm's checksum"""
    import base64
    import hashlib
    import io
    import json
    import tarfile
    import urllib.request
    get = lambda u: urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "EsaSim"}), timeout=120).read()   # noqa: E731
    d = json.loads(get("https://registry.npmjs.org/@mujoco/mujoco/" + version))["dist"]
    b = get(d["tarball"])
    if "sha512-" + base64.b64encode(hashlib.sha512(b).digest()).decode() != d["integrity"]:
        raise RuntimeError("The MuJoCo download does not match its checksum.")
    log("MuJoCo %s for browsers: %.1f MB" % (version, len(b) / 1e6))
    t = tarfile.open(fileobj=io.BytesIO(b))
    return t.extractfile("package/mujoco.js").read(), t.extractfile("package/mujoco.wasm").read()


def meta(Q):
    parts = [{"section": p[0], "kind": p[1], "x": round(p[2], 3), "length": p[3], "top": round(p[4], 3), "width": Q.W} for p in Q.PARTS]
    return {"finish": Q.FINISH, "parts": parts, "sections": [{"section": s[0], "title": Q.WORDS[s[0]], "from": round(s[1], 2), "to": round(s[2], 2)} for s in Q.SECTIONS], "amount": Q.AMP, "period_s": Q.PERIOD}


def arena_part(A, Q=None):
    import base64
    import os
    import mujoco
    import numpy as np
    import torch
    r, m, tmp = A.r, A.r.m, "_kit.mjb"
    if any(m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and (m.geom_contype[g] or m.geom_conaffinity[g]) for g in range(m.ngeom)):
        raise RuntimeError("A mesh of this robot touches things: it cannot be left out.")
    mujoco.mj_saveModel(m, tmp, None)
    mjb = base64.b64encode(open(tmp, "rb").read()).decode(); os.remove(tmp)
    d, b = r.env.drive, r.body
    f = lambda v: [round(float(x), 7) for x in np.asarray(v.cpu() if hasattr(v, "cpu") else v).reshape(-1)]   # noqa: E731
    sc = r.env.act_scale
    o = {"mjb": mjb, "q0": f(r.q0), "stand": float(b.stand), "default": f(b.default), "act_scale": f(sc if hasattr(sc, "cpu") else torch.full((29,), float(sc))),
         "jq": f(r.env.jq_adr), "kp": f(d.kp0), "kd": f(d.kd0), "peak": f(d.peak0), "wk": f(d.wk), "w0": f(d.w0), "motor": f(d.is_motor), "delay": int(round(d.delay0_ms / 1000 / d.timestep)),
         "delay_ms": float(d.delay0_ms), "n_sub": int(r.env.sim.n_sub), "robot_mass": float(m.body_subtreemass[1]), "torso": int(A.torso), "finish": A.finish, "noise": f(torch.cat([torch.full((k,), v) for k, v in ((3, .1), (3, .05), (3, .05), (3, 0.), (29, .01), (29, .075), (29, 0.), (4, 0.), (45, .02))]))}
    o["jv"] = [int(m.jnt_dofadr[m.actuator_trnid[a][0]]) for a in range(m.nu)]
    if Q:
        o["parts"] = [{"kind": p[1], "x": p[2], "len": p[3], "top": p[4], "shift": p[5], "sec": p[0], "begin": next(s[1] for s in Q.SECTIONS if s[0] == p[0]) - 0.6} for p in Q.PARTS]
        o.update(amp=Q.AMP, period=Q.PERIOD, width=Q.W, qa=A.qa, va=A.va, meta=meta(Q), sa=A.sa, sv=A.sv, mass=A.smass)
    else:
        H = (r.course.H.cpu().numpy() * 1000).round().astype("<i2")
        o.update(H=base64.b64encode(H.tobytes()).decode(), nx=r.course.nx, ny=r.course.ny, x0=r.course.X0, y0=r.course.Y0, res=r.course.RES, qa=A.qa, va=A.va, sa=A.qa, sv=A.va, mass=A.mass)
    return o


def _moving(files, X, Q, log):
    """the moving course with the same two balls and box as the obstacle course: they hit the robot, the floor and the moving plates"""
    import os
    import torch
    have = [os.path.basename(f) for f in files]
    box = next((f for f in have if f.startswith("box-cardboard-30_") and f.endswith(".prop.json")), "trap-ball.prop.json")
    X.G.EXTRA_ITEMS = [{"kind": "prop", "model": k, "position": [-8.0, 5.0 + i, 0.2]} for i, k in enumerate(["trap-ball.prop.json"] * 2 + [box])]
    try:
        A = Q.Ground(files, 1, 1, "cpu", log, torch.zeros(1).long())
    finally:
        X.G.EXTRA_ITEMS = []
    m = A.r.m
    A.sa, A.sv, A.smass = [], [], []
    for i in range(3):
        j = m.joint("prop_%d_free" % i)
        b = int(j.bodyid[0])
        A.sa.append(int(j.qposadr[0])), A.sv.append(int(j.dofadr[0])), A.smass.append(float(m.body_mass[b]))
        m.body_contype[b] |= 2          # (MuJoCo filters by body first)
        for g in range(m.ngeom):
            if m.geom_bodyid[g] == b:
                m.geom_contype[g] |= 2
    return A


def policy_part(st):
    import base64
    import torch
    a = st["best"]
    n = a["net"]
    ks = list(n)
    v = torch.cat([n[k].float().reshape(-1) for k in ks] + [a["mean"].float().reshape(-1), a["std"].float().reshape(-1)]).numpy().astype("<f2")
    return {"method": "csupermimic" if (st.get("eco") or {}).get("share") else st["method"], "seed": int(st.get("seed") or 1), "shapes": [list(n[k].shape) for k in ks], "w": base64.b64encode(v.tobytes()).decode()}


def run(ctx):
    import gzip
    import json
    import mujoco
    import torch
    X, Q, files = _lib(ctx)
    files = _light(files)
    quiet = lambda *a: None   # noqa: E731
    P = []
    for f in [f for q in ("policies", "pair2", "pair3", "pair4", "pair5", "pair6", "pair7", "pair8", "pair9") for f in (ctx.inputs.get(q) or [])]:
        if f.path.endswith(".pt"):
            s = torch.load(f.path, map_location="cpu", weights_only=False)
            if s.get("format") == X.G.FORMAT:
                P.append(policy_part(s))
    if not P:
        raise RuntimeError("No policy of a G1 course · Learn block came to Policies.")
    if len({(p["method"], p["seed"]) for p in P}) < len(P):
        raise RuntimeError("The same training came twice. Files of the same name overwrite each other: wire each training to an input of its own.")
    P.sort(key=lambda p: (p["seed"], p["method"]))
    ctx.log("Policies: " + ", ".join("%s seed %d" % (p["method"], p["seed"]) for p in P))
    k = {"format": "g1race.kit/1", "mujoco": mujoco.__version__, "course": arena_part(X.Arena(files, 1, 1, "cpu", quiet)), "ground": arena_part(_moving(files, X, Q, quiet), Q), "newc": arena_part(X.Arena(files, 1, 1, "cpu", quiet, new=True)), "policies": P}
    ctx.log("Models: " + ", ".join("%s %d kB" % (w, len(k[w]["mjb"]) * 0.75e-3) for w in ("course", "ground", "newc")))
    if len(k["course"]["mjb"]) > 4e6:
        raise RuntimeError("The model still holds display meshes: too large for a page.")
    js, wasm = _engine(mujoco.__version__, ctx.log)
    for port, name, b in (("kit", "g1-live.json.gz", json.dumps(k).encode()), ("engine", "mujoco.js.gz", js), ("engine", "mujoco.wasm.gz", wasm)):
        with open(ctx.output(port, name), "wb") as f:
            f.write(gzip.compress(b, 9))
    return {"policies": len(P), "mujoco": mujoco.__version__}
