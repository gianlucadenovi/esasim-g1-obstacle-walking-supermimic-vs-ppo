"""Robot Lab · physics check: does MuJoCo on the CPU behave like MuJoCo Warp (training's physics)? (diagnostics)

The same policy, the same command (forward 0.8 m/s), the same flat ground, on both backends; then on the CPU with one
model setting changed at a time (friction cone, impratio, the feet's contact dimension) and on Warp with bigger contact
buffers, to find which one makes the difference. Also: standing with zero actions (base height, both backends), the
model's solver settings, and Warp's contact and constraint counts against its buffers. Runs as the Directions test of an
islands scenario while ONLY is True (rl_probe); with STAIRS too, the stairs check (run_stairs) instead; with AUDIT, the
audit of moving without stepping (run_audit, at the end).

Its runs (2026-12-05, go2-islands-cmd):
  policy on flat ground: Warp 0.89 m/s, CPU 0.52; CPU with a pyramidal cone 0.92, Warp with one 0.93; bigger contact
  buffers no change. Hence rl_loco's one friction cone (pyramidal) on every backend.
  scripted trot, pyramidal cone: backward on flat ground CPU 3.86 m, Warp 3.73 m; forward CPU 0.68 m, Warp 0.99 m;
  in front of the 12 cm steps both stopped at the first step (0.31 and 0.30 m): the step's edges are handled alike.
  audit (run 1516): go2-walk and go2-islands-cmd step whenever they move (all four feet down 0-5% of the time), their
  feet slide about 5 cm/s while down, 0 falls; the old go2-islands skates on Warp (feet sliding 55 cm/s forward, 76
  sideways, 86 falls; 19 cm/s on the CPU). An elliptic cone with impratio 100 changes nothing on Warp (it skates as
  before) and stops it on the CPU (it barely moves): Warp does not apply it. noslip changes nothing. Hence: pyramidal
  everywhere (rl_loco) and a check of the feet's slip in training (gait verdict: more than 10 cm/s is not a walk).
"""
import copy

ONLY = False      # (True: the Directions test of an islands scenario runs this check instead)


def _flat(task, contacts=None):
    tk = copy.deepcopy(task)
    sc = tk.setdefault("scene", {})
    tr = sc.get("terrain")
    if isinstance(tr, dict):
        tr["max"] = dict(tr.get("max") or {}, course=0.0)
        tr["min"] = dict(tr.get("min") or {}, course=0.0)
    if contacts:
        sc["max_contacts"] = int(contacts)
        sc["max_constraints"] = int(contacts) * 5
    return tk


def _counts(sim):
    """Warp's contact and constraint counts (the largest per world, or the total) and its buffers"""
    d = getattr(sim, "d", None)
    if d is None:
        return {}
    import numpy as np
    out = {}
    for k in ("nacon", "ncon", "nefc", "ncollision", "nconmax", "njmax", "naconmax", "naccdmax"):
        v = getattr(d, k, None)
        if v is None:
            continue
        try:
            a = np.asarray(v.numpy() if hasattr(v, "numpy") else v).reshape(-1)
            out[k] = int(a.max()) if a.size else None
        except Exception:      # noqa: BLE001
            pass
    return out


def _case(ctx, task, files, policy_path, backend, n, mods=None, policy=True, cmd=(0.8, 0.0, 0.0), seconds=5.0, settle=1.0):
    import math
    import torch
    import rl_model
    import rl_ppo
    import rl_train
    mods = mods or {}
    b0 = rl_model.build

    def build(*a, **k):
        m, extra = b0(*a, **k)
        if "cone" in mods:
            m.opt.cone = mods["cone"]
        if "impratio" in mods:
            m.opt.impratio = mods["impratio"]
        if "condim" in mods:
            for g in range(m.ngeom):
                if int(m.geom_condim[g]) > mods["condim"]:
                    m.geom_condim[g] = mods["condim"]
        return m, extra
    rl_model.build = build
    try:
        env, label, mjm = rl_train.setup(_flat(task, mods.get("contacts")), files, n, backend, train=False, seed=3, log=None)
    finally:
        rl_model.build = b0
    env.cmd_from_goal = False
    algo = None
    if policy:
        st_ = torch.load(policy_path, map_location="cpu", weights_only=False)
        algo = rl_ppo.PPO(torch, env.dev, env.n, int(st_["obs_dim"]), int(st_["priv_dim"]), int(st_["act_dim"]), horizon=1,
                          hidden=tuple(int(x.shape[0]) for k, x in st_["ac"].items() if k.startswith("actor.") and k.endswith(".weight"))[:-1])
        algo.load(st_)
    env.startup()
    env.reset_all()
    obs = env.observe()
    steps, s0 = int(seconds / env.ctrl_dt), int(settle / env.ctrl_dt)
    acc = [0.0, 0.0, 0.0]
    hsum, k, falls, worst = 0.0, 0, 0, {}
    for s in range(steps):
        env.cmd[:, 0], env.cmd[:, 1], env.cmd[:, 2] = cmd
        a = algo.act(obs["policy"], obs["critic"], deterministic=True) if algo else torch.zeros(env.n, env.na, device=env.dev)
        rew, done, info = env.step(a)
        env.cmd[:, 0], env.cmd[:, 1], env.cmd[:, 2] = cmd
        falls += int(info["failed"].sum())
        if bool(info["failed"].any()):
            env.reset(torch.nonzero(info["failed"]).flatten())
        if s >= s0:
            v, w = env.base_lin_vel_local(), env.base_ang_vel_local()
            ok = torch.isfinite(v).all(-1)
            if bool(ok.any()):
                acc[0] += float(v[ok, 0].mean())
                acc[1] += float(v[ok, 1].mean())
                acc[2] += float(w[ok, 2].mean())
                p = env.base_pos()[ok]
                hsum += float((p[:, 2] - env.ground_under(p[:, 0], p[:, 1])).mean())
                k += 1
        if s % 10 == 0:
            for key, val in _counts(env.sim).items():
                worst[key] = max(worst.get(key, 0) or 0, val or 0)
        obs = env.observe()
    nan = int((~torch.isfinite(env.q()).all(-1)).sum())
    k = max(1, k)
    o = mjm.opt
    res = {"backend": label.split(" · ")[0] if " · " in label else label, "robots": env.n, "mods": mods, "policy": policy,
           "does": [round(acc[0] / k, 3), round(acc[1] / k, 3), round(acc[2] / k, 3)], "base_height": round(hsum / k, 3),
           "falls": falls, "nan_robots": nan, "warp_counts": worst,
           "opt": {"timestep": float(o.timestep), "integrator": int(o.integrator), "cone": int(o.cone), "impratio": float(o.impratio),
                   "solver": int(o.solver), "iterations": int(o.iterations), "ls_iterations": int(o.ls_iterations)}}
    ctx.log("Physics check · %-28s %-38s %s: forward %+.2f m/s, side %+.2f, turn %+.2f; base %.3f m above ground; %d falls; %d robots NaN%s" % (
        ("CPU" if "CPU" in label or "cpu" in label.lower() else "Warp") + " (%d robots)" % env.n,
        ", ".join("%s=%s" % kv for kv in mods.items()) or "as trained",
        "policy, asked forward 0.8" if policy else "zero actions (stand)",
        res["does"][0], res["does"][1], res["does"][2], res["base_height"], falls, nan,
        ("; Warp counts (max) %s" % worst) if worst else ""))
    return res


def run(ctx, task, files, policy_path, opts=None, log=None):
    import mujoco  # noqa: F401
    if AUDIT:
        return run_audit(ctx, task, files, policy_path, opts, log)
    if STAIRS:
        return run_stairs(ctx, task, files, policy_path, opts, log)
    cases = [
        ("cpu", 4, {}, True), ("auto", 64, {}, True),
        ("cpu", 4, {}, False), ("auto", 64, {}, False),
        ("auto", 64, {"contacts": 192}, True),
        ("cpu", 4, {"cone": 0}, True),              # (0: pyramidal)
        ("cpu", 4, {"impratio": 1.0}, True),
        ("cpu", 4, {"condim": 3}, True),
        ("auto", 64, {"cone": 0}, True),
        ("auto", 64, {"condim": 3}, True),
    ]
    out = []
    for be, n, mods, pol in cases:
        try:
            out.append(_case(ctx, task, files, policy_path, be, n, mods, pol))
        except Exception as ex:      # noqa: BLE001
            ctx.log("Physics check failed (%s, %s): %r" % (be, mods, ex))
    if out:
        ctx.log("Physics check · model options: %s" % out[0]["opt"])
    return {"format": "esasim.physics-check/1", "cases": out, "passed": True, "failed": []}


# ── stairs: the same scripted legs on flat ground and in front of a step, on both backends ───────────────────────────
# No policy: every robot runs the same open-loop trot (thighs and calves on sines, diagonal legs together, slightly
# different amplitudes per robot), standing about 0.3 m before the 3 x 12 cm steps of island 1 at their real heights,
# then on flat ground. If the backends agree on flat ground but not at the step, they treat the step's edges differently.
STAIRS = False      # (True: with ONLY, the Directions test of an islands scenario runs run_stairs instead)


def _trot_case(ctx, task, files, backend, n, flat, seconds=6.0):
    import math
    import torch
    import rl_train
    import rl_course as C
    tk = _flat(task) if flat else copy.deepcopy(task)
    env, label, mjm = rl_train.setup(tk, files, n, backend, train=False, seed=5, log=None)
    env.cmd_from_goal = False
    T = env.terrain
    T.col[:] = 0
    T.row[:] = T.L["rows"] - 1
    env.startup()
    env.reset_all()
    C.goal_state(env)
    o = T.origins(torch.arange(env.n, device=env.dev))
    q = env.sim.qpos.clone().float()
    q[:, 0] = o[:, 0] - 1.6      # (about 0.3 m of floor between the front feet and the first of the 3 steps)
    q[:, 1] = o[:, 1] + (torch.arange(env.n, device=env.dev) % 8 - 3.5) * 0.08
    q[:, 2] = float(env.q0[2]) + 0.01
    q[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=env.dev)
    q[:, 7:] = env.q0[7:]
    env.sim.set_rows(torch.arange(env.n, device=env.dev), q, torch.zeros(env.n, mjm.nv, device=env.dev), torch.zeros(env.n, mjm.nu, device=env.dev))
    if env.drive is not None:
        env.drive.reset_rows(torch.arange(env.n, device=env.dev), q[:, env.jq_adr])
    env.sim.refresh()
    p0 = env.base_pos().clone()
    amp = 1.0 + 0.1 * (torch.arange(env.n, device=env.dev).float() / max(1, env.n - 1) - 0.5)
    phase = [0.0, math.pi, math.pi, 0.0]        # FL, FR, RL, RR: diagonals together
    steps = int(seconds / env.ctrl_dt)
    zmax = p0[:, 2].clone()
    falls = 0
    for s in range(steps):
        t = s * env.ctrl_dt
        a = torch.zeros(env.n, env.na, device=env.dev)
        for leg in range(4):
            ph = 2 * math.pi * 2.0 * t + phase[leg]
            a[:, 3 * leg + 1] = amp * (0.6 * math.sin(ph))                # thigh: swing forward and back
            a[:, 3 * leg + 2] = amp * (0.8 * max(0.0, math.cos(ph)))      # calf: fold while the leg swings forward
        rew, done, info = env.step(a)
        falls += int(info["failed"].sum())
        zmax = torch.maximum(zmax, torch.nan_to_num(env.base_pos()[:, 2], nan=-1.0))
    p = env.base_pos()
    ok = torch.isfinite(p).all(-1)
    dx = float((p[ok, 0] - p0[ok, 0]).mean()) if bool(ok.any()) else float("nan")
    rise = float((zmax[ok] - p0[ok, 2]).mean()) if bool(ok.any()) else float("nan")
    where = "flat ground" if flat else "before the 12 cm steps"
    ctx.log("Stairs check · %-5s %-24s scripted trot %.0f s: moved %+.2f m forward, base rose %.1f cm at most, %d falls, %d robots NaN" % (
        "CPU" if "CPU" in label else "Warp", where, seconds, dx, 100 * rise, falls, int((~ok).sum())))
    return {"backend": label, "flat": flat, "dx": dx, "rise_cm": 100 * rise, "falls": falls, "nan": int((~ok).sum())}


def run_stairs(ctx, task, files, policy_path=None, opts=None, log=None):
    out = []
    for flat in (True, False):
        for be, n in (("cpu", 16), ("auto", 16)):
            try:
                out.append(_trot_case(ctx, task, files, be, n, flat))
            except Exception as ex:      # noqa: BLE001
                ctx.log("Stairs check failed (%s, %s): %r" % (be, "flat" if flat else "step", ex))
    return {"format": "esasim.stairs-check/1", "cases": out, "passed": True, "failed": []}


# ── audit: moving without stepping, feet slipping, feet in the ground (2026-12-05) ──────────────────────────────────
# Each trained policy on flat ground, on both backends and with the friction settings to choose from, following the same
# commands (forward, sideways, back, turn, stand; 3 s each). Measured on every robot at every control step:
#   creep        how fast the base moves while all four feet are down and none has lifted for PLANT_S: moving without
#                stepping (a real robot cannot; a few cm/s is the body swaying over planted feet)
#   slip         how fast the feet move while they are down
#   sink         how deep the feet go into the ground (their middle below the ground, minus their radius)
#   flight       the share of time with no foot down
# A goal-reading policy (go2-islands) is given a goal 2 m away in the direction asked, or where it stands.
AUDIT = True                  # (with ONLY: the Directions test of an islands scenario runs the audit)
AUDIT_POLICIES = ("go2-walk", "go2-islands-cmd", "go2-islands")
PLANT_S = 0.25
SEGMENTS = (("forward", (0.6, 0.0, 0.0)), ("sideways", (0.0, 0.25, 0.0)), ("back", (-0.4, 0.0, 0.0)), ("turn", (0.0, 0.0, 0.8)), ("stand", (0.0, 0.0, 0.0)))
SEG_S = 3.0


def _audit_case(ctx, task, files, policy_path, backend, n, mods, label_policy):
    import math
    import torch
    import rl_model
    import rl_ppo
    import rl_train
    import rl_course as C
    b0 = rl_model.build

    def build(*a, **k):
        m, extra = b0(*a, **k)
        if "cone" in mods:
            m.opt.cone = mods["cone"]
        if "impratio" in mods:
            m.opt.impratio = mods["impratio"]
        if "noslip" in mods:
            m.opt.noslip_iterations = int(mods["noslip"])
        return m, extra
    rl_model.build = build
    try:
        env, label, mjm = rl_train.setup(_flat(task), files, n, backend, train=False, seed=3, log=None)
    finally:
        rl_model.build = b0
    st_ = torch.load(policy_path, map_location="cpu", weights_only=False)
    algo = rl_ppo.PPO(torch, env.dev, env.n, int(st_["obs_dim"]), int(st_["priv_dim"]), int(st_["act_dim"]), horizon=1,
                      hidden=tuple(int(x.shape[0]) for k, x in st_["ac"].items() if k.startswith("actor.") and k.endswith(".weight"))[:-1])
    algo.load(st_)
    goal_pol = any(o.get("term") == "goal" for o, _, _ in env.obs_groups.get("policy", []))
    env.cmd_from_goal = goal_pol
    feet = next((fp_ for r_, fn_, fp_ in env.rewards if r_.get("term") == "feet_slide"), None)
    bodies = feet["bodies"]
    against = feet.get("against", "floor")
    env.startup()
    env.reset_all()
    gst = C.goal_state(env) if goal_pol else None
    obs = env.observe()
    dt = env.ctrl_dt
    radius = 0.0
    try:
        for b in bodies:
            bid = env.body_id(b)
            gs = [g for g in range(mjm.ngeom) if int(mjm.geom_bodyid[g]) == bid and int(mjm.geom_type[g]) == 2]      # (spheres)
            if gs:
                radius = max(radius, float(mjm.geom_size[gs[0], 0]))
    except Exception:      # noqa: BLE001
        pass
    nf = len(bodies)
    since_air = torch.zeros(env.n, nf, device=env.dev)            # time since each foot was last in the air
    last_fp = None
    S = {}
    for name, _ in SEGMENTS:
        S[name] = {"t": 0.0, "plant_t": 0.0, "creep": 0.0, "slip": 0.0, "contact_t": 0.0, "flight_t": 0.0, "dist": 0.0, "speed_err": 0.0}
    sink, falls = 0.0, 0
    settle = int(1.0 / dt)
    for s in range(settle):
        env.cmd[:] = 0.0
        if goal_pol:
            gst["xy"][:] = env.base_pos()[:, 0:2]
        a = algo.act(obs["policy"], obs["critic"], deterministic=True)
        env.step(a)
        obs = env.observe()
    for name, cmd in SEGMENTS:
        for s in range(int(SEG_S / dt)):
            env.cmd[:, 0], env.cmd[:, 1], env.cmd[:, 2] = cmd
            if goal_pol:
                pos = env.base_pos()[:, 0:2]
                yaw = __import__("rl_terms").yaw_of(env.base_quat())
                c, s_ = torch.cos(yaw), torch.sin(yaw)
                if abs(cmd[0]) + abs(cmd[1]) > 0.05:
                    L = math.hypot(cmd[0], cmd[1])
                    dx, dy = 2.0 * cmd[0] / L, 2.0 * cmd[1] / L
                    gst["xy"][:, 0] = pos[:, 0] + c * dx - s_ * dy
                    gst["xy"][:, 1] = pos[:, 1] + s_ * dx + c * dy
                elif abs(cmd[2]) > 0.05:
                    ang = yaw + (1.2 if cmd[2] > 0 else -1.2)
                    gst["xy"][:, 0] = pos[:, 0] + torch.cos(ang) * 0.8
                    gst["xy"][:, 1] = pos[:, 1] + torch.sin(ang) * 0.8
                elif s == 0:
                    gst["xy"][:] = pos
            a = algo.act(obs["policy"], obs["critic"], deterministic=True)
            rew, done, info = env.step(a)
            if not goal_pol:
                env.cmd[:, 0], env.cmd[:, 1], env.cmd[:, 2] = cmd
            failed = info["failed"].bool()
            falls += int(failed.sum())
            ok = ~failed & torch.isfinite(env.base_pos()).all(-1)
            c_ = env.body_contacts(bodies, against)
            fp = torch.stack([env.body_pos(b) for b in bodies], 1)
            since_air = torch.where(c_, since_air + dt, torch.zeros_like(since_air))
            planted = c_.all(-1) & (since_air.min(-1).values >= PLANT_S) & ok
            v = torch.nan_to_num(env.v()[:, 0:2]).norm(dim=-1)
            R = S[name]
            okf = ok.float()
            R["t"] += float(okf.sum()) * dt
            R["plant_t"] += float(planted.float().sum()) * dt
            R["creep"] += float((v * planted.float()).sum()) * dt
            R["flight_t"] += float(((~c_).all(-1) & ok).float().sum()) * dt
            R["dist"] += float((v * okf).sum()) * dt
            vl = torch.nan_to_num(env.base_lin_vel_local())
            R["speed_err"] += float((((vl[:, 0] - cmd[0]) ** 2 + (vl[:, 1] - cmd[1]) ** 2).sqrt() * okf).sum()) * dt
            if last_fp is not None:
                fv = torch.nan_to_num((fp[..., 0:2] - last_fp[..., 0:2]).norm(dim=-1) / dt)
                both = c_ & ok.unsqueeze(-1)
                R["slip"] += float((fv * both.float()).sum()) * dt
                R["contact_t"] += float(both.float().sum()) * dt
            last_fp = fp.clone()
            g = env.ground_under(fp[..., 0], fp[..., 1])
            depth = torch.nan_to_num(radius - (fp[..., 2] - g), nan=0.0)
            sink = max(sink, float((depth * ok.unsqueeze(-1).float()).max()))
            if bool(failed.any()):
                env.reset(torch.nonzero(failed).flatten())
                env.sim.refresh()
                since_air[failed] = 0.0
                last_fp = None
            obs = env.observe()
    be = "CPU" if "CPU" in label or "cpu" in label.lower() else "Warp"
    setting = ", ".join("%s=%s" % kv for kv in mods.items()) or "pyramidal (now)"
    out = {"policy": label_policy, "backend": be, "robots": env.n, "setting": setting, "falls": falls, "sink_cm": round(100 * sink, 2), "segments": {}}
    parts = []
    for name, _ in SEGMENTS:
        R = S[name]
        cr = 100 * R["creep"] / R["plant_t"] if R["plant_t"] > 0.05 else None
        sl = 100 * R["slip"] / R["contact_t"] if R["contact_t"] > 0.05 else None
        seg = {"creep_cm_s": None if cr is None else round(cr, 1), "planted_pct": round(100 * R["plant_t"] / max(1e-6, R["t"]), 1),
               "slip_cm_s": None if sl is None else round(sl, 1), "flight_pct": round(100 * R["flight_t"] / max(1e-6, R["t"]), 1),
               "speed_m_s": round(R["dist"] / max(1e-6, R["t"]), 2), "error_m_s": round(R["speed_err"] / max(1e-6, R["t"]), 2)}
        out["segments"][name] = seg
        parts.append("%s: speed %.2f (off by %.2f), planted %.0f%%, creep %s, slip %s, flight %.0f%%" % (
            name, seg["speed_m_s"], seg["error_m_s"], seg["planted_pct"], "-" if cr is None else "%.1f cm/s" % cr,
            "-" if sl is None else "%.1f cm/s" % sl, seg["flight_pct"]))
    ctx.log("Audit · %-16s %-4s %-26s %d falls, feet up to %.1f cm in the ground · %s" % (label_policy, be, setting, falls, 100 * sink, " · ".join(parts)))
    return out


def run_audit(ctx, task, files, policy_path=None, opts=None, log=None):
    import os
    import mujoco
    import rl_task
    tasks = {os.path.basename(f)[:-10]: f for f in files if f.endswith(".task.json")}
    ell = int(mujoco.mjtCone.mjCONE_ELLIPTIC)
    settings = [("cpu", 8, {}), ("auto", 64, {}), ("cpu", 8, {"cone": ell, "impratio": 100.0}), ("auto", 64, {"cone": ell, "impratio": 100.0}),
                ("cpu", 8, {"noslip": 20})]
    out = []
    for name in AUDIT_POLICIES:
        pol = next((f for f in files if os.path.basename(f) == "%s.policy.pt" % name), None)
        if not pol or name not in tasks:
            ctx.log("Audit · %s: no policy or scenario among the files, left out." % name)
            continue
        with open(tasks[name], encoding="utf-8") as f:
            import json
            tk = rl_task.load(json.load(f), files=files, rule="off", log=None)
        for be, n, mods in settings:
            try:
                out.append(_audit_case(ctx, tk, files, pol, be, n, mods, name))
            except Exception as ex:      # noqa: BLE001
                ctx.log("Audit failed (%s, %s, %s): %r" % (name, be, mods, ex))
    return {"format": "esasim.physics-audit/1", "cases": out, "passed": True, "failed": []}
