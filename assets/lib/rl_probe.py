"""Robot Lab · probe: does a policy follow its commands, and climb an island where the test drive puts it? (diagnostics;
loaded by rl_course; runs as the workbench's Directions test of an islands scenario)

1. For a policy that reads a velocity command: the Directions test on flat floor with the Test tab's physics (MuJoCo on
   the CPU) and with the training's (MuJoCo Warp), and on the islands' middle row.
2. The climbing probe: robots at an island's start on the hardest row, sent to B with training's own command, on both
   physics; how many reached B, how high they got, how many fell. Robots whose physics broke (positions not numbers)
   count as fallen and are left out of the height (2026-12-05: one of them made the mean "nan cm").
The result has "passed" and "failed" (the Directions cases that failed, each with where) as the workbench expects.
While rl_physcheck.ONLY is True, the physics check (CPU against Warp) runs instead.
"""
import time

import rl_course as C

PROBE_SECONDS = 20.0
PROBE_COLS = (0, 1, 12)


def _probe_one(ctx, task, files, policy_path, backend, n, col, log, deterministic=True):
    import torch
    import rl_ppo
    import rl_train
    st_ = torch.load(policy_path, map_location="cpu", weights_only=False)
    env, label, mjm = rl_train.setup(task, files, n, backend, train=False, seed=7, log=None)
    env.cmd_from_goal = True
    algo = rl_ppo.PPO(torch, env.dev, n, int(st_["obs_dim"]), int(st_["priv_dim"]), int(st_["act_dim"]), horizon=1,
                      hidden=tuple(int(x.shape[0]) for k, x in st_["ac"].items() if k.startswith("actor.") and k.endswith(".weight"))[:-1])
    algo.load(st_)
    T = env.terrain
    rows = T.L["rows"]
    T.col[:] = col
    T.row[:] = rows - 1
    env.startup()
    env.reset_all()
    st = C.goal_state(env)
    P, cnt = env.mem["island_pairs"]
    idx = torch.arange(n, device=env.dev)
    o = T.origins(idx)
    b = P[T.col[idx], 0]
    B = torch.stack([o[:, 0] + b[:, 2], o[:, 1] + b[:, 3]], -1)
    st["xy"][:] = B
    st["tick"] = -1
    C.goal_tick(env)
    obs = env.observe()
    z0 = env.base_pos()[:, 2].clone()
    zmax = z0.clone()
    reached = torch.zeros(n, dtype=torch.bool, device=env.dev)
    fell = torch.zeros(n, dtype=torch.bool, device=env.dev)
    broken = torch.zeros(n, dtype=torch.bool, device=env.dev)
    steps = int(PROBE_SECONDS / env.ctrl_dt)
    t0 = time.time()
    for _ in range(steps):
        st["xy"][:] = B
        a = algo.act(obs["policy"], obs["critic"], deterministic=deterministic)
        rew, done, info = env.step(a)
        f = info["failed"].bool() if torch.is_tensor(info.get("failed")) else torch.zeros(n, dtype=torch.bool, device=env.dev)
        p = env.base_pos()
        bad = ~torch.isfinite(p).all(-1)
        broken |= bad
        fell |= f | bad
        zmax = torch.where(bad, zmax, torch.maximum(zmax, p[:, 2]))
        reached |= ((B - p[:, 0:2]).norm(dim=-1) < st["radius"]) & ~fell
        obs = env.observe()
    titles = getattr(env, "_island_titles", [])
    lanes = T.L.get("course_lane") or []
    name = titles[lanes[col]] if col < len(lanes) and 0 <= lanes[col] < len(titles) else "column %d" % col
    ok = ~broken & torch.isfinite(zmax) & torch.isfinite(z0)
    rise = float((zmax - z0)[ok].mean()) if bool(ok.any()) else None
    res = {"backend": label, "robots": n, "island": name, "row": rows, "reached_pct": round(100.0 * float(reached.float().mean()), 1),
           "climbed_cm": None if rise is None else round(100.0 * rise, 1), "fell_pct": round(100.0 * float(fell.float().mean()), 1),
           "broken": int(broken.sum()), "seconds": round(time.time() - t0, 1), "mode": "mean action" if deterministic else "with its noise"}
    ctx.log("Probe · %s (row %d of %d) · %s · %d robot(s), %s: %s%% reached B, base rose %s on average, %s%% fell%s." % (
        name, rows, rows, label, n, res["mode"], res["reached_pct"], "?" if res["climbed_cm"] is None else "%s cm" % res["climbed_cm"],
        res["fell_pct"], " (%d with broken physics)" % res["broken"] if res["broken"] else ""))
    return res


def probe(ctx, task, files, policy_path, opts=None, log=None):
    out = []
    for col in PROBE_COLS:
        for backend, n, det in (("auto", 64, True), ("auto", 64, False), ("cpu", 1, True)):
            try:
                out.append(_probe_one(ctx, task, files, policy_path, backend, n, col, log, deterministic=det))
            except Exception as ex:      # noqa: BLE001
                ctx.log("Probe failed (%s, %d robots, column %d): %r" % (backend, n, col, ex))
    return {"passed": sum(1 for r in out if r["reached_pct"] >= 50), "failed": sum(1 for r in out if r["reached_pct"] < 50), "probe": out}


import rl_directions  # noqa: E402

_run0 = rl_directions.run

_WHERE = (("flat floor, MuJoCo on the CPU (the Test tab's physics)", 0.0, "cpu", "flat, CPU"),
          ("flat floor, the training's physics (MuJoCo Warp on the GPU)", 0.0, "auto", "flat, GPU"),
          ("the islands' middle row (55% of their real heights), CPU", 1.0, "cpu", "middle row, CPU"))


def _run(ctx, task, files, policy_path, opts=None, log=None):
    t = (task.get("scene") or {}).get("terrain") or {}
    if not any(isinstance(c, dict) for c in (t.get("courses") or [])):
        return _run0(ctx, task, files, policy_path, opts, log=log)
    try:
        import rl_physcheck
        if rl_physcheck.ONLY:
            return rl_physcheck.run(ctx, task, files, policy_path, opts, log)
    except ImportError:
        pass
    out, failed, ran = {}, [], 0
    if any(o.get("term") == "velocity_command" for o in (task.get("observations") or {}).get("policy", [])):
        import copy
        for label, top, be, short in _WHERE:
            tk = copy.deepcopy(task)
            tr = tk["scene"]["terrain"]
            tr["max"] = dict(tr.get("max") or {}, course=top)
            tr["min"] = dict(tr.get("min") or {}, course=0.0)
            ctx.log("Directions test on %s:" % label)
            try:
                r = _run0(ctx, tk, files, policy_path, dict(opts or {}, backend=be), log=log)
                out[label] = r
                ran += 1
                f = r.get("failed") if isinstance(r, dict) else None
                failed += ["%s (%s)" % (x, short) for x in (f if isinstance(f, (list, tuple)) else [])]
                if isinstance(r, dict) and not r.get("passed", True) and not f:
                    failed.append("Directions (%s)" % short)
            except Exception as ex:      # noqa: BLE001
                ctx.log("Directions test failed on %s: %r" % (label, ex))
                failed.append("could not run (%s)" % short)
    out["climb"] = probe(ctx, task, files, policy_path, opts, log)
    out["passed"] = not failed
    out["failed"] = failed
    return out


rl_directions.run = _run
