"""Robot Lab · the test drive: a path of markers, followed on the worker (2026-12-05). Loaded by rl_fixes2.

The page used to send the next marker only after the worker had said the robot reached the last one: the live data goes
in bunches about a second apart each way, so the robot stood one to two seconds at every marker. Now the page sends the
markers still to reach, {"path": [[x, y], ...], "pid": n}: the first is the robot's destination (what it is steered
to, or what a goal-reading policy reads: it sees only that one), the others wait on the worker, and the next one is
taken the moment the robot arrives. Each message replaces the path (markers added or deleted on the page). A plain
click ({"goal": ...}), a key or the stick end the path. Sent back with the poses: "pid" (the path being followed, or
None) and "path_left" (its markers not reached yet), from which the page knows which ones were reached.

Arrived: within the drive's ARRIVE_M; for a policy that reads its goal, within its own arrival radius and a margin (it
was trained to stop within 0.4 m, and a robot that stopped 0.38 m from a marker waited there for ever).

Also here: a robot that is down (low or leaning, not standing) for DOWN_S counts as fallen, and a policy is driven only
where the place gives it the observations it learnt with (see the end).
"""
import rl_course as C

_msg0 = C._DriveCtx.messages
_tel0 = C._DriveCtx.telemetry
_arm0 = C._arm


def _messages(self, channel, *a, **k):
    b = self._b
    before = b.get("click")
    out = _msg0(self, channel, *a, **k)
    if channel != "drive":
        return out
    if b.get("pid") is not None and b.get("click") != before and b.get("click") != b.get("_mine"):
        b["queue"], b["pid"], b["done"] = [], None, []      # (a plain click or goal: null replaced the path)
    keep = []
    for m in out or []:
        d = m.get("data") if isinstance(m, dict) else None
        if isinstance(d, dict) and "path" in d:
            pts = [[float(p[0]), float(p[1])] for p in (d.get("path") or []) if isinstance(p, (list, tuple)) and len(p) >= 2]
            # (the page may not know yet that the robot reached the first ones: those are not walked again)
            done = b.get("done") or []
            while pts and any(abs(pts[0][0] - q[0]) < 1e-3 and abs(pts[0][1] - q[1]) < 1e-3 for q in done):
                pts.pop(0)
            if pts:
                b["click"], b["_mine"], b["queue"], b["pid"], b["hold"] = pts[0], pts[0], pts[1:], d.get("pid"), None
            else:
                b["click"], b["_mine"], b["queue"], b["pid"] = None, None, [], None
            d = {k_: v for k_, v in d.items() if k_ not in ("path", "pid")}
            if not d:
                continue
            m = dict(m, data=d)
        keep.append(m)
    return keep


def _telemetry(self, channel, data, *a, **k):
    b = self._b
    if channel == "drive" and isinstance(data, dict) and ("frames" in data or data.get("ready")):
        data = dict(data)
        data["pid"] = b.get("pid")
        data["path_left"] = len(b.get("queue") or []) + (1 if b.get("click") else 0) if b.get("pid") is not None else 0
    return _tel0(self, channel, data, *a, **k)


def _arrive_radius(env):
    """how close counts as arrived: the drive's ARRIVE_M; for a policy that reads its goal, its own arrival radius
    (what it was trained to stop within, 0.4 m) and a margin, so a robot that stops where it thinks it has arrived is
    not left waiting there for a marker the drive does not count as reached"""
    r = float(C.ARRIVE_M)
    try:
        if C._reads(env, "goal"):
            r = max(r, float(C.goal_state(env)["radius"]) + 0.1)
    except Exception:      # noqa: BLE001
        pass
    return r


def _arm(env, box, top):
    import math
    _arm0(env, box, top)
    inner = env.step
    R = _arrive_radius(env)

    def step(action, *a, **k):
        g = box.get("click")
        if g is not None and R > C.ARRIVE_M:
            p = env.base_pos()[0, 0:2]
            px, py = float(p[0]), float(p[1])
            if math.hypot(g[0] - px, g[1] - py) < R:      # (arrived as the policy understands it)
                box["click"] = None
                box["arrived"] = True
                box["hold"] = [px, py]
                if box.get("pid") is not None and box.get("queue"):
                    box.setdefault("done", []).append(g)
                    box["click"] = box["_mine"] = box["queue"].pop(0)
                    box["hold"] = None
                elif box.get("pid") is not None:
                    box.setdefault("done", []).append(g)
        had = box.get("click")
        out = inner(action, *a, **k)
        if box.get("pid") is not None and had is not None and box.get("click") is None:
            if box.get("arrived"):
                box.setdefault("done", []).append(had)
                box["done"] = box["done"][-50:]
            if box.get("arrived") and box.get("queue"):          # arrived: the next marker at once
                box["click"] = box["_mine"] = box["queue"].pop(0)
                box["hold"] = None
            elif not box.get("arrived"):                          # a key or the stick took over: no path any more
                box["queue"], box["pid"], box["done"] = [], None, []
        _not_standing(env, box, out)
        return out
    env.step = step


# ── the test drive: a robot that is down is down ─────────────────────────────────────────────────────────────────
# A fall used to be only what the task's conditions call one (the base touching the ground, or very low). A robot
# sprawled on its bent legs, belly near the floor, met neither: it stayed there, its policy pushing its legs into the
# ground, and crept along on the contacts' give (2026-12-05, go2-islands). Now a robot whose base stays below
# DOWN_SHARE of its standing height above the ground, or leans past DOWN_TILT_DEG, for DOWN_S counts as fallen: the
# drive puts it back on its feet as after any fall.
DOWN_SHARE = 0.65
DOWN_TILT_DEG = 45.0
DOWN_S = 1.5


def _not_standing(env, box, out):
    import math
    try:
        rew, done, info = out
        p = env.base_pos()[0]
        import torch
        g = float(env.ground_under(p[0:1], p[1:2])[0])
        # (on stairs the ground under the base can be a step above the feet: the lowest ground under the base or a foot)
        fb = box.get("feet_bodies")
        if fb is None:
            fb = box["feet_bodies"] = next((fp_["bodies"] for r_, fn_, fp_ in env.rewards if r_.get("term") == "feet_slide"), [])
        if fb:
            fp = torch.stack([env.body_pos(b)[0] for b in fb])
            g = min(g, float(env.ground_under(fp[:, 0], fp[:, 1]).min()))
        h = float(p[2]) - g
        stand = float(env.q0[2])
        up = float(env.base_zaxis()[0][2])
        down = h < DOWN_SHARE * stand or up < math.cos(math.radians(DOWN_TILT_DEG))
        box["down_t"] = (box.get("down_t") or 0.0) + env.ctrl_dt if down else 0.0
        if box["down_t"] >= DOWN_S and not bool(info["failed"][0]):
            info["failed"][0] = True
            box["down_t"] = 0.0
            if not box.get("down_said"):
                box["down_said"] = True
                try:
                    env.log("The robot was down (low or leaning, not standing) for %.1f s: put back on its feet, as after a fall." % DOWN_S)
                except Exception:      # noqa: BLE001
                    pass
    except Exception:      # noqa: BLE001   (the drive goes on as before)
        pass


C._DriveCtx.messages = _messages
C._DriveCtx.telemetry = _telemetry
C._arm = _arm


# ── the test drive: a policy only where its inputs mean what it learnt ───────────────────────────────────────────
# The drive checked only the number of inputs. go2-islands (it reads where its goal is) and go2-walk (it reads a
# velocity command) both read 235 numbers, so go2-islands was driven on go2-walk's ground reading the velocity command
# as a goal (2026-12-05). Now the policy's own scenario (its task file among the files) and the place must list the
# same observations, term by term, in the same order; otherwise the drive says which differ and does not start.
import rl_drive  # noqa: E402

_drive_any = rl_drive.drive


def _obs_terms(t):
    obs = (t or {}).get("observations")
    if not isinstance(obs, dict):
        return None
    return [o.get("term") for o in (obs.get("policy") or []) if isinstance(o, dict)]


def _drive_checked(ctx, task, files, policy_path, opts=None):
    import json
    import os
    try:
        import torch
        st = torch.load(policy_path, map_location="cpu", weights_only=False)
        own = str(st.get("task") or "")
        f = next((x for x in files if os.path.basename(x) == "%s.task.json" % own), None)
        if f and own != task.get("name"):
            with open(f, encoding="utf-8") as fh:
                mine = _obs_terms(json.load(fh))
            here = _obs_terms(task)
            if mine is not None and here is not None and mine != here:
                diff = [("%s / %s" % (a, b)) for a, b in zip(mine, here) if a != b] or ["%d inputs / %d" % (len(mine), len(here))]
                raise ValueError("The %s policy cannot drive on %s: it reads %s where %s gives %s. Pick a policy trained on this "
                                 "kind of input (the same observations), or the place it was trained on." % (
                                     own, task.get("name"), ", ".join(d.split(" / ")[0] for d in diff), task.get("name"),
                                     ", ".join(d.split(" / ")[1] for d in diff)))
    except ValueError:
        raise
    except Exception:      # noqa: BLE001   (no check possible: the drive as before)
        pass
    return _drive_any(ctx, task, files, policy_path, opts)


rl_drive.drive = _drive_checked
