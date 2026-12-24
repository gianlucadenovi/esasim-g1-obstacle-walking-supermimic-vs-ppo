"""Robot Lab · courses and goals: going from A to B over stairs and ramps, seeing the ground ahead.

One module (2026-12-05) for what rl_course, rl_goalfix, rl_more and rl_peek used to patch into each other. Nothing here
patches itself any more; it patches the core modules once, at import (rl_fixes2 imports it).

1. Courses and islands made of the marketplace's staircases and ramps. A terrain kind "course": each tile is a lane from
   A to B with real objects between them (their collision boxes); rows scale their heights (row 0 flat, the last row the
   objects as they are), columns are the different courses.
       "terrain": {"kinds": {"course": 1}, "min": {"course": 0.0}, "max": {"course": 1.0}, "course_end": 3.5,
                   "courses": [[{"prop": "stairs-5-steps-concrete_413536033.prop.json", "pair": true}], ...]}
   Or islands (a course that is an object): {"title", "items": [{"prop", "x", "y", "z", "yaw_deg", "scale_z"} or
   {"box": [x size, y size, height], "x", "y", "z"}], "ab": [[ax, ay, bx, by], ...]}: each attempt takes one pair,
   UP_SHARE of them from A (on the floor) to B (up on the objects), the rest the other way.

2. Seeing the ground: observations "height_scan" (simulator truth) and "height_map" (the same read through the profile's
   lidar: its rate, latency and noise), on a grid round the base whose middle is "ahead" metres in front of it.

3. Goals. Each robot gets a goal B:
       observation "goal"            forward, left (m, at most far) and distance (m, at most 5), worked out now
       condition   "at_goal"         within radius of the goal
       reward      "goal_progress"   how fast it closes on the goal (m/s, clipped)
       reward      "goal_heading"    facing the goal while still far from it
       reward      "goal_reached"    1 on the first arrival of an attempt (once)
       reward      "goal_stay"       1 every step within radius (the way to earn more is to stay)
       curriculum  "course_levels"   a harder row only for robots that END the attempt at their goal, on their feet;
                                     an easier one for those that got less than down_share of the way, or fell
   While env.cmd_from_goal is True (training, evaluation, the probe) the velocity command env.cmd is set every control
   step to "toward the goal", so the gait terms keep working and a policy that reads velocity_command is steered there.

4. The test drive (rl_drive). The command the policy reads is exactly what the person asks:
   - a policy that reads velocity_command: keys and the gamepad reach it unchanged (env.cmd_from_goal is off: the goal
     terms no longer overwrite the command). A click on the ground sets a goal; while no key is held the drive steers
     there with the same law as training's goal command (toward the goal at most at the top speed, turning 0.8 x the
     angle off it), and stops within ARRIVE_M.
   - a policy that reads a goal: clicks set the goal; keys and the gamepad move it with the robot (a point ahead in the
     direction asked).
   A click on the robot pushes it.
"""
import math

import rl_terms as T
import rl_terrain

# ── 1. the course terrain ───────────────────────────────────────────────────────────────────────────────────────────
if "course" not in rl_terrain.KINDS:
    rl_terrain.KINDS = tuple(rl_terrain.KINDS) + ("course",)
rl_terrain.AMOUNT["course"] = "course"
rl_terrain.LIMITS_MIN["course"] = 0.0          # (row 0 may be flat floor)
rl_terrain.LIMITS_MAX["course"] = 1.0
rl_terrain.DEFAULT.setdefault("course_end", 3.5)

UP_SHARE = 0.75        # islands: the share of attempts that go up (A to B); the rest come down
REPORT_S = 300.0       # islands: the island-by-island report in the log, this often


def _rot(rpy):
    """3x3 rotation (numpy) of a rotation about x, then y, then z (fixed axes), radians"""
    import numpy as np
    r, p, y = rpy
    cx, sx, cy, sy, cz, sz = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def prop_boxes(pj, pos=(0.0, 0.0, 0.0), yaw=0.0, stretch_y=None, mirror=False, scale_z=1.0):
    """the collision boxes of an object (.prop.json, read) placed at pos turned by yaw (rad): [[cx, cy, cz, hx, hy, hz,
    R (9, row by row)], ...] in the world. stretch_y: make it this wide (m) across, keeping its steps; mirror: turned
    round (its high end where its low end was)."""
    import numpy as np
    out = []
    b = pj.get("bounds") or [[-0.5, -0.5, 0], [0.5, 0.5, 0]]
    half_w = max(1e-3, (float(b[1][1]) - float(b[0][1])) / 2)
    sy = (float(stretch_y) / 2 / half_w) if stretch_y else 1.0
    Ryaw = _rot((0.0, 0.0, yaw + (math.pi if mirror else 0.0)))
    P = np.array(pos, dtype=float)
    for g in pj.get("geoms") or []:
        if g.get("type") == "box":
            h = [float(v) for v in g["half_size"]]
        elif g.get("type") == "cylinder":          # (as its bounding box)
            h = [float(g["radius"]), float(g["radius"]), float(g["half_height"])]
        else:
            continue
        c = np.array([float(v) for v in g["pos"]])
        c[1] *= sy
        h[1] *= sy
        c[2] *= scale_z
        h[2] *= scale_z
        R = _rot([float(v) for v in (g.get("euler") or [0, 0, 0])])
        cw = Ryaw @ c + P
        Rw = Ryaw @ R
        out.append([float(x) for x in cw] + h + [float(x) for x in Rw.reshape(-1)])
    return out


def raster(boxes, X, Y, base=None):
    """the top of the boxes over points (X, Y, numpy arrays of one shape): the highest point of any box straight above
    or below each point, or base (0) where there is none"""
    import numpy as np
    H = np.zeros_like(X, dtype=np.float64) if base is None else base.astype(np.float64).copy()
    for bx in boxes:
        c, h, R = np.array(bx[0:3]), np.array(bx[3:6]), np.array(bx[6:15]).reshape(3, 3)
        d = R.T @ np.array([0.0, 0.0, 1.0])     # the world's up in the box's frame
        ax = (X - c[0]) * R[0, 0] + (Y - c[1]) * R[1, 0] + (0.0 - c[2]) * R[2, 0]
        ay = (X - c[0]) * R[0, 1] + (Y - c[1]) * R[1, 1] + (0.0 - c[2]) * R[2, 1]
        az = (X - c[0]) * R[0, 2] + (Y - c[1]) * R[1, 2] + (0.0 - c[2]) * R[2, 2]
        lo = np.full(X.shape, -np.inf)
        hi = np.full(X.shape, np.inf)
        ok = np.ones(X.shape, dtype=bool)
        for a, di, hh in ((ax, d[0], h[0]), (ay, d[1], h[1]), (az, d[2], h[2])):
            if abs(di) < 1e-9:
                ok &= np.abs(a) <= hh
            else:
                t1, t2 = (-hh - a) / di, (hh - a) / di
                lo = np.maximum(lo, np.minimum(t1, t2))
                hi = np.minimum(hi, np.maximum(t1, t2))
        hit = ok & (hi >= lo) & (hi > 0.0)
        H = np.where(hit, np.maximum(H, hi), H)
    return H


def box_item(size, pos, yaw=0.0):
    """a plain box (a landing, a platform) standing on z = pos[2]: size [x, y, height], pos [x, y, z] its foot's middle"""
    sx, sy, h = (float(v) for v in size)
    R = _rot((0.0, 0.0, yaw))
    return [float(pos[0]), float(pos[1]), float(pos[2]) + h / 2, sx / 2, sy / 2, h / 2] + [float(x) for x in R.reshape(-1)]


def island_boxes(isl, find):
    """an island ({"items": [...], "ab": [...]}) as boxes in its tile's frame (its middle at 0, 0)"""
    out = []
    for it in isl.get("items") or []:
        pos = (float(it.get("x", 0.0)), float(it.get("y", 0.0)), float(it.get("z", 0.0)))
        yaw = math.radians(float(it.get("yaw_deg", 0.0)))
        if it.get("box"):
            out.append(box_item(it["box"], pos, yaw))
        elif it.get("prop"):
            out += prop_boxes(find(it["prop"]), pos, yaw, scale_z=float(it.get("scale_z", 1.0)))
    return out


def course_boxes(course, find, tile):
    """a course (list of items) as boxes in the lane's frame (x along it, its middle at 0); find(name) gives a .prop.json read"""
    if isinstance(course, dict):
        return island_boxes(course, find)
    out = []
    for it in course:
        pj = find(it["prop"])
        b = pj.get("bounds") or [[-0.5, -0.5, 0], [0.5, 0.5, 0]]
        wide = float(it.get("width") or tile)
        if it.get("pair"):
            xmax = float(b[1][0])
            out += prop_boxes(pj, (-xmax, 0.0, 0.0), 0.0, wide)
            out += prop_boxes(pj, (xmax, 0.0, 0.0), 0.0, wide, mirror=True)
        else:
            out += prop_boxes(pj, (float(it.get("x", 0.0)), 0.0, 0.0), math.radians(float(it.get("yaw_deg", 0.0))), wide)
    return out


_heights0 = rl_terrain.heights


def _heights(s):
    """the field as before; then each "course" tile gets its lane's objects, their heights scaled by the row"""
    import numpy as np
    H, layout = _heights0(s)
    lanes = s.get("course_boxes") or []
    if "course" not in layout["kinds"] or not lanes:
        return H, layout
    res, tile = float(s["resolution"]), float(s["tile"])
    per = int(round(tile / res))
    nb = int(round(float(s["border"]) / res))
    c = (np.arange(per + 1) * res) - tile / 2
    U, V = np.meshgrid(c, c)
    rows = int(s["rows"])
    lo, hi = float(s["min"]["course"]), float(s["max"]["course"])
    cache = {}
    k = 0
    for ci, kind in enumerate(layout["kinds"]):
        if kind != "course":
            continue
        lane = k % len(lanes)
        k += 1
        if lane not in cache:
            cache[lane] = raster(lanes[lane], U, V)
        base = cache[lane]
        for r in range(rows):
            a = lo + (r / max(1, rows - 1)) * (hi - lo)
            r0, c0 = nb + r * per, nb + ci * per
            h = base * a
            h[:, 0] = 0.0
            h[:, -1] = 0.0          # (the lane's ends meet the next tile at 0)
            H[r0:r0 + per + 1, c0:c0 + per + 1] = h.astype(H.dtype)
    layout["course_lane"] = [((j % len(lanes)) if kd == "course" else -1) for j, kd in enumerate(layout["kinds"])]
    layout["course_end"] = float(s.get("course_end", 3.5))
    layout["course_ab"] = s.get("course_ab") or []
    return H, layout


rl_terrain.heights = _heights

_write_ply0 = rl_terrain.write_ply


def _write_ply(path, H, layout, cols=None, step=2):
    """islands: the 3D views get every column, so all the islands can be seen (they are mostly level floor)"""
    if any(layout.get("course_ab") or []):
        cols = None
    return _write_ply0(path, H, layout, cols=cols, step=step)


rl_terrain.write_ply = _write_ply

# the task file: the objects a course or the scene names, read from the files once (their boxes go into the task)
import rl_task  # noqa: E402

_load0 = rl_task.load


def _load(text_or_dict, files=None, rule="warn", log=None):
    task = _load0(text_or_dict, files=files, rule=rule, log=log)
    if files is None:
        return task
    import json
    import rl_model
    seen = {}

    def find(name):
        if name not in seen:
            f = rl_model.find_file(files, name)
            if not f:
                raise ValueError("The object %s is not among the files given to the block (the project's *.prop.json)." % name)
            with open(f, encoding="utf-8") as fh:
                seen[name] = json.load(fh)
        return seen[name]
    sc = task.get("scene") or {}
    t = sc.get("terrain")
    if isinstance(t, dict) and t.get("courses"):
        tile = float(t.get("tile") or rl_terrain.DEFAULT["tile"])
        t["course_boxes"] = [course_boxes(c, find, tile) for c in t["courses"]]
        t["course_ab"] = [[[float(v) for v in p] for p in (c.get("ab") or [])] if isinstance(c, dict) else [] for c in t["courses"]]
    # objects of the scene standing still (an environment's stairs and ramps): their boxes, for the ground under the robot
    for it in sc.get("items") or []:
        if isinstance(it, dict) and it.get("kind") == "prop" and not it.get("model") and it.get("size") and it.get("collide", True):
            sz = [float(v) for v in it["size"]]
            p = [float(v) for v in (list(it.get("position") or [0, 0, 0]) + [0, 0, 0])[:3]]
            it["_boxes"] = [box_item(sz, [p[0], p[1], p[2] - sz[2] / 2], math.radians(float((list(it.get("rpy_deg") or [0, 0, 0]) + [0, 0, 0])[2])))]
            continue
        if not isinstance(it, dict) or it.get("kind") != "prop" or not str(it.get("model") or "").lower().endswith(".prop.json"):
            continue
        try:
            pj = find(it["model"])
        except ValueError:
            continue
        if (pj.get("physics") or {}).get("movable") and not it.get("fixed", False):
            continue
        xyz = [float(v) for v in (list(it.get("position") or [0, 0, 0]) + [0, 0, 0])[:3]]
        rpy = [float(v) for v in (list(it.get("rpy_deg") or [0, 0, 0]) + [0, 0, 0])[:3]]
        it["_boxes"] = prop_boxes(pj, xyz, math.radians(rpy[2]))
    return task


rl_task.load = _load


# ── 2. the ground the robot sees ────────────────────────────────────────────────────────────────────────────────────
class PropGround:
    """the height of a floor with objects on it (their boxes), sampled every res metres over where they are"""

    def __init__(self, boxes, dev, res=0.05, margin=2.0):
        import numpy as np
        import torch
        xs = [b[0] for b in boxes]
        ys = [b[1] for b in boxes]
        r = max(max(b[3], b[4]) for b in boxes) * 1.5 + margin
        self.x0, self.y0 = min(xs) - r, min(ys) - r
        nx = int(math.ceil((max(xs) + r - self.x0) / res)) + 1
        ny = int(math.ceil((max(ys) + r - self.y0) / res)) + 1
        X, Y = np.meshgrid(self.x0 + np.arange(nx) * res, self.y0 + np.arange(ny) * res)
        self.H = torch.tensor(raster(boxes, X, Y), dtype=torch.float32, device=dev)
        self.res, self.nx, self.ny = res, nx, ny

    def height_at(self, x, y):
        import torch
        x = torch.nan_to_num(x, nan=0.0, posinf=1e6, neginf=-1e6)
        y = torch.nan_to_num(y, nan=0.0, posinf=1e6, neginf=-1e6)
        fx = (x - self.x0) / self.res
        fy = (y - self.y0) / self.res
        inside = (fx >= 0) & (fx <= self.nx - 1.001) & (fy >= 0) & (fy <= self.ny - 1.001)
        fx, fy = fx.clamp(0, self.nx - 1.001), fy.clamp(0, self.ny - 1.001)
        ix, iy = fx.floor().long(), fy.floor().long()
        ax, ay = fx - ix, fy - iy
        H = self.H
        h = (H[iy, ix] * (1 - ax) + H[iy, ix + 1] * ax) * (1 - ay) + (H[iy + 1, ix] * (1 - ax) + H[iy + 1, ix + 1] * ax) * ay
        return torch.where(inside, h, torch.zeros_like(h))


import rl_env  # noqa: E402

_init0 = rl_env.RobotEnv.__init__


def _init(self, task, sim, mjm, *a, **k):
    t = (task.get("scene") or {}).get("terrain") or {}
    cs = t.get("courses") or []
    self._island_titles = [(c.get("title") if isinstance(c, dict) else None) or ("island %d" % (i + 1)) for i, c in enumerate(cs)]
    self.cmd_from_goal = True        # (the test drive turns it off for policies that read velocity_command)
    _init0(self, task, sim, mjm, *a, **k)
    self.prop_ground = None
    if self.terrain is None:
        boxes = [b for it in ((task.get("scene") or {}).get("items") or []) if isinstance(it, dict) for b in (it.get("_boxes") or [])]
        if boxes:
            self.prop_ground = PropGround(boxes, self.dev)
            self.log("The ground under the robot includes the %d boxes of the scene's objects (what its height scan sees)." % len(boxes))
    # goals are placed at every reset, the first one included (the hooks must be there before it)
    if uses_goals(task):
        goal_state(self)


rl_env.RobotEnv.__init__ = _init
_ground0 = rl_env.RobotEnv.ground_under


def _ground_under(self, x, y):
    pg = getattr(self, "prop_ground", None)
    if pg is not None and self.terrain is None:
        return pg.height_at(x, y)
    return _ground0(self, x, y)


rl_env.RobotEnv.ground_under = _ground_under


def _scan_grid(e, p):
    """the scan's grid in the base's frame (x forward, y left), its middle ahead m in front of the base"""
    import torch
    nx, ny = T._scan_points(p)
    ahead = float(p.get("ahead", 0.0) or 0.0)
    key = ("scan", nx, ny, float(p["spacing"]), ahead)
    if key not in e.mem:
        xs = (torch.arange(nx, device=e.dev, dtype=torch.float32) - (nx - 1) / 2) * float(p["spacing"]) + ahead
        ys = (torch.arange(ny, device=e.dev, dtype=torch.float32) - (ny - 1) / 2) * float(p["spacing"])
        X, Y = torch.meshgrid(xs, ys, indexing="ij")
        e.mem[key] = (X.reshape(-1), Y.reshape(-1))
    return e.mem[key]


def _o_scan(e, p):
    import torch
    X, Y = _scan_grid(e, p)
    pos = e.base_pos()
    yaw = T.yaw_of(e.base_quat())
    c, s_ = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
    wx = pos[:, 0:1] + c * X[None] - s_ * Y[None]
    wy = pos[:, 1:2] + s_ * X[None] + c * Y[None]
    g = e.ground_under(wx, wy)
    return (pos[:, 2:3] - g - float(p["offset"])).clamp(-float(p["clip"]), float(p["clip"]))


_scan = T.CATALOG["observation"]["height_scan"]
_scan["params"] = dict(_scan["params"], ahead=(0.0, "m", "the grid's middle this far ahead of the base"))
_scan["fn"] = _o_scan
T.CATALOG["observation"]["height_map"] = dict(_scan, doc="The ground round the robot as its lidar maps it: heights on a grid round the base (forward and across), relative to the base (base − ground − offset), clipped. Read through the profile's lidar: its rate, latency and noise.")


def scan_points(e, p, i=0):
    """the scan's points of robot i in the world: [[x, y, ground z], ...] (for the Test view), as the policy reads them"""
    import torch
    X, Y = _scan_grid(e, p)
    pos = e.base_pos()[i]
    yaw = T.yaw_of(e.base_quat()[i:i + 1])[0]
    c, s_ = torch.cos(yaw), torch.sin(yaw)
    wx = pos[0] + c * X - s_ * Y
    wy = pos[1] + s_ * X + c * Y
    return torch.stack([wx, wy, e.ground_under(wx, wy)], -1)


# ── 3. goals ────────────────────────────────────────────────────────────────────────────────────────────────────────
GOAL = {"radius": (0.4, "m", "arrived within this of the goal"), "speed": (0.8, "m/s", "the speed of the command toward the goal"),
        "far": (3.0, "m", "goals further than this read as this far, in their direction")}
GOAL_TERMS = {"goal", "at_goal", "goal_progress", "goal_heading", "goal_reached", "goal_stay"}


def uses_goals(task):
    names = {o.get("term") for items in (task.get("observations") or {}).values() for o in items}
    names |= {r.get("term") for r in task.get("rewards") or []} | {c.get("term") for c in (task.get("conditions") or {}).values()}
    return bool(names & GOAL_TERMS)


def goal_state(e):
    """the goals: xy (n, 2), d0 (distance at the start), last (a step ago), d (now), reached, paid (goal_reached paid this
    attempt), down (an island attempt going down); set at every reset"""
    import torch
    st = e.mem.get("goal")
    if st is not None:
        return st
    n = e.n
    z = lambda dt=torch.float32: torch.zeros(n, dtype=dt, device=e.dev)   # noqa: E731
    st = {"xy": torch.zeros(n, 2, device=e.dev), "d0": z() + 1, "last": z() + 1, "d": z() + 1, "reached": z(torch.bool),
          "paid": z(torch.bool), "down": z(torch.bool), "tick": -1, "radius": 0.4, "speed": 0.8}
    e.mem["goal"] = st

    def reset(idx, st=st):
        place_start_and_goal(e, idx)
        d = (st["xy"][idx] - e.start_q[idx, 0:2]).norm(dim=-1)
        st["d0"][idx] = d.clamp(min=0.1)
        st["last"][idx] = d
        st["d"][idx] = d
        st["reached"][idx] = False
        st["paid"][idx] = False
    e.hooks.append(reset)
    reset(torch.arange(n, device=e.dev))
    return st


def place_start_and_goal(e, idx):
    """a course tile: start at one end of the lane, the goal at the other; an island: one of its start and end pairs;
    elsewhere in training, a goal 2 to 6 m away in any direction; in a test, the goal is where the robot stands"""
    import torch
    st = e.mem["goal"]
    k = idx.numel()
    T_ = e.terrain
    lanes = (T_.L.get("course_lane") if T_ is not None else None) or []
    if T_ is not None and lanes and any(l >= 0 for l in lanes):
        o = T_.origins(idx)
        abl = T_.L.get("course_ab") or []
        if any(abl):
            _island_start(e, idx, o, lanes, abl)
            return
        end = float(T_.L.get("course_end", 3.5))
        side = torch.where(torch.rand(k, device=e.dev, generator=e.g) < 0.5, -1.0, 1.0) if e.train else -torch.ones(k, device=e.dev)
        lat = e.U(k, -1.5, 1.5) if e.train else torch.zeros(k, device=e.dev)
        ax, ay = o[:, 0] + side * end, o[:, 1] + lat
        bx, by = o[:, 0] - side * end, o[:, 1] + lat + (e.U(k, -0.5, 0.5) if e.train else 0.0)
        e.start_q[idx, 0] = ax
        e.start_q[idx, 1] = ay
        e.start_q[idx, 2] = e.q0[2] + T_.height_at(ax, ay)
        face = torch.atan2(by - ay, bx - ax) + (e.U(k, -0.8, 0.8) if e.train else 0.0)
        e.start_q[idx, 3:7] = torch.stack([torch.cos(face / 2), torch.zeros_like(face), torch.zeros_like(face), torch.sin(face / 2)], -1)
        st["xy"][idx] = torch.stack([bx, by], -1) if e.train else torch.stack([ax, ay], -1)
        return
    p = e.start_q[idx, 0:2]
    if e.train:
        ang = e.U(k, -math.pi, math.pi)
        r = e.U(k, 2.0, 6.0)
        st["xy"][idx] = p + torch.stack([torch.cos(ang) * r, torch.sin(ang) * r], -1)
    else:
        st["xy"][idx] = p.clone()


def _island_start(e, idx, o, lanes, abl):
    """an island: one of its start and end pairs at random, UP_SHARE of them going up (A to B), the start a little
    moved and turned (in training); in a test the first pair, going up, the goal where the robot stands"""
    import torch
    st = e.mem["goal"]
    T_ = e.terrain
    key = "island_pairs"
    if key not in e.mem:
        mx = max(1, max(len(p) for p in abl))
        P = torch.zeros(len(lanes), mx, 4, device=e.dev)
        cnt = torch.zeros(len(lanes), dtype=torch.long, device=e.dev)
        for ci, ln in enumerate(lanes):
            pairs = abl[ln] if 0 <= ln < len(abl) else []
            if not pairs:
                pairs = [[-3.0, 0.0, 3.0, 0.0]]
            for j, p in enumerate(pairs[:mx]):
                P[ci, j] = torch.tensor(p[:4], device=e.dev)
            cnt[ci] = min(len(pairs), mx)
        e.mem[key] = (P, cnt)
    P, cnt = e.mem[key]
    k = idx.numel()
    col = T_.col[idx]
    if e.train:
        j = (torch.rand(k, device=e.dev, generator=e.g) * cnt[col].float()).long().clamp(max=P.shape[1] - 1)
        swap = torch.rand(k, device=e.dev, generator=e.g) >= UP_SHARE
    else:
        j = torch.zeros(k, dtype=torch.long, device=e.dev)
        swap = torch.zeros(k, dtype=torch.bool, device=e.dev)
    st["down"][idx] = swap
    pr = P[col, j]
    a, b = torch.where(swap[:, None], pr[:, 2:4], pr[:, 0:2]), torch.where(swap[:, None], pr[:, 0:2], pr[:, 2:4])
    jit = e.U(k, -0.25, 0.25, 2) if e.train else torch.zeros(k, 2, device=e.dev)
    ax, ay = o[:, 0] + a[:, 0] + jit[:, 0], o[:, 1] + a[:, 1] + jit[:, 1]
    bx, by = o[:, 0] + b[:, 0], o[:, 1] + b[:, 1]
    e.start_q[idx, 0] = ax
    e.start_q[idx, 1] = ay
    e.start_q[idx, 2] = e.q0[2] + T_.height_at(ax, ay)
    face = torch.atan2(by - ay, bx - ax) + (e.U(k, -0.8, 0.8) if e.train else 0.0)
    e.start_q[idx, 3:7] = torch.stack([torch.cos(face / 2), torch.zeros_like(face), torch.zeros_like(face), torch.sin(face / 2)], -1)
    st["xy"][idx] = torch.stack([bx, by], -1) if e.train else torch.stack([ax, ay], -1)


def command_toward(lx, ly, d, speed, radius):
    """the velocity command toward a point (lx, ly) m in the robot's frame, d m away: at most speed (m/s), slower as it
    gets close, turning 0.8 x the angle off it (clipped to 1 rad/s); still within radius. Works on tensors or floats."""
    if hasattr(lx, "dim"):
        import torch
        far = d > radius
        sp = torch.clamp(d, max=speed) / d.clamp(min=1e-6)
        z = torch.zeros_like(lx)
        return (torch.where(far, lx * sp, z), torch.where(far, ly * sp, z),
                torch.where(far, (0.8 * torch.atan2(ly, lx)).clamp(-1.0, 1.0), z))
    if d <= radius:
        return 0.0, 0.0, 0.0
    sp = min(d, speed) / max(d, 1e-6)
    return lx * sp, ly * sp, max(-1.0, min(1.0, 0.8 * math.atan2(ly, lx)))


def _local(e, xy, rows=None):
    """xy (n, 2) world points in the robots' frames: (forward, left, distance)"""
    import torch
    pos = e.base_pos()[:, 0:2] if rows is None else e.base_pos()[rows, 0:2]
    q = e.base_quat() if rows is None else e.base_quat()[rows]
    vec = xy - pos
    yaw = T.yaw_of(q)
    c, s_ = torch.cos(yaw), torch.sin(yaw)
    return c * vec[:, 0] + s_ * vec[:, 1], -s_ * vec[:, 0] + c * vec[:, 1], vec.norm(dim=-1)


def goal_tick(e):
    """once a control step: the distance to each goal, whether it is reached and, while env.cmd_from_goal, the velocity
    command toward it (what the gait terms read as "asked to move", and what a velocity policy is steered by)"""
    import torch
    st = goal_state(e)
    if st["tick"] == e.tick:
        return st
    st["tick"] = e.tick
    lx, ly, d = _local(e, st["xy"])
    st["last"] = torch.where(e.steps <= 1, d, st["d"])
    st["d"] = d
    st["reached"] = st["reached"] | (d < st["radius"])
    if getattr(e, "cmd_from_goal", True):
        e.cmd[:, 0], e.cmd[:, 1], e.cmd[:, 2] = command_toward(lx, ly, d, st["speed"], st["radius"])
    return st


def _g(e, p):
    st = goal_state(e)
    st["radius"], st["speed"] = float(p.get("radius", st["radius"])), float(p.get("speed", st["speed"]))
    return goal_tick(e)


@T.term("observation", "goal", "Where the goal is from the robot: forward and to the left (m; one further than far reads as that far, in its direction), and how far it is (m, at most 5).",
        dict(GOAL), size=lambda e, p: 3)
def _o_goal(e, p):
    import torch
    st = _g(e, p)
    lx, ly, d = _local(e, st["xy"])            # (worked out now, not from the last tick: the drive moves the goal)
    k = torch.clamp(d, max=float(p["far"])) / d.clamp(min=1e-6)
    return torch.stack([lx * k, ly * k, d.clamp(max=5.0)], -1)


@T.term("condition", "at_goal", "The robot is within radius of its goal.", dict(GOAL))
def _c_goal(e, p):
    st = _g(e, p)
    return st["d"] < st["radius"]


@T.term("reward", "goal_progress", "How fast the robot closes on its goal (m/s; moving away is negative), clipped to ±max.",
        dict(GOAL, max=(1.0, "m/s", "the most it counts")))
def _r_prog(e, p):
    st = _g(e, p)
    v = (st["last"] - st["d"]) / e.ctrl_dt
    v = v * (st["d"] > st["radius"] * 0.5).float()
    return v.clamp(-float(p["max"]), float(p["max"]))


@T.term("reward", "goal_heading", "Facing the goal while still far from it: the cosine of the angle between the robot's heading and the goal (−1 to 1), nothing within near.",
        dict(GOAL, near=(0.8, "m", "closer than this it may face any way")))
def _r_head(e, p):
    import torch
    st = _g(e, p)
    lx, ly, _ = _local(e, st["xy"])
    return torch.cos(torch.atan2(ly, lx)) * (st["d"] > float(p["near"])).float()


@T.term("reward", "goal_reached", "1 on the step the robot first arrives at its goal (once an attempt).", dict(GOAL))
def _r_reached(e, p):
    st = _g(e, p)
    now = (st["d"] < st["radius"]) & ~st["paid"]
    st["paid"] = st["paid"] | now
    return now.float()


@T.term("reward", "goal_stay", "1 for every step the robot is within radius of its goal.", dict(GOAL))
def _r_stay(e, p):
    st = _g(e, p)
    return (st["d"] < st["radius"]).float()


@T.term("curriculum", "course_levels", "Robots that END their attempt at their goal, on their feet, move to a harder row; those that got less than down_share of the way (or fell) to an easier one; those that pass the last row start again on a random one.",
        {"start_rows": (3, "", "robots start on rows 0 to this"), "down_share": (0.5, "", "got less than this share of the way: an easier row")})
class CourseLevels:
    def __init__(self, e, p):
        if e.terrain is None:
            raise ValueError("course_levels needs a terrain (scene.terrain with kind course).")
        self.e, self.p = e, p
        self._rep = None
        if e.train:
            e.terrain.start_rows(int(p["start_rows"]))

    def apply(self):
        pass

    def on_reset(self, idx):
        import torch
        e, T_ = self.e, self.e.terrain
        st = e.mem.get("goal")
        if not e.train or idx.numel() == 0 or st is None:
            return
        idx = idx[e.steps[idx] > 0]
        if idx.numel() == 0:
            return
        fell = e.failed_now[idx]
        there = (st["d"][idx] < st["radius"]) & ~fell
        share = 1.0 - st["d"][idx] / st["d0"][idx]
        row_before = T_.row[idx].clone()
        down_way = st["down"][idx].clone()
        up = there
        down = ((share < float(self.p["down_share"])) | fell) & ~up
        row = row_before + up.long() - down.long()
        top = T_.L["rows"]
        row = torch.where(row >= top, torch.randint(0, top, row.shape, device=e.dev, generator=e.g), row.clamp(min=0))
        T_.row[idx] = row
        try:
            self._report(idx, there, row_before, down_way)
        except Exception as ex:      # noqa: BLE001  (a report must not stop the training)
            if not getattr(self, "_rep_warned", False):
                self._rep_warned = True
                e.log("The island-by-island report failed: %s" % ex)

    def _report(self, idx, there, row_before, down_way):
        """every REPORT_S, island by island: the share of attempts that arrived going up and going down (all rows), the
        same for attempts going up on the hardest row alone (the objects as they are), and the mean row"""
        import time
        import torch
        e, T_ = self.e, self.e.terrain
        lanes = T_.L.get("course_lane") or []
        nc = len(lanes)
        if not nc or not any(T_.L.get("course_ab") or []):
            return
        if self._rep is None:
            z = lambda: torch.zeros(nc, device=e.dev)   # noqa: E731
            self._rep = {"nu": z(), "ou": z(), "nd": z(), "od": z(), "nt": z(), "ot": z(), "t": time.time()}
        r = self._rep
        col = T_.col[idx]
        up = ~down_way
        top = up & (row_before >= T_.L["rows"] - 1)
        for k_, m in (("nu", up), ("ou", there & up), ("nd", down_way), ("od", there & down_way), ("nt", top), ("ot", there & top)):
            r[k_].index_add_(0, col, m.float())
        if time.time() - r["t"] < REPORT_S:
            return
        r["t"] = time.time()
        titles = getattr(e, "_island_titles", [])
        rows = torch.zeros(nc, device=e.dev).index_add_(0, T_.col, T_.row.float())
        cnt = torch.zeros(nc, device=e.dev).index_add_(0, T_.col, torch.ones_like(T_.row, dtype=torch.float32)).clamp(min=1)

        def pct(a, b):
            return "%d%%" % round(100 * float(a) / float(b)) if float(b) > 0 else "-"
        parts = []
        for c in range(nc):
            ln = lanes[c]
            name = titles[ln] if 0 <= ln < len(titles) else "island %d" % (c + 1)
            parts.append("%s: up %s, down %s, hardest row up %s of %d, mean row %.1f" % (
                name, pct(r["ou"][c], r["nu"][c]), pct(r["od"][c], r["nd"][c]), pct(r["ot"][c], r["nt"][c]), int(r["nt"][c]), float(rows[c] / cnt[c]) + 1))
        e.log("Islands (last %d min; up and down over all rows, then going up on the hardest row alone) · " % round(REPORT_S / 60) + " · ".join(parts) + ".")
        for k_ in ("nu", "ou", "nd", "od", "nt", "ot"):
            r[k_].zero_()

    def update(self, it, success_rate, episodes):
        return False

    def penalty(self):
        return 0.0

    def state(self):
        return {"mean_row": float(self.e.terrain.row.float().mean())}

    def load(self, st):
        pass


# the training view's arrows (blue asked, green does) also for robots sent to a goal (no random commands: no cmd_spec)
import rl_viz  # noqa: E402

_item0 = rl_viz.Poser.item


def _poser_item(self, labels=None):
    e = getattr(self, "env", None)
    old = getattr(e, "cmd_spec", None) if e is not None else None
    tmp = e is not None and not old and isinstance(getattr(e, "mem", None), dict) and e.mem.get("goal") is not None
    if tmp:
        e.cmd_spec = {"toward_goal": True}
    try:
        return _item0(self, labels)
    finally:
        if tmp:
            e.cmd_spec = old


rl_viz.Poser.item = _poser_item


# ── 4. the test drive ───────────────────────────────────────────────────────────────────────────────────────────────
import rl_drive  # noqa: E402
import rl_train  # noqa: E402

AHEAD_M = 1.5          # a goal-reading policy driven by keys: the goal this far ahead, in the direction asked
ARRIVE_M = 0.35        # a clicked goal is reached within this


def _reads(env, term):
    return any(o.get("term") == term for o, _, _ in env.obs_groups.get("policy", []))


def _scan_params(env):
    for o, _, p in env.obs_groups.get("policy", []):
        if o.get("term") in ("height_map", "height_scan"):
            return p
    return None


class _DriveCtx:
    """the drive's context: the page's clicks (goals) and directed pushes taken out of its messages; the goal, the click
    and the height scan added to what it sends"""

    def __init__(self, ctx, box):
        self._c, self._b = ctx, box

    def __getattr__(self, k):
        return getattr(self._c, k)

    def messages(self, channel, *a, **k):
        out = self._c.messages(channel, *a, **k)
        if channel != "drive":
            return out
        keep = []
        for m in out or []:
            d = m.get("data") if isinstance(m, dict) else None
            if isinstance(d, dict) and ("goal" in d or (d.get("push") and d.get("dir"))):
                b = self._b
                if "goal" in d:
                    g = d.get("goal")
                    b["click"] = [float(g[0]), float(g[1])] if isinstance(g, (list, tuple)) and len(g) >= 2 else None
                if d.get("push") and d.get("dir"):
                    b["push"] = ([float(d["dir"][0]), float(d["dir"][1])], max(0.1, min(3.0, float(d.get("strength") or 0.8))))
                d = {k_: v for k_, v in d.items() if k_ not in ("goal", "push", "dir", "strength")}
                if not d:
                    continue
                m = dict(m, data=d)
            keep.append(m)
        return keep

    def telemetry(self, channel, data, *a, **k):
        b, env = self._b, self._b.get("env")
        if channel == "drive" and isinstance(data, dict) and env is not None and ("frames" in data or data.get("ready")):
            data = dict(data)
            try:
                p = b.get("scan")
                if p is not None:
                    data["scan"] = [round(float(v), 3) for v in scan_points(env, p).reshape(-1).tolist()]
                if b.get("clicks"):
                    data["goal"] = [round(float(x), 3) for x in b["goal"]] if b.get("goal") is not None else None
                    data["clicked"] = b.get("click")
                if b.pop("arrived", False):
                    data["event"] = data.get("event") or "goal_reached"
                    data["goal_reached"] = True
            except Exception as e:      # noqa: BLE001
                if not b.get("warned"):
                    b["warned"] = True
                    self._c.log("The height scan and the goal could not be sent to the Test view: %s" % e)
        return self._c.telemetry(channel, data, *a, **k)


def _arm(env, box, top):
    """each control step of the drive, before the physics: a directed push when the page asked for one, then the command
    or the goal from what the page said (see the module's notes, 4)"""
    import torch
    box["env"] = env
    box["scan"] = _scan_params(env)
    goal_policy = _reads(env, "goal")
    box["clicks"] = goal_policy or _reads(env, "velocity_command")
    env.cmd_from_goal = goal_policy        # (a velocity policy reads exactly the command the drive gives it)
    step0 = env.step

    def step(action, *a, **k):
        if box.get("push"):
            (dx, dy), s = box.pop("push")
            n = math.hypot(dx, dy) or 1.0
            env.sim.kick(torch.tensor([[dx / n * s, dy / n * s]], device=env.dev))
        if box["clicks"]:
            pos = env.base_pos()[0, 0:2]
            px, py = float(pos[0]), float(pos[1])
            cmd = [float(x) for x in env.cmd[0].tolist()]          # (what the keys or the stick ask, set by the drive)
            asked = abs(cmd[0]) + abs(cmd[1]) + abs(cmd[2]) > 0.05
            if asked:
                box["click"] = None                               # (a key or the stick takes over from a clicked goal)
            elif box.get("click") and math.hypot(box["click"][0] - px, box["click"][1] - py) < ARRIVE_M:
                box["click"] = None
                box["arrived"] = True
                box["hold"] = [px, py]
            if goal_policy:
                st = goal_state(env)
                if asked:
                    yaw = float(T.yaw_of(env.base_quat()[0:1])[0])
                    if abs(cmd[0]) + abs(cmd[1]) > 0.05:
                        ang = yaw + math.atan2(cmd[1], cmd[0]) + 0.6 * cmd[2]
                        r = AHEAD_M * min(1.0, math.hypot(cmd[0], cmd[1]) / 0.8) + 0.4
                    else:          # turning on the spot: a goal beside it, round the way asked
                        ang, r = yaw + (1.2 if cmd[2] > 0 else -1.2), 0.8
                    g = [px + math.cos(ang) * r, py + math.sin(ang) * r]
                    box["hold"] = None
                elif box.get("click"):
                    g = box["click"]
                else:
                    if box.get("hold") is None:
                        box["hold"] = [px, py]
                    g = box["hold"]
                box["goal"] = g
                st["xy"][0, 0], st["xy"][0, 1] = g[0], g[1]
            elif not asked:
                g = box.get("click")
                box["goal"] = g
                if g is not None:          # (steered to the click with training's law for a command toward a goal)
                    lx, ly, d = _local(env, torch.tensor([g], device=env.dev, dtype=torch.float32), torch.tensor([0], device=env.dev))
                    c = command_toward(float(lx[0]), float(ly[0]), float(d[0]), top[0], ARRIVE_M)
                    env.cmd[0, 0], env.cmd[0, 1], env.cmd[0, 2] = c
        return step0(action, *a, **k)
    env.step = step


_drive_prev = rl_drive.drive


def _drive_goal(ctx, task, files, policy_path, opts=None):
    box = {}
    top = [float((opts or {}).get("speed") or 0.8)]
    setup0 = rl_train.setup

    def setup(*a, **k):
        out = setup0(*a, **k)
        env = out[0]
        _arm(env, box, top)
        if _reads(env, "goal"):
            ctx.log("This policy goes to a goal: click the ground in the Test view to send it there (an orange sphere), click the robot to push it; keys and the gamepad move the goal with it.")
        elif box["clicks"]:
            ctx.log("This policy follows a velocity command: keys and the gamepad drive it directly; a click on the ground sends it there (it is steered toward the click), a click on the robot pushes it.")
        return out
    rl_train.setup = setup
    try:
        return _drive_prev(_DriveCtx(ctx, box), task, files, policy_path, opts)
    finally:
        rl_train.setup = setup0


rl_drive.drive = _drive_goal

# the islands probe (the workbench's Directions test, for islands scenarios)
try:
    import rl_probe  # noqa: E402,F401
except ImportError:
    pass
