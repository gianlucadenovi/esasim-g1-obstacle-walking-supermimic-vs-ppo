"""Robot Lab · terms for robots that handle things (arms, grippers, mobile manipulators), objects and targets in a
scenario's scene, and a curriculum term that makes any setting harder as the policy improves.

Scene items (scene.items) added here:

    {"kind": "object", "name": "cube", "shape": "box", "size": [0.05, 0.05, 0.05], "mass_kg": 0.1,
     "position": [0.5, 0, 0.4], "rpy_deg": [0, 0, 0], "friction": 1.0, "color": "#e4572e", "fixed": false}
        a simple object made on the spot: box (size: x y z), cylinder (size: diameter, height) or sphere (size:
        diameter); position is where its bottom centre rests; "fixed": true makes it part of the world (a table).
        The body is called by its name, so terms name it ("object": "cube").
    {"kind": "prop", "name": "crate", "model": "crate-plastic_413536033.prop.json", ...}
        a marketplace object, as before; with a name, terms can name it too
    {"kind": "target", "name": "goal", "position": [0.5, 0.2, 0.5], "range": [0.1, 0.1, 0.05], "radius": 0.03}
        a point to reach or to bring something to, drawn anew for each attempt within ±range of position (for a
        robot that moves about: from where the robot starts). No physics: terms read it as "target:goal".

Points: wherever a term takes a point, it may be a body of the robot or of the scene ("hand", "cube"),
"target:<name>", or a profile placeholder ("@ee": the robot's end effector).

Observations    point_pos (a point relative to the base, in the base's frame), point_delta (b − a, in the base's frame),
                object_quat, object_vel, object_height
Rewards         approach (1 − tanh(|a − b| / std)), distance (|a − b|), lifted, held (bodies touching an object),
                object_still
Conditions      near, lifted, object_below, touching_object, all_of (several conditions, some negated)
Events          random_object_pose (at reset)
Curriculum      ramp: any reward's weight or setting, any event's setting, a command range or a target's range moved
                from a start value to an end value in steps as the success rate passes a mark
"""
import copy
import json
import math
import os
import re
import tempfile

import rl_terms as T
import rl_model as _M
import rl_env as _E
import rl_profile as _P
import rl_viz as _V

# ── scene items: simple objects, named bodies ────────────────────────────────────────────────────────────────────────
_prop_body_orig = _M._prop_body
_build_orig = _M.build


def _obj_geom(o, body, name, scene):
    import xml.etree.ElementTree as ET
    shape = str(o.get("shape") or "box").lower()
    size = [float(v) for v in (list(o.get("size") or [0.05, 0.05, 0.05]) + [0.05, 0.05, 0.05])[:3]]
    fr = float(o.get("friction", scene.get("friction", 1.0)))
    a = {"name": name + "_g", "friction": "%g 0.01 0.0002" % fr, "condim": str(int(o.get("condim", 4))),
         "solref": "0.01 1", "solimp": "0.95 0.99 0.001"}
    col = _rgba(o.get("color"))
    if col:
        a["rgba"] = col
    if shape == "box":
        a.update(type="box", size="%g %g %g" % (size[0] / 2, size[1] / 2, size[2] / 2), pos="0 0 %g" % (size[2] / 2))
    elif shape == "cylinder":
        a.update(type="cylinder", size="%g %g" % (size[0] / 2, size[1] / 2), pos="0 0 %g" % (size[1] / 2))
    elif shape == "sphere":
        a.update(type="sphere", size="%g" % (size[0] / 2), pos="0 0 %g" % (size[0] / 2))
    else:
        raise ValueError("scene object %s: shape %s is not box, cylinder or sphere." % (name, shape))
    if not o.get("fixed"):
        a["mass"] = "%g" % max(1e-3, float(o.get("mass_kg", 0.1)))
    if not o.get("collide", True):
        a.update(contype="0", conaffinity="0")
    ET.SubElement(body, "geom", **a)


def _rgba(c):
    if not c:
        return None
    if isinstance(c, (list, tuple)):
        v = [float(x) for x in c] + [1.0]
        return " ".join("%g" % x for x in v[:4])
    s = str(c).lstrip("#")
    if len(s) == 6:
        return "%g %g %g 1" % tuple(int(s[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    return None


def _prop_body(wb, name, path, pos, quat, it, scene):
    """objects made on the spot (kind "object") and named props: the body takes the item's name"""
    import xml.etree.ElementTree as ET
    nm = str(it.get("name") or name)
    with open(path) as fh:
        p = json.load(fh)
    if p.get("rl_object"):
        o = p["item"]
        body = ET.SubElement(wb, "body", name=nm, pos=pos, quat=quat)
        movable = not o.get("fixed")
        if movable:
            ET.SubElement(body, "freejoint", name=nm + "_free")
        _obj_geom(o, body, nm, scene)
        return movable
    return _prop_body_orig(wb, nm, path, pos, quat, it, scene)


def _with_objects(task, files):
    """the task with its "object" items turned into props the model builder knows, and the files to find them"""
    items = (task.get("scene") or {}).get("items") or []
    if not any(isinstance(it, dict) and it.get("kind") == "object" for it in items):
        return task, files
    task = copy.deepcopy(task)
    d = tempfile.mkdtemp(prefix="rl_objects_")
    files = list(files)
    for i, it in enumerate(task["scene"]["items"]):
        if not isinstance(it, dict) or it.get("kind") != "object":
            continue
        nm = str(it.get("name") or "object_%d" % i)
        fn = os.path.join(d, "%s.rlobj.prop.json" % re.sub(r"[^A-Za-z0-9_.-]", "_", nm))
        with open(fn, "w") as fh:
            json.dump({"format": "esasim.prop/1", "rl_object": True, "item": it, "geoms": [1]}, fh)
        files.append(fn)
        it2 = dict(it, kind="prop", model=os.path.basename(fn), name=nm)
        task["scene"]["items"][i] = it2
    return task, files


def _build(task, files, needs=None, log=None):
    t2, f2 = _with_objects(task, files)
    return _build_orig(t2, f2, needs, log)


_M._prop_body = _prop_body
_M.build = _build


def scene_objects(task):
    """[(name, item)] of the scene's objects and named props, in order"""
    out = []
    for i, it in enumerate(((task.get("scene") or {}).get("items")) or []):
        if not isinstance(it, dict):
            continue
        if it.get("kind") == "object":
            out.append((str(it.get("name") or "object_%d" % i), it))
        elif it.get("kind") == "prop" and it.get("name"):
            out.append((str(it["name"]), it))
    return out


def scene_targets(task):
    return [(str(it.get("name") or "target_%d" % i), it) for i, it in enumerate(((task.get("scene") or {}).get("items")) or [])
            if isinstance(it, dict) and it.get("kind") == "target"]


# ── the environment: targets drawn at each reset; objects found by name ──────────────────────────────────────────────
_init_orig = _E.RobotEnv.__init__
_reset_orig = _E.RobotEnv.reset


def _init(self, task, sim, mjm, *a, **k):
    import mujoco
    bad = [mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or "#%d" % i for i in range(mjm.nu)
           if int(mjm.actuator_trntype[i]) != int(mujoco.mjtTrn.mjTRN_JOINT)]
    if bad:
        raise ValueError("The actuators %s drive a tendon or a site, not a joint: Robot Lab drives joints. Import the robot with "
                         "Robot Lab's New robot (it turns a tendon-driven gripper into a joint-driven one), or give those "
                         "actuators joint=\"...\" in the robot file." % ", ".join(bad))
    # the targets' settings first: curriculum terms (made by the original constructor) may ramp them
    self.target_spec = {}
    for nm, it in scene_targets(task):
        p = [float(v) for v in (list(it.get("position") or [0, 0, 0]) + [0, 0, 0])[:3]]
        self.target_spec[nm] = {"position": p, "range": [float(v) for v in (list(it.get("range") or [0, 0, 0]) + [0, 0, 0])[:3]]}
    _init_orig(self, task, sim, mjm, *a, **k)
    import torch
    self.targets = {nm: torch.tensor(sp["position"], device=self.dev).repeat(self.n, 1) for nm, sp in self.target_spec.items()}


def _reset(self, idx):
    _reset_orig(self, idx)
    if not getattr(self, "targets", None) or idx.numel() == 0:
        return
    import torch
    k = idx.numel()
    for nm, sp in self.target_spec.items():
        c = torch.tensor(sp["position"], device=self.dev)
        r = torch.tensor(sp["range"], device=self.dev)
        p = c + (2 * torch.rand(k, 3, device=self.dev, generator=self.g) - 1) * r
        if self.floating:
            p[:, 0:2] += self.start_q[idx, 0:2]
        self.targets[nm][idx] = p


_E.RobotEnv.__init__ = _init
_E.RobotEnv.reset = _reset


def _free(e, name):
    """(qpos address, dof address) of the free joint of a scene object"""
    key = ("free", name)
    if key not in e.mem:
        import mujoco
        b = e.body_id(name)
        j = next((j for j in range(e.m.njnt) if int(e.m.jnt_bodyid[j]) == b and int(e.m.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE)), None)
        if j is None:
            raise ValueError("%s does not move (it has no free joint): a fixed object." % name)
        e.mem[key] = (int(e.m.jnt_qposadr[j]), int(e.m.jnt_dofadr[j]))
    return e.mem[key]


def point(e, spec):
    """(n, 3) world position of a point: a body, or target:<name>"""
    s = str(spec or "")
    if s.startswith("target:"):
        nm = s[7:]
        if nm not in getattr(e, "targets", {}):
            raise ValueError("No target called %s in the scene (scene.items of kind target: %s)." % (nm, ", ".join(getattr(e, "targets", {})) or "none"))
        return e.targets[nm]
    if not s:
        return e.base_pos()
    if s in ("@ee", "@end_effector"):
        ee = (e.task.get("robot") or {}).get("end_effector")
        if not ee:
            raise ValueError("@ee: the robot profile names no end effector (body.end_effector).")
        s = ee
    return e.body_pos(s)


def _in_base(e, v):
    return T.quat_rotate_inv(e.base_quat(), v)


def _start_height(e, name):
    key = ("z0", name)
    if key not in e.mem:
        try:
            a, _ = _free(e, name)
            e.mem[key] = float(e.q0[a + 2])
        except ValueError:
            e.mem[key] = float(e.body_pos(name)[0, 2])
    return e.mem[key]


# ── observations ─────────────────────────────────────────────────────────────────────────────────────────────────────
@T.term("observation", "point_pos", "Where a point is (a body of the robot or the scene, or target:<name>), relative to the robot's base, in the base's frame (m).",
        {"point": ("", "", "the point: a body (hand, cube), target:<name>, or @ee")}, size=lambda e, p: 3)
def _o_ppos(e, p):
    return _in_base(e, point(e, p["point"]) - e.base_pos())


@T.term("observation", "point_delta", "From one point to another (b − a), in the base's frame (m): the hand to the cube, the cube to the goal.",
        {"a": ("", "", "from (a body, target:<name> or @ee)"), "b": ("", "", "to")}, size=lambda e, p: 3)
def _o_pdelta(e, p):
    return _in_base(e, point(e, p["b"]) - point(e, p["a"]))


@T.term("observation", "object_quat", "A scene object's orientation (w, x, y, z, with w ≥ 0), in the world.", {"object": ("", "", "the object's name")}, size=lambda e, p: 4)
def _o_oquat(e, p):
    q = e.sim.xquat[:, e.body_id(p["object"])].float()
    return q * (q[:, :1] >= 0).float().mul(2).sub(1)


@T.term("observation", "object_vel", "A movable scene object's linear velocity (m/s), in the base's frame.", {"object": ("", "", "the object's name")}, size=lambda e, p: 3)
def _o_ovel(e, p):
    _, va = _free(e, p["object"])
    return _in_base(e, e.v()[:, va:va + 3])


@T.term("observation", "object_height", "How high a scene object is above where it started (m).", {"object": ("", "", "the object's name")}, size=lambda e, p: 1)
def _o_oh(e, p):
    return (e.body_pos(p["object"])[:, 2] - _start_height(e, p["object"])).unsqueeze(-1)


# ── rewards ──────────────────────────────────────────────────────────────────────────────────────────────────────────
def _dist(e, p):
    return (point(e, p["b"]) - point(e, p["a"])).norm(dim=-1)


@T.term("reward", "approach", "Closeness of two points: 1 − tanh(|a − b| / std), from 0 (far) to 1 (there). The hand to the cube, the cube to the goal. Use a positive weight.",
        {"a": ("@ee", "", "a point (a body, target:<name> or @ee)"), "b": ("", "", "the other point"), "std": (0.1, "m", "how near counts")})
def _r_approach(e, p):
    import torch
    return 1.0 - torch.tanh(_dist(e, p) / float(p["std"]))


@T.term("reward", "distance", "The distance between two points (m). Use a negative weight.",
        {"a": ("@ee", "", "a point"), "b": ("", "", "the other point")})
def _r_distance(e, p):
    return _dist(e, p)


@T.term("reward", "lifted", "1 while a scene object is higher than a height above where it started.",
        {"object": ("", "", "the object"), "min_height": (0.04, "m", "lifted by at least this")})
def _r_lifted(e, p):
    return (e.body_pos(p["object"])[:, 2] - _start_height(e, p["object"]) > float(p["min_height"])).float()


def _touch_needs(nd, p):
    for b in p["bodies"]:
        nd.sensor("rl_touch_%s_%s" % (b, p["object"]), "contact", body1=b, body2=p["object"], data="found", reduce="mindist", num="1")


def _touching(e, p):
    import torch
    return torch.stack([e.sensor("rl_touch_%s_%s" % (b, p["object"]))[:, 0] > 0 for b in p["bodies"]], -1)


@T.term("reward", "held", "1 while all of some bodies (the fingers) touch a scene object: a grasp.",
        {"bodies": ([], "", "the bodies (@fingers: the profile's)"), "object": ("", "", "the object")}, needs=_touch_needs)
def _r_held(e, p):
    return _touching(e, p).all(-1).float()


@T.term("reward", "object_still", "Stillness of a movable scene object: exp(−|v|² / sigma). Use a positive weight (a placed object that stays put).",
        {"object": ("", "", "the object"), "sigma": (0.05, "m²/s²", "how strict")})
def _r_ostill(e, p):
    import torch
    _, va = _free(e, p["object"])
    return torch.exp(-(e.v()[:, va:va + 3] ** 2).sum(-1) / float(p["sigma"]))


# ── conditions ───────────────────────────────────────────────────────────────────────────────────────────────────────
@T.term("condition", "near", "Two points are within a distance: the hand at the cube, the cube at the goal.",
        {"a": ("@ee", "", "a point"), "b": ("", "", "the other point"), "within": (0.03, "m", "at most this far apart")})
def _c_near(e, p):
    return _dist(e, p) < float(p["within"])


@T.term("condition", "lifted", "A scene object is higher than a height above where it started.",
        {"object": ("", "", "the object"), "min_height": (0.04, "m", "lifted by at least this")})
def _c_lifted(e, p):
    return e.body_pos(p["object"])[:, 2] - _start_height(e, p["object"]) > float(p["min_height"])


@T.term("condition", "object_below", "A scene object is below a height (dropped off the table, fallen).",
        {"object": ("", "", "the object"), "max_height": (0.0, "m", "below this, in the world")})
def _c_below(e, p):
    return e.body_pos(p["object"])[:, 2] < float(p["max_height"])


@T.term("condition", "touching_object", "Some bodies (the fingers) touch a scene object: all of them, or any.",
        {"bodies": ([], "", "the bodies"), "object": ("", "", "the object"), "all": (True, "", "all of them (else any)")}, needs=_touch_needs)
def _c_touch(e, p):
    c = _touching(e, p)
    return c.all(-1) if p["all"] else c.any(-1)


@T.term("condition", "all_of", "Several named conditions at once; a name starting with ! means that condition does not hold (placed: on_spot and !let_go).",
        {"names": ([], "", "the conditions (defined in the same task), ! before a name to negate it")})
def _c_all(e, p):
    import torch
    out = torch.ones(e.n, dtype=torch.bool, device=e.dev)
    by = {nm: (fn, pp) for nm, fn, pp in e.conds}
    for n in p["names"]:
        neg = str(n).startswith("!")
        k = str(n)[1:] if neg else str(n)
        if k not in by:
            raise ValueError("all_of: no condition called %s." % k)
        if by[k][0] is _c_all:
            raise ValueError("all_of: %s is itself an all_of." % k)
        c = by[k][0](e, by[k][1])
        out = out & (~c if neg else c)
    return out


# ── events ───────────────────────────────────────────────────────────────────────────────────────────────────────────
@T.term("event", "random_object_pose", "At reset: move a movable scene object by a random amount from where the scenario puts it, and turn it about the vertical.",
        {"object": ("", "", "the object"), "range": ([0.1, 0.1], "m", "± this in x and y"), "yaw_deg": (180.0, "deg", "± this about the vertical")})
def _e_opose(e, p, idx):
    import torch
    a, _ = _free(e, p["object"])
    k = idx.numel()
    r = list(p["range"]) + [0, 0]
    q = e.start_q[idx]
    q[:, a] += e.U(k, -float(r[0]), float(r[0]))
    q[:, a + 1] += e.U(k, -float(r[1]), float(r[1]))
    yr = math.radians(float(p["yaw_deg"]))
    if yr > 0:
        yaw = e.U(k, -yr, yr)
        qz = torch.stack([torch.cos(yaw / 2), torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(yaw / 2)], -1)
        q[:, a + 3:a + 7] = T.quat_mul(qz, q[:, a + 3:a + 7])
    if e.floating:
        q[:, a:a + 2] += q[:, 0:2] - e.q0[0:2]
    e.start_q[idx] = q


# ── curriculum: ramp any setting ─────────────────────────────────────────────────────────────────────────────────────
@T.term("curriculum", "ramp", "Makes a setting harder step by step: from 'from' to 'to' in 'steps' steps, one step each time the success rate passes a mark. "
        "What it sets (setting): reward:<name>.weight, reward:<name>.<setting>, event:<term>.<setting>, termination:<term>.<setting>, command:<key> "
        "(lin_x, ang_z, ...), target:<name>.range or target:<name>.position. Numbers or lists of numbers.",
        {"setting": ("", "", "what it sets (see above)"), "from": (0.0, "", "the easy value"), "to": (1.0, "", "the hard value"),
         "steps": (10, "", "steps from easy to hard"), "promote_at": (0.7, "", "success rate that makes it one step harder"),
         "min_episodes": (300, "", "attempts counted before each change"), "min_iterations": (10, "", "iterations between changes"),
         "in_score": (True, "", "the score counts only the share of the way to the hard value (100% needs it done at its hardest)")})
class Ramp:
    def __init__(self, e, p):
        self.e, self.p = e, p
        self.at = 0
        self.steps = max(1, int(p["steps"]))
        self.last_it = 0
        self._where()
        self.apply_value()

    def _where(self):
        e, s = self.e, str(self.p["setting"])
        m = re.fullmatch(r"(reward|event|termination|command|target):([^.]+)(?:\.(.+))?", s)
        if not m:
            raise ValueError("ramp.setting %s: write reward:<name>.weight, reward:<name>.<setting>, event:<term>.<setting>, termination:<term>.<setting>, command:<key> or target:<name>.range." % s)
        kind, name, key = m.groups()
        self.kind, self.name, self.key = kind, name, key
        if kind == "reward":
            hit = [(r, p) for r, _, p in e.rewards if (r.get("name") or r["term"]) == name]
            if not hit:
                raise ValueError("ramp.setting %s: no reward called %s." % (s, name))
            self.ref = hit
        elif kind == "event":
            fn = (T.CATALOG["event"].get(name) or {}).get("fn")
            hit = [p for f, p in e.ev_startup + e.ev_reset + e.ev_interval if f is fn]
            if not hit:
                raise ValueError("ramp.setting %s: the task has no %s event." % (s, name))
            self.ref = hit
        elif kind == "termination":
            hit = [p for t, _, p in e.terms if t["term"] == name]
            if not hit:
                raise ValueError("ramp.setting %s: the task has no %s termination." % (s, name))
            self.ref = hit
        elif kind == "command":
            self.ref = e.cmd_spec
        else:
            if name not in getattr(e, "target_spec", {}):
                raise ValueError("ramp.setting %s: no target called %s in the scene." % (s, name))
            self.ref = e.target_spec[name]

    def value(self):
        u = self.at / float(self.steps)
        a, b = self.p["from"], self.p["to"]
        if isinstance(a, list) or isinstance(b, list):
            a = a if isinstance(a, list) else [a] * len(b)
            b = b if isinstance(b, list) else [b] * len(a)
            return [float(x) + (float(y) - float(x)) * u for x, y in zip(a, b)]
        return float(a) + (float(b) - float(a)) * u

    def apply_value(self):
        v = self.value()
        if self.kind == "reward":
            for r, p in self.ref:
                if self.key in (None, "weight"):
                    r["weight"] = v
                else:
                    p[self.key] = v
        elif self.kind in ("event", "termination"):
            for p in self.ref:
                p[self.key] = v
        elif self.kind == "command":
            self.ref[self.name] = v
        else:
            self.ref[self.key or "range"] = v

    def apply(self):
        pass

    def update(self, it, success_rate, episodes):
        p = self.p
        if self.at < self.steps and episodes >= min(int(p["min_episodes"]), max(100, self.e.n)) and it - self.last_it >= int(p["min_iterations"]) and success_rate > float(p["promote_at"]):
            self.at += 1
            self.last_it = it
            self.apply_value()
            self.e.log("Curriculum: %s is now %s (step %d of %d)." % (p["setting"], json.dumps(self.value()), self.at, self.steps))
            return True
        return False

    def penalty(self):
        return (1.0 - self.at / float(self.steps)) if self.p.get("in_score", True) else 0.0

    def state(self):
        return {"level": self.at}

    def load(self, st):
        if st and st.get("level") is not None:
            self.at = min(self.steps, int(st["level"]))
            self.apply_value()


# ── the robot profile: @ee and @fingers ──────────────────────────────────────────────────────────────────────────────
_ph_orig = _P._placeholders


def _placeholders(x, pr):
    body = pr.get("body") or {}

    def sub(v):
        if isinstance(v, dict):
            return {k: sub(w) for k, w in v.items()}
        if isinstance(v, list):
            out = []
            for w in v:
                if w == "@fingers":
                    out.extend(list(body.get("fingers") or []))
                else:
                    out.append(sub(w))
            return out
        if isinstance(v, str):
            if v in ("@ee", "@end_effector"):
                if not body.get("end_effector"):
                    raise ValueError("%s: the robot profile has no body.end_effector." % v)
                return body["end_effector"]
            if v == "@fingers":
                if not body.get("fingers"):
                    raise ValueError("@fingers: the robot profile has no body.fingers.")
                return list(body["fingers"])
            if v.startswith("target:@"):
                return v
        return v
    out = _ph_orig(sub(x), pr)
    if isinstance(out, dict) and isinstance(out.get("robot"), dict):
        if body.get("end_effector"):
            out["robot"].setdefault("end_effector", body["end_effector"])
        if body.get("fingers"):
            out["robot"].setdefault("fingers", list(body["fingers"]))
    return out


_P._placeholders = _placeholders
_P.NOISE_OF.update({("pose_tracker", "point_pos"): "position_m", ("pose_tracker", "point_delta"): "position_m",
                    ("pose_tracker", "object_quat"): "orientation", ("pose_tracker", "object_vel"): "velocity",
                    ("pose_tracker", "object_height"): "position_m"})


# ── the 3D views: the objects and targets, with each robot shown ─────────────────────────────────────────────────────
_poser_init = _V.Poser.__init__
_poser_item = _V.Poser.item
_scene_orig = _V.scene_file


def _poser_init_(self, env, rf_qadr, k=4, hz=5.0, ctx=None):
    _poser_init(self, env, rf_qadr, k, hz, ctx)
    if not getattr(env, "floating", True):
        # robots bolted down all stand at the same place: set them out side by side, with their objects
        side = max(1, int(math.ceil(math.sqrt(max(1, self.k)))))
        reach = float((((getattr(env, "task", None) or {}).get("scene") or {}).get("view_spacing")) or 2.0)
        self.offset = [[(i % side) * reach, (i // side) * reach] for i in range(self.k)]
    task = getattr(env, "task", None) or {}
    self._objs = [(nm, it) for nm, it in scene_objects(task) if it.get("kind") == "object"]
    self._tgts = [nm for nm, _ in scene_targets(task)]


def _poser_item_(self, labels=None):
    out = _poser_item(self, labels)
    e = self.env
    if self.k == 0 or not (getattr(self, "_objs", None) or getattr(self, "_tgts", None)):
        return out
    sel = list(self.sel)
    flat = []
    for nm, it in self._objs:
        b = e.body_id(nm)
        P = e.sim.xpos[sel, b].float().cpu().tolist()
        Q = e.sim.xquat[sel, b].float().cpu().tolist()
        lst = []
        for i in range(self.k):
            pos = [round(P[i][0] + self.offset[i][0], 4), round(P[i][1] + self.offset[i][1], 4), round(P[i][2], 4)]
            w, x, y, z = Q[i]
            q = [round(x, 5), round(y, 5), round(z, 5), round(w, 5)]
            lst.append({"id": i, "pos": pos, "quat": q})
            flat.append(["%s-%d" % (nm, i)] + pos + q)
        out["obj_" + nm] = lst
    for nm in self._tgts:
        P = e.targets[nm][sel].float().cpu().tolist()
        lst = []
        for i in range(self.k):
            pos = [round(P[i][0] + self.offset[i][0], 4), round(P[i][1] + self.offset[i][1], 4), round(P[i][2], 4)]
            lst.append({"id": i, "pos": pos})
            flat.append(["target:%s-%d" % (nm, i)] + pos + [0, 0, 0, 1])
        out["tgt_" + nm] = lst
    out["objects"] = flat
    return out


def _size3(it):
    shape = str(it.get("shape") or "box").lower()
    s = [float(v) for v in (list(it.get("size") or [0.05, 0.05, 0.05]) + [0.05, 0.05, 0.05])[:3]]
    if shape == "cylinder":
        return [s[0], s[0], s[1]]
    if shape == "sphere":
        return [s[0], s[0], s[0]]
    return s


def object_shapes(task):
    """[{name, shape, size (x y z, m), color, fixed, kind}] of the scene's objects and targets: for the dashboard"""
    out = []
    for nm, it in scene_objects(task):
        if it.get("kind") == "object":
            out.append({"name": nm, "shape": str(it.get("shape") or "box"), "size": _size3(it), "color": it.get("color") or "#e4572e", "fixed": bool(it.get("fixed"))})
    for nm, it in scene_targets(task):
        r = float(it.get("radius", 0.03))
        out.append({"name": "target:" + nm, "shape": "sphere", "size": [2 * r] * 3, "color": it.get("color") or "#22c55e", "target": True})
    return out


def _scene_file(task, robot_model, k=4, title=None, terrain=None):
    sc = _scene_orig(task, robot_model, k, title, terrain)
    extra = []
    for o in object_shapes(task):
        if o.get("target"):
            nm = o["name"][7:]
            extra.append({"each": "@robots.tgt_" + nm, "id": "tgt-%s-{@item.id}" % nm, "shape": "sphere", "size": o["size"][0],
                          "color": o["color"], "opacity": 0.5, "position": "@item.pos"})
        else:
            extra.append({"each": "@robots.obj_" + o["name"], "id": "obj-%s-{@item.id}" % o["name"], "shape": "box" if o["shape"] == "box" else o["shape"],
                          "size": o["size"], "color": o["color"], "position": "@item.pos", "quat": "@item.quat"})
    sc["models"] = sc.get("models", []) + extra
    return sc


_robot_file_orig = _V.robot_file


def _robot_file(mjm, root=None, name=None):
    """a robot bolted down among the scene's objects: its root is the world's child with the most joints under it (an
    object's free joint must not make it the robot)"""
    import mujoco
    if root is None and not (mjm.njnt and int(mjm.jnt_type[0]) == int(mujoco.mjtJoint.mjJNT_FREE)):
        kids = [b for b in range(1, mjm.nbody) if int(mjm.body_parentid[b]) == 0]

        def joints_under(b):
            n, todo = 0, [b]
            while todo:
                x = todo.pop()
                n += sum(1 for j in range(int(mjm.body_jntnum[x])) if int(mjm.jnt_type[int(mjm.body_jntadr[x]) + j]) in (2, 3))
                todo += [c for c in range(1, mjm.nbody) if int(mjm.body_parentid[c]) == x and c != x]
            return n
        if kids:
            root = max(kids, key=joints_under)
    return _robot_file_orig(mjm, root=root, name=name)


_V.robot_file = _robot_file
_V.Poser.__init__ = _poser_init_
_V.Poser.item = _poser_item_
_V.scene_file = _scene_file
