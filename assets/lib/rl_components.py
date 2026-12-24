"""Robot Lab · components: the robot's own sensors and motors, from their datasheets (esasim_component), in training.

A robot profile names the parts its robot carries:

    "sensors": [{"id": "imu", "component": "bosch-bmi088", "settings": {"output_rate_hz": 500}}, ...,
                {"id": "estimator", "component": "unitree-go2-leg-odometry", "inputs": ["imu", "foot_contacts"]}],
    "actuators": [{"group": "knees", "component": "unitree-go2-knee", "kp": 44.35, "kv": 1.33}, ...]

and its observations read them as before ({"term": "base_ang_vel", "from": "imu"}). Then:

    sensors     the policy reads each observation through the part's code: the term's value as the simulator knows it,
                plus the part's error at this instant (bias, scale, noise, quantisation, filter lag, latency, its own
                sample rate). The critic still reads the truth. A part named by a sensor replaces the sensor's generic
                noise, latency and rate (those settings are the part's own now).
    actuators   the part writes the motor model the simulation runs at every physics step (torque-speed envelope,
                inertia, friction, delay); every control step it runs its slow side (heat) and may derate the motor.

Nothing else in Robot Lab changes: this module wraps rl_task.load, rl_task.needs and RobotEnv when imported (rl_task
imports it). A profile without components works as before.

A robot whose physics broke (not-a-number states, until it is reset) reads zeros, and its reward terms count as zero, so
neither the networks nor the scores (speed kept, gait) take in a NaN.
"""
import copy

import esasim_component as ec
import rl_env
import rl_profile
import rl_task

# the term each part's reading stands for, and the simulator's truth of the same quantity (so the part's error can be
# added to whatever the term makes of it: joint_pos is relative to the default pose, say)
TRUTH_OF = {
    "base_ang_vel": lambda e: e.base_ang_vel_local(),
    "projected_gravity": lambda e: e.projected_gravity(),
    "base_lin_vel": lambda e: e.base_lin_vel_local(),
    "joint_pos": lambda e: e.jq(),
    "joint_vel": lambda e: e.jv(),
}

_FILES = {"files": None}


# ── reading a scenario: the profile's parts into the task ───────────────────────────────────────────────────────────
_load = rl_task.load


def load(text_or_dict, files=None, rule="warn", log=None):
    _FILES["files"] = files
    try:
        return _load(text_or_dict, files, rule, log)
    finally:
        _FILES["files"] = None


_expand = rl_profile.expand


def expand(raw, pr, rule="warn", log=None, motors=None):
    if not pr or not (any(s.get("component") for s in pr.get("sensors") or []) or any(a.get("component") for a in pr.get("actuators") or [])):
        return _expand(raw, pr, rule, log, motors)
    defs = ec.load_all(_FILES["files"] or [])
    pr = copy.deepcopy(pr)
    motors = dict(motors or {})

    def definition(cid, where):
        d = defs.get(cid)
        if d is None:
            raise ValueError("%s: no component called %s among the files (put %s.component.json and its code in the robot's components/ folder)." % (where, cid, cid))
        bad = ec.problems(d)
        if bad:
            raise ValueError("component %s (%s): %s." % (cid, d.get("_file", ""), "; ".join(bad)))
        return d

    parts = {"sensors": {}, "actuators": [], "feet": list((pr.get("body") or {}).get("feet") or [])}
    for i, a in enumerate(pr.get("actuators") or []):
        cid = a.get("component")
        if not cid:
            continue
        d = definition(cid, "robot profile actuators[%d]" % i)
        if d["role"] != "actuator":
            raise ValueError("robot profile actuators[%d]: %s is a %s, not an actuator." % (i, cid, d["role"]))
        inst = ec.make(d, 1, "cpu", 0.02, None, train=False, overrides=a.get("settings"))
        motors[cid] = inst.motor_model()
        a["motor"] = cid
        parts["actuators"].append({"group": a.get("group"), "joints": a.get("joints"), "component": cid, "settings": a.get("settings") or {},
                                   "definition": _public(d)})
    for s in pr.get("sensors") or []:
        cid = s.get("component")
        if not cid:
            continue
        d = definition(cid, "robot profile sensor %s" % s.get("id"))
        if d["role"] != "sensor":
            raise ValueError("robot profile sensor %s: %s is an actuator, not a sensor." % (s.get("id"), cid))
        s.setdefault("outputs", list(d.get("gives") or []))
        for k in ("noise", "latency_ms", "rate_hz"):
            s.pop(k, None)                      # the part's own settings, not the generic ones
        parts["sensors"][s["id"]] = {"component": cid, "settings": s.get("settings") or {}, "inputs": list(s.get("inputs") or []),
                                     "mount": s.get("mount"), "definition": _public(d)}
    task = _expand(raw, pr, rule, log, motors)
    for grp, items in (task.get("observations") or {}).items():
        for o in items:
            src = o.get("from")
            if src in parts["sensors"]:
                if o.get("term") not in (parts["sensors"][src]["definition"].get("gives") or []):
                    raise ValueError("observations.%s %s: the part %s does not give %s." % (grp, o.get("term"), parts["sensors"][src]["component"], o.get("term")))
                if grp == "policy":
                    o["component_sensor"] = src
    task["components"] = parts
    if log:
        log("Parts from their datasheets: %s." % ", ".join(["%s (%s)" % (k, v["component"]) for k, v in parts["sensors"].items()] +
                                                         ["%s (%s)" % (a["group"] or a["joints"], a["component"]) for a in parts["actuators"]]))
    return task


def _public(d):
    return {k: v for k, v in d.items() if not k.startswith("_")}


_needs = rl_task.needs


def needs(task):
    nd = _needs(task)
    parts = task.get("components") or {}
    if any("foot_force" in (s["definition"].get("needs") or []) for s in (parts.get("sensors") or {}).values()):
        for b in parts.get("feet") or []:
            nd.sensor("cmp_ff_%s" % b, "contact", body1=b, geom2="floor", data="force", reduce="mindist", num="1")
    return nd


rl_task.load = load
rl_task.needs = needs
rl_profile.expand = expand


# ── the environment: parts sense and drive ──────────────────────────────────────────────────────────────────────────
E = rl_env.RobotEnv
_init, _reset, _step = E.__init__, E.reset, E.step


def _env_init(self, task, sim, mjm, *a, **k):
    _init(self, task, sim, mjm, *a, **k)
    self.parts = None
    parts = task.get("components") or {}
    if not parts.get("sensors") and not parts.get("actuators"):
        return
    import torch
    n, dev = self.n, self.dev
    self.parts = {"sensors": {}, "order": [], "actuators": [], "tick": -1, "read": {}}
    # the feet: the lowest collision shape of each foot body is where it touches the ground
    self.part_feet = []
    for b in parts.get("feet") or []:
        bid = self.body_id(b)
        best = None
        for gi in range(mjm.ngeom):
            if int(mjm.geom_bodyid[gi]) == bid and (int(mjm.geom_contype[gi]) or int(mjm.geom_conaffinity[gi])):
                z = float(mjm.geom_pos[gi][2]) - float(mjm.geom_size[gi][0])
                if best is None or z < best[0]:
                    best = (z, [float(v) for v in mjm.geom_pos[gi]])
        self.part_feet.append((bid, torch.tensor(best[1] if best else [0.0, 0.0, 0.0], device=dev)))
    ratios = None
    for s_id, s in parts["sensors"].items():
        robot = {"joints": self.na, "feet": len(self.part_feet), "joint_names": list(self.joint_names)}
        if s["definition"].get("kind") == "joint_encoders":
            ratios = ratios or _gear_ratios(self, parts)
            if ratios:
                robot["gear_ratio"] = ratios
        st = dict(s.get("settings") or {})
        if s.get("mount") and "mount_pos" in (s["definition"].get("settings") or {}) and "mount_pos" not in st and s["mount"].get("pos"):
            st["mount_pos"] = s["mount"]["pos"]
        self.parts["sensors"][s_id] = ec.make(s["definition"], n, dev, self.ctrl_dt, self.g, self.train, overrides=st, robot=robot)
    # parts that read other parts come after them
    done, order = set(), []
    while len(order) < len(parts["sensors"]):
        moved = False
        for s_id, s in parts["sensors"].items():
            if s_id in done or any(u not in done and u in parts["sensors"] for u in s.get("inputs") or []):
                continue
            order.append(s_id)
            done.add(s_id)
            moved = True
        if not moved:
            raise ValueError("robot profile sensors: their inputs go round in a circle (%s)." % ", ".join(sorted(set(parts["sensors"]) - done)))
    self.parts["order"] = order
    self.parts["inputs"] = {s_id: list(parts["sensors"][s_id].get("inputs") or []) for s_id in order}
    for a in parts.get("actuators") or []:
        rows = [r for r in (task.get("robot") or {}).get("actuators") or [] if r.get("component") == a["component"] and (not a.get("group") or r.get("group") == a.get("group"))]
        cols = sorted({i for r in rows for i in self.joints_matching(r.get("joints"))})
        inst = ec.make(a["definition"], n, dev, self.ctrl_dt, self.g, self.train, overrides=a.get("settings"), robot={"columns": cols})
        self.parts["actuators"].append(inst)
    if self.drive is not None:
        self.part_peak = self.drive.peak.clone()


def _gear_ratios(env, parts):
    """each joint's reduction from the motor's rotor to the joint (the encoders sit on the rotor), from the motors"""
    out = [None] * env.na
    for a in parts.get("actuators") or []:
        st = ec.settings_of(a["definition"], a.get("settings"))
        if "gear_ratio" not in st:
            continue
        r = float(st["gear_ratio"]) * float(st.get("linkage_ratio", 1.0))
        rows = [x for x in (env.task.get("robot") or {}).get("actuators") or [] if x.get("component") == a["component"]]
        for x in rows:
            for i in env.joints_matching(x.get("joints")):
                out[i] = r
    return out if all(v is not None for v in out) else None


def _truth(self):
    import torch
    q = self.base_quat()
    t = ec.Truth(t=float(self.tick) * self.ctrl_dt, dt=self.ctrl_dt, fresh=self.steps == 0, base_quat=q,
                 base_ang_vel_b=self.base_ang_vel_local(), base_lin_vel_w=self.v()[:, 0:3] if self.floating else torch.zeros(self.n, 3, device=self.dev),
                 joint_pos=self.jq(), joint_vel=self.jv(), joint_tau=self.sim.tq.float()[:, :self.na])
    if self.part_feet:
        bp = self.base_pos()
        ff, fp = [], []
        for (bid, off), b in zip(self.part_feet, (self.task.get("components") or {}).get("feet") or []):
            if "cmp_ff_%s" % b in self.sadr:
                ff.append(self.sensor("cmp_ff_%s" % b)[:, 0].abs())
            pw = self.sim.xpos[:, bid].float() + ec.quat_rotate(self.sim.xquat[:, bid].float(), off.expand(self.n, 3))
            fp.append(ec.quat_rotate_inv(q, pw - bp))
        if ff:
            t.foot_force = torch.stack(ff, -1)
        t.foot_pos_b = torch.stack(fp, 1)
    return t


def _parts_update(self):
    P = self.parts
    if P is None or P["tick"] == self.tick:
        return
    P["tick"] = self.tick
    tr = _truth(self)
    read = {}
    for s_id in P["order"]:
        c = P["sensors"][s_id]
        if P["inputs"][s_id]:
            c.update(tr, {u: read[u] for u in P["inputs"][s_id] if u in read})
        else:
            c.update(tr)
        read[s_id] = c.read()
    P["read"] = read


def _observe(self):
    import torch
    self._conditions()
    _parts_update(self)
    out = {}
    k = self.noise_scale
    for grp, items in self.obs_groups.items():
        parts = []
        for j, (o, t, p) in enumerate(items):
            x = t["fn"](self, p).float()
            if x.dim() == 1:
                x = x.unsqueeze(-1)
            src = o.get("component_sensor") if grp == "policy" else None
            if src:
                r = self.parts["read"][src][o["term"]].float()
                if r.dim() == 1:
                    r = r.unsqueeze(-1)
                x = x + (r - TRUTH_OF[o["term"]](self).float()) if o["term"] in TRUTH_OF else r
            else:
                nz = float(o.get("noise", 0.0)) * k if grp == "policy" else 0.0
                if nz > 0:
                    x = x + (2 * torch.rand(x.shape, device=self.dev, generator=self.g) - 1) * nz
                if grp == "policy" and (o.get("delay_steps") or (o.get("hold_steps") or 1) > 1):
                    x = self._sensor_timing((grp, j), x, int(o.get("delay_steps") or 0), int(o.get("hold_steps") or 1))
            if o.get("scale") is not None:
                x = x * float(o["scale"])
            if o.get("clip") is not None:
                x = x.clamp(-float(o["clip"]), float(o["clip"]))
            parts.append(x)
        out[grp] = torch.cat(parts, -1)
    # a robot whose physics broke reads not-a-number until it is reset: its observation must not reach the networks
    # (one NaN in a batch spoils every weight of the policy), so it reads zeros meanwhile
    for grp in list(out):
        out[grp] = torch.nan_to_num(out[grp], nan=0.0, posinf=0.0, neginf=0.0)
    if "critic" not in out:
        out["critic"] = out["policy"]
    return out


_observe0 = E.observe


def observe(self):
    import torch
    if getattr(self, "parts", None) is None:
        out = _observe0(self)
        return {g: torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0) for g, x in out.items()} if isinstance(out, dict) else out
    return _observe(self)


def reset(self, idx):
    _reset(self, idx)
    if getattr(self, "parts", None) is None or idx.numel() == 0:
        return
    for c in list(self.parts["sensors"].values()) + self.parts["actuators"]:
        c.reset(idx)
    if self.drive is not None:
        self.part_peak[idx] = self.drive.peak[idx]


def step(self, action):
    import torch
    out = _step(self, action)
    # the reward terms of a robot whose physics broke count as zero (the training's speed score averages them)
    try:
        terms = (out[2] or {}).get("terms") or {}
        for k in list(terms):
            if torch.is_tensor(terms[k]):
                terms[k] = torch.nan_to_num(terms[k], nan=0.0, posinf=0.0, neginf=0.0)
    except (TypeError, IndexError, AttributeError):
        pass
    if getattr(self, "parts", None) is not None and self.parts["actuators"] and self.drive is not None:
        tr = _truth(self)
        scale = torch.ones_like(self.part_peak)
        for c in self.parts["actuators"]:
            r = c.update(tr) or {}
            if r.get("peak_scale") is not None and c.cols:
                scale[:, c.cols] = torch.nan_to_num(r["peak_scale"], nan=1.0)
        self.drive.peak.copy_(self.part_peak * scale)
    return out


def parts_report(self):
    """what the parts did (hottest motor and the like), for the run's report"""
    if getattr(self, "parts", None) is None:
        return None
    out = {}
    for s_id, c in self.parts["sensors"].items():
        r = c.report()
        if r:
            out[s_id] = r
    for c in self.parts["actuators"]:
        r = c.report()
        if r:
            out[c.id] = r
    return out or None


E.__init__ = _env_init
E.observe = observe
E.reset = reset
E.step = step
E.parts_report = parts_report
