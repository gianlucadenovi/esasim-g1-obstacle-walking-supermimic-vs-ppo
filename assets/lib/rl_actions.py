"""Robot Lab · how a policy drives each joint: by position, by speed or by torque.

Every robot here is moved by rotary (or linear) motors; what differs is what the policy asks of each motor:

    position   a target angle around the default pose (legs, arms, grippers, steering): default + action × scale
    velocity   a turning speed (wheels, tracks, propellers): action × the servo's top speed (its ctrlrange)
    torque     a torque (a bare motor): action × the motor's peak torque (its ctrlrange)

The mode of each joint is read from its actuator in the robot file (MuJoCo's position, velocity or motor actuators),
so a robot can mix them: a wheeled base with an arm on top, legs that end in wheels. New robot gives wheels velocity
servos by itself (rl_import.wheels_of); a profile can also say it, joint group by joint group:

    "actuators": [{"joints": ".*_wheel_joint", "type": "velocity", "kv": 4, "effort": 12, "max_speed": 25}]

A wheel's angle grows without end, so the policy never reads it: it reads the wheel's speed.
"""
import math
import re
import xml.etree.ElementTree as ET

import rl_env
import rl_model
import rl_terms as T

MODES = ("position", "velocity", "torque")


def modes_of(m):
    """per actuator: (mode, limit) from MuJoCo's gain and bias (position servo: bias −kp·q; velocity: −kv·q̇ only;
    motor: none); limit: the top speed or torque an action of 1 asks for"""
    import mujoco
    out = []
    for i in range(m.nu):
        bt, b = int(m.actuator_biastype[i]), m.actuator_biasprm[i]
        lim = float(max(abs(m.actuator_ctrlrange[i][0]), abs(m.actuator_ctrlrange[i][1]))) if m.actuator_ctrllimited[i] else 0.0
        if bt == int(mujoco.mjtBias.mjBIAS_NONE) or (abs(float(b[1])) < 1e-12 and abs(float(b[2])) < 1e-12):
            mode = "torque"
            if not lim:
                lim = float(max(abs(m.actuator_forcerange[i][0]), abs(m.actuator_forcerange[i][1]))) if m.actuator_forcelimited[i] else 10.0
        elif abs(float(b[1])) < 1e-12 and float(b[2]) < 0:
            mode = "velocity"
            lim = lim or 20.0
        else:
            mode = "position"
        out.append((mode, lim))
    return out


# ── the environment ──────────────────────────────────────────────────────────────────────────────────────────────────
_init = rl_env.RobotEnv.__init__
_jq = rl_env.RobotEnv.jq
_ctrl_for = rl_env.RobotEnv.ctrl_for


def _env_init(self, task, sim, mjm, *a, **k):
    _init(self, task, sim, mjm, *a, **k)
    import torch
    modes = modes_of(mjm)
    if self.drive is not None:
        # motors of rl_actuator (torque actuators with the PD law in the simulation) take position targets
        for i in range(self.na):
            if int(self.drive.is_motor[i]):
                modes[i] = ("position", 0.0)
    self.act_modes = [md for md, _ in modes]
    vi = [i for i, (md, _) in enumerate(modes) if md == "velocity"]
    ti = [i for i, (md, _) in enumerate(modes) if md == "torque"]
    self.vel_idx = torch.tensor(vi, dtype=torch.long, device=self.dev) if vi else None
    self.trq_idx = torch.tensor(ti, dtype=torch.long, device=self.dev) if ti else None
    self.mode_lim = torch.tensor([lim for _, lim in modes], device=self.dev, dtype=torch.float32)
    if vi or ti:
        self.log("Joints driven by speed: %s%s" % (", ".join(self.joint_names[i] for i in vi) or "none",
                                                      ("; by torque: " + ", ".join(self.joint_names[i] for i in ti)) if ti else ""))
        if self.drive is not None:
            self.log("Note: with motor models (rl_actuator) on some joints, the speed- and torque-driven joints get their commands from the motors' law.")


def _env_jq(self):
    x = _jq(self)
    vi = getattr(self, "vel_idx", None)
    if vi is not None:
        # a wheel's angle grows without end: the policy and the rewards see it at its default
        x = x.clone()
        x[:, vi] = self.default[vi]
    return x


def _env_ctrl_for(self, targets):
    out = _ctrl_for(self, targets)
    vi, ti = getattr(self, "vel_idx", None), getattr(self, "trq_idx", None)
    if vi is None and ti is None:
        return out
    out = out.clone()
    a = (targets - self.default) / max(self.act_scale, 1e-6)          # the policy's action again
    for idx in (vi, ti):
        if idx is not None:
            out[:, idx] = a[:, idx].clamp(-1.0, 1.0) * self.mode_lim[idx]
    return out


rl_env.RobotEnv.__init__ = _env_init
rl_env.RobotEnv.jq = _env_jq
rl_env.RobotEnv.ctrl_for = _env_ctrl_for


# ── the profile's motors: a rule may say how its joints are driven ───────────────────────────────────────────────────
_motors = rl_model.motors


def _motors_typed(root, rules, fname=""):
    """rl_model.motors, and rules with "type": "velocity" or "torque" (a joint that already has a velocity servo keeps
    being driven by speed when a rule without a type names it)"""
    if not rules:
        return _motors(root, rules, fname)
    act = root.find("actuator")
    vel_now = {a.get("joint") for a in (list(act) if act is not None else []) if a.tag == "velocity" and a.get("joint")}
    joints = [j.get("name") for j in root.iter("joint") if j.get("name") and j.get("type", "hinge") in ("hinge", "slide")]
    typed, plain = [], []
    for r in rules:
        ty = str(r.get("type") or "").lower()
        if ty and ty not in MODES:
            raise ValueError("robot.actuators: type %s is not one of %s." % (ty, ", ".join(MODES)))
        if ty in ("velocity", "torque"):
            typed.append(r)
            continue
        if not ty and not r.get("motor"):
            pat = re.compile(str(r.get("joints", ".*")))
            hit = [j for j in joints if pat.fullmatch(j)]
            if hit and set(hit) <= vel_now:
                typed.append(dict(r, type="velocity"))
                continue
            if hit and set(hit) & vel_now:
                rest = [j for j in hit if j not in vel_now]
                plain.append(dict(r, joints="|".join(re.escape(j) for j in rest)))
                typed.append(dict(r, joints="|".join(re.escape(j) for j in hit if j in vel_now), type="velocity"))
                continue
        plain.append(r)
    drive = _motors(root, plain, fname) if plain else {}
    if not typed:
        return drive
    act = root.find("actuator")
    if act is None:
        act = ET.SubElement(root, "actuator")
    taken = set()
    for i, r in enumerate(typed):
        pat = re.compile(str(r.get("joints", ".*")))
        hit = [j for j in joints if pat.fullmatch(j) and j not in taken]
        if not hit:
            raise ValueError("robot.actuators (%s): no joint of %s matches %s." % (r.get("type"), fname, r.get("joints")))
        for j in hit:
            taken.add(j)
            kids = list(act)
            old = next((a for a in kids if a.get("joint") == j), None)
            at = kids.index(old) if old is not None else len(kids)
            nm = old.get("name") if old is not None and old.get("name") else j
            if r["type"] == "velocity":
                vmax = float(r.get("max_speed") or (old.get("ctrlrange").split()[1] if old is not None and old.get("ctrlrange") else 20))
                attrs = {"name": nm, "joint": j, "kv": "%g" % float(r.get("kv", old.get("kv") if old is not None and old.get("kv") else 1.0)),
                         "ctrllimited": "true", "ctrlrange": "%g %g" % (-abs(vmax), abs(vmax))}
                tag = "velocity"
            else:
                tmax = float(r.get("effort") or (old.get("ctrlrange").split()[1] if old is not None and old.get("ctrlrange") else 10))
                attrs = {"name": nm, "joint": j, "gear": "1", "ctrllimited": "true", "ctrlrange": "%g %g" % (-abs(tmax), abs(tmax))}
                tag = "motor"
            if r.get("effort") is not None and tag == "velocity":
                e = float(r["effort"])
                attrs.update(forcelimited="true", forcerange="%g %g" % (-e, e))
            elif old is not None and old.get("forcerange") and tag == "velocity":
                attrs.update(forcelimited="true", forcerange=old.get("forcerange"))
            if old is not None:
                act.remove(old)
            act.insert(at, ET.Element(tag, **attrs))
            for jel in root.iter("joint"):
                if jel.get("name") == j:
                    for k_, a_ in (("armature", "armature"), ("damping", "damping"), ("friction", "frictionloss")):
                        if r.get(k_) is not None:
                            jel.set(a_, "%g" % float(r[k_]))
    return drive


rl_model.motors = _motors_typed


# ── a condition for robots that roll ─────────────────────────────────────────────────────────────────────────────────
@T.term("condition", "tipped_over", "The robot's base leans further than max_deg from upright (a rover on its side or roof).",
        {"max_deg": (60.0, "deg", "how far it may lean")})
def _c_tipped(e, p):
    g = e.projected_gravity()
    return g[:, 2] > -math.cos(math.radians(float(p["max_deg"])))
