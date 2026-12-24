"""EsaSim components: sensors and actuators written once, from their datasheets, and used by any robot that has them.

A component is two files that travel together:

    <id>.component.json   what the part is (format esasim.component/1): maker, product, role, what it gives, and its
                          settings, each with its unit and where the value comes from (datasheet, teardown, derived,
                          assumed, measured), so anyone can see which numbers are measured and which are guesses
    cmp_<id>.py           what the part does: a class Component(Sensor) or Component(Actuator) that turns the
                          simulator's truth into what the real part would report (sensors), or limits and changes what a
                          controller commands the way the real part would (actuators)

    {"format": "esasim.component/1", "id": "bosch-bmi088", "role": "sensor", "kind": "imu",
     "make": "Bosch Sensortec", "product": "BMI088", "module": "cmp_bosch_bmi088",
     "gives": ["base_ang_vel", "projected_gravity", "gyro", "accel", "quat"],
     "needs": ["base_ang_vel_b", "base_lin_vel_w", "base_quat"],
     "settings": {"gyro_noise_density": {"value": 0.014, "unit": "deg/s/sqrt(Hz)",
                                         "source": {"kind": "datasheet", "ref": "BST-BMI088-FL000", "page": 2}}, ...},
     "training": {"extra_noise": {"base_ang_vel": 0.2}}}

A robot names the components it carries (its profile's sensors and actuators, with "component": "<id>", and settings
of its own that override the component's: a mount, a rate the robot's firmware chose). The same component serves every
robot that carries the part.

Everything is batched: n copies of the robot are simulated at once (thousands while training), so a component works on
tensors of n rows (PyTorch, on the simulation's device) and keeps one state per copy: its own bias, its own scale error,
its own temperature. reset(idx) gives the copies idx a new unit of the part (another one off the production line, within
the datasheet's spread) when they start again.

Time: the controller asks once per control step (dt). A component models what happens between: its own sample rate
(a reading is the newest sample, up to one sample period old), its latency (fractional: readings are interpolated in
time), its noise (noise density x sqrt(bandwidth), as the datasheet gives it), its quantisation and its range.

Training: "training.extra_noise" adds noise on top of the physics while a policy learns (a margin for what no model
holds: vibration, cable flex, a worn part). It is kept apart from the part's own numbers on purpose: those stay the
datasheet's, and a test of a trained policy runs without the margin.
"""
import json
import math
import os

FORMAT = "esasim.component/1"
ROLES = ("sensor", "actuator")
SOURCE_KINDS = ("datasheet", "teardown", "derived", "assumed", "measured")


# ── loading ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def load_all(files):
    """{id: definition} for the component files among files (paths); each definition knows its file and folder"""
    out = {}
    for f in files or []:
        if not str(f).endswith(".component.json"):
            continue
        with open(f, encoding="utf-8") as fh:
            d = json.load(fh)
        cid = d.get("id") or os.path.basename(f)[:-len(".component.json")]
        d["id"] = cid
        d["_file"] = os.path.basename(f)
        d["_dir"] = os.path.dirname(os.path.abspath(f))
        out[cid] = d
    return out


def problems(d):
    """what is wrong with a component definition (sentences; empty when it is fine)"""
    p = []
    if d.get("format") != FORMAT:
        p.append("format must be %s" % FORMAT)
    if d.get("role") not in ROLES:
        p.append("role must be sensor or actuator")
    if not d.get("module"):
        p.append("module (the Python file with its code, without .py) is missing")
    for k, s in (d.get("settings") or {}).items():
        if not isinstance(s, dict) or "value" not in s:
            p.append("settings.%s needs a value" % k)
            continue
        src = (s.get("source") or {}).get("kind")
        if src not in SOURCE_KINDS:
            p.append("settings.%s: source.kind must be one of %s" % (k, ", ".join(SOURCE_KINDS)))
    return p


def settings_of(d, overrides=None):
    """the values of a component's settings, the robot's own overrides applied: {key: value}"""
    v = {k: s["value"] for k, s in (d.get("settings") or {}).items()}
    for k, x in (overrides or {}).items():
        if k not in v:
            raise ValueError("%s has no setting %s (its settings: %s)." % (d.get("id"), k, ", ".join(v) or "none"))
        v[k] = x
    return v


def make(d, n, device, dt, generator, train=True, overrides=None, robot=None):
    """an instance of a component for n copies of a robot: its code's Component class, with its settings"""
    import importlib
    import sys
    bad = problems(d)
    if bad:
        raise ValueError("Component %s (%s): %s." % (d.get("id"), d.get("_file", ""), "; ".join(bad)))
    if d.get("_dir") and d["_dir"] not in sys.path:
        sys.path.insert(0, d["_dir"])
    mod = importlib.import_module(d["module"])
    cls = getattr(mod, "Component", None)
    if cls is None:
        raise ValueError("Component %s: %s.py has no class Component." % (d["id"], d["module"]))
    c = cls(settings_of(d, overrides), n, device, dt, generator, train, robot or {})
    c.definition = d
    c.id = d["id"]
    c.extra_noise = dict(((d.get("training") or {}).get("extra_noise") or {})) if train else {}
    return c


def sheet(d):
    """the component's settings as rows for a report: key, value, unit, where it comes from"""
    rows = []
    for k, s in (d.get("settings") or {}).items():
        src = s.get("source") or {}
        rows.append({"setting": k, "value": s.get("value"), "unit": s.get("unit", ""), "source": src.get("kind", ""),
                     "ref": " ".join(str(x) for x in (src.get("ref"), ("p. %s" % src["page"]) if src.get("page") else None, src.get("note")) if x)})
    return rows


# ── the base classes ────────────────────────────────────────────────────────────────────────────────────────────────
class Base:
    role = None
    gives = ()          # what read() returns, by name
    needs = ()          # what it reads of the simulator's truth (see Truth)

    def __init__(self, s, n, dev, dt, g, train, robot):
        import torch
        self.s, self.n, self.dev, self.dt, self.g, self.train, self.robot = s, n, dev, float(dt), g, train, robot
        self.f = dict(device=dev, dtype=torch.float32)
        self.t = 0.0

    # per-copy randomness, from the simulation's generator (runs repeat exactly with the same seed)
    def normal(self, *shape):
        import torch
        return torch.randn(*shape, device=self.dev, generator=self.g)

    def uniform(self, lo, hi, *shape):
        import torch
        return lo + (hi - lo) * torch.rand(*shape, device=self.dev, generator=self.g)

    def reset(self, idx):
        """copies idx start again with a new unit of the part"""

    def report(self):
        """a few numbers about what the part did (for the run's report); None for nothing"""
        return None


class Sensor(Base):
    role = "sensor"

    def update(self, truth):
        """once per control step, after the physics: take in the truth of this instant"""
        raise NotImplementedError

    def read(self):
        """what the controller gets now: {name: tensor (n, ...)}, in the units of the real part's driver"""
        raise NotImplementedError


class Actuator(Base):
    role = "actuator"

    def motor_model(self, joint=None):
        """the fast part, run at every physics step by the simulation itself: an esasim.actuator/1 model for one joint
        (peak torque, torque-speed envelope, rotor inertia, friction, delay)"""
        raise NotImplementedError

    def update(self, truth):
        """once per control step: the slow part (heat, wear, protection). May return {"peak_scale": (n, joints)} to
        lower what the motors can give now (a hot motor derates)"""
        return None

    def read(self):
        return {}


# ── helpers for the code of components ──────────────────────────────────────────────────────────────────────────────
class Timing:
    """a part's own clock, seen from the controller's: it samples every 1/rate s, its reading arrives latency s later,
    and the controller reads it every dt. Keeps the last samples (one per control step) and gives the one that has
    arrived by now, interpolated between control steps (latency is rarely a whole number of steps).

        tm = Timing(n, width, dt, rate_hz, latency_s, dev)
        tm.push(x, fresh)         x: (n, width) the part's sample of this instant; fresh: copies that just started
        y = tm.get()              (n, width) what the controller sees
    """

    def __init__(self, n, width, dt, rate_hz, latency_s, dev):
        import torch
        self.dt = float(dt)
        period = 1.0 / float(rate_hz) if rate_hz else 0.0
        # a faster part's newest sample is on average half a period old when the controller looks; a slower part's
        # sample is held for whole control steps
        self.hold = max(1, int(round(period / self.dt))) if period > self.dt else 1
        self.age = float(latency_s) + (0.5 * period if 0 < period <= self.dt else 0.0)
        k = int(math.floor(self.age / self.dt))
        self.k, self.frac = k, self.age / self.dt - k
        self.buf = torch.zeros(k + 2, n, width, device=dev)
        self.held = torch.zeros(n, width, device=dev)
        self.count = torch.zeros(n, dtype=torch.long, device=dev)
        self.ready = False

    def push(self, x, fresh=None):
        import torch
        if not self.ready:
            self.buf[:] = x.unsqueeze(0)
            self.held[:] = x
            self.ready = True
        if fresh is not None and bool(fresh.any()):
            self.buf[:, fresh] = x[fresh].unsqueeze(0)
            self.held[fresh] = x[fresh]
            self.count[fresh] = 0
        due = (self.count % self.hold) == 0
        self.held = torch.where(due.unsqueeze(-1), x, self.held)
        self.count += 1
        self.buf = torch.cat([self.held.unsqueeze(0), self.buf[:-1]], 0)      # newest first

    def get(self):
        a, b = self.buf[self.k], self.buf[self.k + 1]
        return a + (b - a) * self.frac


def white(noise_density, bandwidth_hz):
    """the standard deviation of one sample of white noise: noise density x sqrt(bandwidth)"""
    return float(noise_density) * math.sqrt(max(float(bandwidth_hz), 0.0))


def quantize(x, step):
    import torch
    return torch.round(x / step) * step if step and step > 0 else x


def quat_mul(a, b):
    import torch
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def quat_rotate_inv(q, v):
    """v (world) in the frame of q (w x y z)"""
    import torch
    w, xyz = q[..., :1], q[..., 1:]
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v - w * t + torch.cross(xyz, t, dim=-1)


def quat_rotate(q, v):
    import torch
    w, xyz = q[..., :1], q[..., 1:]
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v + w * t + torch.cross(xyz, t, dim=-1)


class Truth:
    """what the simulator knows at one instant, for the components to sense (n rows each). The simulation fills what
    its robot has; a component lists what it reads in needs, and gets an error that names what is missing.

        t                 time since the run started, s
        dt                control period, s
        fresh             (n,) bool: copies that just (re)started this step
        base_quat         (n, 4) w x y z, base orientation in the world
        base_ang_vel_b    (n, 3) rad/s, base angular velocity in the base's frame
        base_lin_vel_w    (n, 3) m/s, base velocity in the world
        joint_pos         (n, j) rad (or m), the driven joints, in the robot's joint order
        joint_vel         (n, j) rad/s
        joint_tau         (n, j) N·m, what the motors give
        foot_force        (n, feet) N, normal contact force under each foot
        foot_pos_b        (n, feet, 3) m, each foot in the base's frame
    """

    def __init__(self, **kw):
        self.__dict__.update(kw)

    def need(self, names, who):
        missing = [k for k in names if getattr(self, k, None) is None]
        if missing:
            raise ValueError("%s needs %s from the simulation, which does not give it." % (who, ", ".join(missing)))
