"""Ground that moves under the robot: a course whose slopes, steps and plates change while the robot is on them.

Every section starts to move when the robot reaches it (by place, not by time), with a motion drawn once per attempt, so both
methods meet the same ground doing the same thing at the same spot. Levels 0 to 4 set how much it moves; level 0 is the same
course standing still. One model holds every level: the amount is a number per robot.

The parts are plates of 1,000 kg on a slide or a hinge, moved by writing their place and speed at every control step (speed
included, so a foot is carried along by friction). They touch the robot only."""
import math
import xml.etree.ElementTree as ET

import torch
import g1race as G
import g1stress as X
import rl_model

DT = G.DT
W = 1.9
LEVELS = [0, 1, 2, 3, 4]
AMP = {"bridge": [0, 0.12, 0.20, 0.28, 0.32], "stairs": [0, 0.04, 0.06, 0.08, 0.10], "tilt": [0, 8.0, 12.0, 16.0, 20.0], "uneven": [0, 0.03, 0.05, 0.07, 0.09], "slide": [0, 0.10, 0.16, 0.22, 0.28]}
PERIOD = {"bridge": [4, 4.0, 2.8, 2.0, 1.6], "stairs": [3, 3.0, 2.2, 1.6, 1.3], "tilt": [3, 3.0, 2.2, 1.7, 1.4], "uneven": [1, 1, 1, 1, 1], "slide": [2, 2.2, 1.6, 1.3, 1.1]}
WORDS = {"bridge": "Bridge that rises and sinks", "stairs": "Stairs with moving steps", "tilt": "Plates that roll sideways", "uneven": "Stairs of uneven steps", "slide": "Plates that slide sideways"}


def layout():
    """[section, kind, x (pivot or middle), length, top at rest, phase shift]; kinds: lift, rampup, rampdn, roll, slide"""
    P, S = [], []
    L, Z = 2.0, 0.36
    x = 1.6
    far = L * math.cos(math.asin((Z + AMP["bridge"][-1]) / L))
    P += [("bridge", "rampup", x, L, Z, 0.0), ("bridge", "lift", x + far + 0.6, 1.2, Z, 0.0), ("bridge", "rampdn", x + 2 * far + 1.2, L, Z, 0.0)]
    S.append(("bridge", x, x + 2 * far + 1.2))
    for name, x in (("stairs", 8.0), ("uneven", 15.6)):
        a = x
        for k in range(1, 4):
            P.append((name, "lift", x + 0.19, 0.38, 0.11 * k, 1.9 * k))
            x += 0.38
        P.append((name, "lift", x + 0.45, 0.9, 0.44, 1.9 * 4))
        x += 0.9
        for k in range(3, 0, -1):
            P.append((name, "lift", x + 0.19, 0.38, 0.11 * k, 1.9 * (8 - k)))
            x += 0.38
        S.append((name, a, x))
        if name == "stairs":
            x = 12.3
            for k in range(2):
                P.append(("tilt", "roll", x + 0.6, 1.2, 0.20, math.pi * k))
                x += 1.2
            S.append(("tilt", 12.3, x))
    x = 20.2
    for k in range(3):
        P.append(("slide", "slide", x + 0.4, 0.8, 0.06, math.pi * k))
        x += 0.8
    S.append(("slide", 20.2, x))
    return P, sorted(S, key=lambda s: s[1])


PARTS, SECTIONS = layout()
FINISH = 24.0


def part_xml(wb):
    for i, (sec, kind, x, L, z, _) in enumerate(PARTS):
        ax, jt, at, h = {"lift": ("0 0 1", "slide", (0, 0), 0.3), "rampup": ("0 -1 0", "hinge", (L / 2, 0), 0.05), "rampdn": ("0 1 0", "hinge", (-L / 2, 0), 0.05),
                         "roll": ("1 0 0", "hinge", (0, 0), 0.05), "slide": ("0 1 0", "slide", (0, 0), 0.3)}[kind]
        b = ET.SubElement(wb, "body", name="part_%d" % i, pos="%g 0 %g" % (x, 0.0 if kind.startswith("ramp") else z), gravcomp="1")
        ET.SubElement(b, "joint", name="part_%d_j" % i, type=jt, axis=ax, damping="0", armature="0", frictionloss="0", limited="false")
        ET.SubElement(b, "geom", name="part_%d_g" % i, type="box", pos="%g 0 %g" % (at[0], -h), size="%g %g %g" % (L / 2, W / 2, h), mass="1000",
                      contype="0", conaffinity="2", friction="1 0.005 0.0001", condim="3", solref="0.02 1", solimp="0.9 0.95 0.001")


class Ground(X.Arena):
    """an Arena with the moving course; level: each robot's"""

    def __init__(self, files, n, seed, backend, log, level):
        import mujoco
        keep = mujoco.MjModel.from_xml_string
        old = (G.PROPS, G.FINISH, G.EXTRA_ITEMS)

        def build(xml, *a, **k):          # the parts go in last, and the keyframes get their places
            root = ET.fromstring(xml)
            part_xml(root.find("worldbody"))
            for key in root.iter("key"):
                for q in ("qpos", "qvel"):
                    if key.get(q):
                        key.set(q, key.get(q).strip() + " 0" * len(PARTS))
            return keep(ET.tostring(root, encoding="unicode"), *a, **k)
        G.PROPS, G.FINISH = [], FINISH
        mujoco.MjModel.from_xml_string = build
        try:
            r = self.r = G.Race(files, n, 0, seed, backend, True, log)
        finally:
            mujoco.MjModel.from_xml_string = keep
            G.PROPS, G.FINISH, G.EXTRA_ITEMS = old
        self.finish, self.n, self.dev, self.queue = FINISH, r.n, r.dev, None
        r.env.tick2 = 0
        self.all = torch.arange(self.n, device=self.dev)
        self.torso = r.env.body_id("torso_link")
        self.mass_t = torch.ones(3, device=self.dev)
        m = r.m
        self.qa = [int(m.joint("part_%d_j" % i).qposadr[0]) for i in range(len(PARTS))]
        self.va = [int(m.joint("part_%d_j" % i).dofadr[0]) for i in range(len(PARTS))]
        T = lambda v: torch.tensor(v, device=self.dev, dtype=torch.float32)   # noqa: E731
        self.level = level.to(self.dev)
        self.amp = torch.stack([T(AMP[p[0]])[self.level] for p in PARTS], 1)
        self.om = torch.stack([2 * math.pi / T(PERIOD[p[0]])[self.level] for p in PARTS], 1)
        self.shift = T([p[5] for p in PARTS])
        self.begin = T([next(s[1] for s in SECTIONS if s[0] == p[0]) for p in PARTS]) - 0.6
        self.ptx, self.pl, self.pz = T([p[2] for p in PARTS]), T([p[3] for p in PARTS]), T([p[4] for p in PARTS])
        self.kind = [p[1] for p in PARTS]
        self.uneven = torch.tensor([p[0] == "uneven" for p in PARTS], device=self.dev)
        r.course.h = self.h
        self.q = torch.zeros(self.n, len(PARTS), device=self.dev)

    def draw_plan(self, seed):
        """each attempt's motion: its phase, and how uneven its fixed steps are (the same draws for every policy)"""
        g = torch.Generator().manual_seed(seed)
        self.ph = (2 * math.pi * torch.rand(self.n, 1, generator=g)).to(self.dev)
        self.rnd = (2 * torch.rand(self.n, len(PARTS), generator=g) - 1).to(self.dev)
        self.t = torch.full((self.n, len(PARTS)), -1.0, device=self.dev)

    def place(self, t):
        """every part's joint at the time t since its section began (before: at rest)"""
        e = (t.clamp(0, 0.6) / 0.6)
        e = e * e * (3 - 2 * e)
        s = e * torch.sin(self.om * t.clamp(min=0) + self.ph + self.shift)
        s = torch.where(self.uneven, self.rnd, s) * self.amp
        out = []
        for i, k in enumerate(self.kind):
            if k.startswith("ramp"):
                out.append(torch.asin(((self.pz[i] + s[:, i]) / self.pl[i]).clamp(0, 0.9)))
            elif k == "roll":
                out.append(torch.deg2rad(s[:, i]))
            else:
                out.append(s[:, i])
        return torch.stack(out, 1)

    def h(self, x, y):
        """the ground's height under points, as it stands now"""
        z = torch.zeros_like(x)
        if x.shape[0] != self.n or not hasattr(self, "q"):
            return z
        sh = (self.n,) + (1,) * (x.dim() - 1)
        for i, k in enumerate(self.kind):
            q, px, L = self.q[:, i].view(sh), self.ptx[i], self.pl[i]
            on = y.abs() <= W / 2
            if k == "rampup":
                on, t = on & (x >= px) & (x <= px + L * torch.cos(q)), (x - px) * torch.tan(q)
            elif k == "rampdn":
                on, t = on & (x <= px) & (x >= px - L * torch.cos(q)), (px - x) * torch.tan(q)
            else:
                on = on & ((x - px).abs() <= L / 2)
                t = self.pz[i] + (y * torch.tan(q) if k == "roll" else q if k == "lift" else 0 * q)
            z = torch.where(on, torch.maximum(z, t.expand_as(x)), z)
        return z

    def put(self, q, v):
        s = self.r.env.sim
        if hasattr(s, "datas"):
            a, b = q.cpu().numpy(), v.cpu().numpy()
            for i, d in enumerate(s.datas):
                d.qpos[self.qa], d.qvel[self.va] = a[i], b[i]
                s.qpos_np[i], s.qvel_np[i] = d.qpos, d.qvel
            s._pull()
        else:
            s.qpos[:, self.qa[0]:self.qa[-1] + 1] = q.to(s.qpos.dtype)
            s.qvel[:, self.va[0]:self.va[-1] + 1] = v.to(s.qvel.dtype)

    def start(self, x0, x1, speed=0.6):
        self.t[:] = -1.0
        self.q = self.place(self.t)
        super().start(x0, x1, speed)
        self.put(self.q, torch.zeros_like(self.q))
        self.r._look()

    def step(self, a, lag=None):
        x = self.r.s.pos[:, 0:1]
        t1 = torch.where(self.t >= 0, self.t + DT, torch.where(x >= self.begin, torch.full_like(self.t, 0.0), self.t))
        q1 = self.place(t1)
        self.put(self.q, (q1 - self.q) / DT)
        self.t, self.q = t1, q1
        return super().step(a, lag)

    def shot_frame(self, i):
        q = self.r.env.sim.qpos[i].float().cpu().tolist()
        return [round(x, 3) for x in q[:36]] + [round(x, 4) for x in self.q[i].cpu().tolist()]


def test(files, P, n, seed, backend, log, progress, steps=3000):
    """every policy walks the moving course, an equal share of the attempts at each level"""
    each = n // len(LEVELS)
    n = each * len(LEVELS)
    lv = torch.arange(n) // each
    A = Ground(files, n, seed, backend, log, lv)
    C, _, _ = X.conditions(n, [("grip", "", "", [1.0], "")], A.dev)
    out = {}
    for m, pi in P.items():
        rows, film = [], None
        A.draw_plan(seed)
        torch.manual_seed(seed + 1)
        far, ok, films, E = X.walk(A, pi, steps, C, progress, film=[each * k for k in range(1, len(LEVELS))])
        for k in LEVELS:
            w = slice(k * each, (k + 1) * each)
            f = far[w]
            secs = []
            for name, a, b in SECTIONS:
                came, past = int((f >= a - 0.35).sum()), int((f >= b + 0.35).sum())
                secs.append({"section": name, "title": WORDS[name], "reached": came, "passed": past})
            s = int(ok[w].sum())
            rows.append({"level": k, "attempts": each, "finish_pct": round(100 * s / each, 1), "ci": X.wilson(s, each),
                         "progress_pct": round(100 * float(f.clip(0, FINISH).mean()) / FINISH, 1), "sections": secs, **X.energy_row(E, w)})
        out[m] = {"levels": rows, "films": [{"fps": 25, "level": k + 1, "frames": fr, "finished": bool(ok[each * (k + 1)])} for k, fr in enumerate(films)]}
        log("%s on moving ground: %s" % (m, [(r["level"], r["finish_pct"], r["progress_pct"]) for r in rows]))
    parts = [{"section": p[0], "kind": p[1], "x": round(p[2], 3), "length": p[3], "top": round(p[4], 3), "width": W} for p in PARTS]
    return out, {"finish": FINISH, "parts": parts, "sections": [{"section": s[0], "title": WORDS[s[0]], "from": round(s[1], 2), "to": round(s[2], 2)} for s in SECTIONS], "amount": AMP, "period_s": PERIOD}
