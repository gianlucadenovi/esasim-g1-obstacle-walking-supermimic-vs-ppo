"""G1 obstacle course · stress tests: how two walking policies cope with what they never met in training.

Nothing is trained here: the policies are used as they are. They cannot see the projectiles (the ground map holds only the
course), so this measures how they take hits, not how they dodge.

    shots()      one 3 kg ball at a walking robot, from any side, at any moment of its stride, at any strength: the
                 psychometric curve of survival (J50, J80: the hit, in N·s, that half / 80 % of the robots survive), by
                 direction and by gait phase, and the time to recover
    LearningTrap a trap that learns where, when and how hard to hit (cross-entropy search) so as to topple the robot with
                 the smallest hit; then fired at both robots (cross-play)
    sweeps()     the whole course while one thing drifts out of the trained range: grip, motor strength, sensor noise,
                 delay, speed asked, load, projectiles
    new_course() a course of objects in an order, and of kinds, never trained on
"""
import json
import math
import xml.etree.ElementTree as ET

import numpy as np
import torch

import g1race as G
import rl_model

DT = G.DT
_pb = rl_model._prop_body


def _prop_body(wb, name, path, pos, quat, it, scene):
    """objects of the library, and spheres"""
    with open(path) as f:
        p = json.load(f)
    if p["geoms"][0]["type"] != "sphere":
        return _pb(wb, name, path, pos, quat, it, scene)
    g = p["geoms"][0]
    b = ET.SubElement(wb, "body", name=name, pos=pos, quat=quat)
    ET.SubElement(b, "freejoint", name=name + "_free")
    ET.SubElement(b, "geom", name=name + "_g0", type="sphere", size="%g" % g["radius"], mass="%g" % g["mass_kg"], friction="%g %g %g" % tuple(g["friction"]), condim="3")
    return True


rl_model._prop_body = _prop_body
OLD_COURSE, OLD_FINISH = list(G.PROPS), G.FINISH
NEW_COURSE = [("Doorway", "doorway-threshold", 2.0), ("Euro pallet", "pallet-euro", 4.0), ("Step pyramid", "stairs-pyramid-up-down", 7.2), ("Wave ramp", "ramp-wave", 11.8),
              ("Speed bump", "speed-bump", 15.0), ("Stepping stones", "stepping-stones-6", 17.8), ("Stairs up and down", "stairs-bridge-up-over-down", 22.2), ("Platform 25 cm", "platform-low-2x2", 26.2)]
SEEN = {"Step pyramid", "Speed bump", "Stepping stones", "Stairs up and down"}


class Arena:
    """a Race with projectiles; its robots are never restarted by themselves"""

    def __init__(self, files, n, seed, backend, log, new=False):
        import os
        have = {os.path.basename(f) for f in files}
        box = next((f for f in have if f.startswith("box-cardboard-30_") and f.endswith(".prop.json")), None)
        kinds = ["trap-ball.prop.json", "trap-ball.prop.json", box or "trap-ball.prop.json"]
        G.EXTRA_ITEMS = [{"kind": "prop", "model": k, "position": [-8.0, 5.0 + 1.0 * i, 0.2]} for i, k in enumerate(kinds)]
        G.PROPS, G.FINISH = (NEW_COURSE, 27.6) if new else (OLD_COURSE, OLD_FINISH)
        try:
            self.finish = G.FINISH
            r = self.r = G.Race(files, n, 0, seed, backend, True, log)
        finally:
            G.EXTRA_ITEMS, G.PROPS, G.FINISH = [], OLD_COURSE, OLD_FINISH
        self.n, self.dev, m = r.n, r.dev, r.m
        r.env.tick2 = 0
        self.kinds = ["ball", "ball", "box" if box else "ball"]
        self.qa, self.va, self.mass = [], [], []
        for i in range(3):
            j = m.joint("prop_%d_free" % (len(OLD_COURSE if not new else NEW_COURSE) + i))
            self.qa.append(int(j.qposadr[0])), self.va.append(int(j.dofadr[0]))
            self.mass.append(float(m.body_mass[int(j.bodyid[0])]))
        self.all = torch.arange(self.n, device=self.dev)
        self.mass_t = torch.tensor(self.mass, device=self.dev)
        self.torso = r.env.body_id("torso_link")
        self.grip = None
        self.queue = None

    def set_grip(self, scale):
        """each robot's ground grip (friction of everything it can touch), on MuJoCo Warp; False on a CPU"""
        s = self.r.env.sim
        if not hasattr(s, "mjw"):
            return False
        wp = s.wp
        arr = s.m.geom_friction
        base = np.repeat(arr.numpy()[:1], self.n, axis=0)
        base[..., 0] *= scale.cpu().numpy()[:, None]
        with wp.ScopedDevice(s.dev):
            s.m.geom_friction = wp.array(base, dtype=arr.dtype)
            if s.cuda:          # (the recorded graph holds the old array)
                wp.synchronize()
                with wp.ScopedCapture() as cap:
                    s._substeps()
                s.graph = cap.graph
        return True

    def start(self, x0, x1, speed=0.6):
        """all robots at the start, walking not yet begun"""
        r, n = self.r, self.n
        r.reset(self.all)
        U = lambda a, b: a + (b - a) * torch.rand(n, device=self.dev)   # noqa: E731
        q = r.q0.repeat(n, 1)
        x, y, yaw = U(x0, x1), U(-0.05, 0.05), U(-0.05, 0.05)
        q[:, 0], q[:, 1], q[:, 2] = x, y, r.body.stand + 0.01
        q[:, 3], q[:, 4:6], q[:, 6] = torch.cos(yaw / 2), 0.0, torch.sin(yaw / 2)
        r.env.drive.reset_rows(self.all, q[:, r.env.jq_adr])
        r.env.sim.set_rows(self.all, q, torch.zeros(n, r.m.nv, device=self.dev), torch.zeros(n, r.m.nu, device=self.dev))
        r.speed[:] = speed
        r.phase[:] = torch.where(U(0, 1) < 0.5, 0.0, math.pi)
        r.dphase[:] = 2 * math.pi * DT * 1.375
        r.far[:] = x
        r.limit[:] = 10 ** 6
        self.queue = None
        r._look()

    def write(self, rows, qa, va, pos, vel):
        """a projectile's place and speed, on any backend"""
        s = self.r.env.sim
        if hasattr(s, "datas"):
            for k, i in enumerate(rows.tolist()):
                d = s.datas[i]
                d.qpos[qa:qa + 3], d.qpos[qa + 3:qa + 7] = pos[k].cpu().numpy(), [1, 0, 0, 0]
                d.qvel[va:va + 3], d.qvel[va + 3:va + 6] = vel[k].cpu().numpy(), 0
                s.qpos_np[i], s.qvel_np[i] = d.qpos, d.qvel
            s._pull()
        else:
            Q = torch.cat([pos, torch.tensor([1.0, 0, 0, 0], device=self.dev).expand(len(rows), 4)], 1)
            s.qpos[rows, qa:qa + 7] = Q.to(s.qpos.dtype)
            s.qvel[rows, va:va + 6] = torch.cat([vel, torch.zeros_like(vel)], 1).to(s.qvel.dtype)

    TAU = 0.24          # seconds from the launch to the hit

    def fire(self, rows, slot, az, J, up=None):
        """launch: the projectile hits the torso TAU later with the horizontal momentum J (N·s, relative to the robot), travelling at the angle az
        from where the robot faces (0: from behind, pushing it on; 90°: from its right, pushing it to its left)"""
        if rows.numel() == 0:
            return
        r = self.r
        s, L = r.s, r.L
        R = L["R"][rows]
        v = G.mv(R, s.vb[rows])
        tgt = s.pos[rows] + R[:, :, 2] * (0.25 if up is None else up[:, None]) + v * torch.tensor([1.0, 1, 0], device=self.dev) * self.TAU
        c, sn = L["c"][rows], L["sn"][rows]
        d = torch.stack([c * torch.cos(az) - sn * torch.sin(az), sn * torch.cos(az) + c * torch.sin(az)], -1)
        for k in range(3):
            w = slot == k
            if bool(w.any()):
                V = (J[w] / self.mass[k]).clamp(min=0.5)
                vel = torch.cat([d[w] * V[:, None], torch.full((int(w.sum()), 1), 9.81 * self.TAU / 2, device=self.dev)], 1)
                pos = tgt[w].clone()
                pos[:, :2] -= d[w] * (V * self.TAU + 0.18)[:, None]
                vel[:, :2] += v[w][:, :2]          # (J is relative to the walking robot, so every direction hits as hard)
                pos[:, :2] -= v[w][:, :2] * self.TAU
                self.write(rows[w], self.qa[k], self.va[k], pos, vel)

    def step(self, a, lag=None):
        """one control step; lag: whole control steps each robot's commands come late"""
        if lag is not None:
            if self.queue is None:
                self.queue = [a] * 5
            self.queue = [a] + self.queue[:4]
            a = torch.stack(self.queue)[lag, self.all]
        return self.r.step(a, pushes=False)

    def shot_frame(self, i):
        q = self.r.env.sim.qpos[i].float().cpu().tolist()
        return [round(x, 3) for x in q[:36]] + [round(q[a + k], 3) for a in self.qa for k in range(3)]


# ── one ball ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def volley(A, pi, az, phase, J, up=None, film=None):
    """every robot walks on flat ground and takes one ball; what became of it. phase: where in its stride (rad) it is hit"""
    r, n, dev = A.r, A.n, A.dev
    A.start(-7.2, -6.6)
    fired = torch.zeros(n, dtype=torch.bool, device=dev)
    t_hit = torch.full((n,), 10 ** 6, device=dev)
    fell = torch.zeros_like(fired)
    early = torch.zeros_like(fired)
    near = torch.full((n,), 9.0, device=dev)
    ok_run = torch.zeros(n, device=dev)
    rec = torch.full((n,), float("nan"), device=dev)
    peak, side = torch.zeros(n, device=dev), torch.zeros(n, device=dev)
    y0 = torch.zeros(n, device=dev)
    frames = []
    lead = A.TAU / DT
    qa = A.qa[0]
    for t in range(100 + 40 + 13 + 160):
        if t >= 100:          # the moment for each robot: when its clock will read the phase asked at the hit
            at = torch.remainder(r.phase + r.dphase * lead - phase, 2 * math.pi)
            go = ~fired & ((at < r.dphase * 1.01) | (t >= 140))
            rows = go.nonzero().flatten()
            A.fire(rows, torch.zeros_like(rows), az[rows], J[rows], None if up is None else up[rows])
            fired |= go
            t_hit[go] = t + int(round(lead))
            y0[go] = r.s.pos[go, 1]
        o, _ = r.observe()
        A.step(pi(o))
        ball = r.env.sim.qpos[:, qa:qa + 3].float()
        near = torch.where(fired, torch.minimum(near, (ball - r.env.sim.xpos[:, A.torso].float() - torch.tensor([0, 0, 0.15], device=dev)).norm(dim=-1)), near)
        L, s = r.L, r.s
        down = (L["under"] < -0.27) | (L["up"] < 0.5)
        early |= down & (t < t_hit)
        since = t - t_hit
        live = (since >= 0) & (since < 150)
        fell |= down & live
        tilt = torch.rad2deg(torch.acos(L["up"].clamp(-1, 1)))
        peak = torch.where(live, torch.maximum(peak, tilt), peak)
        side = torch.where(live, torch.maximum(side, (s.pos[:, 1] - y0).abs()), side)
        v = G.mv(L["R"], s.vb)
        good = live & ((v[:, 0] - r.speed).abs() < 0.25) & (v[:, 1].abs() < 0.25) & (tilt < 12)
        ok_run = torch.where(good, ok_run + 1, torch.zeros_like(ok_run))
        new = (ok_run == 25) & torch.isnan(rec)
        rec = torch.where(new, (since - 24).float() * DT, rec)
        if film is not None and t >= 60 and t % 2 == 0:
            frames.append(A.shot_frame(film))
    use = fired & ~early & (near < 0.45)
    out = dict(use=use, fell=fell, tilt=peak, side=side, rec=torch.where(fell, torch.full_like(rec, float("nan")), rec))
    return (out, frames) if film is not None else out


def logistic(J, alive, it=25):
    """survival = 1 / (1 + exp((J - J50) / s)): maximum likelihood with a light prior (so separable data stay finite)"""
    J, y = np.asarray(J, float), np.asarray(alive, float)
    if len(J) < 8:
        return float("nan"), float("nan")
    m, sd = J.mean(), J.std() + 1e-9
    X = np.stack([np.ones_like(J), (J - m) / sd], 1)
    b = np.array([0.0, -1.0])
    P = np.diag([0.01, 0.01])
    for _ in range(it):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
        H = (X * (p * (1 - p) + 1e-9)[:, None]).T @ X + P
        b = b + np.clip(np.linalg.solve(H, X.T @ (y - p) - P @ b), -3, 3)
    if b[1] > -1e-3:
        return float("nan"), float("nan")
    s = -sd / b[1]
    return float(m + s * b[0]), float(s)


def threshold(J, alive, boots=300, seed=0):
    """J50 and J80 with 95 % bootstrap intervals (over shots, one trained policy)"""
    J, alive = np.asarray(J, float), np.asarray(alive, float)
    a, s = logistic(J, alive)
    g = np.random.default_rng(seed)
    B = []
    for _ in range(boots):
        i = g.integers(0, len(J), len(J))
        b, t = logistic(J[i], alive[i], 12)
        if np.isfinite(b):
            B.append((b, b - t * math.log(4)))
    ci = lambda k: [round(float(x), 1) for x in np.percentile([b[k] for b in B], [2.5, 97.5])] if B else None   # noqa: E731
    R = lambda x: round(float(x), 1) if np.isfinite(x) else None   # noqa: E731
    return {"J50": R(a), "J50_ci": ci(0), "J80": R(a - s * math.log(4)), "J80_ci": ci(1), "slope": R(s), "shots": int(len(J))}


JMAX = 80.0


def shots(A, pi, rounds, progress):
    D = {k: [] for k in ("J", "az", "ph", "alive", "tilt", "side", "rec")}
    for k in range(rounds):
        U = lambda: torch.rand(A.n, device=A.dev)   # noqa: E731
        az, ph, J = 2 * math.pi * U(), 2 * math.pi * U(), 3 + (JMAX - 3) * U()
        o = volley(A, pi, az, ph, J)
        u = o["use"]
        for key, v in (("J", J), ("az", az), ("ph", ph), ("alive", ~o["fell"]), ("tilt", o["tilt"]), ("side", o["side"]), ("rec", o["rec"])):
            D[key] += v[u].float().cpu().tolist()
        progress("single balls, round %d of %d" % (k + 1, rounds))
    J, az, ph, al = (np.array(D[k]) for k in ("J", "az", "ph", "alive"))
    out = threshold(J, al)
    edges = np.linspace(0, JMAX, 13)
    out["curve"] = [{"J": round(float((a + b) / 2), 1), "survive_pct": round(100 * float(al[(J >= a) & (J < b)].mean()), 1), "n": int(((J >= a) & (J < b)).sum())}
                    for a, b in zip(edges[:-1], edges[1:]) if ((J >= a) & (J < b)).sum() >= 5]
    sec = np.floor((az + math.pi / 8) / (math.pi / 4)).astype(int) % 8
    out["by_direction"] = [dict(deg=45 * k, **{q: v for q, v in threshold(J[sec == k], al[sec == k], 120).items() if q in ("J50", "J50_ci", "shots")}) for k in range(8)]
    pb = np.floor(ph / (2 * math.pi) * 6).astype(int) % 6
    out["map"] = [[(round(100 * float(al[(sec == k) & (pb == q)].mean()), 0) if ((sec == k) & (pb == q)).sum() >= 4 else None) for q in range(6)] for k in range(8)]
    rec = np.array(D["rec"])
    w = (al > 0) & (J > 8) & (J < 25)
    rr = rec[w]
    out["recovery_s"] = round(float(np.nanmedian(rr)), 2) if np.isfinite(rr).any() else None
    out["not_recovered_pct"] = round(100 * float(np.isnan(rr).mean()), 1) if len(rr) else None
    out["drift_cm"] = round(100 * float(np.median(np.array(D["side"])[w])), 1) if w.any() else None
    return out


# ── the trap that learns ─────────────────────────────────────────────────────────────────────────────────────────────
class LearningTrap:
    """searches for the smallest hit that topples a policy: cross-entropy method over (direction, moment in the stride,
    height on the body, strength), a volley of balls a generation"""

    def __init__(self, dev, start_J):
        self.mu = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.2, start_J], device=dev)          # cos/sin of the direction, cos/sin of the phase, height, J
        self.sd = torch.tensor([0.9, 0.9, 0.9, 0.9, 0.12, 0.4 * start_J], device=dev)
        self.history = []

    def draw(self, n, exact=False):
        x = self.mu + (0 if exact else 1) * self.sd * torch.randn(n, 6, device=self.mu.device)
        return x

    @staticmethod
    def read(x):
        return torch.atan2(x[:, 1], x[:, 0]), torch.remainder(torch.atan2(x[:, 3], x[:, 2]), 2 * math.pi), x[:, 5].clamp(2, JMAX), x[:, 4].clamp(-0.05, 0.42)

    def learn(self, A, pi, generations, progress, who):
        for g in range(generations):
            x = self.draw(A.n)
            az, ph, J, up = self.read(x)
            o = volley(A, pi, az, ph, J, up)
            fell, u = o["fell"], o["use"]
            score = torch.where(fell, 1 + (JMAX - J) / JMAX, (o["tilt"] / 60).clamp(max=0.9) * 0.9)
            score = torch.where(u, score, torch.full_like(score, -1))
            top = score.topk(max(12, A.n // 12)).indices
            e = x[top]
            self.mu = 0.3 * self.mu + 0.7 * e.mean(0)
            self.sd = 0.3 * self.sd + 0.7 * e.std(0) + torch.tensor([0.04, 0.04, 0.04, 0.04, 0.01, 0.4], device=x.device)
            self.history.append({"generation": g + 1, "J": round(float(J[top].mean()), 1), "topples_pct": round(100 * float(fell[u].float().mean()), 1)})
            progress("the trap learns to topple %s, volley %d of %d" % (who, g + 1, generations))
        az, ph, J, up = self.read(self.mu[None])
        return {"direction_deg": round(math.degrees(float(az)) % 360), "phase_deg": round(math.degrees(float(ph))), "height_m": round(float(up), 2), "J": round(float(J), 1), "history": self.history}

    def attack(self, A, pi):
        """the learned way of hitting, at every strength: how much of the policy's margin it takes away"""
        x = self.draw(A.n)
        x[:, :5] = self.mu[:5] + 0.5 * self.sd[:5] * torch.randn(A.n, 5, device=x.device)
        az, ph, _, up = self.read(x)
        J = 2 + (JMAX - 2) * torch.rand(A.n, device=x.device)
        o = volley(A, pi, az, ph, J, up)
        u = o["use"].cpu().numpy()
        return threshold(J.cpu().numpy()[u], (~o["fell"]).float().cpu().numpy()[u])


# ── the course, out of the trained range ─────────────────────────────────────────────────────────────────────────────
AXES = [  # key, title, unit, levels (easy to hard), the trained range in words
    ("grip", "Slippery ground", "x grip", [1.0, 0.7, 0.5, 0.35, 0.25, 0.15], "1"),
    ("strength", "Weak motors", "x strength", [1.0, 0.8, 0.65, 0.5, 0.4], "0.9 to 1.1"),
    ("noise", "Noisy sensors", "x noise", [1, 3, 6, 10], "1"),
    ("lag", "Late commands", "ms more", [0, 20, 40, 60], "0 to 6"),
    ("speed", "Faster than trained", "m/s", [0.6, 0.9, 1.1, 1.3, 1.5], "0.4 to 0.8"),
    ("load", "Extra weight", "kg", [0, 4, 8, 12, 16], "0"),
    ("fire", "Under fire", "N·s a hit", [0, 8, 14, 20, 28], "none"),
]


def wilson(k, n):
    if n == 0:
        return [0, 0]
    p, z = k / n, 1.96
    c, h = (p + z * z / (2 * n)) / (1 + z * z / n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


STATIONS = [1.2 + 1.7 * k for k in range(16)]          # where the traps of the course fire (m): the same places for every policy


def loss_of(A):
    """each joint's copper loss (W per N²m²), read from the motor's own torque-speed envelope: at full torque the speed left before
    the voltage runs out (w0 - wk) is the voltage the windings take, so R / Kt² = (w0 - wk) / peak"""
    d = A.r.env.drive
    f = lambda v: (v if v.dim() == 1 else v[0]).float().to(A.dev)   # noqa: E731
    return ((f(d.w0) - f(d.wk)) / f(d.peak0).clamp(min=1e-3))[:29]


def energy_row(E, w):
    """energy over the attempts w: per metre, all of them together"""
    d = float(E["dist"][w].sum()) + 1e-6
    t = float(E["time"][w].sum()) + 1e-6
    return {"mech_j_m": round(float(E["mech"][w].sum()) / d, 1), "copper_j_m": round(float(E["copper"][w].sum()) / d, 1), "brake_j_m": round(float(E["brake"][w].sum()) / d, 1),
            "speed_mps": round(d / t, 3), "walked_m": round(d, 1), "walked_s": round(t, 1)}


def walk(A, pi, steps, cond, progress, film=None, seed=77):
    """all robots walk the whole course under their conditions; how far each got, and the energy its motors took.
    The projectiles are fired by place: every robot is hit at the same spots of the course, from the direction, and with the
    projectile, drawn once per attempt and spot, so that two policies meet the same trap on the same ground.
    film: a robot, or several (then a list of films comes back)"""
    r, n, dev = A.r, A.n, A.dev
    many = isinstance(film, (list, tuple))
    films = list(film) if many else [] if film is None else [film]
    A.start(-0.4, 0.0)
    r.speed[:] = cond["speed"]
    d = r.env.drive
    d.vary(A.all)
    d.peak *= cond["strength"][:, None]
    f = torch.zeros(n, 3, device=dev)
    f[:, 2] = -9.81 * cond["load"]
    r.env.sim.set_force(A.torso, f)
    going = torch.ones(n, dtype=torch.bool, device=dev)
    far, there = r.s.pos[:, 0].clone(), torch.zeros_like(going)
    fires = bool((cond["fire"] > 0).any())
    if fires:
        g = torch.Generator().manual_seed(seed)
        dirs = (2 * math.pi * torch.rand(n, len(STATIONS), generator=g)).to(dev)
        spot = torch.tensor(STATIONS + [1e9], device=dev)
        nxt = torch.zeros(n, dtype=torch.long, device=dev)
    k_cu = loss_of(A)
    z = lambda: torch.zeros(n, device=dev)   # noqa: E731
    E = {"mech": z(), "copper": z(), "brake": z(), "dist": z(), "time": z()}
    frames, stop = [[] for _ in films], [None] * len(films)
    for t in range(steps):
        if fires:
            v = G.mv(r.L["R"], r.s.vb)[:, 0].clamp(min=0)
            due = (r.s.pos[:, 0] + v * A.TAU >= spot[nxt]) & going & (cond["fire"] > 0)
            rows = due.nonzero().flatten()
            if rows.numel():
                k = nxt[rows]
                A.fire(rows, k % 3, dirs[rows, k], cond["fire"][rows])
                nxt[rows] += 1
        o = r.body.obs(r.s, r.L, r.cmd, r.a_prev, r.phase)
        o = o + (r.body.noise(o) - o) * cond["noise"][:, None]
        x0 = r.s.pos[:, 0].clone()
        A.step(pi(o), cond["lag"])
        g_ = going.float() * DT
        tau, w = r.env.sim.tq.float()[:, :29], r.s.jv
        pw = tau * w
        E["mech"] += pw.clamp(min=0).sum(-1) * g_
        E["brake"] += (-pw).clamp(min=0).sum(-1) * g_
        E["copper"] += (tau * tau * k_cu).sum(-1) * g_
        E["dist"] += (r.s.pos[:, 0] - x0) * going
        E["time"] += g_
        far = torch.where(going, torch.maximum(far, r.s.pos[:, 0]), far)
        done = r.body.fallen(r.s, r.L) | (r.s.pos[:, 0] > A.finish) | ~torch.isfinite(r.env.sim.qpos.float()).all(-1)
        there |= going & (r.s.pos[:, 0] > A.finish)
        going &= ~done
        if t % 2 == 0:
            for q, i in enumerate(films):
                if stop[q] is None and not bool(going[i]):
                    stop[q] = t
                if stop[q] is None or (t < stop[q] + 60 and not bool(there[i])):
                    frames[q].append(A.shot_frame(i))
        if t % 100 == 0:
            progress("%d of %d still walking" % (int(going.sum()), n))
            if not bool(going.any()) and all(x is not None and t >= x + 60 for x in stop):
                break
    r.env.sim.set_force(A.torso, torch.zeros(n, 3, device=dev))
    E = {k: torch.nan_to_num(v).cpu().numpy() for k, v in E.items()}
    return far.cpu().numpy(), there.cpu().numpy(), frames if many else frames[0] if frames else [], E


NOMINAL = dict(grip=1.0, strength=1.0, noise=1.0, lag=0, speed=0.6, load=0.0, fire=0.0)


def conditions(n, axes, dev):
    """the robots shared out over every level of every axis"""
    cells = [(a[0], i, v) for a in axes for i, v in enumerate(a[3])]
    each = n // len(cells)
    C = {k: torch.full((n,), float(v), device=dev) for k, v in NOMINAL.items()}
    where = {}
    for c, (k, i, v) in enumerate(cells):
        sl = slice(c * each, (c + 1) * each)
        C[k][sl] = float(v) / 20 if k == "lag" else float(v)
        where[(k, i)] = sl
    C["lag"] = C["lag"].long()
    return C, where, each


# ── missions: several things off at once, as a job would have them ──────────────────────────────────────────────────────
# key, title, what varies: (low, high) of each condition, drawn for every attempt. Written before any of them was run.
MISSIONS = [
    ("warehouse", "Warehouse, carrying a tote", {"load": (2, 6), "speed": (0.7, 1.0), "grip": (0.6, 1.0), "noise": (1, 2)}),
    ("wet", "Outdoors in the wet", {"grip": (0.35, 0.6), "noise": (1, 3), "load": (0, 2)}),
    ("crowd", "In a crowd that bumps it", {"fire": (4, 20), "speed": (0.5, 0.7)}),
    ("remote", "Controlled from a remote computer", {"lag": (20, 40), "noise": (1, 2)}),
    ("worn", "Worn robot, late in its battery", {"strength": (0.5, 0.75), "noise": (1, 3), "load": (0, 4)}),
    ("site", "Damaged site", {"fire": (4, 14), "load": (2, 6), "grip": (0.45, 0.8), "noise": (1, 3), "strength": (0.65, 0.9)}),
]


def missions(files, P, each, seed, backend, log, progress, steps=3000):
    """every policy on every mission, simulated as a whole: what the decision method's forecast is checked against"""
    n = each * len(MISSIONS)
    A = Arena(files, n, seed, backend, log)
    g = torch.Generator().manual_seed(seed)
    C = {k: torch.full((n,), float(v)) for k, v in NOMINAL.items()}
    for i, (_, _, v) in enumerate(MISSIONS):
        w = slice(i * each, (i + 1) * each)
        for k, (a, b) in v.items():
            u = torch.rand(each, generator=g)
            C[k][w] = (a / 20 + torch.floor(u * ((b - a) / 20 + 1)).clamp(max=(b - a) / 20)) if k == "lag" else a + (b - a) * u
    C = {k: v.to(A.dev) for k, v in C.items()}
    C["lag"] = C["lag"].long()
    A.set_grip(C["grip"])
    out = {}
    for m, pi in P.items():
        torch.manual_seed(seed + 1)
        far, ok, _, E = walk(A, pi, steps, C, progress, seed=seed + 2)
        out[m] = {}
        for i, (key, title, _) in enumerate(MISSIONS):
            w = slice(i * each, (i + 1) * each)
            k = int(ok[w].sum())
            out[m][key] = {"title": title, "attempts": each, "finish_pct": round(100 * k / each, 1), "ci": wilson(k, each),
                           "progress_pct": round(100 * float(np.clip(far[w], 0, A.finish).mean()) / A.finish, 1), **energy_row(E, w)}
        log("%s on the missions: %s" % (m, {k: v["finish_pct"] for k, v in out[m].items()}))
    return out


def stress(ctx, files, states, backend="nvidia", seed=2000, scale=1.0, log=print, shots_of=None):
    cuda = torch.cuda.is_available()
    axes = AXES if cuda else [a for a in AXES if a[0] != "grip"]
    cells = sum(len(a[3]) for a in axes)
    pct = [0.0]

    def bar(step):
        def f(note):
            pct[0] = min(98.0, pct[0] + step)
            ctx.progress(pct[0], note)
        return f
    out = {"format": "g1race.stress/1", "axes": [dict(key=a[0], title=a[1], unit=a[2], levels=a[3], trained=a[4]) for a in axes], "methods": {m: {} for m in states},
           "projectiles": None, "jmax": JMAX, "new_course": None}
    # 1. single balls and the trap that learns
    torch.manual_seed(seed)
    n = int((1024 if cuda else 48) * scale)
    A = Arena(files, n, seed, backend, log)
    out["projectiles"] = [{"kind": k, "mass_kg": round(m, 2)} for k, m in zip(A.kinds, A.mass)]
    P = {m: G.Policy(a, A.r.body.nobs, A.dev) for m, a in states.items()}
    traps = {}
    b = bar(0.7)
    for m, pi in P.items():
        torch.manual_seed(seed + 1)
        o = out["methods"][m]
        o["shots"] = shots(A, pi, 4 if cuda else 2, b)
        log("%s: survives half of the hits of %s N·s (J50), 80 %% of %s; recovers in %s s." % (m, o["shots"]["J50"], o["shots"]["J80"], o["shots"]["recovery_s"]))
        torch.manual_seed(seed + 2)
        best = None          # one search can settle on a poor spot: several, from different directions; the one that topples with least is kept
        o["trap_searches"] = []
        for k in range(3 if cuda else 2):
            T = LearningTrap(A.dev, (o["shots"]["J50"] or 25.0))
            T.mu[:2] = 0.7 * torch.tensor([math.cos(2.1 * k), math.sin(2.1 * k)], device=A.dev)
            info = T.learn(A, pi, 10 if cuda else 3, b, m)
            own = T.attack(A, pi)["J50"]
            o["trap_searches"].append({"direction_deg": info["direction_deg"], "phase_deg": info["phase_deg"], "height_m": info["height_m"], "J50": own})
            if best is None or (own is not None and (best[0] is None or own < best[0])):
                best = (own, T, info)
        traps[m], o["trap"] = best[1], best[2]
        log("%s: the trap's searches found %s" % (m, o["trap_searches"]))
    out["cross"] = {}
    for a in traps:
        for m, pi in P.items():
            torch.manual_seed(seed + 3)
            out["cross"]["%s>%s" % (a, m)] = traps[a].attack(A, pi)
            log("trap learned on %s, fired at %s: %s" % (a, m, out["cross"]["%s>%s" % (a, m)]))
    for m, S in (shots_of or {}).items():          # the policies of earlier moments of the training: single balls only
        out["methods"][m]["snapshots"] = {}
        for k in ("pass90", "min20", "min40"):
            if k in S:
                torch.manual_seed(seed + 1)
                q = shots(A, G.Policy(S[k], A.r.body.nobs, A.dev), 2 if cuda else 1, b)
                out["methods"][m]["snapshots"][k] = dict({z: S[k].get(z) for z in ("minutes", "env_steps_m", "gpu_wh", "finish_pct")}, **{z: q[z] for z in ("J50", "J50_ci", "J80", "J80_ci", "recovery_s")})
                log("%s at %s: J50 %s" % (m, k, q["J50"]))
    for m, pi in P.items():          # the learned hit, filmed
        torch.manual_seed(seed + 4)
        az, ph, J, up = traps[m].read(traps[m].mu[None].repeat(A.n, 1))
        o, fr = volley(A, pi, az, ph, J * 1.1, up, film=0)
        out["methods"][m]["trap"]["film"] = {"fps": 25, "frames": fr, "fell": bool(o["fell"][0])}
    del A
    # 2. the course, out of range
    n = int((96 if cuda else 2) * scale) * cells
    A = Arena(files, n, seed + 5, backend, log)
    C, where, each = conditions(n, axes, A.dev)
    if cuda:
        A.set_grip(C["grip"])
    b = bar(1.0)
    for m, pi in P.items():
        torch.manual_seed(seed + 6)
        far, ok, fr, E = walk(A, pi, 3000 if cuda else 200, C, b, film=where[("fire", 2)].start)
        o = out["methods"][m]
        o["sweeps"], o["fire_film"] = {}, {"fps": 25, "frames": fr, "J": axes[-1][3][2]}
        for a in axes:
            rows = []
            for i, v in enumerate(a[3]):
                w = where[(a[0], i)]
                k = int(ok[w].sum())
                rows.append({"level": v, "finish_pct": round(100 * k / each, 1), "ci": wilson(k, each), "progress_pct": round(100 * float(np.clip(far[w], 0, A.finish).mean()) / A.finish, 1), **energy_row(E, w)})
            # the area under the curve of progress over the levels: 100 = nothing bothers it (level 0 is the trained condition)
            o["sweeps"][a[0]] = {"rows": rows, "score": round(float(np.mean([x["progress_pct"] for x in rows[1:]])), 1)}
        o["robustness"] = round(float(np.mean([s["score"] for s in o["sweeps"].values()])), 1)
        g = np.random.default_rng(0)          # its interval, resampling the attempts within every condition
        Bt = []
        for _ in range(500):
            Bt.append(np.mean([np.mean([np.clip(far[where[(a[0], i)]][g.integers(0, each, each)], 0, A.finish).mean() * 100 / A.finish for i in range(1, len(a[3]))]) for a in axes]))
        o["robustness_ci"] = [round(float(x), 1) for x in np.percentile(Bt, [2.5, 97.5])]
        log("%s: robustness %s %s; %s" % (m, o["robustness"], o["robustness_ci"], {k: s["score"] for k, s in o["sweeps"].items()}))
    del A
    # 3. a course never seen
    n = int((512 if cuda else 16) * scale)
    A = Arena(files, n, seed + 7, backend, log, new=True)
    out["new_course"] = {"props": [dict(p, seen=p["title"] in SEEN) for p in A.r.course.props], "finish": A.finish}
    C, _, _ = conditions(n, [("grip", "", "", [1.0], "")], A.dev)
    for m, pi in P.items():
        torch.manual_seed(seed + 8)
        far, ok, fr, E = walk(A, pi, 3200 if cuda else 200, C, b, film=0)
        k = int(ok.sum())
        ob = []
        for p in A.r.course.props:
            past = int((far >= min(A.finish, p["to"] + 0.35)).sum())
            came = int((far >= p["from"] - 0.35).sum())
            ob.append({"title": p["title"], "seen": p["title"] in SEEN, "reached": came, "passed": past, "pass_pct": round(100 * past / came, 1) if came else None})
        out["methods"][m]["new_course"] = {"finish_pct": round(100 * k / n, 1), "ci": wilson(k, n), "distance_m": round(float(np.clip(far, 0, A.finish).mean()), 2), "attempts": n, "obstacles": ob, **energy_row(E, slice(0, n)), "film": {"fps": 25, "frames": fr}}
        log("%s on the new course: %s%% finish, %s m" % (m, out["methods"][m]["new_course"]["finish_pct"], out["methods"][m]["new_course"]["distance_m"]))
    del A
    # 4. ground that moves, 5. missions
    import g1ground
    mv, out["moving_ground"] = g1ground.test(files, P, max(10, int((640 if cuda else 10) * scale)), seed + 10, backend, log, b, 3000 if cuda else 400)
    ms = missions(files, P, max(1, int((192 if cuda else 1) * scale)), seed + 20, backend, log, b, 3000 if cuda else 200)
    out["missions"] = [{"key": k, "title": t, "ranges": v} for k, t, v in MISSIONS]
    for m in P:
        out["methods"][m]["moving_ground"], out["methods"][m]["missions"] = mv[m], ms[m]
    return out
