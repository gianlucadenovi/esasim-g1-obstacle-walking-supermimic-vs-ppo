"""G1 obstacle course · SuperMimic vs PPO: one environment, two ways of learning in it.

Physics: MuJoCo (MuJoCo Warp on NVIDIA, plain MuJoCo on a CPU) through Robot Lab's rl_model / rl_sim / rl_actuator.
Both methods get the same robot, course, observations, actor network, reward and tests. The reward and the falls are
pure functions of the robot's state (reward(), fallen()), so the very same code scores a real step in MuJoCo and an
imagined step in the world model.

    Course      the marketplace course: height map of its objects, places to start from
    Race        n robots on it: reset, observe, step; the first n_test always run the test (no noise, from the start)
    train()     method "ppo" (model-free) or "supermimic" (world model + backpropagation through imagined steps)
    race_test() the final exam of a policy, and a replay for the dashboard

SuperMimic after Liao et al., "SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model"
(arXiv 2610.28480), re-implemented for walking to a speed command over obstacles: the paper tracks motion capture on flat
ground. Added here: the ground under the soles as world-model inputs, and analytic reward and falls in imagination.
"""
import collections
import copy
import json
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

import rl_model
import rl_ppo
import rl_sim
import rl_task
import rl_train

DT = 0.02
PROPS = [("Speed bump", "speed-bump", 1.8), ("Rough tiles", "rough-tiles-patch", 3.6), ("Ramp bridge", "ramp-bridge-up-flat-down", 7.3),
         ("Hurdle 10 cm", "hurdle-10-cm", 10.5), ("Stairs up and down", "stairs-bridge-up-over-down", 13.2), ("Kerb 15 cm", "kerb-15-cm", 16.6),
         ("Stepping stones", "stepping-stones-6", 19.0), ("Step pyramid", "stairs-pyramid-up-down", 23.0)]
FINISH = 25.0
EXTRA_ITEMS = []          # more scene items (the stress tests' projectiles)
FORMAT = "g1race.policy/1"
W = dict(lin=1.5, ang=0.75, alive=0.5, wxy=-0.05, rate=-0.015, acc=-1e-7, tau=-1e-5, phase=2.0, slide=-0.25, ankles=-1.0,
         hips=-0.2, arms=-0.2, wrists=-0.1, waist=-0.1, tilt=-2.0, fall=-200.0)
SWING = 0.14


# ── quaternions (w, x, y, z) ─────────────────────────────────────────────────────────────────────────────────────────
def rotmat(q):
    w, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).view(q.shape[:-1] + (3, 3))


def qmul(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def qexp(r):
    """the rotation of a rotation vector (small)"""
    h = 0.5 * r
    q = torch.cat([1 - 0.5 * (h * h).sum(-1, keepdim=True), h], -1)
    return F.normalize(q, dim=-1)


def mv(R, v):
    return (R @ v.unsqueeze(-1)).squeeze(-1)


def tmv(R, v):
    return (R.transpose(-1, -2) @ v.unsqueeze(-1)).squeeze(-1)


# ── the course ───────────────────────────────────────────────────────────────────────────────────────────────────────
class Course:
    X0, X1, Y0, Y1, RES = -9.0, 31.0, -1.6, 1.6, 0.02

    def __init__(self, m, dev, code_len):
        import mujoco
        import numpy as np
        d = mujoco.MjData(m)
        mujoco.mj_kinematics(m, d)
        nx, ny = int(round((self.X1 - self.X0) / self.RES)) + 1, int(round((self.Y1 - self.Y0) / self.RES)) + 1
        xs, ys = self.X0 + self.RES * np.arange(nx), self.Y0 + self.RES * np.arange(ny)
        H = np.zeros((ny, nx), dtype=np.float32)
        gx, gy = np.meshgrid(xs, ys)
        for g in range(m.ngeom):          # the top of every fixed shape, by a ray down through it
            b = int(m.geom_bodyid[g])
            if not (m.body(b).name or "").startswith("prop_") or int(m.body_dofnum[b]) > 0:          # (fixed objects only)
                continue
            p, R, s = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3), m.geom_size[g]
            o = np.stack([gx - p[0], gy - p[1], np.full_like(gx, 3.0 - p[2])], -1) @ R
            v = np.array([0.0, 0.0, -1.0]) @ R
            if int(m.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_BOX):
                with np.errstate(divide="ignore", invalid="ignore"):
                    iv = 1.0 / np.where(np.abs(v) < 1e-9, 1e-9, v)
                a, c = (-s - o) * iv, (s - o) * iv
                t0, t1 = np.minimum(a, c).max(-1), np.maximum(a, c).min(-1)
                t = np.where((t1 >= np.maximum(t0, 0)) & (3.0 - t1 < 1.5), t0, np.inf)          # (what hangs overhead, like a door's lintel, is no ground)
            else:                          # a cylinder lying across the way (its axis level)
                A = v[0] ** 2 + v[1] ** 2
                B, C = o[..., 0] * v[0] + o[..., 1] * v[1], o[..., 0] ** 2 + o[..., 1] ** 2 - s[0] ** 2
                disc = B * B - A * C
                t = np.where(disc >= 0, (-B - np.sqrt(np.maximum(disc, 0))) / max(A, 1e-9), np.inf)
                zc = o[..., 2] + v[2] * t
                t = np.where(np.abs(zc) <= s[1], t, np.inf)
            H = np.maximum(H, np.where(np.isfinite(t), 3.0 - t, 0.0))
        self.H = torch.tensor(H, device=dev, dtype=torch.float32)
        self.flat = self.H.reshape(-1)
        self.nx, self.ny = nx, ny
        # where a robot can start: level ground under both feet (floor, platforms, the pyramid's top)
        k = int(round(0.22 / self.RES))
        T = self.H[None, None]
        lvl = (F.max_pool2d(T, 2 * k + 1, 1, k) + F.max_pool2d(-T, 2 * k + 1, 1, k))[0, 0] < 0.012
        mid = abs(torch.arange(ny, device=dev) * self.RES + self.Y0) <= 0.13
        ok = lvl[mid].all(0)
        x = torch.arange(nx, device=dev) * self.RES + self.X0
        self.starts = x[ok & (x > -4.0) & (x < FINISH - 1.0)]
        self.props = []
        for i, (t, name, px) in enumerate(PROPS):
            b = m.body("prop_%d" % i).id
            lo, hi = 1e9, -1e9
            for g in range(m.ngeom):
                if int(m.geom_bodyid[g]) == b:
                    c, h = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
                    R = d.geom_xmat[g].reshape(3, 3)
                    cx, ex = (d.geom_xpos[g] + R @ c)[0], (np.abs(R) @ h)[0]
                    lo, hi = min(lo, cx - ex), max(hi, cx + ex)
            self.props.append({"title": t, "name": name, "x": px, "from": round(float(lo), 2), "to": round(float(hi), 2)})

    def h(self, x, y):
        """the ground's height under points (bilinear; differentiable in x and y)"""
        u = ((x - self.X0) / self.RES).clamp(0, self.nx - 1.001)
        v = ((y - self.Y0) / self.RES).clamp(0, self.ny - 1.001)
        i, j = u.detach().long(), v.detach().long()
        fu, fv = u - i, v - j
        k = j * self.nx + i
        f = self.flat
        a, b, c, d = f[k], f[k + 1], f[k + self.nx], f[k + self.nx + 1]
        return (a * (1 - fu) + b * fu) * (1 - fv) + (c * (1 - fu) + d * fu) * fv


# ── the body: what its state says (feet by forward kinematics, reward, falls, what it senses) ────────────────────────
S = collections.namedtuple("S", "pos quat vb wb q jv")       # vb, wb: linear and angular velocity in the pelvis' frame


def smap(f, s):
    return S(*[f(x) for x in s])


class Body:
    """the G1 as pure functions of batches of states: used on MuJoCo's states and on imagined ones"""

    def __init__(self, env, course):
        import mujoco
        m, dev = env.m, env.dev
        self.dev, self.course = dev, course
        self.default, self.names = env.default, env.joint_names
        t = lambda x: torch.tensor(x, device=dev, dtype=torch.float32)   # noqa: E731
        # the two legs' chains, side by side
        self.legs, P, Q, K = [], [], [], []
        for side in ("left", "right"):
            b, chain = m.body(side + "_ankle_roll_link").id, []
            while b != env.base_body:
                chain.insert(0, b)
                b = int(m.body_parentid[b])
            ids = []
            for c in chain:
                j = int(m.body_jntadr[c])
                ids.append(self.names.index(m.joint(j).name))
                P.append(m.body_pos[c].tolist())
                Q.append(m.body_quat[c].tolist())
                ax = m.jnt_axis[j]
                K.append([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
            self.legs.append(ids)
        n = len(self.legs[0])
        self.leg_ix = torch.tensor(self.legs, device=dev)                        # (2, 6)
        self.P = t(P).view(2, n, 3)
        self.Q = rotmat(t(Q)).view(2, n, 3, 3)
        self.K = t(K).view(2, n, 3, 3)
        self.QK, self.QKK = self.Q @ self.K, self.Q @ self.K @ self.K
        g = m.geom("left_foot")
        c, h = g.pos, g.size
        z = c[2] - h[2]
        self.sole = t([[c[0] + sx * h[0], c[1] + sy * h[1], z] for sx in (-1, 0, 1) for sy in (-1, 1)] + [[c[0] + h[0] + 0.06, c[1], z]])    # 7 points; the last: ahead of the toes
        ix = lambda pat: torch.tensor(env.joints_matching(pat), device=dev)   # noqa: E731
        self.g_hips, self.g_ank = ix(".*_hip_(yaw|roll)_joint"), ix(".*_ankle_(pitch|roll)_joint")
        self.g_arm, self.g_wri, self.g_wai = ix(".*_(shoulder_[a-z]+|elbow)_joint"), ix(".*_wrist_.*"), ix("waist_.*")
        self.lo, self.hi = env.soft_limits(0.95)
        gx, gy = torch.meshgrid(t([-0.2, -0.05, 0.1, 0.25, 0.4, 0.55, 0.7, 0.85, 1.0]), t([-0.3, -0.15, 0.0, 0.15, 0.3]), indexing="ij")
        self.gx, self.gy = gx.reshape(-1), gy.reshape(-1)
        self.act_scale = env.act_scale
        self.kp0, self.kd0, self.peak0 = env.drive.kp0, env.drive.kd0, env.drive.peak0
        s0 = S(t([0, 0, 0.0]), t([1, 0, 0, 0.0]), t([0, 0, 0.0]), t([0, 0, 0.0]), self.default, torch.zeros_like(self.default))
        s0 = smap(lambda x: x.unsqueeze(0), s0)
        self.stand = -float(self.feet(s0, rotmat(s0.quat))[0, :, :6, 2].min())      # the pelvis above its soles, standing
        self.nobs, self.ncrit, self.nwm = 103 + 45, 103 + 45 + 3 + 14, 3 + 3 + 3 + 29 + 29 + 29 + 29 + 1 + 14 + 45 + 1 + 45

    def feet(self, s, R):
        """7 points under each foot, in the world: (n, 2, 7, 3)"""
        q = s.q[:, self.leg_ix]                                                  # (n, 2, 6)
        si, co = torch.sin(q)[..., None, None], (1 - torch.cos(q))[..., None, None]
        L = self.Q + si * self.QK + co * self.QKK                                # each joint's rotation in its parent (Rodrigues)
        A, p = L[:, :, 0], self.P[:, 0].expand(q.shape[0], 2, 3)
        for k in range(1, q.shape[2]):
            p = p + (A @ self.P[:, k, :, None]).squeeze(-1)
            A = A @ L[:, :, k]
        w = p[:, :, None] + torch.einsum("nfij,kj->nfki", A, self.sole)
        return s.pos[:, None, None] + torch.einsum("nij,nfkj->nfki", R, w)

    def look(self, s):
        """everything the networks and the reward read of a state, once"""
        R = rotmat(s.quat)
        f = self.feet(s, R)
        c, sn = R[:, 0, 0], R[:, 1, 0]
        n = torch.sqrt(c * c + sn * sn + 1e-6)
        c, sn = c / n, sn / n
        px = s.pos[:, 0:1] + c[:, None] * self.gx - sn[:, None] * self.gy
        py = s.pos[:, 1:2] + sn[:, None] * self.gx + c[:, None] * self.gy
        hh = self.course.h(torch.cat([f[..., 0].flatten(1), px], 1), torch.cat([f[..., 1].flatten(1), py], 1))
        clear = f[..., 2] - hh[:, :14].view(-1, 2, 7)                            # each sole point above the ground under it
        scan = s.pos[:, 2:3] - hh[:, 14:] - self.stand
        under = scan[:, 5:15].mean(1)      # the pelvis' height above the ground under it, from standing
        return dict(R=R, feet=f, clear=clear, scan=scan.clamp(-1, 1), under=under, c=c, sn=sn, g=-R[:, 2, :], up=R[:, 2, 2])

    def command(self, s, L, speed):
        """walk ahead at the speed asked, on the middle line: the turning rate steers back to it"""
        yaw = torch.atan2(L["sn"], L["c"])
        w = (-1.0 * yaw - 0.8 * s.pos[:, 1]).clamp(-0.6, 0.6)
        return torch.stack([speed, torch.zeros_like(speed), w], -1)

    def obs(self, s, L, cmd, a_prev, phase):
        off = torch.stack([phase, phase + math.pi], -1)
        return torch.cat([s.vb, s.wb * 0.25, L["g"], cmd, s.q - self.default, s.jv * 0.05, a_prev, torch.cos(off), torch.sin(off), L["scan"]], -1)

    def noise(self, o):
        n = getattr(self, "_nz", None)
        if n is None:
            n = self._nz = torch.cat([torch.full((k,), v, device=self.dev) for k, v in ((3, 0.1), (3, 0.05), (3, 0.05), (3, 0.0), (29, 0.01), (29, 0.075), (29, 0.0), (4, 0.0), (45, 0.02))])
        return o + (2 * torch.rand_like(o) - 1) * n

    def critic(self, o, s, L):
        return torch.cat([o, L["under"][:, None], s.pos[:, 1:2], L["up"][:, None], L["clear"].flatten(1).clamp(-0.1, 0.4)], -1)

    def wm_in(self, s, L, a, a_prev, ctx):
        return torch.cat([L["g"], s.vb, s.wb * 0.25, s.q - self.default, s.jv * 0.05, a, a_prev, L["under"][:, None],
                          (L["clear"].flatten(1) * 10).clamp(-1.0, 1.5), L["scan"], ctx], -1)

    def fallen(self, s, L):
        """an attempt ends in failure: down, tipped over, or off the lane (1 m from its middle)"""
        return (L["under"] < -0.27) | (L["up"] < 0.5) | (s.pos[:, 1].abs() > 1.0)

    def fall_soft(self, s, L):
        """the same three, as a smooth probability for imagined steps"""
        a, b = torch.sigmoid((-0.27 - L["under"]) / 0.03), torch.sigmoid((0.5 - L["up"]) / 0.05)
        c = torch.sigmoid((s.pos[:, 1].abs() - 1.0) / 0.03)
        return 1 - (1 - a) * (1 - b) * (1 - c)

    def reward(self, s0, L0, s, L, a, a_prev, cmd, phase, fall, parts=False):
        """the reward of arriving in s from s0 with action a (cmd: what was asked; phase: the gait clock after the step)"""
        v = mv(L["R"], s.vb)
        vx, vy = L["c"] * v[:, 0] + L["sn"] * v[:, 1], -L["sn"] * v[:, 0] + L["c"] * v[:, 1]
        lin = torch.exp(-((cmd[:, 0] - vx) ** 2 + (cmd[:, 1] - vy) ** 2) / 0.25)
        ang = torch.exp(-(cmd[:, 2] - s.wb[:, 2]) ** 2 / 0.25)
        low = L["clear"][:, :, :6].amin(-1)                                      # the lowest point of each sole above the ground
        ph = torch.stack([phase, phase + math.pi], -1)
        x = torch.remainder(ph + math.pi, 2 * math.pi) / (2 * math.pi)
        bz = lambda u: u ** 3 + 3 * u ** 2 * (1 - u)   # noqa: E731
        want = SWING * torch.where(x <= 0.5, bz(2 * x), 1 - bz(2 * x - 1))
        gait = torch.exp(-((low - want) ** 2).sum(-1) / 0.015)
        fv = ((L["feet"][:, :, :6, :2] - L0["feet"][:, :, :6, :2]).mean(2) / DT)
        slide = (torch.sqrt((fv ** 2).sum(-1) + 1e-4) * torch.sigmoid((0.008 - low) / 0.003)).sum(-1)
        dq = s.q - self.default
        tau = (self.kp0 * (self.default + a * self.act_scale - s.q) - self.kd0 * s.jv).clamp(-self.peak0, self.peak0)
        if not parts:
            if not hasattr(self, "_wd"):
                z = torch.zeros(29, device=self.dev)
                self._wd, self._wl = z.clone(), z.clone()
                for g, k in ((self.g_hips, "hips"), (self.g_arm, "arms"), (self.g_wri, "wrists"), (self.g_wai, "waist")):
                    self._wd[g] += W[k]
                self._wl[self.g_ank] = W["ankles"]
            over = F.relu(self.lo - s.q) + F.relu(s.q - self.hi)
            return DT * (W["lin"] * lin + W["ang"] * ang + W["alive"] + W["phase"] * gait + W["slide"] * slide + W["fall"] * fall
                         + W["wxy"] * (s.wb[:, :2] ** 2).sum(-1) + W["tilt"] * (L["g"][:, :2] ** 2).sum(-1)
                         + ((a - a_prev) ** 2 * W["rate"] + ((s.jv - s0.jv) / DT) ** 2 * W["acc"] + tau ** 2 * W["tau"] + dq.abs() * self._wd + over * self._wl).sum(-1))
        lim = lambda ix: ((self.lo[ix] - s.q[:, ix]).clamp(min=0) + (s.q[:, ix] - self.hi[ix]).clamp(min=0)).sum(-1)   # noqa: E731
        dev = lambda ix: dq[:, ix].abs().sum(-1)   # noqa: E731
        T = dict(lin=lin, ang=ang, alive=torch.ones_like(lin), wxy=(s.wb[:, :2] ** 2).sum(-1), rate=((a - a_prev) ** 2).sum(-1),
                 acc=(((s.jv - s0.jv) / DT) ** 2).sum(-1), tau=(tau ** 2).sum(-1), phase=gait, slide=slide, ankles=lim(self.g_ank),
                 hips=dev(self.g_hips), arms=dev(self.g_arm), wrists=dev(self.g_wri), waist=dev(self.g_wai), tilt=(L["g"][:, :2] ** 2).sum(-1), fall=fall)
        r = sum(W[k] * T[k] for k in T) * DT
        return (r, T) if parts else r


# ── the robots on the course ─────────────────────────────────────────────────────────────────────────────────────────
def make_task(files):
    find = lambda stem, end: next(os.path.basename(f) for f in files if os.path.basename(f).startswith(stem) and f.endswith(end))   # noqa: E731
    raw = {"format": rl_task.FORMAT, "name": "g1-race", "robot": {"file": find("unitree_g1", ".xml")},
           "scene": {"timestep": 0.004, "friction": 1.0, "max_contacts": 48, "max_constraints": 260,
                     "items": [{"kind": "prop", "model": find(n + "_", ".prop.json"), "position": [x, 0, 0], "fixed": True} for _, n, x in PROPS] + EXTRA_ITEMS},
           "actions": {"type": "joint_position", "clip": 5.0}, "observations": "profile", "conditions": {},
           "rewards": [{"term": "alive", "weight": 1.0}], "terminations": [{"term": "time_out", "seconds": 1000}],
           "commands": {"lin_x": [0.4, 0.8]}, "events": {"startup": [], "reset": [], "interval": []}, "success": {"survive": True}, "training": {"preset": "locomotion"}}
    return rl_task.load(raw, files=files)


class Race:
    def __init__(self, files, n, n_test=0, seed=1, backend="auto", train=True, log=print):
        self.env, self.label, self.m = rl_train.setup(make_task(files), files, n, backend, train, seed, log)
        e = self.env
        self.n, self.dev, self.nt = e.n, e.dev, min(n_test, e.n)
        self.course = Course(self.m, self.dev, 0)
        self.body = Body(e, self.course)
        n = self.n
        z = lambda *s: torch.zeros(n, *s, device=self.dev)   # noqa: E731
        self.test = torch.arange(n, device=self.dev) < self.nt
        self.speed, self.phase, self.dphase, self.a_prev = z(), z(), z(), z(29)
        self.steps, self.limit, self.x0, self.ret = z().long(), z().long() + 1000, z(), z()
        self.far, self.push_at = z(), z().long()
        self.spread = 0.7            # the share of the learners that start all along the course (the others: on the flat runway)
        self.log = log
        self.q0 = e.q0.clone()
        self.reset(torch.arange(n, device=self.dev))
        self._look()

    def state(self):
        s = self.env.sim
        q, v = torch.nan_to_num(s.qpos.float()), torch.nan_to_num(s.qvel.float()).clamp(-60, 60)
        quat = F.normalize(q[:, 3:7] + torch.tensor([1e-9, 0, 0, 0], device=self.dev), dim=-1)
        e = self.env
        return S(q[:, 0:3].clone(), quat, tmv(rotmat(quat), v[:, 0:3]), v[:, 3:6].clone(), q[:, e.jq_adr], v[:, e.jv_adr])

    def _look(self):
        self.s = self.state()
        self.L = self.body.look(self.s)
        self.cmd = self.body.command(self.s, self.L, self.speed)

    def reset(self, idx, speed=None):
        k = idx.numel()
        if k == 0:
            return
        U = lambda a, b: a + (b - a) * torch.rand(k, device=self.dev)   # noqa: E731
        t = self.test[idx]
        st = self.course.starts
        x = torch.where(torch.rand(k, device=self.dev) >= self.spread, U(-7.0, 0.2), st[torch.randint(0, len(st), (k,), device=self.dev)])
        x = torch.where(t, U(-0.3, 0.0), x)
        y = torch.where(t, U(-0.05, 0.05), U(-0.12, 0.12))
        yaw = torch.where(t, U(-0.05, 0.05), U(-0.3, 0.3))
        q = self.q0.repeat(k, 1)
        q[:, 0], q[:, 1] = x, y
        q[:, 2] = self.body.stand + 0.01 + self.course.h(x, y)
        q[:, 3], q[:, 4:6], q[:, 6] = torch.cos(yaw / 2), 0.0, torch.sin(yaw / 2)
        e = self.env
        jn = 0.08 * (2 * torch.rand(k, 29, device=self.dev) - 1) * (~t)[:, None]
        q[:, e.jq_adr] += jn
        e.drive.vary(idx)
        if bool(t.any()):
            it = idx[t]
            e.drive.kp[it], e.drive.kd[it], e.drive.peak[it] = e.drive.kp0, e.drive.kd0, e.drive.peak0
        e.drive.reset_rows(idx, q[:, e.jq_adr])
        self.speed[idx] = torch.where(t, torch.full_like(x, 0.6), U(0.4, 0.8))
        qv = torch.zeros(k, self.m.nv, device=self.dev)          # half the learners start on the move
        go = self.speed[idx] * torch.rand(k, device=self.dev) * (torch.rand(k, device=self.dev) < 0.5) * (~t)
        qv[:, 0], qv[:, 1] = go * torch.cos(yaw), go * torch.sin(yaw)
        e.sim.set_rows(idx, q, qv, torch.zeros(k, self.m.nu, device=self.dev))
        self.phase[idx] = torch.where(t, torch.zeros_like(x), torch.where(torch.rand(k, device=self.dev) < 0.5, 0.0, math.pi))
        self.dphase[idx] = 2 * math.pi * DT * torch.where(t, torch.full_like(x, 1.375), U(1.25, 1.5))
        self.a_prev[idx] = 0.0
        self.steps[idx], self.ret[idx] = 0, 0.0
        self.limit[idx] = torch.where(t, 3000, 1000)
        self.x0[idx], self.far[idx] = x, x
        self.push_at[idx] = U(200, 700).long()

    def drive_ctx(self):
        """what the world model is told of each robot's motors: their gains and strength (legs and waist), their delay"""
        d = self.env.drive
        return torch.cat([(d.kp / d.kp0 - 1)[:, :15] * 5, (d.kd / d.kd0 - 1)[:, :15] * 5, (d.peak / d.peak0 - 1)[:, :15] * 5, d.delay.float()[:, None] - 1], -1)

    def observe(self):
        """what the policies read now (sensor noise, except on the test robots), and the critic's view"""
        o = self.body.obs(self.s, self.L, self.cmd, self.a_prev, self.phase)
        return torch.where(self.test[:, None], o, self.body.noise(o)), self.body.critic(o, self.s, self.L)

    def step(self, act, pushes=True):
        """one control step (20 ms). Returns reward, done, timeout, the terms, pushed (rows whose speed was changed by hand)"""
        e = self.env
        a = torch.nan_to_num(act).clamp(-5, 5)
        s0, L0, cmd = self.s, self.L, self.cmd
        e.drive.command(e.default + a * e.act_scale)
        pushed = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
        if pushes:
            pushed = (self.steps == self.push_at) & ~self.test
            if bool(pushed.any()):
                th = 2 * math.pi * torch.rand(self.n, device=self.dev)
                m = (0.1 + 0.3 * torch.rand(self.n, device=self.dev)) * pushed
                e.sim.kick(torch.stack([torch.cos(th) * m, torch.sin(th) * m], -1))
        e.sim.step()
        self.steps += 1
        self.phase = torch.remainder(self.phase + self.dphase, 2 * math.pi)
        a_prev = self.a_prev
        self._look()
        broken = ~torch.isfinite(e.sim.qpos.float()).all(-1) | (self.s.jv.abs().amax(-1) >= 59.9)
        fall = self.body.fallen(self.s, self.L) | broken
        rew, T = self.body.reward(s0, L0, self.s, self.L, a, a_prev, cmd, self.phase, fall.float(), parts=True)
        rew = torch.nan_to_num(rew).clamp(-6, 1)
        self.a_prev = a
        self.ret += rew
        self.far = torch.maximum(self.far, self.s.pos[:, 0])
        there = self.s.pos[:, 0] > FINISH
        over = (there | (self.steps >= self.limit)) & ~fall
        self.there = there & ~fall
        return rew, fall | over, over, T, pushed | broken


# ── learning ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def net(i, sizes, o, act=nn.ELU, norm=False):
    L, d = [], i
    for h in sizes:
        L += [nn.Linear(d, h)] + ([nn.LayerNorm(h)] if norm else []) + [act()]
        d = h
    return nn.Sequential(*L, nn.Linear(d, o))


class Scoreboard:
    """what the test robots (always the current policy, no noise, from the start line) and the learners do"""

    def __init__(self, race):
        self.r = race
        self.tests = collections.deque(maxlen=max(64, race.nt))
        self.learn = collections.deque(maxlen=2000)
        self.sum, self.k = collections.defaultdict(float), 0
        self.steps = 0

    def step(self, rew, done, T):
        r = self.r
        self.steps += r.n
        ln = slice(r.nt, None)
        for k in ("lin", "phase", "slide"):
            self.sum[k] = self.sum[k] + T[k][ln].mean()
        self.sum["rew"] = self.sum["rew"] + rew[ln].mean()
        self.k += 1
        if bool(done.any()):
            i = done.nonzero().flatten()
            for t, x0, far, there, ret, st in zip(r.test[i].tolist(), r.x0[i].tolist(), r.far[i].tolist(), r.there[i].tolist(), r.ret[i].tolist(), r.steps[i].tolist()):
                (self.tests if t else self.learn).append((far, there, ret, st, x0))
            return i
        return None

    def row(self):
        k = max(1, self.k)
        g = {a: float(b) / k for a, b in self.sum.items()}
        self.sum, self.k = collections.defaultdict(float), 0
        ts, ls = list(self.tests), list(self.learn)
        mean = lambda x: sum(x) / len(x) if x else 0.0   # noqa: E731
        fin = 100 * mean([1.0 if t[1] else 0.0 for t in ts])
        dist = mean([max(0.0, min(FINISH, t[0])) for t in ts])
        return {"finish_pct": round(fin, 1), "distance_m": round(dist, 2), "progress_pct": round(100 * dist / FINISH, 1), "tests": len(ts),
                "return": round(mean([x[2] for x in ls]), 2), "episode_s": round(mean([x[3] for x in ls]) * DT, 2),
                "reward": round(g.get("rew", 0) / DT, 3), "speed_match": round(100 * g.get("lin", 0), 1), "gait_match": round(100 * g.get("phase", 0), 1), "slide": round(g.get("slide", 0), 3),
                "env_steps_m": round(self.steps / 1e6, 3)}


class Clip:
    """one test robot, recorded in its own time and sent now and then for the dashboard's 3D view"""

    def __init__(self, race, ctx, method, every=12.0):
        self.r, self.ctx, self.method, self.every, self.last, self.fr, self.i = race, ctx, method, every, 0.0, None, 0

    def step(self, done, minutes):
        r = self.r
        if r.nt == 0:
            return
        if self.fr is None:
            if time.time() - self.last < self.every:
                return
            self.fr, self.i, self.x0 = [], int(torch.randint(0, r.nt, (1,))), None
        if r.env.tick2 % 2 == 0:
            q = r.env.sim.qpos[self.i].float().cpu().tolist()
            self.fr.append([round(x, 3) for x in q[:36]])
        if bool(done[self.i]) or len(self.fr) >= 170:
            if len(self.fr) > 15:
                self.ctx.telemetry("clip", {"method": self.method, "minutes": round(minutes, 2), "fps": 25, "fell": bool(done[self.i]) and not bool(r.there[self.i]), "frames": self.fr})
                self.last = time.time()
            self.fr = None


def ppo_learner(race, cfg):
    b = race.body
    algo = rl_ppo.PPO(torch, race.dev, race.n - race.nt, b.nobs, b.ncrit, 29, horizon=24, lr=1e-3, gamma=0.99, lam=0.95, clip=0.2, epochs=5, minibatches=4,
                      entropy=float(cfg.get("entropy", 0.005)), desired_kl=0.01, schedule="adaptive", hidden=(512, 256, 128), init_std=float(cfg.get("init_std", 0.5)))
    return algo


class PPOLoop:
    name = "ppo"

    def __init__(self, race, cfg):
        self.r, self.a = race, ppo_learner(race, cfg)
        self.o = race.observe()
        self.air = torch.zeros(race.n, 2, device=race.dev)
        # PPO's usual curriculum, as the marketplace trains it: flat ground first, the obstacles once it steps in rhythm
        race.spread = 0.0
        self.seen = [0.0, 0.0]

    def shaped(self, rew, done):
        """what PPO is paid: the common reward, plus the bonus of the marketplace's G1 walk recipe that makes PPO discover
        stepping: how long (up to 0.4 s) it has been on one foot. It jumps as feet touch down and lift off, so it has no
        gradient SuperMimic could use."""
        r = self.r
        down = r.L["clear"][:, :, :6].amin(-1) < 0.0003          # (where MuJoCo's own contact ends)
        same = down == (self.air < 0)                            # air: seconds in the air (+) or on the ground (-)
        t = torch.where(same, self.air.abs(), torch.zeros_like(self.air)) + DT
        t = torch.where(done[:, None], torch.full_like(t, 1e-3), t)
        self.air = torch.where(down, -t, t)
        one = down.sum(-1) == 1
        return rew + 2.0 * DT * t.amin(-1).clamp(max=0.4) * one * ~done

    def actor_state(self):
        return {"net": copy.deepcopy(self.a.ac.actor).cpu().state_dict(), "mean": self.a.on.mean.cpu().clone(), "std": self.a.on.var.sqrt().cpu().clone() + 1e-2}

    def round(self, after):
        r, A = self.r, self.a
        k = r.nt
        for t in range(A.T):
            o, c = self.o
            a = torch.empty(r.n, 29, device=r.dev)
            a[k:] = A.act(o[k:], c[k:], t)
            if k:
                a[:k] = A.act(o[:k], None, deterministic=True)
            rew, done, tout, T, _ = r.step(a)
            c2 = r.body.critic(r.body.obs(r.s, r.L, r.cmd, r.a_prev, r.phase), r.s, r.L)
            A.record(t, self.shaped(rew, done)[k:], done[k:], tout[k:], c2[k:])
            after(rew, done, T)
            self.o = r.observe()
            good = [float(T["lin"][k:].mean()), float(T["phase"][k:].mean())] if t % 6 == 5 else None
            if good:
                self.seen = [0.95 * a_ + 0.05 * b_ for a_, b_ in zip(self.seen, good)]
        if self.seen[0] > 0.6 and self.seen[1] > 0.48:
            r.spread = min(0.7, r.spread + 0.01)
        st = A.update(self.o[1][k:])
        st["spread"] = r.spread
        return {"std": round(st["std"], 3), "kl": round(st["kl"], 4), "value_loss": round(st["vloss"], 4), "lr": round(st["lr"], 6), "obstacle_share": round(st["spread"], 2)}


class WorldModel(nn.Module):
    """state, action, ground and motors in; how the velocities change and what the integration misses out"""

    def __init__(self, nin, width):
        super().__init__()
        self.f = net(nin, (width, width, width), 70, act=nn.SiLU, norm=True)
        with torch.no_grad():
            self.f[-1].weight.mul_(0.05)
            self.f[-1].bias.zero_()
        self.register_buffer("scale", torch.ones(70))


def integrate(s, R, d):
    """the next state from the velocity changes (35) and the small corrections of the poses (35)"""
    dv, dw, dj, cp, cr, cq = d.split((3, 3, 29, 3, 3, 29), -1)
    v0, v1 = mv(R, s.vb), mv(R, s.vb + dv)
    pos = s.pos + DT * 0.5 * (v0 + v1) + mv(R, cp)
    wb, jv = s.wb + dw, s.jv + dj
    quat = F.normalize(qmul(s.quat, qexp(DT * 0.5 * (s.wb + wb) + cr)), dim=-1)
    return S(pos, quat, tmv(rotmat(quat), v1), wb, s.q + DT * 0.5 * (s.jv + jv) + cq, jv)


def differentiate(s, R, n):
    """the inverse: which velocity changes and corrections lead from s to n (for the scales of the errors)"""
    v0, v1 = mv(R, s.vb), mv(rotmat(n.quat), n.vb)
    dv, dw, dj = tmv(R, v1) - s.vb, n.wb - s.wb, n.jv - s.jv
    cp = tmv(R, n.pos - s.pos - DT * 0.5 * (v0 + v1))
    inv = s.quat * torch.tensor([1.0, -1, -1, -1], device=s.quat.device)
    dq = qmul(inv, n.quat)
    cr = 2 * dq[:, 1:] * torch.sign(dq[:, :1]) - DT * 0.5 * (s.wb + n.wb)
    return torch.cat([dv, dw, dj, cp, cr, n.q - s.q - DT * 0.5 * (s.jv + n.jv)], -1)


class Scale:
    """running mean and variance, kept in place (recorded GPU graphs read these very tensors); rows with weight 0 are left out"""

    def __init__(self, n, dev):
        self.mean, self.var, self.count = torch.zeros(n, device=dev), torch.ones(n, device=dev), torch.full((), 1e-4, device=dev)

    def update(self, x, w):
        w = (w * torch.isfinite(x).all(-1)).unsqueeze(-1)
        x = torch.nan_to_num(x) * w
        c = w.sum().clamp(min=1)
        m = x.sum(0) / c
        v = (((x - m) * w) ** 2).sum(0) / c
        d, tot = m - self.mean, self.count + c
        self.var.copy_((self.var * self.count + v * c + d * d * self.count * c / tot) / tot)
        self.mean.add_(d * c / tot)
        self.count.copy_(tot)

    def __call__(self, x):
        return ((x - self.mean) / (self.var.sqrt() + 1e-2)).clamp(-5.0, 5.0)


def recorded(fn, warm=3):
    """fn as one recorded CUDA graph: thousands of small operations started at once instead of one by one from Python"""
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = fn()

    def play():
        g.replay()
        return out
    return play


class SuperMimicLoop:
    name = "supermimic"
    NS = 3 + 4 + 3 + 3 + 29 + 29

    def __init__(self, race, cfg):
        r = self.r = race
        dev, b = r.dev, r.body
        self.c = cfg
        self.cuda = dev.type == "cuda"
        self.actor = net(b.nobs, (512, 256, 128), 29).to(dev)
        with torch.no_grad():
            self.actor[-1].weight.mul_(0.01)
            self.actor[-1].bias.zero_()
        self.critic = net(b.ncrit, (256, 256, 128), 1).to(dev)
        self.wm = WorldModel(b.nwm, cfg["wm_width"]).to(dev)
        self.lr = {k: torch.tensor(float(cfg[k]), device=dev) for k in ("lr", "wm_lr")}
        A = lambda ps, lr: torch.optim.Adam(list(ps), lr=lr, betas=(0.9, 0.95), capturable=self.cuda, fused=self.cuda)   # noqa: E731
        self.oa, self.oc, self.ow = A(self.actor.parameters(), self.lr["lr"]), A(self.critic.parameters(), self.lr["lr"]), A(self.wm.f.parameters(), self.lr["wm_lr"])
        self.on, self.cn, self.wn, self.dn = Scale(b.nobs, dev), Scale(b.ncrit, dev), Scale(b.nwm, dev), Scale(70, dev)
        k = r.n - r.nt
        self.k, self.cap = k, cfg["buffer_steps"]
        # what is kept of every learner's step: state, action, the action before, the motors, the command and clock, flags
        self.B = torch.zeros(self.cap, k, self.NS + 29 + 29 + 46 + 3 + 2, device=dev)
        self.head, self.size, self.it = 0, 0, 0
        self.old, self.have = torch.zeros((), device=dev), torch.ones((), device=dev)          # the oldest row, how many rows
        self.sig = torch.exp(torch.linspace(math.log(cfg["noise"][0]), math.log(cfg["noise"][1]), k, device=dev))[torch.randperm(k, device=dev), None]
        self.amp = dict(device_type=dev.type, dtype=torch.bfloat16, enabled=self.cuda, cache_enabled=False)
        self.stats, self.ms, self.play = {}, collections.defaultdict(float), {}
        self.o = r.observe()

    def actor_state(self):
        return {"net": copy.deepcopy(self.actor).cpu().state_dict(), "mean": self.on.mean.cpu().clone(), "std": self.on.var.sqrt().cpu().clone() + 1e-2}

    def pi(self, o):
        with torch.autocast(**self.amp):
            return self.actor(self.on(o)).float()

    def V(self, c):
        with torch.autocast(**self.amp):
            return self.critic(self.cn(c)).squeeze(-1).float()

    def dyn(self, s, L, a, ap, ctx):
        with torch.autocast(**self.amp):
            d = self.wm.f(self.wn(self.r.body.wm_in(s, L, a, ap, ctx))).float()
        return integrate(s, L["R"], d * self.dscale())

    def dscale(self):
        return self.dn.var.sqrt() + 1e-5

    def unpack(self, x):
        p = x.split((3, 4, 3, 3, 29, 29, 29, 29, 46, 3, 2), -1)
        return S(*p[:6]), p[6], p[7], p[8], p[9], p[10]

    # gathering: the policy with noise in MuJoCo
    def gather(self, steps, after):
        r, k = self.r, self.r.nt
        ln = slice(k, None)
        with torch.no_grad():
            for _ in range(steps):
                o, c = self.o
                a = self.pi(o)
                a[k:] += self.sig * torch.randn_like(a[k:])
                a = a.clamp(-5, 5)
                s0, L0, ap, ctx = r.s, r.L, r.a_prev, r.drive_ctx()
                pre = torch.cat([torch.cat(list(s0), -1), a, ap, ctx, torch.stack([r.speed, r.phase, r.dphase], -1)], -1)[ln]
                rew, done, tout, T, bad = r.step(a)
                if self.it < 2000 or self.it % 16 == 0:
                    w = (~(done | bad)).float()
                    w[:k] = 0
                    self.on.update(o, w), self.cn.update(c, w)
                    self.wn.update(r.body.wm_in(s0, L0, a, ap, ctx), w)
                    self.dn.update(differentiate(s0, L0["R"], r.s), w)
                self.B[self.head] = torch.cat([pre, done[ln, None].float(), bad[ln, None].float()], -1)
                self.head = (self.head + 1) % self.cap
                self.size = min(self.cap, self.size + 1)
                after(rew, done, T)
                self.o = r.observe()
            self.old.fill_(self.head if self.size == self.cap else 0)
            self.have.fill_(self.size)

    def rows(self, n, ahead):
        """n random places in the buffer with `ahead` steps after them"""
        dev = self.r.dev
        t = self.old + torch.floor(torch.rand(n, device=dev) * (self.have - ahead))
        return t.long(), torch.randint(0, self.k, (n,), device=dev)

    def fit_model(self, K):
        c, b = self.c, self.r.body
        t, e = self.rows(c["wm_batch"], K)
        seq = self.B[(t[:, None] + torch.arange(K + 1, device=t.device)) % self.cap, e[:, None]]      # (n, K+1, d)
        self.ow.zero_grad(set_to_none=True)
        s, *_ = self.unpack(seq[:, 0])
        alive = torch.ones(c["wm_batch"], device=t.device)
        w = self.dscale()
        loss, one = 0.0, None
        for i in range(K):
            _, a, ap, ctx, _, fl = self.unpack(seq[:, i])
            tgt, *_ = self.unpack(seq[:, i + 1])
            alive = alive * (1 - fl[:, 0]) * (1 - fl[:, 1])
            L = b.look(s)
            s = self.dyn(s, L, a, ap, ctx)
            e_ = torch.cat([(s.vb - tgt.vb) / w[0:3], (s.wb - tgt.wb) / w[3:6], (s.jv - tgt.jv) / w[6:35],
                            (s.pos - tgt.pos) / 0.004, (rotmat(s.quat) - rotmat(tgt.quat)).flatten(1) / 0.01, (s.q - tgt.q) / 0.01], -1)
            l = F.smooth_l1_loss(e_, torch.zeros_like(e_), reduction="none", beta=1.0).mean(-1)
            loss = loss + (l * alive).sum() / alive.sum().clamp(min=1)
            if one is None:
                dj = ((s.jv - tgt.jv) ** 2).detach()
                one = 1 - (dj * alive[:, None]).sum() / ((w[6:35] ** 2) * alive[:, None]).sum().clamp(min=1e-9)
        loss = loss / K
        loss.backward()
        self.guard(self.wm.f, 1.0)
        self.ow.step()
        return {"wm_loss": loss.detach(), "wm_fit": one}

    @staticmethod
    def guard(m, top):
        """gradients that are not numbers become none; the rest are kept to a length"""
        g = [p.grad for p in m.parameters()]
        n = torch.sqrt(sum((x.float() ** 2).sum() for x in g))
        k = torch.nan_to_num(top / (n + 1e-6), nan=0.0, posinf=0.0).clamp(max=1.0) * torch.isfinite(n)
        for x in g:
            x.copy_(torch.nan_to_num(x) * k)
        return n

    def improve(self):
        """the policy, by backpropagation through H imagined steps; then the critic on what was imagined"""
        c, r, b = self.c, self.r, self.r.body
        H, n = c["horizon"], c["batch"]
        t, e = self.rows(n, 1)
        self.oa.zero_grad(set_to_none=True), self.oc.zero_grad(set_to_none=True)
        s, _, ap, ctx, cm, _ = self.unpack(self.B[t % self.cap, e])
        speed, phase, dphase = cm.unbind(-1)
        for p in list(self.wm.f.parameters()) + list(self.critic.parameters()):
            p.requires_grad_(False)
        L = b.look(s)
        cmd = b.command(s, L, speed)
        o = b.obs(s, L, cmd, ap, phase)
        live, ret = torch.ones(n, device=r.dev), 0.0
        C, Rw, D = [b.critic(o, s, L).detach()], [], []
        for i in range(H):
            a = self.pi(b.noise(o)).clamp(-5, 5)
            s1 = self.dyn(s, L, a, ap, ctx)
            phase = torch.remainder(phase + dphase, 2 * math.pi)
            L1 = b.look(s1)
            d = b.fall_soft(s1, L1)
            rw = b.reward(s, L, s1, L1, a, ap, cmd, phase, d)
            ret = ret + (0.99 ** i) * live * rw
            live = live * (1 - d)
            s, L, ap = s1, L1, a
            cmd = b.command(s, L, speed)
            o = b.obs(s, L, cmd, ap, phase)
            cr = b.critic(o, s, L)
            C.append(cr.detach()), Rw.append(rw.detach()), D.append(d.detach())
        ret = ret + (0.99 ** H) * live * self.V(cr)
        loss = -torch.where(torch.isfinite(ret), ret, torch.zeros_like(ret)).mean()
        loss.backward()
        for p in list(self.wm.f.parameters()) + list(self.critic.parameters()):
            p.requires_grad_(True)
        gn = self.guard(self.actor, 1.0)
        for p in self.actor.parameters():
            p.grad.clamp_(-0.1, 0.1)
        self.oa.step()
        # the critic: TD(lambda) over the imagined steps
        C, Rw, D = torch.nan_to_num(torch.stack(C)), torch.nan_to_num(torch.stack(Rw)).clamp(-6, 1), torch.nan_to_num(torch.stack(D), nan=1.0)
        with torch.no_grad():
            v = self.V(C.flatten(0, 1)).view(H + 1, n)
            g, G = v[H], []
            for i in reversed(range(H)):
                g = Rw[i] + 0.99 * (1 - D[i]) * (0.05 * v[i + 1] + 0.95 * g)
                G.insert(0, g)
            G = torch.stack(G).flatten()
        X = C[:H].flatten(0, 1)
        vl = 0.0
        for _ in range(c["critic_updates"]):
            ix = torch.randint(0, H * n, (min(H * n, 8192),), device=r.dev)
            l = F.mse_loss(self.V(X[ix]), G[ix])
            self.oc.zero_grad(set_to_none=True)
            l.backward()
            self.guard(self.critic, 1.0)
            self.oc.step()
            vl = l.detach()
        return {"imagined_return": -loss.detach(), "value_loss": vl, "grad": gn.detach(), "imagined_falls": D.sum(0).mean() * 0 + (1 - live.detach()).mean()}

    def do(self, name, fn):
        t = time.time()
        if not self.cuda:
            self.stats.update(fn())
        else:
            if name not in self.play:
                if name.startswith("fit"):          # (the shorter windows' graph is done with: its memory goes back)
                    for k in [k for k in self.play if k.startswith("fit")]:
                        del self.play[k]
                import gc
                gc.collect()
                torch.cuda.empty_cache()
                self.play[name] = recorded(fn)
                torch.cuda.empty_cache()
            self.stats.update(self.play[name]())
        self.ms[name[:3]] += time.time() - t

    def round(self, after):
        c = self.c
        if self.size < c["warmup"]:
            self.gather(c["warmup"], after)
            for _ in range(c["warmup_fits"]):
                self.do("fit4", lambda: self.fit_model(4))
        self.ms.clear()
        t0 = time.time()
        for _ in range(20):
            t = time.time()
            self.gather(c["env_steps"], after)
            self.ms["sim"] += time.time() - t
            k = max(0.03, 0.5 * (1 + math.cos(math.pi * min(1.0, self.frac))))
            self.lr["lr"].fill_(c["lr"] * k), self.lr["wm_lr"].fill_(c["wm_lr"] * k)
            K = 4 if self.it < 1000 else c["wm_steps"]
            for _ in range(c["wm_updates"]):
                self.do("fit%d" % K, lambda: self.fit_model(K))
            for _ in range(c["pi_updates"]):
                self.do("improve", self.improve)
            self.it += 1
        out = {k: round(float(v), 4) for k, v in self.stats.items()}
        out.update({"ms_" + k: round(1000 * v / 20, 1) for k, v in self.ms.items()}, ms=round(1000 * (time.time() - t0) / 20, 1))
        return out

    frac = 0.0


SM = dict(lr=3e-4, wm_lr=3e-4, wm_width=1024, wm_batch=1024, wm_steps=8, wm_updates=2, pi_updates=1, batch=1024, horizon=24, env_steps=1, buffer_steps=300, warmup=60,
          warmup_fits=300, critic_updates=4, noise=(0.05, 0.35))


class Watts:
    """the graphics card's electricity while it trains (nvidia-smi, every 5 s): average W and Wh; empty where it cannot be read"""

    def __init__(self):
        import threading
        self.t, self.w, self.on, self.t0 = [], [], True, time.time()
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def _run(self):
        import subprocess
        while self.on:
            try:
                o = subprocess.run(["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                self.w.append(float(o.stdout.strip().splitlines()[0]))
                self.t.append(time.time() - self.t0)
            except Exception:      # noqa: BLE001
                if len(self.w) == 0:
                    return
            time.sleep(5)

    def wh(self, minutes=None):
        a = [w for t, w in zip(self.t, self.w) if minutes is None or t <= minutes * 60]
        el = (time.time() - self.t0) / 3600 if minutes is None else minutes / 60
        return round(sum(a) / len(a) * el, 2) if a else None

    def stop(self):
        self.on = False
        return {"mean_w": round(sum(self.w) / len(self.w), 1) if self.w else None, "wh": self.wh(), "samples": len(self.w)}


def train(ctx, files, method, minutes, n=0, seed=1, backend="auto", cfg=None):
    if (cfg or {}).get("profile"):
        for k in cfg["profile"]:
            profile(ctx, files, int(k))
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    cuda = torch.cuda.is_available()
    n = int(n or ((4096 if method == "ppo" else 2048) if cuda else 48))
    nt = 128 if n >= 1024 else max(2, n // 8)
    race = Race(files, n + nt, nt, seed, backend, True, ctx.log)
    race.env.tick2 = 0
    cfg = dict(SM, **(cfg or {}))
    loop = PPOLoop(race, cfg) if method == "ppo" else SuperMimicLoop(race, cfg)
    ctx.log("%s: %d robots learning and %d on test, on %s; %.0f minutes." % (method, race.n - race.nt, race.nt, race.label, minutes))
    ctx.telemetry("course", {"props": race.course.props, "finish": FINISH})
    sb, clip = Scoreboard(race), Clip(race, ctx, method)
    t0, last, said = time.time(), 0.0, 0.0
    left = ctx.time_left() if hasattr(ctx, "time_left") else None
    if left:
        minutes = min(minutes, max(0.5, left / 60 - 4))
    rows, best, best_st, rounds, stopped = [], (-1.0, -1.0), None, 0, "time"
    watts, shots, passed = Watts(), {}, False          # shots: the policy every 10 minutes, and when its test robots first pass 90 %

    def after(rew, done, T):
        race.env.tick2 += 1
        i = sb.step(rew, done, T)
        clip.step(done, (time.time() - t0) / 60)
        if i is not None:
            race.reset(i)
            race._look()

    while True:
        el = (time.time() - t0) / 60
        if el >= minutes:
            break
        msgs = ctx.messages("control") if hasattr(ctx, "messages") else []
        if any(str((m.get("data") or {}).get("control", "")).lower().startswith("finish") for m in msgs if isinstance(m, dict)):
            stopped = "asked"
            break
        loop.frac = el / minutes
        st = loop.round(after)
        rounds += 1
        if time.time() - last > max(3.0, minutes * 60 / 900) or rounds == 1:
            last = time.time()
            row = dict(method=method, seed=seed, gpu_wh=watts.wh(), minutes=round((last - t0) / 60, 3), of_minutes=minutes, updates=rounds if method == "ppo" else loop.it,
                       steps_per_s=round(sb.steps / max(1e-3, last - t0)), **sb.row(), **st)
            if cuda:
                row["vram_gb"] = round((torch.cuda.mem_get_info()[1] - torch.cuda.mem_get_info()[0]) / 2 ** 30, 2)
            rows.append(row)
            ctx.telemetry("race", row)
            ctx.progress(min(98, 100 * el / minutes), "%s · %.1f of %.0f m · %.0f%% finish" % (method, row["distance_m"], FINISH, row["finish_pct"]))
            if len(rows) < 6 or time.time() - said > 45:
                said = time.time()
                ctx.log(json.dumps({k: v for k, v in row.items() if k not in ('method', 'of_minutes', 'tests', 'progress_pct')}))
            key = (row["finish_pct"], row["distance_m"])
            if row["tests"] >= 32 and key >= best:
                best, best_st = key, loop.actor_state()
            if not passed and row["tests"] >= 32 and row["finish_pct"] >= 90:
                passed = True
                shots["pass90"] = dict(loop.actor_state(), minutes=row["minutes"], env_steps_m=row.get("env_steps_m"), gpu_wh=row["gpu_wh"], finish_pct=row["finish_pct"])
            k = int(row["minutes"] // 10) * 10
            if k and "min%d" % k not in shots:
                shots["min%d" % k] = dict(loop.actor_state(), minutes=row["minutes"], env_steps_m=row.get("env_steps_m"), gpu_wh=row["gpu_wh"], finish_pct=row["finish_pct"])
    st = {"format": FORMAT, "method": method, "last": loop.actor_state(), "best": best_st or loop.actor_state(), "best_in_training": best, "minutes": (time.time() - t0) / 60,
          "env_steps_m": sb.steps / 1e6, "updates": rounds if method == "ppo" else loop.it, "device": race.label, "robots": race.n - race.nt, "seed": seed, "stopped": stopped, "snapshots": shots, "gpu_energy": watts.stop(),
          "config": cfg if method != "ppo" else {}}
    if method != "ppo":
        st["world_model"] = {k: v.half().cpu() for k, v in loop.wm.f.state_dict().items()}
    return st, rows


def profile(ctx, files, n):
    """where a control step's time goes (ms), on this worker"""
    race = Race(files, n, 128, 1, "nvidia", True, ctx.log)
    race.env.tick2 = 0
    e, b, out = race.env, race.body, {}

    def clock(name, fn, k=40):
        torch.cuda.synchronize()
        t = time.time()
        for _ in range(k):
            fn()
        torch.cuda.synchronize()
        out[name] = round(1000 * (time.time() - t) / k, 2)
    a = torch.zeros(race.n, 29, device=race.dev)

    def full():
        rew, done, over, T, _ = race.step(a + 0.3 * torch.randn_like(a))
        i = done.nonzero().flatten()
        race.reset(i)
        race._look()
        race.observe()
    clock("whole step", full, 100)
    clock("physics", e.sim.step)
    clock("state", race.state)
    clock("look", lambda: b.look(race.s))
    clock("observe", race.observe)
    clock("reward", lambda: b.reward(race.s, race.L, race.s, race.L, a, a, race.cmd, race.phase, a[:, 0], parts=True))
    clock("reset 40", lambda: race.reset(torch.arange(200, 240, device=race.dev)))
    try:
        import warp as wp
        d = e.sim.d
        out["contacts"] = int(d.nacon.numpy()[0]) if hasattr(d, "nacon") else None
        out["constraints max"] = int(d.nefc.numpy().max())
        out["iterations"] = [int(e.sim.mjm.opt.iterations), int(e.sim.mjm.opt.ls_iterations)]
        wp.synchronize()
    except Exception as x:      # noqa: BLE001
        out["note"] = str(x)
    ctx.log("PROFILE %d robots: %s" % (n, json.dumps(out)))


class Policy:
    def __init__(self, a, nobs, dev):
        self.f = net(nobs, (512, 256, 128), 29).to(dev)
        self.f.load_state_dict(a["net"])
        self.m, self.s = a["mean"].to(dev), a["std"].to(dev)

    def __call__(self, o):
        with torch.no_grad():
            return self.f(((o - self.m) / self.s).clamp(-5, 5)).clamp(-5, 5)


def race_test(ctx, files, states, attempts=512, backend="auto", seed=1000, log=print):
    """the exam: every policy walks the course from the start line, `attempts` times on held-out seeds, with sensor noise,
    motors that differ from robot to robot and one shove; and once more clean, recorded for the replay"""
    out = {}
    cuda = torch.cuda.is_available()
    n = attempts if cuda else min(attempts, 32)
    for name, actor in states.items():
        torch.manual_seed(seed)
        race = Race(files, n, n, seed, backend, True, log)
        race.env.tick2 = 0
        # (test robots start at the line; here their sensors are noisy, their motors vary and they are shoved, like the learners)
        allr = torch.arange(n, device=race.dev)
        race.env.drive.vary(allr)
        clean = 1                                # robot 0: no noise, no shove (the replay)
        race.env.drive.kp[0], race.env.drive.kd[0], race.env.drive.peak[0] = race.env.drive.kp0, race.env.drive.kd0, race.env.drive.peak0
        pi = Policy(actor, race.body.nobs, race.dev)
        going = torch.ones(n, dtype=torch.bool, device=race.dev)
        res = {}
        z = lambda: torch.zeros(n, device=race.dev)   # noqa: E731
        err, power, dist, slide, smooth, cnt = z(), z(), z(), z(), z(), z()
        # the shove comes by place, not by time: attempt i is pushed at the same spot, as hard and the same way, whatever the policy
        g_ = torch.Generator().manual_seed(seed + 7)
        spot, way, hard = [torch.rand(n, generator=g_).to(race.dev) for _ in range(3)]
        spot, way, hard = 1.5 + 21.0 * spot, 2 * math.pi * way, 0.1 + 0.3 * hard
        shoved = torch.zeros(n, dtype=torch.bool, device=race.dev)
        shoved[:clean] = True
        frames, down_at = [], -1000
        race.test[:] = False
        race.test[:clean] = True
        race.limit[:] = 3000
        for t in range(3000):
            o, _ = race.observe()
            ap = race.a_prev
            a = pi(o)
            now = ~shoved & going & (race.s.pos[:, 0] >= spot)
            if bool(now.any()):
                race.env.sim.kick(torch.stack([torch.cos(way), torch.sin(way)], -1) * (hard * now)[:, None])
                shoved |= now
            rew, done, over, T, _ = race.step(a, pushes=False)
            g = going.float()
            v = mv(race.L["R"], race.s.vb)
            err += (v[:, 0] - race.speed).abs() * g
            power += (race.env.sim.tq.float()[:, :29] * race.s.jv).clamp(min=0).sum(-1) * g
            dist += v[:, 0].clamp(min=0) * DT * g
            slide += T["slide"] * g
            smooth += T["rate"] * g
            cnt += g
            if t % 2 == 0 and (bool(going[0]) or t < down_at + 60):          # (and 1.2 s more after a fall: down to the ground)
                frames.append([round(x, 3) for x in race.env.sim.qpos[0].float().cpu().tolist()[:36]])
            fin = done & going
            if bool(fin.any()):
                for i in fin.nonzero().flatten().tolist():
                    res[i] = (float(race.far[i]), bool(race.there[i]), t + 1)
                    if i == 0 and not res[0][1]:
                        down_at = t
                going &= ~fin
            if not bool(going.any()) and t >= down_at + 60:
                break
            if t % 100 == 0:
                ctx.progress(min(98, t / 30), "test of %s: %d of %d still going" % (name, int(going.sum()), n))
        for i in going.nonzero().flatten().tolist():
            res[i] = (float(race.far[i]), False, 3000)
        far, ok, tm = [r[0] for r in res.values()], [r[1] for r in res.values()], [r[2] * DT for r in res.values()]
        obstacles = []
        for p in race.course.props:
            came = [f for f in far if f >= p["from"] - 0.35]
            past = [f for f in came if f >= min(FINISH, p["to"] + 0.35)]
            obstacles.append({"title": p["title"], "reached": len(came), "passed": len(past), "pass_pct": round(100 * len(past) / len(came), 1) if came else None,
                              "overall_pct": round(100 * len(past) / len(far), 1)})
        done_t = [t for t, k in zip(tm, ok) if k]
        C = cnt.clamp(min=1)
        s = {"attempts": len(far), "finish_pct": round(100 * sum(ok) / len(ok), 1), "distance_m": round(sum(max(0.0, min(f, FINISH)) for f in far) / len(far), 2),
             "finish_time_s": round(sum(done_t) / len(done_t), 1) if done_t else None, "speed_error_mps": round(float((err / C).mean()), 3),
             "power_w": round(float((power / C).mean()), 1), "energy_j_per_m": round(float(power.sum() * DT / dist.sum().clamp(min=0.1)), 1),
             "slide_mps": round(float((slide / C).mean()), 3), "jerkiness": round(float((smooth / C).mean()), 3), "obstacles": obstacles, "falls_at": [round(f, 2) for f, k in zip(far, ok) if not k]}
        out[name] = {"scores": s, "replay": {"fps": 25, "finished": res[0][1], "distance_m": round(res[0][0], 2), "frames": frames}}
        log("%s: %.1f%% finish, %.1f m on average." % (name, s["finish_pct"], s["distance_m"]))
        course = race.course.props
        del race, pi
        import gc
        gc.collect()
        if cuda:
            torch.cuda.empty_cache()
    return out, course
