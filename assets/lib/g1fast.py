"""FastSAC on the G1 course (paper/plan3.md, plan5.md): model-free like PPO, but it learns from what it has already seen.

After Seo et al., "Learning Sim-to-Real Humanoid Locomotion in 15 Minutes" (arXiv 2512.01996) and the settings its authors
published; written again here for this course. Kept from them: many robots, large batches from a replay buffer, several
updates per step, two distributional critics (C51) with layer normalization whose average is used, learned temperature,
a low discount, AdamW. Kept equal to the other methods here: robot, course, observations, the critic's view, the actor's
network (512, 256, 128), the common reward, the test robots. Like PPO it gets the flat start and the single-support bonus.
Different from the authors: no mirrored copies of the data, and actions without a tanh bound (they report that this works too).

install(G) puts it into a freshly loaded g1race in the place of the SuperMimic loop: G.train(..., "fastsac", ...)"""
import collections
import copy
import math
import time
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

FS = dict(lr=3e-4, alpha_lr=3e-4, alpha0=0.001, target_entropy=0.0, gamma=0.97, tau=0.125, batch=8192, updates=8, policy_every=4, buffer_steps=400, warmup=10,
          atoms=101, v=10.0, width=768, init_std=0.5, std_max=1.0, weight_decay=0.001, curriculum=1, bonus=1.0)


def install(G):
    class Loop:
        name = "fastsac"

        def __init__(self, race, cfg):
            r = self.r = race
            dev, b, c = r.dev, r.body, cfg
            self.c, self.cuda = c, dev.type == "cuda"
            self.k = r.n - r.nt
            self.actor = G.net(b.nobs, (512, 256, 128), 29).to(dev)
            self.spread_ = nn.Linear(128, 29).to(dev)                    # how much it explores, per joint, from the same trunk
            self.lo, self.hi = -5.0, math.log(c["std_max"])
            with torch.no_grad():
                self.actor[-1].weight.mul_(0.01)
                self.actor[-1].bias.zero_()
                self.spread_.weight.mul_(0.01)
                self.spread_.bias.fill_(math.atanh(2 * (math.log(c["init_std"]) - self.lo) / (self.hi - self.lo) - 1))
            nc = b.ncrit + 2                                               # the critic's view, and how long each foot has been up or down (the bonus reads it)
            w = int(c["width"])
            self.q = nn.ModuleList([G.net(nc + 29, (w, w // 2, w // 4), int(c["atoms"]), act=nn.SiLU, norm=True) for _ in range(2)]).to(dev)
            self.qt = copy.deepcopy(self.q)
            for p in self.qt.parameters():
                p.requires_grad_(False)
            self.la = torch.tensor(math.log(c["alpha0"]), device=dev, requires_grad=True)
            A = lambda ps, lr, wd: torch.optim.AdamW(list(ps), lr=torch.tensor(float(lr), device=dev), betas=(0.9, 0.95), weight_decay=wd, capturable=self.cuda, fused=self.cuda)   # noqa: E731
            self.pa = list(self.actor.parameters()) + list(self.spread_.parameters())
            self.oa, self.oq, self.ol = A(self.pa, c["lr"], c["weight_decay"]), A(self.q.parameters(), c["lr"], c["weight_decay"]), A([self.la], c["alpha_lr"], 0.0)
            self.on, self.cn = G.Scale(b.nobs, dev), G.Scale(nc, dev)
            self.z = torch.linspace(-c["v"], c["v"], int(c["atoms"]), device=dev)
            self.dz = 2 * c["v"] / (int(c["atoms"]) - 1)
            self.cap = int(c["buffer_steps"])
            f = torch.float16 if self.cuda else torch.float32
            self.sizes = (b.nobs, nc, 29, b.nobs, nc, 2)
            self.B = torch.zeros(self.cap, self.k, sum(self.sizes), device=dev, dtype=f)          # seen, critic's view, action, the same after the step, reward, fell
            self.head = self.size = self.it = 0
            self.have = torch.ones((), device=dev)
            self.amp = dict(device_type=dev.type, dtype=torch.bfloat16, enabled=self.cuda, cache_enabled=False)
            self.air = torch.zeros(r.n, 2, device=dev)
            if c["curriculum"]:
                r.spread = 0.0
            self.seen, self.stats, self.ms, self.play = [0.0, 0.0], {}, collections.defaultdict(float), None
            self.o = r.observe()
            self.wm = types.SimpleNamespace(f=nn.Identity())               # (no world model: nothing to save)

        frac = 0.0

        def actor_state(self):
            return {"net": copy.deepcopy(self.actor).cpu().state_dict(), "mean": self.on.mean.cpu().clone(), "std": self.on.var.sqrt().cpu().clone() + 1e-2}

        def pi(self, o):
            """mean action and the log of its spread"""
            with torch.autocast(**self.amp):
                h = self.actor[:-1](self.on(o))
                m, s = self.actor[-1](h), self.spread_(h)
            return m.float(), self.lo + 0.5 * (self.hi - self.lo) * (torch.tanh(s.float()) + 1)

        def draw(self, o):
            m, ls = self.pi(o)
            e = torch.randn_like(m)
            return m + e * ls.exp(), (-0.5 * e * e - ls - 0.5 * math.log(2 * math.pi)).sum(-1), m

        def dist(self, q, c, a):
            """the two critics' logits over the atoms: (2, n, atoms)"""
            with torch.autocast(**self.amp):
                x = torch.cat([self.cn(c), a.clamp(-5, 5)], -1)
                y = torch.stack([f(x) for f in q])
            return y.float()

        def bonus(self, done):
            """PPO's single-support bonus (g1race.PPOLoop.shaped)"""
            down = self.r.L["clear"][:, :, :6].amin(-1) < 0.0003
            t = torch.where(down == (self.air < 0), self.air.abs(), torch.zeros_like(self.air)) + G.DT
            t = torch.where(done[:, None], torch.full_like(t, 1e-3), t)
            self.air = torch.where(down, -t, t)
            return self.c["bonus"] * 2.0 * G.DT * t.amin(-1).clamp(max=0.4) * (down.sum(-1) == 1) * ~done

        def gather(self, after):
            r, k = self.r, self.r.nt
            with torch.no_grad():
                o, c = self.o
                c = torch.cat([c, self.air], -1)
                a, _, m = self.draw(o)
                a = torch.cat([m[:k], a[k:]]).clamp(-5, 5)                  # the test robots do not explore
                rew, done, tout, T, bad = r.step(a)
                rew = rew + self.bonus(done)
                o2 = r.body.noise(r.body.obs(r.s, r.L, r.cmd, r.a_prev, r.phase))
                c2 = torch.cat([r.body.critic(r.body.obs(r.s, r.L, r.cmd, r.a_prev, r.phase), r.s, r.L), self.air], -1)
                row = torch.cat([o, c, a, o2, c2, rew[:, None], (done & ~tout)[:, None].float()], -1)[k:]
                self.B[self.head].copy_(torch.nan_to_num(row).clamp(-100, 100))
                self.head = (self.head + 1) % self.cap
                self.size = min(self.cap, self.size + 1)
                self.have.fill_(self.size)
                if self.it < 2000 or self.it % 16 == 0:
                    w = (~(done | bad)).float()
                    w[:k] = 0
                    self.on.update(o, w), self.cn.update(c, w)
                if self.c["curriculum"] and self.it % 6 == 5:
                    self.seen = [0.95 * x + 0.05 * float(T[n][k:].mean()) for x, n in zip(self.seen, ("lin", "phase"))]
                after(rew, done, T)
                self.o = r.observe()

        def update(self):
            """all the learning of one control step (recorded once as a GPU graph, then replayed: every value that changes is a tensor)"""
            c, n, dev = self.c, int(self.c["batch"]), self.r.dev
            out = {}
            for u in range(int(c["updates"])):
                t = torch.floor(torch.rand(n, device=dev) * self.have).long()
                e = torch.randint(0, self.k, (n,), device=dev)
                o, cr, a, o2, c2, rd = self.B[t, e].float().split(self.sizes, -1)
                with torch.no_grad():
                    a2, lp2, _ = self.draw(o2)
                    p = torch.softmax(self.dist(self.qt, c2, a2), -1).mean(0)           # the average of the two, not the lower
                    al = self.la.exp()
                    g = (rd[:, :1] + c["gamma"] * (1 - rd[:, 1:]) * (self.z[None] - al * lp2[:, None])).clamp(-c["v"], c["v"])
                    x = ((g + c["v"]) / self.dz).clamp(0, len(self.z) - 1)
                    l = x.floor()
                    h = (l + 1).clamp(max=len(self.z) - 1)
                    fh = x - l
                    tgt = torch.zeros_like(p).scatter_add_(1, l.long(), p * (1 - fh)).scatter_add_(1, h.long(), p * fh)
                self.oq.zero_grad(set_to_none=True)
                ql = -(tgt[None] * torch.log_softmax(self.dist(self.q, cr, a), -1)).sum(-1).mean(-1).sum()
                ql.backward()
                G.SuperMimicLoop_guard(self.q, 100.0)
                self.oq.step()
                self.ol.zero_grad(set_to_none=True)
                (-self.la.exp() * (lp2 + c["target_entropy"]).mean()).backward()
                self.ol.step()
                if u % int(c["policy_every"]) == int(c["policy_every"]) - 1:
                    for p_ in self.q.parameters():
                        p_.requires_grad_(False)
                    self.oa.zero_grad(set_to_none=True)
                    an, lp, _ = self.draw(o)
                    qv = (torch.softmax(self.dist(self.q, cr, an), -1) * self.z).sum(-1).mean(0)
                    (self.la.exp().detach() * lp - qv).mean().backward()
                    G.SuperMimicLoop_guard(nn.ModuleList([self.actor, self.spread_]), 100.0)
                    self.oa.step()
                    for p_ in self.q.parameters():
                        p_.requires_grad_(True)
                    out.update(value=qv.detach().mean(), entropy=-lp.detach().mean())
                with torch.no_grad():
                    torch._foreach_lerp_(list(self.qt.parameters()), list(self.q.parameters()), float(c["tau"]))
            out.update(value_loss=ql.detach() / 2, alpha=self.la.detach().exp())
            return out

        def round(self, after):
            c, r = self.c, self.r
            self.ms.clear()
            t0 = time.time()
            for _ in range(20):
                t = time.time()
                self.gather(after)
                self.ms["sim"] += time.time() - t
                self.it += 1
                if self.size >= c["warmup"]:
                    t = time.time()
                    if not self.cuda:
                        self.stats = self.update()
                    else:
                        if self.play is None:
                            self.play = G.recorded(self.update)
                            torch.cuda.empty_cache()
                        self.stats = self.play()
                    self.ms["learn"] += time.time() - t
            if c["curriculum"] and self.seen[0] > 0.6 and self.seen[1] > 0.48:
                r.spread = min(0.7, r.spread + 0.01)
            out = {k: round(float(v), 4) for k, v in self.stats.items()}
            out["alpha"] = float(self.stats["alpha"]) if self.stats else None
            out.update({"ms_" + k: round(1000 * v / 20, 1) for k, v in self.ms.items()}, ms=round(1000 * (time.time() - t0) / 20, 1), obstacle_share=round(r.spread, 2))
            return out

    G.SuperMimicLoop_guard = G.SuperMimicLoop.guard
    G.SuperMimicLoop, G.SM = Loop, dict(FS)
    return Loop
