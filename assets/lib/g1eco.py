"""Compensated SuperMimic (paper/plan3.md): the motors' power becomes part of the reward. Everything else is g1race's own training, unchanged.

cost   power = sum over the joints of max(torque x speed, 0) + kappa x copper loss: the same formula as the energy test, here from the state and
       the action, so the learned model can pass its gradient back to the policy
price  share x 4.75 / POWER0 reward per second and watt: at the power SuperMimic uses today (POWER0) the cost is that share of the largest positive reward
when   0 until 95 % of the test robots finish; then up to the full price in 10 minutes, waiting below 95 % and going down below 90 %
kept   the best policy among those trained at the full price (a policy from before would win on finishes alone)"""
import time
import torch

TOP = 1.5 + 0.75 + 0.5 + 2.0          # the largest positive reward per second: speed, turning, staying up, gait
POWER0 = 520.0                        # W, SuperMimic at the speed asked in training


def power(b, s0, s, a, kappa=1.0):
    """watts of the motors over a control step from s0 to s with action a, at the step's middle"""
    d = b._drive
    q, v = 0.5 * (s0.q + s.q), 0.5 * (s0.jv + s.jv)
    tau = (b.kp0 * (b.default + a * b.act_scale - q) - b.kd0 * v).clamp(-b.peak0, b.peak0)
    return (tau * v).clamp(min=0).sum(-1) + kappa * (tau * tau * d).sum(-1)


def copper(d, dev):
    """W per N2m2 of each joint, from the motor's torque-speed envelope (as in g1stress.loss_of)"""
    f = lambda v: (v if v.dim() == 1 else v[0]).float().to(dev)   # noqa: E731
    return ((f(d.w0) - f(d.wk)) / f(d.peak0).clamp(min=1e-3))[:29]


class Price:
    def __init__(self, share, ramp=10.0):
        self.share, self.ramp, self.level, self.t, self.full, self.t0 = share, ramp, 0.0, None, None, time.time()
        self.now = torch.zeros(())
        self.best, self.best_st, self.loop, self.watts, self.n = (-1.0, -1.0), None, None, 0.0, 0

    def update(self, row):
        now = time.time()
        dt, self.t = 0.0 if self.t is None else (now - self.t) / 60, now
        if row["tests"] >= 32:
            if row["finish_pct"] >= 95:
                self.level = min(1.0, self.level + dt / self.ramp)
            elif row["finish_pct"] < 90:
                self.level = max(0.0, self.level - dt / self.ramp)
        self.now.fill_(self.level * self.share)
        if self.level >= 1 and self.full is None:
            self.full = round((now - self.t0) / 60, 2)          # minutes since the training was set up
        row["price"], row["watts"] = round(float(self.now), 4), round(float(self.watts) / max(1, self.n), 1)
        self.watts, self.n = 0.0, 0
        key = (row["finish_pct"], row["distance_m"])
        if self.level >= 1 and row["tests"] >= 32 and key >= self.best and self.loop is not None:
            self.best, self.best_st = key, self.loop.actor_state()
        return row


def install(G, share, kappa=1.0):
    """puts the price into a freshly loaded g1race; returns the price, to follow it"""
    P = Price(float(share))
    reward, row, init = G.Body.reward, G.Scoreboard.row, G.SuperMimicLoop.__init__

    def setup(self, race, cfg):
        race.body._drive = copper(race.env.drive, race.dev)
        P.now = torch.zeros((), device=race.dev)          # the price as a value on the GPU: the training step is recorded once and replayed, so a Python number would stay what it was then (0)
        init(self, race, cfg)
        P.loop, P.nt = self, race.nt

    def priced(self, s0, L0, s, L, a, a_prev, cmd, phase, fall, parts=False):
        r = reward(self, s0, L0, s, L, a, a_prev, cmd, phase, fall, parts)
        if not hasattr(self, "_drive"):
            return r
        w = power(self, s0, s, a, kappa)
        if parts:
            P.watts, P.n = P.watts + w.detach()[:P.nt].mean(), P.n + 1          # the test robots, which walk without exploring
        c = P.now * G.DT * TOP / POWER0 * w.clamp(max=20 * POWER0)
        return (r[0] - c, r[1]) if parts else r - c

    G.SuperMimicLoop.__init__, G.Body.reward, G.Scoreboard.row = setup, priced, lambda self: P.update(row(self))
    return P


def finish(P, st):
    """the policy file: `best` is the best at the full price; without one, the last policy, and it says so"""
    st["eco"] = {"share": P.share, "power0": POWER0, "full_at_min": P.full, "level_at_end": round(P.level, 3), "best_at_full_price": list(P.best) if P.best_st else None}
    st["best_any_price"] = st["best"]
    st["best"] = P.best_st or st["last"]
    return st
