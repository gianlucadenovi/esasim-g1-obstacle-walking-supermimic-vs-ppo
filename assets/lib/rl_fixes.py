"""Robot Lab · fixes to what training measures and reports (2026-12-03). The workbench loads this module at start-up, as
it loads rl_terms_manip, rl_actions and rl_devices, and it patches the library in place:

1. Success means doing the task, not only lasting. A walking scenario (commands and a track_lin_vel_xy reward) whose
   success is {"survive": true} used to count every attempt that did not fall as a success, so a robot standing still
   or drifting scored 100%. Now the attempt must also have followed its commands for a share of its moving time:
   success.follow_share (default 0.75 for such scenarios; 0 turns it off). Following: the base's speed within
   0.2 m/s + 25% of the command, its turning rate within 0.3 rad/s + 25% of the command; the half second after each new
   command, and the first half second, do not count. The success rate drives the curricula (the walk's speed ramp), so
   they now move on when the robot follows, not when it survives.

2. Gait figures for robots with more than two feet. "Steps a second" counted the landings of all the feet together, and
   the verdict (a walk takes 1.2 to 3) was a biped's: a Go2 trotting at 2.5 strides a second per foot read as "10 steps a
   second: the feet tap or shuffle", and the training score was halved for it. For three or more feet it is now the
   landings of one foot a second (its stride rate), judged against a quadruped's range (0.6 to 4). Figures that are not
   numbers (a robot whose physics broke) are left out instead of spoiling the row.

3. Motor figures leave out robots whose physics broke. A robot whose simulation blew up (speeds of hundreds of rad/s or
   not a number, until it is reset) pinned its motors at the actuators' force range (150% of peak torque) and made the
   peak torque, power and energy of the whole training read as that. Those robots are left out of the motor figures; the
   share of robot-steps they were is reported as broken_pct, so physics trouble shows instead of hiding.

4. Test drive: the fall height. The drive took a fallen robot's height from a condition called pelvis_low (a humanoid's)
   and used 0.45 m otherwise, above a Go2's standing height (0.27 m): with a getting-up policy it would have taken every
   Go2 for fallen. It now uses the scenario's own fall condition (base_low_on_ground or body_low) when there is no
   pelvis_low.
"""
import math

import rl_drive
import rl_env
import rl_train

E = rl_env.RobotEnv
GRACE_S = 0.5            # seconds after a new command (and after the start) that do not count against following


# ── 1. success: following the commands ────────────────────────────────────────────────────────────────────────────
def _tracks(task):
    return bool(task.get("commands")) and any(r.get("term") == "track_lin_vel_xy" for r in task.get("rewards") or [])


_init0, _reset0, _step0 = E.__init__, E.reset, E.step


def _init(self, task, sim, mjm, *a, **k):
    _init0(self, task, sim, mjm, *a, **k)
    import torch
    suc = task.get("success") or {}
    share = 0.0
    if _tracks(task) and suc.get("survive") and not suc.get("condition"):
        share = float(suc.get("follow_share", 0.75) or 0.0)
    self.follow_share = share
    z = lambda: torch.zeros(self.n, device=self.dev)   # noqa: E731
    self.follow_ok, self.follow_n = z(), z()
    self.follow_grace = torch.zeros(self.n, dtype=torch.long, device=self.dev)
    self.follow_last = self.cmd.clone()
    self.follow_g = max(1, int(round(GRACE_S / self.ctrl_dt)))
    if share > 0:
        self.log("Success: lasting the attempt and following the commands at least %.0f%% of the time." % (100 * share))


def _following(self):
    import torch
    v = torch.nan_to_num(self.base_lin_vel_local())
    w = torch.nan_to_num(self.base_ang_vel_local()[:, 2])
    c = self.cmd
    e_lin = (c[:, :2] - v[:, :2]).norm(dim=-1)
    e_ang = (c[:, 2] - w).abs()
    return (e_lin < 0.2 + 0.25 * c[:, :2].norm(dim=-1)) & (e_ang < 0.3 + 0.25 * c[:, 2].abs())


def _reset(self, idx):
    _reset0(self, idx)
    if getattr(self, "follow_share", 0) > 0 and idx.numel():
        self.follow_ok[idx] = 0.0
        self.follow_n[idx] = 0.0
        self.follow_grace[idx] = self.follow_g
        self.follow_last[idx] = self.cmd[idx]


def _step(self, action):
    out = _step0(self, action)
    if getattr(self, "follow_share", 0) <= 0:
        return out
    import torch
    rew, done, info = out
    c = self.cmd
    new = ((c[:, :2] - self.follow_last[:, :2]).abs().amax(-1) > 1e-6) | ((c[:, 2] - self.follow_last[:, 2]).abs() > 0.3)
    self.follow_last = c.clone()
    self.follow_grace = torch.where(new, torch.full_like(self.follow_grace, self.follow_g), (self.follow_grace - 1).clamp(min=0))
    count = (self.follow_grace == 0) & ~info["failed"]
    self.follow_ok += (_following(self) & count).float()
    self.follow_n += count.float()
    share = self.follow_ok / self.follow_n.clamp(min=1.0)
    info["success"] = info["success"] & ((share >= self.follow_share) | (self.follow_n < 1))
    info["follow"] = share
    return rew, done, info


E.__init__, E.reset, E.step = _init, _reset, _step


# ── 2. gait figures per foot for robots with more than two feet ───────────────────────────────────────────────────
def verdict(g):
    """(walks, problems) from Gait.take(): None when there is too little to say. g["feet"] > 2: steps_per_s is per foot"""
    if not g or g.get("steps_per_s") is None:
        return None
    probs = []
    sps = g["steps_per_s"]
    if (g.get("feet") or 2) > 2:
        if sps > 4.0:
            probs.append("each foot steps %.1f times a second: the feet tap or shuffle (a trot takes 1 to 3.5)" % sps)
        elif sps < 0.6:
            probs.append("each foot steps %.1f times a second: it hardly steps" % sps)
    else:
        if sps > 3.5:
            probs.append("%.1f steps a second: the feet tap or shuffle (a walk takes 1.2 to 3)" % sps)
        elif sps < 0.8:
            probs.append("%.1f steps a second: it hardly steps" % sps)
    alt = g.get("alternate_pct")
    if alt is not None and alt < 80:
        probs.append("the feet take turns in only %.0f%% of steps: one foot leads, the other follows" % alt)
    sl = g.get("slip_cm_s")
    if sl is not None and sl > 10:
        probs.append("the feet slide %.0f cm/s while they are down" % sl)
    if g.get("lift_cm") is not None and g.get("steps") and g["lift_cm"] < 3:
        probs.append("the feet rise only %.1f cm" % g["lift_cm"])
    return (not probs, probs)


def _fin(x):
    return x if (x is not None and math.isfinite(x)) else None


def _take(self):
    nf = max(1, len(self.b))
    lift, tm, k, alt, same, slip, contact, moving = (float(x) for x in (self.lift, self.time, self.k, self.alt, self.same, self.slip, self.contact, self.moving))
    if not (k > 0 and math.isfinite(k)):
        out = {"lift_cm": 0.0, "step_s": 0.0, "steps": 0}
    else:
        out = {"lift_cm": _fin(round(100.0 * lift / k, 1) if math.isfinite(lift) else None), "step_s": _fin(round(tm / k, 3) if math.isfinite(tm) else None), "steps": int(k)}
    out["feet"] = nf
    if math.isfinite(moving) and moving > 1.0 and math.isfinite(k):
        out["steps_per_s"] = round(k / moving / (nf if nf > 2 else 1), 2)
    if alt + same > 0:
        out["alternate_pct"] = round(100.0 * alt / (alt + same), 1)
    if math.isfinite(contact) and contact > 0.5 and math.isfinite(slip):
        out["slip_cm_s"] = round(100.0 * slip / contact, 1)
    v = verdict(out)
    if v is not None:
        out["walks"], out["problems"] = v
        self.last = out
    self._zero()
    return out


_gstep0 = rl_train.Gait.step


def _gstep(self, done):
    _gstep0(self, done)
    # a robot whose physics broke: its sums would be NaN for the rest of the row (and its feet's state for good)
    import torch
    for name in ("lift", "time", "slip", "contact"):
        val = getattr(self, name)
        if not bool(torch.isfinite(val)):
            setattr(self, name, torch.nan_to_num(val, nan=0.0, posinf=0.0, neginf=0.0))
    self.top = torch.nan_to_num(self.top, nan=0.0, posinf=0.0, neginf=0.0)
    if self.lastpos is not None:
        self.lastpos = torch.nan_to_num(self.lastpos, nan=0.0, posinf=0.0, neginf=0.0)


rl_train.verdict = verdict
rl_train.Gait.take = _take
rl_train.Gait.step = _gstep


# ── 3. motor figures without the robots whose physics broke ───────────────────────────────────────────────────────
BROKEN_SPEED = 50.0       # rad/s or m/s: faster than any joint or base of these robots moves


def _motor_stats(self):
    import torch
    d, st = self.drive, self.mstat
    vv = self.v()
    good = torch.isfinite(vv).all(-1) & torch.isfinite(self.q()).all(-1) & (vv.abs().amax(-1) < BROKEN_SPEED)
    gf = good.float().unsqueeze(-1)
    ng = good.float().sum().clamp(min=1.0)
    tau = torch.nan_to_num(self.sim.tq.float()[:, :self.na]) * gf
    v = torch.nan_to_num(self.jv()) * gf
    lim = d.limit_now(v)
    drv = d.is_motor.bool()
    st["steps"] += 1
    st["tau_peak"] = torch.maximum(st["tau_peak"], tau.abs().max(0).values)
    st["vel_peak"] = torch.maximum(st["vel_peak"], v.abs().max(0).values)
    st["at_limit"] += ((tau.abs() >= 0.97 * lim) & (tau * v > 0) & drv & good.unsqueeze(-1)).float().sum(0) / ng
    if "cont" not in st:
        st["cont"] = torch.tensor([float((((r.get("motor") or {}).get("torque") or {}).get("continuous_nm")) or 1e9) for r in d.rows], device=self.dev)
    st["above_cont"] += ((tau.abs() > st["cont"]) & good.unsqueeze(-1)).float().sum(0) / ng
    st["power"] += (tau * v).clamp(min=0).sum(0) / ng
    if self.floating:
        st["dist"] = st["dist"] + (torch.nan_to_num(vv[:, 0:2]).norm(dim=-1) * good.float()).sum() / ng * self.ctrl_dt
    st["t"] += self.ctrl_dt
    st["broken"] = st.get("broken", 0.0) + (~good).float().mean()


_report0 = E.motor_report


def motor_report(self, groups=None):
    st = getattr(self, "mstat", None)
    br = float(st.get("broken", 0.0)) / st["steps"] if st and st.get("steps") else None
    out = _report0(self, groups)
    if out is not None and br is not None:
        out["broken_pct"] = round(100.0 * br, 3)
    return out


E._motor_stats = _motor_stats
E.motor_report = motor_report


# ── 4. test drive: the robot's own fall height ────────────────────────────────────────────────────────────────────
def _fall_height(task):
    for c in ((task.get("conditions") or {}).values()):
        p = c.get("params") or {}
        try:
            if c.get("term") == "base_low_on_ground":
                return float(p.get("min_height"))
            if c.get("term") == "body_low" and not p.get("body"):
                return float(p.get("max_height"))
        except (TypeError, ValueError):
            continue
    return None


_drive0 = rl_drive.drive


def drive(ctx, task, files, policy_path, opts=None):
    conds = dict(task.get("conditions") or {})
    if "pelvis_low" not in conds:
        h = _fall_height(task)
        if h is not None:
            task = dict(task)
            conds["pelvis_low"] = {"term": "base_low_on_ground", "params": {"min_height": h}}
            task["conditions"] = conds
    return _drive0(ctx, task, files, policy_path, opts)


rl_drive.drive = drive


# ── 5. the training view: what each robot shown is asked to do, and what it does ─────────────────────────────────────
# Each robot of the poses on channel "robots" also carries "aim": [asked vx, vy, turn, does vx, vy, turn, ground z] in
# the world (m/s, rad/s, m). Asked: its velocity command turned by its heading. Does: its motion since the last pose sent
# (an average over that time, so a trot's sway does not shake it), or its present speed after a reset or a new robot.
# The dashboard draws them as arrows on the ground under it: blue asked, green does.
import rl_terms
import rl_viz

_item0 = rl_viz.Poser.item


def _poser_item(self, labels=None):
    out = _item0(self, labels)
    try:
        e = self.env
        lst = out.get("list") or []
        if not lst or not getattr(e, "cmd_spec", None) or not e.floating:
            return out
        import torch
        sel = list(self.sel)
        ix = torch.tensor(sel, device=e.dev)
        pos = e.base_pos()[ix].float()
        gz = e.ground_under(pos[:, 0], pos[:, 1]).float().cpu().tolist()
        yaw = rl_terms.yaw_of(e.base_quat()[ix].float()).cpu().tolist()
        cmd = e.cmd[ix].float().cpu().tolist()
        vw = torch.nan_to_num(e.v()[ix, 0:3].float()).cpu().tolist()
        wz = torch.nan_to_num(e.base_ang_vel_local()[ix, 2].float()).cpu().tolist()
        steps = e.steps[ix].cpu().tolist()
        p = pos.cpu().tolist()
        last = getattr(self, "_aim_last", None) or {}
        now = {}
        for i, r in enumerate(sel[:len(lst)]):
            c, s = math.cos(yaw[i]), math.sin(yaw[i])
            ax, ay = cmd[i][0] * c - cmd[i][1] * s, cmd[i][0] * s + cmd[i][1] * c
            dx, dy, dw = vw[i][0], vw[i][1], wz[i]
            L = last.get(r)
            if L is not None and steps[i] > L[0]:
                dt = (steps[i] - L[0]) * e.ctrl_dt
                if 0.1 <= dt <= 2.0 and math.hypot(p[i][0] - L[1], p[i][1] - L[2]) < 3.0 * dt + 0.5:
                    dx, dy = (p[i][0] - L[1]) / dt, (p[i][1] - L[2]) / dt
                    dw = math.atan2(math.sin(yaw[i] - L[3]), math.cos(yaw[i] - L[3])) / dt
            now[r] = (steps[i], p[i][0], p[i][1], yaw[i])
            vals = [ax, ay, cmd[i][2], dx, dy, dw, gz[i]]
            lst[i]["aim"] = [round(v, 3) if math.isfinite(v) else 0.0 for v in vals]
        self._aim_last = now
    except Exception:      # noqa: BLE001   (the poses go out without the arrows rather than not at all)
        pass
    return out


rl_viz.Poser.item = _poser_item


# ── 6. robots stay where there is ground ──────────────────────────────────────────────────────────────────────────────
# a) In training, a robot that comes within EDGE_M of the terrain's edge (a finite field: past its border there is no
#    ground at all) ends its attempt as a time-out, not a failure: it walked far, which the terrain curriculum rewards,
#    and it is not left to fall off the world. Its success counts as for a time-out.
# b) The training view draws only the first columns of the terrain (one per robot shown): it shows robots only while
#    they are on that drawn ground, and swaps one that walks off it for another that is on it and asked to move.
EDGE_M = 1.0
VIEW_MARGIN_M = 0.6

_step1 = E.step


def _edge_step(self, action):
    rew, done, info = _step1(self, action)
    T = getattr(self, "terrain", None)
    if T is None or not self.floating or not self.train:
        return rew, done, info
    L = T.L
    p = self.base_pos()
    out = (p[:, 0] < L["x0"] + EDGE_M) | (p[:, 0] > L["x0"] + L["size_x"] - EDGE_M) | (p[:, 1] < L["y0"] + EDGE_M) | (p[:, 1] > L["y0"] + L["size_y"] - EDGE_M)
    out = out & ~done
    if bool(out.any()):
        info["timeout"] = info["timeout"] | out
        ok = out & ~info["failed"]
        fs = getattr(self, "follow_share", 0)
        if fs > 0:
            ok = ok & ((self.follow_ok / self.follow_n.clamp(min=1.0) >= fs) | (self.follow_n < 1))
        info["success"] = info["success"] | ok
        done = done | out
        if not getattr(self, "_edge_said", False):
            self._edge_said = True
            self.log("Robots that reach the terrain's edge (%.0f m from it) end their attempt there, as a time-out." % EDGE_M)
    return rew, done, info


E.step = _edge_step

_pick0 = rl_viz.Poser._pick


def _drawn_box(self):
    """(x lo, x hi, y lo, y hi) of the ground the training view draws, or None"""
    T = getattr(self.env, "terrain", None)
    if T is None:
        return None
    L = T.L
    res = float(L["res"])
    per = int(round(L["tile"] / res))
    nb = int(round(-L["x0"] / res))
    kc = min(max(1, self.k), int(L["cols"]))
    m = VIEW_MARGIN_M
    return (L["x0"] + m, L["x0"] + min(L["nx"] - 1, 2 * nb + kc * per) * res - m, L["y0"] + m, L["y0"] + L["size_y"] - m)


def _pick(self):
    box = None
    try:
        box = _drawn_box(self)
    except Exception:      # noqa: BLE001
        box = None
    if box is None:
        return _pick0(self)
    import torch
    e = self.env
    P = self.pool
    pos = torch.nan_to_num(e.base_pos()[:P, :2].float(), nan=1e9).cpu()
    c = e.cmd[:P].float().cpu()
    inside = (pos[:, 0] > box[0]) & (pos[:, 0] < box[1]) & (pos[:, 1] > box[2]) & (pos[:, 1] < box[3])
    moving = (c[:, :2].norm(dim=-1) > 0.25) | (c[:, 2].abs() > 0.5)
    good, inn = (inside & moving).tolist(), inside.tolist()
    taken = set(self.sel)
    for i, r in enumerate(self.sel):
        if good[r] or (inn[r] and not any(good)):
            continue
        nxt = next((j for j in range(P) if good[j] and j not in taken), None)
        if nxt is None and not inn[r]:
            nxt = next((j for j in range(P) if inn[j] and j not in taken), None)
        if nxt is not None:
            taken.discard(r)
            taken.add(nxt)
            self.sel[i] = nxt


rl_viz.Poser._pick = _pick


# ── 7. the terrain curriculum judges by where the commands lead ─────────────────────────────────────────────────────
# TerrainLevels moved a robot to an easier row when it covered less than half of "what it was asked": the speed of its
# LAST command times the whole attempt. Commands change direction every few seconds, so a robot that obeys every one
# ends much nearer its start than that, and was moved down: the rows never rose (the row stayed near 1 of 10 on stairs).
# Now "asked" is how far the commands themselves lead (each command, turned by the robot's heading, added up over the
# attempt), and a robot that fell moves down too. Moving up is unchanged: out of its tile's half.
_step2 = E.step
_reset2 = E.reset


def _asked_step(self, action):
    out = _step2(self, action)
    if getattr(self, "terrain", None) is not None and self.floating and self.train and getattr(self, "cmd_spec", None):
        import torch
        if getattr(self, "asked_disp", None) is None:
            self.asked_disp = torch.zeros(self.n, 2, device=self.dev)
        yaw = rl_terms.yaw_of(self.base_quat())
        c, s = torch.cos(yaw), torch.sin(yaw)
        v = self.cmd[:, :2]
        step = torch.stack([v[:, 0] * c - v[:, 1] * s, v[:, 0] * s + v[:, 1] * c], -1) * self.ctrl_dt
        self.asked_disp += torch.nan_to_num(step)
    return out


def _asked_reset(self, idx):
    _reset2(self, idx)                       # (the curriculum's on_reset has read asked_disp by now)
    if getattr(self, "asked_disp", None) is not None and idx.numel():
        self.asked_disp[idx] = 0.0


E.step, E.reset = _asked_step, _asked_reset


def _tl_on_reset(self, idx):
    import torch
    e, T_ = self.e, self.e.terrain
    if not e.train or idx.numel() == 0:
        return
    started = e.steps[idx] > 0
    if not bool(started.any()):
        return
    idx = idx[started]
    o = T_.origins(idx)
    walked = (e.base_pos()[idx, :2] - o[:, :2]).norm(dim=-1)
    A = getattr(e, "asked_disp", None)
    asked = A[idx].norm(dim=-1) if A is not None else e.cmd[idx, :2].norm(dim=-1) * e.ep_len
    fell = e.failed_now[idx] if getattr(e, "failed_now", None) is not None else torch.zeros_like(walked, dtype=torch.bool)
    up = walked > float(self.p["up_share"]) * T_.L["tile"]
    down = ((walked < asked * float(self.p["down_share"])) | fell) & ~up
    row = T_.row[idx] + up.long() - down.long()
    top = T_.L["rows"]
    row = torch.where(row >= top, torch.randint(0, top, row.shape, device=e.dev, generator=e.g), row.clamp(min=0))
    T_.row[idx] = row


rl_terms.CATALOG["curriculum"]["terrain_levels"]["fn"].on_reset = _tl_on_reset


# ── 8. the training view at real speed: clips ───────────────────────────────────────────────────────────────────────
# While training, every robot advances only a few control steps a second of the clock on the wall (thousands of robots
# share the GPU, and learning stops the simulation every horizon), so poses sent as they come show robots in slow motion,
# standing still most of the time. While someone watches, the robots shown are recorded every control step or two
# (CLIP_HZ) for a few seconds of their own time and sent as one clip on channel "robots_clip"; the dashboard plays it at
# real speed, again and again, until the next. Clips follow one another in the robots' own time, so the dashboard plays
# them back to back. No clip holds a jump: when a robot shown starts a new attempt (it is put back at a start), the clip
# ends before it. The same robots stay shown from clip to clip; one is swapped only when it is off the ground the view
# draws, or was not asked to move during the whole clip. Before the first clip is full, one pose is sent so the view is
# not empty. Size: within one live item (CLIP_NUMBERS numbers at most).
CLIP_HZ = 20.0
CLIP_S = 4.0
CLIP_MIN_S = 1.5
CLIP_NUMBERS = 6500

_pick_held0 = rl_viz.Poser._pick


def _pick_held(self):
    if getattr(self, "_hold", False):
        return
    return _pick_held0(self)


rl_viz.Poser._pick = _pick_held
_live0 = rl_viz.Poser.live


def _clip_live(self, force=False, labels=None):
    if self.k == 0 or self.hz <= 0 or self.ctx is None:
        return
    e = self.env
    st = getattr(self, "_clip", None)
    if st is None:
        _live0(self, True, labels)               # (one pose now: the view is not empty while the first clip fills)
        every = max(1, int(round(1.0 / (CLIP_HZ * e.ctrl_dt))))
        st = self._clip = {"frames": [], "tick": None, "every": every, "hz": 1.0 / (every * e.ctrl_dt), "n": None, "ema": {}}
        self._hold = True
    if st["tick"] == e.tick or e.tick % st["every"]:
        return
    st["tick"] = e.tick
    import torch
    steps = e.steps[torch.tensor(list(self.sel), device=e.dev)].cpu().tolist()
    last = st.get("steps")
    st["steps"] = steps
    if st["frames"] and last is not None and len(last) == len(steps) and any(a < b for a, b in zip(steps, last)):
        # a robot shown started a new attempt (put back at a start): the clip ends before that jump
        if len(st["frames"]) >= max(8, int(0.5 * st["hz"])):
            _send_clip(self, st)
        else:
            st["frames"], st["ema"] = [], {}
            _reselect(self, st)
        st["steps"] = None
        return
    it = self.item(labels)
    rows = []
    for j, r in enumerate(it.get("list") or []):
        aim = list(r.get("aim") or [])
        if len(aim) == 7 and abs(aim[0]) + abs(aim[1]) + abs(aim[2]) > 0.05:
            st.setdefault("moved", set()).add(j)
        if len(aim) == 7:                        # (what it does, smoothed over about a quarter of a second)
            key = (j, self.sel[j] if j < len(self.sel) else j)
            prev = st["ema"].get(key)
            cur = aim[3:6]
            if prev is not None:
                cur = [p + 0.2 * (c - p) for p, c in zip(prev, cur)]
            st["ema"][key] = cur
            aim[3:6] = [round(x, 3) for x in cur]
        rows.append([round(float(x), 4) for x in list(r.get("pos") or [0, 0, 0]) + list(r.get("quat") or [0, 0, 0, 1])] +
                    [round(float(x), 3) for x in (r.get("q") or [])] + [round(float(x), 2) for x in aim])
    if not rows:
        return
    st["n"] = len(r.get("q") or [])
    if not st["frames"]:
        per = sum(len(x) for x in rows) + 1
        st["want"] = max(int(CLIP_MIN_S * st["hz"]), min(int(CLIP_S * st["hz"]), CLIP_NUMBERS // per))
    st["frames"].append([round(len(st["frames"]) / st["hz"], 3)] + rows)
    if len(st["frames"]) >= st["want"]:
        _send_clip(self, st)


def _send_clip(self, st):
    self.ctx.telemetry("robots_clip", {"fps": round(st["hz"], 2), "nj": st["n"], "aim": True, "frames": st["frames"]})
    st["frames"], st["ema"] = [], {}
    _reselect(self, st)                          # (the robots shown may change here, between clips)


def _reselect(self, st):
    """between clips: keep each robot shown that is on the drawn ground and was asked to move during the clip (or is
    now); else another that is on it and asked to move"""
    import torch
    e = self.env
    P = self.pool
    moved = st.get("moved") or set()
    st["moved"] = set()
    box = None
    try:
        box = _drawn_box(self)
    except Exception:      # noqa: BLE001
        box = None
    pos = torch.nan_to_num(e.base_pos()[:P, :2].float(), nan=1e9).cpu()
    c = e.cmd[:P].float().cpu()
    moving = ((c[:, :2].norm(dim=-1) > 0.25) | (c[:, 2].abs() > 0.5)).tolist()
    if box is not None:
        inside = ((pos[:, 0] > box[0]) & (pos[:, 0] < box[1]) & (pos[:, 1] > box[2]) & (pos[:, 1] < box[3])).tolist()
    else:
        inside = [True] * P
    taken = set(self.sel)
    for i, r in enumerate(list(self.sel)):
        here = r < P and inside[r]
        if here and (i in moved or moving[r]):
            continue
        nxt = next((j for j in range(P) if inside[j] and moving[j] and j not in taken), None)
        if nxt is None and not here:
            nxt = next((j for j in range(P) if inside[j] and j not in taken), None)
        if nxt is not None:
            taken.discard(r)
            taken.add(nxt)
            self.sel[i] = nxt
    st["steps"] = None


rl_viz.Poser.live = _clip_live
