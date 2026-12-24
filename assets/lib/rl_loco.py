"""Robot Lab · locomotion terms for the 2026-12-05 curriculum (stand → walk → islands-cmd). Loaded by rl_fixes2 after
rl_course.

1. reward "track_lin_vel_xy_yaw": following the commanded forward and sideways speed measured in the robot's heading
   frame (yaw only), not in its tilted body frame: on stairs the body pitches and the body-frame speed shrinks by the
   cosine of the pitch, which track_lin_vel_xy counts as not following (Isaac Lab's rough-terrain recipe uses the yaw
   frame for this reason).

2. event "payload" (reset): a load on the base, drawn per robot and attempt (kg, negative lightens it), as a constant
   vertical force: the robot's weight varies as a carried load or a different battery would make it. Training only.

3. commands, more of them (keys of the task's "commands"):
       "heading_share": 0.5     with "heading": the share of robots steered toward a drawn heading; the others keep
                                their drawn turning rate, so turning on the spot is practised too (without it, every
                                robot with "heading" is steered, and one asked to stand turns 0 rad/s)
       "turn_share": 0.1        the share asked to turn on the spot (no forward or sideways speed); default 0.1 with
                                heading_share
       "toward_goal_share": 0.5 the share of robots sent toward their goal B (an island's far end) instead of a random
                                command: forward and sideways toward it at a drawn speed, turning toward it, still once
                                there. The others get the random commands. Needs goal terms (the at_goal condition).
       "toward_speed": [0.3, 1.0]  the drawn speeds (m/s) of those sent toward their goal

4. curriculum "island_levels": the islands' rows for robots that go toward their goal: a harder row when they END the
   attempt at their goal on their feet, an easier one when they got less than down_share of the way or fell. Robots on
   random commands keep their row (they move down only when they fall), so walking about on the flat between the
   objects never earns a harder row. The island-by-island report counts the robots sent toward their goal.

5. one friction cone (pyramidal) on every physics backend.

6. event "friction" (reset): each robot's ground grip scaled by a drawn factor (MuJoCo Warp in training: one friction
   row per robot; nothing on the CPU).

7. success that needs following the commands counts robots sent toward their goal properly.

8. the Directions test after a training runs on both physics (CPU and GPU) and passes when both pass.
"""
import math

import rl_course as C
import rl_env
import rl_terms as T

E = rl_env.RobotEnv


# ── 1. tracking in the heading frame ───────────────────────────────────────────────────────────────────────────────
@T.term("reward", "track_lin_vel_xy_yaw", "How well the base follows the commanded forward and sideways speed, measured in its heading (yaw) frame: exp(−|v − v*|² / std²).",
        {"std": (0.5, "m/s", "how strict")})
def _r_trk_yaw(e, p):
    import torch
    v = e.v()[:, 0:3].float()                 # (a free joint's linear velocity: in the world)
    yaw = T.yaw_of(e.base_quat())
    c, s = torch.cos(yaw), torch.sin(yaw)
    vx, vy = c * v[:, 0] + s * v[:, 1], -s * v[:, 0] + c * v[:, 1]
    err = (e.cmd[:, 0] - vx) ** 2 + (e.cmd[:, 1] - vy) ** 2
    return torch.exp(-err / float(p["std"]) ** 2)


# ── 2. a load on the base ──────────────────────────────────────────────────────────────────────────────────────────
@T.term("event", "payload", "At reset: a load on the base drawn per robot (kg; negative lightens it), as a vertical force. Training only.",
        {"kg": ([-1.0, 3.0], "kg", "the range of the load")})
def _e_payload(e, p, idx):
    import torch
    if not e.floating:
        return
    st = e.mem.get("payload")
    if st is None:
        st = e.mem["payload"] = torch.zeros(e.n, device=e.dev)
    lo, hi = (float(x) for x in p["kg"])
    st[idx] = e.U(idx.numel(), lo, hi) if e.train else 0.0
    f = torch.zeros(e.n, 3, device=e.dev)
    f[:, 2] = -9.81 * st
    e.sim.set_force(e.base_body, f)


# ── 3. commands: heading for a share, toward the goal for a share ──────────────────────────────────────────────────
_nc0, _st0 = E.new_commands, E.steer


def _new_commands(self, idx):
    import torch
    _nc0(self, idx)
    c = self.cmd_spec
    if not c or idx.numel() == 0:
        return
    k = idx.numel()
    if self.cmd_heading is not None and c.get("heading_share") is not None:
        if getattr(self, "is_heading", None) is None:
            self.is_heading = torch.ones(self.n, dtype=torch.bool, device=self.dev)
        self.is_heading[idx] = torch.rand(k, device=self.dev, generator=self.g) < float(c["heading_share"])
    # turning on the spot: drawn commands almost never ask it (no forward or sideways speed, a turning rate), so a share
    # of the robots get exactly that (default 0.1 with heading_share)
    tsh = float(c.get("turn_share", 0.1 if c.get("heading_share") is not None else 0.0) or 0.0)
    if tsh > 0:
        ids = idx[torch.rand(k, device=self.dev, generator=self.g) < tsh]
        if ids.numel():
            lo, hi = (float(x) for x in (c.get("ang_z") or [-1.0, 1.0]))
            mag = self.U(ids.numel(), 0.3, max(0.31, max(abs(lo), abs(hi))))
            sign = torch.where(torch.rand(ids.numel(), device=self.dev, generator=self.g) < 0.5, -1.0, 1.0)
            self.cmd[ids, 0] = 0.0
            self.cmd[ids, 1] = 0.0
            self.cmd[ids, 2] = (sign * mag).clamp(lo, hi)
            if getattr(self, "is_heading", None) is not None:
                self.is_heading[ids] = False
    ts = float(c.get("toward_goal_share") or 0.0)
    if ts > 0 and self.mem.get("goal") is not None:
        if getattr(self, "toward", None) is None:
            self.toward = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
            self.toward_speed = torch.zeros(self.n, device=self.dev)
            self.cmd_from_goal = False        # (goal_tick must not overwrite the random commands)
        self.toward[idx] = torch.rand(k, device=self.dev, generator=self.g) < ts
        lo, hi = (float(x) for x in (c.get("toward_speed") or [0.3, 1.0]))
        self.toward_speed[idx] = self.U(k, lo, hi)
    self.steer()


def _steer(self):
    import torch
    hs = getattr(self, "is_heading", None)
    if self.cmd_heading is not None and hs is not None:
        drawn = self.cmd[:, 2].clone()
        _st0(self)
        self.cmd[:, 2] = torch.where(hs, self.cmd[:, 2], drawn)
    else:
        _st0(self)
    tw = getattr(self, "toward", None)
    st = self.mem.get("goal")
    if tw is not None and st is not None and bool(tw.any()):
        lx, ly, d = C._local(self, st["xy"])
        far = d > st["radius"]
        sp = torch.minimum(d, self.toward_speed) / d.clamp(min=1e-6)
        z = torch.zeros_like(lx)
        self.cmd[:, 0] = torch.where(tw, torch.where(far, lx * sp, z), self.cmd[:, 0])
        self.cmd[:, 1] = torch.where(tw, torch.where(far, ly * sp, z), self.cmd[:, 1])
        self.cmd[:, 2] = torch.where(tw, torch.where(far, (0.8 * torch.atan2(ly, lx)).clamp(-1.0, 1.0), z), self.cmd[:, 2])


E.new_commands, E.steer = _new_commands, _steer


# ── 4. the islands' rows, judged on the robots sent toward their goal ──────────────────────────────────────────────
@T.term("curriculum", "island_levels", "Islands with mixed commands: robots sent toward their goal move to a harder row when they END the attempt there on their feet, to an easier one when they got less than down_share of the way or fell; robots on random commands keep their row unless they fall.",
        {"start_rows": (1, "", "robots start on rows 0 to this"), "down_share": (0.5, "", "got less than this share of the way: an easier row")})
class IslandLevels(C.CourseLevels):
    def on_reset(self, idx):
        import torch
        e, T_ = self.e, self.e.terrain
        st = e.mem.get("goal")
        if not e.train or idx.numel() == 0 or st is None:
            return
        idx = idx[e.steps[idx] > 0]
        if idx.numel() == 0:
            return
        tw = getattr(e, "toward", None)
        tw = tw[idx].clone() if tw is not None else torch.ones(idx.numel(), dtype=torch.bool, device=e.dev)
        fell = e.failed_now[idx]
        there = (st["d"][idx] < st["radius"]) & ~fell
        share = 1.0 - st["d"][idx] / st["d0"][idx]
        row_before = T_.row[idx].clone()
        up = there & tw
        down = (fell | (tw & (share < float(self.p["down_share"])))) & ~up
        row = row_before + up.long() - down.long()
        top = T_.L["rows"]
        row = torch.where(row >= top, torch.randint(0, top, row.shape, device=e.dev, generator=e.g), row.clamp(min=0))
        T_.row[idx] = row
        try:
            if bool(tw.any()):
                self._report(idx[tw], there[tw], row_before[tw], st["down"][idx][tw].clone())
        except Exception as ex:      # noqa: BLE001
            if not getattr(self, "_rep_warned", False):
                self._rep_warned = True
                e.log("The island-by-island report failed: %s" % ex)


T.CATALOG["curriculum"]["island_levels"]["fn"] = IslandLevels


# success that needs following the commands (rl_fixes) counts the heading-frame tracking term too
try:
    import rl_fixes

    def _tracks(task):
        return bool(task.get("commands")) and any(r.get("term") in ("track_lin_vel_xy", "track_lin_vel_xy_yaw") for r in task.get("rewards") or [])
    rl_fixes._tracks = _tracks
except ImportError:
    pass


# ── 5. one friction cone on every backend ──────────────────────────────────────────────────────────────────────────
# The physics check (rl_physcheck, 2026-12-05) found that MuJoCo Warp (training) and MuJoCo on the CPU (the Test tab)
# disagree on the Go2's friction: its file asks for an elliptic cone with impratio 100. The same policy walked 0.89 m/s
# on Warp and 0.52 on the CPU; with a pyramidal cone the CPU gave 0.92 and Warp 0.93 (Warp barely changes: it behaves
# as pyramidal already). Contact buffers were not the cause (345 of 3072 used; four times more changed nothing). So
# every model gets a pyramidal cone, on every backend, unless its scenario's scene says "cone": "elliptic".
import rl_model  # noqa: E402

_build0 = rl_model.build
_said = {"cone": False}


def _build(task, files, *a, **k):
    out = _build0(task, files, *a, **k)
    m = out[0] if isinstance(out, tuple) else out
    want = str(((task or {}).get("scene") or {}).get("cone") or "pyramidal").lower()
    import mujoco
    cone = mujoco.mjtCone.mjCONE_ELLIPTIC if want.startswith("ell") else mujoco.mjtCone.mjCONE_PYRAMIDAL
    if int(m.opt.cone) != int(cone):
        m.opt.cone = cone
        if not _said["cone"]:
            _said["cone"] = True
            log = k.get("log") if k.get("log") else (a[1] if len(a) > 1 and callable(a[1]) else None)
            if log:
                log("Friction cone: %s on every physics backend (the same on the GPU and on the CPU)." % want)
    return out


rl_model.build = _build


# ── 6. ground grip per robot (MuJoCo Warp, training) ───────────────────────────────────────────────────────────────
# event "friction" (reset): each robot's geoms get their sliding friction scaled by a drawn factor, so the policy meets
# slippery and grippy ground (Isaac Lab randomizes the feet's friction the same way). The robots share one MuJoCo model,
# so this needs a model field with one row per robot: MuJoCo Warp's geom_friction is given one when a scenario in
# training asks for "friction" (rl_train.setup sets _WANT before the simulation is made), and its CUDA graph is captured
# again. On the CPU (tests and the drive) the event does nothing: tests run on the nominal ground.
import rl_sim  # noqa: E402
import rl_train  # noqa: E402

_WANT = {"friction": False}
_wi0 = rl_sim.WarpSim.__init__


def _warp_init(self, mjm, n, n_sub, *a, **k):
    _wi0(self, mjm, n, n_sub, *a, **k)
    self.batched = {}
    if not _WANT["friction"] or n < 2:
        return
    wp = self.wp
    try:
        import numpy as np
        arr = self.m.geom_friction
        if arr.shape[0] != n:
            with wp.ScopedDevice(self.dev):
                self.m.geom_friction = wp.array(np.repeat(arr.numpy()[:1], n, axis=0), dtype=arr.dtype)
            if self.cuda:                         # (the graph captured the old array: capture it again)
                with wp.ScopedDevice(self.dev):
                    self._substeps()
                    wp.synchronize()
                    with wp.ScopedCapture() as cap:
                        self._substeps()
                    self.graph = cap.graph
        self.batched["geom_friction"] = wp.to_torch(self.m.geom_friction)
        if k.get("log"):
            k["log"]("Ground grip: one friction row per robot on the GPU (event friction).")
    except Exception as ex:      # noqa: BLE001
        if k.get("log"):
            k["log"]("Ground grip per robot is not possible with this MuJoCo Warp (%s): all robots keep the model's friction." % ex)


rl_sim.WarpSim.__init__ = _warp_init
_setup0 = rl_train.setup


def _setup(task, files, n, backend="auto", train=True, seed=1, log=print):
    _WANT["friction"] = bool(train) and any((x or {}).get("term") == "friction" for x in ((task.get("events") or {}).get("reset") or []))
    try:
        return _setup0(task, files, n, backend, train, seed, log)
    finally:
        _WANT["friction"] = False


rl_train.setup = _setup


@T.term("event", "friction", "At reset: each robot's ground grip (the sliding friction of its geoms) scaled by a drawn factor. Training on the GPU only; nothing elsewhere.",
        {"scale": ([0.5, 1.25], "", "the range of the factor")})
def _e_friction(e, p, idx):
    b = (getattr(e.sim, "batched", None) or {}).get("geom_friction")
    if b is None or not e.train:
        return
    base = e.mem.get("friction0")
    if base is None:
        base = e.mem["friction0"] = b[0, :, 0].clone()
    lo, hi = (float(x) for x in p["scale"])
    s = e.U(idx.numel(), lo, hi)
    b[idx, :, 0] = base.unsqueeze(0) * s.unsqueeze(1)


# ── 7. following, for robots sent toward their goal ────────────────────────────────────────────────────────────────
# rl_fixes counts an attempt as a success only if the robot followed its commands for a share of the time, leaving out
# half a second after each new command. A command toward the goal changes a little every step as the robot moves, so
# rl_fixes took it for a new command every step and never counted those robots: they all scored as successes. Here
# their command is new only when it was drawn again (at reset or resample). Same rule otherwise.
try:
    import rl_fixes as _F

    def _step_follow(self, action):
        import torch
        out = _F._step0(self, action)
        if getattr(self, "follow_share", 0) <= 0:
            return out
        rew, done, info = out
        c = self.cmd
        new = ((c[:, :2] - self.follow_last[:, :2]).abs().amax(-1) > 1e-6) | ((c[:, 2] - self.follow_last[:, 2]).abs() > 0.3)
        tw = getattr(self, "toward", None)
        if tw is not None:
            dt = getattr(self, "cmd_drawn_tick", None)
            redrawn = (dt == self.tick) if dt is not None else torch.zeros_like(new)
            new = torch.where(tw, redrawn, new)
        self.follow_last = c.clone()
        self.follow_grace = torch.where(new, torch.full_like(self.follow_grace, self.follow_g), (self.follow_grace - 1).clamp(min=0))
        count = (self.follow_grace == 0) & ~info["failed"]
        self.follow_ok += (_F._following(self) & count).float()
        self.follow_n += count.float()
        share = self.follow_ok / self.follow_n.clamp(min=1.0)
        info["success"] = info["success"] & ((share >= self.follow_share) | (self.follow_n < 1))
        info["follow"] = share
        return rew, done, info

    _F._step1 = _step_follow          # (rl_fixes' edge step calls _step1: its following step, now this one)
except (ImportError, AttributeError):
    pass

_nc1 = E.new_commands


def _new_commands_tick(self, idx):
    import torch
    if getattr(self, "cmd_drawn_tick", None) is None:
        self.cmd_drawn_tick = torch.full((self.n,), -1, dtype=torch.long, device=self.dev)
    self.cmd_drawn_tick[idx] = self.tick
    return _nc1(self, idx)


E.new_commands = _new_commands_tick


# ── 8. the Directions test on both physics ─────────────────────────────────────────────────────────────────────────
# After a training the workbench runs the Directions test on the CPU (the Test tab's physics). A step of the curriculum
# passes only when its policy follows its commands on the training's physics too, so on a worker with an NVIDIA GPU the
# test now runs on both and passes when both pass. (Islands scenarios: rl_probe runs its own set on both.) While a
# module rl_diag is among the library's files, the Directions test runs its diagnostics instead.
import rl_directions  # noqa: E402

_dir0 = rl_directions.run


def _directions_both(ctx, task, files, policy_path, opts=None, log=None):
    try:
        import rl_diag
        return rl_diag.run(ctx, task, files, policy_path, opts, log)
    except ImportError:
        pass
    t = (task.get("scene") or {}).get("terrain") or {}
    if any(isinstance(c, dict) for c in (t.get("courses") or [])):
        return _dir0(ctx, task, files, policy_path, opts, log=log)
    try:
        import torch
        gpu = torch.cuda.is_available()
    except Exception:      # noqa: BLE001
        gpu = False
    first = _dir0(ctx, task, files, policy_path, opts, log=log)
    if not gpu or str((opts or {}).get("backend") or "cpu").lower() != "cpu":
        return first
    (log or ctx.log)("Directions test on the training's physics (MuJoCo Warp on the GPU):")
    second = _dir0(ctx, task, files, policy_path, dict(opts or {}, backend="auto"), log=log)
    out = dict(first)
    out["gpu"] = second
    out["passed"] = bool(first.get("passed")) and bool(second.get("passed"))
    out["failed"] = list(first.get("failed") or []) + ["%s (GPU)" % f for f in (second.get("failed") or [])]
    (log or ctx.log)("Directions test on both physics: %s." % ("passed" if out["passed"] else "FAILED: " + ", ".join(out["failed"])))
    return out


rl_directions.run = _directions_both
