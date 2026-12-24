"""Robot Lab · fixes, part 2 (2026-12-03, evening). Loaded after rl_fixes (whose curriculum rule it replaces).

The terrain curriculum: a harder row also for robots that did what they were asked. TerrainLevels moved a robot up only
when it ended an attempt more than half a tile (4 m) from its start. Commands change direction every few seconds and a
fifth of them ask it to stand still, so few attempts lead that far even when the robot obeys every one: in the stairs
and obstacles trainings the mean row stayed near 1 of 10, and the robots met only the lowest steps, bars and blocks
(5 to 6 cm) for the whole training. Now a robot also moves up when its commands led at least UP_ASKED_M from its start
and it got UP_FOLLOW of the way there without falling. Moving down is as rl_fixes has it (less than half the way its
commands led, or it fell).

At its end it loads rl_course (courses, islands, goals, the lidar's height map and the test drive's commands and clicks),
rl_loco (heading-frame tracking, payloads, mixed commands, the islands' rows, one friction cone on every backend) and
rl_loco2 (islands: robots on random commands that do not follow them move to an easier row) and rl_path (the test
drive's path of markers, followed on the worker).
"""
import rl_terms

UP_ASKED_M = 2.5       # an attempt whose commands led at least this far ...
UP_FOLLOW = 0.8        # ... and that got this share of the way there moves to a harder row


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
    up = (walked > float(self.p["up_share"]) * T_.L["tile"]) | ((asked >= UP_ASKED_M) & (walked >= UP_FOLLOW * asked) & ~fell)
    down = ((walked < asked * float(self.p["down_share"])) | fell) & ~up
    row = T_.row[idx] + up.long() - down.long()
    top = T_.L["rows"]
    row = torch.where(row >= top, torch.randint(0, top, row.shape, device=e.dev, generator=e.g), row.clamp(min=0))
    T_.row[idx] = row


rl_terms.CATALOG["curriculum"]["terrain_levels"]["fn"].on_reset = _tl_on_reset


# ── the test drive: less to send, so what the page shows is close behind the robot ─────────────────────────────────
# A drive sent its poses twice: five times a second on "drive" (the frames the Test tab plays) and ten times a second on
# "robots" (for 3D scene views, which the workbench does not use while driving). Three items in four were the copies, and
# the worker sends its live data in batches: on a busy worker they queued, the page got them seconds late and in bunches,
# so the robot stood still, then jumped. The drive now sends only what the Test tab plays.
import rl_drive  # noqa: E402

_drive0 = rl_drive.drive


class _DriveCtx:
    def __init__(self, ctx):
        self._c = ctx

    def __getattr__(self, k):
        return getattr(self._c, k)

    def telemetry(self, channel, data, *a, **k):
        if channel == "robots":
            return None
        return self._c.telemetry(channel, data, *a, **k)


def _drive(ctx, task, files, policy_path, opts=None):
    if (opts or {}).get("scene_robots"):
        return _drive0(ctx, task, files, policy_path, opts)
    return _drive0(_DriveCtx(ctx), task, files, policy_path, opts)


rl_drive.drive = _drive


# ── the test drive: after a fall, back on clear ground ──────────────────────────────────────────────────────────────
# A robot that fell was put back on its feet where it fell: at the edge of a step, its legs inside the step, it stood
# wedged there and moved no more (forward or back). Now it is put back BACK_M behind where it fell, facing the same way,
# a little above the highest ground under its body.
import math  # noqa: E402
import sys  # noqa: E402
import rl_train  # noqa: E402

BACK_M = 0.6


def _respawn_back(env):
    import torch
    reset0, sr0 = env.reset, env.sim.set_rows
    st = {"after": False}

    def reset(idx, *a, **k):
        r = reset0(idx, *a, **k)
        f = sys._getframe(1).f_code           # (only the drive's own reset after a fall, not those of starting up)
        st["after"] = f.co_name == "drive" and f.co_filename.replace("\\", "/").endswith("rl_drive.py")
        return r

    def set_rows(rows, qq, *a, **k):
        if st["after"]:
            st["after"] = False
            try:
                qq = qq.clone()
                w, zq = float(qq[0, 3]), float(qq[0, 6])
                yaw = 2.0 * math.atan2(zq, w)
                c, s = math.cos(yaw), math.sin(yaw)
                x, y = float(qq[0, 0]) - BACK_M * c, float(qq[0, 1]) - BACK_M * s
                qq[0, 0], qq[0, 1] = x, y
                # (the terrain's ground, or the objects' on a floor: env.ground_under)
                pts = [(dx, dy) for dx in (-0.3, 0.0, 0.3) for dy in (-0.15, 0.0, 0.15)]
                X = torch.tensor([x + dx * c - dy * s for dx, dy in pts], device=env.dev)
                Y = torch.tensor([y + dx * s + dy * c for dx, dy in pts], device=env.dev)
                g = float(env.ground_under(X, Y).max())
                qq[0, 2] = float(env.q0[2]) + g + 0.03
            except Exception:      # noqa: BLE001  (as before: where it fell)
                pass
        return sr0(rows, qq, *a, **k)

    try:
        env.reset, env.sim.set_rows = reset, set_rows
    except Exception:      # noqa: BLE001
        pass


_drive1 = rl_drive.drive


def _drive_back(ctx, task, files, policy_path, opts=None):
    setup0 = rl_train.setup

    def setup(*a, **k):
        out = setup0(*a, **k)
        _respawn_back(out[0])
        return out
    rl_train.setup = setup
    try:
        return _drive1(ctx, task, files, policy_path, opts)
    finally:
        rl_train.setup = setup0


rl_drive.drive = _drive_back


# a scenario whose inputs differ from the policy it would continue from (go2-course reads a goal and a height map, the
# walking policies a velocity command): a new policy instead of an error
_train0 = rl_train.train


def _train(ctx, task, files, overrides=None, start_from=None):
    if start_from:
        try:
            return _train0(ctx, task, files, overrides, start_from=start_from)
        except (RuntimeError, ValueError) as e:
            if not any(w in str(e).lower() for w in ("size mismatch", "shape", "inputs")):
                raise
            ctx.log("%s reads other inputs than %s: %s starts from a new policy." % (
                __import__("os").path.basename(start_from), task.get("name"), task.get("name")))
    return _train0(ctx, task, files, overrides, start_from=None)


rl_train.train = _train


# courses, islands, goals, the lidar's height map and the test drive's commands and clicks (one module since 2026-12-05;
# it replaces rl_goalfix, rl_more and rl_peek)
import rl_course  # noqa: E402,F401
# the 2026-12-05 locomotion terms and the shared friction cone
import rl_loco  # noqa: E402,F401
# islands: robots on random commands that do not follow them move to an easier row (after run 1493)
import rl_loco2  # noqa: E402,F401
# the test drive: a path of markers followed on the worker (the next one taken the moment the robot arrives)
import rl_path  # noqa: E402,F401
# islands: routes that turn (the L stairs' top is round a corner: steered by the landing, not into the wall)
import rl_via  # noqa: E402,F401
