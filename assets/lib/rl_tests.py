"""Robot Lab · a scenario's tests in environments of the library (2026-12-05).

A scenario trains in one world (its own, or an environment of the library: "environment") and names the environments
its policy is tested in, besides that world:

    {"name": "go2-islands-cmd", ..., "tests": {"environments": ["stairs-and-ramps", "obstacle-islands"]}}

After the scenario trains, and with the Setup block's Tests action at any time, its policy runs the directions test
(stand, forward, back, sideways, turning, stopping after each: rl_directions) in its own world and in each of them: the
scenario as it is, its world taken from the environment. The results go to

    policies/<scenario>/directions.json                 its own world
    tests/directions/<scenario>-on-env-<id>.json        each environment

each with "environment" (null: its own world) and "tested" (when). An environment that does not build, or is not among
the files, gets a result with "error" instead. The list of test environments is not part of the scenario's fingerprint:
adding or taking one out does not make its trained policy out of date.
"""
import copy
import json
import os
import time

import rl_task

_digest0 = rl_task.digest


def digest(task):
    if isinstance(task, dict) and "tests" in task:
        task = {k: v for k, v in task.items() if k != "tests"}
    return _digest0(task)


rl_task.digest = digest


def environments(raw):
    """the environments a scenario (raw or loaded) is tested in, in order, each once"""
    out = []
    for e in ((raw or {}).get("tests") or {}).get("environments") or []:
        e = str(e).strip()
        if e and e not in out:
            out.append(e)
    return out


def moves(raw):
    """does the scenario ask the robot to move (else the directions test has nothing to measure)"""
    c = (raw or {}).get("commands") or {}
    return any(abs(float(v)) > 1e-6 for k in ("lin_x", "lin_y", "ang_z") for v in (c.get(k) or [])) and float(c.get("still_share", 0.0)) < 1.0


def run(ctx, files, name, policy, envs, log=print, own=False):
    """the directions test of the policy of scenario `name` in each environment of envs (and its own world first, if own);
    the list of {environment, passed, failed, error}"""
    import rl_directions
    tasks = {os.path.basename(f)[:-10]: f for f in files if f.endswith(".task.json")}
    if name not in tasks:
        raise RuntimeError("Tests: no scenario called %s." % name)
    with open(tasks[name], encoding="utf-8") as fh:
        raw0 = json.load(fh)
    names = {os.path.basename(f) for f in files}
    todo = ([None] if own else []) + list(envs)
    results = []
    for i, eid in enumerate(todo):
        where = "its own world" if eid is None else "the environment %s" % eid
        try:
            ctx.progress(int(100 * i / max(1, len(todo))), "Testing %s in %s" % (name, where))
        except Exception:      # noqa: BLE001
            pass
        raw = copy.deepcopy(raw0)
        rel = "policies/%s/directions.json" % name if eid is None else "tests/directions/%s-on-env-%s.json" % (name, eid)
        try:
            if eid is not None:
                if eid + ".env.json" not in names:
                    raise RuntimeError("no environment called %s among the files (save it in Robot Lab · Environments)" % eid)
                raw["environment"] = eid
            task = rl_task.load(raw, files=files, rule="off", log=None)
            dr = rl_directions.run(ctx, task, files, policy, {"backend": "cpu"}, log=log)
        except Exception as e:      # noqa: BLE001  (one environment that fails must not stop the others)
            dr = {"format": "esasim.robot-directions/1", "task": name, "policy": name, "passed": False, "failed": [], "commands": [],
                  "error": str(e)[:400]}
        dr["environment"] = eid
        dr["tested"] = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
        with open(ctx.output("out", rel), "w", encoding="utf-8") as fh:
            json.dump(dr, fh, indent=1)
        if dr.get("error"):
            log("Test of %s in %s: could not run (%s)." % (name, where, dr["error"]))
        else:
            log("Test of %s in %s: %s." % (name, where, "passed" if dr.get("passed") else "failed: " + ", ".join(dr.get("failed") or [])))
        results.append({"environment": eid, "passed": bool(dr.get("passed")), "failed": dr.get("failed") or [], "error": dr.get("error")})
    return results
