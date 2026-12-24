"""Robot Lab · a robot block's parts: the robot as it was built in the Block Editor drives the lab's profile.

A robot block (Unitree Go2, say) holds its parts as blocks of their own (an IMU, encoders, motors...). Set to "Give its
parts to Robot Lab", it writes them for the lab, next to the robot's own files:

    lab/<robot>/components/<id>.component.json + cmp_<id>.py     each part, with the settings the robot block gave it
    lab/<robot>/robots/<robot>/<robot>.parts.json                which part is which of the profile's sensors and motor
                                                                 groups (format esasim.robot-parts/1)

When a scenario of that robot is read, the profile's sensors and motor groups named there take those parts: the
policy trains and is tested through them (rl_components does the rest). What the profile says about each sensor
(its mount, the observations that read it) stays; a part the block does not hold stays as the profile has it.
Change a part in the Block Editor (another IMU, a weaker motor, a noisier encoder), run again, and the lab uses it.
"""
import copy
import json
import os

import rl_components
import rl_profile

FORMAT = "esasim.robot-parts/1"


def find(files, pr):
    """the parts file of this profile's robot among files, or None"""
    stem = os.path.splitext(os.path.basename(str((pr or {}).get("model") or "")))[0]
    found = []
    for f in files or []:
        if not str(f).endswith(".parts.json"):
            continue
        try:
            with open(f, encoding="utf-8") as fh:
                d = json.load(fh)
        except (OSError, ValueError):
            continue
        if d.get("format") == FORMAT:
            found.append(d)
    mine = [d for d in found if stem and d.get("robot") == stem]
    return mine[-1] if mine else None


def apply(pr, parts, log=None):
    """the profile with the robot block's parts in place of the ones it names"""
    pr = copy.deepcopy(pr)
    sensors = {s.get("id"): s for s in pr.get("sensors") or []}
    done = []
    for sid, row in (parts.get("sensors") or {}).items():
        s = sensors.get(sid)
        if s is None:
            s = {"id": sid, "type": "sensor"}
            pr.setdefault("sensors", []).append(s)
        if s.get("component") != row["component"]:
            s.pop("settings", None)         # the settings of the part it had: the block's part comes with its own
            for k in ("noise", "latency_ms", "rate_hz"):
                s.pop(k, None)
        s["component"] = row["component"]
        if row.get("name"):
            s["name"] = row["name"]
        if row.get("inputs"):
            s["inputs"] = list(row["inputs"])
        done.append("%s ← %s" % (sid, row.get("name") or row["component"]))
    groups = {a.get("group"): a for a in pr.get("actuators") or []}
    for grp, row in (parts.get("actuators") or {}).items():
        a = groups.get(grp)
        if a is None:
            if grp not in (pr.get("joint_groups") or {}):
                raise ValueError("the robot block's part %s drives the motor group %s, which the robot profile does not have (its groups: %s)."
                                 % (row.get("part"), grp, ", ".join(pr.get("joint_groups") or {}) or "none"))
            a = {"group": grp}
            pr.setdefault("actuators", []).append(a)
        if a.get("component") != row["component"]:
            a.pop("settings", None)
        a["component"] = row["component"]
        done.append("%s motors ← %s" % (grp, row.get("name") or row["component"]))
    if log and done:
        src = (parts.get("from") or {}).get("title") or (parts.get("from") or {}).get("block") or "the robot block"
        log("Parts from %s: %s." % (src, "; ".join(done)))
    return pr


_expand = rl_profile.expand


def expand(raw, pr, rule="warn", log=None, motors=None):
    parts = find(rl_components._FILES["files"], pr) if pr else None
    if parts:
        pr = apply(pr, parts, log)
    return _expand(raw, pr, rule, log, motors)


rl_profile.expand = expand
