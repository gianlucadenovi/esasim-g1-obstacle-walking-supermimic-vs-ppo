"""Robot Lab · environments from the library in scenarios (2026-12-03).

A scenario (a robot task file) may name an environment made in the Environments editor, instead of describing its own
world:

    {"format": "esasim.robot-task/1", "name": "go2-rocks", "environment": "rocky-field", ...}

The environment (env/<id>/<id>.env.json, among the files given to the block) then gives the scenario its world: the
ground (a plane, a field of tiles of any kinds, or none), its friction, the objects in it, the time step, gravity, the
medium's density and viscosity and the wind or current. The scenario keeps everything about the robot and the task:
commands, rewards, conditions, events, curriculum, training. One environment serves many scenarios and many robots.
A scenario that names an environment and also has its own "scene" uses the environment's (and says so); it may add
objects of its own under "scene_extra": {"items": [...]}.

Not yet in training: buoyancy (MuJoCo's fluid model gives drag, not lift; the Environments check sets it per body) and
the environment's lights (the training view keeps its own).
"""
import copy
import json
import os

import rl_task

ENV_FORMAT = "esasim.environment/1"


def find(files, eid):
    """the environment eid (its .env.json among the files), or None"""
    want = "%s.env.json" % eid
    for p in files or []:
        if os.path.basename(p) == want:
            with open(p, encoding="utf-8") as fh:
                env = json.load(fh)
            if env.get("format") not in (None, ENV_FORMAT):
                raise ValueError("environment %s: %s is %s, not an environment." % (eid, p, env.get("format")))
            return env
    return None


def scene_of(env, files):
    """(scene, notes): the environment as a scenario's scene (what rl_model builds), and what it leaves out"""
    gr = env.get("ground") or {}
    ph = env.get("physics") or {}
    scene = {"friction": float(gr.get("friction", 0.8))}
    kind = gr.get("kind", "plane")
    if kind == "terrain":
        scene["terrain"] = copy.deepcopy(gr.get("terrain") or {"kinds": {"flat": 1}})
    elif kind == "none":
        scene["floor"] = "none"
    if ph.get("timestep"):
        scene["timestep"] = float(ph["timestep"])
    items, notes = [], []
    names = {os.path.basename(f) for f in files or []}
    for a in env.get("assets") or []:
        src = str(a.get("source") or "")
        it = {"kind": "prop", "position": list(a.get("position") or [0, 0, 0]), "rpy_deg": list(a.get("rpy_deg") or [0, 0, 0])}
        for k in ("fixed", "friction", "mass_scale", "collide"):
            if a.get(k) is not None:
                it[k] = a[k]
        if src in ("box", "cylinder", "sphere"):
            if src != "box":
                notes.append("%s (a %s: only boxes collide so far)" % (a.get("id"), src))
                continue
            sc = float(a.get("scale", 1) or 1)
            it["size"] = [float(v) * sc for v in (a.get("size") or [0.5, 0.5, 0.5])]
            it.setdefault("fixed", True)
        elif src.lower().endswith(".prop.json"):
            if os.path.basename(src) not in names:
                raise ValueError("environment %s, object %s: %s is not among the files (wire *.prop.json into the block)." % (env.get("id"), a.get("id"), src))
            it["model"] = os.path.basename(src)
        elif src.lower().endswith((".obj", ".stl")):
            if os.path.basename(src) not in names:
                raise ValueError("environment %s, object %s: %s is not among the files." % (env.get("id"), a.get("id"), src))
            it["model"] = os.path.basename(src)
            it["scale"] = a.get("scale", 1)
            it.setdefault("fixed", True)
        else:
            notes.append("%s (%s: a look only)" % (a.get("id"), os.path.basename(src)))
            continue
        items.append(it)
    if items:
        scene["items"] = items
    return scene, notes


def world_of(env):
    """the world's options for MuJoCo (gravity, medium, wind), or None when it is the training default"""
    w = env.get("world") or {}
    out = {"gravity": [float(v) for v in (w.get("gravity") or [0, 0, -9.81])],
           "density": float(w.get("density", 0) or 0), "viscosity": float(w.get("viscosity", 0) or 0),
           "wind": [float(v) for v in (w.get("wind") or [0, 0, 0])]}
    if out == {"gravity": [0.0, 0.0, -9.81], "density": 0.0, "viscosity": 0.0, "wind": [0.0, 0.0, 0.0]}:
        return None
    return out


_load0 = rl_task.load


def load(text_or_dict, files=None, rule="warn", log=None):
    raw = json.loads(text_or_dict) if isinstance(text_or_dict, (str, bytes)) else text_or_dict
    eid = raw.get("environment") if isinstance(raw, dict) else None
    if eid and files is not None:
        env = find(files, eid)
        if env is None:
            raise ValueError("environment: no environment called %s among the files (env/%s/%s.env.json): wire the environments "
                             "(Project assets: env/*/*.env.json) into the Setup block, or choose another in the scenario's World." % (eid, eid, eid))
        raw = copy.deepcopy(raw)
        scene, notes = scene_of(env, files)
        if raw.get("scene") and log:
            log("%s: its world comes from the environment %s (%s); its own scene is set aside." % (raw.get("name") or "The scenario", env.get("title") or eid, eid))
        extra = (raw.get("scene_extra") or {}).get("items") or []
        if extra:
            scene["items"] = (scene.get("items") or []) + copy.deepcopy(extra)
        raw["scene"] = scene
        if "terrain" not in scene and any(c.get("term") == "terrain_levels" for c in raw.get("curriculum_terms") or []):
            # (rows of difficulty need a field of tiles: an environment without one keeps the scenario's other ramps)
            raw["curriculum_terms"] = [c for c in raw.get("curriculum_terms") or [] if c.get("term") != "terrain_levels"]
            if log:
                log("Environment %s has no field of tiles: the scenario's harder-rows curriculum is set aside." % eid)
        wo = world_of(env)
        if wo:
            raw["world"] = wo
            if wo["density"] > 0 and log:
                log("Environment %s: the medium's drag is simulated; buoyancy is not yet (in training)." % eid)
        raw["environment_title"] = env.get("title") or eid
        if notes and log:
            log("Environment %s: not in the physics: %s." % (eid, "; ".join(notes)))
    return _load0(raw, files, rule, log)


rl_task.load = load

try:
    import rl_model

    _build0 = rl_model.build

    def build(task, files, *a, **k):
        out = _build0(task, files, *a, **k)
        wo = (task or {}).get("world") if isinstance(task, dict) else None
        if wo:
            m = out[0] if isinstance(out, tuple) else out
            m.opt.gravity[:] = wo["gravity"]
            m.opt.density = wo["density"]
            m.opt.viscosity = wo["viscosity"]
            m.opt.wind[:] = wo["wind"]
        return out

    rl_model.build = build
except ImportError:      # (a block without the model builder)
    pass
