"""Robot Lab · recipes: training recipes that compose, and runs that can be replayed (2026-12-05).

A training scenario is three things put together: a ROBOT (lab/<robot>: its model, profile and motors), an ENVIRONMENT
(env/<id>/<id>.env.json: ground, objects, gravity, medium) and a RECIPE (what the robot reads, what it is asked, how it is
rewarded, what ends an attempt, what is randomized, how it gets harder, how it is trained). The robot and the environment
were already files of their own; this module makes the recipe one too, and lets recipes be built from other recipes.

── A recipe ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
recipes/<id>/<id>.recipe.json (esasim.recipe/1):

    {"format": "esasim.recipe/1", "id": "rough-terrain", "title": "...", "description": "...",
     "extends": ["velocity-locomotion"],                 recipes applied first, in order ("id" or "id@version")
     "requires": {"robot": {"groups": ["feet"], "sensors": ["lidar"]}, "environment": {"kind": ["islands"]}},
     "params": {"max_speed": {"default": 1.0, "unit": "m/s", "help": "..."}},   used as "${max_speed}" anywhere below
     "observations": {"policy": {"height_map": {"term": "height_map", "from": "lidar", "order": 80, ...}}, "critic": {...}},
     "conditions": {...}, "commands": {...},
     "rewards": {"feet_clearance": {"term": "feet_clearance", "weight": -2.0, "params": {...}}, "stand_still": null},
     "terminations": {...}, "events": {"reset": {...}, "interval": {...}, "startup": {...}},
     "curriculum_terms": {...}, "success": {...}, "training": {...}, "evaluation": {...}}

The lists of a task file (observations, rewards, terminations, events, curriculum terms) are written as dictionaries
keyed by a name, so a later recipe can change one term by its name, add terms, or take one out (null). Everything merges
the same way: a dictionary merges key by key, anything else (a number, a list, a string) replaces what was there, null
removes it. Order: an entry keeps the place it first had; "order" (a number) puts it elsewhere. The order of what the
policy reads is part of the policy: a recipe that changes it makes a policy that cannot continue from the old one.

── A scenario ───────────────────────────────────────────────────────────────────────────────────────────────────────────
A task file (lab/<robot>/tasks/<name>.task.json) may name its recipes instead of spelling everything out:

    {"format": "esasim.robot-task/1", "name": "go2-walk", "robot": {"file": "go2.xml"},
     "environment": "training-default",                  the environment (rl_envlib)
     "recipes": ["velocity-locomotion", "lidar-heightmap"],
     "params": {"max_speed": 1.0},
     "overrides": {"rewards": {"lin_vel_z_l2": {"weight": -2.0}}, "training": {"minutes": 45}},
     "description": "...", "tests": {...}}

It is compiled into the full task (the same file the training has always read) when it is loaded; the compiled task
names the exact versions it used ("recipe_lock"), so changing a recipe makes the policies trained on the old one out of
date. Task files that spell everything out are read as before.

── Versions ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
A recipe's version is the first 12 hex digits of the SHA-256 of its canonical JSON. "id@version" pins one: it is read
from recipes/<id>/history/<id>@<version>.recipe.json (the editor keeps every saved version there).

── Runs that can be replayed ────────────────────────────────────────────────────────────────────────────────────────────
Every training writes policies/<scenario>/run.lock.json (esasim.run-lock/1): the compiled task, the recipes' versions,
the environment's, and the SHA-256 of every file the training read (the library, the robot's model, profile and motors,
the objects, the environment, the policy it continued from), with a copy of each small one (and of the policy it
continued from) in store/<sha256>.<ext>, so a later run can put back exactly what this one had.
"""
import copy
import hashlib
import json
import os
import re
import time

RECIPE_FORMAT = "esasim.recipe/1"
LOCK_FORMAT = "esasim.run-lock/1"
NAMED = {          # the task's lists written as dictionaries keyed by name (path: inject the key as "name"?)
    ("observations", "*"): False,
    ("rewards",): True,
    ("terminations",): True,
    ("events", "*"): False,
    ("curriculum_terms",): False,
}
BODY = ("observations", "conditions", "commands", "rewards", "terminations", "events", "curriculum_terms", "success",
        "success_note", "training", "evaluation", "actions", "control", "scene_extra")
STORE_MAX = 6_000_000          # files up to this size are copied into the store (bytes)


# ── canonical JSON and versions ────────────────────────────────────────────────────────────────────────────────────
def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def version_of(obj):
    return hashlib.sha256(canonical(obj).encode("utf-8")).hexdigest()[:12]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ── finding recipes ────────────────────────────────────────────────────────────────────────────────────────────────
def find(files, ref):
    """the recipe ref ("id" or "id@version") among the files: (recipe, its path)"""
    rid, _, ver = str(ref).partition("@")
    names = {os.path.basename(p): p for p in files or []}
    want = "%s@%s.recipe.json" % (rid, ver) if ver else "%s.recipe.json" % rid
    p = names.get(want)
    if p is None and ver:
        # (the current file may be that version)
        cur = names.get("%s.recipe.json" % rid)
        if cur:
            with open(cur, encoding="utf-8") as fh:
                r = json.load(fh)
            if version_of(r) == ver:
                return r, cur
    if p is None:
        raise ValueError("recipes: no recipe %s among the files (recipes/%s/%s.recipe.json%s): wire the recipes "
                         "(Project assets: recipes/*/*.recipe.json, recipes/*/history/*) into the block." % (
                             ref, rid, rid, ", or its saved version in recipes/%s/history/" % rid if ver else ""))
    with open(p, encoding="utf-8") as fh:
        r = json.load(fh)
    if r.get("format") not in (None, RECIPE_FORMAT):
        raise ValueError("recipes: %s is %s, not a recipe." % (p, r.get("format")))
    if ver and version_of(r) != ver:
        raise ValueError("recipes: %s does not hold version %s of %s (its content is %s)." % (p, ver, rid, version_of(r)))
    return r, p


def chain(refs, files):
    """the recipes in the order they apply: each one's extends first (depth first, each once)"""
    out, seen = [], set()

    def visit(ref, stack):
        r, p = find(files, ref)
        rid = r.get("id") or str(ref).partition("@")[0]
        if rid in stack:
            raise ValueError("recipes: %s extends itself (%s)." % (rid, " > ".join(stack + [rid])))
        if rid in seen:
            return
        for parent in r.get("extends") or []:
            visit(parent, stack + [rid])
        seen.add(rid)
        out.append({"id": rid, "version": version_of(r), "path": p, "recipe": r})
    for ref in refs:
        visit(ref, [])
    return out


# ── merging ────────────────────────────────────────────────────────────────────────────────────────────────────────
def _merge(dst, src, origin, prov, path):
    for k, val in src.items():
        p = path + (k,)
        if val is None:
            dst.pop(k, None)
            prov[p] = origin + " (removed)"
            continue
        if isinstance(val, dict) and isinstance(dst.get(k), dict):
            _merge(dst[k], val, origin, prov, p)
        else:
            dst[k] = copy.deepcopy(val)
            prov[p] = origin
    return dst


def body_of(recipe):
    return {k: recipe[k] for k in BODY if k in recipe}


def compose(layers):
    """[(origin, body), ...] merged in order: (merged body, provenance {path: origin})"""
    acc, prov = {}, {}
    for origin, body in layers:
        _merge(acc, copy.deepcopy(body), origin, prov, ())
    return acc, prov


_PARAM = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def substitute(obj, params):
    """"${name}" replaced by the param's value (a whole string that is one "${name}" takes the value itself)"""
    if isinstance(obj, dict):
        return {k: substitute(v, params) for k, v in obj.items()}
    if isinstance(obj, list):
        return [substitute(v, params) for v in obj]
    if isinstance(obj, str):
        m = _PARAM.fullmatch(obj)
        if m:
            if m.group(1) not in params:
                raise ValueError("recipes: the param %s is used but has no value (give it a default in the recipe, or a value in the scenario's params)." % m.group(1))
            return copy.deepcopy(params[m.group(1)])
        return _PARAM.sub(lambda mm: str(params[mm.group(1)]) if mm.group(1) in params else mm.group(0), obj)
    return obj


def _named_list(d, inject):
    """a dictionary of named entries as the task's list: by "order", else in the order they were first written"""
    items = [(k, v) for k, v in d.items() if v is not None]
    pos = {k: i for i, (k, _) in enumerate(items)}
    items.sort(key=lambda kv: (float(kv[1].get("order", 1e9)) if isinstance(kv[1], dict) else 1e9, pos[kv[0]]))
    out = []
    for k, v in items:
        v = copy.deepcopy(v)
        if isinstance(v, dict):
            v.pop("order", None)
            v.setdefault("term", k)
            if inject and k != v.get("term") and "name" not in v:
                v["name"] = k
        out.append(v)
    return out


def to_task_lists(body):
    """the merged body with its named dictionaries turned into the task file's lists"""
    out = copy.deepcopy(body)
    for path, inject in NAMED.items():
        if path[0] not in out or not isinstance(out[path[0]], dict):
            continue
        if len(path) == 1:
            out[path[0]] = _named_list(out[path[0]], inject)
        else:
            out[path[0]] = {g: (_named_list(v, inject) if isinstance(v, dict) else v) for g, v in out[path[0]].items()}
    return out


# ── what a recipe needs ────────────────────────────────────────────────────────────────────────────────────────────
def check_requires(links, profile, env):
    """problems (sentences) when the robot or the environment lacks what a recipe needs"""
    bad = []
    pr = profile or {}
    groups = set((pr.get("joint_groups") or {}).keys()) | {k for k in (pr.get("body") or {}) if not k.endswith("_note")}
    sensors = set()
    for s in pr.get("sensors") or []:
        if isinstance(s, dict):
            sensors |= {str(s.get(k)) for k in ("id", "type") if s.get(k)}
        else:
            sensors.add(str(s))
    ek = None
    if env is not None:
        ek = env.get("kind") or ("islands" if (env.get("ground") or {}).get("kind") == "terrain" else "open")
    for L in links:
        req = L["recipe"].get("requires") or {}
        rr = req.get("robot") or {}
        for g in rr.get("groups") or []:
            if profile is not None and groups and g not in groups:
                bad.append("%s needs the robot's %s (a group of its profile)" % (L["id"], g))
        for s in rr.get("sensors") or []:
            if profile is not None and sensors and not any(s in x for x in sensors):
                bad.append("%s needs a %s on the robot" % (L["id"], s))
        er = req.get("environment") or {}
        kinds = er.get("kind") or []
        if kinds and ek is not None and ek not in kinds:
            bad.append("%s needs an environment of kind %s (this one is %s)" % (L["id"], " or ".join(kinds), ek))
    return bad


# ── compiling a scenario ───────────────────────────────────────────────────────────────────────────────────────────
def compile_scenario(raw, files, profile=None, env=None):
    """a task file that names recipes, compiled into the full task file: (task, provenance)"""
    refs = raw.get("recipes") or []
    if isinstance(refs, str):
        refs = [refs]
    links = chain(refs, files)
    params = {}
    for L in links:
        for k, spec in (L["recipe"].get("params") or {}).items():
            params[k] = spec.get("default") if isinstance(spec, dict) else spec
    params.update(raw.get("params") or {})
    layers = [("%s@%s" % (L["id"], L["version"]), body_of(L["recipe"])) for L in links]
    if raw.get("overrides"):
        layers.append(("scenario", raw["overrides"]))
    body, prov = compose(layers)
    body = substitute(body, params)
    bad = check_requires(links, profile, env)
    if bad:
        raise ValueError("recipes: " + "; ".join(bad) + ".")
    task = to_task_lists(body)
    for k, v in raw.items():
        if k in ("recipes", "params", "overrides"):
            continue
        task[k] = copy.deepcopy(v)
    descs = [L["recipe"].get("description") for L in links if L["recipe"].get("description")]
    if not task.get("description") and descs:
        task["description"] = " ".join(descs)
    task["recipe_lock"] = [{"id": L["id"], "version": L["version"]} for L in links]
    task["recipe_params"] = params
    return task, prov


def provenance_rows(prov):
    """the provenance as rows (path, origin), for the editors"""
    return [{"path": ".".join(str(x) for x in p), "from": o} for p, o in sorted(prov.items())]


# ── hooking into the library ───────────────────────────────────────────────────────────────────────────────────────
def _profile_and_env(raw, files):
    prof = env = None
    names = {os.path.basename(p): p for p in files or []}
    rf = os.path.basename(str((raw.get("robot") or {}).get("file") or ""))
    stem = rf[:-4] if rf.endswith(".xml") else rf
    for want, kind in (("%s.profile.json" % stem, "p"), ("%s.env.json" % raw.get("environment"), "e")):
        p = names.get(want)
        if p:
            try:
                with open(p, encoding="utf-8") as fh:
                    j = json.load(fh)
            except (OSError, ValueError):
                continue
            if kind == "p":
                prof = j
            else:
                env = j
    return prof, env


def install():
    import rl_task
    if getattr(rl_task, "_recipes_installed", False):
        return
    load0 = rl_task.load

    def load(text_or_dict, files=None, rule="warn", log=None):
        raw = json.loads(text_or_dict) if isinstance(text_or_dict, (str, bytes)) else text_or_dict
        if isinstance(raw, dict) and raw.get("recipes"):
            if files is None:
                raise ValueError("recipes: this scenario is made of recipes, which only a block given the project's files can read.")
            prof, env = _profile_and_env(raw, files)
            raw, _ = compile_scenario(raw, files, prof, env)
            if log:
                log("%s: compiled from the recipes %s." % (raw.get("name") or "The scenario",
                                                          " + ".join("%s@%s" % (x["id"], x["version"]) for x in raw["recipe_lock"])))
        return load0(raw, files, rule, log)
    rl_task.load = load
    rl_task._recipes_installed = True
    # the recipes' versions and params are bookkeeping: what they put in the task is in its fingerprint already, so a
    # scenario rewritten as recipes that compile to the same task keeps its policies up to date
    digest0 = getattr(rl_task, "digest", None)

    def digest(task):
        if isinstance(task, dict) and ("recipe_lock" in task or "recipe_params" in task):
            task = {k: v for k, v in task.items() if k not in ("recipe_lock", "recipe_params")}
        return digest0(task)
    if digest0 is not None:
        rl_task.digest = digest

    try:
        import rl_train
    except ImportError:
        return
    train0 = rl_train.train

    def train(ctx, task, files, overrides=None, start_from=None):
        try:
            write_lock(ctx, task, files, overrides, start_from)
        except Exception as e:      # noqa: BLE001  (the record must never stop a training)
            try:
                ctx.log("The run's lock file could not be written: %s" % e)
            except Exception:      # noqa: BLE001
                pass
        return train0(ctx, task, files, overrides, start_from=start_from)
    rl_train.train = train


# ── the run's lock file ────────────────────────────────────────────────────────────────────────────────────────────
def _role(path, task, used_props):
    b = os.path.basename(path)
    if b.endswith(".py"):
        return "library"
    if b.endswith(".recipe.json"):
        return "recipe"
    if b.endswith(".env.json"):
        return "environment"
    if b.endswith(".task.json"):
        return "scenario"
    if b.endswith(".actuator.json"):
        return "motor"
    if b.endswith(".prop.json") or b in used_props:
        return "object"
    if b.endswith((".profile.json", ".robot.json", ".parts.json")) or "/robots/" in path.replace("\\", "/"):
        return "robot"
    if "/components/" in path.replace("\\", "/"):
        return "part"
    return None


def inputs_of(task, files, start_from=None):
    """the files a training of this task reads: [(path, role)]"""
    txt = canonical(task)
    used = set(re.findall(r"[A-Za-z0-9_.-]+\.(?:prop\.json|glb|obj|stl)", txt))
    rf = os.path.basename(str((task.get("robot") or {}).get("file") or ""))
    stem = rf[:-4] if rf.endswith(".xml") else rf
    recipes = {"%s.recipe.json" % x["id"] for x in task.get("recipe_lock") or []} | \
              {"%s@%s.recipe.json" % (x["id"], x["version"]) for x in task.get("recipe_lock") or []}
    env = "%s.env.json" % task.get("environment") if task.get("environment") else None
    out = []
    for p in files or []:
        b = os.path.basename(p)
        rp = p.replace("\\", "/")
        keep = (b.endswith(".py") and b.startswith("rl_")) or b in recipes or b == env or b in used \
            or b == "%s.task.json" % task.get("name") \
            or (stem and (b == rf or b.startswith(stem + ".") or b.startswith(stem + "__") or "/robots/%s/" % stem in rp)) \
            or b.endswith(".actuator.json") or "/components/" in rp
        if keep:
            out.append((p, _role(p, task, used) or "robot"))
    if start_from and os.path.exists(start_from):
        out.append((start_from, "start policy"))
    return out


def _rel(path):
    rp = path.replace("\\", "/")
    for key in ("/lab/", "/env/", "/recipes/", "/lib/"):
        i = rp.find(key)
        if i >= 0:
            return rp[i + 1:]
    return os.path.basename(rp)


def write_lock(ctx, task, files, overrides=None, start_from=None):
    """policies/<scenario>/run.lock.json and the store's copies"""
    import platform
    import sys
    name = task.get("name") or "scenario"
    rows, stored = [], 0
    for p, role in inputs_of(task, files, start_from):
        try:
            sha = sha256_file(p)
            size = os.path.getsize(p)
        except OSError:
            continue
        ext = ".".join(os.path.basename(p).split(".")[1:]) or "bin"
        row = {"path": _rel(p), "role": role, "sha256": sha, "bytes": size, "stored": None}
        if size <= STORE_MAX:
            dest = "store/%s.%s" % (sha, ext)
            out = ctx.output("out", dest)
            if not os.path.exists(out):
                import shutil
                shutil.copyfile(p, out)
                stored += 1
            row["stored"] = dest
        rows.append(row)
    vers = {}
    for mod in ("torch", "mujoco", "mujoco_warp", "warp", "numpy"):
        m = sys.modules.get(mod)
        if m is not None:
            vers[mod] = str(getattr(m, "__version__", "?"))
    lock = {"format": LOCK_FORMAT, "scenario": name, "time": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
            "recipes": task.get("recipe_lock") or [], "recipe_params": task.get("recipe_params") or {},
            "environment": task.get("environment"), "task_version": version_of(task),
            "settings": {k: v for k, v in (overrides or {}).items() if isinstance(v, (str, int, float, bool)) or v is None},
            "start_from": next(({"path": r["path"], "sha256": r["sha256"], "stored": r["stored"]} for r in rows if r["role"] == "start policy"), None),
            "files": sorted(rows, key=lambda r: (r["role"], r["path"])), "task": task,
            "platform": dict(vers, python=platform.python_version())}
    with open(ctx.output("out", "policies/%s/run.lock.json" % name), "w", encoding="utf-8") as fh:
        json.dump(lock, fh, indent=1, ensure_ascii=False)
    try:
        ctx.log("Run lock: policies/%s/run.lock.json (%d files read, %d new copies in store/; task version %s%s)." % (
            name, len(rows), stored, lock["task_version"],
            ", recipes " + " + ".join("%s@%s" % (x["id"], x["version"]) for x in lock["recipes"]) if lock["recipes"] else ""))
    except Exception:      # noqa: BLE001
        pass
    return lock


install()
