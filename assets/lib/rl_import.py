"""Robot Lab · bringing any robot in: a MuJoCo (MJCF) or URDF file with its meshes, a zip of them, a robot copied from
the EsaSim marketplace, or a USD from NVIDIA's Isaac Sim catalog (rl_usd); then a profile written from the robot's own
structure, and first scenarios to train, so a new robot can be checked and trained without writing anything.

    gather(paths, work, log); kind, root = find_root(work)   the robot's files in one folder, and its robot file
    xml, files, notes, m = prepare(kind, root, work, name, opts, log)   one MJCF, its files beside it, servos on its joints
    prof, info = auto_profile(mjm, model_file, name, opts) what the robot is: base, legs and feet, end effector and fingers,
                                                           joint groups, default pose, motors, sensors, observations
    tasks = starter_tasks(prof, info, rid)                 scenarios to start from: stand and walk (legged robots), reach,
                                                           lift and place, or push (arms), in curriculum order

Nothing here assumes a humanoid: the kind of robot is read from the model (a free base or a fixed one; the bodies that
touch the ground first; fingers that close on something).
"""
import copy
import json
import math
import os
import re
import shutil
import xml.etree.ElementTree as ET

MESH_EXT = (".stl", ".obj", ".msh")
CONVERT_EXT = (".dae", ".ply", ".glb", ".gltf", ".off")
TEXTURE_EXT = (".png", ".jpg", ".jpeg")
LEG_WORDS = ("foot", "feet", "ankle", "toe", "sole", "calf", "shin", "leg", "knee", "paw")
EE_WORDS = ("tcp", "end_effector", "endeffector", "ee_link", "ee", "tool0", "tool", "flange", "gripper", "hand", "grasp", "attachment", "wrist_3", "palm")
FINGER_WORDS = ("finger", "jaw", "pad", "knuckle", "claw", "thumb", "pinch")
WHEEL_WORDS = ("wheel", "tire", "tyre", "track", "roller")
CASTER_WORDS = ("caster", "castor", "swivel", "omni_ball", "ball_wheel")


def wheels_of(m, d=None):
    """(driven, passive): joint ids of the wheels a robot rolls on. A wheel is a hinge that turns without limit, about
    an axis lying roughly flat, on a round body (a cylinder, sphere or ellipsoid, or a body named like a wheel).
    Casters (named so, or turning about an upright axis) roll freely: passive, not driven."""
    import mujoco
    import numpy as np
    if d is None:
        d = mujoco.MjData(m)
        if m.nkey:
            d.qpos[:] = m.key_qpos[0]
        mujoco.mj_kinematics(m, d)
    driven, passive = [], []
    # wheels touch the ground: their lowest point is near the robot's lowest point
    lows = {b: _low_point(m, d, b) for b in range(1, m.nbody)}
    zmin = min([z for z in lows.values() if z is not None] or [0.0])
    for j in range(m.njnt):
        if int(m.jnt_type[j]) != int(mujoco.mjtJoint.mjJNT_HINGE):
            continue
        if m.jnt_limited[j] and float(m.jnt_range[j][1] - m.jnt_range[j][0]) < 2 * math.pi - 1e-3:
            continue
        b = int(m.jnt_bodyid[j])
        nm = ((mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or "") + " " + (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "")).lower()
        round_geom = any(int(m.geom_bodyid[g]) == b and int(m.geom_type[g]) in (2, 4, 5) for g in range(m.ngeom))
        if not (round_geom or any(w in nm for w in WHEEL_WORDS + CASTER_WORDS)):
            continue
        low = min([z for c, z in lows.items() if z is not None and b in _ancestors(m, c)] or [1e9])
        if low > zmin + 0.03:
            continue
        ax = np.array(d.xaxis[j])
        upright = abs(float(ax[2])) > 0.7
        if any(w in nm for w in CASTER_WORDS) or upright:
            passive.append(j)
        else:
            driven.append(j)
    return driven, passive


def _wheel_radius(m, j):
    b = int(m.jnt_bodyid[j])
    r = [float(m.geom_size[g][0]) if int(m.geom_type[g]) in (2, 5) else float(max(m.geom_aabb[g][3:])) for g in range(m.ngeom) if int(m.geom_bodyid[g]) == b]
    return max([x for x in r if x > 0] or [0.05])


def _safe(s):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(s)).strip("_") or "robot"


# ── sources ──────────────────────────────────────────────────────────────────────────────────────────────────────────
def gather(paths, work, log):
    """the source files in one folder tree: zips extracted (their folders kept), marketplace names cleaned
    (name_123456789.ext -> name.ext, and inside the text files too). Returns the folder."""
    import zipfile
    os.makedirs(work, exist_ok=True)
    codes = set()
    for p in paths:
        m = re.match(r"^.+?_(\d{9})(\..+|)$", os.path.basename(p))
        if m:
            codes.add(m.group(1))
    for p in paths:
        b = os.path.basename(p)
        if b.lower().endswith(".zip"):
            with zipfile.ZipFile(p) as z:
                for zi in z.infolist():
                    if zi.is_dir() or ".." in zi.filename.replace("\\", "/").split("/"):
                        continue
                    dst = os.path.join(work, zi.filename)
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    with z.open(zi) as src, open(dst, "wb") as out:
                        shutil.copyfileobj(src, out)
            log("Unpacked %s." % b)
            continue
        for c in codes:
            b = b.replace("_" + c, "")
        shutil.copyfile(p, os.path.join(work, b))
    if codes:
        for dp, _, fns in os.walk(work):
            for fn in fns:
                if fn.lower().endswith((".xml", ".json", ".urdf", ".md")):
                    fp = os.path.join(dp, fn)
                    try:
                        with open(fp, encoding="utf-8") as fh:
                            t = fh.read()
                    except UnicodeDecodeError:
                        continue
                    t2 = t
                    for c in codes:
                        t2 = t2.replace("_" + c, "")
                    if t2 != t:
                        with open(fp, "w", encoding="utf-8") as fh:
                            fh.write(t2)
        log("Marketplace files (code %s): their names cleaned." % ", ".join(sorted(codes)))
    _unpack_glb_meshes(work, log)
    return work


def _unpack_glb_meshes(work, log):
    """a marketplace robot's meshes packed in <model>.meshes.glb: written back as the files the model names"""
    for dp, _, fns in os.walk(work):
        for fn in fns:
            if not fn.endswith(".meshes.glb"):
                continue
            try:
                import trimesh
                sc = trimesh.load(os.path.join(dp, fn), force="scene")
                k = 0
                for nm, g in sc.geometry.items():
                    out = os.path.join(dp, nm if os.path.splitext(nm)[1].lower() in MESH_EXT else nm + ".stl")
                    if not os.path.exists(out):
                        g.export(out)
                        k += 1
                log("%d meshes unpacked from %s." % (k, fn))
            except Exception as e:      # noqa: BLE001
                log("Could not unpack %s (%s): the model's own mesh files are used." % (fn, e))


def find_root(work):
    """the robot file: an MJCF with a worldbody that no other file includes, else a URDF, else a USD"""
    xmls, urdfs, usds, included = [], [], [], set()
    for dp, _, fns in os.walk(work):
        for fn in fns:
            fp = os.path.join(dp, fn)
            low = fn.lower()
            if low.endswith(".urdf") or low.endswith(".xacro"):
                urdfs.append(fp)
            elif low.endswith((".usd", ".usda", ".usdc", ".usdz")):
                usds.append(fp)
            elif low.endswith(".xml"):
                try:
                    r = ET.parse(fp).getroot()
                except ET.ParseError:
                    continue
                if r.tag == "mujoco":
                    for inc in r.iter("include"):
                        included.add(os.path.normcase(os.path.abspath(os.path.join(dp, inc.get("file", "")))))
                    if r.find("worldbody") is not None:
                        xmls.append(fp)
                elif r.tag == "robot":
                    urdfs.append(fp)
    tops = [x for x in xmls if os.path.normcase(os.path.abspath(x)) not in included]
    # the file with the most joints (the whole robot, not a hand or a part of it); a scene file that includes the robot
    # is a fine root too, but the robot's own file is preferred
    def joints(f):
        try:
            import mujoco
            mm = mujoco.MjModel.from_xml_path(f)
            moving = sum(1 for j in range(mm.njnt) if int(mm.jnt_type[j]) in (2, 3))
            free = sum(1 for j in range(mm.njnt) if int(mm.jnt_type[j]) == 0)
            return moving - 0.5 * max(0, free - 1) - (0.25 if "mjx" in os.path.basename(f).lower() else 0)
        except Exception:      # noqa: BLE001
            return -1
    nj = {f: joints(f) for f in tops}
    tops = [f for f in tops if nj[f] >= 0] or tops
    tops.sort(key=lambda f: (-nj.get(f, 0), os.path.basename(f).lower().startswith("scene"), f.count(os.sep), len(f)))
    if tops:
        return "mjcf", tops[0]
    if urdfs:
        urdfs.sort(key=lambda f: (f.lower().endswith(".xacro"), f.count(os.sep), len(f)))
        return "urdf", urdfs[0]
    if usds:
        usds.sort(key=lambda f: (f.count(os.sep), "payload" in f.lower(), len(f)))
        return "usd", usds[0]
    raise ValueError("No robot file among the files: give a MuJoCo file (.xml with a worldbody), a URDF (.urdf) or a USD, with its meshes (or all of it in a zip).")


def _index(work):
    idx = {}
    for dp, _, fns in os.walk(work):
        for fn in fns:
            idx.setdefault(fn.lower(), os.path.join(dp, fn))
    return idx


def _convert_mesh(src, dst_dir, log):
    """a mesh MuJoCo cannot read (DAE, PLY, GLB…) as an OBJ"""
    try:
        import trimesh
        m = trimesh.load(src, force="mesh")
        out = os.path.join(dst_dir, os.path.splitext(os.path.basename(src))[0] + ".obj")
        m.export(out)
        return out
    except Exception as e:      # noqa: BLE001
        log("  could not convert %s to OBJ: %s" % (os.path.basename(src), e))
        return None


# ── URDF to MJCF ─────────────────────────────────────────────────────────────────────────────────────────────────────
def _urdf_to_mjcf(urdf, work, log):
    import mujoco
    if urdf.lower().endswith(".xacro"):
        raise ValueError("%s is a xacro file: run xacro to make a .urdf first (xacro %s > robot.urdf), then import that." % (os.path.basename(urdf), os.path.basename(urdf)))
    flat = os.path.join(work, "_urdf_meshes")
    os.makedirs(flat, exist_ok=True)
    idx = _index(work)
    tree = ET.parse(urdf)
    root = tree.getroot()
    for mesh in root.iter("mesh"):
        fn = mesh.get("filename") or ""
        base = os.path.basename(fn.replace("package://", "").replace("file://", ""))
        src = idx.get(base.lower())
        if not src:
            log("  mesh %s not found among the files: left out" % fn)
            continue
        if base.lower().endswith(CONVERT_EXT):
            conv = _convert_mesh(src, flat, log)
            if not conv:
                continue
            base = os.path.basename(conv)
        else:
            shutil.copyfile(src, os.path.join(flat, base))
        mesh.set("filename", base)
    # drop meshes that were not found (MuJoCo refuses a model with a missing file)
    for link in root.iter("link"):
        for tag in ("visual", "collision"):
            for el in list(link.findall(tag)):
                m = el.find("geometry/mesh")
                if m is not None and not os.path.exists(os.path.join(flat, m.get("filename", ""))):
                    link.remove(el)
    mj = root.find("mujoco")
    if mj is None:
        mj = ET.SubElement(root, "mujoco")
    comp = mj.find("compiler")
    if comp is None:
        comp = ET.SubElement(mj, "compiler")
    comp.set("meshdir", flat)
    comp.set("strippath", "true")
    comp.set("discardvisual", "false")
    comp.set("balanceinertia", "true")
    comp.set("fusestatic", "false")
    out = os.path.join(work, "_from_urdf.urdf")
    tree.write(out)
    m = mujoco.MjModel.from_xml_path(out)
    mj_path = os.path.join(work, "_from_urdf.xml")
    mujoco.mj_saveLastXML(mj_path, m)
    log("URDF read: %d bodies, %d joints." % (m.nbody - 1, m.njnt))
    return mj_path, flat


# ── the robot file, made ready ───────────────────────────────────────────────────────────────────────────────────────
def _hold_torque(m, d, j):
    """the torque (N m) or force (N) a joint needs to hold what hangs from it against gravity, in the default pose"""
    import numpy as np
    b = int(m.jnt_bodyid[j])
    M = float(m.body_subtreemass[b])
    ax = np.array(d.xaxis[j])
    if int(m.jnt_type[j]) == 2:          # slide
        return M * 9.81 * max(0.2, abs(ax[2])) + 2.0
    r = np.array(d.subtree_com[b]) - np.array(d.xanchor[j])
    tq = np.cross(r, np.array([0.0, 0.0, -M * 9.81]))
    return abs(float(tq @ ax)) + 0.5


def prepare(kind, root, work, name, opts, log):
    """(xml text, {file name in the output: source path}, notes): the robot as one MJCF whose files sit beside it, named
    <name>__<file> so robots in one project never share a file name; joints driven by position servos"""
    import mujoco
    notes = []
    if kind == "urdf":
        root, _ = _urdf_to_mjcf(root, work, log)
    m0 = mujoco.MjModel.from_xml_path(root)          # (includes and defaults resolved by MuJoCo itself)
    tmp = os.path.join(work, "_saved.xml")
    mujoco.mj_saveLastXML(tmp, m0)
    x = ET.parse(tmp).getroot()
    x.set("model", name)
    src_dir = os.path.dirname(root)
    comp = x.find("compiler")
    if comp is None:
        comp = ET.SubElement(x, "compiler")
    dirs = [src_dir] + [os.path.join(src_dir, comp.get(k)) for k in ("meshdir", "texturedir", "assetdir") if comp.get(k)]
    dirs += [comp.get(k) for k in ("meshdir", "texturedir", "assetdir") if comp.get(k) and os.path.isabs(comp.get(k))]
    for k in ("meshdir", "texturedir", "assetdir"):
        comp.attrib.pop(k, None)
    comp.set("meshdir", ".")
    comp.set("texturedir", ".")
    idx = _index(work)
    files = {}
    for el in x.iter():
        f = el.get("file")
        if not f or el.tag not in ("mesh", "texture", "hfield", "skin"):
            continue
        src = next((os.path.join(d, f) for d in dirs if os.path.exists(os.path.join(d, f))), None) or idx.get(os.path.basename(f).lower())
        if not src:
            raise ValueError("The robot file names %s, which is not among the files." % f)
        if src.lower().endswith(CONVERT_EXT):
            src = _convert_mesh(src, work, log) or src
        nm = "%s__%s" % (name, os.path.basename(src))
        files[nm] = src
        el.set("file", nm)
    # a robot that moves about needs a free base; an arm stays bolted down
    wb = x.find("worldbody")
    bodies = [b for b in wb.findall("body")]
    has_free = any(j.tag == "freejoint" or (j.tag == "joint" and j.get("type") == "free") for b in bodies for j in list(b))
    want = str(opts.get("base") or "auto").lower()
    if want == "auto":
        want = "floating" if has_free or _looks_legged(m0) else "fixed"
        notes.append("base: %s (%s)" % (want, "the file has a free joint" if has_free else "read from its shape: say fixed or floating to change it"))
    if want == "floating" and not has_free and bodies:
        main = max(bodies, key=lambda b: sum(1 for _ in b.iter("body")))
        fj = ET.Element("freejoint", name="floating_base")
        main.insert(0, fj)
        notes.append("added a free joint to %s: the robot moves about" % (main.get("name") or "its base"))
        for key in x.iter("key"):
            if key.get("qpos"):
                p = main.get("pos", "0 0 0")
                key.set("qpos", "%s 1 0 0 0 %s" % (p, key.get("qpos")))
            for a in ("qvel",):
                if key.get(a):
                    key.set(a, "0 0 0 0 0 0 " + key.get(a))
    if want == "fixed" and has_free:
        for b in bodies:
            for j in list(b):
                if j.tag == "freejoint" or (j.tag == "joint" and j.get("type") == "free"):
                    b.remove(j)
        for key in x.iter("key"):
            for a in ("qpos", "qvel"):
                if key.get(a):
                    v = key.get(a).split()
                    key.set(a, " ".join(v[7 if a == "qpos" else 6:]))
        notes.append("removed the free joint: the robot is bolted down")
    _actuate(x, m0, log, notes)
    xml = ET.tostring(x, encoding="unicode")
    # check that it compiles, with its files beside it
    chk = os.path.join(work, "_check")
    shutil.rmtree(chk, ignore_errors=True)
    os.makedirs(chk)
    for nm, src in files.items():
        shutil.copyfile(src, os.path.join(chk, nm))
    with open(os.path.join(chk, name + ".xml"), "w", encoding="utf-8") as fh:
        fh.write(xml)
    m = mujoco.MjModel.from_xml_path(os.path.join(chk, name + ".xml"))
    return xml, files, notes, m


def _looks_legged(m):
    """a robot that moves about by itself: on legs, or on wheels"""
    import mujoco
    if len(wheels_of(m)[0]) >= 2:
        return True
    names = " ".join((mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "").lower() for b in range(m.nbody))
    return sum(names.count(w) for w in LEG_WORDS) >= 2


def _actuate(x, m, log, notes):
    """every hinge or slide joint driven by a position servo: actuators of other kinds (torque motors, velocity, a
    tendon) are replaced, joints with none get one; gains from the load each joint holds (m: the robot as compiled)"""
    import mujoco
    d = mujoco.MjData(m)
    if m.nkey:
        d.qpos[:] = m.key_qpos[0]
    mujoco.mj_forward(m, d)
    act = x.find("actuator")
    if act is None:
        act = ET.SubElement(x, "actuator")
    tendons = {}
    for t in x.iter("fixed"):
        tendons[t.get("name")] = [j.get("joint") for j in t.findall("joint")]
    driven, keep, replaced_tendons = set(), [], set()
    wdrv, wpas = wheels_of(m, d)
    wheel_names = {m.joint(j).name for j in wdrv}
    caster_names = {m.joint(j).name for j in wpas}
    servo = []
    for i in range(m.nu):
        g, b = m.actuator_gainprm[i], m.actuator_biasprm[i]
        servo.append(int(m.actuator_trntype[i]) == int(mujoco.mjtTrn.mjTRN_JOINT) and int(m.actuator_biastype[i]) == int(mujoco.mjtBias.mjBIAS_AFFINE)
                     and g[0] > 0 and abs(b[1] + g[0]) < 1e-6 * max(1.0, g[0]))
    for i, a in enumerate(list(act)):
        jn = a.get("joint")
        if jn and jn in wheel_names and a.tag == "velocity":
            driven.add(jn)
            keep.append(a)
            continue
        if jn and jn not in wheel_names and jn not in caster_names and (a.tag == "position" or (i < len(servo) and servo[i] and len(list(act)) == m.nu)):
            driven.add(jn)
            keep.append(a)
            continue
        act.remove(a)
        if a.get("tendon") and tendons.get(a.get("tendon")) and set(tendons[a.get("tendon")]) <= wheel_names:
            notes.append("the actuator %s drove the wheels through the tendon %s: now each wheel has its own velocity servo" % (a.get("name") or "", a.get("tendon")))
        elif a.get("tendon") and tendons.get(a.get("tendon")):
            replaced_tendons.add(a.get("tendon"))
            notes.append("the actuator %s drove the tendon %s: now a position servo on one of its joints (the others follow it)" % (a.get("name") or "", a.get("tendon")))
        elif jn:
            notes.append("the %s actuator on %s: now a %s servo" % (a.tag, jn, "velocity" if jn in wheel_names else "position") if jn not in caster_names else "the %s actuator on %s: removed (a caster rolls freely)" % (a.tag, jn))
    joints = [m.joint(j) for j in range(m.njnt) if int(m.jnt_type[j]) in (2, 3)]
    # joints that equality constraints make follow another (a gripper's second finger): not driven
    followers, coupled = set(), set()
    for e in range(m.neq):
        if int(m.eq_type[e]) == int(mujoco.mjtEq.mjEQ_JOINT) and int(m.eq_obj2id[e]) >= 0:
            a1, a2 = m.joint(int(m.eq_obj1id[e])).name, m.joint(int(m.eq_obj2id[e])).name
            followers.add(a1)            # joint1 = f(joint2): joint1 follows
            coupled.add(frozenset((a1, a2)))
    # a tendon-driven gripper or telescope: one of its joints is driven (one that follows no other), the others follow
    # it, through the file's equality constraints or through ones added here
    parent = {}

    def root_of(j):
        while parent.get(j, j) != j:
            j = parent[j]
        return j
    for pair in coupled:
        a1, a2 = tuple(pair) if len(pair) == 2 else (next(iter(pair)),) * 2
        parent[root_of(a1)] = root_of(a2)
    eq = None
    for tn, js in tendons.items():
        if tn in replaced_tendons and len(js) > 1:
            lead = next((j for j in js if j not in followers), js[0])
            if lead != js[0]:
                notes.append("the tendon %s: its joint %s is the one driven (the others follow it)" % (tn, lead))
            for jo in js:
                if jo != lead and root_of(jo) != root_of(lead):
                    if eq is None:
                        eq = x.find("equality")
                        if eq is None:
                            eq = ET.SubElement(x, "equality")
                    ET.SubElement(eq, "joint", joint1=jo, joint2=lead, polycoef="0 1 0 0 0")
                    followers.add(jo)
                    parent[root_of(jo)] = root_of(lead)
                    notes.append("%s now follows %s (as the tendon %s made it)" % (jo, lead, tn))
    # springy joints the file leaves without a motor (a compliant fingertip, a suspension) stay passive
    had = {m.joint(int(m.actuator_trnid[i][0])).name for i in range(m.nu) if int(m.actuator_trntype[i]) == int(mujoco.mjtTrn.mjTRN_JOINT)}
    for jt in joints:
        if float(m.jnt_stiffness[jt.id]) > 0 and jt.name not in had and jt.name not in driven:
            followers.add(jt.name)
            notes.append("%s is springy and has no motor in the file: left passive" % jt.name)
    # a robot that stands on its legs: every joint can carry a share of its weight
    support = 0.0
    if m.njnt and int(m.jnt_type[0]) == 0:
        b0 = int(m.jnt_bodyid[0])
        lows = [z for z in (_low_point(m, d, b) for b in range(1, m.nbody)) if z is not None]
        bh = float(d.xpos[b0][2]) - (min(lows) if lows else 0.0)
        support = float(m.body_subtreemass[b0]) * 9.81 * max(0.05, bh) / 4.0
    # wheels: driven by speed (a velocity servo: the policy asks for a turning speed), casters roll freely
    followers |= caster_names
    if wheel_names - driven:
        total = float(sum(m.body_mass))
        nw = max(2, len(wdrv))
        for j in wdrv:
            jn = m.joint(j).name
            if jn in driven or not jn:
                continue
            r = _wheel_radius(m, j)
            vmax = min(60.0, max(5.0, 2.0 / r))                       # about 2 m/s at the rim
            eff = max(0.5, 1.2 * total * 9.81 * r / nw)               # enough to climb a slope, or slip
            kv = max(0.05, eff / 2.0)                                 # full torque 2 rad/s off the asked speed
            ET.SubElement(act, "velocity", name=jn, joint=jn, kv="%.4g" % kv, ctrllimited="true", ctrlrange="%.4g %.4g" % (-vmax, vmax),
                          forcelimited="true", forcerange="%.4g %.4g" % (-eff, eff))
            driven.add(jn)
        notes.append("%d wheels driven by speed (velocity servos: the policy sets how fast each turns)%s" % (
            len(wheel_names), ("; %d casters roll freely" % len(caster_names)) if caster_names else ""))
    added = 0
    for jt in joints:
        if jt.name in driven or jt.name in followers or not jt.name:
            continue
        j = jt.id
        hold = _hold_torque(m, d, j)
        slide = int(m.jnt_type[j]) == 2
        kp = max(hold / (0.01 if slide else 0.05), 100.0 if slide else 5.0)
        kp = min(kp, 2000.0)
        kv = max(0.1, 0.03 * kp) if not slide else max(1.0, 0.05 * kp)
        eff = max(3.0 * hold, 0.5 * kp * (0.02 if slide else 0.3), 20.0 if slide else 2.0, 0.0 if slide else support)
        if support and not slide:
            kp = min(max(kp, eff / 0.25), 2000.0)
            kv = max(0.1, 0.03 * kp)
        a = {"name": jt.name, "joint": jt.name, "kp": "%.4g" % kp, "kv": "%.4g" % kv, "forcerange": "%.4g %.4g" % (-eff, eff)}
        if m.jnt_limited[j]:
            a.update(ctrlrange="%.6g %.6g" % (float(m.jnt_range[j][0]), float(m.jnt_range[j][1])), ctrllimited="true")
        ET.SubElement(act, "position", **a)
        added += 1
    if added:
        notes.append("%d joints given position servos (gains from the load each holds: edit them in the profile's actuators)" % added)
    if not len(list(act)):
        raise ValueError("The robot has no joint to drive (no hinge or slide joint).")


# ── what the robot is: its profile ───────────────────────────────────────────────────────────────────────────────────
def _children(m):
    ch = {}
    for b in range(1, m.nbody):
        ch.setdefault(int(m.body_parentid[b]), []).append(b)
    return ch


def _low_point(m, d, b):
    import itertools
    import numpy as np
    low = None
    for g in range(m.ngeom):
        if int(m.geom_bodyid[g]) != b or (int(m.geom_contype[g]) == 0 and int(m.geom_conaffinity[g]) == 0):
            continue
        c, h = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
        R = d.geom_xmat[g].reshape(3, 3)
        for s in itertools.product((-1, 1), repeat=3):
            z = float((d.geom_xpos[g] + R @ (c + np.array(s) * h))[2])
            low = z if low is None else min(low, z)
    return low


def auto_profile(m, model_file, name, opts=None):
    """(profile, info) for a compiled robot model"""
    import mujoco
    import numpy as np
    opts = opts or {}
    N = lambda t, i: mujoco.mj_id2name(m, t, i) or ""     # noqa: E731
    B = mujoco.mjtObj.mjOBJ_BODY
    floating = m.njnt > 0 and int(m.jnt_type[0]) == int(mujoco.mjtJoint.mjJNT_FREE)
    d = mujoco.MjData(m)
    key = None
    if m.nkey:
        names = [N(mujoco.mjtObj.mjOBJ_KEY, k) for k in range(m.nkey)]
        key = next((k for k, n in enumerate(names) if n.lower() in ("home", "stand", "standing", "default", "ready", "knees_bent")), 0)
        d.qpos[:] = m.key_qpos[key]
    mujoco.mj_forward(m, d)
    ch = _children(m)
    base = int(m.jnt_bodyid[0]) if floating else next((b for b in ch.get(0, []) if any(int(m.jnt_bodyid[j]) in _subtree(ch, b) for j in range(m.njnt))), 1)
    jnames = [m.joint(j).name for j in range(m.njnt) if int(m.jnt_type[j]) in (2, 3)]
    driven = [m.joint(int(m.actuator_trnid[a][0])).name for a in range(m.nu)]
    info = {"floating": floating, "base": N(B, base), "joints": jnames, "driven": driven, "mass_kg": round(float(m.body_subtreemass[base]), 2)}
    body = {}
    # wheels: the joints driven by velocity servos (rl_import gives wheels these), and the bodies they turn
    wheel_j = [int(m.actuator_trnid[a][0]) for a in range(m.nu) if int(m.actuator_trntype[a]) == int(mujoco.mjtTrn.mjTRN_JOINT)
               and int(m.actuator_biastype[a]) == int(mujoco.mjtBias.mjBIAS_AFFINE) and abs(float(m.actuator_biasprm[a][1])) < 1e-9
               and float(m.actuator_biasprm[a][2]) < 0 and int(m.jnt_type[int(m.actuator_trnid[a][0])]) == 3
               and not (m.jnt_limited[int(m.actuator_trnid[a][0])] and float(m.jnt_range[int(m.actuator_trnid[a][0])][1] - m.jnt_range[int(m.actuator_trnid[a][0])][0]) < 6.28)]
    wheel_b = [int(m.jnt_bodyid[j]) for j in wheel_j]
    if wheel_b:
        body["wheels"] = [N(B, b) for b in wheel_b]
    # fingers: bodies named like fingers, or bodies moved by slide joints at the end of a chain
    fingers = [N(B, b) for b in range(1, m.nbody) if any(w in N(B, b).lower() for w in FINGER_WORDS) and m.body_jntnum[b] > 0]
    if not fingers:
        fingers = [N(B, int(m.jnt_bodyid[j])) for j in range(m.njnt) if int(m.jnt_type[j]) == 2 and not ch.get(int(m.jnt_bodyid[j]))]
    fingers = fingers[:4]
    kind = "arm"
    if floating:
        # feet: the lowest ends of the robot (bodies without moving children whose lowest point is near the lowest)
        lows = {b: _low_point(m, d, b) for b in range(1, m.nbody)}
        zmin = min([z for z in lows.values() if z is not None] or [0.0])
        ends = [b for b in range(1, m.nbody) if b != base and lows.get(b) is not None and lows[b] < zmin + 0.04
                and not any(lows.get(c) is not None and lows[c] < zmin + 0.04 for c in _subtree(ch, b) if c != b)]
        # one foot per leg: the end bodies that do not share a chain
        feet = [N(B, b) for b in ends if not any(a != b and a in _ancestors(m, b) for a in ends)]
        rolling = False
        if wheel_b:
            # legs carry the wheels when joints other than the wheels' (and a steering joint) lie between them and the base
            wj = set(wheel_j)
            on_way = set()
            for wbid in wheel_b:
                for a in _ancestors(m, int(m.body_parentid[wbid])):
                    if a == base:
                        break
                    on_way |= {j for j in range(m.njnt) if int(m.jnt_bodyid[j]) == a and j not in wj and int(m.jnt_type[j]) in (2, 3)}
            legs_carry = len(on_way) > len(wheel_b)        # more than one steering joint per wheel: legs
            if legs_carry:
                feet = [N(B, b) for b in wheel_b]
                kind = "wheel-legged"
            else:
                feet = []
                kind = "wheeled"
            rolling = True
        body["feet"] = feet
        body["legs"] = len(feet) if not rolling or kind == "wheel-legged" else 0
        if not rolling:
            kind = "biped" if len(feet) == 2 else "quadruped" if len(feet) == 4 else "legged" if feet else "floating"
        tors = next((b for b in range(1, m.nbody) if any(w in N(B, b).lower() for w in ("torso", "trunk", "chest"))), base)
        body["torso"] = N(B, tors)
        bz = float(d.xpos[base][2]) - zmin
        info["base_height"] = round(bz, 3)
        body["standing_height"] = "auto"
        body["fall_height"] = round(max(0.08, 0.45 * bz), 3)
        body["step_height"] = round(max(0.03, min(0.12, 0.1 * bz)), 3)
    ee = None
    if not floating or fingers:
        cands = [b for b in range(1, m.nbody) if b != base]
        named = [b for w in EE_WORDS for b in cands if re.search(r"(^|_)%s($|_|\d)" % re.escape(w), N(B, b).lower())]
        if fingers:
            fb = [m.body(f).id for f in fingers]
            common = set(_ancestors(m, fb[0]))
            for f in fb[1:]:
                common &= set(_ancestors(m, f))
            if common:
                ee = max(common, key=lambda b: len(_ancestors(m, b)))
        if ee is None and named:
            ee = named[0]
        if ee is None and cands:
            ee = max(cands, key=lambda b: len(_ancestors(m, b)))
        if ee is not None:
            body["end_effector"] = N(B, ee)
        if fingers:
            body["fingers"] = fingers
    if not floating:
        kind = "arm"
    elif ee is not None and fingers:
        kind += "+arm"
    info["kind"] = kind
    # joint groups
    groups = {}
    finger_bodies = set(m.body(f).id for f in fingers) if fingers else set()
    fj = [n for n in jnames if int(m.jnt_bodyid[m.joint(n).id]) in finger_bodies or any(w in n.lower() for w in FINGER_WORDS)]
    wjn = [m.joint(j).name for j in wheel_j]
    if wjn:
        groups["wheels"] = _alt(wjn)
    if floating and body.get("feet"):
        leg_bodies = set()
        for f in body["feet"]:
            leg_bodies |= set(_ancestors(m, m.body(f).id)) - set(_ancestors(m, base)) - {base}
            leg_bodies.add(m.body(f).id)
        legs = [n for n in jnames if int(m.jnt_bodyid[m.joint(n).id]) in leg_bodies and n not in wjn]
        rest = [n for n in jnames if n not in legs and n not in fj and n not in wjn]
        if legs:
            groups["legs"] = _alt(legs)
        if rest:
            groups["upper"] = _alt(rest)
    else:
        arm = [n for n in jnames if n not in fj and n not in wjn]
        if arm:
            groups["arm" if not wjn else "upper"] = _alt(arm)
    if fj:
        groups["gripper"] = _alt(fj)
    groups["all"] = ".*"
    # default pose: the keyframe's (or the file's) joint angles, joint by joint
    pose = {}
    for n in driven:
        j = m.joint(n).id
        pose[re.escape(n)] = round(float(d.qpos[int(m.jnt_qposadr[j])]), 4)
    # sensors and what the policy reads
    sensors = [{"id": "encoders", "type": "joint_encoders", "name": "Joint encoders", "joints": "all", "rate_hz": 500, "latency_ms": 1,
                "noise": {"position": 0.005, "velocity": 0.5}, "outputs": ["joint_pos", "joint_vel"]}]
    pol = [{"term": "joint_pos", "from": "encoders"}, {"term": "joint_vel", "from": "encoders", "scale": 0.05}, {"term": "last_action", "from": "policy"}]
    critic = []
    if floating:
        sensors.insert(0, {"id": "imu", "type": "imu", "name": "IMU", "mount": {"link": N(B, base)}, "rate_hz": 200, "latency_ms": 2,
                           "noise": {"gyro": 0.2, "gravity": 0.05}, "outputs": ["base_ang_vel", "projected_gravity"]})
        sensors.append({"id": "estimator", "type": "state_estimator", "name": "State estimator", "inputs": ["imu", "encoders"],
                        "noise": {"velocity": 0.1}, "outputs": ["base_lin_vel"]})
        pol = [{"term": "base_lin_vel", "from": "estimator"}, {"term": "base_ang_vel", "from": "imu", "scale": 0.25},
               {"term": "projected_gravity", "from": "imu"}, {"term": "velocity_command", "from": "command"}] + pol
        if body.get("legs") == 2 and not wjn:
            pol.append({"term": "gait_clock", "from": "policy", "params": {"offsets": [0, 180]}})
        critic = [{"term": "base_height", "from": "ground_truth"}]
        if wjn:
            sensors.append({"id": "localization", "type": "pose_tracker", "name": "Localization (odometry and a map)", "rate_hz": 20, "latency_ms": 50,
                            "noise": {"position_m": 0.05, "orientation": 0.02, "velocity": 0.05}, "outputs": ["point_pos", "point_delta"],
                            "note": "Where the robot is, relative to its goals, as wheel odometry with a map or GPS gives it."})
        if body.get("feet"):
            sensors.append({"id": "foot_contacts", "type": "contact", "name": "Foot contacts", "bodies": "feet", "threshold_n": 1.0, "outputs": ["feet_contact"]})
            critic.append({"term": "feet_contact", "from": "ground_truth", "params": {"bodies": "@feet"}})
    if ee is not None:
        sensors.append({"id": "tracker", "type": "pose_tracker", "name": "Object tracker (camera pose estimate)", "rate_hz": 30, "latency_ms": 40,
                        "noise": {"position_m": 0.005, "orientation": 0.02, "velocity": 0.05},
                        "outputs": ["point_pos", "point_delta", "object_quat", "object_vel", "object_height"],
                        "note": "Where objects and targets are, as a camera with pose estimation (or motion capture) gives them."})
    sensors.append({"id": "ground_truth", "type": "privileged", "name": "Simulator truth (training only)",
                    "outputs": ["base_height", "feet_contact", "height_scan", "point_pos", "point_delta", "object_vel", "object_height"],
                    "note": "Exact values only a simulator knows: for the critic."})
    # motors: the servos the model has (the file's, and those New robot gave it), listed by joint group so they can be
    # seen and changed in one place
    acts, more = actuator_rules(m, groups)
    groups.update(more)
    prof = {"format": "esasim.robot-profile/1", "name": opts.get("title") or name, "model": model_file, "view": os.path.splitext(model_file)[0] + ".robot.json",
            "kind": kind, "source": {"from": opts.get("origin") or "imported", "license": opts.get("license") or "see the robot's own files"},
            "base": N(B, base), "body": body, "joint_groups": groups, "default_pose": pose, "actuators": acts,
            "control": dict({"rate_hz": 50, "action": "joint_position", "action_scale": 0.5 if floating else 0.3},
                            **({"modes": {"wheels": "velocity"}, "note": "Wheels are driven by speed: an action of 1 asks a wheel for its top speed (the ctrlrange of its velocity servo)."} if wjn else {})),
            "sensors": sensors, "observations": {"policy": pol, "critic": critic}}
    if key is not None:
        info["keyframe"] = N(mujoco.mjtObj.mjOBJ_KEY, key)
    if not floating and ee is not None:
        d2 = mujoco.MjData(m)
        d2.qpos[:] = d.qpos
        mujoco.mj_kinematics(m, d2)
        p_ee = np.array(d2.xpos[ee])
        p_b = np.array(d2.xpos[base])
        reach = max(float(np.linalg.norm(d2.xpos[b] - p_b)) for b in _subtree(ch, base))
        info.update(ee_home=[round(float(v), 3) for v in p_ee], base_pos=[round(float(v), 3) for v in p_b], reach=round(reach, 3))
    elif floating and ee is not None:
        mujoco.mj_kinematics(m, d)
        info.update(ee_home=[round(float(v), 3) for v in d.xpos[ee]], base_pos=[round(float(v), 3) for v in d.xpos[base]])
    return prof, info


SIDE = re.compile(r"^(left|right|l|r|fl|fr|rl|rr|lf|rf|lh|rh|lr|rr|front_left|front_right|rear_left|rear_right|back_left|back_right)_|_(left|right|l|r)$", re.I)


def actuator_rules(m, groups):
    """(rules, new_groups): the robot's motors as the profile lists them, read from the compiled model. Joints whose
    motors are alike (same kind, gains and limits) share one rule, on a joint group of theirs (an existing group when one
    names exactly those joints, else a new one named after them). Position servos give kp, kv, effort; velocity servos
    (wheels) give type, kv, effort, max_speed. Written back to the model unchanged, so a policy trained on the model as it
    was is not affected."""
    import mujoco
    sets = {}
    for a in range(m.nu):
        if int(m.actuator_trntype[a]) != int(mujoco.mjtTrn.mjTRN_JOINT):
            continue
        j = m.joint(int(m.actuator_trnid[a][0])).name
        g, b = m.actuator_gainprm[a], m.actuator_biasprm[a]
        eff = float(max(abs(m.actuator_forcerange[a][0]), abs(m.actuator_forcerange[a][1]))) if m.actuator_forcelimited[a] else None
        if int(m.actuator_biastype[a]) == int(mujoco.mjtBias.mjBIAS_AFFINE) and abs(float(b[1])) < 1e-12 and float(b[2]) < 0:
            vmax = float(max(abs(m.actuator_ctrlrange[a][0]), abs(m.actuator_ctrlrange[a][1]))) if m.actuator_ctrllimited[a] else None
            key = ("velocity", round(-float(b[2]), 4), eff and round(eff, 3), vmax and round(vmax, 3))
        elif int(m.actuator_biastype[a]) == int(mujoco.mjtBias.mjBIAS_AFFINE) and float(b[1]) < 0:
            key = ("position", round(float(g[0]), 4), round(-float(b[2]), 4), eff and round(eff, 3))
        else:
            continue                       # (a motor of another kind: left as the file has it)
        sets.setdefault(key, []).append(j)
    driven_all = [j for js in sets.values() for j in js]
    have = {}
    for gname, pat in (groups or {}).items():
        try:
            rx = re.compile(pat)
        except re.error:
            continue
        have[gname] = sorted(n for n in driven_all if rx.fullmatch(n))       # (the group's joints that have a motor)
    rules, new_groups, used = [], {}, set(groups or {})
    for key, js in sorted(sets.items(), key=lambda kv: min(m.joint(j).id for j in kv[1])):
        name = next((g for g, members in have.items() if members == sorted(js) and g != "all"), None)
        if not name:
            short = [re.sub(r"^joint_|_?joint$", "", SIDE.sub("", j.lower())).strip("_") for j in js]
            parent = min((g for g, members in have.items() if g != "all" and set(js) <= set(members)), key=lambda g: len(have[g]), default=None)
            digits = [re.search(r"(\d+)$", x) for x in short]
            if key[0] == "velocity" and len(js) > 1:
                stem = "wheels"
            elif len(set(short)) == 1:
                stem = short[0]
            elif parent and all(digits):
                stem = parent + "_" + "_".join(d.group(1) for d in digits)
            else:
                stem = (parent or "motors") + "_group"
            name, k = stem, 2
            while name in used:
                name, k = "%s_%d" % (stem, k), k + 1
            new_groups[name] = _alt(js)
        used.add(name)
        if key[0] == "velocity":
            r = {"group": name, "type": "velocity", "kv": key[1]}
            if key[2]:
                r["effort"] = key[2]
            if key[3]:
                r["max_speed"] = key[3]
        else:
            r = {"group": name, "kp": key[1], "kv": key[2]}
            if key[3]:
                r["effort"] = key[3]
        rules.append(r)
    return rules, new_groups


def _alt(names):
    return "|".join(re.escape(n) for n in names)


def _subtree(ch, b):
    out, todo = [], [b]
    while todo:
        x = todo.pop()
        out.append(x)
        todo += ch.get(x, [])
    return out


def _ancestors(m, b):
    out = []
    while b > 0:
        out.append(b)
        b = int(m.body_parentid[b])
    return out


# ── first scenarios ──────────────────────────────────────────────────────────────────────────────────────────────────
def starter_tasks(prof, info, rid):
    """{name: task}: scenarios to start a curriculum from, for this kind of robot; and their order"""
    model = prof["model"]
    body = prof.get("body") or {}
    out, order = {}, []
    credits = "Scenario written by Robot Lab's New robot for %s; edit it freely." % prof.get("name")
    if info["floating"] and body.get("wheels"):
        return _wheeled_tasks(prof, info, rid, credits)
    if info["floating"] and body.get("feet"):
        biped = body.get("legs") == 2
        cond = {"base_down": {"term": "body_contact", "params": {"bodies": ["@base"]}}, "fallen": {"term": "base_low_on_ground", "params": {"min_height": "@fall_height"}}}
        if body.get("torso") and body.get("torso") != prof.get("base"):
            cond["torso_down"] = {"term": "body_contact", "params": {"bodies": ["@torso"]}}
        ends = [{"term": "condition", "name": n} for n in cond]
        common = [{"term": "alive", "weight": 0.5}, {"term": "lin_vel_z_l2", "weight": -2.0}, {"term": "ang_vel_xy_l2", "weight": -0.05},
                  {"term": "torques_l2", "weight": -1e-5}, {"term": "joint_acc_l2", "weight": -2.5e-7}, {"term": "action_rate", "weight": -0.01},
                  {"term": "joint_limits", "weight": -1.0}, {"term": "tilt_l2", "name": "flat_orientation", "weight": -2.0}, {"term": "terminated", "weight": -100.0}]
        stand = {"format": "esasim.robot-task/1", "name": rid + "-stand",
                 "description": "Stand: hold the default pose on flat ground, shoved now and then, without falling.",
                 "robot": {"file": model}, "scene": {"friction": 1.0}, "observations": "profile", "conditions": cond,
                 "commands": {"lin_x": [0, 0], "lin_y": [0, 0], "ang_z": [0, 0], "resample_s": [10, 10]},
                 "rewards": [{"term": "default_pose", "weight": 1.0, "params": {"sigma": 1.0}}, {"term": "still", "weight": 1.0}] + common,
                 "terminations": [{"term": "time_out", "seconds": 10}] + ends,
                 "events": {"startup": [], "reset": [{"term": "random_yaw"}, {"term": "joint_noise", "params": {"scale": 0.1}}],
                            "interval": [{"term": "push", "params": {"every_s": [4, 8], "speed": [0.1, 0.5]}}]},
                 "curriculum_terms": [], "success": {"survive": True}, "training": {"preset": "locomotion", "minutes": 15, "learning_rate": 0.001, "schedule": "adaptive", "init_std": 0.5},
                 "credits": credits}
        walk_rw = [{"term": "track_lin_vel_xy", "weight": 1.5, "params": {"std": 0.5}}, {"term": "track_ang_vel_z", "weight": 0.75, "params": {"std": 0.5}},
                   {"term": "feet_air_time", "weight": 1.0 if biped else 0.5, "params": {"bodies": "@feet", "threshold": 0.3 if biped else 0.2, "biped": bool(biped), "cap": 0.4}},
                   {"term": "feet_slide", "weight": -0.25, "params": {"bodies": "@feet"}}, {"term": "stand_still", "weight": -0.5}] + common
        if biped:
            walk_rw.insert(3, {"term": "feet_phase", "weight": 1.0, "params": {"bodies": "@feet", "swing_height": "@step_height", "offsets": [0, 180]}})
        walk = copy.deepcopy(stand)
        walk.update(name=rid + "-walk", description="Walk: follow a commanded forward, sideways and turning speed on flat ground, and stand when told to; continues from Stand.",
                    commands={"lin_x": [-0.5, 1.0], "lin_y": [-0.3, 0.3], "ang_z": [-1.0, 1.0], "resample_s": [3, 6], "still_share": 0.2},
                    rewards=walk_rw, training={"preset": "locomotion", "minutes": 45, "learning_rate": 0.001, "schedule": "adaptive", "init_std": 1.0, "entropy": 0.005},
                    curriculum_terms=[{"term": "ramp", "params": {"setting": "command:lin_x", "from": [-0.2, 0.4], "to": [-0.5, 1.0], "steps": 6, "promote_at": 0.8, "in_score": False}}])
        walk["terminations"][0]["seconds"] = 20
        out[stand["name"]], out[walk["name"]] = stand, walk
        order = [stand["name"], walk["name"]]
        return out, order
    if body.get("end_effector"):
        ee_home = info.get("ee_home") or [0.4, 0, 0.4]
        bp = info.get("base_pos") or [0, 0, 0]
        reach = float(info.get("reach") or 0.6)
        dx, dy = ee_home[0] - bp[0], ee_home[1] - bp[1]
        h = math.hypot(dx, dy)
        ux, uy = (dx / h, dy / h) if h > 0.05 else (1.0, 0.0)
        r = min(max(h, 0.35 * reach), 0.65 * reach)
        cx, cy = bp[0] + ux * r, bp[1] + uy * r
        table_top = max(0.0, round(min(ee_home[2], bp[2] + 0.1 * reach) - 0.12, 3))
        cube = max(0.03, round(min(0.06, 0.08 * reach), 3))
        obs = [{"term": "joint_pos", "from": "encoders"}, {"term": "joint_vel", "from": "encoders", "scale": 0.05}, {"term": "last_action", "from": "policy"}]
        items = []
        if table_top > 0.02:
            items.append({"kind": "object", "name": "table", "shape": "box", "size": [0.5, 0.6, table_top], "position": [round(cx + ux * 0.1, 3), round(cy + uy * 0.1, 3), 0],
                          "fixed": True, "color": "#9aa3ad", "friction": 0.8})
        tgt_z = round(table_top + 0.15, 3)
        reach_t = {"format": "esasim.robot-task/1", "name": rid + "-reach",
                   "description": "Reach: bring the end effector to a point drawn anew for each attempt, and hold it there.",
                   "robot": {"file": model}, "scene": {"friction": 1.0, "items": items + [{"kind": "target", "name": "goal", "position": [round(cx, 3), round(cy, 3), tgt_z], "range": [0.15, 0.15, 0.1], "radius": 0.02}]},
                   "observations": _obs(obs + [{"term": "point_delta", "from": "tracker", "params": {"a": "@ee", "b": "target:goal"}}], [{"term": "point_pos", "from": "ground_truth", "params": {"point": "@ee"}}]),
                   "conditions": {"there": {"term": "near", "params": {"a": "@ee", "b": "target:goal", "within": 0.02}}},
                   "rewards": [{"term": "approach", "weight": 1.0, "params": {"a": "@ee", "b": "target:goal", "std": 0.1}},
                               {"term": "approach", "name": "approach_fine", "weight": 0.5, "params": {"a": "@ee", "b": "target:goal", "std": 0.02}},
                               {"term": "distance", "weight": -0.2, "params": {"a": "@ee", "b": "target:goal"}},
                               {"term": "action_rate", "weight": -0.0001}, {"term": "joint_vel_l2", "weight": -0.0001}],
                   "terminations": [{"term": "time_out", "seconds": 6}],
                   "events": {"startup": [], "reset": [{"term": "joint_noise", "params": {"scale": 0.1}}], "interval": []},
                   "curriculum_terms": [{"term": "ramp", "params": {"setting": "target:goal.range", "from": [0.03, 0.03, 0.02], "to": [0.15, 0.15, 0.1], "steps": 6, "promote_at": 0.7}},
                                        {"term": "ramp", "params": {"setting": "reward:action_rate.weight", "from": -0.0001, "to": -0.005, "steps": 5, "promote_at": 0.7, "in_score": False}}],
                   "success": {"condition": "there", "hold_s": 0.5}, "training": {"preset": "manipulation", "minutes": 15, "schedule": "adaptive"}, "credits": credits}
        out[reach_t["name"]] = reach_t
        order = [reach_t["name"]]
        cube_item = {"kind": "object", "name": "cube", "shape": "box", "size": [cube, cube, cube], "mass_kg": 0.1, "position": [round(cx, 3), round(cy, 3), table_top],
                     "color": "#e4572e", "friction": 1.2}
        drop = {"object_dropped": {"term": "object_below", "params": {"object": "cube", "max_height": round(table_top - 0.05, 3)}}}
        obj_obs = [{"term": "point_delta", "from": "tracker", "params": {"a": "@ee", "b": "cube"}}, {"term": "point_pos", "from": "tracker", "params": {"point": "cube"}},
                   {"term": "object_quat", "from": "tracker", "params": {"object": "cube"}}]
        if body.get("fingers"):
            lift = copy.deepcopy(reach_t)
            lift.update(name=rid + "-lift", description="Lift: grasp the cube where it lies (placed at random) and bring it up to a point above the table; continues from Reach.",
                        scene={"friction": 1.0, "items": items + [cube_item, {"kind": "target", "name": "goal", "position": [round(cx, 3), round(cy, 3), round(table_top + 0.2, 3)], "range": [0.1, 0.1, 0.05], "radius": 0.025}]},
                        observations=_obs(obs + obj_obs + [{"term": "point_delta", "from": "tracker", "params": {"a": "cube", "b": "target:goal"}}],
                                         [{"term": "object_vel", "from": "ground_truth", "params": {"object": "cube"}}, {"term": "object_height", "from": "ground_truth", "params": {"object": "cube"}}]),
                        conditions=dict(drop, **{"up": {"term": "lifted", "params": {"object": "cube", "min_height": 0.04}},
                                                 "at_goal": {"term": "near", "params": {"a": "cube", "b": "target:goal", "within": 0.04}}}),
                        rewards=[{"term": "approach", "name": "reach_cube", "weight": 1.0, "params": {"a": "@ee", "b": "cube", "std": 0.1}},
                                 {"term": "lifted", "weight": 15.0, "params": {"object": "cube", "min_height": 0.04}},
                                 {"term": "approach", "name": "cube_to_goal", "weight": 16.0, "when": "up", "params": {"a": "cube", "b": "target:goal", "std": 0.3}},
                                 {"term": "approach", "name": "cube_to_goal_fine", "weight": 5.0, "when": "up", "params": {"a": "cube", "b": "target:goal", "std": 0.05}},
                                 {"term": "action_rate", "weight": -0.0001}, {"term": "joint_vel_l2", "weight": -0.0001}, {"term": "terminated", "weight": -10.0}],
                        terminations=[{"term": "time_out", "seconds": 5}, {"term": "condition", "name": "object_dropped"}],
                        events={"startup": [], "reset": [{"term": "random_object_pose", "params": {"object": "cube", "range": [0.08, 0.08], "yaw_deg": 45}}], "interval": []},
                        curriculum_terms=[{"term": "ramp", "params": {"setting": "event:random_object_pose.range", "from": [0.01, 0.01], "to": [0.1, 0.1], "steps": 5, "promote_at": 0.6}},
                                          {"term": "ramp", "params": {"setting": "reward:action_rate.weight", "from": -0.0001, "to": -0.01, "steps": 5, "promote_at": 0.6, "in_score": False}}],
                        success={"condition": "at_goal", "hold_s": 0.3}, training={"preset": "manipulation", "minutes": 40, "schedule": "adaptive", "entropy": 0.006})
            place = copy.deepcopy(lift)
            place.update(name=rid + "-place", description="Place: pick the cube up and set it down on a spot of the table, then let go of it; continues from Lift.",
                         scene={"friction": 1.0, "items": items + [cube_item, {"kind": "target", "name": "spot", "position": [round(cx - uy * 0.15, 3), round(cy + ux * 0.15, 3), round(table_top + cube / 2, 3)],
                                                                             "range": [0.08, 0.08, 0], "radius": 0.03, "color": "#3b82f6"}]},
                         conditions=dict(drop, **{"up": {"term": "lifted", "params": {"object": "cube", "min_height": 0.03}},
                                                  "on_spot": {"term": "near", "params": {"a": "cube", "b": "target:spot", "within": 0.03}},
                                                  "let_go": {"term": "touching_object", "params": {"bodies": "@fingers", "object": "cube", "all": False}},
                                                  "placed": {"term": "all_of", "params": {"names": ["on_spot", "!let_go"]}}}))
            for grp in ("policy", "critic"):
                for o in place["observations"][grp]:
                    if (o.get("params") or {}).get("b") == "target:goal":
                        o["params"]["b"] = "target:spot"
            place["rewards"] = [{"term": "approach", "name": "reach_cube", "weight": 1.0, "params": {"a": "@ee", "b": "cube", "std": 0.1}},
                                {"term": "lifted", "weight": 5.0, "params": {"object": "cube", "min_height": 0.03}},
                                {"term": "approach", "name": "cube_to_spot", "weight": 12.0, "params": {"a": "cube", "b": "target:spot", "std": 0.2}},
                                {"term": "approach", "name": "cube_to_spot_fine", "weight": 6.0, "params": {"a": "cube", "b": "target:spot", "std": 0.03}},
                                {"term": "object_still", "weight": 2.0, "when": "on_spot", "params": {"object": "cube"}},
                                {"term": "held", "name": "released", "weight": -4.0, "when": "on_spot", "params": {"bodies": "@fingers", "object": "cube"}},
                                {"term": "action_rate", "weight": -0.001}, {"term": "joint_vel_l2", "weight": -0.0001}, {"term": "terminated", "weight": -10.0}]
            place["success"] = {"condition": "placed", "hold_s": 0.5}
            place["terminations"][0]["seconds"] = 8
            place["curriculum_terms"] = [{"term": "ramp", "params": {"setting": "target:spot.range", "from": [0.0, 0.0, 0.0], "to": [0.08, 0.08, 0.0], "steps": 4, "promote_at": 0.6}}]
            place["training"]["minutes"] = 45
            out[lift["name"]], out[place["name"]] = lift, place
            order += [lift["name"], place["name"]]
        else:
            push = copy.deepcopy(reach_t)
            push.update(name=rid + "-push", description="Push: slide the cube across the table to a spot drawn for each attempt; continues from Reach.",
                        scene={"friction": 1.0, "items": items + [dict(cube_item, size=[0.06, 0.06, 0.06], friction=0.4),
                                                                   {"kind": "target", "name": "spot", "position": [round(cx + ux * 0.12, 3), round(cy + uy * 0.12, 3), round(table_top + 0.03, 3)], "range": [0.08, 0.12, 0], "radius": 0.03}]},
                        observations=_obs(obs + obj_obs + [{"term": "point_delta", "from": "tracker", "params": {"a": "cube", "b": "target:spot"}}], [{"term": "object_vel", "from": "ground_truth", "params": {"object": "cube"}}]),
                        conditions=dict(drop, **{"on_spot": {"term": "near", "params": {"a": "cube", "b": "target:spot", "within": 0.03}}}),
                        rewards=[{"term": "approach", "name": "reach_cube", "weight": 1.0, "params": {"a": "@ee", "b": "cube", "std": 0.1}},
                                 {"term": "approach", "name": "cube_to_spot", "weight": 10.0, "params": {"a": "cube", "b": "target:spot", "std": 0.1}},
                                 {"term": "approach", "name": "cube_to_spot_fine", "weight": 5.0, "params": {"a": "cube", "b": "target:spot", "std": 0.02}},
                                 {"term": "action_rate", "weight": -0.001}, {"term": "terminated", "weight": -10.0}],
                        terminations=[{"term": "time_out", "seconds": 8}, {"term": "condition", "name": "object_dropped"}],
                        events={"startup": [], "reset": [{"term": "random_object_pose", "params": {"object": "cube", "range": [0.05, 0.05], "yaw_deg": 30}}], "interval": []},
                        curriculum_terms=[], success={"condition": "on_spot", "hold_s": 0.5}, training={"preset": "manipulation", "minutes": 30, "schedule": "adaptive"})
            out[push["name"]] = push
            order.append(push["name"])
        return out, order
    raise ValueError("Robot Lab could not tell what kind of robot this is (no feet found under a moving base, no end effector): write its profile's body section, then add scenarios by hand.")


def _wheeled_tasks(prof, info, rid, credits):
    """a robot on wheels (or on legs that end in wheels): Drive (follow a commanded speed and turn rate) and Navigate
    (get to a goal drawn anew for each attempt, anywhere within a few metres)"""
    model = prof["model"]
    body = prof.get("body") or {}
    legged = bool(body.get("feet"))
    bz = float(info["base_height"]) if info.get("base_height") is not None else 0.2
    cond = {"tipped": {"term": "tipped_over", "params": {"max_deg": 60}}}       # (a wheeled base may sit close to the floor: only tipping over ends an attempt)
    ends = [{"term": "condition", "name": n} for n in cond]
    common = [{"term": "lin_vel_z_l2", "weight": -2.0}, {"term": "ang_vel_xy_l2", "weight": -0.05}, {"term": "action_rate", "weight": -0.01},
              {"term": "tilt_l2", "name": "flat_orientation", "weight": -2.0}, {"term": "terminated", "weight": -50.0}]
    if legged:
        common += [{"term": "default_pose", "name": "keep_pose", "weight": 0.5, "params": {"sigma": 1.0}}, {"term": "joint_limits", "weight": -1.0}]
    drive = {"format": "esasim.robot-task/1", "name": rid + "-drive",
             "description": "Drive: follow a commanded forward speed and turn rate on flat ground, and stop when told to.",
             "robot": {"file": model}, "scene": {"friction": 1.0}, "observations": "profile", "conditions": cond,
             "commands": {"lin_x": [-1.0, 1.5], "lin_y": [0, 0], "ang_z": [-1.5, 1.5], "resample_s": [3, 6], "still_share": 0.15},
             "rewards": [{"term": "track_lin_vel_xy", "weight": 2.0, "params": {"std": 0.4}}, {"term": "track_ang_vel_z", "weight": 1.0, "params": {"std": 0.4}},
                         {"term": "alive", "weight": 0.2}] + common,
             "terminations": [{"term": "time_out", "seconds": 15}] + ends,
             "events": {"startup": [], "reset": [{"term": "random_yaw"}], "interval": [{"term": "push", "params": {"every_s": [6, 10], "speed": [0.1, 0.3]}}]},
             "curriculum_terms": [{"term": "ramp", "params": {"setting": "command:lin_x", "from": [-0.3, 0.5], "to": [-1.0, 1.5], "steps": 5, "promote_at": 0.7, "in_score": False}},
                                  {"term": "ramp", "params": {"setting": "command:ang_z", "from": [-0.5, 0.5], "to": [-1.5, 1.5], "steps": 5, "promote_at": 0.7, "in_score": False}}],
             "success": {"survive": True}, "training": {"preset": "locomotion", "minutes": 15, "learning_rate": 0.001, "schedule": "adaptive", "init_std": 0.8},
             "credits": credits}
    pol = [o for o in ((prof.get("observations") or {}).get("policy") or []) if o.get("term") != "velocity_command"]
    critic = (prof.get("observations") or {}).get("critic") or []
    nav = copy.deepcopy(drive)
    nav.update(name=rid + "-navigate", description="Navigate: get to a goal on the ground, drawn anew for each attempt a few metres away, and stop there; continues from Drive.",
               scene={"friction": 1.0, "items": [{"kind": "target", "name": "goal", "position": [2.0, 0.0, round(bz, 3)], "range": [2.0, 2.0, 0], "radius": 0.15}]},
               observations={"policy": copy.deepcopy(pol) + [{"term": "point_delta", "from": "localization", "params": {"a": "@base", "b": "target:goal"}}],
                             "critic": copy.deepcopy(pol) + copy.deepcopy(critic) + [{"term": "point_delta", "from": "ground_truth", "params": {"a": "@base", "b": "target:goal"}}]},
               conditions=dict(cond, there={"term": "near", "params": {"a": "@base", "b": "target:goal", "within": 0.25}}),
               rewards=[{"term": "approach", "name": "toward_goal", "weight": 2.0, "params": {"a": "@base", "b": "target:goal", "std": 1.5}},
                        {"term": "approach", "name": "at_goal", "weight": 2.0, "params": {"a": "@base", "b": "target:goal", "std": 0.2}},
                        {"term": "still", "name": "stop_there", "weight": 1.0, "when": "there"}] + copy.deepcopy(common),
               terminations=[{"term": "time_out", "seconds": 20}] + copy.deepcopy(ends),
               events={"startup": [], "reset": [{"term": "random_yaw"}], "interval": []},
               curriculum_terms=[{"term": "ramp", "params": {"setting": "target:goal.range", "from": [0.5, 0.5, 0], "to": [2.0, 2.0, 0], "steps": 5, "promote_at": 0.6}}],
               success={"condition": "there", "hold_s": 1.0}, training={"preset": "locomotion", "minutes": 30, "learning_rate": 0.001, "schedule": "adaptive", "init_std": 0.8})
    nav.pop("commands", None)
    return {drive["name"]: drive, nav["name"]: nav}, [drive["name"], nav["name"]]


def templates(prof, info, rid):
    """{key: template}: every kind of scenario Robot Lab knows how to start for this robot, for the dashboard's
    + New scenario (the starter scenarios, a rough-ground version for robots that move about, push for an arm with
    fingers). A template is {"format": "esasim.robot-template/1", "key", "title", "description", "task"}."""
    out = {}
    tasks, order = starter_tasks(prof, info, rid)
    for n in order:
        out[n[len(rid) + 1:] if n.startswith(rid + "-") else n] = tasks[n]
    body = prof.get("body") or {}
    moving = "walk" if "walk" in out else "drive" if "drive" in out else None
    if info.get("floating") and moving:
        legs = bool(body.get("feet")) and moving == "walk"
        bz = float(info["base_height"]) if info.get("base_height") is not None else 0.3
        r = copy.deepcopy(out[moving])
        key = "rough-" + moving
        r["name"] = rid + "-" + key
        r["description"] = ("Rough ground: %s over tiles of bumps, slopes%s, the robots moved to harder rows as they succeed; continues from %s."
                            % ("walk" if legs else "drive", " and stairs" if legs else "", rid + "-" + moving))
        kinds = {"flat": 1, "rough": 2, "slope_up": 1, "slope_down": 1}
        if legs:
            kinds.update(stairs_up=1, stairs_down=1)
        r.setdefault("scene", {})["terrain"] = {"tile": 8, "rows": 10, "cols": 16, "resolution": 0.05, "kinds": kinds,
                                                "max": {"slope": 0.35 if legs else 0.25, "stairs": round(max(0.05, min(0.18, 0.4 * bz)), 3), "rough": round(max(0.02, min(0.06, 0.15 * bz)), 3)}}
        r["curriculum_terms"] = [{"term": "terrain_levels", "params": {"start_rows": 2}}]
        r.setdefault("training", {})["minutes"] = 60
        out[key] = r
    if body.get("end_effector") and body.get("fingers") and not info.get("floating"):
        p2 = copy.deepcopy(prof)
        p2["body"].pop("fingers", None)
        try:
            t2, _ = starter_tasks(p2, info, rid)
            if rid + "-push" in t2:
                out["push"] = t2[rid + "-push"]
        except ValueError:
            pass
    res = {}
    for k, t in out.items():
        res[k] = {"format": "esasim.robot-template/1", "key": k, "title": k.replace("-", " ").capitalize(),
                  "description": re.sub(r";? ?continues from [^.;]+", "", t.get("description") or "").strip(), "task": t}
    return res


def _obs(policy, extra):
    """the policy's inputs, and the critic's: the same plus what only the simulator knows"""
    return {"policy": copy.deepcopy(policy), "critic": copy.deepcopy(policy) + copy.deepcopy(extra)}


def manifest(rid, title, prof, info, order, notes, origin):
    return {"format": "esasim.robot-lab/1", "id": rid, "title": title, "kind": info.get("kind"), "model": prof["model"],
            "profile": os.path.splitext(prof["model"])[0] + ".profile.json", "floating": info.get("floating"), "mass_kg": info.get("mass_kg"),
            "joints": len(info.get("driven") or []), "origin": origin, "notes": notes,
            "curriculum": [{"scenario": n, "until": {"score": 85}} for n in order]}
