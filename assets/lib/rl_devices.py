"""Robot Lab · the hardware a run uses: NVIDIA, AMD, Intel, Huawei Ascend, Apple, Tenstorrent, or just the CPU.

A training run has two halves that need not sit on the same chip:

    physics   the robots' simulation (thousands of copies stepped together)
    learner   the networks: acting, and the PPO updates (PyTorch)

    vendor         learner (PyTorch device)               physics today                    physics next
    NVIDIA         cuda (CUDA)                            MuJoCo Warp on the GPU          (as today)
    AMD            cuda (ROCm build) or DirectML          MuJoCo on the CPU cores         EsaSim physics on the GPU
    Intel          xpu (Intel Extension / PyTorch XPU)    MuJoCo on the CPU cores         EsaSim physics on the GPU
    Huawei Ascend  npu (torch_npu, CANN)                  MuJoCo on the CPU cores         EsaSim physics on the NPU
    Apple          mps (Metal)                            MuJoCo on the CPU cores         EsaSim physics on the GPU
    Tenstorrent    cpu for now (ttnn found and reported)  MuJoCo on the CPU cores         EsaSim physics and learner on ttnn
    CPU            cpu                                    MuJoCo on the CPU cores

Nothing else in Robot Lab knows which chip it runs on: the environment works on the physics' device, the learner on
its own, and this module moves tensors between them. Scenarios, curricula, policies and their files are the same on
every vendor, so a policy trained on one runs on any other.

A new physics engine plugs in with register_physics(name, vendors, factory, priority): make_sim then picks the
highest-priority engine that the asked-for vendor supports and this worker has. EsaSim's own engine (when it ships, as
the module esasim_physics) registers itself here on import, for the vendors it supports.
"""
import os
import sys

import rl_ppo
import rl_sim

VENDORS = ("nvidia", "amd", "intel", "ascend", "apple", "tenstorrent", "cpu")
ALIASES = {"huawei": "ascend", "huawei ascend": "ascend", "npu": "ascend", "gpu": "nvidia", "cuda": "nvidia", "rocm": "amd",
           "xpu": "intel", "mps": "apple", "metal": "apple", "tt": "tenstorrent", "auto": "auto", "": "auto"}

HOWTO = {"nvidia": "a CUDA build of PyTorch", "amd": "the ROCm build of PyTorch (Linux) or torch-directml (Windows)",
         "intel": "PyTorch 2.5 or later with XPU support (or intel-extension-for-pytorch)", "ascend": "torch_npu with Huawei's CANN",
         "apple": "PyTorch for macOS (Metal, MPS)", "tenstorrent": "ttnn (tt-metal)"}

LEARNER = None        # the device the networks are on (set by make_sim); None: the physics' device
FOUND = None          # what this worker has (detect())
PHYSICS = []          # (priority, name, vendors, factory)


# ── what this worker has ─────────────────────────────────────────────────────────────────────────────────────────────
def detect():
    """{vendor: {"device": PyTorch device, "name": what it is, "note": ...}} for every accelerator this worker can use"""
    global FOUND
    if FOUND is not None:
        return FOUND
    import torch
    out = {"cpu": {"device": "cpu", "name": "%d CPU cores" % (os.cpu_count() or 1)}}
    try:
        if torch.cuda.is_available():
            nm = torch.cuda.get_device_name(0)
            if getattr(torch.version, "hip", None):
                out["amd"] = {"device": "cuda:0", "name": nm + " (ROCm)"}
            else:
                out["nvidia"] = {"device": "cuda:0", "name": nm + " (CUDA)"}
    except Exception:      # noqa: BLE001
        pass
    if "amd" not in out:
        try:
            import torch_directml                       # AMD (and other) GPUs on Windows
            out["amd"] = {"device": torch_directml.device(), "name": torch_directml.device_name(0) + " (DirectML)"}
        except Exception:      # noqa: BLE001
            pass
    try:
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            out["intel"] = {"device": "xpu", "name": torch.xpu.get_device_name(0) + " (XPU)"}
    except Exception:      # noqa: BLE001
        pass
    if "intel" not in out:
        try:
            import intel_extension_for_pytorch  # noqa: F401
            if torch.xpu.is_available():
                out["intel"] = {"device": "xpu", "name": torch.xpu.get_device_name(0) + " (IPEX)"}
        except Exception:      # noqa: BLE001
            pass
    try:
        import torch_npu  # noqa: F401
        if torch.npu.is_available():
            out["ascend"] = {"device": "npu:0", "name": "Huawei Ascend %s (CANN)" % torch.npu.get_device_name(0)}
    except Exception:      # noqa: BLE001
        pass
    try:
        if torch.backends.mps.is_available():
            out["apple"] = {"device": "mps", "name": "Apple GPU (Metal)"}
    except Exception:      # noqa: BLE001
        pass
    try:
        import ttnn  # noqa: F401
        out["tenstorrent"] = {"device": "cpu", "name": "Tenstorrent (ttnn)",
                              "note": "the networks stay on the CPU until Robot Lab's ttnn learner ships; the card is found and reported"}
    except Exception:      # noqa: BLE001
        pass
    FOUND = out
    return out


def vendor_of(want):
    w = str(want or "auto").strip().lower()
    w = ALIASES.get(w, w)
    if w != "auto" and w not in VENDORS:
        raise ValueError("Backend %s: one of Auto, NVIDIA, AMD, Intel, Huawei Ascend, Apple, Tenstorrent or CPU." % want)
    return w


def describe():
    """one line per accelerator found, for logs and run cards"""
    return ["%s: %s%s" % (v, f["name"], (" — " + f["note"]) if f.get("note") else "") for v, f in detect().items()]


# ── physics engines ──────────────────────────────────────────────────────────────────────────────────────────────────
def register_physics(name, vendors, factory, priority=0):
    """an engine for some vendors: factory(mjm, n, n_sub, device, log, **kw) -> sim (rl_sim's interface), or raises
    ImportError / RuntimeError when it cannot run here (make_sim then tries the next one)"""
    PHYSICS[:] = [p for p in PHYSICS if p[1] != name]
    PHYSICS.append((priority, name, tuple(vendors), factory))
    PHYSICS.sort(key=lambda p: -p[0])


def _warp(mjm, n, n_sub, device, log, nconmax=96, njmax=480, **_):
    if not str(device).startswith("cuda"):
        raise RuntimeError("MuJoCo Warp needs a CUDA GPU")
    return rl_sim.WarpSim(mjm, n, n_sub, device, nconmax=nconmax, njmax=njmax, log=log)


def _cpu(mjm, n, n_sub, device, log, cpu_max=512, **_):
    return rl_sim.CpuSim(mjm, min(n, cpu_max), n_sub, log=log)


register_physics("MuJoCo Warp", ("nvidia",), _warp, priority=10)
register_physics("MuJoCo (CPU)", VENDORS, _cpu, priority=0)
try:                                    # EsaSim's own physics, when it is installed on the worker
    import esasim_physics               # noqa: F401  (registers itself through register_physics)
except Exception:      # noqa: BLE001
    pass


_make_sim = rl_sim.make_sim


def make_sim(mjm, n, n_sub, want="auto", log=None, cpu_max=512, nconmax=96, njmax=480):
    """(sim, label): physics for the vendor asked for (auto: the best this worker has), and the learner's device"""
    global LEARNER
    found = detect()
    v = vendor_of(want)
    if v == "auto":
        v = next((x for x in ("nvidia", "amd", "intel", "ascend", "apple", "tenstorrent") if x in found), "cpu")
    elif v not in found:
        # the run went to this worker for its accelerator, but this PyTorch cannot use it: train anyway, on the CPU
        if log:
            log("This run asked for %s, but the PyTorch on this worker cannot use it (it has: %s): the networks run on the CPU. "
                "For %s, install %s on the worker." % (v, "; ".join(describe()), v, HOWTO.get(v, "its PyTorch backend")))
        found = dict(found)
        found[v] = {"device": "cpu", "name": "%s (not usable by this PyTorch: CPU)" % v}
    learner = found[v]["device"]
    errs = []
    for _, name, vendors, factory in PHYSICS:
        if v not in vendors:
            continue
        try:
            sim = factory(mjm, n, n_sub, found[v]["device"] if name != "MuJoCo (CPU)" else "cpu", log, cpu_max=cpu_max, nconmax=nconmax, njmax=njmax)
        except Exception as e:      # noqa: BLE001
            errs.append("%s: %s" % (name, e))
            continue
        LEARNER = learner if str(learner) != str(sim.tdev) else None
        if log:
            for e in errs:
                log("Physics: %s; the next engine is used." % e)
            if v not in ("nvidia", "cpu") and name == "MuJoCo (CPU)":
                log("Physics on the CPU cores for now (MuJoCo); %s runs the networks. EsaSim's physics for %s is on the way." % (found[v]["name"], v))
            if found[v].get("note"):
                log("%s: %s." % (found[v]["name"], found[v]["note"]))
        label = "%s · physics: %s · learner: %s" % (found[v]["name"], name, learner)
        return sim, label
    raise RuntimeError("No physics engine could start for %s: %s" % (v, "; ".join(errs)))


rl_sim.make_sim = make_sim


# ── the learner on its own device ────────────────────────────────────────────────────────────────────────────────────
_PPO = rl_ppo.PPO


class PPO(_PPO):
    """PPO whose networks and batch live on LEARNER while the robots live on the physics' device: what goes in is
    moved over, actions come back"""

    def __init__(self, torch, dev, *a, **k):
        self.env_dev = dev
        _PPO.__init__(self, torch, LEARNER or dev, *a, **k)

    def _in(self, x):
        return x.to(self.dev) if x is not None and hasattr(x, "to") else x

    def act(self, obs, priv, t=None, deterministic=False):
        return _PPO.act(self, self._in(obs), self._in(priv), t, deterministic).to(self.env_dev)

    def record(self, t, rew, done, timeout, priv_next):
        return _PPO.record(self, t, self._in(rew), self._in(done), self._in(timeout), self._in(priv_next))

    def update(self, priv_last, critic_only=False):
        return _PPO.update(self, self._in(priv_last), critic_only)


rl_ppo.PPO = PPO
for _m in ("rl_train", "rl_eval", "rl_drive", "rl_directions"):
    mod = sys.modules.get(_m)
    if mod is not None:
        if getattr(mod, "PPO", None) is _PPO:
            mod.PPO = PPO
        if getattr(mod, "make_sim", None) is _make_sim:
            mod.make_sim = make_sim
