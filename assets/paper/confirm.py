"""The confirmation of plan2.md: seeds 6 to 11 alone, exact two-sided sign-flip tests in a fixed order. Written before any of these tests had finished.
Rules fixed at the same time, for a training that failed: no pass of 90 % counts as 60 minutes (plan2.md); a J50 that does not exist, because the
policy falls without being hit, counts as 0. Usage: confirm.py [first seed] [last seed]"""
import itertools, json, sys
import numpy as np
D = "data"; lo, hi = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (6, 11); seeds = range(lo, hi + 1); A, B = "supermimic", "ppo"
S = {s: json.load(open(f"{D}/seed-{s}/summary.json")) for s in seeds}; C = {s: {m: json.load(open(f"{D}/seed-{s}/curve_{m}.json")) for m in (A, B)} for s in seeds}
o = lambda s, m: S[s]["methods"][m]
def t90(s, m): return next((r["minutes"] for r in C[s][m]["rows"] if r.get("tests", 99) >= 32 and r.get("finish_pct", 0) >= 90), None)
def mech(s, m, k=0.0):
    R = [w["rows"][0] for w in o(s, m)["sweeps"].values()]; w = np.array([r["walked_m"] for r in R])
    return float((np.array([r["mech_j_m"] + k * r["copper_j_m"] for r in R]) * w).sum() / w.sum())
j50 = lambda x: x if x is not None else 0.0
moving = lambda s, m: float(np.mean([r["finish_pct"] for r in o(s, m)["moving_ground"]["levels"] if r["level"] >= 2]))
lag = lambda s, m: next(r for r in o(s, m)["sweeps"]["lag"]["rows"] if r["level"] == 40)["progress_pct"]
def flip(d):
    d = np.array(d, float); t = abs(d.mean()); return float(np.mean([abs(np.mean(d * np.array(e))) >= t - 1e-12 for e in itertools.product((1, -1), repeat=len(d))]))
def boot(d, n=20000):
    r = np.random.default_rng(0); d = np.array(d, float); return [float(v) for v in np.percentile(d[r.integers(0, len(d), (n, len(d)))].mean(1), [2.5, 97.5])]
H = [("H2 J50 random hits (N s)", lambda s, m: j50(o(s, m)["shots"]["J50"]), 1), ("H3 moving ground 2-4 (%)", moving, 1), ("H1 minutes to 90 %", lambda s, m: t90(s, m) or 60.0, -1),
     ("H5 mechanical work (J/m)", mech, 1), ("H4 course walked, 40 ms late (%)", lag, -1)]
go, out = True, []
for name, f, sign in H:
    a, b = [f(s, A) for s in seeds], [f(s, B) for s in seeds]; d = np.subtract(a, b); p = flip(d); right = np.sign(d.mean()) == sign; ok = go and p < 0.05 and bool(right)
    out.append(dict(name=name, sm=[round(x, 1) for x in a], ppo=[round(x, 1) for x in b], mean=[float(np.mean(a)), float(np.mean(b))], diff=float(d.mean()), ci=boot(d), p=p, direction=bool(right), confirmed=ok, tested=go)); go = ok
    print(name, "| SM", out[-1]["sm"], "| PPO", out[-1]["ppo"], "| diff %.1f [%.1f, %.1f]" % (d.mean(), *out[-1]["ci"]), "p=%.3f" % p, "CONFIRMED" if ok else "not confirmed" if out[-1]["tested"] else "descriptive")
print("never passed 90 %:", [(s, m) for s in seeds for m in (A, B) if t90(s, m) is None])
for k in (0, .5, 1): print("energy with copper x", k, [round(mech(s, A, k) - mech(s, B, k)) for s in seeds])
print("unseen course", [(o(s, A)["new_course"]["finish_pct"], o(s, B)["new_course"]["finish_pct"]) for s in seeds])
json.dump(out, open("confirm_%d_%d.json" % (lo, hi), "w"), indent=1)
