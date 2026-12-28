"""F1 and F2 of plan5.md: FastSAC (settings A) against PPO, seeds 6 to 11, exact one-sided sign-flip tests in a fixed order, stopping at the
first that fails at 0.05. Written before any stress test of a FastSAC policy. PPO: the final test run of plan4.md, with the repeated trainings of
seeds 7 and 8. J50 that does not exist counts as 0, a training that never passes 90 % as 60 minutes, as in confirm.py. The rest is descriptive."""
import itertools, json, os
import numpy as np
D = "data"; seeds = range(6, 12)
summ = lambda f, m: json.load(open(f"{D}/final/{f}/summary.json"))["methods"][m]
F = {s: summ(f"fastsac-{s}", "fastsac") for s in seeds}
P, S, C = {s: summ(f"seed-{s}", "ppo") for s in seeds}, {s: summ(f"seed-{s}", "supermimic") for s in seeds}, {s: summ(f"eco-{s}", "supermimic") for s in seeds}
cu = lambda f: json.load(open(f))["rows"]
ppo = lambda s: f"{D}/seed-{s}-rerun/curve_ppo.json" if os.path.exists(f"{D}/seed-{s}-rerun/curve_ppo.json") else f"{D}/seed-{s}/curve_ppo.json"
KF = {s: cu(f"{D}/fastsac-seed-{s}/curve_fastsac.json") for s in seeds}; KP = {s: cu(ppo(s)) for s in seeds}
KS = {s: cu(f"{D}/seed-{s}/curve_supermimic.json") for s in seeds}; KC = {s: cu(f"{D}/eco-seed-{s}/curve_supermimic.json") for s in seeds}
hit = lambda R: next((r for r in R if r.get("tests", 99) >= 32 and r.get("finish_pct", 0) >= 90), None)
t90 = lambda R: hit(R)["minutes"] if hit(R) else 60.0
def energy(o, k):
    R = [w["rows"][0] for w in o["sweeps"].values()]; w = np.array([r["walked_m"] for r in R])
    return float((np.array([r["mech_j_m"] + k * r["copper_j_m"] for r in R]) * w).sum() / w.sum())
j50 = lambda o: o["shots"]["J50"] or 0.0
moving = lambda o: float(np.mean([r["finish_pct"] for r in o["moving_ground"]["levels"] if r["level"] >= 2]))
flip = lambda d: float(np.mean([np.mean(np.array(d) * e) >= np.mean(d) - 1e-12 for e in itertools.product((1, -1), repeat=len(d))]))          # one-sided: is the mean above 0?
T = [("F1 less time to 90 % (min)", lambda s: (t90(KF[s]), t90(KP[s])), lambda f, p: p - f), ("F2 J50 at least 90 % of PPO's (N s)", lambda s: (j50(F[s]), j50(P[s])), lambda f, p: f - 0.9 * p)]
go, out = True, []
for name, f, margin in T:
    v = [f(s) for s in seeds]; d = [margin(*x) for x in v]; p = flip(d); ok = go and p < 0.05
    out.append(dict(name=name, fastsac=[round(x[0], 1) for x in v], ppo=[round(x[1], 1) for x in v], margin=[round(x, 1) for x in d], p=p, tested=go, confirmed=ok)); go = ok
    print(name, "| FastSAC", out[-1]["fastsac"], "| PPO", out[-1]["ppo"], "| p=%.3f" % p, "CONFIRMED" if ok else "not confirmed" if out[-1]["tested"] else "descriptive")
print("\ndescriptive, means FastSAC / PPO / SM / C-SM; pairs in which FastSAC is above each")
def row(n, f, Q=(F, P, S, C)): print("%-32s" % n, *["%7.1f" % np.mean([f(q[s]) for s in seeds]) for q in Q], "  ", *["%d/6" % sum(f(Q[0][s]) > f(q[s]) for s in seeds) for q in Q[1:]])
row("minutes to 90 %", t90, (KF, KP, KS, KC)); row("million steps to 90 %", lambda R: (hit(R) or R[-1])["env_steps_m"], (KF, KP, KS, KC))
for ax, w in F[6]["sweeps"].items():
    for i, r in enumerate(w["rows"]): row("%s %s, walked %%" % (ax, r["level"]), lambda o, ax=ax, i=i: o["sweeps"][ax]["rows"][i]["progress_pct"])
row("unseen course %", lambda o: o["new_course"]["finish_pct"]); row("total energy J/m", lambda o: energy(o, 1)); row("mechanical J/m", lambda o: energy(o, 0)); row("J50", j50); row("moving ground 2-4", moving); row("robustness", lambda o: o["robustness"])
row("speed m/s x100", lambda o: 100 * np.mean([w["rows"][0]["speed_mps"] for w in o["sweeps"].values()]))
for m in F[6]["missions"]: row("mission " + m, lambda o, m=m: o["missions"][m]["finish_pct"])
json.dump(out, open("confirm_fast.json", "w"), indent=1)
