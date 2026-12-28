"""C1 to C5 of plan3.md: C-SuperMimic (energy price 40 %) against SuperMimic, seeds 6 to 11 alone, exact one-sided sign-flip tests in a fixed order,
stopping at the first that fails at 0.05. Written before any final test had finished. Everything comes from the one test run of plan4.md (data/final).
J50 that does not exist counts as 0, a training that never passes 90 % as 60 minutes, as in confirm.py."""
import itertools, json, sys
import numpy as np
D = "data"; seeds = range(6, 12)
C = {s: json.load(open(f"{D}/final/eco-{s}/summary.json"))["methods"]["supermimic"] for s in seeds}
S = {s: json.load(open(f"{D}/final/seed-{s}/summary.json"))["methods"]["supermimic"] for s in seeds}
P = {s: json.load(open(f"{D}/final/seed-{s}/summary.json"))["methods"]["ppo"] for s in seeds}
cu = lambda f: json.load(open(f))["rows"]
KC, KS = {s: cu(f"{D}/eco-seed-{s}/curve_supermimic.json") for s in seeds}, {s: cu(f"{D}/seed-{s}/curve_supermimic.json") for s in seeds}
t90 = lambda R: next((r["minutes"] for r in R if r.get("tests", 99) >= 32 and r.get("finish_pct", 0) >= 90), 60.0)
def energy(o, k):
    R = [w["rows"][0] for w in o["sweeps"].values()]; w = np.array([r["walked_m"] for r in R])
    return float((np.array([r["mech_j_m"] + k * r["copper_j_m"] for r in R]) * w).sum() / w.sum())
j50 = lambda o: o["shots"]["J50"] or 0.0
moving = lambda o: float(np.mean([r["finish_pct"] for r in o["moving_ground"]["levels"] if r["level"] >= 2]))
flip = lambda d: float(np.mean([np.mean(np.array(d) * e) >= np.mean(d) - 1e-12 for e in itertools.product((1, -1), repeat=len(d))]))          # one-sided: is the mean above 0?
T = [("C1 less total energy (J/m)", lambda s: (energy(C[s], 1), energy(S[s], 1)), lambda c, b: b - c), ("C2 less mechanical work (J/m)", lambda s: (energy(C[s], 0), energy(S[s], 0)), lambda c, b: b - c),
     ("C3 J50 at least 90 % (N s)", lambda s: (j50(C[s]), j50(S[s])), lambda c, b: c - 0.9 * b), ("C4 moving ground, at most 5 points fewer (%)", lambda s: (moving(C[s]), moving(S[s])), lambda c, b: c - b + 5),
     ("C5 90 % within 1.5 times the time (min)", lambda s: (t90(KC[s]), t90(KS[s])), lambda c, b: 1.5 * b - c)]
go, out = True, []
for name, f, margin in T:
    v = [f(s) for s in seeds]; d = [margin(*x) for x in v]; p = flip(d); ok = go and p < 0.05
    out.append(dict(name=name, c=[round(x[0], 1) for x in v], sm=[round(x[1], 1) for x in v], margin=[round(x, 1) for x in d], p=p, tested=go, confirmed=ok)); go = ok
    print(name, "| C-SM", out[-1]["c"], "| SM", out[-1]["sm"], "| p=%.3f" % p, "CONFIRMED" if ok else "not confirmed" if out[-1]["tested"] else "descriptive")
print("\ndescriptive, means C-SM / SM / PPO")
row = lambda n, f: print("%-34s %7.1f %7.1f %7.1f   pairs C-SM above SM: %d/6" % (n, *[np.mean([f(Q[s]) for s in seeds]) for Q in (C, S, P)], sum(f(C[s]) > f(S[s]) for s in seeds)))
for ax, w in C[6]["sweeps"].items():
    for i, r in enumerate(w["rows"]): row("%s %s, walked %%" % (ax, r["level"]), lambda o, ax=ax, i=i: o["sweeps"][ax]["rows"][i]["progress_pct"])
row("unseen course %", lambda o: o["new_course"]["finish_pct"]); row("total energy J/m", lambda o: energy(o, 1)); row("mechanical J/m", lambda o: energy(o, 0)); row("J50", j50); row("moving ground 2-4", moving); row("robustness", lambda o: o["robustness"])
for m in C[6]["missions"]: row("mission " + m, lambda o, m=m: o["missions"][m]["finish_pct"])
json.dump(out, open("confirm_eco.json", "w"), indent=1)
