"""Tables, figures and numbers of the paper from paper/data/seed-*/ (summary.json, curve_*.json). Usage: analyse.py [data folder]"""
import glob, json, os, sys, itertools
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
D = sys.argv[1] if len(sys.argv) > 1 else "dataF"          # the one final test run, with the repeated PPO trainings of seeds 7 and 8 (plan4.md)
ME = ["supermimic", "ppo"]; NAME = {"supermimic": "SuperMimic", "ppo": "PPO"}; COL = {"supermimic": "#0072B2", "ppo": "#D55E00"}
plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman", "Times New Roman", "DejaVu Serif"], "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6, "legend.frameon": False, "pdf.fonttype": 42})
S, C = {}, {}
for d in sorted(glob.glob(D + "/seed-*")):
    k = int(d.rsplit("-", 1)[1])
    if os.path.exists(d + "/summary.json"): S[k] = json.load(open(d + "/summary.json"))
    C[k] = {m: json.load(open(d + "/curve_%s.json" % m)) for m in ME if os.path.exists(d + "/curve_%s.json" % m)}
seeds = sorted(S); G1, G2 = [2, 3, 4, 5], [6, 7, 8, 9, 10, 11]; conf = G2; FAILED = []
rng = np.random.default_rng(0)
BATT, HOTEL = 421.2, 50.0          # Wh of the G1's battery; W of computer and sensors, assumed

from matplotlib.lines import Line2D
E6 = [json.load(open("data/final/eco-%d/summary.json" % s))["methods"]["supermimic"] for s in range(6, 12)]
FS = {s: json.load(open("data/final/fastsac-%d/summary.json" % s))["methods"]["fastsac"] for s in range(6, 12)}; F6 = list(FS.values()); CFS = "#8E44C9"      # FastSAC (plan5.md)
def legend(a, eco=False, **k): a.legend(handles=[Line2D([], [], color=COL[m], lw=1.2, label=NAME[m]) for m in ME] + ([Line2D([], [], color="#009E73", lw=1.8, label="C-SuperMimic")] if eco else []) + ([Line2D([], [], color=CFS, lw=1.8, label="FastSAC")] if eco or k.pop("fast", False) else []), fontsize=7, handlelength=1.2, **k)
mean = lambda rows, k: [float(np.mean([r[i][k] for r in rows])) for i in range(len(rows[0]))]
SHORT = {"grip": "Grip", "strength": "Weak motors", "noise": "Sensor noise", "lag": "Delay", "speed": "Speed", "load": "Payload", "fire": "Repeated hits"}
UNIT = {"grip": "(fraction)", "strength": "(fraction)", "noise": "(times)", "lag": "(ms)", "speed": "(m/s)", "load": "(kg)", "fire": "(N s each)"}
def pass90(c):
    r = next((r for r in c["rows"] if r.get("tests", 99) >= 32 and r.get("finish_pct", 0) >= 90), None)
    return (r["minutes"], r["env_steps_m"], r.get("gpu_wh")) if r else (None, None, None)
def lev(o, a, v): return next(r for r in o["sweeps"][a]["rows"] if r["level"] == v)
def nominal(o):          # the trained condition, pooled over the axes that have it as their first level
    R = [s["rows"][0] for s in o["sweeps"].values()]; w = np.array([r["walked_m"] for r in R]); f = lambda k: float((np.array([r[k] for r in R]) * w).sum() / w.sum())
    return {"finish_pct": float(np.mean([r["finish_pct"] for r in R])), "progress_pct": float(np.mean([r["progress_pct"] for r in R])), "mech": f("mech_j_m"), "copper": f("copper_j_m"), "speed": f("speed_mps"), "n": 96 * len(R)}
def energy(r, k=1.0): return (r.get("mech_j_m", r.get("mech")) + k * r.get("copper_j_m", r.get("copper")))
MEAS = [("Minutes to 90\\% finish", lambda s, m: pass90(C[s][m])[0] or 60.0, 1, -1), ("Steps to 90\\% (million)", lambda s, m: pass90(C[s][m])[1] if m in C[s] else None, 1, -1),
  ("Finish, trained condition (\\%)", lambda s, m: nominal(S[s]["methods"][m])["finish_pct"], 1, 1),
  ("$J_{50}$, random hit (N\\,s)", lambda s, m: S[s]["methods"][m]["shots"]["J50"], 1, 1), ("$J_{80}$, random hit (N\\,s)", lambda s, m: S[s]["methods"][m]["shots"]["J80"], 1, 1),
  ("$J_{50}$, own learned trap (N\\,s)", lambda s, m: S[s]["cross"][m + ">" + m]["J50"], 1, 1), ("Recovery time (s)", lambda s, m: S[s]["methods"][m]["shots"]["recovery_s"], 2, -1),
  ("Moving ground, levels 2--4 (\\%)", lambda s, m: float(np.mean([r["finish_pct"] for r in S[s]["methods"][m]["moving_ground"]["levels"] if r["level"] >= 2])), 1, 1),
  ("Unseen course (\\%)", lambda s, m: S[s]["methods"][m]["new_course"]["finish_pct"], 1, 1), ("Robustness score (\\%)", lambda s, m: S[s]["methods"][m]["robustness"], 1, 1),
  ("Course walked, 40\\,ms late (\\%)", lambda s, m: lev(S[s]["methods"][m], "lag", 40)["progress_pct"], 1, 1),
  ("Mechanical work (J/m)", lambda s, m: nominal(S[s]["methods"][m])["mech"], 0, -1), ("Mechanical + copper (J/m)", lambda s, m: energy(nominal(S[s]["methods"][m])), 0, -1)]
def attempt_se(t, s, m):
    """the spread of one policy's measure over its attempts, where the summary allows it: binomial, or from the measure's own interval"""
    o = S[s]["methods"][m] if s in S else None
    if o is None or t.startswith(("Minutes", "Steps")): return 0.0
    ci = lambda c: (c[1] - c[0]) / 3.92 if c else 0.0
    if "random hit" in t: return ci(o["shots"]["J50_ci" if "50" in t else "J80_ci"])
    if "learned trap" in t: return ci(S[s]["cross"][m + ">" + m]["J50_ci"])
    bino = lambda p, n: 100 * np.sqrt(max(p / 100 * (1 - p / 100), 1e-9) / n)
    if t.startswith("Moving"): return bino(np.mean([r["finish_pct"] for r in o["moving_ground"]["levels"] if r["level"] >= 2]), 3 * o["moving_ground"]["levels"][0]["attempts"])
    if t.startswith("Unseen"): return bino(o["new_course"]["finish_pct"], o["new_course"]["attempts"])
    if t.startswith("Finish"): return bino(nominal(o)["finish_pct"], nominal(o)["n"])
    if t.startswith("Robustness"): return ci(o["robustness_ci"])
    return 0.0          # shares of the course and energies: seeds only
def boot(d, se):
    """95 % interval of the mean paired difference: seeds resampled, then attempts (as noise of each seed's own size)"""
    d, se = np.array(d, float), np.array(se, float)
    if len(d) < 2: return np.nan, np.nan
    i = rng.integers(0, len(d), (20000, len(d)))
    return np.percentile((d[i] + rng.normal(size=i.shape) * se[i]).mean(1), [2.5, 97.5])
num = lambda x, n: "--" if x is None or not np.isfinite(x) else "%.*f" % (n, x)
PV = {c["name"][:2]: c for c in json.load(open("confirmF_6_11.json"))}; PKEY = {"$J_{50}$, random": "H2", "Moving": "H3", "Minutes": "H1", "Course walked": "H4", "Mechanical work": "H5"}
rows = []
def group(V, t, g):
    ok = [s for s in g if None not in (V[ME[0]][s], V[ME[1]][s])]; d = [V[ME[0]][s] - V[ME[1]][s] for s in ok]
    lo, hi = boot(d, [np.hypot(attempt_se(t, s, ME[0]), attempt_se(t, s, ME[1])) for s in ok]); return d, lo, hi, [float(np.mean([V[m][s] for s in ok])) for m in ME]
for t, f, n, sg in MEAS:
    V = {m: {s: f(s, m) for s in seeds} for m in ME}; d, lo, hi, mu = group(V, t, G2); rows.append((t, V, d, lo, hi, n, *mu))
with open("tab_main.tex", "w") as f:
    f.write("\\begin{tabular}{@{}lrrcrrrccc@{}}\n\\toprule\n& \\multicolumn{3}{c}{Seeds 2--5} & \\multicolumn{6}{c}{Seeds 6--11 (confirmation)}\\\\\n\\cmidrule(lr){2-4}\\cmidrule(l){5-10}\n Measure & SM & PPO & Sign & SM & PPO & Diff. & 95\\% CI & Sign & $p$\\\\\n\\midrule\n")
    sign = lambda d: "%d/%d" % (max(sum(x > 0 for x in d), sum(x < 0 for x in d)), len(d))
    for t, V, d, lo, hi, n, a, b in rows:
        d1, _, _, (a1, b1) = group(V, t, G1); p = next((PV[k] for q, k in PKEY.items() if t.startswith(q)), None)
        f.write(" & ".join([t, num(a1, n), num(b1, n), sign(d1), num(a, n), num(b, n), num(np.mean(d), n), "[%s, %s]" % (num(lo, n), num(hi, n)), sign(d), "" if p is None else ("%.3f" % p["p"]) + ("" if p["name"][:2] in ("H1", "H2", "H3") else "$^{b}$")]) + "\\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")
# ── the decision method ──
RANGE = {q["key"]: q["ranges"] for q in S[seeds[0]]["missions"]}; TITLE = {"warehouse": "Warehouse, payload", "wet": "Outdoors, wet", "crowd": "Crowd that bumps it", "remote": "Remote control, delay", "worn": "Worn robot", "site": "Damaged site"}
def curve(o, a, key):
    R = o["sweeps"][a]["rows"]; x = np.array([r["level"] for r in R], float); y = np.array([energy(r) if key == "energy" else r[key] for r in R], float); i = np.argsort(x); return x[i], y[i]
def forecast(o, ranges):
    n = nominal(o); s, e = n["finish_pct"] / 100, energy({"mech": n["mech"], "copper": n["copper"]})
    for a, (lo, hi) in ranges.items():
        if a not in o["sweeps"]: continue
        g = np.linspace(lo, hi, 41); x, y = curve(o, a, "finish_pct"); s *= np.interp(g, x, y).mean() / max(y[np.argmin(abs(x - {"grip": 1, "strength": 1, "noise": 1, "lag": 0, "speed": .6, "load": 0, "fire": 0}[a]))], 1)
        x, w = curve(o, a, "energy"); e *= np.interp(g, x, w).mean() / w[np.argmin(abs(x - {"grip": 1, "strength": 1, "noise": 1, "lag": 0, "speed": .6, "load": 0, "fire": 0}[a]))]
    return min(100, 100 * s), e
P = []
for s in seeds:
    for k in RANGE:
        F = {m: forecast(S[s]["methods"][m], RANGE[k]) for m in ME}; T = {m: S[s]["methods"][m]["missions"][k] for m in ME}
        P.append(dict(seed=s, k=k, F=F, T={m: T[m]["finish_pct"] for m in ME}, E={m: energy(T[m]) for m in ME}, v={m: T[m]["speed_mps"] for m in ME}))
def rule(fn, Q):
    reg, ok = [], []
    for p in Q:
        c = max(ME, key=lambda m: fn(p, m)); b = max(p["T"].values()); reg.append(b - p["T"][c]); ok.append(p["T"][c] >= b - 1e-9)
    return np.mean(ok) * 100, np.mean(reg), np.max(reg)
RULES = [("Mission forecast (this paper)", lambda p, m: p["F"][m][0]), ("Trained condition only", lambda p, m: nominal(S[p["seed"]]["methods"][m])["finish_pct"]), ("Mean robustness score", lambda p, m: S[p["seed"]]["methods"][m]["robustness"]),
  ("Fastest to train", lambda p, m: -(pass90(C[p["seed"]][m])[0] or 1e9) if m in C[p["seed"]] else 0), ("Always PPO", lambda p, m: m == "ppo"), ("Always SuperMimic", lambda p, m: m == "supermimic")]
with open("tab_rules.tex", "w") as f:
    f.write("\\begin{tabular}{@{}lrrrrr@{}}\n\\toprule\n& \\multicolumn{2}{c}{Seeds 2--5} & \\multicolumn{3}{c}{Seeds 6--11}\\\\\n\\cmidrule(lr){2-3}\\cmidrule(l){4-6}\nRule & Right & Loss & Right & Loss & Worst\\\\\n\\midrule\n")
    for t, fn in RULES:
        q1, q2 = [p for p in P if p["seed"] in G1], [p for p in P if p["seed"] in G2]; a1, b1, _ = rule(fn, q1); a, b, c = rule(fn, q2); f.write("%s & %d/%d & %.1f & %d/%d & %.1f & %.1f\\\\\n" % (t, round(a1 * len(q1) / 100), len(q1), b1, round(a * len(q2) / 100), len(q2), b, c))
    f.write("\\bottomrule\n\\end{tabular}\n")
rngkm = lambda e, v: BATT * 3600 / (e + HOTEL / max(v, .05)) / 1000
with open("tab_missions.tex", "w") as f:
    Q = lambda k: [p for p in P if p["k"] == k and p["seed"] in G2]
    f.write("\\begin{tabular}{@{}lrrrrrr@{}}\n\\toprule\n& \\multicolumn{2}{c}{Forecast (\\%)} & \\multicolumn{2}{c}{Simulated (\\%)} & \\multicolumn{2}{c}{Range (km)}\\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(l){6-7}\nMission & SM & PPO & SM & PPO & SM & PPO\\\\\n\\midrule\n")
    for k in RANGE: f.write(TITLE[k] + " & " + " & ".join(["%.0f" % np.mean([p["F"][m][0] for p in Q(k)]) for m in ME] + ["%.0f" % np.mean([p["T"][m] for p in Q(k)]) for m in ME] + ["%.1f" % np.mean([rngkm(p["E"][m], p["v"][m]) for p in Q(k)]) for m in ME]) + "\\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")
# ── figures ──
fig, ax = plt.subplots(1, 2, figsize=(3.4, 1.75))
for m in ME:
    for s in C:
        if m in C[s]:
            r = [q for q in C[s][m]["rows"] if q.get("tests", 99) >= 32]
            for a, x in zip(ax, ("minutes", "env_steps_m")): a.plot([q[x] for q in r], [q["finish_pct"] for q in r], color=COL[m], lw=.7, ls=":" if (s, m) in FAILED else "--" if s == 1 else "-", alpha=.7, label=NAME[m] if s == min(C) else None)
for s in G2:
    r = [q for q in json.load(open("data/fastsac-seed-%d/curve_fastsac.json" % s))["rows"] if q["tests"] >= 32]
    for a, x in zip(ax, ("minutes", "env_steps_m")): a.plot([q[x] for q in r], [q["finish_pct"] for q in r], color=CFS, lw=.7, alpha=.7)
ax[1].set_xscale("log"); ax[0].set_xlabel("training time (min)"); ax[1].set_xlabel("simulated steps (million)"); ax[0].set_ylabel("test robots finishing (%)"); ax[1].set_yticklabels([]); ax[1].set_xlim(left=.004); legend(ax[1], fast=True, loc="center left", borderpad=0); fig.tight_layout(pad=.3); fig.savefig("fig/learning.pdf"); plt.close(fig)
fig, ax = plt.subplots(1, 2, figsize=(3.4, 1.75))
for m in ME:
    for s in seeds:
        q = S[s]["methods"][m]; kw = dict(color=COL[m], lw=.7, ls=":" if (s, m) in FAILED else "--" if s == 1 else "-", alpha=.7)
        ax[0].plot([r["J"] for r in q["shots"]["curve"]], [r["survive_pct"] for r in q["shots"]["curve"]], label=NAME[m] if s == seeds[0] else None, **kw)
        ax[1].plot([r["level"] for r in q["moving_ground"]["levels"]], [r["finish_pct"] for r in q["moving_ground"]["levels"]], **kw)
ax[0].plot(mean([o["shots"]["curve"] for o in E6], "J"), mean([o["shots"]["curve"] for o in E6], "survive_pct"), color="#009E73", lw=1.8, zorder=5)
ax[0].plot(mean([o["shots"]["curve"] for o in F6], "J"), mean([o["shots"]["curve"] for o in F6], "survive_pct"), color=CFS, lw=1.8, zorder=5)
ax[1].plot([r["level"] for r in E6[0]["moving_ground"]["levels"]], mean([o["moving_ground"]["levels"] for o in E6], "finish_pct"), color="#009E73", lw=1.8, zorder=5)
ax[1].plot([r["level"] for r in F6[0]["moving_ground"]["levels"]], mean([o["moving_ground"]["levels"] for o in F6], "finish_pct"), color=CFS, lw=1.8, zorder=5)
ax[0].set_xlabel("hit (N s)"); ax[0].set_ylabel("success (%)"); ax[1].set_xlabel("moving ground, level"); ax[1].set_yticklabels([]); [a.set_ylim(-3, 103) for a in ax]; legend(ax[1], True, loc="lower left"); fig.tight_layout(pad=.3); fig.savefig("fig/robust.pdf"); plt.close(fig)
axs = S[seeds[0]]["axes"]; fig, ax = plt.subplots(1, len(axs), figsize=(7.0, 1.55), sharey=True)
for a, q in zip(np.atleast_1d(ax), axs):
    for m in ME:
        for s in seeds: a.plot(range(len(q["levels"])), [r["progress_pct"] for r in S[s]["methods"][m]["sweeps"][q["key"]]["rows"]], color=COL[m], lw=.7, ls=":" if (s, m) in FAILED else "--" if s == 1 else "-", alpha=.7)
    a.plot(range(len(q["levels"])), mean([o["sweeps"][q["key"]]["rows"] for o in E6], "progress_pct"), color="#009E73", lw=1.8, zorder=5)
    a.plot(range(len(q["levels"])), mean([o["sweeps"][q["key"]]["rows"] for o in F6], "progress_pct"), color=CFS, lw=1.8, zorder=5)
    a.set_xticks(range(len(q["levels"]))); a.set_xticklabels([str(v).lstrip("0") if 0 < v < 1 else v for v in q["levels"]], fontsize=6); a.set_title(SHORT[q["key"]], fontsize=7.5); a.set_xlabel(UNIT[q["key"]], fontsize=7); a.set_ylim(-3, 103)
np.atleast_1d(ax)[0].set_ylabel("course walked (%)"); fig.tight_layout(pad=.3, w_pad=.5); fig.savefig("fig/sweeps.pdf"); plt.close(fig)
fig, a = plt.subplots(figsize=(3.4, 2.1))
for p in P:
    for m in ME: a.plot(p["F"][m][0], p["T"][m], "o" if p["seed"] > 1 else "x", ms=3.6, color=COL[m], alpha=.75)
a.plot([0, 100], [0, 100], color="#888", lw=.6); a.set_xlabel("forecast success (%)"); a.set_ylabel("simulated success (%)"); legend(a, loc="upper left"); fig.tight_layout(pad=.3); fig.savefig("fig/forecast.pdf"); plt.close(fig)
fig, a = plt.subplots(figsize=(3.4, 1.9)); K = np.linspace(0, 1.6, 40)
for m in ME:
    for s in [s for s in seeds if (s, m) not in FAILED]: n = nominal(S[s]["methods"][m]); a.plot(K, [n["mech"] + k * n["copper"] for k in K], color=COL[m], lw=.9, ls="--" if s == 1 else "-", label=NAME[m] if s == seeds[0] else None)
a.set_xlabel(r"copper-loss scale $\kappa$"); a.set_ylabel("motor energy (J/m)"); legend(a); fig.tight_layout(pad=.3); fig.savefig("fig/energy.pdf"); plt.close(fig)
F = np.array([[p["F"][m][0], p["T"][m]] for p in P if p["seed"] in G2 for m in ME])
json.dump({"seeds": seeds, "forecast_mae": float(abs(F[:, 0] - F[:, 1]).mean()), "forecast_bias": float((F[:, 0] - F[:, 1]).mean()), "rules": {t: rule(fn, [p for p in P if p["seed"] in G2]) for t, fn in RULES}, "rules_no8": {t: rule(fn, [p for p in P if p["seed"] in G2]) for t, fn in RULES}, "rules_by_seed": {t: {s: rule(fn, [p for p in P if p["seed"] == s])[:2] for s in seeds} for t, fn in RULES},
  "hyp": {t: [d, float(lo), float(hi)] for t, V, d, lo, hi, n, a, b in rows}, "values": {t: V for t, V, *_ in rows}, "kappa": {s: {str(k): {m: energy(nominal(S[s]["methods"][m]), k) for m in ME} for k in (0, .25, .5, 1, 1.5)} for s in seeds}, "missions": P, "snapshots": {s: {m: S[s]["methods"][m].get("snapshots") for m in ME} for s in seeds}, "cross": {s: {k: v["J50"] for k, v in S[s]["cross"].items()} for s in seeds}, "nominal": {s: {m: nominal(S[s]["methods"][m]) for m in ME} for s in seeds},
  "gpu": {s: {m: (C[s][m]["rows"][-1].get("gpu_wh"), pass90(C[s][m])) for m in C[s]} for s in C}}, open("numbers.json", "w"), indent=1)
print(open("tab_main.tex").read()); print(open("tab_rules.tex").read()); print(open("tab_missions.tex").read()); print(open("numbers.json").read()[:600])
# ── C-SuperMimic: the energy price (plan3.md) ──
EC = {s: json.load(open("data/final/eco-%d/summary.json" % s))["methods"]["supermimic"] for s in G2}; CE = "#009E73"; W3 = {"C": EC, "S": {s: S[s]["methods"]["supermimic"] for s in G2}, "P": {s: S[s]["methods"]["ppo"] for s in G2}}
mg = lambda o: float(np.mean([r["finish_pct"] for r in o["moving_ground"]["levels"] if r["level"] >= 2])); CF = {c["name"][:2]: c for c in json.load(open("confirm_eco.json"))}
KE = {s: json.load(open("data/eco-seed-%d/curve_supermimic.json" % s)) for s in G2}; T9 = {"C": {s: pass90(KE[s])[0] for s in G2}, "S": {s: pass90(C[s]["supermimic"])[0] for s in G2}, "P": {s: pass90(C[s]["ppo"])[0] for s in G2}}
R3 = [("Mechanical + copper (J/m)", lambda o: energy(nominal(o)), 0, "C1"), ("Mechanical work (J/m)", lambda o: nominal(o)["mech"], 0, "C2"), ("$J_{50}$, random hit (N\\,s)", lambda o: o["shots"]["J50"], 1, "C3"), ("Moving ground, levels 2--4 (\\%)", mg, 1, "C4"), ("Minutes to 90\\% finish", None, 1, "C5"),
  ("Walking speed (m/s)", lambda o: nominal(o)["speed"], 2, ""), ("Unseen course (\\%)", lambda o: o["new_course"]["finish_pct"], 1, ""), ("Walked, 40\\,ms late (\\%)", lambda o: lev(o, "lag", 40)["progress_pct"], 1, ""), ("Walked, 40\\% motor strength (\\%)", lambda o: lev(o, "strength", .4)["progress_pct"], 1, ""),
  ("Walked, 4\\,kg extra (\\%)", lambda o: lev(o, "load", 4)["progress_pct"], 1, ""), ("Walked, 8\\,kg extra (\\%)", lambda o: lev(o, "load", 8)["progress_pct"], 1, ""), ("Walked, grip 0.35 (\\%)", lambda o: lev(o, "grip", .35)["progress_pct"], 1, "")]
with open("tab_eco.tex", "w") as f:
    f.write("\\begin{tabular}{@{}lrrrcc@{}}\n\\toprule\nMeasure & C-SM & SM & PPO & Pairs & $p$\\\\\n\\midrule\n")
    for t, fn, n, c in R3:
        v = {k: [T9[k][s] if fn is None else fn(W3[k][s]) for s in G2] for k in "CSP"}; hi = sum(a > b for a, b in zip(v["C"], v["S"]))
        f.write("%s & %s & %s & %s & %d/6 & %s\\\\\n" % (t, *[num(np.mean(v[k]), n) for k in "CSP"], hi, "%.3f" % CF[c]["p"] if c else ""))
    f.write("\\bottomrule\n\\end{tabular}\n")
PIL = [(0, "data/final/seed-1"), (10, "data/eco-10"), (20, "data/eco-20"), (40, "data/final/eco-1")]; PO = {k: json.load(open(d + "/summary.json"))["methods"]["supermimic"] for k, d in PIL}
fig, ax = plt.subplots(1, 2, figsize=(3.4, 1.9)); x = [k for k, _ in PIL]
ax[0].plot(x, [energy(nominal(PO[k])) for k in x], "o-", color=CE, ms=3, lw=1); ax[0].set_ylim(0, 900); ax[0].set_xlabel("energy price (%)"); ax[0].set_ylabel("motor energy (J/m)")
for lab, fn, st in (("hit $J_{50}$ (N s)", lambda o: o["shots"]["J50"], "o-"), ("walked, 8 kg (%)", lambda o: lev(o, "load", 8)["progress_pct"], "s--"), ("walked, 40 ms late (%)", lambda o: lev(o, "lag", 40)["progress_pct"], "^:")): ax[1].plot(x, [fn(PO[k]) for k in x], st, color="#333" if "hit" in lab else "#CC79A7" if "kg" in lab else "#56B4E9", ms=3, lw=1, label=lab)
ax[1].set_ylim(0, 128); ax[1].set_xlabel("energy price (%)"); ax[1].legend(fontsize=5.8, loc="upper center", handlelength=1.8, borderpad=0); fig.tight_layout(pad=.3); fig.savefig("fig/price.pdf"); plt.close(fig)
# three policies to choose from
P3 = []
for s in G2:
    for k in RANGE:
        F3 = {q: forecast(W3[q][s], RANGE[k])[0] for q in "CSP"}; T3 = {q: W3[q][s]["missions"][k]["finish_pct"] for q in "CSP"}; P3.append((s, k, F3, T3))
def rule3(fn):
    g = []
    for s, k, F3, T3 in P3: c = max("CSP", key=lambda q: fn(s, F3, q)); g.append(max(T3.values()) - T3[c])
    return sum(v < 1e-9 for v in g), len(g), float(np.mean(g)), float(max(g))
X = {"three": {"forecast": rule3(lambda s, F, q: F[q]), "always C-SM": rule3(lambda s, F, q: q == "C"), "always SM": rule3(lambda s, F, q: q == "S"), "always PPO": rule3(lambda s, F, q: q == "P"), "robustness": rule3(lambda s, F, q: W3[q][s]["robustness"])},
  "best": {k: {q: sum(T3[q] >= max(T3.values()) - 1e-9 for s, kk, F3, T3 in P3 if kk == k) for q in "CSP"} for k in RANGE}, "range_km": {q: float(np.mean([rngkm(energy(nominal(W3[q][s])), nominal(W3[q][s])["speed"]) for s in G2])) for q in "CSP"}, "watts": {q: [round(energy(nominal(W3[q][s])) * nominal(W3[q][s])["speed"]) for s in G2] for q in "CSP"},
  "mission_means": {k: {q: [round(float(np.mean([F3[q] for s, kk, F3, T3 in P3 if kk == k]))), round(float(np.mean([T3[q] for s, kk, F3, T3 in P3 if kk == k])))] for q in "CSP"} for k in RANGE}}
json.dump(X, open("numbers_eco.json", "w"), indent=1); print(open("tab_eco.tex").read()); print(json.dumps(X))

# ── FastSAC (plan5.md) and all four policies ──
KF = {s: json.load(open("data/fastsac-seed-%d/curve_fastsac.json" % s)) for s in G2}; W3["F"] = FS; T9["F"] = {s: pass90(KF[s])[0] for s in G2}
ST = {"F": {s: pass90(KF[s])[1] for s in G2}, "P": {s: pass90(C[s]["ppo"])[1] for s in G2}, "S": {s: pass90(C[s]["supermimic"])[1] for s in G2}, "C": {s: pass90(KE[s])[1] for s in G2}}
CX = {c["name"][:2]: c for c in json.load(open("confirm_fast.json"))}
R4 = [("F1 Minutes to 90\\% finish", T9, 1, "F1"), ("F2 $J_{50}$, random hit (N\\,s)", lambda o: o["shots"]["J50"], 1, "F2"), ("Steps to 90\\% (million)", ST, 1, ""), ("Moving ground, 2--4 (\\%)", mg, 1, ""), ("Unseen course (\\%)", lambda o: o["new_course"]["finish_pct"], 1, ""), ("Walked, 40\\,ms late (\\%)", lambda o: lev(o, "lag", 40)["progress_pct"], 1, ""),
  ("Walked, 50\\% motors (\\%)", lambda o: lev(o, "strength", .5)["progress_pct"], 1, ""), ("Walked, 8\\,kg extra (\\%)", lambda o: lev(o, "load", 8)["progress_pct"], 1, ""), ("Mechanical work (J/m)", lambda o: nominal(o)["mech"], 0, ""), ("Mech.\\ + copper (J/m)", lambda o: energy(nominal(o)), 0, "")]
with open("tab_fast.tex", "w") as f:
    f.write("\\begin{tabular}{@{}lrrrrcc@{}}\n\\toprule\nMeasure & FastSAC & PPO & SM & C-SM & Pairs & $p$\\\\\n\\midrule\n")
    for t, fn, n, c in R4:
        v = {k: [fn[k][s] if isinstance(fn, dict) else fn(W3[k][s]) for s in G2] for k in "FPSC"}
        f.write("%s & %s & %d/6 & %s\\\\\n" % (t, " & ".join(num(np.mean(v[k]), n) for k in "FPSC"), sum(a > b for a, b in zip(v["F"], v["P"])), "%.3f" % CX[c]["p"] if c else ""))
    f.write("\\bottomrule\n\\end{tabular}\n")
P4 = [(s, k, {q: forecast(W3[q][s], RANGE[k])[0] for q in "FPSC"}, {q: W3[q][s]["missions"][k]["finish_pct"] for q in "FPSC"}) for s in G2 for k in RANGE]
def rule4(fn):
    g = []
    for s, k, F_, T_ in P4: c = max("CSPF", key=lambda q: fn(s, F_, q)); g.append(max(T_.values()) - T_[c])
    return sum(v < 1e-9 for v in g), len(g), round(float(np.mean(g)), 2), round(float(max(g)), 1)
Y = {"rules": {"forecast": rule4(lambda s, F, q: F[q]), **{"always " + z: rule4(lambda s, F, q, z=z: q == z) for z in "CSPF"}, "fastest learner": rule4(lambda s, F, q: -T9[q][s]), "trained condition": rule4(lambda s, F, q: np.mean([w["rows"][0]["finish_pct"] for w in W3[q][s]["sweeps"].values()])), "robustness": rule4(lambda s, F, q: W3[q][s]["robustness"])},
  "fastsac best": sum(T_["F"] >= max(T_.values()) - 1e-9 for *_, T_ in P4), "nominal finish": {q: [round(float(np.mean([w["rows"][0]["finish_pct"] for w in W3[q][s]["sweeps"].values()])), 1) for s in G2] for q in "FPSC"}, "F_bias": round(float(np.mean([F_["F"] - T_["F"] for _, _, F_, T_ in P4])), 1),
  "watts F": [round(energy(nominal(FS[s])) * nominal(FS[s])["speed"]) for s in G2], "energy range F": [round(energy(nominal(FS[s]))) for s in G2], "t90": {q: [round(min(T9[q].values()), 1), round(max(T9[q].values()), 1)] for q in "FPSC"}, "steps": {q: [round(min(ST[q].values()), 1), round(max(ST[q].values()), 1)] for q in "FPSC"}, "FvsP choice": sum((F_["F"] > F_["P"]) == (T_["F"] > T_["P"]) or T_["F"] == T_["P"] for _, _, F_, T_ in P4)}
Y = json.loads(json.dumps(Y, default=float)); json.dump(Y, open("numbers_four.json", "w"), indent=1); print(open("tab_fast.tex").read()); print(json.dumps(Y))
