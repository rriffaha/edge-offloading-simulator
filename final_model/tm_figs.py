"""tm_figs.py - figures for the final report/presentation from results_tm/*.csv (white background, large text)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results_tm")
OUT = os.path.join(HERE, "figures_tm")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 15, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.25, "figure.dpi": 150, "savefig.bbox": "tight", "lines.linewidth": 2.2})
M = ["local", "edge", "pi1", "tree", "minpred"]
COL = {"local": "#7a7a7a", "edge": "#c0392b", "pi1": "#0b6e99", "tree": "#2e8b57", "minpred": "#e69f00"}
MK = {"local": "s", "edge": "^", "pi1": "o", "tree": "D", "minpred": "v"}
LAB = {"local": "Always local", "edge": "Always edge", "pi1": "Rule $\\pi_1$", "tree": "Learned tree", "minpred": "Min-predicted-time"}


def lines(ax, d, xcol, ycol, cicol, methods=M, scale=100.0):
    for m in methods:
        s = d[d.method == m].sort_values(xcol)
        ax.errorbar(s[xcol], s[ycol] * scale, yerr=s[cicol] * scale, color=COL[m], marker=MK[m], capsize=3, label=LAB[m],
                    ls="--" if m in ("minpred",) else "-")


def save(fig, name):
    fig.savefig(os.path.join(OUT, name)); fig.savefig(os.path.join(OUT, name.replace(".png",".pdf"))); plt.close(fig); print("wrote", name)


# Fig 2 / Fig 6: load sweep
a = pd.read_csv(f"{R}/alpha.csv")
fig, ax = plt.subplots(figsize=(8.5, 5))
lines(ax, a, "x", "dmr", "dmr_ci")
ax.set_xticks([0.7, 1.0, 1.4]); ax.set_xlabel("Workload demand multiplier $\\alpha$"); ax.set_ylabel("Deadline-miss rate (%)")
ax.legend(frameon=False, fontsize=12); ax.set_title("Aging GPU, moderate network, $\\lambda_{bg}$=0.05")
save(fig, "fig2_dmr_vs_load.png")
fig, ax = plt.subplots(figsize=(8.5, 5))
lines(ax, a, "x", "edge_ms_per_arr", "edge_ms_per_arr_ci", methods=["edge", "pi1", "tree", "minpred"], scale=1.0)
ax.set_xticks([0.7, 1.0, 1.4]); ax.set_xlabel("Workload demand multiplier $\\alpha$"); ax.set_ylabel("Client edge-GPU service (ms/arrival)")
ax.legend(frameon=False, fontsize=12); ax.set_title("Edge GPU consumed by the client")
save(fig, "fig6_edge_gpu_vs_load.png")

# Fig 3: outcomes at alpha = 1
n = a[a.x == 1.0].set_index("method").loc[M]
fig, ax = plt.subplots(figsize=(8.5, 5))
bot = np.zeros(len(M))
for k, c, lab in [("ontime", "#2e8b57", "On time"), ("late", "#e69f00", "Completed late"), ("dropped", "#c0392b", "Dropped at admission"),
                  ("unfinished", "#7a7a7a", "Unfinished")]:
    ax.bar(range(len(M)), n[k] * 100, bottom=bot, color=c, label=lab); bot += n[k].values * 100
ax.set_xticks(range(len(M))); ax.set_xticklabels([LAB[m] for m in M], rotation=15, fontsize=12)
ax.set_ylabel("Share of evaluated arrivals (%)"); ax.legend(frameon=False, fontsize=11, loc="lower right"); ax.set_ylim(0, 100)
save(fig, "fig3_outcomes.png")

# Fig 4/5: background rate, guard on/off
b = pd.read_csv(f"{R}/bg.csv"); b = b[b.method == "pi1"]
fig, axs = plt.subplots(1, 2, figsize=(12, 4.8))
for g, ls, mk in [("guard", "-", "o"), ("noguard", "--", "x")]:
    s = b[b.xname == g].sort_values("x")
    axs[0].errorbar(s.x, s.elig_miss * 100, yerr=s.elig_miss_ci * 100, ls=ls, marker=mk, color="#0b6e99" if g == "guard" else "#c0392b",
                    capsize=3, label="Guard on" if g == "guard" else "Guard off", markersize=9 if g == "noguard" else 6)
    axs[1].errorbar(s.x, s.ar * 100, yerr=s.ar_ci * 100, ls=ls, marker=mk, color="#0b6e99" if g == "guard" else "#c0392b", capsize=3,
                    label="Guard on" if g == "guard" else "Guard off", markersize=9 if g == "noguard" else 6)
axs[0].set_xlabel("Background rate $\\lambda_{bg}$ (jobs/ms)"); axs[0].set_ylabel("Miss rate of edge-admitted jobs (%)")
axs[1].set_xlabel("Background rate $\\lambda_{bg}$ (jobs/ms)"); axs[1].set_ylabel("Client admission rate (%)")
axs[0].legend(frameon=False, fontsize=12)
fig.suptitle("Rule $\\pi_1$, aging GPU, moderate network, $K_E$=4: curves coincide (guard never refused a job)", y=1.02, fontsize=13)
save(fig, "fig4_guard.png")

# Fig 8: latency
n_ = pd.read_csv(f"{R}/net.csv")
d = n_[n_.exp == "latency"]
fig, ax = plt.subplots(figsize=(8.5, 5))
lines(ax, d, "x", "dmr", "dmr_ci")
ax.axvline(7, color="k", lw=0.8, ls=":"); ax.text(7.1, 52, "moderate\nprofile", fontsize=11)
ax.set_xlabel("Round-trip propagation $R$ (ms)"); ax.set_ylabel("Deadline-miss rate (%)"); ax.legend(frameon=False, fontsize=11)
save(fig, "fig8_latency.png")
# Fig 9: loss
d = n_[n_.exp == "loss"]
fig, ax = plt.subplots(figsize=(8.5, 5)); lines(ax, d, "x", "dmr", "dmr_ci")
ax.set_xlabel("Per-attempt loss probability $p$"); ax.set_ylabel("Deadline-miss rate (%)"); ax.legend(frameon=False, fontsize=11)
save(fig, "fig9_loss.png")

# Fig 10a ablation
ab = pd.read_csv(f"{R}/ablation.csv")
names = ["rule", "tree_noeps", "tree_noguard", "tree_full"]
labs = ["Rule $\\pi_1$", "Tree, no\nscreening", "Tree, no\nguard", "Complete\ntree"]
fig, ax = plt.subplots(figsize=(9, 5)); w = 0.38
for k, (lam, c) in enumerate([(0.05, "#0b6e99"), (0.25, "#e69f00")]):
    s = ab[ab.x == lam].set_index("xname").loc[names]
    ax.bar(np.arange(4) + (k - 0.5) * w, s.dmr * 100, w, yerr=s.dmr_ci * 100, color=c, capsize=4, label=f"$\\lambda_{{bg}}$={lam}")
ax.set_xticks(range(4)); ax.set_xticklabels(labs, fontsize=12); ax.set_ylabel("Deadline-miss rate (%)"); ax.legend(frameon=False)
save(fig, "fig10a_ablation.png")
# Fig 10b generalization
g = pd.read_csv(f"{R}/gen.csv")
fig, ax = plt.subplots(figsize=(8.5, 5))
ax.plot(g.S, g.bal_train * 100, "o-", label="Training", color="#0b6e99"); ax.plot(g.S, g.bal_test * 100, "s--", label="Held-out", color="#c0392b")
ax.set_xscale("log", base=2); ax.set_xticks(g.S); ax.set_xticklabels(g.S.astype(int)); ax.set_ylim(50, 100)
ax.set_xlabel("Training states $S$"); ax.set_ylabel("Balanced route-label accuracy (%)"); ax.legend(frameon=False)
save(fig, "fig10b_generalization.png")

# Fig 11 overhead
o = pd.read_csv(f"{R}/overhead.csv")
fig, axs = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
for ax, dm, ttl in [(axs[0], 1.0, "Deadline $D=\\Delta$ (16.67 ms)"), (axs[1], 4.0, "Deadline $D=4\\Delta$ (stress)")]:
    for guard, col in [(True, "#0b6e99"), (False, "#c0392b")]:
        s = o[(o.Dmult == dm) & (o.guard == guard)].sort_values("KE")
        ax.plot(s.KE, s.med_ms * 1e3, "o-", color=col, label=("Guard on" if guard else "Guard off") + " (median)")
        ax.plot(s.KE, s.p95_ms * 1e3, "s--", color=col, alpha=0.6, label=("Guard on" if guard else "Guard off") + " (95th pct.)")
    ax.set_xscale("log", base=2); ax.set_xticks([4, 8, 16, 32, 64]); ax.set_xticklabels([4, 8, 16, 32, 64]); ax.set_title(ttl, fontsize=13)
    ax.set_xlabel("Edge reservation limit $K_E$")
axs[0].set_ylabel("Decision time ($\\mu$s)"); axs[0].legend(frameon=False, fontsize=10)
save(fig, "fig11_overhead.png")

# Extra: latency hiding
h = pd.read_csv(f"{R}/hiding.csv")
fig, axs = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
for ax, net, ttl in [(axs[0], "moderate", "Moderate network (R = 7 ms)"), (axs[1], "poor", "Poor network (R = 18 ms)")]:
    lines(ax, h[h.xname == net], "x", "dmr", "dmr_ci"); ax.set_title(ttl, fontsize=13); ax.set_xticks([1, 2, 3, 4])
    ax.set_xlabel("Deadline as a multiple of the frame time")
axs[0].set_ylabel("Deadline-miss rate (%)"); axs[0].legend(frameon=False, fontsize=10)
save(fig, "figL_latency_hiding.png")

# Extra: Pareto (miss vs edge GPU), primary and high background
t = pd.read_csv(f"{R}/tree_sensitivity.csv")
fig, axs = plt.subplots(1, 2, figsize=(12, 5))
for ax, lam, ttl in [(axs[0], 0.05, "$\\lambda_{bg}$=0.05"), (axs[1], 0.25, "$\\lambda_{bg}$=0.25")]:
    al = pd.read_csv(f"{R}/alpha.csv") if lam == 0.05 else None
    ab_ = ab[(ab.x == lam)].set_index("xname")
    tt = t[t.lam == lam]
    ax.scatter(tt.edge_ms_per_arr, tt.dmr * 100, color="#2e8b57", alpha=0.45, s=60, label="Tree variants ($\\delta,\\beta,H$)")
    if lam == 0.05:
        pts = a[a.x == 1.0].set_index("method")
        for m in ["edge", "pi1", "minpred"]:
            ax.scatter(pts.loc[m, "edge_ms_per_arr"], pts.loc[m, "dmr"] * 100, color=COL[m], marker=MK[m], s=130, label=LAB[m], zorder=3)
    else:
        ax.scatter(ab_.loc["rule", "edge_ms_per_arr"], ab_.loc["rule", "dmr"] * 100, color=COL["pi1"], marker="o", s=130, label=LAB["pi1"], zorder=3)
    ax.set_title(ttl); ax.set_xlabel("Client edge-GPU service (ms/arrival)"); ax.set_ylabel("Deadline-miss rate (%)")
axs[0].legend(frameon=False, fontsize=10)
save(fig, "figP_tradeoff.png")
