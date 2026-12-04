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
from matplotlib.ticker import AutoMinorLocator
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 13, "axes.labelsize": 14, "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 11,
    "axes.linewidth": 1.1, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 5, "ytick.major.size": 5, "xtick.minor.size": 2.5, "ytick.minor.size": 2.5,
    "figure.dpi": 150, "savefig.bbox": "tight", "lines.linewidth": 1.8, "lines.markersize": 7,
    "legend.frameon": True, "legend.edgecolor": "black", "legend.fancybox": False, "legend.framealpha": 1.0})
FS = (5.4, 5.4)   # every plot is square


BIG={"font.size":17,"axes.labelsize":18,"xtick.labelsize":16,"ytick.labelsize":16,"legend.fontsize":13,"lines.markersize":9,"lines.linewidth":2.2}
SMALL={"font.size":13,"axes.labelsize":14,"xtick.labelsize":12,"ytick.labelsize":12,"legend.fontsize":11,"lines.markersize":7,"lines.linewidth":1.8}
def style(ax, minor_x=True, minor_y=True, ygrid_only=False):
    """Square axes, full box, light major grid and dotted minor grid, ticks inside (same look for every figure)."""
    ax.set_box_aspect(1)
    if minor_x and not ygrid_only and ax.get_xscale() == "linear": ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    if minor_y: ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.grid(True, which="major", color="#b5b5b5", lw=0.7, ls="-")
    ax.grid(True, which="minor", color="#d9d9d9", lw=0.5, ls=":")
    if ygrid_only: ax.xaxis.grid(False, which="both")
    ax.set_axisbelow(True)
    for s in ax.spines.values(): s.set_visible(True)


def leg(ax, loc="best", **kw):
    return ax.legend(loc=loc, **kw)


def tag(ax, s, low=False):   # panel description inside the axes (replaces titles)
    ax.text(0.03, 0.03 if low else 0.97, s, transform=ax.transAxes, ha="left", va="bottom" if low else "top", fontsize=plt.rcParams["legend.fontsize"],
            bbox=dict(boxstyle="square,pad=0.25", fc="white", ec="#888888", lw=0.6))


M = ["local", "edge", "pi1", "tree", "minpred"]
COL = {"local": "#7a7a7a", "edge": "#c0392b", "pi1": "#0b6e99", "tree": "#2e8b57", "minpred": "#e69f00"}
MK = {"local": "s", "edge": "^", "pi1": "o", "tree": "D", "minpred": "v"}
LAB = {"local": "Always local", "edge": "Always edge", "pi1": "Rule $\\pi_1$", "tree": "Learned tree", "minpred": "Min-predicted-time"}


def lines(ax, d, xcol, ycol, cicol, methods=M, scale=100.0):
    for m in methods:
        s = d[d.method == m].sort_values(xcol)
        ax.errorbar(s[xcol], s[ycol] * scale, yerr=s[cicol] * scale, color=COL[m], marker=MK[m], capsize=2.5, elinewidth=0.9,
                    markerfacecolor="white", markeredgewidth=1.6, label=LAB[m], ls="--" if m in ("minpred",) else "-")


def save(fig, name):
    fig.savefig(os.path.join(OUT, name)); fig.savefig(os.path.join(OUT, name.replace(".png",".pdf"))); plt.close(fig); print("wrote", name)


# Fig 2 / Fig 6: load sweep
a = pd.read_csv(f"{R}/alpha.csv")
fig, ax = plt.subplots(figsize=FS)
lines(ax, a, "x", "dmr", "dmr_ci")
ax.set_xticks([0.7, 1.0, 1.4]); ax.set_xlabel("Workload demand multiplier $\\alpha$"); ax.set_ylabel("Deadline-miss rate (%)")
ax.set_xlim(0.6, 1.5); ax.set_ylim(0, 105); style(ax); leg(ax, "center right")
save(fig, "fig2_dmr_vs_load.png")
fig, ax = plt.subplots(figsize=FS)
lines(ax, a, "x", "edge_ms_per_arr", "edge_ms_per_arr_ci", methods=["edge", "pi1", "tree", "minpred"], scale=1.0)
ax.set_xticks([0.7, 1.0, 1.4]); ax.set_xlabel("Workload demand multiplier $\\alpha$"); ax.set_ylabel("Client edge-GPU service (ms/arrival)")
ax.set_xlim(0.6, 1.5); style(ax); leg(ax, "upper left")
save(fig, "fig6_edge_gpu_vs_load.png")

# Fig 3: outcomes at alpha = 1
n = a[a.x == 1.0].set_index("method").loc[M]
fig, ax = plt.subplots(figsize=FS)
bot = np.zeros(len(M))
for k, c, lab in [("ontime", "#2e8b57", "On time"), ("late", "#e69f00", "Completed late"), ("dropped", "#c0392b", "Dropped at admission"),
                  ("unfinished", "#7a7a7a", "Unfinished")]:
    ax.bar(range(len(M)), n[k] * 100, bottom=bot, color=c, label=lab, edgecolor="black", linewidth=0.6, width=0.65); bot += n[k].values * 100
ax.set_xticks(range(len(M))); ax.set_xticklabels([LAB[m] for m in M], rotation=30, ha="right", fontsize=11)
ax.set_ylabel("Share of evaluated arrivals (%)"); ax.set_ylim(0, 100); style(ax, ygrid_only=True)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=10, columnspacing=1.0, handlelength=1.2)
ax.set_ylim(0, 118); ax.set_yticks([0, 20, 40, 60, 80, 100])
save(fig, "fig3_outcomes.png")

# Fig 4: background rate, guard on/off (two square plots stacked)
b = pd.read_csv(f"{R}/bg.csv"); b = b[b.method == "pi1"]
fig, axs = (plt.rcParams.update(BIG), plt.subplots(1, 2, figsize=(11.4, 5.7)))[1]
for ax, ycol, cicol, yl in [(axs[0], "elig_miss", "elig_miss_ci", "Miss rate of edge-admitted jobs (%)"),
                            (axs[1], "ar", "ar_ci", "Client admission rate (%)")]:
    for g, ls, mk in [("guard", "-", "o"), ("noguard", "--", "x")]:
        s = b[b.xname == g].sort_values("x")
        ax.errorbar(s.x, s[ycol] * 100, yerr=s[cicol] * 100, ls=ls, marker=mk, color="#0b6e99" if g == "guard" else "#c0392b",
                    capsize=2.5, elinewidth=0.9, markerfacecolor="white" if g == "guard" else "#c0392b", markeredgewidth=1.6,
                    label="Guard on" if g == "guard" else "Guard off", markersize=7 if g == "guard" else 9)
    ax.set_xlabel("Background rate $\\lambda_{bg}$ (jobs/ms)"); ax.set_ylabel(yl); style(ax)
leg(axs[0], "upper left"); leg(axs[1], "lower left")
fig.subplots_adjust(wspace=0.3)
save(fig, "fig4_guard.png"); plt.rcParams.update(SMALL)

# Fig 8: latency
n_ = pd.read_csv(f"{R}/net.csv")
d = n_[n_.exp == "latency"]
fig, ax = plt.subplots(figsize=FS)
lines(ax, d, "x", "dmr", "dmr_ci")
ax.axvline(7, color="k", lw=0.9, ls=":"); ax.text(7.3, 5, "moderate\nprofile", fontsize=11)
ax.set_xlabel("Round-trip propagation $R$ (ms)"); ax.set_ylabel("Deadline-miss rate (%)"); style(ax); leg(ax, "lower right")
save(fig, "fig8_latency.png")
# Fig 9: loss
d = n_[n_.exp == "loss"]
fig, ax = plt.subplots(figsize=FS); lines(ax, d, "x", "dmr", "dmr_ci")
ax.set_xlabel("Per-attempt loss probability $p$"); ax.set_ylabel("Deadline-miss rate (%)"); style(ax); leg(ax, "center right")
save(fig, "fig9_loss.png")

# Fig 10a ablation
ab = pd.read_csv(f"{R}/ablation.csv")
names = ["rule", "tree_noeps", "tree_noguard", "tree_full"]
labs = ["Rule $\\pi_1$", "Tree, no\nscreening", "Tree, no\nguard", "Complete\ntree"]
fig, ax = plt.subplots(figsize=FS); w = 0.38
for k, (lam, c) in enumerate([(0.05, "#0b6e99"), (0.25, "#e69f00")]):
    s = ab[ab.x == lam].set_index("xname").loc[names]
    ax.bar(np.arange(4) + (k - 0.5) * w, s.dmr * 100, w, yerr=s.dmr_ci * 100, color=c, capsize=3, edgecolor="black", linewidth=0.6,
           label=f"$\\lambda_{{bg}}$={lam}")
ax.set_xticks(range(4)); ax.set_xticklabels(labs, fontsize=11); ax.set_ylabel("Deadline-miss rate (%)")
style(ax, ygrid_only=True); ax.set_ylim(0, 68); leg(ax, "upper left")
save(fig, "fig10a_ablation.png")
# Fig 10b generalization
g = pd.read_csv(f"{R}/gen.csv")
fig, ax = plt.subplots(figsize=FS)
ax.plot(g.S, g.bal_train * 100, "o-", label="Training", color="#0b6e99", markerfacecolor="white", markeredgewidth=1.6)
ax.plot(g.S, g.bal_test * 100, "s--", label="Held-out", color="#c0392b", markerfacecolor="white", markeredgewidth=1.6)
ax.set_xscale("log", base=2); ax.set_xticks(g.S); ax.set_xticklabels(g.S.astype(int)); ax.set_ylim(50, 100)
ax.set_xlabel("Training states $S$"); ax.set_ylabel("Balanced route-label accuracy (%)"); style(ax); ax.minorticks_off() if False else None
ax.xaxis.set_minor_locator(plt.NullLocator()); leg(ax, "lower right")
save(fig, "fig10b_generalization.png")

# Fig 11 overhead (two square plots stacked)
o = pd.read_csv(f"{R}/overhead.csv")
fig, axs = (plt.rcParams.update(BIG), plt.subplots(1, 2, figsize=(11.4, 5.7)))[1]
for ax, dm, ttl in [(axs[0], 1.0, "Deadline $D=\\Delta$ (16.67 ms)"), (axs[1], 4.0, "Deadline $D=4\\Delta$ (stress)")]:
    for guard, col in [(True, "#0b6e99"), (False, "#c0392b")]:
        s = o[(o.Dmult == dm) & (o.guard == guard)].sort_values("KE")
        ax.plot(s.KE, s.med_ms * 1e3, "o-", color=col, markerfacecolor="white", markeredgewidth=1.6,
                label=("Guard on" if guard else "Guard off") + " (median)")
        ax.plot(s.KE, s.p95_ms * 1e3, "s--", color=col, alpha=0.75, markerfacecolor="white", markeredgewidth=1.6,
                label=("Guard on" if guard else "Guard off") + " (95th pct.)")
    ax.set_xscale("log", base=2); ax.set_xticks([4, 8, 16, 32, 64]); ax.set_xticklabels([4, 8, 16, 32, 64])
    ax.set_xlabel("Edge reservation limit $K_E$"); ax.set_ylabel("Decision time ($\\mu$s)"); style(ax); ax.xaxis.set_minor_locator(plt.NullLocator())
    tag(ax, ttl, low=True); ax.set_ylim(0, ax.get_ylim()[1] * 1.95)
leg(axs[0], "upper right", fontsize=12); leg(axs[1], "upper right", fontsize=12)
fig.subplots_adjust(wspace=0.3)
save(fig, "fig11_overhead.png"); plt.rcParams.update(SMALL)

# Extra: latency hiding (two square plots stacked)
h = pd.read_csv(f"{R}/hiding.csv")
fig, axs = (plt.rcParams.update(BIG), plt.subplots(1, 2, figsize=(11.4, 5.7)))[1]
for ax, net, ttl in [(axs[0], "moderate", "Moderate network ($R=7$ ms)"), (axs[1], "poor", "Poor network ($R=18$ ms)")]:
    lines(ax, h[h.xname == net], "x", "dmr", "dmr_ci"); ax.set_xticks([1, 2, 3, 4]); ax.set_xlim(0.8, 4.2)
    ax.set_xlabel("Deadline as a multiple of the frame time"); ax.set_ylabel("Deadline-miss rate (%)"); style(ax); tag(ax, ttl)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
leg(axs[0], "center right", fontsize=12); leg(axs[1], "center right", fontsize=12)
fig.subplots_adjust(wspace=0.3)
save(fig, "figL_latency_hiding.png"); plt.rcParams.update(SMALL)

# Extra: Pareto (miss vs edge GPU), primary and high background (two square plots stacked)
t = pd.read_csv(f"{R}/tree_sensitivity.csv")
fig, axs = (plt.rcParams.update(BIG), plt.subplots(1, 2, figsize=(11.4, 5.7)))[1]
for ax, lam in [(axs[0], 0.05), (axs[1], 0.25)]:
    ab_ = ab[(ab.x == lam)].set_index("xname")
    tt = t[t.lam == lam]
    ax.scatter(tt.edge_ms_per_arr, tt.dmr * 100, color="#2e8b57", alpha=0.55, s=55, marker="D", facecolor="white", linewidth=1.3,
               label="Tree variants ($\\delta,\\beta,H$)")
    if lam == 0.05:
        pts = a[a.x == 1.0].set_index("method")
        for m in ["edge", "pi1", "minpred"]:
            ax.scatter(pts.loc[m, "edge_ms_per_arr"], pts.loc[m, "dmr"] * 100, color=COL[m], marker=MK[m], s=110, label=LAB[m], zorder=3,
                       facecolor="white", linewidth=1.8)
    else:
        ax.scatter(ab_.loc["rule", "edge_ms_per_arr"], ab_.loc["rule", "dmr"] * 100, color=COL["pi1"], marker="o", s=110, label=LAB["pi1"],
                   zorder=3, facecolor="white", linewidth=1.8)
    ax.set_xlabel("Client edge-GPU service (ms/arrival)"); ax.set_ylabel("Deadline-miss rate (%)"); style(ax)
    tag(ax, "$\\lambda_{bg}$ = %.2f" % lam)
leg(axs[0], "lower right", fontsize=13); leg(axs[1], "lower right", fontsize=13)
fig.subplots_adjust(wspace=0.3)
save(fig, "figP_tradeoff.png"); plt.rcParams.update(SMALL)
