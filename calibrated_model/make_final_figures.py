"""make_final_figures.py - figures for the final report/presentation (white background, large text)."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figures", "final")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 15, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 150, "savefig.bbox": "tight"})
COL = {"local": "#7a7a7a", "edge": "#c0392b", "minpred": "#e69f00", "v1": "#0b6e99", "v1j": "#8e44ad", "v3": "#2e8b57"}
LAB = {"local": "Always local", "edge": "Always edge", "minpred": "Min-predicted-time", "v1": "Hybrid v1 (rule)",
       "v1j": "Hybrid v1 + jitter margin", "v3": "Hybrid v2 (tree)"}

# ---- Fig A: miss rate by network, aging device ----
g = pd.read_csv(os.path.join(HERE, "results_final_grid.csv"))
a = g[g.device == "aging device"].groupby(["network", "strategy"]).agg(
    m=("miss_rate_mean", "mean"), ci=("miss_rate_ci95", "mean")).reset_index()
nets = ["good", "moderate", "measured", "poor"]
strs = ["local", "edge", "minpred", "v1"]
fig, ax = plt.subplots(figsize=(10, 5.2))
w = 0.2
for i, s in enumerate(strs):
    d = a[a.strategy == s].set_index("network").loc[nets]
    ax.bar(np.arange(4) + (i - 1.5) * w, d.m * 100, w, yerr=d.ci * 100, color=COL[s], label=LAB[s], capsize=3)
ax.set_xticks(range(4)); ax.set_xticklabels(["Good", "Moderate", "Measured\nhome Wi-Fi", "Poor"])
ax.set_ylabel("Deadline-miss rate (%)"); ax.set_ylim(0, 125)
ax.set_title("Aging device: miss rate by network (95% CI, 50 seeds)")
ax.legend(frameon=False, fontsize=12, ncol=2, loc="upper center")
fig.savefig(os.path.join(OUT, "figA_miss_by_network.png")); plt.close(fig)

# ---- Fig B: sensitivity to latency and uplink ----
s = pd.read_csv(os.path.join(HERE, "results_sensitivity.csv"))
fig, axs = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
for ax, axis, xl in [(axs[0], "latency_ms", "Round-trip latency (ms)"), (axs[1], "uplink_mbps", "Uplink bandwidth (Mbps)")]:
    for st in ["local", "edge", "minpred", "v1"]:
        d = s[(s.axis == axis) & (s.strategy == st)].sort_values("value")
        ax.plot(d.value, d.miss_rate_mean * 100, marker="o", color=COL[st], label=LAB[st], lw=2.5 if st == "v1" else 1.8)
    ax.set_xlabel(xl)
axs[0].set_ylabel("Deadline-miss rate (%)")
axs[0].legend(frameon=False, fontsize=11)
fig.suptitle("Aging device, 80-unit workload, other parameters at the measured home path", y=1.02, fontsize=14)
fig.savefig(os.path.join(OUT, "figB_sensitivity.png")); plt.close(fig)

# ---- Fig C: latency hiding ----
h = pd.read_csv(os.path.join(HERE, "results_hiding.csv"))
fig, ax = plt.subplots(figsize=(9, 5))
for st in ["local", "edge", "minpred", "v1"]:
    d = h[h.strategy == st].sort_values("m_frames")
    ax.plot(d.m_frames, d.miss_rate_mean * 100, marker="o", color=COL[st], label=LAB[st], lw=2.5 if st == "v1" else 1.8)
ax.set_xticks([0, 1, 2, 3]); ax.set_xlabel("Extra frames allowed before the result is needed")
ax.set_ylabel("Deadline-miss rate (%)"); ax.legend(frameon=False, fontsize=12)
ax.set_title("Latency hiding on the measured home path (aging device)")
fig.savefig(os.path.join(OUT, "figC_latency_hiding.png")); plt.close(fig)
print("figures ->", OUT)
