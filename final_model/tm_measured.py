"""tm_measured.py - extra scenario: the measured home-internet path and the measured GPU speed ratio (0.342) from the midterm.
Network: R=22 ms, uplink 44 Mbps (5.5 kB/ms), downlink 150 Mbps (18.75 kB/ms), jitter 7 ms, loss 0.3% per attempt.
Local GPU: 0.342 x the current device (F_L = 0.342 wu/ms with the current device at 1.0). Edge GPU rate stays at the template's 3.0 wu/ms."""
import os
import pandas as pd
import tm_params
tm_params.F_L["aging_measured"] = 0.342
from tm_params import *
from tm_run import episode, summarize, KEYS, build_trees, policy_from, OUT, METHODS

NETS["measured"] = dict(name="measured", R=22.0, Bu=5.5, Bd=18.75, sJ=7.0, p=0.003)
pol = policy_from(build_trees()["full"])
rows = []
for Dm in (1.0, 2.0, 3.0, 4.0):
    for m in METHODS:
        eps = [episode(sd, "aging_measured", "measured", ("tree" if m == "tree" else m), tree=(pol if m == "tree" else None),
                       lam=LAM_LOW, alpha=1.0, Dmult=Dm) for sd in EVAL_SEEDS]
        r = summarize(eps, KEYS); r.update(Dmult=Dm, method=m); rows.append(r)
d = pd.DataFrame(rows); d.to_csv(os.path.join(OUT, "measured.csv"), index=False)
d["dmr%"] = (d.dmr * 100).round(1); d["+-"] = (d.dmr_ci * 100).round(1); d["edge"] = d.edge_ms_per_arr.round(2); d["OR%"] = (d.orr * 100).round(1)
print(d.pivot(index="Dmult", columns="method", values="dmr%")[METHODS])
print(d.pivot(index="Dmult", columns="method", values="edge")[METHODS])
print(d.pivot(index="Dmult", columns="method", values="OR%")[METHODS])
print(d.pivot(index="Dmult", columns="method", values="+-")[METHODS])
