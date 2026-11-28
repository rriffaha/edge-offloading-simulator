"""tm_sens.py - sensitivity of the learned tree to delta, beta and H (labels re-generated, tree re-trained),
evaluated in full episodes (seeds 101-110) at the primary condition and at high background load."""
import os, pickle, time
import numpy as np, pandas as pd
from tm_params import *
from tm_tree import collect_states, label_states, train_tree
from tm_run import train_scenarios, episode, summarize, KEYS, OUT, log

sc = train_scenarios()
snaps = collect_states(sc, TRAIN_SEEDS, guard=True, per_scenario=S_PER, rng_seed=1)   # same states as the main trees
rng = np.random.default_rng(21)
configs = [("base", dict())] + [(f"delta={d}", dict(delta=d)) for d in (0.01, 0.05, 0.3, 0.5)] + \
          [("no screening", dict(eps_on=False))] + [(f"beta={b}", dict(beta=b)) for b in (0.0, 0.5, 1.0, 2.0)] + \
          [(f"H={h}", dict(H=h)) for h in (16, 64)] + [("no screening, beta=0", dict(eps_on=False, beta=0.0))]
rows = []
for name, kw in configs:
    t0 = time.time()
    X, y, _, _ = label_states(snaps, rng, **kw)
    pol, clf, info = train_tree(X, y)
    for lam in (LAM_LOW, LAM_HIGH):
        eps = [episode(sd, "aging", "moderate", "tree", tree=pol, lam=lam) for sd in EVAL_SEEDS]
        r = summarize(eps, KEYS); r.update(config=name, lam=lam, n_L=info["n_L"], n_E=info["n_E"], constant=info.get("constant"))
        rows.append(r)
    log("sens", name, info["n_E"], "E labels", round(time.time() - t0), "s")
pd.DataFrame(rows).to_csv(os.path.join(OUT, "tree_sensitivity.csv"), index=False)
log("SENS DONE")
