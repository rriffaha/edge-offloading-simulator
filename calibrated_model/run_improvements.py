"""
run_improvements.py - final-report experiments (extends run_experiments.py, does not replace it).

Outputs (next to this file):
    results_final_grid.csv     192 scenarios x 50 seeds x 7 strategies
    results_margin_sweep.csv   margin M and jitter weight k sweep
    results_sensitivity.csv    one-at-a-time sweeps of latency, uplink, jitter, loss, edge speed
    results_hiding.csv         latency-hiding (relaxed deadline) experiment
Evaluation seeds are 1..50; the stream-trained tree uses seeds 2001+ (never evaluated).
"""

import csv
import os
from dataclasses import fields, replace

import numpy as np

from improved import (generate_jobs_relaxed, make_v1, make_v1j, policy_minpred, simulate2,
                      train_tree_stream)
from model import AGING_DEVICE, EDGE_SERVER, GOOD_NET, MEASURED_NET, NEW_DEVICE, OKAY_NET, BAD_NET, Device
from sim import CONGESTION, Metrics, make_tree_policy, policy_edge, policy_local, policy_v1, train_tree
from workload import PRESETS, SIGMA, generate_jobs

HERE = os.path.dirname(os.path.abspath(__file__))
N_FRAMES = 600
SEEDS = range(1, 51)
DEVICES = [NEW_DEVICE, AGING_DEVICE]
NETWORKS = [GOOD_NET, OKAY_NET, BAD_NET, MEASURED_NET]
FIELDS = [f.name for f in fields(Metrics)]


def run(jobs_by_seed, device, net, qe_mean, policy, edge=EDGE_SERVER):
    ms = [simulate2(jobs_by_seed[s], device, net, qe_mean, policy, s, edge=edge) for s in SEEDS]
    out = {}
    for f in FIELDS:
        v = np.array([getattr(m, f) for m in ms], dtype=float)
        out[f + "_mean"] = float(np.nanmean(v))
        out[f + "_std"] = float(np.nanstd(v, ddof=1))
    out["miss_rate_ci95"] = 1.96 * out["miss_rate_std"] / np.sqrt(len(ms))
    # edge service per arrival = the provider-cost proxy used in the report
    out["edge_ms_per_frame"] = out["edge_ms_mean"] / N_FRAMES
    return out


def write(name, rows):
    path = os.path.join(HERE, name)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {name} ({len(rows)} rows)")


if __name__ == "__main__":
    # ---- policies ----
    clf2, acc2, _ = train_tree()                       # v2: original random-state tree (as in the midterm)
    scen = [(d, n, q) for d in DEVICES for n in NETWORKS for q in CONGESTION.values()]
    clf3, acc3, share3 = train_tree_stream(scen, PRESETS, seeds=range(2001, 2007))
    print(f"v2 tree: held-out acc {acc2:.1%} | v3 stream tree: depth {clf3.get_depth()}, "
          f"{clf3.get_n_leaves()} leaves, held-out acc {acc3:.1%}, {share3:.0%} edge labels")
    STRATS = {
        "local": policy_local, "edge": policy_edge, "minpred": policy_minpred,
        "v1": policy_v1, "v1j": make_v1j(1.0, 2.0),
        "v2": make_tree_policy(clf2), "v3": make_tree_policy(clf3),
    }
    jobs = {p: {s: generate_jobs(N_FRAMES, PRESETS[p], SIGMA, s) for s in SEEDS} for p in PRESETS}

    # ---- 1. main grid ----
    rows = []
    for dev in DEVICES:
        for p in PRESETS:
            for net in NETWORKS:
                for cname, qm in CONGESTION.items():
                    for sname, pol in STRATS.items():
                        r = run(jobs[p], dev, net, qm, pol)
                        rows.append(dict(device=dev.name, workload=p, network=net.name, congestion=cname,
                                         strategy=sname, **r))
    write("results_final_grid.csv", rows)

    # ---- 2. margin / jitter-weight sweep (all 192 scenario groups, v1j family) ----
    rows = []
    for M in [0, 1, 2, 3, 4, 6, 8]:
        for k in [0, 1, 2, 3]:
            pol = make_v1j(float(M), float(k))
            acc = []
            for dev in DEVICES:
                for p in PRESETS:
                    for net in NETWORKS:
                        for qm in CONGESTION.values():
                            acc.append(run(jobs[p], dev, net, qm, pol))
            rows.append(dict(margin_ms=M, k=k,
                             miss_rate_mean=np.mean([a["miss_rate_mean"] for a in acc]),
                             edge_ms_per_frame=np.mean([a["edge_ms_per_frame"] for a in acc]),
                             pct_offloaded_mean=np.mean([a["pct_offloaded_mean"] for a in acc])))
    write("results_margin_sweep.csv", rows)

    # ---- 3. sensitivity: aging device, moderate workload, base = measured home path, low congestion ----
    base = MEASURED_NET
    SENS = {
        "latency_ms": ([2, 5, 10, 15, 22, 30, 40, 60], lambda n, v: replace(n, latency_ms=v)),
        "uplink_mbps": ([5, 10, 20, 44, 100, 200], lambda n, v: replace(n, bandwidth_mbps=v)),
        "jitter_ms": ([0, 2, 4, 7, 10, 15], lambda n, v: replace(n, jitter_ms=v)),
        "loss_pct": ([0, 0.3, 1, 2, 5, 8], lambda n, v: replace(n, loss_rate=v / 100)),
    }
    sens_strats = {k: STRATS[k] for k in ["local", "edge", "minpred", "v1", "v1j", "v3"]}
    rows = []
    for axis, (vals, mod) in SENS.items():
        for v in vals:
            net = mod(base, v)
            for sname, pol in sens_strats.items():
                r = run(jobs["moderate"], AGING_DEVICE, net, CONGESTION["low"], pol)
                rows.append(dict(axis=axis, value=v, strategy=sname, **r))
    for v in [10, 15, 25, 40, 60, 100]:
        for sname, pol in sens_strats.items():
            r = run(jobs["moderate"], AGING_DEVICE, base, CONGESTION["low"], pol, edge=Device("edge", v))
            rows.append(dict(axis="edge_speed", value=v, strategy=sname, **r))
    write("results_sensitivity.csv", rows)

    # ---- 4. latency hiding: result needed m frames later (aging device, measured path) ----
    rows = []
    for m in [0, 1, 2, 3]:
        hj = {s: generate_jobs_relaxed(N_FRAMES, PRESETS["moderate"], SIGMA, s, m) for s in SEEDS}
        for sname, pol in sens_strats.items():
            r = run(hj, AGING_DEVICE, MEASURED_NET, CONGESTION["low"], pol)
            rows.append(dict(m_frames=m, strategy=sname, **r))
    write("results_hiding.csv", rows)
