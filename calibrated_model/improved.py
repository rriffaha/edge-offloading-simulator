"""
improved.py - extensions to the calibrated simulator (nothing in the midterm files is changed).

What is added
    * simulate2        same event loop as sim.simulate, plus an optional log of (state, hindsight label)
                       pairs, so a tree can be trained on states that really occur in job streams.
    * features2        the 8 original features + one risk-adjusted edge slack (D - T_E - 2 x jitter).
    * policy_minpred   baseline: offload whenever T_E < T_L (ignores the deadline and all uncertainty).
    * make_v1(M)       Eq. (6) rule with margin M (the midterm used M = 1 ms).
    * make_v1j(M, k)   jitter-aware rule: the edge route must still meet the deadline after adding
                       k x jitter, and the fallback comparison uses the same risk-adjusted edge time.
                       Local service is deterministic here, so only the edge side gets the jitter term.
    * train_tree_stream  decision tree trained on states from simulated job streams (seeds disjoint
                       from every evaluation seed), instead of independent random states.
    * generate_jobs_relaxed  jobs whose results are needed m frames later (deadline (1+m) x 16.67 ms).

Same units as model.py (work units, ms, Mb).
"""

import math
import random
from collections import deque

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from local_sim import MAX_QUEUED_JOBS
from model import FRAME_DEADLINE_MS, EDGE_SERVER, Device, Network, t_edge, t_local
from sim import (LOCAL_CAP_MS, Metrics, features, make_tree_policy, policy_edge, policy_local,  # noqa: F401
                 policy_v1, qe_series)
from workload import generate_jobs


# ---------- Features ----------

def features2(job, tl, te, ql, net, qe_rep):
    """The 8 features of sim.features (same order) plus the jitter-adjusted edge slack."""
    return features(job, tl, te, ql, net, qe_rep) + [job.deadline_ms - te - 2.0 * net.jitter_ms]


# ---------- Policies (each returns True for "offload") ----------

def policy_minpred(tl, te, d, f):
    """Baseline: the route with the smaller predicted time, no deadline test, no margin."""
    return te < tl


def make_v1(margin_ms):
    def policy(tl, te, d, f):
        if tl + margin_ms <= d:
            return False
        if te + margin_ms <= d:
            return True
        return te < tl
    return policy


def make_v1j(margin_ms, k):
    """Jitter-aware rule: f[4] is the network jitter (ms)."""
    def policy(tl, te, d, f):
        risk = k * f[4]
        if tl + margin_ms <= d:
            return False
        if te + margin_ms + risk <= d:
            return True
        return te + risk < tl
    return policy


# ---------- Jobs with relaxed deadlines (latency hiding) ----------

def generate_jobs_relaxed(n_frames, mean_work, sigma, seed, m_frames, frac=1.0):
    """Like workload.generate_jobs, but a share `frac` of the jobs are independently executable passes
    whose result is only needed m_frames frames later (deadline (1 + m) x 16.67 ms)."""
    jobs = generate_jobs(n_frames, mean_work, sigma, seed)
    if m_frames <= 0:
        return jobs
    rng = random.Random(seed + 7)
    for job in jobs:
        if rng.random() < frac:
            job.deadline_ms = (1 + m_frames) * FRAME_DEADLINE_MS
    return jobs


# ---------- The simulation, with optional state logging ----------

def simulate2(jobs, device, net, qe_mean, policy, seed, edge: Device = EDGE_SERVER, log=None):
    """Identical event loop to sim.simulate. If `log` is a list, every job also appends
    (features2, hindsight_label, both_failed) using the realised outcome of BOTH routes."""
    rng = np.random.default_rng(seed + 1000)
    n = len(jobs)
    jitter = rng.normal(0, net.jitter_ms, n)
    loss_draw = rng.random(n)
    qe = qe_series(n, qe_mean, rng)

    starts = deque()
    free_at = 0.0
    finished, violations = [], []
    missed = dropped = offloaded = 0
    edge_ms = data_mb = 0.0

    for i, job in enumerate(jobs):
        a, d = job.arrival_ms, job.deadline_ms
        while starts and starts[0] <= a:
            starts.popleft()
        local_full = len(starts) >= MAX_QUEUED_JOBS
        ql = max(0.0, free_at - a)

        tl = LOCAL_CAP_MS if local_full else t_local(job, device, ql)
        qe_rep = qe[i - 1] if i else qe_mean
        te = t_edge(job, net, edge, qe_rep)
        f = features2(job, tl, te, ql, net, qe_rep)

        lost = loss_draw[i] < net.loss_rate
        edge_real = math.inf if lost else t_edge(job, net, edge, qe[i]) + max(-net.latency_ms, jitter[i])
        local_real = math.inf if local_full else t_local(job, device, ql)

        if log is not None:
            if local_real <= d:
                label = 0
            elif edge_real <= d:
                label = 1
            else:
                label = 1 if edge_real < local_real else 0
            log.append((f, label, math.isinf(edge_real) and math.isinf(local_real)))

        offload = policy(tl, te, d, f)
        if offload:
            offloaded += 1
            data_mb += job.data_mb
            if lost:
                missed += 1
                dropped += 1
                continue
            completion = edge_real
            edge_ms += job.work / edge.speed
            data_mb += job.data_out_mb
        elif local_full:
            missed += 1
            dropped += 1
            continue
        else:
            start = max(a, free_at)
            completion = t_local(job, device, start - a)
            free_at = a + completion
            starts.append(start)

        finished.append(completion)
        violations.append(max(0.0, completion - d))
        missed += completion > d

    return Metrics(
        avg_completion_ms=float(np.mean(finished)) if finished else math.nan,
        miss_rate=missed / n,
        drop_rate=dropped / n,
        avg_violation_ms=float(np.mean(violations)) if violations else math.nan,
        edge_ms=edge_ms,
        pct_offloaded=offloaded / n,
        data_sent_mb=data_mb,
    )


# ---------- Tree trained on states from job streams ----------

def train_tree_stream(scenarios, presets, seeds, depth=6, n_frames=600, tree_seed=0, val_frac=0.2):
    """scenarios: list of (device, net, qe_mean). Streams are driven in turn by always-local, always-edge
    and the margin-1 rule so the logged states cover different queue conditions. Labels are the realised
    hindsight winner (same definition as sim.train_tree). Returns (clf, held_out_accuracy, edge_share)."""
    drivers = [policy_local, policy_edge, policy_v1]
    X, y = [], []
    for device, net, qe_mean in scenarios:
        for preset, mean_work in presets.items():
            for j, s in enumerate(seeds):
                log = []
                jobs = generate_jobs(n_frames, mean_work, 0.3, s)
                simulate2(jobs, device, net, qe_mean, drivers[j % 3], s, log=log)
                for f, label, both_failed in log:
                    if not both_failed:
                        X.append(f)
                        y.append(label)
    X, y = np.asarray(X), np.asarray(y)
    # split by blocks of consecutive rows, not at random, so near-identical neighbouring frames of one
    # stream are not shared between training and validation
    cut = int(len(X) * (1 - val_frac))
    clf = DecisionTreeClassifier(max_depth=depth, random_state=tree_seed).fit(X[:cut], y[:cut])
    return clf, float(clf.score(X[cut:], y[cut:])), float(y.mean())
