"""
tm_tree.py - confidence-screened training labels (Eqs. 8-9) and the decision tree f_theta.

For every pre-decision state in which both routes are admissible (after reservation protection), H independent
paired stochastic trials are simulated from the same state: existing jobs are retained, hidden service
durations are resampled (active jobs conditionally on still running), future background arrivals are drawn,
and subsequent client admissions are excluded. The label is L when q_L <= q_E + beta (W/F_E)/D + eps_H.
Trials only create labels; every reported result comes from full episodes (tm_sim.Sim).
"""
import math
import numpy as np
from scipy.special import ndtr, ndtri
from sklearn.tree import DecisionTreeClassifier

from tm_params import *
from tm_sim import Sim, make_trace

INF = float("inf")


def _resid(m, e, sF, H, rng):
    """Remaining service of an active job, conditional on P > e (relative to now)."""
    if e <= 0:
        return m * np.exp(sF * rng.standard_normal(H))
    z = math.log(e / m) / sF
    lo = ndtr(z)
    if lo >= 1 - 1e-9:
        return np.full(H, 0.02 * m)
    u = lo + (1 - lo) * rng.random(H)
    xi = ndtri(np.clip(u, 1e-12, 1 - 1e-12))
    return np.maximum(m * np.exp(sF * xi) - e, 0.02 * m)


def local_trials(sn, H, rng):
    sF, t = sn["sF"], sn["t"]
    free = _resid(*sn["la"], sF, H, rng) if sn["la"] else np.zeros(H)
    for m, d in sn["lw"]:
        expired = (t + free) >= d
        free = np.where(expired, free, free + m * np.exp(sF * rng.standard_normal(H)))
    ok = (t + free) < sn["d"]
    T = free + sn["mL"] * np.exp(sF * rng.standard_normal(H))
    return np.where(ok, T, INF)


def edge_trials(sn, H, rng, M=32):
    sF, t, net, lam, FE = sn["sF"], sn["t"], sn["net"], sn["lam"], sn["FE"]
    R, Bu, Bd, sJ, p = net["R"], net["Bu"], net["Bd"], net["sJ"], net["p"]
    X, Y = sn["X"], sn["Y"]
    eta = rng.standard_normal(H)
    f1 = rng.random(H) < p
    eta2 = rng.standard_normal(H)
    f2 = rng.random(H) < p
    arr1 = np.maximum(0, R + eta * sJ) / 2 + X / Bu
    arr2 = R + np.maximum(0, R + eta2 * sJ) / 2 + X / Bu
    arr = np.where(f1, arr2, arr1)
    failed = f1 & f2
    free = _resid(*sn["ea"], sF, H, rng) if sn["ea"] else np.zeros(H)
    for m, d in sn["ew"]:
        expired = (t + free) >= d
        free = np.where(expired, free, free + m * np.exp(sF * rng.standard_normal(H)))
    K = len(sn["tt"])
    cols = K + (M if lam > 0 else 0)
    if cols:
        A = np.full((H, cols), INF)
        Sv = np.zeros((H, cols))
        Dd = np.full((H, cols), INF)
        for k, (ah, m, dd) in enumerate(sn["tt"]):
            A[:, k] = ah - t
            Sv[:, k] = m * np.exp(sF * rng.standard_normal(H))
            Dd[:, k] = dd
        if lam > 0:
            A[:, K:] = np.cumsum(rng.exponential(1.0 / lam, (H, M)), axis=1)
            Sv[:, K:] = (MED_Z * np.exp(SIGMA_W * rng.standard_normal((H, M))) / FE) * \
                np.exp(sF * rng.standard_normal((H, M)))
        o = np.argsort(A, axis=1)
        A = np.take_along_axis(A, o, 1)
        Sv = np.take_along_axis(Sv, o, 1)
        Dd = np.take_along_axis(Dd, o, 1)
        for c in range(cols):
            a = A[:, c]
            ahead = a < arr
            st = np.maximum(free, a)
            expired = (t + st) >= Dd[:, c]
            nf = np.where(expired, free, st + Sv[:, c])
            free = np.where(ahead, nf, free)
    st = np.maximum(free, arr)
    expc = (t + st) >= sn["d"]
    end = st + sn["mE"] * np.exp(sF * rng.standard_normal(H))
    dl1 = np.maximum(0, R + eta * sJ) / 2 + Y / Bd
    g1 = rng.random(H) < p
    g2 = rng.random(H) < p
    dl2 = R + np.maximum(0, R + rng.standard_normal(H) * sJ) / 2 + Y / Bd
    T = end + np.where(g1, dl2, dl1)
    return np.where(failed | expc | (g1 & g2), INF, T)


def label_states(snaps, rng, H=H_TRIALS, delta=DELTA_CONF, beta=BETA, eps_on=True):
    """Returns X (n x 12), y (0 = L, 1 = E), q_L, q_E."""
    eps = math.sqrt(2.0 * math.log(1.0 / delta) / H) if eps_on else 0.0
    X, y, qL, qE = [], [], [], []
    for sn in snaps:
        Dd = sn["D"]
        ql = float(np.mean(local_trials(sn, H, rng) > Dd))
        qe = float(np.mean(edge_trials(sn, H, rng) > Dd))
        lab = 0 if ql <= qe + beta * (sn["mE"] / Dd) + eps else 1
        X.append(sn["feat"]); y.append(lab); qL.append(ql); qE.append(qe)
    return np.asarray(X), np.asarray(y), np.asarray(qL), np.asarray(qE)


def collect_states(scenarios, seeds, guard=True, per_scenario=S_PER, rng_seed=0, Dmult=1.0):
    """scenarios: list of dicts(device, net, lam, profile, alpha). Mixed-route (random) episodes; states are the
    both-routes-admissible decisions after warm-up; per_scenario of them are drawn uniformly."""
    rng = np.random.default_rng([rng_seed, 5])
    out = []
    for sc in scenarios:
        pool = []
        for sd in seeds:
            tr = make_trace(sd, sc["profile"], sc["alpha"], sc["lam"])
            snaps = []
            Sim(tr, sc["device"], NETS[sc["net"]], "random", guard=guard, collect=snaps, rng_seed=sd, Dmult=Dmult).run()
            pool.extend(sn for sn in snaps if sn["i"] >= tr.n0)
        if len(pool) > per_scenario:
            idx = rng.choice(len(pool), per_scenario, replace=False)
            pool = [pool[k] for k in idx]
        out.extend(pool)
    return out


def train_tree(X, y, dmax=DMAX, nmin=NMIN):
    """Returns (callable policy(feat)->bool edge, sklearn tree, info). Constant-label predictor if one class."""
    classes = np.unique(y)
    info = dict(n=len(y), n_L=int((y == 0).sum()), n_E=int((y == 1).sum()))
    if len(classes) < 2:
        c = bool(classes[0] == 1)
        info["constant"] = "E" if c else "L"
        return (lambda f, c=c: c), None, info
    clf = DecisionTreeClassifier(max_depth=dmax, min_samples_leaf=nmin, random_state=0).fit(X, y)
    t = clf.tree_
    left, right = t.children_left.tolist(), t.children_right.tolist()
    feat, thr = t.feature.tolist(), t.threshold.tolist()
    cls = [clf.classes_[i] for i in t.value[:, 0, :].argmax(axis=1)]
    def policy(f):
        node = 0
        while left[node] != -1:
            node = left[node] if f[feat[node]] <= thr[node] else right[node]
        return cls[node] == 1
    info["constant"] = None
    info["depth"], info["leaves"] = int(clf.get_depth()), int(clf.get_n_leaves())
    return policy, clf, info


def balanced_accuracy(y_true, y_pred):
    rec = []
    for c in (0, 1):
        m = y_true == c
        if m.any():
            rec.append(float((y_pred[m] == c).mean()))
    return float(np.mean(rec)) if len(rec) == 2 else float("nan")
