"""
tm_run.py - trains the trees and runs every experiment of the final report.
Evaluation seeds 101-110, mean and two-sided 95% Student-t interval (9 df) across seed-level values.
Outputs: results_tm/*.csv and results_tm/trees_info.json
"""
import json, os, pickle, sys, time
import numpy as np
import pandas as pd

from tm_params import *
from tm_sim import Sim, make_trace
from tm_tree import (balanced_accuracy, collect_states, label_states, train_tree)

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_tm")
os.makedirs(OUT, exist_ok=True)
T975 = T_T975_9DF
LOG = open(os.path.join(OUT, "run.log"), "a")


def log(*a):
    msg = " ".join(str(x) for x in a)
    print(msg); LOG.write(msg + "\n"); LOG.flush()


def ci(vals):
    v = np.asarray(vals, dtype=float)
    return float(np.nanmean(v)), float(T975 * np.nanstd(v, ddof=1) / np.sqrt(np.sum(~np.isnan(v))))


# ---------------------------------------------------------------- training
PROFILES = [("const", 0.7), ("const", 1.0), ("const", 1.4), ("combat", 1.0), ("scene", 1.0), ("racing", 1.0)]


def train_scenarios():
    return [dict(device=d, net=n, lam=l, profile=p, alpha=a) for d in ("aging", "current")
            for n in ("good", "moderate") for l in (LAM_LOW, LAM_HIGH) for p, a in PROFILES]


def build_trees():
    path = os.path.join(OUT, "trees.pkl")
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    sc = train_scenarios()
    log("collecting training states (guard on):", len(sc), "scenarios")
    t0 = time.time()
    snaps_g = collect_states(sc, TRAIN_SEEDS, guard=True, per_scenario=S_PER, rng_seed=1)
    log("  ", len(snaps_g), "states in", round(time.time() - t0), "s")
    snaps_ng = collect_states(sc, TRAIN_SEEDS, guard=False, per_scenario=S_PER, rng_seed=2)
    val_g = collect_states(sc, VAL_SEEDS, guard=True, per_scenario=100, rng_seed=3)
    rng = np.random.default_rng(7)
    res = {}
    for name, snaps, eps_on in [("full", snaps_g, True), ("noeps", snaps_g, False), ("noguard", snaps_ng, True)]:
        t0 = time.time()
        X, y, ql, qe = label_states(snaps, rng, eps_on=eps_on)
        pol_clf = train_tree(X, y)
        res[name] = dict(X=X, y=y, clf=pol_clf[1], info=pol_clf[2])
        log(name, pol_clf[2], "label time", round(time.time() - t0), "s")
    Xv, yv, _, _ = label_states(val_g, rng, eps_on=True)
    res["val"] = dict(X=Xv, y=yv)
    pickle.dump(res, open(path, "wb"))
    return res


def policy_from(res_entry):
    pol, _, _ = train_tree(res_entry["X"], res_entry["y"])
    return pol


# ---------------------------------------------------------------- episodes
def episode(seed, device, net, mode, tree=None, profile="const", alpha=1.0, lam=LAM_LOW, guard=True,
            KE=K_E, Dmult=1.0, netmod=None, sd_payload=None, measure=False, FE=F_E):
    tr = make_trace(seed, profile, alpha, lam)
    if sd_payload is not None:
        tr.X = MED_X * np.exp(sd_payload * np.random.default_rng([seed, 2]).standard_normal(tr.T))
    nt = dict(NETS[net])
    if netmod:
        nt.update(netmod)
    s = Sim(tr, device, nt, mode, guard=guard, KE=KE, tree=tree, measure=measure, Dmult=Dmult, rng_seed=seed, FE=FE).run()
    m = s.metrics()
    n0 = tr.n0
    ed = np.where(s.route[n0:] == 2)[0]
    m["elig_n"] = len(ed)
    m["elig_miss"] = float((s.out[n0:][ed] != 0).mean()) if len(ed) else float("nan")
    done = s.comp[n0:]
    done = done[~np.isnan(done)]
    m["p95_comp"] = float(np.percentile(done, 95)) if len(done) else float("nan")
    m["edge_ids"] = set((ed).tolist())
    m["out"] = s.out[n0:].copy()
    if measure:
        m["dec_ms"] = np.asarray(s.times[n0:]) * 1e3
        m["replay_ms"] = np.asarray(s.replay_times[n0:]) * 1e3
        m["peak_items"] = s.peak_items
    return m


def summarize(rows, keys):
    out = {}
    for k in keys:
        mu, h = ci([r[k] for r in rows])
        out[k] = mu; out[k + "_ci"] = h
    return out


KEYS = ["dmr", "ontime", "late", "dropped", "unfinished", "ar", "orr", "ue", "ue_client", "ue_bg", "edge_ms_per_arr",
        "data_mb_per_arr", "late_mag", "streak_mean", "streak_p95", "guard_rej_rate", "elig_miss", "p95_comp", "elig_n"]
METHODS = ["local", "edge", "pi1", "tree", "minpred"]
LABEL = {"local": "Always local", "edge": "Always edge", "pi1": "Rule pi1", "tree": "Learned tree", "minpred": "Min-predicted-time"}


def run_methods(label, trees_pol, methods=METHODS, **kw):
    rows = []
    for m in methods:
        eps = [episode(sd, mode=("tree" if m == "tree" else m), tree=(trees_pol if m == "tree" else None), **kw)
               for sd in EVAL_SEEDS]
        r = summarize(eps, KEYS); r.update(method=m, **label)
        rows.append(r)
    return rows


if __name__ == "__main__":
    t_all = time.time()
    res = build_trees()
    pol = policy_from(res["full"])
    pol_noeps = policy_from(res["noeps"])
    pol_noguard = policy_from(res["noguard"])
    P = dict(device="aging", net="moderate", lam=LAM_LOW)       # primary conditions
    allrows = {}

    # ---- E1/E2/E6/E7: load sweep alpha
    rows = []
    for name, a in ALPHAS.items():
        rows += run_methods(dict(exp="alpha", x=a, xname=name), pol, alpha=a, **P)
    allrows["alpha"] = rows; log("alpha done", round(time.time() - t_all))

    # ---- gaming profiles at the primary condition (+ sensitivities one factor at a time)
    rows = []
    for prof in ("combat", "scene", "racing"):
        for variant, kw in [("primary", dict(P)), ("current_gpu", dict(P, device="current")), ("good_net", dict(P, net="good")),
                            ("poor_net", dict(P, net="poor")), ("high_bg", dict(P, lam=LAM_HIGH))]:
            rows += run_methods(dict(exp="profile", x=prof, xname=variant), pol, profile=prof, **kw)
    allrows["profile"] = rows; log("profiles done", round(time.time() - t_all))

    # ---- E3 Fig 4 / 5: background rate, guard on/off
    rows = []
    for lam in (0.0, 0.05, 0.10, 0.15, 0.20, 0.25):
        for guard in (True, False):
            for meth in ("pi1", "tree"):
                eps = [episode(sd, mode=("tree" if meth == "tree" else "pi1"), tree=(pol if meth == "tree" else None),
                               guard=guard, lam=lam, device="aging", net="moderate") for sd in EVAL_SEEDS]
                r = summarize(eps, KEYS); r.update(exp="bg", x=lam, xname=("guard" if guard else "noguard"), method=meth)
                rows.append(r)
    allrows["bg"] = rows; log("bg done", round(time.time() - t_all))
    # guard/no-guard on common admitted subset, and K_E sensitivity, relaxed deadlines
    rows = []
    for lam in (0.0, 0.05, 0.25):
        for Dm in (1.0, 2.0, 3.0):
            for KE in (2, 4, 8):
                for net in ("moderate", "poor"):
                    sub_on, sub_off, nboth, adm_on, adm_off, rej = [], [], [], [], [], []
                    for sd in EVAL_SEEDS:
                        a = episode(sd, "aging", net, "pi1", guard=True, lam=lam, KE=KE, Dmult=Dm)
                        b = episode(sd, "aging", net, "pi1", guard=False, lam=lam, KE=KE, Dmult=Dm)
                        both = sorted(a["edge_ids"] & b["edge_ids"])
                        nboth.append(len(both))
                        sub_on.append(float((a["out"][both] != 0).mean()) if both else np.nan)
                        sub_off.append(float((b["out"][both] != 0).mean()) if both else np.nan)
                        adm_on.append(a["ar"]); adm_off.append(b["ar"]); rej.append(a["guard_rej_rate"])
                    rows.append(dict(exp="guard_detail", lam=lam, Dmult=Dm, KE=KE, net=net,
                                     n_both=float(np.mean(nboth)), miss_both_on=float(np.nanmean(sub_on)),
                                     miss_both_off=float(np.nanmean(sub_off)), ar_on=float(np.mean(adm_on)),
                                     ar_off=float(np.mean(adm_off)), guard_rej=float(np.nanmean(rej))))
    allrows["guard_detail"] = rows; log("guard detail done", round(time.time() - t_all))

    # ---- E5 Fig 8: latency; Fig 9: loss; sensitivities
    rows = []
    for Rv in (2, 4, 7, 10, 14, 18):
        rows += run_methods(dict(exp="latency", x=Rv, xname="R"), pol, netmod=dict(R=float(Rv)), alpha=1.0, **P)
    for pv in (0.0, 0.01, 0.02, 0.03):
        rows += run_methods(dict(exp="loss", x=pv, xname="p"), pol, netmod=dict(p=pv), alpha=1.0, **P)
    for bu in (10, 20, 40):
        rows += run_methods(dict(exp="uplink", x=bu, xname="Bu"), pol, netmod=dict(Bu=float(bu)), alpha=1.0, **P)
    for sj in (0.3, 1.0, 2.0, 4.0):
        rows += run_methods(dict(exp="jitter", x=sj, xname="sJ"), pol, netmod=dict(sJ=sj), alpha=1.0, **P)
    allrows["net"] = rows; log("network sweeps done", round(time.time() - t_all))

    # ---- relaxed deadlines (latency hiding) in the template simulator
    rows = []
    for net in ("moderate", "poor"):
        for Dm in (1.0, 2.0, 3.0, 4.0):
            rows += run_methods(dict(exp="hiding", x=Dm, xname=net), pol, device="aging", net=net, lam=LAM_LOW, alpha=1.0, Dmult=Dm)
    allrows["hiding"] = rows; log("hiding done", round(time.time() - t_all))

    # ---- E7 Fig 10a: ablation
    rows = []
    for name, mode, tp, g in [("rule", "pi1", None, True), ("tree_noeps", "tree", pol_noeps, True),
                              ("tree_noguard", "tree", pol_noguard, False), ("tree_full", "tree", pol, True)]:
        for lam in (LAM_LOW, LAM_HIGH):
            eps = [episode(sd, "aging", "moderate", mode, tree=tp, guard=g, lam=lam) for sd in EVAL_SEEDS]
            r = summarize(eps, KEYS); r.update(exp="ablation", x=lam, xname=name, method=name); rows.append(r)
    allrows["ablation"] = rows; log("ablation done", round(time.time() - t_all))

    # ---- E8 Fig 10b: generalization vs number of training states (primary scenario family)
    sc = [dict(device="aging", net=n, lam=l, profile=p, alpha=a) for n in ("good", "moderate") for l in (LAM_LOW, LAM_HIGH)
          for p, a in PROFILES]
    pool = collect_states(sc, range(1, 21), guard=True, per_scenario=3200 // len(sc) + 1, rng_seed=11)
    rng = np.random.default_rng(13)
    order = rng.permutation(len(pool)); pool = [pool[k] for k in order][:3200]
    test = collect_states(sc, range(201, 206), guard=True, per_scenario=60, rng_seed=12)
    Xp, yp, _, _ = label_states(pool, rng)
    Xt, yt, _, _ = label_states(test, rng)
    rows = []
    for S in (400, 800, 1600, 3200):
        from sklearn.tree import DecisionTreeClassifier
        Xs, ys = Xp[:S], yp[:S]
        if len(np.unique(ys)) < 2:
            rows.append(dict(S=S, n_L=int((ys == 0).sum()), n_E=int((ys == 1).sum()), constant=True)); continue
        clf = DecisionTreeClassifier(max_depth=DMAX, min_samples_leaf=NMIN, random_state=0).fit(Xs, ys)
        ptr, pte = clf.predict(Xs), clf.predict(Xt)
        cm = [[int(((yt == i) & (pte == j)).sum()) for j in (0, 1)] for i in (0, 1)]
        rows.append(dict(S=S, n_L=int((ys == 0).sum()), n_E=int((ys == 1).sum()), bal_train=balanced_accuracy(ys, ptr),
                         bal_test=balanced_accuracy(yt, pte), acc_test=float((pte == yt).mean()),
                         edge_frac_test=float((pte == 1).mean()), test_n_L=int((yt == 0).sum()), test_n_E=int((yt == 1).sum()),
                         cm_LL=cm[0][0], cm_LE=cm[0][1], cm_EL=cm[1][0], cm_EE=cm[1][1], constant=False))
    allrows["gen"] = rows; log("generalization done", round(time.time() - t_all))

    # ---- E9 Fig 11: decision overhead vs K_E
    rows = []
    for Dm in (1.0, 4.0):
        for KE in (4, 8, 16, 32, 64):
            for guard in (True, False):
                allt, allr, peak = [], [], 0
                for sd in EVAL_SEEDS[:3]:
                    e = episode(sd, "aging", "moderate", "edge", guard=guard, lam=LAM_HIGH, alpha=1.0, KE=KE, Dmult=Dm, measure=True)
                    allt.append(e["dec_ms"]); allr.append(e["replay_ms"]); peak = max(peak, e["peak_items"])
                allt = np.concatenate(allt); allr = np.concatenate(allr)
                rows.append(dict(Dmult=Dm, KE=KE, guard=guard, med_ms=float(np.median(allt)), p95_ms=float(np.percentile(allt, 95)),
                                 replay_med_ms=float(np.median(allr)), peak_items=peak))
    allrows["overhead"] = rows; log("overhead done", round(time.time() - t_all))

    for k, v in allrows.items():
        pd.DataFrame(v).to_csv(os.path.join(OUT, f"{k}.csv"), index=False)
    json.dump({k: res[k]["info"] for k in ("full", "noeps", "noguard")}, open(os.path.join(OUT, "trees_info.json"), "w"), indent=1)
    log("ALL DONE", round(time.time() - t_all), "s")
