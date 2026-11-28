"""
tm_sim.py - event-driven simulator following the project template (final report).

Shared single FIFO edge GPU serving the client's offloads and Poisson background jobs; local FIFO GPU;
finite local waiting queue K_L and edge reservation limit K_E; one retry per transfer leg; lognormal
GPU service variation sigma_F; nominal completion forecasts (Eqs. 3-4); the incumbent reservation guard
(Eq. 7); methods: always-local, always-edge, rule pi_1 (Eq. 6), min-predicted-time, learned tree.

Design notes
  * All stochastic draws are presampled per (seed, purpose, job) in `make_trace`, so every method sees the
    same arrivals, payloads, service factors, jitter, loss and background traffic.
  * The scheduler sees only: elapsed service of active jobs (conditional remaining time), nominal service of
    queued jobs, known upload arrival forecasts, and observed failures. Realised service durations and
    unobserved future background arrivals never enter a forecast.
  * Waiting jobs expire when their service cannot start strictly before a_i + D_i. Drops (no admissible
    route) and unfinished jobs (expiry, failed transfer) count as deadline misses.
"""
import math
import heapq
import time

import numpy as np

from tm_params import *

INF = float("inf")


def _phi(x):
    return 0.5 * (1.0 + math.erf(x / 1.4142135623730951))


def cond_rem(m, e, sF):
    """E[P - e | P > e] for P = m exp(sF xi), xi ~ N(0,1) (m is the median)."""
    mean = m * math.exp(0.5 * sF * sF)
    if e <= 0.0:
        return mean
    z = math.log(e / m) / sF
    tail = 1.0 - _phi(z)
    if tail < 1e-9:
        return 0.02 * m
    return max(mean * _phi(sF - z) / tail - e, 0.02 * m)


# ------------------------------------------------------------------ workload profiles / traces

def profile_mult(profile, alpha, T, seed):
    """Per-frame demand multiplier alpha_i."""
    if profile == "const":
        return np.full(T, alpha)
    m = np.ones(T)
    if profile == "combat":
        rng = np.random.default_rng([seed, 11])
        for b in range(0, T, 180):
            onset = int(rng.integers(1, 121))      # frames 1..120 of the block
            dur = int(rng.integers(15, 46))        # 15..45 frames
            lo = b + onset - 1
            m[lo:min(lo + dur, b + 180, T)] = 1.4
    elif profile == "scene":
        for i in range(T):
            ph = i % 240
            m[i] = 0.7 if ph < 120 else (1.4 if ph < 180 else 1.0)
    elif profile == "racing":
        for i in range(T):
            ph = i % 300
            if ph < 240:
                m[i] = 1.4 if ph >= 225 else 1.2
            else:
                m[i] = 1.0
    else:
        raise ValueError(profile)
    return m


class Trace:
    pass


def make_trace(seed, profile="const", alpha=1.0, lam=LAM_LOW, n0=N0, n=N):
    T = n0 + n
    g = lambda k: np.random.default_rng([seed, k])
    tr = Trace()
    tr.T, tr.n0, tr.seed = T, n0, seed
    mult = profile_mult(profile, alpha, T, seed)
    tr.W = mult * MED_Z * np.exp(SIGMA_W * g(1).standard_normal(T))
    tr.X = MED_X * np.exp(SIGMA_D * g(2).standard_normal(T))
    tr.Y = MED_Y * np.exp(SIGMA_D * g(3).standard_normal(T))
    tr.xiL = g(4).standard_normal(T)
    tr.xiE = g(5).standard_normal(T)
    tr.eta = g(6).standard_normal((3, T))      # main RTT jitter, upload-retry jitter, download-retry jitter
    tr.u = g(7).random((4, T))                 # failure draws: up1, up2, dn1, dn2
    t1 = (T - 1) * DELTA + 4 * DELTA   # background generated through the longest deadline used
    if lam > 0:
        assert lam <= 0.30
        cum = np.cumsum(g(8).exponential(1.0, 22000)) / lam   # unit-rate process scaled: nested across lam
        tr.bg_t = cum[cum <= t1]
        k = len(tr.bg_t)
        tr.bg_m = MED_Z * np.exp(SIGMA_W * g(9).standard_normal(22000)[:k]) / F_E   # median service (ms)
        tr.bg_xi = g(10).standard_normal(22000)[:k]
    else:
        tr.bg_t = np.zeros(0); tr.bg_m = np.zeros(0); tr.bg_xi = np.zeros(0)
    tr.lam = lam
    return tr


# ------------------------------------------------------------------ simulator

class Sim:
    """mode: 'local' | 'edge' | 'pi1' | 'minpred' | 'tree' | 'random'. `tree` is a callable(feat)->bool(edge)."""

    def __init__(s, tr, device, net, mode, guard=True, KE=K_E, tree=None, collect=None, measure=False,
                 sF=SIGMA_F, FE=F_E, margin=M_MARGIN, rng_seed=0, Dmult=1.0):
        s.tr, s.net, s.mode, s.guard, s.KE, s.tree = tr, net, mode, guard, KE, tree
        s.FL, s.FE, s.sF, s.margin = F_L[device], FE, sF, margin
        s.collect, s.measure = collect, measure
        s.D = Dmult * DELTA
        s.rand = np.random.default_rng([rng_seed, 99])
        T = tr.T
        s.out = np.zeros(T, dtype=np.int8)        # 0 on time, 1 late, 2 dropped at admission, 3 unfinished
        s.route = np.zeros(T, dtype=np.int8)      # 0 none, 1 local, 2 edge
        s.comp = np.full(T, np.nan)               # completion time since arrival
        s.svc = np.zeros(T)
        s.dat = np.zeros(T)
        s.busy = []                               # (start, end, is_bg)
        s.loc, s.edg, s.transit = [], [], []
        s.loc_free = 0.0
        s.edge_free = 0.0
        s.pend = []                               # heap of (arr, jid) client uploads
        s.bp = 0
        s.rel = {}                                # jid -> release/arrival time of upload
        s.retry = {}
        s.guard_rej = 0
        s.guard_try = 0
        s.times = []                              # decision times (s) if measure
        s.replay_times = []
        s.peak_items = 0
        s.elig = {}                               # jid -> (predicted-on-time edge job)

    # ---------------- realised edge processing (simulator truth)
    def edge_advance(s, t):
        tr, net = s.tr, s.net
        R, Bd, sJ, p = net["R"], net["Bd"], net["sJ"], net["p"]
        pend, bg_t, nbg = s.pend, tr.bg_t, len(tr.bg_t)
        while True:
            ca = pend[0][0] if pend else INF
            ba = bg_t[s.bp] if s.bp < nbg else INF
            if min(ca, ba) > t or (ca == INF and ba == INF):
                break
            if ba < ca:
                k = s.bp
                st = max(s.edge_free, ba)
                m = tr.bg_m[k]
                en = st + m * math.exp(s.sF * tr.bg_xi[k])
                s.edge_free = en
                s.edg.append([st, en, m, INF, -1, 1, ba])
                s.busy.append((st, en, True))
                s.bp += 1
            else:
                arr, i = heapq.heappop(pend)
                a = i * DELTA
                dd = a + s.D
                m = tr.W[i] / s.FE
                st = max(s.edge_free, arr)
                if st >= dd:                              # expires before service
                    s.edg.append([INF, dd, m, dd, i, 0, arr])
                    s.out[i] = 3
                    continue
                en = st + m * math.exp(s.sF * tr.xiE[i])
                s.edge_free = en
                s.edg.append([st, en, m, dd, i, 0, arr])
                s.busy.append((st, en, False))
                s.svc[i] = en - st
                half = max(0.0, R + tr.eta[0, i] * sJ) / 2.0
                if tr.u[2, i] >= p:
                    dl = half + tr.Y[i] / Bd
                    s.dat[i] += tr.Y[i]
                else:
                    s.dat[i] += tr.Y[i]
                    if tr.u[3, i] < p:
                        s.dat[i] += tr.Y[i]
                        s.out[i] = 3                       # download failed twice: result lost
                        continue
                    dl = R + max(0.0, R + tr.eta[2, i] * sJ) / 2.0 + tr.Y[i] / Bd
                    s.dat[i] += tr.Y[i]
                c = en + dl - a
                s.comp[i] = c
                s.out[i] = 1 if c > s.D else 0

    # ---------------- scheduler views and forecasts
    def _local_forecast(s, t):
        act = None
        nwait = 0
        free = t
        wait = []
        for x in s.loc:
            if x[0] <= t:
                act = x
            else:
                wait.append(x)
        if act is not None:
            free = t + cond_rem(act[2], t - act[0], s.sF)
        n = len(wait)
        for w in wait:
            if free >= w[3]:
                continue
            free += w[2]
        return free - t, n

    def _ahat(s, j, t):
        net = s.net
        a = j * DELTA
        base = a + net["R"] / 2.0 + s.tr.X[j] / net["Bu"]
        if s.retry.get(j) and t >= a + net["R"]:
            base = a + net["R"] + net["R"] / 2.0 + s.tr.X[j] / net["Bu"]
        return base

    def _edge_replay(s, t, cand):
        """cand = (ahat, m, d, jid) or None. Returns (starts dict jid->start or INF, cand_start)."""
        sF = s.sF
        act = None
        wait = []
        for x in s.edg:
            if x[0] <= t:
                act = x
            else:
                wait.append(x)
        free = t + (cond_rem(act[2], t - act[0], sF) if act is not None else 0.0)
        starts = {}
        for x in wait:
            if x[5] == 0 and free >= x[3]:
                starts[x[4]] = INF
                continue
            starts[x[4]] = free
            free += x[2]
        seq = []
        for j in s.transit:
            seq.append((s._ahat(j, t), j, s.tr.W[j] / s.FE, j * DELTA + s.D))
        if cand is not None:
            seq.append((cand[0], cand[3], cand[1], cand[2]))
        seq.sort(key=lambda z: z[0])
        cs = INF
        for ah, j, m, dd in seq:
            st = free if free > ah else ah
            if st >= dd:
                starts[j] = INF
                if cand is not None and j == cand[3]:
                    cs = INF
                continue
            starts[j] = st
            if cand is not None and j == cand[3]:
                cs = st
            free = st + m
        return starts, cs

    # ---------------- run
    def run(s):
        tr, net = s.tr, s.net
        T = tr.T
        R, Bu, Bd, sJ, p = net["R"], net["Bu"], net["Bd"], net["sJ"], net["p"]
        sF, FL, FE = s.sF, s.FL, s.FE
        half_R = R / 2.0
        for i in range(T):
            t = i * DELTA
            dd = t + s.D
            D = s.D
            s.edge_advance(t)
            s.loc = [x for x in s.loc if x[1] > t]
            s.edg = [x for x in s.edg if x[1] > t]
            s.transit = [j for j in s.transit if s.rel[j] > t]
            W, X, Y = tr.W[i], tr.X[i], tr.Y[i]
            t_start = time.perf_counter() if s.measure else 0.0

            # local forecast / admission
            QL, nL = s._local_forecast(t)
            mL = W / FL
            TL = QL + mL
            bL = nL < K_L and TL <= D
            # edge forecast / admission
            nE = len(s.transit) + sum(1 for x in s.edg if x[5] == 0 and x[0] > t)
            ah = t + half_R + X / Bu
            mE = W / FE
            tr0 = time.perf_counter() if s.measure else 0.0
            starts1, cs = s._edge_replay(t, (ah, mE, dd, i))
            QE = (cs - ah) if cs < INF else INF
            TE = R + X / Bu + QE + mE + Y / Bd if cs < INF else INF
            bE = nE < s.KE and TE <= D
            g = True
            if bE:
                s.guard_try += 1
                if s.guard:
                    incs = list(s.transit) + [x[4] for x in s.edg if x[5] == 0 and x[0] > t]
                    if incs:
                        starts0, _ = s._edge_replay(t, None)
                        for j in incs:
                            st0 = starts0.get(j, INF)
                            if st0 >= INF:
                                continue                       # not baseline-serviceable
                            mj = tr.W[j] / FE
                            dj = j * DELTA + s.D
                            c0 = st0 + mj + half_R + tr.Y[j] / Bd
                            st1 = starts1.get(j, INF)
                            c1 = st1 + mj + half_R + tr.Y[j] / Bd if st1 < INF else INF
                            if c1 > max(dj, c0) + 1e-9:
                                g = False
                                break
                    if not g:
                        s.guard_rej += 1
            bE = bE and g
            if s.measure:
                s.replay_times.append(time.perf_counter() - tr0)

            # route choice
            route = 0
            if bL or bE:
                if bL and bE:
                    feat = None
                    if s.mode in ("tree", "random") or s.collect is not None:
                        feat = [D - TL, D - TE, nL, nE, QL, QE, sJ, p, X / Bu, Y / Bd, mL, mE]
                    if s.mode == "pi1":
                        if TL + s.margin <= D:
                            route = 1
                        elif TE + s.margin <= D:
                            route = 2
                        else:
                            route = 1 if TL <= TE else 2
                    elif s.mode == "minpred":
                        route = 1 if TL <= TE else 2
                    elif s.mode == "tree":
                        route = 2 if s.tree(feat) else 1
                    elif s.mode == "random":
                        route = 2 if s.rand.random() < 0.5 else 1
                    elif s.mode == "local":
                        route = 1
                    elif s.mode == "edge":
                        route = 2
                    if s.collect is not None and i >= 0:
                        s.collect.append(s._snapshot(t, i, feat, TL, TE))
                elif bL:
                    route = 1 if s.mode != "edge" else 0
                else:
                    route = 2 if s.mode != "local" else 0
            if s.measure:
                s.times.append(time.perf_counter() - t_start)
            # (hybrid modes: when only one route is admissible it is used; fixed modes have no fallback)
            if route == 0:
                s.out[i] = 2
                continue
            s.route[i] = route
            if route == 1:
                st = max(t, s.loc_free)
                m = mL
                if st >= dd:
                    s.loc.append([INF, dd, m, dd, i])
                    s.out[i] = 3
                else:
                    en = st + m * math.exp(sF * tr.xiL[i])
                    s.loc_free = en
                    s.loc.append([st, en, m, dd, i])
                    s.comp[i] = en - t
                    s.out[i] = 1 if en - t > D else 0
            else:
                s.elig[i] = True
                eta = tr.eta[0, i]
                half1 = max(0.0, R + eta * sJ) / 2.0
                if tr.u[0, i] >= p:
                    arr = t + half1 + X / Bu
                    s.rel[i] = arr
                    s.retry[i] = False
                    s.dat[i] += X
                else:
                    s.retry[i] = True
                    s.dat[i] += 2 * X
                    half2 = max(0.0, R + tr.eta[1, i] * sJ) / 2.0
                    if tr.u[1, i] < p:
                        s.rel[i] = t + 2 * R
                        s.out[i] = 3
                        s.transit.append(i)
                        continue
                    arr = t + R + half2 + X / Bu
                    s.rel[i] = arr
                heapq.heappush(s.pend, (arr, i))
                s.transit.append(i)
            s.peak_items = max(s.peak_items, len(s.edg) + len(s.transit))
        s.edge_advance(INF)
        return s

    # ---------------- snapshot for counterfactual labels
    def _snapshot(s, t, i, feat, TL, TE):
        la = None
        lw = []
        for x in s.loc:
            if x[0] <= t:
                la = (x[2], t - x[0])
            else:
                lw.append((x[2], x[3]))
        ea = None
        ew = []
        for x in s.edg:
            if x[0] <= t:
                ea = (x[2], t - x[0])
            else:
                ew.append((x[2], x[3]))            # deadline INF for background
        tt = [(s._ahat(j, t), s.tr.W[j] / s.FE, j * DELTA + s.D) for j in s.transit]
        return dict(t=t, W=s.tr.W[i], X=s.tr.X[i], Y=s.tr.Y[i], d=t + s.D, D=s.D, la=la, lw=lw, ea=ea, ew=ew, tt=tt,
                    feat=feat, mL=s.tr.W[i] / s.FL, mE=s.tr.W[i] / s.FE, net=s.net, lam=s.tr.lam, i=i,
                    FL=s.FL, FE=s.FE, sF=s.sF)

    # ---------------- metrics
    def metrics(s):
        tr = s.tr
        n0, T = tr.n0, tr.T
        o = s.out[n0:]
        r = s.route[n0:]
        n = len(o)
        miss = (o != 0)
        t0 = n0 * DELTA
        t1 = (T - 1) * DELTA + s.D
        cl = bg = 0.0
        for st, en, isbg in s.busy:
            c = max(0.0, min(en, t1) - max(st, t0))
            if isbg:
                bg += c
            else:
                cl += c
        # miss streaks
        streaks, run_len = [], 0
        for x in miss:
            if x:
                run_len += 1
            else:
                if run_len:
                    streaks.append(run_len)
                run_len = 0
        if run_len:
            streaks.append(run_len)
        if streaks:
            sa = np.sort(streaks)
            p95 = sa[int(math.ceil(0.95 * len(sa))) - 1]
            smean = float(np.mean(streaks))
        else:
            p95, smean = 0.0, 0.0
        late = s.out[n0:] == 1
        c = s.comp[n0:]
        late_mag = float(np.mean(c[late] - s.D)) if late.any() else 0.0
        # client edge service restricted to evaluated jobs
        ev_edge_ms = 0.0
        # client service of evaluated edge jobs: recompute from busy list is not tagged; use per-job record
        return dict(
            dmr=float(miss.mean()),
            ontime=float((o == 0).mean()), late=float((o == 1).mean()),
            dropped=float((o == 2).mean()), unfinished=float((o == 3).mean()),
            ar=float((r != 0).mean()), orr=float((r == 2).mean()),
            ue=(cl + bg) / (t1 - t0), ue_client=cl / (t1 - t0), ue_bg=bg / (t1 - t0),
            edge_ms_per_arr=s._eval_edge_ms() / n,
            data_mb_per_arr=s._eval_data_kb() / 1000.0 / n,
            late_mag=late_mag, streak_mean=smean, streak_p95=float(p95),
            guard_rej_rate=(s.guard_rej / s.guard_try) if s.guard_try else float("nan"),
        )

    def _eval_edge_ms(s):
        return float(s.svc[s.tr.n0:].sum())

    def _eval_data_kb(s):
        return float(s.dat[s.tr.n0:].sum())
