#!/usr/bin/env python3
"""GreenOps v3 simulator.

One discrete-time engine (5-min steps) used in two configurations:
  * mode='greenops' : the study setting (homogeneous 32-core hosts, linear power, 10 W off state,
                      one-step boot delay, memory-aware migration model, analytic request latency).
  * mode='cloudsim' : a configuration that mirrors the CloudSim 3.0.3 PlanetLab experiments of
                      Beloglazov & Buyya (2012) (HP G4/G5 hosts, SPECpower tables, MIPS demand,
                      trapezoidal energy, idle host = off at 0 W). Used only to cross-validate the
                      engine and our re-implementation of THR/MAD/IQR/LR/LRR + MMT + PABFD.

Policies decide at step t using demand observed at t-1 (greenops) or at t (cloudsim, CloudSim semantics).
"""
import numpy as np

DT = 300.0                          # seconds per step
G4 = np.array([86, 89.4, 92.6, 96, 99.5, 102, 106, 108, 112, 114, 117.0])
G5 = np.array([93.7, 97, 101, 105, 110, 116, 121, 125, 129, 133, 135.0])


# ----------------------------------------------------------------------------- configuration
class Cfg:
    def __init__(s, mode='greenops', nh=8, **kw):
        s.mode = mode; s.nh = nh
        if mode == 'greenops':
            s.cap = np.full(nh, 32.0)                   # cores
            s.pe_cap = np.full(nh, np.inf)
            s.mem = np.full(nh, 768.0)                  # GB (24 GB per core; Azure VMs are memory-heavy)
            s.p_idle, s.p_max, s.p_off = 100.0, 250.0, 10.0
            s.bw = 1.25                                 # GB/s NIC (10 Gbit/s)
            s.bw_share = 0.5                            # half the link for migration traffic
            s.dirty = 0.5                               # pre-copy resend factor x VM CPU utilisation
            s.mig_ovh = 0.10                            # CPU overhead (fraction of VM demand) on src and dst
            s.mig_slow = 0.90                           # VM keeps 90% of its CPU during migration
            s.e_net_wh_per_gb = None                    # network energy of migration (set below)
            s.svc_ms = 10.0                             # mean service time per request
            s.sla_ms = 200.0
            s.boot_steps = 1
        else:                                           # CloudSim 3.0.3 PlanetLab setup
            s.cap = np.where(np.arange(nh) % 2 == 0, 2 * 1860.0, 2 * 2660.0)   # MIPS
            s.pe_cap = np.where(np.arange(nh) % 2 == 0, 1860.0, 2660.0)
            s.mem = np.full(nh, 4096.0)                 # MB
            s.bw = 1e6 / (2 * 8000)                     # MB/s used for migration time, as in PowerDatacenter
            s.max_vms = 10                              # host BW 1 Gbit/s, VM BW 100 Mbit/s
            s.boot_steps = 0
        for k, v in kw.items(): setattr(s, k, v)
        if mode == 'greenops' and s.e_net_wh_per_gb is None:
            # Liu et al. (2011): E_mig = 0.512 J/MB x data moved + 20.165 J (source+destination) -> Wh/GB
            s.e_net_wh_per_gb = 0.512 * 1024 / 3600.0

    def power(s, u, on):
        u = np.minimum(u, 1.0)
        if s.mode == 'greenops':
            return np.where(on, s.p_idle + (s.p_max - s.p_idle) * u, s.p_off)
        tab = np.where((np.arange(s.nh) % 2 == 0)[:, None], G4[None, :], G5[None, :])
        x = u * 10; lo = np.floor(x).astype(int).clip(0, 10); hi = np.ceil(x).astype(int).clip(0, 10)
        r = np.arange(s.nh)
        p = tab[r, lo] + (tab[r, hi] - tab[r, lo]) * (x - lo)
        return np.where(u > 0, p, 0.0)


# ----------------------------------------------------------------------------- engine
class Sim:
    HIST = 30

    def __init__(s, cfg, dem, req, mem):
        s.c = cfg; s.dem = dem; s.req = req; s.vmem = mem
        s.n, s.T = dem.shape; nh = cfg.nh
        s.place = -np.ones(s.n, int); s.on = np.zeros(nh, bool); s.ready = np.zeros(nh, int)
        s.last_mig = np.full(s.n, -10 ** 6); s.migs = 0; s.mig_gb = 0.0
        s.step_migs = []; s.pend = set()
        s.vhist = np.zeros((s.n, s.HIST))           # most recent first, VM demand / host-capacity-units
        s.nhist = 0

    # --- helpers used by policies
    def load(s, vals):
        a = s.place >= 0; L = np.zeros(s.c.nh); np.add.at(L, s.place[a], vals[a]); return L
    def memload(s):
        a = s.place >= 0; M = np.zeros(s.c.nh); np.add.at(M, s.place[a], s.vmem[a]); return M
    def count(s):
        a = s.place >= 0; C = np.zeros(s.c.nh, int); np.add.at(C, s.place[a], 1); return C
    def vms_on(s, h): return np.flatnonzero(s.place == h)
    def usable(s, h, t): return s.on[h] and s.ready[h] <= t and h not in s.pend
    def host_hist(s):
        a = s.place >= 0; H = np.zeros((s.c.nh, s.HIST)); np.add.at(H, s.place[a], s.vhist[a]); return H[:, :s.nhist] / s.c.cap[:, None]
    def migrate(s, v, h, t):
        s.step_migs.append((v, s.place[v], h)); s.place[v] = h; s.last_mig[v] = t; s.migs += 1
    def power_on(s, h, t): s.on[h] = True; s.ready[h] = t + s.c.boot_steps
    def power_off(s, h):
        if s.c.mode == 'greenops': s.pend.add(h)
    def booting(s, t): return bool(np.any(s.on & (s.ready > t)))
    def wake(s, t):
        if s.booting(t): return False
        off = np.flatnonzero(~s.on)
        if len(off): s.power_on(off[0], t); return True
        return False

    def record(s, obs):
        s.vhist = np.roll(s.vhist, 1, axis=1); s.vhist[:, 0] = obs; s.nhist = min(s.nhist + 1, s.HIST)

    # --- evaluation of one step
    def evaluate_greenops(s, t):
        c = s.c; d = s.dem[:, t]
        L = s.load(d)
        # migration duration: data volume per NIC, links shared by concurrent migrations (contention)
        f = np.zeros(s.n); gb_total = 0.0
        if s.step_migs:
            vol = {}; nic = np.zeros(c.nh)
            for v, src, dst in s.step_migs:
                u_v = d[v] / max(s.req[v], 1e-9)
                gb = s.vmem[v] * (1 + c.dirty * min(u_v, 1.0)); vol[v] = gb
                nic[src] += gb; nic[dst] += gb
            for v, src, dst in s.step_migs:
                secs = max(nic[src], nic[dst]) / (c.bw * c.bw_share)      # finishes when its busiest link drains
                f[v] = min(secs / DT, 1.0); gb_total += vol[v]
                L[dst] += c.mig_ovh * d[v] * f[v]; L[src] += c.mig_ovh * d[v] * f[v]
                L[src] += d[v] * f[v]                                   # VM still runs on source until switch-over
            s.mig_gb += gb_total
        u = L / c.cap
        assert s.on[s.place].all(), 'VM on powered-off host'
        P = c.power(u, s.on)
        energy = P.sum() * DT / 3.6e6 + gb_total * c.e_net_wh_per_gb / 1000.0
        # analytic request latency: each host approximated as an M/M/1 FCFS queue, response time ~ Exp(mean S/(1-u))
        uh = np.minimum(u[s.place], 0.98)
        mean = c.svc_ms / (1 - uh)
        mean_m = c.svc_ms / (c.mig_slow * (1 - uh))
        w = d.copy()                                                    # request rate proportional to demand
        comps = [(w * (1 - f), mean), (w * f, mean_m)]
        sat = int(np.sum(s.on & (u >= 0.999)))
        n_on = int(s.on.sum())
        for h in s.pend: s.on[h] = False
        s.pend = set(); s.step_migs = []
        return energy, comps, n_on, sat

    def evaluate_cloudsim(s, t, prev_u):
        c = s.c; d = s.dem[:, t]
        L = s.load(d); u = L / c.cap
        req_over = (L > c.cap + 1e-9)
        P0 = c.power(prev_u, prev_u > 0); P1 = c.power(u, prev_u > 0)
        P = np.where(prev_u > 0, (P0 + P1) / 2, 0.0)                    # CloudSim: no energy if interval starts idle
        energy = P.sum() * DT / 3.6e6
        sat = int(np.sum((prev_u > 0) & req_over))
        pdm_num = 0.0
        for v, src, dst in s.step_migs:
            pdm_num += 0.1 * s.dem[v, t - 1] * (s.vmem[v] / c.bw)          # 10% of requested MIPS during migration
        s.step_migs = []
        s.on[:] = True                                                   # idle hosts are 'off' but instantly usable
        # CloudSim 3.0.3 quirk (HostDynamicWorkload.getCompletedVms): a VM whose requested MIPS is 0 at an update is
        # removed from the simulation for good. PlanetLab traces contain zero readings, so VMs disappear over the day.
        if t + 1 < s.T:
            gone = (s.place >= 0) & (s.dem[:, t] == 0) & (s.dem[:, t + 1] == 0)
        else:
            gone = (s.place >= 0) & (s.dem[:, t] == 0)
        s.place[gone] = -1
        return energy, sat, int(np.sum(prev_u > 0)), pdm_num, u


# ----------------------------------------------------------------------------- shared placement helpers
def _unused_fits(sim, g, v, est, L, M, C):
    c = sim.c
    if L[g] + est[v] > c.cap[g] + 1e-9 or M[g] + sim.vmem[v] > c.mem[g] + 1e-9: return False
    if est[v] > c.pe_cap[g] + 1e-9: return False
    if c.mode == 'cloudsim' and C[g] + 1 > c.max_vms: return False
    return True


def alloc_after(sim, g, v, est, L):
    return (L[g] + est[v]) / sim.c.cap[g]


# ----------------------------------------------------------------------------- Beloglazov & Buyya (2012) family
class Beloglazov:
    """Overload detection THR / MAD / IQR / LR / LRR, VM selection MMT, placement PABFD,
    underload handling as in CloudSim 3.0.3 PowerVmAllocationPolicyMigrationAbstract (vectorised over hosts)."""

    def __init__(s, kind='lr', param=1.2, name=None):
        s.kind, s.s, s.name = kind, param, name or f'{kind.upper()}-MMT'
        s.fallback = 0.7

    def over_vec(s, U, H):
        """U: (k,) utilisation; H: (k, h) host history, most recent first. Returns bool (k,)."""
        k = s.kind; U = np.asarray(U, float); h = H.shape[1]
        if k == 'thr': return U > s.s
        if k in ('mad', 'iqr'):
            if h < 12: return U > s.fallback
            if k == 'mad':
                med = np.median(H, axis=1, keepdims=True); disp = np.median(np.abs(H - med), axis=1)
            else:
                disp = pct_legacy_rows(H, 75) - pct_legacy_rows(H, 25)
            ok = np.count_nonzero(H, axis=1) >= 12
            return np.where(ok, U > 1 - s.s * disp, U > s.fallback)
        if h < 10: return U > s.fallback
        y = H[:, :10][:, ::-1]
        b0, b1 = loess_rows(y, robust=(k == 'lrr'))
        pred = s.s * (b0 + b1 * (10 + s.mig_steps))
        bad = ~np.isfinite(pred)
        return np.where(bad, U > s.fallback, pred >= 1)

    def power_diff(s, sim, L, add, L0=None):
        """P(after) - P(before). As in CloudSim, 'before' is the host power at the utilisation recorded at the
        start of the optimisation round (L0), not after this round's tentative placements."""
        c = sim.c; on = np.ones(c.nh, bool); L0 = L if L0 is None else L0
        pa = c.power((L + add) / c.cap, on)
        if c.mode == 'cloudsim':
            pb = np.where(L0 > 0, c.power(L0 / c.cap, on), np.where(np.arange(c.nh) % 2 == 0, G4[0], G5[0]))
            pa = np.where(L + add > 0, c.power(np.maximum((L + add) / c.cap, 1e-12), on), pa)
        else:
            pb = c.power(L0 / c.cap, on)
        return pa - pb

    def init(s, sim, obs):
        c = sim.c; s.mig_steps = 1
        L = np.zeros(c.nh); M = np.zeros(c.nh); C = np.zeros(c.nh, int)
        x = sim.req if c.mode == 'cloudsim' else obs
        for v in range(sim.n):
            ok = (L + x[v] <= c.cap + 1e-9) & (M + sim.vmem[v] <= c.mem + 1e-9) & (x[v] <= c.pe_cap + 1e-9)
            if c.mode == 'cloudsim': ok &= C + 1 <= c.max_vms
            if ok.any():
                pdf = np.where(ok, s.power_diff(sim, L, x[v]), np.inf); g = int(np.argmin(pdf))
            else:
                g = int(np.argmin(L / c.cap))
            sim.place[v] = g; L[g] += x[v]; M[g] += sim.vmem[v]; C[g] += 1
        sim.on[:] = (L > 0) if c.mode == 'greenops' else True

    def pabfd(s, sim, v, x, L, M, C, H, excl_mask, vh, L0=None):
        c = sim.c
        ok = ~excl_mask & (L + x[v] <= c.cap + 1e-9) & (x[v] <= c.pe_cap + 1e-9)
        if c.mode == 'greenops': ok &= M + sim.vmem[v] <= c.mem + 1e-9
        # CloudSim: after start-up a VM's requested RAM/BW is 0 (UtilizationModelNull), so only MIPS constrain placement
        ok[sim.place[v]] = False
        if not ok.any(): return None
        idx = np.flatnonzero(ok & (L > 0))
        if len(idx):
            Ha = H[idx] + vh[v][None, :] / c.cap[idx][:, None]
            ov = s.over_vec((L[idx] + x[v]) / c.cap[idx], Ha)
            ok[idx[ov]] = False
        if not ok.any(): return None
        pdf = np.where(ok, s.power_diff(sim, L, x[v], L0), np.inf)
        return int(np.argmin(pdf))

    def step(s, sim, t, obs):
        c = sim.c; nh = c.nh
        if c.mode == 'cloudsim':
            s.mig_steps = int(np.ceil(np.max(sim.vmem) / c.bw / DT)) if sim.n else 1
        L = sim.load(obs); M = sim.memload(); C = sim.count(); H = sim.host_hist()
        vh = sim.vhist[:, :sim.nhist]
        if c.mode == 'greenops':
            usable = np.array([sim.usable(h, t) for h in range(nh)])
            active = usable & (C > 0)
        else:
            usable = np.ones(nh, bool); active = L > 0
        over_mask = active & s.over_vec(L / c.cap, H)
        over = list(np.flatnonzero(over_mask))
        tp = sim.place.copy(); Lt, Mt, Ct, Ht = L.copy(), M.copy(), C.copy(), H.copy()
        movable = (t - sim.last_mig) > 0
        to_mig = []
        for h in over:                                            # MMT: smallest memory first
            vms = sorted([v for v in np.flatnonzero(tp == h) if movable[v]], key=lambda v: sim.vmem[v])
            for v in vms:
                tp[v] = -1; to_mig.append(v)
                Lt[h] -= obs[v]; Mt[h] -= sim.vmem[v]; Ct[h] -= 1; Ht[h] = Ht[h] - vh[v] / c.cap[h]
                if not s.over_vec(np.array([Lt[h] / c.cap[h]]), Ht[h][None, :])[0]: break
        moves = []
        excl = over_mask.copy() | ~usable
        for v in sorted(to_mig, key=lambda v: -obs[v]):
            g = s.pabfd(sim, v, obs, Lt, Mt, Ct, Ht, excl, vh, L)
            if g is None:
                h = sim.place[v]; tp[v] = h; Lt[h] += obs[v]; Mt[h] += sim.vmem[v]; Ct[h] += 1; Ht[h] = Ht[h] + vh[v] / c.cap[h]
                if c.mode == 'greenops': sim.wake(t)
                continue
            moves.append((v, g)); tp[v] = g
            Lt[g] += obs[v]; Mt[g] += sim.vmem[v]; Ct[g] += 1; Ht[g] = Ht[g] + vh[v] / c.cap[g]
        off = ~active
        ex_under = over_mask | off      # (CloudSim intends to exclude overload targets too, but passes an empty list)
        ex_place = over_mask | off | ~usable
        while not ex_under.all():
            cand = np.flatnonzero(~ex_under & (Ct > 0))
            if not len(cand): break
            h = cand[np.argmin(L[cand] / c.cap[cand])]          # CloudSim uses the utilisation recorded at round start
            ex_under[h] = True; ex_place[h] = True
            vms = [v for v in np.flatnonzero(tp == h)]
            if not all(movable[v] for v in vms): continue
            L2, M2, C2, H2 = Lt.copy(), Mt.copy(), Ct.copy(), Ht.copy(); trial = []
            for v in sorted(vms, key=lambda v: -obs[v]):
                g = s.pabfd(sim, v, obs, L2, M2, C2, H2, ex_place, vh, L)
                if g is None: trial = None; break
                trial.append((v, g)); L2[g] += obs[v]; M2[g] += sim.vmem[v]; C2[g] += 1; H2[g] = H2[g] + vh[v] / c.cap[g]
            if trial is None: continue
            L2[h] = 0; M2[h] = 0; C2[h] = 0; H2[h] = 0
            for v, g in trial: tp[v] = g; ex_under[g] = True
            Lt, Mt, Ct, Ht = L2, M2, C2, H2
            moves += trial
        for v, g in moves:
            if tp[v] == g and sim.place[v] != g:
                sim.migrate(v, g, t)
        if c.mode == 'greenops':
            C = sim.count()
            for h in range(nh):
                if sim.usable(h, t) and C[h] == 0: sim.power_off(h)


def pct_legacy_rows(H, p):
    A = np.sort(H, axis=1); n = A.shape[1]
    pos = p * (n + 1) / 100.0
    if pos < 1: return A[:, 0]
    if pos >= n: return A[:, -1]
    i = int(np.floor(pos)); dd = pos - i
    return A[:, i - 1] + dd * (A[:, i] - A[:, i - 1])


def _tricube(n):
    top = n - 1; w = np.zeros(n)
    for i in range(2, n): w[i] = (1 - ((top - i) / top) ** 3) ** 3
    w[0] = w[1] = w[2]
    return w


def _wls_rows(x, Y, W):
    """CloudSim createWeigthedLinearRegression: weights applied only if >=40% of weights are zero."""
    n = Y.shape[1]
    use = (np.sum(W <= 0, axis=1) >= 0.4 * n)[:, None]
    sw = np.sqrt(np.maximum(W, 0))
    X = np.where(use, sw * x[None, :], x[None, :]); Yw = np.where(use, sw * Y, Y)
    sx, sy = X.sum(1), Yw.sum(1); d = n * (X * X).sum(1) - sx * sx
    with np.errstate(divide='ignore', invalid='ignore'):
        b1 = (n * (X * Yw).sum(1) - sx * sy) / d
        b0 = (sy - b1 * sx) / n
    return b0, b1


def loess_rows(Y, robust=False):
    k, n = Y.shape; x = np.arange(1, n + 1, dtype=float)
    tw = np.tile(_tricube(n), (k, 1))
    b0, b1 = _wls_rows(x, Y, tw)
    if not robust: return b0, b1
    res = Y - (b0[:, None] + b1[:, None] * x[None, :])
    med = np.median(np.abs(res), axis=1, keepdims=True)
    with np.errstate(divide='ignore', invalid='ignore'):
        r = np.where(med > 0, res / (6 * med), 0.0)
    bw = np.where(np.abs(r) < 1, (1 - r * r) ** 2, 0.0) * tw
    c0, c1 = _wls_rows(x, Y, bw)
    bad = ~(np.isfinite(c0) & np.isfinite(c1))
    return np.where(bad, b0, c0), np.where(bad, b1, c1)


# ----------------------------------------------------------------------------- GreenOps policies (ported, memory-aware)
def find_target(sim, t, src, v, est, L, M, C, cap, mode):
    best = None
    for g in range(sim.c.nh):
        if g == src or not sim.usable(g, t): continue
        if L[g] + est[v] > cap[g] or est[v] > sim.c.pe_cap[g]: continue
        if sim.c.mode == 'greenops' and M[g] + sim.vmem[v] > sim.c.mem[g]: continue
        if mode == 'first': return g
        if best is None or L[g] > L[best]: best = g
    return best


def evacuate_plan(sim, t, h, est, L, M, C, cap, mode):
    L2, M2 = L.copy(), M.copy(); plan = []
    for v in sorted(sim.vms_on(h), key=lambda v: -est[v]):
        g = find_target(sim, t, h, v, est, L2, M2, C, cap, mode)
        if g is None: return None
        plan.append((v, g)); L2[g] += est[v]; M2[g] += sim.vmem[v]; L2[h] -= est[v]; M2[h] -= sim.vmem[v]
    return plan


def relieve(sim, t, h, est, L, M, C, trig, cap, mode):
    while L[h] > trig[h]:
        vms = list(sim.vms_on(h))
        if not vms: break
        need = L[h] - cap[h]
        fix = [v for v in vms if est[v] >= need]
        v = min(fix, key=lambda v: est[v]) if fix else max(vms, key=lambda v: est[v])
        g = find_target(sim, t, h, v, est, L, M, C, cap, mode)
        if g is None: sim.wake(t); break
        sim.migrate(v, g, t); L[h] -= est[v]; L[g] += est[v]; M[h] -= sim.vmem[v]; M[g] += sim.vmem[v]


class FirstFit:
    def __init__(s, up=0.7, low=0.1, name='FF-THR'): s.up, s.low, s.name = up, low, name
    def init(s, sim, obs):
        c = sim.c; L = np.zeros(c.nh); M = np.zeros(c.nh)
        for v in np.argsort(-obs):
            h = next((h for h in range(c.nh) if L[h] + obs[v] <= s.up * c.cap[h] and M[h] + sim.vmem[v] <= c.mem[h]), int(np.argmin(L)))
            sim.place[v] = h; L[h] += obs[v]; M[h] += sim.vmem[v]
        sim.on[:] = L > 0
    def step(s, sim, t, obs):
        c = sim.c; L = sim.load(obs); M = sim.memload(); C = sim.count(); cap = s.up * c.cap
        for h in range(c.nh):
            if sim.usable(h, t): relieve(sim, t, h, obs, L, M, C, cap, cap, 'first')
        for h in np.argsort(L):
            if not sim.usable(h, t) or not len(sim.vms_on(h)) or L[h] >= s.low * c.cap[h]: continue
            plan = evacuate_plan(sim, t, h, obs, L, M, C, cap, 'first')
            if plan:
                for v, g in plan: sim.migrate(v, g, t); L[g] += obs[v]; M[g] += sim.vmem[v]
                L[h] = 0; M[h] = 0; sim.power_off(h)
        for h in range(c.nh):
            if sim.usable(h, t) and not len(sim.vms_on(h)): sim.power_off(h)


class SLAAware:
    def __init__(s, forecast=True, cap=0.75, trig=0.80, cool=6, low=0.45, hold=3, k=0.5, name='GreenOps-SLA'):
        s.forecast, s.cap, s.trig, s.cool, s.low, s.hold, s.k, s.name = forecast, cap, trig, cool, low, hold, k, name
    def init(s, sim, obs):
        c = sim.c
        s.level = obs.copy(); s.trend = np.zeros(sim.n); s.sig = np.zeros(sim.n); s.lowc = np.zeros(c.nh, int)
        L = np.zeros(c.nh); M = np.zeros(c.nh)
        for v in np.argsort(-obs):
            fitsl = [h for h in range(c.nh) if L[h] + obs[v] <= s.cap * c.cap[h] and obs[v] <= c.pe_cap[h]
                     and (c.mode != 'greenops' or M[h] + sim.vmem[v] <= c.mem[h])]
            h = max(fitsl, key=lambda h: L[h]) if fitsl else int(np.argmin(L))
            sim.place[v] = h; L[h] += obs[v]; M[h] += sim.vmem[v]
        sim.on[:] = L > 0
    def estimate(s, obs):
        a, b = 0.5, 0.3; prev = s.level + s.trend
        s.sig = 0.3 * np.abs(obs - prev) + 0.7 * s.sig
        lvl = a * obs + (1 - a) * prev
        s.trend = b * (lvl - s.level) + (1 - b) * s.trend; s.level = lvl
        if not s.forecast: return obs.copy()
        return np.maximum(obs, s.level + s.trend + s.k * s.sig)
    def step(s, sim, t, obs):
        c = sim.c; est = s.estimate(obs); L = sim.load(est); M = sim.memload(); C = sim.count()
        cap = s.cap * c.cap; trig = s.trig * c.cap
        for h in range(c.nh):
            if sim.usable(h, t): relieve(sim, t, h, est, L, M, C, trig, cap, 'best')
        n_on = int(sim.on.sum()); tot = est.sum()
        if tot > 0.9 * cap.mean() * n_on: sim.wake(t)
        for h in range(c.nh):
            s.lowc[h] = s.lowc[h] + 1 if (sim.usable(h, t) and L[h] < s.low * c.cap[h]) else 0
        for h in np.argsort(L):
            if s.lowc[h] < s.hold or not len(sim.vms_on(h)): continue
            if any(t - sim.last_mig[v] < s.cool for v in sim.vms_on(h)): continue
            plan = evacuate_plan(sim, t, h, est, L, M, C, cap, 'best')
            if plan:
                for v, g in plan: sim.migrate(v, g, t); L[g] += est[v]; M[g] += sim.vmem[v]
                L[h] = 0; M[h] = 0; sim.power_off(h); s.lowc[h] = 0
                break
        n_on = int(sim.on.sum()) - len(sim.pend)
        for h in range(c.nh):
            if sim.usable(h, t) and not len(sim.vms_on(h)) and tot <= 0.85 * cap.mean() * max(n_on - 1, 1):
                sim.power_off(h); n_on -= 1


# ----------------------------------------------------------------------------- latency summary
def mix_stats(comps, sla_ms):
    w = np.concatenate([a for a, _ in comps]); m = np.concatenate([b for _, b in comps])
    keep = w > 0; w, m = w[keep], m[keep]; W = w.sum()
    viol = float(np.sum(w * np.exp(-sla_ms / m)) / W)
    lo, hi = 0.0, 20 * m.max()
    for _ in range(60):                                         # p95 of the exponential mixture
        mid = (lo + hi) / 2
        if np.sum(w * np.exp(-mid / m)) / W > 0.05: lo = mid
        else: hi = mid
    return viol, (lo + hi) / 2


# ----------------------------------------------------------------------------- run
def run(cfg, pol, dem, req, mem):
    sim = Sim(cfg, dem, req, mem)
    T = dem.shape[1]
    if cfg.mode == 'greenops':
        pol.init(sim, dem[:, 0]); sim.ready[:] = 0; sim.record(dem[:, 0])
        E = 0.0; allc = []; hosts = []; sat = 0; onsum = 0
        for t in range(T):
            if t > 0:
                pol.step(sim, t, dem[:, t - 1])
            e, comps, n_on, st = sim.evaluate_greenops(t)
            if t > 0: sim.record(dem[:, t])
            E += e; allc += comps; hosts.append(n_on); sat += st; onsum += n_on
        viol, p95 = mix_stats(allc, cfg.sla_ms)
        return dict(policy=pol.name, energy_kwh=E, sla_req_pct=100 * viol, p95_ms=p95, migrations=sim.migs,
                    mig_gb=sim.mig_gb, avg_hosts=float(np.mean(hosts)), slatah_pct=100 * sat / max(onsum, 1)), hosts
    # cloudsim mode
    pol.init(sim, dem[:, 0]); sim.record(dem[:, 0])
    prev_u = sim.load(dem[:, 0]) / cfg.cap
    pol.step(sim, 0, dem[:, 0])
    E = 0.0; viol_s = 0.0; act_s = 0.0; pdm = 0.0
    for t in range(1, T):
        e, st, a, pd_, u = sim.evaluate_cloudsim(t, prev_u)
        E += e; pdm += pd_
        sim.record(dem[:, t])
        pol.step(sim, t, dem[:, t])
        # SLATAH as in CloudSim's Helper.getSlaTimePerActiveHost: an active host is in violation while its allocated
        # MIPS < requested MIPS: (i) over-committed hosts for the interval, (ii) hosts receiving a migrating VM
        # (it gets only 10% of its MIPS) until the last migration into that host completes.
        L = sim.load(dem[:, t]); active = L > 0
        a_ = sim.place >= 0
        pe_short = np.zeros(cfg.nh, bool)                 # a single-PE VM asking more than one PE can give
        np.logical_or.at(pe_short, sim.place[a_], dem[a_, t] > cfg.pe_cap[sim.place[a_]] + 1e-9)
        over = active & ((L > cfg.cap + 1e-9) | pe_short)
        win = np.zeros(cfg.nh)
        if sim.step_migs:
            for v, _, dst in sim.step_migs: win[dst] = max(win[dst], sim.vmem[v] / cfg.bw)
        viol_s += np.sum(np.where(over, DT, np.where(active, win, 0.0))); act_s += active.sum() * DT
        prev_u = L / cfg.cap
    tot_req = dem[:, :T].sum() * DT
    slatah = viol_s / max(act_s, 1); pdm_r = pdm / tot_req
    return dict(policy=pol.name, energy_kwh=E, migrations=sim.migs, slatah_pct=100 * slatah,
                pdm_pct=100 * pdm_r, slav=100 * slatah * pdm_r), None
