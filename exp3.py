#!/usr/bin/env python3
"""GreenOps v3 experiment harness: workloads, policy registry, one run -> dict of metrics."""
import numpy as np, time
from sim3 import Cfg, Beloglazov, FirstFit, SLAAware, run

STEPS = 288
TARGET = {'low': 0.08, 'medium': 0.24, 'high': 0.44}       # mean cluster CPU utilisation
LAMBDA = 0.03                                               # kWh charged per migration in E_tot


# ------------------------------------------------------------------ workloads
def gen_synth(nh, inten, seed, days=1):
    """Diurnal synthetic VMs (as v2) scaled to nh hosts, plus memory (2 or 4 GB per vCPU)."""
    rng = np.random.default_rng(seed)
    base = {'low': 0.20, 'medium': 0.34, 'high': 0.48}[inten]
    T = STEPS * days; n_target = TARGET[inten] * nh * 32.0
    vc, dm = [], []
    tot = 0.0
    t = np.arange(T) * 5 / 60
    while tot < n_target:
        k = 64
        vcpu = rng.choice([2, 4, 8], size=k, p=[0.4, 0.4, 0.2]).astype(float)
        b = np.clip(rng.normal(base, 0.06, k), 0.05, 0.9); amp = rng.uniform(0.3, 0.6, k) * b
        ph = rng.normal(0, 1.5, k)
        u = b[:, None] + amp[:, None] * np.sin(2 * np.pi * (t[None, :] - 8 - ph[:, None]) / 24)
        e = np.zeros((k, T)); eps = rng.normal(0, 0.035, (k, T))
        for j in range(1, T): e[:, j] = 0.85 * e[:, j - 1] + eps[:, j]
        u = u + e
        st = rng.random((k, T)) < 0.004
        for v, j in zip(*np.nonzero(st)): u[v, j:j + rng.integers(3, 7)] += rng.uniform(0.2, 0.4)
        d = np.clip(u, 0.02, 1.0) * vcpu[:, None]
        for i in range(k):
            if tot >= n_target: break
            vc.append(vcpu[i]); dm.append(d[i]); tot += d[i].mean()
    vc = np.array(vc); mem = vc * rng.choice([2.0, 4.0], size=len(vc))
    return np.array(dm), vc, mem


_POOL = {}
def pool(path='pool1d.npz'):
    if path not in _POOL:
        z = np.load(path); _POOL[path] = (z['cpu_pct'], z['cores'], z['mem'])
    return _POOL[path]


def gen_azure(nh, inten, seed, path='pool1d.npz', T=STEPS):
    cpu, cores, mem = pool(path)
    rng = np.random.default_rng(seed); perm = rng.permutation(len(cpu))
    d = cpu[perm, :T] / 100.0 * cores[perm][:, None]
    cum = np.cumsum(d.mean(1)); n = int(np.searchsorted(cum, TARGET[inten] * nh * 32.0)) + 1
    return d[:n].astype(float), cores[perm][:n].astype(float), mem[perm][:n].astype(float)


def workload(kind, nh, inten, seed):
    return gen_synth(nh, inten, seed) if kind == 'synthetic' else gen_azure(nh, inten, seed)


# ------------------------------------------------------------------ policies (frozen configs filled in by tuning)
CONF = {
    'FF-THR':  dict(cls='ff', up=0.7, low=0.1),
    'THR-MMT': dict(cls='bel', kind='thr', p=0.8),
    'MAD-MMT': dict(cls='bel', kind='mad', p=2.5),
    'IQR-MMT': dict(cls='bel', kind='iqr', p=1.5),
    'LR-MMT':  dict(cls='bel', kind='lr', p=1.2),
    'LRR-MMT': dict(cls='bel', kind='lrr', p=1.2),
    'GreenOps-SLA': dict(cls='sla', cap=0.75, trig=0.80, cool=6, low=0.45, hold=3, k=0.5),
}


def make(name, conf=None):
    c = dict((conf or CONF)[name]); cls = c.pop('cls')
    if cls == 'ff': return FirstFit(c['up'], c['low'], name)
    if cls == 'bel': return Beloglazov(c['kind'], c['p'], name)
    return SLAAware(name=name, **c)


def one(kind, nh, inten, seed, name, conf=None, cfg_kw=None):
    dem, req, mem = workload(kind, nh, inten, seed)
    cfg = Cfg('greenops', nh=nh, **(cfg_kw or {}))
    t0 = time.time()
    r, hosts = run(cfg, make(name, conf), dem, req, mem)
    r.update(workload=kind, nh=nh, intensity=inten, seed=seed, n_vms=len(dem), secs=round(time.time() - t0, 2))
    r['e_tot'] = r['energy_kwh'] + LAMBDA * r['migrations']
    return r
