#!/usr/bin/env python3
"""Tune every policy on development seeds with one objective (same for all):
   minimise  sum_load [ mean energy + 0.03 kWh x mean migrations ]
   subject to mean request-SLA violation <= 1 % and mean model p95 <= 200 ms at every load.
Usage: python3 tune3.py synthetic|azure  -> tuned_<kind>.json + tune_<kind>.csv"""
import sys, json, itertools, numpy as np, pandas as pd
from multiprocessing import Pool
import exp3

KIND = sys.argv[1]
DEV = list(range(100, 110)) if KIND == 'synthetic' else list(range(6000, 6010))
NH = 8

GRID = {}
GRID['FF-THR'] = [dict(cls='ff', up=u, low=l) for u in np.arange(0.60, 0.951, 0.05).round(2) for l in np.arange(0.1, 0.61, 0.1).round(2)]
GRID['THR-MMT'] = [dict(cls='bel', kind='thr', p=p) for p in np.arange(0.60, 1.001, 0.05).round(2)]
GRID['MAD-MMT'] = [dict(cls='bel', kind='mad', p=p) for p in [0.5,1,1.5,2,2.5,3,4,5,6,8,10,12,15,20,25,30,40,0,0.25]]
GRID['IQR-MMT'] = [dict(cls='bel', kind='iqr', p=p) for p in [0.5,1,1.5,2,2.5,3,4,5,6,8,10,12,15,20,25,30,0,0.25]]
GRID['LR-MMT'] = [dict(cls='bel', kind='lr', p=p) for p in list(np.arange(1.0, 1.81, 0.05).round(2)) + [0.8, 0.85, 0.9, 0.95]]
GRID['LRR-MMT'] = [dict(cls='bel', kind='lrr', p=p) for p in list(np.arange(1.0, 1.81, 0.05).round(2)) + [0.8, 0.85, 0.9, 0.95]]
GRID['GreenOps-SLA'] = [dict(cls='sla', cap=c, trig=round(c + 0.05, 2), cool=co, low=lo, hold=h, k=k)
                        for c, co, lo, h, k in itertools.product([0.70, 0.75, 0.80], [0, 6, 12], [0.25, 0.35, 0.45, 0.55], [1, 3, 6], [0.0, 0.5, 1.0])]


def job(a):
    name, ci, conf = a
    rows = []
    for inten in exp3.TARGET:
        for s in DEV:
            r = exp3.one(KIND, NH, inten, s, name, {name: conf})
            rows.append(dict(name=name, ci=ci, intensity=inten, seed=s, energy=r['energy_kwh'], mig=r['migrations'],
                             sla=r['sla_req_pct'], p95=r['p95_ms']))
    return rows


if __name__ == '__main__':
    ONLY = sys.argv[2].split(',') if len(sys.argv) > 2 else list(GRID)
    jobs = [(n, i, c) for n, g in GRID.items() if n in ONLY for i, c in enumerate(g)]
    with Pool(2) as p:
        rows = [r for rr in p.imap_unordered(job, jobs, chunksize=4) for r in rr]
    df = pd.DataFrame(rows)
    import os
    if len(ONLY) < len(GRID) and os.path.exists(f'tune_{KIND}.csv'):
        old = pd.read_csv(f'tune_{KIND}.csv'); df = pd.concat([old[~old.name.isin(ONLY)], df])
    df.to_csv(f'tune_{KIND}.csv', index=False)
    m = df.groupby(['name', 'ci', 'intensity']).mean(numeric_only=True).reset_index()
    best = {}; report = {}
    for name, g in m.groupby('name'):
        feas = g.groupby('ci').apply(lambda x: bool((x.sla <= 1.0).all() and (x.p95 <= 200).all()))
        obj = g.groupby('ci').apply(lambda x: float((x.energy + exp3.LAMBDA * x.mig).sum()))
        # if no configuration meets the constraints, take the one with the smallest worst-case SLA violation
        viol = g.groupby('ci').apply(lambda x: float(max(x.sla.max() - 1.0, 0) + max(x.p95.max() - 200, 0) / 100))
        cand = obj[feas[feas].index] if feas.any() else viol
        ci = int(cand.idxmin()); best[name] = GRID[name][ci]
        report[name] = dict(config=GRID[name][ci], objective=float(cand.min()), feasible=bool(feas.any()), n_configs=len(obj), n_feasible=int(feas.sum()))
    json.dump(report, open(f'tuned_{KIND}.json', 'w'), indent=1, default=float)
    for k, v in report.items(): print(k, v)
