#!/usr/bin/env python3
"""Final (test-seed) runs with frozen tuned configs. Usage: python3 run3.py main|ablation|scale|idle|long
Test seeds are fresh: synthetic 5000-5029, Azure 8000-8029 (never used in tuning)."""
import sys, json, pandas as pd
from multiprocessing import Pool
import exp3

POL = ['FF-THR', 'THR-MMT', 'MAD-MMT', 'IQR-MMT', 'LR-MMT', 'LRR-MMT', 'GreenOps-SLA']
SEEDS = {'synthetic': list(range(5000, 5030)), 'azure': list(range(8000, 8030))}


def conf_for(kind):
    t = json.load(open(f'tuned_{kind}.json'))
    c = {k: v['config'] for k, v in t.items()}
    s = dict(c['GreenOps-SLA'])
    c['GreenOps-SLA-noforecast'] = dict(s, forecast=False)
    c['GreenOps-SLA-nocooldown'] = dict(s, cool=0)
    return c


def job(a):
    kind, nh, inten, seed, name, cfg_kw, tag = a
    r = exp3.one(kind, nh, inten, seed, name, conf_for(kind), cfg_kw)
    r['tag'] = tag
    return r


def tasks(section, kinds):
    T = []
    for kind in kinds:
        for inten in exp3.TARGET:
            if section == 'main':
                T += [(kind, 8, inten, s, p, None, 'main') for p in POL for s in SEEDS[kind]]
            elif section == 'ablation':
                T += [(kind, 8, inten, s, p, None, 'ablation') for p in ['GreenOps-SLA-noforecast', 'GreenOps-SLA-nocooldown'] for s in SEEDS[kind]]
            elif section == 'idle':
                T += [(kind, 8, inten, s, p, {'p_idle': 175.0}, 'idle175') for p in POL for s in SEEDS[kind]]
            elif section == 'scale':
                T += [(kind, nh, inten, s, p, None, f'scale{nh}') for nh in (16, 32, 64) for p in POL for s in SEEDS[kind][:int(__import__('os').environ.get('SEEDN','10'))]]
    return T


if __name__ == '__main__':
    sec = sys.argv[1]; kinds = sys.argv[2].split(',') if len(sys.argv) > 2 else ['synthetic', 'azure']
    T = tasks(sec, kinds)
    T.sort(key=lambda a: -a[1])                     # big clusters first for load balance
    with Pool(2) as p:
        rows = list(p.imap_unordered(job, T, chunksize=2))
    pd.DataFrame(rows).to_csv(f'res_{sec}_{"_".join(kinds)}.csv', index=False)
    print(sec, len(rows), 'runs')
