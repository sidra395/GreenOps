"""7-day Azure runs: frozen 1-day tuned configs, 8 hosts, 10 paired seeds (8000-8009)."""
import pandas as pd, exp3, run3
from multiprocessing import Pool
import numpy as np
_Z = {}
def gen7(nh, inten, seed):
    if not _Z:
        z = np.load('pool7d.npz'); cpu = z['cpu_pct']; _Z.update(cpu=cpu, cores=z['cores'].astype(np.float64), mem=z['mem'], m=np.concatenate([cpu[i:i+20000].astype(np.float32).mean(1) for i in range(0, len(cpu), 20000)]).astype(np.float64))
    cpu, cores, mem, m = _Z['cpu'], _Z['cores'], _Z['mem'], _Z['m']
    perm = np.random.default_rng(seed).permutation(len(cpu))
    cum = np.cumsum(m[perm] / 100.0 * cores[perm]); n = int(np.searchsorted(cum, exp3.TARGET[inten] * nh * 32.0)) + 1
    sel = perm[:n]
    return cpu[sel].astype(float) / 100.0 * cores[sel][:, None], cores[sel].astype(float), mem[sel].astype(float)
def job(a):
    inten, seed, p = a
    dem, req, mem = gen7(8, inten, seed)
    from sim3 import Cfg, run
    cfg = Cfg('greenops', nh=8); r, _ = run(cfg, exp3.make(p, run3.conf_for('azure')), dem, req, mem)
    r.update(workload='azure7d', nh=8, intensity=inten, seed=seed, n_vms=len(dem)); r['e_tot'] = r['energy_kwh'] + exp3.LAMBDA * r['migrations']; return r
if __name__ == '__main__':
    T = [(i, s, p) for i in exp3.TARGET for s in range(8000, 8010) for p in run3.POL]
    with Pool(2) as pl: rows = list(pl.imap_unordered(job, T))
    pd.DataFrame(rows).to_csv('res_long_azure7d.csv', index=False); print(len(rows))
