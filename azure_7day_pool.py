# GreenOps v3 - build a 7-day Azure 2019 VM pool in Google Colab (one cell). Output: pool7d.npz (upload it back).
# Streams the public Azure V2 CPU files one at a time (download -> read -> delete), so it needs little disk.
import os, subprocess, numpy as np, pandas as pd
DAYS = 7; STEPS = 288 * DAYS; TMAX = (STEPS - 1) * 300
BASE = 'https://github.com/Azure/AzurePublicDataset/releases/download/dataset-v2'
if os.path.exists('vmtable.csv.gz'): os.remove('vmtable.csv.gz')
subprocess.run(['wget', '-q', '-O', 'vmtable.csv.gz', f'{BASE}/trace_data_vmtable_vmtable.csv.gz'], check=True)
assert os.path.getsize('vmtable.csv.gz') > 1e8, 'vmtable download failed'
idx = None; M = None; done = False
for i in range(1, 196):
    f = f'cpu{i}.csv.gz'
    subprocess.run(['wget', '-q', '-O', f, f'{BASE}/trace_data_vm_cpu_readings_vm_cpu_readings-file-{i}-of-195.csv.gz'], check=True)
    for ch in pd.read_csv(f, header=None, usecols=[0, 1, 4], names=['ts', 'vm', 'avg'], chunksize=4_000_000,
                          dtype={'ts': np.int64, 'vm': str, 'avg': np.float32}):
        if idx is None:
            idx = pd.Index(ch.loc[ch.ts == 0, 'vm'].unique()); M = np.full((len(idx), STEPS), np.nan, np.float32)
        sub = ch[ch.ts <= TMAX]
        if len(sub) < len(ch): done = True
        pos = idx.get_indexer(sub.vm.values); ok = pos >= 0
        M[pos[ok], (sub.ts.values[ok] // 300).astype(int)] = sub.avg.values[ok]
        if done: break
    os.remove(f); print('file', i, 'done', flush=True)
    if done: break
cov = (~np.isnan(M)).mean(1); print('coverage quantiles', np.quantile(cov, [.1, .5, .9, .99]), 'VMs at t0:', len(cov), flush=True)
full = cov >= 0.90                                   # VMs reporting in >=90% of the 7 days; gaps are filled below
M = M[full]; idx = idx[full]
for j in range(1, M.shape[1]):                       # forward-fill gaps
    m = np.isnan(M[:, j]); M[m, j] = M[m, j - 1]
for j in range(M.shape[1] - 2, -1, -1):              # back-fill leading gaps
    m = np.isnan(M[:, j]); M[m, j] = M[m, j + 1]
M = np.nan_to_num(M, nan=0.0); full = np.ones(len(M), bool)
vmt = pd.read_csv('vmtable.csv.gz', header=None, usecols=[0, 9, 10], names=['vm', 'cores', 'mem'], dtype=str).drop_duplicates('vm').set_index('vm')
t = vmt.reindex(idx[full]); cores = pd.to_numeric(t.cores, errors='coerce').values; mem = pd.to_numeric(t.mem, errors='coerce').values
keep = (~np.isnan(cores)) & (cores >= 1) & (cores <= 8) & (~np.isnan(mem))
np.savez_compressed('pool7d.npz', cpu_pct=M[keep].astype(np.float16), cores=cores[keep].astype(np.float32), mem=mem[keep].astype(np.float32))
print('VMs in pool:', int(keep.sum()), ' size MB:', os.path.getsize('pool7d.npz') / 1e6)

