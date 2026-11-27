"""Stream Azure V2 CPU files (in time order) and build a 7-day (2016 x 5 min) matrix for VMs alive at t=0.
Files already on disk are read; missing ones are downloaded, parsed and deleted."""
import sys, os, subprocess, numpy as np, pandas as pd, time
DAYS=int(sys.argv[1]) if len(sys.argv)>1 else 7
STEPS=288*DAYS; TMAX=(STEPS-1)*300
AZ='azure'; TMP='tmp'; os.makedirs(TMP,exist_ok=True)
URL='https://azurecloudpublicdataset2.blob.core.windows.net/azurepublicdatasetv2/trace_data/vm_cpu_readings/vm_cpu_readings-file-{}-of-195.csv.gz'
idx=None; M=None; done=False
for i in range(1,196):
    p=f'{AZ}/cpu{i}.csv.gz'; tmp=False
    if not os.path.exists(p):
        p=f'{TMP}/cpu{i}.csv.gz'; tmp=True
        for a in range(3):
            r=subprocess.run(['curl','-sS','--fail','-o',p,URL.format(i)])
            if r.returncode==0: break
            time.sleep(5)
        else: sys.exit('download failed '+str(i))
    it=pd.read_csv(p,header=None,usecols=[0,1,4],names=['ts','vm','avg'],chunksize=4_000_000,dtype={'ts':np.int64,'vm':str,'avg':np.float32})
    for ch in it:
        if idx is None:
            idx=pd.Index(ch.loc[ch.ts==0,'vm'].unique()); M=np.full((len(idx),STEPS),np.nan,np.float32)
        sub=ch[ch.ts<=TMAX]
        if len(sub)<len(ch): done=True
        pos=idx.get_indexer(sub.vm.values); ok=pos>=0
        M[pos[ok],(sub.ts.values[ok]//300).astype(int)]=sub.avg.values[ok]
        if done: break
    if tmp: os.remove(p)
    print('file',i,'max ts h',float(ch.ts.max())/3600,flush=True)
    if done: break
full=~np.isnan(M).any(1); print('VMs alive full period',int(full.sum()),flush=True)
vmt=pd.read_csv(f'{AZ}/vmtable.csv.gz',header=None,usecols=[0,8,9,10],names=['vm','cat','cores','mem'],dtype=str).drop_duplicates('vm').set_index('vm')
ids=idx[full]; Mf=M[full]; t=vmt.reindex(ids)
cores=pd.to_numeric(t.cores,errors='coerce').values; mem=pd.to_numeric(t.mem,errors='coerce').values
keep=(~np.isnan(cores))&(cores<=8)&(cores>=1)&(~np.isnan(mem))
np.savez_compressed(f'pool{DAYS}d.npz',cpu_pct=Mf[keep],cores=cores[keep].astype(np.float32),mem=mem[keep].astype(np.float32))
print('final pool',int(keep.sum()),'mem dist',dict(zip(*np.unique(mem[keep],return_counts=True))),flush=True)
