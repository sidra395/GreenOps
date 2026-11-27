"""Evaluate only the configurations appended to a grid and re-select (same objective as tune3.py)."""
import sys, json, pandas as pd, numpy as np
from multiprocessing import Pool
sys.argv=[sys.argv[0], sys.argv[1]] + sys.argv[2:]
import tune3, exp3
KIND=sys.argv[1]; names=sys.argv[2].split(',')
old=pd.read_csv(f'tune_{KIND}.csv')
jobs=[(n,i,c) for n in names for i,c in enumerate(tune3.GRID[n]) if not ((old.name==n)&(old.ci==i)).any()]
print('new configs',len(jobs),flush=True)
with Pool(2) as p: rows=[r for rr in p.imap_unordered(tune3.job,jobs) for r in rr]
df=pd.concat([old,pd.DataFrame(rows)]); df.to_csv(f'tune_{KIND}.csv',index=False)
m=df.groupby(['name','ci','intensity']).mean(numeric_only=True).reset_index(); report={}
for name,g in m.groupby('name'):
    feas=g.groupby('ci').apply(lambda x: bool((x.sla<=1.0).all() and (x.p95<=200).all()))
    obj=g.groupby('ci').apply(lambda x: float((x.energy+exp3.LAMBDA*x.mig).sum()))
    viol=g.groupby('ci').apply(lambda x: float(max(x.sla.max()-1.0,0)+max(x.p95.max()-200,0)/100))
    cand=obj[feas[feas].index] if feas.any() else viol
    ci=int(cand.idxmin()); report[name]=dict(config=tune3.GRID[name][ci],objective=float(obj[ci]),feasible=bool(feas.any()),n_configs=len(obj),n_feasible=int(feas.sum()))
json.dump(report,open(f'tuned_{KIND}.json','w'),indent=1,default=float)
for k,v in report.items(): print(k,v)
