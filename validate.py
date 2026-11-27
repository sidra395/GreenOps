"""Run our re-implementation (sim3, mode='cloudsim') on the CloudSim PlanetLab workloads, same VM order as CloudSim."""
import sys, os, numpy as np, time, json
from sim3 import Cfg, Beloglazov, run
WL='./cloudsim/src/cloudsim-3.0.3/examples/workload/planetlab'
MIPS=[2500,2000,1000,500]; RAM=[870,1740,1740,613]
def load(day):
    names=[l.strip() for l in open(f'./cloudsim/order_{day}.txt') if l.strip()]
    U=np.array([[float(x) for x in open(f'{WL}/{day}/{n}').read().split()][:288] for n in names])/100.0
    n=len(names); typ=np.arange(n)//int(np.ceil(n/4))
    req=np.array([MIPS[k] for k in typ],float); mem=np.array([RAM[k] for k in typ],float)
    return U*req[:,None], req, mem
if __name__=='__main__':
    day, kind, p = sys.argv[1], sys.argv[2], float(sys.argv[3])
    dem,req,mem=load(day); t0=time.time()
    r,_=run(Cfg('cloudsim',nh=800),Beloglazov(kind,p),dem,req,mem)
    r.update(day=day,kind=kind,secs=round(time.time()-t0,1)); print(json.dumps(r),flush=True)
