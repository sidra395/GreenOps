"""Run the proposed policy in the base paper's own CloudSim-equivalent setting (800 hosts, PlanetLab day)."""
import sys, json, time, validate
from sim3 import Cfg, SLAAware, run
day = sys.argv[1]; conf = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
dem, req, mem = validate.load(day); t0 = time.time()
r, _ = run(Cfg('cloudsim', nh=800), SLAAware(name='GreenOps-SLA', **conf), dem, req, mem)
r.update(day=day, kind='greenops-sla', conf=conf, secs=round(time.time() - t0, 1)); print(json.dumps(r), flush=True)
