"""Replay CloudSim's own placement and migration decisions through our engine's accounting (mode='cloudsim').
If energy / SLATAH / PDM match, the measurement model (power, energy integration, SLA metrics, migration
counting) is validated independently of the policy logic."""
import re, sys, json, numpy as np
from collections import defaultdict
import validate
from sim3 import Cfg, run

class Replay:
    def __init__(s, alloc, migs, name): s.alloc, s.migs, s.name = alloc, migs, name
    def init(s, sim, obs):
        for v, h in s.alloc.items(): sim.place[v] = h
        sim.on[:] = True
    def step(s, sim, t, obs):
        for v, src, dst in s.migs.get(t, []):
            sim.migrate(v, dst, t)

def parse(path):
    alloc = {}; migs = defaultdict(list); seen = set(); cs = {}
    for line in open(path):
        m = re.match(r'0\.00: VM #(\d+) has been allocated to the host #(\d+)', line)
        if m: alloc[int(m[1])] = int(m[2]); continue
        m = re.match(r'([\d.]+): Migration of VM #(\d+) from Host #(\d+) to Host #(\d+)', line)
        if m:
            key = (m[1], m[2], m[3], m[4])
            if key in seen: continue
            seen.add(key); migs[int(round(float(m[1]) / 300))].append((int(m[2]), int(m[3]), int(m[4]))); continue
        for k, pat in [('energy', r'Energy consumption: ([\d.]+)'), ('migrations', r'Number of VM migrations: (\d+)'),
                       ('slatah', r'SLA time per active host: ([\d.]+)'), ('pdm', r'SLA perf degradation due to migration: ([\d.]+)')]:
            m = re.match(pat, line)
            if m: cs[k] = float(m[1])
    return alloc, migs, cs

if __name__ == '__main__':
    out = []
    for path in sys.argv[1:]:
        day, kind = path.split('/')[-1][:-4].split('_')
        alloc, migs, cs = parse(path)
        if 'energy' not in cs: continue
        dem, req, mem = validate.load(day)
        r, _ = run(Cfg('cloudsim', nh=800), Replay(alloc, migs, kind), dem, req, mem)
        out.append(dict(day=day, policy=kind, cs_energy=cs['energy'], our_energy=r['energy_kwh'],
                        cs_migs=cs['migrations'], our_migs=r['migrations'], cs_slatah=cs['slatah'], our_slatah=r['slatah_pct'],
                        cs_pdm=cs['pdm'], our_pdm=r['pdm_pct']))
        print(json.dumps(out[-1]), flush=True)
    json.dump(out, open('replay_results.json', 'w'), indent=1)
