#!/usr/bin/env python3
"""Build every table (JSON) and figure for paper v3 from the raw CSV/JSON results."""
import json, re, os, glob, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import stats3 as S

plt.rcParams.update({'font.size': 13, 'axes.titlesize': 14, 'axes.labelsize': 13, 'legend.fontsize': 11,
                     'xtick.labelsize': 12, 'ytick.labelsize': 12, 'figure.dpi': 110, 'savefig.dpi': 220})
OUT = 'out'; os.makedirs(OUT, exist_ok=True)
T = {}
POL = ['FF-THR', 'THR-MMT', 'MAD-MMT', 'IQR-MMT', 'LR-MMT', 'LRR-MMT', 'GreenOps-SLA']
BASE = POL[:-1]; PROP = 'GreenOps-SLA'; LOADS = ['low', 'medium', 'high']
COL = {'FF-THR': '#7f7f7f', 'THR-MMT': '#1f77b4', 'MAD-MMT': '#17becf', 'IQR-MMT': '#9467bd', 'LR-MMT': '#ff7f0e',
       'LRR-MMT': '#bcbd22', 'GreenOps-SLA': '#2ca02c'}
MK = {'FF-THR': 's', 'THR-MMT': 'o', 'MAD-MMT': 'v', 'IQR-MMT': '^', 'LR-MMT': 'D', 'LRR-MMT': 'P', 'GreenOps-SLA': '*'}


# ---------------------------------------------------------------- 1. CloudSim validation
def cs_read(day, k):
    f = f'cloudsim/out/{day}_{k}.txt'
    if not os.path.exists(f): return None
    t = open(f, errors='ignore').read(); m = re.search(r'^Energy consumption: ([\d.]+)', t, re.M)
    if not m: return None
    g = lambda p: float(re.search(p, t, re.M)[1])
    return dict(energy=float(m[1]), migs=g(r'^Number of VM migrations: (\d+)'), slatah=g(r'^SLA time per active host: ([\d.]+)'),
                pdm=g(r'^SLA perf degradation due to migration: ([\d.]+)'))

ours = [json.loads(l) for l in open('val_ours.jsonl') if l.strip().startswith('{')]
rows = []
for o in ours:
    c = cs_read(o['day'], o['kind'])
    if c: rows.append(dict(day=o['day'], policy=o['kind'].upper() + '-MMT', cs_E=c['energy'], our_E=o['energy_kwh'], cs_M=c['migs'],
                           our_M=o['migrations'], cs_S=c['slatah'], our_S=o['slatah_pct']))
V = pd.DataFrame(rows); V['dE'] = 100 * (V.our_E / V.cs_E - 1); V['dM'] = 100 * (V.our_M / V.cs_M - 1); V['dS'] = V.our_S - V.cs_S
val = V.groupby('policy').agg(days=('day', 'count'), cs_E=('cs_E', 'mean'), our_E=('our_E', 'mean'), dE=('dE', 'mean'),
                              dEabs=('dE', lambda x: np.abs(x).max()), cs_M=('cs_M', 'mean'), our_M=('our_M', 'mean'), dM=('dM', 'mean'),
                              cs_S=('cs_S', 'mean'), our_S=('our_S', 'mean')).reindex(['THR-MMT', 'MAD-MMT', 'IQR-MMT', 'LR-MMT', 'LRR-MMT'])
T['validation'] = val.reset_index().round(3).to_dict('records')
T['validation_overall'] = dict(n=len(V), mae_E=float(np.abs(V.dE).mean()), max_E=float(np.abs(V.dE).max()), mean_dM=float(V.dM.mean()),
                               min_dM=float(V.dM.min()), max_dM=float(V.dM.max()), mean_dS=float(V.dS.mean()),
                               rank_same=int(sum(1 for d, g in V.groupby('day')
                                                 if list(g.sort_values('cs_E').policy) == list(g.sort_values('our_E').policy))),
                               rank_days=int(V.day.nunique()))
if os.path.exists('replay_results.json'):
    R = pd.DataFrame(json.load(open('replay_results.json')))
    R['dE'] = 100 * (R.our_energy / R.cs_energy - 1)
    T['replay'] = dict(n=len(R), mae_E=float(np.abs(R.dE).mean()), max_E=float(np.abs(R.dE).max()),
                       mig_equal=bool((R.cs_migs == R.our_migs).all()), dS=float((R.our_slatah - R.cs_slatah).mean()))
fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
for p, g in V.groupby('policy'):
    ax[0].scatter(g.cs_E, g.our_E, label=p, s=40); ax[1].scatter(g.cs_M / 1000, g.our_M / 1000, label=p, s=40)
for a, lab in zip(ax, ['Energy (kWh)', 'Migrations (thousands)']):
    lo, hi = a.get_xlim(); a.plot([lo, hi], [lo, hi], 'k--', lw=1); a.set_xlabel('CloudSim 3.0.3: ' + lab); a.set_ylabel('Our engine: ' + lab)
ax[0].legend(); ax[0].set_title('(a) Energy, 5 algorithms x 10 PlanetLab days'); ax[1].set_title('(b) Migrations')
fig.tight_layout(); fig.savefig(f'{OUT}/fig_validation.png'); plt.close(fig)

lat = json.load(open('latcheck.json'))
fig, ax = plt.subplots(figsize=(6.2, 4.2))
u = [x['u'] for x in lat]
ax.plot(u, [x['model_p95'] for x in lat], 'o-', label='analytic model p95'); ax.plot(u, [x['sim_p95'] for x in lat], 's--', label='request-level simulation p95')
ax.axhline(200, color='r', lw=1, ls=':'); ax.set_xlabel('host CPU utilisation'); ax.set_ylabel('p95 response time (ms)'); ax.legend()
fig.tight_layout(); fig.savefig(f'{OUT}/fig_latcheck.png'); plt.close(fig)
T['latcheck'] = lat

# ---------------------------------------------------------------- 2. tuning
for kind in ['synthetic', 'azure']:
    if os.path.exists(f'tuned_{kind}.json'): T[f'tuned_{kind}'] = json.load(open(f'tuned_{kind}.json'))


# ---------------------------------------------------------------- 3. main results
def load(sec):
    fs = sorted(glob.glob(f'res_{sec}_*.csv'))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else None

def ci(x):
    x = np.asarray(x, float); n = len(x)
    return x.mean(), (S.stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n) if n > 1 else 0)

M = load('main')
if M is not None:
    for kind in sorted(M.workload.unique(), reverse=True):
        D = M[M.workload == kind]; tab = []
        for inten in LOADS:
            for p in POL:
                g = D[(D.intensity == inten) & (D.policy == p)]
                row = dict(load=inten, policy=p, n=len(g))
                for m in ['energy_kwh', 'e_tot', 'sla_req_pct', 'p95_ms', 'migrations', 'mig_gb', 'avg_hosts']:
                    row[m], row[m + '_ci'] = ci(g[m])
                tab.append(row)
        T[f'main_{kind}'] = pd.DataFrame(tab).round(4).to_dict('records')
        # best baseline per load by mean E_tot
        best = {}
        for inten in LOADS:
            g = D[D.intensity == inten].groupby('policy').e_tot.mean()[BASE]; best[inten] = g.idxmin()
        T[f'best_{kind}'] = best
        # paired tests: proposed vs every baseline, every metric; Holm within (workload) family
        tests = []
        for inten in LOADS:
            P = D[(D.intensity == inten) & (D.policy == PROP)].sort_values('seed')
            for b in BASE:
                Bd = D[(D.intensity == inten) & (D.policy == b)].sort_values('seed')
                for m in ['energy_kwh', 'e_tot', 'migrations', 'sla_req_pct', 'p95_ms']:
                    r = S.paired(P[m].values, Bd[m].values); r.update(load=inten, baseline=b, metric=m); tests.append(r)
        Tt = pd.DataFrame(tests); Tt['p_holm'] = S.holm(Tt.p.values)
        T[f'tests_{kind}'] = Tt.round(5).to_dict('records'); Tt.to_csv(f'{OUT}/tests_{kind}.csv', index=False)
        # break-even vs best baseline and vs every baseline
        be = []
        for inten in LOADS:
            P = D[(D.intensity == inten) & (D.policy == PROP)].sort_values('seed')
            for b in BASE:
                Bd = D[(D.intensity == inten) & (D.policy == b)].sort_values('seed')
                r = S.breakeven(P.energy_kwh.values, Bd.energy_kwh.values, P.migrations.values, Bd.migrations.values)
                r.update(load=inten, baseline=b, dE=float((P.energy_kwh.values - Bd.energy_kwh.values).mean()),
                         dM=float((P.migrations.values - Bd.migrations.values).mean()), best=(b == best[inten])); be.append(r)
        T[f'breakeven_{kind}'] = pd.DataFrame(be).round(3).to_dict('records')
        # seeds: power + precision
        pw = []
        for inten in LOADS:
            P = D[(D.intensity == inten) & (D.policy == PROP)].sort_values('seed'); Bd = D[(D.intensity == inten) & (D.policy == best[inten])].sort_values('seed')
            d = P.energy_kwh.values - Bd.energy_kwh.values; sd = d.std(ddof=1); base = Bd.energy_kwh.mean()
            hw = {n: float(S.stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n) / base * 100) for n in (5, 10, 20, 30)}
            pw.append(dict(load=inten, sd_diff=sd, n_for_1pct=S.n_for_power(sd, 0.01 * base), n_for_2pct=S.n_for_power(sd, 0.02 * base),
                           halfwidth_pct=hw))
        T[f'power_{kind}'] = pw
        # trade-off figure
        fig, axs = plt.subplots(1, 3, figsize=(14, 4.3))
        for a, inten in zip(axs, LOADS):
            g = D[D.intensity == inten]
            for p in POL:
                q = g[g.policy == p]; (mx, hx), (my, hy) = ci(q.migrations), ci(q.energy_kwh)
                a.errorbar(mx, my, xerr=hx, yerr=hy, fmt=MK[p], color=COL[p], ms=11 if p == PROP else 8, capsize=3, label=p)
            a.set_title(f'{inten} load'); a.set_xlabel('migrations per day'); a.grid(alpha=.3)
        axs[0].set_ylabel('energy (kWh)'); axs[0].legend(loc='best', fontsize=10)
        fig.suptitle(f'{"Synthetic" if kind == "synthetic" else "Azure 2019"} workload, 8 hosts: energy vs migrations (mean, 95% CI, n=30)')
        fig.tight_layout(); fig.savefig(f'{OUT}/fig_tradeoff_{kind}.png'); plt.close(fig)
        # break-even curves vs best baseline
        fig, axs = plt.subplots(1, 3, figsize=(14, 4.0))
        lam = np.linspace(0, 0.1, 101)
        for a, inten in zip(axs, LOADS):
            P = D[(D.intensity == inten) & (D.policy == PROP)].sort_values('seed')
            for b in BASE:
                Bd = D[(D.intensity == inten) & (D.policy == b)].sort_values('seed')
                dE = (P.energy_kwh.values - Bd.energy_kwh.values).mean(); dM = (P.migrations.values - Bd.migrations.values).mean()
                a.plot(lam * 1000, dE + lam * dM, color=COL[b], lw=2.5 if b == best[inten] else 1.2, label=b)
            a.axhline(0, color='k', lw=.8); a.axvspan(10, 50, color='grey', alpha=.12)
            a.set_title(f'{inten} load'); a.set_xlabel('energy per migration (Wh)')
        axs[0].set_ylabel('E_tot difference, proposed - baseline (kWh)'); axs[0].legend(fontsize=9)
        fig.suptitle(f'{"Synthetic" if kind == "synthetic" else "Azure 2019"}: below 0 the proposed policy wins (shaded: 10-50 Wh range)')
        fig.tight_layout(); fig.savefig(f'{OUT}/fig_breakeven_{kind}.png'); plt.close(fig)

A = load('ablation')
if A is not None and M is not None:
    tab = []
    for kind in sorted(A.workload.unique(), reverse=True):
        for inten in LOADS:
            full = M[(M.workload == kind) & (M.intensity == inten) & (M.policy == PROP)].sort_values('seed')
            for v in ['GreenOps-SLA-noforecast', 'GreenOps-SLA-nocooldown']:
                g = A[(A.workload == kind) & (A.intensity == inten) & (A.policy == v)].sort_values('seed')
                row = dict(workload=kind, load=inten, variant=v)
                for m in ['energy_kwh', 'sla_req_pct', 'p95_ms', 'migrations']:
                    row[m] = g[m].mean(); row[m + '_full'] = full[m].mean(); row[m + '_p'] = S.paired(g[m].values, full[m].values)['p']
                tab.append(row)
    Ab = pd.DataFrame(tab); T['ablation'] = Ab.round(4).to_dict('records')

I = load('idle')
if I is not None:
    out = []
    for kind in sorted(I.workload.unique(), reverse=True):
        for inten in LOADS:
            D = I[(I.workload == kind) & (I.intensity == inten)]
            g = D.groupby('policy').e_tot.mean(); b = g[BASE].idxmin()
            P = D[D.policy == PROP].sort_values('seed'); Bd = D[D.policy == b].sort_values('seed')
            r = S.paired(P.e_tot.values, Bd.e_tot.values); out.append(dict(workload=kind, load=inten, best=b, diff=r['diff'], pct=r['pct'], p=r['p']))
    Id = pd.DataFrame(out); Id['p_holm'] = S.holm(Id.p.values); T['idle175'] = Id.round(4).to_dict('records')

SC = load('scale')
if SC is not None and M is not None:
    allr = pd.concat([M.assign(nh=8)[M.seed.isin(list(range(5000, 5010)) + list(range(8000, 8010)))], SC])
    out = []
    for kind in sorted(SC.workload.unique(), reverse=True):
        for nh in [8, 16, 32, 64]:
            for inten in LOADS:
                D = allr[(allr.workload == kind) & (allr.nh == nh) & (allr.intensity == inten)]
                g = D.groupby('policy').e_tot.mean(); b = g[BASE].idxmin()
                P = D[D.policy == PROP].sort_values('seed'); Bd = D[D.policy == b].sort_values('seed')
                re_ = S.paired(P.e_tot.values, Bd.e_tot.values); rm = S.paired(P.migrations.values, Bd.migrations.values)
                rE = S.paired(P.energy_kwh.values, Bd.energy_kwh.values); rp = S.paired(P.p95_ms.values, Bd.p95_ms.values)
                out.append(dict(workload=kind, nh=nh, load=inten, best=b, n_vms=float(D.n_vms.mean()), etot_pct=re_['pct'], etot_p=re_['p'],
                                e_pct=rE['pct'], e_p=rE['p'], mig_pct=rm['pct'], mig_p=rm['p'], p95_diff=rp['diff'], secs=float(D.secs.mean())))
    Sc = pd.DataFrame(out); Sc['etot_p_holm'] = S.holm(Sc.etot_p.values); T['scale'] = Sc.round(4).to_dict('records')
    WK = sorted(SC.workload.unique(), reverse=True)
    fig, axs = plt.subplots(1, len(WK), figsize=(6.5 * len(WK), 4.3), squeeze=False); axs = axs[0]
    for a, kind in zip(axs, WK):
        for inten, ls in zip(LOADS, ['-', '--', ':']):
            q = Sc[(Sc.workload == kind) & (Sc.load == inten)]
            a.plot(q.nh, q.etot_pct, 'o' + ls, color='#2ca02c', label=f'E_tot, {inten}')
            a.plot(q.nh, q.mig_pct, 's' + ls, color='#d62728', label=f'migrations, {inten}')
        a.axhline(0, color='k', lw=.8); a.set_xscale('log', base=2); a.set_xticks([8, 16, 32, 64]); a.set_xticklabels(['8', '16', '32', '64'])
        a.set_xlabel('hosts'); a.set_title('Synthetic' if kind == 'synthetic' else 'Azure 2019'); a.grid(alpha=.3)
    axs[0].set_ylabel('proposed vs best baseline (%)'); axs[-1].legend(fontsize=9, ncol=2)
    fig.tight_layout(); fig.savefig(f'{OUT}/fig_scale.png'); plt.close(fig)

# ---------------------------------------------------------------- 4. base-paper setting (PlanetLab, 800 hosts)
if os.path.exists('pl_sla.jsonl'):
    pl = [json.loads(l) for l in open('pl_sla.jsonl') if l.startswith('{')]
    P = pd.DataFrame(pl)
    out = [dict(policy='GreenOps-SLA (ours)', engine='our engine', E=P.energy_kwh.mean(), M=P.migrations.mean(), SLATAH=P.slatah_pct.mean(),
                PDM=P.pdm_pct.mean(), SLAV=P.slav.mean(), days=len(P))]
    O = pd.DataFrame(ours)
    for k in ['thr', 'mad', 'iqr', 'lr', 'lrr']:
        g = O[(O.kind == k) & O.day.isin(P.day)]
        out.append(dict(policy=k.upper() + '-MMT', engine='our engine', E=g.energy_kwh.mean(), M=g.migrations.mean(), SLATAH=g.slatah_pct.mean(),
                        PDM=g.pdm_pct.mean(), SLAV=g.slav.mean(), days=len(g)))
        c = [cs_read(d, k) for d in P.day]; c = [x for x in c if x]
        out.append(dict(policy=k.upper() + '-MMT', engine='CloudSim 3.0.3', E=np.mean([x['energy'] for x in c]), M=np.mean([x['migs'] for x in c]),
                        SLATAH=np.mean([x['slatah'] for x in c]), PDM=np.mean([x['pdm'] for x in c]),
                        SLAV=np.mean([x['slatah'] * x['pdm'] / 100 for x in c]), days=len(c)))
    T['planetlab'] = pd.DataFrame(out).round(4).to_dict('records')
    lr = O[(O.kind == 'lr') & O.day.isin(P.day)].set_index('day'); pp = P.set_index('day')
    T['planetlab_vs_lr'] = dict(E=S.paired(pp.energy_kwh.loc[lr.index].values, lr.energy_kwh.values),
                                M=S.paired(pp.migrations.loc[lr.index].values, lr.migrations.values),
                                SLATAH=S.paired(pp.slatah_pct.loc[lr.index].values, lr.slatah_pct.values))

json.dump(json.loads(json.dumps(T, default=lambda o: o.item() if hasattr(o, "item") else str(o)).replace("NaN", "null").replace("-Infinity","null").replace("Infinity","null")), open(f"{OUT}/tables.json", "w"), indent=1)
print('tables:', list(T))
