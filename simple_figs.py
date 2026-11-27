import pandas as pd, numpy as np, json, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
T=json.load(open('out/tables.json')); G='#0f7b6c'; R='#c0392b'; Gy='#9aa5a8'
def bars(kind, fn, title):
    d=pd.read_csv(f'res_main_{kind}.csv'); d=d[d.tag=='main'].groupby('policy')[['energy_kwh','migrations','e_tot']].mean()
    d=d.loc[['FF-THR','THR-MMT','MAD-MMT','IQR-MMT','LR-MMT','LRR-MMT','GreenOps-SLA']]
    fig,ax=plt.subplots(1,3,figsize=(13,4.6))
    for a,(c,t,u) in zip(ax,[('energy_kwh','1) Electricity used','kWh (less = better)'),('migrations','2) VM moves (migrations)','count (less = better)'),('e_tot','3) Total cost (energy + move cost)','kWh-equivalent (less = better)')]):
        v=d[c]; col=[G if p=='GreenOps-SLA' else Gy for p in d.index]; col[int(np.argmin(v.values))]= '#e6a117' if d.index[int(np.argmin(v.values))]!='GreenOps-SLA' else G
        a.barh(d.index,v,color=col); a.invert_yaxis(); a.set_title(t,fontsize=12,fontweight='bold'); a.set_xlabel(u)
        for i,x in enumerate(v): a.text(x,i,f' {x:.1f}',va='center',fontsize=9)
        a.grid(axis='x',alpha=.3)
    fig.suptitle(title+'\nGreen = our policy, orange = best baseline, grey = others',fontsize=12); plt.tight_layout(); plt.savefig(fn,dpi=170); plt.close()
bars('synthetic','out/fig_simple3_synthetic.png','Synthetic workload (8 hosts, 30 seeds): who is best?')
bars('azure','out/fig_simple_azure_tradeoff.png','Azure workload (8 hosts, 30 seeds): who is best?')
# break-even simple
be=pd.DataFrame(T['breakeven_synthetic']); be=be[be.load=='medium']
fig,ax=plt.subplots(figsize=(8,4.6)); v=be.lambda_wh.values
ax.barh(be.baseline,v,xerr=[v-be.lo.values,be.hi.values-v],color=G,capsize=4); ax.invert_yaxis()
ax.axvspan(10,50,color='#e6a117',alpha=.2); ax.text(30,len(be)-0.55,'Real migration cost\n(roughly 10-50 Wh)',ha='center',fontsize=9)
ax.set_xlabel('Break-even: our policy wins if ONE migration costs MORE than this (Wh)'); ax.set_title('Synthetic, medium load: how costly must a migration be?\nSmaller bar = we win easily',fontweight='bold'); ax.grid(axis='x',alpha=.3)
plt.tight_layout(); plt.savefig('out/fig_simple5_breakeven_synthetic.png',dpi=170); plt.close()
a=pd.DataFrame(T['breakeven_azure']); a=a[a.load=='medium']
fig,ax=plt.subplots(figsize=(8,4.6)); ax.barh(a.baseline,a.dE,color=R); ax.invert_yaxis(); ax.axvline(0,color='k')
for i,(x,m) in enumerate(zip(a.dE,a.dM)): ax.text(x,i,f' +{x:.2f} kWh energy, {m:+.1f} moves',va='center',fontsize=9)
ax.set_xlabel('Extra electricity of our policy vs baseline (kWh, >0 = we use MORE)'); ax.set_title('Azure, medium load: our policy never wins on total cost\n(it uses more energy and moves are not fewer)',fontweight='bold'); ax.grid(axis='x',alpha=.3)
plt.tight_layout(); plt.savefig('out/fig_simple6_breakeven_azure.png',dpi=170)
print(a[['baseline','dE','dM']])
