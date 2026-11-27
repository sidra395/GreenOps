"""Overload-prediction quality: accuracy, precision, recall, F1, ROC-AUC (30 test seeds).
Task: at each 5-min step, will a host exceed 90% CPU at the NEXT step?  Static best-fit placement (cap 75%).
Predictors: Reactive (current load), Holt forecast (GreenOps-SLA estimator, k=0.5), Holt k=0 ."""
import numpy as np, json, sys
from sklearn.metrics import roc_curve, roc_auc_score, precision_recall_fscore_support, accuracy_score
import exp3
from sim3 import Cfg
KIND = sys.argv[1]; SEEDS = range(5000, 5030) if KIND == 'synthetic' else range(8000, 8030)
TRIG = 0.80; OVER = 0.90
def holt(dem, k):
    lvl = dem[:, 0].copy(); tr = np.zeros(len(dem)); sig = np.zeros(len(dem)); out = np.zeros_like(dem)
    out[:, 0] = dem[:, 0]
    for t in range(1, dem.shape[1]):
        prev = lvl + tr; sig = 0.3*np.abs(dem[:, t]-prev) + 0.7*sig
        nl = 0.5*dem[:, t] + 0.5*prev; tr = 0.3*(nl-lvl) + 0.7*tr; lvl = nl
        out[:, t] = np.maximum(dem[:, t], lvl + tr + k*sig)
    return out
Y = {}; S = {'Reactive': [], 'Holt (k=0)': [], 'GreenOps forecast': []}; y_all = []
for inten in exp3.TARGET:
    for seed in SEEDS:
        dem, req, mem = exp3.workload(KIND, 8, inten, seed); c = Cfg('greenops', nh=8)
        n, T = dem.shape; L = np.zeros(8); place = np.zeros(n, int)
        for v in np.argsort(-dem[:, 0]):
            f = [h for h in range(8) if L[h] + dem[v, 0] <= 0.75*c.cap[h]]
            h = max(f, key=lambda h: L[h]) if f else int(np.argmin(L)); place[v] = h; L[h] += dem[v, 0]
        P = np.eye(8)[place]
        true = (P.T @ dem) / 32.0
        ests = {'Reactive': dem, 'Holt (k=0)': holt(dem, 0.0), 'GreenOps forecast': holt(dem, 0.5)}
        y_all.append((true[:, 1:] > OVER).ravel())
        for k, e in ests.items(): S[k].append(((P.T @ e)/32.0)[:, :-1].ravel())
y = np.concatenate(y_all); res = {'n': int(len(y)), 'pos_rate': float(y.mean()), 'models': {}}
curves = {}
for k, v in S.items():
    s = np.concatenate(v); pred = s > TRIG
    p, r, f, _ = precision_recall_fscore_support(y, pred, average='binary', zero_division=0)
    fpr, tpr, _ = roc_curve(y, s)
    res['models'][k] = dict(accuracy=float(accuracy_score(y, pred)), precision=float(p), recall=float(r), f1=float(f), auc=float(roc_auc_score(y, s)))
    curves[k] = (fpr, tpr)
json.dump(res, open(f'clf_{KIND}.json', 'w'), indent=1); print(json.dumps(res, indent=1))
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
cols = {'Reactive': '#c0392b', 'Holt (k=0)': '#e6a117', 'GreenOps forecast': '#0f7b6c'}
for k, (fpr, tpr) in curves.items(): ax[0].plot(fpr, tpr, lw=2.5, color=cols[k], label=f"{k} (AUC={res['models'][k]['auc']:.3f})")
ax[0].plot([0, 1], [0, 1], 'k--', lw=1, label='Random guess'); ax[0].set_xlabel('False alarm rate (FPR)'); ax[0].set_ylabel('Overloads caught (TPR)')
ax[0].set_title('ROC curve: higher-left = better'); ax[0].legend(loc='lower right', fontsize=9); ax[0].grid(alpha=.3)
M = ['accuracy', 'precision', 'recall', 'f1']; x = np.arange(4); w = 0.26
for i, (k, d) in enumerate(res['models'].items()):
    b = ax[1].bar(x + (i-1)*w, [d[m] for m in M], w, color=cols[k], label=k)
    for xx, m in zip(x + (i-1)*w, M): ax[1].text(xx, d[m]+0.01, f'{d[m]:.2f}', ha='center', fontsize=8)
ax[1].set_xticks(x); ax[1].set_xticklabels(['Accuracy', 'Precision', 'Recall', 'F1']); ax[1].set_ylim(0, 1.12)
ax[1].set_title('Overload prediction scores (higher = better)'); ax[1].legend(fontsize=9, loc='lower right'); ax[1].grid(axis='y', alpha=.3)
plt.suptitle(f'{KIND.capitalize()} workload, 30 test seeds', fontsize=12); plt.tight_layout(); plt.savefig(f'out/fig_clf_{KIND}.png', dpi=170)
