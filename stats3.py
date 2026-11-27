"""Statistics for GreenOps v3: paired differences, Wilcoxon + Holm, effect sizes, bootstrap CIs, break-even CI,
power / precision justification of the number of seeds."""
import numpy as np
from scipy import stats

RNG = np.random.default_rng(12345)
B = 5000


def paired(a, b):
    """a, b: arrays over the same seeds. Difference d = a - b."""
    a, b = np.asarray(a, float), np.asarray(b, float); d = a - b; n = len(d)
    m = d.mean(); sd = d.std(ddof=1) if n > 1 else 0.0
    h = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n) if n > 1 else np.nan
    if np.allclose(d, 0):
        p = 1.0; rbc = 0.0
    else:
        p = stats.wilcoxon(a, b, zero_method='wilcox', alternative='two-sided').pvalue
        nz = d[d != 0]; r = stats.rankdata(np.abs(nz))
        rbc = (r[nz > 0].sum() - r[nz < 0].sum()) / r.sum()          # matched-pairs rank-biserial correlation
    dz = m / sd if sd > 0 else (0.0 if m == 0 else np.inf)            # Cohen's d_z
    idx = RNG.integers(0, n, (B, n)); bm = d[idx].mean(1)
    return dict(n=n, mean_a=a.mean(), mean_b=b.mean(), diff=m, ci_lo=m - h, ci_hi=m + h,
                boot_lo=np.percentile(bm, 2.5), boot_hi=np.percentile(bm, 97.5), p=p, rbc=rbc, dz=dz,
                n_lower=int((d < 0).sum()), n_higher=int((d > 0).sum()), pct=100 * m / b.mean() if b.mean() else np.nan)


def holm(pvals):
    p = np.asarray(pvals, float); n = len(p); order = np.argsort(p); adj = np.empty(n); run = 0.0
    for k, i in enumerate(order):
        run = max(run, (n - k) * p[i]); adj[i] = min(1.0, run)
    return adj


def breakeven(Ea, Eb, Ma, Mb):
    """Energy per migration (Wh) at which policy a (fewer migrations) ties b on E + lambda*M:
       lambda* = (Ea - Eb) / (Mb - Ma). Paired bootstrap percentile CI over seeds."""
    Ea, Eb, Ma, Mb = map(lambda x: np.asarray(x, float), (Ea, Eb, Ma, Mb)); n = len(Ea)
    def lam(i):
        dm = (Mb[i] - Ma[i]).mean(); de = (Ea[i] - Eb[i]).mean()
        return np.nan if dm <= 0 else 1000 * de / dm
    est = lam(np.arange(n))
    bs = np.array([lam(RNG.integers(0, n, n)) for _ in range(B)])
    ok = np.isfinite(bs)
    lo, hi = (np.percentile(bs[ok], 2.5), np.percentile(bs[ok], 97.5)) if ok.mean() > 0.95 else (np.nan, np.nan)
    return dict(lambda_wh=est, lo=lo, hi=hi, share_defined=ok.mean())


def n_for_power(sd_diff, delta, power=0.8, alpha=0.05):
    """Seeds needed for a paired test to detect a mean difference delta (normal approximation, then t-corrected)."""
    if sd_diff <= 0: return 2
    n = 2
    while n < 10000:
        df = n - 1; t_a = stats.t.ppf(1 - alpha / 2, df)
        ncp = delta / (sd_diff / np.sqrt(n))
        pw = 1 - stats.nct.cdf(t_a, df, ncp) + stats.nct.cdf(-t_a, df, ncp)
        if pw >= power: return n
        n += 1
    return n
