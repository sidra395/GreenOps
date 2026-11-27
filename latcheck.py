"""Check the analytic latency model against a request-level simulation of the same M/M/1 queue
(Poisson arrivals, exponential service, FCFS; Lindley recursion). Both are models, not measured latency."""
import numpy as np, json
S = 10.0; rng = np.random.default_rng(7); out = []
for u in [0.3, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95]:
    n = 400000; lam = u / S
    a = rng.exponential(1 / lam, n); s = rng.exponential(S, n)
    w = np.zeros(n)
    for i in range(1, n): w[i] = max(0.0, w[i - 1] + s[i - 1] - a[i])
    r = (w + s)[n // 10:]
    mean = S / (1 - u)
    out.append(dict(u=u, sim_p95=float(np.percentile(r, 95)), model_p95=float(mean * np.log(20)),
                    sim_viol=float(np.mean(r > 200) * 100), model_viol=float(np.exp(-200 / mean) * 100)))
    print(out[-1])
json.dump(out, open('latcheck.json', 'w'), indent=1)
