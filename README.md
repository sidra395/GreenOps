# GreenOps v3 — validated, tail-latency-aware evaluation of SLA-aware VM consolidation

Code, configurations and results for the paper
*"GreenOps: A Validated, Tail-Latency-Aware Re-evaluation of SLA-Aware VM Consolidation Against the Beloglazov-Buyya Algorithms"*
(Sidra Mubeen; supervisor: Shafaan Khaliq Bhatti; University of Sargodha).

Base paper: A. Beloglazov and R. Buyya, *Concurrency and Computation: Practice and Experience* 24(13), 2012, doi:10.1002/cpe.1867.

## What is here

| Path | Content |
|---|---|
| `sim3.py` | Discrete-time simulator. `mode='greenops'` = study setting; `mode='cloudsim'` = CloudSim 3.0.3 PlanetLab setting used for validation. Policies: THR/MAD/IQR/LR/LRR + MMT + PABFD (base paper), FF-THR, GreenOps-SLA. |
| `exp3.py` | Workload generators (synthetic, Azure 2019) and one-run helper. |
| `tune3.py` | Tuning of every policy on development seeds with one objective. |
| `run3.py` | Final runs on held-out test seeds (main, ablation, idle-power, scale 16/32/64). |
| `stats3.py` | Wilcoxon, Holm correction, rank-biserial r, Cohen's d_z, bootstrap CIs, break-even CI, power. |
| `analyze3.py` | Builds all tables (`out/tables.json`) and figures (`out/*.png`). |
| `validate.py`, `replay.py`, `Run.java`, `Ls.java`, `batch.sh`, `replay_batch.sh`, `2011*_*.txt` | CloudSim 3.0.3 cross-validation (re-implementation and replay). |
| `latcheck.py` | Analytic latency model vs request-level M/M/1 simulation. |
| `extract_long.py`, `azure_7day_pool.py` | Build the Azure VM pool from the public dataset. |
| `tuned_*.json` | Frozen tuned configurations. |
| `res_*.csv`, `tests_*.csv`, `tune_*.csv`, `*.json`, `*.jsonl` | Raw per-run results, statistical tests, tuning logs and CloudSim summaries. |
| `fig_*.png` | All figures of the paper. |

## Reproduce

```bash
pip install -r requirements.txt
# 1. Azure pool (needs ~6 GB download): see "Data" below -> pool1d.npz
# 2. tuning (about 1 h on 2 cores)
python3 tune3.py synthetic && python3 tune3.py azure
# 3. final runs
for s in main ablation idle scale; do python3 run3.py $s; done
# 4. CloudSim validation (needs Java 11+)
./batch.sh && ./replay_batch.sh
./validate_all.sh && python3 replay.py 2011*_*.txt
python3 planetlab_sla.py 20110303      # proposed policy in the base-paper setting
# 5. tables and figures
python3 latcheck.py && python3 analyze3.py
```

## Data
* **Azure Public Dataset V2 (2019)** — https://github.com/Azure/AzurePublicDataset (cite Cortez et al., SOSP 2017). Files are not redistributed here (size). `python3 -I extract_long.py 1` builds `pool1d.npz` from `vm_cpu_readings-file-1..7-of-195.csv.gz` and `vmtable.csv.gz`.
* **PlanetLab traces** ship with CloudSim 3.0.3 (`examples/workload/planetlab`).
* **CloudSim 3.0.3** — https://github.com/Cloudslab/cloudsim/releases (the commons-math3 classes it needs are provided as small stand-ins as the small stand-in `*.java` files in this folder because Maven Central was not reachable; only the stand-ins for DescriptiveStatistics percentile, SimpleRegression and matrix transpose are used by the policies run here).

## Notes
* p95 and the request SLA share are **model-estimated** (M/M/1 approximation), not measured application latency.
* All seeds are fixed; runs are deterministic.

## Status of this version
Done: CloudSim validation (10 days x 5 algorithms), tuning, 8-host runs (synthetic and Azure, 30 seeds), ablation, idle-power sensitivity, 16/32/64-host runs (10 seeds, both workloads), seven-day Azure runs (`run_long.py`, 10 seeds, 8 hosts), PlanetLab base-paper setting, overload-prediction metrics (`clf_eval.py`).
Not done (future work): a physical testbed, and Azure traces longer than seven days.

## Layout and running the scripts
All files sit in one folder (the repository root): code (`*.py`, `*.sh`), frozen configurations (`tuned_*.json`), raw results (`res_*.csv`, `tests_*.csv`, `tune_*.csv`, `*.json`, `*.jsonl`), figures (`fig_*.png`), the CloudSim helpers (`Run.java`, `Ls.java`, `batch.sh`, `replay_batch.sh`, the commons-math3 stand-ins `*.java`) and the CloudSim decision logs (`2011*_*.txt`). The scripts expect this flat layout:
```
pip install -r requirements.txt
mkdir -p out
python3 analyze3.py          # rebuilds out/tables.json and out/*.png from the raw results
```
## Seven-day Azure (run_long.py)
`python3 -I azure_7day_pool.py` builds `pool7d.npz` (about 50 files, ~45 min), then `python3 run_long.py` writes `res_long_azure7d.csv`. The pool keeps VMs that report in at least 90% of the 2,016 steps and fills gaps by carrying values forward.
