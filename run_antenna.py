"""Supplementary comparison with the seeding step of ANTENNA (Hashemi,
Amiri & Naderi, Applied Soft Computing 193, 114838, 2026).

The method is deterministic, so one result per dataset is produced. The
Lloyd phase, the single-thread setting, the warm-up run and the timing
rule (median of 5 repetitions) are those of run_experiments.py.

Output: results/antenna_results.csv (one row per dataset; status is
"ok" or "no seeds" when the procedure does not yield k centres).

The script also applies the complete published procedure, that is, the
feature-selection step followed by seeding and K-means on the retained
features, and records for each dataset how many features are retained
and, where seeds are obtained, the ARI of the partition:
results/antenna_full_procedure.csv

Usage:  python run_antenna.py
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import warnings

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

import algorithms as alg
from datasets import load_all
from run_experiments import N_TIMING_REPS, RESULTS, lloyd, quality

warnings.filterwarnings("ignore")

rows = []
for name, (X_raw, y, k) in load_all().items():
    X = StandardScaler().fit_transform(X_raw)
    lloyd(X, X[:k].copy())                           # untimed warm-up
    try:
        init_ts, lloyd_ts = [], []
        for _ in range(N_TIMING_REPS):
            centers, init_t = alg.antenna_seeding_init(X, k)
            km, labels, lloyd_t = lloyd(X, centers)
            init_ts.append(init_t)
            lloyd_ts.append(lloyd_t)
        rows.append({
            "dataset": name, "method": "ANTENNA-S", "seed": -1,
            "status": "ok",
            "distinct_seeds": len(np.unique(centers.round(10), axis=0)),
            "init_t": float(np.median(init_ts)),
            "lloyd_t": float(np.median(lloyd_ts)),
            "total_t": float(np.median(np.add(init_ts, lloyd_ts))),
            **quality(X, y, km, labels)})
    except ValueError:
        rows.append({"dataset": name, "method": "ANTENNA-S", "seed": -1,
                     "status": "no seeds"})
    print(name, rows[-1]["status"], flush=True)
pd.DataFrame(rows).to_csv(os.path.join(RESULTS, "antenna_results.csv"),
                          index=False)
print("saved results/antenna_results.csv")

# complete published procedure (with feature selection)
full = []
for name, (X_raw, y, k) in load_all().items():
    X = StandardScaler().fit_transform(X_raw)
    keep, db = alg.antenna_feature_selection(X, k)
    row = {"dataset": name, "features": X.shape[1],
           "retained": len(keep), "min_db": float(db.min())}
    if len(keep) == 0:
        row["status"] = "no feature retained"
    else:
        try:
            centers, _ = alg.antenna_seeding_init(X[:, keep], k)
            km, labels, _ = lloyd(X[:, keep], centers)
            row.update(status="ok", **{
                m: v for m, v in quality(X[:, keep], y, km, labels).items()
                if m in ("ARI", "NMI", "IT")})
        except ValueError:
            row["status"] = "no seeds"
    full.append(row)
pd.DataFrame(full).to_csv(
    os.path.join(RESULTS, "antenna_full_procedure.csv"), index=False)
print("saved results/antenna_full_procedure.csv")
