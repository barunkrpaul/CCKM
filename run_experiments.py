"""Main benchmark study: eight initialisation methods plus the CCKM-noQ
ablation variant on sixteen datasets.

Protocol
--------
* Every method works on the z-score standardised input feature space.
  No dimensionality reduction is applied by the evaluation pipeline; the
  ECKM baseline applies its own PCA-to-2D step internally, as published.
* Stochastic methods (Random, k-means++, k-means||, Global k-means++):
  30 independent runs with seeds 0..29.
* Deterministic methods (MaxMin, Fast Global k-means, ECKM, CCKM-noQ,
  CCKM): one result; initialisation and Lloyd phase are each timed over
  5 repetitions and the medians are stored.
* The Lloyd phase is the same for every method: scikit-learn KMeans with
  init=<centres>, n_init=1, algorithm='lloyd', tol=1e-4, max_iter=300.
* Timing: all numerical libraries are restricted to one thread, and one
  untimed warm-up fit is executed per dataset, so that thread-pool start-up
  and scheduling effects do not enter the measurements.
* Output: results/raw_results.csv (one row per run) and
  results/environment.json (hardware and package versions).

Usage:  python run_experiments.py
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import json
import platform
import time
import warnings

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.cluster import KMeans
from sklearn.metrics import (adjusted_mutual_info_score, adjusted_rand_score,
                             calinski_harabasz_score, davies_bouldin_score,
                             homogeneity_completeness_v_measure,
                             normalized_mutual_info_score, silhouette_score)
from sklearn.preprocessing import StandardScaler

import algorithms as alg
from datasets import load_all

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")

STOCHASTIC = {
    "Random":   lambda X, k, rng: alg.random_init(X, k, rng),
    "KMeans++": lambda X, k, rng: alg.kmeanspp_init(X, k, rng),
    "KMeans||": lambda X, k, rng: alg.kmeans_parallel_init(X, k, rng),
    "GKM++":    lambda X, k, rng: alg.global_kmeanspp_init(X, k, rng),
}
DETERMINISTIC = {
    "MaxMin":   lambda X, k: alg.maxmin_init(X, k),
    "FastGKM":  lambda X, k: alg.fast_global_kmeans_init(X, k),
    "ECKM":     lambda X, k: alg.eckm_init(X, k),
    "CCKM-noQ": lambda X, k: alg.cckm_init(X, k, quadrant_selection=False),
    "CCKM":     lambda X, k: alg.cckm_init(X, k, quadrant_selection=True),
}
N_RUNS = 30        # seeds for stochastic methods
N_TIMING_REPS = 5  # timing repetitions for deterministic methods


def lloyd(X, centers):
    """Common Lloyd phase. Returns (fitted model, labels, seconds)."""
    t0 = time.perf_counter()
    km = KMeans(n_clusters=len(centers), init=centers, n_init=1,
                max_iter=300, tol=1e-4, algorithm="lloyd")
    labels = km.fit_predict(X)
    return km, labels, time.perf_counter() - t0


def quality(X, y, km, labels):
    res = {"IT": km.n_iter_, "WCSS": km.inertia_,
           "n_clusters_found": len(set(labels.tolist()))}
    if res["n_clusters_found"] > 1:
        res["SH"] = silhouette_score(X, labels)
        res["DB"] = davies_bouldin_score(X, labels)
        res["CH"] = calinski_harabasz_score(X, labels)
    else:
        res["SH"] = res["DB"] = res["CH"] = np.nan
    res["ARI"] = adjusted_rand_score(y, labels)
    res["NMI"] = normalized_mutual_info_score(y, labels)
    res["AMI"] = adjusted_mutual_info_score(y, labels)
    h, c, v = homogeneity_completeness_v_measure(y, labels)
    res["HM"], res["CM"], res["VM"] = h, c, v
    return res


def cpu_model():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def environment():
    mem_gb = None
    try:
        mem_gb = round(os.sysconf("SC_PAGE_SIZE")
                       * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    except (ValueError, OSError, AttributeError):
        pass
    return {
        "platform": platform.platform(), "cpu": cpu_model(),
        "logical_cpus": os.cpu_count(), "memory_gb": mem_gb,
        "threads_used": 1, "python": platform.python_version(),
        "numpy": np.__version__, "scipy": scipy.__version__,
        "scikit-learn": sklearn.__version__, "pandas": pd.__version__,
    }


def main():
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "environment.json"), "w") as f:
        json.dump(environment(), f, indent=2)
    data = load_all()
    rows = []
    for name, (X_raw, y, k) in data.items():
        X = StandardScaler().fit_transform(X_raw)
        print(f"=== {name} (n={X.shape[0]}, d={X.shape[1]}, k={k}) ===",
              flush=True)
        lloyd(X, X[:k].copy())                       # untimed warm-up
        for mname, fn in STOCHASTIC.items():
            for seed in range(N_RUNS):
                rng = np.random.default_rng(seed)
                centers, init_t = fn(X, k, rng)
                km, labels, lloyd_t = lloyd(X, centers)
                rows.append({"dataset": name, "method": mname, "seed": seed,
                             "init_t": init_t, "lloyd_t": lloyd_t,
                             "total_t": init_t + lloyd_t,
                             **quality(X, y, km, labels)})
            print(f"  {mname}: done ({N_RUNS} runs)", flush=True)
        for mname, fn in DETERMINISTIC.items():
            init_ts, lloyd_ts = [], []
            for _ in range(N_TIMING_REPS):
                centers, init_t = fn(X, k)
                km, labels, lloyd_t = lloyd(X, centers)
                init_ts.append(init_t)
                lloyd_ts.append(lloyd_t)
            total_ts = np.add(init_ts, lloyd_ts)
            rows.append({"dataset": name, "method": mname, "seed": -1,
                         "init_t": float(np.median(init_ts)),
                         "lloyd_t": float(np.median(lloyd_ts)),
                         "total_t": float(np.median(total_ts)),
                         **quality(X, y, km, labels)})
            print(f"  {mname}: done", flush=True)
        pd.DataFrame(rows).to_csv(
            os.path.join(RESULTS, "raw_results.csv"), index=False)
    print("saved results/raw_results.csv:", len(rows), "rows")


if __name__ == "__main__":
    main()
