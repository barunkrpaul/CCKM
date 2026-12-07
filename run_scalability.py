"""Synthetic scalability experiment (cost only, not clustering quality).

Part A: size sweep
------------------
* Data: isotropic Gaussian blobs (sklearn make_blobs), d = 10 features,
  k true centres, cluster_std = 1.5, generator seed 0; z-score
  standardised.
* Sizes: n in {1e3, 1e4, 1e5, 1e6}; k in {3, 10, 20}.
* Random, k-means++, k-means||, MaxMin, CCKM-noQ and CCKM run at every
  size. Fast Global k-means, Global k-means++ and ECKM run only for
  n <= 1e4 (pairwise-distance, Lloyd-embedded and vertex-point distance
  constructions respectively).
* Stochastic methods: 5 seeds (0..4). Deterministic methods: the
  initialisation is timed over 3 repetitions and the median is stored.
* Same Lloyd phase and single-thread setting as the main study.
  Output: results/scalability_results.csv

Part B: k sweep
---------------
* n = 2e5, d = 10, blobs with 20 true centres, k in {2,5,10,20,50,100}.
* Initialisation time only (median of 5 repetitions) for CCKM,
  k-means++ and MaxMin. Output: results/ksweep_results.csv

Usage:  python run_scalability.py
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import time
import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler

import algorithms as alg

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
SIZES = [1_000, 10_000, 100_000, 1_000_000]
KS = [3, 10, 20]
SMALL_ONLY = 10_000
D = 10
N_SEEDS = 5


def size_sweep():
    rows = []
    for n in SIZES:
        for k in KS:
            X, _ = make_blobs(n_samples=n, n_features=D, centers=k,
                              cluster_std=1.5, random_state=0)
            X = StandardScaler().fit_transform(X)

            def lloyd(centers, init_t, mname, seed):
                t0 = time.perf_counter()
                km = KMeans(n_clusters=k, init=centers, n_init=1,
                            max_iter=300, tol=1e-4,
                            algorithm="lloyd").fit(X)
                lt = time.perf_counter() - t0
                rows.append({"n": n, "k": k, "method": mname, "seed": seed,
                             "init_t": init_t, "lloyd_t": lt,
                             "total_t": init_t + lt, "IT": km.n_iter_,
                             "WCSS": km.inertia_})

            KMeans(n_clusters=k, init=X[:k].copy(), n_init=1, max_iter=2,
                   algorithm="lloyd").fit(X)          # untimed warm-up
            stochastic = [("Random", alg.random_init),
                          ("KMeans++", alg.kmeanspp_init),
                          ("KMeans||", alg.kmeans_parallel_init)]
            if n <= SMALL_ONLY:
                stochastic.append(("GKM++", alg.global_kmeanspp_init))
            for mname, fn in stochastic:
                for seed in range(N_SEEDS):
                    rng = np.random.default_rng(seed)
                    c, t = fn(X, k, rng)
                    lloyd(c, t, mname, seed)
            deterministic = [
                ("MaxMin", lambda X, k: alg.maxmin_init(X, k)),
                ("CCKM-noQ", lambda X, k: alg.cckm_init(
                    X, k, quadrant_selection=False)),
                ("CCKM", lambda X, k: alg.cckm_init(X, k))]
            if n <= SMALL_ONLY:
                deterministic += [
                    ("FastGKM",
                     lambda X, k: alg.fast_global_kmeans_init(X, k)),
                    ("ECKM", lambda X, k: alg.eckm_init(X, k))]
            for mname, fn in deterministic:
                ts = []
                for _ in range(3):
                    c, t = fn(X, k)
                    ts.append(t)
                lloyd(c, float(np.median(ts)), mname, -1)
            print(f"n={n} k={k} done", flush=True)
            pd.DataFrame(rows).to_csv(
                os.path.join(RESULTS, "scalability_results.csv"),
                index=False)


def k_sweep():
    n = 200_000
    X, _ = make_blobs(n_samples=n, n_features=D, centers=20,
                      cluster_std=1.5, random_state=0)
    X = StandardScaler().fit_transform(X)
    rows = []
    for k in [2, 5, 10, 20, 50, 100]:
        for mname, fn in [
                ("CCKM", lambda: alg.cckm_init(X, k)),
                ("KMeans++", lambda: alg.kmeanspp_init(
                    X, k, np.random.default_rng(0))),
                ("MaxMin", lambda: alg.maxmin_init(X, k))]:
            ts = [fn()[1] for _ in range(5)]
            rows.append({"n": n, "k": k, "method": mname,
                         "init_t_median": float(np.median(ts)),
                         "init_t_min": float(np.min(ts)),
                         "init_t_max": float(np.max(ts))})
        print(f"k-sweep k={k} done", flush=True)
    pd.DataFrame(rows).to_csv(
        os.path.join(RESULTS, "ksweep_results.csv"), index=False)


if __name__ == "__main__":
    os.makedirs(RESULTS, exist_ok=True)
    k_sweep()
    size_sweep()
    print("saved results/scalability_results.csv and "
          "results/ksweep_results.csv")
