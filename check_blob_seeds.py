"""Seed coverage of CCKM on the Gaussian blobs of the scalability
experiment (n = 10^4, d = 10): number of true blobs that receive at
least one CCKM seed, and number of blobs covered by the final centres.

Output: results/blob_seed_coverage.csv

Usage:  python check_blob_seeds.py
"""
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler

import algorithms as alg

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
rows = []
for k in (3, 10, 20):
    X, y = make_blobs(n_samples=10_000, n_features=10, centers=k,
                      cluster_std=1.5, random_state=0)
    X = StandardScaler().fit_transform(X)
    mu = np.array([X[y == c].mean(0) for c in range(k)])
    for name, q in (("CCKM", True), ("CCKM-noQ", False)):
        seeds, _ = alg.cckm_init(X, k, quadrant_selection=q)
        km = KMeans(n_clusters=k, init=seeds, n_init=1, max_iter=300,
                    tol=1e-4, algorithm="lloyd").fit(X)

        def covered(c):
            d2 = ((c[:, None, :] - mu[None, :, :]) ** 2).sum(2)
            return len(set(d2.argmin(1).tolist()))

        rows.append({"k": k, "method": name,
                     "blobs_with_a_seed": covered(seeds),
                     "blobs_covered_after_lloyd":
                         covered(km.cluster_centers_)})
out = pd.DataFrame(rows)
out.to_csv(os.path.join(HERE, "results", "blob_seed_coverage.csv"),
           index=False)
print(out.to_string(index=False))
