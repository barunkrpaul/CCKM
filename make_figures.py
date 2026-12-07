"""Figures of the manuscript. All panels are drawn from actual runs on the
two-dimensional benchmark datasets.

Writes  figures/CCKM_All_Steps.pdf        step-by-step construction
        figures/Aggregation_comparison.pdf
        figures/Ablation_cases.pdf
        figures/graphical_abstract.pdf / .png

Usage:  python make_figures.py
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

import algorithms as alg
from datasets import load_all

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)
data = load_all()


def lloyd(X, centers):
    return KMeans(n_clusters=len(centers), init=centers, n_init=1, tol=1e-4,
                  max_iter=300, algorithm="lloyd").fit(X)


def geometry(X, k):
    C = X.mean(0)
    dist = np.linalg.norm(X - C, axis=1)
    r_min, r_max = dist.min(), dist.max()
    h = (r_max - r_min) / k
    return C, dist, r_min, h


def draw_circles(ax, C, r_min, h, k, lw=0.8):
    for i in range(k + 1):
        ax.add_patch(plt.Circle(C, r_min + i * h, fill=False, ls="--",
                                color="k", lw=lw))


def seeds(ax, cen, s=150):
    ax.scatter(*np.asarray(cen).T, marker="X", s=s, c="red",
               edgecolors="k", zorder=5)


# ---------------- Figure: step-by-step construction on Pathbased ----------
X_raw, y, k = data["Pathbased"]
X = StandardScaler().fit_transform(X_raw)
C, dist, r_min, h = geometry(X, k)
centers, _ = alg.cckm_init(X, k)
km = lloyd(X, centers)
ann = np.clip(np.ceil((dist - r_min) / h).astype(int), 1, k)
ann[dist <= r_min] = 0

fig, axes = plt.subplots(2, 3, figsize=(13, 8))
ax = axes[0, 0]
ax.scatter(*X.T, s=8, c="grey")
ax.set_title("(a) Standardised data")
ax = axes[0, 1]
ax.scatter(*X.T, s=8, c="grey")
ax.plot(*C, "r*", ms=16)
ax.set_title("(b) Global centroid $C$")
ax = axes[0, 2]
ax.scatter(*X.T, s=8, c=dist, cmap="viridis")
ax.plot(*C, "r*", ms=16)
ax.set_title(r"(c) Distances $\|x-C\|$")
ax = axes[1, 0]
ax.scatter(*X.T, s=8, c=ann, cmap="tab10")
draw_circles(ax, C, r_min, h, k)
ax.plot(*C, "r*", ms=16)
ax.set_aspect("equal")
ax.set_title("(d) $k{+}1$ boundaries and $k$ annuli")
ax = axes[1, 1]
ax.scatter(*X.T, s=8, c="lightgrey")
draw_circles(ax, C, r_min, h, k)
ax.axhline(C[1], color="b", lw=0.8)
ax.axvline(C[0], color="b", lw=0.8)
seeds(ax, centers)
ax.set_aspect("equal")
ax.set_title("(e) Centroids of the densest quadrants")
ax = axes[1, 2]
ax.scatter(*X.T, s=8, c=km.labels_, cmap="tab10")
seeds(ax, km.cluster_centers_)
ax.set_title("(f) Final partition")
for a in axes.ravel():
    a.set_xticks([])
    a.set_yticks([])
plt.tight_layout()
plt.savefig(os.path.join(OUT, "CCKM_All_Steps.pdf"), bbox_inches="tight")
plt.close()

# ---------------- Figure: comparison on Aggregation -----------------------
X_raw, y, k = data["Aggregation"]
X = StandardScaler().fit_transform(X_raw)
cc, _ = alg.cckm_init(X, k)
km_cc = lloyd(X, cc)
cpp, _ = alg.kmeanspp_init(X, k, np.random.default_rng(0))
km_pp = lloyd(X, cpp)
ce, _ = alg.eckm_init(X, k)
km_e = lloyd(X, ce)
fig, axes = plt.subplots(2, 3, figsize=(13, 8))
specs = [
    ("(a) Aggregation data", None, None),
    ("(b) CCKM initial centroids", None, cc),
    ("(c) Ground truth", y, None),
    ("(d) $k$-means++ (seed 0)", km_pp.labels_, km_pp.cluster_centers_),
    ("(e) ECKM", km_e.labels_, km_e.cluster_centers_),
    ("(f) CCKM", km_cc.labels_, km_cc.cluster_centers_),
]
for a, (title, lab, cen) in zip(axes.ravel(), specs):
    if lab is None:
        a.scatter(*X.T, s=8, c="grey")
    else:
        a.scatter(*X.T, s=8, c=lab, cmap="tab10")
    if cen is not None:
        seeds(a, cen)
    a.set_title(title)
    a.set_xticks([])
    a.set_yticks([])
plt.tight_layout()
plt.savefig(os.path.join(OUT, "Aggregation_comparison.pdf"),
            bbox_inches="tight")
plt.close()

# ---------------- Figure: ablation cases ----------------------------------
fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.5))
for row, ds in enumerate(["Aggregation", "Compound"]):
    X_raw, y, k = data[ds]
    X = StandardScaler().fit_transform(X_raw)
    C, dist, r_min, h = geometry(X, k)
    ax = axes[row, 0]
    ax.scatter(*X.T, s=7, c=y, cmap="tab10", alpha=0.7)
    draw_circles(ax, C, r_min, h, k, lw=0.7)
    ax.axhline(C[1], color="b", lw=0.7)
    ax.axvline(C[0], color="b", lw=0.7)
    ax.set_aspect("equal")
    ax.set_title(f"{ds}: ground truth, annuli and axes")
    for col, (name, q) in enumerate([("CCKM-noQ", False), ("CCKM", True)],
                                    start=1):
        cen, _ = alg.cckm_init(X, k, quadrant_selection=q)
        fit = lloyd(X, cen)
        ari = adjusted_rand_score(y, fit.labels_)
        ax = axes[row, col]
        ax.scatter(*X.T, s=7, c=fit.labels_, cmap="tab10", alpha=0.7)
        seeds(ax, cen, s=140)
        ax.set_title(f"{ds}: {name} seeds, ARI = {ari:.3f}")
    for a in axes[row]:
        a.set_xticks([])
        a.set_yticks([])
plt.tight_layout()
plt.savefig(os.path.join(OUT, "Ablation_cases.pdf"), bbox_inches="tight")
plt.close()

# ---------------- Graphical abstract (13 x 5 in, 150 dpi) -----------------
X_raw, y, k = data["Pathbased"]
X = StandardScaler().fit_transform(X_raw)
C, dist, r_min, h = geometry(X, k)
cen, _ = alg.cckm_init(X, k)
km = lloyd(X, cen)
fig = plt.figure(figsize=(13, 5), dpi=150)
gs = fig.add_gridspec(2, 5, height_ratios=[4.2, 1.1], left=0.02, right=0.98,
                      top=0.80, bottom=0.05, wspace=0.12, hspace=0.15)
titles = ["1. Standardised data\nand global centroid $C$",
          "2. Radial distances\n$r_{\\min}$, $r_{\\max}$, "
          "$h=(r_{\\max}-r_{\\min})/k$",
          "3. $k$ concentric annuli\nand coordinate-sign quadrants",
          "4. Densest quadrant of each annulus\ngives $k$ initial centroids",
          "5. Standard Lloyd $k$-means\nfrom the CCKM seeds"]
axs = [fig.add_subplot(gs[0, i]) for i in range(5)]
axs[0].scatter(*X.T, s=6, c="#888888")
axs[0].plot(*C, "r*", ms=15)
axs[1].scatter(*X.T, s=6, c=dist, cmap="viridis")
axs[1].plot(*C, "r*", ms=15)
axs[2].scatter(*X.T, s=6, c="#bbbbbb")
draw_circles(axs[2], C, r_min, h, k)
axs[2].axhline(C[1], color="tab:blue", lw=0.8)
axs[2].axvline(C[0], color="tab:blue", lw=0.8)
axs[2].set_aspect("equal")
axs[3].scatter(*X.T, s=6, c="#bbbbbb")
draw_circles(axs[3], C, r_min, h, k, lw=0.5)
seeds(axs[3], cen, s=170)
axs[3].set_aspect("equal")
axs[4].scatter(*X.T, s=6, c=km.labels_, cmap="tab10")
seeds(axs[4], km.cluster_centers_, s=170)
for a, t in zip(axs, titles):
    a.set_xticks([])
    a.set_yticks([])
    a.set_title(t, fontsize=9.5)
for i in range(4):
    fig.text(0.02 + (i + 1) * 0.192, 0.55, r"$\rightarrow$", fontsize=20,
             ha="center", va="center")
banner = fig.add_subplot(gs[1, :])
banner.axis("off")
banner.text(0.5, 0.60,
            "Deterministic $k$-means initialisation without hyperparameters; "
            "seeding cost $O(nd + n\\log n)$, independent of $k$",
            ha="center", va="center", fontsize=12.5, weight="bold")
banner.text(0.5, 0.05,
            "Sixteen benchmark datasets, seven baseline initialisations, "
            "one common Lloyd phase, non-parametric statistical tests",
            ha="center", va="center", fontsize=10.5)
fig.suptitle("CCKM: a concentric-circle guided deterministic initialisation "
             "strategy for $k$-means clustering", fontsize=13.5, y=0.975,
             weight="bold")
plt.savefig(os.path.join(OUT, "graphical_abstract.png"), dpi=150)
plt.savefig(os.path.join(OUT, "graphical_abstract.pdf"))
plt.close()
print("figures ->", OUT)
