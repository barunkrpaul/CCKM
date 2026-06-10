


# ─── CELL 2 : Imports ────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from sklearn.decomposition            import PCA
from sklearn.preprocessing            import LabelEncoder
from sklearn.cluster                  import KMeans
from sklearn.metrics                  import (silhouette_score,
                                              davies_bouldin_score,
                                              completeness_score,
                                              homogeneity_score)
from scipy.spatial                    import Voronoi, ConvexHull
from scipy.spatial                    import distance as sp_distance
from scipy.spatial.distance           import cdist
from shapely.geometry                 import Point, Polygon

print("✅ All libraries imported.")


# ─── CELL 3 : Load Dataset ───────────────────────────────────────────────────
artificial_dataset_path = './datasets/artificial/'  # update as needed
real_dataset_path       = './datasets/real/'        # update as needed

# ── Change only file_name to switch datasets ──────────────────────────────────
file_name = 'Iris.csv'

artificial_csv_path = artificial_dataset_path + file_name
real_csv_path       = real_dataset_path       + file_name

# ── Toggle between real / artificial here ─────────────────────────────────────
# ai_df   = pd.read_csv(artificial_csv_path)   # uncomment for artificial
real_df = pd.read_csv(real_csv_path)

df = real_df          # swap to ai_df if needed
# df = ai_df

display(df)

# ── Encode any object columns to integers ─────────────────────────────────────
le = LabelEncoder()
for col in df.select_dtypes(include='object').columns:
    df[col] = le.fit_transform(df[col])

# ── Split features and labels based on last column name ───────────────────────
if df.columns[-1] == 'Class':
    # If the last column is 'Class', use it as the label
    X_raw = df.iloc[:, :-1].values
    y_raw = df.iloc[:, -1].values
else:
    # Otherwise, assume the first column is the label
    X_raw = df.iloc[:, 1:].values
    y_raw = df.iloc[:, 0].values

y_true = LabelEncoder().fit_transform(y_raw)
K      = len(np.unique(y_true))

print(f"\n✅ File loaded        : '{file_name}'")
print(f"   Samples           : {X_raw.shape[0]}")
print(f"   Features          : {X_raw.shape[1]}")
print(f"   Clusters (K)      : {K}")
print(f"   Class distribution: {dict(zip(*np.unique(y_true, return_counts=True)))}")


# ─── CELL 4 : Unified PCA  (NO SCALING — shared by CCKM and ECKM) ────────────
pca      = PCA(n_components=2)
data_pca = pca.fit_transform(X_raw)      # ndarray  shape (n, 2)

print(f"\n✅ PCA (unscaled) applied.")
print(f"   data_pca shape    : {data_pca.shape}  ← used by ALL algorithms")
print(f"   PC1 explained var : {pca.explained_variance_ratio_[0]:.3f}")
print(f"   PC2 explained var : {pca.explained_variance_ratio_[1]:.3f}")


# ─── CELL 5 : CCKM Algorithm ─────────────────────────────────────────────────
def run_CCKM(data_2d, K):

    # ── Step 1-2 : centroid & radial distances ────────────────────────────────
    centroid = data_2d.mean(axis=0)                  # shape (2,)
    cx, cy   = centroid

    distances = np.sqrt(
        (data_2d[:, 0] - cx) ** 2 +
        (data_2d[:, 1] - cy) ** 2
    )                                                # shape (n,)

    nearest_idx  = int(np.argmin(distances))
    farthest_idx = int(np.argmax(distances))

    n_p       = float(distances[nearest_idx])        # inner radius
    f_p       = float(distances[farthest_idx])       # outer radius
    step_size = (f_p - n_p) / K

    print(f"\n[CCKM] Global centroid  : ({cx:.4f}, {cy:.4f})")
    print(f"[CCKM] Nearest  dist    : {n_p:.4f}")
    print(f"[CCKM] Farthest dist    : {f_p:.4f}")
    print(f"[CCKM] Step size (h)    : {step_size:.4f}")

    # ── Step 3 : assign points to concentric bands ────────────────────────────
    points_by_circle = {i: [] for i in range(K + 1)}

    for idx in range(len(data_2d)):
        r = distances[idx]
        for i in range(K + 1):
            if r <= n_p + i * step_size:
                points_by_circle[i].append(data_2d[idx])
                break

    # ── Step 4 : dominant-quadrant centroid per band ──────────────────────────
    initial_centroids = []

    for i in range(1, K + 1):
        band_pts = points_by_circle[i]

        if len(band_pts) == 0:
            initial_centroids.append(centroid.copy())
            print(f"   Circle {i}: empty — fallback to global centroid")
            continue

        band_arr = np.vstack(band_pts)               # (m, 2)

        q1 = band_arr[(band_arr[:, 0] >  cx) & (band_arr[:, 1] >  cy)]
        q2 = band_arr[(band_arr[:, 0] <= cx) & (band_arr[:, 1] >  cy)]
        q3 = band_arr[(band_arr[:, 0] <= cx) & (band_arr[:, 1] <= cy)]
        q4 = band_arr[(band_arr[:, 0] >  cx) & (band_arr[:, 1] <= cy)]

        quads   = {1: q1, 2: q2, 3: q3, 4: q4}
        max_q   = max(quads, key=lambda k: len(quads[k]))
        chosen  = quads[max_q]

        init_c  = chosen.mean(axis=0) if len(chosen) > 0 else centroid.copy()
        initial_centroids.append(init_c)

        print(f"   Circle {i} (r ≤ {n_p + i*step_size:.3f}) : "
              f"Q1={len(q1):3d}  Q2={len(q2):3d}  "
              f"Q3={len(q3):3d}  Q4={len(q4):3d}  "
              f"→ dominant Q{max_q}  "
              f"init=({init_c[0]:.3f}, {init_c[1]:.3f})")

    initial_centroids = np.vstack(initial_centroids)  # (K, 2)

    # ── Step 5 : KMeans from CCKM initial centroids ───────────────────────────
    km = KMeans(n_clusters=K, init=initial_centroids, n_init=1)
    km.fit(data_2d)

    meta = dict(
        centroid         = centroid,
        cx               = cx,
        cy               = cy,
        n_p              = n_p,
        f_p              = f_p,
        step_size        = step_size,
        distances        = distances,
        points_by_circle = points_by_circle,
        initial_centroids= initial_centroids,
        farthest_idx     = farthest_idx,
        nearest_idx      = nearest_idx,
    )

    return km.labels_, km.cluster_centers_, km.n_iter_, meta


# ─── CELL 6 : ECKM Algorithm ─────────────────────────────────────────────────
def _voronoi_interior_vertices(vor_vertices, hull):
    polygon = Polygon(hull.points[hull.vertices])
    return np.array([v for v in vor_vertices if polygon.contains(Point(v))])


def _build_empty_circles(interior_vertices, P):
    circles = []
    for center in interior_vertices:
        r = float(np.min(sp_distance.cdist([center], P)))
        circles.append((center, r))
    return circles


def _initial_centers_from_circles(sorted_circles, P, K, tol=1e-6):
    seen = {}                                        # ordered-unique via dict
    for center, r in sorted_circles:
        dists = sp_distance.cdist([center], P)[0]
        for pt in P[np.abs(dists - r) < tol]:
            key = tuple(pt)
            if key not in seen:
                seen[key] = None
    pts = np.array(list(seen.keys()))               # (m, 2)
    return pts[:K]                                  # top-K by circle size


def run_ECKM(data_2d, K):
    hull           = ConvexHull(data_2d)
    vor            = Voronoi(data_2d)
    interior_v     = _voronoi_interior_vertices(vor.vertices, hull)
    circles        = _build_empty_circles(interior_v, data_2d)
    sorted_circles = sorted(circles, key=lambda x: x[1], reverse=True)
    init_centers   = _initial_centers_from_circles(sorted_circles, data_2d, K)

    km = KMeans(n_clusters=K, init=init_centers, n_init=1, random_state=0)
    km.fit(data_2d)
    return km.labels_, km.cluster_centers_, km.n_iter_


# ─── CELL 7 : KM (single random run) ─────────────────────────────────────────
def run_KM(data_2d, K):
    km = KMeans(n_clusters=K, init='random', n_init=1)
    km.fit(data_2d)
    return km.labels_, km.cluster_centers_, km.n_iter_


# ─── CELL 8 : KM100 (100-run average) ────────────────────────────────────────
def run_KM100(data_2d, K, num_runs=100):
    store = {k: [] for k in ['iters','sh','db','hm','cm','ed','md']}

    for _ in range(num_runs):
        km  = KMeans(n_clusters=K, n_init=1, random_state=None)
        lbl = km.fit_predict(data_2d)
        ctr = km.cluster_centers_

        eu  = cdist(data_2d, ctr, metric='euclidean')
        ma  = cdist(data_2d, ctr, metric='cityblock')

        store['iters'].append(km.n_iter_)
        store['sh'].append(silhouette_score(data_2d, lbl))
        store['db'].append(davies_bouldin_score(data_2d, lbl))
        store['hm'].append(homogeneity_score(y_true, lbl))
        store['cm'].append(completeness_score(y_true, lbl))
        store['ed'].append(np.mean([np.min(eu[i]) for i in range(len(data_2d))]))
        store['md'].append(np.mean([np.min(ma[i]) for i in range(len(data_2d))]))

    avg = {k: float(np.mean(v)) for k, v in store.items()}
    return avg, store


# ─── CELL 9 : Evaluate Helper ────────────────────────────────────────────────
def evaluate(data_2d, labels, centroids, y_true):
  eu_mat = cdist(data_2d, centroids, metric='euclidean')
    ma_mat = cdist(data_2d, centroids, metric='cityblock')
    return dict(
        sh = silhouette_score(data_2d, labels),
        db = davies_bouldin_score(data_2d, labels),
        hm = homogeneity_score(y_true, labels),
        cm = completeness_score(y_true, labels),
        ed = np.mean([np.min(eu_mat[i]) for i in range(len(data_2d))]),
        md = np.mean([np.min(ma_mat[i]) for i in range(len(data_2d))]),
    )


# ─── CELL 10 : Run All Algorithms ────────────────────────────────────────────
print("="*60)
print("Running CCKM ...")
print("="*60)
CCKM_labels, CCKM_centroids, CCKM_iters, cckm_meta = run_CCKM(data_pca, K)
print(f"\n[CCKM] ✅  iters={CCKM_iters}  |  clusters={len(np.unique(CCKM_labels))}")

print("\n" + "="*60)
print("Running ECKM ...")
print("="*60)
ECKM_labels, ECKM_centroids, ECKM_iters = run_ECKM(data_pca, K)
print(f"[ECKM] ✅  iters={ECKM_iters}  |  clusters={len(np.unique(ECKM_labels))}")

print("\n" + "="*60)
print("Running KM (single random run) ...")
print("="*60)
KM_labels, KM_centroids, KM_iters = run_KM(data_pca, K)
print(f"[KM]   ✅  iters={KM_iters}")

print("\n" + "="*60)
print("Running KM100 (100 random runs) ...")
print("="*60)
KM100_avg, KM100_store = run_KM100(data_pca, K, num_runs=100)
print(f"[KM100]✅  avg iters={KM100_avg['iters']:.2f}")


# ─── CELL 11 : Compute Metrics ───────────────────────────────────────────────
KM_m   = evaluate(data_pca, KM_labels,   KM_centroids,   y_true)
CCKM_m = evaluate(data_pca, CCKM_labels, CCKM_centroids, y_true)
ECKM_m = evaluate(data_pca, ECKM_labels, ECKM_centroids, y_true)


# ─── CELL 12 : Comparison Table ──────────────────────────────────────────────
METRIC_NAMES = ['IT', 'SH', 'DB', 'HM', 'CM', 'ED', 'MD']
LOWER_BETTER = {'IT', 'DB', 'ED', 'MD'}

results = {
    'KM'   : [KM_iters,              KM_m['sh'],    KM_m['db'],
              KM_m['hm'],            KM_m['cm'],    KM_m['ed'],    KM_m['md']],
    'CCKM' : [CCKM_iters,            CCKM_m['sh'],  CCKM_m['db'],
              CCKM_m['hm'],          CCKM_m['cm'],  CCKM_m['ed'],  CCKM_m['md']],
    'KM100': [KM100_avg['iters'],    KM100_avg['sh'], KM100_avg['db'],
              KM100_avg['hm'],       KM100_avg['cm'], KM100_avg['ed'], KM100_avg['md']],
    'ECKM' : [ECKM_iters,            ECKM_m['sh'],  ECKM_m['db'],
              ECKM_m['hm'],          ECKM_m['cm'],  ECKM_m['ed'],  ECKM_m['md']],
}

print("\n" + "="*68)
print(f"{'Metric':<6} {'KM':>10} {'CCKM':>10} {'KM100':>10} {'ECKM':>10}  Best")
print("="*68)
for idx, metric in enumerate(METRIC_NAMES):
    row_vals  = {m: results[m][idx] for m in results}
    best_meth = min(row_vals, key=row_vals.get) if metric in LOWER_BETTER \
                else max(row_vals, key=row_vals.get)
    print(f"{metric:<6} "
          f"{row_vals['KM']:>10.4f} "
          f"{row_vals['CCKM']:>10.4f} "
          f"{row_vals['KM100']:>10.4f} "
          f"{row_vals['ECKM']:>10.4f}  ← {best_meth}")

print("="*68)
print("  IT = Iterations                              (lower  = faster)")
print("  SH = Silhouette Score                        (higher = better)")
print("  DB = Davies-Bouldin Index                    (lower  = better)")
print("  HM = Homogeneity                             (higher = better)")
print("  CM = Completeness                            (higher = better)")
print("  ED = Avg Euclidean dist to nearest centroid  (lower  = better)")
print("  MD = Avg Manhattan dist to nearest centroid  (lower  = better)")

# DataFrame display
out_df = pd.DataFrame(results, index=METRIC_NAMES).round(4)
display(out_df)


# ─── CELL 13 : Save to Excel ─────────────────────────────────────────────────
# output_xlsx = file_name.replace('.csv', '') + '_KM_CCKM_KM100_ECKM.xlsx'
import os
base_path = "./results"  # output directory
output_filename = file_name.replace('.csv','') + '_KM_CCKM_KM100_ECKM_comparison_without scalling.xlsx'
full_path = os.path.join(base_path, output_filename)

with pd.ExcelWriter(full_path) as writer:
    out_df.to_excel(writer,
                    sheet_name='Summary (metrics as rows)')
    out_df.T.to_excel(writer,
                      sheet_name='Summary (methods as rows)')
    pd.DataFrame(KM100_store).round(4).to_excel(
                      writer,
                      sheet_name='KM100 Raw Runs',
                      index=False)

print(f"\n✅ Excel saved → {full_path}")


# ─── CELL 14 : Visualisation (8-panel) ───────────────────────────────────────
# Unpack CCKM meta for panels (b) and (c)
cx             = cckm_meta['cx']
cy             = cckm_meta['cy']
n_p            = cckm_meta['n_p']
step_size      = cckm_meta['step_size']
points_by_circle  = cckm_meta['points_by_circle']
init_centroids = cckm_meta['initial_centroids']
farthest_pt    = data_pca[cckm_meta['farthest_idx']]
nearest_pt     = data_pca[cckm_meta['nearest_idx']]
# ─── CELL 14 : Visualisation (6-panel) ───────────────────────────────────────
fig, axs = plt.subplots(3, 2, figsize=(15, 18))
fig.suptitle(f'Clustering Comparison  —  {file_name}',
             fontsize=15, fontweight='bold')

# ── (a) Original dataset ──────────────────────────────────────────────────────
axs[0, 0].scatter(data_pca[:, 0], data_pca[:, 1],
                  alpha=0.5, c='black', s=10)
axs[0, 0].set_title(f'(a) {file_name.replace(".csv", "")} Dataset (PCA 2D, unscaled)', fontsize=12)
axs[0, 0].set_xlabel('X --->')
axs[0, 0].set_ylabel('Y --->')

# ── (b) CCKM Initial Centroids (with concentric circles) ─────────────────────
for i in range(K + 1):
    circ = plt.Circle((cx, cy), n_p + i * step_size,
                       color='b', fill=False, linestyle='--', linewidth=0.8)
    axs[0, 1].add_artist(circ)
for i in range(K + 1):
    pts = points_by_circle[i]
    if pts:
        pts_arr = np.vstack(pts)
        axs[0, 1].scatter(pts_arr[:, 0], pts_arr[:, 1],
                          alpha=0.4, s=8, color='black')
axs[0, 1].scatter(init_centroids[:, 0], init_centroids[:, 1],marker='X',
                  c='red', s=200, zorder=5, label='CCKM Init Centroids')

axs[0, 1].axhline(0, color='k', linewidth=0.8)
axs[0, 1].axvline(0, color='k', linewidth=0.8)
r_max = n_p + K * step_size
axs[0, 1].set_aspect('equal', adjustable='box')
axs[0, 1].set_xlim(cx - r_max - 1, cx + r_max + 1)
axs[0, 1].set_ylim(cy - r_max - 1, cy + r_max + 1)
axs[0, 1].set_title('(b) CCKM Initial Centroids', fontsize=12)
axs[0, 1].set_xlabel('X --->')
axs[0, 1].set_ylabel('Y --->')
axs[0, 1].legend(fontsize=8)

# ── (c) True labels ───────────────────────────────────────────────────────────
axs[1, 0].scatter(data_pca[:, 0], data_pca[:, 1],
                  c=y_true, cmap='viridis', alpha=0.6, s=10)
axs[1, 0].set_title('(c) True Clustering', fontsize=12)
axs[1, 0].set_xlabel('X --->')
axs[1, 0].set_ylabel('Y --->')

# ── (d) KM result ─────────────────────────────────────────────────────────────
axs[1, 1].scatter(data_pca[:, 0], data_pca[:, 1],
                  c=KM_labels, cmap='viridis', alpha=0.6, s=10)
axs[1, 1].scatter(KM_centroids[:, 0], KM_centroids[:, 1],
                  c='green', s=150, marker='X', zorder=5, label='KM Centroids')
axs[1, 1].set_title('(d) KM Result', fontsize=12)
axs[1, 1].set_xlabel('X --->')
axs[1, 1].set_ylabel('Y --->')
axs[1, 1].legend(fontsize=8)

# ── (e) ECKM result ───────────────────────────────────────────────────────────
axs[2, 0].scatter(data_pca[:, 0], data_pca[:, 1],
                  c=ECKM_labels, cmap='viridis', alpha=0.6, s=10)
axs[2, 0].scatter(ECKM_centroids[:, 0], ECKM_centroids[:, 1],
                  c='red', s=150, marker='X', zorder=5, label='ECKM Centroids')
axs[2, 0].set_title('(e) ECKM Result', fontsize=12)
axs[2, 0].set_xlabel('X --->')
axs[2, 0].set_ylabel('Y --->')
axs[2, 0].legend(fontsize=8)

# ── (f) CCKM result ───────────────────────────────────────────────────────────
axs[2, 1].scatter(data_pca[:, 0], data_pca[:, 1],
                  c=CCKM_labels, cmap='viridis', alpha=0.6, s=10)
axs[2, 1].scatter(CCKM_centroids[:, 0], CCKM_centroids[:, 1],
                  c='purple', s=150, marker='X', zorder=5, label='CCKM Centroids')
axs[2, 1].set_title('(f) CCKM Result', fontsize=12)
axs[2, 1].set_xlabel('X --->')
axs[2, 1].set_ylabel('Y --->')
axs[2, 1].legend(fontsize=8)

plt.tight_layout(rect=[0, 0, 1, 0.97])
output_filename_image = file_name.replace('.csv','') + '_comparison_all_methods_withoutscalling.png'
full_path = os.path.join(base_path, output_filename_image)
plt.show()
print(f"✅ Figure saved → {full_path}")

fig, axs = plt.subplots(3, 2, figsize=(15, 18))
axs = axs.flatten() # Flatten the 2x3 array of axes for easy iteration
import os
# Plot 1: Original Dataset
axs[0].scatter(data_pca[:, 0], data_pca[:, 1], alpha=0.6, c='black')
axs[0].set_title(f'(a) {file_name.replace(".csv", "")} Dataset', fontsize=16)
axs[0].set_xlabel('X')
axs[0].set_ylabel('Y')

# Plot 2: CCKM Initial Centroids
axs[1].scatter(data_pca[:, 0], data_pca[:, 1], alpha=0.6, c='black')
axs[1].scatter(init_centroids[:, 0], init_centroids[:, 1], marker='X', s=200, color='red', label='CCKM Initial Centroids')
axs[1].set_title('(b) CCKM Initial Centroids', fontsize=16)
axs[1].set_xlabel('X')
axs[1].set_ylabel('Y')
axs[1].legend()

# Calculate true centroids
true_centroids = np.array([data_pca[y_true == i].mean(axis=0) for i in np.unique(y_true)])

# Plot 3: True Clustering with True Labels
axs[2].scatter(data_pca[:, 0], data_pca[:, 1], c=y_true, cmap='viridis', s=40, alpha=0.8)
axs[2].scatter(true_centroids[:, 0], true_centroids[:, 1], marker='X', s=200, color='red', label='True Centroids')
axs[2].set_title('(c) True Clustering', fontsize=16)
axs[2].set_xlabel('X')
axs[2].set_ylabel('Y')
axs[2].legend()

# Plot 4: K-Means (Random Init) Clustering
axs[3].scatter(data_pca[:, 0], data_pca[:, 1], c=KM_labels, cmap='viridis', s=40, alpha=0.8)
axs[3].scatter(KM_centroids[:, 0], KM_centroids[:, 1], marker='X', s=200, color='red', label='KM Final Centroids')
axs[3].set_title('(d) K-Means', fontsize=16)
axs[3].set_xlabel('X')
axs[3].set_ylabel('Y')
axs[3].legend()

# Plot 5: ECKM Clustering
axs[4].scatter(data_pca[:, 0], data_pca[:, 1], c=ECKM_labels, cmap='viridis', s=40, alpha=0.8)
axs[4].scatter(ECKM_centroids[:, 0], ECKM_centroids[:, 1], marker='X', s=200, color='red', label='ECKM Final Centroids')
axs[4].set_title('(e) ECKM Result', fontsize=16)
axs[4].set_xlabel('X')
axs[4].set_ylabel('Y')
axs[4].legend()

# Plot 6: CCKM Clustering with Final Centroids
axs[5].scatter(data_pca[:, 0], data_pca[:, 1], c=CCKM_labels, cmap='viridis', s=40, alpha=0.8)
axs[5].scatter(CCKM_centroids[:, 0], CCKM_centroids[:, 1], marker='X', s=200, color='red', label='CCKM Final Centroids')
axs[5].set_title('(f) CCKM Result', fontsize=16)
axs[5].set_xlabel('X')
axs[5].set_ylabel('Y')
axs[5].legend()

# Remove x and y axis values from all subplots
for ax in axs:
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel('')
    ax.set_ylabel('')

plt.tight_layout(pad=3.0) # Added padding to increase space between subplots

base_path="./results"  # output directory
output_filename_image = file_name.replace('.csv','') + '_comparison_all_methods_withoutscalling.png' # Using the same output name as the original cell for consistency
full_path = os.path.join(base_path, output_filename_image)
plt.savefig(full_path, dpi=500, bbox_inches='tight')
plt.show()
print(f"✅ Figure saved → {full_path}")

