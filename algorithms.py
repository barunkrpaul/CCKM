"""Initialisation algorithms compared in the CCKM study.

CCKM (proposed)
---------------
    C     = global centroid of the standardised data
    r_min = min ||x - C||,   r_max = max ||x - C||
    h     = (r_max - r_min) / k,   r_i = r_min + i*h,  i = 0..k
    A_i   = {x : r_{i-1} < ||x - C|| <= r_i},  i = 1..k   (annuli)
    Each annulus is partitioned by the signs of the coordinates of x - C
    (the four quadrants in two dimensions). The centroid of the most
    populated sign region of A_i is the i-th initial centre.

Baselines
---------
Random, k-means++, k-means||, MaxMin, Fast Global k-means,
Global k-means++ and ECKM. ECKM follows the pseudocode of the original
publication (Biswas, Giri & Roy, Expert Systems with Applications 212,
118862, 2023), including its internal PCA-to-2D step for d > 2.

Supplementary comparison
------------------------
antenna_seeding_init: the seeding step of ANTENNA (Hashemi, Amiri &
Naderi, Applied Soft Computing 193, 114838, 2026), see its docstring.

Every function returns (initial_centres, init_time_seconds). The Lloyd
phase that follows is the same for all methods (scikit-learn KMeans with
init=<array>, n_init=1), so iteration counts and runtimes are comparable.
"""
import time
from itertools import combinations

import numpy as np
from scipy.spatial import Delaunay
from sklearn.decomposition import PCA


# --------------------------------------------------------------------------
# CCKM: the proposed method
# --------------------------------------------------------------------------
def cckm_init(X, k, quadrant_selection=True):
    """CCKM initialisation on the standardised input space X.

    Steps: global centroid C -> distances ||x - C|| -> r_min, r_max ->
    h = (r_max - r_min)/k -> boundaries r_j = r_min + j*h -> annuli
    A_j = {x : r_{j-1} < ||x - C|| <= r_j} -> partition of each annulus by
    the signs of x - C -> most populated sign region -> its centroid.

    Cost: O(nd + n log n). Each point receives its annulus index in closed
    form and one integer key (annulus, sign pattern); the keys are grouped
    by sorting (numpy.unique). No step depends on k apart from writing the
    k output centres.

    Tie-break: among sign regions of equal maximal cardinality, the region
    with the lexicographically smallest sign pattern is chosen, where a
    non-positive coordinate (<= 0) precedes a positive one (> 0) and the
    first coordinate is the primary key. In two dimensions this orders the
    quadrants Q3 (-,-) < Q2 (-,+) < Q4 (+,-) < Q1 (+,+).

    Empty annulus: the global centroid C is returned for that annulus.

    Degenerate radial range (r_max == r_min, h == 0): the data are treated
    as one band, the sign regions are ranked by decreasing cardinality
    (same tie-break) and the i-th centre is the centroid of the i-th
    region; if fewer than k regions are occupied, the remaining centres
    are set to C.

    quadrant_selection=False gives the ablation variant CCKM-noQ, in which
    the centre of each annulus is the centroid of all its points.
    """
    t0 = time.perf_counter()
    n, d = X.shape
    C = X.mean(axis=0)                          # global centroid   O(nd)
    dist = np.sqrt(((X - C) ** 2).sum(1))       # ||x - C||         O(nd)
    r_min, r_max = dist.min(), dist.max()       # O(n)
    h = (r_max - r_min) / k

    # ---- sign patterns of x - C, packed into integer codes (O(nd)) ------
    # bit j (most significant first) = 1 iff coordinate j of x - C is > 0,
    # so ascending packed value == ascending lexicographic sign order.
    if d <= 62:
        weights = (1 << np.arange(d - 1, -1, -1, dtype=np.int64))
        packed = ((X - C) > 0).astype(np.int64) @ weights
    else:                                        # rare; keeps method total
        packed = np.unique(((X - C) > 0), axis=0, return_inverse=True)[1]
    packed = np.asarray(packed, dtype=np.int64)

    def region_centroids(codes, member_mask=None):
        """Centroid, count and code of every occupied sign region."""
        idx = np.flatnonzero(member_mask) if member_mask is not None \
            else np.arange(n)
        uniq, inv = np.unique(codes[idx], return_inverse=True)
        cnt = np.bincount(inv, minlength=len(uniq))
        sums = np.zeros((len(uniq), d))
        for j in range(d):                       # O(|idx| d)
            sums[:, j] = np.bincount(inv, weights=X[idx, j],
                                     minlength=len(uniq))
        return uniq, cnt, sums / cnt[:, None]

    # ---- degenerate radial range: documented fallback -------------------
    if not (h > 0):
        uniq, cnt, cents = region_centroids(packed)
        # rank by decreasing count, ties by ascending (lexicographic) code
        order = np.lexsort((uniq, -cnt))
        centers = [cents[o] for o in order[:k]]
        while len(centers) < k:                  # fewer than k regions
            centers.append(C.copy())
        return np.asarray(centers), time.perf_counter() - t0

    # ---- annulus index of every point, computed directly (O(n)) ---------
    # A_j = {x : r_{j-1} < d(x) <= r_j} with r_j = r_min + j*h.  The closed
    # form below is exact up to floating-point rounding at a boundary; the
    # two correction passes make the assignment agree EXACTLY with a direct
    # evaluation of the definition against the same boundary values (an
    # initial estimate is off by at most one annulus).  Points with
    # d(x) <= r_min lie inside the innermost boundary and join no annulus.
    bounds = r_min + np.arange(k + 1, dtype=float) * h      # r_0 .. r_k
    ann = np.clip(np.ceil((dist - r_min) / h).astype(np.int64), 1, k)
    for _ in range(2):
        ann -= ((ann > 1) & (dist <= bounds[ann - 1])).astype(np.int64)
        ann += ((ann < k) & (dist > bounds[ann])).astype(np.int64)
    ann[dist <= bounds[0]] = 0                   # inside innermost circle

    if not quadrant_selection:                   # CCKM-noQ ablation
        centers = []
        for j in range(1, k + 1):
            m = ann == j
            centers.append(X[m].mean(0) if m.any() else C.copy())
        return np.asarray(centers), time.perf_counter() - t0

    # ---- group by (annulus, sign region): O(nd + n log n) ---------------
    inside = ann > 0
    # combine (annulus, sign code) into one int64 key when it cannot
    # overflow: needs d + ceil(log2(k+1)) < 63 bits.
    can_pack = d <= 62 and (d + int(np.ceil(np.log2(k + 2)))) < 63
    key = ann[inside] * (np.int64(1) << d) + packed[inside] if can_pack \
        else None
    if key is None:                              # generic fallback
        pair = np.stack([ann[inside], packed[inside]], axis=1)
        uniq_pair, inv = np.unique(pair, axis=0, return_inverse=True)
        key_ann, key_code = uniq_pair[:, 0], uniq_pair[:, 1]
    else:
        uniq_key, inv = np.unique(key, return_inverse=True)
        key_ann = uniq_key >> d
        key_code = uniq_key & ((1 << d) - 1)
    cnt = np.bincount(inv, minlength=len(key_ann))
    Xi = X[inside]
    sums = np.empty((len(key_ann), d))
    for j in range(d):                           # O(nd)
        sums[:, j] = np.bincount(inv, weights=Xi[:, j],
                                 minlength=len(key_ann))
    means = sums / cnt[:, None]

    # densest region per annulus; ties -> smallest (lexicographic) code.
    # Vectorised: order regions by (annulus asc, count desc, code asc) and
    # take the first entry of each annulus block.
    order = np.lexsort((key_code, -cnt, key_ann))
    ann_sorted = key_ann[order]
    first = np.ones(len(order), dtype=bool)
    first[1:] = ann_sorted[1:] != ann_sorted[:-1]
    winners = order[first]                       # one per occupied annulus
    sel = np.full(k + 1, -1, dtype=np.int64)
    sel[key_ann[winners]] = winners
    centers = [means[sel[j]] if sel[j] >= 0 else C.copy()
               for j in range(1, k + 1)]         # empty annulus -> C
    return np.asarray(centers), time.perf_counter() - t0


# --------------------------------------------------------------------------
# Baselines
# --------------------------------------------------------------------------
def random_init(X, k, rng):
    t0 = time.perf_counter()
    idx = rng.choice(X.shape[0], size=k, replace=False)
    return X[idx].copy(), time.perf_counter() - t0


def kmeanspp_init(X, k, rng):
    """k-means++ (Arthur & Vassilvitskii 2007), standard D^2 seeding."""
    t0 = time.perf_counter()
    n = X.shape[0]
    centers = [X[rng.integers(n)]]
    d2 = np.linalg.norm(X - centers[0], axis=1) ** 2
    for _ in range(1, k):
        probs = d2 / d2.sum() if d2.sum() > 0 else np.full(n, 1.0 / n)
        i = rng.choice(n, p=probs)
        centers.append(X[i])
        d2 = np.minimum(d2, np.linalg.norm(X - X[i], axis=1) ** 2)
    return np.asarray(centers), time.perf_counter() - t0


def kmeans_parallel_init(X, k, rng, rounds=5, oversampling=None):
    """k-means|| (Bahmani et al., PVLDB 2012). l = 2k by default; final
    reduction of the candidate set by weighted k-means++."""
    t0 = time.perf_counter()
    n = X.shape[0]
    l = oversampling or 2 * k
    C = [X[rng.integers(n)]]
    d2 = np.linalg.norm(X - C[0], axis=1) ** 2
    for _ in range(rounds):
        cost = d2.sum()
        if cost == 0:
            break
        probs = np.minimum(1.0, l * d2 / cost)
        picked = X[rng.random(n) < probs]
        for p in picked:
            C.append(p)
            d2 = np.minimum(d2, ((X - p) ** 2).sum(1))  # O(nd) per pick
    C = np.asarray(C)
    # weights: points of X assigned to each candidate (chunked, O(n*|C|)
    # in blocks to bound memory on large n)
    assign = np.empty(n, dtype=int)
    step = max(1, 20_000_000 // max(1, len(C)))
    for s in range(0, n, step):
        blk = X[s:s + step]
        dist_blk = ((blk[:, None, :] - C[None, :, :]) ** 2).sum(2)
        assign[s:s + step] = dist_blk.argmin(1)
    w = np.bincount(assign, minlength=len(C)).astype(float)
    # weighted k-means++ on candidates
    centers = [C[rng.choice(len(C), p=w / w.sum())]]
    dd2 = np.linalg.norm(C - centers[0], axis=1) ** 2
    for _ in range(1, k):
        score = w * dd2
        if score.sum() == 0:
            i = rng.integers(len(C))
        else:
            i = rng.choice(len(C), p=score / score.sum())
        centers.append(C[i])
        dd2 = np.minimum(dd2, np.linalg.norm(C - C[i], axis=1) ** 2)
    return np.asarray(centers), time.perf_counter() - t0


def maxmin_init(X, k, rng=None):
    """Deterministic MaxMin / farthest-first (KKZ, Katsavounidis et al. 1994):
    first centre = point of maximum norm about the data mean; each next
    centre = point farthest from its nearest already-chosen centre."""
    t0 = time.perf_counter()
    C = X.mean(axis=0)
    first = int(np.argmax(np.linalg.norm(X - C, axis=1)))
    centers = [X[first]]
    d = np.linalg.norm(X - centers[0], axis=1)
    for _ in range(1, k):
        i = int(np.argmax(d))
        centers.append(X[i])
        d = np.minimum(d, np.linalg.norm(X - X[i], axis=1))
    return np.asarray(centers), time.perf_counter() - t0


def _lloyd_sse(X, centers, max_iter=100, tol=1e-4):
    """Small internal Lloyd for global k-means variants; returns centers, sse."""
    c = centers.copy()
    for _ in range(max_iter):
        d = np.linalg.norm(X[:, None, :] - c[None, :, :], axis=2)
        a = d.argmin(1)
        newc = np.array([X[a == j].mean(0) if np.any(a == j) else c[j]
                         for j in range(len(c))])
        if np.linalg.norm(newc - c) < tol:
            c = newc
            break
        c = newc
    d = np.linalg.norm(X[:, None, :] - c[None, :, :], axis=2)
    sse = (d.min(1) ** 2).sum()
    return c, sse


def fast_global_kmeans_init(X, k, rng=None):
    """Fast Global k-means (Likas, Vlassis & Verbeek, PR 2003, Sec. 2.1):
    incremental; at each stage the single candidate maximising the
    guaranteed SSE reduction bound b_n is inserted, followed by Lloyd."""
    t0 = time.perf_counter()
    n = X.shape[0]
    centers = X.mean(axis=0)[None, :]
    d2 = np.linalg.norm(X - centers[0], axis=1) ** 2
    sq = (X ** 2).sum(1)

    def bounds():
        # b_j = sum_i max(d2_i - ||x_i - x_j||^2, 0), chunked over j to
        # bound memory at O(chunk * n)
        b = np.empty(n)
        step = max(1, 20_000_000 // n)
        for s in range(0, n, step):
            # ||x_i - x_j||^2 = sq_i + sq_j - 2 x_i.x_j
            pair2 = (sq[None, :] + sq[s:s + step, None]
                     - 2.0 * X[s:s + step] @ X.T)
            b[s:s + step] = np.maximum(d2[None, :] - pair2, 0).sum(axis=1)
        return b

    for _ in range(1, k):
        j = int(np.argmax(bounds()))
        cand = np.vstack([centers, X[j]])
        centers, _ = _lloyd_sse(X, cand)
        d2 = (np.linalg.norm(
            X[:, None, :] - centers[None, :, :], axis=2).min(1)) ** 2
    return centers, time.perf_counter() - t0


def global_kmeanspp_init(X, k, rng, L=None):
    """Global k-means++ (Vardakas & Likas, Applied Intelligence 2024):
    incremental global-k-means scheme where at each stage L candidate
    centres are sampled with k-means++ (D^2) probabilities; each candidate
    is evaluated by Lloyd refinement and the best kept. L defaults to
    min(25, n) candidates per stage (paper uses a small candidate set)."""
    t0 = time.perf_counter()
    n = X.shape[0]
    L = L or min(25, n)
    centers = X.mean(axis=0)[None, :]
    for _ in range(1, k):
        d2 = (np.linalg.norm(
            X[:, None, :] - centers[None, :, :], axis=2).min(1)) ** 2
        if d2.sum() == 0:
            cand_idx = rng.choice(n, size=L, replace=False)
        else:
            cand_idx = rng.choice(n, size=min(L, n), replace=False,
                                  p=d2 / d2.sum())
        best_c, best_sse = None, np.inf
        for j in cand_idx:
            c, sse = _lloyd_sse(X, np.vstack([centers, X[j]]), max_iter=30)
            if sse < best_sse:
                best_c, best_sse = c, sse
        centers = best_c
    return centers, time.perf_counter() - t0


def eckm_init(X, k, rng=None):
    """ECKM (Biswas, Giri & Roy, ESWA 212:118862, 2023), implemented from
    the pseudocode of the original paper (Fig. 3 and Sec. 4.1):

      1. If d > 2, reduce to two dimensions with PCA (part of the
         published ECKM pipeline, Sec. 5).
      2. Compute the convex hull CH(P) and Voronoi diagram VD(P).
      3. Keep the Voronoi vertices interior to the convex hull (vor_in).
      4. For each interior vertex, construct its empty circle (centre =
         Voronoi vertex, radius = distance to its generating sites).
      5. Sort the empty circles in non-increasing order of radius.
      6. Collect the circumference points (the data points lying on each
         circle) in that order; remove duplicates (final_circum).
      7. Take the first k points of final_circum as the initial centres
         (returned in the ORIGINAL feature space) and run standard KM.
    """
    t0 = time.perf_counter()
    n, d = X.shape
    if d > 2:
        Z = PCA(n_components=2, random_state=0).fit_transform(X)
    else:
        Z = X
    from scipy.spatial import Voronoi, ConvexHull
    vor = Voronoi(Z)
    hull = ConvexHull(Z)
    hull_tri = Delaunay(Z[hull.vertices])
    vv = vor.vertices
    inside = hull_tri.find_simplex(vv) >= 0
    vor_in = vv[inside]
    # empty-circle radius of each interior vertex = distance to nearest
    # site; circumference points = sites at that (equal) minimal distance.
    # Radii computed in chunks of vertices to bound memory at O(chunk*n).
    m = len(vor_in)
    radii = np.empty(m)
    step = max(1, 20_000_000 // max(1, len(Z)))
    for s in range(0, m, step):
        dmat_blk = np.linalg.norm(
            Z[None, :, :] - vor_in[s:s + step, None, :], axis=2)
        radii[s:s + step] = dmat_blk.min(axis=1)
    order = np.argsort(-radii)                # non-increasing radius
    seen = set()
    centers_idx = []
    for vi in order:
        if len(centers_idx) >= k:
            break
        dvi = np.linalg.norm(Z - vor_in[vi], axis=1)
        on_circle = np.where(
            dvi <= radii[vi] * (1.0 + 1e-9) + 1e-12)[0]
        # keep the data-order of the circumference points of this circle
        for pi in on_circle:
            if pi not in seen:
                seen.add(pi)
                centers_idx.append(pi)
                if len(centers_idx) >= k:
                    break
    # safety fill (not expected to trigger: every EC has >= 3 sites)
    if len(centers_idx) < k:
        rest = [i for i in range(n) if i not in seen]
        centers_idx.extend(rest[: k - len(centers_idx)])
    return X[np.asarray(centers_idx[:k])].copy(), time.perf_counter() - t0


# --------------------------------------------------------------------------
# ANTENNA seeding step (supplementary comparison)
# --------------------------------------------------------------------------
def _quartile_codes(X):
    """Four intervals per feature, bounded by the quartiles Q1, Q2, Q3
    taken at position p(n+1), left-closed: the intervals of the worked
    example of the ANTENNA paper (its Tables 3 and 5)."""
    n, d = X.shape
    codes = np.empty((n, d), dtype=np.int64)
    for j in range(d):
        q = np.percentile(X[:, j], [25, 50, 75], method="weibull")
        codes[:, j] = np.searchsorted(q, X[:, j], side="right")
    return codes


def _apriori(codes, min_count):
    """Apriori over transactions with one item (feature, interval) per
    feature. Returns [(itemset, support count)], itemset = tuple of
    (feature, interval) pairs ordered by feature."""
    n, d = codes.shape
    level = {}
    for j in range(d):
        for c in np.unique(codes[:, j]):
            m = codes[:, j] == c
            if m.sum() >= min_count:
                level[((j, int(c)),)] = m
    out = [(key, int(m.sum())) for key, m in level.items()]
    while level:
        nxt = {}
        for a, b in combinations(sorted(level), 2):
            if a[:-1] != b[:-1] or a[-1][0] == b[-1][0]:
                continue                       # join step
            cand = a + (b[-1],)
            if any(cand[:i] + cand[i + 1:] not in level
                   for i in range(len(cand) - 2)):
                continue                       # prune step
            m = level[a] & level[b]
            if m.sum() >= min_count:
                nxt[cand] = m
        out += [(key, int(m.sum())) for key, m in nxt.items()]
        level = nxt
    return out


def antenna_seeding_init(X, k, rng=None):
    """Seeding step of ANTENNA (Hashemi, Amiri & Naderi, Applied Soft
    Computing 193, 114838, 2026; Algorithm 3, lines 9-35), applied to all
    features of X:

      1. Each feature is discretised into four intervals.
      2. Frequent patterns are mined with Apriori; the significance of a
         pattern is Sign = Supp x Length.
      3. For centre i and feature j, the first pattern in decreasing
         order of Sign that contains feature j gives the interval of that
         coordinate; the item is then removed from the pattern.
      4. Each interval is replaced by the mean of the feature over the
         samples that fall in it.

    The feature-selection step of the paper (lines 1-8: one-dimensional
    K-means per feature, removal of every feature with Davies-Bouldin
    index above 0.5, clustering in the reduced space) is NOT applied,
    because all methods of this study are compared under one Lloyd phase
    on the full standardised feature space.

    Points on which the paper is silent, and the choice made here:
      * Intervals: quartile intervals of the paper's worked example.
      * MinSup: lowered from 1 by one sample at a time until every
        feature occurs in at least k frequent patterns.
      * Equal Sign: shorter pattern first, then lexicographic order.

    Raises ValueError when fewer than k patterns contain some feature at
    every MinSup (for example d = 2 and k > 20), in which case the
    procedure yields no seeds.
    """
    t0 = time.perf_counter()
    n, d = X.shape
    codes = _quartile_codes(X)
    largest = max(int((codes[:, j] == c).sum())
                  for j in range(d) for c in np.unique(codes[:, j]))
    pats = None
    for cnt in range(largest, 0, -1):
        found = _apriori(codes, cnt)
        per_feature = np.zeros(d, dtype=int)
        for items, _ in found:
            for j, _c in items:
                per_feature[j] += 1
        if per_feature.min() >= k:
            pats = found
            break
    if pats is None:
        raise ValueError("ANTENNA seeding: fewer than k frequent patterns "
                         "per feature at every MinSup")
    pats = sorted(pats, key=lambda p: (-p[1] * len(p[0]), len(p[0]), p[0]))
    work = [list(items) for items, _ in pats]
    centers = np.empty((k, d))
    for i in range(k):
        for j in range(d):
            for p in work:
                hit = [it for it in p if it[0] == j]
                if hit:
                    p.remove(hit[0])
                    centers[i, j] = X[codes[:, j] == hit[0][1], j].mean()
                    break
    return centers, time.perf_counter() - t0


def antenna_feature_selection(X, k, eps=0.5, seed=0):
    """Feature-selection step of ANTENNA (Algorithm 3, lines 1-8 of
    Hashemi, Amiri & Naderi 2026): K-means on each single feature, the
    Davies-Bouldin index of the result by Eqs. 3.1-3.5 of the paper (with
    q = p = 2), and removal of every feature whose index exceeds eps.

    The paper does not state how the one-dimensional K-means is started;
    k-means++ with ten restarts and a fixed seed is used here.

    Returns (indices of the retained features, index of every feature).
    """
    from sklearn.cluster import KMeans
    d = X.shape[1]
    db = np.empty(d)
    for f in range(d):
        x = X[:, f]
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(
            x.reshape(-1, 1))
        lab, cen = km.labels_, km.cluster_centers_.ravel()
        ks = [c for c in range(k) if np.any(lab == c)]
        if len(ks) < 2:
            db[f] = np.inf
            continue
        scatter = {c: np.sqrt(np.mean((x[lab == c] - cen[c]) ** 2))
                   for c in ks}
        worst = []
        for i in ks:
            r = [(scatter[i] + scatter[j]) / abs(cen[i] - cen[j])
                 if cen[i] != cen[j] else np.inf for j in ks if j != i]
            worst.append(max(r))
        db[f] = float(np.mean(worst))
    return np.flatnonzero(db <= eps), db
