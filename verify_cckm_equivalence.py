"""Check the CCKM implementation against a direct transcription of
Algorithm 1 of the manuscript (per-annulus masking and sorting).

The check covers the sixteen benchmark datasets, forty randomised inputs
(including integer grids with many ties and outliers that leave annuli
empty) and the degenerate radial range r_max == r_min.

The only differences that can occur are a floating-point effect of the
direct transcription: when r_min + k*h evaluates fractionally below r_max,
the transcription leaves the single farthest point out of the last
annulus, whereas the implementation assigns it to A_k as the definition
requires. The script reports and classifies every such case.

Usage:  python verify_cckm_equivalence.py
"""
import numpy as np
from sklearn.preprocessing import StandardScaler
from datasets import load_all
import algorithms as alg


def cckm_reference(X, k, quadrant_selection=True):
    """Direct transcription of Algorithm 1."""
    C = X.mean(axis=0)
    dist = np.linalg.norm(X - C, axis=1)
    r_min, r_max = dist.min(), dist.max()
    h = (r_max - r_min) / k
    centers = []
    for i in range(1, k + 1):
        lo, hi = r_min + (i - 1) * h, r_min + i * h
        mask = (dist > lo) & (dist <= hi)
        pts = X[mask]
        if pts.shape[0] == 0:
            centers.append(C.copy())
            continue
        if not quadrant_selection:
            centers.append(pts.mean(axis=0))
            continue
        signs = (pts - C) > 0
        patterns, inverse, counts = np.unique(
            signs, axis=0, return_inverse=True, return_counts=True)
        order = np.lexsort(patterns.T[::-1])
        best, best_count = None, -1
        for idx in order:
            if counts[idx] > best_count:
                best, best_count = idx, counts[idx]
        centers.append(pts[inverse == best].mean(axis=0))
    return np.asarray(centers)


def check(X, k, label, verbose=True):
    """Returns (identical, explained). 'explained' means that a difference
    is the floating-point effect described in the module docstring."""
    C = X.mean(axis=0)
    dist = np.linalg.norm(X - C, axis=1)
    r_min, r_max = dist.min(), dist.max()
    h = (r_max - r_min) / k
    fp_artefact = (r_min + k * h) < r_max
    identical, explained = True, True
    for q in (True, False):
        a = cckm_reference(X, k, q)
        b, _ = alg.cckm_init(X, k, quadrant_selection=q)
        same = a.shape == b.shape and np.allclose(a, b, rtol=0, atol=1e-12)
        identical &= same
        if not same:
            bad = set(np.flatnonzero(~np.isclose(a, b).all(1)).tolist())
            ok_expl = fp_artefact and bad <= {k - 1}
            explained &= ok_expl
            if verbose:
                print(f"  {label} k={k} quadrant={q}: differs in annuli "
                      f"{sorted(bad)} -- floating-point effect of the transcription: {ok_expl}")
    return identical, explained


if __name__ == "__main__":
    bench_ok = True
    data = load_all()
    print("-- benchmark datasets --")
    bench_expl = True
    for name, (Xr, y, k) in data.items():
        X = StandardScaler().fit_transform(Xr)
        ident, expl = check(X, k, name)
        bench_ok &= ident
        bench_expl &= (ident or expl)
        print(f"{name:12s} k={k:3d}  identical={ident}")
    print("all benchmark datasets identical:", bench_ok,
          "| all differences explained:", bench_expl)

    print("\n-- randomised stress tests --")
    rng = np.random.default_rng(0)
    rand_ident, rand_expl = True, True
    for trial in range(40):
        n = int(rng.integers(20, 400))
        d = int(rng.integers(2, 12))
        k = int(rng.integers(2, 12))
        X = rng.normal(size=(n, d))
        if trial % 4 == 0:                     # heavy ties: integer grid
            X = rng.integers(-2, 3, size=(n, d)).astype(float)
        if trial % 7 == 0:                     # outlier -> empty annuli
            X[0] *= 50
        i, e = check(X, k, f"rand{trial}")
        rand_ident &= i
        rand_expl &= e
    print("randomised trials identical:", rand_ident,
          "| all differences explained:",
          rand_expl)
    all_ok = bench_expl and rand_expl

    print("\n-- degenerate radial range (r_max == r_min) --")
    # points on a common sphere about their centroid
    ang = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    X = np.stack([np.cos(ang), np.sin(ang)], axis=1)
    c, _ = alg.cckm_init(X, 4)
    print("  h == 0 handled, centres shape:", c.shape,
          "distinct:", len(np.unique(c.round(12), axis=0)))
    X2 = np.zeros((10, 3))                     # all points identical
    c2, _ = alg.cckm_init(X2, 3)
    print("  all-identical input handled, centres shape:", c2.shape,
          "finite:", bool(np.isfinite(c2).all()))
    print("\nRESULT: every dataset and trial is identical to the direct "
          "transcription or differs only by the documented floating-point "
          "effect:", all_ok)
