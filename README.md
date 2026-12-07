# CCKM: concentric-circle guided deterministic initialisation for k-means

Code, data and results for the manuscript

> B. K. Paul and K. Giri, "CCKM: A concentric-circle guided deterministic
> initialisation strategy for k-means clustering" (submitted to Applied
> Soft Computing).

CCKM computes the global centroid of the standardised data, divides the
radial range between the nearest and the farthest point into `k`
equal-width annuli, and takes the centroid of the most populated
coordinate-sign region (the densest quadrant in two dimensions) of each
annulus as an initial centre for standard Lloyd k-means. The method is
deterministic and has no hyperparameter.

## Contents

| Path | Purpose |
|---|---|
| `algorithms.py` | CCKM, its ablation variant CCKM-noQ and the seven baselines |
| `datasets.py` | Loaders for the sixteen benchmark datasets in `data/` |
| `run_experiments.py` | Main study: 9 methods x 16 datasets -> `results/raw_results.csv` |
| `run_antenna.py` | Supplementary comparison with the seeding step of ANTENNA (Hashemi et al., 2026) -> `results/antenna_results.csv`, `results/antenna_full_procedure.csv` |
| `run_scalability.py` | Synthetic size sweep and k sweep -> `results/scalability_results.csv`, `results/ksweep_results.csv` |
| `check_blob_seeds.py` | Number of Gaussian blobs that receive a CCKM seed -> `results/blob_seed_coverage.csv` |
| `make_tables.py` | Statistics and LaTeX tables -> `results/*.txt`, `results/summary.csv`, `tables/` |
| `make_figures.py` | Figures of the manuscript -> `figures/` |
| `verify_cckm_equivalence.py` | Checks `cckm_init` against a direct transcription of Algorithm 1 |
| `results/` | Result files of the runs reported in the manuscript |

## Installation

Python 3.10 or later.

```
pip install -r requirements.txt
```

The reported results were obtained with Python 3.13.18, NumPy 2.5.3,
SciPy 1.18.1, scikit-learn 1.9.1, pandas 3.0.5 and scikit-posthocs
0.18.0 (see `results/environment.json`).

## Reproducing the study

```
python datasets.py                  # n, d, k of the sixteen datasets
python verify_cckm_equivalence.py   # implementation check
python run_experiments.py           # main study (roughly 10 minutes)
python run_antenna.py               # supplementary ANTENNA comparison (under a minute)
python run_scalability.py           # scalability experiment (roughly 15 minutes)
python check_blob_seeds.py          # seed coverage on Gaussian blobs
python make_tables.py               # statistics and tables
python make_figures.py              # figures
```

`make_tables.py` and `make_figures.py` can be run directly on the result
files shipped in `results/`.

## Protocol

* Every method works on the z-score standardised feature space. The
  evaluation applies no dimensionality reduction. ECKM applies its own
  PCA-to-2D step internally for d > 2, as in its original publication.
* Stochastic methods (Random, k-means++, k-means||, Global k-means++):
  30 runs with seeds 0..29 (`numpy.random.default_rng(seed)`).
  Deterministic methods (MaxMin, Fast Global k-means, ECKM, CCKM-noQ,
  CCKM): one result.
* One Lloyd phase for all methods: scikit-learn `KMeans(init=<centres>,
  n_init=1, algorithm="lloyd", tol=1e-4, max_iter=300)`.
* Parameters of the baselines: k-means|| with 5 rounds and oversampling
  factor 2k; Global k-means++ with 25 candidates per stage (at most 30
  inner Lloyd iterations); Fast Global k-means with at most 100 inner
  Lloyd iterations per stage.
* ANTENNA: only its seeding step is used as an initialisation on all
  features (ANTENNA-S); the choices made where the paper is silent are
  listed in the docstring of `antenna_seeding_init`. The complete
  procedure with feature selection is run separately for reference.
* Runtimes: single thread, one untimed warm-up run per dataset, median
  over the 30 seeds (stochastic methods) or over 5 repetitions
  (deterministic methods).
* Statistics: Friedman test, Nemenyi post-hoc test and Wilcoxon
  signed-rank test with Holm correction (`results/stats.txt`).

Quality indices, WCSS and iteration counts are reproducible exactly
from the seeds. Runtimes depend on the hardware; re-run the two
experiment scripts to obtain timings for another machine.

## Data

The sixteen datasets are public benchmarks: Iris, Seeds, Ecoli, Wine,
Glass, Yeast and Vehicle (UCI Machine Learning Repository); Tetra and
Chainlink (Fundamental Clustering Problems Suite); Flame, Pathbased,
Aggregation, R15, D31, Jain and Compound (shape sets from their original
publications). The copies in `data/` were taken from the
clustering-benchmark collection (github.com/deric/clustering-benchmark)
and, for Seeds, from a CSV copy of the UCI file. Please cite the original
sources listed in the manuscript when using them.

## Earlier version

The first release of this repository (tag `v1.0`) holds the PCA-based
version of CCKM described in the preprint: B. K. Paul and K. Giri,
"CCKM: A Modified k-means Clustering using Concentric Circles",
Research Square, 2026, https://doi.org/10.21203/rs.3.rs-10665044/v1.
The present version applies CCKM directly to the standardised feature
space, without PCA, and replaces the evaluation of that release.

## Licence

MIT. See the `LICENSE` file.

## Contact

Barun Kr. Paul (barunkrpaul.cse@gmail.com), Kinsuk Giri
(kinsuk@nitttrkol.ac.in).
