![Python](https://img.shields.io/badge/Python-3.10+-blue)
![License](https://img.shields.io/badge/License-MIT-green)
CCKM: A Modified k-means Clustering using Concentric Circles

Overview of this work

CCKM (Concentric Circle Based k-means) is a novel centroid initialization method for k-means clustering.

Instead of selecting random initial centroids, CCKM:

1. Standardizes the dataset.
2. Applies PCA to reduce dimensions to 2D.
3. Computes the global centroid.
4. Creates concentric circles and annuli.
5. Identifies the densest quadrant in each annulus.
6. Uses the centroids of these dense regions as initial centroids.
7. Runs traditional k-means using these initialized centroids.

The method aims to improve clustering quality and reduce the dependence on random initialization.

---

Proposed Methodology

Step 1: Data Standardization

All numerical attributes are normalized using Z-score normalization.

Step 2: PCA Transformation

The dataset is reduced to two dimensions using Principal Component Analysis (PCA).

Step 3: Global Centroid

The global centroid is computed and treated as the origin.

Step 4: Concentric Circle Generation

For k clusters, k+1 concentric circles are generated.

Step 5: Annuli Formation

The regions between adjacent circles form annuli.

Step 6: Quadrant Segmentation

Each annulus is divided into four quadrants.

Step 7: Target Quadrant Selection

The quadrant containing the highest density of points is selected.

Step 8: Initial Centroid Generation

The centroid of each selected target quadrant becomes the initial centroid.

Step 9: K-Means Execution

Traditional k-means is executed using these centroids.

---

Repository Structure

```
CCKM/
│
├── datasets/
│   ├── artificial/
│   └── real/
│
├── results/
│
├── paper/
│   └── CCKM_Paper.pdf
│
├── src/
│   └── cckm.py
│
├── README.md
├── requirements.txt
├── LICENSE
├── CITATION.cff
└── .gitignore
```

---

Installation

Clone the repository:

```bash
git clone https://github.com/yourusername/CCKM.git

cd CCKM
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

Required Libraries

```bash
numpy
pandas
matplotlib
scikit-learn
scipy
shapely
```

---

Running the Code

Modify dataset paths inside the script if necessary.

```bash
python src/cckm.py
```

Results will be saved inside:

```text
results/
```

---

Datasets Used

The paper evaluates CCKM on multiple benchmark datasets including:

- Iris
- Seeds
- Wifi Localization
- Wisc
- Aggregation
- Atom
- Chainlink
- DS-577
- Flame
- Pathbased

---

Performance Metrics

The following clustering metrics are reported:

- Silhouette Score (SH)
- Davies-Bouldin Index (DB)
- Homogeneity Score (HM)
- Completeness Score (CM)
- Euclidean Distance (ED)
- Manhattan Distance (MD)
- Iteration Count (IT)

---

Citation

If you use this work, please cite:

```bibtex
@article{paul2026cckm,
  title={CCKM: A Modified k-means Clustering using Concentric Circles},
  author={Paul, Barun Kr and Giri, Kinsuk},
  journal={Under Review},
  year={2026}
}
```

---

License

This project is licensed under the MIT License.

---

Contact

Barun Kr Paul

PhD Scholar, NITTTR Kolkata

Email: barunkrpaul.cse@gmail.com
