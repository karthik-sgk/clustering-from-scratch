# Clustering Algorithms from Scratch

A from-scratch Python implementation of core clustering and classification algorithms, with interactive Jupyter notebooks for visualization and exploration.

## Algorithms Implemented

| Algorithm | Type | Key Parameters |
|---|---|---|
| K-Nearest Neighbours (KNN) | Classification | `k` |
| K-Means | Clustering | `k`, `max_iter`, `tol` |
| DBSCAN | Density-based Clustering | `eps`, `min_pts` |
| Fuzzy C-Means | Soft Clustering | `n_clusters`, `m`, `max_iter`, `tol` |

## Project Structure

```
Clustering/
├── data/
│   └── raw/                    # Raw datasets
├── notebooks/
│   ├── clustering_notes.ipynb  # Theory and algorithm walkthroughs
│   ├── KNN_visualization.ipynb # KNN interactive visualizations
│   ├── KMeans_visualization.ipynb  # K-Means interactive visualizations
│   └── dbscan_visualization.ipynb  # DBSCAN interactive visualizations
├── utlis/
│   └── clustering_utils.py     # All algorithm implementations
└── README.md
```
## Files at a Glance

### `clustering_utils.py`
Pure NumPy/Pandas implementations of every algorithm. Every function accepts both `np.ndarray` and `pd.DataFrame` inputs via a shared `ArrayLike` type alias.

| Section | Functions |
|---------|-----------|
| **Shared** | `_to_numpy` |
| **KNN** | `compute_euclidean_distances`, `get_k_nearest_neighbours`, `knn_predict` |
| **K-Means** | `initialise_centroids`, `assign_clusters`, `update_centroids`, `kmeans` |
| **DBSCAN** | `get_dbscan_neighbours`, `dbscan` |
| **Fuzzy C-Means** | `initialise_membership_matrix`, `compute_fuzzy_centroids`, `update_membership_matrix`, `fuzzy_cmeans` |

---

### `clustering_notes.ipynb`
12 markdown cells covering the full theory of each algorithm in the style of lecture notes — all rendered in green `alert alert-success` boxes.

| Topic | Content |
|-------|---------|
| Clustering Overview | Types, use-cases, when to use each algorithm |
| K-Means | Inertia objective, algorithm steps, Elbow Method, strengths/weaknesses |
| KNN | Distance metrics (Euclidean, Manhattan, Minkowski), k selection, weighted KNN |
| DBSCAN | Core/Border/Noise definitions, density-reachability formula, ε and MinPts selection |
| Fuzzy C-Means | Membership function, centroid and update formulas, fuzziness parameter m |
| Summary | Side-by-side algorithm comparison table |

---

## Dependencies

```
numpy
pandas
```

Install with:

```bash
pip install numpy pandas
```

For the notebooks, also install:

```bash
pip install jupyter matplotlib
```

## Quick Start

## Algorithm Reference

### K-Means
```python
from clustering_utils import kmeans

labels, centroids, inertia = kmeans(X, k=3, max_iter=300, tol=1e-4)
```
- **Input:** `X` — `np.ndarray` or `pd.DataFrame` of shape `(n, d)`
- **Output:** `labels` `(n,)`, `centroids` `(k, d)`, scalar `inertia`
- **Hyperparameter:** `k` — use the Elbow Method to select

### KNN
```python
from clustering_utils import knn_predict

predictions = knn_predict(X_train, y_train, X_test, k=5)
```
- **Input:** train/test arrays or DataFrames; `y_train` can be `np.ndarray` or `pd.Series`
- **Output:** predicted class labels `(n_test,)`
- **Hyperparameter:** `k` — use cross-validation or test-set accuracy curve to select

### DBSCAN
```python
from clustering_utils import dbscan

labels = dbscan(X, eps=0.2, min_pts=5)   # noise points get label -1
```
- **Input:** `X` — `np.ndarray` or `pd.DataFrame`
- **Output:** `labels` `(n,)` — cluster IDs; `-1` = noise
- **Hyperparameters:** `eps` — use k-distance plot elbow; `min_pts` ≥ dimensionality + 1

### Fuzzy C-Means
```python
from clustering_utils import fuzzy_cmeans

U, centroids, hard_labels = fuzzy_cmeans(X, n_clusters=3, m=2.0, max_iter=150, tol=1e-4)
```
- **Input:** `X` — `np.ndarray` or `pd.DataFrame`
- **Output:** membership matrix `U (n, c)`, `centroids (c, d)`, `hard_labels (n,)`
- **Hyperparameters:** `n_clusters` — number of clusters; `m=2.0` — fuzziness (1=hard, higher=softer)

---

## DataFrame / ndarray Compatibility

All public functions accept both input types transparently:

```python
import pandas as pd
import numpy as np
from clustering_utils import kmeans

# Works with DataFrame
df = pd.DataFrame(np.random.randn(100, 2), columns=["x", "y"])
labels, centroids, inertia = kmeans(df, k=3)

# Works with ndarray
X = np.random.randn(100, 2)
labels, centroids, inertia = kmeans(X, k=3)
```

Internally, `_to_numpy()` handles the conversion — no user-side casting required.

---

## Algorithm Comparison

| Property | K-Means | KNN | DBSCAN | Fuzzy C-Means |
|----------|:-------:|:---:|:------:|:-------------:|
| Type | Clustering | Classification | Clustering | Clustering |
| Requires k / c | ✓ | ✓ | ✗ | ✓ |
| Cluster shape | Spherical | N/A | Arbitrary | Spherical / soft |
| Assignment | Hard | Hard | Hard + noise | Soft (degrees) |
| Outlier detection | ✗ | ✗ | ✓ (label = −1) | Partial |
| Key hyperparameter | `k` | `k` | `eps`, `min_pts` | `n_clusters`, `m` |
| Best for | Compact, similar-sized blobs | Labelled data with non-linear boundaries | Irregular shapes with noise | Overlapping, ambiguous clusters |
