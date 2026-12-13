---
tags:
  - Machine Learning
  - Unsupervised Learning
  - Clustering
  - Python
---

# Clustering Cheat Sheet

## Core Mechanics
Partitions unlabeled observations $X$ into groups where intra-cluster similarity is high and inter-cluster similarity is low—without ground-truth labels $y$.

## Algorithm Comparison

| Algorithm | Geometry Assumption | Requires $K$? | Noise Handling | Best Use Case |
| :--- | :--- | :--- | :--- | :--- |
| **K-Means** | Spherical, equal-variance clusters | Yes | Poor (centroids pulled by outliers) | Fast customer segmentation, vector quantization |
| **HDBSCAN / DBSCAN** | Arbitrary, non-convex density regions | No | Explicit (`-1` label for noise) | Geospatial hotspots, noisy behavioral logs |
| **Gaussian Mixture (GMM)** | Elliptical clusters with soft probabilities | Yes | Moderate | Overlapping subpopulations, density estimation |
| **Agglomerative** | Hierarchical tree (dendrogram) | Optional (cut height) | Poor | Small datasets with nested taxonomy |

## Internal Validation Metric (Silhouette Score)
$$s(i) = \frac{b(i) - a(i)}{\max\{a(i), b(i)\}} \in [-1, 1]$$
where $a(i)$ is mean intra-cluster distance and $b(i)$ is mean nearest-cluster distance.

## Executable Example: K-Means vs. DBSCAN

!!! tip "Run This Example Interactively"
    Experiment with `n_clusters` and `eps` in [JupyterLite](https://jupyter.org/try-jupyter/lab/) or [marimo Playground](https://marimo.app/) (notebook file: `docs/notebooks/clustering_comparison.ipynb`).

```python
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score

rng = np.random.default_rng(42)
X = np.vstack([
    rng.normal([2, 2], 0.45, (150, 2)),
    rng.normal([6, 7], 0.55, (150, 2)),
    rng.normal([8, 2], 0.45, (100, 2)),
])
X_scaled = StandardScaler().fit_transform(X)

kmeans_labels = KMeans(n_clusters=3, n_init="auto", random_state=42).fit_predict(X_scaled)
dbscan_labels = DBSCAN(eps=0.35, min_samples=8).fit_predict(X_scaled)

n_dbscan_clusters = len(set(dbscan_labels)) - (1 if -1 in dbscan_labels else 0)
print(f"K-Means Silhouette: {silhouette_score(X_scaled, kmeans_labels):.4f}")
print(f"DBSCAN Clusters Found: {n_dbscan_clusters} | Noise points: {np.sum(dbscan_labels == -1)}")
```

## References & Further Reading
* **Textbook:** Hastie, T., Tibshirani, R., & Friedman, J. — *The Elements of Statistical Learning (ESL)*, Chapter 14.3 (Cluster Analysis).
* **Textbook:** Bishop, C. M. — *Pattern Recognition and Machine Learning*, Chapter 9 (Mixture Models and EM).
* **Foundational Paper:** Ester, M., Kriegel, H.-P., Sander, J., & Xu, X. (1996). *A Density-Based Algorithm for Discovering Clusters in Large Spatial Databases with Noise (DBSCAN)*. KDD-96.
* **Foundational Paper:** Campello, R. J., Moulavi, D., & Sander, J. (2013). *Density-Based Clustering Based on Hierarchical Density Estimates (HDBSCAN)*. PAKDD.
* **Official Documentation:** [Scikit-Learn Clustering Comparison Guide](https://scikit-learn.org/stable/modules/clustering.html) & [HDBSCAN Library Documentation](https://hdbscan.readthedocs.io/).
