---
tags:
  - Machine Learning
  - Unsupervised Learning
  - Anomaly Detection
  - Python
---

# Anomaly & Outlier Detection Cheat Sheet

## Core Mechanics
Identifies rare observations that deviate markedly from normal system behavior when labeled fraud or failure examples are scarce or nonexistent.

## Algorithm Comparison

| Algorithm | Core Intuition | Best Use Case | Key Hyperparameters |
| :--- | :--- | :--- | :--- |
| **Isolation Forest** | Anomalies require fewer random axis-aligned splits to isolate | High-dimensional tabular telemetry, fraud & intrusion detection | `contamination`, `n_estimators`, `max_samples` |
| **Local Outlier Factor (LOF)** | Compares local density of a point against its $k$ nearest neighbors | Datasets where normal clusters have varying densities | `n_neighbors`, `contamination` |
| **One-Class SVM** | Encloses normal training points inside a tight boundary in kernel space | Novelty detection when training data is strictly clean | `nu`, `gamma`, `kernel` |

## Executable Example: Isolation Forest

!!! tip "Run This Example Interactively"
    Test sensitivity to `contamination` in [JupyterLite](https://jupyter.org/try-jupyter/lab/) or [Google Colab](https://colab.research.google.com/) (notebook file: `docs/notebooks/isolation_forest_anomalies.ipynb`).

```python
import numpy as np
from sklearn.ensemble import IsolationForest

rng = np.random.default_rng(42)
X_normal = rng.normal(0, 1, size=(500, 3))
X_anomalies = rng.uniform(-6, 6, size=(25, 3))
X_all = np.vstack([X_normal, X_anomalies])

iso = IsolationForest(n_estimators=200, contamination=0.05, random_state=42)
preds = iso.fit_predict(X_all)  # -1 = anomaly, 1 = normal

true_anomaly_recall = np.mean(preds[500:] == -1)
print(f"Flagged {np.sum(preds == -1)} total points | Recall on true injected anomalies: {true_anomaly_recall:.1%}")
```

## References & Further Reading
* **Textbook:** Aggarwal, C. C. — *Outlier Analysis* (2nd ed., Springer) — comprehensive treatment of probabilistic, proximity-based, and high-dimensional outlier models.
* **Foundational Paper:** Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). *Isolation Forest*. IEEE International Conference on Data Mining (ICDM), 413–422.
* **Foundational Paper:** Breunig, M. M., Kriegel, H.-P., Ng, R. T., & Sander, J. (2000). *LOF: Identifying Density-Based Local Outliers*. ACM SIGMOD Record, 29(2), 93–104.
* **Official Documentation & Toolkit:** [Scikit-Learn Novelty and Outlier Detection](https://scikit-learn.org/stable/modules/outlier_detection.html) & [PyOD (Python Outlier Detection) Documentation](https://pyod.readthedocs.io/).
