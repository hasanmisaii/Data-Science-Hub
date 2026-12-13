---
tags:
  - Machine Learning
  - Overview
---

# 05 Statistical Modeling & Machine Learning

| Paradigm | Goal | Input Data | Core Output | Feedback Loop |
| :--- | :--- | :--- | :--- | :--- |
| **Supervised Learning** | Map input $X$ to known target $y$: $f(X) \approx y$ | Labeled data $(X_i, y_i)$ | Discrete class label or continuous value | Evaluated against ground-truth labels |
| **Unsupervised Learning** | Discover latent structure or density in $X$ | Unlabeled data $(X_i)$ | Clusters, embeddings, or anomaly scores | Intrinsic metrics (compactness, variance, density) |

## Task-Specific Cheat Sheets
* **[Classification Cheat Sheet](classification.md)** — Logistic Regression, Random Forest, XGBoost/LightGBM, SVMs, and ROC-AUC/F1 metrics.
* **[Regression Cheat Sheet](regression.md)** — OLS, Ridge ($L_2$), Lasso ($L_1$), ElasticNet, and Gradient Boosted Trees.
* **[Clustering Cheat Sheet](clustering.md)** — K-Means, DBSCAN/HDBSCAN, Gaussian Mixture Models, and Silhouette validation.
* **[Dimensionality Reduction Cheat Sheet](dimensionality-reduction.md)** — PCA, t-SNE, and UMAP.
* **[Anomaly & Outlier Detection Cheat Sheet](anomaly-detection.md)** — Isolation Forest, Local Outlier Factor (LOF), and One-Class SVM.
