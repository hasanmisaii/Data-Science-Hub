---
tags:
  - Machine Learning
  - Unsupervised Learning
  - Dimensionality Reduction
  - Python
---

# Dimensionality Reduction Cheat Sheet

## Core Mechanics
Projects high-dimensional data $X \in \mathbb{R}^{n \times p}$ onto a lower-dimensional representation $Z \in \mathbb{R}^{n \times d}$ ($d \ll p$) to remove collinearity, speed up downstream models, or visualize structure in 2D/3D.

## Method Comparison

| Method | Type | Preserves | Deterministic? | Best Use Case |
| :--- | :--- | :--- | :--- | :--- |
| **PCA** | Linear orthogonal projection | Global variance ($\max \text{Var}(Xw)$) | Yes | Preprocessing, noise filtering, decorrelating features |
| **t-SNE** | Non-linear manifold | Local pairwise neighborhood probabilities | No (seed-dependent) | 2D cluster visualization (do not use for downstream ML) |
| **UMAP** | Non-linear topological | Local neighborhoods + global manifold structure | Approximately | Fast 2D/3D visualization of large embeddings & genomics |

## Executable Example: PCA Variance Retention

!!! tip "Run This Example Interactively"
    Inspect cumulative variance across components in [JupyterLite](https://jupyter.org/try-jupyter/lab/) or [Google Colab](https://colab.research.google.com/) (notebook file: `docs/notebooks/pca_dimensionality.ipynb`).

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

X, y = load_digits(return_X_y=True)  # 64 pixel features
X_scaled = StandardScaler().fit_transform(X)

pca = PCA(n_components=0.95, random_state=42)
X_reduced = pca.fit_transform(X_scaled)

print(f"Original features: {X.shape[1]} -> Reduced features (95% variance): {X_reduced.shape[1]}")
print(f"Top 3 components explain: {np.sum(pca.explained_variance_ratio_[:3]):.1%} of total variance")
```

## References & Further Reading
* **Textbook:** Hastie, T., Tibshirani, R., & Friedman, J. — *The Elements of Statistical Learning (ESL)*, Chapter 14.5 (Principal Components, Principal Curves and Surfaces).
* **Textbook:** Géron, A. — *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow*, Chapter 8 (Dimensionality Reduction).
* **Foundational Paper:** van der Maaten, L., & Hinton, G. (2008). *Visualizing Data using t-SNE*. Journal of Machine Learning Research, 9, 2579–2605.
* **Foundational Paper:** McInnes, L., Healy, J., & Melville, J. (2018). *UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction*. arXiv:1802.03426.
* **Interactive Explainer:** Wattenberg, M., Viégas, F., & Johnson, I. — [*How to Use t-SNE Effectively* (Distill.pub)](https://distill.pub/2016/misread-tsne/).
