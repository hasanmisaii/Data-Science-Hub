---
tags:
  - Machine Learning
  - Supervised Learning
  - Classification
  - Python
---

# Classification Cheat Sheet

## Core Mechanics
Predicts a discrete categorical label $y \in \{0, 1, \dots, K-1\}$ from input features $X$:

* **Binary Classification:** Two mutually exclusive classes (e.g., Churn vs. Retain, Fraud vs. Legitimate).
* **Multiclass Classification:** $K > 2$ mutually exclusive classes (e.g., digit recognition $0\text{--}9$).
* **Multi-label Classification:** Multiple independent binary tags per observation.

## Algorithm Comparison

| Algorithm | Best Use Case | Strengths | Key Hyperparameters |
| :--- | :--- | :--- | :--- |
| **Logistic Regression** | Baselines, credit scoring, regulated domains | Fast, interpretable odds ratios, calibrated probabilities | `C`, `penalty` (`l1`, `l2`) |
| **Random Forest** | Non-linear tabular data with mixed feature types | Resistant to overfitting, minimal preprocessing needed | `n_estimators`, `max_depth`, `min_samples_leaf` |
| **XGBoost / LightGBM** | Competitive tabular classification, churn/fraud | Top tabular accuracy, native missing-value handling | `learning_rate`, `max_depth`, `subsample`, `scale_pos_weight` |
| **Support Vector Machine (SVM)** | High-dimensional data (text, bioinformatics) | Margin maximization via kernel trick (`rbf`, `linear`) | `C`, `gamma`, `kernel` |

## Evaluation Formulas
$$\text{Precision} = \frac{TP}{TP + FP}, \qquad \text{Recall} = \frac{TP}{TP + FN}, \qquad F_1 = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$

## Executable Example: Customer Churn Prediction

!!! tip "Run This Example Interactively"
    Test threshold tuning and `ROC-AUC` in [JupyterLite](https://jupyter.org/try-jupyter/lab/) or [Google Colab](https://colab.research.google.com/) (notebook file: `docs/notebooks/classification_churn.ipynb`).

```python
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score

# Synthetic customer data: [tenure_months, monthly_charges, support_calls, usage_gb]
rng = np.random.default_rng(42)
X = rng.uniform([1, 20, 0, 1], [72, 120, 8, 500], size=(1000, 4))
y = (0.45 * X[:, 2] - 0.05 * X[:, 0] + rng.normal(0, 1, 1000) > 0.5).astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

clf = RandomForestClassifier(n_estimators=150, max_depth=6, random_state=42)
clf.fit(X_train_s, y_train)

y_proba = clf.predict_proba(X_test_s)[:, 1]
print(f"ROC-AUC: {roc_auc_score(y_test, y_proba):.4f}")
print(classification_report(y_test, clf.predict(X_test_s), target_names=["Retained", "Churned"]))
```

## References & Further Reading
* **Textbook:** James, G., Witten, D., Hastie, T., & Tibshirani, R. — *An Introduction to Statistical Learning with Applications in Python (ISLP)*, Chapter 4 (Classification) & Chapter 8 (Tree-Based Methods).
* **Textbook:** Hastie, T., Tibshirani, R., & Friedman, J. — *The Elements of Statistical Learning (ESL)*, Chapter 4 (Linear Methods for Classification) & Chapter 10 (Boosting).
* **Foundational Paper:** Breiman, L. (2001). *Random Forests*. Machine Learning, 45(1), 5–32.
* **Foundational Paper:** Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. Proceedings of the 22nd ACM SIGKDD.
* **Official Documentation:** [Scikit-Learn Supervised Learning Guide](https://scikit-learn.org/stable/supervised_learning.html) & [Google ML Crash Course — Classification](https://developers.google.com/machine-learning/crash-course/classification).
