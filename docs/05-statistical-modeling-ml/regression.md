---
tags:
  - Machine Learning
  - Supervised Learning
  - Regression
  - Python
---

# Regression Cheat Sheet

## Core Mechanics
Predicts a continuous target $y \in \mathbb{R}$ by minimizing prediction error plus a regularization penalty:
$$\min_{\beta} \frac{1}{2n}\|y - X\beta\|_2^2 + \alpha \left(\rho \|\beta\|_1 + \frac{1-\rho}{2}\|\beta\|_2^2\right)$$

## Algorithm Comparison

| Algorithm | Regularization / Split Strategy | Best Use Case | Watch-Outs |
| :--- | :--- | :--- | :--- |
| **OLS / Ridge ($L_2$)** | Shrinks all weights smoothly toward zero | Correlated predictors, linear pricing/demand elasticity | Sensitive to outliers; cannot capture non-linearities |
| **Lasso ($L_1$)** | Forces weak feature coefficients to exact $0$ | Automatic feature selection in wide datasets | Randomly drops one of two highly correlated features |
| **ElasticNet** | Combines $L_1$ and $L_2$ penalties | High-dimensional data with grouped correlated predictors | Requires tuning two hyperparameters (`alpha`, `l1_ratio`) |
| **Gradient Boosted Trees** | Fits sequential trees on negative gradients | Tabular forecasting (ETA, housing, revenue) | Cannot extrapolate linearly outside training target bounds |

## Evaluation Formulas
$$\text{RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^n (y_i - \hat{y}_i)^2}, \qquad \text{MAE} = \frac{1}{n}\sum_{i=1}^n |y_i - \hat{y}_i|, \qquad R^2 = 1 - \frac{\sum_{i=1}^n (y_i - \hat{y}_i)^2}{\sum_{i=1}^n (y_i - \bar{y})^2}$$

## Executable Example: Cross-Validated Ridge Regression

!!! tip "Run This Example Interactively"
    Run in [JupyterLite](https://jupyter.org/try-jupyter/lab/) or [Google Colab](https://colab.research.google.com/) (notebook file: `docs/notebooks/regression_ridge.ipynb`).

```python
import numpy as np
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.linear_model import RidgeCV
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score

X, y = make_regression(
    n_samples=600, n_features=12, n_informative=6, noise=12.0, random_state=42
)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RidgeCV(alphas=np.logspace(-2, 3, 50))
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print(f"Best alpha: {model.alpha_:.3f}")
print(
    f"RMSE: {root_mean_squared_error(y_test, y_pred):.2f} | "
    f"MAE: {mean_absolute_error(y_test, y_pred):.2f} | "
    f"R2: {r2_score(y_test, y_pred):.3f}"
)
```

## References & Further Reading
* **Textbook:** James, G., Witten, D., Hastie, T., & Tibshirani, R. — *An Introduction to Statistical Learning with Applications in Python (ISLP)*, Chapter 3 (Linear Regression) & Chapter 6 (Linear Model Selection and Regularization).
* **Textbook:** Kuhn, M., & Johnson, K. — *Applied Predictive Modeling*, Chapters 5–7 (Linear & Nonlinear Regression Models).
* **Textbook:** Gelman, A., Hill, J., & Vehtari, A. — *Regression and Other Stories* (practical interpretation, diagnostics, and causal framing).
* **Foundational Paper:** Tibshirani, R. (1996). *Regression Shrinkage and Selection via the Lasso*. Journal of the Royal Statistical Society Series B, 58(1), 267–288.
* **Official Documentation:** [Scikit-Learn Linear Models Documentation](https://scikit-learn.org/stable/modules/linear_model.html) & [statsmodels Regression Diagnostics](https://www.statsmodels.org/stable/regression.html).
