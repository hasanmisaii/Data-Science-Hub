---
tags:
  - Playbooks
  - Checklists
---

# Playbooks & Diagnostic Checklists

## Statistical Test Quick Selector
| Goal | Outcome Variable | Groups | Parametric Test | Non-Parametric Alternative |
| :--- | :--- | :--- | :--- | :--- |
| Compare means/medians | Continuous | 2 independent | Welch's $t$-test | Mann-Whitney $U$ test |
| Compare means/medians | Continuous | 2 paired | Paired $t$-test | Wilcoxon signed-rank test |
| Compare means/medians | Continuous | $\ge 3$ groups | One-way ANOVA | Kruskal-Wallis test |
| Compare proportions | Binary / Categorical | $\ge 2$ groups | Chi-square ($\chi^2$) test | Fisher's exact test |

## ML Debugging Checklist
1. **Verify target leakage:** Check if any feature uses post-outcome information.
2. **Inspect baseline:** Compare against a dummy predictor and a simple regularized linear model.
3. **Audit slices:** Evaluate error rates across key user segments, dates, and missing-value rates.
4. **Check calibration:** Plot reliability curves before setting classification probability thresholds.

## References & Further Reading
* Zinkevich, M. — [*Rules of Machine Learning: Best Practices for ML Engineering*](https://developers.google.com/machine-learning/guides/rules-of-ml).
