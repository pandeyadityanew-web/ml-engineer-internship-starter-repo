# Cross-Validation Paired Comparison Methodology

**Models Compared (`train` split, `n = 17,500`, `685` positives, `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`):**

- **Baseline A:** `LogisticRegression(C=1.0, max_iter=1000, random_state=42)` with `TelemetryFeatureEngineer(enable_ratios=False, enable_log_transforms=False, enable_cyclical_time=False, enable_binned_interactions=True, enable_target_encoding=False, enable_group_aggregations=False)` (`notebooks/04_tuning.ipynb`, Cell 5).
- **Model B:** `LGBMClassifier(n_estimators=100, learning_rate=0.02, num_leaves=31, max_depth=-1, subsample=0.85, colsample_bytree=0.7, reg_alpha=0.1, reg_lambda=5.0, class_weight=None, random_state=42)` with `TelemetryFeatureEngineer(enable_group_aggregations=True)` (`notebooks/04_tuning.ipynb`, Cell 16).

## Paired Fold Differences

For each fold $k \in \{1, \dots, 5\}$, the paired difference is $d_k = M_{\text{LightGBM}, k} - M_{\text{LogReg}, k}$.

- **PR-AUC (`LightGBM - LogReg`):** $\bar{d} = -0.020366$, $s_d = 0.023094$
- **ROC-AUC (`LightGBM - LogReg`):** $\bar{d} = -0.002312$, $s_d = 0.005698$

## Confidence Interval Formula & Fold-Dependence Correction

In $K$-fold cross-validation ($K = 5$), the training sets of any two folds share $\frac{K - 2}{K - 1} = 75\%$ of their observations, inducing positive correlation across fold-level scores and differences. Treating the 5 fold differences as independent observations ($SE_{\text{naive}} = s_d / \sqrt{5}$) underestimates variance.

To account for fold overlap, we use **Nadeau & Bengio's (2003) corrected resampled $t$-interval**:

$$\text{SE}_{\text{corr}}(\bar{d}) = \sqrt{\frac{1}{K} + \frac{n_{\text{val}}}{n_{\text{train}}}} \cdot s_d = \sqrt{\frac{1}{5} + \frac{1}{4}} \cdot s_d = \sqrt{0.45} \cdot s_d$$

$$\text{CI}_{95\%} = \bar{d} \pm t_{0.975, \, df = K - 1} \cdot \text{SE}_{\text{corr}}(\bar{d})$$

where $t_{0.975, \, 4} = 2.776445$, $n_{\text{val}} = 3{,}500$, and $n_{\text{train}} = 14{,}000$ ($\frac{n_{\text{val}}}{n_{\text{train}}} = \frac{1}{4}$).

### Results

| Metric | Mean Diff ($\bar{d}$) | $s_d$ | $\text{SE}_{\text{corr}}$ | $\text{SE}_{\text{naive}}$ | $t$-stat ($df=4$) | $p$-value | 95% Nadeau–Bengio CI |
|---|---:|---:|---:|---:|---:|---:|---|
| **PR-AUC** | `-0.020366` | `0.023094` | `0.015492` | `0.010328` | `-1.3146` | `0.2589` | `[-0.063377, +0.022646]` |
| **ROC-AUC** | `-0.002312` | `0.005698` | `0.003822` | `0.002548` | `-0.6050` | `0.5778` | `[-0.012925, +0.008300]` |

### Assumptions & Interpretation

1. Assumes fold differences are approximately normally distributed with exchangeable correlation $\approx \frac{n_{\text{val}}}{n_{\text{train}} + n_{\text{val}}} = 0.20$; the Nadeau–Bengio corrected resampled $t$-interval is an approximation that uses the $t_{0.975,\,4}$ critical value with four degrees of freedom.
2. Both 95% confidence intervals span zero (`[-0.0634, +0.0226]` for PR-AUC; `[-0.0129, +0.0083]` for ROC-AUC), and both point estimates are slightly negative.
3. **Conclusion:** The CV evidence does **not** support a statistically significant improvement—nor any superiority—of `Tuned LightGBM + Group Aggregation` over `Logistic Regression + Binned & Interactions Only` on 5-fold CV.
