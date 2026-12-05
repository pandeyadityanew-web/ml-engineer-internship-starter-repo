# Executive Insights Memo — Week 1 EDA Findings

**Author:** ML Engineering Intern | **Program:** Attenomy ML Engineering Internship  
**Date:** 5 December 2026 | **Reviewed by:** Pending Review

## 1. Executive Summary

The Week 1 analysis examined 25,000 telemetry transactions across 13 features. The dataset contains 979 anomalous transactions (3.92%) and 24,021 normal transactions (96.08%), indicating significant class imbalance.

Data cleaning addressed missing values, inconsistent categorical formatting, and invalid negative session durations. Statistical analysis identified a significant difference in latency distributions between normal and anomalous transactions, but no significant association between channel and anomaly status.

The cleaned dataset is ready for baseline model development, subject to leakage-safe preprocessing.

## 2. Data Quality & Preprocessing

| Feature | Raw Missing / Blank Values | Treatment |
|---|---:|---|
| `session_duration_sec` | 972 | Invalid negatives converted to missing; median imputation |
| `client_tier` | 809 | Mode imputation |
| `error_code` | 22,954 | Standardized to `NO_ERROR` |

Blank error codes represented successful executions. Extreme positive latency and duration values were retained.

**Stratified split:**

| Training | Validation | Testing |
|---:|---:|---:|
| 17,500 (70%) | 3,750 (15%) | 3,750 (15%) |

Imputation statistics were calculated using training data only. The cleaned Parquet dataset contains all 25,000 records, has zero remaining missing values, and uses Snappy compression. Individual splits were not saved separately.

## 3. Statistical Findings

**Test 1: Channel vs Anomaly Status — Chi-Square Test**

- H0: Channel and anomaly status are independent.
- Statistic: 2.1158 | df: 3 | p-value: 0.5487
- Cramér's V: 0.0092

**Conclusion:** No statistically significant association was observed at the 5% significance level.

**Test 2: Latency vs Anomaly Status — Mann–Whitney U Test**

- H0: Normal and anomalous transactions have the same latency distribution.
- U statistic: 11,225,854.50 | p-value: 0.0162
- Normal median: 70.60 ms | Anomaly median: 73.00 ms

**Conclusion:** The latency distributions differ significantly. However, the median difference is only 2.40 ms, so practical predictive value requires further evaluation.

## 4. Operational Risks

- **Class imbalance:** Anomalies represent only 3.92% of records. Evaluate precision, recall, F1-score and PR-AUC rather than relying on accuracy.
- **Data leakage:** Fit learned preprocessing exclusively on training data. Use sklearn Pipelines and ColumnTransformers.
- **Feature relationships:** Strongest numerical feature correlation was approximately 0.011. Correlations with the target were weak: retry count (0.102), payload size (0.094), and latency (0.041).

## 5. Week 2 Modeling Plan

Develop and compare:

1. Logistic Regression — interpretable baseline.
2. Random Forest — nonlinear classifier.
3. Gradient Boosting — ensemble comparison.

Implement leakage-safe preprocessing, stratified cross-validation, class-imbalance handling, hyperparameter tuning, and feature importance analysis. Prioritize recall and PR-AUC while monitoring false positives.

## 6. Final Assessment

Week 1 established the data preparation and EDA foundation. The cleaned dataset contains 25,000 records across 13 features with zero remaining missing values. All seven existing utility tests passed, and Ruff checks passed.

**Status:** Week 1 Completed.  
**Next Milestone:** Week 2 — Baseline Model Development and Evaluation.