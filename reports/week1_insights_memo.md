# Week 1 — EDA Insights Memo

**Author:** Aditya  
**Program:** Attenomy ML Engineering Internship  
**Date:** 8 December 2026

## 1. Executive Summary

Week 1 focused on cleaning and exploratory analysis of 25,000 telemetry records across 13 source features. The cleaned dataset contains 14 columns, including the `split` label. The training split contains 17,500 records: 16,815 normal and 685 anomalous (3.91% anomaly prevalence).

Duplicate records, missing values, inconsistent categories and invalid session durations were addressed. EDA and all five hypothesis tests were performed on training data only.

## 2. Data Quality and Preprocessing

| Feature | Missing / Blank | Treatment |
|---|---:|---|
| `session_duration_sec` | 972 | Invalid values converted to missing; training-only median imputation |
| `client_tier` | 809 | Training-only mode imputation |
| `error_code` | 22,954 | Standardized to `NO_ERROR` |

The cleaned dataset was stratified into training (17,500; 70%), validation (3,750; 15%) and testing (3,750; 15%). Imputation statistics were calculated from training data only. The resulting Parquet file uses Snappy compression and contains no remaining missing values.

## 3. EDA Findings and Hypothesis Testing

Training-set observations:
- Median session duration: **130.60 seconds**
- Median latency: **70.60 ms**
- Median payload size: **16.52 KB**
- Highest observed channel anomaly rate: **web_app (4.03%)**
- Anomaly prevalence: **3.91%**

Five hypotheses were tested at a significance level of 0.05:

| Hypothesis | Statistical Method | Statistic | p-value | Conclusion |
|---|---|---:|---:|---|
| Latency vs anomaly | Mann-Whitney U | 5,615,481.00 | 0.267680 | Not significant |
| Channel vs anomaly | Chi-square | 0.91 | 0.822041 | Not significant |
| Error presence vs anomaly | Chi-square | 1,352.64 | 4.11 × 10⁻²⁹⁶ | Significant |
| Retry count vs anomaly | Mann-Whitney U | 4,871,360.00 | 5.23 × 10⁻¹⁶ | Significant |
| Payload size vs anomaly | Mann-Whitney U | 4,814,116.00 | 3.07 × 10⁻¹³ | Significant |

For error presence (H3), the minimum expected frequency was 56.64, satisfying the Chi-square expected-frequency assumption (and 70.65 for channel, H2). The observed anomaly rate was 21.91% when an error was present and 2.29% when no error was present.

## 4. Risks and Week 2 Plan

The dataset is imbalanced (3.91% anomaly prevalence). Model evaluation should therefore consider precision, recall, F1-score and PR-AUC rather than accuracy alone. Preprocessing must remain leakage-safe, with transformations fitted using training data only, and `error_code` availability at prediction time must be verified to avoid target leakage.

Planned work:
1. Establish a Logistic Regression baseline.
2. Train Random Forest and Gradient Boosting models.
3. Use stratified cross-validation and assess imbalance handling.
4. Evaluate, tune and inspect feature importance while preventing data leakage.

## 5. Final Assessment

Week 1 delivered:
- The cleaned dataset containing 25,000 records in Snappy-compressed Parquet format.
- A training-only EDA notebook with eight captioned visualizations.
- Five formal hypothesis tests with documented statistical conclusions.
- Utility doctests and JSON loading support.
- A train-only median imputation check in the cleaning test.

**Verification:** 8 pytest tests passed; 13 doctests passed; Ruff checks passed. The cleaning test independently verifies that missing or invalid session durations are imputed using the median calculated from the training split.

**Status:** Gate 1 Cleared — Week 2: Baseline Model Development and Evaluation.
