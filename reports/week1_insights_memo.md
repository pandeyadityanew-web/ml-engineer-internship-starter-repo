
# Week 1 — EDA Insights Memo

**Author:** Aditya
**Program:** Attenomy ML Engineering Internship
**Date:** 8 December 2026

## 1. Executive Summary

Week 1 focused on data cleaning and exploratory data analysis of 25,000 telemetry records. The cleaned dataset contains 14 columns. The training split contains 17,500 records: 16,815 normal and 685 anomalous, giving an anomaly prevalence of 3.91%.

Data cleaning addressed duplicate records, missing values, inconsistent categories and invalid session durations. EDA and statistical testing were performed on the training split to avoid data leakage.

## 2. Data Quality and Preprocessing

| Feature | Missing / Blank | Treatment |
|---|---:|---|
| session_duration_sec | 972 | Invalid values converted to missing; median imputation |
| client_tier | 809 | Mode imputation |
| error_code | 22,954 | Standardized to NO_ERROR |

The cleaned dataset contains 25,000 records, divided using stratified splitting:

| Split | Records | Percentage |
|---|---:|---:|
| Training | 17,500 | 70% |
| Validation | 3,750 | 15% |
| Testing | 3,750 | 15% |

Imputation statistics were calculated using training data only. The cleaned dataset has no remaining missing values and is stored in Snappy-compressed Parquet format.

## 3. EDA Findings and Hypothesis Testing

Key training-set observations:

- Median session duration: **130.60 seconds**
- Median latency: **70.60 ms**
- Median payload size: **16.52 KB**
- Highest observed channel anomaly rate: **web_app (4.03%)**
- Anomaly prevalence: **3.91%**

Five statistical hypotheses were tested at a significance level of 0.05:

| Test | Statistical Method | p-value | Result |
|---|---|---:|---|
| Latency vs anomaly | Mann–Whitney U | 0.267680 | Not significant |
| Channel vs anomaly | Chi-square | 0.822041 | Not significant |
| Error presence vs anomaly | Chi-square | 4.11 × 10⁻²⁹⁶ | Significant |
| Retry count vs anomaly | Mann–Whitney U | 5.23 × 10⁻¹⁶ | Significant |
| Payload size vs anomaly | Mann–Whitney U | 3.07 × 10⁻¹³ | Significant |

For error presence, the minimum expected frequency was 56.64, satisfying the Chi-square test assumption. The observed anomaly rate was 21.91% for records with errors compared with 2.29% for records without errors.

The results indicate statistically significant associations between anomaly status and error presence, retry count and payload size. Latency and channel did not show statistically significant associations in the tested training data.

## 4. Risks and Week 2 Plan

The dataset is imbalanced, so model evaluation should prioritize precision, recall, F1-score and PR-AUC rather than accuracy alone. Preprocessing must remain leakage-safe by fitting transformations only on training data.

Week 2 will focus on:

1. Logistic Regression baseline.
2. Random Forest and Gradient Boosting models.
3. Stratified cross-validation and imbalance handling.
4. Model evaluation, tuning and feature importance.

## 5. Final Assessment

Week 1 established the data-cleaning and EDA workflow, produced the cleaned dataset and documented five statistical tests across eight visualizations. The cleaning pipeline and utility functions are covered by the test suite.

**Status:** Gate 1 Cleared — Week 2: Baseline Model Development and Evaluation.
