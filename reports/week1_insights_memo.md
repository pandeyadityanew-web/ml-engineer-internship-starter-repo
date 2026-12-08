# Week 1 — EDA Insights Memo

**Author:** Aditya  
**Program:** Attenomy ML Engineering Internship  
**Date:** 8 December 2026

## 1. Executive Summary

Week 1 focused on cleaning and exploratory analysis of 25,000 telemetry records across 13 source features. The cleaned dataset contains 14 columns, including the split label. The training split contains 17,500 records: 16,815 normal and 685 anomalous (3.91% anomaly prevalence).

Duplicate records, missing values, inconsistent categories and invalid session durations were addressed. EDA and all five hypothesis tests were performed on training data only.

## 2. Data Quality and Preprocessing

| Feature | Missing / Blank | Treatment |
|---|---:|---|
| session_duration_sec | 972 | Invalid values converted to missing; median imputation |
| client_tier | 809 | Mode imputation |
| error_code | 22,954 | Standardized to NO_ERROR |

The cleaned dataset was stratified into training (17,500; 70%), validation (3,750; 15%) and testing (3,750; 15%). Imputation statistics were calculated from training data only. The resulting Parquet file uses Snappy compression and contains no remaining missing values.

## 3. EDA Findings and Hypothesis Testing

Training-set observations:
- Median session duration: **130.60 seconds**
- Median latency: **70.60 ms**
- Median payload size: **16.52 KB**
- Highest observed channel anomaly rate: **web_app (4.03%)**
- Anomaly prevalence: **3.91%**

Five hypotheses were tested at alpha = 0.05:

| Hypothesis | Statistical method | p-value | Conclusion |
|---|---|---:|---|
| Latency vs anomaly | Mann-Whitney U | 0.267680 | Not significant |
| Channel vs anomaly | Chi-square | 0.822041 | Not significant |
| Error presence vs anomaly | Chi-square | 4.11 × 10⁻²⁹⁶ | Significant |
| Retry count vs anomaly | Mann-Whitney U | 5.23 × 10⁻¹⁶ | Significant |
| Payload size vs anomaly | Mann-Whitney U | 3.07 × 10⁻¹³ | Significant |

For H3, the minimum expected frequency was 56.64, satisfying the Chi-square expected-frequency assumption. The observed anomaly rate was 21.91% when an error was present and 2.29% when no error was present.

## 4. Interpretation and Week 2 Plan

Error presence, retry count and payload size showed statistically significant associations with anomaly status. Latency and channel did not show statistically significant associations in the training data. Statistical association does not establish causation or guarantee predictive usefulness.

The dataset is imbalanced. Week 2 evaluation should therefore consider precision, recall, F1-score and PR-AUC rather than accuracy alone. Planned work:
1. Establish a Logistic Regression baseline.
2. Train Random Forest and Gradient Boosting models.
3. Use stratified cross-validation and assess imbalance handling.
4. Evaluate, tune and inspect feature importance while preventing data leakage.

## 5. Final Assessment

Week 1 delivered the cleaned dataset, a training-only EDA notebook with eight captioned visualizations, five formal hypothesis tests, utility doctests and JSON loading support.

**Verification:** 8 pytest tests passed; 13 doctests passed; Ruff checks passed. The cleaning test includes an assertion verifying that missing/invalid session durations are imputed using the training-split median.

**Status:** Gate 1 Cleared — Week 2: Baseline Model Development and Evaluation.
