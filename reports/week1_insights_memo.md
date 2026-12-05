# Executive Insights Memo — Week 1 EDA Findings

**Author:** ML Engineering Intern  
**Program:** Attenomy ML Engineering Internship  
**Reviewed by:** Pending review  
**Date:** 5 December 2026

---

## 1. Executive Summary

The Week 1 audit examined 25,000 telemetry transactions across 13 features to assess data quality, identify anomaly patterns, and establish readiness for classical machine learning. The dataset contains 979 anomalous transactions, representing 3.92% of the observations, indicating significant class imbalance. Data quality issues included missing session durations, missing client-tier values, inconsistent channel casing, and negative session-duration values. The `error_code` field contained many blank values that were interpreted as successful executions rather than missing information. Negative durations were converted to missing values and imputed using the training-set median. Two statistical tests were conducted. The Mann–Whitney U test identified a statistically significant difference in latency distributions between normal and anomalous transactions (p = 0.0162), while the chi-square test found no significant association between channel and anomaly status (p = 0.5487). Week 2 should prioritize leakage-safe preprocessing, class-imbalance handling, feature analysis, and baseline model evaluation using logistic regression and tree-based classifiers.

## 2. Dataset Hygiene & Anomaly Audit

### Completeness

The raw dataset contained the following missing values:

| Feature | Missing values |
|---|---:|
| `session_duration_sec` | 972 |
| `client_tier` | 809 |
| `error_code` | 22,954 |

The high number of blank `error_code` values was treated as a semantic property of successful transactions. These values were standardized to `NO_ERROR`, rather than treated as unknown data.

Channel and other categorical fields were normalized for consistent formatting.

### Outlier Mitigation

- Negative session-duration values were considered invalid and converted to missing values.
- Missing session durations were imputed using the median calculated from the training split (130.60 seconds).
- Missing `client_tier` values were imputed using the training-set mode (`Starter`).
- Extreme positive latency and session-duration values were retained rather than arbitrarily removed or capped.

No explicit winsorization or removal of extreme positive values was performed.

### Data Leakage Safeguards

The dataset was divided using stratified sampling:

- Training: 17,500 rows (70%)
- Validation: 3,750 rows (15%)
- Testing: 3,750 rows (15%)

The median and mode used for imputation were calculated from the training split. However, deterministic cleaning and normalization operations were performed before splitting. The exported Parquet file contains the combined cleaned dataset; the individual splits were not persisted as separate files.

For Week 2, preprocessing must be fitted exclusively on training data and applied consistently to validation and test data. Ideally, this should be implemented through an sklearn Pipeline.

## 3. Core Statistical Findings & Hypothesis Testing

### Hypothesis 1: Channel and Anomaly Status

**Test:** Chi-Square Test of Independence

- H0: Channel and anomaly status are independent.
- H1: Channel and anomaly status are associated.
- Chi-square statistic: 2.1158
- Degrees of freedom: 3
- P-value: 0.5487
- Cramér's V: 0.0092

**Conclusion:** No statistically significant association was observed between channel and anomaly status at the 5% significance level. The very small Cramér's V also indicates a negligible association in this dataset.

Observed anomaly rates by channel:

| Channel | Anomaly rate |
|---|---:|
| Web App | 4.07% |
| REST API | 4.00% |
| CLI Tool | 3.89% |
| Python SDK | 3.65% |

### Hypothesis 2: Latency Distribution Differences

**Test:** Mann–Whitney U Test

- H0: Normal and anomalous transactions have the same latency distribution.
- H1: Their latency distributions differ.
- U statistic: 11,225,854.50
- P-value: 0.0162
- Normal median latency: 70.60 ms
- Anomaly median latency: 73.00 ms

**Conclusion:** A statistically significant difference was observed between the latency distributions at the 5% significance level. However, the median difference is relatively small (2.40 ms), so practical predictive usefulness must be evaluated during model development.

## 4. Operational Risks & Mitigation for Week 2

### Target Imbalance

The dataset contains 979 anomalous transactions (3.92%) and 24,021 normal transactions (96.08%).

This imbalance may cause models to favor the majority class. Recommended approaches include:

- Evaluating `class_weight='balanced'` for logistic regression and compatible tree models.
- Comparing precision, recall, F1-score, PR-AUC and ROC-AUC.
- Experimenting with resampling techniques only within training folds.
- Selecting classification thresholds based on the desired precision-recall trade-off.

Accuracy alone should not be used as the primary evaluation metric.

### Collinearity Risk

The numerical correlation matrix showed no meaningful linear correlation between the independent numerical features. The strongest correlation among these features was 0.011 between payload size and retry count.

The strongest correlations with the anomaly target were retry count (0.102) and payload size (0.094), both indicating weak positive linear relationships.

No features were excluded based on multicollinearity during Week 1. Feature importance and additional relationships will be investigated during Week 2 model development.

### Model Readiness

The cleaned dataset has been exported successfully to:

`data/clean/clean.parquet`

All 25,000 rows and 13 columns are present, with no remaining missing values. The seven existing utility tests pass successfully.

The dataset is suitable for exploratory baseline development. Before formal model evaluation, the train, validation and test splits should be persisted separately or reproducibly recreated, and all learned preprocessing must remain training-only.

**Recommended Week 2 models:**
1. Logistic Regression — interpretable baseline.
2. Random Forest — nonlinear tree-based baseline.
3. Gradient Boosting — additional ensemble comparison.

Model selection should prioritize anomaly detection performance, especially recall and PR-AUC, while monitoring false-positive rates.