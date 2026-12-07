# Executive Insights Memo — Week 1 EDA Findings

**Author:** ML Engineering Intern  
**Program:** Attenomy ML Engineering Internship  
**Date:** 7 December 2026  
**Reviewed by:** Saad

## 1. Executive Summary

The Week 1 analysis examined 25,000 telemetry records across 13 original features. The cleaned dataset contains 14 columns, including the newly created `split` column.

The training split contains 17,500 records, including 685 anomalous transactions (3.91%) and 16,815 normal transactions. This indicates significant class imbalance.

Data cleaning addressed duplicate records, inconsistent categorical formatting, missing values, and invalid negative session durations. Exploratory Data Analysis was performed on the training split to avoid using validation and test data during exploratory analysis.

Statistical tests found no significant relationship between latency and anomaly status or between channel and anomaly status within the training split.

## 2. Data Quality & Preprocessing

| Feature | Raw Missing / Blank Values | Treatment |
|---|---:|---|
| `session_duration_sec` | 972 | Invalid negatives converted to missing; median imputation |
| `client_tier` | 809 | Mode imputation |
| `error_code` | 22,954 | Standardized to `NO_ERROR` |

Blank error codes represented successful executions. Extreme positive latency and duration values were retained.

### Stratified Data Split

| Dataset | Records | Percentage |
|---|---:|---:|
| Training | 17,500 | 70% |
| Validation | 3,750 | 15% |
| Testing | 3,750 | 15% |
| **Total** | **25,000** | **100%** |

The cleaned Parquet dataset contains all 25,000 records, with a `split` column identifying each partition. Imputation statistics were calculated using training