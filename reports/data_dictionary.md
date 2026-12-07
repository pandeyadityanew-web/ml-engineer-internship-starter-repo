# Data Governance Dictionary: Attenomy Transaction Anomaly Benchmark

**Schema Version:** 1.1.0  
**Dataset Size:** 25,000 records × 14 columns  
**Target Variable:** `is_anomaly` (Binary: 0 = Normal, 1 = Anomalous)

| Column Name | Data Type | Null Policy | Description | Allowable Range / Categories |
|---|---|---|---|---|
| `transaction_id` | String | Disallow | Unique transaction identifier | TRX_ followed by a numeric identifier |
| `account_id` | String | Disallow | Identifier of the associated account | ACT_ followed by a numeric identifier |
| `timestamp` | Datetime (UTC) | Disallow | Timestamp of the transaction or interaction | 2026-09-01 to 2026-09-30 (UTC) |
| `interaction_type` | String | Disallow | Type of application interaction | `agent_orchestration`, `api_query`, `batch_sync`, `doc_extraction`, `model_inference` |
| `channel` | String | Disallow | Channel through which the interaction was initiated | `cli_tool`, `python_sdk`, `rest_api`, `web_app` |
| `session_duration_sec` | Float64 | Training-set Median (130.60 sec) | Duration of the interaction session | Observed: 6.8 to 833.4; negative values treated as invalid |
| `payload_size_kb` | Float64 | No missing values observed | Transaction payload size in KB | Observed: 0.31 to 917.07 KB |
| `latency_ms` | Float64 | No missing values observed | Processing or response latency | Observed: 10.0 to 4706.1 ms |
| `retry_count` | Integer (Int64) | No missing values observed | Number of transaction retries | Observed: 0 to 7 |
| `error_code` | String | `NO_ERROR` | Error identifier; blank successful-execution values are standardized | `ERR_AUTH_EXPIRED`, `ERR_PAYLOAD_TOO_LARGE`, `ERR_RATE_LIMIT`, `ERR_TIMEOUT`, `ERR_UPSTREAM_UNAVAILABLE`, `NO_ERROR` |
| `client_tier` | String | Training-set Mode (`Starter`) | Subscription or service tier | `Enterprise`, `Pro`, `Starter`, `VIP` |
| `region` | String | No missing values observed | Cloud or service deployment region | `ap-south-1`, `eu-central-1`, `us-east-1`, `us-west-2` |
| `is_anomaly` | Integer (Int64) | Disallow | Ground-truth binary anomaly classification label | 0 = Normal, 1 = Anomalous |
| `split` | String | Disallow | Identifies the dataset partition assigned during stratified splitting | `train`, `validation`, `test` |

## Data Governance Notes

1. **Primary identifier:** `transaction_id` is unique per transaction and should not be used directly as a predictive feature.
2. **Account identifier:** `account_id` should be handled carefully during account-level feature engineering to prevent leakage.
3. **Timestamp normalization:** All timestamps are stored in UTC.
4. **Invalid values:** Negative session durations are converted to missing values before imputation.
5. **Missing-value treatment:** Session duration is imputed using the training-set median, while client tier is imputed using the training-set mode.
6. **Semantic missing values:** Blank `error_code` values representing successful executions are standardized to `NO_ERROR`.
7. **Categorical normalization:** Inconsistent categorical casing and formatting are standardized.
8. **Target protection:** `is_anomaly` must be excluded from the input feature matrix during model training.
9. **Class imbalance:** The dataset contains 979 anomalous records (3.916%) and 24,021 normal records (96.084%). Evaluation should not rely on accuracy alone.
10. **Leakage prevention:** Imputation statistics, encoders and scalers must be fitted exclusively on training data.
11. **Data partitioning:** The `split` column identifies training, validation and testing records. The partitions contain 17,500, 3,750 and 3,750 records respectively.

## Dataset Validation Summary

| Validation Metric | Result |
|---|---|
| Total records | 25,000 |
| Total columns | 14 |
| Original features | 13 |
| Additional partition column | 1 (`split`) |
| Training records | 17,500 |
| Validation records | 3,750 |
| Test records | 3,750 |
| Missing values after cleaning | 0 |
| Unique transaction IDs | 25,000 |
| Unique accounts | 1,501 |
| Normal records | 24,021 |
| Anomalous records | 979 |
| Anomaly prevalence | 3.916% |
| Timestamp timezone | UTC |
| Storage format | Apache Parquet |
| Compression | Snappy |

**Conclusion:** The cleaned Attenomy telemetry dataset contains 25,000 records and 14 columns, including 13 original features and a partition identifier. Data types, observed categories, missing-value policies, target semantics and dataset partitions are documented to support reproducible downstream machine learning workflows.