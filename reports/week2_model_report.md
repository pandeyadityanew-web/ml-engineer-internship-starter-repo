# Week 2 — Model Evaluation & Anti-Fraud Pipeline Report

**Author:** Aditya  
**Program:** Attenomy ML Engineering Internship  
**Branch:** `week2/anti-fraud-pipeline`  
**Artifact:** `models/best_model.joblib`

---

## 1. Executive Summary

Week 2 delivered a leak-free scikit-learn preprocessing and modeling pipeline (`src/pipeline.py`), five domain feature-engineering groups (`src/features.py`), classical model baselines (`notebooks/03_baselines.ipynb`), an ablation and gradient-boosting tuning study (`notebooks/04_tuning.ipynb`), and TreeSHAP explainability with error and subgroup audits (`notebooks/05_evaluation_shap.ipynb`).

On 5-fold Stratified CV, **Tuned LightGBM** achieved a PR-AUC of **0.2475 ± 0.0164** (vs. **0.0391** majority baseline and **0.2246 ± 0.0250** un-engineered Logistic Regression). Selecting an operational threshold of **0.1210** on the validation split yielded **0.3252 F1** (**0.4966 recall**, **0.2417 precision**). On the single held-out test-set evaluation, the finalized pipeline achieved **0.7912 ROC-AUC**, **0.1872 PR-AUC**, **0.4014 recall**, **0.1861 precision**, and **0.2543 F1**.

---

## 2. Dataset and Target Distribution

Source: `data/clean/clean.parquet` (25,000 rows × 14 columns; 0 missing values).

| Split | Rows | Normal (`0`) | Anomaly (`1`) | Anomaly Rate | Role |
|---|---:|---:|---:|---:|---|
| `train` | 17,500 | 16,815 | 685 | 3.91% | 5-fold CV training & tuning |
| `validation` | 3,750 | 3,603 | 147 | 3.92% | Calibration & threshold selection |
| `test` | 3,750 | 3,603 | 147 | 3.92% | Single final evaluation only |

Model inputs exclude `transaction_id`, `account_id`, `split`, and `is_anomaly`. Base features consist of 4 numerical columns (`session_duration_sec`, `payload_size_kb`, `latency_ms`, `retry_count`), 5 categorical columns (`interaction_type`, `channel`, `error_code`, `client_tier`, `region`), and `timestamp` (`UTC`).

---

## 3. Data Preprocessing Architecture

Implemented in `src/pipeline.py` via `build_preprocessor()` and `build_model_pipeline()`:

- **Numerical pipeline:** `SimpleImputer(strategy="median")` followed by `StandardScaler()`.
- **Categorical pipeline:** `SimpleImputer(strategy="constant", fill_value="UNKNOWN")` followed by `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`.
- **Composition:** Combined via `ColumnTransformer(..., remainder="drop")` inside a scikit-learn `Pipeline`, ensuring uniform handling of missing values and unseen categories across all estimators.

---

## 4. Leakage-Prevention Approach

1. **Fold-isolated fitting:** All imputation, scaling, one-hot encoding, and out-of-fold target encoding are encapsulated inside `sklearn.pipeline.Pipeline`, so `cross_validate_pipeline()` and `RandomizedSearchCV` fit transformers strictly on each training fold.
2. **Out-of-fold target encoding:** `TelemetryFeatureEngineer.fit_transform()` computes internal 5-fold stratified smoothed target encodings (`smoothing=20.0`) on the training fold, while `transform()` applies training-fold mappings with unseen categories falling back to `prior_`.
3. **Held-out test isolation:** The `test` split (`3,750` rows) was excluded from all baseline comparisons, ablation runs, hyperparameter searches, calibration checks, and threshold selection, and evaluated only once after `models/best_model.joblib` was finalized.

---

## 5. Dummy and Majority-Class Baselines

Evaluated with 5-fold Stratified CV on `train` (`seed=42`):

| Baseline | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Dummy (Stratified) | 0.9227 ± 0.0014 | 0.0361 ± 0.0173 | 0.0380 ± 0.0182 | 0.0370 ± 0.0177 | 0.4983 ± 0.0095 | 0.0393 ± 0.0008 |
| Dummy (Majority) | 0.9609 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.5000 ± 0.0000 | 0.0391 ± 0.0000 |

Majority-class prediction achieves 96.09% accuracy by predicting zero anomalies, confirming why PR-AUC and recall/F1 must govern model selection.

---

## 6. Classical Model Comparison & 7. Cross-Validation Results

5-fold Stratified CV on `train` (sorted by PR-AUC):

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression (L2) | 0.9609 ± 0.0011 | 0.5544 ± 0.2600 | 0.0263 ± 0.0111 | 0.0499 ± 0.0207 | 0.7925 ± 0.0140 | **0.2246 ± 0.0250** |
| Decision Tree (`max_depth=6`) | 0.9597 ± 0.0029 | 0.4616 ± 0.1430 | 0.1022 ± 0.0273 | 0.1656 ± 0.0421 | 0.7725 ± 0.0203 | 0.1877 ± 0.0220 |
| Random Forest (`balanced`) | 0.9536 ± 0.0012 | 0.3166 ± 0.0203 | 0.1591 ± 0.0140 | **0.2115 ± 0.0145** | 0.7752 ± 0.0271 | 0.1853 ± 0.0169 |
| KNN (`k=7`) | 0.9607 ± 0.0002 | 0.1000 ± 0.2236 | 0.0015 ± 0.0033 | 0.0029 ± 0.0064 | 0.6129 ± 0.0111 | 0.0706 ± 0.0085 |

All four classical models beat the dummy baselines on ROC-AUC and PR-AUC. Logistic Regression (L2) was the strongest classical baseline on ranking metrics (PR-AUC `0.2246`, ROC-AUC `0.7925`).

**CV Standard-Deviation (< 0.5%) Gate 2 Check:** Only `Accuracy` (`0.00%–0.29%`) satisfies a `< 0.5%` (`< 0.005`) fold-to-fold standard deviation. `Precision` (`2.03%–26.00%`), `Recall` (`0.33%–2.73%`), `F1` (`0.64%–4.21%`), `ROC-AUC` (`0.95%–2.71%`), and `PR-AUC` (`0.85%–2.50%`) exceed `0.5` percentage points across 5 folds—expected under class imbalance because each validation fold contains only ~`137` positive examples. This is flagged for mentor clarification on whether the `< 0.5%` criterion applies to accuracy only or to all ranking metrics.

---

## 8. Feature Engineering Rationale

Implemented in `src/features.py` (`TelemetryFeatureEngineer`):

1. **Numerical Ratios (`RATIO_FEATURES`):** `payload_per_retry`, `latency_per_kb`, `throughput_kb_per_sec` — capture transfer efficiency and retry-normalized payload overhead with explicit clipping to prevent division by zero.
2. **Log1p Transforms (`LOG_FEATURES`):** `log_payload_size_kb`, `log_latency_ms`, `log_session_duration_sec` — compress heavy right-skewed telemetry distributions observed in Week 1 EDA.
3. **Cyclical Time (`CYCLICAL_TIME_FEATURES`):** `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos` — preserve periodic hour-of-day and day-of-week structure from `timestamp` (month is omitted because all records fall in September 2026).
4. **Binned & Behavioral Interactions (`BINNED_INTERACTION_FEATURES`):** `has_error`, `high_retry_flag` (`retry_count >= 3`), `error_x_retry`, `is_large_payload` (`payload_size_kb > 35.0`) — directly encode non-linear risk regimes identified in Week 1 EDA.
5. **Fold-Isolated Target Encoding (`TARGET_ENCODED_FEATURES`):** Out-of-fold smoothed target encoding for `error_code`, `interaction_type`, and `channel`. Rolling account-level temporal windows were intentionally excluded because `account_id` overlaps across train/validation splits (`1,363` shared accounts), which would risk split leakage.

---

## 9. Ablation Study

Identical 5-fold Stratified CV using `LogisticRegression(C=1.0, max_iter=1000, random_state=42)`:

| Configuration | ROC-AUC | PR-AUC | PR-AUC Diff |
|---|---:|---:|---:|
| Baseline (No Engineered Features) | 0.7925 ± 0.0140 | 0.2246 ± 0.0250 | +0.0000 |
| + Ratios Only | 0.7942 ± 0.0140 | 0.2218 ± 0.0249 | -0.0028 |
| + Log1p Transforms Only | 0.7907 ± 0.0146 | 0.2292 ± 0.0225 | +0.0046 |
| + Cyclical Time Only | 0.7906 ± 0.0141 | 0.2220 ± 0.0236 | -0.0026 |
| + Binned & Interactions Only | **0.8011 ± 0.0229** | **0.2616 ± 0.0297** | **+0.0370** |
| + OOF Target Encoding Only | 0.7925 ± 0.0148 | 0.2238 ± 0.0242 | -0.0007 |
| + All Engineered Features | 0.7983 ± 0.0225 | 0.2565 ± 0.0288 | +0.0320 |

Binned & behavioral interactions (`has_error`, `high_retry_flag`, `error_x_retry`, `is_large_payload`) drove the largest gain (`+0.0370` PR-AUC), while combining all groups yielded `+0.0320` PR-AUC.

---

## 10. Hyperparameter Tuning & 11. Final Model Selection

`RandomizedSearchCV` (`n_iter=15`, 5-fold Stratified CV, optimizing `average_precision`) with all engineered features:

| Model | 5-Fold CV ROC-AUC | 5-Fold CV PR-AUC | Best Key Parameters |
|---|---:|---:|---|
| Tuned XGBoost | 0.7953 ± 0.0198 | 0.2380 ± 0.0307 | `n_estimators=100`, `lr=0.1`, `max_depth=3`, `subsample=0.7`, `reg_lambda=5.0` |
| **Tuned LightGBM** | 0.7921 ± 0.0184 | **0.2475 ± 0.0164** | `n_estimators=100`, `lr=0.02`, `num_leaves=31`, `colsample_bytree=0.7`, `reg_lambda=5.0` |

**Selection:**
1. **Best overall model by 5-fold CV PR-AUC:** Logistic Regression with `+ Binned & Interactions Only` (`0.2616 ± 0.0297`, ROC-AUC `0.8011 ± 0.0229`).
2. **Best gradient-boosting model:** Tuned LightGBM (`0.2475 ± 0.0164`, ROC-AUC `0.7921 ± 0.0184`), ahead of Tuned XGBoost (`0.2380 ± 0.0307`).
3. **Final model selected for TreeSHAP & artifact delivery (`models/best_model.joblib`):** Tuned LightGBM — selected as the strongest tree-based ensemble with the lowest CV variance (`±0.0164`), native TreeSHAP compatibility, and well-calibrated validation probabilities (`Brier = 0.03257`), while explicitly noting that linear Logistic Regression with binned interactions achieved higher CV PR-AUC (`0.2616`).

---

## 12. Probability Calibration and Decision Threshold

Evaluated on the `validation` split (`3,750` rows):

- **Brier Score:** `0.03257` (Uncalibrated LightGBM) vs. `0.03224` (5-fold Sigmoid `CalibratedClassifierCV`).
- **Validation PR-AUC:** `0.2556` (Uncalibrated) vs. `0.2574` (Sigmoid).
- Because the uncalibrated LightGBM probabilities are already well-calibrated (`Brier = 0.03257`), post-hoc calibration is not strictly required and the native tree pipeline was preserved for direct TreeSHAP explainability.
- **Threshold Selection:** At the default `0.50` threshold, validation recall is `0.0000` because predicted probabilities reflect the 3.91% base rate (`max < 0.50`). Maximizing validation F1 selects **`threshold = 0.1210`**, achieving **0.3252 F1** (**0.2417 precision**, **0.4966 recall**, **0.8327 ROC-AUC**).
- **Final Held-Out Test Evaluation (`threshold = 0.1210`):** Accuracy `0.9077`, Precision `0.1861`, Recall `0.4014`, F1 `0.2543`, ROC-AUC `0.7912`, PR-AUC `0.1872` (`TN=3345, FP=258, FN=88, TP=59`).
- **Validation-to-Test Generalization Note:** Both `validation` and `test` have identical anomaly prevalence (`3.92%`, `147` positives each) and similar predicted probability distributions (`median = 0.0160`; `p95 = 0.1476` val vs. `0.1443` test). However, `validation` had a higher anomaly rate among error-flagged rows (`24.84%` vs. `20.76%` in `test`) and `retry_count >= 3` rows (`21.33%` vs. `14.94%` in `test`), and fewer `NO_ERROR` anomalies (`2.03%` vs. `2.51%` in `test`), explaining why validation PR-AUC (`0.2556`) exceeded test PR-AUC (`0.1872`).

---

## 13. SHAP Explainability Findings

TreeSHAP explanations were computed on the transformed 44-feature matrix for `test` (`3,750` rows):

- ![SHAP Beeswarm](figures/shap_beeswarm.png)
- ![SHAP Importance Bar](figures/shap_importance_bar.png)
- Individual waterfalls: [True Positive](figures/shap_waterfall_tp.png), [False Positive](figures/shap_waterfall_fp.png), [False Negative](figures/shap_waterfall_fn.png).

**Top 3 features by mean `|SHAP|`:**
1. `has_error` (`0.2413`) — presence of a non-`NO_ERROR` code strongly pushes predictions toward anomaly.
2. `log_payload_size_kb` (`0.1436`) — larger payloads increase predicted anomaly probability.
3. `retry_count` (`0.1326`) — higher retry counts increase anomaly risk.

These align with Week 1 hypothesis tests (all three had `p < 1e-12`), though SHAP values reflect model attribution rather than causal mechanisms.

---

## 14. Error Analysis

Inspecting the 10 highest-confidence False Positives (`y_prob` `0.4191–0.4797`) and 10 lowest-probability False Negatives (`y_prob` `0.0142–0.0149`) on `test`:

- **False Positive pattern:** All 10 top FPs carry an explicit error code (`ERR_TIMEOUT`, `ERR_UPSTREAM_UNAVAILABLE`, `ERR_AUTH_EXPIRED`, `ERR_PAYLOAD_TOO_LARGE`) and/or large payloads (`82–513 KB`) or `retry_count=3`, which the model treats as strong anomaly indicators even when the session is normal.
- **False Negative pattern:** All 10 top FNs have `error_code = NO_ERROR` and `retry_count <= 1` (`0` or `1`), with moderate payloads (`9.5–75.4 KB`), leaving no error/retry signal for the model to flag.

**Evidence-backed improvement hypotheses:**
1. Incorporate account-level historical baselines (e.g., fold-safe rolling z-score of `payload_size_kb` relative to the account's normal traffic) to detect silent anomalies that lack `error_code` flags.
2. Separate `NO_ERROR` vs. error-present regimes (two-stage or mixture modeling) so `NO_ERROR` anomalies are scored by payload/latency/temporal deviations rather than dominated by `has_error`.
3. Investigate whether `error_code` is strictly available at inference time; if not, train a pre-error detector using only request-time features.

---

## 15. Subgroup Audit and Limitations

Evaluated on `test` at `threshold = 0.1210`:

| Subgroup | Group | `n` | Positives | Precision | Recall | F1 | FPR | FNR |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `channel` | `web_app` | 1,520 | 69 | 0.2424 | 0.4638 | 0.3184 | 0.0689 | 0.5362 |
| `channel` | `rest_api` | 853 | 36 | 0.1972 | 0.3889 | 0.2617 | 0.0698 | 0.6111 |
| `channel` | `python_sdk` | 1,011 | 33 | 0.1412 | 0.3636 | 0.2034 | 0.0746 | 0.6364 |
| `channel` | `cli_tool` | 366 | 9 | 0.0345 | 0.1111 | 0.0526 | 0.0784 | 0.8889 |
| `client_tier` | `Pro` | 1,204 | 55 | 0.2455 | 0.4909 | 0.3273 | 0.0722 | 0.5091 |
| `client_tier` | `Starter` | 1,776 | 70 | 0.1689 | 0.3571 | 0.2294 | 0.0721 | 0.6429 |
| `client_tier` | `Enterprise` | 580 | 14 | 0.0465 | 0.1429 | 0.0702 | 0.0724 | 0.8571 |
| `client_tier` | `VIP` | 190 | 8 | 0.3125 | 0.6250 | 0.4167 | 0.0604 | 0.3750 |
| `region` | `us-east-1` | 1,483 | 66 | 0.2114 | 0.3939 | 0.2751 | 0.0685 | 0.6061 |
| `region` | `us-west-2` | 966 | 37 | 0.1852 | 0.4054 | 0.2542 | 0.0710 | 0.5946 |
| `region` | `eu-central-1` | 745 | 24 | 0.1791 | 0.5000 | 0.2637 | 0.0763 | 0.5000 |
| `region` | `ap-south-1` | 556 | 20 | 0.1304 | 0.3000 | 0.1818 | 0.0746 | 0.7000 |

**Limitations:** `cli_tool` (`9` positives), `VIP` (`8` positives), and `Enterprise` (`14` positives) have small positive sample counts, causing high metric variance. Additionally, the dataset contains API telemetry attributes only and no human demographic fields, so demographic fairness cannot be assessed.

---

## 16. Operational Recommendations & 17. Known Failure Modes

- **Inference usage:** Load `models/best_model.joblib` from the repository root (with `PYTHONPATH=.` so `src.features.TelemetryFeatureEngineer` resolves) and pass a DataFrame containing the 10 raw input columns (`session_duration_sec`, `payload_size_kb`, `latency_ms`, `retry_count`, `interaction_type`, `channel`, `error_code`, `client_tier`, `region`, `timestamp`); extra identifier columns are safely dropped.
- Deploy with `threshold = 0.1210` (or tune per operational alert budget) rather than `0.50`.
- Monitor `error_code` distribution drift and alert volume (`~7%` FPR at `0.1210`).
- **Known failure modes:** Silent anomalies (`NO_ERROR`, `retry_count <= 1`) are frequently missed (`59.86%` FNR overall), and benign transient errors with large payloads trigger false alarms.

---

## 18. Week 3 Product Transition Plan

1. Package `models/best_model.joblib` behind a typed inference interface with schema validation.
2. Add latency-budgeted feature extraction and threshold configuration for Attenomy Cortex integration.
3. Evaluate deep/sequence or representation models on raw telemetry and compare against the Week 2 LightGBM (`0.1872` test PR-AUC) and Logistic Regression baselines.
