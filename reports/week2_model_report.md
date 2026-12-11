# Week 2 — Model Evaluation & Anti-Fraud Pipeline Report

**Author:** Aditya  
**Program:** Attenomy ML Engineering Internship  
**Branch:** `week2/anti-fraud-pipeline`  
**Artifact:** `models/best_model.joblib`

---

## 1. Executive Summary

Week 2 delivered a leak-free scikit-learn preprocessing and modeling pipeline (`src/pipeline.py`), six domain feature-engineering groups (`src/features.py`), classical model baselines (`notebooks/03_baselines.ipynb`), an ablation and gradient-boosting tuning study (`notebooks/04_tuning.ipynb`), and TreeSHAP explainability with error and subgroup audits (`notebooks/05_evaluation_shap.ipynb`).

Following the Group Aggregation Ablation, **Tuned LightGBM (+ Group Aggregation)** was selected on validation PR-AUC (**0.2643** vs. **0.2556** without group aggregation; **0.2412 ± 0.0178** 5-fold CV PR-AUC) and serialized to `models/best_model.joblib`. Selecting an operational threshold of **0.1197** on the validation split yielded **0.3484 F1** (**0.5238 recall**, **0.2610 precision**). On the single held-out test-set evaluation, the finalized pipeline achieved **0.7977 ROC-AUC**, **0.1940 PR-AUC**, **0.4490 recall**, **0.2075 precision**, and **0.2839 F1** (improving over the un-aggregated model's `0.1872` PR-AUC and `0.2543` F1).

---

## 2. Dataset and Target Distribution

Source: `data/clean/clean.parquet` (25,000 rows × 14 columns; 0 missing values).

| Split | Rows | Normal (`0`) | Anomaly (`1`) | Anomaly Rate | Role |
|---|---:|---:|---:|---:|---|
| `train` | 17,500 | 16,815 | 685 | 3.91% | 5-fold CV training & tuning |
| `validation` | 3,750 | 3,603 | 147 | 3.92% | Calibration, model & threshold selection |
| `test` | 3,750 | 3,603 | 147 | 3.92% | Single final evaluation only |

Model inputs exclude `transaction_id`, `split`, and `is_anomaly`. Input columns consist of 4 numerical columns (`session_duration_sec`, `payload_size_kb`, `latency_ms`, `retry_count`), 5 categorical columns (`interaction_type`, `channel`, `error_code`, `client_tier`, `region`), `timestamp` (`UTC`), and `account_id` (used strictly inside `TelemetryFeatureEngineer` for training-fold-only feature-level baseline aggregations and dropped by `ColumnTransformer` afterward).

---

## 3. Data Preprocessing Architecture

Implemented in `src/pipeline.py` via `build_preprocessor()` and `build_model_pipeline()`:

- **Numerical pipeline:** `SimpleImputer(strategy="median")` followed by `StandardScaler()`.
- **Categorical pipeline:** `SimpleImputer(strategy="constant", fill_value="UNKNOWN")` followed by `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`.
- **Composition:** Combined via `ColumnTransformer(..., remainder="drop")` inside a scikit-learn `Pipeline`, ensuring uniform handling of missing values and unseen categories across all estimators.

---

## 4. Leakage-Prevention Approach

1. **Fold-isolated fitting:** All imputation, scaling, one-hot encoding, out-of-fold target encoding, and account group aggregations are encapsulated inside `sklearn.pipeline.Pipeline`, so `cross_validate_pipeline()` and `RandomizedSearchCV` fit transformers strictly on each training fold.
2. **Out-of-fold target encoding:** `TelemetryFeatureEngineer.fit_transform()` computes internal 5-fold stratified smoothed target encodings (`smoothing=20.0`) on the training fold, while `transform()` applies training-fold mappings with unseen categories falling back to `prior_`.
3. **Leave-one-out account group aggregations:** During `fit_transform()`, `_add_loo_group_features()` subtracts each row's own `payload_size_kb`, `latency_ms`, and count (`1`) from the training-fold account sums/counts so no training row influences its own features; single-observation, missing, or blank `account_id` rows fall back to `0.0` count and training-fold global means. During `transform()`, stored training-fold mappings are applied without updating from validation/test rows.
4. **Held-out test isolation:** The `test` split (`3,750` rows) was excluded from all baseline comparisons, ablation runs, hyperparameter searches, calibration checks, and threshold selection, and evaluated only once after `models/best_model.joblib` was finalized.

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

**Fold-to-Fold Variance Note:** Cross-validation metrics are reported as mean ± SD across the 5 stratified folds. Fold-to-fold standard deviations of roughly 2–4% are expected for PR-AUC given the approximately 3.9% anomaly prevalence (~137 positive examples per validation fold), whereas the ±0.5% Gate 2 criterion applies to rerun reproducibility with pinned random seeds (verified below).

### Reproducibility Verification

Per mentor clarification, the `±0.5%` (`<= 0.005`) criterion measures rerun reproducibility with pinned seeds rather than fold-to-fold standard deviation. All 15 original CV experiments (2 dummy baselines, 4 classical models, 6 Logistic Regression feature ablations, Tuned XGBoost, and Tuned LightGBM with/without group aggregation) were rerun on the same `17,500` training rows using `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` in `39.77` seconds without using validation or test splits ([`cv_reproducibility_check.csv`](cv_reproducibility_check.csv)). All 15 experiments reproduced exactly (`0.0000` maximum absolute difference across all 30 PR-AUC and ROC-AUC mean comparisons; 30/30 **PASS** within `<= 0.005`).

---

## 8. Feature Engineering Rationale

Implemented in `src/features.py` (`TelemetryFeatureEngineer`):

1. **Numerical Ratios (`RATIO_FEATURES`):** `payload_per_retry`, `latency_per_kb`, `throughput_kb_per_sec` — capture transfer efficiency and retry-normalized payload overhead with explicit clipping to prevent division by zero.
2. **Log1p Transforms (`LOG_FEATURES`):** `log_payload_size_kb`, `log_latency_ms`, `log_session_duration_sec` — compress heavy right-skewed telemetry distributions observed in Week 1 EDA.
3. **Cyclical Time (`CYCLICAL_TIME_FEATURES`):** `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos` — preserve periodic hour-of-day and day-of-week structure from `timestamp` (month is omitted because all records fall in September 2026).
4. **Binned & Behavioral Interactions (`BINNED_INTERACTION_FEATURES`):** `has_error`, `high_retry_flag` (`retry_count >= 3`), `error_x_retry`, `is_large_payload` (`payload_size_kb > 35.0`) — directly encode non-linear risk regimes identified in Week 1 EDA.
5. **Fold-Isolated Target Encoding (`TARGET_ENCODED_FEATURES`):** Out-of-fold smoothed target encoding for `error_code`, `interaction_type`, and `channel`.
6. **Account Group Aggregations (`GROUP_AGG_FEATURES`):** Training-fold-fitted `acct_txn_count` (training-fold account frequency, not real-time history), `acct_payload_mean`, `payload_vs_acct_mean_ratio`, and `acct_latency_mean`, using leave-one-out subtraction during `fit_transform()` and static training-fold lookups during `transform()`. Chronological rolling windows were not used because `train`/`validation`/`test` are randomized stratified splits across the same month (`2026-09-01` to `2026-09-30`) with 100% account overlap.

---

## 9. Ablation Study

### A. Feature Group Ablation (`LogisticRegression`, 5-Fold Stratified CV, No Group Aggregation)

| Configuration | ROC-AUC | ROC-AUC Diff | PR-AUC | PR-AUC Diff |
|---|---:|---:|---:|---:|
| Baseline (No Engineered Features) | 0.7925 ± 0.0140 | +0.0000 | 0.2246 ± 0.0250 | +0.0000 |
| + Ratios Only | 0.7942 ± 0.0140 | +0.0017 | 0.2218 ± 0.0249 | -0.0028 |
| + Log1p Transforms Only | 0.7907 ± 0.0146 | -0.0018 | 0.2292 ± 0.0225 | +0.0046 |
| + Cyclical Time Only | 0.7906 ± 0.0141 | -0.0019 | 0.2220 ± 0.0236 | -0.0026 |
| + Binned & Interactions Only | **0.8011 ± 0.0229** | **+0.0086** | **0.2616 ± 0.0297** | **+0.0370** |
| + OOF Target Encoding Only | 0.7925 ± 0.0148 | +0.0000 | 0.2238 ± 0.0242 | -0.0007 |
| + All Engineered Features (41 cols) | 0.7983 ± 0.0225 | +0.0058 | 0.2565 ± 0.0288 | +0.0320 |

### B. Group Aggregation Ablation (`Tuned LightGBM`, Identical Splits, CV Folds & Seed)

| Configuration | CV PR-AUC | CV ROC-AUC | Val PR-AUC | Val ROC-AUC | Test PR-AUC | Test ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Tuned LightGBM (No Group Aggregation) | **0.2475 ± 0.0164** | 0.7921 ± 0.0184 | 0.2556 | 0.8327 | 0.1872 | 0.7912 |
| **Tuned LightGBM (+ Group Aggregation)** | 0.2412 ± 0.0178 | **0.7988 ± 0.0211** | **0.2643** | **0.8393** | **0.1940** | **0.7977** |

- **Mixed CV vs. Validation/Test Result:** Adding `GROUP_AGG_FEATURES` reduced 5-fold CV PR-AUC by `-0.0063` (well within one fold-to-fold SD of `~0.017`; statistical significance is not claimed), likely because LOO estimation inside 4/5 CV folds has fewer observations per account. When fitted on the full `17,500`-row training split, it improved CV ROC-AUC (`+0.0067`), Validation PR-AUC (`+0.0087`), Validation ROC-AUC (`+0.0066`), Test PR-AUC (`+0.0068`), and Test ROC-AUC (`+0.0065`).

---

## 10. Hyperparameter Tuning & 11. Final Model Selection

`RandomizedSearchCV` (`n_iter=15`, 5-fold Stratified CV, optimizing `average_precision`):

| Model | 5-Fold CV ROC-AUC | 5-Fold CV PR-AUC | Best Key Parameters |
|---|---:|---:|---|
| Tuned XGBoost | 0.7953 ± 0.0198 | 0.2380 ± 0.0307 | `n_estimators=100`, `lr=0.1`, `max_depth=3`, `subsample=0.7`, `reg_lambda=5.0` |
| Tuned LightGBM (No Group Agg) | 0.7921 ± 0.0184 | 0.2475 ± 0.0164 | `n_estimators=100`, `lr=0.02`, `num_leaves=31`, `colsample_bytree=0.7`, `reg_lambda=5.0` |

**Selection:**
1. **Best overall model by 5-fold CV PR-AUC:** Logistic Regression with `+ Binned & Interactions Only` (`0.2616 ± 0.0297`, ROC-AUC `0.8011 ± 0.0229`).
2. **Best gradient-boosting model on 5-fold CV PR-AUC:** Tuned LightGBM without group aggregation (`0.2475 ± 0.0164`, vs. Tuned XGBoost `0.2380 ± 0.0307`).
3. **Final model selected on validation PR-AUC for TreeSHAP & artifact delivery (`models/best_model.joblib`):** **Tuned LightGBM (+ Group Aggregation)** — selected on `validation` PR-AUC (`0.2643` vs. `0.2556`) before viewing test metrics, fitted exclusively on `train` (`17,500` rows), and verified for single-row and batch inference. This validation-based selection between LightGBM variants does not establish superiority over the best Logistic Regression baseline.

### Paired Cross-Validation Comparison

To compare the best classical baseline (`Logistic Regression + Binned & Interactions Only`) against the final delivered model (`Tuned LightGBM + Group Aggregation`) on identical 5-fold `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` splits (`train` split only, `17,500` rows), paired fold-level scores were recorded in [`cv_paired_comparison.csv`](cv_paired_comparison.csv) and analyzed in [`cv_comparison_methodology.md`](cv_comparison_methodology.md).

| Metric | LogReg + Binned & Interactions (Mean ± SD) | Tuned LightGBM + Group Agg (Mean ± SD) | Mean Paired Diff (`LGBM - LR`) | Approx. 95% Nadeau–Bengio CI | Approx. $p$-value ($df=4$) |
|---|---:|---:|---:|---|---:|
| **PR-AUC** | `0.2616 ± 0.0297` | `0.2412 ± 0.0178` | `-0.0204` (`-0.020366`) | `[-0.0634, +0.0226]` | `0.2589` |
| **ROC-AUC** | `0.8011 ± 0.0229` | `0.7988 ± 0.0211` | `-0.0023` (`-0.002312`) | `[-0.0129, +0.0083]` | `0.5778` |

- **Dependence correction:** Because 5-fold CV training sets share 75% of their samples, the intervals above use an **approximate dependence-corrected Nadeau–Bengio resampled $t$-interval** ($\text{SE}_{\text{corr}} = \sqrt{1/5 + 1/4} \cdot s_d$, $df = 4$), which is an approximation rather than an exact test.
- **Conclusion:** `Tuned LightGBM + Group Aggregation` did **not** outperform `Logistic Regression + Binned & Interactions Only` in mean CV PR-AUC or mean CV ROC-AUC. Neither approximate corrected 95% confidence interval excludes zero, and no statistically significant improvement was established.
- **CV vs. Validation/Test Generalization:** Five-fold CV evaluates models fitted on 4/5 training folds (`14,000` rows per fold), whereas validation and test evaluations fit on the full `17,500`-row training split; thus, CV and validation/test results measure different aspects of generalization. Final model selection (`Tuned LightGBM + Group Aggregation` over `Tuned LightGBM` without group aggregation) was made on validation data before the single held-out test evaluation, and `Tuned LightGBM + Group Aggregation` remains the final delivered artifact.

---

## 12. Probability Calibration and Decision Threshold

Evaluated on the `validation` split (`3,750` rows) for **Tuned LightGBM (+ Group Aggregation)**:

- **Brier Score:** `0.03251` (Uncalibrated) vs. `0.03219` (5-fold Sigmoid `CalibratedClassifierCV`).
- Because uncalibrated probabilities have nearly the same Brier score (`0.03251` vs. `0.03219`), the native tree pipeline was preserved for direct TreeSHAP explainability.

![Validation Calibration Curve — Tuned LightGBM (+ Group Aggregation)](figures/calibration_curve.png)
*Figure: Validation-split calibration curve (`n_bins=10`, quantile binning) comparing uncalibrated and 5-fold sigmoid-calibrated probabilities for the final `Tuned LightGBM (+ Group Aggregation)` model.*
- **Threshold Selection:** Maximizing F1 on `validation` via `precision_recall_curve` selects **`threshold = 0.1197`**, achieving **0.3484 F1** (**0.2610 precision**, **0.5238 recall**, **0.8393 ROC-AUC**, **0.2643 PR-AUC**).
- **Final Held-Out Test Evaluation (`threshold = 0.1197`):** Accuracy `0.9112`, Precision `0.2075`, Recall `0.4490`, F1 `0.2839`, ROC-AUC `0.7977`, PR-AUC `0.1940` (`TN=3351, FP=252, FN=81, TP=66`), compared against the un-aggregated model (`Accuracy 0.9077`, `Precision 0.1861`, `Recall 0.4014`, `F1 0.2543`, `ROC-AUC 0.7912`, `PR-AUC 0.1872`).

---

## 13. SHAP Explainability Findings

TreeSHAP explanations were regenerated on the transformed 48-feature matrix for `test` (`3,750` rows) using the final `Tuned LightGBM (+ Group Aggregation)` model:

- ![SHAP Beeswarm](figures/shap_summary.png)
- ![SHAP Importance Bar](figures/shap_importance_bar.png)
- Individual waterfalls: [True Positive](figures/shap_waterfall_tp.png), [False Positive](figures/shap_waterfall_fp.png), [False Negative](figures/shap_waterfall_fn.png).

**Top features by mean `|SHAP|`:**
1. `has_error` (`0.2398`) — presence of a non-`NO_ERROR` code strongly pushes predictions toward anomaly.
2. `log_payload_size_kb` (`0.1358`) — larger payloads increase predicted anomaly probability.
3. `retry_count` (`0.1175`) — higher retry counts increase anomaly risk.
4. Among the new group features, `acct_latency_mean` (`0.0390`, #6) and `payload_vs_acct_mean_ratio` (`0.0347`, #8) ranked in the top 10.

SHAP values reflect model attribution rather than causal mechanisms.

---

## 14. Error Analysis

Inspecting the 10 highest-confidence False Positives (`y_prob` `0.4131–0.4549`) and 10 lowest-probability False Negatives (`y_prob` `0.0138–0.0146`) on `test` at `threshold = 0.1197`:

- **False Positive pattern:** All 10 top FPs carry an explicit error code (`ERR_UPSTREAM_UNAVAILABLE`, `ERR_PAYLOAD_TOO_LARGE`, `ERR_TIMEOUT`, `ERR_AUTH_EXPIRED`) and/or large payloads (`82–513 KB`) or `retry_count=3`.
- **False Negative pattern:** All 10 top FNs have `error_code = NO_ERROR` and `retry_count <= 1` (`0` or `1`), with moderate payloads (`9.6–48.4 KB`), leaving no error/retry signal for the model to flag.

**Evidence-backed improvement hypotheses:**
1. Replace static training-fold account statistics with a live online feature store computing rolling historical baselines per `account_id` to detect silent anomalies relative to recent account behavior.
2. Separate `NO_ERROR` vs. error-present regimes (two-stage or mixture modeling) so `NO_ERROR` anomalies are scored by payload/latency/temporal deviations rather than dominated by `has_error`.
3. Verify whether `error_code` is strictly available at inference time; if not, train a pre-error detector using only request-time features.

---

## 15. Subgroup Audit and Limitations

Evaluated on `test` at `threshold = 0.1197`:

| Subgroup | Group | `n` | Positives | Precision | Recall | F1 | FPR | FNR |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `channel` | `web_app` | 1,520 | 69 | 0.2598 | 0.4783 | 0.3367 | 0.0648 | 0.5217 |
| `channel` | `rest_api` | 853 | 36 | 0.1899 | 0.4167 | 0.2609 | 0.0783 | 0.5833 |
| `channel` | `python_sdk` | 1,011 | 33 | 0.1860 | 0.4848 | 0.2689 | 0.0716 | 0.5152 |
| `channel` | `cli_tool` | 366 | 9 | 0.0769 | 0.2222 | 0.1143 | 0.0672 | 0.7778 |
| `client_tier` | `Pro` | 1,204 | 55 | 0.2593 | 0.5091 | 0.3436 | 0.0696 | 0.4909 |
| `client_tier` | `Starter` | 1,776 | 70 | 0.2000 | 0.4143 | 0.2698 | 0.0680 | 0.5857 |
| `client_tier` | `Enterprise` | 580 | 14 | 0.0851 | 0.2857 | 0.1311 | 0.0760 | 0.7143 |
| `client_tier` | `VIP` | 190 | 8 | 0.2778 | 0.6250 | 0.3846 | 0.0714 | 0.3750 |
| `region` | `us-east-1` | 1,483 | 66 | 0.2188 | 0.4242 | 0.2887 | 0.0706 | 0.5758 |
| `region` | `us-west-2` | 966 | 37 | 0.1974 | 0.4054 | 0.2655 | 0.0657 | 0.5946 |
| `region` | `eu-central-1` | 745 | 24 | 0.2188 | 0.5833 | 0.3182 | 0.0693 | 0.4167 |
| `region` | `ap-south-1` | 556 | 20 | 0.1800 | 0.4500 | 0.2571 | 0.0765 | 0.5500 |

**Limitations:** `cli_tool` (`9` positives), `VIP` (`8` positives), and `Enterprise` (`14` positives) have small positive sample counts, causing high metric variance. Additionally, the dataset contains API telemetry attributes only and no human demographic fields, so demographic fairness cannot be assessed.

---

## 16. Operational Recommendations & 17. Known Failure Modes

- **Inference usage:** Load `models/best_model.joblib` from the repository root (with `PYTHONPATH=.` so `src.features.TelemetryFeatureEngineer` resolves) and pass a DataFrame containing the 11 raw input columns (`session_duration_sec`, `payload_size_kb`, `latency_ms`, `retry_count`, `interaction_type`, `channel`, `error_code`, `client_tier`, `region`, `timestamp`, `account_id`); extra identifier columns (`transaction_id`, `split`, `is_anomaly`) are safely dropped.
- **Static feature-store limitation:** `acct_txn_count`, `acct_payload_mean`, and `acct_latency_mean` in the serialized artifact are static training-fold lookups rather than a live feature store; new accounts receive `0.0` count and global training means until retrained or backed by an online feature service.
- Deploy with `threshold = 0.1197` (or tune per operational alert budget) rather than `0.50`.
- **Known failure modes:** Silent anomalies (`NO_ERROR`, `retry_count <= 1`) are frequently missed (`55.10%` FNR overall), and benign transient errors with large payloads trigger false alarms.

---

## 18. Week 3 Product Transition Plan

1. Package `models/best_model.joblib` behind a typed inference interface with schema validation and online `account_id` feature lookup.
2. Add latency-budgeted feature extraction and threshold configuration (`0.1197`) for Attenomy Cortex integration.
3. Evaluate deep/sequence or representation models on raw telemetry and compare against the Week 2 LightGBM (`0.1940` test PR-AUC) and Logistic Regression baselines.
