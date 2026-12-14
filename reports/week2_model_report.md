# Week 2 — Model Evaluation & Anti-Fraud Pipeline Report

**Author:** Aditya | **Program:** Attenomy ML Engineering Internship | **Branch:** `week2/anti-fraud-pipeline` | **Artifact:** `models/best_model.joblib`

## 1. Executive Summary & 2. Dataset Distribution

Week 2 delivered a leak-free scikit-learn pipeline (`src/pipeline.py`), domain feature engineering (`src/features.py`), classical baselines (`notebooks/03_baselines.ipynb`), ablation and gradient-boosting tuning (`notebooks/04_tuning.ipynb`), and TreeSHAP, error, and subgroup audits (`notebooks/05_evaluation_shap.ipynb`).

Source: `data/clean/clean.parquet` (25,000 rows × 14 columns; 0 nulls; 0 duplicate `transaction_id`). Model inputs exclude `transaction_id`, `split`, and `is_anomaly`, using 4 numerical columns (`session_duration_sec`, `payload_size_kb`, `latency_ms`, `retry_count`), 5 categorical columns (`interaction_type`, `channel`, `error_code`, `client_tier`, `region`), `timestamp` (`UTC`), and `account_id` (used only inside `TelemetryFeatureEngineer` for training-fold feature aggregations and dropped afterward).

| Split | Rows | Normal (`0`) | Anomaly (`1`) | Anomaly Rate | Role |
|---|---:|---:|---:|---:|---|
| `train` | 17,500 | 16,815 | 685 | 3.91% | 5-fold CV training & tuning |
| `validation` | 3,750 | 3,603 | 147 | 3.92% | Calibration, model & threshold selection |
| `test` | 3,750 | 3,603 | 147 | 3.92% | Descriptive held-out evaluation (see Section 3–4) |

Following the Group Aggregation Ablation, **Tuned LightGBM (+ Group Aggregation)** was selected on validation PR-AUC (**0.2643** vs. **0.2556**; 5-fold CV **0.2412 ± 0.0178**) and serialized to `models/best_model.joblib` (uncalibrated). At the validation-selected threshold (**0.1197**), the held-out `test` evaluation achieved **0.1940 PR-AUC**, **0.7977 ROC-AUC**, **0.2839 F1**, **0.4490 recall**, **0.2075 precision**, and **0.9112 accuracy** (`TN=3351, FP=252, FN=81, TP=66`), vs. `0.1872` PR-AUC and `0.2543` F1 for the un-aggregated model (descriptive `test` metrics, not an independent one-shot estimate).

- **Acceptance Status Summary:** Statistical significance vs. baseline: **not demonstrated** (`p = 0.0701` vs. plain LogReg; `p = 0.2589` vs. LogReg + Binned). Gate 2 CV SD (`< 0.5%`): **not met literally** (PR-AUC SD `1.78%–2.97%`, though Task 2.1 `±0.5%` rerun reproducibility passed). Test-set one-time requirement: **not met** (prior `04_tuning` versions and `05_evaluation_shap` accessed `test`). Engineered-feature lift: **partial, not universal** (`Binned & Interactions` lifted LogReg `+0.0370` PR-AUC; ratios, cyclical time, and OOF TE were slightly negative alone).

## 3. Preprocessing & 4. Leakage Prevention

- **Architecture (`src/pipeline.py`):** `build_preprocessor()` and `build_model_pipeline()` compose `ColumnTransformer(remainder="drop")` inside `Pipeline`: numerical columns receive `SimpleImputer(strategy="median")` + `StandardScaler()`; categorical columns receive `SimpleImputer(strategy="constant", fill_value="UNKNOWN")` + `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`.
- **Leakage controls & test-set disclosure:** `cross_validate_pipeline()` clones the full `Pipeline` per fold (`clone(pipeline)`), fitting all preprocessing and feature engineering strictly on each training fold; `TelemetryFeatureEngineer.fit_transform()` uses internal 5-fold OOF target encoding (`smoothing=20.0`, unseen -> `prior_`) and leave-one-out (`_add_loo_group_features()`) account aggregations (missing/blank/single-row `account_id` -> `0.0` count & global training means), while `transform()` applies static training-fold mappings only. Earlier versions of `notebooks/04_tuning.ipynb` evaluated both the un-aggregated model (Cell 14) and group-aggregation configurations (Cell 16) on `test`, and `notebooks/05_evaluation_shap.ipynb` uses `test` for TreeSHAP, error analysis, and subgroup analysis; `notebooks/04_tuning.ipynb` now isolates `test` loading/evaluation to Section 7 (`Cell 20`), but reported `test` metrics remain descriptive rather than an independent one-shot estimate. The chronology of why group aggregation was introduced is **UNKNOWN** from Git history (`0f09295` preceded `4a94791`).

## 5. Baselines, 6. Classical Models & 7. 5-Fold CV Results (`train`, `n = 17,500`, `SEED = 42`)

| Model | Accuracy | Precision | Recall | F1 (`t=0.5`) | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Dummy (Stratified) | 0.9227 ± 0.0014 | 0.0361 ± 0.0173 | 0.0380 ± 0.0182 | 0.0370 ± 0.0177 | 0.4983 ± 0.0095 | 0.0393 ± 0.0008 |
| Dummy (Majority) | 0.9609 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.5000 ± 0.0000 | 0.0391 ± 0.0000 |
| Logistic Regression (L2) | 0.9609 ± 0.0011 | 0.5544 ± 0.2600 | 0.0263 ± 0.0111 | 0.0499 ± 0.0207 | 0.7925 ± 0.0140 | **0.2246 ± 0.0250** |
| Decision Tree (`max_depth=6`) | 0.9597 ± 0.0029 | 0.4616 ± 0.1430 | 0.1022 ± 0.0273 | 0.1656 ± 0.0421 | 0.7725 ± 0.0203 | 0.1877 ± 0.0220 |
| Random Forest (`balanced`) | 0.9536 ± 0.0012 | 0.3166 ± 0.0203 | 0.1591 ± 0.0140 | **0.2115 ± 0.0145** | 0.7752 ± 0.0271 | 0.1853 ± 0.0169 |
| KNN (`k=7`) | 0.9607 ± 0.0002 | 0.1000 ± 0.2236 | 0.0015 ± 0.0033 | 0.0029 ± 0.0064 | 0.6129 ± 0.0111 | 0.0706 ± 0.0085 |

- **Fold-to-Fold Variance & Reproducibility:** Fold-to-fold SDs of ~2–4% are expected for PR-AUC at ~3.9% prevalence (~137 positives/fold). Distinguishing the two roadmap statements: **Task 2.1** requires rerun reproducibility within `±0.5%`, whereas **Gate 2** states CV SD `< 0.5%`. Rerun reproducibility (`<= 0.005`) was **achieved** (`15/15` experiments / `30/30` comparisons in [`cv_reproducibility_check.csv`](cv_reproducibility_check.csv), `0.0000` max diff across 4-decimal CSV values in `39.77s`), whereas the literal Gate 2 CV SD `< 0.5%` criterion was **not met** (`1.78%–2.97%` PR-AUC SD).

## 8. Feature Engineering & 9. Ablation Studies

Six groups in `src/features.py` (`TelemetryFeatureEngineer`): (1) **Ratios** (`payload_per_retry`, `latency_per_kb`, `throughput_kb_per_sec`), (2) **`log1p` transforms**, (3) **Cyclical time** (`hour`/`dow` sin/cos), (4) **Binned interactions** (`has_error`, `high_retry_flag`, `error_x_retry`, `is_large_payload`), (5) **OOF target encoding** (`error_code`, `interaction_type`, `channel`), and (6) **LOO account group aggregations** (`acct_txn_count` [training-fold frequency, not live history], `acct_payload_mean`, `payload_vs_acct_mean_ratio`, `acct_latency_mean`; rolling windows omitted due to 100% account overlap across randomized splits). **Collinearity limitation (`train`):** raw numeric features have max `|corr| = 0.0209`, whereas engineered numeric features reach max `|corr| = 0.9934` (`has_error` vs. `error_code_te`).

| A. Feature Group Ablation (`LogReg`, 5-Fold Stratified CV) | ROC-AUC | ROC-AUC Diff | PR-AUC | PR-AUC Diff |
|---|---:|---:|---:|---:|
| Baseline (No Engineered Features) | 0.7925 ± 0.0140 | +0.0000 | 0.2246 ± 0.0250 | +0.0000 |
| + Ratios Only / + Log1p Only / + Cyclical Time Only | 0.7942 / 0.7907 / 0.7906 | +0.0017 / -0.0018 / -0.0019 | 0.2218 / 0.2292 / 0.2220 | -0.0028 / +0.0046 / -0.0026 |
| + Binned & Interactions Only | **0.8011 ± 0.0229** | **+0.0086** | **0.2616 ± 0.0297** | **+0.0370** |
| + OOF Target Encoding Only / + All 41 Cols | 0.7925 / 0.7983 | +0.0000 / +0.0058 | 0.2238 / 0.2565 | -0.0007 / +0.0320 |

| B. Group Aggregation Ablation (`Tuned LightGBM`) | CV PR-AUC | CV ROC-AUC | Val PR-AUC | Val ROC-AUC | Test PR-AUC | Test ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Tuned LightGBM (No Group Aggregation) | **0.2475 ± 0.0164** | 0.7921 ± 0.0184 | 0.2556 | 0.8327 | 0.1872 | 0.7912 |
| **Tuned LightGBM (+ Group Aggregation)** | 0.2412 ± 0.0178 | **0.7988 ± 0.0211** | **0.2643** | **0.8393** | **0.1940** | **0.7977** |

| C. `error_code` Ablation (`Tuned LightGBM + Group Agg`, `train` CV) | Features | CV PR-AUC | CV ROC-AUC | CV F1 (`t=0.5`) |
|---|---:|---:|---:|---:|
| **With `error_code`** | `48` | `0.2412 ± 0.0178` | `0.7988 ± 0.0211` | `0.0086 ± 0.0127` |
| **Without `error_code`** (`error_code`, `has_error`, `error_x_retry`, `error_code_te` excluded) | `39` | `0.1105 ± 0.0261` | `0.6638 ± 0.0231` | `0.0000 ± 0.0000` |

| D. `account_id` Grouped CV (`StratifiedGroupKFold`, `train` Only) | `n_val` | Positives (Prev.) | Account Overlap | PR-AUC | ROC-AUC | F1 (`t=0.5`) |
|---|---:|---:|---:|---:|---:|---:|
| Fold 1 / Fold 2 / Fold 3 | 3,499 / 3,505 / 3,502 | 137 (3.92%) / 138 (3.94%) / 138 (3.94%) | `0 / 0 / 0` | 0.2278 / 0.2554 / 0.2353 | 0.7789 / 0.7995 / 0.7983 | 0.0145 / 0.0000 / 0.0143 |
| Fold 4 / Fold 5 | 3,497 / 3,497 | 136 (3.89%) / 136 (3.89%) | `0 / 0` | 0.2422 / 0.2481 | 0.8118 / 0.8203 | 0.0290 / 0.0286 |
| **Grouped CV Mean ± SD** | — | — | **`0` / fold** | **`0.2418 ± 0.0108`** | **`0.8018 ± 0.0157`** | **`0.0173 ± 0.0120`** |

- **Ablation & Grouped CV Interpretation:** F1 in Tables C & D uses `threshold = 0.50` (low because uncalibrated LightGBM probabilities at 3.91% prevalence rarely exceed `0.50`). Removing `error_code` drops CV PR-AUC by `-0.1307`, proving `error_code` is a dominant predictive signal that **must be verified available at real-time inference**. `StratifiedGroupKFold` (`0` account overlap) matches `StratifiedKFold` (`0.2418` vs `0.2412` PR-AUC), confirming generalization to unseen accounts without memorizing `account_id`s—though all validation accounts trigger the global-mean fallback (`acct_txn_count=0.0`), and single-row accounts (`min=1`) limit per-account baselines. Held-out `test` data was not used in Tables A, C, or D.

## 10. Tuning, 11. Model Selection & Paired Cross-Validation Comparison

`RandomizedSearchCV` (`n_iter=15`, `average_precision`): **Tuned XGBoost** (`n_estimators=100, lr=0.1, max_depth=3, subsample=0.7, reg_lambda=5.0`) achieved `0.2380 ± 0.0307` PR-AUC (`0.7953 ± 0.0198` ROC-AUC); **Tuned LightGBM (No Group Agg)** (`n_estimators=100, lr=0.02, num_leaves=31, colsample_bytree=0.7, reg_lambda=5.0`) achieved `0.2475 ± 0.0164` PR-AUC (`0.7921 ± 0.0184` ROC-AUC). `Tuned LightGBM (+ Group Aggregation)` was selected on `validation` PR-AUC (`0.2643` vs. `0.2556`; test-set chronology **UNKNOWN**, see Section 3–4); this does not establish superiority over `LogReg + Binned & Interactions` (`0.2616 ± 0.0297`). Paired 5-fold CV comparison ([`cv_paired_comparison.csv`](cv_paired_comparison.csv), [`cv_comparison_methodology.md`](cv_comparison_methodology.md)) using an **approximate dependence-corrected Nadeau–Bengio *t*-interval** (`SE_corr = √(1/5 + 1/4)·s_d`, `df = 4`):

| Paired CV (`LGBM + Group Agg` vs. Baseline) | Baseline (Mean ± SD) | LightGBM (Mean ± SD) | Mean Diff | Approx. 95% Nadeau–Bengio CI | Approx. *p*-value |
|---|---:|---:|---:|---|---:|
| **PR-AUC** *(vs. Official LogReg Baseline)* | `0.2246 ± 0.0250` | `0.2412 ± 0.0178` | `+0.0166` | `[-0.0022, +0.0354]` | `0.0701` |
| **ROC-AUC** *(vs. Official LogReg Baseline)* | `0.7925 ± 0.0140` | `0.7988 ± 0.0211` | `+0.0063` | `[-0.0201, +0.0327]` | `0.5442` |
| **PR-AUC** *(vs. LogReg + Binned)* | `0.2616 ± 0.0297` | `0.2412 ± 0.0178` | `-0.0204` (`-0.020366`) | `[-0.0634, +0.0226]` | `0.2589` |
| **ROC-AUC** *(vs. LogReg + Binned)* | `0.8011 ± 0.0229` | `0.7988 ± 0.0211` | `-0.0023` (`-0.002312`) | `[-0.0129, +0.0083]` | `0.5778` |

LightGBM achieved higher mean CV PR-AUC and ROC-AUC than the plain Logistic Regression baseline (+0.0166 and +0.0063 respectively), but neither difference was statistically significant because both corrected 95% confidence intervals include zero. Against Logistic Regression + Binned Features, LightGBM had lower mean CV scores. CV (14,000-row folds) and Val/Test (17,500-row fit) measure different aspects of generalization.

## 12. Calibration & Threshold, 13. SHAP, 14. Error Analysis & 15. Subgroup Audit

- **Calibration & Threshold (`validation`):** Brier `0.03251` (Uncalibrated) vs. `0.03219` (5-fold Sigmoid `CalibratedClassifierCV`); the final saved model is **uncalibrated** (native trees retained; isotonic calibration was not evaluated). F1-optimal validation threshold **`0.1197`** yields Val F1 `0.3484` (`Prec 0.2610, Rec 0.5238, ROC-AUC 0.8393, PR-AUC 0.2643`). **Descriptive `test` evaluation (`threshold = 0.1197`):** Accuracy `0.9112`, Precision `0.2075`, Recall `0.4490`, F1 `0.2839`, ROC-AUC `0.7977`, PR-AUC `0.1940` (`[[3351, 252], [81, 66]]`).
- **TreeSHAP (48 features, `test`):** Top features by mean `|SHAP|`: `has_error` (`0.2398`), `log_payload_size_kb` (`0.1358`), `retry_count` (`0.1175`); group features `acct_latency_mean` (`0.0390`, #6) and `payload_vs_acct_mean_ratio` (`0.0347`, #8) ranked top 10 (attribution, not causality). Local waterfalls: [TP](figures/shap_waterfall_tp.png), [FP](figures/shap_waterfall_fp.png), [FN](figures/shap_waterfall_fn.png).

![Validation Calibration Curve — Tuned LightGBM (+ Group Aggregation)](figures/calibration_curve.png)
![SHAP Beeswarm Summary](figures/shap_summary.png)
![SHAP Importance Bar](figures/shap_importance_bar.png)

- **Error Analysis (`10` FP & `10` FN on `test` in `notebooks/05_evaluation_shap.ipynb` Cell 8):** All 10 top FPs (`p=0.4131–0.4549`, e.g., `TRX_101003`, `TRX_110369`, `TRX_106374`) carry explicit error codes (`ERR_UPSTREAM_UNAVAILABLE`, `ERR_PAYLOAD_TOO_LARGE`, `ERR_TIMEOUT`, `ERR_AUTH_EXPIRED`) and/or large payloads (`82–513 KB`) or `retry_count=3`. All 10 top FNs (`p=0.0138–0.0146`, e.g., `TRX_105995`, `TRX_104041`, `TRX_103032`) are silent (`NO_ERROR`, `retry_count <= 1`, payloads `9.6–48.4 KB`). Hypotheses: (1) online per-account rolling baselines, (2) separate `NO_ERROR` vs. error-present scoring, (3) confirm `error_code` runtime availability.
- **Subgroup Audit (`test`, `threshold = 0.1197`):** `channel` F1 spans `0.1143–0.3367` (`web_app` `n=1,520, pos=69, F1=0.3367, FPR=0.0648, FNR=0.5217`; `rest_api` `853, 36, 0.2609`; `python_sdk` `1,011, 33, 0.2689`; `cli_tool` `366, 9, F1=0.1143, FNR=0.7778`). `client_tier` F1 spans `0.1311–0.3846` (`Pro` `1,204, 55, 0.3436`; `Starter` `1,776, 70, 0.2698`; `Enterprise` `580, 14, 0.1311, FNR=0.7143`; `VIP` `190, 8, 0.3846`). `region` F1 spans `0.2571–0.3182` (`us-east-1` `1,483, 66, 0.2887`; `us-west-2` `966, 37, 0.2655`; `eu-central-1` `745, 24, 0.3182`; `ap-south-1` `556, 20, 0.2571`). **Limitations:** Small positive counts (`cli_tool`: 9, `VIP`: 8, `Enterprise`: 14) cause high metric variance, and no demographic attributes exist—reporting subgroup metrics does **not** establish fairness.

## 16–18. Operations, Limitations & Week 3 Plan

Load `models/best_model.joblib` from repo root (`PYTHONPATH=.`) with the 11 raw inputs; deploy at `threshold = 0.1197`. **Limitations:** static training-fold account statistics (not a live feature store), silent `NO_ERROR` misses (`55.10%` FNR), and `error_code` prediction-time availability. **Week 3:** typed inference interface with online account lookup, latency-budgeted feature extraction, and deep/sequence model comparison; three technical Week 2 entries remain documented in `LEARNING_LOG.md`.
