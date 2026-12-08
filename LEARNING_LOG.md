# Intern Engineering Reflection Journal

**Intern Name:** Aditya
**Repository:** [Attenomy ML Engineering Internship](https://github.com/pandeyadityanew-web/ml-engineer-internship-starter-repo)
**Cohort:** ML Engineer Internship (Cohort 2026)

---

### Day 1: Environment Scaffold & Git Hygiene

**Concepts Explored:**
- Python virtual environments and dependency isolation.
- Dependency management and version compatibility.
- Git repository setup and atomic commit practices.
- Reproducible development environments.

**Key Realizations:**

A consistent development environment is essential for reproducibility. Dependency version constraints help prevent compatibility issues and reduce unexpected failures across different machines. Using Git commits to track individual changes also makes debugging and collaboration easier.

**Commit Reference:** `29440e8`

---

### Day 2: Utility Engineering & Unit Testing

**Concepts Explored:**
- Defensive data loading and validation.
- DataFrame health summaries.
- Train-validation-test splitting.
- Stratified sampling and random-state control.
- Unit testing with pytest.
- Doctests and JSON data ingestion.

**Key Realizations:**

Utility functions make data workflows reusable and easier to maintain. Stratified splitting helps preserve class proportions across datasets, particularly when working with imbalanced targets.

A read-only NumPy array issue demonstrated the importance of understanding library behaviour and array mutability. Doctests and automated tests help verify utility functions and prevent regressions.

**Commit Reference:** `b9ecae0`

---

### Day 3: Data Cleaning & Parquet Transformation

**Concepts Explored:**
- Missing-value analysis and imputation.
- Categorical normalization.
- Invalid-value detection and handling.
- Training-set-based imputation.
- Parquet storage and Snappy compression.

**Key Realizations:**

Data cleaning requires understanding the meaning of values rather than blindly replacing missing entries. Blank `error_code` values represented successful executions and were standardized to `NO_ERROR`.

Invalid negative session durations were converted to missing values. Numerical and categorical missing values were imputed using statistics calculated from the training split only.

The cleaned dataset contains 25,000 records and was successfully exported in Parquet format with Snappy compression.

**Commit Reference:** `b9ecae0`

---

### Day 4: Statistical EDA & Hypothesis Testing

**Concepts Explored:**
- Exploratory Data Analysis using Pandas and Matplotlib.
- Distribution analysis and correlation heatmaps.
- Chi-Square Test of Independence.
- Mann-Whitney U Test.
- Statistical significance and p-value interpretation.

**Key Realizations:**

Visualizations help identify patterns, while statistical tests provide a systematic way to evaluate hypotheses.

Five hypotheses were tested on the training split. Error presence, retry count and payload size showed statistically significant associations with anomaly status. Latency and channel did not show statistically significant associations.

The error-presence Chi-Square test had a minimum expected frequency of 56.64, satisfying the expected-frequency assumption.

These findings demonstrate why statistical significance, practical importance and predictive usefulness should be considered separately.

**Commit Reference:** `b9ecae0`

---

### Day 5: Deliverables Packaging & Gate 1 Review

**Concepts Explored:**
- Technical documentation and data dictionaries.
- Executive-level communication of EDA findings.
- Code quality checks using Ruff.
- Automated testing using pytest.
- Doctests and JSON loading.
- Reproducibility and ML pipeline readiness.

**Key Realizations:**

Completing an ML workflow involves more than writing code. Results must be documented, validated and communicated clearly.

The updated implementation passed all 8 automated pytest tests and 13 doctests. The train-only median imputation logic was also covered by an additional assertion in the cleaning pipeline test.

The analysis highlighted important considerations for future model development, particularly class imbalance, preprocessing leakage and appropriate evaluation metrics.

**Verified Repository Commits:**
- `29440e8` — Week 1 implementation.
- `b487613` — Finalize Week 1 EDA report and documentation.
- `13d767c` — Complete Week 1 data cleaning and EDA.
- `b9ecae0` — Complete Week 1 data cleaning, EDA and testing.
- `9a13c77` — Fix raw dataset schema description in README.
- `89bdadf` — Complete Week 1 final cleanup and documentation.
- `3985289` — Finalize Week 1 EDA insights memo.
- `cd427fe` — Update Week 1 learning log with final cleanup commit.
- `df79846` — Update Week 1 insights memo PDF.

---

## Week 1 Overall Reflection

Week 1 provided practical experience in building a reproducible data preparation and exploratory analysis workflow. It strengthened understanding of Python data engineering, data quality validation, statistical testing, version control, automated testing and technical documentation.

The most important takeaway was that reliable machine learning begins with understanding and validating the data before attempting to train models.

**Gate 1 Status:** Cleared.

**Next Objective:** Develop leakage-safe machine learning pipelines, establish baseline classifiers and evaluate anomaly detection performance during Week 2.


---

## Week 2: Classical ML, Feature Engineering & Anti-Fraud Pipeline

### Entry 1: Leak-Free Pipelines Inside Cross-Validation (`src/pipeline.py`)

**Concepts Explored:**
- Encapsulating `SimpleImputer`, `StandardScaler`, and `OneHotEncoder(handle_unknown="ignore")` inside `ColumnTransformer` and `sklearn.pipeline.Pipeline`.
- Running Stratified 5-fold CV via `cross_validate_pipeline()` so preprocessing statistics are computed strictly on each training fold.

**Key Realizations:**
Fitting imputation or scaling on the full training split before cross-validation leaks validation-fold distribution information into training folds. With `build_model_pipeline()` and `cross_validate_pipeline()`, every fold fits its own `SimpleImputer(strategy="median")` and `StandardScaler()`, and unseen categories in validation/test splits map cleanly to zero-vectors via `handle_unknown="ignore"`.

**Commit Reference:** `eb59f0f`

---

### Entry 2: Class Imbalance, PR-AUC, and Threshold Selection (`notebooks/03_baselines.ipynb`, `notebooks/04_tuning.ipynb`)

**Concepts Explored:**
- Why 96.09% majority-class accuracy is uninformative under a 3.91% anomaly rate.
- Optimizing `average_precision` (PR-AUC) during `RandomizedSearchCV` and tuning the decision threshold on `validation` rather than `test`.

**Key Realizations:**
At the default `0.50` probability cutoff, Tuned LightGBM achieved `0.0000` recall on the validation split because well-calibrated probabilities on a 3.91% base rate rarely exceed `0.50` (`Brier = 0.03257`). Selecting the F1-maximizing threshold (`0.1210`) on `validation` raised validation F1 to `0.3252` (`0.4966` recall, `0.2417` precision) and yielded `0.2543` F1 (`0.4014` recall, `0.7912` ROC-AUC, `0.1872` PR-AUC) on the single held-out `test` evaluation.

**Commit Reference:** `ed45428`, `0f09295`

---

### Entry 3: Domain Feature Engineering & TreeSHAP Explainability (`src/features.py`, `notebooks/05_evaluation_shap.ipynb`)

**Concepts Explored:**
- Fold-isolated out-of-fold target encoding (`TelemetryFeatureEngineer`) vs. deterministic ratio, `log1p`, cyclical time, and thresholded interaction features.
- TreeSHAP global beeswarm/bar summaries and local waterfall explanations for TP, FP, and FN cases.

**Key Realizations:**
The ablation study showed that `BINNED_INTERACTION_FEATURES` (`has_error`, `high_retry_flag`, `error_x_retry`, `is_large_payload`) delivered the largest PR-AUC gain (`+0.0370` over baseline Logistic Regression). TreeSHAP confirmed `has_error` (`0.2413`), `log_payload_size_kb` (`0.1436`), and `retry_count` (`0.1326`) as the top drivers, while error analysis revealed that silent anomalies (`error_code = NO_ERROR`, `retry_count <= 1`) account for the highest-confidence false negatives.

**Commit Reference:** `8621703`, `b1e65ee`
