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
