# Intern Engineering Reflection Journal

**Intern Name:** Aditya  
**Repository:** [Attenomy ML Engineering Internship – Personal Repository](https://github.com/pandeyadityanew-web/attenomy-ml-engineering-internship)  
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

**Commit Reference:** [Repository](https://github.com/pandeyadityanew-web/attenomy-ml-engineering-internship)

---

### Day 2: Utility Engineering & Unit Testing

**Concepts Explored:**
- Defensive data loading and validation.
- DataFrame health summaries.
- Train-validation-test splitting.
- Stratified sampling and random-state control.
- Unit testing with pytest.

**Key Realizations:**

Utility functions make data workflows reusable and easier to maintain. Stratified splitting helps preserve class proportions across datasets, which is particularly important when working with imbalanced targets. Unit tests help identify implementation errors before they affect downstream processing.

A read-only NumPy array issue encountered during data splitting also demonstrated the importance of understanding how libraries handle array mutability.

**Commit Reference:** [Repository](https://github.com/pandeyadityanew-web/attenomy-ml-engineering-internship)

---

### Day 3: Data Cleaning & Parquet Transformation

**Concepts Explored:**
- Missing-value analysis and imputation.
- Categorical normalization.
- Invalid-value detection and handling.
- Training-set-based imputation.
- Parquet storage and Snappy compression.

**Key Realizations:**

Data cleaning requires understanding the meaning of values rather than blindly replacing missing entries. For example, blank `error_code` values represented successful executions and were standardized to `NO_ERROR`.

Invalid negative session durations were converted to missing values. Numerical and categorical missing values were imputed using statistics calculated from the training split.

The cleaned dataset was successfully exported in Parquet format with Snappy compression.

**Commit Reference:** [Week 1 implementation](https://github.com/pandeyadityanew-web/attenomy-ml-engineering-internship/commit/29440e8)

---

### Day 4: Statistical EDA & Hypothesis Testing

**Concepts Explored:**
- Exploratory Data Analysis using Pandas and Matplotlib.
- Distribution analysis and correlation heatmaps.
- Chi-Square Test of Independence.
- Mann–Whitney U Test.
- Statistical significance and p-value interpretation.

**Key Realizations:**

Visualizations help identify patterns, but statistical tests provide a more systematic way to evaluate hypotheses.

The analysis found a statistically significant difference between normal and anomalous transaction latency distributions. However, the median difference was relatively small, demonstrating why statistical significance should not automatically be interpreted as practical predictive importance.

The analysis also showed that channel and anomaly status did not have a statistically significant association.

**Commit Reference:** [Week 1 implementation](https://github.com/pandeyadityanew-web/attenomy-ml-engineering-internship/commit/29440e8)

---

### Day 5: Deliverables Packaging & Gate 1 Review

**Concepts Explored:**
- Technical documentation and data dictionaries.
- Executive-level communication of EDA findings.
- Code quality checks using Ruff.
- Automated testing using pytest.
- Reproducibility and ML pipeline readiness.

**Key Realizations:**

Completing an ML workflow involves more than writing code. Results must be documented, validated, and communicated clearly.

The Week 1 implementation passed all seven existing unit tests and Ruff checks. The cleaned dataset was verified to contain 25,000 rows and was stored using Snappy compression.

The analysis also highlighted important considerations for future model development, particularly class imbalance, preprocessing leakage, and the need for appropriate evaluation metrics.

**Commit Reference:** [Personal repository](https://github.com/pandeyadityanew-web/attenomy-ml-engineering-internship)

---

## Week 1 Overall Reflection

Week 1 provided practical experience in building a reproducible data preparation and exploratory analysis workflow. It strengthened understanding of Python data engineering, data quality validation, statistical testing, version control, and technical documentation.

The most important takeaway was that reliable machine learning begins with understanding and validating the data before attempting to train models.

**Next Objective:** Develop leakage-safe machine learning pipelines, establish baseline classifiers, and evaluate anomaly detection performance during Week 2.