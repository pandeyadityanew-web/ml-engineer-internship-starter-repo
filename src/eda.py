
"""
Attenomy ML Engineering: Week 1 EDA
Generates eight visualizations and two statistical hypothesis tests.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import mannwhitneyu, chi2_contingency


DATA_PATH = "data/clean/clean.parquet"
FIGURE_DIR = "reports/figures"
RESULTS_PATH = "reports/eda_results.txt"


def main():
    os.makedirs(FIGURE_DIR, exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    df = pd.read_parquet(DATA_PATH)

    sns.set_theme(style="whitegrid")

    print("Dataset loaded:", df.shape)

    def save_plot(filename):
        plt.tight_layout()
        plt.savefig(
            os.path.join(FIGURE_DIR, filename),
            dpi=150,
            bbox_inches="tight"
        )
        plt.close()

    # 1. Anomaly distribution
    plt.figure(figsize=(7, 5))
    sns.countplot(data=df, x="is_anomaly")
    plt.title("Distribution of Normal and Anomalous Transactions")
    plt.xlabel("Anomaly (0 = Normal, 1 = Anomaly)")
    plt.ylabel("Number of Transactions")
    save_plot("01_anomaly_distribution.png")

    # 2. Channel distribution
    plt.figure(figsize=(8, 5))
    sns.countplot(data=df, x="channel", order=df["channel"].value_counts().index)
    plt.title("Transaction Distribution by Channel")
    plt.xlabel("Channel")
    plt.ylabel("Number of Transactions")
    plt.xticks(rotation=25)
    save_plot("02_channel_distribution.png")

    # 3. Anomaly rate by channel
    channel_rates = (
        df.groupby("channel")["is_anomaly"].mean().sort_values(ascending=False) * 100
    )

    plt.figure(figsize=(8, 5))
    sns.barplot(x=channel_rates.index, y=channel_rates.values)
    plt.title("Anomaly Rate by Channel")
    plt.xlabel("Channel")
    plt.ylabel("Anomaly Rate (%)")
    plt.xticks(rotation=25)
    save_plot("03_anomaly_rate_by_channel.png")

    # 4. Session duration distribution
    plt.figure(figsize=(8, 5))
    sns.histplot(data=df, x="session_duration_sec", bins=40, kde=True)
    plt.title("Session Duration Distribution")
    plt.xlabel("Session Duration (seconds)")
    plt.ylabel("Frequency")
    save_plot("04_session_duration.png")

    # 5. Latency distribution
    plt.figure(figsize=(8, 5))
    sns.histplot(data=df, x="latency_ms", bins=50, kde=True)
    plt.title("Server Latency Distribution")
    plt.xlabel("Latency (milliseconds)")
    plt.ylabel("Frequency")
    save_plot("05_latency_distribution.png")

    # 6. Latency by anomaly status
    plt.figure(figsize=(8, 5))
    sns.boxplot(data=df, x="is_anomaly", y="latency_ms")
    plt.title("Latency by Anomaly Status")
    plt.xlabel("Anomaly (0 = Normal, 1 = Anomaly)")
    plt.ylabel("Latency (milliseconds)")
    save_plot("06_latency_by_anomaly.png")

    # 7. Numerical correlation heatmap
    numeric_cols = [
        "session_duration_sec",
        "payload_size_kb",
        "latency_ms",
        "retry_count",
        "is_anomaly",
    ]

    plt.figure(figsize=(8, 6))
    correlation = df[numeric_cols].corr()
    sns.heatmap(correlation, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Numerical Feature Correlation Heatmap")
    save_plot("07_correlation_heatmap.png")

    # 8. Error code distribution
    error_counts = (
        df.loc[df["error_code"] != "NO_ERROR", "error_code"]
        .value_counts()
        .head(10)
    )

    plt.figure(figsize=(9, 5))
    if not error_counts.empty:
        sns.barplot(x=error_counts.values, y=error_counts.index)
    else:
        plt.text(0.5, 0.5, "No error codes found", ha="center")
    plt.title("Top 10 Error Codes")
    plt.xlabel("Number of Transactions")
    plt.ylabel("Error Code")
    save_plot("08_error_code_distribution.png")

    # Statistical test 1: Mann-Whitney U
    normal_latency = df.loc[
        df["is_anomaly"] == 0, "latency_ms"
    ]
    anomaly_latency = df.loc[
        df["is_anomaly"] == 1, "latency_ms"
    ]

    u_stat, mw_p = mannwhitneyu(
        normal_latency,
        anomaly_latency,
        alternative="two-sided"
    )

    # Statistical test 2: Chi-square
    contingency_table = pd.crosstab(
        df["channel"], df["is_anomaly"]
    )

    chi2_stat, chi_p, dof, expected = chi2_contingency(
        contingency_table
    )

    # Cramer's V effect size
    n = contingency_table.to_numpy().sum()
    min_dimension = min(contingency_table.shape) - 1
    cramers_v = (
        (chi2_stat / (n * min_dimension)) ** 0.5
        if min_dimension > 0 else 0
    )

    results = f"""
ATTENOMY WEEK 1 - EDA RESULTS
=============================

DATASET
-------
Rows: {len(df)}
Columns: {len(df.columns)}
Anomaly count: {(df['is_anomaly'] == 1).sum()}
Normal count: {(df['is_anomaly'] == 0).sum()}
Anomaly prevalence: {df['is_anomaly'].mean() * 100:.2f}%

DESCRIPTIVE STATISTICS
---------------------
Session duration:
{df['session_duration_sec'].describe()}

Latency:
{df['latency_ms'].describe()}

ANOMALY RATE BY CHANNEL
-----------------------
{channel_rates.to_string()}

TEST 1: MANN-WHITNEY U TEST
---------------------------
H0: Normal and anomalous transactions have the same latency distribution.
H1: Their latency distributions differ.

U statistic: {u_stat:.4f}
P-value: {mw_p:.8f}
Normal median latency: {normal_latency.median():.2f}
Anomaly median latency: {anomaly_latency.median():.2f}
Conclusion: {"Statistically significant difference" if mw_p < 0.05 else "No statistically significant difference"} at alpha = 0.05.

TEST 2: CHI-SQUARE TEST OF INDEPENDENCE
--------------------------------------
H0: Channel and anomaly status are independent.
H1: Channel and anomaly status are associated.

Chi-square statistic: {chi2_stat:.4f}
Degrees of freedom: {dof}
P-value: {chi_p:.8f}
Cramer's V: {cramers_v:.4f}
Conclusion: {"Statistically significant association" if chi_p < 0.05 else "No statistically significant association"} at alpha = 0.05.

FIGURES
-------
Eight figures saved in: {FIGURE_DIR}
"""

    print(results)

    with open(RESULTS_PATH, "w", encoding="utf-8") as file:
        file.write(results)

    print("Results saved to:", RESULTS_PATH)
    print("EDA completed successfully.")


if __name__ == "__main__":
    main()
