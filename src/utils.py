
"""
Attenomy ML Engineering: Core Data Utilities.

Provides defensive ingestion, dataset health summaries, outlier detection,
and strict leak-free train/validation/test splitting.
"""

import os
from typing import Any

import numpy as np
import pandas as pd


def load_data(path: str) -> pd.DataFrame:
    """
    Load a CSV, JSON, or Parquet dataset.

    Supported extensions: .csv, .json, .parquet, .pq.

    Raises:
        FileNotFoundError: If the specified file does not exist.
        ValueError: If the file is empty, unsupported, or contains no rows.

    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset path not found: {path}")

    if os.path.getsize(path) == 0:
        raise ValueError(f"Dataset file is empty (0 bytes): {path}")

    ext = os.path.splitext(path)[1].lower()

    if ext == ".csv":
        df = pd.read_csv(path)
    elif ext == ".json":
        df = pd.read_json(path)
    elif ext in [".parquet", ".pq"]:
        df = pd.read_parquet(path)
    else:
        raise ValueError(
            f"Unsupported file format '{ext}'. "
            "Expected .csv, .json, or .parquet."
        )

    if df.empty:
        raise ValueError(f"Dataset in {path} contains no rows.")

    return df


def summarize_dataframe_health(df: pd.DataFrame) -> dict[str, Any]:
    """
    Compute diagnostic health metrics for a DataFrame.

    Returns row count, column count, memory usage, null counts,
    duplicate count, and column data types.

    Examples:
        >>> sample = pd.DataFrame({"value": [1, 2, 2], "group": ["a", "b", "b"]})
        >>> summary = summarize_dataframe_health(sample)
        >>> summary["row_count"]
        3
        >>> summary["column_count"]
        2
        >>> summary["duplicate_rows"]
        1
        >>> summary["total_nulls"]
        0
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    total_cells = df.shape[0] * df.shape[1]
    null_counts = df.isnull().sum().to_dict()
    total_nulls = int(sum(null_counts.values()))
    null_pct = (total_nulls / total_cells * 100.0) if total_cells > 0 else 0.0

    dup_rows = int(df.duplicated().sum())
    mem_bytes = int(df.memory_usage(deep=True).sum())

    return {
        "row_count": int(df.shape[0]),
        "column_count": int(df.shape[1]),
        "memory_mb": round(mem_bytes / (1024 * 1024), 2),
        "total_nulls": total_nulls,
        "null_percentage": round(null_pct, 2),
        "duplicate_rows": dup_rows,
        "null_counts_per_column": null_counts,
        "column_dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
    }


def detect_outliers_iqr(
    df: pd.DataFrame,
    column: str,
    multiplier: float = 1.5,
) -> pd.Series:
    """
    Identify outliers using the Interquartile Range (IQR) method.

    Examples:
        >>> sample = pd.DataFrame({"value": [1, 2, 3, 4, 100]})
        >>> detect_outliers_iqr(sample, "value").tolist()
        [False, False, False, False, True]
    """
    if column not in df.columns:
        raise KeyError(f"Column '{column}' does not exist in DataFrame.")

    series = df[column].dropna()
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - (multiplier * iqr)
    upper_bound = q3 + (multiplier * iqr)

    return (df[column] < lower_bound) | (df[column] > upper_bound)


def train_val_test_split(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    stratify_col: str | None = None,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Partition a DataFrame into leak-free train, validation, and test sets.

    Guarantees:
        1. Non-overlapping indices across all three splits.
        2. Proportional class preservation when stratify_col is specified.
        3. Deterministic results through a fixed random seed.

    Examples:
        >>> sample = pd.DataFrame({"value": range(10)})
        >>> train, validation, test = train_val_test_split(
        ...     sample, 0.6, 0.2, 0.2
        ... )
        >>> (len(train), len(validation), len(test))
        (6, 2, 2)
        >>> set(train.index).isdisjoint(validation.index)
        True
        >>> set(train.index).isdisjoint(test.index)
        True
    """
    total = train_ratio + val_ratio + test_ratio
    if not (0.999 <= total <= 1.001):
        raise ValueError(f"Split ratios must sum to 1.0. Received sum: {total}")

    rng = np.random.default_rng(seed)
    n = len(df)

    if stratify_col is not None:
        if stratify_col not in df.columns:
            raise KeyError(f"Stratify column '{stratify_col}' not found.")

        train_indices = []
        val_indices = []
        test_indices = []

        for _, group in df.groupby(stratify_col):
            group_idx = group.index.to_numpy().copy()
            rng.shuffle(group_idx)

            g_n = len(group_idx)
            n_train = int(round(g_n * train_ratio))
            n_val = int(round(g_n * val_ratio))

            train_indices.extend(group_idx[:n_train])
            val_indices.extend(group_idx[n_train : n_train + n_val])
            test_indices.extend(group_idx[n_train + n_val :])

        train_df = df.loc[train_indices].copy()
        val_df = df.loc[val_indices].copy()
        test_df = df.loc[test_indices].copy()
    else:
        indices = np.arange(n)
        rng.shuffle(indices)

        n_train = int(round(n * train_ratio))
        n_val = int(round(n * val_ratio))

        train_df = df.iloc[indices[:n_train]].copy()
        val_df = df.iloc[indices[n_train : n_train + n_val]].copy()
        test_df = df.iloc[indices[n_train + n_val :]].copy()

    train_set = set(train_df.index)
    val_set = set(val_df.index)
    test_set = set(test_df.index)

    assert train_set.isdisjoint(val_set), (
        "Data leakage detected: train and val share indices!"
    )
    assert train_set.isdisjoint(test_set), (
        "Data leakage detected: train and test share indices!"
    )
    assert val_set.isdisjoint(test_set), (
        "Data leakage detected: val and test share indices!"
    )

    return train_df, val_df, test_df
