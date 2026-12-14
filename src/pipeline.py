"""
Attenomy ML Engineering: Leak-Free Preprocessing & Modeling Pipeline.

Provides reusable ColumnTransformer preprocessing and Stratified 5-fold CV
evaluation helpers that guarantee all imputation, scaling, encoding, and
optional feature engineering are fitted exclusively within training folds.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_COL = "is_anomaly"
SPLIT_COL = "split"
ID_COLS = ["transaction_id", "account_id", "timestamp", SPLIT_COL, TARGET_COL]

BASE_NUMERIC_FEATURES = [
    "session_duration_sec",
    "payload_size_kb",
    "latency_ms",
    "retry_count",
]

BASE_CATEGORICAL_FEATURES = [
    "interaction_type",
    "channel",
    "error_code",
    "client_tier",
    "region",
]


def build_preprocessor(
    numeric_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
) -> ColumnTransformer:
    """
    Build a leak-free ColumnTransformer for numerical and categorical features.

    Numerical columns receive median imputation and standard scaling.
    Categorical columns receive constant 'UNKNOWN' imputation and one-hot
    encoding with handle_unknown='ignore'.
    """
    num_cols = (
        list(numeric_features)
        if numeric_features is not None
        else list(BASE_NUMERIC_FEATURES)
    )
    cat_cols = (
        list(categorical_features)
        if categorical_features is not None
        else list(BASE_CATEGORICAL_FEATURES)
    )

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="UNKNOWN")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_cols),
            ("cat", categorical_transformer, cat_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_model_pipeline(
    estimator: BaseEstimator,
    numeric_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
    feature_engineer: TransformerMixin | None = None,
) -> Pipeline:
    """
    Assemble a complete leak-free preprocessing and modeling Pipeline.

    If a feature_engineer transformer is provided, it runs first inside the
    pipeline so that any fold-dependent statistics are fitted strictly on
    each training fold.
    """
    steps: list[tuple[str, Any]] = []
    if feature_engineer is not None:
        steps.append(("features", feature_engineer))

    preprocessor = build_preprocessor(
        numeric_features=numeric_features,
        categorical_features=categorical_features,
    )
    steps.append(("preprocessor", preprocessor))
    steps.append(("model", estimator))

    return Pipeline(steps=steps)


def evaluate_binary_predictions(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> dict[str, Any]:
    """Compute binary classification metrics for a single fold or split."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
    }


def cross_validate_pipeline(
    pipeline: Pipeline,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Evaluate a pipeline with Stratified K-Fold CV on training data only.

    Returns mean and std across folds for Accuracy, Precision, Recall, F1,
    ROC-AUC, and PR-AUC, plus the aggregated out-of-fold confusion matrix
    and out-of-fold predicted probabilities.
    """
    from sklearn.base import clone

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_metrics: list[dict[str, float]] = []
    oof_probs = np.zeros(len(x_train), dtype=float)
    oof_preds = np.zeros(len(x_train), dtype=int)

    for train_idx, val_idx in skf.split(x_train, y_train):
        fold_pipe = clone(pipeline)
        x_tr, y_tr = x_train.iloc[train_idx], y_train.iloc[train_idx]
        x_va, y_va = x_train.iloc[val_idx], y_train.iloc[val_idx]

        fold_pipe.fit(x_tr, y_tr)
        y_prob = fold_pipe.predict_proba(x_va)[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)

        oof_probs[val_idx] = y_prob
        oof_preds[val_idx] = y_pred
        fold_metrics.append(evaluate_binary_predictions(y_va, y_pred, y_prob))

    metrics_df = pd.DataFrame(fold_metrics)
    summary: dict[str, Any] = {
        "confusion_matrix": confusion_matrix(y_train, oof_preds),
        "oof_probs": oof_probs,
        "oof_preds": oof_preds,
        "fold_metrics": metrics_df,
    }
    for col in metrics_df.columns:
        summary[f"{col}_mean"] = float(metrics_df[col].mean())
        summary[f"{col}_std"] = float(metrics_df[col].std(ddof=1))

    return summary
