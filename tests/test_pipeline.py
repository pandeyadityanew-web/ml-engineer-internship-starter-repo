"""Unit tests for the leak-free preprocessing and modeling pipeline."""

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

from src.pipeline import (
    BASE_CATEGORICAL_FEATURES,
    BASE_NUMERIC_FEATURES,
    build_model_pipeline,
    build_preprocessor,
    cross_validate_pipeline,
)


def _sample_telemetry_df(n: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        {
            "transaction_id": [f"TRX_{i:04d}" for i in range(n)],
            "account_id": [f"ACT_{i % 5:04d}" for i in range(n)],
            "timestamp": pd.date_range("2026-09-01", periods=n, freq="h", tz="UTC"),
            "interaction_type": rng.choice(
                ["api_query", "doc_extraction"], size=n
            ),
            "channel": rng.choice(["web_app", "rest_api"], size=n),
            "session_duration_sec": rng.uniform(10.0, 300.0, size=n),
            "payload_size_kb": rng.uniform(1.0, 100.0, size=n),
            "latency_ms": rng.uniform(20.0, 200.0, size=n),
            "retry_count": rng.integers(0, 5, size=n),
            "error_code": rng.choice(["NO_ERROR", "ERR_TIMEOUT"], size=n),
            "client_tier": rng.choice(["Starter", "Pro"], size=n),
            "region": rng.choice(["us-east-1", "eu-central-1"], size=n),
            "is_anomaly": ([0, 0, 0, 1] * (n // 4 + 1))[:n],
        }
    )


def test_pipeline_construction_and_feature_names():
    df = _sample_telemetry_df(20)
    pipe = build_model_pipeline(LogisticRegression(max_iter=500, random_state=42))
    pipe.fit(df, df["is_anomaly"])

    feature_names = pipe.named_steps["preprocessor"].get_feature_names_out()
    assert len(feature_names) >= len(BASE_NUMERIC_FEATURES) + len(
        BASE_CATEGORICAL_FEATURES
    )
    preds = pipe.predict(df)
    probs = pipe.predict_proba(df)
    assert preds.shape == (20,)
    assert probs.shape == (20, 2)


def test_pipeline_handles_missing_and_unknown_categories():
    train_df = _sample_telemetry_df(30)
    test_df = _sample_telemetry_df(10)

    # Inject missing numerical, missing categorical, and unseen category
    test_df.loc[0, "session_duration_sec"] = np.nan
    test_df.loc[1, "payload_size_kb"] = np.nan
    test_df.loc[2, "channel"] = None
    test_df.loc[3, "error_code"] = "ERR_BRAND_NEW_UNSEEN"

    pipe = build_model_pipeline(LogisticRegression(max_iter=500, random_state=42))
    pipe.fit(train_df, train_df["is_anomaly"])

    probs = pipe.predict_proba(test_df)
    assert probs.shape == (10, 2)
    assert not np.isnan(probs).any()


def test_preprocessor_fits_only_on_training_data():
    train_df = _sample_telemetry_df(20)
    val_df = _sample_telemetry_df(10)
    train_df["latency_ms"] = 50.0
    val_df["latency_ms"] = 50000.0
    val_df.loc[0, "latency_ms"] = np.nan

    pre = build_preprocessor()
    pre.fit(train_df)

    num_imputer = pre.named_transformers_["num"].named_steps["imputer"]
    latency_idx = BASE_NUMERIC_FEATURES.index("latency_ms")
    assert num_imputer.statistics_[latency_idx] == 50.0

    transformed_val = pre.transform(val_df)
    assert not np.isnan(transformed_val).any()


def test_cross_validate_pipeline_returns_expected_keys():
    df = _sample_telemetry_df(40)
    pipe = build_model_pipeline(DummyClassifier(strategy="most_frequent"))
    res = cross_validate_pipeline(pipe, df, df["is_anomaly"], n_splits=5, seed=42)

    for metric in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]:
        assert f"{metric}_mean" in res
        assert f"{metric}_std" in res
    assert res["confusion_matrix"].shape == (2, 2)
    assert res["oof_probs"].shape == (40,)
