"""Unit tests for domain feature engineering and leakage prevention."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.features import (
    BINNED_INTERACTION_FEATURES,
    CYCLICAL_TIME_FEATURES,
    LOG_FEATURES,
    RATIO_FEATURES,
    TARGET_ENCODED_FEATURES,
    TelemetryFeatureEngineer,
)
from src.pipeline import build_model_pipeline


def _make_df(n: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    return pd.DataFrame(
        {
            "transaction_id": [f"TRX_{i:04d}" for i in range(n)],
            "account_id": [f"ACT_{i % 4:04d}" for i in range(n)],
            "timestamp": pd.date_range("2026-09-01", periods=n, freq="3h", tz="UTC"),
            "interaction_type": rng.choice(
                ["api_query", "doc_extraction"], size=n
            ),
            "channel": rng.choice(["web_app", "rest_api"], size=n),
            "session_duration_sec": rng.uniform(5.0, 250.0, size=n),
            "payload_size_kb": rng.uniform(1.0, 120.0, size=n),
            "latency_ms": rng.uniform(10.0, 300.0, size=n),
            "retry_count": rng.integers(0, 6, size=n),
            "error_code": rng.choice(["NO_ERROR", "ERR_TIMEOUT"], size=n),
            "client_tier": rng.choice(["Starter", "Pro"], size=n),
            "region": rng.choice(["us-east-1", "ap-south-1"], size=n),
            "is_anomaly": ([0, 0, 0, 0, 1] * (n // 5 + 1))[:n],
        }
    )


def test_feature_engineer_output_schema_and_groups():
    df = _make_df(30)
    fe = TelemetryFeatureEngineer()
    out = fe.fit_transform(df, df["is_anomaly"])

    expected_new = (
        RATIO_FEATURES
        + LOG_FEATURES
        + CYCLICAL_TIME_FEATURES
        + BINNED_INTERACTION_FEATURES
        + TARGET_ENCODED_FEATURES
    )
    for col in expected_new:
        assert col in out.columns
        assert not out[col].isna().any()

    assert len(fe.get_numeric_feature_names()) == 4 + len(expected_new)


def test_feature_engineer_division_by_zero_and_null_safety():
    train_df = _make_df(20)
    test_df = _make_df(5)

    # Edge cases: zeros and nulls
    test_df.loc[0, "retry_count"] = 0
    test_df.loc[1, "payload_size_kb"] = 0.0
    test_df.loc[2, "session_duration_sec"] = 0.0
    test_df.loc[3, "timestamp"] = pd.NaT
    test_df.loc[4, "error_code"] = "ERR_UNSEEN_NEW"

    fe = TelemetryFeatureEngineer()
    fe.fit_transform(train_df, train_df["is_anomaly"])
    out = fe.transform(test_df)

    for col in RATIO_FEATURES + LOG_FEATURES + CYCLICAL_TIME_FEATURES:
        assert np.isfinite(out[col].fillna(0.0)).all()
    assert out.loc[4, "error_code_te"] == fe.prior_


def test_target_encoding_does_not_leak_validation_labels():
    train_df = _make_df(20)
    train_df["error_code"] = "NO_ERROR"
    train_df["is_anomaly"] = 0
    train_df.loc[:3, "is_anomaly"] = 1  # prior = 0.20

    val_df = _make_df(10)
    val_df["error_code"] = "ERR_ONLY_IN_VAL"
    val_df["is_anomaly"] = 1  # all positive in val

    fe = TelemetryFeatureEngineer(enable_target_encoding=True)
    fe.fit_transform(train_df, train_df["is_anomaly"])
    val_out = fe.transform(val_df)

    # Unseen category in val must use training prior (0.20), never val labels (1.0)
    assert np.allclose(val_out["error_code_te"], 0.20)


def test_feature_engineer_integrates_with_pipeline():
    df = _make_df(30)
    fe = TelemetryFeatureEngineer()
    pipe = build_model_pipeline(
        LogisticRegression(max_iter=500, random_state=42),
        numeric_features=fe.get_numeric_feature_names(),
        categorical_features=fe.get_categorical_feature_names(),
        feature_engineer=fe,
    )
    pipe.fit(df, df["is_anomaly"])
    probs = pipe.predict_proba(df)
    assert probs.shape == (30, 2)
    assert not np.isnan(probs).any()
