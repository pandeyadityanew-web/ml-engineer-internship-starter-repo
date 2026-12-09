"""Unit tests for domain feature engineering and leakage prevention."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.features import (
    BINNED_INTERACTION_FEATURES,
    CYCLICAL_TIME_FEATURES,
    GROUP_AGG_FEATURES,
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
        + GROUP_AGG_FEATURES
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


def test_group_aggregations_fit_only_on_training_fold():
    train_df = _make_df(6)
    train_df["account_id"] = ["ACT_A", "ACT_A", "ACT_B", "ACT_B", "ACT_C", "ACT_C"]
    train_df["payload_size_kb"] = [10.0, 30.0, 50.0, 70.0, 90.0, 110.0]
    train_df["latency_ms"] = [100.0, 200.0, 300.0, 400.0, 500.0, 600.0]

    val_df = _make_df(2)
    val_df["account_id"] = ["ACT_A", "ACT_A"]
    val_df["payload_size_kb"] = [9999.0, 9999.0]
    val_df["latency_ms"] = [9999.0, 9999.0]

    fe = TelemetryFeatureEngineer(enable_target_encoding=False)
    fe.fit_transform(train_df, train_df["is_anomaly"])
    val_out = fe.transform(val_df)

    # Must reflect training-fold ACT_A stats (count=2, mean payload=20.0, mean latency=150.0)
    assert np.allclose(val_out["acct_txn_count"], 2.0)
    assert np.allclose(val_out["acct_payload_mean"], 20.0)
    assert np.allclose(val_out["acct_latency_mean"], 150.0)
    assert np.allclose(val_out["payload_vs_acct_mean_ratio"], 9999.0 / 20.0)


def test_group_aggregations_unseen_accounts_and_missing_values():
    train_df = _make_df(4)
    train_df["account_id"] = ["ACT_1", "ACT_1", "ACT_2", "ACT_2"]
    train_df["payload_size_kb"] = [10.0, 20.0, 30.0, 40.0]  # global mean = 25.0
    train_df["latency_ms"] = [50.0, 50.0, 150.0, 150.0]  # global mean = 100.0

    test_df = _make_df(3)
    test_df["account_id"] = ["ACT_UNSEEN", None, "ACT_1"]
    test_df["payload_size_kb"] = [50.0, np.nan, 30.0]
    test_df["latency_ms"] = [80.0, np.nan, 60.0]

    fe = TelemetryFeatureEngineer(enable_target_encoding=False)
    fe.fit_transform(train_df, train_df["is_anomaly"])
    out = fe.transform(test_df)

    # Unseen and missing accounts fall back to 0.0 count and training global means
    assert out.loc[0, "acct_txn_count"] == 0.0
    assert np.isclose(out.loc[0, "acct_payload_mean"], 25.0)
    assert np.isclose(out.loc[0, "acct_latency_mean"], 100.0)
    assert np.isclose(out.loc[0, "payload_vs_acct_mean_ratio"], 50.0 / 25.0)

    assert out.loc[1, "acct_txn_count"] == 0.0
    assert np.isclose(out.loc[1, "acct_payload_mean"], 25.0)
    assert np.isclose(out.loc[1, "payload_vs_acct_mean_ratio"], 1.0)

    # Known account ACT_1 uses its training mean (15.0)
    assert out.loc[2, "acct_txn_count"] == 2.0
    assert np.isclose(out.loc[2, "acct_payload_mean"], 15.0)
    assert np.isclose(out.loc[2, "payload_vs_acct_mean_ratio"], 30.0 / 15.0)


def test_group_aggregations_leave_one_out_prevents_self_inclusion():
    train_df = _make_df(4)
    train_df["account_id"] = ["ACT_A", "ACT_A", "ACT_A", "ACT_SINGLE"]
    train_df["payload_size_kb"] = [10.0, 20.0, 90.0, 500.0]
    train_df["latency_ms"] = [100.0, 200.0, 900.0, 500.0]

    fe = TelemetryFeatureEngineer(enable_target_encoding=False)
    out = fe.fit_transform(train_df, train_df["is_anomaly"])

    # Row 0 (ACT_A, payload=10): excludes self -> mean of [20, 90] = 55.0
    assert out.loc[0, "acct_txn_count"] == 2.0
    assert np.isclose(out.loc[0, "acct_payload_mean"], 55.0)
    assert np.isclose(out.loc[0, "acct_latency_mean"], 550.0)
    assert np.isclose(out.loc[0, "payload_vs_acct_mean_ratio"], 10.0 / 55.0)

    # Row 2 (ACT_A, payload=90): excludes self -> mean of [10, 20] = 15.0
    assert out.loc[2, "acct_txn_count"] == 2.0
    assert np.isclose(out.loc[2, "acct_payload_mean"], 15.0)
    assert np.isclose(out.loc[2, "acct_latency_mean"], 150.0)

    # Single-observation account ACT_SINGLE: falls back to global training means
    assert out.loc[3, "acct_txn_count"] == 0.0
    assert np.isclose(out.loc[3, "acct_payload_mean"], fe.global_payload_mean_)
    assert np.isclose(out.loc[3, "acct_latency_mean"], fe.global_latency_mean_)


def test_group_aggregations_missing_account_ids_in_train_and_inference():
    train_df = _make_df(5)
    train_df["account_id"] = ["ACT_1", "ACT_1", None, "", "   "]
    train_df["payload_size_kb"] = [10.0, 30.0, 100.0, 200.0, 300.0]
    train_df["latency_ms"] = [20.0, 40.0, 80.0, 160.0, 200.0]

    fe = TelemetryFeatureEngineer(enable_target_encoding=False)
    train_out = fe.fit_transform(train_df, train_df["is_anomaly"])

    assert "UNKNOWN" not in fe.acct_count_map_
    assert "" not in fe.acct_count_map_
    assert list(fe.acct_count_map_.keys()) == ["ACT_1"]

    # Missing/blank account_id rows in training must use unseen fallback
    for idx in [2, 3, 4]:
        assert train_out.loc[idx, "acct_txn_count"] == 0.0
        assert np.isclose(train_out.loc[idx, "acct_payload_mean"], fe.global_payload_mean_)
        assert np.isclose(train_out.loc[idx, "acct_latency_mean"], fe.global_latency_mean_)

    # Missing/blank account_id rows at inference must also use unseen fallback
    infer_df = _make_df(2)
    infer_df["account_id"] = [None, ""]
    infer_out = fe.transform(infer_df)
    for idx in [0, 1]:
        assert infer_out.loc[idx, "acct_txn_count"] == 0.0
        assert np.isclose(infer_out.loc[idx, "acct_payload_mean"], fe.global_payload_mean_)
        assert np.isclose(infer_out.loc[idx, "acct_latency_mean"], fe.global_latency_mean_)
