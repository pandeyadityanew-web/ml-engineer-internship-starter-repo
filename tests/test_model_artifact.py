"""Tests for the serialized preprocessing-and-model pipeline artifact."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ARTIFACT_PATH = Path(__file__).resolve().parents[1] / "models" / "best_model.joblib"


def test_best_model_artifact_reloads_and_predicts_unseen_rows():
    assert ARTIFACT_PATH.exists(), f"Missing model artifact: {ARTIFACT_PATH}"
    model = joblib.load(ARTIFACT_PATH)

    unseen = pd.DataFrame(
        [
            {
                "transaction_id": "TRX_UNSEEN_1",
                "account_id": "ACT_UNSEEN_1",
                "timestamp": pd.Timestamp("2026-09-15 14:30:00+00:00"),
                "interaction_type": "api_query",
                "channel": "web_app",
                "session_duration_sec": 120.0,
                "payload_size_kb": 15.0,
                "latency_ms": 65.0,
                "retry_count": 0,
                "error_code": "NO_ERROR",
                "client_tier": "Pro",
                "region": "us-east-1",
            },
            {
                "transaction_id": "TRX_UNSEEN_2",
                "account_id": "ACT_UNSEEN_2",
                "timestamp": pd.Timestamp("2026-09-20 03:15:00+00:00"),
                "interaction_type": "batch_sync",
                "channel": "UNSEEN_CHANNEL",
                "session_duration_sec": np.nan,
                "payload_size_kb": 250.0,
                "latency_ms": 420.0,
                "retry_count": 4,
                "error_code": "ERR_TIMEOUT",
                "client_tier": None,
                "region": "eu-central-1",
            },
        ]
    )

    preds = model.predict(unseen)
    probs = model.predict_proba(unseen)

    assert preds.shape == (2,)
    assert probs.shape == (2, 2)
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert not np.isnan(probs).any()

    # Reload in a second call to confirm deterministic predictions
    model_reloaded = joblib.load(ARTIFACT_PATH)
    assert np.allclose(model_reloaded.predict_proba(unseen), probs)
