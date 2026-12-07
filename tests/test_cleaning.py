
"""Tests for the telemetry data cleaning pipeline."""

import pandas as pd

from src.cleaning import clean_telemetry_pipeline


def test_clean_telemetry_pipeline(tmp_path):
    # Create a small sample dataset.
    rows = []

    for i in range(40):
        rows.append(
            {
                "transaction_id": f"TXN_{i}",
                "account_id": f"ACC_{i}",
                "timestamp": "2026-12-01 10:00:00",
                "interaction_type": "LOGIN",
                "channel": " WEB_APP ",
                "session_duration_sec": (
                    -5 if i == 0 else "invalid" if i == 1 else 100 + i
                ),
                "payload_size_kb": 15.0 + i,
                "latency_ms": 50.0 + i,
                "retry_count": i % 3,
                "error_code": None if i == 3 else " e001 ",
                "client_tier": None if i == 2 else "starter",
                "region": " NORTH ",
                "is_anomaly": i % 2,
            }
        )

    raw_df = pd.DataFrame(rows)

    # Add a duplicate transaction.
    raw_df = pd.concat(
        [raw_df, raw_df.iloc[[0]]],
        ignore_index=True,
    )

    input_file = tmp_path / "raw.csv"
    output_file = tmp_path / "output" / "clean.parquet"

    raw_df.to_csv(input_file, index=False)

    # Run the cleaning pipeline.
    clean_telemetry_pipeline(
        str(input_file),
        str(output_file),
    )

    # Verify that the Parquet file was created.
    assert output_file.exists()

    cleaned_df = pd.read_parquet(output_file)

    # Verify duplicate removal.
    assert len(cleaned_df) == 40
    assert cleaned_df["transaction_id"].is_unique

    # Verify split sizes.
    split_counts = cleaned_df["split"].value_counts().to_dict()

    assert split_counts == {
        "train": 28,
        "validation": 6,
        "test": 6,
    }

    # Verify categorical normalization.
    assert cleaned_df["channel"].eq("web_app").all()
    assert cleaned_df["interaction_type"].eq("login").all()
    assert cleaned_df["region"].eq("north").all()

    # Verify error-code normalization.
    assert cleaned_df["error_code"].eq("E001").sum() == 39
    assert cleaned_df["error_code"].eq("NO_ERROR").sum() == 1

    # Verify missing-value handling.
    assert cleaned_df["session_duration_sec"].notna().all()
    assert cleaned_df["client_tier"].notna().all()
    assert (cleaned_df["session_duration_sec"] >= 0).all()

    # Verify that the split column is present.
    assert "split" in cleaned_df.columns

    # Verify that no missing values remain.
    assert cleaned_df.isna().sum().sum() == 0
