
"""
Attenomy ML Engineering: Data Cleaning Pipeline
Cleans raw telemetry data and exports Snappy-compressed Parquet.
"""

import argparse
import os

import pandas as pd

if __package__:
    from .utils import load_data, train_val_test_split
else:
    from utils import load_data, train_val_test_split

def clean_telemetry_pipeline(input_path: str, output_path: str) -> None:
    """Clean telemetry data using training-only imputation statistics."""

    print("[1/5] Loading raw dataset...")
    df = load_data(input_path)
    print(f"      Original shape: {df.shape}")

    # Remove duplicate transaction records.
    print("[2/5] Removing duplicates and normalizing columns...")
    df = df.drop_duplicates(subset=["transaction_id"], keep="first")
    df = df.reset_index(drop=True)

    # Normalize categorical columns.
    df["channel"] = df["channel"].astype("string").str.strip().str.lower()
    df["interaction_type"] = (
        df["interaction_type"].astype("string").str.strip().str.lower()
    )
    df["region"] = df["region"].astype("string").str.strip().str.lower()

    # Normalize error codes.
    df["error_code"] = (
        df["error_code"]
        .astype("string")
        .str.strip()
        .str.upper()
        .replace("", pd.NA)
        .fillna("NO_ERROR")
    )

    # Normalize client tier labels.
    df["client_tier"] = (
        df["client_tier"].astype("string").str.strip().str.lower()
    )
    df["client_tier"] = df["client_tier"].replace("", pd.NA)

    df["client_tier"] = (
        df["client_tier"]
        .map({
            "starter": "Starter",
            "pro": "Pro",
            "enterprise": "Enterprise",
            "vip": "VIP",
        })
        .fillna(df["client_tier"])
    )

    # Convert timestamp to datetime.
    df["timestamp"] = pd.to_datetime(
        df["timestamp"], errors="coerce", utc=True
    )

    # Convert invalid and negative durations into missing values.
    df["session_duration_sec"] = pd.to_numeric(
        df["session_duration_sec"], errors="coerce"
    )
    df.loc[df["session_duration_sec"] < 0, "session_duration_sec"] = pd.NA

    print("[3/5] Creating stratified train/validation/test splits...")

    train_df, val_df, test_df = train_val_test_split(
        df,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        stratify_col="is_anomaly",
        seed=42,
    )

    # Add split labels to the combined dataset.
    df["split"] = "train"
    df.loc[val_df.index, "split"] = "validation"
    df.loc[test_df.index, "split"] = "test"

    # Calculate imputation values using training data only.
    duration_median = train_df["session_duration_sec"].median()

    client_tier_mode = train_df["client_tier"].mode()
    client_tier_fill = (
        client_tier_mode.iloc[0]
        if not client_tier_mode.empty
        else "Starter"
    )

    print("[4/5] Applying training-derived imputation values...")

    df["session_duration_sec"] = (
        df["session_duration_sec"].fillna(duration_median)
    )
    df["client_tier"] = df["client_tier"].fillna(client_tier_fill)

    # Final validation.
    assert df["session_duration_sec"].notna().all()
    assert df["client_tier"].notna().all()
    assert (df["session_duration_sec"] >= 0).all()
    assert df["is_anomaly"].isin([0, 1]).all()
    assert df["split"].notna().all()

    assert len(train_df) + len(val_df) + len(test_df) == len(df)

    print("[5/5] Exporting cleaned dataset...")

    output_dir = os.path.dirname(output_path) or "."
    os.makedirs(output_dir, exist_ok=True)

    df.to_parquet(
        output_path,
        compression="snappy",
        index=False,
    )

    print("\n========== CLEANING SUMMARY ==========")
    print(f"Cleaned shape: {df.shape}")
    print(f"Training rows: {len(train_df)}")
    print(f"Validation rows: {len(val_df)}")
    print(f"Test rows: {len(test_df)}")

    print("\nSplit distribution:")
    print(df["split"].value_counts())

    print("\nAnomaly distribution by split:")
    print(pd.crosstab(df["split"], df["is_anomaly"]))

    print(f"\nSession duration median: {duration_median:.2f}")
    print(f"Client tier imputation: {client_tier_fill}")

    print("\nMissing values:")
    print(df.isna().sum())

    print(f"\nSUCCESS: Saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Attenomy Telemetry Cleaning Pipeline"
    )

    parser.add_argument(
        "--input",
        default="data/raw/attenomy_telemetry_raw.csv",
        help="Input dataset path",
    )

    parser.add_argument(
        "--output",
        default="data/clean/clean.parquet",
        help="Output Parquet path",
    )

    args = parser.parse_args()

    clean_telemetry_pipeline(args.input, args.output)


if __name__ == "__main__":
    main()
