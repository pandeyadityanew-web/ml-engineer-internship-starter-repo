"""
Attenomy ML Engineering: Domain Feature Engineering.

Implements reusable, typed, leak-free feature transformations for telemetry
anomaly detection:
1. Numerical ratio features (division-by-zero safe).
2. Log1p transformations for heavy-tailed non-negative numerical features.
3. Cyclical time features (sine/cosine of hour-of-day and day-of-week).
4. Non-linear binned & behavioral interaction features (retry threshold, error x retry).
5. Fold-isolated smoothed out-of-fold target encoding for categorical features.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import StratifiedKFold

from src.pipeline import BASE_CATEGORICAL_FEATURES, BASE_NUMERIC_FEATURES

RATIO_FEATURES = [
    "payload_per_retry",
    "latency_per_kb",
    "throughput_kb_per_sec",
]

LOG_FEATURES = [
    "log_payload_size_kb",
    "log_latency_ms",
    "log_session_duration_sec",
]

CYCLICAL_TIME_FEATURES = [
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
]

BINNED_INTERACTION_FEATURES = [
    "has_error",
    "high_retry_flag",
    "error_x_retry",
    "is_large_payload",
]

TARGET_ENCODED_COLS = ["error_code", "interaction_type", "channel"]
TARGET_ENCODED_FEATURES = [f"{col}_te" for col in TARGET_ENCODED_COLS]


class TelemetryFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Leak-free feature engineering transformer for Attenomy telemetry data.

    Input columns expected:
        - Numerical: session_duration_sec, payload_size_kb, latency_ms, retry_count
        - Categorical: interaction_type, channel, error_code, client_tier, region
        - Timestamp (for cyclical time): timestamp

    Output columns:
        Retains base numerical and categorical columns and appends enabled
        engineered numerical feature groups.
    """

    def __init__(
        self,
        enable_ratios: bool = True,
        enable_log_transforms: bool = True,
        enable_cyclical_time: bool = True,
        enable_binned_interactions: bool = True,
        enable_target_encoding: bool = True,
        smoothing: float = 20.0,
        n_oof_splits: int = 5,
        seed: int = 42,
    ) -> None:
        self.enable_ratios = enable_ratios
        self.enable_log_transforms = enable_log_transforms
        self.enable_cyclical_time = enable_cyclical_time
        self.enable_binned_interactions = enable_binned_interactions
        self.enable_target_encoding = enable_target_encoding
        self.smoothing = smoothing
        self.n_oof_splits = n_oof_splits
        self.seed = seed

    def get_numeric_feature_names(self) -> list[str]:
        """Return the list of numerical columns produced by the current config."""
        cols = list(BASE_NUMERIC_FEATURES)
        if self.enable_ratios:
            cols.extend(RATIO_FEATURES)
        if self.enable_log_transforms:
            cols.extend(LOG_FEATURES)
        if self.enable_cyclical_time:
            cols.extend(CYCLICAL_TIME_FEATURES)
        if self.enable_binned_interactions:
            cols.extend(BINNED_INTERACTION_FEATURES)
        if self.enable_target_encoding:
            cols.extend(TARGET_ENCODED_FEATURES)
        return cols

    def get_categorical_feature_names(self) -> list[str]:
        """Return categorical columns preserved for downstream one-hot encoding."""
        return list(BASE_CATEGORICAL_FEATURES)

    def _compute_smoothed_mapping(
        self,
        series: pd.Series,
        target: pd.Series,
        prior: float,
    ) -> dict[str, float]:
        stats = target.groupby(series.astype(str)).agg(["count", "mean"])
        counts = stats["count"]
        means = stats["mean"]
        smoothed = (counts * means + self.smoothing * prior) / (
            counts + self.smoothing
        )
        return smoothed.to_dict()

    def fit(self, x: pd.DataFrame, y: pd.Series | None = None) -> TelemetryFeatureEngineer:
        """Fit target-encoding mappings exclusively on the provided training fold."""
        if self.enable_target_encoding:
            if y is None:
                raise ValueError(
                    "Target y is required when enable_target_encoding=True."
                )
            y_series = pd.Series(y).reset_index(drop=True)
            self.prior_ = float(y_series.mean())
            self.te_mappings_: dict[str, dict[str, float]] = {}
            for col in TARGET_ENCODED_COLS:
                col_series = (
                    x[col].fillna("UNKNOWN").astype(str).reset_index(drop=True)
                )
                self.te_mappings_[col] = self._compute_smoothed_mapping(
                    col_series, y_series, self.prior_
                )
        return self

    def _add_deterministic_features(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        duration = pd.to_numeric(out["session_duration_sec"], errors="coerce")
        payload = pd.to_numeric(out["payload_size_kb"], errors="coerce")
        latency = pd.to_numeric(out["latency_ms"], errors="coerce")
        retries = pd.to_numeric(out["retry_count"], errors="coerce").fillna(0.0)

        if self.enable_ratios:
            out["payload_per_retry"] = payload / (retries.clip(lower=0.0) + 1.0)
            out["latency_per_kb"] = latency / payload.clip(lower=1e-3)
            out["throughput_kb_per_sec"] = payload / duration.clip(lower=1.0)

        if self.enable_log_transforms:
            out["log_payload_size_kb"] = np.log1p(payload.clip(lower=0.0))
            out["log_latency_ms"] = np.log1p(latency.clip(lower=0.0))
            out["log_session_duration_sec"] = np.log1p(duration.clip(lower=0.0))

        if self.enable_cyclical_time:
            ts = pd.to_datetime(out["timestamp"], errors="coerce", utc=True)
            hour = ts.dt.hour.fillna(0).astype(float)
            dow = ts.dt.dayofweek.fillna(0).astype(float)
            out["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
            out["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
            out["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
            out["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)

        if self.enable_binned_interactions:
            err_str = out["error_code"].fillna("NO_ERROR").astype(str).str.upper()
            has_err = (err_str != "NO_ERROR").astype(int)
            out["has_error"] = has_err
            out["high_retry_flag"] = (retries >= 3).astype(int)
            out["error_x_retry"] = has_err * retries.clip(lower=0.0)
            out["is_large_payload"] = (payload.fillna(0.0) > 35.0).astype(int)

        return out

    def fit_transform(
        self, x: pd.DataFrame, y: pd.Series | None = None, **fit_params
    ) -> pd.DataFrame:
        """
        Fit on training fold and return out-of-fold target-encoded features.

        Using internal out-of-fold encoding during fit_transform prevents the
        downstream estimator from overfitting to target statistics on the
        training fold itself.
        """
        self.fit(x, y)
        out = self._add_deterministic_features(x)

        if self.enable_target_encoding:
            y_series = pd.Series(y).reset_index(drop=True)
            n_splits = min(self.n_oof_splits, int(y_series.value_counts().min()))
            if n_splits >= 2:
                skf = StratifiedKFold(
                    n_splits=n_splits, shuffle=True, random_state=self.seed
                )
                for col in TARGET_ENCODED_COLS:
                    col_series = (
                        x[col].fillna("UNKNOWN").astype(str).reset_index(drop=True)
                    )
                    oof_vals = np.full(len(x), self.prior_, dtype=float)
                    for tr_idx, va_idx in skf.split(x, y_series):
                        tr_prior = float(y_series.iloc[tr_idx].mean())
                        mapping = self._compute_smoothed_mapping(
                            col_series.iloc[tr_idx],
                            y_series.iloc[tr_idx],
                            tr_prior,
                        )
                        oof_vals[va_idx] = (
                            col_series.iloc[va_idx].map(mapping).fillna(tr_prior).to_numpy()
                        )
                    out[f"{col}_te"] = oof_vals
            else:
                for col in TARGET_ENCODED_COLS:
                    col_series = x[col].fillna("UNKNOWN").astype(str)
                    out[f"{col}_te"] = (
                        col_series.map(self.te_mappings_[col])
                        .fillna(self.prior_)
                        .astype(float)
                    )

        return out

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        """Apply deterministic and training-fitted target-encoded features."""
        out = self._add_deterministic_features(x)
        if self.enable_target_encoding:
            if not hasattr(self, "te_mappings_"):
                raise RuntimeError("TelemetryFeatureEngineer must be fitted before transform.")
            for col in TARGET_ENCODED_COLS:
                col_series = x[col].fillna("UNKNOWN").astype(str)
                out[f"{col}_te"] = (
                    col_series.map(self.te_mappings_[col])
                    .fillna(self.prior_)
                    .astype(float)
                )
        return out
