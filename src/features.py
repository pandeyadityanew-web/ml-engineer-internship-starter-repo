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

GROUP_AGG_FEATURES = [
    "acct_txn_count",
    "acct_payload_mean",
    "payload_vs_acct_mean_ratio",
    "acct_latency_mean",
]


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
        enable_group_aggregations: bool = True,
        smoothing: float = 20.0,
        n_oof_splits: int = 5,
        seed: int = 42,
    ) -> None:
        self.enable_ratios = enable_ratios
        self.enable_log_transforms = enable_log_transforms
        self.enable_cyclical_time = enable_cyclical_time
        self.enable_binned_interactions = enable_binned_interactions
        self.enable_target_encoding = enable_target_encoding
        self.enable_group_aggregations = enable_group_aggregations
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
        if getattr(self, "enable_group_aggregations", False):
            cols.extend(GROUP_AGG_FEATURES)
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
        """
        Fit target-encoding and group-aggregation mappings on the training fold.

        Group aggregation semantics:
            - Missing or blank account_id values are excluded from grouping so
              they never form a learned 'UNKNOWN' group and are treated as unseen.
            - acct_txn_count represents training-fold account frequency, not
              real-time transaction history.
        """
        if getattr(self, "enable_group_aggregations", False):
            payload = pd.to_numeric(x["payload_size_kb"], errors="coerce")
            latency = pd.to_numeric(x["latency_ms"], errors="coerce")
            self.global_payload_mean_ = (
                float(payload.mean()) if payload.notna().any() else 0.0
            )
            self.global_latency_mean_ = (
                float(latency.mean()) if latency.notna().any() else 0.0
            )
            if "account_id" in x.columns:
                raw_acct = x["account_id"].astype("string").str.strip()
                valid_mask = raw_acct.notna() & (raw_acct != "")
                grp_df = pd.DataFrame(
                    {
                        "acct": raw_acct[valid_mask].astype(str),
                        "payload": payload[valid_mask],
                        "latency": latency[valid_mask],
                    }
                )
                agg = grp_df.groupby("acct").agg(
                    count=("acct", "size"),
                    payload_sum=("payload", "sum"),
                    payload_count=("payload", "count"),
                    payload_mean=("payload", "mean"),
                    latency_sum=("latency", "sum"),
                    latency_count=("latency", "count"),
                    latency_mean=("latency", "mean"),
                )
                self.acct_count_map_ = agg["count"].astype(float).to_dict()
                self.acct_payload_sum_map_ = agg["payload_sum"].astype(float).to_dict()
                self.acct_payload_cnt_map_ = agg["payload_count"].astype(float).to_dict()
                self.acct_payload_map_ = (
                    agg["payload_mean"]
                    .fillna(self.global_payload_mean_)
                    .astype(float)
                    .to_dict()
                )
                self.acct_latency_sum_map_ = agg["latency_sum"].astype(float).to_dict()
                self.acct_latency_cnt_map_ = agg["latency_count"].astype(float).to_dict()
                self.acct_latency_map_ = (
                    agg["latency_mean"]
                    .fillna(self.global_latency_mean_)
                    .astype(float)
                    .to_dict()
                )
            else:
                self.acct_count_map_ = {}
                self.acct_payload_sum_map_ = {}
                self.acct_payload_cnt_map_ = {}
                self.acct_payload_map_ = {}
                self.acct_latency_sum_map_ = {}
                self.acct_latency_cnt_map_ = {}
                self.acct_latency_map_ = {}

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

        if getattr(self, "enable_group_aggregations", False):
            if not hasattr(self, "acct_payload_map_"):
                raise RuntimeError(
                    "TelemetryFeatureEngineer must be fitted before transform."
                )
            if "account_id" in out.columns:
                raw_acct = out["account_id"].astype("string").str.strip()
                valid_mask = raw_acct.notna() & (raw_acct != "")
                acct_clean = raw_acct.where(valid_mask, other="__MISSING__").astype(str)
                out["acct_txn_count"] = acct_clean.map(self.acct_count_map_).fillna(0.0)
                out["acct_payload_mean"] = acct_clean.map(self.acct_payload_map_).fillna(
                    self.global_payload_mean_
                )
                out["acct_latency_mean"] = acct_clean.map(self.acct_latency_map_).fillna(
                    self.global_latency_mean_
                )
            else:
                out["acct_txn_count"] = 0.0
                out["acct_payload_mean"] = self.global_payload_mean_
                out["acct_latency_mean"] = self.global_latency_mean_

            safe_acct_payload = out["acct_payload_mean"].clip(lower=1e-3)
            out["payload_vs_acct_mean_ratio"] = (
                payload.fillna(self.global_payload_mean_) / safe_acct_payload
            )

        return out

    def _add_loo_group_features(self, x: pd.DataFrame, out: pd.DataFrame) -> pd.DataFrame:
        """Compute leave-one-out account group aggregations during fit_transform."""
        payload = pd.to_numeric(x["payload_size_kb"], errors="coerce")
        latency = pd.to_numeric(x["latency_ms"], errors="coerce")

        if "account_id" in x.columns:
            raw_acct = x["account_id"].astype("string").str.strip()
            valid_mask = raw_acct.notna() & (raw_acct != "")
            acct_clean = raw_acct.where(valid_mask, other="__MISSING__").astype(str)

            tot_cnt = acct_clean.map(self.acct_count_map_).fillna(0.0)
            out["acct_txn_count"] = np.where(valid_mask, np.maximum(tot_cnt - 1.0, 0.0), 0.0)

            p_sum = acct_clean.map(self.acct_payload_sum_map_).fillna(0.0)
            p_cnt = acct_clean.map(self.acct_payload_cnt_map_).fillna(0.0)
            p_not_na = payload.notna()
            loo_p_sum = np.where(p_not_na, p_sum - payload.fillna(0.0), p_sum)
            loo_p_cnt = np.where(p_not_na, p_cnt - 1.0, p_cnt)
            out["acct_payload_mean"] = np.where(
                valid_mask & (loo_p_cnt > 0),
                loo_p_sum / np.maximum(loo_p_cnt, 1.0),
                self.global_payload_mean_,
            )

            l_sum = acct_clean.map(self.acct_latency_sum_map_).fillna(0.0)
            l_cnt = acct_clean.map(self.acct_latency_cnt_map_).fillna(0.0)
            l_not_na = latency.notna()
            loo_l_sum = np.where(l_not_na, l_sum - latency.fillna(0.0), l_sum)
            loo_l_cnt = np.where(l_not_na, l_cnt - 1.0, l_cnt)
            out["acct_latency_mean"] = np.where(
                valid_mask & (loo_l_cnt > 0),
                loo_l_sum / np.maximum(loo_l_cnt, 1.0),
                self.global_latency_mean_,
            )
        else:
            out["acct_txn_count"] = 0.0
            out["acct_payload_mean"] = self.global_payload_mean_
            out["acct_latency_mean"] = self.global_latency_mean_

        safe_acct_payload = pd.Series(out["acct_payload_mean"], index=out.index).clip(lower=1e-3)
        out["payload_vs_acct_mean_ratio"] = (
            payload.fillna(self.global_payload_mean_) / safe_acct_payload
        )
        return out

    def fit_transform(
        self, x: pd.DataFrame, y: pd.Series | None = None, **fit_params
    ) -> pd.DataFrame:
        """
        Fit on training fold and return leakage-safe training features.

        Uses internal out-of-fold target encoding and leave-one-out account
        group aggregations so no training row contributes its own target or
        feature values to its own engineered representations.
        """
        self.fit(x, y)
        out = self._add_deterministic_features(x)
        if getattr(self, "enable_group_aggregations", False):
            out = self._add_loo_group_features(x, out)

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
