"""Unit 3 Feature Engineering, Chronological Boundary, and Zero-Leakage Tests."""

import pandas as pd

from aerosight.config import (
    AQI_ALERT_THRESHOLD,
    CATEGORICAL_FEATURES,
    DATA_ML_DIR,
    DATA_PROCESSED_DIR,
    FORECAST_HORIZON_HOURS,
    NUMERIC_FEATURES,
    TARGET_COL,
)


def test_strict_chronological_train_test_split() -> None:
    train_df = pd.read_parquet(DATA_ML_DIR / "features_train_v1.parquet")
    test_df = pd.read_parquet(DATA_ML_DIR / "features_test_v1.parquet")

    train_ts = pd.to_datetime(train_df["observed_at"])
    test_ts = pd.to_datetime(test_df["observed_at"])
    assert train_ts.max() < test_ts.min(), "Temporal leakage: train timestamps overlap or follow test!"
    assert train_df["station_id"].nunique() == 6
    assert test_df["station_id"].nunique() == 6


def test_target_matches_exact_t_plus_6h_per_station() -> None:
    clean_df = pd.read_parquet(DATA_PROCESSED_DIR / "observations_clean_v1.parquet")
    clean_df["observed_at"] = pd.to_datetime(clean_df["observed_at"])
    clean_df = clean_df.sort_values(["station_id", "observed_at"]).reset_index(drop=True)

    train_df = pd.read_parquet(DATA_ML_DIR / "features_train_v1.parquet")
    train_df["observed_at"] = pd.to_datetime(train_df["observed_at"])

    # Verify target equals ground-truth us_aqi at exact t + 6h within the same station
    ggn_clean = clean_df[clean_df["station_id"] == "STN_GGN"].set_index("observed_at")["us_aqi"]
    ggn_feat = train_df[train_df["station_id"] == "STN_GGN"].head(20)
    for row in ggn_feat.itertuples():
        future_ts = row.observed_at + pd.Timedelta(hours=FORECAST_HORIZON_HOURS)
        expected_target = int(ggn_clean.loc[future_ts] >= AQI_ALERT_THRESHOLD)
        assert row.severe_smog_next_6h == expected_target

        # Verify lag_1h strictly equals t - 1h within the same station
        prev_ts = row.observed_at - pd.Timedelta(hours=1)
        assert abs(row.us_aqi_lag_1h - ggn_clean.loc[prev_ts]) < 1e-6


def test_no_target_or_timestamp_columns_in_model_features() -> None:
    model_cols = set(NUMERIC_FEATURES + CATEGORICAL_FEATURES)
    forbidden = {TARGET_COL, "target_aqi_t_plus_6h", "observed_at", "is_extreme_aqi_event"}
    assert model_cols.isdisjoint(forbidden), f"Leakage column found in features: {model_cols & forbidden}"


def test_rss_tfidf_is_decoupled_from_forecast_features() -> None:
    tfidf_df = pd.read_csv(DATA_ML_DIR / "rss_tfidf_top_terms.csv")
    assert len(tfidf_df) >= 10
    assert {"term", "mean_tfidf_weight", "bow_raw_count"}.issubset(tfidf_df.columns)
    assert set(NUMERIC_FEATURES + CATEGORICAL_FEATURES).isdisjoint(set(tfidf_df["term"].tolist()))
