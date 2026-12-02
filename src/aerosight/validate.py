"""Unit 1 Data Cleaning, 6-Dimension Quality Gate, Outlier Audit, and Quarantine Harness."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from aerosight.config import (
    ALLOWED_REGIONS,
    ALLOWED_STATION_IDS,
    ALLOWED_STATION_NAMES,
    AQ_VARS,
    AQI_BAND_BINS,
    DATA_PROCESSED_DIR,
    END_DATE,
    EXPECTED_HOURS_PER_STATION,
    REQUIRED_OBSERVATION_COLUMNS,
    START_DATE,
    STATIONS,
    WEATHER_VARS,
    WMO_WEATHER_MAP,
)
from aerosight.ingest import DataToolkit

OUTLIER_AUDIT_COLS = ["pm2_5", "pm10", "dust", "carbon_monoxide", "us_aqi"]
NON_NEGATIVE_VARS = [
    "pm10",
    "pm2_5",
    "carbon_monoxide",
    "nitrogen_dioxide",
    "sulphur_dioxide",
    "ozone",
    "dust",
    "aerosol_optical_depth",
    "uv_index",
    "us_aqi",
    "precipitation",
    "wind_speed_10m",
    "wind_gusts_10m",
]


def _classify_aqi_band(aqi_value: float) -> str:
    """Map numeric US AQI into EPA severity categories plus extreme dust/smog band."""
    if pd.isna(aqi_value):
        return "Unknown"
    for low, high, label in AQI_BAND_BINS:
        if low <= aqi_value <= high:
            return label
    return "Extreme Dust/Smog >500"


def compute_outlier_audit(df: pd.DataFrame, columns: list[str] = OUTLIER_AUDIT_COLS) -> dict[str, Any]:
    """Compare IQR (1.5x) vs Z-Score (|Z| > 3) outlier detection across key pollutants."""
    audit: dict[str, Any] = {}
    for col in columns:
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        iqr_mask = (series < lower) | (series > upper)

        mean = float(series.mean())
        std = float(series.std(ddof=0))
        if std > 0:
            z_scores = (series - mean) / std
            z_mask = z_scores.abs() > 3.0
        else:
            z_mask = pd.Series(False, index=series.index)

        audit[col] = {
            "q1": round(q1, 3),
            "q3": round(q3, 3),
            "iqr": round(iqr, 3),
            "iqr_lower": round(lower, 3),
            "iqr_upper": round(upper, 3),
            "iqr_outlier_count": int(iqr_mask.sum()),
            "iqr_outlier_pct": round(100.0 * float(iqr_mask.mean()), 2),
            "mean": round(mean, 3),
            "std": round(std, 3),
            "z_outlier_count": int(z_mask.sum()),
            "z_outlier_pct": round(100.0 * float(z_mask.mean()), 2),
            "max_observed": round(float(series.max()), 3),
        }
    return audit


def clean_observations(df: pd.DataFrame, drop_invalid: bool = False) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Standardize, deduplicate, impute, transform, and outlier-flag Hourly Observations."""
    work = df.copy()
    rows_in = len(work)

    # 1. Text normalization (Session 6)
    for text_col in ("station_id", "station_name", "region", "climate_zone"):
        if text_col in work.columns:
            work[text_col] = work[text_col].astype("string").str.strip()
    if "station_id" in work.columns:
        work["station_id"] = work["station_id"].str.upper()
    if "station_name" in work.columns:
        work["station_name"] = work["station_name"].str.title()

    # 2. Type coercion (catches string corruptions like "Free" cleanly)
    work["observed_at"] = pd.to_datetime(work["observed_at"], errors="coerce")
    string_corrupted = 0
    for col in AQ_VARS + WEATHER_VARS:
        if col in work.columns:
            was_non_null = work[col].notna()
            coerced = pd.to_numeric(work[col], errors="coerce")
            string_corrupted += int((was_non_null & coerced.isna()).sum())
            work[col] = coerced.astype("float64")

    # 3. Quarantine impossible/unknown records if requested
    quarantined_rows = 0
    if drop_invalid:
        valid_mask = (
            work["station_id"].isin(ALLOWED_STATION_IDS)
            & work["station_name"].isin(ALLOWED_STATION_NAMES)
            & work["observed_at"].notna()
        )
        for col in NON_NEGATIVE_VARS:
            if col in work.columns:
                valid_mask &= work[col].isna() | (work[col] >= 0.0)
        if "relative_humidity_2m" in work.columns:
            valid_mask &= work["relative_humidity_2m"].isna() | work["relative_humidity_2m"].between(0.0, 100.0)
        if "cloud_cover" in work.columns:
            valid_mask &= work["cloud_cover"].isna() | work["cloud_cover"].between(0.0, 100.0)
        if "temperature_2m" in work.columns:
            valid_mask &= work["temperature_2m"].isna() | work["temperature_2m"].between(-5.0, 55.0)
        quarantined_rows = int((~valid_mask).sum())
        work = work.loc[valid_mask].copy()

    # 4. Chronological sort + deduplication (Session 6)
    work = work.sort_values(["station_id", "observed_at"]).reset_index(drop=True)
    before_dedup = len(work)
    work = work.drop_duplicates(subset=["station_id", "observed_at"], keep="first").reset_index(drop=True)
    duplicates_removed = before_dedup - len(work)

    # 5. Time-ordered per-station ffill/bfill + median imputation
    numeric_cols = [c for c in (AQ_VARS + WEATHER_VARS) if c in work.columns]
    missing_before = int(work[numeric_cols].isnull().sum().sum())
    work[numeric_cols] = work.groupby("station_id", group_keys=False)[numeric_cols].apply(
        lambda grp: grp.ffill().bfill()
    )
    for col in numeric_cols:
        if work[col].isnull().any():
            work[col] = work[col].fillna(work[col].median())

    # 6. Unit 1 Derived Transformations (Session 9)
    work["weather_code"] = work["weather_code"].round().astype("int64")
    work["weather_description"] = work["weather_code"].map(WMO_WEATHER_MAP).fillna("Other")
    work["aqi_band"] = work["us_aqi"].apply(_classify_aqi_band)
    work["is_extreme_aqi_event"] = work["us_aqi"] > 500.0

    # 7. Outlier flags (Session 8) — retain genuine severe smog/dust events
    outlier_audit = compute_outlier_audit(work)
    aqi_bounds = outlier_audit["us_aqi"]
    work["is_iqr_outlier_aqi"] = (work["us_aqi"] < aqi_bounds["iqr_lower"]) | (
        work["us_aqi"] > aqi_bounds["iqr_upper"]
    )
    z_std = aqi_bounds["std"]
    if z_std > 0:
        work["is_z_outlier_aqi"] = ((work["us_aqi"] - aqi_bounds["mean"]) / z_std).abs() > 3.0
    else:
        work["is_z_outlier_aqi"] = False

    stats = {
        "rows_in": int(rows_in),
        "rows_out": int(len(work)),
        "string_values_coerced_nan": int(string_corrupted),
        "quarantined_invalid_rows": int(quarantined_rows),
        "duplicates_removed": int(duplicates_removed),
        "missing_imputed": int(missing_before),
        "extreme_aqi_gt_500_count": int(work["is_extreme_aqi_event"].sum()),
        "outlier_audit": outlier_audit,
    }
    return work, stats


def validate_dataset(df: pd.DataFrame, check_timeliness: bool = True) -> dict[str, Any]:
    """Run the 6-Dimension Quality Gate against Hourly Observations."""
    dimensions: dict[str, dict[str, Any]] = {}

    # 1. Completeness
    missing_req_cols = [c for c in REQUIRED_OBSERVATION_COLUMNS if c not in df.columns]
    if missing_req_cols:
        completeness_ok = False
        completeness_detail = f"Missing required columns: {missing_req_cols}"
    else:
        null_total = int(df[REQUIRED_OBSERVATION_COLUMNS].isnull().sum().sum())
        completeness_ok = null_total == 0
        completeness_detail = f"total_required_nulls={null_total}"
    dimensions["completeness"] = {"passed": completeness_ok, "detail": completeness_detail}

    # 2. Uniqueness
    if {"station_id", "observed_at"}.issubset(df.columns):
        dup_keys = int(df.duplicated(subset=["station_id", "observed_at"]).sum())
        uniqueness_ok = dup_keys == 0
        uniqueness_detail = f"duplicate_composite_keys={dup_keys}"
    else:
        uniqueness_ok = False
        uniqueness_detail = "Composite key columns missing"
    dimensions["uniqueness"] = {"passed": uniqueness_ok, "detail": uniqueness_detail}

    # 3. Consistency
    if {"station_name", "region", "observed_at"}.issubset(df.columns):
        raw_names = df["station_name"].astype(str)
        norm_names = raw_names.str.strip().str.title()
        name_fmt_bad = int((raw_names != norm_names).sum())
        region_bad = int((~df["region"].isin(ALLOWED_REGIONS)).sum())
        dt_ok = pd.api.types.is_datetime64_any_dtype(df["observed_at"])
        consistency_ok = (name_fmt_bad == 0) and (region_bad == 0) and dt_ok
        consistency_detail = (
            f"unformatted_station_names={name_fmt_bad}, invalid_regions={region_bad}, datetime_dtype={dt_ok}"
        )
    else:
        consistency_ok = False
        consistency_detail = "Consistency columns missing"
    dimensions["consistency"] = {"passed": consistency_ok, "detail": consistency_detail}

    # 4. Validity
    numeric_type_failures = [
        c for c in (AQ_VARS + WEATHER_VARS) if c in df.columns and not pd.api.types.is_numeric_dtype(df[c])
    ]
    station_ok = bool(df["station_id"].isin(ALLOWED_STATION_IDS).all()) if "station_id" in df.columns else False
    neg_violations = 0
    for col in NON_NEGATIVE_VARS:
        if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
            neg_violations += int((df[col] < 0).sum())
    rh_ok = (
        bool(df["relative_humidity_2m"].between(0, 100).all())
        if "relative_humidity_2m" in df.columns and pd.api.types.is_numeric_dtype(df["relative_humidity_2m"])
        else False
    )
    cc_ok = (
        bool(df["cloud_cover"].between(0, 100).all())
        if "cloud_cover" in df.columns and pd.api.types.is_numeric_dtype(df["cloud_cover"])
        else False
    )
    temp_ok = (
        bool(df["temperature_2m"].between(-5, 55).all())
        if "temperature_2m" in df.columns and pd.api.types.is_numeric_dtype(df["temperature_2m"])
        else False
    )
    validity_ok = (
        len(numeric_type_failures) == 0
        and station_ok
        and neg_violations == 0
        and rh_ok
        and cc_ok
        and temp_ok
    )
    dimensions["validity"] = {
        "passed": validity_ok,
        "detail": (
            f"non_numeric_cols={numeric_type_failures}, station_ids_valid={station_ok}, "
            f"negative_violations={neg_violations}, rh_ok={rh_ok}, cloud_ok={cc_ok}, temp_ok={temp_ok}"
        ),
    }

    # 5. Accuracy (physical plausibility with documented reanalysis tolerance)
    if not numeric_type_failures and {"pm2_5", "pm10", "dew_point_2m", "temperature_2m", "wind_gusts_10m", "wind_speed_10m"}.issubset(df.columns):
        n = max(1, len(df))
        pm_viol = int((df["pm2_5"] > df["pm10"] * 1.15 + 1.0).sum())
        dew_viol = int((df["dew_point_2m"] > df["temperature_2m"] + 0.5).sum())
        gust_viol = int((df["wind_gusts_10m"] < df["wind_speed_10m"] - 0.5).sum())
        consistent_rate = 1.0 - max(pm_viol, dew_viol, gust_viol) / n
        accuracy_ok = consistent_rate >= 0.99
        accuracy_detail = (
            f"pm25_gt_pm10_tol={pm_viol}, dew_gt_temp_tol={dew_viol}, "
            f"gust_lt_wind_tol={gust_viol}, consistency_rate={consistent_rate:.4f}"
        )
    else:
        accuracy_ok = False
        accuracy_detail = "Required physical columns missing or non-numeric"
    dimensions["accuracy"] = {"passed": accuracy_ok, "detail": accuracy_detail}

    # 6. Timeliness
    if check_timeliness and "observed_at" in df.columns and pd.api.types.is_datetime64_any_dtype(df["observed_at"]):
        min_ts = df["observed_at"].min()
        max_ts = df["observed_at"].max()
        counts_per_station = df.groupby("station_id")["observed_at"].nunique().to_dict()
        full_grid = all(cnt == EXPECTED_HOURS_PER_STATION for cnt in counts_per_station.values()) and (
            len(counts_per_station) == len(STATIONS)
        )
        span_ok = (str(min_ts)[:10] == START_DATE) and (str(max_ts)[:10] == END_DATE)
        timeliness_ok = full_grid and span_ok
        dimensions["timeliness"] = {
            "passed": timeliness_ok,
            "detail": f"span={min_ts}..{max_ts}, per_station_hours={counts_per_station}",
        }
    else:
        dimensions["timeliness"] = {
            "passed": not check_timeliness,
            "detail": "Timeliness grid check skipped for partial payload"
            if not check_timeliness
            else "Missing datetime column",
        }

    all_passed = all(d["passed"] for d in dimensions.values())
    return {
        "all_passed": bool(all_passed),
        "row_count": int(len(df)),
        "dimensions": dimensions,
    }


def build_quarantine_payload(sample_df: pd.DataFrame) -> pd.DataFrame:
    """Create a Quarantine Payload injecting all 6 real-world dirty data defects."""
    dirty = sample_df.copy().reset_index(drop=True)
    # 1. Missing sensor values
    dirty.loc[0, "pm2_5"] = np.nan
    dirty.loc[1, "temperature_2m"] = np.nan
    # 2. Exact composite-key duplicate row
    dup_row = dirty.iloc[[2]].copy()
    # 3. Casing & trailing whitespace inconsistency
    dirty.loc[3, "station_name"] = " gurugram  "
    # 4. String value inside numeric column (CampusMart "Free" bug from Session 7)
    dirty["pm2_5"] = dirty["pm2_5"].astype(object)
    dirty.loc[4, "pm2_5"] = "Free"
    # 5. Impossible negative pollutant value
    dirty.loc[5, "pm10"] = -15.0
    # 6. Unknown Monitoring Station
    bad_station = dirty.iloc[[6]].copy()
    bad_station["station_id"] = "STN_MARS"
    bad_station["station_name"] = "Mars"

    return pd.concat([dirty, dup_row, bad_station], ignore_index=True)


def run_unit1_pipeline(refresh_live: bool = False) -> dict[str, Any]:
    """Execute full Unit 1 acquisition, SQLite storage, Quality Gate, and Quarantine verification."""
    toolkit = DataToolkit()
    toolkit.write_stations_csv()
    _, aq_mode = toolkit.fetch_air_quality(refresh_live=refresh_live)
    _, wx_mode = toolkit.fetch_weather(refresh_live=refresh_live)
    bulletins, rss_mode = toolkit.fetch_advisory_bulletins(refresh_live=refresh_live)

    raw_merged = toolkit.build_sqlite_store(aq_mode=aq_mode, weather_mode=wx_mode, rss_mode=rss_mode)
    raw_inspection = toolkit.inspect(raw_merged)

    clean_df, clean_stats = clean_observations(raw_merged, drop_invalid=False)
    gate_report = validate_dataset(clean_df, check_timeliness=True)
    if not gate_report["all_passed"]:
        raise RuntimeError(f"Primary dataset failed 6-Dimension Quality Gate: {gate_report}")

    # Persist curated Parquet & update SQLite hourly_observations table
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    clean_path = DATA_PROCESSED_DIR / "observations_clean_v1.parquet"
    clean_df.to_parquet(clean_path, index=False)
    clean_df.to_sql("hourly_observations", toolkit.engine, if_exists="replace", index=False)

    # Verify Quarantine Payload harness catches every fault
    quarantine_raw = build_quarantine_payload(clean_df.head(12))
    quarantine_raw_gate = validate_dataset(quarantine_raw, check_timeliness=False)
    quarantine_cleaned, quarantine_stats = clean_observations(quarantine_raw, drop_invalid=True)

    full_report = {
        "acquisition_mode": {"air_quality": aq_mode, "weather": wx_mode, "advisory_rss": rss_mode},
        "advisory_bulletins_count": len(bulletins),
        "raw_inspection_summary": {
            "shape": raw_inspection["shape"],
            "total_nulls": raw_inspection["total_nulls"],
            "duplicate_keys": raw_inspection["duplicate_keys"],
        },
        "cleaning_stats": clean_stats,
        "quality_gate": gate_report,
        "quarantine_harness": {
            "raw_payload_passed": quarantine_raw_gate["all_passed"],
            "failed_dimensions": [
                k for k, v in quarantine_raw_gate["dimensions"].items() if not v["passed"]
            ],
            "cleaning_stats": quarantine_stats,
            "clean_rows_retained": int(len(quarantine_cleaned)),
        },
    }
    (DATA_PROCESSED_DIR / "quality_report_v1.json").write_text(
        json.dumps(full_report, indent=2, default=str), encoding="utf-8"
    )
    return full_report
