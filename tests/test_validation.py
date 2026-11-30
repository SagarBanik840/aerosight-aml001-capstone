"""Unit 1 Quality Gate, SQLite Store, and Quarantine Payload verification tests."""

import sqlite3

import pandas as pd

from vayupulse.config import DATA_PROCESSED_DIR, EXPECTED_HOURS_PER_STATION, STATIONS
from vayupulse.validate import build_quarantine_payload, clean_observations, validate_dataset


def test_clean_observations_passes_all_6_quality_gates() -> None:
    clean_path = DATA_PROCESSED_DIR / "observations_clean_v1.parquet"
    assert clean_path.exists(), f"Missing curated dataset at {clean_path}"

    df = pd.read_parquet(clean_path)
    assert len(df) == EXPECTED_HOURS_PER_STATION * len(STATIONS)
    assert df["station_id"].nunique() == len(STATIONS)

    report = validate_dataset(df)
    assert report["all_passed"] is True, f"Quality Gate failed: {report}"
    for dim in ("accuracy", "completeness", "consistency", "validity", "uniqueness", "timeliness"):
        assert report["dimensions"][dim]["passed"] is True, f"{dim} failed: {report['dimensions'][dim]}"


def test_sqlite_relational_store_integrity() -> None:
    db_path = DATA_PROCESSED_DIR / "vayupulse.db"
    assert db_path.exists(), f"Missing SQLite DB at {db_path}"

    with sqlite3.connect(db_path) as conn:
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        assert {"stations", "air_quality_raw", "weather_raw", "hourly_observations"}.issubset(tables)
        joined_count = conn.execute("SELECT COUNT(*) FROM hourly_observations").fetchone()[0]
        assert joined_count == EXPECTED_HOURS_PER_STATION * len(STATIONS)


def test_quarantine_payload_catches_all_6_injected_faults() -> None:
    df = pd.read_parquet(DATA_PROCESSED_DIR / "observations_clean_v1.parquet")
    sample = df.head(12).copy()
    dirty = build_quarantine_payload(sample)

    raw_report = validate_dataset(dirty, check_timeliness=False)
    assert raw_report["all_passed"] is False
    assert raw_report["dimensions"]["completeness"]["passed"] is False
    assert raw_report["dimensions"]["consistency"]["passed"] is False
    assert raw_report["dimensions"]["validity"]["passed"] is False
    assert raw_report["dimensions"]["uniqueness"]["passed"] is False

    cleaned, stats = clean_observations(dirty, drop_invalid=True)
    assert stats["duplicates_removed"] >= 1
    assert stats["quarantined_invalid_rows"] >= 2
    assert "Mars" not in cleaned["station_name"].tolist()
    assert cleaned["station_name"].str.contains(r"^\s|\s$").sum() == 0
    assert cleaned["pm2_5"].isnull().sum() == 0


def test_extreme_aqi_events_flagged_not_dropped() -> None:
    df = pd.read_parquet(DATA_PROCESSED_DIR / "observations_clean_v1.parquet")
    for col in ("is_iqr_outlier_aqi", "is_z_outlier_aqi", "is_extreme_aqi_event", "weather_description", "aqi_band"):
        assert col in df.columns
    assert int(df["is_extreme_aqi_event"].sum()) > 0
