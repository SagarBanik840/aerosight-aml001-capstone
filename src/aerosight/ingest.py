"""Unit 1 Data Acquisition, SQLite/SQLAlchemy Storage, and Inspection Toolkit."""

from __future__ import annotations

import json
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from sqlalchemy import create_engine, text

from aerosight.config import (
    AIR_QUALITY_API_URL,
    AQ_VARS,
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    END_DATE,
    RSS_ADVISORY_URL,
    START_DATE,
    STATIONS,
    WEATHER_ARCHIVE_API_URL,
    WEATHER_VARS,
)


def _request_with_retry(
    url: str,
    params: dict[str, Any] | None = None,
    timeout: int = 25,
    retries: int = 3,
) -> requests.Response:
    """Execute an HTTP GET request with explicit status-code validation and retry backoff."""
    headers = {"User-Agent": "AeroSight-AML001-Capstone/1.0"}
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            response = requests.get(url, params=params, headers=headers, timeout=timeout)
            if response.status_code == 200:
                return response
            last_exc = RuntimeError(f"HTTP {response.status_code} from {url}")
        except requests.RequestException as exc:
            last_exc = exc
        if attempt < retries:
            time.sleep(1.5 * attempt)
    raise RuntimeError(f"Failed GET {url} after {retries} attempts: {last_exc}") from last_exc


def _flatten_open_meteo_hourly(payload: dict[str, Any], value_cols: list[str]) -> pd.DataFrame:
    """Flatten nested Open-Meteo REST JSON via pd.json_normalize() into hourly rows."""
    flat = pd.json_normalize(payload)
    hourly_dict = {
        "observed_at": flat["hourly.time"].iloc[0],
    }
    for col in value_cols:
        hourly_key = f"hourly.{col}"
        hourly_dict[col] = flat[hourly_key].iloc[0] if hourly_key in flat.columns else None
    df = pd.DataFrame(hourly_dict)
    df["observed_at"] = pd.to_datetime(df["observed_at"])
    return df


class DataToolkit:
    """Reusable Unit 1 ingestion, SQLite persistence, and inspection toolkit."""

    def __init__(
        self,
        raw_dir: Path = DATA_RAW_DIR,
        processed_dir: Path = DATA_PROCESSED_DIR,
        start_date: str = START_DATE,
        end_date: str = END_DATE,
    ) -> None:
        self.raw_dir = Path(raw_dir)
        self.processed_dir = Path(processed_dir)
        self.start_date = start_date
        self.end_date = end_date
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.processed_dir / "aerosight.db"
        self.engine = create_engine(f"sqlite:///{self.db_path}")
        self.stations_df: pd.DataFrame | None = None
        self.aq_df: pd.DataFrame | None = None
        self.weather_df: pd.DataFrame | None = None
        self.bulletins: list[dict[str, str]] = []

    def write_stations_csv(self) -> pd.DataFrame:
        """Persist canonical Monitoring Station metadata to data/raw/stations.csv."""
        df = pd.DataFrame(STATIONS)
        df.to_csv(self.raw_dir / "stations.csv", index=False)
        self.stations_df = df
        return df

    def fetch_air_quality(self, refresh_live: bool = False) -> tuple[pd.DataFrame, str]:
        """Fetch 12-month hourly air-quality telemetry or fall back to raw snapshot."""
        snapshot_path = self.raw_dir / "air_quality_raw_v1.parquet"
        if not refresh_live and snapshot_path.exists():
            self.aq_df = pd.read_parquet(snapshot_path)
            return self.aq_df, "snapshot"

        frames: list[pd.DataFrame] = []
        try:
            for stn in STATIONS:
                params = {
                    "latitude": stn["latitude"],
                    "longitude": stn["longitude"],
                    "hourly": ",".join(AQ_VARS),
                    "start_date": self.start_date,
                    "end_date": self.end_date,
                }
                resp = _request_with_retry(AIR_QUALITY_API_URL, params=params)
                part = _flatten_open_meteo_hourly(resp.json(), AQ_VARS)
                part.insert(0, "station_id", stn["station_id"])
                frames.append(part)
            df = pd.concat(frames, ignore_index=True)
            df.to_parquet(snapshot_path, index=False)
            self.aq_df = df
            return df, "live_api"
        except Exception:
            if snapshot_path.exists():
                self.aq_df = pd.read_parquet(snapshot_path)
                return self.aq_df, "snapshot_fallback"
            raise

    def fetch_weather(self, refresh_live: bool = False) -> tuple[pd.DataFrame, str]:
        """Fetch 12-month hourly meteorological telemetry or fall back to raw snapshot."""
        snapshot_path = self.raw_dir / "weather_raw_v1.parquet"
        if not refresh_live and snapshot_path.exists():
            self.weather_df = pd.read_parquet(snapshot_path)
            return self.weather_df, "snapshot"

        frames: list[pd.DataFrame] = []
        try:
            for stn in STATIONS:
                params = {
                    "latitude": stn["latitude"],
                    "longitude": stn["longitude"],
                    "hourly": ",".join(WEATHER_VARS),
                    "start_date": self.start_date,
                    "end_date": self.end_date,
                }
                resp = _request_with_retry(WEATHER_ARCHIVE_API_URL, params=params)
                part = _flatten_open_meteo_hourly(resp.json(), WEATHER_VARS)
                part.insert(0, "station_id", stn["station_id"])
                frames.append(part)
            df = pd.concat(frames, ignore_index=True)
            df.to_parquet(snapshot_path, index=False)
            self.weather_df = df
            return df, "live_api"
        except Exception:
            if snapshot_path.exists():
                self.weather_df = pd.read_parquet(snapshot_path)
                return self.weather_df, "snapshot_fallback"
            raise

    def fetch_advisory_bulletins(self, refresh_live: bool = False) -> tuple[list[dict[str, str]], str]:
        """Fetch live Google News India air-quality RSS headlines or load saved snapshot."""
        snapshot_path = self.raw_dir / "advisory_bulletins_raw_v1.json"
        if not refresh_live and snapshot_path.exists():
            self.bulletins = json.loads(snapshot_path.read_text(encoding="utf-8"))
            return self.bulletins, "snapshot"

        try:
            resp = _request_with_retry(RSS_ADVISORY_URL, timeout=20)
            root = ET.fromstring(resp.text)
            records: list[dict[str, str]] = []
            for item in root.findall(".//item"):
                title = (item.findtext("title") or "").strip()
                source_el = item.find("source")
                source = (source_el.text or "Unknown").strip() if source_el is not None else "Unknown"
                pub_date = (item.findtext("pubDate") or "").strip()
                link = (item.findtext("link") or "").strip()
                if title:
                    records.append(
                        {
                            "title": title,
                            "source": source,
                            "published_at": pub_date,
                            "link": link,
                        }
                    )
            snapshot_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
            self.bulletins = records
            return records, "live_rss"
        except Exception:
            if snapshot_path.exists():
                self.bulletins = json.loads(snapshot_path.read_text(encoding="utf-8"))
                return self.bulletins, "snapshot_fallback"
            raise

    def build_sqlite_store(
        self,
        aq_mode: str = "unknown",
        weather_mode: str = "unknown",
        rss_mode: str = "unknown",
    ) -> pd.DataFrame:
        """Persist raw tables to SQLite via SQLAlchemy and execute relational SQL join."""
        if self.stations_df is None:
            self.write_stations_csv()
        if self.aq_df is None:
            self.fetch_air_quality(refresh_live=False)
        if self.weather_df is None:
            self.fetch_weather(refresh_live=False)

        assert self.stations_df is not None
        assert self.aq_df is not None
        assert self.weather_df is not None

        self.stations_df.to_sql("stations", self.engine, if_exists="replace", index=False)
        self.aq_df.to_sql("air_quality_raw", self.engine, if_exists="replace", index=False)
        self.weather_df.to_sql("weather_raw", self.engine, if_exists="replace", index=False)

        with self.engine.begin() as conn:
            conn.execute(text("CREATE INDEX IF NOT EXISTS idx_aq_key ON air_quality_raw(station_id, observed_at)"))
            conn.execute(text("CREATE INDEX IF NOT EXISTS idx_wx_key ON weather_raw(station_id, observed_at)"))

        aq_cols = ", ".join(f"aq.{c}" for c in AQ_VARS)
        wx_cols = ", ".join(f"wx.{c}" for c in WEATHER_VARS)
        join_sql = f"""
        SELECT
            s.station_id,
            s.station_name,
            s.latitude,
            s.longitude,
            s.region,
            s.climate_zone,
            aq.observed_at,
            {aq_cols},
            {wx_cols}
        FROM air_quality_raw AS aq
        INNER JOIN weather_raw AS wx
            ON aq.station_id = wx.station_id
           AND aq.observed_at = wx.observed_at
        INNER JOIN stations AS s
            ON aq.station_id = s.station_id
        ORDER BY s.station_id ASC, aq.observed_at ASC
        """
        merged_df = pd.read_sql_query(join_sql, self.engine, parse_dates=["observed_at"])
        merged_df.to_sql("hourly_observations", self.engine, if_exists="replace", index=False)

        metadata = {
            "project": "AeroSight",
            "version": "v1",
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "date_window": {"start": self.start_date, "end": self.end_date},
            "stations_count": int(len(self.stations_df)),
            "rows": {
                "air_quality_raw": int(len(self.aq_df)),
                "weather_raw": int(len(self.weather_df)),
                "hourly_observations_joined": int(len(merged_df)),
                "advisory_bulletins": int(len(self.bulletins)),
            },
            "sources": {
                "air_quality_api": AIR_QUALITY_API_URL,
                "weather_archive_api": WEATHER_ARCHIVE_API_URL,
                "advisory_rss": RSS_ADVISORY_URL,
            },
            "acquisition_mode": {
                "air_quality": aq_mode,
                "weather": weather_mode,
                "advisory_bulletins": rss_mode,
            },
        }
        (self.raw_dir / "dataset_metadata.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )
        return merged_df

    @staticmethod
    def inspect(df: pd.DataFrame) -> dict[str, Any]:
        """Run Session 5 dataset profiling checks on a DataFrame."""
        return {
            "shape": tuple(df.shape),
            "columns": list(df.columns),
            "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
            "null_counts": {col: int(cnt) for col, cnt in df.isnull().sum().items()},
            "total_nulls": int(df.isnull().sum().sum()),
            "duplicate_rows": int(df.duplicated().sum()),
            "duplicate_keys": int(df.duplicated(subset=["station_id", "observed_at"]).sum())
            if {"station_id", "observed_at"}.issubset(df.columns)
            else None,
            "nunique": {col: int(cnt) for col, cnt in df.nunique().items()},
            "station_value_counts": df["station_name"].value_counts().to_dict()
            if "station_name" in df.columns
            else {},
            "describe_numeric": df.select_dtypes(include="number").describe().round(3).to_dict(),
        }
