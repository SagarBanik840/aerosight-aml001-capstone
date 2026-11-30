"""Central configuration, schemas, station metadata, and feature definitions for VayuPulse."""

from pathlib import Path

# Core filesystem paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
DATA_RAW_DIR = DATA_DIR / "raw"
DATA_PROCESSED_DIR = DATA_DIR / "processed"
DATA_ML_DIR = DATA_DIR / "ml_ready"
DATA_BENCHMARK_DIR = DATA_DIR / "benchmark"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MLFLOW_TRACKING_URI = f"file://{(PROJECT_ROOT / 'mlruns').resolve()}"

# Reproducibility & forecasting constants
RANDOM_STATE = 42
START_DATE = "2025-12-01"
END_DATE = "2026-11-29"
EXPECTED_HOURS_PER_STATION = 8736
AQI_ALERT_THRESHOLD = 200
FORECAST_HORIZON_HOURS = 6
TRAIN_FRACTION = 0.80

# External REST API & RSS endpoints
AIR_QUALITY_API_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
WEATHER_ARCHIVE_API_URL = "https://archive-api.open-meteo.com/v1/archive"
RSS_ADVISORY_URL = (
    "https://news.google.com/rss/search?"
    "q=air+quality+OR+AQI+OR+smog+(Delhi+OR+Gurugram+OR+Mumbai+OR+Bengaluru+OR+Pune+OR+Kolkata)"
    "&hl=en-IN&gl=IN&ceid=IN:en"
)

# 6 Monitoring Stations
STATIONS = [
    {
        "station_id": "STN_GGN",
        "station_name": "Gurugram",
        "latitude": 28.4595,
        "longitude": 77.0266,
        "region": "North-NCR",
        "climate_zone": "Semi-Arid",
    },
    {
        "station_id": "STN_DEL",
        "station_name": "Delhi",
        "latitude": 28.6139,
        "longitude": 77.2090,
        "region": "North-NCR",
        "climate_zone": "Semi-Arid",
    },
    {
        "station_id": "STN_MUM",
        "station_name": "Mumbai",
        "latitude": 19.0760,
        "longitude": 72.8777,
        "region": "West",
        "climate_zone": "Coastal",
    },
    {
        "station_id": "STN_BLR",
        "station_name": "Bengaluru",
        "latitude": 12.9716,
        "longitude": 77.5946,
        "region": "South",
        "climate_zone": "Tropical Savanna",
    },
    {
        "station_id": "STN_PUN",
        "station_name": "Pune",
        "latitude": 18.5204,
        "longitude": 73.8567,
        "region": "West",
        "climate_zone": "Tropical Savanna",
    },
    {
        "station_id": "STN_KOL",
        "station_name": "Kolkata",
        "latitude": 22.5726,
        "longitude": 88.3639,
        "region": "East",
        "climate_zone": "Humid Subtropical",
    },
]

ALLOWED_STATION_IDS = [s["station_id"] for s in STATIONS]
ALLOWED_STATION_NAMES = [s["station_name"] for s in STATIONS]
ALLOWED_REGIONS = sorted({s["region"] for s in STATIONS})

# Telemetry variables
AQ_VARS = [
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
]

WEATHER_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "apparent_temperature",
    "precipitation",
    "pressure_msl",
    "wind_speed_10m",
    "wind_gusts_10m",
    "cloud_cover",
    "weather_code",
]

REQUIRED_OBSERVATION_COLUMNS = (
    ["station_id", "station_name", "region", "climate_zone", "observed_at"]
    + AQ_VARS
    + WEATHER_VARS
)

# WMO Weather interpretation code lookup (for Unit 1 map() transformation)
WMO_WEATHER_MAP = {
    0: "Clear Sky",
    1: "Mainly Clear",
    2: "Partly Cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing Rime Fog",
    51: "Light Drizzle",
    53: "Moderate Drizzle",
    55: "Dense Drizzle",
    61: "Slight Rain",
    63: "Moderate Rain",
    65: "Heavy Rain",
    71: "Slight Snow",
    73: "Moderate Snow",
    75: "Heavy Snow",
    80: "Slight Rain Showers",
    81: "Moderate Rain Showers",
    82: "Violent Rain Showers",
    95: "Thunderstorm",
    96: "Thunderstorm w/ Slight Hail",
    99: "Thunderstorm w/ Heavy Hail",
}

AQI_BAND_BINS = [
    (0, 50, "Good"),
    (50, 100, "Moderate"),
    (100, 150, "Unhealthy for Sensitive Groups"),
    (150, 200, "Unhealthy"),
    (200, 300, "Very Unhealthy"),
    (300, 500, "Hazardous"),
    (500, float("inf"), "Extreme Dust/Smog >500"),
]

# Feature matrix definitions (Unit 3 & 4)
NUMERIC_FEATURES = [
    # Current AQ & meteorological telemetry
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
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "apparent_temperature",
    "precipitation",
    "pressure_msl",
    "wind_speed_10m",
    "wind_gusts_10m",
    "cloud_cover",
    # Domain-engineered features
    "pm25_pm10_ratio",
    "temp_dew_spread",
    "wind_stagnation_index",
    "apparent_temp_delta",
    "gas_load_index",
    # Calendar & cyclical datetime features
    "month",
    "day",
    "hour",
    "dayofweek",
    "is_weekend",
    "hour_sin",
    "hour_cos",
    # Strictly past per-station lags & rolling windows
    "us_aqi_lag_1h",
    "us_aqi_lag_6h",
    "us_aqi_lag_24h",
    "pm2_5_lag_1h",
    "pm2_5_lag_6h",
    "pm2_5_lag_24h",
    "us_aqi_roll_mean_6h",
    "us_aqi_roll_std_6h",
    "us_aqi_roll_mean_24h",
    "pm2_5_roll_mean_6h",
    "pm2_5_roll_mean_24h",
    "wind_speed_roll_mean_6h",
    "us_aqi_delta_3h",
]

CATEGORICAL_FEATURES = ["station_name", "region", "climate_zone", "season"]
TARGET_COL = "severe_smog_next_6h"

# Consistent colorblind-safe visualization palette (Unit 2 S20)
STATION_COLORS = {
    "Gurugram": "#D62728",   # Alert crimson (highest NCR exposure)
    "Delhi": "#E69F00",      # Amber / orange
    "Mumbai": "#0072B2",     # Deep blue
    "Kolkata": "#CC79A7",    # Muted magenta
    "Pune": "#56B4E9",       # Sky blue
    "Bengaluru": "#009E73",  # Teal green (cleanest metro)
}
ALERT_RED = "#D62728"
PRIMARY_NAVY = "#1B365D"
SLATE_GRAY = "#4A5568"
