"""VayuPulse Interactive BI-Slicer Dashboard & Live 6-Hour Severe Smog Predictor (Streamlit)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from vayupulse.config import (
    ALERT_RED,
    AQI_ALERT_THRESHOLD,
    CATEGORICAL_FEATURES,
    DATA_ML_DIR,
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    MODELS_DIR,
    NUMERIC_FEATURES,
    PRIMARY_NAVY,
    REPORTS_DIR,
    STATION_COLORS,
    STATIONS,
)

st.set_page_config(
    page_title="VayuPulse | Indian Metro Air Quality & 6h Smog Early Warning",
    page_icon="🌫️",
    layout="wide",
)


@st.cache_data
def load_observations() -> pd.DataFrame:
    df = pd.read_parquet(DATA_PROCESSED_DIR / "observations_clean_v1.parquet")
    df["observed_at"] = pd.to_datetime(df["observed_at"])
    month = df["observed_at"].dt.month
    df["season"] = month.map(
        lambda m: "Winter"
        if m in (12, 1, 2)
        else ("Pre-Monsoon" if m in (3, 4, 5) else ("Monsoon" if m in (6, 7, 8, 9) else "Post-Monsoon"))
    )
    df["is_severe_now"] = (df["us_aqi"] >= AQI_ALERT_THRESHOLD).astype(int)
    return df.sort_values(["station_id", "observed_at"]).reset_index(drop=True)


@st.cache_resource
def load_champion():
    model_path = MODELS_DIR / "champion_pipeline.joblib"
    card_path = MODELS_DIR / "model_card.json"
    if model_path.exists() and card_path.exists():
        return joblib.load(model_path), json.loads(card_path.read_text(encoding="utf-8"))
    return None, None


df = load_observations()
champion_pipe, model_card = load_champion()

st.title("VayuPulse — Indian Metro Air Quality & 6-Hour Severe Smog Early-Warning Platform")
st.caption(
    "AML001 Capstone Project | Sagar Banik (2601060038) · BCA AI & DS Sem I, KRMU Gurugram | "
    "Data: Open-Meteo Air Quality & Weather Archive (Dec 2025 – Nov 2026)"
)

# BI-Style Slicers (Session 22 Concept)
with st.sidebar:
    st.header("Dashboard Slicers")
    all_stations = sorted(df["station_name"].unique().tolist())
    sel_stations = st.multiselect("Monitoring Stations", options=all_stations, default=all_stations)
    all_seasons = ["Winter", "Pre-Monsoon", "Monsoon", "Post-Monsoon"]
    sel_seasons = st.multiselect("Seasons", options=all_seasons, default=all_seasons)
    min_d, max_d = df["observed_at"].min().date(), df["observed_at"].max().date()
    date_range = st.date_input("Observation Window", value=(min_d, max_d), min_value=min_d, max_value=max_d)
    st.divider()
    st.info(
        "**5-Second Rule Check:** Top KPIs summarize overall risk; select stations or seasons above to slice every visual live."
    )

if isinstance(date_range, tuple) and len(date_range) == 2:
    start_d, end_d = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1]) + pd.Timedelta(hours=23)
else:
    start_d, end_d = df["observed_at"].min(), df["observed_at"].max()

filtered = df[
    df["station_name"].isin(sel_stations)
    & df["season"].isin(sel_seasons)
    & df["observed_at"].between(start_d, end_d)
].copy()

# Top-Left KPI Banner (Session 20 Visual Hierarchy)
k1, k2, k3, k4 = st.columns(4)
k1.metric("Filtered Observations", f"{len(filtered):,}", f"{filtered['station_name'].nunique()} Stations")
if len(filtered) > 0:
    sev_rate = 100.0 * float(filtered["is_severe_now"].mean())
    peak_row = filtered.loc[filtered["us_aqi"].idxmax()]
    k2.metric("Severe Smog Hours (AQI >= 200)", f"{sev_rate:.1f}%", f"{int(filtered['is_severe_now'].sum()):,} hrs")
    k3.metric("Peak Station & Max AQI", f"{peak_row['station_name']}", f"AQI {peak_row['us_aqi']:,.0f}")
else:
    k2.metric("Severe Smog Hours (AQI >= 200)", "N/A")
    k3.metric("Peak Station & Max AQI", "N/A")

if model_card:
    tm = model_card["test_metrics"]
    k4.metric("Champion Model (Test F1)", f"{tm['f1']:.3f}", f"PR-AUC {tm['pr_auc']:.3f}")
else:
    k4.metric("Champion Model", "Run Milestone 4", "joblib pending")

tab1, tab2, tab3 = st.tabs(
    [
        "Executive Visual Dashboard (Unit 2)",
        "Live 6-Hour Smog Risk Predictor (Unit 4)",
        "Media TF-IDF, MLflow & Dask Evidence (Units 3–4)",
    ]
)

with tab1:
    if len(filtered) == 0:
        st.warning("No observations match the selected slicers.")
    else:
        c1, c2 = st.columns([1.3, 1.0])
        daily = (
            filtered.set_index("observed_at")
            .groupby("station_name")[["us_aqi", "pm2_5", "wind_speed_10m", "temperature_2m"]]
            .resample("D")
            .mean()
            .reset_index()
            .sort_values(["station_name", "observed_at"])
        )
        daily["ma_7d"] = daily.groupby("station_name")["us_aqi"].transform(lambda s: s.rolling(7, min_periods=1).mean())

        fig_ts = px.line(
            daily,
            x="observed_at",
            y="ma_7d",
            color="station_name",
            color_discrete_map=STATION_COLORS,
            title="7-Day Rolling Mean US AQI Shows Strong Seasonal & Regional Divergence",
            labels={"observed_at": "Date", "ma_7d": "7-Day Rolling Mean US AQI", "station_name": "Station"},
        )
        fig_ts.add_hline(y=AQI_ALERT_THRESHOLD, line_dash="dash", line_color=ALERT_RED, annotation_text="EPA Severe (200)")
        c1.plotly_chart(fig_ts, use_container_width=True)

        rates = (
            filtered.groupby("station_name")["is_severe_now"]
            .mean()
            .mul(100.0)
            .sort_values(ascending=True)
            .reset_index()
        )
        rates["color"] = [ALERT_RED if v >= 20.0 else PRIMARY_NAVY for v in rates["is_severe_now"]]
        fig_bar = go.Figure(
            go.Bar(
                x=rates["is_severe_now"].round(2),
                y=rates["station_name"],
                orientation="h",
                marker_color=rates["color"],
                text=[f"{v:.1f}%" for v in rates["is_severe_now"]],
                textposition="outside",
            )
        )
        fig_bar.update_layout(
            title="Severe Smog Alert Burden (% Hours >= 200) — Zero-Baseline Scale",
            xaxis={"title": "Severe Hours (%)", "range": [0, max(25.0, float(rates["is_severe_now"].max()) * 1.25)]},
            yaxis={"title": "Monitoring Station"},
        )
        c2.plotly_chart(fig_bar, use_container_width=True)

        c3, c4 = st.columns(2)
        fig_sc = px.scatter(
            daily,
            x="pm2_5",
            y="us_aqi",
            color="station_name",
            color_discrete_map=STATION_COLORS,
            hover_data=["observed_at", "wind_speed_10m", "temperature_2m"],
            title="Daily PM2.5 Concentration Drives Severe US AQI Across Stations",
            labels={"pm2_5": "Daily Mean PM2.5 (µg/m³)", "us_aqi": "Daily Mean US AQI"},
        )
        c3.plotly_chart(fig_sc, use_container_width=True)

        filtered["hour"] = filtered["observed_at"].dt.hour
        filtered["month"] = filtered["observed_at"].dt.month
        hm = filtered.pivot_table(index="hour", columns="month", values="us_aqi", aggfunc="mean")
        fig_hm = px.imshow(
            hm,
            color_continuous_scale="YlOrRd",
            aspect="auto",
            title="Diurnal Hour × Month Heatmap Exposes Inversion Peak Hours",
            labels={"x": "Month", "y": "Hour of Day", "color": "Mean US AQI"},
        )
        c4.plotly_chart(fig_hm, use_container_width=True)

with tab2:
    if champion_pipe is None:
        st.info("Train and serialize the Champion Pipeline in Milestone 4 (`python -m vayupulse.cli train`) to enable live inference.")
    else:
        st.subheader(f"Live Inference Using `{model_card['champion_run_name']}` (`champion_pipeline.joblib`)")
        preset = st.radio(
            "Scenario Preset",
            ["Gurugram Winter Morning Smog", "Bengaluru Monsoon Breeze", "Custom Telemetry"],
            horizontal=True,
        )
        defaults = (
            {"station": "Gurugram", "season": "Winter", "aqi": 245.0, "pm25": 155.0, "pm10": 260.0, "wind": 4.2, "temp": 12.0, "rh": 78.0, "hour": 7}
            if preset == "Gurugram Winter Morning Smog"
            else {"station": "Bengaluru", "season": "Monsoon", "aqi": 52.0, "pm25": 14.0, "pm10": 28.0, "wind": 16.5, "temp": 24.0, "rh": 72.0, "hour": 14}
        )

        col_a, col_b, col_c = st.columns(3)
        stn_name = col_a.selectbox("Monitoring Station", [s["station_name"] for s in STATIONS], index=[s["station_name"] for s in STATIONS].index(defaults["station"]))
        season = col_a.selectbox("Season", ["Winter", "Pre-Monsoon", "Monsoon", "Post-Monsoon"], index=["Winter", "Pre-Monsoon", "Monsoon", "Post-Monsoon"].index(defaults["season"]))
        hour = col_a.slider("Hour of Day", 0, 23, int(defaults["hour"]))

        us_aqi = col_b.slider("Current US AQI", 10.0, 600.0, float(defaults["aqi"]))
        pm25 = col_b.slider("PM2.5 (µg/m³)", 5.0, 450.0, float(defaults["pm25"]))
        pm10 = col_b.slider("PM10 (µg/m³)", 10.0, 600.0, float(defaults["pm10"]))

        wind = col_c.slider("Wind Speed 10m (km/h)", 0.5, 40.0, float(defaults["wind"]))
        temp = col_c.slider("Temperature 2m (°C)", 2.0, 48.0, float(defaults["temp"]))
        rh = col_c.slider("Relative Humidity (%)", 10.0, 100.0, float(defaults["rh"]))

        stn_meta = next(s for s in STATIONS if s["station_name"] == stn_name)
        dew = temp - ((100.0 - rh) / 5.0)
        row = {
            "pm10": pm10,
            "pm2_5": pm25,
            "carbon_monoxide": 650.0 if us_aqi > 150 else 280.0,
            "nitrogen_dioxide": 48.0 if us_aqi > 150 else 18.0,
            "sulphur_dioxide": 18.0,
            "ozone": 45.0,
            "dust": max(0.0, (pm10 - pm25) * 0.8),
            "aerosol_optical_depth": min(2.5, pm25 / 120.0),
            "uv_index": 3.0 if 8 <= hour <= 17 else 0.0,
            "us_aqi": us_aqi,
            "temperature_2m": temp,
            "relative_humidity_2m": rh,
            "dew_point_2m": dew,
            "apparent_temperature": temp + 1.0,
            "precipitation": 0.0,
            "pressure_msl": 1014.0,
            "wind_speed_10m": wind,
            "wind_gusts_10m": wind * 1.4,
            "cloud_cover": 25.0,
            "pm25_pm10_ratio": pm25 / (pm10 + 1.0),
            "temp_dew_spread": temp - dew,
            "wind_stagnation_index": 1.0 / (wind + 1.0),
            "apparent_temp_delta": 1.0,
            "gas_load_index": (650.0 / 1000.0 if us_aqi > 150 else 0.28) + (48.0 / 50.0 if us_aqi > 150 else 0.36) + 0.36,
            "month": 12 if season == "Winter" else (4 if season == "Pre-Monsoon" else (7 if season == "Monsoon" else 11)),
            "day": 15,
            "hour": hour,
            "dayofweek": 2,
            "is_weekend": 0,
            "hour_sin": math.sin(2.0 * math.pi * hour / 24.0),
            "hour_cos": math.cos(2.0 * math.pi * hour / 24.0),
            "us_aqi_lag_1h": us_aqi * 0.96,
            "us_aqi_lag_6h": us_aqi * 0.90,
            "us_aqi_lag_24h": us_aqi * 0.92,
            "pm2_5_lag_1h": pm25 * 0.96,
            "pm2_5_lag_6h": pm25 * 0.90,
            "pm2_5_lag_24h": pm25 * 0.92,
            "us_aqi_roll_mean_6h": us_aqi * 0.94,
            "us_aqi_roll_std_6h": 12.0,
            "us_aqi_roll_mean_24h": us_aqi * 0.91,
            "pm2_5_roll_mean_6h": pm25 * 0.94,
            "pm2_5_roll_mean_24h": pm25 * 0.91,
            "wind_speed_roll_mean_6h": wind,
            "us_aqi_delta_3h": us_aqi * 0.05,
            "station_name": stn_name,
            "region": stn_meta["region"],
            "climate_zone": stn_meta["climate_zone"],
            "season": season,
        }
        infer_df = pd.DataFrame([row])[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
        prob = float(champion_pipe.predict_proba(infer_df)[0, 1])
        pred = int(champion_pipe.predict(infer_df)[0])
        if pred == 1:
            st.error(f"**SEVERE SMOG ALERT (t + 6h):** Predicted Probability = **{prob:.1%}** — Recommend indoor/mask advisory.")
        else:
            st.success(f"**NORMAL / BELOW-SEVERE (t + 6h):** Severe Smog Probability = **{prob:.1%}**")

with tab3:
    col_l, col_r = st.columns(2)
    tfidf_csv = DATA_ML_DIR / "rss_tfidf_top_terms.csv"
    bulletins_json = DATA_RAW_DIR / "advisory_bulletins_raw_v1.json"
    if tfidf_csv.exists():
        col_l.subheader("Top TF-IDF Terms (Google News India RSS)")
        t_df = pd.read_csv(tfidf_csv).head(15)
        fig_tf = px.bar(
            t_df.iloc[::-1],
            x="mean_tfidf_weight",
            y="term",
            orientation="h",
            title="Top 15 Weighted Air-Quality Keywords (Decoupled Text Module)",
            labels={"mean_tfidf_weight": "Mean TF-IDF Weight", "term": "Keyword"},
        )
        col_l.plotly_chart(fig_tf, use_container_width=True)
    if bulletins_json.exists():
        b_items = json.loads(bulletins_json.read_text(encoding="utf-8"))[:8]
        col_r.subheader("Recent Live Advisory Bulletins")
        for b in b_items:
            col_r.markdown(f"- **{b['source']}**: {b['title']}")

    mlflow_csv = REPORTS_DIR / "mlflow_experiment_summary.csv"
    if mlflow_csv.exists():
        st.subheader("MLflow 8-Run Controlled Experiment Matrix (Chronological Test Split)")
        st.dataframe(pd.read_csv(mlflow_csv), use_container_width=True)

    dask_csv = REPORTS_DIR / "dask_benchmark_summary.csv"
    if dask_csv.exists():
        st.subheader("1,000,000-Row Scalability Benchmark (Dask vs Pandas)")
        st.dataframe(pd.read_csv(dask_csv), use_container_width=True)
