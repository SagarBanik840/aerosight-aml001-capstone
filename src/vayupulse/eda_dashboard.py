"""Unit 2 Exploratory Data Analysis, Automated Profiling, and Interactive Dashboards."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns

from vayupulse.config import (
    ALERT_RED,
    AQI_ALERT_THRESHOLD,
    DATA_PROCESSED_DIR,
    FIGURES_DIR,
    MODELS_DIR,
    PRIMARY_NAVY,
    RANDOM_STATE,
    REPORTS_DIR,
    SLATE_GRAY,
    STATION_COLORS,
)


def _assign_season(month: int) -> str:
    if month in (12, 1, 2):
        return "Winter"
    if month in (3, 4, 5):
        return "Pre-Monsoon"
    if month in (6, 7, 8, 9):
        return "Monsoon"
    return "Post-Monsoon"


class DashboardBuilder:
    """Unit 2 EDA, static publication visuals, ydata-profiling, and Plotly dashboard builder."""

    def __init__(self, df: pd.DataFrame) -> None:
        self.df = df.sort_values(["station_id", "observed_at"]).reset_index(drop=True).copy()
        self.df["observed_at"] = pd.to_datetime(self.df["observed_at"])
        self.df["month"] = self.df["observed_at"].dt.month
        self.df["hour"] = self.df["observed_at"].dt.hour
        self.df["season"] = self.df["month"].map(_assign_season)
        self.df["is_severe_now"] = (self.df["us_aqi"] >= AQI_ALERT_THRESHOLD).astype(int)

    def compute_eda_summaries(self) -> dict[str, Any]:
        """Compute Univariate, Bivariate (corr, groupby, crosstab), and Multivariate summaries."""
        key_cols = ["us_aqi", "pm2_5", "pm10", "dust", "carbon_monoxide", "temperature_2m", "relative_humidity_2m", "wind_speed_10m"]
        uni = {}
        for col in key_cols:
            s = self.df[col]
            q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
            uni[col] = {
                "mean": round(float(s.mean()), 2),
                "median": round(float(s.median()), 2),
                "std": round(float(s.std()), 2),
                "iqr": round(q3 - q1, 2),
                "skewness": round(float(s.skew()), 2),
                "min": round(float(s.min()), 2),
                "max": round(float(s.max()), 2),
            }

        station_summary = (
            self.df.groupby("station_name")
            .agg(
                observations=("us_aqi", "count"),
                mean_aqi=("us_aqi", "mean"),
                median_aqi=("us_aqi", "median"),
                max_aqi=("us_aqi", "max"),
                mean_pm25=("pm2_5", "mean"),
                mean_wind=("wind_speed_10m", "mean"),
                severe_hours=("is_severe_now", "sum"),
                severe_rate_pct=("is_severe_now", lambda x: 100.0 * x.mean()),
            )
            .round(2)
            .sort_values("severe_rate_pct", ascending=False)
        )

        corr_with_aqi = (
            self.df[key_cols]
            .corr()["us_aqi"]
            .sort_values(ascending=False)
            .round(3)
            .to_dict()
        )
        crosstab_band = pd.crosstab(self.df["station_name"], self.df["aqi_band"]).to_dict()
        multi_season = (
            self.df.groupby(["station_name", "season"])["us_aqi"]
            .mean()
            .round(1)
            .unstack()
            .to_dict()
        )

        return {
            "total_observations": int(len(self.df)),
            "overall_severe_rate_pct": round(100.0 * float(self.df["is_severe_now"].mean()), 2),
            "univariate": uni,
            "station_summary": station_summary.to_dict(orient="index"),
            "corr_with_us_aqi": corr_with_aqi,
            "crosstab_station_aqi_band": crosstab_band,
            "multivariate_station_season_mean_aqi": multi_season,
        }

    def generate_ydata_profile(self, out_path: Path | None = None) -> Path:
        """Generate standalone automated EDA profiling HTML report using ydata-profiling."""
        from ydata_profiling import ProfileReport

        target = out_path or (REPORTS_DIR / "ydata_profile_report.html")
        target.parent.mkdir(parents=True, exist_ok=True)
        profile_cols = [
            "station_name",
            "region",
            "climate_zone",
            "season",
            "observed_at",
            "us_aqi",
            "pm2_5",
            "pm10",
            "carbon_monoxide",
            "nitrogen_dioxide",
            "sulphur_dioxide",
            "ozone",
            "dust",
            "temperature_2m",
            "relative_humidity_2m",
            "dew_point_2m",
            "wind_speed_10m",
            "pressure_msl",
            "aqi_band",
        ]
        profile = ProfileReport(
            self.df[profile_cols],
            title="VayuPulse — 12-Month Indian Metro Air Quality Automated Profile",
            minimal=True,
        )
        profile.to_file(target)
        return target

    def generate_static_figures(self, out_dir: Path = FIGURES_DIR) -> list[Path]:
        """Create 7 publication-grade Matplotlib/Seaborn figures with finding-based titles."""
        out_dir.mkdir(parents=True, exist_ok=True)
        sns.set_theme(style="whitegrid", context="notebook")
        saved: list[Path] = []
        n_obs = len(self.df)
        footer = f"Source: Open-Meteo Air Quality & Archive Weather (Dec 2025 – Nov 2026, n = {n_obs:,} Hourly Observations)."

        # 1. Distribution with KDE (mean vs median & EPA threshold)
        fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=200)
        clipped = self.df["us_aqi"].clip(upper=600)
        sns.histplot(clipped, bins=55, kde=True, color=PRIMARY_NAVY, edgecolor="white", alpha=0.82, ax=ax)
        mean_aqi = float(self.df["us_aqi"].mean())
        med_aqi = float(self.df["us_aqi"].median())
        ax.axvline(mean_aqi, color="#E69F00", linestyle="--", linewidth=2, label=f"Mean AQI = {mean_aqi:.1f}")
        ax.axvline(med_aqi, color="#009E73", linestyle="-.", linewidth=2, label=f"Median AQI = {med_aqi:.1f}")
        ax.axvline(AQI_ALERT_THRESHOLD, color=ALERT_RED, linestyle="-", linewidth=2.2, label="Severe Smog Threshold (200)")
        ax.set_title(
            f"US AQI Is Strongly Right-Skewed: Mean ({mean_aqi:.1f}) Exceeds Median ({med_aqi:.1f}) Across 6 Metros",
            fontweight="bold",
            pad=12,
        )
        ax.set_xlabel("US AQI (clipped at 600 for display; true max = 2,361 during NCR dust spikes)")
        ax.set_ylabel("Hourly Observation Count")
        ax.legend(frameon=True)
        fig.text(0.5, -0.02, footer, ha="center", fontsize=8.5, color="#555555")
        p1 = out_dir / "01_aqi_distribution_kde.png"
        fig.savefig(p1, dpi=200, bbox_inches="tight")
        plt.close(fig)
        saved.append(p1)

        # 2. Station Boxplots sorted by median AQI
        order = self.df.groupby("station_name")["us_aqi"].median().sort_values(ascending=False).index.tolist()
        fig, ax = plt.subplots(figsize=(9.8, 5.0), dpi=200)
        sns.boxplot(
            data=self.df,
            x="station_name",
            y="us_aqi",
            hue="station_name",
            order=order,
            palette=STATION_COLORS,
            legend=False,
            fliersize=2,
            ax=ax,
        )
        ax.axhline(AQI_ALERT_THRESHOLD, color=ALERT_RED, linestyle="--", linewidth=1.8, label="EPA Severe Threshold (200)")
        ax.set_ylim(0, 620)
        ax.set_title(
            "Gurugram & Delhi Record Far Higher Median AQI and Extreme Whiskers Than Southern/Western Metros",
            fontweight="bold",
            pad=12,
        )
        ax.set_xlabel("Monitoring Station (Ordered by Median AQI)")
        ax.set_ylabel("US AQI (0–620 view; extreme NCR dust tail reaches 2,361)")
        ax.legend(loc="upper right")
        fig.text(0.5, -0.02, footer, ha="center", fontsize=8.5, color="#555555")
        p2 = out_dir / "02_station_aqi_boxplots.png"
        fig.savefig(p2, dpi=200, bbox_inches="tight")
        plt.close(fig)
        saved.append(p2)

        # 3. Scatter with hue: PM2.5 vs US AQI and Wind Speed vs PM2.5
        sample = self.df.sample(n=min(4500, n_obs), random_state=RANDOM_STATE)
        fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.0), dpi=200)
        sns.scatterplot(
            data=sample,
            x="pm2_5",
            y="us_aqi",
            hue="station_name",
            palette=STATION_COLORS,
            alpha=0.55,
            s=22,
            ax=axes[0],
        )
        axes[0].axhline(AQI_ALERT_THRESHOLD, color=ALERT_RED, linestyle="--", linewidth=1.5)
        axes[0].set_title("PM2.5 Drives Severe US AQI Across Every Station", fontweight="bold")
        axes[0].set_xlabel("PM2.5 Concentration (µg/m³)")
        axes[0].set_ylabel("US AQI")

        sns.scatterplot(
            data=sample,
            x="wind_speed_10m",
            y="pm2_5",
            hue="station_name",
            palette=STATION_COLORS,
            alpha=0.55,
            s=22,
            legend=False,
            ax=axes[1],
        )
        axes[1].set_title("Low Wind Speeds (<10 km/h) Trap Severe PM2.5 Stagnation", fontweight="bold")
        axes[1].set_xlabel("Wind Speed at 10m (km/h)")
        axes[1].set_ylabel("PM2.5 Concentration (µg/m³)")

        fig.suptitle("Bivariate Pollutant & Dispersion Signatures Across Monitoring Stations (Sample n = 4,500)", fontweight="bold", y=1.02)
        fig.text(0.5, -0.02, footer, ha="center", fontsize=8.5, color="#555555")
        plt.tight_layout()
        p3 = out_dir / "03_pm25_vs_aqi_hue.png"
        fig.savefig(p3, dpi=200, bbox_inches="tight")
        plt.close(fig)
        saved.append(p3)

        # 4. Correlation Heatmap
        corr_cols = [
            "us_aqi",
            "pm2_5",
            "pm10",
            "dust",
            "carbon_monoxide",
            "nitrogen_dioxide",
            "ozone",
            "temperature_2m",
            "apparent_temperature",
            "relative_humidity_2m",
            "wind_speed_10m",
        ]
        corr_mat = self.df[corr_cols].corr()
        fig, ax = plt.subplots(figsize=(10.5, 8.0), dpi=200)
        sns.heatmap(corr_mat, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1, linewidths=0.4, ax=ax)
        ax.set_title(
            "Multicollinearity Exposed: PM2.5/PM10 and Temperature/Apparent Temperature Form Redundant Pairs",
            fontweight="bold",
            pad=12,
        )
        fig.text(0.5, -0.02, footer, ha="center", fontsize=8.5, color="#555555")
        p4 = out_dir / "04_correlation_heatmap.png"
        fig.savefig(p4, dpi=200, bbox_inches="tight")
        plt.close(fig)
        saved.append(p4)

        # 5. 12-Month Chronological Daily Mean + 7-Day Moving Average
        daily = (
            self.df.set_index("observed_at")
            .groupby("station_name")["us_aqi"]
            .resample("D")
            .mean()
            .reset_index()
            .sort_values(["station_name", "observed_at"])
        )
        daily["ma_7d"] = daily.groupby("station_name")["us_aqi"].transform(lambda s: s.rolling(7, min_periods=1).mean())
        fig, ax = plt.subplots(figsize=(11.8, 5.2), dpi=200)
        for stn, grp in daily.groupby("station_name"):
            ax.plot(grp["observed_at"], grp["ma_7d"], label=stn, color=STATION_COLORS[stn], linewidth=2.0)
        ax.axhline(AQI_ALERT_THRESHOLD, color=ALERT_RED, linestyle="--", linewidth=1.8, label="Severe Alert Threshold (200)")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        ax.set_title(
            "7-Day Smoothed AQI Reveals Winter & Post-Monsoon NCR Surges and Monsoon Washout Across All Metros",
            fontweight="bold",
            pad=12,
        )
        ax.set_xlabel("Date (Chronologically Sorted, Dec 2025 – Nov 2026)")
        ax.set_ylabel("7-Day Rolling Mean US AQI")
        ax.legend(ncol=4, loc="upper center", frameon=True)
        fig.text(0.5, -0.02, footer, ha="center", fontsize=8.5, color="#555555")
        p5 = out_dir / "05_12month_timeseries_ma.png"
        fig.savefig(p5, dpi=200, bbox_inches="tight")
        plt.close(fig)
        saved.append(p5)

        # 6. Diurnal Hour x Month Heatmap
        pivot_hm = self.df.pivot_table(index="hour", columns="month", values="us_aqi", aggfunc="mean")
        month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        pivot_hm.columns = [month_names[m - 1] for m in pivot_hm.columns]
        fig, ax = plt.subplots(figsize=(10.5, 5.6), dpi=200)
        sns.heatmap(pivot_hm, cmap="YlOrRd", annot=False, cbar_kws={"label": "Mean US AQI"}, ax=ax)
        ax.set_title(
            "Pre-Monsoon Dust (Mar–May) Dominates Scale While Post-Monsoon/Winter Shows Evening-Morning Elevation",
            fontweight="bold",
            pad=12,
        )
        ax.set_xlabel("Month of Year")
        ax.set_ylabel("Hour of Day (00:00 – 23:00)")
        fig.text(0.5, -0.02, footer, ha="center", fontsize=8.5, color="#555555")
        p6 = out_dir / "06_diurnal_seasonal_heatmap.png"
        fig.savefig(p6, dpi=200, bbox_inches="tight")
        plt.close(fig)
        saved.append(p6)

        # 7. Zero-Baseline Station Severe Alert Rate Horizontal Bar Chart
        rates = (
            self.df.groupby("station_name")["is_severe_now"]
            .mean()
            .mul(100.0)
            .sort_values(ascending=True)
        )
        bar_colors = [ALERT_RED if val >= 20.0 else PRIMARY_NAVY for val in rates.values]
        fig, ax = plt.subplots(figsize=(9.5, 4.6), dpi=200)
        bars = ax.barh(rates.index, rates.values, color=bar_colors, edgecolor="black", height=0.58)
        ax.set_xlim(0, max(rates.values) * 1.22)  # Zero-baseline strictly enforced!
        for bar, val in zip(bars, rates.values):
            ax.text(val + 0.8, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontweight="bold")
        ax.set_title(
            "Gurugram & Delhi Experience >25% Severe Smog Hours While Bengaluru & Pune Record 0.0%",
            fontweight="bold",
            pad=12,
        )
        ax.set_xlabel("Hours with US AQI >= 200 (%) — Zero-Baseline Scale")
        ax.set_ylabel("Monitoring Station")
        fig.text(0.5, -0.02, footer + " Red highlights >= 20% alert burden.", ha="center", fontsize=8.5, color="#555555")
        p7 = out_dir / "07_station_alert_rates_bar.png"
        fig.savefig(p7, dpi=200, bbox_inches="tight")
        plt.close(fig)
        saved.append(p7)

        return saved

    def build_plotly_dashboard(
        self,
        out_path: Path | None = None,
        model_card: dict[str, Any] | None = None,
    ) -> Path:
        """Build standalone interactive Plotly HTML Executive Dashboard (5-Second Rule + 2x2 Grid)."""
        target = out_path or (REPORTS_DIR / "vayupulse_dashboard.html")
        target.parent.mkdir(parents=True, exist_ok=True)

        if model_card is None:
            mc_path = MODELS_DIR / "model_card.json"
            if mc_path.exists():
                model_card = json.loads(mc_path.read_text(encoding="utf-8"))

        total_obs = len(self.df)
        overall_rate = 100.0 * float(self.df["is_severe_now"].mean())
        station_rates = self.df.groupby("station_name")["is_severe_now"].mean().mul(100.0).sort_values(ascending=True)
        peak_station = station_rates.index[-1]
        peak_aqi = float(self.df["us_aqi"].max())

        if model_card:
            m_metrics = model_card.get("test_metrics", {})
            kpi_model_str = f"Champion F1: {m_metrics.get('f1', 0):.3f} | PR-AUC: {m_metrics.get('pr_auc', 0):.3f}"
        else:
            kpi_model_str = "Model Training: Pending Unit 4"

        fig = make_subplots(
            rows=2,
            cols=2,
            subplot_titles=(
                "1. NCR Surges in Winter & Post-Monsoon (7-Day Smoothed US AQI)",
                "2. Gurugram & Delhi Lead Severe Alert Burden (% Hours AQI >= 200)",
                "3. Fine Particulate Matter (PM2.5) Drives Severe US AQI Spikes",
                "4. Nocturnal & Winter Hours Create Peak Inversion Smog Risk",
            ),
            horizontal_spacing=0.10,
            vertical_spacing=0.16,
        )

        # Panel 1: Chronological 7-Day Rolling Daily Mean AQI
        daily = (
            self.df.set_index("observed_at")
            .groupby("station_name")[["us_aqi", "pm2_5", "wind_speed_10m", "temperature_2m"]]
            .resample("D")
            .mean()
            .reset_index()
            .sort_values(["station_name", "observed_at"])
        )
        daily["ma_7d"] = daily.groupby("station_name")["us_aqi"].transform(lambda s: s.rolling(7, min_periods=1).mean())
        for stn, grp in daily.groupby("station_name"):
            fig.add_trace(
                go.Scatter(
                    x=grp["observed_at"],
                    y=grp["ma_7d"].round(1),
                    mode="lines",
                    name=stn,
                    legendgroup=stn,
                    line={"color": STATION_COLORS[stn], "width": 2.2},
                    hovertemplate=f"<b>{stn}</b><br>Date: %{{x|%Y-%m-%d}}<br>7d MA AQI: %{{y:.1f}}<extra></extra>",
                ),
                row=1,
                col=1,
            )
        fig.add_hline(
            y=AQI_ALERT_THRESHOLD,
            line_dash="dash",
            line_color=ALERT_RED,
            annotation_text="EPA Severe (200)",
            annotation_position="top left",
            row=1,
            col=1,
        )

        # Panel 2: Zero-Baseline Station Severe Alert Bar
        bar_colors = [ALERT_RED if v >= 20.0 else PRIMARY_NAVY for v in station_rates.values]
        fig.add_trace(
            go.Bar(
                x=station_rates.values.round(2),
                y=station_rates.index,
                orientation="h",
                marker_color=bar_colors,
                text=[f"{v:.1f}%" for v in station_rates.values],
                textposition="outside",
                showlegend=False,
                hovertemplate="<b>%{y}</b><br>Severe Alert Rate: %{x:.2f}%<extra></extra>",
            ),
            row=1,
            col=2,
        )

        # Panel 3: Interactive Daily Scatter (PM2.5 vs US AQI)
        for stn, grp in daily.groupby("station_name"):
            fig.add_trace(
                go.Scatter(
                    x=grp["pm2_5"].round(1),
                    y=grp["us_aqi"].round(1),
                    mode="markers",
                    name=stn,
                    legendgroup=stn,
                    showlegend=False,
                    marker={"color": STATION_COLORS[stn], "size": 6, "opacity": 0.65},
                    customdata=np.stack(
                        [
                            grp["observed_at"].dt.strftime("%Y-%m-%d"),
                            grp["wind_speed_10m"].round(1),
                            grp["temperature_2m"].round(1),
                        ],
                        axis=-1,
                    ),
                    hovertemplate=(
                        f"<b>{stn}</b> (%{{customdata[0]}})<br>"
                        "Daily PM2.5: %{x:.1f} µg/m³<br>"
                        "Daily US AQI: %{y:.1f}<br>"
                        "Wind: %{customdata[1]:.1f} km/h | Temp: %{customdata[2]:.1f} °C<extra></extra>"
                    ),
                ),
                row=2,
                col=1,
            )

        # Panel 4: Diurnal Hour x Month Heatmap
        pivot_hm = self.df.pivot_table(index="hour", columns="month", values="us_aqi", aggfunc="mean")
        month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        x_months = [month_names[m - 1] for m in pivot_hm.columns]
        fig.add_trace(
            go.Heatmap(
                z=pivot_hm.values.round(1),
                x=x_months,
                y=pivot_hm.index,
                colorscale="YlOrRd",
                colorbar={"title": "Mean AQI", "len": 0.42, "y": 0.2},
                hovertemplate="Month: %{x}<br>Hour: %{y}:00<br>Mean US AQI: %{z:.1f}<extra></extra>",
                showlegend=False,
            ),
            row=2,
            col=2,
        )

        # Layout & Top-Left 5-Second KPI Banner
        fig.update_layout(
            height=860,
            width=1280,
            template="plotly_white",
            title={
                "text": (
                    "<b>VayuPulse Executive Air-Quality Dashboard</b>"
                    f"<br><span style='font-size:13px;color:#4A5568;'>"
                    f"<b>KPIs:</b> Observations = {total_obs:,}  |  Severe Alert Rate = {overall_rate:.1f}%  |  "
                    f"Peak Station = {peak_station} (Max AQI {peak_aqi:,.0f})  |  {kpi_model_str}</span>"
                ),
                "x": 0.02,
                "y": 0.96,
            },
            margin={"t": 115, "b": 70, "l": 70, "r": 50},
            legend={"orientation": "h", "yanchor": "bottom", "y": 1.03, "xanchor": "right", "x": 1.0},
        )
        fig.update_xaxes(title_text="Date (Dec 2025 – Nov 2026)", row=1, col=1)
        fig.update_yaxes(title_text="7-Day MA US AQI", row=1, col=1)
        fig.update_xaxes(title_text="Severe Alert Rate (% Hours >= 200)", range=[0, float(station_rates.max()) * 1.25], row=1, col=2)
        fig.update_xaxes(title_text="Daily Mean PM2.5 (µg/m³)", row=2, col=1)
        fig.update_yaxes(title_text="Daily Mean US AQI", row=2, col=1)
        fig.update_xaxes(title_text="Month", row=2, col=2)
        fig.update_yaxes(title_text="Hour of Day (00–23)", row=2, col=2)
        fig.add_annotation(
            text="Source: Open-Meteo Air Quality & Weather Archive APIs (6 Indian Metros, Dec 2025 – Nov 2026). Bar axis anchored at 0.",
            xref="paper",
            yref="paper",
            x=0.0,
            y=-0.075,
            showarrow=False,
            font={"size": 11, "color": "#555555"},
        )

        fig.write_html(target, include_plotlyjs=True)
        return target


def run_unit2_pipeline(run_profiling: bool = True) -> dict[str, Any]:
    """Run full Unit 2 EDA, automated profiling, static figures, and Plotly dashboard generation."""
    clean_df = pd.read_parquet(DATA_PROCESSED_DIR / "observations_clean_v1.parquet")
    builder = DashboardBuilder(clean_df)
    eda_summary = builder.compute_eda_summaries()
    (REPORTS_DIR).mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "eda_summary_v1.json").write_text(json.dumps(eda_summary, indent=2, default=str), encoding="utf-8")

    figures = builder.generate_static_figures()
    dashboard_path = builder.build_plotly_dashboard()
    profile_path = builder.generate_ydata_profile() if run_profiling else None

    return {
        "eda_summary": eda_summary,
        "figures": [str(p) for p in figures],
        "dashboard_path": str(dashboard_path),
        "profile_path": str(profile_path) if profile_path else None,
    }
