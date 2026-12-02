"""Generate all 4 AML001 Unit-aligned Capstone Notebooks using nbformat."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NB_DIR = PROJECT_ROOT / "notebooks"
NB_DIR.mkdir(parents=True, exist_ok=True)


def _md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def _code(text: str):
    return nbf.v4.new_code_cell(text.strip())


def build_notebook_1() -> Path:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        _md(
            """
# Unit 1 — Data Acquisition, Cleaning, SQLite Integration & Quality Validation
**Platform:** `AeroSight` — Indian Metro Air Quality & 6-Hour Severe Smog Early-Warning Platform  
**Author:** Sagar Banik | **Roll No:** `2601060038` | **Programme:** BCA (AI & DS) Sem I, KRMU Gurugram  
**Course:** `AML001` — Data Handling, Visualization & Feature Engineering (Sessions 1–12)
            """
        ),
        _code(
            """
import json
import pandas as pd
from sqlalchemy import create_engine
from aerosight.config import DATA_PROCESSED_DIR, DATA_RAW_DIR
from aerosight.ingest import DataToolkit
from aerosight.validate import build_quarantine_payload, clean_observations, validate_dataset
            """
        ),
        _md("## 1. Dual REST API & Metadata Acquisition + SQLite Relational Join (Sessions 2–4, 12)"),
        _code(
            """
toolkit = DataToolkit()
stations_df = toolkit.write_stations_csv()
aq_df, aq_mode = toolkit.fetch_air_quality(refresh_live=False)
wx_df, wx_mode = toolkit.fetch_weather(refresh_live=False)
bulletins, rss_mode = toolkit.fetch_advisory_bulletins(refresh_live=False)
print(f"Acquisition modes -> AQ: {aq_mode}, Weather: {wx_mode}, RSS: {rss_mode}")
print(f"Stations: {len(stations_df)} | AQ rows: {len(aq_df):,} | Weather rows: {len(wx_df):,} | RSS bulletins: {len(bulletins)}")
display(stations_df)
            """
        ),
        _code(
            """
engine = create_engine(f"sqlite:///{DATA_PROCESSED_DIR / 'aerosight.db'}")
sql_sample = pd.read_sql_query(
    \"\"\"
    SELECT station_name, COUNT(*) AS hours, ROUND(AVG(us_aqi), 1) AS mean_aqi, MAX(us_aqi) AS max_aqi
    FROM hourly_observations
    GROUP BY station_name
    ORDER BY mean_aqi DESC
    \"\"\",
    engine,
)
display(sql_sample)
            """
        ),
        _md("## 2. Dataset Inspection & Profiling (Session 5)"),
        _code(
            """
clean_df = pd.read_parquet(DATA_PROCESSED_DIR / "observations_clean_v1.parquet")
print("Shape:", clean_df.shape)
print("Total nulls:", int(clean_df.isnull().sum().sum()))
print("Duplicate composite keys:", int(clean_df.duplicated(subset=["station_id", "observed_at"]).sum()))
print("\\nMonitoring Station Counts:\\n", clean_df["station_name"].value_counts())
display(clean_df[["us_aqi", "pm2_5", "pm10", "dust", "temperature_2m", "relative_humidity_2m", "wind_speed_10m"]].describe().round(2))
            """
        ),
        _md("## 3. 6-Dimension Quality Gate & IQR vs Z-Score Outlier Audit (Sessions 7–9)"),
        _code(
            """
quality_report = json.loads((DATA_PROCESSED_DIR / "quality_report_v1.json").read_text(encoding="utf-8"))
print("6-Dimension Quality Gate Passed:", quality_report["quality_gate"]["all_passed"])
display(pd.DataFrame(quality_report["quality_gate"]["dimensions"]).T)
display(pd.DataFrame(quality_report["cleaning_stats"]["outlier_audit"]).T)
            """
        ),
        _md("## 4. Quarantine Payload Chaos Harness (Proving All 6 Cleaning & Validation Gates)"),
        _code(
            """
dirty_payload = build_quarantine_payload(clean_df.head(12))
dirty_gate = validate_dataset(dirty_payload, check_timeliness=False)
print("Dirty Quarantine Payload Quality Gate Passed:", dirty_gate["all_passed"])
display(pd.DataFrame(dirty_gate["dimensions"]).T)

quarantine_cleaned, quarantine_stats = clean_observations(dirty_payload, drop_invalid=True)
print("Quarantine Cleaning Summary:", json.dumps({k: v for k, v in quarantine_stats.items() if k != "outlier_audit"}, indent=2))
            """
        ),
        _md(
            """
### Unit 1 Observations
1. **Live + Reproducible Acquisition (ADR-0002):** `52,416` real hourly observations (`8,736` hours × `6` stations across Dec 2025 – Nov 2026) merged cleanly inside `aerosight.db` alongside `100` live Indian air-quality news bulletins.
2. **Physical Extremes Preserved:** Gurugram dust/smog peaks reach `us_aqi = 2,361` (`is_extreme_aqi_event`); IQR (`1.5×`) flags broad heavy tails (`~8.7%` of AQI rows), whereas Z-Score (`|Z| > 3`) isolates only extreme catastrophic spikes (`~1.2%`) because extreme values inflate `std`. We retain real hazardous events instead of deleting them.
3. **Quarantine Verification:** Injecting missing values, duplicate `(station_id, observed_at)`, `" gurugram  "` whitespace/casing errors, `"Free"` string in `pm2_5`, negative `-15.0` in `pm10`, and `"Mars"` triggered failures across completeness, consistency, validity, and uniqueness, and `clean_observations(..., drop_invalid=True)` isolated every defect cleanly.
            """
        ),
    ]
    out = NB_DIR / "01_unit1_acquisition_cleaning_validation.ipynb"
    nbf.write(nb, out)
    return out


def build_notebook_2() -> Path:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        _md(
            """
# Unit 2 — Exploratory Data Analysis, Time-Series Visualization & Ethical Dashboards
**Platform:** `AeroSight` — Indian Metro Air Quality & 6-Hour Severe Smog Early-Warning Platform  
**Author:** Sagar Banik | **Roll No:** `2601060038` | **Programme:** BCA (AI & DS) Sem I, KRMU Gurugram  
**Course:** `AML001` — Data Handling, Visualization & Feature Engineering (Sessions 13–24)
            """
        ),
        _code(
            """
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import Image, display
from aerosight.config import DATA_PROCESSED_DIR, FIGURES_DIR, REPORTS_DIR, STATION_COLORS
from aerosight.eda_dashboard import DashboardBuilder
            """
        ),
        _md("## 1. Univariate, Bivariate & Multivariate Statistical Exploration (Sessions 13–14)"),
        _code(
            """
clean_df = pd.read_parquet(DATA_PROCESSED_DIR / "observations_clean_v1.parquet")
builder = DashboardBuilder(clean_df)
eda = builder.compute_eda_summaries()

print(f"Total Hourly Observations: {eda['total_observations']:,}")
print(f"Overall Severe Smog Alert Rate (us_aqi >= 200): {eda['overall_severe_rate_pct']}%")
display(pd.DataFrame(eda["station_summary"]))
display(pd.DataFrame(eda["multivariate_station_season_mean_aqi"]).round(1))
            """
        ),
        _md("## 2. Matplotlib, Seaborn (`hue`), Time-Series Rolling Mean & Dashboard Figures (Sessions 15–20)"),
        _code(
            """
for fname in [
    "01_aqi_distribution_kde.png",
    "02_station_aqi_boxplots.png",
    "03_pm25_vs_aqi_hue.png",
    "04_correlation_heatmap.png",
    "05_12month_timeseries_ma.png",
    "06_diurnal_seasonal_heatmap.png",
    "07_station_alert_rates_bar.png",
]:
    path = FIGURES_DIR / fname
    assert path.exists(), f"Missing {path}"
    print(f"--- {fname} ---")
    display(Image(filename=str(path), width=760))
            """
        ),
        _md("## 3. Automated Profiling (`ydata-profiling`) & Interactive Plotly HTML Dashboard Audit (Sessions 10, 17, 21–23)"),
        _code(
            """
profile_html = REPORTS_DIR / "ydata_profile_report.html"
dash_html = REPORTS_DIR / "aerosight_dashboard.html"
print(f"ydata-profiling report: {profile_html.name} ({profile_html.stat().st_size / 1024:.1f} KB)")
print(f"Plotly HTML dashboard: {dash_html.name} ({dash_html.stat().st_size / (1024*1024):.2f} MB)")
print("\\nPearson Correlation with us_aqi:")
display(pd.Series(eda["corr_with_us_aqi"], name="corr_with_us_aqi").to_frame())
            """
        ),
        _md(
            """
### Unit 2 Observations & Ethical Visualization Audit
1. **Distribution Skew & Regional Contrast:** `us_aqi` is heavily right-skewed across Indian metros, with North-NCR stations (**Gurugram** and **Delhi**) carrying virtually all severe episodes while **Bengaluru** and **Pune** register `0.0%` hours `>= 200`.
2. **Time-Series & Diurnal Patterns:** Chronological 7-day rolling averages capture winter inversions, summer pre-monsoon dust spikes, clean monsoon washout (Jul–Sep), and post-monsoon smog escalation. The Hour × Month heatmap exposes sharp nighttime/early-morning boundary-layer trapping (`21:00–08:00`).
3. **5-Second Rule & Ethics Compliance:** Every bar chart enforces a strict `0` baseline (no truncated axes), every title states the analytical finding rather than just chart type, all 12 months are plotted without cherry-picking, and `app.py` implements BI-style interactive slicers mirroring Power BI/Tableau workflows (Session 22).
            """
        ),
    ]
    out = NB_DIR / "02_unit2_eda_visualization_dashboard.ipynb"
    nbf.write(nb, out)
    return out


def build_notebook_3() -> Path:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        _md(
            """
# Unit 3 — Feature Engineering, Mathematical Transforms, RSS TF-IDF & Train-Only SMOTE
**Platform:** `AeroSight` — Indian Metro Air Quality & 6-Hour Severe Smog Early-Warning Platform  
**Author:** Sagar Banik | **Roll No:** `2601060038` | **Programme:** BCA (AI & DS) Sem I, KRMU Gurugram  
**Course:** `AML001` — Data Handling, Visualization & Feature Engineering (Sessions 25–35)
            """
        ),
        _code(
            """
import json
import pandas as pd
from IPython.display import Image, display
from aerosight.config import DATA_ML_DIR, FIGURES_DIR, REPORTS_DIR, TARGET_COL
            """
        ),
        _md("## 1. Domain, Datetime & Past-Only Temporal Features + Chronological Split (Sessions 25, 29, 30)"),
        _code(
            """
train_df = pd.read_parquet(DATA_ML_DIR / "features_train_v1.parquet")
test_df = pd.read_parquet(DATA_ML_DIR / "features_test_v1.parquet")
u3_report = json.loads((REPORTS_DIR / "unit3_feature_report_v1.json").read_text(encoding="utf-8"))

print(f"Engineered rows: {u3_report['rows_engineered']:,}")
print(f"Chronological Train rows: {len(train_df):,} (max ts = {train_df['observed_at'].max()}) | Alert rate = {u3_report['train_positive_rate_pct']}%")
print(f"Chronological Test  rows: {len(test_df):,} (min ts = {test_df['observed_at'].min()}) | Alert rate = {u3_report['test_positive_rate_pct']}%")
assert pd.to_datetime(train_df["observed_at"]).max() < pd.to_datetime(test_df["observed_at"]).min()
display(train_df[["station_name", "observed_at", "us_aqi", "pm25_pm10_ratio", "wind_stagnation_index", "us_aqi_lag_1h", "us_aqi_roll_mean_6h", TARGET_COL]].head())
            """
        ),
        _md("## 2. Categorical Encoding (Dummy Trap), Scaling & Log/Box-Cox Skewness Reduction (Sessions 26–28)"),
        _code(
            """
print("Encoding & Scaling Diagnostics:")
display(pd.DataFrame(u3_report["math_transform_skewness"]))
print("Label vs One-Hot (drop_first=True):", {
    "full_ohe_cols": u3_report["encoding_scaling_diagnostics"]["one_hot_full_cols"],
    "drop_first_ohe_cols": u3_report["encoding_scaling_diagnostics"]["one_hot_drop_first_cols"],
})
display(Image(filename=str(FIGURES_DIR / "08_math_transform_skewness.png"), width=760))
            """
        ),
        _md("## 3. Decoupled Google News RSS Advisory Bulletins: BoW vs TF-IDF (Session 31, ADR-0003)"),
        _code(
            """
tfidf_terms = pd.read_csv(DATA_ML_DIR / "rss_tfidf_top_terms.csv")
print("Bulletins analyzed:", u3_report["text_intelligence"]["bulletins_analyzed"])
print("Station mentions in RSS:", u3_report["text_intelligence"]["station_mentions"])
display(tfidf_terms.head(12))
display(Image(filename=str(FIGURES_DIR / "09_tfidf_top_keywords.png"), width=740))
            """
        ),
        _md("## 4. Class Imbalance Comparison: Train-Only ROS, RUS & SMOTE Inside Pipeline (Sessions 32–33, ADR-0001)"),
        _code(
            """
display(pd.DataFrame(u3_report["resampling_benchmark"]))
display(Image(filename=str(FIGURES_DIR / "10_smote_resampling_comparison.png"), width=760))
            """
        ),
        _md(
            """
### Unit 3 Observations
1. **Zero-Leakage Temporal Design:** Strict chronological 80/20 splitting (`train_max < test_min`) ensures neighboring smog hours never leak across folds, while per-station `.shift(1/6/24)` and `.rolling(6/24)` strictly inspect past readings `<= t`.
2. **Log & Box-Cox Reshaping:** `np.log1p()` and `scipy.stats.boxcox()` compress severe right-tail skewness in `pm2_5`, `pm10`, `dust`, and `carbon_monoxide` cleanly, whereas `StandardScaler` only rescales range without changing distribution shape.
3. **Train-Only SMOTE vs Accuracy Illusion:** With an `~18.2%` train / `~15.3%` test alert rate, raw accuracy alone hides missed smog events. Applying `SMOTE` strictly inside `imblearn.pipeline.Pipeline` lifts minority-class recall cleanly while keeping test evaluation strictly authentic.
4. **Conceptual Multimedia Extension (Session 34):** Future versions can combine these tabular features with CNN embeddings from daily satellite Aerosol Optical Depth (AOD) tiles and acoustic traffic-noise spectrograms.
            """
        ),
    ]
    out = NB_DIR / "03_unit3_feature_engineering_text_imbalance.ipynb"
    nbf.write(nb, out)
    return out


def build_notebook_4() -> Path:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        _md(
            """
# Unit 4 — Feature Selection, PCA/t-SNE/UMAP, MLflow Tracking, Joblib & 1M-Row Dask Benchmark
**Platform:** `AeroSight` — Indian Metro Air Quality & 6-Hour Severe Smog Early-Warning Platform  
**Author:** Sagar Banik | **Roll No:** `2601060038` | **Programme:** BCA (AI & DS) Sem I, KRMU Gurugram  
**Course:** `AML001` — Data Handling, Visualization & Feature Engineering (Sessions 36–45 + Lab 4)
            """
        ),
        _code(
            """
import json
import joblib
import numpy as np
import pandas as pd
from IPython.display import Image, display
from aerosight.config import CATEGORICAL_FEATURES, DATA_ML_DIR, FIGURES_DIR, MODELS_DIR, NUMERIC_FEATURES, REPORTS_DIR
            """
        ),
        _md("## 1. Feature Selection: Filter, Wrapper (RFE) & Embedded Random Forest (Sessions 36–39)"),
        _code(
            """
u4 = json.loads((REPORTS_DIR / "unit4_modeling_report_v1.json").read_text(encoding="utf-8"))
fs = u4["feature_selection"]
print(f"Preprocessed features: {fs['total_preprocessed_features']} -> Filter: {fs['filter_count']}, RFE: {fs['rfe_count']}, Embedded: {fs['embedded_count']}")
display(pd.DataFrame(fs["top_15_table"]))
display(Image(filename=str(FIGURES_DIR / "11_feature_selection_comparison.png"), width=760))
            """
        ),
        _md("## 2. Dimensionality Reduction: Standardized PCA Scree + t-SNE & UMAP Clusters (Sessions 40–41)"),
        _code(
            """
dr = u4["dimensionality_reduction"]
print(f"PCA components needed for >=90% variance: {dr['pca_components_for_90pct_var']} / {dr['total_dimensions']} (cumulative={dr['cumulative_variance_at_k90']:.4f})")
print("Top 5 explained variance ratios:", dr["top5_explained_variance_ratio"])
display(Image(filename=str(FIGURES_DIR / "12_pca_scree_plot.png"), width=740))
display(Image(filename=str(FIGURES_DIR / "13_tsne_umap_clusters.png"), width=780))
            """
        ),
        _md("## 3. MLflow 8-Run Experiment Matrix & Champion Joblib Serialization Verification (Sessions 42–44)"),
        _code(
            """
mlflow_df = pd.read_csv(REPORTS_DIR / "mlflow_experiment_summary.csv")
display(mlflow_df)
display(Image(filename=str(FIGURES_DIR / "14_mlflow_8run_comparison.png"), width=760))
display(Image(filename=str(FIGURES_DIR / "15_champion_confusion_pr_curve.png"), width=760))
            """
        ),
        _code(
            """
model_card = json.loads((MODELS_DIR / "model_card.json").read_text(encoding="utf-8"))
loaded_pipe = joblib.load(MODELS_DIR / "champion_pipeline.joblib")
test_df = pd.read_parquet(DATA_ML_DIR / "features_test_v1.parquet")
X_sample = test_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES].iloc[:100]
probs = loaded_pipe.predict_proba(X_sample)[:, 1]
print("Champion Run:", model_card["champion_run_name"], "| Artifact Size (MB):", model_card["artifact_size_mb"])
print("Reload parity verified:", model_card["reload_parity_verified"], "| Sample min/max prob:", round(float(probs.min()), 4), round(float(probs.max()), 4))
            """
        ),
        _md("## 4. 1,000,000-Row Partitioned Dask vs Pandas Scalability Benchmark (Session 45 & Lab 4)"),
        _code(
            """
dask_df = pd.read_csv(REPORTS_DIR / "dask_benchmark_summary.csv")
display(dask_df)
display(Image(filename=str(FIGURES_DIR / "16_dask_vs_pandas_benchmark.png"), width=760))
            """
        ),
        _md(
            """
### Unit 4 Observations & Conceptual PySpark Evolution
1. **Feature Selection Complementarity:** Filter (`VarianceThreshold` + `CorrelationFilter(|r|>0.85)`) removes redundant twins (`apparent_temperature`, collinear lag pairs), while `RFE` and Embedded Random Forest confirm that current `us_aqi`, short rolling averages (`6h`/`24h`), `pm2_5`, and `wind_stagnation_index` carry the strongest 6-hour predictive signal.
2. **PCA vs Non-Linear Embeddings:** Standardized `PCA` compresses correlated features linearly with measurable explained variance; `t-SNE` and `UMAP` visualize local climate/station manifolds in 2D (with `UMAP` preserving global cluster separation faster and supporting out-of-sample `.transform()`).
3. **Production Pipelines & Scalability:** Wrapping `ColumnTransformer` + `SMOTE` + estimator inside `imblearn.pipeline.Pipeline` guarantees leak-free inference via `joblib`, tracked reproducibly across 8 runs in `MLflow`. On 1,000,000 partitioned CSV rows, `Dask` processes partitions lazily via `.compute()` with exact numerical parity (`np.allclose`), providing a clean bridge toward multi-node **PySpark** (`SparkSession` / MLlib) if expanded to thousands of national IoT sensors.
            """
        ),
    ]
    out = NB_DIR / "04_unit4_selection_pipelines_mlflow_dask.ipynb"
    nbf.write(nb, out)
    return out


if __name__ == "__main__":
    p1 = build_notebook_1()
    p2 = build_notebook_2()
    p3 = build_notebook_3()
    p4 = build_notebook_4()
    print("Generated notebooks:", [str(p) for p in (p1, p2, p3, p4)])
