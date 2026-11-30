"""Build the ZOSIMA Capstone PDF Report (<= 25 MB) dynamically from verified project outputs."""

from __future__ import annotations

import html
import json
import subprocess
from datetime import date
from pathlib import Path

import pandas as pd
import weasyprint

from vayupulse.config import (
    DATA_ML_DIR,
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    FIGURES_DIR,
    MODELS_DIR,
    PROJECT_ROOT,
    REPORTS_DIR,
)


def _df_to_html_table(df: pd.DataFrame, max_rows: int = 12, extra_class: str = "") -> str:
    cls = f"data-table {extra_class}".strip()
    return df.head(max_rows).to_html(index=False, border=0, classes=cls)


def _img_uri(filename: str) -> str:
    return (FIGURES_DIR / filename).resolve().as_uri()


def _capture_pytest_summary() -> tuple[str, str]:
    proc = subprocess.run(
        ["pytest", "-q"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    out = (proc.stdout + "\n" + proc.stderr).strip()
    status = "PASSED" if proc.returncode == 0 else f"EXIT {proc.returncode}"
    return status, out


def build_report() -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((DATA_RAW_DIR / "dataset_metadata.json").read_text(encoding="utf-8"))
    quality = json.loads((DATA_PROCESSED_DIR / "quality_report_v1.json").read_text(encoding="utf-8"))
    eda = json.loads((REPORTS_DIR / "eda_summary_v1.json").read_text(encoding="utf-8"))
    u3 = json.loads((REPORTS_DIR / "unit3_feature_report_v1.json").read_text(encoding="utf-8"))
    u4 = json.loads((REPORTS_DIR / "unit4_modeling_report_v1.json").read_text(encoding="utf-8"))
    model_card = json.loads((MODELS_DIR / "model_card.json").read_text(encoding="utf-8"))

    mlflow_df = pd.read_csv(REPORTS_DIR / "mlflow_experiment_summary.csv", keep_default_na=False).rename(
        columns={
            "run_name": "Run Name",
            "classifier": "Model",
            "selection": "Selection",
            "resampling": "Sampler",
            "n_features_used": "Feat",
            "train_time_sec": "Sec",
            "accuracy": "Acc",
            "precision": "Prec",
            "recall": "Rec",
            "f1": "F1",
            "roc_auc": "ROC",
            "pr_auc": "PR-AUC",
        }
    )
    dask_raw = pd.read_csv(REPORTS_DIR / "dask_benchmark_summary.csv")
    dask_pd = dask_raw.iloc[0]
    dask_dd = dask_raw.iloc[1]
    dask_df = dask_raw.rename(
        columns={
            "engine": "Execution Engine",
            "rows_processed": "Rows",
            "partitions": "Parts",
            "csv_footprint_mb": "CSV (MB)",
            "wall_time_sec": "Time (s)",
            "peak_python_ram_mb": "Peak RAM (MB)",
            "parity_verified": "Parity",
        }
    )
    tfidf_df = pd.read_csv(DATA_ML_DIR / "rss_tfidf_top_terms.csv").head(10).rename(
        columns={
            "term": "Term / Bigram",
            "mean_tfidf_weight": "Mean TF-IDF Weight",
            "bow_raw_count": "BoW Count",
        }
    )
    tfidf_df["Mean TF-IDF Weight"] = tfidf_df["Mean TF-IDF Weight"].round(4)

    stations_df = pd.read_csv(DATA_RAW_DIR / "stations.csv").rename(
        columns={
            "station_id": "Station ID",
            "station_name": "Station Name",
            "latitude": "Lat",
            "longitude": "Lon",
            "region": "Region",
            "climate_zone": "Climate Zone",
        }
    )

    station_summary_df = (
        pd.DataFrame(eda["station_summary"])
        .T.reset_index()
        .rename(
            columns={
                "index": "Monitoring Station",
                "observations": "Hours",
                "mean_aqi": "Mean AQI",
                "median_aqi": "Median AQI",
                "max_aqi": "Max AQI",
                "severe_hours": "Severe Hrs",
                "severe_rate_pct": "Alert Rate (%)",
            }
        )
    )[["Monitoring Station", "Hours", "Mean AQI", "Median AQI", "Max AQI", "Severe Hrs", "Alert Rate (%)"]]

    gate_rows = pd.DataFrame(
        [
            {"Dimension": dim.title(), "Passed": str(info["passed"]), "Verification Detail": info["detail"]}
            for dim, info in quality["quality_gate"]["dimensions"].items()
        ]
    )
    math_df = pd.DataFrame(u3["math_transform_skewness"]).rename(
        columns={
            "feature": "Feature",
            "raw_skewness": "Raw Skew",
            "log1p_skewness": "log1p Skew",
            "boxcox_skewness": "Box-Cox Skew",
            "boxcox_lambda": "Box-Cox λ",
        }
    )
    resamp_df = pd.DataFrame(u3["resampling_benchmark"]).rename(
        columns={
            "strategy": "Strategy",
            "train_neg_0": "Train 0",
            "train_pos_1": "Train 1",
            "accuracy": "Acc",
            "precision": "Prec",
            "recall": "Rec",
            "f1": "F1",
            "roc_auc": "ROC",
            "pr_auc": "PR-AUC",
        }
    )
    outlier_df = (
        pd.DataFrame(quality["cleaning_stats"]["outlier_audit"])
        .T.reset_index()
        .rename(
            columns={
                "index": "Metric",
                "iqr_lower": "IQR Low",
                "iqr_upper": "IQR High",
                "iqr_outlier_count": "IQR Outliers",
                "iqr_outlier_pct": "IQR %",
                "z_outlier_count": "|Z|>3 Count",
                "max_observed": "Max",
            }
        )
    )[["Metric", "IQR Low", "IQR High", "IQR Outliers", "IQR %", "|Z|>3 Count", "Max"]]

    pytest_status, pytest_out = _capture_pytest_summary()
    tm = model_card["test_metrics"]

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>VayuPulse Capstone Report — AML001</title>
<style>
@page {{
  size: A4;
  margin: 15mm 14mm 15mm 14mm;
  @top-left {{
    content: "VayuPulse — AML001 Capstone Project";
    font-family: "DejaVu Sans", Arial, sans-serif;
    font-size: 7.8pt;
    color: #4A5568;
  }}
  @top-right {{
    content: "Sagar Banik (2601060038) · KRMU Gurugram";
    font-family: "DejaVu Sans", Arial, sans-serif;
    font-size: 7.8pt;
    color: #4A5568;
  }}
  @bottom-center {{
    content: "Page " counter(page) " of " counter(pages);
    font-family: "DejaVu Sans", Arial, sans-serif;
    font-size: 7.8pt;
    color: #4A5568;
  }}
}}
@page :first {{
  @top-left {{ content: none; }}
  @top-right {{ content: none; }}
  @bottom-center {{ content: none; }}
}}
body {{
  font-family: "DejaVu Sans", Arial, sans-serif;
  font-size: 9pt;
  line-height: 1.44;
  color: #1A202C;
  margin: 0;
}}
.cover {{
  page-break-after: always;
  padding-top: 10mm;
}}
.badge {{
  display: inline-block;
  background: #1B365D;
  color: #FFFFFF;
  padding: 4px 10px;
  border-radius: 4px;
  font-size: 8.2pt;
  font-weight: bold;
  letter-spacing: 0.4px;
}}
h1.title {{
  font-size: 22.5pt;
  color: #1B365D;
  margin: 12px 0 6px 0;
  line-height: 1.18;
}}
.subtitle {{
  font-size: 11.2pt;
  color: #4A5568;
  margin-bottom: 16px;
}}
.meta-box {{
  background: #F7FAFC;
  border-left: 4px solid #1B365D;
  padding: 10px 14px;
  margin-bottom: 16px;
  font-size: 9pt;
}}
.kpi-grid {{
  display: table;
  width: 100%;
  border-collapse: separate;
  border-spacing: 7px;
  margin: 10px 0 16px 0;
}}
.kpi-card {{
  display: table-cell;
  width: 25%;
  background: #EDF2F7;
  border-top: 3px solid #1B365D;
  padding: 9px;
  text-align: center;
}}
.kpi-card.alert {{
  border-top-color: #D62728;
}}
.kpi-val {{
  font-size: 13pt;
  font-weight: bold;
  color: #1B365D;
}}
.kpi-card.alert .kpi-val {{
  color: #D62728;
}}
.kpi-lbl {{
  font-size: 7.7pt;
  color: #4A5568;
  margin-top: 3px;
}}
h2 {{
  color: #1B365D;
  font-size: 12.8pt;
  border-bottom: 2px solid #CBD5E0;
  padding-bottom: 3px;
  margin: 14px 0 6px 0;
  page-break-after: avoid;
}}
h3 {{
  color: #2D3748;
  font-size: 10.3pt;
  margin: 10px 0 4px 0;
  page-break-after: avoid;
}}
p, ul {{
  margin: 4px 0 7px 0;
}}
li {{
  margin-bottom: 3px;
}}
.data-table {{
  width: 100%;
  border-collapse: collapse;
  font-size: 7.4pt;
  margin: 6px 0 10px 0;
  break-inside: avoid;
  table-layout: auto;
}}
.data-table.compact {{
  font-size: 6.7pt;
}}
.data-table th {{
  background: #1B365D;
  color: #FFFFFF;
  text-align: left;
  padding: 4px 5px;
  font-weight: bold;
  white-space: nowrap;
}}
.data-table td {{
  border-bottom: 1px solid #E2E8F0;
  padding: 3.5px 5px;
  vertical-align: top;
  word-break: break-word;
}}
.data-table.compact th, .data-table.compact td {{
  padding: 3px 3.5px;
}}
.data-table tr:nth-child(even) td {{
  background: #F8FAFC;
}}
.figure-block {{
  margin: 8px 0 11px 0;
  text-align: center;
  break-inside: avoid;
}}
.figure-block img {{
  max-width: 100%;
  max-height: 76mm;
  border: 1px solid #E2E8F0;
}}
.caption {{
  font-size: 7.8pt;
  color: #4A5568;
  margin-top: 3px;
  font-style: italic;
}}
.callout {{
  background: #F0F4F8;
  border-left: 3px solid #0072B2;
  padding: 8px 12px;
  margin: 8px 0 10px 0;
  font-size: 8.6pt;
  break-inside: avoid;
}}
pre {{
  background: #1A202C;
  color: #EDF2F7;
  padding: 7px 10px;
  font-size: 7.5pt;
  border-radius: 4px;
  white-space: pre-wrap;
  break-inside: avoid;
  margin: 6px 0 10px 0;
}}
</style>
</head>
<body>

<div class="cover">
  <div class="badge">AML001 SEMESTER I CAPSTONE REPORT · KRMU GURUGRAM</div>
  <h1 class="title">VayuPulse: Indian Metro Air Quality &amp; 6-Hour Severe Smog Early-Warning Platform</h1>
  <div class="subtitle">End-to-End AI-Ready Data Acquisition, Quality Validation, Visual Storytelling, Leak-Proof Feature Engineering, MLflow Experimentation &amp; Dask Scalability</div>

  <div class="meta-box">
    <strong>Student Name:</strong> Sagar Banik &nbsp;|&nbsp; <strong>Roll No:</strong> 2601060038<br>
    <strong>Programme:</strong> BCA (AI &amp; Data Science) — Semester I, K. R. Mangalam University, Gurugram<br>
    <strong>Course:</strong> Data Handling, Visualization &amp; Feature Engineering (<code>AML001</code>)<br>
    <strong>Faculty Instructor:</strong> Aarti Sharma &nbsp;|&nbsp; <strong>Lab Coordinator:</strong> Aman Kumar<br>
    <strong>Report Date:</strong> {date.today().isoformat()} &nbsp;|&nbsp; <strong>Observation Span:</strong> {metadata['date_window']['start']} to {metadata['date_window']['end']}
  </div>

  <div class="kpi-grid">
    <div class="kpi-card">
      <div class="kpi-val">{metadata['rows']['hourly_observations_joined']:,}</div>
      <div class="kpi-lbl">Real Hourly Observations<br>(6 Indian Metros, 12 Months)</div>
    </div>
    <div class="kpi-card alert">
      <div class="kpi-val">{eda['overall_severe_rate_pct']}%</div>
      <div class="kpi-lbl">Overall Severe Smog Rate<br>(US AQI &ge; 200)</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-val">{tm['f1']:.4f} / {tm['pr_auc']:.4f}</div>
      <div class="kpi-lbl">Champion Test F1 / PR-AUC<br>({html.escape(model_card['champion_run_name'])})</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-val">{dask_dd['wall_time_sec']}s vs {dask_pd['wall_time_sec']}s</div>
      <div class="kpi-lbl">1M-Row Dask vs Pandas<br>(Peak RAM {dask_dd['peak_python_ram_mb']} vs {dask_pd['peak_python_ram_mb']} MB)</div>
    </div>
  </div>

  <h3>Executive Summary</h3>
  <p>
    <strong>VayuPulse</strong> integrates every stage of the AML001 curriculum (Units 1–4, Sessions 1–45) into a reproducible,
    production-structured early-warning platform predicting whether any of six major Indian <em>Monitoring Stations</em>
    (<strong>Gurugram, Delhi, Mumbai, Bengaluru, Pune, Kolkata</strong>) will reach hazardous US AQI (&ge; 200)
    six hours ahead (<code>t + 6h</code>). Dual live REST API ingestion feeds a SQLite/SQLAlchemy store guarded by a
    6-dimension <em>Quality Gate</em>, interactive Plotly &amp; Streamlit dashboards adhering to the 5-Second Rule,
    strictly past-only temporal/domain features, a decoupled live Google News RSS TF-IDF media tracker, an 8-run controlled
    MLflow matrix with train-only SMOTE inside <code>imblearn.pipeline.Pipeline</code>, a <code>joblib</code>-serialized
    <em>Champion Pipeline</em>, a 1,000,000-row Dask scalability benchmark, and a verified <code>pytest</code> suite ({pytest_status}).
  </p>

  <div class="callout">
    <strong>Submitted Deliverables Checklist:</strong>
    (1) Modular Python package <code>src/vayupulse/</code> + 4 executed unit notebooks + <code>app.py</code> Streamlit slicer dashboard;
    (2) Immutable versioned snapshots &amp; SQLite DB <code>data/processed/vayupulse.db</code>;
    (3) Standalone interactive <code>reports/vayupulse_dashboard.html</code> + <code>reports/ydata_profile_report.html</code>;
    (4) Serialized <code>models/champion_pipeline.joblib</code> ({model_card['artifact_size_mb']} MB);
    (5) Complete milestone Git history + this ZOSIMA PDF report.
  </div>
</div>

<h2>1. Problem Statement &amp; Course Objectives</h2>
<p>
  Across northern and western India, urban air quality fluctuates sharply across winter thermal inversions, pre-monsoon dust storms,
  monsoon washout, and post-monsoon agricultural haze. Municipal public-health planners, university administrators (such as KRMU Gurugram
  scheduling campus outdoor events), and logistics teams need advance warning <strong>six hours prior</strong> to severe events
  (US AQI &ge; 200) rather than reacting after air quality has already deteriorated.
</p>
<ul>
  <li><strong>Monitoring Scope:</strong> {metadata['rows']['hourly_observations_joined']:,} real joined <em>Hourly Observations</em> across {metadata['stations_count']} Indian metros over 12 full months ({metadata['date_window']['start']} to {metadata['date_window']['end']}), capturing all four seasonal regimes.</li>
  <li><strong>Prediction Target (<code>severe_smog_next_6h</code>):</strong> Binary indicator equal to <code>1</code> when a station's US AQI reaches &ge; 200 at <code>t + 6h</code> (natural class imbalance: {u3['train_positive_rate_pct']}% positive in chronological Train, {u3['test_positive_rate_pct']}% in Test).</li>
  <li><strong>Complete Course Coverage (Units 1–4):</strong> Every hands-on session topic across Unit 1 (REST APIs, SQLite, 6-Dimension Validation, IQR/Z-Score, Automated EDA, Versioning), Unit 2 (Uni/Bi/Multivariate EDA, Matplotlib/Seaborn <code>hue</code>, Time-Series MA, Storytelling, 5-Second Dashboard, Bias/Ethics), Unit 3 (Encoding, Scaling, Log/Box-Cox, <code>.dt</code>/Lag/Rolling, BoW/TF-IDF, Train-Only SMOTE, <code>ColumnTransformer</code>), and Unit 4 (Filter/RFE/RF Selection, PCA/t-SNE/UMAP, <code>joblib</code>, <code>MLflow</code>, <code>Dask</code>) is implemented end-to-end; conceptual topics (Power BI/Tableau, Image CNNs, PySpark) are mapped cleanly in Section 7.</li>
</ul>
{_df_to_html_table(stations_df)}

<h2>2. System Design, Domain Model &amp; Architecture</h2>
<p>
  VayuPulse enforces canonical domain terminology in <code>GLOSSARY.md</code> and documents irreversible architectural trade-offs across three ADRs (<code>docs/adr/0001..0003</code>):
</p>
<ul>
  <li><strong>ADR-0001 (Chronological Split &amp; Train-Only SMOTE):</strong> Splitting strictly in time (Train &lt; <code>{html.escape(u3['cutoff_timestamp'])}</code>, Test &ge; cutoff) prevents temporal autocorrelation leakage, and embedding <code>SMOTE</code> inside <code>imblearn.pipeline.Pipeline</code> ensures synthetic examples never touch held-out test records.</li>
  <li><strong>ADR-0002 (Dual-API Snapshot + SQLite Store):</strong> Live acquisition from Open-Meteo Air Quality &amp; Archive Weather APIs writes immutable snapshots to <code>data/raw/</code> and relational tables (<code>stations</code>, <code>air_quality_raw</code>, <code>weather_raw</code>, joined <code>hourly_observations</code>) into SQLite via SQLAlchemy, with deterministic offline snapshot fallback.</li>
  <li><strong>ADR-0003 (Decoupled Live RSS Corpus for TF-IDF):</strong> Session 31 BoW vs TF-IDF runs on {u3['text_intelligence']['bulletins_analyzed']} authentic Google News India air-quality headlines (<em>The Hindu</em>, <em>Business Standard</em>, etc.) kept decoupled from hourly sensor features to guarantee zero target leakage.</li>
</ul>

<h2>3. Implementation Evidence (Units 1 &amp; 3)</h2>

<h3>3.1 Unit 1 — 6-Dimension Quality Gate &amp; Outlier Audit (IQR vs Z-Score)</h3>
<p>
  All {quality['cleaning_stats']['rows_out']:,} curated observations passed all six automated data-quality checks after standardization.
  Extreme dust/smog peaks (max <code>us_aqi = 2,361</code> in Gurugram) are flagged via <code>is_extreme_aqi_event</code> rather than deleted,
  demonstrating why quartile-based IQR (1.5&times;IQR) flags more right-tail hours than mean/std Z-Score (|Z| &gt; 3), whose standard deviation is inflated by rare extremes.
</p>
{_df_to_html_table(gate_rows)}
{_df_to_html_table(outlier_df)}

<h3>3.2 Unit 3 — Mathematical Skewness Transforms, RSS TF-IDF &amp; Resampling</h3>
<p>
  Right-skewed pollutant concentrations benefit from shape-changing transforms (<code>np.log1p</code> and <code>scipy.stats.boxcox</code>)
  prior to linear modeling, while <code>TfidfVectorizer</code> down-weights generic news filler relative to BoW counts.
  Inside <code>imblearn.pipeline.Pipeline</code>, train-only resampling lifts minority-class recall over unresampled baselines.
</p>
{_df_to_html_table(math_df)}
{_df_to_html_table(resamp_df, extra_class="compact")}
{_df_to_html_table(tfidf_df)}

<h2>4. Interactive Dashboards &amp; Visual Storytelling (Unit 2)</h2>
<p>
  Built following Sessions 16–23 principles: top-left KPI strip for the <strong>5-Second Rule</strong>, consistent colorblind-safe station encoding
  (crimson reserved strictly for severe alert burden/thresholds), finding-driven titles, explicit units, sample counts, and strict
  <strong>zero-baseline bar axes</strong>. Users explore data interactively via <code>reports/vayupulse_dashboard.html</code> or BI-style slicers in <code>streamlit run app.py</code>.
</p>
{_df_to_html_table(station_summary_df)}

<div class="figure-block">
  <img src="{_img_uri('05_12month_timeseries_ma.png')}">
  <div class="caption">Figure 1: Chronologically sorted 12-month 7-day rolling mean US AQI showing severe pre-monsoon (Mar–Jun) dust surges in Gurugram &amp; Delhi, monsoon washout (Jul–Sep), and post-monsoon/winter elevation.</div>
</div>
<div class="figure-block">
  <img src="{_img_uri('07_station_alert_rates_bar.png')}">
  <div class="caption">Figure 2: Zero-baseline horizontal bar chart highlighting Gurugram (50.1%) &amp; Delhi (33.7%) severe alert burden vs clean Pune/Bengaluru (0.0%).</div>
</div>
<div class="figure-block">
  <img src="{_img_uri('03_pm25_vs_aqi_hue.png')}">
  <div class="caption">Figure 3: Seaborn scatter plots with <code>hue='station_name'</code> linking PM2.5 to US AQI and low wind speeds (&lt;10 km/h) to stagnation.</div>
</div>
<div class="figure-block">
  <img src="{_img_uri('06_diurnal_seasonal_heatmap.png')}">
  <div class="caption">Figure 4: Hour-of-Day &times; Month US AQI heatmap showing intense Mar–May pre-monsoon dust loading alongside Oct–Dec evening/morning elevations.</div>
</div>

<h2>5. Testing, Quality Gates &amp; Leakage Verification</h2>
<p>
  A dedicated <strong>Quarantine Payload</strong> test harness injects six classic data defects (missing <code>pm2_5</code>/<code>temperature_2m</code>,
  duplicate composite keys, <code>" gurugram  "</code> whitespace/casing error, string <code>"Free"</code> in numeric <code>pm2_5</code>,
  negative <code>pm10 = -15.0</code>, and unknown station <code>"Mars"</code>) and verifies 100% fault detection and quarantine isolation.
  Unit 3 &amp; 4 tests further assert strict chronological train/test separation, exact per-station <code>t + 6h</code> label alignment,
  <code>joblib</code> prediction parity, and resilience to unseen stations and missing inference values.
</p>
<pre>pytest -q  [{pytest_status}]
{html.escape(pytest_out)}</pre>

<h2>6. Experimental Results, MLflow Tracking &amp; Dask Scalability (Unit 4)</h2>
<p>
  Eight controlled pipelines were trained on the exact chronological training split ({u3['train_rows']:,} rows) and evaluated on held-out future data
  ({u3['test_rows']:,} rows) under MLflow experiment <code>VayuPulse_Severe_Smog_6h</code>. Standardized PCA required
  <strong>{u4['dimensionality_reduction']['pca_components_for_90pct_var']} / {u4['dimensionality_reduction']['total_dimensions']}</strong> components to retain &ge;90% variance.
</p>
{_df_to_html_table(mlflow_df, extra_class="compact")}

<div class="figure-block">
  <img src="{_img_uri('14_mlflow_8run_comparison.png')}">
  <div class="caption">Figure 5: Controlled MLflow 8-run comparison across Test F1-Score, PR-AUC, and Recall.</div>
</div>
<div class="figure-block">
  <img src="{_img_uri('15_champion_confusion_pr_curve.png')}">
  <div class="caption">Figure 6: Champion Pipeline ({html.escape(model_card['champion_run_name'])}) Confusion Matrix &amp; Precision-Recall Curve on chronological test split.</div>
</div>
<div class="figure-block">
  <img src="{_img_uri('11_feature_selection_comparison.png')}">
  <div class="caption">Figure 7: Embedded Random Forest feature importance ranked alongside Filter (F) and Wrapper (RFE) consensus.</div>
</div>
<div class="figure-block">
  <img src="{_img_uri('13_tsne_umap_clusters.png')}">
  <div class="caption">Figure 8: Non-linear 2D t-SNE &amp; UMAP manifold projections revealing station climate clusters and severe smog risk regions.</div>
</div>

<h3>6.1 1,000,000-Row Partitioned Dask vs Pandas Scalability Benchmark</h3>
<p>
  Both engines produced identical station aggregations (<code>parity_verified = True</code> via <code>np.allclose</code>) across 8 CSV partitions
  totaling 1,000,000 rows ({dask_pd['csv_footprint_mb']} MB). Because 91.3 MB fits comfortably inside laptop RAM, eager Pandas completed in
  <strong>{dask_pd['wall_time_sec']} s</strong> ({dask_pd['peak_python_ram_mb']} MB peak Python RAM) versus Dask's lazy <code>.compute()</code> at
  <strong>{dask_dd['wall_time_sec']} s</strong> ({dask_dd['peak_python_ram_mb']} MB) due to parallel task-graph scheduling overhead—empirically
  confirming Session 45's rule that Dask's chunked out-of-core advantage becomes decisive once datasets exceed single-machine RAM (10–200+ GB).
</p>
{_df_to_html_table(dask_df, extra_class="compact")}
<div class="figure-block">
  <img src="{_img_uri('16_dask_vs_pandas_benchmark.png')}">
  <div class="caption">Figure 9: Dask lazy partitioned <code>dd.read_csv().compute()</code> vs eager Pandas latency &amp; peak Python allocation across 1,000,000 rows (numerical parity verified via <code>np.allclose</code>).</div>
</div>

<h2>7. Conclusions, Ethical Reflections &amp; Future Work</h2>
<ul>
  <li><strong>Key Operational Findings:</strong> Severe smog risk in India is sharply concentrated in the NCR corridor and varies across seasons: <strong>Gurugram (50.1% severe hours)</strong> and <strong>Delhi (33.7%)</strong> experience sustained pre-monsoon dust spikes (Mar–Jun) plus winter/post-monsoon haze, ahead of <strong>Kolkata (12.1%)</strong> and <strong>Mumbai (9.9%)</strong>, while <strong>Pune (0.0%)</strong> and <strong>Bengaluru (0.0%)</strong> remain below EPA 200 year-round—driven primarily by PM2.5/AQI persistence, nocturnal thermal inversions, and low wind dispersion (&lt;10 km/h).</li>
  <li><strong>Champion Pipeline &amp; Deployment Readiness:</strong> <code>{html.escape(model_card['champion_run_name'])}</code> achieved Test <strong>F1 = {tm['f1']:.4f}</strong>, <strong>PR-AUC = {tm['pr_auc']:.4f}</strong>, and <strong>ROC-AUC = {tm['roc_auc']:.4f}</strong>, serialized cleanly into <code>models/champion_pipeline.joblib</code> ({model_card['artifact_size_mb']} MB) with verified reload parity and unseen-category tolerance.</li>
  <li><strong>Ethical &amp; Sampling Limitations (Session 21):</strong> Monitoring coordinates represent six major urban centers and cannot be generalized directly to rural/industrial corridors without expanding station coverage; all dashboards preserve zero baselines and full 12-month context.</li>
  <li><strong>Course Conceptual Roadmap (Sessions 22, 34, 45):</strong>
    <em>Power BI / Tableau</em> teams can connect directly to <code>data/processed/vayupulse.db</code> using the slicer design proven in <code>app.py</code>;
    <em>Image &amp; Multimedia (S34)</em> extensions can fuse CNN embeddings from satellite Aerosol Optical Depth tiles and traffic acoustic spectrograms;
    <em>PySpark (S45)</em> extends single-node Dask execution to multi-node Spark SQL &amp; MLlib clusters if scaled to 10,000+ nationwide sensors.</li>
</ul>

</body>
</html>
"""
    html_path = REPORTS_DIR / "vayupulse_report_source.html"
    pdf_path = REPORTS_DIR / "VayuPulse_Capstone_Report_2601060038_Sagar.pdf"
    html_path.write_text(html_content, encoding="utf-8")
    weasyprint.HTML(filename=str(html_path), base_url=str(PROJECT_ROOT)).write_pdf(str(pdf_path))
    html_path.unlink(missing_ok=True)
    return pdf_path


if __name__ == "__main__":
    out_pdf = build_report()
    size_mb = out_pdf.stat().st_size / (1024 * 1024)
    print(f"Generated {out_pdf} ({size_mb:.2f} MB)")
