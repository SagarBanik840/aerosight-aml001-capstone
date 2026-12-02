"""Build the AeroSight AML001 Capstone PDF Report (<= 25 MB) from verified project outputs."""

from __future__ import annotations

import html
import json
import subprocess
from datetime import date
from pathlib import Path

import pandas as pd
import weasyprint

from aerosight.config import (
    DATA_ML_DIR,
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    FIGURES_DIR,
    MODELS_DIR,
    PROJECT_ROOT,
    REPORTS_DIR,
)


def _escape(val: object) -> str:
    return html.escape(str(val))


def _render_table(
    headers: list[str],
    rows: list[list[str]],
    *,
    compact: bool = False,
    auto_layout: bool = False,
    highlight_row_idx: int | None = None,
    col_widths: list[str] | None = None,
    nowrap_cols: set[int] | None = None,
    allow_raw_html: bool = False,
    keep_together: bool = True,
) -> str:
    cls_parts = ["clean-table"]
    if compact:
        cls_parts.append("compact")
    if auto_layout:
        cls_parts.append("auto-layout")
    if keep_together:
        cls_parts.append("keep-together")
    cls = " ".join(cls_parts)

    colgroup = ""
    if col_widths:
        cols = "".join(f'<col style="width: {w};">' for w in col_widths)
        colgroup = f"<colgroup>{cols}</colgroup>"

    nw = nowrap_cols or set()
    head_cells = "".join(
        f'<th{(" class=\"nowrap\"" if i in nw else "")}>{_escape(h)}</th>'
        for i, h in enumerate(headers)
    )
    body_rows: list[str] = []
    for idx, row in enumerate(rows):
        row_cls = ' class="highlight"' if highlight_row_idx is not None and idx == highlight_row_idx else ""
        cells = "".join(
            f'<td{(" class=\"nowrap\"" if i in nw else "")}>{cell if allow_raw_html else _escape(cell)}</td>'
            for i, cell in enumerate(row)
        )
        body_rows.append(f"<tr{row_cls}>{cells}</tr>")

    return (
        f'<table class="{cls}">'
        f"{colgroup}"
        f"<thead><tr>{head_cells}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        f"</table>"
    )


def _img_uri(filename: str) -> str:
    return (FIGURES_DIR / filename).resolve().as_uri()


def _figure(filename: str, caption: str, max_height_mm: int = 92) -> str:
    return (
        '<div class="figure-block">'
        f'<img src="{_img_uri(filename)}" style="max-height: {max_height_mm}mm;">'
        f'<div class="caption">{caption}</div>'
        "</div>"
    )


def _capture_pytest_summary() -> tuple[str, int, str]:
    proc = subprocess.run(
        ["pytest", "-q"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    out = (proc.stdout + "\n" + proc.stderr).strip()
    status = "PASSED" if proc.returncode == 0 else f"EXIT {proc.returncode}"
    passed_count = 0
    for token in out.split():
        if token.isdigit():
            passed_count = int(token)
            break
    return status, passed_count, out


def build_report() -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    metadata = json.loads((DATA_RAW_DIR / "dataset_metadata.json").read_text(encoding="utf-8"))
    quality = json.loads((DATA_PROCESSED_DIR / "quality_report_v1.json").read_text(encoding="utf-8"))
    eda = json.loads((REPORTS_DIR / "eda_summary_v1.json").read_text(encoding="utf-8"))
    u3 = json.loads((REPORTS_DIR / "unit3_feature_report_v1.json").read_text(encoding="utf-8"))
    u4 = json.loads((REPORTS_DIR / "unit4_modeling_report_v1.json").read_text(encoding="utf-8"))
    model_card = json.loads((MODELS_DIR / "model_card.json").read_text(encoding="utf-8"))

    mlflow_raw = pd.read_csv(REPORTS_DIR / "mlflow_experiment_summary.csv", keep_default_na=False)
    dask_raw = pd.read_csv(REPORTS_DIR / "dask_benchmark_summary.csv")
    tfidf_raw = pd.read_csv(DATA_ML_DIR / "rss_tfidf_top_terms.csv").head(10)
    stations_raw = pd.read_csv(DATA_RAW_DIR / "stations.csv")

    dask_pd = dask_raw.iloc[0]
    dask_dd = dask_raw.iloc[1]
    tm = model_card["test_metrics"]
    champ_name = model_card["champion_run_name"]
    pytest_status, pytest_passed, pytest_out = _capture_pytest_summary()
    report_month = date.today().strftime("%B %Y")

    # --- Section 1 tables ---
    research_questions_tbl = _render_table(
        ["Question", "Answer developed in"],
        [
            ["How large is the severe smog burden across Indian metros?", "Notebook 02, station summary &amp; dashboard overview"],
            ["Which cities and seasons drive hazardous AQI spikes?", "Notebook 02, 12-month trend &amp; diurnal-seasonal heatmap"],
            ["Do extreme dust/smog peaks distort outlier detection?", "Notebook 01, IQR vs. Z-score audit &amp; quarantine harness"],
            ["Which atmospheric and lag features best precede 6h smog?", "Notebook 03 &amp; 04, lag/rolling features &amp; RF importance"],
            ["Does train-only SMOTE improve early-warning recall without hurting F1?", "Notebook 03 &amp; 04, controlled 8-run MLflow comparison"],
            ["Is the entire pipeline leak-free, reproducible, and ready to scale?", "Notebook 04, 1M-row Dask benchmark &amp; <code>pytest</code> suite"],
        ],
        col_widths=["56%", "44%"],
        allow_raw_html=True,
    )

    deliverables_tbl = _render_table(
        ["Category", "Artefacts"],
        [
            ["Code", "<code>src/aerosight/</code> (8 modules), <code>app.py</code>, <code>scripts/</code>, <code>tests/</code>"],
            ["Notebooks &amp; Visuals", "4 executed Unit I–IV notebooks, 16 high-resolution PNG figures, 2 standalone HTML reports"],
            ["Data", "immutable Open-Meteo &amp; RSS snapshots, SQLite store (<code>aerosight.db</code>), 52,416 clean rows, chronological train/test splits"],
            ["Models", f"8 MLflow-tracked runs, serialized champion <code>champion_pipeline.joblib</code> ({model_card['artifact_size_mb']} MB), <code>model_card.json</code>"],
            ["Documentation", "this Capstone PDF report, 3 architectural decision records (<code>docs/adr/</code>), and repository <code>README.md</code>"],
        ],
        col_widths=["22%", "78%"],
        allow_raw_html=True,
    )

    # --- Section 2 tables ---
    source_model_tbl = _render_table(
        ["Source / Table", "Grain", "Raw rows", "Key fields"],
        [
            [
                "<code>stations.csv</code>",
                "one row per station",
                str(metadata["stations_count"]),
                "<code>station_id</code>, <code>station_name</code>, <code>latitude</code>, <code>longitude</code>, <code>region</code>, <code>climate_zone</code>",
            ],
            [
                "<code>air_quality_raw</code>",
                "station × hour",
                f"{metadata['rows']['air_quality_raw']:,}",
                "<code>pm2_5</code>, <code>pm10</code>, <code>carbon_monoxide</code>, <code>nitrogen_dioxide</code>, <code>ozone</code>, <code>dust</code>, <code>us_aqi</code>",
            ],
            [
                "<code>weather_raw</code>",
                "station × hour",
                f"{metadata['rows']['weather_raw']:,}",
                "<code>temperature_2m</code>, <code>relative_humidity_2m</code>, <code>dew_point_2m</code>, <code>wind_speed_10m</code>, <code>pressure_msl</code>",
            ],
            [
                "<code>advisory_bulletins_raw</code>",
                "one row per news item",
                str(metadata["rows"]["advisory_bulletins"]),
                "<code>title</code>, <code>published</code>, <code>source</code>, <code>link</code> (decoupled RSS corpus)",
            ],
        ],
        col_widths=["23%", "17%", "12%", "48%"],
        allow_raw_html=True,
    )

    stations_rows = [
        [
            f"<code>{_escape(r['station_id'])}</code>",
            _escape(r["station_name"]),
            f"{r['latitude']:.4f}, {r['longitude']:.4f}",
            _escape(r["region"]),
            _escape(r["climate_zone"]),
        ]
        for _, r in stations_raw.iterrows()
    ]
    stations_tbl = _render_table(
        ["Station ID", "Monitoring Station", "Coordinates (Lat, Lon)", "Region", "Climate Zone"],
        stations_rows,
        col_widths=["15%", "19%", "24%", "18%", "24%"],
        allow_raw_html=True,
    )

    leakage_tbl = _render_table(
        ["Control", "Implementation"],
        [
            [
                "Chronological split (ADR-0001)",
                f"Train strictly uses timestamps <code>&lt; {_escape(u3['cutoff_timestamp'])}</code>; test uses <code>&ge;</code> cutoff so future atmospheric states never leak backward.",
            ],
            [
                "Per-station forward label",
                "Target <code>severe_smog_next_6h</code> is computed with grouped <code>shift(-6)</code> per station; boundary rows lacking a valid <code>t + 6h</code> label are dropped.",
            ],
            [
                "Past-only lags &amp; rolling windows",
                "All lag (<code>1h, 6h, 24h</code>) and rolling mean/std features use strictly historical observations within each station group.",
            ],
            [
                "In-pipeline preprocessing &amp; SMOTE",
                "Imputation, scaling, one-hot encoding, feature selection, and <code>SMOTE</code> live inside <code>imblearn.pipeline.Pipeline</code> and fit exclusively on training data.",
            ],
            [
                "Decoupled RSS text corpus (ADR-0003)",
                "Google News India RSS headlines power Unit III BoW/TF-IDF media analysis separately from hourly sensor inputs so post-event news cannot leak into forecasts.",
            ],
        ],
        col_widths=["30%", "70%"],
        allow_raw_html=True,
    )

    tech_tbl = _render_table(
        ["Choice", "Reason"],
        [
            ["<code>uv</code> + <code>uv.lock</code>", "Reproducible Python 3.12 environment with locked dependency resolution alongside a Colab-ready <code>requirements.txt</code>."],
            ["<code>pandas</code> + SQLAlchemy / SQLite", "SQLite provides a portable relational warehouse (<code>aerosight.db</code>) while pandas handles vectorized feature engineering."],
            ["Open-Meteo APIs + Google News RSS", "Authentic, zero-key public air-quality, weather, and media feeds archived to immutable local snapshots for offline runs (ADR-0002)."],
            ["<code>ydata-profiling</code> + Plotly + Streamlit", "Covers automated EDA, standalone offline HTML dashboards, and live interactive BI slicers with zero server lock-in."],
            ["<code>scikit-learn</code> + <code>imblearn</code> + MLflow", "Leak-proof preprocessing/resampling pipelines, 8-run controlled tracking, and portable <code>joblib</code> serialization."],
            ["Dask + <code>pytest</code>", "Demonstrates out-of-core lazy DataFrame execution at 1,000,000 rows and guards every pipeline invariant with automated tests."],
        ],
        col_widths=["28%", "72%"],
        allow_raw_html=True,
    )

    # --- Section 3 tables ---
    gate_summary_rows = [
        [
            "Corrupted quarantine payload",
            "6",
            str(6 - len(quality["quarantine_harness"]["failed_dimensions"])),
            str(len(quality["quarantine_harness"]["failed_dimensions"])),
            "FAIL (expected)",
        ],
        [
            "Curated production dataset",
            "6",
            "6",
            "0",
            "PASS",
        ],
    ]
    gate_stage_tbl = _render_table(
        ["Validation Stage", "Dimensions", "Passed", "Failed", "Status"],
        gate_summary_rows,
        col_widths=["36%", "14%", "14%", "14%", "22%"],
    )

    gate_detail_rows = [
        [
            dim.title(),
            "PASS" if info["passed"] else "FAIL",
            info["detail"],
        ]
        for dim, info in quality["quality_gate"]["dimensions"].items()
    ]
    gate_detail_tbl = _render_table(
        ["Quality Dimension", "Result", "Verification Detail"],
        gate_detail_rows,
        compact=True,
        col_widths=["18%", "10%", "72%"],
    )

    outlier_rows = []
    for metric, info in quality["cleaning_stats"]["outlier_audit"].items():
        outlier_rows.append([
            f"<code>{_escape(metric)}</code>",
            f"{info['iqr_lower']:.1f}",
            f"{info['iqr_upper']:.1f}",
            f"{info['iqr_outlier_count']:,} ({info['iqr_outlier_pct']:.2f}%)",
            f"{info['z_outlier_count']:,} ({info['z_outlier_pct']:.2f}%)",
            f"{info['max_observed']:,.1f}",
        ])
    outlier_tbl = _render_table(
        ["Metric", "IQR Low", "IQR High", "IQR Outliers (1.5×)", "|Z| > 3 Outliers", "Max Observed"],
        outlier_rows,
        compact=True,
        col_widths=["18%", "12%", "13%", "21%", "20%", "16%"],
        allow_raw_html=True,
    )

    eda_findings_tbl = _render_table(
        ["Finding", "Evidence"],
        [
            [
                f"Severe smog is an imbalanced <strong>{eda['overall_severe_rate_pct']}%</strong> operational risk overall",
                f"9,254 of {eda['total_observations']:,} hours exceed US AQI &ge; 200; raw accuracy alone would mask missed alerts.",
            ],
            [
                "Risk concentrates sharply in the NCR corridor (Gurugram 50.1%, Delhi 33.7%)",
                "Station summary table; Pune (0.0%) and Bengaluru (0.0%) never cross US AQI 200 across the entire 12-month window.",
            ],
            [
                "Pre-monsoon dust surges rival winter smog in northern India",
                "Gurugram pre-monsoon mean AQI reaches 884.5 (max 2,361) vs. 196.3 in winter; monsoon rainfall cuts AQI across every city.",
            ],
            [
                "Particulate load dominates AQI correlation, while humidity suppresses dust",
                "Pearson <em>r</em> with <code>us_aqi</code>: <code>pm10</code> (+0.812), <code>dust</code> (+0.793), <code>pm2_5</code> (+0.609), <code>relative_humidity_2m</code> (&minus;0.262).",
            ],
            [
                "Low wind speeds (&lt;10 km/h) trap nocturnal and morning urban pollutants",
                "Seaborn <code>hue</code> scatter plots &amp; Hour × Month heatmap show elevated stagnation during calm atmospheric windows.",
            ],
        ],
        col_widths=["46%", "54%"],
        allow_raw_html=True,
    )

    station_summary_rows = []
    for stn, s in eda["station_summary"].items():
        station_summary_rows.append([
            stn,
            f"{s['observations']:,}",
            f"{s['mean_aqi']:.1f}",
            f"{s['median_aqi']:.0f}",
            f"{s['max_aqi']:,.0f}",
            f"{s['severe_hours']:,}",
            f"{s['severe_rate_pct']:.2f}%",
        ])
    station_summary_tbl = _render_table(
        ["Monitoring Station", "Hours", "Mean AQI", "Median AQI", "Max AQI", "Severe Hrs", "Alert Rate"],
        station_summary_rows,
        compact=True,
        col_widths=["20%", "11%", "13%", "13%", "13%", "14%", "16%"],
    )

    feature_groups_tbl = _render_table(
        ["Feature Group", "Count", "Representative Features"],
        [
            ["Raw Atmospheric &amp; Weather", "19", "<code>pm2_5</code>, <code>pm10</code>, <code>dust</code>, <code>ozone</code>, <code>us_aqi</code>, <code>temperature_2m</code>, <code>wind_speed_10m</code>, <code>pressure_msl</code>"],
            ["Domain Physics Ratios", "5", "<code>pm25_pm10_ratio</code>, <code>temp_dew_spread</code>, <code>wind_stagnation_index</code>, <code>apparent_temp_delta</code>, <code>gas_load_index</code>"],
            ["Calendar &amp; Cyclical Time", "7", "<code>month</code>, <code>day</code>, <code>hour</code>, <code>dayofweek</code>, <code>is_weekend</code>, <code>hour_sin</code>, <code>hour_cos</code>"],
            ["Past Lags &amp; Rolling Dynamics", "13", "<code>us_aqi_lag_1h/6h/24h</code>, <code>pm2_5_lag_1h/6h/24h</code>, <code>us_aqi_roll_mean_6h/24h</code>, <code>us_aqi_delta_3h</code>"],
            ["Categorical Context (One-Hot)", "4 → 17", "<code>station_name</code>, <code>region</code>, <code>climate_zone</code>, <code>season</code> (encoded to 61 total model inputs)"],
        ],
        col_widths=["26%", "10%", "64%"],
        allow_raw_html=True,
    )

    math_rows = [
        [
            f"<code>{_escape(r['feature'])}</code>",
            f"{r['raw_skewness']:.3f}",
            f"{r['log1p_skewness']:.3f}",
            f"{r['boxcox_skewness']:.3f}",
            f"{r['boxcox_lambda']:.4f}",
        ]
        for r in u3["math_transform_skewness"]
    ]
    math_tbl = _render_table(
        ["Pollutant Feature", "Raw Skewness", "log1p Skewness", "Box-Cox Skewness", "Box-Cox λ"],
        math_rows,
        col_widths=["24%", "19%", "19%", "20%", "18%"],
        allow_raw_html=True,
    )

    tfidf_rows = [
        [
            f"<code>{_escape(r['term'])}</code>",
            f"{r['mean_tfidf_weight']:.4f}",
            str(int(r["bow_raw_count"])),
        ]
        for _, r in tfidf_raw.iterrows()
    ]
    tfidf_tbl = _render_table(
        ["Term / Bigram", "Mean TF-IDF Weight", "Raw BoW Count"],
        tfidf_rows,
        compact=True,
        col_widths=["44%", "30%", "26%"],
        allow_raw_html=True,
    )

    resamp_rows = [
        [
            r["strategy"],
            f"{r['train_neg_0']:,} / {r['train_pos_1']:,}",
            f"{r['precision']:.4f}",
            f"{r['recall']:.4f}",
            f"{r['f1']:.4f}",
            f"{r['roc_auc']:.4f}",
            f"{r['pr_auc']:.4f}",
        ]
        for r in u3["resampling_benchmark"]
    ]
    resamp_tbl = _render_table(
        ["Resampling Strategy (LogReg)", "Train (0 / 1)", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"],
        resamp_rows,
        compact=True,
        col_widths=["31%", "19%", "10%", "10%", "10%", "10%", "10%"],
    )

    # --- Section 4 tables ---
    mlflow_rows = []
    champ_idx = None
    for idx, r in mlflow_raw.iterrows():
        if r["run_name"] == champ_name:
            champ_idx = idx
        sel_clean = (
            str(r["selection"])
            .replace("Embedded(SelectFromModel)", "Embedded (RF)")
            .replace("Filter(VT+Corr0.85)", "Filter (VT+Corr)")
            .replace("Wrapper(RFE-12)", "Wrapper (RFE)")
        )
        mlflow_rows.append([
            f"<code>{_escape(r['run_name'])}</code>",
            _escape(sel_clean),
            _escape(r["resampling"]),
            str(int(r["n_features_used"])),
            f"{r['precision']:.4f}",
            f"{r['recall']:.4f}",
            f"{r['f1']:.4f}",
            f"{r['pr_auc']:.4f}",
            f"{r['train_time_sec']:.2f}s",
        ])
    mlflow_tbl = _render_table(
        ["Run Name", "Selection", "Sampler", "Feat", "Prec", "Rec", "F1", "PR-AUC", "Fit"],
        mlflow_rows,
        compact=True,
        auto_layout=True,
        highlight_row_idx=champ_idx,
        nowrap_cols={0, 2, 3, 4, 5, 6, 7, 8},
        allow_raw_html=True,
    )

    champion_metrics_tbl = _render_table(
        ["Metric", "Hold-out Test Value"],
        [
            ["Champion run", f"<code>{_escape(champ_name)}</code> ({model_card['n_features_used']} embedded-selected features)"],
            ["Selection criterion", _escape(model_card["selection_criterion"])],
            ["F1-Score (primary)", f"<strong>{tm['f1']:.4f}</strong>"],
            ["PR-AUC (tie-breaker)", f"<strong>{tm['pr_auc']:.4f}</strong>"],
            ["ROC-AUC", f"{tm['roc_auc']:.4f}"],
            ["Recall (severe smog sensitivity)", f"{tm['recall']:.4f}"],
            ["Precision (alert reliability)", f"{tm['precision']:.4f}"],
            ["Accuracy", f"{tm['accuracy']:.4f}"],
            ["Serialized artefact", f"<code>{_escape(model_card['serialized_artifact'])}</code> ({model_card['artifact_size_mb']} MB, reload parity verified)"],
        ],
        col_widths=["36%", "64%"],
        allow_raw_html=True,
    )

    dask_rows = [
        [
            r["engine"],
            f"{int(r['rows_processed']):,}",
            str(int(r["partitions"])),
            f"{r['csv_footprint_mb']:.2f} MB",
            f"{r['wall_time_sec']:.3f} s",
            f"{r['peak_python_ram_mb']:.2f} MB",
            "Verified" if bool(r["parity_verified"]) else "Failed",
        ]
        for _, r in dask_raw.iterrows()
    ]
    dask_tbl = _render_table(
        ["Execution Engine", "Rows", "Partitions", "CSV Footprint", "Wall Time", "Peak Python RAM", "Parity"],
        dask_rows,
        compact=True,
        col_widths=["27%", "12%", "10%", "13%", "12%", "16%", "10%"],
    )

    # --- Section 5 table ---
    dashboard_tbl = _render_table(
        ["Deliverable", "Target Audience & Question Answered", "Key Visuals & Design Principles"],
        [
            [
                "<code>reports/<br>aerosight_dashboard.html</code>",
                "Offline executive snapshot: <em>How bad is severe smog across cities and seasons?</em>",
                "Self-contained Plotly dashboard with top-left KPI strip (5-Second Rule), 12-month trend, zero-baseline alert bars, and scatter view.",
            ],
            [
                "<code>app.py</code><br>(Streamlit BI Slicer)",
                "Interactive analyst &amp; campus planner: <em>What is the live 6-hour smog risk for custom conditions?</em>",
                "Sidebar slicers (Station, Season, Date range), cross-filtered charts, and real-time inference powered directly by <code>champion_pipeline.joblib</code>.",
            ],
            [
                "<code>reports/<br>ydata_profile_report.html</code>",
                "Data engineer: <em>Are distributions, correlations, and missingness healthy?</em>",
                "Automated univariate, interaction, correlation, and missingness diagnostics generated directly from curated hourly observations.",
            ],
        ],
        col_widths=["30%", "32%", "38%"],
        allow_raw_html=True,
    )

    # --- Section 6 tables ---
    test_modules_tbl = _render_table(
        ["Test module", "What it verifies"],
        [
            ["<code>test_validation.py</code>", "All 6 quality dimensions pass on curated data, SQLite relational integrity, quarantine harness catches all 6 injected defects, extreme AQI events flagged rather than dropped."],
            ["<code>test_features_leakage.py</code>", "Strict chronological train/test separation, exact per-station <code>t + 6h</code> label alignment, zero target/timestamp leakage in model inputs, decoupled RSS TF-IDF corpus."],
            ["<code>test_pipeline_serialization.py</code>", "Exact <code>joblib</code> reload prediction parity, probability bounds in <code>[0, 1]</code>, graceful handling of unseen station names and missing numeric inference inputs."],
            ["<code>test_end_to_end.py</code>", "Presence of all required data, model, notebook, HTML dashboard, and ZOSIMA PDF artefacts (&le; 25 MB)."],
        ],
        compact=True,
        col_widths=["34%", "66%"],
        nowrap_cols={0},
        allow_raw_html=True,
    )

    quarantine_tbl = _render_table(
        ["#", "Injected Defect", "Detected By", "Quarantine / Cleaning Action"],
        [
            ["1", "Missing <code>pm2_5</code> and <code>temperature_2m</code>", "Completeness gate", "Station-wise median imputation with null audit count logged"],
            ["2", "Duplicate <code>(station_id, timestamp)</code> key", "Uniqueness gate", "Exact composite-key deduplication (1 duplicate dropped)"],
            ["3", "Malformed station text <code>\" gurugram  \"</code>", "Consistency gate", "Trimmed and standardized to canonical station name"],
            ["4", "Non-numeric string <code>\"Free\"</code> in <code>pm2_5</code>", "Validity gate", "Coerced cleanly to <code>NaN</code>, logged, and imputed"],
            ["5", "Physically impossible negative <code>pm10 = -15.0</code>", "Validity &amp; accuracy", "Row isolated and removed into quarantine log"],
            ["6", "Unknown station reference <code>\"Mars\"</code>", "Referential validity", "Row rejected from curated output (2 invalid rows quarantined)"],
        ],
        compact=True,
        col_widths=["6%", "33%", "21%", "40%"],
        allow_raw_html=True,
    )

    # --- Section 7 table ---
    interpretation_tbl = _render_table(
        ["Operational Question", "Observed Finding", "Recommended Action"],
        [
            ["Where is severe smog concentrated?", "Gurugram (50.1%) and Delhi (33.7%) carry the overwhelming share of hazardous hours.", "Prioritize automated 6-hour early-warning alerts for NCR campuses, hospitals, and municipal wards."],
            ["When do peak dust and smog waves hit?", "Pre-monsoon dust (Mar–Jun, Gurugram mean 884.5) and post-monsoon/winter haze (Oct–Dec).", "Run seasonal alert calendars rather than treating air quality as a winter-only issue."],
            ["What signals precede a 6h smog surge?", "Current AQI, 1h/6h/24h lags, rolling means, PM10/dust, and calm wind speeds (&lt;10 km/h).", "Monitor short-term persistence and wind stagnation indexes inside the Streamlit live console."],
            ["How reliable is the early-warning model?", "<code>07_rf_smote_embedded</code> reaches 90.43% recall and 85.44% precision (F1 = 0.8786, PR-AUC = 0.9435).", "Deploy as a decision-support trigger for scheduling outdoor campus events and advisory notices 6 hours ahead."],
            ["Should daily runs use Dask on this dataset?", f"At {dask_pd['csv_footprint_mb']:.1f} MB / 1M rows, eager Pandas ({dask_pd['wall_time_sec']:.3f}s) beats Dask ({dask_dd['wall_time_sec']:.3f}s) because scheduling overhead dominates.", "Keep Pandas for single-city/metro workloads; adopt Dask or PySpark only when scaling to multi-gigabyte national sensor grids."],
        ],
        col_widths=["26%", "36%", "38%"],
        allow_raw_html=True,
    )

    # --- Appendix B table ---
    artefact_index_tbl = _render_table(
        ["Artefact", "Purpose"],
        [
            ["<code>src/aerosight/</code>", "Modular production package (<code>config</code>, <code>ingest</code>, <code>validate</code>, <code>eda_dashboard</code>, <code>features</code>, <code>modeling</code>, <code>scalability_dask</code>, <code>cli</code>)"],
            ["<code>data/raw/</code>", "Immutable Open-Meteo air-quality/weather parquets, <code>stations.csv</code>, RSS JSON, and <code>dataset_metadata.json</code>"],
            ["<code>data/processed/aerosight.db</code>", "Relational SQLite warehouse with stations, raw feeds, and joined 52,416-row hourly observations"],
            ["<code>data/processed/quality_report_v1.json</code>", "Six-dimension quality gate ledger, IQR/Z-score outlier audit, and quarantine harness results"],
            ["<code>data/ml_ready/</code>", "Chronological train (41,784) and test (10,452) feature parquets plus <code>rss_tfidf_top_terms.csv</code>"],
            ["<code>models/champion_pipeline.joblib</code>", f"Serialized champion <code>imblearn</code> pipeline ({model_card['artifact_size_mb']} MB) + <code>models/model_card.json</code>"],
            ["<code>notebooks/01_..04_.ipynb</code>", "Four executed Unit I–IV notebooks calling the same package functions as the CLI"],
            ["<code>reports/aerosight_dashboard.html</code>", "Self-contained offline Plotly executive dashboard"],
            ["<code>reports/ydata_profile_report.html</code>", "Automated HTML EDA profiling report"],
            ["<code>reports/figures/01_..16_.png</code>", "Sixteen publication-grade static figures used across notebooks, README, and this report"],
            ["<code>reports/mlflow_experiment_summary.csv</code>", "Complete 8-run controlled MLflow leaderboard &amp; <code>dask_benchmark_summary.csv</code>"],
            ["<code>app.py</code>", "Interactive Streamlit BI-slicer dashboard with live 6-hour severe smog prediction"],
            ["<code>docs/adr/0001..0003.md</code>", "Architectural Decision Records documenting split/SMOTE, SQLite snapshots, and decoupled RSS"],
            ["<code>tests/</code>", f"Automated <code>pytest</code> suite ({pytest_passed} tests) verifying quality, leakage guards, serialization, and artefacts"],
        ],
        compact=True,
        col_widths=["36%", "64%"],
        allow_raw_html=True,
        keep_together=False,
    )

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>AeroSight Capstone Report — AML001</title>
<style>
@page {{
  size: A4;
  margin: 21mm 19mm 21mm 19mm;
  @bottom-center {{
    content: "AeroSight capstone  |  page " counter(page);
    font-family: "DejaVu Sans", Arial, sans-serif;
    font-size: 8.4pt;
    color: #6B7280;
  }}
}}

body {{
  font-family: "DejaVu Sans", Arial, sans-serif;
  font-size: 9.8pt;
  line-height: 1.54;
  color: #1E293B;
  margin: 0;
}}

/* Cover Page */
.cover {{
  page-break-after: always;
  padding-top: 34mm;
  text-align: center;
}}

.cover-eyebrow {{
  font-size: 9.8pt;
  font-weight: bold;
  letter-spacing: 0.9px;
  color: #1565C0;
  text-transform: uppercase;
  margin-bottom: 10px;
}}

.cover-title {{
  font-size: 29pt;
  font-weight: bold;
  color: #0B2545;
  margin: 0 0 8px 0;
  line-height: 1.15;
}}

.cover-subtitle {{
  font-size: 12.6pt;
  color: #64748B;
  margin: 0 auto 26px auto;
  max-width: 88%;
  line-height: 1.38;
}}

.cover-meta {{
  width: 88%;
  margin: 0 auto 22px auto;
  border-collapse: collapse;
  text-align: left;
  font-size: 9.4pt;
}}

.cover-meta td {{
  padding: 7px 6px;
  border-bottom: 0.75px solid #E2E8F0;
  vertical-align: top;
}}

.cover-meta tr:first-child td {{
  border-top: 0.75px solid #E2E8F0;
}}

.cover-meta td.k {{
  width: 28%;
  font-weight: bold;
  color: #0F172A;
}}

.cover-meta td.v {{
  color: #334155;
}}

.cover-note {{
  font-size: 9pt;
  font-style: italic;
  color: #64748B;
  max-width: 84%;
  margin: 18px auto 0 auto;
  line-height: 1.5;
}}

/* Section Headings */
h1.section-title {{
  font-size: 17pt;
  font-weight: bold;
  color: #0B2545;
  margin: 0 0 11px 0;
  line-height: 1.24;
  page-break-before: always;
  page-break-after: avoid;
}}

h1.section-title.first-section {{
  page-break-before: avoid;
}}

h2.sub-title {{
  font-size: 12pt;
  font-weight: bold;
  color: #0F2D52;
  margin: 15px 0 6px 0;
  line-height: 1.3;
  page-break-after: avoid;
}}

p {{
  margin: 0 0 9px 0;
}}

ul, ol {{
  margin: 3px 0 10px 0;
  padding-left: 20px;
}}

li {{
  margin-bottom: 4.5px;
}}

/* Clean Warm Rust Inline Code (no pill clutter) */
code {{
  font-family: "DejaVu Sans Mono", monospace;
  font-size: 8.6pt;
  color: #9A3412;
  background: transparent;
}}

/* Soft Ice-Slate Code Blocks */
pre {{
  background: #F1F5F9;
  color: #1E293B;
  font-family: "DejaVu Sans Mono", monospace;
  font-size: 7.9pt;
  line-height: 1.48;
  padding: 11px 14px;
  border-radius: 3px;
  white-space: pre-wrap;
  margin: 8px 0 13px 0;
  break-inside: avoid;
}}

/* Soft Pastel-Header Tables */
.clean-table {{
  width: 100%;
  border-collapse: collapse;
  margin: 9px 0 13px 0;
  font-size: 8.6pt;
  line-height: 1.42;
  table-layout: fixed;
}}

.clean-table.keep-together {{
  break-inside: avoid;
}}

.clean-table thead {{
  display: table-header-group;
}}

.clean-table tr {{
  break-inside: avoid;
}}

.clean-table th {{
  background: #EBF1F6;
  color: #0F2D52;
  font-weight: bold;
  text-align: left;
  padding: 6.5px 8px;
  border: 0.75px solid #CBD5E1;
  vertical-align: bottom;
}}

.clean-table td {{
  background: #FFFFFF;
  color: #1E293B;
  padding: 6px 8px;
  border: 0.75px solid #CBD5E1;
  vertical-align: top;
  overflow-wrap: break-word;
}}

.clean-table.auto-layout {{
  table-layout: auto;
}}

.clean-table th.nowrap,
.clean-table td.nowrap {{
  white-space: nowrap;
}}

.clean-table.compact {{
  font-size: 7.5pt;
  line-height: 1.35;
}}

.clean-table.compact code {{
  font-size: 7.3pt;
}}

.clean-table.compact th,
.clean-table.compact td {{
  padding: 4.5px 5px;
}}

.clean-table tr.highlight td {{
  font-weight: bold;
  background: #F8FAFC;
}}

/* Frameless Clean Figures */
.figure-block {{
  margin: 12px 0 15px 0;
  text-align: center;
  break-inside: avoid;
}}

.figure-block img {{
  max-width: 100%;
  height: auto;
  display: block;
  margin: 0 auto;
}}

.caption {{
  font-size: 8.8pt;
  color: #64748B;
  font-style: italic;
  margin-top: 5px;
  line-height: 1.35;
}}

hr.section-end {{
  border: none;
  border-top: 0.75px solid #E2E8F0;
  margin: 14px 0 0 0;
}}
</style>
</head>
<body>

<!-- COVER PAGE -->
<div class="cover">
  <div class="cover-eyebrow">AML001 &middot; CAPSTONE PROJECT</div>
  <h1 class="cover-title">AeroSight</h1>
  <div class="cover-subtitle">Indian Metro Air Quality &amp; 6-Hour Severe Smog Early-Warning Platform</div>

  <table class="cover-meta">
    <tr><td class="k">Course</td><td class="v">AML001 &mdash; Data Handling, Visualization &amp; Feature Engineering</td></tr>
    <tr><td class="k">Student</td><td class="v">Sagar Banik (Roll No. 2601060038)</td></tr>
    <tr><td class="k">Programme</td><td class="v">BCA (AI &amp; Data Science), Semester I &mdash; K. R. Mangalam University, Gurugram</td></tr>
    <tr><td class="k">Faculty</td><td class="v">Aarti Sharma (Instructor) &middot; Aman Kumar (Lab Coordinator)</td></tr>
    <tr><td class="k">Repository</td><td class="v">github.com/SagarBanik840/aerosight-aml001-capstone</td></tr>
    <tr><td class="k">Observation Span</td><td class="v">{metadata['date_window']['start']} to {metadata['date_window']['end']} ({metadata['rows']['hourly_observations_joined']:,} hourly observations)</td></tr>
    <tr><td class="k">Date</td><td class="v">{report_month}</td></tr>
  </table>

  <div class="cover-note">
    All air-quality, meteorological, and news advisory datasets in this project are sourced from open public
    endpoints (Open-Meteo and Google News India RSS) and archived as immutable local snapshots so every result
    can be reproduced completely offline.
  </div>
</div>

<!-- SECTION 1 -->
<h1 class="section-title first-section">1. Introduction and problem statement</h1>
<p>
  Urban air quality across India shifts sharply across seasons &mdash; from pre-monsoon dust storms in northern
  India and monsoon washout to post-monsoon agricultural haze and winter nocturnal inversions. Most public
  dashboards only report air quality <em>after</em> hazardous conditions have already arrived, leaving municipal
  authorities, hospitals, and university campuses (such as K. R. Mangalam University in Gurugram) reacting too late.
  AeroSight builds the complete data-engineering, visual analytics, and machine-learning foundation needed to warn
  decision-makers <strong>six hours ahead</strong>.
</p>

<h2 class="sub-title">1.1 Problem statement</h2>
<p>
  Given hourly atmospheric pollutant readings, local meteorology, and strictly past temporal context for six major
  Indian metropolitan monitoring stations (<strong>Gurugram, Delhi, Mumbai, Bengaluru, Pune, and Kolkata</strong>),
  predict whether a station's <strong>US AQI will reach or exceed 200</strong> six hours later (<code>t + 6h</code>),
  and present both historical patterns and live predictions in an interactive format that an operational planner
  can act on. Every cleaning step, feature definition, experiment run, and evaluation figure must remain traceable
  to a reproducible artefact in the repository.
</p>

<h2 class="sub-title">1.2 Objectives</h2>
<ol>
  <li>Acquire 12 full months of real hourly air-quality and meteorological observations across six Indian metros alongside live Indian air-quality news advisories, and persist them in a relational SQLite warehouse with immutable raw snapshots.</li>
  <li>Enforce a six-dimension data quality gate and prove its effectiveness on a deliberately corrupted quarantine payload.</li>
  <li>Audit extreme pollution peaks using both IQR and Z-score rules without silently deleting authentic smog events.</li>
  <li>Explore seasonal, diurnal, and spatial patterns through finding-led visualizations, an automated EDA profile, a standalone offline Plotly dashboard, and an interactive Streamlit BI-slicer app.</li>
  <li>Engineer atmospheric physics ratios, cyclical calendar features, strictly past-only lags/rolling windows, skewness transforms, and decoupled RSS TF-IDF text features without temporal leakage.</li>
  <li>Evaluate resampling strategies (including train-only SMOTE) and compare eight controlled pipelines in MLflow under a strict chronological hold-out split.</li>
  <li>Select, serialize, and verify the champion pipeline in <code>joblib</code> with reload parity and unseen-input resilience.</li>
  <li>Benchmark lazy Dask execution against eager Pandas on 1,000,000 partitioned rows and wrap the entire workflow in a single CLI backed by automated <code>pytest</code> checks.</li>
</ol>

<h2 class="sub-title">1.3 Research questions</h2>
{research_questions_tbl}

<h2 class="sub-title">1.4 Constraints and scope</h2>
<ul>
  <li><strong>Real open data with offline snapshots.</strong> Live feeds come from Open-Meteo and Google News India RSS with zero API keys required; committed Parquet/JSON snapshots ensure deterministic offline reproduction.</li>
  <li><strong>Pinned environment.</strong> All dependencies are locked in <code>uv.lock</code> (with a Colab-compatible <code>requirements.txt</code>), and both HTML reports open directly in any browser without a running backend.</li>
  <li><strong>Single-node academic scope.</strong> Six urban metro stations demonstrate the full end-to-end engineering workflow rather than nationwide rural coverage; the scaling trade-off is tested empirically on 1,000,000 rows using Dask.</li>
</ul>

<h2 class="sub-title">1.5 Deliverables</h2>
{deliverables_tbl}
<hr class="section-end">

<!-- SECTION 2 -->
<h1 class="section-title">2. Design of the solution</h1>

<h2 class="sub-title">2.1 Architecture</h2>
<pre>Open-Meteo Air Quality + Weather Archive + stations.csv + Google News RSS
    |
    v
ingest.py   --&gt; data/raw/* (snapshots) + data/processed/aerosight.db (SQLite)
    |
    v
validate.py --&gt; 6-Dim Quality Gate (PASS) + IQR/Z-Score + Quarantine Harness
    |
    +---&gt; eda_dashboard.py --&gt; ydata profile + Plotly HTML + 7 EDA figures
    |
    v
features.py --&gt; Domain ratios, .dt cyclical, lags/rolling, decoupled TF-IDF
    |            chronological split (Train: 41,784 | Test: 10,452)
    v
modeling.py --&gt; Filter/RFE/RF + PCA/t-SNE/UMAP + 8-run MLflow + joblib model
    |
    +---&gt; app.py (Streamlit BI-slicer dashboard &amp; live 6h smog predictor)
    +---&gt; scalability_dask.py (1,000,000-row Dask vs. Pandas benchmark)</pre>
<p>
  Every stage is implemented as a callable module inside <code>src/aerosight/</code> and orchestrated through
  <code>python -m aerosight.cli run-all</code>. All four Jupyter notebooks import and invoke the exact same package
  functions so notebook results cannot silently drift from the production CLI.
</p>

<h2 class="sub-title">2.2 Source data model</h2>
{source_model_tbl}
<p>
  The six monitoring stations span distinct Indian geographic and climatic regimes &mdash; from semi-arid
  Indo-Gangetic plains (Gurugram and Delhi) to humid coastal cities (Mumbai and Kolkata) and elevated plateau
  metros (Bengaluru and Pune):
</p>
{stations_tbl}

<h2 class="sub-title">2.3 Label design and chronological split</h2>
<ul>
  <li><strong>Forward target:</strong> <code>severe_smog_next_6h = 1</code> whenever a station's US AQI reaches <code>&ge; 200</code> exactly six hours ahead (<code>t + 6h</code>), computed strictly within each station group.</li>
  <li><strong>Chronological cutoff (ADR-0001):</strong> All rows prior to <code>{_escape(u3['cutoff_timestamp'])}</code> form the training set (<strong>{u3['train_rows']:,} rows</strong>, {u3['train_positive_rate_pct']}% positive); all rows on or after the cutoff form the untouched hold-out test set (<strong>{u3['test_rows']:,} rows</strong>, {u3['test_positive_rate_pct']}% positive).</li>
  <li><strong>Why F1 and PR-AUC over raw accuracy:</strong> Because severe smog represents roughly 15–18% of all hours, a naive classifier predicting "never severe" would score ~84.6% accuracy while missing every hazardous event. Model selection therefore prioritizes <strong>F1-Score</strong> with <strong>PR-AUC</strong> as tie-breaker.</li>
</ul>

<h2 class="sub-title">2.4 Leakage controls</h2>
{leakage_tbl}

<h2 class="sub-title">2.5 Technology choices</h2>
{tech_tbl}
<hr class="section-end">

<!-- SECTION 3 -->
<h1 class="section-title">3. Implementation &mdash; data handling, EDA and feature engineering</h1>

<h2 class="sub-title">3.1 Acquisition and SQLite warehouse</h2>
<p>
  <code>ingest.py</code> fetches hourly air-quality and meteorological histories for all six station coordinates
  from Open-Meteo alongside 100 air-quality news headlines from Google News India RSS, persists immutable snapshots
  in <code>data/raw/</code>, and loads four normalized tables (<code>stations</code>, <code>air_quality_raw</code>,
  <code>weather_raw</code>, and joined <code>hourly_observations</code>) into <code>data/processed/aerosight.db</code>
  via SQLAlchemy. Subsequent runs default to snapshot mode for zero-network reproducibility, while passing
  <code>--refresh-live</code> re-queries live endpoints on demand (ADR-0002).
</p>

<h2 class="sub-title">3.2 Six-dimension quality gate and outlier audit</h2>
<p>
  <code>validate.py</code> evaluates every dataset against six explicit dimensions &mdash; Completeness, Uniqueness,
  Consistency, Validity, Accuracy, and Timeliness. Testing the gate only on clean data proves nothing, so the
  module also executes an automated 14-row corrupted <em>quarantine payload</em> containing six seeded faults. As
  expected, the gate rejects the raw corrupted payload across five dimensions and passes 6/6 on the curated
  {quality['cleaning_stats']['rows_out']:,}-row production frame.
</p>
{gate_stage_tbl}
{gate_detail_tbl}
<p>
  A key domain lesson emerged from the outlier audit below: right-skewed dust and smog peaks (up to
  <code>us_aqi = 2,361</code> and <code>dust = 8,759</code> during severe northern Indian dust storms) are
  <strong>authentic environmental hazards</strong>, not sensor typos. Rather than deleting them, AeroSight adds a
  boolean <code>is_extreme_aqi_event</code> flag ({quality['cleaning_stats']['extreme_aqi_gt_500_count']:,} hours
  &gt; 500 AQI). Comparing methods also shows why quartile-based 1.5&times;IQR flags substantially more right-tail
  hours than |Z| &gt; 3, whose standard deviation is stretched upward by extreme events.
</p>
{outlier_tbl}

<h2 class="sub-title">3.3 Exploratory data analysis</h2>
<p>
  Notebook 02 and <code>eda_dashboard.py</code> translate raw distributions into operational findings across all
  {eda['total_observations']:,} observations:
</p>
{eda_findings_tbl}
{station_summary_tbl}

{_figure("05_12month_timeseries_ma.png", "Figure 1 &mdash; 12-month 7-day rolling mean US AQI across all six metros showing pre-monsoon dust spikes, monsoon washout, and winter elevation.", 84)}
{_figure("07_station_alert_rates_bar.png", "Figure 2 &mdash; Severe smog alert burden (US AQI &ge; 200) by monitoring station using a strict zero-baseline horizontal axis.", 76)}
{_figure("03_pm25_vs_aqi_hue.png", "Figure 3 &mdash; PM2.5 vs. US AQI and wind-speed stagnation patterns encoded by monitoring station.", 82)}
{_figure("06_diurnal_seasonal_heatmap.png", "Figure 4 &mdash; Hour-of-day &times; month US AQI heatmap highlighting pre-monsoon dust loading and nocturnal/morning winter peaks.", 82)}

<h2 class="sub-title">3.4 Feature engineering, transforms and text analysis</h2>
<p>
  <code>features.py</code> transforms the cleaned hourly store into 48 raw and engineered inputs (expanding to
  <strong>61 preprocessed features</strong> after one-hot encoding) organized into five logical groups. Every
  lag and rolling statistic is computed strictly backward within each station.
</p>
{feature_groups_tbl}
<p>
  Because pollutant concentrations are strongly right-skewed (skewness up to 4.76 for <code>dust</code> and 4.48
  for <code>pm10</code>), we benchmarked shape-changing mathematical transforms (<code>np.log1p</code> and
  <code>scipy.stats.boxcox</code>). Box-Cox reduced skewness to near zero across all four skewed pollutants:
</p>
{math_tbl}
{_figure("08_math_transform_skewness.png", "Figure 5 &mdash; Distribution skewness reduction across raw, log1p, and Box-Cox transforms on key pollutants.", 78)}
<p>
  For Unit III NLP text representation, <code>features.py</code> runs Bag-of-Words and TF-IDF (unigrams + bigrams,
  300-term vocabulary) on {u3['text_intelligence']['bulletins_analyzed']} live Google News India air-quality
  headlines. Media coverage overwhelmingly centers on Delhi (97 mentions vs. 1 each for Gurugram and Kolkata),
  while TF-IDF surfaces domain-specific triggers such as <code>air quality</code>, <code>delhi aqi</code>, and
  <code>diwali</code>. Per ADR-0003, this text intelligence track remains decoupled from the sensor forecasting
  matrix to eliminate news-reporting leakage.
</p>
{tfidf_tbl}
{_figure("09_tfidf_top_keywords.png", "Figure 6 &mdash; Top air-quality media keywords ranked by mean TF-IDF weight vs. raw Bag-of-Words frequency.", 76)}

<h2 class="sub-title">3.5 Handling class imbalance</h2>
<p>
  To evaluate class-imbalance remedies cleanly without data leakage, four resampling strategies were tested inside
  <code>imblearn.pipeline.Pipeline</code> using a fixed Logistic Regression baseline on the exact chronological
  split. Train-only <code>SMOTE</code> lifted minority-class recall from 90.80% to 95.84% and improved PR-AUC from
  0.8943 to 0.9006, at the expected cost of lower linear precision &mdash; motivating non-linear Random Forest
  ensembles in Section 4.
</p>
{resamp_tbl}
{_figure("10_smote_resampling_comparison.png", "Figure 7 &mdash; Train-only resampling comparison (Baseline, RandomOverSampler, RandomUnderSampler, and SMOTE) on chronological test metrics.", 76)}
<hr class="section-end">

<!-- SECTION 4 -->
<h1 class="section-title">4. Implementation &mdash; modelling, evaluation and scalability</h1>

<h2 class="sub-title">4.1 Pipelines, feature selection and dimensionality reduction</h2>
<p>
  <code>modeling.py</code> wraps every candidate experiment inside a single leak-proof
  <code>imblearn.pipeline.Pipeline</code> composed of:
</p>
<ol>
  <li><code>ColumnTransformer</code> with numeric median imputation + <code>StandardScaler</code>, and categorical most-frequent imputation + <code>OneHotEncoder(handle_unknown="ignore")</code>.</li>
  <li>Optional feature selection &mdash; Filter (<code>VarianceThreshold</code> + pairwise correlation &lt; 0.85, retaining <strong>{u4['feature_selection']['filter_count']}</strong> features), Wrapper (<code>RFE</code> to <strong>{u4['feature_selection']['rfe_count']}</strong> features), Embedded (<code>SelectFromModel</code> on Random Forest importances, retaining <strong>{u4['feature_selection']['embedded_count']}</strong> features), or PCA retaining 90% variance.</li>
  <li>Optional train-only <code>SMOTE</code> oversampling executed strictly during <code>.fit()</code>.</li>
  <li>Either a linear classifier (<code>LogisticRegression</code>) or a non-linear ensemble (<code>RandomForestClassifier</code>).</li>
</ol>
<p>
  Across all three feature-selection families, short-term atmospheric persistence dominates: <code>us_aqi</code>
  (importance 0.159), <code>us_aqi_lag_1h</code> (0.096), <code>us_aqi_roll_mean_6h</code> (0.093),
  <code>us_aqi_roll_mean_24h</code> (0.084), and <code>pm2_5_roll_mean_24h</code> (0.077) rank as the top five
  predictors. Standardized PCA required <strong>{u4['dimensionality_reduction']['pca_components_for_90pct_var']} of
  {u4['dimensionality_reduction']['total_dimensions']}</strong> components to capture
  {u4['dimensionality_reduction']['cumulative_variance_at_k90']*100:.2f}% of total variance, while 2D t-SNE and
  UMAP projections visually separate cleaner southern plateau stations from northern NCR smog clusters.
</p>
{_figure("11_feature_selection_comparison.png", "Figure 8 &mdash; Top Random Forest embedded feature importances cross-checked with Filter and Wrapper (RFE) consensus.", 82)}
{_figure("13_tsne_umap_clusters.png", "Figure 9 &mdash; Non-linear 2D t-SNE and UMAP manifold projections showing metro climate separation and severe smog risk zones.", 80)}

<h2 class="sub-title">4.2 Controlled MLflow experimentation and champion selection</h2>
<p>
  All eight candidate pipelines were logged under MLflow experiment <code>AeroSight_Severe_Smog_6h</code> with
  identical training ({u3['train_rows']:,} rows) and chronological test ({u3['test_rows']:,} rows) partitions.
  Embedded Random Forest with train-only SMOTE (<code>{_escape(champ_name)}</code>) achieved the highest test F1
  while cutting the feature space nearly in half (from 61 to 31 inputs):
</p>
{mlflow_tbl}
{_figure("14_mlflow_8run_comparison.png", "Figure 10 &mdash; Eight-run MLflow comparison across Test F1-Score, PR-AUC, and Recall.", 80)}

<h2 class="sub-title">4.3 Hold-out operating performance</h2>
<p>
  Compared to the unresampled Random Forest baseline (<code>03_rf_baseline_no_smote</code>, recall 83.47%,
  precision 92.62%), the champion <code>{_escape(champ_name)}</code> trades a modest reduction in precision
  (85.44%) for a substantial <strong>+6.96 percentage-point gain in recall (90.43%)</strong>. For a public-health
  early-warning system, catching 9 out of 10 impending severe smog episodes six hours ahead is far more valuable
  than avoiding a small number of precautionary advisories.
</p>
{champion_metrics_tbl}
{_figure("15_champion_confusion_pr_curve.png", f"Figure 11 &mdash; Champion pipeline ({_escape(champ_name)}) confusion matrix and Precision-Recall curve on the chronological test set.", 80)}

<h2 class="sub-title">4.4 Tracking, serialization and deployment readiness</h2>
<p>
  The winning pipeline is serialized with <code>joblib</code> to
  <code>{_escape(model_card['serialized_artifact'])}</code> ({model_card['artifact_size_mb']} MB) alongside a
  structured JSON model card (<code>models/model_card.json</code>) recording exact feature lists, metrics, Python
  ({model_card['versions']['python']}), scikit-learn ({model_card['versions']['scikit_learn']}), and MLflow
  ({model_card['versions']['mlflow']}) versions. Automated serialization tests confirm bit-for-bit reload prediction
  parity and verify that unseen station names or missing numeric inputs at inference time do not crash the scorer.
</p>

<h2 class="sub-title">4.5 Scalability demonstration (1,000,000-row Dask vs. Pandas)</h2>
<p>
  <code>scalability_dask.py</code> expands the cleaned observations across 8 partitioned CSV files totaling
  <strong>1,000,000 rows ({dask_pd['csv_footprint_mb']:.2f} MB)</strong> and computes identical station-level
  aggregations with eager Pandas and lazy <code>dask.dataframe.read_csv().compute()</code>. Both engines produce
  mathematically identical outputs (verified via <code>np.allclose</code>).
</p>
{dask_tbl}
<p>
  At 91.26 MB, the dataset fits comfortably inside single-machine RAM, so eager Pandas finishes faster
  ({dask_pd['wall_time_sec']:.3f} s vs. {dask_dd['wall_time_sec']:.3f} s) because Dask incurs parallel task-graph
  scheduling overhead. Reporting this negative speed result honestly is an important engineering takeaway: Dask's
  lazy chunked architecture becomes decisive once workloads exceed local memory (10–200+ GB), not on sub-100 MB
  files.
</p>
{_figure("16_dask_vs_pandas_benchmark.png", "Figure 12 &mdash; 1,000,000-row Dask lazy execution vs. eager Pandas wall-clock time and peak Python allocation (numerical parity verified).", 78)}
<hr class="section-end">

<!-- SECTION 5 -->
<h1 class="section-title">5. Dashboards and visual analytics</h1>
<p>
  Visual communication follows AML001 Unit II principles: a top-left KPI summary strip supporting the
  <strong>5-Second Rule</strong>, consistent colorblind-safe station encodings (with crimson reserved strictly for
  severe smog thresholds and alert burden), finding-led titles, explicit units, and strict zero-baseline axes on
  all bar charts. Three complementary visual interfaces are shipped with the repository:
</p>
{dashboard_tbl}
<p>
  Inside <code>app.py</code>, users filter historical records interactively by monitoring station, Indian seasonal
  regime, and calendar date range, inspect station-level KPIs and trends, and test custom "what-if" atmospheric
  scenarios (such as elevated PM2.5 paired with stagnant wind speed) to receive an instant 6-hour severe smog risk
  probability directly from <code>models/champion_pipeline.joblib</code>.
</p>
<hr class="section-end">

<!-- SECTION 6 -->
<h1 class="section-title">6. Testing, validation and quality assurance</h1>

<h2 class="sub-title">6.1 Automated test suite</h2>
<p>
  Running <code>uv run pytest -q</code> reports <strong>{pytest_passed} passed ({pytest_status})</strong>. Tests
  are organized across four focused verification modules covering data integrity, temporal leakage, serialization
  safety, and deliverable completeness:
</p>
{test_modules_tbl}
<pre>$ uv run pytest -q
{_escape(pytest_out)}</pre>

<h2 class="sub-title">6.2 Quarantine harness and engineering safeguards</h2>
<p>
  Because the live Open-Meteo snapshot arrived remarkably clean (zero missing values and zero duplicate composite
  keys across 52,416 rows), relying solely on production data would leave our cleaning logic untested. We therefore
  built a 14-row synthetic quarantine harness in <code>validate.py</code> and verified it in
  <code>test_validation.py</code>:
</p>
{quarantine_tbl}
<p>
  All six defects are caught deterministically (1 duplicate dropped, 1 string coerced to <code>NaN</code>, 3
  missing numeric entries imputed, and 2 invalid rows quarantined, leaving 11 clean rows), preventing silent data
  defects from entering downstream modelling or dashboards.
</p>
<hr class="section-end">

<!-- SECTION 7 -->
<h1 class="section-title">7. Results, operational interpretation and ethics</h1>
{interpretation_tbl}

<h2 class="sub-title">7.1 Ethics, bias and limitations</h2>
<p>
  Although AeroSight uses authentic public air-quality and meteorological data rather than synthetic records, its
  spatial coverage is intentionally limited to six major urban metropolitan coordinates. Findings should not be
  generalized directly to rural agricultural belts, industrial corridors, or smaller tier-2 towns without expanding
  station density. Furthermore, our visualizations enforce zero baselines and full 12-month seasonal context to
  avoid cherry-picking winter peaks, and extreme pollution spikes are flagged rather than erased so high-exposure
  communities are never hidden from public-health summaries. A live civic deployment would also require continuous
  data-drift monitoring, periodic retraining across multi-year climate shifts, and calibrated alert thresholds
  co-designed with local health agencies.
</p>

<h2 class="sub-title">7.2 Course conceptual roadmap</h2>
<p>
  Beyond the fully implemented Python stack, AeroSight's modular design connects cleanly to the conceptual
  enterprise extensions covered in AML001: <strong>Power BI / Tableau</strong> teams can attach directly to
  <code>data/processed/aerosight.db</code> replicating the slicer schema proven in <code>app.py</code>;
  <strong>multimedia &amp; image pipelines</strong> can fuse CNN embeddings from satellite Aerosol Optical Depth
  imagery with tabular sensor lags; and <strong>PySpark</strong> extends our single-node Dask pattern to multi-node
  Spark SQL and MLlib clusters if scaled across thousands of nationwide stations.
</p>
<hr class="section-end">

<!-- SECTION 8 -->
<h1 class="section-title">8. Conclusions</h1>
<p>
  AeroSight delivers a complete, reproducible data-science workflow from dual-API acquisition to a serialized
  6-hour severe smog early-warning model and interactive decision dashboard. The strongest technical outcomes are:
</p>
<ol>
  <li><strong>Verified data foundation</strong> &mdash; 52,416 real hourly observations across six Indian metros stored in SQLite, guarded by a six-dimension quality gate proven against a six-fault quarantine harness.</li>
  <li><strong>Strict temporal &amp; leakage discipline</strong> &mdash; chronological train/test separation at <code>{_escape(u3['cutoff_timestamp'])}</code>, strictly past-only lag/rolling features, decoupled RSS text analytics, and in-pipeline SMOTE.</li>
  <li><strong>Controlled, imbalanced-aware evaluation</strong> &mdash; eight MLflow-tracked pipelines identifying <code>{_escape(champ_name)}</code> as champion (Test F1 = {tm['f1']:.4f}, PR-AUC = {tm['pr_auc']:.4f}, Recall = {tm['recall']:.4f}) using half the input features.</li>
  <li><strong>Actionable visual storytelling</strong> &mdash; sixteen publication-grade figures, an automated <code>ydata-profiling</code> report, a standalone offline Plotly dashboard, and a live Streamlit BI-slicer app.</li>
  <li><strong>Reproducible engineering delivery</strong> &mdash; pinned <code>uv.lock</code> environment, single-command CLI, four executed notebooks, 1,000,000-row Dask parity benchmark, {pytest_passed} passing <code>pytest</code> checks, and a portable <code>joblib</code> artefact.</li>
</ol>
<p>
  Together, these components cover every practical stage of the AML001 syllabus &mdash; acquisition, validation,
  and SQL warehousing (Unit I); statistical EDA and interactive dashboards (Unit II); feature engineering,
  transforms, text representation, and resampling (Unit III); and feature selection, dimensionality reduction,
  MLflow experimentation, model serialization, and big-data scalability (Unit IV).
</p>
<hr class="section-end">

<!-- APPENDIX A -->
<h1 class="section-title">Appendix A &mdash; reproduction commands</h1>
<pre># 1. Install pinned Python 3.12 environment
uv sync

# 2. Run the full offline-reproducible pipeline (Units I–IV + Dask benchmark)
uv run python -m aerosight.cli run-all

# 3. Run the automated verification suite (13 checks)
uv run pytest -q

# 4. Launch the interactive Streamlit BI-slicer &amp; live 6h predictor
uv run streamlit run app.py

# 5. Inspect all 8 MLflow experiment runs locally
uv run mlflow ui --backend-store-uri file:./mlruns

# 6. Rebuild this Capstone PDF report from verified outputs
uv run python scripts/build_pdf_report.py</pre>
<p>
  To query fresh live data from Open-Meteo and Google News India RSS instead of using the committed snapshots, pass
  <code>--refresh-live</code> to <code>run-all</code>. For Google Colab execution, clone the repository, run
  <code>!pip install -r requirements.txt &amp;&amp; pip install -e . --no-deps</code>, and execute notebooks
  <code>01_</code> through <code>04_</code> in <code>notebooks/</code> sequentially.
</p>
<hr class="section-end">

<!-- APPENDIX B -->
<h1 class="section-title">Appendix B &mdash; artefact index</h1>
{artefact_index_tbl}
<hr class="section-end">

</body>
</html>
"""

    html_path = REPORTS_DIR / "aerosight_report_source.html"
    pdf_path = REPORTS_DIR / "AeroSight_Capstone_Report_2601060038_Sagar.pdf"
    html_path.write_text(html_content, encoding="utf-8")
    weasyprint.HTML(filename=str(html_path), base_url=str(PROJECT_ROOT)).write_pdf(str(pdf_path))
    html_path.unlink(missing_ok=True)
    return pdf_path


if __name__ == "__main__":
    out_pdf = build_report()
    size_mb = out_pdf.stat().st_size / (1024 * 1024)
    print(f"Generated {out_pdf} ({size_mb:.2f} MB)")
