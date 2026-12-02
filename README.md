# VayuPulse — Indian Metro Air Quality & 6-Hour Severe Smog Early-Warning Platform

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![MLflow](https://img.shields.io/badge/MLflow-2.22.5-0194E2?logo=mlflow&logoColor=white)](https://mlflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Interactive%20App-FF4B4B?logo=streamlit&logoColor=white)](app.py)
[![Dask](https://img.shields.io/badge/Dask-1M%20Row%20Scale%20Test-FDA061?logo=dask&logoColor=white)](src/vayupulse/scalability_dask.py)
[![Tests](https://img.shields.io/badge/pytest-13%2F13%20passing-2EA44F?logo=pytest&logoColor=white)](tests/)

> **Data Handling, Visualization & Feature Engineering (`AML001`) — Semester I Capstone Project**  
> **Author:** Sagar Banik (`2601060038`) · BCA (AI & Data Science), K. R. Mangalam University (KRMU), Gurugram  
> **Instructor:** Aarti Sharma · **Coordinator:** Aman Kumar  
> **Capstone Report:** [VayuPulse_Capstone_Report_2601060038_Sagar.pdf](reports/VayuPulse_Capstone_Report_2601060038_Sagar.pdf)

**VayuPulse** is a reproducible, end-to-end data-engineering, visual storytelling, feature-engineering, and machine-learning pipeline that forecasts whether any of six Indian metropolitan monitoring stations (**Gurugram, Delhi, Mumbai, Bengaluru, Pune, Kolkata**) will cross hazardous **US AQI ≥ 200** six hours ahead (`t + 6h`).

---

## Table of Contents

- [Key Verified Results](#key-verified-results)
- [System Architecture](#system-architecture)
- [Visual Highlights](#visual-highlights)
- [MLflow Experiment Leaderboard](#mlflow-experiment-leaderboard)
- [Syllabus Coverage (Units I–IV)](#syllabus-coverage-units-iiv)
- [Quickstart & Reproduction](#quickstart--reproduction)
- [Repository Structure](#repository-structure)

---

## Key Verified Results

| Dimension | Verified Result |
|---|---|
| **Dataset Scope** | **52,416 hourly observations** (`8,736` hours × `6` stations, `2025-12-01` → `2026-11-29`) + **100 live Google News India RSS advisory bulletins** |
| **6-Dimension Quality Gate** | **6 / 6 Passed** — `0` missing values, `0` duplicate composite keys, `99.86%` physical consistency, `6/6` injected faults caught in the quarantine harness |
| **Station Alert Burden (`AQI ≥ 200`)** | Gurugram **50.1%**, Delhi **33.7%**, Kolkata **12.1%**, Mumbai **9.9%**, Pune **0.0%**, Bengaluru **0.0%** (overall **17.65%**) |
| **Chronological Split ([ADR-0001](docs/adr/0001-chronological-split-and-train-only-smote.md))** | **41,784** Train (`18.23%` positive, `< 2026-09-18 04:00`) / **10,452** Test (`15.39%` positive, `≥ 2026-09-18 04:00`) — zero temporal leakage |
| **Champion Pipeline (`MLflow`)** | **`07_rf_smote_embedded`** (`31` selected features): **F1 = 0.8786**, **PR-AUC = 0.9435**, **ROC-AUC = 0.9872**, **Recall = 0.9043**, **Precision = 0.8544** |
| **Serialized Production Model** | [`models/champion_pipeline.joblib`](models/champion_pipeline.joblib) (**6.02 MB**), verified reload parity & unseen-station tolerance |
| **1M-Row Scalability (`Dask`)** | 8 partitioned CSVs (`91.26 MB`): Pandas eager **0.738 s** (`160.68 MB` peak RAM) vs. Dask lazy `.compute()` **3.051 s** (`327.69 MB`), exact numerical parity |
| **Automated Verification (`pytest`)** | **13 / 13 tests passing** covering validation gates, leakage guards, serialization parity, and end-to-end artifacts |

---

## System Architecture

```mermaid
flowchart LR
    subgraph Sources["1. Multi-Source Ingestion"]
        AQ["Open-Meteo Air Quality API"]
        WX["Open-Meteo Weather Archive"]
        ST["stations.csv"]
        RSS["Google News India RSS"]
    end

    subgraph U1["Unit I — Acquire & Validate"]
        ING["ingest.py<br/>SQLite + Parquet Snapshots"]
        VAL["validate.py<br/>6-Dim Quality Gate + IQR/Z-Score"]
    end

    subgraph U2["Unit II — EDA & BI"]
        EDA["eda_dashboard.py<br/>ydata-profiling + Plotly HTML"]
        APP["app.py<br/>Streamlit BI Slicer & Live Inference"]
    end

    subgraph U3["Unit III — Feature Engineering"]
        FE["features.py<br/>Domain Ratios, Lags, RSS TF-IDF,<br/>Chronological Split"]
    end

    subgraph U4["Unit IV — Selection, MLflow & Scale"]
        MOD["modeling.py<br/>Filter/RFE/RF, PCA/t-SNE/UMAP,<br/>8-Run MLflow + joblib"]
        DSK["scalability_dask.py<br/>1M-Row Dask vs. Pandas"]
    end

    AQ & WX & ST & RSS --> ING --> VAL
    VAL --> EDA --> APP
    VAL --> FE --> MOD --> DSK
    MOD -. "champion_pipeline.joblib" .-> APP
```

Key architectural trade-offs are documented in [`docs/adr/`](docs/adr/):
- [ADR-0001](docs/adr/0001-chronological-split-and-train-only-smote.md) — Chronological train/test split and train-only SMOTE inside the `imblearn` pipeline
- [ADR-0002](docs/adr/0002-dual-api-snapshot-and-sqlite-store.md) — Dual-API offline snapshots paired with a relational SQLite store
- [ADR-0003](docs/adr/0003-decoupled-rss-corpus-for-tfidf.md) — Decoupled RSS advisory corpus for TF-IDF NLP feature analysis

---

## Visual Highlights

<table>
  <tr>
    <td width="50%">
      <img src="reports/figures/05_12month_timeseries_ma.png" alt="12-Month AQI Time Series and Moving Averages" />
      <p align="center"><em>12-month US AQI trajectories &amp; moving averages across 6 metros</em></p>
    </td>
    <td width="50%">
      <img src="reports/figures/07_station_alert_rates_bar.png" alt="Station Severe Smog Alert Burden" />
      <p align="center"><em>Severe smog alert burden (US AQI ≥ 200) by monitoring station</em></p>
    </td>
  </tr>
  <tr>
    <td width="50%">
      <img src="reports/figures/14_mlflow_8run_comparison.png" alt="MLflow 8-Run Experiment Comparison" />
      <p align="center"><em>8-run MLflow benchmark across feature selection &amp; SMOTE strategies</em></p>
    </td>
    <td width="50%">
      <img src="reports/figures/15_champion_confusion_pr_curve.png" alt="Champion Model Confusion Matrix and PR Curve" />
      <p align="center"><em>Champion pipeline confusion matrix &amp; Precision-Recall curve (PR-AUC = 0.9435)</em></p>
    </td>
  </tr>
</table>

---

## MLflow Experiment Leaderboard

All 8 runs were evaluated on the held-out chronological test set (`10,452` rows, `≥ 2026-09-18 04:00`) using `F1-Score` as the primary selection criterion (tie-break: `PR-AUC`). Full table in [`reports/mlflow_experiment_summary.csv`](reports/mlflow_experiment_summary.csv).

| Run Name | Classifier | Feature Selection | Resampling | Features | Precision | Recall | **F1** | ROC-AUC | PR-AUC |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| **`07_rf_smote_embedded`** 🏆 | RandomForest | Embedded (`SelectFromModel`) | SMOTE | 31 | 0.8544 | 0.9043 | **0.8786** | 0.9872 | 0.9435 |
| `03_rf_baseline_no_smote` | RandomForest | None | None | 61 | 0.9262 | 0.8347 | 0.8781 | 0.9884 | 0.9497 |
| `05_rf_smote_filter` | RandomForest | Filter (`VT + Corr 0.85`) | SMOTE | 41 | 0.8573 | 0.8999 | 0.8781 | 0.9832 | 0.9383 |
| `04_rf_smote_full` | RandomForest | None | SMOTE | 61 | 0.8593 | 0.8881 | 0.8735 | 0.9862 | 0.9391 |
| `06_rf_smote_rfe` | RandomForest | Wrapper (`RFE-12`) | SMOTE | 12 | 0.8033 | 0.9111 | 0.8538 | 0.9798 | 0.9298 |
| `01_logreg_baseline_no_smote` | LogisticRegression | None | None | 61 | 0.6162 | 0.9080 | 0.7342 | 0.9719 | 0.8943 |
| `02_logreg_smote` | LogisticRegression | None | SMOTE | 61 | 0.5347 | 0.9584 | 0.6864 | 0.9747 | 0.9006 |
| `08_logreg_smote_pca90` | LogisticRegression | PCA (`90%` variance) | SMOTE | 17 | 0.5516 | 0.9062 | 0.6858 | 0.9569 | 0.8512 |

---

## Syllabus Coverage (Units I–IV)

| Unit | Core Topics Covered | Production Module | Executed Notebook |
|---|---|---|---|
| **Unit I** | Dual REST API + RSS acquisition, SQLite persistence, 6-dimension data quality gates, IQR & Z-score outlier quarantine | [`ingest.py`](src/vayupulse/ingest.py), [`validate.py`](src/vayupulse/validate.py) | [`01_unit1_acquisition_cleaning_validation.ipynb`](notebooks/01_unit1_acquisition_cleaning_validation.ipynb) |
| **Unit II** | Statistical EDA, `ydata-profiling`, Matplotlib/Seaborn storytelling, interactive Plotly dashboard, Streamlit BI app | [`eda_dashboard.py`](src/vayupulse/eda_dashboard.py), [`app.py`](app.py) | [`02_unit2_eda_visualization_dashboard.ipynb`](notebooks/02_unit2_eda_visualization_dashboard.ipynb) |
| **Unit III** | Domain atmospheric ratios, cyclical `.dt` & lag/rolling features, skewness transforms, RSS TF-IDF NLP, train-only SMOTE | [`features.py`](src/vayupulse/features.py) | [`03_unit3_feature_engineering_text_imbalance.ipynb`](notebooks/03_unit3_feature_engineering_text_imbalance.ipynb) |
| **Unit IV** | Filter/Wrapper/Embedded feature selection, PCA/t-SNE/UMAP projections, 8-run MLflow tracking, `joblib` serialization, 1M-row Dask benchmark | [`modeling.py`](src/vayupulse/modeling.py), [`scalability_dask.py`](src/vayupulse/scalability_dask.py) | [`04_unit4_selection_pipelines_mlflow_dask.ipynb`](notebooks/04_unit4_selection_pipelines_mlflow_dask.ipynb) |

---

## Quickstart & Reproduction

### 1. Environment Setup (Python 3.12)
```bash
# Recommended (fast, lockfile-pinned via uv)
uv sync
```
<details>
<summary>Alternative: standard venv + pip</summary>

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps
```
</details>

### 2. Run the Full Reproducible Pipeline
```bash
# Reproduces all stages from committed offline snapshots (no API keys required)
uv run python -m vayupulse.cli run-all
```
- Add `--refresh-live` to pull fresh data from Open-Meteo and Google News India RSS.
- Add `--skip-profiling` to skip regenerating `reports/ydata_profile_report.html`.

### 3. Explore Interactive Dashboards & MLflow
```bash
# Launch the Streamlit BI-slicer & live 6-hour smog predictor
uv run streamlit run app.py

# Inspect all 8 MLflow runs locally (after running the pipeline)
uv run mlflow ui --backend-store-uri file:./mlruns
```
- **Standalone Plotly Dashboard:** open [`reports/vayupulse_dashboard.html`](reports/vayupulse_dashboard.html) in a browser.
- **Automated EDA Profile:** open [`reports/ydata_profile_report.html`](reports/ydata_profile_report.html) in a browser.

### 4. Run Automated Tests
```bash
uv run pytest -v
```

### 5. Google Colab Compatibility
Clone this repository in Colab, install dependencies (`!pip install -r requirements.txt && pip install -e . --no-deps`), and execute notebooks `01_` through `04_` sequentially in [`notebooks/`](notebooks/). All notebooks read directly from committed `data/raw/` snapshots with zero API keys required.

---

## Repository Structure

```text
vayupulse-aml001-capstone/
├── README.md
├── pyproject.toml                   # Package metadata & uv dependency spec
├── requirements.txt                 # Exported pip requirements (Colab / venv)
├── app.py                           # Streamlit BI-slicer dashboard & live joblib inference
├── docs/adr/                        # Architectural Decision Records (ADR-0001..0003)
├── data/
│   ├── raw/                         # Immutable Open-Meteo & RSS snapshots + stations.csv
│   ├── processed/                   # vayupulse.db (SQLite), cleaned parquet, quality report JSON
│   └── ml_ready/                    # Chronological train/test parquets + rss_tfidf_top_terms.csv
├── src/vayupulse/                   # Modular package (ingest, validate, eda, features, modeling, dask, cli)
├── notebooks/                       # 4 executed Unit I–IV Jupyter notebooks
├── models/                          # champion_pipeline.joblib (6.02 MB) + model_card.json
├── reports/                         # Capstone PDF, Plotly/ydata HTML, 16 PNG figures, benchmark CSVs
├── scripts/                         # Notebook & Capstone PDF build scripts
└── tests/                           # 13 pytest checks (quality, zero-leakage, serialization, e2e)
```
