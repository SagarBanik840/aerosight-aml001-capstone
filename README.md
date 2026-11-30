# VayuPulse — Indian Metro Air Quality & 6-Hour Severe Smog Early-Warning Platform

**Course:** Data Handling, Visualization & Feature Engineering (`AML001`) — Semester I Capstone  
**Student:** Sagar Banik (`2601060038`) · BCA (AI & Data Science), K. R. Mangalam University (KRMU), Gurugram  
**Instructor:** Aarti Sharma | **Coordinator:** Aman Kumar  

**VayuPulse** is a reproducible, end-to-end AI data-engineering, visual storytelling, feature-engineering, and ML pipeline platform that predicts whether any of six Indian **Monitoring Stations** (`Gurugram`, `Delhi`, `Mumbai`, `Bengaluru`, `Pune`, `Kolkata`) will reach hazardous **US AQI ≥ 200** six hours ahead (`t + 6h`).

---

## Verified Key Results

| Dimension | Verified Result |
|---|---|
| **Dataset Scope** | **52,416 real Hourly Observations** (`8,736` hours × `6` stations, `2025-12-01` → `2026-11-29`) + **100 live RSS Advisory Bulletins** |
| **6-Dimension Quality Gate** | **6 / 6 Passed** (`0` missing values, `0` duplicate composite keys, `99.86%` physical consistency, `6/6` corrupted faults caught in Quarantine harness) |
| **Station Alert Burden (`AQI ≥ 200`)** | Gurugram **50.1%**, Delhi **33.7%**, Kolkata **12.1%**, Mumbai **9.9%**, Pune **0.0%**, Bengaluru **0.0%** (overall **17.65%**) |
| **Chronological Split (ADR-0001)** | **41,784** Train (`18.23%` alert rate, `< 2026-09-18 04:00`) / **10,452** Test (`15.39%` alert rate, `≥ 2026-09-18 04:00`) |
| **Champion Pipeline (`MLflow`)** | **`07_rf_smote_embedded`** (`31` selected features): **F1 = 0.8786**, **PR-AUC = 0.9435**, **ROC-AUC = 0.9872**, **Recall = 0.9043**, **Precision = 0.8544** |
| **Serialized Model (`joblib`)** | `models/champion_pipeline.joblib` (**6.02 MB**), verified reload parity & unseen-station tolerance |
| **1,000,000-Row Scalability (`Dask`)** | 8 partitioned CSVs (`91.26 MB`): Pandas eager **0.738 s** (`160.68 MB` peak Python RAM) vs Dask lazy `.compute()` **3.051 s** (`327.69 MB`), numerical parity verified |
| **Automated Verification (`pytest`)** | **13 / 13 tests passing** across data quality, zero-leakage assertions, serialization parity, and artifact checks |

---

## End-to-End Architecture

```text
[Open-Meteo Air Quality API] ─┐
[Open-Meteo Weather Archive]  ─┼─► src/vayupulse/ingest.py (DataToolkit + SQLite)
[stations.csv]                ─┤      └─► src/vayupulse/validate.py (6-Dim Quality Gate + IQR/Z-Score)
[Google News India RSS]       ─┘             ├─► src/vayupulse/eda_dashboard.py (ydata-profiling + Plotly HTML + Streamlit)
                                             └─► src/vayupulse/features.py (Domain, .dt, Past Lags, RSS TF-IDF, Chrono Split)
                                                    └─► src/vayupulse/modeling.py (Filter/RFE/RF, PCA/t-SNE/UMAP, 8-Run MLflow, joblib)
                                                           └─► src/vayupulse/scalability_dask.py (1M-Row Dask vs Pandas)
```

---

## Quickstart & Execution Steps

### 1. Local Setup (Recommended with `uv` & Python 3.12)
```bash
uv sync
```
*(Or via standard pip: `python3.12 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt && pip install -e . --no-deps`)*

### 2. Run Full Reproducible Pipeline (Offline Snapshot Mode)
```bash
uv run python -m vayupulse.cli run-all
```
Pass `--refresh-live` to `ingest` (or `run-all --refresh-live`) to query fresh live data from Open-Meteo and Google News RSS. Pass `--skip-profiling` to skip regenerating `ydata_profile_report.html`.

### 3. Launch Interactive Dashboards & Experiment UI
- **Standalone Plotly HTML Dashboard:** Open `reports/vayupulse_dashboard.html` in any browser.
- **Automated EDA Profile:** Open `reports/ydata_profile_report.html` in any browser.
- **Streamlit BI-Slicer App & Live 6h Predictor:**
  ```bash
  uv run streamlit run app.py
  ```
- **MLflow Experiment Tracking UI:**
  ```bash
  uv run mlflow ui --backend-store-uri file:./mlruns
  ```

### 4. Run Automated Verification Suite
```bash
uv run pytest -v
```

### 5. Running Notebooks in Google Colab
Upload or clone the repository in Colab, install dependencies (`!pip install -r requirements.txt && pip install -e . --no-deps`), and execute notebooks `01_` through `04_` in `notebooks/` sequentially. All data reads automatically from committed `data/raw/` snapshots with zero API keys required.

---

## Repository Structure

```text
Project/
├── README.md
├── GLOSSARY.md                              # Canonical domain vocabulary
├── SPEC.md                                  # Complete AML001 technical specification
├── BUILD_PLAN.md                            # Phased build milestones (M0–M7)
├── pyproject.toml & requirements.txt
├── app.py                                   # Streamlit BI-slicer dashboard & live joblib inference
├── docs/adr/                                # Architectural Decision Records (ADR-0001..0003)
├── data/
│   ├── raw/                                 # Immutable REST/RSS snapshots + stations.csv + metadata JSON
│   ├── processed/                           # vayupulse.db (SQLite) + observations_clean_v1.parquet + quality_report
│   └── ml_ready/                            # Chronological train/test parquets + rss_tfidf_top_terms.csv
├── src/vayupulse/                           # Modular production package (ingest, validate, eda, features, modeling, dask, cli)
├── notebooks/                               # 4 executed Unit 1–4 Jupyter notebooks
├── models/                                  # champion_pipeline.joblib (6.02 MB) + model_card.json
├── reports/                                 # Plotly HTML, ydata-profiling HTML, 16 PNG figures, CSVs, ZOSIMA PDF
├── scripts/                                 # Notebook & ZOSIMA PDF report generators
└── tests/                                   # 13 pytest checks (validation, zero-leakage, joblib parity, e2e)
```
