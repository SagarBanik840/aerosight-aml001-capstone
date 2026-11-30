# Technical Specification — VayuPulse

**Platform:** `VayuPulse` — Indian Metro Air Quality & 6-Hour Severe Smog Early-Warning Platform  
**Author:** Sagar Banik (Roll No: `2601060038`)  
**Programme:** BCA (AI & Data Science) — Semester I, K. R. Mangalam University (KRMU), Gurugram  
**Course:** Data Handling, Visualization & Feature Engineering (`AML001`)  
**Instructor:** Aarti Sharma | **Coordinator:** Aman Kumar  
**Repository Domain Language:** See [`GLOSSARY.md`](./GLOSSARY.md)  
**Architectural Decisions:** See [`docs/adr/`](./docs/adr/)

---

## 1. Project Identity & ZOSIMA Alignment

### 1.1 Official Assessment Rubric & Deliverables
- **Weighting:** Capstone Project (**100 marks**) + Viva 1 (**50 marks**) + Viva 2 (**50 marks**) = **200 / 600** lab marks.
- **Submission Channel:** ZOSIMA (`zosima.ai`) manual faculty evaluation requiring:
  1. **Accessible Public GitHub Repository** with organized notebooks/scripts, regular milestone commits, `README.md` with step-by-step execution instructions, sample data, and exported models.
  2. **Single Capstone PDF Document** (`<= 25 MB`) covering: **(1) Problem**, **(2) Design**, **(3) Implementation Evidence**, **(4) Dashboards**, **(5) Testing**, **(6) Screenshots/Results**, and **(7) Conclusions**.

### 1.2 Complete Course-to-VayuPulse Traceability Matrix (Units 1–4, Sessions 1–45)

Topics marked **⭐** correspond to high-priority items in `Imp_Topics.md`.

| Unit & Sessions | Course Topic | VayuPulse Implementation / Module | Mode |
|---|---|---|---|
| **U1 · S1–S2** | Data Types (Structured/Semi/Unstructured), Data Sources (`CSV`, `JSON`, `SQL`, `REST API`) | Dual REST API JSON + Station CSV → SQLite relational tables (`src/vayupulse/ingest.py`) | **Hands-On** |
| **U1 · S3 ⭐** | REST APIs, `requests.get()`, HTTP Status Codes, Query Parameters | `DataToolkit.fetch_air_quality()` & `fetch_weather()` checking `status_code == 200`, `params`, JSON payloads + offline snapshot fallback (ADR-0002) | **Hands-On** |
| **U1 · S4 ⭐** | Pandas + SQLAlchemy (`create_engine`, `to_sql`, `read_sql_query`, `read_sql_table`) | SQLite database `data/processed/vayupulse.db` storing `stations`, `air_quality_raw`, `weather_raw`, SQL `INNER JOIN` → `hourly_observations` | **Hands-On** |
| **U1 · S5 ⭐** | Dataset Inspection (`shape`, `head`, `tail`, `info`, `describe`, `isnull`, `duplicated`, `nunique`, `value_counts`) | `DataToolkit.inspect()` summary profiling in Notebook 1 & `ingest.py` | **Hands-On** |
| **U1 · S6 ⭐** | Handling Missing Data, Duplicates & Inconsistent Text | Time-ordered per-station `ffill()`/`bfill()`/`median` imputation, `drop_duplicates`, `.str.strip().str.title()` in `validate.py` + `Quarantine Payload` harness | **Hands-On** |
| **U1 · S7** | Schema Checking & 6 Data Quality Dimensions | `validate_dataset(df)` verifying Accuracy, Completeness, Consistency, Validity, Uniqueness, Timeliness + `Quarantine Payload` tests (`tests/test_validation.py`) | **Hands-On** |
| **U1 · S8 ⭐** | Outlier Detection (IQR & Z-Score) | Side-by-side IQR (`1.5 * IQR`) and Z-Score (`\|Z\| > 3`) audit on `pm2_5`, `pm10`, `dust`, `carbon_monoxide`, `us_aqi` flagging extreme dust storms transparently | **Hands-On** |
| **U1 · S9** | Pandas Transformation (`rename`, `astype`, `apply`/`lambda`, `map`, `sort_values`, `query`) | Canonical column normalization, `region`/`climate_zone` mapping, `us_aqi` EPA band labeling | **Hands-On** |
| **U1 · S10** | Automated EDA (`ydata-profiling`, `Sweetviz`-style train vs test comparison) | Standalone `reports/ydata_profile_report.html` via `ydata-profiling` + chronological train/test drift check | **Hands-On** |
| **U1 · S11** | Data Versioning & Reproducibility | Immutable `data/raw/`, dated/versioned `data/processed/` & `data/ml_ready/`, `dataset_metadata.json`, `random_state=42`, pinned `requirements.txt` | **Hands-On** |
| **U1 · S12** | **Unit 1 Capstone Lab** (`DataToolkit` class) | `DataToolkit` in `src/vayupulse/ingest.py` + `validate.py` + `notebooks/01_unit1_acquisition_cleaning_validation.ipynb` | **Hands-On** |
| **U2 · S13–S15** | EDA Mindset, Anscombe Lesson, Uni/Bi/Multivariate (`corr`, `groupby`, `crosstab`), Hist/Box/Scatter | Full EDA in `notebooks/02_unit2_eda_visualization_dashboard.ipynb` & `src/vayupulse/eda_dashboard.py` | **Hands-On** |
| **U2 · S16 ⭐** | Matplotlib & Seaborn (`histplot(kde=True)`, `boxplot`, `scatterplot(hue=...)`, `heatmap`) | High-DPI publication figures under `reports/figures/` with finding titles, labels, and legends | **Hands-On** |
| **U2 · S17 ⭐** | Interactive Plotly Express (`hover_data`, zoom, legend toggle) | Interactive figures embedded in standalone HTML dashboard | **Hands-On** |
| **U2 · S18 ⭐** | Time-Series Visualization (`sort_values`, Trend, Seasonality, Noise, Moving Average) | 12-month chronological `us_aqi` trend + 7-day/24h rolling MA + 4-season comparison | **Hands-On** |
| **U2 · S19–S20 ⭐** | Data Storytelling & Dashboard Design (Top-Left KPI, 5-Second Rule, Palette, Finding Titles, Units) | `reports/vayupulse_dashboard.html` (`make_subplots`) + `app.py` (Streamlit) following all 5-second & palette rules | **Hands-On** |
| **U2 · S21** | Data Bias, Leakage & Ethical Visualization | Zero-baseline bar enforcement, full 12-month horizon (no cherry-picking), spatial/sampling bias log & leakage audit | **Hands-On** |
| **U2 · S22** | Power BI & Tableau Concepts (Slicers, Get Data, Publish) | Streamlit slicer UI mirrors BI workflow; Power BI/Tableau schema & mapping documented | **Conceptual + BI Slicer Analog** |
| **U2 · S23–S24** | **Unit 2 Capstone Lab** (`DashboardBuilder` class) & U1–U2 Revision | `DashboardBuilder` in `src/vayupulse/eda_dashboard.py` + `notebooks/02_unit2_eda_visualization_dashboard.ipynb` | **Hands-On** |
| **U3 · S25–S27** | FE Fundamentals, Label vs One-Hot Encoding (Dummy Variable Trap), MinMax vs Standard Scaling | Domain physical ratios/indices, `drop_first=True` vs `OneHotEncoder(handle_unknown="ignore")`, scaler benchmark in Notebook 3 | **Hands-On** |
| **U3 · S28** | Math Transformations (`np.log1p`, `scipy.stats.boxcox`) | Before/after skewness comparison on right-skewed pollutants (`pm2_5`, `pm10`, `dust`, `carbon_monoxide`) | **Hands-On** |
| **U3 · S29–S30 ⭐** | Datetime Features (`.dt`, `IsWeekend`) + Lag (`.shift`) & Rolling-Window Features (`.rolling`) | Per-station past-only lags (`1h, 6h, 24h`) and rolling stats (`6h, 24h`) + cyclical hour encoding (`features.py`) | **Hands-On** |
| **U3 · S31 ⭐** | Text Feature Engineering (`CountVectorizer` BoW vs `TfidfVectorizer`) | Decoupled live Google News RSS `Advisory Bulletin` corpus explorer (ADR-0003) | **Hands-On** |
| **U3 · S32 ⭐** | Imbalanced Datasets (`RandomOverSampler`, `RandomUnderSampler`, `SMOTE`) | Train-only resampling benchmark inside `imblearn.pipeline.Pipeline`, F1 & PR-AUC focus (ADR-0001) | **Hands-On** |
| **U3 · S33 ⭐** | Scikit-learn `Pipeline` & `ColumnTransformer` (Leakage Prevention) | Unified numeric + categorical `ColumnTransformer` inside leak-proof training/inference pipelines | **Hands-On** |
| **U3 · S34** | Image & Multimedia Concepts (Pixels, CNNs, Audio Spectrograms) | Documented extension roadmap (satellite AOD CNNs & acoustic traffic-noise spectrograms) | **Conceptual** |
| **U3 · S35** | **Unit 3 Capstone Lab** (`FeatureEngineer` class) | `FeatureEngineer` in `src/vayupulse/features.py` + `notebooks/03_unit3_feature_engineering_text_imbalance.ipynb` | **Hands-On** |
| **U4 · S36–S39 ⭐** | Feature Selection: Filter (`VarianceThreshold`, `corr` > 0.85), Wrapper (`RFE`), Embedded (`RandomForest` `feature_importances_`, `SelectFromModel`) | Systematic comparison across training fold in `src/vayupulse/modeling.py` & Runs 5–7 of MLflow matrix | **Hands-On** |
| **U4 · S40 ⭐** | Dimensionality Reduction: Standardized `PCA`, Scree Plot, `explained_variance_ratio_` | Train-fit `StandardScaler` → `PCA` scree plot + Run 8 `PCA(0.90)` classifier | **Hands-On** |
| **U4 · S41** | Non-Linear Embeddings: `t-SNE` & `UMAP` | 2D cluster visualization on 3,000-row stratified sample colored by `Monitoring Station` & `Severe Smog Alert` | **Hands-On** |
| **U4 · S42–S43** | Production `Pipeline`/`ColumnTransformer` + `joblib` Serialization (`dump`/`load`) | `models/champion_pipeline.joblib` + `models/model_card.json` + reload parity & unseen-station `pytest` checks | **Hands-On** |
| **U4 · S44** | `MLflow` Experiment Tracking (Params, Metrics, Artifacts, Runs) | Controlled 8-run `VayuPulse_Severe_Smog_6h` MLflow experiment matrix + summary export | **Hands-On** |
| **U4 · S45 & Lab 4** | Scalable Workflows (`Dask` `dd.read_csv().compute()`, `PySpark` concepts) | Reproducible 1,000,000-row partitioned `Dask` vs `Pandas` latency/memory benchmark (`scalability_dask.py`) + PySpark cluster blueprint | **Hands-On (`Dask`) + Conceptual (`PySpark`)** |

---

## 2. Problem Statement, Target Definition & Stakeholders

### 2.1 Real-World Problem
Urban air quality across Indian metropolitan corridors fluctuates sharply across winter thermal inversions, pre-monsoon dust storms, monsoon washouts, and post-monsoon agricultural/stubble episodes. Municipal planners, university campuses (such as KRMU Gurugram), and outdoor field teams need **actionable 6-hour advance warning** before air quality crosses into hazardous territory, rather than reacting after AQI has already spiked.

### 2.2 Stakeholders & Decisions Supported
1. **Municipal Public-Health Officers:** Trigger staged advisories, anti-smog misting, and traffic/construction curbs when `Severe Smog Alert` probability exceeds threshold over the `Forecast Horizon`.
2. **University & School Administrators (e.g., KRMU Gurugram):** Shift outdoor athletics or issue mask/indoor advisories 6 hours ahead of hazardous spikes.
3. **Logistics & Field-Operations Teams:** Re-sequence outdoor maintenance shifts across `Monitoring Stations` using risk forecasts and live media `Advisory Bulletins`.

### 2.3 Dataset Scope & Exact Prediction Target
- **Observation Window:** `2025-12-01 00:00` to `2026-11-29 23:00` (12 full months = **8,736 hours** × **6 `Monitoring Stations`** = **52,416 real `Hourly Observations`**).
- **Target Variable (`severe_smog_next_6h`):**
  - Defined per `Monitoring Station` after chronological sorting:
    $$\text{severe\_smog\_next\_6h}(s, t) = \mathbb{1}\big[\text{us\_aqi}(s, t + 6\text{h}) \ge 200\big]$$
  - `200` corresponds to the US EPA **Very Unhealthy / Hazardous** threshold.
  - Trailing 6 hours per station (`6 × 6 = 36` rows) lack a ground-truth `t + 6h` label and are excluded from supervised training/testing (`52,416 - 36 = 52,380` labeled rows).
  - Leading 24 hours per station (`24 × 6 = 144` rows) with incomplete 24h rolling/lag history are dropped cleanly after temporal feature extraction (`52,380 - 144 = 52,236` complete feature-engineered rows).
- **Verified Natural Class Imbalance (Live API Probe, 2026-11-30):**
  - **Chronological Train Split (earliest 80%, `2025-12-01` → `2026-09-18`):** `~18.2%` positive (`Severe Smog Alert`).
  - **Chronological Test Split (latest 20%, `2026-09-18` → `2026-11-29`):** `~15.3%` positive (`Severe Smog Alert`).

---

## 3. System Architecture & Repository Layout

### 3.1 End-to-End Pipeline Architecture

```
[Open-Meteo Air Quality API] ──┐
[Open-Meteo Archive Weather] ──┼──► src/vayupulse/ingest.py (DataToolkit)
[stations.csv]               ──┤      ├─ Raw immutable snapshots -> data/raw/
[Google News RSS Bulletins]  ──┘      └─ SQLite via SQLAlchemy -> data/processed/vayupulse.db
                                              │
                                              ▼
                               src/vayupulse/validate.py (6-Dim Quality Gate + IQR/Z-Score)
                                              │
          ┌───────────────────────────────────┴───────────────────────────────────┐
          ▼                                                                       ▼
src/vayupulse/eda_dashboard.py                                     src/vayupulse/features.py
  ├─ ydata-profiling HTML report                                     ├─ Domain & .dt features
  ├─ Static Matplotlib/Seaborn PNGs                                  ├─ Past-only lag & rolling
  ├─ Plotly HTML Executive Dashboard                                 ├─ RSS BoW vs TF-IDF explorer
  └─ app.py (Streamlit BI Slicers)                                   └─ Chronological 80/20 split
                                                                                  │
                                                                                  ▼
                                                                   src/vayupulse/modeling.py
                                                                     ├─ Filter / RFE / RF selection
                                                                     ├─ PCA / t-SNE / UMAP
                                                                     ├─ Train-only SMOTE in Pipeline
                                                                     ├─ 8-Run MLflow Matrix
                                                                     └─ models/champion_pipeline.joblib
                                                                                  │
                                                                                  ▼
                                                                   src/vayupulse/scalability_dask.py
                                                                     └─ 1M-row Dask vs Pandas benchmark
```

### 3.2 Directory Structure (`CapStone_Project/Project/`)

```
Project/
├── README.md
├── GLOSSARY.md
├── SPEC.md
├── BUILD_PLAN.md
├── pyproject.toml
├── requirements.txt
├── .gitignore
├── app.py                                   # Streamlit dashboard + live inference + TF-IDF explorer
├── docs/
│   └── adr/
│       ├── 0001-chronological-split-and-train-only-smote.md
│       ├── 0002-dual-api-snapshot-and-sqlite-store.md
│       └── 0003-decoupled-rss-corpus-for-tfidf.md
├── data/
│   ├── raw/
│   │   ├── stations.csv
│   │   ├── air_quality_raw_v1.parquet       # Compact immutable raw snapshot (< 4 MB)
│   │   ├── weather_raw_v1.parquet           # Compact immutable raw snapshot (< 4 MB)
│   │   ├── advisory_bulletins_raw_v1.json   # Live Google News India RSS snapshot
│   │   └── dataset_metadata.json            # Provenance: URLs, date range, fetch timestamp, row counts
│   ├── processed/
│   │   ├── vayupulse.db                     # SQLite database (tables + hourly_observations join)
│   │   ├── observations_clean_v1.parquet    # Post-Quality Gate curated observations
│   │   └── quality_report_v1.json           # 6-Dimension Quality Gate + outlier audit summary
│   ├── ml_ready/
│   │   ├── features_train_v1.parquet        # Chronological 80% train feature table
│   │   └── features_test_v1.parquet         # Chronological 20% test feature table
│   └── benchmark/                           # .gitignore'd local 1M-row partitioned Dask CSVs
├── src/
│   └── vayupulse/
│       ├── __init__.py
│       ├── config.py                        # Paths, stations metadata, thresholds, seeds
│       ├── ingest.py                        # DataToolkit: dual REST APIs, RSS, SQLite/SQLAlchemy
│       ├── validate.py                      # 6-Dimension Quality Gate, IQR/Z-Score, Quarantine harness
│       ├── eda_dashboard.py                 # DashboardBuilder: static PNGs + Plotly HTML + profiling
│       ├── features.py                      # FeatureEngineer: domain, .dt, lag/rolling, text TF-IDF, split
│       ├── modeling.py                      # Selection (Filter/RFE/RF), PCA/t-SNE/UMAP, 8-run MLflow, joblib
│       ├── scalability_dask.py              # 1M-row Dask vs Pandas time & memory benchmark
│       └── cli.py                           # Unified CLI entrypoint (`python -m vayupulse.cli ...`)
├── notebooks/
│   ├── 01_unit1_acquisition_cleaning_validation.ipynb
│   ├── 02_unit2_eda_visualization_dashboard.ipynb
│   ├── 03_unit3_feature_engineering_text_imbalance.ipynb
│   └── 04_unit4_selection_pipelines_mlflow_dask.ipynb
├── models/
│   ├── champion_pipeline.joblib
│   └── model_card.json
├── reports/
│   ├── vayupulse_dashboard.html
│   ├── ydata_profile_report.html
│   ├── mlflow_experiment_summary.csv
│   ├── dask_benchmark_summary.csv
│   ├── figures/                             # High-DPI PNGs used in PDF & README
│   └── VayuPulse_Capstone_Report_2601060038_Sagar.pdf
└── tests/
    ├── test_validation.py
    ├── test_features_leakage.py
    ├── test_pipeline_serialization.py
    └── test_end_to_end.py
```

---

## 4. Data Schemas & 6-Dimension Quality Gate Contract (Unit 1)

### 4.1 Monitoring Stations (`stations.csv`)

| `station_id` | `station_name` | `latitude` | `longitude` | `region` | `climate_zone` |
|---|---|---|---|---|---|
| `STN_GGN` | `Gurugram` | `28.4595` | `77.0266` | `North-NCR` | `Semi-Arid` |
| `STN_DEL` | `Delhi` | `28.6139` | `77.2090` | `North-NCR` | `Semi-Arid` |
| `STN_MUM` | `Mumbai` | `19.0760` | `72.8777` | `West` | `Coastal` |
| `STN_BLR` | `Bengaluru` | `12.9716` | `77.5946` | `South` | `Tropical Savanna` |
| `STN_PUN` | `Pune` | `18.5204` | `73.8567` | `West` | `Tropical Savanna` |
| `STN_KOL` | `Kolkata` | `22.5726` | `88.3639` | `East` | `Humid Subtropical` |

### 4.2 REST API Schemas & SQLite Integration (`vayupulse.db`)
- **Air Quality API (`air-quality-api.open-meteo.com/v1/air-quality`):** `pm10`, `pm2_5`, `carbon_monoxide`, `nitrogen_dioxide`, `sulphur_dioxide`, `ozone`, `dust`, `aerosol_optical_depth`, `uv_index`, `us_aqi` (stored in table `air_quality_raw`).
- **Archive Weather API (`archive-api.open-meteo.com/v1/archive`):** `temperature_2m`, `relative_humidity_2m`, `dew_point_2m`, `apparent_temperature`, `precipitation`, `pressure_msl`, `wind_speed_10m`, `wind_gusts_10m`, `cloud_cover`, `weather_code` (stored in table `weather_raw`).
- **SQLite Join Query:** `pd.read_sql_query()` joins `stations`, `air_quality_raw`, and `weather_raw` on `(station_id, observed_at)` and persists curated rows via `df.to_sql("hourly_observations", engine, if_exists="replace", index=False)`.

### 4.3 `validate_dataset(df)` — The 6 Data Quality Dimensions

| Dimension | Automated Rule Checks |
|---|---|
| **1. Accuracy** | Physical consistency: `pm2_5 <= pm10 * 1.15`, `dew_point_2m <= temperature_2m + 0.5`, `wind_gusts_10m >= wind_speed_10m - 0.5`. |
| **2. Completeness** | `df[REQUIRED_COLUMNS].isnull().sum().sum() == 0` after per-station time-ordered `ffill()`/`bfill()` and fallback median imputation. |
| **3. Consistency** | Standardized `station_name` via `.str.strip().str.title()`, strict `datetime64` timestamps, consistent metric units, mapped `region`/`climate_zone`. |
| **4. Validity** | Strict numeric dtypes (`float64`/`int64`), `station_id` in approved set via `.isin()`, physical ranges (`pm2_5 >= 0`, `pm10 >= 0`, `relative_humidity_2m` in `[0, 100]`, `cloud_cover` in `[0, 100]`, `temperature_2m` in `[-5, 55]`, `us_aqi >= 0`). *Note: Extreme `us_aqi > 500` dust-storm values (observed up to `2,361` in Gurugram) are flagged via `is_extreme_aqi_event` rather than dropped.* |
| **5. Uniqueness** | `df.duplicated(subset=["station_id", "observed_at"]).sum() == 0`. |
| **6. Timeliness** | Verified continuous hourly span `2025-12-01T00:00` → `2026-11-29T23:00` (8,736 hours per station) with ingestion timestamp recorded in `dataset_metadata.json`. |

### 4.4 Outlier Audit & `Quarantine Payload` Harness
- **Outlier Detection (Session 8):** Compute both **IQR (`[Q1 - 1.5*IQR, Q3 + 1.5*IQR]`)** and **Z-Score (`|Z| > 3`)** across `pm2_5`, `pm10`, `dust`, `carbon_monoxide`, and `us_aqi`. Genuine pollution/dust peaks are retained in `observations_clean_v1` with diagnostic outlier flags (`is_iqr_outlier`, `is_z_outlier`) and handled mathematically in Unit 3 via `np.log1p` / `StandardScaler`.
- **Quarantine Test Harness (`Quarantine Payload`):** Injects 6 real-world dirty defects into a test batch — missing sensor hours (`NaN`), duplicate composite keys, `" gurugram  "` whitespace/casing corruption, string `"Free"` in `pm2_5` (echoing Session 7's CampusMart case study), negative pollutant `-15.0`, and unknown station `"Mars"` — verifying `clean_and_validate()` isolates and reports every single fault cleanly.

---

## 5. EDA, Visualization, Dashboard & Ethics Specification (Unit 2)

1. **Automated EDA (Session 10):** Generate `reports/ydata_profile_report.html` via `ydata-profiling` (`ProfileReport`) and summarize structural warnings + train-vs-test distribution comparison.
2. **Statistical EDA & Static Plots (Sessions 13–16):**
   - Univariate center/spread/skew checks + `sns.histplot(..., kde=True)`.
   - Per-station boxplots (`sns.boxplot`) + scatter plots with `hue="station_name"` (`pm2_5` vs `us_aqi`, `wind_speed_10m` vs `pm2_5`).
   - Annotated Pearson correlation heatmap (`sns.heatmap(..., annot=True)`).
   - 4-season time-series decomposition + 24h & 168h rolling averages sorted strictly chronologically (`sort_values("observed_at")`).
3. **Executive Plotly HTML Dashboard (`reports/vayupulse_dashboard.html`) & Streamlit App (`app.py`) (Sessions 17–23):**
   - **Top-Left KPI Strip (5-Second Rule):** Total Observations (`52,416`), Overall `Severe Smog Alert` Rate (`%`), Peak Station & Max AQI (`Gurugram`, `2,361`), Champion Test F1 & PR-AUC.
   - **Panel 1:** 12-Month 7-Day Rolling Daily AQI Trend by `Monitoring Station` with dashed EPA `200` Alert Threshold line.
   - **Panel 2:** Zero-Baseline Horizontal Bar Chart of `Severe Smog Alert` Rate (%) by `Monitoring Station` (strictly starting at `0`, highlight crimson `#D62728` reserved for critical NCR alert bars).
   - **Panel 3:** Interactive Scatter (`wind_speed_10m` or `pm2_5` vs `us_aqi`) colored by `Monitoring Station` with rich `hover_data`.
   - **Panel 4:** Diurnal Hour × Month Risk Heatmap exposing morning/night thermal inversions & seasonal surges.
   - **Streamlit `app.py` Additions (BI Slicer Equivalent):** Sidebar slicers for `Monitoring Station`, `Season`, date range, interactive live `Champion Pipeline` inference form ("What-If 6h Smog Risk Predictor"), and `Advisory Bulletin` TF-IDF Keyword Explorer.
4. **Ethical Visualization & Bias Audit (Session 21):**
   - Enforce `range=[0, ...]` on all bar charts (zero truncated axes).
   - State sample size `n`, units (`µg/m³`, `km/h`, `%`, `US AQI`), source (`Open-Meteo`), and full 12-month range (zero cherry-picking).
   - Document spatial sampling bias (6 urban metro stations do not represent rural/industrial India).

---

## 6. Feature Engineering, Text Intelligence & Imbalance Specification (Unit 3)

### 6.1 Domain & Temporal Feature Engineering (`FeatureEngineer`)
- **Domain Physical Features:**
  - `pm25_pm10_ratio` = `pm2_5 / (pm10 + 1.0)` (combustion fine aerosols vs coarse dust)
  - `temp_dew_spread` = `temperature_2m - dew_point_2m` (boundary-layer fog/moisture proxy)
  - `wind_stagnation_index` = `1.0 / (wind_speed_10m + 1.0)` (dispersion capacity proxy)
  - `apparent_temp_delta` = `apparent_temperature - temperature_2m`
  - `gas_load_index` = weighted sum of normalized `carbon_monoxide`, `nitrogen_dioxide`, `sulphur_dioxide`
- **Datetime Extraction (`.dt`):** `year`, `month`, `day`, `hour`, `dayofweek`, `is_weekend`, `season`, plus `hour_sin` and `hour_cos`.
- **Past-Only Per-Station Temporal Features (`groupby("station_id")` after sort):**
  - Lags: `us_aqi_lag_1h`, `us_aqi_lag_6h`, `us_aqi_lag_24h`, `pm2_5_lag_1h`, `pm2_5_lag_6h`, `pm2_5_lag_24h`
  - Rolling Windows (`<= t` only): `us_aqi_roll_mean_6h`, `us_aqi_roll_std_6h`, `us_aqi_roll_mean_24h`, `pm2_5_roll_mean_6h`, `pm2_5_roll_mean_24h`, `wind_speed_roll_mean_6h`
  - Momentum: `us_aqi_delta_3h` = `us_aqi - us_aqi.shift(3)`

### 6.2 Encoding, Scaling & Mathematical Transforms (Sessions 26–28)
- **Notebook 3 Diagnostics:** Compare `LabelEncoder` vs `pd.get_dummies(drop_first=True)` (Dummy Variable Trap demonstration); compare `MinMaxScaler` vs `StandardScaler`; apply `np.log1p()` and `scipy.stats.boxcox(x + 1)` on right-skewed pollutants (`pm2_5`, `pm10`, `dust`, `carbon_monoxide`) and record exact before/after skewness reductions.
- **Production `ColumnTransformer`:** Numeric branch (`SimpleImputer(strategy="median")` → `StandardScaler()`) + Categorical branch (`SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore")`).

### 6.3 Decoupled Text Feature Engineering (`Advisory Bulletins`, Session 31, ADR-0003)
- Fetch/load 100 real Indian air-quality news headlines from Google News India RSS (`advisory_bulletins_raw_v1.json`).
- Clean headlines, compare `CountVectorizer(stop_words="english")` vs `TfidfVectorizer(stop_words="english")`, extract top-20 weighted pollution terms and station-mention frequencies, and prove zero connection/leakage with the hourly forecasting feature matrix `X`.

### 6.4 Class Imbalance Benchmark (Session 32, ADR-0001)
- Compare 4 strategies inside `imblearn.pipeline.Pipeline` on the chronological training fold only:
  1. No Resampling (Baseline)
  2. `RandomOverSampler(random_state=42)`
  3. `RandomUnderSampler(random_state=42)`
  4. `SMOTE(random_state=42)`
- Record exact before/after training class counts and compare Test Accuracy vs Recall, Precision, F1-Score, ROC-AUC, and PR-AUC.

---

## 7. Feature Selection, Dimensionality Reduction, MLflow, Serialization & Dask (Unit 4)

### 7.1 Feature Selection Comparison (Training Fold Only)
1. **Filter (`VarianceThreshold(0.01)` + Pairwise `|r| > 0.85`):** Drops near-constant features and upper-triangle multicollinear twins (e.g., `apparent_temperature` vs `temperature_2m`, overlapping lag twins).
2. **Wrapper (`RFE`):** `RFE(estimator=LogisticRegression(max_iter=1000, random_state=42), n_features_to_select=12)` inspecting `support_` and `ranking_`.
3. **Embedded (`RandomForestClassifier` + `SelectFromModel`):** `RandomForestClassifier(n_estimators=200, random_state=42)` extracting Gini `feature_importances_` and keeping features above `"median"`.

### 7.2 Dimensionality Reduction (`PCA`, `t-SNE`, `UMAP`)
- **PCA:** Fit `StandardScaler` → `PCA` on `X_train`, plot full scree curve (`explained_variance_ratio_` + cumulative sum), identify component count for ≥ 90% variance.
- **t-SNE & UMAP:** Run `TSNE(n_components=2, perplexity=30, random_state=42)` and `umap.UMAP(n_neighbors=15, random_state=42)` on a stratified 3,000-row standardized sample, plotting side-by-side 2D embeddings colored by `Monitoring Station` and by `Severe Smog Alert`.

### 7.3 Controlled 8-Run MLflow Experiment Matrix (`mlflow.set_experiment("VayuPulse_Severe_Smog_6h")`)

| Run Name | Classifier | Selection / Reduction | Train-Only Resampling |
|---|---|---|---|
| `01_logreg_baseline_no_smote` | `LogisticRegression` | All features | None |
| `02_logreg_smote` | `LogisticRegression` | All features | `SMOTE` |
| `03_rf_baseline_no_smote` | `RandomForestClassifier` | All features | None |
| `04_rf_smote_full` | `RandomForestClassifier` | All features | `SMOTE` |
| `05_rf_smote_filter` | `RandomForestClassifier` | Filter (`VT` + `\|r\| <= 0.85`) | `SMOTE` |
| `06_rf_smote_rfe` | `RandomForestClassifier` | Wrapper (`RFE`, top 12) | `SMOTE` |
| `07_rf_smote_embedded` | `RandomForestClassifier` | Embedded (`SelectFromModel`) | `SMOTE` |
| `08_logreg_smote_pca90` | `LogisticRegression` | `StandardScaler` → `PCA(0.90)` | `SMOTE` |

Every run logs: hyperparameters, `n_features_used`, `train_time_sec`, `accuracy`, `precision`, `recall`, `f1`, `roc_auc`, `pr_auc`, plus confusion-matrix/feature-importance PNG artifacts.

### 7.4 `Champion Pipeline` Serialization & Inference Verification (`joblib`)
- Promote the highest test-`F1` run (tie-breaker: `PR-AUC`) as `Champion Pipeline`.
- Persist fitted pipeline via `joblib.dump(champion, "models/champion_pipeline.joblib")` and companion metadata to `models/model_card.json`.
- Verify `joblib.load()` reproduces identical `.predict_proba()` outputs (`np.allclose`) and safely handles an unseen `Monitoring Station` label (`"Jaipur"`) via `OneHotEncoder(handle_unknown="ignore")`.

### 7.5 1,000,000-Row Dask Scalability Benchmark (`src/scalability_dask.py`)
- Deterministically replicate and jitter clean hourly telemetry across **8 partitioned CSV files** totaling **1,000,000 rows** inside `.gitignore`d `data/benchmark/`.
- Benchmark identical group aggregation + threshold filtering workload (`groupby("station_name")` mean/max/95th-like summary & severe count) on **Pandas** (eager RAM load) vs **Dask** (`dd.read_csv()` lazy graph + `.compute()`).
- Log wall-clock execution seconds and peak Python allocation (`tracemalloc`) to `reports/dask_benchmark_summary.csv` and `reports/figures/dask_benchmark.png`.

---

## 8. Conceptual-Only Course Extensions (Architecture & Viva Reference)

1. **Power BI / Tableau Integration (Session 22):** `data/processed/vayupulse.db` and `observations_clean_v1.parquet` serve directly as BI sources ("Get Data"); `app.py` dropdowns/date pickers demonstrate the exact interactive slicer model used in published corporate BI dashboards.
2. **Image & Multimedia Features (Session 34):** Future multimodal expansion can ingest daily satellite Aerosol Optical Depth (AOD) imagery via CNN encoders and roadside traffic-noise audio converted into Mel spectrograms as non-tabular predictors.
3. **PySpark Cluster Evolution (Session 45):** Scaling beyond 1M rows on a single laptop (e.g., 10,000 national CPCB IoT sensors streaming over 10 years ≈ 876M rows) replaces single-node `Dask` with distributed `SparkSession` ingestion, Spark SQL joins, and Spark MLlib pipelines.

---

## 9. Verification Suite (`pytest`) & ZOSIMA PDF Report Contract

- **Automated Tests (`tests/`):**
  - `test_validation.py`: All 6 `Quality Gate` rules pass on `observations_clean_v1`; all 6 injected defects in `Quarantine Payload` are caught.
  - `test_features_leakage.py`: `max(train_observed_at) < min(test_observed_at)` strictly holds; `severe_smog_next_6h` equals `t + 6h` `us_aqi >= 200` per station; lag/rolling values use `<= t` only; RSS TF-IDF matrix is decoupled from `X_train`/`X_test`.
  - `test_pipeline_serialization.py`: `champion_pipeline.joblib` loads cleanly, matches in-memory predictions (`np.allclose`), and handles an unseen `station_name` without crashing.
  - `test_end_to_end.py`: Verifies existence and non-empty schemas of all ZOSIMA artifacts (`vayupulse.db`, parquets, `vayupulse_dashboard.html`, `ydata_profile_report.html`, `mlflow_experiment_summary.csv`, `dask_benchmark_summary.csv`, `champion_pipeline.joblib`, PDF report).
- **Capstone PDF Report (`reports/VayuPulse_Capstone_Report_2601060038_Sagar.pdf`):**
  - Strictly `<= 25 MB` (target `3–8 MB`), containing all 7 required ZOSIMA sections with real project metrics, high-DPI figure screenshots, dashboard snapshots, test logs, and clear conclusions.
