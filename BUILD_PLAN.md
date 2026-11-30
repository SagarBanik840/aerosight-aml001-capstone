# Step-by-Step Build Plan — VayuPulse Capstone

**Platform:** `VayuPulse` — Indian Metro Air Quality & 6-Hour Severe Smog Early-Warning Platform  
**Course:** `AML001` — Data Handling, Visualization & Feature Engineering (BCA AI & DS, Sem I)  
**Target Spec:** [`SPEC.md`](./SPEC.md) | **Domain Terms:** [`GLOSSARY.md`](./GLOSSARY.md)

Every milestone produces runnable, tested deliverables, a clean Git commit (satisfying ZOSIMA's *"regular commits"* requirement), and a targeted **Viva Learning Checkpoint**.

---

## Milestone Overview

| Milestone | Scope & Course Unit Alignment | Planned Git Commit |
|---|---|---|
| **M0** | Repo hygiene, `GLOSSARY.md`, 3 ADRs, `SPEC.md`, `BUILD_PLAN.md` | `docs: initialize VayuPulse domain glossary, ADRs, spec, and build plan` |
| **M1** | `uv` environment + Unit 1 Ingestion, SQLite, 6-Dim Quality Gate, Quarantine & Notebook 1 | `feat(unit1): implement dual-API ingestion, SQLite store, quality gates, and Notebook 1` |
| **M2** | Unit 2 EDA, `ydata-profiling`, Static PNGs, Plotly HTML, Streamlit App & Notebook 2 | `feat(unit2): build EDA, ydata-profiling, Plotly dashboard, Streamlit app, and Notebook 2` |
| **M3** | Unit 3 Feature Engineering, Math Transforms, Lags/Rolling, Live RSS TF-IDF, Train-Only SMOTE & Notebook 3 | `feat(unit3): add domain/temporal/text feature engineering, SMOTE analysis, and Notebook 3` |
| **M4** | Unit 4 Filter/RFE/RF Selection, PCA/t-SNE/UMAP, 8-Run MLflow Matrix & `joblib` Champion | `feat(unit4): add feature selection, PCA/UMAP, 8-run MLflow tracking, and joblib pipeline` |
| **M5** | 1M-Row Dask Scalability Benchmark, Notebook 4, Unified CLI & Full `pytest` Suite | `feat(scale-test): add 1M-row Dask benchmark, Notebook 4, CLI, and pytest verification suite` |
| **M6** | ZOSIMA PDF Report (`<= 25 MB`) & Execution `README.md` | `docs(report): generate ZOSIMA Capstone PDF report and execution README` |
| **M7** | Private Viva 1 & 2 Defense Sheet + Final Pre-Submission Audit & GitHub Push | *(Final polish commit if needed + optional GitHub remote push)* |

---

## Milestone 0 — Repo Hygiene, Domain Glossary, ADRs, Spec & Build Plan *(Current)*

- **Goal:** Establish domain vocabulary, architectural trade-offs, full technical specification, and clean repository boundaries (protecting private portal screenshots outside Git).
- **Files Created/Moved:**
  - Moved `Question.png` and portal screenshots to `../reference/`
  - `.gitignore`, `GLOSSARY.md`, `docs/adr/0001..0003.md`, `SPEC.md`, `BUILD_PLAN.md`
- **Verification:**
  - Zero `.png` portal screenshots inside `Project/`
  - `GLOSSARY.md` contains zero implementation identifiers
  - `git log --oneline` shows clean initial commit on `main`
- **Commit:** `docs: initialize VayuPulse domain glossary, ADRs, spec, and build plan`

---

## Milestone 1 — Environment Setup & Unit 1 Data Engineering Pipeline

- **Goal & Unit Alignment:** Build the complete Unit 1 stack (`S1–S12`): `uv` isolated environment, live dual REST API acquisition (`Open-Meteo Air Quality` + `Archive Weather`) + live RSS acquisition + deterministic offline snapshot fallback, SQLAlchemy SQLite relational storage & SQL join, inspection summary, time-ordered cleaning, 6-dimension `Quality Gate`, IQR/Z-Score outlier flags, and the `Quarantine Payload` test harness.
- **Files Created:**
  - `pyproject.toml`, `requirements.txt` (pinned packages via `uv`)
  - `src/vayupulse/__init__.py`, `src/vayupulse/config.py`
  - `src/vayupulse/ingest.py` (`DataToolkit`)
  - `src/vayupulse/validate.py` (`validate_dataset`, outlier audit, `Quarantine Payload` harness)
  - `data/raw/stations.csv`, `air_quality_raw_v1.parquet`, `weather_raw_v1.parquet`, `advisory_bulletins_raw_v1.json`, `dataset_metadata.json`
  - `data/processed/vayupulse.db`, `observations_clean_v1.parquet`, `quality_report_v1.json`
  - `notebooks/01_unit1_acquisition_cleaning_validation.ipynb` (executed end-to-end with saved cell outputs)
  - `tests/test_validation.py`
- **Verification:**
  - Execute `Notebook 1` cleanly via `jupyter nbconvert --to notebook --execute --inplace`
  - Run `pytest tests/test_validation.py` → all Quality Gate & Quarantine Payload assertions pass (`52,416` rows, `0` required nulls, `0` duplicate keys, `6/6` corrupted defects caught)
  - Inspect `vayupulse.db` row counts via `pd.read_sql_query`
- **Commit:** `feat(unit1): implement dual-API ingestion, SQLite store, quality gates, and Notebook 1`
- **Viva Checkpoint:**
  1. *Why do we use `SQLAlchemy` + `SQLite` instead of keeping everything in raw CSVs?*
  2. *What is the difference between cleaning (`fillna`/`drop_duplicates`) and schema validation (`validate_dataset`), and why did we flag Gurugram's `us_aqi = 2,361` dust spike instead of deleting it?*
  3. *Compare IQR vs Z-Score on our skewed PM2.5/dust distribution.*

---

## Milestone 2 — Unit 2 Exploratory Data Analysis & Interactive Dashboards

- **Goal & Unit Alignment:** Implement full Unit 2 (`S13–S24`) automated profiling (`ydata-profiling`), uni/bi/multivariate statistics (`corr`, `groupby`, `crosstab`), publication-grade Matplotlib/Seaborn figures, standalone interactive Plotly HTML dashboard (`DashboardBuilder`), Streamlit BI-slicer app (`app.py`), and ethical visualization verification.
- **Files Created:**
  - `src/vayupulse/eda_dashboard.py` (`DashboardBuilder`)
  - `app.py` (Streamlit slicer dashboard + placeholder tab for Milestone 4 live inference & Milestone 3 TF-IDF explorer, wired progressively)
  - `reports/ydata_profile_report.html`
  - `reports/vayupulse_dashboard.html`
  - `reports/figures/` (`01_aqi_distribution_kde.png`, `02_station_aqi_boxplots.png`, `03_pm25_vs_aqi_hue.png`, `04_correlation_heatmap.png`, `05_12month_timeseries_ma.png`, `06_diurnal_seasonal_heatmap.png`, `07_station_alert_rates_bar.png`)
  - `notebooks/02_unit2_eda_visualization_dashboard.ipynb` (executed)
- **Verification:**
  - Execute `Notebook 2` end-to-end without warnings/errors
  - Verify `reports/ydata_profile_report.html`, `reports/vayupulse_dashboard.html`, and all 7 PNG files exist and render non-empty
  - Verify `app.py` launches headlessly without import/syntax errors (`streamlit` smoke check)
  - Audit all bar charts for `0` baseline and finding-based titles
- **Commit:** `feat(unit2): build EDA, ydata-profiling, Plotly dashboard, Streamlit app, and Notebook 2`
- **Viva Checkpoint:**
  1. *What did Anscombe's Quartet teach us, and what pattern did our Seaborn `hue="station_name"` scatter plot reveal that summary averages hid?*
  2. *Walk me through how your Plotly dashboard applies the 5-Second Rule, Top-Left Visual Hierarchy, and ethical visualization rules (Sessions 20–21).*
  3. *Why did we sort chronologically before plotting rolling averages, and what seasonal vs diurnal trends emerged across Gurugram, Delhi, and Bengaluru?*

---

## Milestone 3 — Unit 3 Feature Engineering, Text Intelligence & Train-Only Imbalance

- **Goal & Unit Alignment:** Build Unit 3 (`S25–S35`): domain features (`FeatureEngineer`), `.dt` calendar/cyclical features, past-only per-station lag & rolling windows, Label vs One-Hot (`drop_first=True`) comparison, MinMax vs Standard scaling comparison, `log1p` & `boxcox` skewness reduction, decoupled live RSS `CountVectorizer` vs `TfidfVectorizer` analysis, chronological 80/20 split, and train-only `ROS` / `RUS` / `SMOTE` imbalance evaluation.
- **Files Created:**
  - `src/vayupulse/features.py` (`FeatureEngineer`, `run_text_intelligence`, `chronological_split`)
  - `data/ml_ready/features_train_v1.parquet`, `features_test_v1.parquet`, `rss_tfidf_top_terms.csv`
  - `reports/figures/` (`08_math_transform_skewness.png`, `09_tfidf_top_keywords.png`, `10_smote_resampling_comparison.png`)
  - `notebooks/03_unit3_feature_engineering_text_imbalance.ipynb` (executed)
  - `tests/test_features_leakage.py`
  - Update `app.py` to activate the live `Advisory Bulletin` TF-IDF Explorer tab
- **Verification:**
  - Execute `Notebook 3` cleanly
  - Run `pytest tests/test_features_leakage.py` → passes chronological boundary (`max(train) < min(test)`), exact `t + 6h` target shift per station, past-only rolling/lag checks, and decoupled RSS corpus checks
- **Commit:** `feat(unit3): add domain/temporal/text feature engineering, SMOTE analysis, and Notebook 3`
- **Viva Checkpoint:**
  1. *Why does `np.log1p()` change skewness while `StandardScaler` does not, and why does `Box-Cox` fail if zeros/negatives exist?*
  2. *Why is `Accuracy` misleading on our 15–18% `Severe Smog Alert` target, and why MUST `SMOTE` run strictly inside the training fold after splitting?*
  3. *Why did we decouple Google News RSS `TfidfVectorizer` from the hourly forecast matrix instead of generating text per hour?*

---

## Milestone 4 — Unit 4 Selection, PCA/t-SNE/UMAP, 8-Run MLflow & `joblib` Serialization

- **Goal & Unit Alignment:** Implement Unit 4 (`S36–S44`): Filter (`VarianceThreshold` + `|r| > 0.85`), Wrapper (`RFE` with `support_` & `ranking_`), and Embedded (`RandomForest` `feature_importances_` + `SelectFromModel`) selection on training data; standardized `PCA` scree plot + `t-SNE` & `UMAP` 2D cluster plots; controlled 8-run `MLflow` tracking matrix (`VayuPulse_Severe_Smog_6h`); `Champion Pipeline` promotion and `joblib` serialization + verification.
- **Files Created:**
  - `src/vayupulse/modeling.py`
  - `models/champion_pipeline.joblib`, `models/model_card.json`
  - `reports/mlflow_experiment_summary.csv`
  - `reports/figures/` (`11_feature_selection_comparison.png`, `12_pca_scree_plot.png`, `13_tsne_umap_clusters.png`, `14_mlflow_8run_comparison.png`, `15_champion_confusion_pr_curve.png`)
  - `tests/test_pipeline_serialization.py`
  - Update `app.py` to activate live inference via `models/champion_pipeline.joblib`
- **Verification:**
  - Execute modeling pipeline → verify all 8 runs logged in MLflow (`mlruns/`) and exported to `reports/mlflow_experiment_summary.csv`
  - Run `pytest tests/test_pipeline_serialization.py` → verifies `joblib.load()` matches in-memory predictions (`np.allclose`) and survives an unseen `Monitoring Station` (`"Jaipur"`)
- **Commit:** `feat(unit4): add feature selection, PCA/UMAP, 8-run MLflow tracking, and joblib pipeline`
- **Viva Checkpoint:**
  1. *Compare Filter, Wrapper (`RFE`), and Embedded (`RandomForest`) selection in speed, model-awareness, and which features survived in VayuPulse.*
  2. *Contrast PCA vs Feature Selection vs t-SNE/UMAP — why must we standardize before PCA, and why can't scikit-learn's `TSNE` transform brand-new inference points?*
  3. *Why did we serialize the entire `ColumnTransformer` + model with `joblib` instead of `pickle`?*

---

## Milestone 5 — 1M-Row Dask Benchmark, Notebook 4, Unified CLI & Full `pytest` Suite

- **Goal & Unit Alignment:** Complete Unit 4 (`S45` & Lab 4) scalability benchmarking (`Dask` vs `Pandas` on 1,000,000 partitioned rows), finalize `Notebook 4`, wire the single reproducible CLI (`python -m vayupulse.cli run-all`), and run the full end-to-end test suite.
- **Files Created:**
  - `src/vayupulse/scalability_dask.py`, `src/vayupulse/cli.py`
  - `reports/dask_benchmark_summary.csv`, `reports/figures/16_dask_vs_pandas_benchmark.png`
  - `notebooks/04_unit4_selection_pipelines_mlflow_dask.ipynb` (executed)
  - `tests/test_end_to_end.py`
- **Verification:**
  - Run `python -m vayupulse.cli run-all --skip-live` (full deterministic pipeline from raw snapshot to artifacts)
  - Execute `Notebook 4` cleanly
  - Run full `pytest -v` across all 4 test files → 100% pass, zero skipped tests
- **Commit:** `feat(scale-test): add 1M-row Dask benchmark, Notebook 4, CLI, and pytest verification suite`
- **Viva Checkpoint:**
  1. *Explain lazy evaluation (`.compute()`) in Dask and what your 1M-row benchmark measured for latency and memory vs Pandas.*
  2. *When would VayuPulse migrate from single-node Dask to PySpark?*

---

## Milestone 6 — ZOSIMA Capstone PDF Report (`<= 25 MB`) & Polished `README.md`

- **Goal & ZOSIMA Alignment:** Author the complete, visually crisp `README.md` (with exact execution commands, Colab/local instructions, and architecture overview) and compile the single submission PDF (`reports/VayuPulse_Capstone_Report_2601060038_Sagar.pdf`) covering all 7 mandatory ZOSIMA sections with real tables, code snippets, high-DPI charts, dashboard screenshots, and test results.
- **Files Created/Updated:**
  - `README.md`
  - `reports/VayuPulse_Capstone_Report_2601060038_Sagar.pdf`
- **Verification:**
  - Verify PDF file size (`<= 25 MB`, target `2–8 MB`), inspect rendered PDF pages visually (`pdftoppm` + `read_file`) to confirm zero overlapping tables, clipped plots, or orphan headings
  - Verify every path and command in `README.md` matches the actual repo
- **Commit:** `docs(report): generate ZOSIMA Capstone PDF report and execution README`

---

## Milestone 7 — Viva 1 & 2 Defense Sheet, Pre-Submission Audit & Optional GitHub Push

- **Goal:** Build Sagar's private **`../VIVA_DEFENSE_GUIDE.md`** (populated with exact project metrics, MLflow numbers, Dask timings, and sharp answers to Unit 1–4 Viva + End-Term case-study questions), perform a final pre-submission ZOSIMA checklist audit, and push to GitHub once you confirm your repository URL/visibility.
- **Files Created (Outside Repo):**
  - `/home/sagar/Projects/Zosima/Data Visualization/CapStone_Project/VIVA_DEFENSE_GUIDE.md`
- **Verification:**
  - Confirm repo total size (< 25 MB, compact sample data), zero sensitive portal screenshots inside `Project/`, clean `git status`, `pytest -v` still green, and user confirmation before `git push` / `gh repo create`.
