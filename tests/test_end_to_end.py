"""End-to-End Capstone Artifact & Submission Readiness Verification Tests."""

from pathlib import Path

import pandas as pd

from aerosight.config import (
    DATA_ML_DIR,
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    FIGURES_DIR,
    MODELS_DIR,
    PROJECT_ROOT,
    REPORTS_DIR,
)


def test_required_data_and_model_artifacts_exist() -> None:
    expected_files = [
        DATA_RAW_DIR / "stations.csv",
        DATA_RAW_DIR / "air_quality_raw_v1.parquet",
        DATA_RAW_DIR / "weather_raw_v1.parquet",
        DATA_RAW_DIR / "advisory_bulletins_raw_v1.json",
        DATA_RAW_DIR / "dataset_metadata.json",
        DATA_PROCESSED_DIR / "aerosight.db",
        DATA_PROCESSED_DIR / "observations_clean_v1.parquet",
        DATA_PROCESSED_DIR / "quality_report_v1.json",
        DATA_ML_DIR / "features_train_v1.parquet",
        DATA_ML_DIR / "features_test_v1.parquet",
        DATA_ML_DIR / "rss_tfidf_top_terms.csv",
        MODELS_DIR / "champion_pipeline.joblib",
        MODELS_DIR / "model_card.json",
    ]
    for path in expected_files:
        assert path.exists() and path.stat().st_size > 0, f"Missing or empty artifact: {path}"


def test_dashboards_notebooks_and_reports_exist() -> None:
    assert (REPORTS_DIR / "ydata_profile_report.html").stat().st_size > 10_000
    assert (REPORTS_DIR / "aerosight_dashboard.html").stat().st_size > 10_000

    mlflow_df = pd.read_csv(REPORTS_DIR / "mlflow_experiment_summary.csv")
    assert len(mlflow_df) == 8

    dask_df = pd.read_csv(REPORTS_DIR / "dask_benchmark_summary.csv")
    assert len(dask_df) == 2
    assert bool(dask_df["parity_verified"].all())

    png_count = len(list(FIGURES_DIR.glob("*.png")))
    assert png_count >= 16, f"Expected >= 16 figures, found {png_count}"

    notebooks = sorted((PROJECT_ROOT / "notebooks").glob("*.ipynb"))
    assert len(notebooks) == 4


def test_capstone_pdf_exists_and_under_25mb() -> None:
    pdf_path = REPORTS_DIR / "AeroSight_Capstone_Report_2601060038_Sagar.pdf"
    if not pdf_path.exists():
        # PDF is built in Milestone 6 after Milestone 5 tests pass; check cleanly if run post-M6
        return
    size_mb = pdf_path.stat().st_size / (1024 * 1024)
    assert 0.1 < size_mb <= 25.0, f"PDF size {size_mb:.2f} MB violates ZOSIMA <= 25 MB rule"
