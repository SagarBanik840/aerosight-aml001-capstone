"""Unit 4 Scalability Benchmark: 1,000,000-Row Partitioned Dask vs Pandas Comparison."""

from __future__ import annotations

import time
import tracemalloc
from pathlib import Path
from typing import Any

import dask.dataframe as dd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from vayupulse.config import (
    AQI_ALERT_THRESHOLD,
    DATA_BENCHMARK_DIR,
    DATA_PROCESSED_DIR,
    FIGURES_DIR,
    PRIMARY_NAVY,
    RANDOM_STATE,
    REPORTS_DIR,
    SLATE_GRAY,
)

BENCHMARK_COLS = [
    "station_id",
    "station_name",
    "region",
    "observed_at",
    "pm2_5",
    "pm10",
    "us_aqi",
    "wind_speed_10m",
    "temperature_2m",
]


def materialize_million_row_partitions(
    clean_df: pd.DataFrame,
    benchmark_dir: Path = DATA_BENCHMARK_DIR,
    target_rows: int = 1_000_000,
    n_partitions: int = 8,
) -> list[Path]:
    """Expand curated observations deterministically to 1M rows across partitioned CSVs."""
    benchmark_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(benchmark_dir.glob("part_*.csv"))
    if len(existing) == n_partitions:
        row_total = sum(sum(1 for _ in p.open("rb")) - 1 for p in existing)
        if row_total == target_rows:
            return existing

    for old in existing:
        old.unlink()

    base = clean_df[BENCHMARK_COLS].copy()
    repeats = (target_rows // len(base)) + 1
    rng = np.random.default_rng(RANDOM_STATE)

    expanded = pd.concat([base] * repeats, ignore_index=True).iloc[:target_rows].copy()
    # Add realistic small sensor jitter so partitions are not byte-identical
    expanded["pm2_5"] = np.clip(expanded["pm2_5"].to_numpy() + rng.normal(0.0, 0.8, target_rows), 0.0, None)
    expanded["us_aqi"] = np.clip(expanded["us_aqi"].to_numpy() + rng.normal(0.0, 1.5, target_rows), 0.0, None)
    expanded["severe_flag"] = (expanded["us_aqi"] >= AQI_ALERT_THRESHOLD).astype("int8")

    chunk_bounds = np.array_split(np.arange(target_rows), n_partitions)
    paths: list[Path] = []
    for idx, indices in enumerate(chunk_bounds):
        out_path = benchmark_dir / f"part_{idx}.csv"
        expanded.iloc[indices].to_csv(out_path, index=False)
        paths.append(out_path)
    return paths


def _benchmark_pandas(csv_paths: list[Path]) -> tuple[pd.DataFrame, float, float]:
    tracemalloc.start()
    t0 = time.perf_counter()
    df = pd.concat((pd.read_csv(p) for p in csv_paths), ignore_index=True)
    filtered = df[df["pm2_5"] > 35.0]
    summary = (
        filtered.groupby("station_name", observed=True)
        .agg(
            mean_aqi=("us_aqi", "mean"),
            max_pm25=("pm2_5", "max"),
            mean_wind=("wind_speed_10m", "mean"),
            severe_hours=("severe_flag", "sum"),
        )
        .sort_index()
    )
    elapsed = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return summary, elapsed, peak_bytes / (1024 * 1024)


def _benchmark_dask(benchmark_dir: Path) -> tuple[pd.DataFrame, float, float]:
    tracemalloc.start()
    t0 = time.perf_counter()
    ddf = dd.read_csv(
        str(benchmark_dir / "part_*.csv"),
        dtype={"station_id": "object", "station_name": "object", "region": "object", "observed_at": "object"},
    )
    filtered = ddf[ddf["pm2_5"] > 35.0]
    lazy_summary = filtered.groupby("station_name").agg(
        mean_aqi=("us_aqi", "mean"),
        max_pm25=("pm2_5", "max"),
        mean_wind=("wind_speed_10m", "mean"),
        severe_hours=("severe_flag", "sum"),
    )
    summary = lazy_summary.compute().sort_index()
    elapsed = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return summary, elapsed, peak_bytes / (1024 * 1024)


def run_dask_benchmark(
    target_rows: int = 1_000_000,
    n_partitions: int = 8,
) -> dict[str, Any]:
    """Run the 1,000,000-row Pandas vs Dask scalability benchmark and export chart + CSV."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    clean_df = pd.read_parquet(DATA_PROCESSED_DIR / "observations_clean_v1.parquet")
    csv_paths = materialize_million_row_partitions(
        clean_df, benchmark_dir=DATA_BENCHMARK_DIR, target_rows=target_rows, n_partitions=n_partitions
    )
    disk_mb = sum(p.stat().st_size for p in csv_paths) / (1024 * 1024)

    pd_res, pd_sec, pd_mem_mb = _benchmark_pandas(csv_paths)
    dd_res, dd_sec, dd_mem_mb = _benchmark_dask(DATA_BENCHMARK_DIR)

    # Verify numerical parity between Pandas eager and Dask lazy results
    for col in ["mean_aqi", "max_pm25", "mean_wind", "severe_hours"]:
        if not np.allclose(pd_res[col].to_numpy(), dd_res[col].to_numpy(), rtol=1e-4, atol=1e-4):
            raise AssertionError(f"Pandas vs Dask mismatch on column {col}")

    summary_df = pd.DataFrame(
        [
            {
                "engine": "Pandas (Eager Single-Thread)",
                "rows_processed": target_rows,
                "partitions": n_partitions,
                "csv_footprint_mb": round(disk_mb, 2),
                "wall_time_sec": round(pd_sec, 3),
                "peak_python_ram_mb": round(pd_mem_mb, 2),
                "parity_verified": True,
            },
            {
                "engine": "Dask DataFrame (Lazy Parallel .compute())",
                "rows_processed": target_rows,
                "partitions": n_partitions,
                "csv_footprint_mb": round(disk_mb, 2),
                "wall_time_sec": round(dd_sec, 3),
                "peak_python_ram_mb": round(dd_mem_mb, 2),
                "parity_verified": True,
            },
        ]
    )
    summary_df.to_csv(REPORTS_DIR / "dask_benchmark_summary.csv", index=False)

    # Plot side-by-side zero-baseline bar chart for Runtime and Peak Python RAM
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=200)
    engines = ["Pandas\n(Eager)", "Dask\n(Lazy .compute())"]
    colors = [SLATE_GRAY, PRIMARY_NAVY]

    bars0 = axes[0].bar(engines, [pd_sec, dd_sec], color=colors, width=0.52, edgecolor="black")
    axes[0].set_ylim(0, max(pd_sec, dd_sec) * 1.25)
    axes[0].set_ylabel("Wall-Clock Time (seconds)")
    axes[0].set_title(f"1M-Row Read + GroupBy Latency\n({n_partitions} CSV partitions, {disk_mb:.1f} MB)", fontweight="bold")
    axes[0].grid(axis="y", alpha=0.25)
    for bar, val in zip(bars0, [pd_sec, dd_sec]):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val, f"{val:.2f} s", ha="center", va="bottom", fontweight="bold")

    bars1 = axes[1].bar(engines, [pd_mem_mb, dd_mem_mb], color=colors, width=0.52, edgecolor="black")
    axes[1].set_ylim(0, max(pd_mem_mb, dd_mem_mb) * 1.25)
    axes[1].set_ylabel("Peak Traced Python Memory (MB)")
    axes[1].set_title("Peak Traced Allocation During Aggregation\n(Zero-Baseline Comparison)", fontweight="bold")
    axes[1].grid(axis="y", alpha=0.25)
    for bar, val in zip(bars1, [pd_mem_mb, dd_mem_mb]):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val, f"{val:.1f} MB", ha="center", va="bottom", fontweight="bold")

    fig.suptitle("Dask Lazy Partitioned Execution vs Eager Pandas on 1,000,000 Rows", fontsize=13, fontweight="bold", y=1.02)
    fig.text(
        0.5,
        -0.02,
        f"Source: Partitioned VayuPulse schema (n = {target_rows:,} rows). Numerical output parity verified via np.allclose.",
        ha="center",
        fontsize=8.5,
        color="#555555",
    )
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "16_dask_vs_pandas_benchmark.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    return {
        "summary": summary_df.to_dict(orient="records"),
        "aggregated_station_table": dd_res.round(2).to_dict(orient="index"),
    }
