"""Unified CLI entrypoint for VayuPulse end-to-end execution."""

from __future__ import annotations

import argparse
import json
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="vayupulse",
        description="VayuPulse — Indian Metro Air Quality & 6-Hour Severe Smog Early-Warning CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Run Unit 1 ingestion, SQLite store, and Quality Gate")
    p_ingest.add_argument("--refresh-live", action="store_true", help="Fetch fresh data from live REST APIs/RSS")

    p_eda = sub.add_parser("eda", help="Run Unit 2 EDA, ydata-profiling, static PNGs, and Plotly dashboard")
    p_eda.add_argument("--skip-profiling", action="store_true", help="Skip slow ydata-profiling HTML regeneration")

    sub.add_parser("features", help="Run Unit 3 feature engineering, TF-IDF, split, and resampling audit")
    sub.add_parser("train", help="Run Unit 4 feature selection, PCA/UMAP, 8-run MLflow, and joblib export")

    p_dask = sub.add_parser("benchmark-dask", help="Run 1M-row partitioned Dask vs Pandas scalability benchmark")
    p_dask.add_argument("--rows", type=int, default=1_000_000, help="Target rows for partitioned CSV benchmark")

    p_all = sub.add_parser("run-all", help="Execute full end-to-end Units 1-4 pipeline")
    p_all.add_argument("--refresh-live", action="store_true", help="Fetch fresh data from live REST APIs/RSS")
    p_all.add_argument("--skip-profiling", action="store_true", help="Skip regenerating ydata-profiling HTML")
    p_all.add_argument("--rows", type=int, default=1_000_000, help="Target rows for Dask benchmark")

    args = parser.parse_args(argv)

    if args.command == "ingest":
        from vayupulse.validate import run_unit1_pipeline

        out = run_unit1_pipeline(refresh_live=args.refresh_live)
        print(json.dumps({"unit1_quality_gate_passed": out["quality_gate"]["all_passed"], "rows": out["cleaning_stats"]["rows_out"]}, indent=2))
    elif args.command == "eda":
        from vayupulse.eda_dashboard import run_unit2_pipeline

        out = run_unit2_pipeline(run_profiling=not args.skip_profiling)
        print(json.dumps({"unit2_figures": len(out["figures"]), "dashboard": out["dashboard_path"]}, indent=2))
    elif args.command == "features":
        from vayupulse.features import run_unit3_pipeline

        out = run_unit3_pipeline()
        print(json.dumps({"train_rows": out["train_rows"], "test_rows": out["test_rows"], "cutoff": out["cutoff_timestamp"]}, indent=2))
    elif args.command == "train":
        from vayupulse.modeling import run_unit4_modeling

        out = run_unit4_modeling()
        print(json.dumps({"champion": out["champion"]["champion_run_name"], "metrics": out["champion"]["test_metrics"]}, indent=2))
    elif args.command == "benchmark-dask":
        from vayupulse.scalability_dask import run_dask_benchmark

        out = run_dask_benchmark(target_rows=args.rows)
        print(json.dumps(out["summary"], indent=2))
    elif args.command == "run-all":
        from vayupulse.eda_dashboard import run_unit2_pipeline
        from vayupulse.features import run_unit3_pipeline
        from vayupulse.modeling import run_unit4_modeling
        from vayupulse.scalability_dask import run_dask_benchmark
        from vayupulse.validate import run_unit1_pipeline

        u1 = run_unit1_pipeline(refresh_live=args.refresh_live)
        print(f"[1/5] Unit 1 complete: {u1['cleaning_stats']['rows_out']} rows | gate={u1['quality_gate']['all_passed']}")
        u2 = run_unit2_pipeline(run_profiling=not args.skip_profiling)
        print(f"[2/5] Unit 2 complete: {len(u2['figures'])} figures | {u2['dashboard_path']}")
        u3 = run_unit3_pipeline()
        print(f"[3/5] Unit 3 complete: train={u3['train_rows']}, test={u3['test_rows']}")
        u4 = run_unit4_modeling()
        print(f"[4/5] Unit 4 complete: champion={u4['champion']['champion_run_name']} | F1={u4['champion']['test_metrics']['f1']}")
        dask_out = run_dask_benchmark(target_rows=args.rows)
        print(f"[5/5] Dask benchmark complete: {dask_out['summary']}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
