---
status: accepted
---

# Dual-API Acquisition with Versioned Raw Snapshots and SQLite Storage

We ingest telemetry from two free, zero-authentication REST APIs (`Open-Meteo Air Quality API` and `Open-Meteo Archive Weather API`) joined with a `Monitoring Station` metadata CSV, persist immutable versioned raw snapshots alongside `dataset_metadata.json` under `data/raw/`, and load/join the relational tables inside a local SQLite database (`data/processed/vayupulse.db`) via SQLAlchemy (`create_engine`, `df.to_sql()`, `pd.read_sql_query()`), falling back deterministically to the committed raw snapshot whenever offline. Live-only execution risks failing during offline faculty grading or external API rate-limiting, whereas static CSVs alone would omit Unit 1's REST API ingestion (`requests`, status code checks, `pd.json_normalize()`) and SQL integration requirements.

## Considered Options

- **Live-only API calls on every execution**: Rejected because network outages, timeouts, or future API schema drift could break notebook reproduction during Viva or faculty evaluation.
- **Static flat CSV only**: Rejected because it fails to demonstrate live HTTP status validation, nested JSON normalization, and relational SQL round-trips covered in Unit 1 Sessions 3–4 and Session 12.

## Consequences

- The repository commits a compact raw snapshot (< 10 MB total) for guaranteed offline reproducibility out of the box.
- Passing `--refresh-live` on the ingestion CLI refreshes snapshots directly from the live REST APIs and logs updated provenance in `dataset_metadata.json`.
- Raw files in `data/raw/` are never overwritten in place; cleaned and ML-ready outputs live separately under `data/processed/` and `data/ml_ready/`.
