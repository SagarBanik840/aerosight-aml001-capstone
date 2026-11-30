---
status: accepted
---

# Decoupled Live RSS Corpus for Text Feature Engineering (BoW and TF-IDF)

We implement Unit 3 Session 31 (`CountVectorizer` Bag-of-Words vs `TfidfVectorizer` TF-IDF) on a real Indian air-quality `Advisory Bulletin` corpus fetched from Google News India RSS (100 live headlines from outlets such as *The Hindu*, *The New Indian Express*, and *Business Standard*), kept strictly decoupled from the hourly sensor classification feature matrix. Hourly environmental telemetry APIs do not emit per-hour human prose, and synthesizing synthetic text rules from current `us_aqi` or WMO weather codes would introduce artificial noise and direct target leakage.

## Considered Options

- **Synthetic per-hour advisory text derived from AQI/weather columns**: Rejected because engineered text strings computed from `us_aqi` duplicate numeric features artificially and leak label information.
- **Switching the entire Capstone to a text-only dataset (e.g., FDA recalls)**: Rejected because doing so sacrifices rich 12-month hourly time-series seasonality, lag/rolling dynamics, skewed pollutant distributions, and physical sensor multicollinearity.

## Consequences

- `CountVectorizer` vs `TfidfVectorizer` runs on 100% authentic Indian environmental news coverage with zero target leakage into the 6-hour forecasting pipeline.
- The resulting keyword weights and station-mention summaries power a dedicated Media Narrative & TF-IDF Explorer panel in Notebook 3 and the interactive Streamlit dashboard.
