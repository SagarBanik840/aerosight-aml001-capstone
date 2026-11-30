---
status: accepted
---

# Chronological Train/Test Split and Train-Only Resampling

We split the 12-month `Hourly Observation` history (`2025-12-01` to `2026-11-29`, 52,416 rows) strictly chronologically 80/20—training on `2025-12-01` through `2026-09-18` (18.2% `Severe Smog Alert`) and testing on `2026-09-18` through `2026-11-29` (15.3% `Severe Smog Alert`)—and apply class resampling (`SMOTE`, `RandomOverSampler`, `RandomUnderSampler`) strictly inside `imblearn.pipeline.Pipeline` on training folds only. Hourly atmospheric series are strongly autocorrelated: random splits leak neighboring hours (`t - 1h`, `t + 1h`) across train and test, and pre-split `SMOTE` synthesizes training points by interpolating toward held-out test records, inflating validation accuracy artificially while failing in production.

## Considered Options

- **Random 80/20 stratified split**: Rejected because adjacent hours from the same smog episode land in both train and test sets, producing severe temporal leakage.
- **90-day Sep–Nov 2026 window**: Rejected because Gurugram alone exhibits drastic seasonal drift across a 90-day 80/20 split (26.2% train vs 48.6% test alert rate) and misses winter, summer dust, and monsoon regimes.
- **Pre-split SMOTE on the full dataset**: Rejected because synthetic interpolation leaks test distribution geometry into training.

## Consequences

- Test metrics reflect realistic forward-in-time generalization rather than inflated in-sample interpolation.
- Model evaluation prioritizes minority-class F1-Score, Recall, Precision, PR-AUC, and ROC-AUC over raw Accuracy.
- Lag (`t - 1h`, `t - 6h`, `t - 24h`) and rolling-window features are computed per `Monitoring Station` strictly over `<= t` before slicing the chronological split boundary (with edge rows dropped cleanly).
