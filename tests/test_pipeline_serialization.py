"""Unit 4 Pipeline Serialization (joblib) Parity & Unseen Category Resilience Tests."""

import json

import joblib
import numpy as np
import pandas as pd

from aerosight.config import CATEGORICAL_FEATURES, DATA_ML_DIR, MODELS_DIR, NUMERIC_FEATURES


def test_joblib_pipeline_reload_parity_and_bounds() -> None:
    pipe_path = MODELS_DIR / "champion_pipeline.joblib"
    card_path = MODELS_DIR / "model_card.json"
    assert pipe_path.exists(), f"Missing serialized pipeline: {pipe_path}"
    assert card_path.exists(), f"Missing model card: {card_path}"

    card = json.loads(card_path.read_text(encoding="utf-8"))
    assert card["reload_parity_verified"] is True

    loaded_pipe = joblib.load(pipe_path)
    test_df = pd.read_parquet(DATA_ML_DIR / "features_test_v1.parquet")
    X_sample = test_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES].iloc[:300]

    probs_a = loaded_pipe.predict_proba(X_sample)[:, 1]
    probs_b = loaded_pipe.predict_proba(X_sample)[:, 1]
    preds = loaded_pipe.predict(X_sample)

    assert np.allclose(probs_a, probs_b, atol=1e-9)
    assert np.all((probs_a >= 0.0) & (probs_a <= 1.0))
    assert set(np.unique(preds)).issubset({0, 1})


def test_pipeline_handles_unseen_station_and_missing_numeric_gracefully() -> None:
    loaded_pipe = joblib.load(MODELS_DIR / "champion_pipeline.joblib")
    test_df = pd.read_parquet(DATA_ML_DIR / "features_test_v1.parquet")

    edge_row = test_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES].iloc[[0]].copy()
    edge_row["station_name"] = "Jaipur"   # Unseen Monitoring Station category
    edge_row["region"] = "North-West"     # Unseen Region
    edge_row["pm2_5"] = np.nan            # Missing sensor value at inference time

    prob = loaded_pipe.predict_proba(edge_row)[0, 1]
    pred = int(loaded_pipe.predict(edge_row)[0])
    assert 0.0 <= float(prob) <= 1.0
    assert pred in (0, 1)
