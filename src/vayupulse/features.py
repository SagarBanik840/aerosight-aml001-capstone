"""Unit 3 Feature Engineering, Mathematical Transforms, RSS TF-IDF, and Train-Only Resampling."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, OneHotEncoder, StandardScaler

from vayupulse.config import (
    ALERT_RED,
    ALLOWED_STATION_NAMES,
    AQI_ALERT_THRESHOLD,
    CATEGORICAL_FEATURES,
    DATA_ML_DIR,
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    FIGURES_DIR,
    FORECAST_HORIZON_HOURS,
    NUMERIC_FEATURES,
    PRIMARY_NAVY,
    RANDOM_STATE,
    REPORTS_DIR,
    SLATE_GRAY,
    TARGET_COL,
    TRAIN_FRACTION,
)


def _season_from_month(month: int) -> str:
    if month in (12, 1, 2):
        return "Winter"
    if month in (3, 4, 5):
        return "Pre-Monsoon"
    if month in (6, 7, 8, 9):
        return "Monsoon"
    return "Post-Monsoon"


class FeatureEngineer:
    """Unit 3 Feature Engineering Pipeline (Domain, Datetime, Past-Only Lags, Text & Imbalance)."""

    def __init__(
        self,
        horizon_hours: int = FORECAST_HORIZON_HOURS,
        alert_threshold: float = AQI_ALERT_THRESHOLD,
    ) -> None:
        self.horizon_hours = horizon_hours
        self.alert_threshold = alert_threshold

    def engineer_features(self, clean_df: pd.DataFrame) -> pd.DataFrame:
        """Create domain, calendar, cyclical, and strictly past per-station features + target."""
        df = clean_df.copy()
        df["observed_at"] = pd.to_datetime(df["observed_at"])
        df = df.sort_values(["station_id", "observed_at"]).reset_index(drop=True)

        # 1. Domain physical & dispersion features (fixed physical weights => zero leakage)
        df["pm25_pm10_ratio"] = df["pm2_5"] / (df["pm10"] + 1.0)
        df["temp_dew_spread"] = df["temperature_2m"] - df["dew_point_2m"]
        df["wind_stagnation_index"] = 1.0 / (df["wind_speed_10m"] + 1.0)
        df["apparent_temp_delta"] = df["apparent_temperature"] - df["temperature_2m"]
        df["gas_load_index"] = (
            (df["carbon_monoxide"] / 1000.0)
            + (df["nitrogen_dioxide"] / 50.0)
            + (df["sulphur_dioxide"] / 50.0)
        )

        # 2. Calendar & cyclical datetime features (.dt accessor, Session 29)
        df["year"] = df["observed_at"].dt.year
        df["month"] = df["observed_at"].dt.month
        df["day"] = df["observed_at"].dt.day
        df["hour"] = df["observed_at"].dt.hour
        df["dayofweek"] = df["observed_at"].dt.dayofweek
        df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
        df["season"] = df["month"].map(_season_from_month)
        df["hour_sin"] = np.sin(2.0 * np.pi * df["hour"] / 24.0)
        df["hour_cos"] = np.cos(2.0 * np.pi * df["hour"] / 24.0)

        # 3. Strictly past per-station temporal memory features (Session 30)
        grp = df.groupby("station_id", group_keys=False)
        for lag in (1, 6, 24):
            df[f"us_aqi_lag_{lag}h"] = grp["us_aqi"].shift(lag)
            df[f"pm2_5_lag_{lag}h"] = grp["pm2_5"].shift(lag)

        df["us_aqi_roll_mean_6h"] = grp["us_aqi"].transform(lambda s: s.rolling(6, min_periods=6).mean())
        df["us_aqi_roll_std_6h"] = grp["us_aqi"].transform(lambda s: s.rolling(6, min_periods=6).std(ddof=0))
        df["us_aqi_roll_mean_24h"] = grp["us_aqi"].transform(lambda s: s.rolling(24, min_periods=24).mean())
        df["pm2_5_roll_mean_6h"] = grp["pm2_5"].transform(lambda s: s.rolling(6, min_periods=6).mean())
        df["pm2_5_roll_mean_24h"] = grp["pm2_5"].transform(lambda s: s.rolling(24, min_periods=24).mean())
        df["wind_speed_roll_mean_6h"] = grp["wind_speed_10m"].transform(lambda s: s.rolling(6, min_periods=6).mean())
        df["us_aqi_delta_3h"] = df["us_aqi"] - grp["us_aqi"].shift(3)

        # 4. Supervised Target at t + horizon_hours (per station, strictly future outcome)
        df["target_aqi_t_plus_6h"] = grp["us_aqi"].shift(-self.horizon_hours)
        valid_rows = df["target_aqi_t_plus_6h"].notna() & df["us_aqi_lag_24h"].notna()
        df = df.loc[valid_rows].copy().reset_index(drop=True)
        df[TARGET_COL] = (df["target_aqi_t_plus_6h"] >= self.alert_threshold).astype(int)

        return df

    @staticmethod
    def chronological_split(
        featured_df: pd.DataFrame, train_fraction: float = TRAIN_FRACTION
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
        """Split strictly chronologically across Monitoring Stations (ADR-0001)."""
        unique_ts = np.sort(featured_df["observed_at"].unique())
        cutoff_idx = int(len(unique_ts) * train_fraction)
        cutoff_ts = pd.Timestamp(unique_ts[cutoff_idx])

        train_df = featured_df.loc[featured_df["observed_at"] < cutoff_ts].copy().reset_index(drop=True)
        test_df = featured_df.loc[featured_df["observed_at"] >= cutoff_ts].copy().reset_index(drop=True)
        assert train_df["observed_at"].max() < test_df["observed_at"].min()
        return train_df, test_df, cutoff_ts

    @staticmethod
    def compare_encoding_and_scaling(train_df: pd.DataFrame) -> dict[str, Any]:
        """Demonstrate Session 26 Encoding (Label vs One-Hot drop_first) & Session 27 Scaling."""
        sample_cat = train_df[["station_name"]].copy()
        le = LabelEncoder()
        le_vals = le.fit_transform(sample_cat["station_name"])
        ohe_drop = pd.get_dummies(sample_cat, columns=["station_name"], drop_first=True)
        ohe_full = pd.get_dummies(sample_cat, columns=["station_name"], drop_first=False)

        scale_cols = ["pm2_5", "us_aqi", "wind_speed_10m", "temperature_2m"]
        mm = MinMaxScaler().fit_transform(train_df[scale_cols])
        ss = StandardScaler().fit_transform(train_df[scale_cols])
        return {
            "label_encoding_classes": {cls: int(idx) for idx, cls in enumerate(le.classes_)},
            "label_encoded_unique_ints": int(len(np.unique(le_vals))),
            "one_hot_full_cols": int(ohe_full.shape[1]),
            "one_hot_drop_first_cols": int(ohe_drop.shape[1]),
            "dummy_trap_col_names_dropped_one": list(ohe_drop.columns),
            "minmax_range_check": {
                col: [round(float(mm[:, i].min()), 3), round(float(mm[:, i].max()), 3)]
                for i, col in enumerate(scale_cols)
            },
            "standard_scaler_mean_std": {
                col: [round(float(ss[:, i].mean()), 4), round(float(ss[:, i].std()), 4)]
                for i, col in enumerate(scale_cols)
            },
        }

    @staticmethod
    def compare_math_transforms(
        train_df: pd.DataFrame, out_fig: Path | None = None
    ) -> list[dict[str, Any]]:
        """Compare Raw vs np.log1p() vs scipy.stats.boxcox() skewness reduction (Session 28)."""
        cols = ["pm2_5", "pm10", "dust", "carbon_monoxide"]
        results: list[dict[str, Any]] = []

        fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), dpi=200)
        axes_flat = axes.ravel()
        for idx, col in enumerate(cols):
            raw = train_df[col].to_numpy(dtype=float)
            log_t = np.log1p(raw)
            # Box-Cox requires strictly positive values (> 0)
            bc_t, best_lam = stats.boxcox(raw + 1.0)
            raw_skew = float(pd.Series(raw).skew())
            log_skew = float(pd.Series(log_t).skew())
            bc_skew = float(pd.Series(bc_t).skew())
            results.append(
                {
                    "feature": col,
                    "raw_skewness": round(raw_skew, 3),
                    "log1p_skewness": round(log_skew, 3),
                    "boxcox_skewness": round(bc_skew, 3),
                    "boxcox_lambda": round(float(best_lam), 4),
                }
            )
            ax = axes_flat[idx]
            ax.hist(
                (raw - raw.mean()) / (raw.std() + 1e-8),
                bins=45,
                alpha=0.45,
                label=f"Raw Z (skew={raw_skew:.2f})",
                color=SLATE_GRAY,
                density=True,
            )
            ax.hist(
                (log_t - log_t.mean()) / (log_t.std() + 1e-8),
                bins=45,
                alpha=0.50,
                label=f"log1p Z (skew={log_skew:.2f})",
                color=PRIMARY_NAVY,
                density=True,
            )
            ax.hist(
                (bc_t - bc_t.mean()) / (bc_t.std() + 1e-8),
                bins=45,
                alpha=0.45,
                label=f"Box-Cox λ={best_lam:.2f} (skew={bc_skew:.2f})",
                color="#009E73",
                density=True,
            )
            ax.set_xlim(-4, 6)
            ax.set_title(f"{col}: Skewness Drops From {raw_skew:.2f} -> {log_skew:.2f} / {bc_skew:.2f}", fontweight="bold")
            ax.set_xlabel("Standardized Value (Z-units)")
            ax.set_ylabel("Density")
            ax.legend(fontsize=8)

        fig.suptitle("Mathematical Transformations Tame Heavy Right-Skew in Pollutant Distributions (Train Split)", fontweight="bold", y=1.01)
        plt.tight_layout()
        target_fig = out_fig or (FIGURES_DIR / "08_math_transform_skewness.png")
        target_fig.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target_fig, dpi=200, bbox_inches="tight")
        plt.close(fig)
        return results


def run_text_intelligence(
    bulletins_path: Path = DATA_RAW_DIR / "advisory_bulletins_raw_v1.json",
    out_csv: Path = DATA_ML_DIR / "rss_tfidf_top_terms.csv",
    out_fig: Path = FIGURES_DIR / "09_tfidf_top_keywords.png",
) -> dict[str, Any]:
    """Compare CountVectorizer (BoW) vs TfidfVectorizer on decoupled Advisory Bulletins (ADR-0003)."""
    bulletins = json.loads(bulletins_path.read_text(encoding="utf-8"))
    titles = [b["title"] for b in bulletins if b.get("title")]

    # Remove publisher suffixes like " - The Hindu" before vectorizing
    cleaned_titles = [t.rsplit(" - ", 1)[0].strip() for t in titles]

    cv = CountVectorizer(stop_words="english", max_features=300, ngram_range=(1, 2))
    bow_mat = cv.fit_transform(cleaned_titles)
    bow_terms = cv.get_feature_names_out()
    bow_sums = np.asarray(bow_mat.sum(axis=0)).ravel()

    tfidf = TfidfVectorizer(stop_words="english", max_features=300, ngram_range=(1, 2))
    tfidf_mat = tfidf.fit_transform(cleaned_titles)
    tfidf_terms = tfidf.get_feature_names_out()
    tfidf_means = np.asarray(tfidf_mat.mean(axis=0)).ravel()

    bow_lookup = dict(zip(bow_terms, bow_sums))
    summary_df = (
        pd.DataFrame(
            {
                "term": tfidf_terms,
                "mean_tfidf_weight": tfidf_means,
                "bow_raw_count": [int(bow_lookup.get(t, 0)) for t in tfidf_terms],
            }
        )
        .sort_values("mean_tfidf_weight", ascending=False)
        .head(20)
        .reset_index(drop=True)
    )
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(out_csv, index=False)

    station_mentions = {
        stn: sum(1 for t in cleaned_titles if stn.lower() in t.lower())
        for stn in ALLOWED_STATION_NAMES
    }

    # Plot top 15 TF-IDF terms (zero-baseline bar)
    top15 = summary_df.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10.0, 5.2), dpi=200)
    bars = ax.barh(top15["term"], top15["mean_tfidf_weight"], color=PRIMARY_NAVY, edgecolor="black", height=0.65)
    ax.set_xlim(0, float(top15["mean_tfidf_weight"].max()) * 1.2)
    for bar, val in zip(bars, top15["mean_tfidf_weight"]):
        ax.text(val + 0.002, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=8.5)
    ax.set_title(
        f"TF-IDF Highlights High-Signal Air-Quality Terms Across {len(cleaned_titles)} Live Indian Advisory Bulletins",
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Mean TF-IDF Weight (Zero-Baseline Scale)")
    ax.set_ylabel("Term / Bigram")
    fig.text(
        0.5,
        -0.02,
        "Source: Google News India RSS (Decoupled Text Module — ADR-0003; zero linkage to forecast matrix X).",
        ha="center",
        fontsize=8.5,
        color="#555555",
    )
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, dpi=200, bbox_inches="tight")
    plt.close(fig)

    return {
        "bulletins_analyzed": len(cleaned_titles),
        "bow_vocab_size": int(len(bow_terms)),
        "tfidf_vocab_size": int(len(tfidf_terms)),
        "top_terms": summary_df.head(10).to_dict(orient="records"),
        "station_mentions": station_mentions,
    }


def _make_base_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                NUMERIC_FEATURES,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


def compare_resampling_strategies(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    out_fig: Path = FIGURES_DIR / "10_smote_resampling_comparison.png",
) -> list[dict[str, Any]]:
    """Benchmark No-Resampling vs ROS vs RUS vs SMOTE strictly on Train inside Pipeline (ADR-0001)."""
    X_train = train_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y_train = train_df[TARGET_COL].to_numpy()
    X_test = test_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y_test = test_df[TARGET_COL].to_numpy()

    strategies = [
        ("No Resampling (Baseline)", None),
        ("RandomOverSampler (Train Only)", RandomOverSampler(random_state=RANDOM_STATE)),
        ("RandomUnderSampler (Train Only)", RandomUnderSampler(random_state=RANDOM_STATE)),
        ("SMOTE (Train Only)", SMOTE(random_state=RANDOM_STATE)),
    ]

    records: list[dict[str, Any]] = []
    for name, sampler in strategies:
        prep = _make_base_preprocessor()
        if sampler is None:
            pipe = Pipeline([("prep", prep), ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))])
            train_counts = {int(k): int(v) for k, v in zip(*np.unique(y_train, return_counts=True))}
        else:
            pipe = ImbPipeline(
                [
                    ("prep", prep),
                    ("sampler", sampler),
                    ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
                ]
            )
            X_tmp = prep.fit_transform(X_train)
            _, y_res = sampler.fit_resample(X_tmp, y_train)
            train_counts = {int(k): int(v) for k, v in zip(*np.unique(y_res, return_counts=True))}

        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        records.append(
            {
                "strategy": name,
                "train_neg_0": train_counts.get(0, 0),
                "train_pos_1": train_counts.get(1, 0),
                "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
                "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
                "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
                "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
                "pr_auc": round(float(average_precision_score(y_test, y_prob)), 4),
            }
        )

    res_df = pd.DataFrame(records)
    fig, ax = plt.subplots(figsize=(10.2, 5.0), dpi=200)
    x = np.arange(len(res_df))
    w = 0.20
    ax.bar(x - 1.5 * w, res_df["accuracy"], width=w, label="Accuracy", color=SLATE_GRAY)
    ax.bar(x - 0.5 * w, res_df["precision"], width=w, label="Precision", color="#56B4E9")
    ax.bar(x + 0.5 * w, res_df["recall"], width=w, label="Recall", color=ALERT_RED)
    ax.bar(x + 1.5 * w, res_df["f1"], width=w, label="F1-Score", color=PRIMARY_NAVY)
    ax.set_ylim(0, 1.10)  # Zero-baseline enforced
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace(" (", "\n(") for s in res_df["strategy"]], rotation=0, ha="center")
    ax.set_ylabel("Chronological Test Score (0.0 – 1.0)")
    ax.set_title(
        "Train-Only SMOTE Boosts Severe-Smog Recall Without Inflating Metrics via Leakage",
        fontweight="bold",
        pad=12,
    )
    ax.legend(ncol=4, loc="upper center")
    ax.grid(axis="y", alpha=0.25)
    fig.text(
        0.5,
        -0.06,
        "Evaluated on strict chronological future Test split (Sep–Nov 2026). All samplers applied to Training fold only.",
        ha="center",
        fontsize=8.5,
        color="#555555",
    )
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, dpi=200, bbox_inches="tight")
    plt.close(fig)

    return records


def run_unit3_pipeline() -> dict[str, Any]:
    """Execute full Unit 3 feature engineering, text TF-IDF, split, and resampling diagnostics."""
    DATA_ML_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    clean_df = pd.read_parquet(DATA_PROCESSED_DIR / "observations_clean_v1.parquet")
    fe = FeatureEngineer()
    featured_df = fe.engineer_features(clean_df)
    train_df, test_df, cutoff_ts = fe.chronological_split(featured_df, train_fraction=TRAIN_FRACTION)

    train_df.to_parquet(DATA_ML_DIR / "features_train_v1.parquet", index=False)
    test_df.to_parquet(DATA_ML_DIR / "features_test_v1.parquet", index=False)

    enc_scale_info = fe.compare_encoding_and_scaling(train_df)
    math_info = fe.compare_math_transforms(train_df)
    text_info = run_text_intelligence()
    resampling_info = compare_resampling_strategies(train_df, test_df)

    report = {
        "rows_engineered": int(len(featured_df)),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "cutoff_timestamp": str(cutoff_ts),
        "train_positive_rate_pct": round(100.0 * float(train_df[TARGET_COL].mean()), 2),
        "test_positive_rate_pct": round(100.0 * float(test_df[TARGET_COL].mean()), 2),
        "encoding_scaling_diagnostics": enc_scale_info,
        "math_transform_skewness": math_info,
        "text_intelligence": text_info,
        "resampling_benchmark": resampling_info,
    }
    (REPORTS_DIR / "unit3_feature_report_v1.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8"
    )
    return report
