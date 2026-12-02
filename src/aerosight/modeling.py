"""Unit 4 Feature Selection, Dimensionality Reduction, 8-Run MLflow Tracking, and Joblib Pipeline."""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
import umap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, SelectFromModel, VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import (
    PrecisionRecallDisplay,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from aerosight.config import (
    ALERT_RED,
    CATEGORICAL_FEATURES,
    DATA_ML_DIR,
    DATA_PROCESSED_DIR,
    FIGURES_DIR,
    MLFLOW_TRACKING_URI,
    MODELS_DIR,
    NUMERIC_FEATURES,
    PRIMARY_NAVY,
    RANDOM_STATE,
    REPORTS_DIR,
    SLATE_GRAY,
    STATION_COLORS,
    TARGET_COL,
)
from aerosight.eda_dashboard import DashboardBuilder


class CorrelationFilter(BaseEstimator, TransformerMixin):
    """Drop redundant correlated features above |r| > threshold (fit strictly on training data)."""

    def __init__(self, threshold: float = 0.85) -> None:
        self.threshold = threshold

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "CorrelationFilter":
        arr = np.asarray(X, dtype=float)
        if arr.shape[1] <= 1:
            self.keep_mask_ = np.ones(arr.shape[1], dtype=bool)
            return self

        corr = np.corrcoef(arr, rowvar=False)
        corr = np.nan_to_num(np.abs(corr), nan=0.0)
        upper = np.triu(corr, k=1)
        drop_cols = np.any(upper > self.threshold, axis=0)
        self.keep_mask_ = ~drop_cols
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        return arr[:, self.keep_mask_]

    def get_support(self) -> np.ndarray:
        return self.keep_mask_


def build_preprocessor() -> ColumnTransformer:
    """Construct leak-proof ColumnTransformer routing numeric and categorical pipelines."""
    num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUMERIC_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ]
    )


def _clean_feature_name(raw_name: str) -> str:
    return raw_name.removeprefix("num__").removeprefix("cat__")


def run_feature_selection_audit(train_df: pd.DataFrame) -> dict[str, Any]:
    """Compare Filter (VT + Corr), Wrapper (RFE), and Embedded (RF) on Training split only."""
    X_train = train_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y_train = train_df[TARGET_COL].to_numpy()

    prep = build_preprocessor()
    X_proc = prep.fit_transform(X_train)
    feat_names = [_clean_feature_name(c) for c in prep.get_feature_names_out()]

    # 1. Filter: VarianceThreshold + CorrelationFilter
    vt = VarianceThreshold(threshold=0.01)
    X_vt = vt.fit_transform(X_proc)
    vt_names = [n for n, keep in zip(feat_names, vt.get_support()) if keep]

    cf = CorrelationFilter(threshold=0.85)
    cf.fit(X_vt)
    filter_selected = [n for n, keep in zip(vt_names, cf.get_support()) if keep]

    # 2. Wrapper: RFE with LogisticRegression
    rfe = RFE(
        estimator=LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        n_features_to_select=12,
        step=2,
    )
    rfe.fit(X_proc, y_train)
    rfe_selected = [n for n, keep in zip(feat_names, rfe.support_) if keep]
    rfe_ranking = {n: int(r) for n, r in zip(feat_names, rfe.ranking_)}

    # 3. Embedded: RandomForest feature_importances_ + SelectFromModel
    rf = RandomForestClassifier(
        n_estimators=150,
        max_depth=14,
        min_samples_leaf=5,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    rf.fit(X_proc, y_train)
    sfm = SelectFromModel(rf, prefit=True, threshold="median")
    embedded_selected = [n for n, keep in zip(feat_names, sfm.get_support()) if keep]

    imp_df = (
        pd.DataFrame(
            {
                "feature": feat_names,
                "rf_importance": rf.feature_importances_,
                "in_filter": [f in filter_selected for f in feat_names],
                "in_rfe": [f in rfe_selected for f in feat_names],
                "in_embedded": [f in embedded_selected for f in feat_names],
                "rfe_rank": [rfe_ranking[f] for f in feat_names],
            }
        )
        .sort_values("rf_importance", ascending=False)
        .reset_index(drop=True)
    )

    # Plot top 15 Random Forest importances + selection overlap markers
    top15 = imp_df.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10.5, 5.8), dpi=200)
    colors = [ALERT_RED if ("aqi" in f or "pm2_5" in f) else PRIMARY_NAVY for f in top15["feature"]]
    bars = ax.barh(top15["feature"], top15["rf_importance"], color=colors, edgecolor="black", height=0.65)
    ax.set_xlim(0, float(top15["rf_importance"].max()) * 1.28)
    for bar, row in zip(bars, top15.itertuples()):
        badges = []
        if row.in_filter:
            badges.append("F")
        if row.in_rfe:
            badges.append("RFE")
        if row.in_embedded:
            badges.append("E")
        ax.text(
            row.rf_importance + 0.002,
            bar.get_y() + bar.get_height() / 2,
            f"{row.rf_importance:.3f} [{','.join(badges)}]",
            va="center",
            fontsize=8.3,
        )
    ax.set_title(
        "Embedded Random Forest Top Features Overlap Strongly With Filter (F) & Wrapper (RFE)",
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Gini Impurity Importance Score (Zero-Baseline Scale)")
    ax.set_ylabel("Preprocessed Feature")
    fig.text(
        0.5,
        -0.02,
        f"Fit strictly on Training split (n = {len(train_df):,}). Total={len(feat_names)}, Filter={len(filter_selected)}, RFE={len(rfe_selected)}, Embedded={len(embedded_selected)}.",
        ha="center",
        fontsize=8.5,
        color="#555555",
    )
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "11_feature_selection_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    return {
        "total_preprocessed_features": len(feat_names),
        "filter_count": len(filter_selected),
        "filter_selected": filter_selected,
        "rfe_count": len(rfe_selected),
        "rfe_selected": rfe_selected,
        "embedded_count": len(embedded_selected),
        "embedded_selected": embedded_selected,
        "top_15_table": imp_df.head(15).round(4).to_dict(orient="records"),
    }


def run_dimensionality_reduction(train_df: pd.DataFrame) -> dict[str, Any]:
    """Run Standardized PCA scree analysis plus 2D t-SNE & UMAP cluster embeddings on Train."""
    X_train = train_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y_train = train_df[TARGET_COL].to_numpy()

    prep = build_preprocessor()
    X_proc = prep.fit_transform(X_train)

    # 1. PCA on full standardized training matrix
    pca = PCA(random_state=RANDOM_STATE)
    pca.fit(X_proc)
    evr = pca.explained_variance_ratio_
    cum_evr = np.cumsum(evr)
    n_90 = int(np.searchsorted(cum_evr, 0.90) + 1)

    fig, ax = plt.subplots(figsize=(10.0, 4.8), dpi=200)
    comps = np.arange(1, min(25, len(evr)) + 1)
    ax.bar(comps, evr[: len(comps)] * 100.0, color=PRIMARY_NAVY, alpha=0.82, label="Individual Component Variance (%)")
    ax.plot(comps, cum_evr[: len(comps)] * 100.0, color=ALERT_RED, marker="o", linewidth=2.2, label="Cumulative Variance (%)")
    ax.axhline(90.0, color="#009E73", linestyle="--", linewidth=1.6, label=f"90% Variance Threshold (k = {n_90})")
    ax.set_ylim(0, 108)
    ax.set_xticks(comps)
    ax.set_title(
        f"PCA Captures >=90% of Feature Variance in {n_90} Orthogonal Components (Out of {len(evr)})",
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Principal Component Index")
    ax.set_ylabel("Explained Variance (%)")
    ax.legend(loc="center right")
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(FIGURES_DIR / "12_pca_scree_plot.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 2. Stratified 3,000-row sample for crisp 2D t-SNE & UMAP visualization
    X_sub, _, y_sub, _, stn_sub, _ = train_test_split(
        X_proc,
        y_train,
        train_df["station_name"].to_numpy(),
        train_size=min(3000, len(X_proc) - 1),
        stratify=y_train,
        random_state=RANDOM_STATE,
    )
    X_tsne = TSNE(n_components=2, perplexity=30, random_state=RANDOM_STATE, init="pca", learning_rate="auto").fit_transform(X_sub)
    X_umap = umap.UMAP(n_components=2, n_neighbors=15, random_state=RANDOM_STATE).fit_transform(X_sub)

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 9.6), dpi=200)
    # Row 1: Colored by Monitoring Station
    for stn, color in STATION_COLORS.items():
        mask = stn_sub == stn
        axes[0, 0].scatter(X_tsne[mask, 0], X_tsne[mask, 1], s=10, alpha=0.6, color=color, label=stn)
        axes[0, 1].scatter(X_umap[mask, 0], X_umap[mask, 1], s=10, alpha=0.6, color=color, label=stn)
    axes[0, 0].set_title("t-SNE (Perplexity=30) Colored by Monitoring Station", fontweight="bold")
    axes[0, 1].set_title("UMAP (n_neighbors=15) Colored by Monitoring Station", fontweight="bold")
    axes[0, 0].legend(markerscale=2, fontsize=8, loc="best")

    # Row 2: Colored by Severe Smog Alert (t+6h)
    for label, name, color in [(0, "Normal (<200)", SLATE_GRAY), (1, "Severe Alert (>=200)", ALERT_RED)]:
        mask = y_sub == label
        axes[1, 0].scatter(X_tsne[mask, 0], X_tsne[mask, 1], s=10, alpha=0.55, color=color, label=name)
        axes[1, 1].scatter(X_umap[mask, 0], X_umap[mask, 1], s=10, alpha=0.55, color=color, label=name)
    axes[1, 0].set_title("t-SNE Colored by Severe Smog Alert (6h Horizon)", fontweight="bold")
    axes[1, 1].set_title("UMAP Colored by Severe Smog Alert (6h Horizon)", fontweight="bold")
    axes[1, 0].legend(markerscale=2, fontsize=8, loc="best")

    for ax in axes.ravel():
        ax.set_xlabel("Embedding Dimension 1")
        ax.set_ylabel("Embedding Dimension 2")

    fig.suptitle(
        "Non-Linear t-SNE & UMAP Reveal Station Climate Regimes and Severe Smog Boundary Clusters (n = 3,000)",
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "13_tsne_umap_clusters.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    return {
        "total_dimensions": int(len(evr)),
        "pca_components_for_90pct_var": n_90,
        "top5_explained_variance_ratio": [round(float(x), 4) for x in evr[:5]],
        "cumulative_variance_at_k90": round(float(cum_evr[n_90 - 1]), 4),
        "embedding_sample_size": int(len(X_sub)),
    }


def _evaluate_binary(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
    }


def run_mlflow_experiments(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict[str, Any]:
    """Execute the 8-run controlled MLflow experiment matrix and promote Champion Pipeline."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    X_train = train_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y_train = train_df[TARGET_COL].to_numpy()
    X_test = test_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y_test = test_df[TARGET_COL].to_numpy()

    def make_rf() -> RandomForestClassifier:
        return RandomForestClassifier(
            n_estimators=150,
            max_depth=14,
            min_samples_leaf=5,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

    def make_lr() -> LogisticRegression:
        return LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)

    experiments = [
        (
            "01_logreg_baseline_no_smote",
            {"classifier": "LogisticRegression", "selection": "None", "resampling": "None"},
            Pipeline([("prep", build_preprocessor()), ("clf", make_lr())]),
        ),
        (
            "02_logreg_smote",
            {"classifier": "LogisticRegression", "selection": "None", "resampling": "SMOTE"},
            ImbPipeline([("prep", build_preprocessor()), ("smote", SMOTE(random_state=RANDOM_STATE)), ("clf", make_lr())]),
        ),
        (
            "03_rf_baseline_no_smote",
            {"classifier": "RandomForest", "selection": "None", "resampling": "None"},
            Pipeline([("prep", build_preprocessor()), ("clf", make_rf())]),
        ),
        (
            "04_rf_smote_full",
            {"classifier": "RandomForest", "selection": "None", "resampling": "SMOTE"},
            ImbPipeline([("prep", build_preprocessor()), ("smote", SMOTE(random_state=RANDOM_STATE)), ("clf", make_rf())]),
        ),
        (
            "05_rf_smote_filter",
            {"classifier": "RandomForest", "selection": "Filter(VT+Corr0.85)", "resampling": "SMOTE"},
            ImbPipeline(
                [
                    ("prep", build_preprocessor()),
                    ("vt", VarianceThreshold(threshold=0.01)),
                    ("corr", CorrelationFilter(threshold=0.85)),
                    ("smote", SMOTE(random_state=RANDOM_STATE)),
                    ("clf", make_rf()),
                ]
            ),
        ),
        (
            "06_rf_smote_rfe",
            {"classifier": "RandomForest", "selection": "Wrapper(RFE-12)", "resampling": "SMOTE"},
            ImbPipeline(
                [
                    ("prep", build_preprocessor()),
                    ("rfe", RFE(make_lr(), n_features_to_select=12, step=2)),
                    ("smote", SMOTE(random_state=RANDOM_STATE)),
                    ("clf", make_rf()),
                ]
            ),
        ),
        (
            "07_rf_smote_embedded",
            {"classifier": "RandomForest", "selection": "Embedded(SelectFromModel)", "resampling": "SMOTE"},
            ImbPipeline(
                [
                    ("prep", build_preprocessor()),
                    (
                        "sfm",
                        SelectFromModel(
                            RandomForestClassifier(
                                n_estimators=100, max_depth=12, random_state=RANDOM_STATE, n_jobs=-1
                            ),
                            threshold="median",
                        ),
                    ),
                    ("smote", SMOTE(random_state=RANDOM_STATE)),
                    ("clf", make_rf()),
                ]
            ),
        ),
        (
            "08_logreg_smote_pca90",
            {"classifier": "LogisticRegression", "selection": "PCA(0.90)", "resampling": "SMOTE"},
            ImbPipeline(
                [
                    ("prep", build_preprocessor()),
                    ("pca", PCA(n_components=0.90, random_state=RANDOM_STATE)),
                    ("smote", SMOTE(random_state=RANDOM_STATE)),
                    ("clf", make_lr()),
                ]
            ),
        ),
    ]

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment("AeroSight_Severe_Smog_6h")

    records: list[dict[str, Any]] = []
    fitted_pipes: dict[str, Any] = {}
    probs_map: dict[str, np.ndarray] = {}
    preds_map: dict[str, np.ndarray] = {}

    for run_name, params, pipe in experiments:
        with mlflow.start_run(run_name=run_name):
            t0 = time.perf_counter()
            pipe.fit(X_train, y_train)
            train_sec = time.perf_counter() - t0

            y_pred = pipe.predict(X_test)
            y_prob = pipe.predict_proba(X_test)[:, 1]
            metrics = _evaluate_binary(y_test, y_pred, y_prob)

            # Determine active feature count entering classifier
            clf_step = pipe.named_steps["clf"]
            n_feat_used = int(getattr(clf_step, "n_features_in_", len(NUMERIC_FEATURES)))

            mlflow.log_params({**params, "random_state": RANDOM_STATE, "n_features_used": n_feat_used})
            mlflow.log_metrics({**metrics, "train_time_sec": round(train_sec, 3)})
            mlflow.sklearn.log_model(pipe, artifact_path="pipeline")

            records.append(
                {
                    "run_name": run_name,
                    **params,
                    "n_features_used": n_feat_used,
                    "train_time_sec": round(train_sec, 2),
                    **metrics,
                }
            )
            fitted_pipes[run_name] = pipe
            probs_map[run_name] = y_prob
            preds_map[run_name] = y_pred

    summary_df = pd.DataFrame(records).sort_values(["f1", "pr_auc"], ascending=False).reset_index(drop=True)
    summary_df.to_csv(REPORTS_DIR / "mlflow_experiment_summary.csv", index=False)

    # Champion selection (highest F1, tie-break PR-AUC)
    champion_row = summary_df.iloc[0].to_dict()
    champion_name = str(champion_row["run_name"])
    champion_pipe = fitted_pipes[champion_name]

    # Plot 14: 8-Run MLflow Comparison
    plot_df = summary_df.iloc[::-1]
    fig, ax = plt.subplots(figsize=(11.0, 5.4), dpi=200)
    y_pos = np.arange(len(plot_df))
    h = 0.25
    ax.barh(y_pos + h, plot_df["f1"], height=h, label="F1-Score", color=PRIMARY_NAVY)
    ax.barh(y_pos, plot_df["pr_auc"], height=h, label="PR-AUC", color="#009E73")
    ax.barh(y_pos - h, plot_df["recall"], height=h, label="Recall", color=ALERT_RED)
    ax.set_xlim(0, 1.05)  # Zero-baseline strictly enforced
    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_df["run_name"])
    for idx, val in enumerate(plot_df["f1"]):
        ax.text(val + 0.01, y_pos[idx] + h, f"{val:.3f}", va="center", fontsize=8, fontweight="bold")
    ax.set_title(
        f"MLflow 8-Run Comparison: '{champion_name}' Achieves Top Test F1 ({champion_row['f1']:.4f})",
        fontweight="bold",
        pad=28,
    )
    ax.set_xlabel("Chronological Future Test Score (0.0 – 1.0)")
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=True)
    ax.grid(axis="x", alpha=0.25)
    fig.savefig(FIGURES_DIR / "14_mlflow_8run_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Plot 15: Champion Confusion Matrix + Precision-Recall Curve
    champ_pred = preds_map[champion_name]
    champ_prob = probs_map[champion_name]
    cm = confusion_matrix(y_test, champ_pred)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=200)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Pred Normal (0)", "Pred Severe (1)"],
        yticklabels=["True Normal (0)", "True Severe (1)"],
        ax=axes[0],
    )
    axes[0].set_title(f"Champion Confusion Matrix ({champion_name})", fontweight="bold")

    PrecisionRecallDisplay.from_predictions(y_test, champ_prob, name=champion_name, color=ALERT_RED, ax=axes[1])
    axes[1].axhline(float(y_test.mean()), color=SLATE_GRAY, linestyle="--", label=f"No-Skill Baseline ({y_test.mean():.3f})")
    axes[1].set_title(f"Precision-Recall Curve (PR-AUC = {champion_row['pr_auc']:.4f})", fontweight="bold")
    axes[1].legend(loc="best")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "15_champion_confusion_pr_curve.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Serialize Champion Pipeline via joblib (Session 43) & verify reload parity
    champ_path = MODELS_DIR / "champion_pipeline.joblib"
    joblib.dump(champion_pipe, champ_path, compress=3)
    reloaded = joblib.load(champ_path)
    reload_probs = reloaded.predict_proba(X_test.iloc[:250])[:, 1]
    reload_parity_ok = bool(np.allclose(champ_prob[:250], reload_probs, atol=1e-7))
    if not reload_parity_ok:
        raise RuntimeError("Reloaded joblib pipeline failed prediction parity check!")

    model_card = {
        "champion_run_name": champion_name,
        "selection_criterion": "Highest chronological test F1-Score (tie-break: PR-AUC)",
        "test_metrics": {
            "accuracy": champion_row["accuracy"],
            "precision": champion_row["precision"],
            "recall": champion_row["recall"],
            "f1": champion_row["f1"],
            "roc_auc": champion_row["roc_auc"],
            "pr_auc": champion_row["pr_auc"],
        },
        "n_features_used": int(champion_row["n_features_used"]),
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "target_col": TARGET_COL,
        "reload_parity_verified": reload_parity_ok,
        "serialized_artifact": str(champ_path.relative_to(MODELS_DIR.parent)),
        "artifact_size_mb": round(champ_path.stat().st_size / (1024 * 1024), 3),
        "versions": {
            "python": sys.version.split()[0],
            "scikit_learn": sklearn.__version__,
            "mlflow": mlflow.__version__,
        },
        "exported_utc": datetime.now(timezone.utc).isoformat(),
    }
    (MODELS_DIR / "model_card.json").write_text(json.dumps(model_card, indent=2), encoding="utf-8")

    # Refresh Plotly Executive Dashboard KPI strip with Champion metrics
    clean_df = pd.read_parquet(DATA_PROCESSED_DIR / "observations_clean_v1.parquet")
    DashboardBuilder(clean_df).build_plotly_dashboard(model_card=model_card)

    return {
        "experiments": records,
        "champion": model_card,
    }


def run_unit4_modeling() -> dict[str, Any]:
    """Execute full Unit 4 selection, PCA/t-SNE/UMAP, 8-run MLflow, and joblib export."""
    train_df = pd.read_parquet(DATA_ML_DIR / "features_train_v1.parquet")
    test_df = pd.read_parquet(DATA_ML_DIR / "features_test_v1.parquet")

    fs_report = run_feature_selection_audit(train_df)
    dr_report = run_dimensionality_reduction(train_df)
    mlflow_report = run_mlflow_experiments(train_df, test_df)

    full_report = {
        "feature_selection": fs_report,
        "dimensionality_reduction": dr_report,
        "champion": mlflow_report["champion"],
    }
    (REPORTS_DIR / "unit4_modeling_report_v1.json").write_text(
        json.dumps(full_report, indent=2, default=str), encoding="utf-8"
    )
    return full_report
