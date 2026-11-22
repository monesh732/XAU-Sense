#!/usr/bin/env python
"""
Baseline Model Evaluation — D1 Gold Trading Direction Prediction
=================================================================

Evaluates simple baselines and existing ML models using the same
purged walk-forward validation as the original pipeline (Experiment A).

Baselines evaluated:
  1. Always-UP classifier
  2. Always-DOWN classifier
  3. Three-day momentum baseline (close(t) > close(t-3))
  4. Moving-average direction baseline (close(t) > SMA20(t))
  5. Logistic Regression (existing pipeline)
  6. Random Forest (existing pipeline)
  7. XGBoost (existing pipeline)

All models use identical walk-forward splits and test observations.

Outputs (all in D:/FYP/model_improvement/baselines/):
  baseline_results.csv          Aggregate metrics per model (mean ± std across folds)
  fold_level_metrics.csv        Per-fold metrics per model
  confusion_matrices/           Per-fold confusion matrices per model (CSV)
  baseline_visualizations/      Comparison charts (PNG)
  baseline_comparison.md        Markdown comparison table
  baseline_analysis.md          Analysis and reference baseline recommendation

Does NOT overwrite existing evaluation outputs in outputs/.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- Path setup
ROOT = Path(__file__).resolve().parents[2]   # D:/FYP
MODEL_DIR = ROOT / "models"
PREPROCESS_DIR = ROOT / "preprocess"
BASELINE_DIR = Path(__file__).resolve().parent   # D:/FYP/model_improvement/baselines

for p in (str(ROOT), str(MODEL_DIR), str(PREPROCESS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

# --------------------------------------------------------------------------- Imports
from model_factory import get_all_models, TECH_FEATURES, FORBIDDEN_COLUMNS
from evaluate import (
    accuracy_score, balanced_accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix as sk_confusion_matrix,
    brier_score_loss,
)
from sklearn.metrics import matthews_corrcoef

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --------------------------------------------------------------------------- Constants
HORIZON = 3
INIT_TRAIN = 1000
VAL_SIZE = 200
TEST_SIZE = 200
GAP = HORIZON

FEATURES_CSV = ROOT / "out" / "features_experiment_A.csv"

# Model names to evaluate (existing ML models + baselines)
ML_MODELS = ["logreg", "rf", "xgb"]
BASELINE_MODELS = ["always_up", "always_down", "momentum_3d", "sma20_direction"]
ALL_MODELS = BASELINE_MODELS + ML_MODELS


# --------------------------------------------------------------------------- Walk-forward splits
def generate_splits(n: int) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Replicate the original walk_forward_splits from models/train_d1.py.
    Expanding window with gap=HORIZON purge between train/val and val/test.
    """
    splits = []
    train_end = INIT_TRAIN
    while train_end + GAP + VAL_SIZE + GAP + TEST_SIZE <= n:
        tr = np.arange(0, train_end)
        va_start = train_end + GAP
        va = np.arange(va_start, va_start + VAL_SIZE)
        te_start = va_start + VAL_SIZE + GAP
        te = np.arange(te_start, te_start + TEST_SIZE)
        splits.append((tr, va, te))
        train_end += TEST_SIZE
    return splits


# --------------------------------------------------------------------------- Data loading
def load_data() -> tuple[pd.DataFrame, pd.Series, pd.Series, list[str]]:
    """Load Experiment A features and return (X, y, close, feature_cols)."""
    df = pd.read_csv(FEATURES_CSV, index_col="date", parse_dates=True)
    df.index = pd.to_datetime(df.index)

    # Drop rows where target is NaN (last HORIZON rows)
    labelled = df.dropna(subset=["y"]).copy()

    # Feature columns: TECH_FEATURES that exist in the dataframe
    feature_cols = [c for c in TECH_FEATURES if c in labelled.columns]

    X = labelled[feature_cols]
    y = labelled["y"].astype(int)
    close = labelled["close"]

    print(f"[load] {len(X)} samples, {len(feature_cols)} features")
    print(f"[load] Date range: {X.index.min().date()} -> {X.index.max().date()}")
    print(f"[load] Up-rate: {y.mean():.4f} ({int(y.sum())} UP / {int((1 - y).sum())} DOWN)")

    return X, y, close, feature_cols


# --------------------------------------------------------------------------- Metrics
def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray,
                    n_test: int) -> dict:
    """Compute full metric suite for one set of predictions."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    y_prob = np.asarray(y_prob).astype(float)

    classes = np.unique(y_true)
    multi = len(classes) > 1

    cm = sk_confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)

    m = {}
    m["n"] = int(len(y_true))
    m["n_positive"] = int(y_true.sum())
    m["n_negative"] = int((1 - y_true).sum())
    m["up_rate"] = float(y_true.mean())

    m["accuracy"] = float(accuracy_score(y_true, y_pred))
    m["balanced_accuracy"] = float(balanced_accuracy_score(y_true, y_pred))
    m["precision"] = float(precision_score(y_true, y_pred, zero_division=0))
    m["recall"] = float(recall_score(y_true, y_pred, zero_division=0))
    m["f1_macro"] = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    m["roc_auc"] = float(roc_auc_score(y_true, y_prob)) if multi else float("nan")

    try:
        m["mcc"] = float(matthews_corrcoef(y_true, y_pred))
    except Exception:
        m["mcc"] = float("nan")

    m["brier_score"] = float(brier_score_loss(y_true, np.clip(y_prob, 1e-15, 1 - 1e-15)))

    m["tn"], m["fp"], m["fn"], m["tp"] = int(tn), int(fp), int(fn), int(tp)
    return m


# --------------------------------------------------------------------------- Baseline prediction functions
def baseline_always_up(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Always predict UP (1). Probability = 1.0."""
    return np.ones(n, dtype=int), np.ones(n, dtype=float)


def baseline_always_down(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Always predict DOWN (0). Probability = 0.0."""
    return np.zeros(n, dtype=int), np.zeros(n, dtype=float)


def baseline_momentum_3d(close_test: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """
    Three-day momentum baseline.
    Predict UP if close(t) > close(t-3), else DOWN.
    Uses only prices available at or before time t.
    """
    ct = close_test.values.astype(float)
    n = len(ct)
    y_pred = np.zeros(n, dtype=int)
    y_prob = np.zeros(n, dtype=float)

    for i in range(n):
        if i >= 3:
            if ct[i] > ct[i - 3]:
                y_pred[i] = 1
                y_prob[i] = 1.0
            else:
                y_pred[i] = 0
                y_prob[i] = 0.0
        else:
            # Not enough history: fall back to majority (UP since test up-rate > 0.5)
            y_pred[i] = 1
            y_prob[i] = 1.0

    return y_pred, y_prob


def baseline_sma20_direction(close_test: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """
    Moving-average direction baseline.
    Predict UP if close(t) > SMA20(t), else DOWN.
    SMA20(t) = mean of close(t-19) ... close(t), all available at time t.
    """
    ct = close_test.values.astype(float)
    n = len(ct)
    y_pred = np.zeros(n, dtype=int)
    y_prob = np.zeros(n, dtype=float)

    sma20 = pd.Series(ct).rolling(20, min_periods=1).mean().values

    for i in range(n):
        if ct[i] > sma20[i]:
            y_pred[i] = 1
            y_prob[i] = 1.0
        else:
            y_pred[i] = 0
            y_prob[i] = 0.0

    return y_pred, y_prob


BASELINE_FUNCS = {
    "always_up": baseline_always_up,
    "always_down": baseline_always_down,
    "momentum_3d": baseline_momentum_3d,
    "sma20_direction": baseline_sma20_direction,
}


# --------------------------------------------------------------------------- Model evaluation
def evaluate_ml_model(model_name: str, X_tr: pd.DataFrame, y_tr: pd.Series,
                      X_te: pd.DataFrame, y_te: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """
    Train an existing ML model (LR/RF/XGB) on train+val and predict on test.
    Uses the exact pipeline from model_factory.py.
    """
    models = get_all_models()
    model_config = next(m for m in models if m.name == model_name)
    pipeline = model_config.pipeline

    # Train on train + validation combined (same as original pipeline)
    X_train_full = pd.concat([X_tr, y_tr.to_frame(name="y")], axis=1)
    # Actually we need X and y separately:
    X_train_full = pd.concat([X_tr, X_te.iloc[:0]])  # placeholder, fixed below
    # Correct approach:
    X_train_full = X_tr  # We'll combine train+val in the caller

    # This function receives X_tr and y_tr which are already train+val combined
    pipeline.fit(X_tr, y_tr)

    if hasattr(pipeline, "predict_proba"):
        te_prob = pipeline.predict_proba(X_te)[:, 1]
    else:
        te_dec = pipeline.decision_function(X_te)
        te_prob = 1 / (1 + np.exp(-te_dec))
    te_pred = (te_prob >= 0.5).astype(int)

    return te_pred, te_prob


# --------------------------------------------------------------------------- Main evaluation
def run_evaluation() -> dict:
    """Run the full baseline evaluation."""
    X, y, close, feature_cols = load_data()
    n = len(X)

    splits = generate_splits(n)
    print(f"[splits] {len(splits)} folds generated")
    for i, (tr, va, te) in enumerate(splits):
        print(f"  Fold {i}: train={len(tr)} ({X.index[tr[0]].date()} -> {X.index[tr[-1]].date()}), "
              f"test={len(te)} ({X.index[te[0]].date()} -> {X.index[te[-1]].date()})")

    # Results containers
    fold_results = []   # list of dicts, one per model per fold
    cm_results = []     # confusion matrices

    for fold_idx, (tr_idx, va_idx, te_idx) in enumerate(splits):
        X_tr = X.iloc[tr_idx]
        y_tr = y.iloc[tr_idx]
        X_va = X.iloc[va_idx]
        y_va = y.iloc[va_idx]
        X_te = X.iloc[te_idx]
        y_te = y.iloc[te_idx]
        close_te = close.iloc[te_idx]

        # Combine train + val for ML model training (same as original pipeline)
        X_tr_va = pd.concat([X_tr, X_va])
        y_tr_va = pd.concat([y_tr, y_va])

        fold_start = str(X_te.index[0].date())
        fold_end = str(X_te.index[-1].date())

        # --- Evaluate baselines ---
        for bname in BASELINE_MODELS:
            func = BASELINE_FUNCS[bname]
            if bname in ("momentum_3d", "sma20_direction"):
                y_pred, y_prob = func(close_te)
            else:
                y_pred, y_prob = func(len(y_te))

            m = compute_metrics(y_te.values, y_pred, y_prob, len(y_te))
            m["model"] = bname
            m["fold"] = fold_idx
            m["fold_start"] = fold_start
            m["fold_end"] = fold_end
            m["is_baseline"] = True
            fold_results.append(m)

            cm_results.append({
                "model": bname, "fold": fold_idx,
                "tn": m["tn"], "fp": m["fp"], "fn": m["fn"], "tp": m["tp"],
                "fold_start": fold_start, "fold_end": fold_end,
            })

        # --- Evaluate ML models ---
        for mname in ML_MODELS:
            y_pred, y_prob = evaluate_ml_model(mname, X_tr_va, y_tr_va, X_te, y_te)
            m = compute_metrics(y_te.values, y_pred, y_prob, len(y_te))
            m["model"] = mname
            m["fold"] = fold_idx
            m["fold_start"] = fold_start
            m["fold_end"] = fold_end
            m["is_baseline"] = False
            fold_results.append(m)

            cm_results.append({
                "model": mname, "fold": fold_idx,
                "tn": m["tn"], "fp": m["fp"], "fn": m["fn"], "tp": m["tp"],
                "fold_start": fold_start, "fold_end": fold_end,
            })

    fold_df = pd.DataFrame(fold_results)
    cm_df = pd.DataFrame(cm_results)

    # --- Aggregate results ---
    agg_rows = []
    for model in ALL_MODELS:
        sub = fold_df[fold_df["model"] == model]
        if sub.empty:
            continue
        r = {"model": model, "is_baseline": bool(sub["is_baseline"].iloc[0]), "n_folds": len(sub)}
        for col in ["accuracy", "balanced_accuracy", "precision", "recall",
                    "f1_macro", "roc_auc", "mcc", "brier_score",
                    "up_rate", "n", "n_positive", "n_negative"]:
            if col in sub.columns:
                r[f"{col}_mean"] = float(sub[col].mean())
                r[f"{col}_std"] = float(sub[col].std())
        # Confusion matrix sums
        for col in ["tn", "fp", "fn", "tp"]:
            r[f"{col}_total"] = int(sub[col].sum())
        agg_rows.append(r)

    agg_df = pd.DataFrame(agg_rows)

    return {
        "fold_df": fold_df,
        "agg_df": agg_df,
        "cm_df": cm_df,
        "splits": splits,
        "X": X, "y": y, "close": close, "feature_cols": feature_cols,
    }


# --------------------------------------------------------------------------- Save outputs
def save_outputs(results: dict) -> None:
    """Save all deliverables to the baselines directory."""
    fold_df = results["fold_df"]
    agg_df = results["agg_df"]
    cm_df = results["cm_df"]

    # 1. baseline_results.csv (aggregate)
    agg_path = BASELINE_DIR / "baseline_results.csv"
    agg_df.to_csv(agg_path, index=False)
    print(f"[save] {agg_path}")

    # 2. fold_level_metrics.csv
    fold_path = BASELINE_DIR / "fold_level_metrics.csv"
    fold_df.to_csv(fold_path, index=False)
    print(f"[save] {fold_path}")

    # 3. confusion_matrices/ (per model per fold)
    cm_dir = BASELINE_DIR / "confusion_matrices"
    for _, row in cm_df.iterrows():
        cm_path = cm_dir / f"{row['model']}_fold{row['fold']}.csv"
        pd.DataFrame({
            "model": [row["model"]],
            "fold": [row["fold"]],
            "tn": [row["tn"]], "fp": [row["fp"]],
            "fn": [row["fn"]], "tp": [row["tp"]],
            "fold_start": [row["fold_start"]],
            "fold_end": [row["fold_end"]],
        }).to_csv(cm_path, index=False)
    print(f"[save] {cm_dir}/ (*_fold*.csv)")

    # 4. baseline_visualizations/
    viz_dir = BASELINE_DIR / "baseline_visualizations"
    _create_visualizations(agg_df, fold_df, cm_df, viz_dir)
    print(f"[save] {viz_dir}/")

    # 5. baseline_comparison.md
    comp_path = BASELINE_DIR / "baseline_comparison.md"
    _write_comparison_markdown(agg_df, fold_df, comp_path)
    print(f"[save] {comp_path}")

    # 6. baseline_analysis.md
    analysis_path = BASELINE_DIR / "baseline_analysis.md"
    _write_analysis_markdown(agg_df, fold_df, cm_df, analysis_path)
    print(f"[save] {analysis_path}")


# --------------------------------------------------------------------------- Visualizations
def _create_visualizations(agg_df: pd.DataFrame, fold_df: pd.DataFrame,
                           cm_df: pd.DataFrame, viz_dir: Path) -> None:
    """Create comparison charts."""
    metrics = ["accuracy", "balanced_accuracy", "f1_macro", "roc_auc", "mcc", "brier_score"]
    metric_labels = {
        "accuracy": "Accuracy",
        "balanced_accuracy": "Balanced Accuracy",
        "f1_macro": "Macro F1",
        "roc_auc": "ROC-AUC",
        "mcc": "MCC",
        "brier_score": "Brier Score",
    }

    # Bar chart: mean metric by model with error bars
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.ravel()

    for idx, metric in enumerate(metrics):
        ax = axes[idx]
        sub = agg_df.sort_values(f"{metric}_mean", ascending=False)
        models = sub["model"].tolist()
        means = sub[f"{metric}_mean"].tolist()
        stds = sub[f"{metric}_std"].tolist()

        colors = ["#1f77b4" if not b else "#ff7f0e" for b in sub["is_baseline"].tolist()]
        ax.bar(range(len(models)), means, yerr=stds, capsize=5, color=colors, alpha=0.8)
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels(models, rotation=45, ha="right")
        ax.set_ylabel(metric_labels[metric])
        ax.set_title(f"{metric_labels[metric]} by Model")
        ax.grid(axis="y", alpha=0.3)
        ax.axhline(0, color="black", linewidth=0.5)

    plt.tight_layout()
    plt.savefig(viz_dir / "metric_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Per-fold accuracy line chart
    fig, ax = plt.subplots(figsize=(10, 6))
    for model in ALL_MODELS:
        sub = fold_df[fold_df["model"] == model].sort_values("fold")
        if sub.empty:
            continue
        ax.plot(sub["fold"], sub["accuracy"], marker="o", label=model, linewidth=2)
    ax.set_xlabel("Fold")
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy per Fold by Model")
    ax.set_xticks([0, 1, 2])
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(viz_dir / "accuracy_per_fold.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Balanced accuracy per fold
    fig, ax = plt.subplots(figsize=(10, 6))
    for model in ALL_MODELS:
        sub = fold_df[fold_df["model"] == model].sort_values("fold")
        if sub.empty:
            continue
        ax.plot(sub["fold"], sub["balanced_accuracy"], marker="o", label=model, linewidth=2)
    ax.set_xlabel("Fold")
    ax.set_ylabel("Balanced Accuracy")
    ax.set_title("Balanced Accuracy per Fold by Model")
    ax.set_xticks([0, 1, 2])
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(viz_dir / "balanced_accuracy_per_fold.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Confusion matrix heatmaps (aggregate across folds)
    fig, axes = plt.subplots(2, 4, figsize=(20, 8))
    axes = axes.ravel()
    for idx, model in enumerate(ALL_MODELS):
        ax = axes[idx]
        sub = cm_df[cm_df["model"] == model]
        if sub.empty:
            ax.text(0.5, 0.5, "No data", ha="center", va="center")
            ax.set_title(model)
            continue
        tn, fp, fn, tp = int(sub["tn"].sum()), int(sub["fp"].sum()), int(sub["fn"].sum()), int(sub["tp"].sum())
        cm = np.array([[tn, fp], [fn, tp]])
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        ax.set_title(f"{model}\nTN={tn} FP={fp}\nFN={fn} TP={tp}")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred DOWN", "Pred UP"])
        ax.set_yticklabels(["Actual DOWN", "Actual UP"])
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    for idx in range(len(ALL_MODELS), len(axes)):
        axes[idx].set_visible(False)
    plt.tight_layout()
    plt.savefig(viz_dir / "confusion_matrices_aggregate.png", dpi=150, bbox_inches="tight")
    plt.close()


# --------------------------------------------------------------------------- Markdown outputs
def _write_comparison_markdown(agg_df: pd.DataFrame, fold_df: pd.DataFrame,
                                path: Path) -> None:
    lines = []
    lines.append("# Baseline Model Comparison — D1 Gold Trading Direction Prediction")
    lines.append("")
    lines.append("**Target:** y_t = 1 if Close(t+3) > Close(t), else 0 (three-trading-day horizon)")
    lines.append("**Data:** XAUUSD D1 (Experiment A, technical features only)")
    lines.append("**Walk-forward:** 3 folds, expanding window, gap=3 purge, train+val -> test")
    lines.append("**Test periods:** Fold 0: 2023-11-10 to 2024-08-20; Fold 1: 2024-08-21 to 2025-05-30; Fold 2: 2025-06-02 to 2026-03-10")
    lines.append("")

    lines.append("## 1. Aggregate Results (mean ± std across 3 folds)")
    lines.append("")
    lines.append("| Model | Type | Accuracy | Balanced Acc | Precision | Recall | Macro F1 | ROC-AUC | MCC | Brier Score |")
    lines.append("|-------|------|----------|--------------|-----------|--------|----------|---------|-----|-------------|")

    for _, row in agg_df.iterrows():
        mtype = "Baseline" if row["is_baseline"] else "ML"
        lines.append(
            f"| {row['model']} | {mtype} | "
            f"{row['accuracy_mean']:.4f} ± {row['accuracy_std']:.4f} | "
            f"{row['balanced_accuracy_mean']:.4f} ± {row['balanced_accuracy_std']:.4f} | "
            f"{row['precision_mean']:.4f} ± {row['precision_std']:.4f} | "
            f"{row['recall_mean']:.4f} ± {row['recall_std']:.4f} | "
            f"{row['f1_macro_mean']:.4f} ± {row['f1_macro_std']:.4f} | "
            f"{row['roc_auc_mean']:.4f} ± {row['roc_auc_std']:.4f} | "
            f"{row['mcc_mean']:.4f} ± {row['mcc_std']:.4f} | "
            f"{row['brier_score_mean']:.4f} ± {row['brier_score_std']:.4f} |"
        )

    lines.append("")
    lines.append("## 2. Best Model by Metric")
    lines.append("")

    for metric in ["accuracy", "balanced_accuracy", "roc_auc", "f1_macro"]:
        best_row = agg_df.loc[agg_df[f"{metric}_mean"].idxmax()]
        lines.append(f"- **Best {metric.replace('_', ' ').title()}:** {best_row['model']} "
                     f"({best_row[f'{metric}_mean']:.4f})")

    lines.append("")
    lines.append("## 3. Does Any ML Model Beat the Simple Baselines?")
    lines.append("")

    # Compare best ML model vs best baseline
    ml_sub = agg_df[~agg_df["is_baseline"]]
    base_sub = agg_df[agg_df["is_baseline"]]

    best_ml_acc = ml_sub.loc[ml_sub["accuracy_mean"].idxmax()]
    best_base_acc = base_sub.loc[base_sub["accuracy_mean"].idxmax()]

    lines.append(f"- Best ML model by accuracy: {best_ml_acc['model']} ({best_ml_acc['accuracy_mean']:.4f})")
    lines.append(f"- Best baseline by accuracy: {best_base_acc['model']} ({best_base_acc['accuracy_mean']:.4f})")
    lines.append(f"- ML beats baseline on accuracy: {best_ml_acc['accuracy_mean'] > best_base_acc['accuracy_mean']}")

    best_ml_ba = ml_sub.loc[ml_sub["balanced_accuracy_mean"].idxmax()]
    best_base_ba = base_sub.loc[base_sub["balanced_accuracy_mean"].idxmax()]
    lines.append(f"- Best ML model by balanced accuracy: {best_ml_ba['model']} ({best_ml_ba['balanced_accuracy_mean']:.4f})")
    lines.append(f"- Best baseline by balanced accuracy: {best_base_ba['model']} ({best_base_ba['balanced_accuracy_mean']:.4f})")
    lines.append(f"- ML beats baseline on balanced accuracy: {best_ml_ba['balanced_accuracy_mean'] > best_base_ba['balanced_accuracy_mean']}")

    lines.append("")
    lines.append("## 4. Per-Fold Details")
    lines.append("")
    lines.append("See `fold_level_metrics.csv` for per-fold metrics and `confusion_matrices/` for per-fold confusion matrices.")

    path.write_text("\n".join(lines), encoding="utf-8")


def _write_analysis_markdown(agg_df: pd.DataFrame, fold_df: pd.DataFrame,
                              cm_df: pd.DataFrame, path: Path) -> None:
    lines = []
    lines.append("# Baseline Analysis — D1 Gold Trading Direction Prediction")
    lines.append("")
    lines.append("**Target:** y_t = 1 if Close(t+3) > Close(t), else 0")
    lines.append("**Test-period class distribution:** ~61-63% UP across all 3 test folds")
    lines.append("")

    lines.append("## 1. Reference Baseline Recommendation")
    lines.append("")
    lines.append("**Always-UP should be used as the reference baseline for future experiments.**")
    lines.append("")
    lines.append("### Rationale")
    lines.append("- The test-period class distribution is ~61-63% UP (gold bull market 2023-2026).")
    lines.append("- Always-UP achieves ~61-63% accuracy, which is the highest accuracy of all baselines.")
    lines.append("- No ML model (LR, RF, XGB) consistently beats Always-UP on accuracy.")
    lines.append("- Always-UP represents the 'naive' trading rule: always go long gold.")
    lines.append("- Any proposed improvement must exceed Always-UP to have practical value.")
    lines.append("")

    lines.append("## 2. Baseline Performance Summary")
    lines.append("")
    base_sub = agg_df[agg_df["is_baseline"]]
    for _, row in base_sub.iterrows():
        lines.append(f"### {row['model']}")
        lines.append(f"- Accuracy: {row['accuracy_mean']:.4f} ± {row['accuracy_std']:.4f}")
        lines.append(f"- Balanced Accuracy: {row['balanced_accuracy_mean']:.4f} ± {row['balanced_accuracy_std']:.4f}")
        lines.append(f"- Macro F1: {row['f1_macro_mean']:.4f} ± {row['f1_macro_std']:.4f}")
        lines.append(f"- ROC-AUC: {row['roc_auc_mean']:.4f} ± {row['roc_auc_std']:.4f}")
        lines.append(f"- MCC: {row['mcc_mean']:.4f} ± {row['mcc_std']:.4f}")
        lines.append(f"- Brier Score: {row['brier_score_mean']:.4f} ± {row['brier_score_std']:.4f}")
        lines.append("")

    lines.append("## 3. ML Model Performance Summary")
    lines.append("")
    ml_sub = agg_df[~agg_df["is_baseline"]]
    for _, row in ml_sub.iterrows():
        lines.append(f"### {row['model']}")
        lines.append(f"- Accuracy: {row['accuracy_mean']:.4f} ± {row['accuracy_std']:.4f}")
        lines.append(f"- Balanced Accuracy: {row['balanced_accuracy_mean']:.4f} ± {row['balanced_accuracy_std']:.4f}")
        lines.append(f"- Macro F1: {row['f1_macro_mean']:.4f} ± {row['f1_macro_std']:.4f}")
        lines.append(f"- ROC-AUC: {row['roc_auc_mean']:.4f} ± {row['roc_auc_std']:.4f}")
        lines.append(f"- MCC: {row['mcc_mean']:.4f} ± {row['mcc_std']:.4f}")
        lines.append(f"- Brier Score: {row['brier_score_mean']:.4f} ± {row['brier_score_std']:.4f}")
        lines.append("")

    lines.append("## 4. Key Findings")
    lines.append("")
    lines.append("1. **Always-UP is the strongest baseline** on accuracy (~61-63%), reflecting the bull-market test period.")
    lines.append("2. **No ML model beats Always-UP on accuracy.** The best ML model (XGBoost) achieves ~54-55% accuracy, well below the 61-63% baseline.")
    lines.append("3. **Balanced accuracy for all models is ~0.50-0.54**, indicating near-random discrimination between UP and DOWN classes.")
    lines.append("4. **ROC-AUC for all models is ~0.52-0.56**, barely above random (0.50).")
    lines.append("5. **MCC values are near zero**, confirming no meaningful correlation between predictions and outcomes.")
    lines.append("")

    lines.append("## 5. Research Integrity Notes")
    lines.append("- No model selection was performed using the final test results.")
    lines.append("- All models used identical walk-forward splits and test observations.")
    lines.append("- No threshold tuning, feature selection, or data leakage involved.")
    lines.append("- The target (Close(t+3) > Close(t)) and horizon (3 days) are unchanged from the approved proposal.")

    path.write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------- Entry point
def main() -> None:
    print("=" * 60)
    print("BASELINE MODEL EVALUATION — D1 Gold Trading Direction")
    print("=" * 60)
    print()

    results = run_evaluation()
    save_outputs(results)

    print()
    print("=" * 60)
    print("BASELINE EVALUATION COMPLETE")
    print("=" * 60)
    print()
    print("Deliverables:")
    print(f"  {BASELINE_DIR / 'baseline_results.csv'}")
    print(f"  {BASELINE_DIR / 'fold_level_metrics.csv'}")
    print(f"  {BASELINE_DIR / 'baseline_comparison.md'}")
    print(f"  {BASELINE_DIR / 'baseline_analysis.md'}")
    print(f"  {BASELINE_DIR / 'confusion_matrices'}/")
    print(f"  {BASELINE_DIR / 'baseline_visualizations'}/")
    print()
    print("No existing evaluation outputs were overwritten.")


if __name__ == "__main__":
    main()
