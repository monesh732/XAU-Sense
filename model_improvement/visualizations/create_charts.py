#!/usr/bin/env python
"""
Part 8 Visualizations — Improvement-specific comparison charts.

Creates clear comparison visualizations:
- Original vs improved model accuracy
- Balanced accuracy comparison
- Macro F1 comparison
- ROC/AUC comparison
- MCC comparison
- Brier Score comparison
- Fold-level performance
- Feature importance
- Model performance by market regime

Does NOT recreate or overwrite the model_evaluation_visuals module.
Saves charts under D:/FYP/model_improvement/visualizations/.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- Path setup
ROOT = Path(__file__).resolve().parents[2]  # D:/FYP
MODULE_ROOT = Path(__file__).resolve().parents[1]  # D:/FYP/model_improvement
VIZ_DIR = Path(__file__).resolve().parent  # D:/FYP/model_improvement/visualizations

for p in (str(ROOT), str(MODULE_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

MODEL_NAMES = ["logreg", "rf", "xgb"]
MODEL_LABELS = {"logreg": "Logistic Regression", "rf": "Random Forest", "xgb": "XGBoost"}


# --------------------------------------------------------------------------- Load data

def load_optimization_results() -> pd.DataFrame:
    """Load model_comparison.csv from optimization."""
    path = MODULE_ROOT / "optimization" / "model_comparison.csv"
    return pd.read_csv(path)


def load_ablation_results() -> pd.DataFrame:
    """Load feature_group_metrics.csv from ablation."""
    path = MODULE_ROOT / "ablation" / "feature_group_metrics.csv"
    return pd.read_csv(path)


def load_walk_forward_results() -> pd.DataFrame:
    """Load walk_forward_results.csv from validation."""
    path = MODULE_ROOT / "validation" / "walk_forward_results.csv"
    return pd.read_csv(path)


def load_regime_performance() -> pd.DataFrame:
    """Load regime_performance.csv from regime_analysis."""
    path = MODULE_ROOT / "regime_analysis" / "regime_performance.csv"
    return pd.read_csv(path)


# --------------------------------------------------------------------------- Visualizations

def plot_original_vs_improved_accuracy(opt_df: pd.DataFrame, viz_dir: Path) -> None:
    """Original vs improved model accuracy comparison."""
    fig, ax = plt.subplots(figsize=(10, 6))

    models = MODEL_NAMES
    x = np.arange(len(models))
    width = 0.35

    orig_acc = []
    imp_acc = []
    for m in models:
        orig_row = opt_df[(opt_df["model"] == m) & (opt_df["variant"] == "original")]
        imp_row = opt_df[(opt_df["model"] == m) & (opt_df["variant"] == "optimized")]
        orig_acc.append(orig_row["test_accuracy_mean"].iloc[0] if not orig_row.empty else 0)
        imp_acc.append(imp_row["test_accuracy_mean"].iloc[0] if not imp_row.empty else 0)

    ax.bar(x - width / 2, orig_acc, width, label="Original", alpha=0.8, color="#1f77b4")
    ax.bar(x + width / 2, imp_acc, width, label="Optimized (G6)", alpha=0.8, color="#ff7f0e")

    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[m] for m in models])
    ax.set_ylabel("Accuracy")
    ax.set_title("Original vs Improved — Accuracy")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.axhline(0.6167, color="red", linestyle="--", alpha=0.5, label="Always-UP (0.6167)")

    # Add value labels
    for i, v in enumerate(orig_acc):
        ax.text(i - width / 2, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    for i, v in enumerate(imp_acc):
        ax.text(i + width / 2, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(viz_dir / "original_vs_improved_accuracy.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_metric_comparison(opt_df: pd.DataFrame, metric: str, ylabel: str, title: str, viz_dir: Path) -> None:
    """Generic metric comparison bar chart."""
    fig, ax = plt.subplots(figsize=(10, 6))

    models = MODEL_NAMES
    x = np.arange(len(models))
    width = 0.35

    orig_vals = []
    imp_vals = []
    for m in models:
        orig_row = opt_df[(opt_df["model"] == m) & (opt_df["variant"] == "original")]
        imp_row = opt_df[(opt_df["model"] == m) & (opt_df["variant"] == "optimized")]
        orig_vals.append(orig_row[f"{metric}_mean"].iloc[0] if not orig_row.empty else 0)
        imp_vals.append(imp_row[f"{metric}_mean"].iloc[0] if not imp_row.empty else 0)

    ax.bar(x - width / 2, orig_vals, width, label="Original", alpha=0.8, color="#1f77b4")
    ax.bar(x + width / 2, imp_vals, width, label="Optimized (G6)", alpha=0.8, color="#ff7f0e")

    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[m] for m in models])
    ax.set_ylabel(ylabel)
    ax.set_title(f"Original vs Improved — {title}")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    if metric in ("roc_auc",):
        ax.axhline(0.5, color="red", linestyle="--", alpha=0.5, label="Random (0.5)")
    if metric == "accuracy":
        ax.axhline(0.6167, color="darkred", linestyle="--", alpha=0.5, label="Always-UP (0.6167)")

    ax.legend()

    # Add value labels
    for i, v in enumerate(orig_vals):
        ax.text(i - width / 2, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    for i, v in enumerate(imp_vals):
        ax.text(i + width / 2, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(viz_dir / f"original_vs_improved_{metric}.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_fold_level_performance(wf_df: pd.DataFrame, viz_dir: Path) -> None:
    """Fold-level performance by model."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    metrics = ["accuracy", "balanced_accuracy", "roc_auc", "mcc"]
    titles = ["Accuracy", "Balanced Accuracy", "ROC-AUC", "MCC"]

    for idx, (metric, title) in enumerate(zip(metrics, titles)):
        ax = axes[idx // 2, idx % 2]
        for m in MODEL_NAMES:
            sub = wf_df[wf_df["model"] == m].sort_values("fold")
            ax.plot(sub["fold"], sub[metric], marker="o", label=MODEL_LABELS[m], linewidth=2)
        ax.set_xlabel("Fold")
        ax.set_ylabel(title)
        ax.set_title(f"{title} by Fold")
        ax.set_xticks([0, 1, 2])
        ax.legend()
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(viz_dir / "fold_level_performance.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_feature_importance(viz_dir: Path) -> None:
    """Feature importance from RF and XGBoost (indicative only, not causation)."""
    # These values are from Part 7 analysis (top features)
    rf_features = ["us10y", "us10y_level", "vol_5", "vix_level", "macd_signal", "atr_14_pct",
                   "gold_silver_ratio", "vol_20"]
    rf_importance = [0.0498, 0.0454, 0.0246, 0.0227, 0.0208, 0.0204, 0.0194, 0.0193]

    xgb_features = ["roc_5", "mom_log_5", "us10y_level", "close_sma10_ratio", "us10y",
                    "macd_signal", "close_sma50_ratio", "mom_20"]
    xgb_importance = [0.0239, 0.0237, 0.0208, 0.0194, 0.0191, 0.0189, 0.0187, 0.0182]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # RF
    axes[0].barh(range(len(rf_features)), rf_importance, alpha=0.8, color="#1f77b4")
    axes[0].set_yticks(range(len(rf_features)))
    axes[0].set_yticklabels(rf_features)
    axes[0].set_xlabel("Importance (Mean Decrease in Impurity)")
    axes[0].set_title("Random Forest — Top Features (Indicative Only)")
    axes[0].grid(axis="x", alpha=0.3)
    axes[0].invert_yaxis()

    # XGB
    axes[1].barh(range(len(xgb_features)), xgb_importance, alpha=0.8, color="#ff7f0e")
    axes[1].set_yticks(range(len(xgb_features)))
    axes[1].set_yticklabels(xgb_features)
    axes[1].set_xlabel("Importance (Gain)")
    axes[1].set_title("XGBoost — Top Features (Indicative Only)")
    axes[1].grid(axis="x", alpha=0.3)
    axes[1].invert_yaxis()

    plt.tight_layout()
    plt.savefig(viz_dir / "feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_regime_performance(regime_df: pd.DataFrame, viz_dir: Path) -> None:
    """Model performance by market regime."""
    regimes = sorted([r for r in regime_df["regime"].unique() if r != "ALL"])

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for idx, model in enumerate(MODEL_NAMES):
        ax = axes[idx]
        sub = regime_df[regime_df["model"] == model].set_index("regime").loc[regimes]
        x = np.arange(len(regimes))
        means = sub["balanced_accuracy_mean"].values
        stds = sub["balanced_accuracy_std"].values
        ax.bar(x, means, yerr=stds, capsize=5, alpha=0.8, color="#2ca02c")
        ax.set_xticks(x)
        ax.set_xticklabels([r.replace("|", " |\n") for r in regimes], rotation=0, ha="center")
        ax.set_ylabel("Balanced Accuracy")
        ax.set_title(f"{MODEL_LABELS[model]} — Balanced Accuracy by Regime")
        ax.grid(axis="y", alpha=0.3)
        ax.axhline(0.5, color="red", linestyle="--", alpha=0.5, label="Random (0.5)")
        ax.legend()

    plt.tight_layout()
    plt.savefig(viz_dir / "regime_performance.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_all_comparison(opt_df: pd.DataFrame, viz_dir: Path) -> None:
    """Combined comparison of all metrics for original vs improved."""
    metrics = [
        ("test_accuracy", "Accuracy"),
        ("test_balanced_accuracy", "Balanced Accuracy"),
        ("test_f1_macro", "Macro F1"),
        ("test_roc_auc", "ROC-AUC"),
        ("test_mcc", "MCC"),
        ("test_brier", "Brier Score"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.ravel()

    for idx, (metric, label) in enumerate(metrics):
        ax = axes[idx]
        models = MODEL_NAMES
        x = np.arange(len(models))
        width = 0.35

        orig_vals = []
        imp_vals = []
        for m in models:
            orig_row = opt_df[(opt_df["model"] == m) & (opt_df["variant"] == "original")]
            imp_row = opt_df[(opt_df["model"] == m) & (opt_df["variant"] == "optimized")]
            orig_vals.append(orig_row[f"{metric}_mean"].iloc[0] if not orig_row.empty else 0)
            imp_vals.append(imp_row[f"{metric}_mean"].iloc[0] if not imp_row.empty else 0)

        ax.bar(x - width / 2, orig_vals, width, label="Original", alpha=0.8, color="#1f77b4")
        ax.bar(x + width / 2, imp_vals, width, label="Optimized (G6)", alpha=0.8, color="#ff7f0e")

        ax.set_xticks(x)
        ax.set_xticklabels([m.upper() for m in models], rotation=0)
        ax.set_ylabel(label)
        ax.set_title(f"{label} — Original vs Improved")
        ax.grid(axis="y", alpha=0.3)
        if idx == 0:
            ax.legend()

    plt.tight_layout()
    plt.savefig(viz_dir / "all_metrics_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()


# --------------------------------------------------------------------------- Main

def main() -> None:
    print("=" * 60)
    print("PART 8 VISUALIZATIONS — Improvement-Specific Comparison Charts")
    print("=" * 60)
    print()

    viz_dir = VIZ_DIR
    viz_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    opt_df = load_optimization_results()
    wf_df = load_walk_forward_results()
    regime_df = load_regime_performance()

    # Generate all charts
    print("[chart] Original vs Improved — Accuracy")
    plot_original_vs_improved_accuracy(opt_df, viz_dir)

    print("[chart] Original vs Improved — Balanced Accuracy")
    plot_metric_comparison(opt_df, "test_balanced_accuracy", "Balanced Accuracy", "Balanced Accuracy", viz_dir)

    print("[chart] Original vs Improved — Macro F1")
    plot_metric_comparison(opt_df, "test_f1_macro", "Macro F1", "Macro F1", viz_dir)

    print("[chart] Original vs Improved — ROC-AUC")
    plot_metric_comparison(opt_df, "test_roc_auc", "ROC-AUC", "ROC-AUC", viz_dir)

    print("[chart] Original vs Improved — MCC")
    plot_metric_comparison(opt_df, "test_mcc", "MCC", "MCC", viz_dir)

    print("[chart] Original vs Improved — Brier Score")
    plot_metric_comparison(opt_df, "test_brier", "Brier Score", "Brier Score", viz_dir)

    print("[chart] All metrics comparison")
    plot_all_comparison(opt_df, viz_dir)

    print("[chart] Fold-level performance")
    plot_fold_level_performance(wf_df, viz_dir)

    print("[chart] Feature importance")
    plot_feature_importance(viz_dir)

    print("[chart] Regime performance")
    plot_regime_performance(regime_df, viz_dir)

    print()
    print("=" * 60)
    print("VISUALIZATIONS COMPLETE")
    print("=" * 60)
    print()
    print("Charts saved to:")
    for f in sorted(viz_dir.glob("*.png")):
        print(f"  {f}")
    print()
    print("Does NOT overwrite model_evaluation_visuals/ module.")


if __name__ == "__main__":
    main()
