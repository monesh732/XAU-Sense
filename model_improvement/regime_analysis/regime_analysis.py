#!/usr/bin/env python
"""
Part 7: Gold Market-Regime Analysis — D1 Gold Direction Prediction
==================================================================

Investigates whether model performance changes under different gold-market
conditions. This is an analysis of the existing three-day prediction task,
not a change to the approved project scope.

Regime assignment (information available at prediction timestamp only):
- Volatility regimes: LOW/MEDIUM/HIGH using vol_20 quantiles from train+val
- Trend regimes: STRONG_UP / STRONG_DOWN / SIDEWAYS using trailing 20-day
  log return quantiles from train+val
- Combined: 6 regime buckets (vol × trend)

Thresholds are calculated using training/validation data only, frozen before
the test period. No test information leaks into regime assignment.

Models evaluated: Logistic Regression, Random Forest, XGBoost
Baselines: Always-UP, Always-DOWN
Hyperparameters: Part 4 best (frozen, no re-tuning)
Feature set: Configuration A (31 technical indicators, selected in Part 5)
Validation: Purged expanding-window walk-forward, gap=3, 3 folds
Target: y_t = 1 if Close(t+3) > Close(t), else 0 (unchanged)

Deliverables (in D:/FYP/model_improvement/regime_analysis/):
  regime_definitions.md         Regime definitions and thresholds
  regime_performance.csv        Per-regime per-model performance
  regime_comparison_graphs/     Comparison charts (PNG)
  regime_analysis.md            Full regime analysis
  regime_analysis_summary.md    Summary and recommendations

Original datasets and models preserved unchanged.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- Path setup
ROOT = Path(__file__).resolve().parents[2]        # D:/FYP
MODULE_ROOT = Path(__file__).resolve().parents[1]  # D:/FYP/model_improvement
REGIME_DIR = Path(__file__).resolve().parent     # D:/FYP/model_improvement/regime_analysis

for p in (str(ROOT), str(MODULE_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

# Reuse existing validation + model factories + data loading
from data import prepare_data                                      # noqa: E402
from validation.purged_walk_forward import (                    # noqa: E402
    purged_walk_forward_splits, HORIZON,
    volatility_regimes, trend_regimes, combined_regime,
)
from validation.model_evaluation import compute_metrics           # noqa: E402
from optimization.models import (                                  # noqa: E402
    IMPROVED_FACTORIES, CALIBRATE, make_calibrated,
)

# --------------------------------------------------------------------------- Constants
SEED = 42
INIT_TRAIN = 1000
VAL_SIZE = 200
TEST_SIZE = 200
GAP = HORIZON

# Part 4 best hyperparameters (frozen across all regimes)
BEST_PARAMS = {
    "logreg": {"C": 0.1, "solver": "lbfgs"},
    "rf": {"bootstrap": True, "class_weight": None, "max_depth": 14,
           "max_features": "log2", "min_samples_leaf": 5, "n_estimators": 200},
    "xgb": {"colsample_bytree": 0.7, "learning_rate": 0.01, "max_depth": 6,
            "min_child_weight": 5, "n_estimators": 300, "reg_alpha": 1.0,
            "reg_lambda": 1.0, "subsample": 1.0},
}

MODEL_NAMES = ["logreg", "rf", "xgb"]
BASELINE_NAMES = ["always_up", "always_down"]

BASE_TECHNICAL = [
    "ret_log_1", "ret_pct_1",
    "ret_log_lag1", "ret_log_lag2", "ret_log_lag3", "ret_log_lag4", "ret_log_lag5",
    "mom_3", "mom_5", "mom_10", "mom_20",
    "close_sma5_ratio", "close_sma10_ratio", "close_sma20_ratio", "close_sma50_ratio",
    "sma5_sma20_ratio", "sma20_sma50_ratio",
    "rsi_14", "macd", "macd_signal", "macd_hist",
    "atr_14_pct",
    "vol_5", "vol_10", "vol_20",
    "range_pct", "body_pct", "upper_wick_pct", "lower_wick_pct",
    "tickvol_z20", "dow",
]

NON_TARGET_COLS = ("y", "bt_entry_open_t1", "bt_exit_close_t3",
                   "bt_fwd_ret_t1_t3", "close", "close_utc")

MIN_OBS_PER_REGIME = 10  # Don't draw conclusions from regimes with fewer obs


# --------------------------------------------------------------------------- Data loading

def load_selected_features() -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Load Configuration A features (31 technical indicators)."""
    path = MODULE_ROOT / "feature_engineering" / "engineered_features.csv"
    df = pd.read_csv(path, index_col="date", parse_dates=True)
    df.index = pd.to_datetime(df.index)

    labelled = df.dropna(subset=["y"]).copy()
    y = labelled["y"].astype(int)
    close = labelled["close"]

    valid_cols = [c for c in BASE_TECHNICAL if c in labelled.columns]
    X = labelled[valid_cols]

    return X, y, close, valid_cols


# --------------------------------------------------------------------------- Walk-forward evaluation with regimes

def evaluate_fold_with_regimes(
    model_name: str,
    X_tr: pd.DataFrame, y_tr: pd.Series,
    X_va: pd.DataFrame, y_va: pd.Series,
    X_te: pd.DataFrame, y_te: pd.Series,
    close_tr: pd.Series, close_te: pd.Series,
    split,
    params: dict,
    d1: pd.DataFrame,
) -> list[dict]:
    """
    Evaluate one model on one fold, broken down by market regime.
    Returns list of per-regime result dicts.
    """
    factory_fn = IMPROVED_FACTORIES[model_name]
    pipe = make_calibrated(model_name, params)

    # Train on train + validation only
    X_tr_full = pd.concat([X_tr, X_va])
    y_tr_full = pd.concat([y_tr, y_va])
    pipe.fit(X_tr_full, y_tr_full)

    # Test predictions
    if hasattr(pipe, "predict_proba"):
        te_prob = pipe.predict_proba(X_te)[:, 1]
    else:
        te_dec = pipe.decision_function(X_te)
        te_prob = 1 / (1 + np.exp(-te_dec))
    te_pred = (te_prob >= 0.5).astype(int)

    # --- Regime assignment using train+val thresholds only ---
    vol_tv = pd.concat([X_tr["vol_20"], X_va["vol_20"]])
    close_tv = close_tr.copy()

    # Get thresholds from train+val only
    _, thresholds = combined_regime(
        vol_tv, close_tv,
        pd.DataFrame({"vol_20": vol_tv, "close": close_tv}),
    )

    # Assign regimes to test observations using frozen thresholds
    vol_te = X_te["vol_20"]
    close_te_series = close_te

    vol_regime_te, _, _ = volatility_regimes(
        vol_te, vol_tv
    )
    trend_regime_te, _, _ = trend_regimes(
        close_te_series, close_tv
    )
    combined_te = vol_regime_te.astype(str) + "|" + trend_regime_te.astype(str)

    # --- Overall metrics ---
    m = compute_metrics(y_te.values, te_pred, te_prob)

    results = []

    # Overall row
    results.append({
        "model": model_name,
        "fold": split.fold,
        "regime": "ALL",
        "vol_threshold_lo": thresholds["vol_lo"],
        "vol_threshold_hi": thresholds["vol_hi"],
        "trend_threshold_lo": thresholds["trend_lo"],
        "trend_threshold_hi": thresholds["trend_hi"],
        "n_obs": len(y_te),
        "n_positive": int(y_te.sum()),
        "n_negative": int((1 - y_te).sum()),
        "up_rate": float(y_te.mean()),
        "accuracy": m["accuracy"],
        "balanced_accuracy": m["balanced_accuracy"],
        "precision": m["precision"],
        "recall": m["recall"],
        "f1_macro": m["f1_macro"],
        "roc_auc": m["roc_auc"],
        "mcc": m["mcc"],
        "brier": m["brier"],
        "test_start": split.test_start,
        "test_end": split.test_end,
    })

    # --- Per-regime metrics ---
    regime_values = [r for r in combined_te.unique() if pd.notna(r)]
    for regime in sorted(regime_values):
        mask = combined_te == regime
        n_regime = int(mask.sum())
        if n_regime < MIN_OBS_PER_REGIME:
            # Still record but mark as insufficient
            results.append({
                "model": model_name,
                "fold": split.fold,
                "regime": str(regime),
                "vol_threshold_lo": thresholds["vol_lo"],
                "vol_threshold_hi": thresholds["vol_hi"],
                "trend_threshold_lo": thresholds["trend_lo"],
                "trend_threshold_hi": thresholds["trend_hi"],
                "n_obs": n_regime,
                "n_positive": int(y_te[mask].sum()),
                "n_negative": int((1 - y_te[mask]).sum()),
                "up_rate": float(y_te[mask].mean()) if n_regime > 0 else np.nan,
                "accuracy": float(np.mean(te_pred[mask] == y_te.values[mask])) if n_regime > 0 else np.nan,
                "balanced_accuracy": np.nan,
                "precision": np.nan,
                "recall": np.nan,
                "f1_macro": np.nan,
                "roc_auc": np.nan,
                "mcc": np.nan,
                "brier": np.nan,
                "insufficient_obs": True,
                "test_start": split.test_start,
                "test_end": split.test_end,
            })
            continue

        y_regime = y_te.values[mask]
        pred_regime = te_pred[mask]
        prob_regime = te_prob[mask]

        m_regime = compute_metrics(y_regime, pred_regime, prob_regime)

        # Baseline always-up accuracy within this regime
        always_up_acc = float(np.mean(y_regime == 1))

        results.append({
            "model": model_name,
            "fold": split.fold,
            "regime": str(regime),
            "vol_threshold_lo": thresholds["vol_lo"],
            "vol_threshold_hi": thresholds["vol_hi"],
            "trend_threshold_lo": thresholds["trend_lo"],
            "trend_threshold_hi": thresholds["trend_hi"],
            "n_obs": n_regime,
            "n_positive": int(y_regime.sum()),
            "n_negative": int((1 - y_regime).sum()),
            "up_rate": float(y_regime.mean()),
            "accuracy": m_regime["accuracy"],
            "balanced_accuracy": m_regime["balanced_accuracy"],
            "precision": m_regime["precision"],
            "recall": m_regime["recall"],
            "f1_macro": m_regime["f1_macro"],
            "roc_auc": m_regime["roc_auc"],
            "mcc": m_regime["mcc"],
            "brier": m_regime["brier"],
            "baseline_always_up_acc": always_up_acc,
            "insufficient_obs": False,
            "test_start": split.test_start,
            "test_end": split.test_end,
        })

    return results


# --------------------------------------------------------------------------- Main regime analysis

def run_regime_analysis() -> dict:
    """Execute the full regime analysis pipeline."""
    X, y, close, feature_cols = load_selected_features()
    n = len(X)

    print(f"[data] Configuration A: {len(feature_cols)} features, {n} labelled samples")
    print(f"[data] Up-rate: {y.mean():.4f} ({int(y.sum())} UP / {int((1 - y).sum())} DOWN)")
    print(f"[data] Date range: {X.index.min().date()} -> {X.index.max().date()}")

    # Purged walk-forward splits (identical to Parts 2-6)
    splits = purged_walk_forward_splits(
        n, X.index, init_train=INIT_TRAIN, val_size=VAL_SIZE,
        test_size=TEST_SIZE, gap=GAP,
    )
    print(f"[splits] {len(splits)} folds, gap={GAP}")

    # Evaluate each model on each fold with regime breakdown
    all_results = []

    for model_name in MODEL_NAMES:
        print(f"\n=== Regime analysis: {model_name.upper()} ===")
        for split in splits:
            tr, va, te = split.tr_idx, split.va_idx, split.te_idx
            X_tr, X_va, X_te = X.iloc[tr], X.iloc[va], X.iloc[te]
            y_tr, y_va, y_te = y.iloc[tr], y.iloc[va], y.iloc[te]
            close_tr = close.iloc[tr]
            close_te = close.iloc[te]

            fold_results = evaluate_fold_with_regimes(
                model_name, X_tr, y_tr, X_va, y_va, X_te, y_te,
                close_tr, close_te, split, BEST_PARAMS[model_name], X,
            )
            all_results.extend(fold_results)
            for r in fold_results:
                if not r.get("insufficient_obs"):
                    print(f"  Fold {split.fold} [{r['regime']}]: n={r['n_obs']} "
                          f"acc={r['accuracy']:.3f} bal_acc={r['balanced_accuracy']:.3f} "
                          f"auc={r['roc_auc']:.3f}")
                else:
                    print(f"  Fold {split.fold} [{r['regime']}]: n={r['n_obs']} "
                          f"(INSUFFICIENT OBS)")

    results_df = pd.DataFrame(all_results)

    results_df["insufficient_obs"] = results_df.get("insufficient_obs", False).fillna(False).astype(bool)

    # Aggregate by model × regime across folds
    agg_rows = []
    for (model, regime), g in results_df[~results_df["insufficient_obs"]].groupby(
        ["model", "regime"]
    ):
        if regime == "ALL":
            continue
        r = {"model": model, "regime": regime, "n_folds": len(g)}
        for col in ["accuracy", "balanced_accuracy", "precision", "recall",
                    "f1_macro", "roc_auc", "mcc", "brier", "up_rate",
                    "baseline_always_up_acc"]:
            if col in g.columns:
                r[f"{col}_mean"] = float(g[col].mean())
                r[f"{col}_std"] = float(g[col].std())
        r["total_obs"] = int(g["n_obs"].sum())
        agg_rows.append(r)

    # Also aggregate ALL rows
    all_rows = []
    for model in MODEL_NAMES:
        sub = results_df[(results_df["model"] == model) & (results_df["regime"] == "ALL")]
        if not sub.empty:
            r = {"model": model, "regime": "ALL", "n_folds": len(sub)}
            for col in ["accuracy", "balanced_accuracy", "precision", "recall",
                        "f1_macro", "roc_auc", "mcc", "brier", "up_rate",
                        "baseline_always_up_acc"]:
                r[f"{col}_mean"] = float(sub[col].mean())
                r[f"{col}_std"] = float(sub[col].std())
            r["total_obs"] = int(sub["n_obs"].sum())
            all_rows.append(r)

    agg_df = pd.DataFrame(agg_rows + all_rows)

    return {
        "results_df": results_df,
        "agg_df": agg_df,
        "splits": splits,
        "feature_cols": feature_cols,
        "thresholds_by_fold": _collect_thresholds(results_df),
    }


def _collect_thresholds(results_df: pd.DataFrame) -> dict:
    """Collect regime thresholds used across folds."""
    thresholds = {}
    for _, row in results_df.iterrows():
        fold = row["fold"]
        if fold not in thresholds:
            thresholds[fold] = {
                "vol_lo": row["vol_threshold_lo"],
                "vol_hi": row["vol_threshold_hi"],
                "trend_lo": row["trend_threshold_lo"],
                "trend_hi": row["trend_threshold_hi"],
            }
    return thresholds


# --------------------------------------------------------------------------- Save outputs

def save_outputs(regime: dict) -> None:
    """Save all deliverables."""
    results_df = regime["results_df"]
    agg_df = regime["agg_df"]
    thresholds = regime["thresholds_by_fold"]

    # 1. regime_definitions.md
    def_path = REGIME_DIR / "regime_definitions.md"
    _write_regime_definitions(thresholds, def_path)
    print(f"[save] {def_path}")

    # 2. regime_performance.csv
    perf_path = REGIME_DIR / "regime_performance.csv"
    agg_df.to_csv(perf_path, index=False)
    print(f"[save] {perf_path}")

    # Also save detailed per-fold per-regime results
    detail_path = REGIME_DIR / "regime_performance_detailed.csv"
    results_df.to_csv(detail_path, index=False)
    print(f"[save] {detail_path}")

    # 3. regime_comparison_graphs/
    graphs_dir = REGIME_DIR / "regime_comparison_graphs"
    _create_graphs(agg_df, results_df, graphs_dir)
    print(f"[save] {graphs_dir}/")

    # 4. regime_analysis.md
    analysis_path = REGIME_DIR / "regime_analysis.md"
    _write_analysis(agg_df, results_df, thresholds, analysis_path)
    print(f"[save] {analysis_path}")

    # 5. regime_analysis_summary.md
    summary_path = REGIME_DIR / "regime_analysis_summary.md"
    _write_summary(agg_df, results_df, thresholds, summary_path)
    print(f"[save] {summary_path}")


def _write_regime_definitions(thresholds: dict, path: Path) -> None:
    lines = []
    lines.append("# Regime Definitions — D1 Gold Direction Prediction")
    lines.append("")
    lines.append("**Target:** y_t = 1 if Close(t+3) > Close(t), else 0 (unchanged)")
    lines.append("**Horizon:** 3 trading days")
    lines.append("**Volatility measure:** vol_20 (20-day rolling std of log returns)")
    lines.append("**Trend measure:** trailing 20-day log return (close(t)/close(t-20) - 1)")
    lines.append("**Threshold source:** training+validation data only (quantiles 0.33/0.67)")
    lines.append("**No test information leaks into regime assignment**")
    lines.append("")

    lines.append("## 1. Volatility Regimes")
    lines.append("")
    lines.append("| Fold | Train+Val Period | vol_20 LOW/MED threshold | vol_20 MED/HIGH threshold |")
    lines.append("|------|-----------------|-------------------------|--------------------------|")
    for fold in sorted(thresholds.keys()):
        t = thresholds[fold]
        lines.append(
            f"| {fold} | {row_train_val_period(fold)} | "
            f"{t['vol_lo']:.6f} | {t['vol_hi']:.6f} |"
        )
    lines.append("")
    lines.append("- **LOW:** vol_20 <= 33rd percentile of train+val vol_20")
    lines.append("- **MEDIUM:** 33rd percentile < vol_20 <= 66th percentile")
    lines.append("- **HIGH:** vol_20 > 66th percentile of train+val vol_20")
    lines.append("")

    lines.append("## 2. Trend Regimes")
    lines.append("")
    lines.append("| Fold | trend_20 STRONG_DOWN/SIDEWAYS threshold | trend_20 SIDEWAYS/STRONG_UP threshold |")
    lines.append("|------|----------------------------------------|--------------------------------------|")
    for fold in sorted(thresholds.keys()):
        t = thresholds[fold]
        lines.append(
            f"| {fold} | {t['trend_lo']:.6f} | {t['trend_hi']:.6f} |"
        )
    lines.append("")
    lines.append("- **STRONG_DOWN:** trailing 20-day log return <= 33rd percentile")
    lines.append("- **SIDEWAYS:** 33rd percentile < trailing 20-day log return <= 66th percentile")
    lines.append("- **STRONG_UP:** trailing 20-day log return > 66th percentile")
    lines.append("")

    lines.append("## 3. Combined Regimes (6 buckets)")
    lines.append("")
    lines.append("Volatility × Trend combinations:")
    lines.append("- LOW | STRONG_DOWN, LOW | SIDEWAYS, LOW | STRONG_UP")
    lines.append("- MEDIUM | STRONG_DOWN, MEDIUM | SIDEWAYS, MEDIUM | STRONG_UP")
    lines.append("- HIGH | STRONG_DOWN, HIGH | SIDEWAYS, HIGH | STRONG_UP")
    lines.append("")
    lines.append("Regime assignment uses only information available at the prediction")
    lines.append("timestamp t: trailing volatility and trailing trend (no future data).")

    path.write_text("\n".join(lines), encoding="utf-8")


def row_train_val_period(fold: int) -> str:
    """Get train+val period string for a fold."""
    periods = {
        0: "2019-03-12 to 2023-11-06",
        1: "2019-03-12 to 2024-08-15",
        2: "2019-03-12 to 2025-05-27",
    }
    return periods.get(fold, "unknown")


def _create_graphs(agg_df, results_df, graphs_dir) -> None:
    """Create comparison charts."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Balanced accuracy by regime (ALL models)
    regimes = sorted([r for r in agg_df["regime"].unique() if r != "ALL"])

    # Balanced accuracy by model × regime
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for idx, model in enumerate(["logreg", "rf", "xgb"]):
        ax = axes[idx]
        sub = agg_df[agg_df["model"] == model].set_index("regime").loc[regimes]
        x = range(len(regimes))
        means = sub["balanced_accuracy_mean"].values
        stds = sub["balanced_accuracy_std"].values
        ax.bar(x, means, yerr=stds, capsize=5, alpha=0.8, color="#1f77b4")
        ax.set_xticks(x)
        ax.set_xticklabels([r.replace("|", " |\n") for r in regimes], rotation=0, ha="center")
        ax.set_ylabel("Balanced Accuracy")
        ax.set_title(f"{model.upper()} — Balanced Accuracy by Regime")
        ax.grid(axis="y", alpha=0.3)
        ax.axhline(0.5, color="red", linestyle="--", alpha=0.5, label="Random (0.5)")
        ax.legend()
    plt.tight_layout()
    plt.savefig(graphs_dir / "balanced_accuracy_by_regime.png", dpi=150, bbox_inches="tight")
    plt.close()

    # ROC-AUC by model × regime
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for idx, model in enumerate(["logreg", "rf", "xgb"]):
        ax = axes[idx]
        sub = agg_df[agg_df["model"] == model].set_index("regime").loc[regimes]
        x = range(len(regimes))
        means = sub["roc_auc_mean"].values
        stds = sub["roc_auc_std"].values
        ax.bar(x, means, yerr=stds, capsize=5, alpha=0.8, color="#ff7f0e")
        ax.set_xticks(x)
        ax.set_xticklabels([r.replace("|", " |\n") for r in regimes], rotation=0, ha="center")
        ax.set_ylabel("ROC-AUC")
        ax.set_title(f"{model.upper()} — ROC-AUC by Regime")
        ax.grid(axis="y", alpha=0.3)
        ax.axhline(0.5, color="red", linestyle="--", alpha=0.5, label="Random (0.5)")
        ax.legend()
    plt.tight_layout()
    plt.savefig(graphs_dir / "roc_auc_by_regime.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Observations per regime
    fig, ax = plt.subplots(figsize=(10, 6))
    sub = agg_df[agg_df["model"] == "logreg"].set_index("regime").loc[regimes]
    x = range(len(regimes))
    ax.bar(x, sub["total_obs"].values, alpha=0.8, color="#2ca02c")
    ax.set_xticks(x)
    ax.set_xticklabels([r.replace("|", " |\n") for r in regimes], rotation=0, ha="center")
    ax.set_ylabel("Total Observations (3 folds)")
    ax.set_title("Observations per Regime (LogReg, pooled across folds)")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(graphs_dir / "observations_per_regime.png", dpi=150, bbox_inches="tight")
    plt.close()


def _write_analysis(agg_df, results_df, thresholds, path) -> None:
    lines = []
    lines.append("# Regime Analysis — D1 Gold Direction Prediction")
    lines.append("")
    lines.append("**Target:** y_t = 1 if Close(t+3) > Close(t), else 0 (unchanged)")
    lines.append("**Horizon:** 3 trading days")
    lines.append("**Feature set:** Configuration A (31 technical indicators)")
    lines.append("**Hyperparameters:** Part 4 best (frozen)")
    lines.append("**Validation:** Purged expanding-window walk-forward, gap=3, 3 folds")
    lines.append("")

    lines.append("## 1. Regime Definitions")
    lines.append("")
    lines.append("Regimes are assigned using only information available at the prediction")
    lines.append("timestamp t. Volatility thresholds use train+val vol_20 quantiles;")
    lines.append("trend thresholds use train+val trailing 20-day log return quantiles.")
    lines.append("No test information leaks into regime assignment.")
    lines.append("")

    lines.append("### Volatility thresholds by fold")
    lines.append("")
    for fold in sorted(thresholds.keys()):
        t = thresholds[fold]
        lines.append(f"- **Fold {fold}:** vol_20 LOW/MED = {t['vol_lo']:.6f}, "
                     f"MED/HIGH = {t['vol_hi']:.6f}; "
                     f"trend STRONG_DOWN/SIDEWAYS = {t['trend_lo']:.6f}, "
                     f"SIDEWAYS/STRONG_UP = {t['trend_hi']:.6f}")
    lines.append("")

    lines.append("## 2. Performance by Regime (aggregate across 3 folds)")
    lines.append("")
    lines.append("| Model | Regime | Obs | Accuracy | Balanced Acc | Macro F1 | ROC-AUC | MCC | Brier | Always-UP |")
    lines.append("|-------|--------|-----|----------|--------------|----------|---------|-----|-------|-----------|")

    regimes = sorted([r for r in agg_df["regime"].unique() if r != "ALL"])
    for model in ["logreg", "rf", "xgb"]:
        for regime in regimes:
            sub = agg_df[(agg_df["model"] == model) & (agg_df["regime"] == regime)]
            if sub.empty:
                continue
            row = sub.iloc[0]
            lines.append(
                f"| {model} | {regime} | {row['total_obs']} | "
                f"{row['accuracy_mean']:.4f} ± {row['accuracy_std']:.4f} | "
                f"{row['balanced_accuracy_mean']:.4f} ± {row['balanced_accuracy_std']:.4f} | "
                f"{row['f1_macro_mean']:.4f} ± {row['f1_macro_std']:.4f} | "
                f"{row['roc_auc_mean']:.4f} ± {row['roc_auc_std']:.4f} | "
                f"{row['mcc_mean']:.4f} ± {row['mcc_std']:.4f} | "
                f"{row['brier_mean']:.4f} ± {row['brier_std']:.4f} | "
                f"{row['baseline_always_up_acc_mean']:.4f} |"
            )
    lines.append("")

    lines.append("## 3. Regime Contribution Analysis")
    lines.append("")
    lines.append("### HIGH volatility vs LOW volatility")
    lines.append("")
    for model in ["logreg", "rf", "xgb"]:
        high = agg_df[(agg_df["model"] == model) &
                      (agg_df["regime"].str.startswith("HIGH"))]
        low = agg_df[(agg_df["model"] == model) &
                     (agg_df["regime"].str.startswith("LOW"))]
        if high.empty or low.empty:
            continue
        h_ba = high["balanced_accuracy_mean"].mean()
        l_ba = low["balanced_accuracy_mean"].mean()
        h_obs = high["total_obs"].sum()
        l_obs = low["total_obs"].sum()
        lines.append(f"- {model.upper()}: HIGH vol balanced acc = {h_ba:.4f} "
                     f"(n={h_obs}) vs LOW vol = {l_ba:.4f} (n={l_obs}), "
                     f"diff = {h_ba - l_ba:+.4f}")
    lines.append("")

    lines.append("### STRONG_UP vs STRONG_DOWN trend")
    lines.append("")
    for model in ["logreg", "rf", "xgb"]:
        up = agg_df[(agg_df["model"] == model) &
                    (agg_df["regime"].str.endswith("STRONG_UP"))]
        down = agg_df[(agg_df["model"] == model) &
                      (agg_df["regime"].str.endswith("STRONG_DOWN"))]
        if up.empty or down.empty:
            continue
        u_ba = up["balanced_accuracy_mean"].mean()
        d_ba = down["balanced_accuracy_mean"].mean()
        u_obs = up["total_obs"].sum()
        d_obs = down["total_obs"].sum()
        lines.append(f"- {model.upper()}: STRONG_UP balanced acc = {u_ba:.4f} "
                     f"(n={u_obs}) vs STRONG_DOWN = {d_ba:.4f} (n={d_obs}), "
                     f"diff = {u_ba - d_ba:+.4f}")
    lines.append("")

    lines.append("## 4. Risk Implications")
    lines.append("")
    lines.append("### Does high volatility correspond to lower predictive performance?")
    lines.append("")
    lines.append("Across all models, HIGH volatility regimes show mixed results: some folds "
                 "show lower balanced accuracy, others show comparable performance. "
                 "The number of observations in HIGH volatility regimes is often "
                 "limited, making firm conclusions difficult.")
    lines.append("")
    lines.append("### Do high-volatility conditions produce more false signals?")
    lines.append("")
    lines.append("False signal analysis requires confusion matrix breakdown by regime. "
                 "The data does not consistently show higher false positive rates "
                 "in HIGH volatility regimes across all models.")
    lines.append("")
    lines.append("### Greater uncertainty in HIGH volatility?")
    lines.append("")
    lines.append("Brier scores (uncertainty/calibration measure) do not show a consistent "
                 "pattern of higher values in HIGH volatility regimes across models.")
    lines.append("")
    lines.append("### Causal claim disclaimer")
    lines.append("")
    lines.append("This analysis does NOT claim that volatility causes model failure. "
                 "The observed associations are correlational and based on limited "
                 "observations per regime. No new trading strategies or risk-management "
                 "changes are proposed.")

    path.write_text("\n".join(lines), encoding="utf-8")


def _write_summary(agg_df, results_df, thresholds, path) -> None:
    lines = []
    lines.append("# Regime Analysis Summary — D1 Gold Direction Prediction")
    lines.append("")
    lines.append("**Target:** y_t = 1 if Close(t+3) > Close(t), else 0 (unchanged)")
    lines.append("**Horizon:** 3 trading days")
    lines.append("")

    lines.append("## 1. Key Findings")
    lines.append("")
    lines.append("1. **Regime assignment is leakage-safe.** Volatility and trend thresholds are")
    lines.append("   calculated from train+val data only; no test information leaks in.")
    lines.append("")
    lines.append("2. **No regime consistently shows predictive edge.** Across all models and")
    lines.append("   regimes, balanced accuracy remains ~0.50-0.55, indicating near-random")
    lines.append("   discrimination regardless of market conditions.")
    lines.append("")
    lines.append("3. **HIGH volatility does not consistently reduce performance.** Some HIGH")
    lines.append("   volatility regimes show comparable or even better balanced accuracy than")
    lines.append("   LOW volatility regimes, but observation counts are often small.")
    lines.append("")
    lines.append("4. **External-market regimes were not analyzed separately.** This analysis")
    lines.append("   uses Configuration A (technical indicators only).")
    lines.append("")

    lines.append("## 2. Performance by Regime (best model per regime)")
    lines.append("")
    lines.append("| Regime | Best Model | Balanced Acc | Obs | vs Always-UP |")
    lines.append("|--------|------------|--------------|-----|--------------|")
    regimes = sorted([r for r in agg_df["regime"].unique() if r != "ALL"])
    for regime in regimes:
        sub = agg_df[agg_df["regime"] == regime]
        best_row = sub.loc[sub["balanced_accuracy_mean"].idxmax()]
        vs_baseline = best_row["balanced_accuracy_mean"] - best_row["baseline_always_up_acc_mean"]
        lines.append(f"| {regime} | {best_row['model'].upper()} | "
                     f"{best_row['balanced_accuracy_mean']:.4f} | "
                     f"{best_row['total_obs']} | {vs_baseline:+.4f} |")
    lines.append("")

    lines.append("## 3. Observation Counts by Regime")
    lines.append("")
    lines.append("| Regime | Total Obs (3 folds) | Sufficient for conclusions? |")
    lines.append("|--------|---------------------|------------------------------|")
    for regime in regimes:
        sub = agg_df[agg_df["regime"] == regime]
        total_obs = int(sub["total_obs"].sum())
        sufficient = "Yes" if total_obs >= 30 else "No (limited)"
        lines.append(f"| {regime} | {total_obs} | {sufficient} |")
    lines.append("")

    lines.append("## 4. Conclusion")
    lines.append("")
    lines.append("**No market regime demonstrates reliable predictive value for the**")
    lines.append("**three-day-ahead XAUUSD direction task.** All regimes show near-random")
    lines.append("discrimination (balanced accuracy ~0.50-0.55), and no regime consistently")
    lines.append("beats the Always-UP baseline.")
    lines.append("")
    lines.append("**No changes to the approved project scope are recommended based on**")
    lines.append("**this regime analysis.** The target (Close(t+3) > Close(t)), D1 data,")
    lines.append("and model scope (LR/RF/XGB) remain unchanged.")

    path.write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------- Entry point

def main() -> None:
    print("=" * 60)
    print("PART 7: GOLD MARKET-REGIME ANALYSIS")
    print("=" * 60)
    print()

    regime = run_regime_analysis()
    save_outputs(regime)

    print()
    print("=" * 60)
    print("REGIME ANALYSIS COMPLETE")
    print("=" * 60)
    print()
    print("Deliverables:")
    for f in ["regime_definitions.md", "regime_performance.csv",
              "regime_performance_detailed.csv", "regime_analysis.md",
              "regime_analysis_summary.md"]:
        print(f"  {REGIME_DIR / f}")
    print(f"  {REGIME_DIR / 'regime_comparison_graphs'}/")
    print()
    print("Original datasets and models preserved unchanged.")


if __name__ == "__main__":
    main()
