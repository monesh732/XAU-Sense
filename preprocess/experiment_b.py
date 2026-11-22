#!/usr/bin/env python
"""
Experiment B — D1 Three-Day-Ahead Direction Prediction with External Indicators
================================================================================
Extends Experiment A by adding 5 external market indicators:
1. DXY — US Dollar Index
2. VIX — CBOE Volatility Index
3. US10Y — US 10-Year Treasury Yield (FRED DGS10)
4. SPX — S&P 500 Index
5. Silver — COMEX Silver Futures

Pipeline:
1. Load D1 data (from preprocess.py)
2. Load/merge external data with availability-aware merging
3. Build features (technical + external)
4. Walk-forward training (same as Experiment A)
5. Evaluate and compare with Experiment A

Outputs:
- out/features_experiment_B.csv
- outputs/results/experiment_B_results.csv
- outputs/models/experiment_B/ (trained models)
- outputs/results/experiment_B_vs_A_comparison.csv
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# Local imports
sys.path.insert(0, str(Path(__file__).parent))
from preprocess.preprocess import (
    load_h1, h1_to_d1, build_features, model_ready,
    walk_forward_splits, leakage_checks, TECH_FEATURES, EXT_FEATURES,
    BACKTEST_COLS, HORIZON, add_external, EXT_AVAILABILITY_HOURS
)
from external_data import load_external_data, check_external_coverage, build_external_features

# Model training imports
sys.path.insert(0, str(Path(__file__).parent.parent / "models"))
from model_factory import get_all_models, validate_features
from evaluate import evaluate_predictions, save_results, print_summary, EvaluationResult


# --------------------------------------------------------------------------- Constants
DEFAULT_INIT_TRAIN = 1000
DEFAULT_VAL_SIZE = 200
DEFAULT_TEST_SIZE = 200
DEFAULT_N_BLOCKS = 24
DEFAULT_N_BOOTSTRAP = 1000


# --------------------------------------------------------------------------- Data Preparation
def prepare_experiment_b_data(
    h1_path: Path,
    ext_dir: Path,
    out_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    """
    Full Experiment B data preparation pipeline.
    Returns: (X, y, tech_feature_cols, ext_feature_cols)
    """
    print(f"\n{'='*60}")
    print("EXPERIMENT B — DATA PREPARATION")
    print(f"{'='*60}")

    # 1. Load and resample H1 -> D1
    print(f"[1/5] Loading H1 data from {h1_path}...")
    h1 = load_h1(h1_path)
    d1 = h1_to_d1(h1)
    print(f"    D1 bars: {len(d1)}, {d1.index.min().date()} -> {d1.index.max().date()}")

    # 2. Load external data
    print(f"[2/5] Loading external data from {ext_dir}...")
    ext = load_external_data(ext_dir)

    # 3. Check coverage
    print("[3/5] Checking external data coverage...")
    coverage = check_external_coverage(ext, str(d1.index.min().date()), str(d1.index.max().date()))
    for name, info in coverage.items():
        status = "OK" if info.get("covers_d1_start") and info.get("covers_d1_end") else "PARTIAL"
        print(f"    {name}: {info['n_observations']} obs, {info['obs_start']} -> {info['obs_end']} [{status}]")
        if "warning" in info:
            print(f"      WARNING: {info['warning']}")

    # 4. Availability-aware merge
    print("[4/5] Merging external data with D1 (availability-aware)...")
    d1_ext = add_external(d1, ext)
    print(f"    Merged shape: {d1_ext.shape}")

    # 5. Build features (technical + external)
    print("[5/5] Building features...")
    features = build_features(d1_ext, with_external=True)
    print(f"    Features shape: {features.shape}")
    print(f"    Technical features: {len(TECH_FEATURES)}")
    print(f"    External features: {len(EXT_FEATURES)}")

    # Save merged features
    out_dir.mkdir(parents=True, exist_ok=True)
    features_path = out_dir / "features_experiment_B.csv"
    features.to_csv(features_path)
    print(f"    Saved: {features_path}")

    # Also save the merged D1+external for inspection
    d1_ext_path = out_dir / "d1_with_external.csv"
    d1_ext.to_csv(d1_ext_path)
    print(f"    Saved: {d1_ext_path}")

    # Prepare model-ready data
    X, y = model_ready(features, with_external=True)
    print(f"\n[Model-ready] X: {X.shape}, y: {len(y)}")
    print(f"    Up-rate: {y.mean():.4f}")
    print(f"    Date range: {X.index.min().date()} -> {X.index.max().date()}")

    # Verify feature columns
    all_features = list(TECH_FEATURES) + list(EXT_FEATURES)
    # Filter to only features that actually exist in X (handles missing external indicators)
    available_features = [c for c in all_features if c in X.columns]
    missing = set(available_features) - set(X.columns)
    if missing:
        raise ValueError(f"Missing features in X: {missing}")
    extra = set(X.columns) - set(available_features)
    if extra:
        print(f"    Note: Extra columns in X (will be dropped): {extra}")

    X = X[available_features]  # Ensure correct order

    return X, y, TECH_FEATURES, EXT_FEATURES


# --------------------------------------------------------------------------- Walk-Forward Training
def run_walk_forward_experiment_b(
    X: pd.DataFrame,
    y: pd.Series,
    feature_cols: list[str],
    init_train: int,
    val_size: int,
    test_size: int,
    output_dir: Path,
) -> list[EvaluationResult]:
    """Run walk-forward validation for all models on Experiment B features."""
    models = get_all_models()
    splits = list(walk_forward_splits(len(X), init_train, val_size, test_size))

    all_results = []
    fold_models = {m.name: [] for m in models}

    for fold_idx, (tr_idx, va_idx, te_idx) in enumerate(splits):
        print(f"\n{'='*60}")
        print(f"FOLD {fold_idx + 1}/{len(splits)}")
        print(f"{'='*60}")

        X_tr, X_va, X_te = X.iloc[tr_idx], X.iloc[va_idx], X.iloc[te_idx]
        y_tr, y_va, y_te = y.iloc[tr_idx], y.iloc[va_idx], y.iloc[te_idx]

        print(f"Train: {X_tr.index[0].date()} -> {X_tr.index[-1].date()} ({len(X_tr)} samples, up-rate={y_tr.mean():.3f})")
        print(f"Val:   {X_va.index[0].date()} -> {X_va.index[-1].date()} ({len(X_va)} samples, up-rate={y_va.mean():.3f})")
        print(f"Test:  {X_te.index[0].date()} -> {X_te.index[-1].date()} ({len(X_te)} samples, up-rate={y_te.mean():.3f})")

        for model_config in models:
            print(f"\n  Training {model_config.name}...")

            # Train on train + val combined
            X_train_full = pd.concat([X_tr, X_va])
            y_train_full = pd.concat([y_tr, y_va])

            pipeline = model_config.pipeline
            pipeline.fit(X_train_full, y_train_full)

            # Validation predictions
            y_va_pred = pipeline.predict(X_va)
            y_va_prob = pipeline.predict_proba(X_va)[:, 1]

            from evaluate import accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
            val_acc = accuracy_score(y_va, y_va_pred)
            val_bal_acc = balanced_accuracy_score(y_va, y_va_pred)
            val_f1 = f1_score(y_va, y_va_pred, zero_division=0)
            val_auc = roc_auc_score(y_va, y_va_prob) if len(np.unique(y_va)) > 1 else 0.5

            print(f"    Val Accuracy: {val_acc:.4f}, BalAcc: {val_bal_acc:.4f}, F1: {val_f1:.4f}, AUC: {val_auc:.4f}")

            # Test predictions
            y_te_pred = pipeline.predict(X_te)
            y_te_prob = pipeline.predict_proba(X_te)[:, 1]

            # Evaluate
            result = evaluate_predictions(
                y_te.values, y_te_pred, y_te_prob,
                model_name=model_config.name,
                fold=fold_idx,
                period="test",
                n_blocks=DEFAULT_N_BLOCKS,
                n_bootstrap=DEFAULT_N_BOOTSTRAP,
            )
            all_results.append(result)

            print(f"    Test Accuracy: {result.accuracy:.4f} (Majority: {result.majority_accuracy:.4f}) "
                  f"| BalAcc: {result.balanced_accuracy:.4f} | F1: {result.f1_score:.4f} | AUC: {result.roc_auc:.4f}")
            print(f"    PT p-value: {result.pt_p_value:.4f} | DM p(model better): {result.dm_p_model_better:.4f}")

            # Save fold model
            model_path = output_dir / f"{model_config.name}_fold{fold_idx}.joblib"
            joblib.dump({
                "pipeline": pipeline,
                "features": feature_cols,
                "fold": fold_idx,
                "train_end_date": str(X_train_full.index[-1].date()),
                "val_metrics": {
                    "accuracy": val_acc, "balanced_accuracy": val_bal_acc,
                    "f1": val_f1, "auc": val_auc,
                },
            }, model_path)

    return all_results


def refit_final_models(
    X: pd.DataFrame,
    y: pd.Series,
    feature_cols: list[str],
    output_dir: Path,
) -> dict[str, Any]:
    """Refit each model on ALL labelled data for production use."""
    models = get_all_models()
    final_models = {}

    print(f"\n{'='*60}")
    print("REFITTING FINAL MODELS ON ALL DATA")
    print(f"{'='*60}")

    for model_config in models:
        print(f"Training {model_config.name} on {len(X)} samples...")
        pipeline = model_config.pipeline
        pipeline.fit(X, y)

        model_path = output_dir / f"{model_config.name}_final.joblib"
        joblib.dump({
            "pipeline": pipeline,
            "features": feature_cols,
            "train_end_date": str(X.index[-1].date()),
            "n_samples": len(X),
            "up_rate": float(y.mean()),
        }, model_path)

        final_models[model_config.name] = pipeline
        print(f"  Saved: {model_path}")

    return final_models


# --------------------------------------------------------------------------- Comparison with Experiment A
def load_experiment_a_results(results_path: Path) -> pd.DataFrame:
    """Load Experiment A results for comparison."""
    if not results_path.exists():
        print(f"[compare] Experiment A results not found at {results_path}")
        return pd.DataFrame()
    return pd.read_csv(results_path)


def compare_experiments(
    exp_b_results: list[EvaluationResult],
    exp_a_results_path: Path,
    output_dir: Path,
) -> pd.DataFrame:
    """Compare Experiment B vs Experiment A results."""
    exp_a_df = load_experiment_a_results(exp_a_results_path)
    if exp_a_df.empty:
        return pd.DataFrame()

    exp_b_df = pd.DataFrame([r.to_dict() for r in exp_b_results])

    # Aggregate by model (mean across folds)
    exp_a_agg = exp_a_df.groupby("model").agg({
        "accuracy": "mean", "balanced_accuracy": "mean", "f1_score": "mean",
        "roc_auc": "mean", "log_loss": "mean", "brier_score": "mean",
        "brier_skill": "mean", "precision": "mean", "recall": "mean",
        "pt_p_value": "mean", "dm_p_model_better": "mean",
        "majority_accuracy": "first",
    }).reset_index()
    exp_a_agg["experiment"] = "A"

    exp_b_agg = exp_b_df.groupby("model").agg({
        "accuracy": "mean", "balanced_accuracy": "mean", "f1_score": "mean",
        "roc_auc": "mean", "log_loss": "mean", "brier_score": "mean",
        "brier_skill": "mean", "precision": "mean", "recall": "mean",
        "pt_p_value": "mean", "dm_p_model_better": "mean",
        "majority_accuracy": "first",
    }).reset_index()
    exp_b_agg["experiment"] = "B"

    # Merge for comparison
    comparison = exp_a_agg.merge(exp_b_agg, on="model", suffixes=("_A", "_B"))

    # Calculate differences
    for metric in ["accuracy", "balanced_accuracy", "f1_score", "roc_auc",
                   "log_loss", "brier_score", "brier_skill", "precision", "recall"]:
        comparison[f"{metric}_diff"] = comparison[f"{metric}_B"] - comparison[f"{metric}_A"]

    # Beat majority baseline?
    for exp in ["A", "B"]:
        comparison[f"beats_majority_{exp}"] = comparison[f"accuracy_{exp}"] > comparison[f"majority_accuracy_{exp}"]

    # Save
    out_path = output_dir / "experiment_B_vs_A_comparison.csv"
    comparison.to_csv(out_path, index=False)
    print(f"\n[compare] Comparison saved to {out_path}")

    # Print summary
    print("\n" + "="*80)
    print("EXPERIMENT B vs A COMPARISON (mean across folds)")
    print("="*80)
    cols = ["model", "accuracy_A", "accuracy_B", "accuracy_diff",
            "balanced_accuracy_A", "balanced_accuracy_B", "balanced_accuracy_diff",
            "f1_score_A", "f1_score_B", "f1_score_diff",
            "roc_auc_A", "roc_auc_B", "roc_auc_diff",
            "brier_skill_A", "brier_skill_B", "brier_skill_diff",
            "beats_majority_A", "beats_majority_B"]
    print(comparison[cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    return comparison


# --------------------------------------------------------------------------- Main
def main():
    ap = argparse.ArgumentParser(description="D1 Experiment B — Walk-Forward Training with External Indicators")
    ap.add_argument("--h1", default="data/XAUUSD_H1.csv", help="Path to H1 CSV")
    ap.add_argument("--ext-dir", default="ext", help="Directory with external CSVs")
    ap.add_argument("--out", default="outputs/experiment_B", help="Output directory")
    ap.add_argument("--init-train", type=int, default=DEFAULT_INIT_TRAIN)
    ap.add_argument("--val-size", type=int, default=DEFAULT_VAL_SIZE)
    ap.add_argument("--test-size", type=int, default=DEFAULT_TEST_SIZE)
    ap.add_argument("--exp-a-results", default="outputs/experiment_A/results/experiment_A_results.csv",
                    help="Path to Experiment A results for comparison")
    ap.add_argument("--skip-download", action="store_true", help="Skip external data download check")
    args = ap.parse_args()

    # Setup directories
    out_dir = Path(args.out)
    results_dir = out_dir / "results"
    models_dir = out_dir / "models"
    features_out_dir = Path("out")  # for features_experiment_B.csv
    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    features_out_dir.mkdir(parents=True, exist_ok=True)

    # Check external data exists
    ext_dir = Path(args.ext_dir)
    required_files = [ext_dir / f"{name}.csv" for name in ["dxy", "vix", "us10y", "spx", "silver"]]
    missing = [f for f in required_files if not f.exists()]

    if missing and not args.skip_download:
        print(f"[error] Missing external data files: {[str(f) for f in missing]}")
        print("Run: python -m preprocess.external_data --ext-dir ext --fred-key YOUR_KEY")
        print("Or use --skip-download to proceed with available data (will fail if files missing)")
        return 1

    # Prepare data
    X, y, tech_cols, ext_cols = prepare_experiment_b_data(
        Path(args.h1), ext_dir, features_out_dir
    )

    feature_cols = tech_cols + ext_cols

    print(f"\n[config] init_train={args.init_train}, val_size={args.val_size}, test_size={args.test_size}")
    print(f"[config] Total features: {len(feature_cols)} ({len(tech_cols)} tech + {len(ext_cols)} ext)")
    print(f"[config] Output: {out_dir}")

    # Run walk-forward
    all_results = run_walk_forward_experiment_b(
        X, y, feature_cols,
        init_train=args.init_train,
        val_size=args.val_size,
        test_size=args.test_size,
        output_dir=models_dir,
    )

    # Save results
    results_path = results_dir / "experiment_B_results.csv"
    save_results(all_results, str(results_path))

    # Print summary
    print_summary(all_results)

    # Refit final models
    refit_final_models(X, y, feature_cols, models_dir)

    # Compare with Experiment A
    comparison = compare_experiments(all_results, Path(args.exp_a_results), results_dir)

    # Save config
    config = {
        "experiment": "B",
        "h1_file": str(args.h1),
        "ext_dir": str(ext_dir),
        "feature_columns": feature_cols,
        "tech_features": tech_cols,
        "ext_features": ext_cols,
        "horizon_days": HORIZON,
        "init_train": args.init_train,
        "val_size": args.val_size,
        "test_size": args.test_size,
        "models": ["logreg", "rf", "xgb"],
        "n_folds": len(list(walk_forward_splits(len(X), args.init_train, args.val_size, args.test_size))),
        "date_range": f"{X.index[0].date()} -> {X.index[-1].date()}",
        "up_rate": float(y.mean()),
        "n_samples_total": len(X),
        "output_dir": str(out_dir),
    }
    with open(results_dir / "experiment_B_config.json", "w") as f:
        json.dump(config, f, indent=2)

    print(f"\n[done] All artifacts saved to {out_dir}/")
    print(f"  Features: out/features_experiment_B.csv")
    print(f"  Results:  {results_path}")
    print(f"  Models:   {models_dir}/")
    print(f"  Config:   {results_dir}/experiment_B_config.json")
    if not comparison.empty:
        print(f"  Compare:  {results_dir}/experiment_B_vs_A_comparison.csv")


if __name__ == "__main__":
    import time
    sys.exit(main())