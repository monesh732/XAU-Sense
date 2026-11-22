#!/usr/bin/env python
"""
Part 4: Controlled Model Optimization — D1 Gold Direction Prediction
=====================================================================

Controlled hyperparameter optimization for Logistic Regression, Random
Forest, and XGBoost using purged walk-forward validation.

Design rules (from audit + research integrity):
* Target unchanged: y_t = 1 if Close(t+3) > Close(t), else 0
* Chronological expanding-window walk-forward, gap=3 purge
* Hyperparameter selection on VALIDATION only — never on test
* All tried configurations recorded
* Reproducible random seeds (42)
* XGBoost: GPU (CUDA) tested; automatic CPU fallback if slower/unavailable
* Logistic Regression and Random Forest: CPU only
* Original models and outputs preserved unchanged

Deliverables (in D:/FYP/model_improvement/optimization/):
  optimization_configurations.csv   All tried configurations (per model)
  optimization_results.csv          Best result per model per fold (test)
  best_parameters.json              Best validation-selected params per model
  model_comparison.csv              Optimized vs original model comparison
  optimization_report.md            Full optimization report
  runtime_comparison.md             CPU vs GPU runtime for XGBoost
"""

from __future__ import annotations

import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- Path setup
ROOT = Path(__file__).resolve().parents[2]       # D:/FYP
MODULE_ROOT = Path(__file__).resolve().parents[1] # D:/FYP/model_improvement
OPT_DIR = Path(__file__).resolve().parent       # D:/FYP/model_improvement/optimization

for p in (str(ROOT), str(MODULE_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

# Reuse existing validation + feature pipeline
from data import prepare_data                                      # noqa: E402
from validation.purged_walk_forward import purged_walk_forward_splits, HORIZON  # noqa: E402
from validation.model_evaluation import compute_metrics, baseline_predictions   # noqa: E402
from optimization.models import (                                     # noqa: E402
    IMPROVED_FACTORIES, ORIGINAL_FACTORIES, PARAM_GRIDS, CALIBRATE,
    make_calibrated, XGB_CUDA,
)

# --------------------------------------------------------------------------- Constants
SEED = 42
INIT_TRAIN = 1000
VAL_SIZE = 200
TEST_SIZE = 200
GAP = HORIZON
N_BOOTSTRAP = 1000
N_BLOCKS = 24

# Max configurations per model for randomized search (keep search small)
MAX_CONFIGS = {
    "logreg": 40,
    "rf": 60,
    "xgb": 80,
}

# Use G6 combined features (from Part 3) for improved models,
# G1 (original 31) for the original-vs-improved comparison.
FEATURE_GROUPS = {
    "G1_technical": None,      # loaded separately from original features_experiment_A.csv
    "G6_combined": None,       # loaded from engineered_features.csv
}


# --------------------------------------------------------------------------- Data loading

def load_feature_sets() -> dict:
    """Load G1 (original) and G6 (combined engineered) feature sets with labels."""
    # G1: original Experiment A features (31 technical)
    g1_path = ROOT / "out" / "features_experiment_A.csv"
    g1 = pd.read_csv(g1_path, index_col="date", parse_dates=True)
    g1.index = pd.to_datetime(g1.index)

    # G6: combined engineered features from Part 3
    g6_path = OPT_DIR.parent / "feature_engineering" / "engineered_features.csv"
    g6 = pd.read_csv(g6_path, index_col="date", parse_dates=True)
    g6.index = pd.to_datetime(g6.index)

    # Align on common labelled index (drop last HORIZON rows with no label)
    def _xy(df: pd.DataFrame):
        labelled = df.dropna(subset=["y"]).copy()
        feat_cols = [c for c in labelled.columns
                     if c not in ("y", "bt_entry_open_t1", "bt_exit_close_t3",
                                  "bt_fwd_ret_t1_t3", "close", "close_utc")]
        X = labelled[feat_cols]
        y = labelled["y"].astype(int)
        close = labelled["close"]
        return X, y, close, feat_cols

    X1, y1, close1, cols1 = _xy(g1)
    X6, y6, close6, cols6 = _xy(g6)

    # Verify labels identical across feature sets
    assert y1.equals(y6), "Labels differ between G1 and G6"

    return {
        "G1_technical": (X1, y1, close1, cols1),
        "G6_combined": (X6, y6, close6, cols6),
    }


# --------------------------------------------------------------------------- Hyperparameter search

def random_search_configs(param_grid: dict, max_configs: int, seed: int) -> list[dict]:
    """Generate a controlled list of parameter configurations from a grid."""
    keys = list(param_grid.keys())
    values = [param_grid[k] for k in keys]
    all_combos = list(itertools.product(*values))

    rng = np.random.default_rng(seed)
    if len(all_combos) <= max_configs:
        selected = all_combos
    else:
        sel = rng.choice(len(all_combos), size=max_configs, replace=False)
        selected = [all_combos[i] for i in sorted(sel)]

    return [dict(zip(keys, combo)) for combo in selected]


def evaluate_config_on_val(model_name: str, factory_fn, params: dict,
                           X_train: pd.DataFrame, y_train: pd.Series,
                           X_val: pd.DataFrame, y_val: pd.Series) -> tuple[float, dict]:
    """
    Fit a model with given params on train, score on validation.
    Returns (val_balanced_accuracy, val_metrics_dict).
    """
    try:
        pipe = factory_fn(params)
        pipe.fit(X_train, y_train)
        if hasattr(pipe, "predict_proba"):
            va_prob = pipe.predict_proba(X_val)[:, 1]
        else:
            va_dec = pipe.decision_function(X_val)
            va_prob = 1 / (1 + np.exp(-va_dec))
        va_pred = (va_prob >= 0.5).astype(int)
        m = compute_metrics(y_val.values, va_pred, va_prob)
        return m["balanced_accuracy"], m
    except Exception:
        return -np.inf, {}


def optimize_model(model_name: str, factory_fn, param_grid: dict,
                   X_train: pd.DataFrame, y_train: pd.Series,
                   X_val: pd.DataFrame, y_val: pd.Series,
                   X_test: pd.DataFrame, y_test: pd.Series,
                   close_test: pd.Series,
                   max_configs: int, seed: int) -> dict:
    """
    Run controlled hyperparameter optimization for one model on one fold.

    Returns dict with:
      - best_params (validation-selected)
      - best_val_score
      - all_configs (list of {params, val_balanced_accuracy, ...})
      - test metrics for best model
      - best model predictions on test
    """
    configs = random_search_configs(param_grid, max_configs, seed)

    all_configs = []
    best_params = None
    best_val_score = -np.inf

    for params in configs:
        val_score, val_metrics = evaluate_config_on_val(
            model_name, factory_fn, params, X_train, y_train, X_val, y_val
        )
        all_configs.append({
            "model": model_name,
            "params": json.dumps(params, sort_keys=True),
            "val_balanced_accuracy": val_score,
            "val_accuracy": val_metrics.get("accuracy", np.nan),
            "val_roc_auc": val_metrics.get("roc_auc", np.nan),
            "val_f1_macro": val_metrics.get("f1_macro", np.nan),
            "val_mcc": val_metrics.get("mcc", np.nan),
        })
        if val_score > best_val_score:
            best_val_score = val_score
            best_params = params

    # Refit best model on train + validation, evaluate on test
    final_pipe = factory_fn(best_params if best_params else {})
    X_tr_full = pd.concat([X_train, X_val])
    y_tr_full = pd.concat([y_train, y_val])
    final_pipe.fit(X_tr_full, y_tr_full)

    if hasattr(final_pipe, "predict_proba"):
        te_prob = final_pipe.predict_proba(X_test)[:, 1]
    else:
        te_dec = final_pipe.decision_function(X_test)
        te_prob = 1 / (1 + np.exp(-te_dec))
    te_pred = (te_prob >= 0.5).astype(int)
    test_metrics = compute_metrics(y_test.values, te_pred, te_prob)

    return {
        "best_params": best_params,
        "best_val_score": best_val_score,
        "n_configs_tried": len(configs),
        "all_configs": all_configs,
        "test_metrics": test_metrics,
        "y_test_pred": te_pred,
        "y_test_prob": te_prob,
        "y_test_true": y_test.values,
    }


# --------------------------------------------------------------------------- Runtime comparison (CPU vs GPU XGBoost)

def measure_runtime(model_name: str, factory_fn, params: dict,
                    X_train: pd.DataFrame, y_train: pd.Series,
                    X_test: pd.DataFrame, n_repeats: int = 5) -> dict:
    """Measure training and prediction runtime for a model configuration."""
    # Training time
    pipe = factory_fn(params)
    t0 = time.perf_counter()
    pipe.fit(X_train, y_train)
    train_time = time.perf_counter() - t0

    # Prediction time (repeat for stability)
    pred_times = []
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        if hasattr(pipe, "predict_proba"):
            _ = pipe.predict_proba(X_test)[:, 1]
        else:
            _ = pipe.decision_function(X_test)
        pred_times.append(time.perf_counter() - t0)

    return {
        "train_time_s": train_time,
        "pred_time_mean_s": float(np.mean(pred_times)),
        "pred_time_std_s": float(np.std(pred_times)),
    }


# --------------------------------------------------------------------------- Main optimization

def run_optimization() -> dict:
    """Execute the full optimization pipeline."""
    feature_sets = load_feature_sets()

    # Use G6 combined features for optimization (improved feature set)
    X, y, close, feature_cols = feature_sets["G6_combined"]
    n = len(X)

    # Purged walk-forward splits (same as baseline, identical test observations)
    splits = purged_walk_forward_splits(
        n, X.index, init_train=INIT_TRAIN, val_size=VAL_SIZE,
        test_size=TEST_SIZE, gap=GAP,
    )
    print(f"[splits] {len(splits)} folds, gap={GAP}")
    for s in splits:
        print(f"  Fold {s.fold}: train {s.train_start}->{s.train_end} | "
              f"val {s.val_start}->{s.val_end} | test {s.test_start}->{s.test_end}")

    # ------------------------------------------------------------------ Optimize each model
    all_config_records = []   # every tried configuration across all folds
    fold_result_records = []  # best result per model per fold (test)

    factories = IMPROVED_FACTORIES
    grids = PARAM_GRIDS

    for model_name in ["logreg", "rf", "xgb"]:
        print(f"\n=== Optimizing {model_name.upper()} ===")
        factory_fn = factories[model_name]
        grid = grids[model_name]
        max_c = MAX_CONFIGS[model_name]

        for split in splits:
            tr, va, te = split.tr_idx, split.va_idx, split.te_idx
            X_tr, X_va, X_te = X.iloc[tr], X.iloc[va], X.iloc[te]
            y_tr, y_va, y_te = y.iloc[tr], y.iloc[va], y.iloc[te]
            close_te = close.iloc[te]

            result = optimize_model(
                model_name, factory_fn, grid,
                X_tr, y_tr, X_va, y_va, X_te, y_te, close_te,
                max_configs=max_c, seed=SEED,
            )

            # Record all tried configurations (with fold info)
            for cfg in result["all_configs"]:
                cfg["fold"] = split.fold
                cfg["train_start"] = split.train_start
                cfg["train_end"] = split.train_end
                cfg["val_start"] = split.val_start
                cfg["val_end"] = split.val_end
                all_config_records.append(cfg)

            # Record best test result for this fold
            tm = result["test_metrics"]
            fold_result_records.append({
                "model": model_name,
                "fold": split.fold,
                "train_start": split.train_start,
                "train_end": split.train_end,
                "val_start": split.val_start,
                "val_end": split.val_end,
                "test_start": split.test_start,
                "test_end": split.test_end,
                "n_train": split.n_train,
                "n_val": split.n_val,
                "n_test": split.n_test,
                "best_params": json.dumps(result["best_params"], sort_keys=True),
                "best_val_balanced_accuracy": result["best_val_score"],
                "test_accuracy": tm["accuracy"],
                "test_balanced_accuracy": tm["balanced_accuracy"],
                "test_precision": tm["precision"],
                "test_recall": tm["recall"],
                "test_f1_macro": tm["f1_macro"],
                "test_roc_auc": tm["roc_auc"],
                "test_mcc": tm["mcc"],
                "test_brier": tm["brier"],
                "test_log_loss": tm["log_loss"],
                "test_up_rate": tm["up_rate"],
                "test_n_positive": tm["n_positive"],
                "test_n_negative": tm["n_negative"],
                "tn": tm["tn"], "fp": tm["fp"], "fn": tm["fn"], "tp": tm["tp"],
                "best_config_index": int(np.argmax(
                    [c["val_balanced_accuracy"] for c in result["all_configs"]]
                )),
            })
            print(f"  Fold {split.fold}: best_val_bal_acc={result['best_val_score']:.4f}, "
                  f"test_acc={tm['accuracy']:.4f}, test_bal_acc={tm['balanced_accuracy']:.4f}")

    configs_df = pd.DataFrame(all_config_records)
    results_df = pd.DataFrame(fold_result_records)

    # ------------------------------------------------------------------ Best parameters per model
    # Select best params by mean validation balanced accuracy across folds
    best_params_summary = {}
    for model_name in ["logreg", "rf", "xgb"]:
        sub = configs_df[configs_df["model"] == model_name]
        # Aggregate by parameter configuration: mean val balanced accuracy across folds
        cfg_agg = (sub.groupby("params")["val_balanced_accuracy"]
                    .agg(["mean", "std", "count"])
                    .reset_index()
                    .sort_values("mean", ascending=False))
        best_cfg = cfg_agg.iloc[0]
        best_params_summary[model_name] = {
            "params": json.loads(best_cfg["params"]),
            "mean_val_balanced_accuracy": float(best_cfg["mean"]),
            "std_val_balanced_accuracy": float(best_cfg["std"]),
            "n_folds_tried": int(best_cfg["count"]),
            "n_configs": int(len(sub)),
        }
        print(f"\n[{model_name.upper()}] Best params: {best_params_summary[model_name]['params']}")
        print(f"  Mean val balanced accuracy: {best_params_summary[model_name]['mean_val_balanced_accuracy']:.4f}")

    # ------------------------------------------------------------------ Original (unoptimized) models for comparison
    print("\n=== Evaluating original (unoptimized) models on G1 features ===")
    X1, y1, close1, cols1 = feature_sets["G1_technical"]
    original_fold_results = []

    for split in splits:
        tr, va, te = split.tr_idx, split.va_idx, split.te_idx
        X_tr1, X_va1, X_te1 = X1.iloc[tr], X1.iloc[va], X1.iloc[te]
        y_tr1, y_va1, y_te1 = y1.iloc[tr], y1.iloc[va], y1.iloc[te]
        close_te1 = close1.iloc[te]

        for model_name in ["logreg", "rf", "xgb"]:
            factory_fn = ORIGINAL_FACTORIES[model_name]
            # Train on train+val (original pipeline: no tuning)
            X_tr_full1 = pd.concat([X_tr1, X_va1])
            y_tr_full1 = pd.concat([y_tr1, y_va1])
            pipe = factory_fn({})
            pipe.fit(X_tr_full1, y_tr_full1)

            if hasattr(pipe, "predict_proba"):
                te_prob = pipe.predict_proba(X_te1)[:, 1]
            else:
                te_dec = pipe.decision_function(X_te1)
                te_prob = 1 / (1 + np.exp(-te_dec))
            te_pred = (te_prob >= 0.5).astype(int)
            tm = compute_metrics(y_te1.values, te_pred, te_prob)

            original_fold_results.append({
                "model": f"{model_name}_original",
                "fold": split.fold,
                "test_accuracy": tm["accuracy"],
                "test_balanced_accuracy": tm["balanced_accuracy"],
                "test_precision": tm["precision"],
                "test_recall": tm["recall"],
                "test_f1_macro": tm["f1_macro"],
                "test_roc_auc": tm["roc_auc"],
                "test_mcc": tm["mcc"],
                "test_brier": tm["brier"],
                "tn": tm["tn"], "fp": tm["fp"], "fn": tm["fn"], "tp": tm["tp"],
            })

    orig_df = pd.DataFrame(original_fold_results)

    # ------------------------------------------------------------------ Aggregate comparison
    agg_rows = []
    for model_name in ["logreg", "rf", "xgb"]:
        # Optimized
        opt_sub = results_df[results_df["model"] == model_name]
        # Original
        orig_sub = orig_df[orig_df["model"] == f"{model_name}_original"]

        r = {"model": model_name, "variant": "optimized", "feature_set": "G6_combined"}
        for col in ["test_accuracy", "test_balanced_accuracy", "test_precision",
                    "test_recall", "test_f1_macro", "test_roc_auc", "test_mcc",
                    "test_brier", "test_log_loss"]:
            r[f"{col}_mean"] = float(opt_sub[col].mean())
            r[f"{col}_std"] = float(opt_sub[col].std())
        r["best_val_balanced_accuracy_mean"] = float(opt_sub["best_val_balanced_accuracy"].mean())
        r["best_params"] = best_params_summary[model_name]["params"]
        agg_rows.append(r)

        if not orig_sub.empty:
            r2 = {"model": model_name, "variant": "original", "feature_set": "G1_technical"}
            for col in ["test_accuracy", "test_balanced_accuracy", "test_precision",
                        "test_recall", "test_f1_macro", "test_roc_auc", "test_mcc",
                        "test_brier"]:
                r2[f"{col}_mean"] = float(orig_sub[col].mean())
                r2[f"{col}_std"] = float(orig_sub[col].std())
            r2["best_val_balanced_accuracy_mean"] = np.nan
            r2["best_params"] = "original (no tuning)"
            agg_rows.append(r2)

    agg_df = pd.DataFrame(agg_rows)

    # ------------------------------------------------------------------ Runtime comparison (CPU vs GPU XGBoost)
    print("\n=== XGBoost CPU vs GPU runtime comparison ===")
    # Use first fold's train+val for runtime measurement
    split0 = splits[0]
    tr0, va0 = split0.tr_idx, split0.va_idx
    X_tr0 = pd.concat([X.iloc[tr0], X.iloc[va0]])
    y_tr0 = pd.concat([y.iloc[tr0], y.iloc[va0]])
    X_te0 = X.iloc[splits[0].te_idx]

    # CPU XGBoost
    xgb_cpu_params = best_params_summary["xgb"]["params"].copy()
    # Force CPU
    runtime_cpu = measure_runtime(
        "xgb", lambda p: make_xgb_pipeline(p, device="cpu"),
        xgb_cpu_params, X_tr0, y_tr0, X_te0,
    )

    # GPU XGBoost (if available)
    runtime_gpu = None
    if XGB_CUDA:
        try:
            runtime_gpu = measure_runtime(
                "xgb", lambda p: make_xgb_pipeline(p, device="cuda"),
                xgb_cpu_params, X_tr0, y_tr0, X_te0,
            )
        except Exception as exc:
            print(f"  GPU runtime measurement failed: {exc}")
            runtime_gpu = None

    return {
        "configs_df": configs_df,
        "results_df": results_df,
        "orig_df": orig_df,
        "agg_df": agg_df,
        "best_params_summary": best_params_summary,
        "runtime_cpu": runtime_cpu,
        "runtime_gpu": runtime_gpu,
        "xgb_cuda_available": XGB_CUDA,
        "feature_cols": feature_cols,
        "splits": splits,
    }


def make_xgb_pipeline(params: dict, device: str):
    """Make XGBoost pipeline with specified device."""
    from optimization.models import make_xgb
    pipe = make_xgb(params)
    # Override device on the XGB classifier step
    xgb_clf = pipe.steps[-1][1]
    xgb_clf.set_params(device=device, tree_method="hist")
    return pipe


# --------------------------------------------------------------------------- Save outputs

def save_outputs(opt: dict) -> None:
    """Save all deliverables."""
    configs_df = opt["configs_df"]
    results_df = opt["results_df"]
    orig_df = opt["orig_df"]
    agg_df = opt["agg_df"]
    best_params = opt["best_params_summary"]

    # 1. optimization_configurations.csv
    cfg_path = OPT_DIR / "optimization_configurations.csv"
    # Flatten params JSON into columns for readability
    cfg_flat = configs_df.copy()
    cfg_flat.to_csv(cfg_path, index=False)
    print(f"[save] {cfg_path}")

    # 2. optimization_results.csv
    res_path = OPT_DIR / "optimization_results.csv"
    results_df.to_csv(res_path, index=False)
    print(f"[save] {res_path}")

    # 3. best_parameters.json
    bp_path = OPT_DIR / "best_parameters.json"
    bp_out = {}
    for model_name, info in best_params.items():
        bp_out[model_name] = info
    with open(bp_path, "w") as f:
        json.dump(bp_out, f, indent=2)
    print(f"[save] {bp_path}")

    # 4. model_comparison.csv
    comp_path = OPT_DIR / "model_comparison.csv"
    agg_df.to_csv(comp_path, index=False)
    print(f"[save] {comp_path}")

    # 5. optimization_report.md
    rep_path = OPT_DIR / "optimization_report.md"
    _write_optimization_report(agg_df, results_df, orig_df, best_params, rep_path)
    print(f"[save] {rep_path}")

    # 6. runtime_comparison.md
    rt_path = OPT_DIR / "runtime_comparison.md"
    _write_runtime_report(opt, rt_path)
    print(f"[save] {rt_path}")


def _write_optimization_report(agg_df, results_df, orig_df, best_params, path) -> None:
    lines = []
    lines.append("# Controlled Model Optimization Report — D1 Gold Direction Prediction")
    lines.append("")
    lines.append("**Target:** y_t = 1 if Close(t+3) > Close(t), else 0 (unchanged)")
    lines.append("**Horizon:** 3 trading days")
    lines.append("**Validation:** Purged expanding-window walk-forward, gap=3")
    lines.append("**Feature set:** G6_combined (74 engineered features from Part 3)")
    lines.append("**Random seed:** 42")
    lines.append("")

    lines.append("## 1. Best Parameters per Model (validation-selected)")
    lines.append("")
    for model_name, info in best_params.items():
        lines.append(f"### {model_name.upper()}")
        lines.append(f"- Parameters: `{json.dumps(info['params'])}`")
        lines.append(f"- Mean validation balanced accuracy: {info['mean_val_balanced_accuracy']:.4f} "
                     f"± {info['std_val_balanced_accuracy']:.4f}")
        lines.append(f"- Configurations tried: {info['n_configs']} across {info['n_folds_tried']} folds")
        lines.append("")

    lines.append("## 2. Optimized vs Original Model Comparison")
    lines.append("")
    lines.append("| Model | Variant | Feature Set | Accuracy | Balanced Acc | Macro F1 | ROC-AUC | MCC | Brier |")
    lines.append("|-------|---------|-------------|----------|--------------|----------|---------|-----|-------|")
    for _, row in agg_df.iterrows():
        lines.append(
            f"| {row['model']} | {row['variant']} | {row['feature_set']} | "
            f"{row['test_accuracy_mean']:.4f} ± {row['test_accuracy_std']:.4f} | "
            f"{row['test_balanced_accuracy_mean']:.4f} ± {row['test_balanced_accuracy_std']:.4f} | "
            f"{row['test_f1_macro_mean']:.4f} ± {row['test_f1_macro_std']:.4f} | "
            f"{row['test_roc_auc_mean']:.4f} ± {row['test_roc_auc_std']:.4f} | "
            f"{row['test_mcc_mean']:.4f} ± {row['test_mcc_std']:.4f} | "
            f"{row['test_brier_mean']:.4f} ± {row['test_brier_std']:.4f} |"
        )
    lines.append("")

    lines.append("## 3. Best Model by Metric (optimized variants)")
    lines.append("")
    opt_agg = agg_df[agg_df["variant"] == "optimized"]
    for metric in ["test_accuracy", "test_balanced_accuracy", "test_roc_auc", "test_f1_macro"]:
        best_row = opt_agg.loc[opt_agg[f"{metric}_mean"].idxmax()]
        label = metric.replace("test_", "").replace("_", " ").title()
        lines.append(f"- **Best {label}:** {best_row['model']} "
                     f"({best_row[f'{metric}_mean']:.4f} ± {best_row[f'{metric}_std']:.4f})")
    lines.append("")

    lines.append("## 4. Does Optimization Improve Over Original?")
    lines.append("")
    for model_name in ["logreg", "rf", "xgb"]:
        opt_row = opt_agg[opt_agg["model"] == model_name].iloc[0]
        orig_row = agg_df[(agg_df["model"] == model_name) &
                          (agg_df["variant"] == "original")].iloc[0]
        acc_diff = opt_row["test_accuracy_mean"] - orig_row["test_accuracy_mean"]
        ba_diff = opt_row["test_balanced_accuracy_mean"] - orig_row["test_balanced_accuracy_mean"]
        auc_diff = opt_row["test_roc_auc_mean"] - orig_row["test_roc_auc_mean"]
        lines.append(f"- **{model_name.upper()}**:")
        lines.append(f"  - Accuracy: {orig_row['test_accuracy_mean']:.4f} -> {opt_row['test_accuracy_mean']:.4f} ({acc_diff:+.4f})")
        lines.append(f"  - Balanced Acc: {orig_row['test_balanced_accuracy_mean']:.4f} -> {opt_row['test_balanced_accuracy_mean']:.4f} ({ba_diff:+.4f})")
        lines.append(f"  - ROC-AUC: {orig_row['test_roc_auc_mean']:.4f} -> {opt_row['test_roc_auc_mean']:.4f} ({auc_diff:+.4f})")
    lines.append("")

    lines.append("## 5. Research Integrity Notes")
    lines.append("- Target unchanged (Close(t+3) > Close(t))")
    lines.append("- Hyperparameter selection on validation data only")
    lines.append("- No test-set tuning or model selection based on final test results")
    lines.append("- All tried configurations recorded in optimization_configurations.csv")
    lines.append("- Original models and outputs preserved unchanged")
    lines.append("- Reproducible random seed (42)")

    path.write_text("\n".join(lines), encoding="utf-8")


def _write_runtime_report(opt: dict, path) -> None:
    lines = []
    lines.append("# XGBoost Runtime Comparison — CPU vs GPU")
    lines.append("")
    lines.append(f"**GPU:** NVIDIA Quadro T2000, 4 GB VRAM (CUDA available: {opt['xgb_cuda_available']})")
    lines.append(f"**Data:** ~1,200 training samples (fold 0 train+val), ~200 test samples")
    lines.append("")

    rc = opt["runtime_cpu"]
    lines.append("## CPU Runtime")
    lines.append(f"- Training: {rc['train_time_s']:.4f} s")
    lines.append(f"- Prediction (mean): {rc['pred_time_mean_s']*1000:.2f} ms "
                 f"± {rc['pred_time_std_s']*1000:.2f} ms")
    lines.append("")

    if opt["runtime_gpu"] is not None:
        rg = opt["runtime_gpu"]
        lines.append("## GPU Runtime (CUDA)")
        lines.append(f"- Training: {rg['train_time_s']:.4f} s")
        lines.append(f"- Prediction (mean): {rg['pred_time_mean_s']*1000:.2f} ms "
                     f"± {rg['pred_time_std_s']*1000:.2f} ms")
        lines.append("")
        train_ratio = rg["train_time_s"] / rc["train_time_s"]
        pred_ratio = rg["pred_time_mean_s"] / rc["pred_time_mean_s"]
        lines.append("## Comparison")
        lines.append(f"- Training time ratio (GPU/CPU): {train_ratio:.2f}x")
        lines.append(f"- Prediction time ratio (GPU/CPU): {pred_ratio:.2f}x")
        if train_ratio < 1.0:
            lines.append("- **GPU is faster for training** on this dataset size")
        else:
            lines.append("- **CPU is faster for training** (GPU overhead dominates on small data)")
        if pred_ratio < 1.0:
            lines.append("- **GPU is faster for prediction**")
        else:
            lines.append("- **CPU is faster for prediction**")
    else:
        lines.append("## GPU Runtime (CUDA)")
        lines.append("- GPU not available or measurement failed — CPU used")
        lines.append("- XGBoost runs on CPU (tree_method='hist', device='cpu')")

    lines.append("")
    lines.append("## Recommendation")
    if opt["runtime_gpu"] is not None and opt["runtime_gpu"]["train_time_s"] < opt["runtime_cpu"]["train_time_s"] * 0.8:
        lines.append("- Use GPU for XGBoost training (meaningful speedup)")
    else:
        lines.append("- Use CPU for XGBoost (GPU overhead not justified on ~2,000 observations)")

    path.write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------- Entry point

def main() -> None:
    print("=" * 60)
    print("PART 4: CONTROLLED MODEL OPTIMIZATION — D1 Gold Direction")
    print("=" * 60)
    print()

    opt = run_optimization()
    save_outputs(opt)

    print()
    print("=" * 60)
    print("OPTIMIZATION COMPLETE")
    print("=" * 60)
    print()
    print("Deliverables:")
    for f in ["optimization_configurations.csv", "optimization_results.csv",
              "best_parameters.json", "model_comparison.csv",
              "optimization_report.md", "runtime_comparison.md"]:
        print(f"  {OPT_DIR / f}")
    print()
    print("Original models and outputs unchanged.")


if __name__ == "__main__":
    main()
