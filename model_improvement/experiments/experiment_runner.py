"""
model_improvement/experiments/experiment_runner.py
--------------------------------------------------
Generic runner for controlled chronological walk-forward experiments.

Used by:
* experiments/experiment_a.py        (technical indicators only)
* experiments/experiment_b.py        (technical + external indicators)
* experiments/feature_ablation.py    (controlled feature-group ablations)

Every experiment uses the SAME purged walk-forward splits so test periods
are identical across models and feature sets (Phase 5 requirement).
"""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]   # D:/FYP/model_improvement
FYP = Path(__file__).resolve().parents[2]    # D:/FYP
for p in (str(ROOT), str(FYP)):
    if p not in sys.path:
        sys.path.insert(0, p)

import time

import numpy as np
import pandas as pd

from validation.model_evaluation import evaluate_fold, compute_metrics
from validation.purged_walk_forward import purged_walk_forward_splits, HORIZON


def make_splits(n: int, index: pd.DatetimeIndex, init_train: int,
                val_size: int, test_size: int, max_folds: int | None = None,
                embargo: int = 0):
    return purged_walk_forward_splits(
        n, index, init_train=init_train, val_size=val_size,
        test_size=test_size, gap=HORIZON, embargo=embargo, max_folds=max_folds,
    )


def run_experiment(
    experiment: str,
    X: pd.DataFrame,
    y: pd.Series,
    close: pd.Series,
    splits,
    model_names: list[str],
    factories: dict,              # name -> factory(params) -> unfitted pipeline
    param_grids: dict,            # name -> param grid
    use_calibration: dict | None = None,
    n_blocks: int = 24,
    n_bootstrap: int = 1000,
    seed: int = 42,
):
    """Run walk-forward evaluation for one experiment/feature set.

    Returns list of fold-result dicts (one row per model x fold).
    Baselines are computed inside evaluate_fold (test-period only).
    """
    use_calibration = use_calibration or {"logreg": True, "rf": True, "xgb": False}
    fold_results = []

    for split in splits:
        tr, va, te = split.tr_idx, split.va_idx, split.te_idx
        X_tr, X_va, X_te = X.iloc[tr], X.iloc[va], X.iloc[te]
        y_tr, y_va, y_te = y.iloc[tr], y.iloc[va], y.iloc[te]

        # Close prices aligned to each block (for baselines).
        close_tr = close.iloc[tr] if close is not None else None
        close_te = close.iloc[te] if close is not None else None

        print(f"  [{experiment}] Fold {split.fold}: train {split.train_start}->{split.train_end} "
              f"| val {split.val_start}->{split.val_end} | test {split.test_start}->{split.test_end}")

        for model_name in model_names:
            factory = factories[model_name]
            grid = param_grids[model_name]
            res = evaluate_fold(
                experiment=experiment, model_name=model_name,
                model_fn=factory, param_grid=grid,
                X_train=X_tr, y_train=y_tr,
                X_val=X_va, y_val=y_va,
                X_test=X_te, y_test=y_te,
                split_info=split,
                close_test=close_te, close_train=close_tr,
                n_blocks=n_blocks, n_bootstrap=n_bootstrap, seed=seed,
            )
            fold_results.append(res.to_dict())
            print(f"    {model_name:6s} acc={res.accuracy:.3f} bal={res.balanced_accuracy:.3f} "
                  f"f1={res.f1_macro:.3f} auc={res.roc_auc:.3f} mcc={res.mcc:.3f} "
                  f"| always-up={res.baseline_accuracy.get('always_up', float('nan')):.3f}")

    return fold_results


def aggregate(fold_results: list[dict]) -> pd.DataFrame:
    """Aggregate fold results by experiment + model (mean/std across folds)."""
    df = pd.DataFrame(fold_results)
    if df.empty:
        return df
    rows = []
    for (exp, model), g in df.groupby(["experiment", "model"]):
        r = {"experiment": exp, "model": model, "n_folds": len(g)}
        for col in ["accuracy", "balanced_accuracy", "precision", "recall", "f1", "f1_macro",
                    "f1_weighted", "roc_auc", "pr_auc", "log_loss", "brier", "mcc",
                    "train_time_s", "test_pred_time_s",
                    "pt_p_value", "mcnemar_vs_baseline_p",
                    "acc_ci_lo", "acc_ci_hi", "mcc_ci_lo", "mcc_ci_hi",
                    "brier_ci_lo", "brier_ci_hi", "brier_skill_vs_baseline"]:
            if col in g.columns:
                r[f"{col}_mean"] = float(g[col].mean())
                r[f"{col}_std"] = float(g[col].std())
        # baseline accuracies (test-period) - mean across folds
        for col in [c for c in g.columns if c.startswith("baseline_") and c.endswith("_accuracy")]:
            r[col] = float(g[col].mean())
        rows.append(r)
    return pd.DataFrame(rows)


def pooled_metrics(fold_results: list[dict], experiment: str, model: str) -> dict:
    """Metrics on concatenated out-of-sample test predictions across folds."""
    sub = [r for r in fold_results if r["experiment"] == experiment and r["model"] == model]
    if not sub:
        return {}
    # Reconstruct from stored confusion-matrix counts is not enough for probs;
    # instead we return aggregate stats computed from fold-level metrics.
    return {
        "n_folds": len(sub),
        "accuracy_mean": float(np.mean([s["accuracy"] for s in sub])),
        "accuracy_std": float(np.std([s["accuracy"] for s in sub])),
        "balanced_accuracy_mean": float(np.mean([s["balanced_accuracy"] for s in sub])),
        "roc_auc_mean": float(np.mean([s["roc_auc"] for s in sub])),
        "f1_macro_mean": float(np.mean([s["f1_macro"] for s in sub])),
        "mcc_mean": float(np.mean([s["mcc"] for s in sub])),
        "brier_mean": float(np.mean([s["brier"] for s in sub])),
    }


def save_fold_results(fold_results: list[dict], path: Path) -> pd.DataFrame:
    df = pd.DataFrame(fold_results)
    df.to_csv(path, index=False)
    return df
