"""
model_improvement/experiments/baselines.py
------------------------------------------
Phase 2 / Phase 3: Establish correct baselines and compare against the
original (un-tuned) Logistic Regression, Random Forest and XGBoost.

Outputs:
  outputs/improvement/metrics/baseline_comparison.csv

For every test fold and every method (5 baselines + 3 original models) the
script reports accuracy, balanced accuracy, precision, recall, macro F1,
ROC-AUC, MCC, Brier score and the confusion matrix, plus the test-period
class distribution.  Baselines use only information available at the
prediction timestamp; the majority baseline is computed on the TEST period
only (never the full-dataset majority class).
"""

from __future__ import annotations

from pathlib import Path
import sys

# Make model_improvement/ and the FYP root importable when run as a script.
ROOT = Path(__file__).resolve().parents[1]   # D:/FYP/model_improvement
FYP = Path(__file__).resolve().parents[2]    # D:/FYP
for p in (str(ROOT), str(FYP)):
    if p not in sys.path:
        sys.path.insert(0, p)

import time

import numpy as np
import pandas as pd

from data import prepare_data
from validation.model_evaluation import compute_metrics, baseline_predictions
from validation.purged_walk_forward import purged_walk_forward_splits, HORIZON
from optimization.models import ORIGINAL_FACTORIES


def run_baselines(out_dir: Path, init_train: int = 1000, val_size: int = 200,
                  test_size: int = 200, n_blocks: int = 24, n_bootstrap: int = 1000,
                  seed: int = 42):
    out_dir = Path(out_dir)
    (out_dir / "metrics").mkdir(parents=True, exist_ok=True)

    res = prepare_data(with_external=True)
    d1 = res["d1"]
    close = d1["close"]

    results = []

    for exp_name, X, y, label in [
        ("A", res["X_a"], res["y_a"], "Experiment A (technical only)"),
        ("B", res["X_b"], res["y_b"], "Experiment B (technical + 5 external)"),
    ]:
        n = len(X)
        index = X.index
        splits = purged_walk_forward_splits(n, index, init_train=init_train,
                                            val_size=val_size, test_size=test_size,
                                            gap=HORIZON)
        print(f"\n=== {label} : {len(splits)} folds, {n} samples ===")

        for split in splits:
            tr, va, te = split.tr_idx, split.va_idx, split.te_idx
            X_tr, X_va, X_te = X.iloc[tr], X.iloc[va], X.iloc[te]
            y_tr, y_va, y_te = y.iloc[tr], y.iloc[va], y.iloc[te]

            # Close prices for baselines (aligned to the test block).
            close_te = close.loc[X_te.index]

            # ---------- Baselines (test-period information only) ----------
            base_preds = baseline_predictions(np.asarray(y_te), close_te)
            base_up_rate = float(np.asarray(y_te).mean())
            for bname, bp in base_preds.items():
                m = compute_metrics(np.asarray(y_te), bp, bp.astype(float))
                results.append({
                    "experiment": exp_name, "experiment_label": label,
                    "fold": split.fold, "method": "baseline:" + bname,
                    "test_start": split.test_start, "test_end": split.test_end,
                    "n_test": split.n_test, "test_up_rate": base_up_rate,
                    "train_start": split.train_start, "train_end": split.train_end,
                    **m,
                })

            # ---------- Original models (fixed hyperparameters) ----------
            for model_name in ["logreg", "rf", "xgb"]:
                t0 = time.perf_counter()
                pipe = ORIGINAL_FACTORIES[model_name]()
                X_train_full = pd.concat([X_tr, X_va])
                y_train_full = pd.concat([y_tr, y_va])
                pipe.fit(X_train_full, y_train_full)
                train_time = time.perf_counter() - t0

                t0 = time.perf_counter()
                if hasattr(pipe, "predict_proba"):
                    te_prob = pipe.predict_proba(X_te)[:, 1]
                else:
                    dec = pipe.decision_function(X_te)
                    te_prob = 1 / (1 + np.exp(-dec))
                te_pred = (te_prob >= 0.5).astype(int)
                pred_time = time.perf_counter() - t0

                m = compute_metrics(np.asarray(y_te), te_pred, te_prob)
                results.append({
                    "experiment": exp_name, "experiment_label": label,
                    "fold": split.fold, "method": "model:" + model_name,
                    "test_start": split.test_start, "test_end": split.test_end,
                    "n_test": split.n_test, "test_up_rate": base_up_rate,
                    "train_start": split.train_start, "train_end": split.train_end,
                    "train_time_s": train_time, "test_pred_time_s": pred_time,
                    **m,
                })

    df = pd.DataFrame(results)
    out_path = out_dir / "metrics" / "baseline_comparison.csv"
    df.to_csv(out_path, index=False)

    # Aggregate for readability
    agg = (
        df.groupby(["experiment", "method"])
        .agg(n_folds=("fold", "count"),
             accuracy=("accuracy", "mean"), accuracy_std=("accuracy", "std"),
             balanced_accuracy=("balanced_accuracy", "mean"),
             f1_macro=("f1", "mean"), f1_macro_std=("f1", "std"),
             roc_auc=("roc_auc", "mean"), mcc=("mcc", "mean"),
             brier=("brier", "mean"),
             precision=("precision", "mean"), recall=("recall", "mean"),
             )
        .reset_index()
    )
    agg_path = out_dir / "metrics" / "baseline_comparison_aggregate.csv"
    agg.to_csv(agg_path, index=False)

    print(f"\nSaved: {out_path}")
    print(f"Saved: {agg_path}")
    print("\n--- Aggregate (mean across folds) ---")
    print(agg.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    return df, agg


if __name__ == "__main__":
    run_baselines(Path("outputs/improvement"))
