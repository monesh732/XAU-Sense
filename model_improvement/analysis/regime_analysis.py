"""
model_improvement/analysis/regime_analysis.py
---------------------------------------------
Stage 6 / Phase 7: Market regime analysis.

Splits the out-of-sample test predictions by market regime defined using ONLY
information available at the prediction time (training+validation thresholds,
never the test set):

  Volatility regime (from trailing 20-day realised vol):
    LOW / MEDIUM / HIGH  (33rd/67th percentiles of train+val vol_20)
  Trend regime (from trailing 20-day log return close(t)/close(t-20)):
    STRONG_UP / STRONG_DOWN / SIDEWAYS  (train+val thresholds)

Combined into six buckets: e.g. "LOW|STRONG_UP", "HIGH|SIDEWAYS", etc.

For each bucket we report accuracy, balanced accuracy, macro F1, ROC-AUC,
MCC, Brier score and n test observations, per model and experiment.

Outputs: outputs/improvement/metrics/regime_analysis.csv

Research integrity:
* Regime thresholds are computed from train+val data only (fold-by-fold).
* No future information used to assign historical regimes.
* Does NOT modify the approved risk-management methodology.
* No reinforcement learning, no intraday/SMC system.
"""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]   # D:/FYP/model_improvement
FYP = Path(__file__).resolve().parents[2]    # D:/FYP
for p in (str(ROOT), str(FYP)):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import pandas as pd

from data import prepare_data
from experiments.experiment_runner import run_experiment, aggregate
from optimization.models import IMPROVED_FACTORIES, PARAM_GRIDS, CALIBRATE
from validation.purged_walk_forward import purged_walk_forward_splits, combined_regime, HORIZON
from validation.model_evaluation import compute_metrics


def regime_for_fold(X_train, X_val, X_test, close_train, close_test):
    """Assign combined regime labels to train/val/test using train+val
    thresholds only. Returns regime series for test block."""
    train_val = pd.concat([X_train, X_val])
    cv_close = pd.concat([close_train, close_test]) if close_train is not None else None
    # We need vol_20 and close for train+val and test.
    regime_test, thresholds = combined_regime(
        X_test["vol_20"], X_test["close"], train_val[["vol_20", "close"]],
    )
    return regime_test, thresholds


def main(out_dir: Path = None):
    if out_dir is None:
        out_dir = Path("outputs/improvement")
    out_dir = Path(out_dir)
    (out_dir / "metrics").mkdir(parents=True, exist_ok=True)

    res = prepare_data(with_external=True, out_dir=out_dir / "metrics")
    close = res["d1"]["close"]
    n = len(res["X_a"])
    index = res["X_a"].index
    splits = purged_walk_forward_splits(n, index, init_train=1000,
                                        val_size=200, test_size=200, gap=HORIZON)
    print(f"[Regime Analysis] {len(splits)} folds, {n} samples")

    rows = []
    for split in splits:
        tr, va, te = split.tr_idx, split.va_idx, split.te_idx
        X_tr, X_va, X_te = res["X_b_full"].iloc[tr], res["X_b_full"].iloc[va], res["X_b_full"].iloc[te]
        y_tr, y_va, y_te = res["y_b_full"].iloc[tr], res["y_b_full"].iloc[va], res["y_b_full"].iloc[te]
        close_tr, close_te = close.iloc[tr], close.iloc[te]

        regime_te, thresholds = regime_for_fold(X_tr, X_va, X_te, close_tr, close_te)

        # Evaluate each model on the full (tech+advanced+external) feature set,
        # then slice test predictions by regime.
        for model_name in ["logreg", "rf", "xgb"]:
            from validation.model_evaluation import evaluate_fold
            res_fold = evaluate_fold(
                experiment="B", model_name=model_name,
                model_fn=IMPROVED_FACTORIES[model_name], param_grid=PARAM_GRIDS[model_name],
                X_train=X_tr, y_train=y_tr,
                X_val=X_va, y_val=y_va,
                X_test=X_te, y_test=y_te,
                split_info=split,
                close_test=close_te, close_train=close_tr,
            )
            # Reconstruct per-row predictions to slice by regime.
            # evaluate_fold doesn't return raw per-row pred/prob, so recompute:
            from pandas import concat as _concat
            best_params = None
            # Refit quickly to get predictions aligned to X_te index.
            pipe = IMPROVED_FACTORIES[model_name](best_params if best_params else {})
            X_tv = _concat([X_tr, X_va])
            y_tv = pd.concat([y_tr, y_va])
            pipe.fit(X_tv, y_tv)
            te_prob = pipe.predict_proba(X_te)[:, 1]
            te_pred = (te_prob >= 0.5).astype(int)

            reg_arr = np.asarray(regime_te)
            for bucket in ["LOW|STRONG_UP", "LOW|SIDEWAYS", "LOW|STRONG_DOWN",
                           "MEDIUM|STRONG_UP", "MEDIUM|SIDEWAYS", "MEDIUM|STRONG_DOWN",
                           "HIGH|STRONG_UP", "HIGH|SIDEWAYS", "HIGH|STRONG_DOWN"]:
                mask = reg_arr == bucket
                if mask.sum() < 10:
                    continue
                m = compute_metrics(np.asarray(y_te)[mask], te_pred[mask], te_prob[mask])
                rows.append({
                    "experiment": "B", "model": model_name, "fold": split.fold,
                    "regime": bucket, "n": int(mask.sum()),
                    "test_start": split.test_start, "test_end": split.test_end,
                    **m,
                })

    df = pd.DataFrame(rows)
    out_path = out_dir / "metrics" / "regime_analysis.csv"
    df.to_csv(out_path, index=False)
    print(f"\nSaved {out_path} ({len(df)} regime rows)")

    # Aggregate by regime across folds/models
    agg = (
        df.groupby(["model", "regime"])
        .agg(n_folds=("fold", "count"), n_obs=("n", "sum"),
             accuracy=("accuracy", "mean"), balanced_accuracy=("balanced_accuracy", "mean"),
             f1_macro=("f1", "mean"), roc_auc=("roc_auc", "mean"),
             mcc=("mcc", "mean"), brier=("brier", "mean"))
        .reset_index()
    )
    agg_path = out_dir / "metrics" / "regime_analysis_aggregate.csv"
    agg.to_csv(agg_path, index=False)
    print(f"Saved {agg_path}")
    print(agg.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    return df, agg


if __name__ == "__main__":
    main()
