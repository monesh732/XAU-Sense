"""
model_improvement/experiments/experiment_a.py
---------------------------------------------
Stage 5: Experiment A — technical indicators only.

Runs:
  * Original models (fixed hyperparameters, base technical features)
    vs.
  * Improved models (validation-window tuned hyperparameters,
    technical + advanced momentum/volatility/candle features).

Same purged walk-forward splits for both.  Results saved to
outputs/improvement/metrics/.
"""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]   # D:/FYP/model_improvement
FYP = Path(__file__).resolve().parents[2]    # D:/FYP
for p in (str(ROOT), str(FYP)):
    if p not in sys.path:
        sys.path.insert(0, p)

import pandas as pd

from data import prepare_data
from experiments.experiment_runner import run_experiment, aggregate, save_fold_results
from optimization.models import ORIGINAL_FACTORIES, IMPROVED_FACTORIES, PARAM_GRIDS, CALIBRATE


def main(out_dir: Path = None):
    if out_dir is None:
        out_dir = Path("outputs/improvement")
    out_dir = Path(out_dir)
    (out_dir / "metrics").mkdir(parents=True, exist_ok=True)
    (out_dir / "predictions").mkdir(parents=True, exist_ok=True)

    res = prepare_data(with_external=True, out_dir=out_dir / "metrics")
    close = res["d1"]["close"]

    # Identical purged walk-forward splits for original and improved.
    from validation.purged_walk_forward import purged_walk_forward_splits, HORIZON
    n = len(res["X_a"])
    splits = purged_walk_forward_splits(n, res["X_a"].index, init_train=1000,
                                        val_size=200, test_size=200, gap=HORIZON)
    print(f"[Experiment A] {len(splits)} folds, {n} samples")

    all_rows = []

    # ---- Original models on base technical features (replicate current system)
    print("\n[Experiment A] ORIGINAL models — base technical features")
    rows = run_experiment(
        experiment="A", X=res["X_a"], y=res["y_a"], close=close, splits=splits,
        model_names=["logreg", "rf", "xgb"],
        factories=ORIGINAL_FACTORIES,
        param_grids={"logreg": {}, "rf": {}, "xgb": {}},   # empty grid -> no tuning
        use_calibration={"logreg": False, "rf": False, "xgb": False},
    )
    for r in rows:
        r["variant"] = "original"
    all_rows.extend(rows)

    # ---- Improved models on technical + advanced features (tuned)
    print("\n[Experiment A] IMPROVED models — technical + advanced features (tuned)")
    rows = run_experiment(
        experiment="A", X=res["X_a_full"], y=res["y_a_full"], close=close, splits=splits,
        model_names=["logreg", "rf", "xgb"],
        factories=IMPROVED_FACTORIES,
        param_grids=PARAM_GRIDS,
        use_calibration=CALIBRATE,
    )
    for r in rows:
        r["variant"] = "improved"
    all_rows.extend(rows)

    df = pd.DataFrame(all_rows)
    fold_path = out_dir / "metrics" / "exp_a_fold_results.csv"
    save_fold_results(df, fold_path)

    agg = aggregate(df)
    agg_path = out_dir / "metrics" / "exp_a_aggregate.csv"
    agg.to_csv(agg_path, index=False)
    print(f"\nSaved {fold_path} and {agg_path}")
    print(agg.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    return df, agg


if __name__ == "__main__":
    main()
