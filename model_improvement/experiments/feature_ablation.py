"""
model_improvement/experiments/feature_ablation.py
-------------------------------------------------
Stage 5: Controlled feature-group ablations.

Ablations (same purged walk-forward splits, same test periods):
  1. tech_only            = base technical indicators (Experiment A base)
  2. tech_momentum        = technical + advanced momentum/ROC features
  3. tech_volatility      = technical + advanced volatility features
  4. tech_external        = technical + external (Experiment B base)
  5. tech_mom_vol         = technical + momentum + volatility
  6. tech_ext_interact    = technical + external + selected return×vol/DXY/VIX/US10Y interactions

For each ablation we run original-model-style evaluation (validation-window tuned
improved models) and report fold-level + aggregate metrics.  We do NOT claim a
feature group improves performance unless the comparison supports it.

Outputs: outputs/improvement/metrics/exp_ablation_*.csv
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
from optimization.models import IMPROVED_FACTORIES, PARAM_GRIDS, CALIBRATE
from validation.purged_walk_forward import purged_walk_forward_splits, HORIZON

# Advanced feature column prefixes used to build ablation subsets.
MOM_PREFIXES = ("ret_log_2", "roc_", "mom_log_")
VOL_PREFIXES = ("vol_5_chg", "vol_10_chg", "vol_20_chg",)
CANDLE_PREFIXES = ("close_loc", "body_to_range", "upper_wick_ratio",
                   "lower_wick_ratio", "daily_range_pct")
INTERACT_PREFIXES = ("mom20_x_vol20", "ret1_x_vol20", "ret1_x_dxy_ret1",
                     "ret1_x_vix_chg1", "ret1_x_us10y_chg1",
                     "trend5_20_x_vol20", "trend20_50_x_vol20")
TREND_PREFIXES = ("sma5_above_sma20", "sma20_above_sma50")


def subset_columns(full_cols, include_prefixes, exclude_prefixes=()):
    """Pick columns whose name starts with one of include_prefixes and not
    one of exclude_prefixes."""
    return [c for c in full_cols
            if any(c.startswith(pre) for pre in include_prefixes)
            and not any(c.startswith(pre) for pre in exclude_prefixes)]


def build_ablation_X(res, full_cols, feature_set):
    """Return X for a given ablation feature set, aligned to res index."""
    if feature_set == "tech_only":
        cols = res["feature_cols_a"]  # base technical (31)
    elif feature_set == "tech_external":
        cols = res["feature_cols_b"]  # base technical + external (45)
    elif feature_set == "tech_momentum":
        base = res["feature_cols_a"]
        adv = subset_columns(full_cols, MOM_PREFIXES)
        cols = list(dict.fromkeys(base + adv))
    elif feature_set == "tech_volatility":
        base = res["feature_cols_a"]
        adv = subset_columns(full_cols, VOL_PREFIXES + CANDLE_PREFIXES)
        cols = list(dict.fromkeys(base + adv))
    elif feature_set == "tech_mom_vol":
        base = res["feature_cols_a"]
        adv = (subset_columns(full_cols, MOM_PREFIXES) +
               subset_columns(full_cols, VOL_PREFIXES + CANDLE_PREFIXES + TREND_PREFIXES))
        cols = list(dict.fromkeys(base + adv))
    elif feature_set == "tech_ext_interact":
        base = res["feature_cols_b"]
        adv = subset_columns(full_cols, INTERACT_PREFIXES)
        cols = list(dict.fromkeys(base + adv))
    else:
        raise ValueError(feature_set)

    X = res["X_a_full"][cols].copy()
    return X, cols


def main(out_dir: Path = None):
    if out_dir is None:
        out_dir = Path("outputs/improvement")
    out_dir = Path(out_dir)
    (out_dir / "metrics").mkdir(parents=True, exist_ok=True)

    res = prepare_data(with_external=True, out_dir=out_dir / "metrics")
    close = res["d1"]["close"]
    full_cols = res["feature_cols_full_a"]
    # Use full B columns for the external+interaction ablation (has external cols).
    full_cols_b = res["feature_cols_full_b"]

    n = len(res["X_a"])
    index = res["X_a"].index
    splits = purged_walk_forward_splits(n, index, init_train=1000,
                                        val_size=200, test_size=200, gap=HORIZON)
    print(f"[Feature Ablation] {len(splits)} folds, {n} samples")

    feature_sets = [
        "tech_only",
        "tech_momentum",
        "tech_volatility",
        "tech_external",
        "tech_mom_vol",
        "tech_ext_interact",
    ]

    all_rows = []
    for fs in feature_sets:
        # Choose the right full-col pool for column selection.
        pool_cols = full_cols_b if fs == "tech_ext_interact" else full_cols
        X, cols = build_ablation_X(res, pool_cols, fs)
        print(f"\n[Ablation] {fs}: {len(cols)} features")
        y = res["y_a"]  # labels identical across sets
        rows = run_experiment(
            experiment="A", X=X, y=y, close=close, splits=splits,
            model_names=["logreg", "rf", "xgb"],
            factories=IMPROVED_FACTORIES,
            param_grids=PARAM_GRIDS,
            use_calibration=CALIBRATE,
        )
        for r in rows:
            r["ablation"] = fs
            r["n_features"] = len(cols)
        all_rows.extend(rows)

    df = pd.DataFrame(all_rows)
    fold_path = out_dir / "metrics" / "exp_ablation_fold_results.csv"
    save_fold_results(df, fold_path)

    agg = aggregate(df)
    agg_path = out_dir / "metrics" / "exp_ablation_aggregate.csv"
    agg.to_csv(agg_path, index=False)
    print(f"\nSaved {fold_path} and {agg_path}")
    print(agg.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    return df, agg


if __name__ == "__main__":
    main()
