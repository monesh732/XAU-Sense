"""
model_improvement/feature_engineering/feature_validation.py
-----------------------------------------------------------
Leakage validation for the improvement feature set.

Runs a truncation test: features recomputed on a truncated prefix of the
data must be identical to features computed on the full data at the same
timestamp.  Any difference indicates look-ahead (future information
bleeding into a feature).  Covers both the base technical/external
features and the advanced features from advanced_features.py.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]            # D:/FYP
MODULE_ROOT = Path(__file__).resolve().parents[1]      # D:/FYP/model_improvement
for p in (str(ROOT), str(MODULE_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from preprocess.preprocess import (  # noqa: E402
    build_features,
    add_external,
    EXT_AVAILABILITY_HOURS,
    HORIZON,
)
from feature_engineering.advanced_features import (  # noqa: E402
    compute_advanced_features,
    NON_FEATURE_COLS,
)


def build_full_features(d1: pd.DataFrame, ext: dict, with_external: bool = True) -> pd.DataFrame:
    """Full feature pipeline: external merge -> base features -> advanced features."""
    d1x = add_external(d1, ext) if with_external else d1
    feats = build_features(d1x, with_external=with_external)
    feats = compute_advanced_features(feats, d1)
    return feats


def feature_columns(frame: pd.DataFrame) -> list[str]:
    return [c for c in frame.columns if c not in NON_FEATURE_COLS]


def run_truncation_test(
    d1: pd.DataFrame,
    ext: dict,
    n_trials: int = 25,
    seed: int = 0,
    with_external: bool = True,
) -> None:
    """Truncation test over the full (base + advanced) feature pipeline.

    For random cut points, rebuild features on d1.iloc[:cut+1] (re-running
    the availability-aware external merge on the prefix) and assert the
    values at the cut timestamp equal those from the full-data build.
    """
    full = build_full_features(d1, ext, with_external=with_external)
    cols = feature_columns(full)
    # Columns present in full but possibly absent in a heavily-truncated prefix
    # are handled by intersecting.
    rng = np.random.default_rng(seed)
    cut_points = rng.choice(np.arange(150, len(d1) - 8), size=min(n_trials, len(d1) - 150 - 8), replace=False)

    for i in cut_points:
        d1p = d1.iloc[: i + 1]
        part = build_full_features(d1p, ext, with_external=with_external)
        t = part.index[-1]
        part_cols = [c for c in cols if c in part.columns]
        a = part.loc[t, part_cols].astype(float)
        b = full.loc[t, part_cols].astype(float)
        if not np.allclose(a.values, b.values, equal_nan=True, rtol=1e-9, atol=1e-12):
            bad = a.index[~np.isclose(a.values, b.values, equal_nan=True)]
            raise AssertionError(f"LOOK-AHEAD at {t.date()}: {list(bad)}")

    print(
        f"[feature validation] truncation test passed "
        f"({len(cut_points)} cut points x {len(cols)} features, external={with_external})"
    )


def label_definition_check(d1: pd.DataFrame, features: pd.DataFrame) -> None:
    """Re-assert y_t = 1[Close(t+3) > Close(t)] matches the feature frame."""
    chk = features.dropna(subset=["y"])
    exp = (d1["close"].shift(-HORIZON) > d1["close"]).loc[chk.index].astype(int)
    assert (chk["y"].astype(int) == exp).all(), "label mismatch"
    print("[feature validation] label definition verified")


if __name__ == "__main__":
    import data  # noqa: E402  (runs from model_improvement/ when executed as a script)

    res = data.prepare_data(with_external=True)
    d1 = res["d1"]
    ext = res.get("external", {})
    run_truncation_test(d1, ext, n_trials=25, seed=0, with_external=True)
    label_definition_check(d1, res["features"])
    adv_cols = [c for c in res["features"].columns if c not in set(
        ["ret_log_1","ret_pct_1","ret_log_lag1","ret_log_lag2","ret_log_lag3","ret_log_lag4","ret_log_lag5",
         "mom_3","mom_5","mom_10","mom_20","close_sma5_ratio","close_sma10_ratio","close_sma20_ratio",
         "close_sma50_ratio","sma5_sma20_ratio","sma20_sma50_ratio","rsi_14","macd","macd_signal","macd_hist",
         "atr_14_pct","vol_5","vol_10","vol_20","range_pct","body_pct","upper_wick_pct","lower_wick_pct",
         "tickvol_z20","dow","dxy_ret1","dxy_ret5","vix_level","vix_chg1","vix_chg5","us10y_level",
         "us10y_chg1","us10y_chg5","spx_ret1","spx_ret5","silver_ret1","silver_ret5",
         "gold_silver_ratio","gold_silver_ratio_chg5","y","bt_entry_open_t1","bt_exit_close_t3",
         "bt_fwd_ret_t1_t3","close","close_utc"])]
    print("Advanced feature columns:", adv_cols)
    print("Total features:", len(feature_columns(res["features"])))
