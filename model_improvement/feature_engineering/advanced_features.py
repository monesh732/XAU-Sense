"""
model_improvement/feature_engineering/advanced_features.py
----------------------------------------------------------
Leakage-safe advanced features for the D1 gold direction target.

Every feature here is computed from information available at or before the
prediction timestamp t (lags, trailing rolling windows, trailing diffs, or
availability-aware external values).  Nothing uses close(t+1..t+3) or any
future information.  Verified by the truncation test in
feature_validation.py.

Intentionally small: ~20 advanced features on top of the ~31 base technical
features, appropriate for ~2,000 observations.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Columns that are never model inputs and should not be treated as features.
NON_FEATURE_COLS = (
    "y",
    "bt_entry_open_t1",
    "bt_exit_close_t3",
    "bt_fwd_ret_t1_t3",
    "close",
    "close_utc",
)


def compute_advanced_features(features: pd.DataFrame, d1: pd.DataFrame) -> pd.DataFrame:
    """Append leakage-safe advanced features to the base feature frame.

    Parameters
    ----------
    features : DataFrame
        Base feature frame (output of preprocess.build_features). Must
        contain ``close``. May contain external columns
        (dxy_ret1, vix_chg1, us10y_chg1, spx_ret1, silver_ret1, ...).
    d1 : DataFrame
        D1 OHLC frame with columns open, high, low, close, indexed by date.

    Returns
    -------
    DataFrame
        ``features`` concatenated with the advanced feature columns.
    """
    df = features.copy()
    # Align OHLC from the broker D1 data onto the feature index.
    o = d1["open"].reindex(df.index)
    h = d1["high"].reindex(df.index)
    l = d1["low"].reindex(df.index)
    c = df["close"]

    lr = np.log(c / c.shift(1))  # 1-day log return (trailing)

    adv = pd.DataFrame(index=df.index)

    # ---- A. Price momentum -------------------------------------------------
    # ret_log_1 already exists in the base set; add 2-day log return.
    adv["ret_log_2"] = np.log(c / c.shift(2))
    # Rate of Change (percentage change over n trailing days).
    for n in (5, 10, 20):
        adv[f"roc_{n}"] = c / c.shift(n) - 1
    # Multi-day log momentum (sum of trailing daily log returns).
    for n in (3, 5, 10, 20):
        adv[f"mom_log_{n}"] = np.log(c / c.shift(n))

    # ---- B. Trend ----------------------------------------------------------
    # Base set already has close_sma_n_ratio and sma5_sma20_ratio.
    # Add explicit moving-average crossover signals.
    if "sma5_sma20_ratio" in df.columns:
        adv["sma5_above_sma20"] = (df["sma5_sma20_ratio"] > 0).astype(float)
    if "sma20_sma50_ratio" in df.columns:
        adv["sma20_above_sma50"] = (df["sma20_sma50_ratio"] > 0).astype(float)

    # ---- C/D. Momentum & volatility ----------------------------------------
    # Volatility changes (trailing diffs of realised volatility).
    for n in (5, 10, 20):
        col = f"vol_{n}"
        if col in df.columns:
            adv[f"{col}_chg1"] = df[col].diff(1)
            adv[f"{col}_chg5"] = df[col].diff(5)

    # ---- E. Candle information ---------------------------------------------
    rng = (h - l).replace(0, np.nan)
    adv["close_loc"] = (c - l) / rng  # close location within daily range
    adv["body_to_range"] = (c - o).abs() / rng
    adv["upper_wick_ratio"] = (h - np.maximum(o, c)) / rng
    adv["lower_wick_ratio"] = (np.minimum(o, c) - l) / rng
    adv["daily_range_pct"] = rng / c

    # ---- F/G. External interactions (economically justified, limited) ------
    if "mom_20" in df.columns and "vol_20" in df.columns:
        adv["mom20_x_vol20"] = df["mom_20"] * df["vol_20"]
    if "ret_log_1" in df.columns and "vol_20" in df.columns:
        adv["ret1_x_vol20"] = df["ret_log_1"] * df["vol_20"]
    if "ret_log_1" in df.columns and "dxy_ret1" in df.columns:
        adv["ret1_x_dxy_ret1"] = df["ret_log_1"] * df["dxy_ret1"]
    if "ret_log_1" in df.columns and "vix_chg1" in df.columns:
        adv["ret1_x_vix_chg1"] = df["ret_log_1"] * df["vix_chg1"]
    if "ret_log_1" in df.columns and "us10y_chg1" in df.columns:
        adv["ret1_x_us10y_chg1"] = df["ret_log_1"] * df["us10y_chg1"]
    if "sma5_sma20_ratio" in df.columns and "vol_20" in df.columns:
        adv["trend5_20_x_vol20"] = df["sma5_sma20_ratio"] * df["vol_20"]
    if "sma20_sma50_ratio" in df.columns and "vol_20" in df.columns:
        adv["trend20_50_x_vol20"] = df["sma20_sma50_ratio"] * df["vol_20"]

    out = pd.concat([df, adv], axis=1)
    return out


def advanced_feature_columns(features: pd.DataFrame) -> list[str]:
    """Return the names of the advanced columns appended by
    compute_advanced_features (i.e. columns not in the base set and not
    non-feature columns)."""
    base = set(
        [
            "ret_log_1", "ret_pct_1",
            "ret_log_lag1", "ret_log_lag2", "ret_log_lag3", "ret_log_lag4", "ret_log_lag5",
            "mom_3", "mom_5", "mom_10", "mom_20",
            "close_sma5_ratio", "close_sma10_ratio", "close_sma20_ratio", "close_sma50_ratio",
            "sma5_sma20_ratio", "sma20_sma50_ratio",
            "rsi_14", "macd", "macd_signal", "macd_hist", "atr_14_pct",
            "vol_5", "vol_10", "vol_20",
            "range_pct", "body_pct", "upper_wick_pct", "lower_wick_pct", "tickvol_z20", "dow",
            "dxy_ret1", "dxy_ret5", "vix_level", "vix_chg1", "vix_chg5",
            "us10y_level", "us10y_chg1", "us10y_chg5",
            "spx_ret1", "spx_ret5", "silver_ret1", "silver_ret5",
            "gold_silver_ratio", "gold_silver_ratio_chg5",
        ]
    )
    return [
        c for c in features.columns
        if c not in base and c not in NON_FEATURE_COLS
    ]
