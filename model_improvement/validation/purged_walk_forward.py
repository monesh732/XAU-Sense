"""
model_improvement/validation/purged_walk_forward.py
---------------------------------------------------
Purged expanding-window walk-forward validation for the 3-trading-day
direction target.

Design decisions (audited, leakage-safe):
* The target at row i uses close(i+3).  Adjacent targets therefore have
  overlapping outcome windows.  To keep training labels out of the
  evaluation window, a purge of exactly HORIZON=3 rows is applied between
  train->val and val->test.  This matches label-end timestamps: the last
  training feature row tr_end-1 has its label fixed by close(tr_end+2),
  which is strictly before the first validation feature row tr_end+3.
* No random shuffling; no ordinary K-fold.  Expanding window only.
* An *embargo* (extra gap beyond the purge) is optional.  With horizon=3
  the purge already prevents label overlap, so an embargo is not required
  for correctness; it is exposed as a knob for regime robustness checks
  and is documented when used.

All splits are chronological and deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np
import pandas as pd

HORIZON = 3  # trading days; equals the label look-ahead


@dataclass(frozen=True)
class PurgedSplit:
    fold: int
    train_start: str
    train_end: str
    val_start: str
    val_end: str
    test_start: str
    test_end: str
    n_train: int
    n_val: int
    n_test: int
    tr_idx: np.ndarray
    va_idx: np.ndarray
    te_idx: np.ndarray


def purged_walk_forward_splits(
    n: int,
    index: pd.DatetimeIndex,
    init_train: int,
    val_size: int,
    test_size: int,
    gap: int = HORIZON,
    embargo: int = 0,
    max_folds: int | None = None,
) -> list[PurgedSplit]:
    """Generate expanding-window splits with purge + optional embargo.

    Layout per fold k:
      train   = [0, tr_end)
      val     = [tr_end + gap + embargo,  + val_size)
      test    = [va_end   + gap + embargo,  + test_size)
      tr_end  = init_train + k * test_size  (expanding train)

    gap  = HORIZON (3): required purge so training labels (which extend
          HORIZON rows past the last training feature row) never touch the
          next block's feature rows.
    embargo = extra rows purged beyond the required gap (default 0).
    """
    splits: list[PurgedSplit] = []
    train_end = init_train
    fold = 0
    while True:
        tr_start = 0
        tr_end = train_end
        va_start = tr_end + gap + embargo
        va_end = va_start + val_size
        te_start = va_end + gap + embargo
        te_end = te_start + test_size
        if te_end > n:
            break
        splits.append(
            PurgedSplit(
                fold=fold,
                train_start=str(index[tr_start].date()),
                train_end=str(index[tr_end - 1].date()),
                val_start=str(index[va_start].date()),
                val_end=str(index[va_end - 1].date()),
                test_start=str(index[te_start].date()),
                test_end=str(index[te_end - 1].date()),
                n_train=tr_end - tr_start,
                n_val=val_size,
                n_test=test_size,
                tr_idx=np.arange(tr_start, tr_end),
                va_idx=np.arange(va_start, va_end),
                te_idx=np.arange(te_start, te_end),
            )
        )
        train_end += test_size
        fold += 1
        if max_folds is not None and fold >= max_folds:
            break
    return splits


def purge_boundary_rows(n: int, gap: int = HORIZON) -> int:
    """Rows at the very end of a labelled series that cannot be used as
    feature rows because their label (t+3) is unavailable. Returns 3."""
    return gap


def volatility_regimes(vol20: pd.Series, train_val_vol: pd.Series) -> tuple[pd.Series, float, float]:
    """Assign LOW/MEDIUM/HIGH volatility regime using fold training+val
    quantiles only (never the test set).

    Returns (regime_series, lo, hi).
    """
    q = train_val_vol.dropna().quantile([0.33, 0.67])
    lo, hi = float(q.iloc[0]), float(q.iloc[1])
    regime = pd.cut(vol20, [-np.inf, lo, hi, np.inf], labels=["LOW", "MEDIUM", "HIGH"])
    return regime, lo, hi


def trend_regimes(close: pd.Series, train_val_close: pd.Series) -> tuple[pd.Series, float, float]:
    """Assign STRONG_UP / STRONG_DOWN / SIDEWAYS regime using the trailing
    20-day log return computed from data available at each prediction time,
    with thresholds from the fold's training+val data only.

    regime at row t uses close(t)/close(t-20) - 1 (past only).
    """
    ret20 = np.log(close / close.shift(20))
    q = train_val_close.dropna().quantile([0.33, 0.67])
    lo, hi = float(q.iloc[0]), float(q.iloc[1])

    def label(v):
        if pd.isna(v):
            return np.nan
        if v >= hi:
            return "STRONG_UP"
        if v <= lo:
            return "STRONG_DOWN"
        return "SIDEWAYS"

    regime = ret20.map(label)
    return regime, lo, hi


def combined_regime(vol20: pd.Series, close: pd.Series, train_val: pd.DataFrame) -> tuple[pd.Series, dict]:
    """Combine volatility (LOW/MED/HIGH) and trend (UP/DOWN/SIDEWAYS) into
    six regime buckets using training+val thresholds only.  Returns the
    regime series and the thresholds used.

    train_val must contain 'vol_20' and 'close'.
    """
    vol_regime, vlo, vhi = volatility_regimes(vol20, train_val["vol_20"])
    trend_regime, tlo, thi = trend_regimes(close, train_val["close"])
    combined = vol_regime.astype(str) + "|" + trend_regime.astype(str)
    thresholds = {"vol_lo": vlo, "vol_hi": vhi, "trend_lo": tlo, "trend_hi": thi}
    return combined, thresholds
