# Target Verification — y_t = 1 if Close(t+3) > Close(t)

**Project:** AI-Based Gold Trading Decision-Support System (D1 Three-Day-Ahead Direction Prediction)
**Approved target:** y_t = 1 if Close(t+3) > Close(t), else 0
**Audit date:** 2026-11-20
**Status:** Verified against source code and data. No changes made.

---

## 1. Target Definition in Code

**File:** `D:/FYP/preprocess/preprocess.py`, line 201

```python
HORIZON = 3  # line 23
# ...
f["y"] = np.where(c.shift(-HORIZON).notna(), (c.shift(-HORIZON) > c).astype(float), np.nan)
```

This is exactly `y_t = 1[Close(t+3) > Close(t)]`. The shift is negative (-3), meaning the value at row t is computed from the close 3 rows ahead. No future information is used to compute features — only the label looks ahead, which is the definition of a supervised prediction target.

**Verification:** `leakage_checks()` (preprocess.py:252-254) recomputes the expected label independently:

```python
chk = full.dropna(subset=["y"])
exp = (d1["close"].shift(-HORIZON) > d1["close"]).loc[chk.index].astype(int)
assert (chk["y"].astype(int) == exp).all(), "label mismatch"
```

This assertion passed when originally run (Gate 1 report, 40/40 tests). **Target definition verified: CORRECT.**

---

## 2. Features Use Only Information Available at or Before Time t

All features in `build_features()` (preprocess.py:147-215) are computed from backward-looking operations:

| Feature category | Implementation | Look-ahead? |
|-----------------|---------------|-------------|
| Returns | `lr = np.log(c / c.shift(1))` | No (t-1) |
| Return lags | `lr.shift(k)` for k=1..5 | No (t-k) |
| Momentum | `c / c.shift(n) - 1` | No (t-n) |
| SMA ratios | `c / c.rolling(n).mean()` | No (trailing window) |
| RSI/MACD/ATR | EWMA/diff/rolling on past data | No |
| Volatility | `lr.rolling(n).std()` | No (trailing) |
| Candle shape | `(h-l)/c`, `(c-o)/c`, etc. | No (current bar OHLC) |
| Day of week | `df.index.dayofweek` | No |
| External features | `merge_asof(..., direction="backward")` on `available_at <= close_utc` | No (availability-aware) |

**No centered rolling windows anywhere.** **No future close column among model inputs** (`close`, `close_utc`, `y`, `bt_*` are all in `FORBIDDEN_COLUMNS`).

**Verification:** The truncation test (preprocess.py:238-248) recomputes features at 15 random cut points on a truncated data prefix and asserts they equal the full-dataset values at the same timestamp. It passed for all 31 features. **No look-ahead in feature computation: VERIFIED.**

---

## 3. Signal Generated After Candle t Closes

The D1 bar for day t is complete when `close_utc` is reached (last H1 bar of the broker day + 1 hour, per preprocess.py:64). Features at row t are computed from OHLC data available at that close. The label `y_t` depends on `Close(t+3)`, which is not known at time t — that is the prediction target. The model predicts at the close of candle t, for the outcome realized at the close of candle t+3.

**Verified:** Features exclude `close` (raw price level) and `close_utc` (timestamp) from model inputs (model_factory.py:38-45, `FORBIDDEN_COLUMNS`). The label is the only future-dependent column, and it is the target, not a feature.

---

## 4. Entry at Next Daily Open, Exit at Close of t+3

Backtest helper columns (preprocess.py:203-205):

```python
f["bt_entry_open_t1"] = o.shift(-1)       # entry = open of t+1
f["bt_exit_close_t3"] = c.shift(-HORIZON) # exit = close of t+3
f["bt_fwd_ret_t1_t3"] = np.log(f["bt_exit_close_t3"] / f["bt_entry_open_t1"])
```

- **Entry:** Next daily open (open of t+1) — known after candle t closes, before t+1 opens.
- **Exit:** Close of t+3 — the target horizon.
- **Forward return:** Log return from entry to exit.

These are documented as "NEVER model inputs" (preprocess.py:144) and excluded from `TECH_FEATURES`. They are used only for backtesting, not for training features.

---

## 5. No Future Information in the Feature Set

**Verified by multiple mechanisms:**

1. **`FORBIDDEN_COLUMNS`** (models/model_factory.py:38-45): `y`, `bt_entry_open_t1`, `bt_exit_close_t3`, `bt_fwd_ret_t1_t3`, `close`, `close_utc` are explicitly excluded from model inputs.

2. **`validate_features()`** (models/model_factory.py:143-156): Returns only `TECH_FEATURES` (and EXT_FEATURES for Experiment B), raising if any required feature is missing. Forbidden columns are never included.

3. **`build_features()` drop_cols** (train_d1.py:68): `drop_cols = [c for c in df.columns if c.startswith("bt_")] + ["close", "close_utc"]`.

4. **Truncation test** (preprocess.py:238-248): Confirms no look-ahead in feature computation at random cut points.

5. **Label isolation:** The label `y` is computed in `build_features()` but separated from features in `model_ready()` (preprocess.py:218-224) and `load_features()` (train_d1.py:62-78).

**Conclusion: No future information enters the feature set. VERIFIED.**

---

## 6. Prediction Horizon Not Changed

- `HORIZON = 3` is defined in `preprocess/preprocess.py:23`, `models/train_d1.py:33`, `models/evaluate_framework.py:56`, `model_improvement/validation/purged_walk_forward.py:31`.
- All implementations use the same value (3 trading days).
- No H1 or intraday conversion anywhere in the training pipeline.
- **Horizon unchanged: VERIFIED.**

---

## 7. Data Integrity Summary

| Check | Result | Evidence |
|-------|--------|----------|
| Target = Close(t+3) > Close(t) | PASS | preprocess.py:201, leakage_checks assertion |
| Labelled samples | 1,946 | out/features_experiment_A.csv |
| Unlabelled rows (last 3) | Correctly dropped | y=NaN for last 3 rows |
| Up-rate (full sample) | 55.04% | 1,071 UP / 875 DOWN |
| Dup timestamps | 0 | Verified in data |
| Null feature values | 0 (after warm-up drop) | Verified in data |
| No look-ahead in features | PASS | Truncation test (15 cut points x 31 features) |
| Forbidden columns excluded | PASS | FORBIDDEN_COLUMNS, validate_features() |

---

## 8. Conclusion

The target `y_t = 1 if Close(t+3) > Close(t)` is **correctly implemented** and matches the approved proposal specification. Features use only information available at or before time t. The signal is generated after candle t closes. Entry is at the next daily open, exit at the close of t+3. No future information enters the feature set. The prediction horizon (3 trading days) is unchanged across all code modules.

**No changes to the target are required or recommended.**
