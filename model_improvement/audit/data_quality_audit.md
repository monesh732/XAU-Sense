# Data Quality Audit — D1 Gold Trading Decision-Support System

**Project:** AI-Based Gold Trading Decision-Support System (D1 Three-Day-Ahead Direction Prediction)
**Audit date:** 2026-11-20
**Status:** Verified against actual data files. No files modified, no observations removed.

---

## 1. Data Sources

| File | Rows | Date range | Description |
|------|------|------------|-------------|
| `data/XAUUSD_H1.csv` | ~45,583 H1 bars | 2019-01-02 -> 2026-09-28 | MT5 H1 export (source) |
| `out/xauusd_d1_clean.csv` | 1,998 D1 bars | 2019-01-02 -> 2026-09-28 | Cleaned D1 (NY-close) |
| `out/features_experiment_A.csv` | 1,949 rows | 2019-03-12 -> 2026-09-28 | Features + labels (Exp A) |
| `out/features_experiment_B.csv` | 1,949 rows | 2019-03-12 -> 2026-09-28 | Features + labels (Exp B) |
| `ext/dxy.csv` | 1,948 | 2019-01-02 -> 2026-09-29 | US Dollar Index |
| `ext/vix.csv` | 1,948 | 2019-01-02 -> 2026-09-29 | CBOE Volatility Index |
| `ext/spx.csv` | 1,946 | 2019-01-02 -> 2026-09-29 | S&P 500 |
| `ext/silver.csv` | 1,948 | 2019-01-02 -> 2026-09-29 | COMEX Silver |
| `ext/us10y.csv` | **MISSING** | — | US 10Y Treasury yield (FRED DGS10) |

---

## 2. Missing Values

### D1 clean (`out/xauusd_d1_clean.csv`)
- Null close: **0**
- Null OHLC: **0**
- Duplicate timestamps: **0**

### Feature files (`features_experiment_A.csv`, `features_experiment_B.csv`)
| Column | Null count (Exp A) | Null count (Exp B) |
|--------|-------------------|-------------------|
| y | 3 (last 3 rows) | 3 (last 3 rows) |
| bt_entry_open_t1 | 1 | 1 |
| bt_exit_close_t3 | 3 | 3 |
| bt_fwd_ret_t1_t3 | 3 | 3 |
| All technical features | 0 | 0 |
| All external features (present) | N/A | 0 |

The 3 null `y` values are the final 3 rows (no t+3 close available) — correctly dropped by `model_ready()`. The 1 null `bt_entry_open_t1` is the last row (no t+1 open). These are **expected**, not errors.

**No missing values in any model input feature.** Verified.

---

## 3. Duplicate Timestamps

- H1 source: duplicates removed in `load_h1()` (`.drop_duplicates("server_time", keep="last")`)
- D1 clean: **0 duplicate index values**
- Feature files: **0 duplicate index values**

**Verified: No duplicate timestamps.**

---

## 4. Daily Candle Construction

**Source:** `preprocess/preprocess.py:56-76` (`h1_to_d1`)

- Open: first H1 open of the broker day
- High: max H1 high
- Low: min H1 low
- Close: last H1 close
- Volume: sum of H1 tick_volume
- Spread: mean of H1 spread
- Partial last day dropped (2026-09-29 had only 12 H1 bars, last.hour < 22)
- Short sessions (<12 H1 bars) flagged but kept

**Invalid OHLC check:** 0 rows where `high < max(open, close, low)` or `low > min(open, close, high)`.

**Cross-verification:** D1 close on 2026-02-02 (4658.6) equals the last H1 bar of that day (4658.60), confirming D1 is built from the original broker H1 export.

**Verified: D1 candle construction is correct.**

---

## 5. Timezone Handling

**Source:** `preprocess/preprocess.py:47-50` (`load_h1`)

```python
ny = (df["server_time"] - pd.Timedelta(hours=SERVER_UTC_OFFSET_FROM_NY)).dt.tz_localize(
    "America/New_York", ambiguous="NaT", nonexistent="shift_forward"
)
df["time_utc"] = ny.dt.tz_convert("UTC")
```

- Server time -> New York wall clock (offset 7 hours for NY-close convention)
- Handles US DST automatically via `America/New_York` timezone
- Converts to UTC for storage and merging

**Verified: Timezone handling is correct and DST-aware.**

---

## 6. Missing External-Market Observations

| Indicator | Observations | Date range | Status |
|-----------|-------------|------------|--------|
| DXY | 1,948 | 2019-01-02 -> 2026-09-29 | Present |
| VIX | 1,948 | 2019-01-02 -> 2026-09-29 | Present |
| SPX | 1,946 | 2019-01-02 -> 2026-09-29 | Present |
| Silver | 1,948 | 2019-01-02 -> 2026-09-29 | Present |
| US10Y | **0** | — | **MISSING** (`ext/us10y.csv` does not exist) |

**us10y is absent from Experiment B.** The Experiment B config lists `us10y_level`, `us10y_chg1`, `us10y_chg5` as features, but those columns do not exist in `out/features_experiment_B.csv` (verified: zero columns contain "us10y"). Experiment B effectively uses 4 external series, not the approved 5.

The `model_improvement/data.py` already implements a fetch of us10y from Yahoo Finance (^TNX, with ^IRX fallback) and caches it. This needs to be integrated into the original `preprocess/` pipeline.

---

## 7. Forward Filling Beyond Legitimate Availability

**Source:** `preprocess/preprocess.py:99-111` (`add_external`)

Uses `pd.merge_asof(..., direction="backward")` which forward-fills the last known value across gaps (holidays/weekends) but **never backfills**. An observation dated d is only usable from `available_at = obs_date + lag` onward.

**Verified:** `leakage_checks()` asserts `available_at <= close_utc` for all external series — no observation is used before it was available. Passed for all 4 available series.

**No improper forward filling detected.**

---

## 8. Extreme Price Movements

### Overall D1 (2019-01-02 to 2026-09-28)
- Close range: ~1,280 to ~4,100 (as noted in code comments) — actually extended to ~5,416 in early 2026
- No null or zero prices

### Jan–Mar 2026 Price Cluster (the "unusual" cluster)

| Metric | Value |
|--------|-------|
| Rows (Jan-Mar 2026) | 63 |
| Date range | 2026-01-02 -> 2026-03-31 |
| Close min | 4,332.35 (2026-01-02) |
| Close max | 5,416.20 (2026-01-28) |
| Close start (Jan 2) | 4,332.35 |
| Close end (Mar 31) | 4,682.65 |
| Daily returns std | 2.52% |
| Largest single-day move | 8.96% |

**Assessment: This is genuine broker data, not a data-quality error.**

Evidence:
1. Gold made all-time highs in early 2026 (publicly documented gold rally)
2. D1 close on 2026-02-02 (4,658.6) matches the last H1 bar of that day (4,658.60) — confirming the D1 bar is built from the original broker export
3. No nulls, duplicates, or invalid OHLC in this period
4. The 8.96% single-day move is large but within the realm of genuine gold volatility during a major rally

**Recommendation: Do not remove these observations.** They are genuine market data. Removing them would constitute data fabrication and would remove the most volatile (and potentially most informative) period from the dataset.

---

## 9. Missing Labels

Only the final 3 rows have no label (no t+3 close available). These are correctly dropped by `model_ready()` before training. No synthetic labels are created.

---

## 10. Summary Table

| Check | Result | Severity | Action required? |
|-------|--------|----------|------------------|
| Missing values in D1 | 0 | — | No |
| Missing values in features | Only expected (last 3 y, last 1 bt_entry) | — | No |
| Duplicate timestamps | 0 | — | No |
| Invalid OHLC | 0 | — | No |
| Zero/negative prices | 0 | — | No |
| Timezone handling | Correct (DST-aware) | — | No |
| D1 candle construction | Correct (MT5 NY-close) | — | No |
| External data coverage | 4 of 5 series present | Medium | Fetch us10y (^TNX) |
| Forward filling | Availability-aware, no backfill | — | No |
| Extreme price movements | Genuine (Jan-Mar 2026 rally) | — | Do not remove |
| Missing labels | Only final 3 rows (expected) | — | No |

---

## 11. Conclusion

**Data quality is generally good.** The only data-quality gap is the missing us10y (US 10Y Treasury yield) for Experiment B. The Jan–Mar 2026 price cluster is genuine broker data (confirmed gold rally, cross-verified against H1 source) and should **not** be removed. No observations should be deleted or fabricated.

**Priority fix:** Fetch us10y from Yahoo Finance (^TNX) and regenerate Experiment B features with all 5 approved external series.
