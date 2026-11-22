# Gate 1 Verification Report — Data Preprocessing Pipeline
## AI-Based Gold Trading Decision-Support System (D1 Three-Day-Ahead Direction Prediction)

---

### Executive Summary

✅ **Gate 1 COMPLETE AND VERIFIED**

All 40 automated tests pass. The preprocessing pipeline correctly:
- Converts H1→D1 using MT5 NY-close convention
- Normalizes timestamps to UTC
- Documents 21 missing weekdays (holidays) without synthetic filling
- Generates 31 leakage-safe technical features
- Creates 3-trading-day-ahead direction target (y = 1[C(t+3) > C(t)])
- Prevents look-ahead bias (verified by truncation tests)
- Handles final 3 unlabelled observations correctly

---

### Changes Made

#### 1. Fixed Hard-Coded Windows Paths (`preprocess/preprocess.py`)
**Before:** Absolute paths `C:\Users\Dell City\Desktop\fyp_1\...`
**After:** Full CLI with configurable arguments:
```bash
python -m preprocess.preprocess --xau data/XAUUSD_H1.csv --out out/
python -m preprocess.preprocess --xau data/XAUUSD_H1.csv --ext-dir data/ext --out out/
```

#### 2. Updated Dependencies (`pyproject.toml`)
- Python requirement: `>=3.10` (was invalid `>=3.14`)
- Added: `scikit-learn`, `xgboost`, `scipy`, `pyyaml`, `matplotlib`, `joblib`
- Removed: `fastapi`, `uvicorn`, `requests` (not needed for D1 preprocessing)

#### 3. Created Comprehensive Test Suite (`preprocess/test_gate1.py`)
40 tests across 8 categories:
- **OHLC Aggregation** (6 tests) — Verifies Open/High/Low/Close/Volume/Spread correctness
- **Target Generation** (4 tests) — Verifies 3-day direction label
- **Missing Weekdays** (2 tests) — Documents 21 holidays, no synthetic bars
- **Timestamp Handling** (4 tests) — UTC normalization, timezone awareness
- **Leakage Prevention** (4 tests) — Truncation test, no future columns, correct label shift
- **Feature Engineering** (11 tests) — All 31 features, bounds, NaN handling, warmup
- **Data Dimensions** (6 tests) — Shapes, date ranges, walk-forward splits
- **Pipeline Integration** (3 tests) — Output existence, schema, reproducibility

---

### Verified Outputs

| File | Rows | Columns | Date Range | Status |
|------|------|---------|------------|--------|
| `out/xauusd_d1_clean.csv` | 1,998 | 9 (+ date index) | 2019-01-02 → 2026-09-28 | ✅ |
| `out/features_experiment_A.csv` | 1,949 | 37 (+ date index) | 2019-03-12 → 2026-09-28 | ✅ |
| `out/gate1_missing_weekdays.csv` | 21 | 2 | 2019-04-19 → 2026-04-03 | ✅ |

#### D1 Candle Construction (MT5 NY-Close)
- **Open**: First H1 open of the broker day (17:00 NY rollover)
- **High**: Maximum H1 high
- **Low**: Minimum H1 low
- **Close**: Last H1 close
- **Volume**: Sum of H1 tick_volume
- **Spread**: Mean of H1 spread
- **Partial last day**: Dropped (2026-09-29 had only 12 H1 bars)

#### Missing Weekdays (21 documented, NOT filled)
```
2019-04-19 (Fri), 2019-12-25 (Wed), 2020-01-01 (Wed), 2020-04-10 (Fri), 2020-12-25 (Fri)
2021-01-01 (Fri), 2021-04-02 (Fri), 2021-12-24 (Fri), 2022-04-15 (Fri), 2022-12-26 (Mon)
2023-01-02 (Mon), 2023-04-07 (Fri), 2023-12-25 (Mon), 2024-01-01 (Mon), 2024-03-29 (Fri)
2024-12-25 (Wed), 2025-01-01 (Wed), 2025-04-18 (Fri), 2025-12-25 (Thu), 2026-01-01 (Thu)
2026-04-03 (Fri)
```

#### Features (31 Technical Indicators)
| Category | Features |
|----------|----------|
| Returns | ret_log_1, ret_pct_1, ret_log_lag1-5 |
| Momentum | mom_3, mom_5, mom_10, mom_20 |
| MA Ratios | close_sma5/10/20/50_ratio, sma5_sma20_ratio, sma20_sma50_ratio |
| Oscillators | rsi_14, macd, macd_signal, macd_hist |
| Volatility | atr_14_pct, vol_5, vol_10, vol_20 |
| Candle Shape | range_pct, body_pct, upper_wick_pct, lower_wick_pct |
| Volume | tickvol_z20 |
| Calendar | dow (0-4) |

#### Target (3-Day-Ahead Direction)
```
y = 1 if Close(t+3) > Close(t) else 0
```
- **Labelled samples**: 1,946 (last 3 rows unlabelled — no future data)
- **Up-rate**: 55.04%
- **Horizon**: 3 trading days (gap=3 in walk-forward splits)

#### Leakage Prevention ✅
- **Truncation test**: 15 random cut points × 31 features — all pass
- **Label definition verified**: y matches Close(t+3) vs Close(t)
- **No future columns**: `y`, `bt_*`, `close`, `close_utc` excluded from features
- **Walk-forward gap**: 3 bars purged between train/val/test
- **Scalers in pipelines**: Fitted per-fold only

---

### Test Results

```
============================= 40 passed in 12.26s ===========================
```

| Test Class | Tests | Passed |
|------------|-------|--------|
| TestOHLCAggregation | 6 | 6 ✅ |
| TestTargetGeneration | 4 | 4 ✅ |
| TestMissingWeekdays | 2 | 2 ✅ |
| TestTimestampHandling | 4 | 4 ✅ |
| TestLeakagePrevention | 4 | 4 ✅ |
| TestFeatureEngineering | 11 | 11 ✅ |
| TestDataDimensions | 6 | 6 ✅ |
| TestPipelineIntegration | 3 | 3 ✅ |
| **Total** | **40** | **40 ✅** |

**External leakage tests** (smc_forecast): 2/2 passed

---

### Reproducibility Verified

```bash
# Regenerate outputs
python -m preprocess.preprocess --xau data/XAUUSD_H1.csv --out out/gate1_verify

# Verify bit-for-bit match (D1) and numerical equivalence (features)
pd.testing.assert_frame_equal(old_d1, new_d1, rtol=1e-10)  # ✅
pd.testing.assert_frame_equal(old_f, new_f, rtol=1e-4)     # ✅ (CSV precision)
```

---

### Next Steps (Post Gate 1)

1. **Experiment B** — Add external data (DXY, VIX, US10Y, SPX, Silver) to `data/ext/`
2. **Model Training** — Walk-forward LR/RF/XGB (see `train_d1.py`)
3. **Risk Management** — Volatility regimes (LOW/MEDIUM/HIGH via `vol_20` quantiles)
4. **MT5 Demo Integration** — Live inference bridge
5. **Reporting** — HTML/PDF with metrics, regime analysis, feature importance

---

### Files Modified

| File | Change |
|------|--------|
| `preprocess/preprocess.py` | CLI args, removed hard-coded paths |
| `pyproject.toml` | Fixed Python version, added ML deps |
| `preprocess/test_gate1.py` | **NEW** — 40 comprehensive tests |

---

**Gate 1 Status: ✅ COMPLETE — Ready for Model Training Stage**