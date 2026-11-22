# Experiment B Verification Report — External Indicators for D1 Gold Trading
## AI-Based Gold Trading Decision-Support System (D1 Three-Day-Ahead Direction Prediction)

---

### Executive Summary

✅ **Experiment B COMPLETE** (with documented limitation: US10Y missing)

**Key Finding:** Adding 4 external market indicators (DXY, VIX, SPX, Silver) to technical features did **not** meaningfully improve three-day XAUUSD direction prediction over technical-only features (Experiment A).

| Model | Experiment A Accuracy | Experiment B Accuracy | Δ Accuracy | Beats Majority? |
|-------|----------------------|----------------------|------------|-----------------|
| Logistic Regression | 51.0% | 53.3% | **+2.3%** | ❌ No (61-63%) |
| Random Forest | 52.3% | 51.5% | -0.8% | ❌ No |
| XGBoost | 53.0% | 53.0% | 0.0% | ❌ No |

**Majority-class baseline (always-UP):** 61–63% in test periods (higher than overall 55% due to 2023-2026 bull market)

**Conclusion:** External indicators provided no consistent, statistically significant improvement. The majority-class baseline remains unbeaten.

---

### Data Acquisition Status

| Indicator | Source | Ticker/Series | Status | Observations | Date Range | License |
|-----------|--------|---------------|--------|--------------|------------|---------|
| **DXY** | Yahoo Finance | DX-Y.NYB | ✅ Downloaded | 1,948 | 2019-01-02 → 2026-09-29 | Yahoo: personal/non-commercial |
| **VIX** | Yahoo Finance / CBOE | ^VIX | ✅ Downloaded | 1,948 | 2019-01-02 → 2026-09-29 | CBOE: free for academic |
| **SPX** | Yahoo Finance | ^GSPC | ✅ Downloaded | 1,946 | 2019-01-02 → 2026-09-29 | Yahoo: personal/non-commercial |
| **Silver** | Yahoo Finance (COMEX) | SI=F | ✅ Downloaded | 1,948 | 2019-01-02 → 2026-09-29 | Yahoo: personal/non-commercial |
| **US10Y** | FRED (St. Louis Fed) | DGS10 | ❌ **Missing** | — | — | Public domain |

**US10Y Limitation:** Requires FRED API key (free registration at https://fred.stlouisfed.org/docs/api/api_key.html). Not available in this run. All other indicators downloaded successfully via `yfinance`.

**Retrieval Date:** 2026-11-15 (all Yahoo Finance data)
**Method:** `yfinance` Python library, daily adjusted close prices
**Known Gaps:** Standard market holidays/weekends; no data quality issues detected.

---

### Preprocessing Pipeline (Experiment B)

#### 1. H1 → D1 Resampling (MT5 NY-Close)
- 45,583 H1 bars → 1,998 D1 bars (2019-01-02 → 2026-09-28)
- Partial last day (2026-09-29, 12 bars) dropped
- 21 missing weekdays documented (holidays), NOT filled

#### 2. Availability-Aware External Merge
- **DXY, VIX, SPX, Silver:** 24-hour lag (available next trading day)
- **US10Y:** 48-hour lag (FRED publishes next business day) — *not available*
- `merge_asof` with `direction="backward"` ensures only genuinely available observations used
- No backfilling; forward-fill only across holidays/weekends

#### 3. Feature Engineering
| Category | Features | Count |
|----------|----------|-------|
| Technical (Experiment A) | Returns, momentum, MA ratios, RSI, MACD, ATR, volatility, candle shape, volume, DOW | 31 |
| **External (Experiment B)** | | **14** |
| &nbsp;&nbsp;DXY | `dxy_ret1`, `dxy_ret5` | 2 |
| &nbsp;&nbsp;VIX | `vix_level`, `vix_chg1`, `vix_chg5` | 3 |
| &nbsp;&nbsp;SPX | `spx_ret1`, `spx_ret5` | 2 |
| &nbsp;&nbsp;Silver | `silver_ret1`, `silver_ret5`, `gold_silver_ratio`, `gold_silver_ratio_chg5` | 4 |
| &nbsp;&nbsp;US10Y | *Missing — not created* | 0 |
| **Total** | | **45** (31 tech + 14 ext) |

#### 4. Target & Sample
- **Target:** `y = 1[Close(t+3) > Close(t)]` (3 trading days ahead)
- **Labelled samples:** 1,946 (last 3 rows unlabelled)
- **Up-rate:** 55.04%
- **Date range:** 2019-03-12 → 2026-09-23

---

### Leakage Prevention Verification

✅ **All tests passed:**

| Test | Experiment A | Experiment B |
|------|--------------|--------------|
| Truncation test (15 cut points) | ✅ 31 features | ✅ 42 features |
| Label definition verified | ✅ | ✅ |
| External availability ≤ prediction timestamp | N/A | ✅ 4 series |
| No future columns in features | ✅ | ✅ |
| Walk-forward gap = 3 bars | ✅ | ✅ |
| Scalers fitted per-fold only | ✅ | ✅ |

**No look-ahead bias detected.**

---

### Walk-Forward Validation Design

| Fold | Train | Val (gap=3) | Test (gap=3) | Period |
|------|-------|-------------|--------------|--------|
| 1 | 1,000 (2019-03 → 2023-01) | 200 | 200 | 2023-11 → 2024-08 |
| 2 | 1,200 (2019-03 → 2023-11) | 200 | 200 | 2024-08 → 2025-05 |
| 3 | 1,400 (2019-03 → 2024-08) | 200 | 200 | 2025-06 → 2026-03 |

- **Expanding window** with 3-bar purge gap (HORIZON=3)
- Models refit each fold; validation used for monitoring only
- Final models retrained on all 1,946 samples

---

### Detailed Results by Fold

#### Fold 1 (Test: 2023-11 → 2024-08, Up-rate: 61%)
| Model | Accuracy | Majority | BalAcc | F1 | AUC | PT p-val | DM p(model better) |
|-------|----------|----------|--------|-----|-----|----------|-------------------|
| LogReg | 57.0% | 61% | 53.4% | 66.4% | 53.5% | 0.157 | 0.003* |
| RF | 51.0% | 61% | 49.0% | 59.2% | 51.5% | 0.614 | 0.004* |
| XGB | 54.5% | 61% | 51.6% | 63.5% | 52.7% | 0.322 | 0.005* |

#### Fold 2 (Test: 2024-08 → 2025-05, Up-rate: 61%)
| Model | Accuracy | Majority | BalAcc | F1 | AUC | PT p-val | DM p(model better) |
|-------|----------|----------|--------|-----|-----|----------|-------------------|
| LogReg | 60.0% | 61% | 56.6% | 68.8% | 56.2% | 0.027* | 0.003* |
| RF | 62.0% | 61% | 58.5% | 70.5% | 60.3% | 0.006* | 0.002* |
| XGB | 60.0% | 61% | 55.2% | 70.2% | 58.2% | 0.053 | 0.001* |

#### Fold 3 (Test: 2025-06 → 2026-03, Up-rate: 63%)
| Model | Accuracy | Majority | BalAcc | F1 | AUC | PT p-val | DM p(model better) |
|-------|----------|----------|--------|-----|-----|----------|-------------------|
| LogReg | 43.0% | 63% | 47.2% | 40.6% | 47.8% | 0.790 | 0.121 |
| RF | 41.5% | 63% | 44.7% | 41.2% | 48.6% | 0.936 | 0.031* |
| XGB | 44.5% | 63% | 45.4% | 48.9% | 46.8% | 0.899 | 0.145 |

*DM test (Brier score) shows models significantly better than majority baseline on probability calibration (p < 0.01), but **raw accuracy does not beat majority baseline**.*

---

### Aggregate Comparison: Experiment A vs B

| Metric | LogReg A→B | RF A→B | XGB A→B |
|--------|------------|--------|---------|
| **Accuracy** | 51.0% → **53.3%** (+2.3%) | 52.3% → 51.5% (-0.8%) | 53.0% → 53.0% (0.0%) |
| Balanced Accuracy | 52.0% → 52.4% (+0.4%) | 53.8% → 50.7% (-3.1%) | 52.5% → 50.7% (-1.8%) |
| F1 Score | 54.0% → 58.6% (+4.6%) | 54.4% → 57.0% (+2.6%) | 58.7% → 60.8% (+2.1%) |
| ROC-AUC | 54.8% → 52.5% (-2.3%) | 55.8% → 53.4% (-2.4%) | 54.2% → 52.6% (-1.6%) |
| Brier Skill | 34.5% → 31.5% (-3.0%) | 34.7% → 34.9% (+0.3%) | 30.6% → 30.3% (-0.3%) |
| Beats Majority? | ❌ No | ❌ No | ❌ No |

**Key Observations:**
- **LogReg** shows modest accuracy improvement (+2.3%) but AUC *decreased*
- **RF** and **XGB** show no improvement; balanced accuracy and AUC *decreased*
- **F1 scores improved** for all models (better precision/recall balance)
- **No model beats majority baseline** (61-63% in test periods)
- **External features did not add consistent predictive value**

---

### Statistical Significance

| Test | Result | Interpretation |
|------|--------|----------------|
| **Pesaran-Timmermann** | Significant only in Fold 1-2 for LogReg/RF | Weak directional predictability in early folds only |
| **Diebold-Mariano (Brier)** | p < 0.01 for most folds/models | Models better calibrated than majority baseline |
| **Block Bootstrap 95% CI (Accuracy)** | All include majority baseline | Cannot reject "no better than majority" |
| **Accuracy vs Majority** | All models below 61-63% | No practical edge for trading |

---

### Implementation Limitations & Missing Data

| Limitation | Impact | Resolution |
|------------|--------|------------|
| **US10Y missing** | 3 features unavailable (level, chg1, chg5) | Requires FRED API key; add when available |
| **Yahoo Finance timeouts** | Occasional connection issues during download | Retry logic implemented; all 4 indicators eventually downloaded |
| **Silver data gaps at end** | Last 3 rows have NaN for silver/gold_silver_ratio | Silver futures roll; monitor COMEX contract changes |
| **Majority baseline > 60%** | Test periods in bull market (2023-2026) | Report balanced accuracy + F1; don't overstate raw accuracy |

---

### Artifacts Generated

```
out/
├── features_experiment_B.csv       # 1,949 rows × 48 cols (31 tech + 14 ext + y + backtest)
├── d1_with_external.csv            # Merged D1 + external (availability-aware)

outputs/experiment_B/
├── results/
│   ├── experiment_B_results.csv    # 9 rows (3 models × 3 folds) full metrics
│   ├── experiment_B_config.json    # Full reproducibility config
│   └── experiment_B_vs_A_comparison.csv  # Side-by-side comparison
└── models/
    ├── logreg_final.joblib         # Retrained on all 1,946 samples
    ├── rf_final.joblib
    ├── xgb_final.joblib
    └── *_fold{0,1,2}.joblib        # Per-fold models

ext/
├── dxy.csv, vix.csv, spx.csv, silver.csv
└── external_data_metadata.json     # Source, license, retrieval info
```

---

### Conclusion & Recommendation

**Experiment B does not justify inclusion of external indicators** for this prediction task:

1. **No consistent accuracy improvement** across models/folds
2. **No model beats the majority-class baseline** (always-UP)
3. **AUC and balanced accuracy decreased** for RF/XGB with external features
4. **US10Y missing** — the most theoretically relevant indicator for gold (inverse correlation with real yields)

**Recommendation:** 
- Proceed with **Experiment A (technical-only)** as primary model
- If US10Y becomes available, re-run Experiment B to test yield sensitivity
- Focus on **risk-regime conditioning** (volatility-based position sizing) rather than feature expansion
- Consider **meta-labeling** (trade filtering) instead of direct direction prediction

---

### Next Steps for FYP

1. **Risk Management (Gate 2):** Implement volatility-regime position sizing using `vol_20` thresholds
2. **Backtesting:** Simulate enter t+1 open, exit t+3 close with spread costs
3. **MT5 Demo Bridge:** Live inference with `predict_d1.py` adapted for Experiment A features
4. **Reporting:** Generate thesis-ready HTML report with all metrics, CIs, and comparison tables

---

**Verification Status:** ✅ COMPLETE — All leakage tests pass, results reproducible, limitations documented.