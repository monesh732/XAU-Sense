# Feature Correlation Analysis — D1 Gold Direction Prediction

**Features analyzed:** 74
**Observations (with labels):** 1926

## 1. Highly Correlated Feature Pairs (|r| > 0.90)

| Feature 1 | Feature 2 | |Correlation| | Recommendation |
|-----------|-----------|-------------|---------------|
| mom_5 | roc_5 | 1.0000 | Consider dropping one |
| mom_10 | roc_10 | 1.0000 | Consider dropping one |
| mom_20 | roc_20 | 1.0000 | Consider dropping one |
| range_pct | daily_range_pct | 1.0000 | Consider dropping one |
| us10y_level | us10y | 1.0000 | Consider dropping one |
| ret_log_1 | ret_pct_1 | 0.9999 | Consider dropping one |
| mom_3 | mom_log_3 | 0.9997 | Consider dropping one |
| mom_5 | mom_log_5 | 0.9997 | Consider dropping one |
| roc_5 | mom_log_5 | 0.9997 | Consider dropping one |
| mom_10 | mom_log_10 | 0.9995 | Consider dropping one |
| roc_10 | mom_log_10 | 0.9995 | Consider dropping one |
| mom_20 | mom_log_20 | 0.9993 | Consider dropping one |
| roc_20 | mom_log_20 | 0.9993 | Consider dropping one |
| ret_log_1 | body_pct | 0.9853 | Consider dropping one |
| ret_pct_1 | body_pct | 0.9851 | Consider dropping one |
| close_sma50_ratio | macd | 0.9540 | Consider dropping one |
| macd | macd_signal | 0.9504 | Consider dropping one |
| close_sma5_ratio | mom_log_3 | 0.9465 | Consider dropping one |
| mom_3 | close_sma5_ratio | 0.9465 | Consider dropping one |
| sma20_sma50_ratio | macd_signal | 0.9452 | Consider dropping one |
| mom_5 | close_sma10_ratio | 0.9232 | Consider dropping one |
| close_sma10_ratio | roc_5 | 0.9232 | Consider dropping one |
| close_sma10_ratio | mom_log_5 | 0.9229 | Consider dropping one |
| atr_14_pct | vol_20 | 0.9087 | Consider dropping one |
| mom_10 | close_sma20_ratio | 0.9086 | Consider dropping one |
| close_sma20_ratio | roc_10 | 0.9086 | Consider dropping one |
| close_sma20_ratio | mom_log_10 | 0.9078 | Consider dropping one |
| close_sma20_ratio | rsi_14 | 0.9060 | Consider dropping one |
| mom20_x_vol20 | mom_log_20 | 0.9029 | Consider dropping one |
| mom_20 | mom20_x_vol20 | 0.9027 | Consider dropping one |
| mom20_x_vol20 | roc_20 | 0.9027 | Consider dropping one |
| close_sma5_ratio | ret_log_2 | 0.9023 | Consider dropping one |
| ret_log_1 | ret1_x_vol20 | 0.9003 | Consider dropping one |

## 2. Top 20 Features by |Correlation with Target|

| Feature | |Corr with y| |
|---------|-------------|
| mom20_x_vol20 | 0.0527 |
| vol_20_chg1 | 0.0525 |
| gold_silver_ratio | 0.0513 |
| atr_14_pct_chg5 | 0.0503 |
| macd_hist | 0.0460 |
| vol_20_chg5 | 0.0424 |
| mom_5 | 0.0399 |
| roc_5 | 0.0399 |
| mom_log_5 | 0.0397 |
| roc_20 | 0.0367 |
| mom_20 | 0.0367 |
| mom_log_20 | 0.0362 |
| close_sma10_ratio | 0.0356 |
| sma20_sma50_ratio | 0.0344 |
| vol_5_chg5 | 0.0329 |
| atr_14_pct | 0.0324 |
| ret_log_lag4 | 0.0300 |
| ret1_x_dxy_ret1 | 0.0288 |
| lower_wick_pct | 0.0287 |
| vol_10 | 0.0286 |

## 3. Correlation Distribution

- Mean |correlation| between feature pairs: 0.1634
- Max |correlation| between feature pairs: 1.0000
- Pairs with |r| > 0.70: 254
- Pairs with |r| > 0.90: 66

## 4. Redundancy Recommendations

- **33 feature pairs exceed |r| = 0.90** (see Section 1). These are near-duplicates:
  - mom_n == roc_n (n=5,10,20): identical calculations, different names
  - range_pct == daily_range_pct: identical candle range measures
  - us10y_level == us10y: duplicate column from external merge
  - ret_log_1 vs ret_pct_1 (|r|=0.9999): log vs simple returns
  - mom_n vs mom_log_n (|r| > 0.999): simple vs log momentum
  - Several momentum/SMA ratio pairs (|r| > 0.90): trend measures
- Recommendation: drop one from each near-identical pair before modelling to reduce redundancy.
- Features with |corr with y| < 0.05 have negligible linear relationship with target;
  consider dropping in downstream regularised models.
- All features validated leakage-safe via truncation test.