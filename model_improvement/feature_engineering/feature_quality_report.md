# Feature Quality Report — D1 Gold Direction Prediction

**Features:** 74
**Rows:** 1949
**Date range:** 2019-03-12 -> 2026-09-28

## 1. Missing Values per Feature

| Feature | Missing | % |
|---------|---------|---|
| mom_log_20 | 20 | 1.03 |
| roc_20 | 20 | 1.03 |
| roc_10 | 10 | 0.51 |
| mom_log_10 | 10 | 0.51 |
| us10y_chg5 | 5 | 0.26 |
| vol_10_chg5 | 5 | 0.26 |
| roc_5 | 5 | 0.26 |
| mom_log_5 | 5 | 0.26 |
| atr_14_pct_chg5 | 5 | 0.26 |
| vol_20_chg5 | 5 | 0.26 |
| vol_5_chg5 | 5 | 0.26 |
| mom_log_3 | 3 | 0.15 |
| ret_log_2 | 2 | 0.1 |
| ret1_x_vix_chg1 | 1 | 0.05 |
| us10y_chg1 | 1 | 0.05 |
| ret1_x_dxy_ret1 | 1 | 0.05 |
| ret1_x_vol20 | 1 | 0.05 |
| ret1_x_silver_ret1 | 1 | 0.05 |
| ret1_x_spx_ret1 | 1 | 0.05 |
| ret1_x_us10y_chg1 | 1 | 0.05 |
| vol_10_chg1 | 1 | 0.05 |
| vol_5_chg1 | 1 | 0.05 |
| vol_20_chg1 | 1 | 0.05 |
| atr_14_pct_chg1 | 1 | 0.05 |

## 2. Extreme Values (|z| > 4)

| Feature | Obs with |z| > 4 |
|---------|---------------------|
| ret1_x_dxy_ret1 | 21 |
| mom20_x_vol20 | 21 |
| ret1_x_us10y_chg1 | 20 |
| vix_level | 19 |
| vol_20 | 19 |
| atr_14_pct | 19 |
| ret1_x_vol20 | 19 |
| ret1_x_vix_chg1 | 19 |
| vix_chg5 | 18 |
| ret1_x_spx_ret1 | 18 |
| upper_wick_pct | 17 |
| range_pct | 17 |
| atr_14_pct_chg1 | 17 |
| vol_20_chg5 | 17 |
| daily_range_pct | 17 |
| lower_wick_pct | 16 |
| spx_ret1 | 15 |
| atr_14_pct_chg5 | 15 |
| vix_chg1 | 15 |
| spx_ret5 | 15 |
| vol_5_chg1 | 14 |
| vol_10_chg1 | 14 |
| vol_20_chg1 | 13 |
| vol_10 | 12 |
| vol_10_chg5 | 12 |
| silver_ret1 | 11 |
| gold_silver_ratio_chg5 | 11 |
| silver_ret5 | 11 |
| mom_log_3 | 11 |
| us10y_chg1 | 11 |
| ret_pct_1 | 10 |
| ret_log_lag3 | 10 |
| ret_log_lag2 | 10 |
| ret_log_lag1 | 10 |
| ret_log_1 | 10 |
| ret1_x_silver_ret1 | 10 |
| ret_log_lag5 | 10 |
| ret_log_lag4 | 10 |
| close_sma5_ratio | 10 |
| dxy_ret5 | 9 |
| mom_3 | 9 |
| vol_5 | 9 |
| vol_5_chg5 | 9 |
| close_sma10_ratio | 8 |
| sma5_sma20_ratio | 8 |
| mom_log_10 | 8 |
| roc_10 | 7 |
| mom_log_5 | 7 |
| ret_log_2 | 7 |
| macd_hist | 7 |
| mom_10 | 7 |
| mom_5 | 7 |
| close_sma20_ratio | 7 |
| body_pct | 7 |
| roc_5 | 7 |
| dxy_ret1 | 5 |
| mom_log_20 | 4 |
| us10y_chg5 | 4 |
| close_sma50_ratio | 3 |
| mom_20 | 2 |
| gold_silver_ratio | 2 |
| roc_20 | 2 |

## 3. Zero-Variance / Near-Constant Features

No zero-variance features.

## 4. Data Quality Notes

- All features backward-looking; no look-ahead (truncation test passed).
- Missing values arise from indicator warm-up periods (rolling windows).
- Downstream pipelines handle missing values via SimpleImputer (median) inside per-fold pipelines.
- No duplicate timestamps in the D1 index.