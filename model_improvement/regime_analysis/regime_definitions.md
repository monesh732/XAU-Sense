# Regime Definitions — D1 Gold Direction Prediction

**Target:** y_t = 1 if Close(t+3) > Close(t), else 0 (unchanged)
**Horizon:** 3 trading days
**Volatility measure:** vol_20 (20-day rolling std of log returns)
**Trend measure:** trailing 20-day log return (close(t)/close(t-20) - 1)
**Threshold source:** training+validation data only (quantiles 0.33/0.67)
**No test information leaks into regime assignment**

## 1. Volatility Regimes

| Fold | Train+Val Period | vol_20 LOW/MED threshold | vol_20 MED/HIGH threshold |
|------|-----------------|-------------------------|--------------------------|
| 0 | 2019-03-12 to 2023-11-06 | 0.007261 | 0.009335 |
| 1 | 2019-03-12 to 2024-08-15 | 0.007283 | 0.009487 |
| 2 | 2019-03-12 to 2025-05-27 | 0.007360 | 0.009570 |

- **LOW:** vol_20 <= 33rd percentile of train+val vol_20
- **MEDIUM:** 33rd percentile < vol_20 <= 66th percentile
- **HIGH:** vol_20 > 66th percentile of train+val vol_20

## 2. Trend Regimes

| Fold | trend_20 STRONG_DOWN/SIDEWAYS threshold | trend_20 SIDEWAYS/STRONG_UP threshold |
|------|----------------------------------------|--------------------------------------|
| 0 | 1699.613400 | 1812.080700 |
| 1 | 1728.680600 | 1853.623100 |
| 2 | 1757.140200 | 1903.799700 |

- **STRONG_DOWN:** trailing 20-day log return <= 33rd percentile
- **SIDEWAYS:** 33rd percentile < trailing 20-day log return <= 66th percentile
- **STRONG_UP:** trailing 20-day log return > 66th percentile

## 3. Combined Regimes (6 buckets)

Volatility × Trend combinations:
- LOW | STRONG_DOWN, LOW | SIDEWAYS, LOW | STRONG_UP
- MEDIUM | STRONG_DOWN, MEDIUM | SIDEWAYS, MEDIUM | STRONG_UP
- HIGH | STRONG_DOWN, HIGH | SIDEWAYS, HIGH | STRONG_UP

Regime assignment uses only information available at the prediction
timestamp t: trailing volatility and trailing trend (no future data).