# Feature Dictionary — D1 Gold Direction Prediction

**Target:** y_t = 1 if Close(t+3) > Close(t), else 0 (unchanged)
**Horizon:** 3 trading days
**Data:** XAUUSD D1 (MT5 NY-close), 2019-01-02 to 2026-09-28
**All features:** backward-looking only, no look-ahead, validated by truncation test

## G1 — Existing Technical Indicators (31 features)

| Feature | Formula | Lookback | Rationale |
|---------|---------|----------|-----------|
| ret_log_1 | log(close_t / close_{t-1}) | 1 day | 1-day log return |
| ret_pct_1 | (close_t - close_{t-1}) / close_{t-1} | 1 day | 1-day pct return |
| ret_log_lag1..5 | log(close_t / close_{t-k}) for k=1..5 | 1-5 days | Lagged log returns |
| mom_3, mom_5, mom_10, mom_20 | close_t / close_{t-n} - 1 | 3-20 days | Multi-day momentum |
| close_sma5/10/20/50_ratio | close_t / SMA_n - 1 | 5-50 days | Price vs moving average |
| sma5_sma20_ratio, sma20_sma50_ratio | SMA_5 / SMA_20 - 1; SMA_20 / SMA_50 - 1 | 5-50 days | MA crossovers |
| rsi_14 | Wilder's RSI | 14 days | Oscillator / overbought-oversold |
| macd, macd_signal, macd_hist | EMA_12 - EMA_26; signal EMA_9; hist = macd - signal | 26+9 days | Trend + momentum |
| atr_14_pct | ATR_14 / close | 14 days | Normalised volatility |
| vol_5, vol_10, vol_20 | rolling std of log returns | 5-20 days | Realised volatility |
| range_pct, body_pct, upper_wick_pct, lower_wick_pct | candle geometry / close | 1 day | Candle shape |
| tickvol_z20 | (tickvol_t - mean) / std | 20 days | Volume z-score |
| dow | day of week (0-4) | 1 day | Calendar effect |

## G2 — Momentum Features (added)

| Feature | Formula | Lookback | Rationale |
|---------|---------|----------|-----------|
| ret_log_2 | log(close_t / close_{t-2}) | 2 days | 2-day log return |
| roc_5, roc_10, roc_20 | close_t / close_{t-n} - 1 | 5-20 days | Rate of Change |
| mom_log_3, mom_log_5, mom_log_10, mom_log_20 | log(close_t / close_{t-n}) | 3-20 days | Multi-day log momentum |

## G3 — Volatility Features (added)

| Feature | Formula | Lookback | Rationale |
|---------|---------|----------|-----------|
| vol_5/10/20_chg1, chg5 | vol_n(t) - vol_n(t-k) | n + k days | Volatility change |
| atr_14_pct_chg1, chg5 | atr_14_pct(t) - atr_14_pct(t-k) | 14 + k days | ATR change |

## G4 — Candlestick Features (added)

| Feature | Formula | Lookback | Rationale |
|---------|---------|----------|-----------|
| close_loc | (close_t - low_t) / (high_t - low_t) | 1 day | Close position within range |
| body_to_range | |close_t - open_t| / (high_t - low_t) | 1 day | Body strength |
| upper_wick_ratio | (high_t - max(open_t, close_t)) / (high_t - low_t) | 1 day | Upper shadow |
| lower_wick_ratio | (min(open_t, close_t) - low_t) / (high_t - low_t) | 1 day | Lower shadow |
| daily_range_pct | (high_t - low_t) / close_t | 1 day | Daily range normalised |

## G5 — External-Market Features (added)

| Feature | Formula | Lookback | Rationale |
|---------|---------|----------|-----------|
| us10y_level, us10y_chg1, us10y_chg5 | DGS10 yield; 1-day & 5-day change | 48h pub lag | Real yield - key gold driver |
| ret1_x_dxy_ret1 | gold log return x DXY 1-day return | 1 day | Gold vs dollar strength |
| ret1_x_vix_chg1 | gold log return x VIX 1-day change | 1 day | Gold vs risk aversion |
| ret1_x_us10y_chg1 | gold log return x US10Y 1-day change | 1 day | Gold vs real yields |
| ret1_x_spx_ret1 | gold log return x SPX 1-day return | 1 day | Gold vs risk assets |
| ret1_x_silver_ret1 | gold log return x Silver 1-day return | 1 day | Gold vs silver correlation |
| mom20_x_vol20 | 20-day momentum x 20-day vol | 20 days | Momentum adjusted for vol |
| ret1_x_vol20 | 1-day return x 20-day vol | 20 days | Return scaled by vol |

## G6 — Combined Feature Set

Merges G1-G5: all technical, momentum, volatility, candlestick, and external-market features plus interaction terms. Total features: 74

## Leakage Safety

- All features computed from information at or before time t
- No centered rolling windows, no future close columns
- Truncation test passed: features on truncated prefixes equal full-data builds
- Target y_t = Close(t+3) > Close(t) unchanged
- External data merged availability-aware (publication lags respected)