# Data Source Specification — AI Gold Trading FYP

**Project:** AI Gold Trading FYP
**Status:** VERIFIED

## 1. Instrument Specification

| Field | Value |
|-------|-------|
| Instrument | XAUUSD (Gold vs US Dollar) |
| Timeframe | Daily (D1) |
| Prediction horizon | 3 trading sessions |
| Target | `y = 1 if Close(t+3) > Close(t), else 0` |
| Execution | Entry t+1 open, exit t+3 close |
| Deployment | MT5 demo account only |

## 2. Primary Data Source (XAUUSD)

| Field | Value |
|-------|-------|
| File | `data/XAUUSD_H1.csv` |
| Source | MT5 terminal export (broker) |
| Format | H1 (1-hour) OHLCV bars |
| Columns | time, open, high, low, close, tick_volume, spread, real_volume |
| Raw count | 45,583 H1 bars |
| Date range | 2019-01-02 to 2026-09-29 |
| Broker timezone | Server time (NY + 7h offset) |
| UTC normalization | Via America/New_York timezone with DST handling |

## 3. D1 Construction

| Field | Value |
|-------|-------|
| Method | H1→D1 aggregation per broker calendar day (17:00 NY rollover) |
| Open | First H1 open of broker day |
| High | Maximum H1 high |
| Low | Minimum H1 low |
| Close | Last H1 close |
| Volume | Sum of H1 tick_volume |
| Spread | Mean of H1 spread |
| Output | `out/xauusd_d1_clean.csv` (1,998 D1 bars) |
| Date range | 2019-01-02 → 2026-09-28 |
| Partial last day | Dropped (2026-09-29 had 12 bars) |
| Short sessions | None (min 12 H1 bars per day) |
| Missing weekdays | 21 documented holidays (not filled) |

## 4. External Indicators

| Indicator | File | Source | Series | Units | Count | Range | License |
|-----------|------|--------|--------|-------|-------|-------|---------|
| DXY | `ext/dxy.csv` | Yahoo Finance | DX-Y.NYB | Index | 1,948 | 2019-01-02 → 2026-09-29 | Yahoo: personal/non-commercial |
| VIX | `ext/vix.csv` | Yahoo Finance / CBOE | ^VIX | Index | 1,948 | 2019-01-02 → 2026-09-29 | CBOE: free for academic |
| S&P 500 | `ext/spx.csv` | Yahoo Finance | ^GSPC | Index | 1,946 | 2019-01-02 → 2026-09-29 | Yahoo: personal/non-commercial |
| Silver | `ext/silver.csv` | Yahoo Finance (COMEX) | SI=F | Price/oz | 1,948 | 2019-01-02 → 2026-09-29 | Yahoo: personal/non-commercial |
| US10Y | `ext/us10y.csv` | FRED (St. Louis Fed) | DGS10 | Percent | 1,938 | 2019-01-02 → 2026-09-30 | Public domain |

## 5. US10Y (DGS10) Specifics

| Field | Value |
|-------|-------|
| Provider | FRED (St. Louis Federal Reserve) |
| Series ID | DGS10 |
| Endpoint | `fred.stlouisfed.org/graph/fredgraph.csv?id=DGS10` |
| Authentication | None required (public CSV) |
| Units | Percent (e.g., 4.06 = 4.06%), NOT decimal |
| Frequency | Daily (business days) |
| Publication timing | Next business day (48h lag assumed) |
| Missing values | 0 in downloaded range |
| Duplicates | 0 |
| Holiday gaps | 83 business days (carried forward via as-of join) |
| Point-in-time note | Same-day availability not verified for all dates; conservative lag used |

## 6. Availability Assumptions

| Indicator | Availability Lag | Rationale |
|-----------|-----------------|-----------|
| DXY | 24 hours | Available next trading day |
| VIX | 24 hours | Available next trading day |
| US10Y | 48 hours | FRED publishes next business day |
| S&P 500 | 24 hours | Available next trading day |
| Silver | 24 hours | Available next trading day |

Merge method: `pd.merge_asof(direction="backward")` on `available_at <= close_utc`. No backfilling; forward-fill only across holidays/weekends.

## 7. Chronological Split Protocol

| Fold | Train | Validation | Test | Gap |
|------|-------|------------|------|-----|
| 1 | 2019-03 → 2022-12 | 2022-12 → 2023-09 | 2023-09 → 2024-06 | 3 bars |
| 2 | 2019-03 → 2023-09 | 2023-09 → 2024-06 | 2024-06 → 2025-03 | 3 bars |
| 3 | 2019-03 → 2024-06 | 2024-06 → 2025-03 | 2025-03 → 2025-12 | 3 bars |

Gap = HORIZON = 3 bars prevents label leakage across fold boundaries.

## 8. Fresh Holdout

| Field | Value |
|-------|-------|
| Train cutoff | Before 2026-01-01 |
| Test period | 2026-01-02 → 2026-09-23 |
| Test samples | 188 |
| Test up-rate | 49.5% |
| Status | Genuinely untouched (after all OOS folds) |

## 9. Dataset Hashes

Recorded in `artifacts/frozen/v1/manifest.json`:
- `features_csv`: SHA-256 of features CSV
- `model_joblib_source`: SHA-256 of source model

## 10. Known Limitations

- US10Y same-day availability not verified for all dates
- Single broker's H1 export (symbol naming may differ)
- External indicator licenses: Yahoo (personal/non-commercial), FRED (public domain), CBOE (free for academic)
- No intraday or tick-level data
