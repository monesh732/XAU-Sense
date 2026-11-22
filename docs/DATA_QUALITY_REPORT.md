# Data Quality Report — AI Gold Trading FYP

**Project:** AI Gold Trading FYP
**Status:** VERIFIED

## 1. XAUUSD D1 Data Quality

| Check | Result | Evidence |
|-------|--------|----------|
| Row count | 1,998 D1 bars | `out/xauusd_d1_clean.csv` |
| Date range | 2019-01-02 → 2026-09-28 | Verified |
| Duplicate dates | 0 | `test_gate1.py::test_date_continuity` |
| Weekend dates | 0 (all Mon-Fri) | `test_gate1.py::test_business_day_frequency` |
| Missing weekdays | 21 (holidays, documented, not filled) | `out/gate1_missing_weekdays.csv` |
| OHLC integrity | Passed (vs H1 constituents) | `test_gate1.py::TestOHLCAggregation` (6 tests) |
| Volume aggregation | Passed (sum of H1) | `test_gate1.py::test_volume_aggregation` |
| Spread aggregation | Passed (mean of H1) | `test_gate1.py::test_spread_aggregation` |
| Partial last day | Dropped (2026-09-29, 12 bars) | `test_gate1.py::test_partial_last_day_dropped` |
| UTC normalization | Passed (tz-aware, ~21-22 UTC) | `test_gate1.py::TestTimestampHandling` (4 tests) |

## 2. Feature Data Quality

| Check | Experiment A | Experiment B | Evidence |
|-------|-------------|-------------|----------|
| Row count | 1,949 | 1,949 | `features_experiment_{A,B}.csv` |
| Labelled rows | 1,946 | 1,946 | Last 3 rows unlabelled |
| Feature count | 31 | 45 | Column verification |
| Feature NaN (labelled) | 0 | 0 | `test_gate1.py::test_no_nan_in_labelled_features` |
| Target binary | 0/1 | 0/1 | `test_gate1.py::test_target_binary` |
| Up-rate | 55.0% | 55.0% | Verified |
| Label definition | Correct | Correct | `test_gate1.py::test_target_definition` |
| Truncation invariance | Passed | Passed | `leakage_checks()` (15 cut points) |
| External availability | N/A | Passed (all 5 series) | `leakage_checks(with_external=True)` |

## 3. US10Y Data Quality

| Check | Result |
|-------|--------|
| Row count | 1,938 |
| Date range | 2019-01-02 → 2026-09-30 |
| Duplicates | 0 |
| NaN values | 0 |
| Units | Percent (e.g., 4.06 = 4.06%) |
| Missing business days | 83 (holidays, carried forward) |
| Source | FRED DGS10 (public domain, no auth) |

## 4. External Indicator Quality

| Indicator | Rows | Range | Duplicates | NaN |
|-----------|------|-------|------------|-----|
| DXY | 1,948 | 2019-01-02 → 2026-09-29 | 0 | 0 |
| VIX | 1,948 | 2019-01-02 → 2026-09-29 | 0 | 0 |
| S&P 500 | 1,946 | 2019-01-02 → 2026-09-29 | 0 | 0 |
| Silver | 1,948 | 2019-01-02 → 2026-09-29 | 0 | 0 |
| US10Y | 1,938 | 2019-01-02 → 2026-09-30 | 0 | 0 |

## 5. Leakage Checks

| Check | Status |
|-------|--------|
| Truncation invariance (15 cut points × 31 features) | PASSED |
| Truncation invariance (15 cut points × 45 features) | PASSED |
| No future columns in feature list | PASSED |
| Label alignment (y = C(t+3) > C(t)) | PASSED |
| External availability ≤ close_utc (all 5 series) | PASSED |
| Walk-forward gap = 3 bars | PASSED |
| Preprocessing fitted per-fold only | PASSED |

## 6. Known Data Limitations

- US10Y same-day availability not verified for all dates (conservative 48h lag)
- 83 business days missing from US10Y (holidays)
- Single broker's H1 export; symbol naming may differ across brokers
- No tick-level data; H1 aggregation for D1 construction
- Data ends 2026-09-28 (incomplete final candle dropped)

## 7. Conclusion

All data quality checks pass. No synthetic data, no fabricated values, no look-ahead bias. Data is suitable for research purposes.

**Data Quality: VERIFIED**
