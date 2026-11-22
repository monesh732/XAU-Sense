# Technical Audit Report — D1 Gold Price Direction Prediction System

Project: AI-Based Gold Trading Decision-Support System (Final Year Project)
Audited target: y_t = 1 if Close(t+3) > Close(t), else 0 (three-trading-day horizon)
Data: XAUUSD_H1.csv -> D1, 2019-01-02 to 2026-09-28 (~2,000 D1 observations)

All findings below were verified against the actual source code and CSV artifacts in this repository (preprocess/preprocess.py, train_d1.py, preprocess/experiment_b.py, models/evaluate_framework.py, out/features_experiment_{A,B}.csv, outputs/* results).

---

## A. Target correctness

**Verified: PASS**

- Target definition in `build_features` (preprocess/preprocess.py:201):
  `f["y"] = np.where(c.shift(-HORIZON).notna(), (c.shift(-HORIZON) > c).astype(float), np.nan)` with `HORIZON = 3`.
  This is exactly y_t = 1 if Close(t+3) > Close(t). ✓ Correct three-trading-day horizon.
- `leakage_checks` label-sanity assertion (preprocess/preprocess.py:252-254) recomputes the expected label from `d1["close"].shift(-HORIZON) > d1["close"]` and asserts equality with `f["y"]`. Passed when originally run. ✓ No target misalignment.
- Last 3 rows have no label (y = NaN) and are dropped by `model_ready`. ✓ Correct.
- Features exclude `close`, `close_utc`, and all `bt_*` backtest columns (forbidden_columns in train_d1.py / experiment_b.py config; BACKTEST_COLS in preprocess.py). No future close column is a model input. ✓ No future close leakage.
- Backtest helper columns `bt_entry_open_t1 = o.shift(-1)`, `bt_exit_close_t3 = c.shift(-HORIZON)`, `bt_fwd_ret_t1_t3` use future values but are explicitly excluded from model inputs and documented "NEVER model inputs." ✓

## B. Feature leakage

**Verified: PASS (with one data-completeness caveat — see Section G)**

Feature computation in `build_features` uses only past/shifted information:
- Returns: `lr = np.log(c / c.shift(1))`, lags `lr.shift(k)` for k in 1..5. ✓
- Momentum: `c / c.shift(n) - 1` (backward-looking). ✓
- SMA ratios: `c / rolling(n).mean()`. ✓
- RSI, MACD, ATR: all EWMA/diff/rolling on past data only. ✓
- Volatility: `lr.rolling(n).std()` (trailing). ✓
- Candle shape / dow: from current/past OHLC only. ✓
- External features: availability-aware `merge_asof(..., direction="backward")` keyed on `available_at <= close_utc`. Nothing back-filled. ✓
- No centered rolling windows anywhere. ✓
- No full-dataset normalization inside feature computation (scaling happens inside sklearn Pipeline, fit per fold). ✓
- No target-derived features among model inputs (`y` and `bt_*` excluded). ✓

The `leakage_checks()` truncation test (preprocess/preprocess.py:238-248) recomputes features at random cut points on a truncated prefix and asserts they equal the full-dataset values at the same timestamp. It passed for all features. ✓ This is the strongest available check and confirms no look-ahead in the feature computation itself.

## C. Walk-forward leakage

**Verified: PASS — purge of gap=HORIZON=3 is correct for the 3-day label**

`walk_forward_splits` (preprocess/preprocess.py:266-277) and `generate_splits` (models/evaluate_framework.py:192-239) both use `gap = HORIZON = 3`:
- Train = rows [0, tr_end). Validation = [tr_end+gap, ...). Test = [va_end+gap, ...).
- Label at row i depends on close(i+3). Last training feature row tr_end-1 has its label determined by close(tr_end+2), which is strictly before the first validation feature row tr_end+3. So no training label reaches into the validation/test feature window. Same logic val->test. ✓
- The gap of exactly 3 rows is the required purge for horizon=3 labels (label-end timestamps respected). ✓
- No random shuffling; no ordinary K-fold. Expanding-window only. ✓
- An *additional* embargo beyond gap=3 is not required here because the purge already separates label windows; adding an embargo would discard data without reducing leakage. Documented as a deliberate choice.

Residual caveat: adjacent three-day targets inherently overlap by construction (label at t and t+1 both use close(t+3) and close(t+4) respectively). This is unavoidable for the approved horizon and is mitigated by the boundary purge, not eliminated. Reported honestly.

## D. Experiment A vs B comparability

**Verified: PASS**

- Experiment A and B both build from the same D1 (same index, same length: 1949 raw rows, 1946 labelled).
- `evaluate_framework.main` trims both to `n_samples = min(len(X_a), len(X_b))` = 1946 and generates identical splits from `X_a.index[:n_samples]`. ✓ Same test observations, same chronological folds.
- Each fold's test set is disjoint (expanding window), so no test observation is counted twice across folds. ✓ Pooled results do not double-count.
- Test folds: Fold 0 test 2023-11-10 -> 2024-08-20; Fold 1 test 2024-08-21 -> 2025-05-30; Fold 2 test 2025-06-02 -> 2026-03-10. Identical for A and B. ✓

## E. Data quality

**Verified: mostly PASS; two documented issues**

| Check | Result |
|-------|--------|
| Missing candles | 21 missing weekdays (holidays/closures), left as gaps, NOT synthetically filled. ✓ Correct handling. |
| Duplicate timestamps | H1: 0 duplicates. D1: 0 duplicate index. ✓ |
| Invalid OHLC | D1: 0 rows where high < max(open,close,low) or low > min(open,close,high). ✓ |
| Zero/negative prices | 0. ✓ |
| Extreme anomalies | None beyond genuine market moves. |
| Jan–Mar 2026 price cluster | Close range 4332.35 (2026-01-02) to ~5,416 (mid-Feb 2026), back to ~4,682 by 2026-03-31. **This is the genuine gold rally of early 2026** (gold made all-time highs). Cross-checked: D1 close on 2026-02-02 (4658.6) equals the last H1 bar of that day (4658.60), confirming D1 is built from the original broker H1 export. **Not a data error; do not remove.** |
| Missing labels | Only the final 3 rows (no t+3 close available). Correctly dropped. ✓ |
| Missing external data | **us10y (FRED DGS10 / US 10Y yield) is absent.** `ext/` contains dxy, vix, spx, silver only; `external_data_metadata.json` has `"us10y": null`. Experiment B therefore uses **4 external series, not 5**. The us10y_* columns in EXT_FEATURES are filtered out at runtime. Listed as a data-completeness gap to remediate (Stage 2). |

## F. Reported numbers — verified against artifacts

| Claim | Verified value | Status |
|-------|---------------|--------|
| ~2,000 D1 observations | 1,949 raw; 1,946 labelled | ✓ |
| Overall UP-label rate | 0.5504 (~55%) | ✓ |
| Always-UP baseline | 0.6167 (~61.7%) on pooled test | ✓ |
| Best accuracy ~XGBoost | Exp A xgb 0.5483 mean; Exp B xgb 0.5533 mean | ✓ |
| No model beats always-UP baseline | All accuracy means < 0.6167 | ✓ |
| RF highest ROC-AUC | Exp A RF 0.5628 > xgb 0.5545 > logreg 0.5377 | ✓ |
| All CPU | Original pipelines use CPU; XGB tree_method="hist" | ✓ (GPU build available — see Stage 4) |

**Baseline discrepancy investigation (55% vs 61.7%):**
- Full-dataset up-rate = 55.0%.
- Up-rate by year: 2019 0.627, 2020 0.595, 2021 0.500, 2022 0.496, 2023 0.479, 2024 0.583, 2025 0.628, 2026 0.495.
- The three walk-forward TEST windows (Nov 2023 – Mar 2026) fall almost entirely inside the 2024–2025 gold bull market, where the up-rate was 0.58–0.63. Test fold up-rates: 0.61, 0.61, 0.63; pooled 0.6167.
- **Explanation: different test-period class distribution.** The always-UP baseline of ~61.7% is correct for the actual test period; it is not a bug and not a different evaluation fold. The 55% figure describes the full sample, which includes earlier sideways/bear years. Baselines must be computed per test period (per Phase 2 requirement), which the framework already does (`always_up_accuracy` per fold). **No code change required for this discrepancy.**

## G. Remediation required before improvement work

1. **us10y missing from Experiment B.** Only 4 external series present. To honor the approved "five external market series," fetch the US 10-Year Treasury yield (Yahoo ^TNX) and merge it availability-aware (published next business day; 48h delay consistent with FRED convention) so Experiment B uses DXY, VIX, US10Y, SPX, Silver. (Stage 2 fix.)

2. **No other leakage/target/data defects found.** The existing pipeline is leakage-safe. Model improvement should therefore focus on genuine signal extraction (better features, regularization, threshold tuning, regime conditioning) rather than fixing bugs.

## H. Research context

None of the four reviewed studies evaluates the same target (3-trading-day-ahead XAUUSD direction). They use 1-day horizons or regression (MAE/RMSE), so their reported accuracies are not applicable benchmarks for this project. See `research/related_research_comparison.md`.
