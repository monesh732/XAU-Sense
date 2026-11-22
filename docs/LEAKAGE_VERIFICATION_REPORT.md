# Leakage Verification Report — AI Gold Trading FYP

**Project:** AI Gold Trading FYP | **Gate:** Data / Models
**Status:** VERIFIED

## Summary

All leakage checks pass. No look-ahead bias detected in feature engineering, label generation, external data merges, or walk-forward evaluation. Thresholds and model selection are strictly train/validation-only.

## 1. Feature-Level Leakage Checks

**Location:** `preprocess/preprocess.py::leakage_checks()`, `preprocess/test_gate1.py::TestLeakagePrevention`

### Truncation Invariance
Features computed on data cut at time t must equal features at t computed on the full dataset. Tested at 15 random cut points × 31 features (Experiment A) and 45 features (Experiment B). **All passed.**

### No Future Columns in Features
Feature list excludes: `y`, `bt_entry_open_t1`, `bt_exit_close_t3`, `bt_fwd_ret_t1_t3`, `close`, `close_utc`. Verified by assertion in `leakage_checks()`.

### Label Alignment
`y = 1[Close(t+3) > Close(t)]` verified against actual close values at t+3. Last 3 rows correctly left unlabelled (NaN), not defaulted to DOWN.

## 2. External Data Leakage Checks

**Location:** `preprocess/preprocess.py::leakage_checks(with_external=True)`

- Availability-aware as-of merge: `merge_asof(direction="backward")` on `available_at <= close_utc`
- For each series: `available_at <= close_utc` asserted for all bars
- No backfilling; forward-fill only across holidays/weekends
- EXT_AVAILABILITY_HOURS: dxy=24h, vix=24h, us10y=48h, spx=24h, silver=24h
- All series passed the availability assertion

## 3. Walk-Forward Purge Checks

**Location:** `preprocess/preprocess.py::walk_forward_splits()`

- Gap = HORIZON = 3 bars between train→val and val→test
- This ensures no label at row i uses a close belonging to the subsequently evaluated partition
- Verified: `tr.max() < va.min()`, `va.max() < te.min()`, gap = 3+1 between boundaries
- `test_gate1.py::test_walk_forward_splits` (3 splits, all boundaries correct)

## 4. Training-Only Preprocessing

- Scalers/imputers inside sklearn `make_pipeline()` — fitted on training fold only
- `CalibratedClassifierCV` fit on training data only (cv=3 internal)
- No preprocessing fitted on validation or test data

## 5. Model Selection Integrity

- Selection metric: validation ROC-AUC (mean across folds)
- Test results NOT examined before selection
- `config.json` records `selection_scores` from validation only

## 6. Fresh Holdout Integrity

**Location:** `scripts/fresh_holdout.py`

- Train: data strictly before 2026-01-01 (1,758 samples)
- Test: 2026-01-02 → 2026-09-23 (188 samples, up-rate 49.5%)
- The holdout test period starts AFTER all OOS test folds (last OOS test ends 2025-12-26)
- Holdout was NOT used for training, validation, model selection, threshold fitting, or confidence-threshold selection
- Genuinely untouched holdout — NOT a relabelled retest

## 7. Inference Leakage Safeguards

**Location:** `inference/predictor.py`

- Uses last completed D1 candle only (excludes incomplete current candle)
- No future prices or labels required
- Frozen thresholds (not recalculated from live data)
- No automatic retraining

## Conclusion

No look-ahead bias or data leakage detected in any layer. All leakage tests pass (40/40 Gate 1 + additional leakage assertions in `leakage_checks()`).

**Leakage: VERIFIED**
