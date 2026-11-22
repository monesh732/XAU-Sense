# Leakage Audit — D1 Gold Trading Decision-Support System

**Project:** AI-Based Gold Trading Decision-Support System (D1 Three-Day-Ahead Direction Prediction)
**Approved target:** y_t = 1 if Close(t+3) > Close(t), else 0
**Audit date:** 2026-11-20
**Status:** Verified against source code and data. No files modified.

---

## 1. Overlapping Target Windows (Inherent to the Approved Horizon)

The target uses `Close(t+3)`, so adjacent target observations have overlapping outcome windows:
- Label at row t depends on close(t) and close(t+3)
- Label at row t+1 depends on close(t+1) and close(t+4)
- The outcome windows [t, t+3] and [t+1, t+4] overlap on [t+1, t+3]

This overlap is **unavoidable** for the approved 3-day horizon. It does not constitute leakage by itself — the label at t is still a function of information not available at t. The concern is whether training labels near validation/test boundaries leak information about the evaluation period.

## 2. Walk-Forward Split Design and Purge Gap

**Source:** `preprocess/preprocess.py:266-277` (`walk_forward_splits`) and `models/evaluate_framework.py:192-239` (`generate_splits`).

Both implementations use `gap = HORIZON = 3`:

```
Layout per fold:
  train   = rows [0, tr_end)
  gap     = 3 rows purged (no labels used from here into next block)
  val     = rows [tr_end + 3, tr_end + 3 + val_size)
  gap     = 3 rows purged
  test    = rows [va_end + 3, va_end + 3 + test_size)
```

### Why gap=3 is correct for this label

The label at row i depends on `close(i+3)`. Consider the boundary between train and val:
- Last training feature row: `tr_end - 1`
- Its label depends on `close(tr_end - 1 + 3) = close(tr_end + 2)`
- First validation feature row: `tr_end + 3`
- `close(tr_end + 2)` is strictly before `close(tr_end + 3)` (the first val bar's relevant price)

So **no training label's outcome window reaches into the validation feature window**. The same logic applies val->test.

**Verified empirically:** For all 3 folds, the label end-timestamp of the last training row is strictly before the first validation row date:

| Fold | Last train feature | Label uses close of | First val feature | label_end < first_val |
|------|-------------------|---------------------|-------------------|----------------------|
| 0 | 2023-01-24 | 2023-01-27 | 2023-01-30 | True |
| 1 | 2023-11-01 | 2023-11-06 | 2023-11-07 | True |
| 2 | 2024-08-12 | 2024-08-15 | 2024-08-16 | True |

**Purging based on actual label end timestamps: VERIFIED.** The gap of exactly 3 rows is the required purge for horizon=3 labels. No additional embargo is required (the purge already prevents label overlap); adding one would discard data without reducing leakage. This is a documented design decision in `model_improvement/validation/purged_walk_forward.py:15-18`.

### No random shuffling, no ordinary K-fold

Both split implementations use expanding windows only. No `KFold`, `StratifiedKFold`, `ShuffleSplit`, or random sampling of train/val/test indices. **Verified.**

## 3. Global Scaling Before Splitting

**Checked:** `models/model_factory.py` — `SimpleImputer(median)` and `StandardScaler()` live **inside** `make_pipeline()`, fitted per fold during `pipeline.fit(X_train, y_train)`. No global scaling before splitting.

`train_d1.py` (root) also uses `make_pipeline(StandardScaler(), LogisticRegression(...))` — scaler inside pipeline.

`models/evaluate_framework.py:84-130` — All `make_*_pipeline()` functions include `SimpleImputer` and `StandardScaler` inside the pipeline.

**Conclusion: No global scaling before splitting. VERIFIED.**

## 4. Global Imputation Before Splitting

**Checked:** Same as above — `SimpleImputer(strategy="median")` is inside each pipeline, fit on training data only. No global imputation of the full feature matrix before splitting.

**Conclusion: No global imputation before splitting. VERIFIED.**

## 5. Feature Selection Using Test Data

**Checked:** No feature selection procedure exists anywhere in the codebase. All `TECH_FEATURES` (31 columns) and `EXT_FEATURES` (14 columns) are used as-is. `validate_features()` (model_factory.py:143-156) only checks that required features are present — it does not select or rank features using test data.

**Conclusion: No feature selection using test data. VERIFIED (absence of a procedure).**

## 6. Threshold Selection Using Test Data

**Checked:** All models use a fixed 0.5 probability threshold for classification (`te_prob > 0.5` or `te_prob >= 0.5`). No threshold tuning on validation or test data exists in the original pipeline.

The improvement-stage code (`model_improvement/validation/model_evaluation.py:309-344`, `select_params`) tunes hyperparameters on validation only, using balanced accuracy — never touching the test fold.

**Conclusion: No threshold selection using test data. VERIFIED.**

## 7. Any Shuffled K-Fold Validation

**Searched:** No `KFold`, `StratifiedKFold`, `ShuffleSplit`, `train_test_split`, or `cross_val_score` calls found in the training/evaluation code. All validation is chronological expanding-window walk-forward.

**Conclusion: No shuffled K-fold. VERIFIED.**

## 8. Any Use of Future External-Market Observations

**Source:** `preprocess/preprocess.py:99-111` (`add_external`):

```python
e["available_at"] = e["obs_date"].dt.tz_localize("UTC") + pd.Timedelta(hours=hrs)
out = pd.merge_asof(out, e, left_on="close_utc", right_on="available_at", direction="backward")
```

For each D1 bar at `close_utc`, the merge selects the latest external observation whose `available_at <= close_utc`. `available_at` = observation date + publication lag (24h or 48h). This guarantees an external observation is only used if it was genuinely available at or before the prediction timestamp.

**Verification:** `leakage_checks()` (preprocess.py:257-262) asserts `(v <= d1.loc[v.index, "close_utc"]).all()` for each external series — observation available at or before bar close. Passed for all 4 available series (dxy, vix, spx, silver).

**us10y gap:** us10y is missing from `ext/`, so no us10y availability check could be run on actual data. The design specifies 48h lag (consistent with FRED next-business-day publication), but the data is absent.

**Conclusion: No future external observations used. VERIFIED for available series.**

## 9. Truncation Test (Strongest Leakage Check)

**Source:** `preprocess/preprocess.py:228-249` (`leakage_checks`)

Recomputes features at 15 random cut points on `d1.iloc[:i+1]` (truncated prefix) and asserts they equal full-dataset values at the same timestamp. Passed for all 31 features (Experiment A) and all 42 columns (Experiment B).

The improvement-stage `feature_validation.py:run_truncation_test()` extends this to the advanced feature pipeline (25 cut points, base + advanced features). Also passed.

**Conclusion: Truncation test passed. No look-ahead in feature computation. VERIFIED.**

## 10. Label Definition Verification

**Source:** `preprocess/preprocess.py:252-254`

Independently recomputes `expected = (d1["close"].shift(-3) > d1["close"])` and asserts equality with the feature-frame `y` column. Passed.

**Conclusion: Label definition verified. VERIFIED.**

## 11. Residual Caveats

| Caveat | Explanation | Risk level |
|--------|-------------|------------|
| Overlapping target windows | Adjacent labels share outcome periods (inherent to h=3) | Low — mitigated by boundary purge |
| Test period in bull market | Test windows (2023-11 to 2026-03) have up-rate 61-63% vs full-sample 55% | Medium — makes baseline harder to beat, but not leakage |
| us10y missing | Experiment B uses 4 external series, not 5 | Low — data gap, not leakage |
| Small test sets | 200 samples per fold; wide CIs | Medium — statistical power, not leakage |

## 12. Conclusion

**No data leakage detected** in the existing pipeline:

- Purge gap = HORIZON = 3 correctly separates label windows across train/val/test boundaries (verified via label end-timestamp check)
- No global scaling or imputation before splitting
- No feature selection using test data
- No threshold selection using test data
- No shuffled K-fold
- No future external observations (availability-aware merge with publication lags)
- Truncation test passed (15 cut points x 31 features)
- Label definition verified against independent recomputation

**The existing pipeline is leakage-safe.** Model improvement should focus on genuine signal extraction rather than fixing leaks.
