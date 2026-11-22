# Project Inspection — D1 Gold Trading Decision-Support System

**Project:** AI-Based Gold Trading Decision-Support System with Risk-Aware Decision Making and MetaTrader 5 Integration
**Approved target:** y_t = 1 if Close(t+3) > Close(t), else 0 (three-trading-day-ahead direction)
**Data:** XAUUSD D1 (MT5 H1 resampled to NY-close D1), 2019-01-02 to 2026-09-28
**Audit date:** 2026-11-20
**Status:** Inspection only — no files modified, deleted, or overwritten.

---

## 1. Repository Layout

```
D:/FYP/
├── train_d1.py                      # Root training script (Experiment A, purged walk-forward)
├── predict_d1.py                    # Live inference script
├── pyproject.toml                   # Project manifest (uv)
├── data/
│   └── XAUUSD_H1.csv                # MT5 H1 export (source)
├── ext/
│   ├── dxy.csv, vix.csv, spx.csv, silver.csv   # External indicators (4 of 5 approved)
│   └── external_data_metadata.json             # us10y = null (missing)
├── preprocess/
│   ├── preprocess.py                # H1->D1, features, labels, leakage checks, walk-forward splits
│   ├── experiment_b.py              # Experiment B prep (external merge + features)
│   ├── external_data.py             # Download/load external indicators
│   └── test_gate1.py                # Gate 1 test suite (40 tests)
├── models/
│   ├── train_d1.py                  # Experiment A walk-forward training (model_factory + evaluate)
│   ├── evaluate.py                  # Metrics, statistical tests, EvaluationResult dataclass
│   ├── evaluate_framework.py        # Full evaluation framework (splits, pooling, Holm correction)
│   ├── model_factory.py             # Model pipelines (LR/RF/XGB), TECH_FEATURES, FORBIDDEN_COLUMNS
│   ├── model_factory_gpu.py         # GPU XGBoost pipelines
│   ├── benchmark_gpu.py             # GPU benchmarking
│   └── generate_report.py           # Markdown report generation
├── out/
│   ├── xauusd_d1_clean.csv          # 1,998 D1 bars (cleaned)
│   ├── features_experiment_A.csv    # 1,949 rows x 37 cols (31 tech features + y + bt_*)
│   ├── features_experiment_B.csv    # 1,949 rows x 48 cols (tech + external, us10y absent)
│   ├── d1_with_external.csv         # Merged D1 + external
│   └── gate1_missing_weekdays.csv   # 21 missing weekdays (holidays)
├── outputs/
│   ├── experiment_A/                # Experiment A results, models, config
│   ├── experiment_B/                # Experiment B results, models, config
│   └── results/                     # Aggregated comparison tables (fold_results_*.csv, etc.)
├── model_improvement/               # Part 2+ improvement study (separate from original pipeline)
│   ├── data.py                      # Builds D1 + features, fetches us10y (^TNX) via Yahoo
│   ├── experiments/                 # experiment_a.py, experiment_b.py, experiment_runner.py, baselines.py
│   ├── feature_engineering/         # advanced_features.py, feature_validation.py
│   ├── validation/                  # model_evaluation.py, purged_walk_forward.py
│   ├── optimization/                # models.py (original + improved factories)
│   └── research/                    # audit_report.md (pre-existing), related_research_comparison.md
├── model_evaluation_visuals/        # Part 8 visualization module (reads existing artifacts)
├── GATE1_VERIFICATION_REPORT.md     # Gate 1 sign-off (40 tests passed)
├── EXPERIMENT_B_VERIFICATION_REPORT.md  # Experiment B sign-off
└── graphify-out/                    # Knowledge graph (do not edit manually)
```

---

## 2. Preprocessing and Feature-Engineering Logic

Source: `preprocess/preprocess.py`

### Pipeline stages

1. **`load_h1()`** — Reads MT5 H1 CSV, drops duplicates/invalid OHLC, converts server time -> New York wall clock -> UTC (handles US DST via `America/New_York`).

2. **`h1_to_d1()`** — Builds MT5-style D1 candles grouped by broker calendar day (17:00 NY rollover). Open = first H1 open, High = max H1 high, Low = min H1 low, Close = last H1 close. Drops partial last day. Flags short sessions (<12 H1 bars) but keeps them.

3. **`add_external()`** (Experiment B only) — Availability-aware merge of external indicators using `pd.merge_asof(..., direction="backward")` keyed on `available_at <= close_utc`. Respects publication lags (EXT_AVAILABILITY_HOURS: dxy=24h, vix=24h, us10y=48h, spx=24h, silver=24h). No backfilling; forward-fill only across holidays/weekends via merge_asof backward direction.

4. **`build_features()`** — Computes 31 technical features (returns, lags, momentum, SMA ratios, RSI, MACD, ATR, volatility, candle shape, volume z-score, day-of-week). If `with_external=True`, adds 14 external features (DXY/SPX/silver returns, VIX level+changes, US10Y level+changes in bps, gold/silver ratio). **Label**: `f["y"] = (close.shift(-3) > close).astype(int)`. Backtest helper columns (`bt_entry_open_t1`, `bt_exit_close_t3`, `bt_fwd_ret_t1_t3`) computed but explicitly excluded from model inputs.

5. **`leakage_checks()`** — Truncation test (features on truncated prefix == features on full data at same timestamp), label sanity assertion, external availability assertion.

6. **`walk_forward_splits()`** — Expanding-window splits with gap=HORIZON=3 between train/val and val/test.

### Feature list (TECH_FEATURES, 31 columns)

`ret_log_1`, `ret_pct_1`, `ret_log_lag1..5`, `mom_3/5/10/20`, `close_sma5/10/20/50_ratio`, `sma5_sma20_ratio`, `sma20_sma50_ratio`, `rsi_14`, `macd`, `macd_signal`, `macd_hist`, `atr_14_pct`, `vol_5/10/20`, `range_pct`, `body_pct`, `upper_wick_pct`, `lower_wick_pct`, `tickvol_z20`, `dow`

### External features (EXT_FEATURES, 14 columns — us10y absent in practice)

`dxy_ret1/5`, `vix_level`, `vix_chg1/5`, `us10y_level/chg1/5`, `spx_ret1/5`, `silver_ret1/5`, `gold_silver_ratio`, `gold_silver_ratio_chg5`

### Backtest columns (never model inputs)

`bt_entry_open_t1 = open.shift(-1)`, `bt_exit_close_t3 = close.shift(-3)`, `bt_fwd_ret_t1_t3 = log(exit/entry)`

---

## 3. Target-Label Generation

- **Definition:** `y_t = 1 if Close(t+3) > Close(t) else 0` (HORIZON=3)
- **Implementation:** `preprocess/preprocess.py:201` — `f["y"] = np.where(c.shift(-HORIZON).notna(), (c.shift(-HORIZON) > c).astype(float), np.nan)`
- **Verified:** `leakage_checks()` label-sanity assertion (preprocess.py:252-254) recomputes expected label from `d1["close"].shift(-HORIZON) > d1["close"]` and asserts equality. Passed.
- **Unlabelled rows:** Last 3 rows (no t+3 close available) have y=NaN, dropped by `model_ready()`.
- **Labelled samples:** 1,946 (out of 1,949 feature rows; 1,998 D1 bars minus warm-up).

---

## 4. Train/Validation/Test Splitting

### Walk-forward configuration (evaluate_framework.py / models/train_d1.py)

| Parameter | Value |
|-----------|-------|
| Initial train | 1,000 samples |
| Validation per fold | 200 samples |
| Test per fold | 200 samples |
| Gap (purge) | 3 rows (= HORIZON) |
| Number of folds | 3 |
| Split type | Expanding window, chronological, no shuffling |

### Fold boundaries (verified from fold_results_A.csv)

| Fold | Train period | Val period | Test period | Train n | Val n | Test n | Test up-rate |
|------|-------------|------------|-------------|---------|-------|--------|--------------|
| 0 | 2019-03-12 -> 2023-01-24 | 2023-01-30 -> 2023-11-06 | 2023-11-10 -> 2024-08-20 | 1,000 | 200 | 200 | 0.61 |
| 1 | 2019-03-12 -> 2023-11-01 | 2023-11-07 -> 2024-08-15 | 2024-08-21 -> 2025-05-30 | 1,200 | 200 | 200 | 0.61 |
| 2 | 2019-03-12 -> 2024-08-12 | 2024-08-16 -> 2025-05-27 | 2025-06-02 -> 2026-03-10 | 1,400 | 200 | 200 | 0.63 |

- Models are trained on train+val combined, evaluated on test only.
- Final models refit on all 1,946 labelled samples.
- No random K-fold, no shuffling — expanding window only.

---

## 5. Model Implementations

### Logistic Regression
- Pipeline: `SimpleImputer(median)` -> `StandardScaler()` -> `LogisticRegression(C=0.1, class_weight="balanced", solver="lbfgs", max_iter=2000)`
- Source: `models/model_factory.py:_logreg_pipeline()` and `models/evaluate_framework.py:make_logreg_pipeline()`

### Random Forest
- Pipeline: `SimpleImputer(median)` -> `RandomForestClassifier(n_estimators=500, max_depth=8/10, min_samples_leaf=10, max_features="sqrt", class_weight="balanced", n_jobs=-1)`
- Source: `models/model_factory.py:_rf_pipeline()`

### XGBoost
- Pipeline: `SimpleImputer(median)` -> `XGBClassifier(n_estimators=500, max_depth=4, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0, tree_method="hist", n_jobs=-1)`
- GPU variant available (`device="cuda"` with CPU fallback).
- Source: `models/model_factory.py:_xgb_pipeline()`, `models/evaluate_framework.py:make_xgb_pipeline_cpu/gpu()`

### Scaling/imputation
- Both live **inside** sklearn Pipelines, fitted on training fold only (no global scaling/imputation before splitting). Verified in model_factory.py and evaluate_framework.py.

---

## 6. Existing Experiment Results

### Experiment A (aggregate_results_A.csv) — mean across 3 folds

| Model | Accuracy | BalAcc | F1 | ROC-AUC | LogLoss | Brier | BrierSkill | Majority Acc | Beats Majority? |
|-------|----------|--------|-----|---------|---------|-------|------------|--------------|-----------------|
| logreg | 0.4983 | 0.5094 | 0.5265 | 0.5377 | 0.6976 | 0.2522 | 0.5910 | 0.6167 | No |
| rf | 0.5217 | 0.5420 | 0.5279 | 0.5628 | 0.6937 | 0.2502 | 0.5943 | 0.6167 | No |
| xgb | 0.5483 | 0.5439 | 0.6031 | 0.5545 | 0.7108 | 0.2567 | 0.5839 | 0.6167 | No |

### Experiment B (aggregate_results_B.csv) — mean across 3 folds

| Model | Accuracy | BalAcc | F1 | ROC-AUC | LogLoss | Brier | BrierSkill | Majority Acc | Beats Majority? |
|-------|----------|--------|-----|---------|---------|-------|------------|--------------|-----------------|
| logreg | 0.5283 | 0.5223 | 0.5778 | 0.5193 | 0.7240 | 0.2631 | 0.5738 | 0.6167 | No |
| rf | 0.5233 | 0.5143 | 0.5780 | 0.5390 | 0.6900 | 0.2484 | 0.5973 | 0.6167 | No |
| xgb | 0.5533 | 0.5239 | 0.6388 | 0.5197 | 0.7196 | 0.2602 | 0.5784 | 0.6167 | No |

### Key observations from existing results
- **No model beats the always-UP majority baseline (61.67%)** on accuracy in either experiment.
- Best accuracy: XGBoost Experiment B (0.5533) — still well below baseline.
- Best ROC-AUC: RF Experiment A (0.5628) — barely above random (0.50).
- All models have balanced accuracy ~0.50-0.54, indicating essentially no predictive edge beyond the majority class.
- Experiment B (with external indicators) does not consistently improve over Experiment A.

---

## 7. Evaluation and Visualization Modules

### `models/evaluate.py`
- `EvaluationResult` dataclass with accuracy, balanced accuracy, precision, recall, F1, ROC-AUC, log-loss, Brier score, confusion matrix, baseline comparisons, PT test, DM test, block-bootstrap CIs.
- `compute_baseline_metrics()` — majority-class baseline.
- `evaluate_predictions()` — full metric suite per fold.
- `block_bootstrap_ci()` — moving-block bootstrap CI (24 blocks, 1,000 resamples).
- `pesaran_timmermann_test()` — directional predictability test.
- `diebold_mariano_test()` — DM test on Brier score with HLN correction.

### `models/evaluate_framework.py`
- `generate_splits()` — expanding-window splits with `SplitInfo` dataclass.
- `evaluate_fold()` — validation-only hyperparameter selection via ParameterGrid, then refit on train+val.
- `aggregate_fold_results()` — aggregates by experiment+model with pooled statistical tests.
- `create_model_comparison()` — LR vs RF vs XGB with Holm-Bonferroni correction.
- `create_model_pairwise_comparison()` — Wilcoxon signed-rank on per-fold metric differences.
- `create_experiment_comparison()` — Experiment A vs B side-by-side.
- `run_experiment_evaluation()` — main entry point; saves fold_results.csv, aggregate_results_*.csv, model_comparison.csv, experiment_comparison.csv, pooled_predictions.joblib.

### `models/generate_report.py`
- Generates `outputs/results/model_evaluation_report.md` from saved CSVs.
- Claims best model: XGBoost Experiment A (accuracy 54.8%, F1 60.3%).
- Acknowledges no model beats 61.7% majority baseline.

### `model_evaluation_visuals/run_evaluation.py`
- Part 8 visualization module — reads existing saved artifacts, produces graphs and 6 markdown reports.
- Does NOT train or retrain models.

---

## 8. What Is Correct

- Target definition matches the approved specification (Close(t+3) > Close(t)).
- Features are leakage-safe (truncation test passed).
- Walk-forward splitting uses expanding window with gap=3 purge (correct for horizon=3 labels).
- Scaling/imputation inside pipelines, fitted per fold only.
- No test-fold overlap (600 unique test observations across 3 folds).
- Label distribution: 55.04% UP overall (1,071 UP / 875 DOWN).
- Pooled test always-up accuracy: 61.67% (correctly computed on test observations only).
- us10y missing from Experiment B is documented in verification reports.
- Gate 1: 40/40 tests passed.

---

## 9. What Is Incorrect / Problematic

| Issue | Location | Severity |
|-------|----------|----------|
| us10y missing from Experiment B (only 4 of 5 approved external series) | `ext/us10y.csv` absent, `external_data_metadata.json` has `us10y: null` | Medium — Experiment B does not match approved design |
| Baseline discrepancy not explained in reports | `generate_report.py:30` claims "~61.7% up-rate" as if it were the full-dataset rate | Medium — conflates test-period baseline with full-sample label rate |
| Experiment B config lists 5 ext_features including us10y_* but those columns are absent from the actual CSV | `outputs/experiment_B/results/experiment_B_config.json` vs `out/features_experiment_B.csv` | Low — documentation/code mismatch |
| No model beats majority baseline; all balanced accuracy ~0.50-0.54 | All result CSVs | High — models have no practical predictive edge |
| Test period concentrated in 2023-2026 bull market (up-rate 61-63%) vs full sample (55%) | Walk-forward split design | Medium — evaluation period not representative of full sample |

---

## 10. What Needs Fixing (Prioritized)

1. **Fetch us10y (^TNX) and add to Experiment B** — so Experiment B uses all 5 approved external series (DXY, VIX, US10Y, SPX, Silver). The `model_improvement/data.py` already implements this fetch; it needs to be integrated into the original `preprocess/` pipeline outputs.

2. **Clarify baseline reporting** — distinguish full-dataset up-rate (55.04%) from test-period always-up accuracy (61.67%). Reports currently imply they are the same.

3. **Fix Experiment B config** — remove us10y_* from feature_columns in `experiment_B_config.json` since those columns don't exist, or add the missing data.

4. **Investigate why models don't beat baseline** — likely the 3-day-ahead direction target has low signal-to-noise with these features; consider regime conditioning, threshold tuning, or meta-labeling (Part 2 scope).

---

## 11. Issues That Could Explain Low Performance

1. **Target difficulty:** Predicting 3-day-ahead direction with daily data is inherently noisy; balanced accuracy ~0.50-0.54 across all models/folds indicates near-random discrimination.
2. **Evaluation period mismatch:** Test windows (2023-11 to 2026-03) are in a strong bull market where always-UP achieves 61-63%. Models must exceed this to be useful; none do.
3. **Feature set may be insufficient:** 31 technical indicators + up to 14 external features may not capture 3-day direction signal. No feature selection using test data (good), but the features themselves may be weakly predictive.
4. **Class imbalance in test folds:** Test up-rates of 61-63% mean a trivial always-UP rule is hard to beat.
5. **Small test sets:** 200 samples per fold limits statistical power; block-bootstrap CIs are wide (~0.15-0.20 width).

---

## 12. Prioritized Action Plan for Part 2

1. **Fix data gap:** Fetch us10y (^TNX) and regenerate Experiment B features with all 5 external series.
2. **Baseline clarification:** Update all reports to clearly separate full-sample up-rate (55.04%) from test-period always-up baseline (61.67%).
3. **Baseline models:** Add simple information-available baselines (1-day momentum, SMA20 direction, 3-day trailing momentum) to establish what's achievable without ML.
4. **Feature engineering:** Add leakage-safe advanced features (already implemented in `model_improvement/feature_engineering/advanced_features.py`).
5. **Threshold tuning:** Tune classification threshold on validation fold only (not test).
6. **Regime conditioning:** Evaluate models separately by volatility regime (LOW/MEDIUM/HIGH via vol_20 quantiles from train+val only).
7. **Do not:** change the target, change D1 to H1, add SMC/RL/deep learning, tune on test set, or fabricate results.
