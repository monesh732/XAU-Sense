# Audit Summary — D1 Gold Trading Decision-Support System

**Project:** AI-Based Gold Trading Decision-Support System with Risk-Aware Decision Making and MetaTrader 5 Integration
**Approved target:** y_t = 1 if Close(t+3) > Close(t), else 0 (three-trading-day-ahead direction)
**Audit date:** 2026-11-20
**Scope:** Existing codebase, datasets, preprocessing, feature files, model outputs, evaluation reports, walk-forward validation
**Status:** Audit complete — Part 1 only. No model optimization or feature engineering performed.

---

## 1. What Is Correct

| Item | Status | Evidence |
|------|--------|----------|
| Target definition | CORRECT | `y = (close.shift(-3) > close).astype(int)` matches approved spec |
| Features leakage-safe | CORRECT | Truncation test passed (15 cut points x 31 features) |
| No future info in features | CORRECT | FORBIDDEN_COLUMNS excludes y, bt_*, close, close_utc |
| Walk-forward splitting | CORRECT | Expanding window, gap=3 purge, no shuffling, no K-fold |
| Purge gap correctness | CORRECT | Label end-timestamp verified before val/test boundary |
| Scaling/imputation per-fold | CORRECT | Inside sklearn Pipelines, fit on training data only |
| No global scaling before split | CORRECT | Verified in model_factory.py, evaluate_framework.py |
| No feature selection on test | CORRECT | No feature selection procedure exists |
| No threshold tuning on test | CORRECT | Fixed 0.5 threshold everywhere |
| No shuffled K-fold | CORRECT | Expanding window only |
| No future external observations | CORRECT | Availability-aware merge_asof, lag-respecting |
| Label distribution (full sample) | 55.04% UP | 1,071 UP / 875 DOWN out of 1,946 |
| Baseline on pooled test | 61.67% | 370 UP / 600 test observations |
| Experiment A vs B observations | Identical | Both 1,946 labelled, same labels |
| Test-fold overlap | None | 600 unique test observations |
| D1 construction | Correct | MT5 NY-close, partial last day dropped |
| Timezone handling | Correct | DST-aware server->NY->UTC |
| Missing weekdays | 21 documented, not filled | gate1_missing_weekdays.csv |
| Jan-Mar 2026 cluster | Genuine data | Confirmed gold rally, cross-verified vs H1 source |
| Gate 1 tests | 40/40 passed | GATE1_VERIFICATION_REPORT.md |

---

## 2. What Is Incorrect / Problematic

| # | Issue | Location | Severity |
|---|-------|----------|----------|
| 1 | **us10y missing from Experiment B** | `ext/us10y.csv` absent; `external_data_metadata.json` has `us10y: null`; config lists 5 ext features but only 4 exist | Medium — Experiment B does not match approved design (5 external series) |
| 2 | **Baseline discrepancy unexplained in reports** | `generate_report.py:30` claims "~61.7% up-rate" as full-dataset rate | Medium — conflates test-period baseline (61.67%) with full-sample label rate (55.04%) |
| 3 | **Experiment B config lists us10y features that don't exist** | `outputs/experiment_B/results/experiment_B_config.json` | Low — documentation/code mismatch |
| 4 | **No model beats majority baseline** | All result CSVs (Exp A & B, all models, all folds) | High — max accuracy 55.33% vs baseline 61.67%; max balanced accuracy 54.39% |
| 5 | **Test period concentrated in bull market** | Walk-forward test windows (2023-11 to 2026-03), up-rate 61-63% | Medium — evaluation period not representative of full sample (55%) |
| 6 | **Models have no practical predictive edge** | Balanced accuracy ~0.50-0.54, ROC-AUC ~0.52-0.56 | High — near-random discrimination |

---

## 3. What Needs Fixing (Prioritized)

### P1 — Before Part 2 improvement work
1. **Fetch us10y (^TNX) and add to Experiment B** — so Experiment B uses all 5 approved external series (DXY, VIX, US10Y, SPX, Silver). `model_improvement/data.py` already implements this fetch; integrate into `preprocess/` pipeline outputs.
2. **Clarify baseline reporting** — distinguish full-dataset up-rate (55.04%) from test-period always-up baseline (61.67%) in all reports.

### P2 — Part 2 improvement candidates
3. **Add baseline models** — 1-day momentum, SMA20 direction, 3-day trailing momentum (information available at prediction time only) to establish what's achievable without ML.
4. **Feature engineering** — Use leakage-safe advanced features from `model_improvement/feature_engineering/advanced_features.py` (already validated by truncation test).
5. **Threshold tuning** — Tune classification threshold on validation fold only (never test).
6. **Regime conditioning** — Evaluate models separately by volatility regime (LOW/MEDIUM/HIGH via vol_20 quantiles from train+val only).

### P3 — Reporting
7. **Fix Experiment B config** — remove us10y_* from feature_columns or add the missing data.

---

## 4. Issues That Could Explain Low Performance

1. **Target difficulty:** Predicting 3-day-ahead direction with daily data is inherently noisy. Balanced accuracy ~0.50-0.54 across all models/folds indicates near-random discrimination.
2. **Evaluation period mismatch:** Test windows fall in the 2024-2025 gold bull market (up-rate 61-63%). A trivial always-UP rule achieves 61.67%. Models must substantially exceed this to be useful — none do.
3. **Feature set may be insufficient:** 31 technical indicators + up to 14 external features may not capture 3-day direction signal. No evidence these features have predictive power for this horizon.
4. **Class imbalance in test folds:** Test up-rates of 61-63% mean the baseline is hard to beat.
5. **Small test sets:** 200 samples per fold limits statistical power; block-bootstrap CIs are wide (~0.15-0.20 width).

---

## 5. Research Integrity Compliance

The audit confirms the following prohibitions were **not violated** in the existing code:

| Prohibition | Status |
|-------------|--------|
| Do not change the approved target | Not changed — y_t = 1[Close(t+3) > Close(t)] everywhere |
| Do not change D1 to H1 or intraday | Not changed — D1 throughout |
| Do not introduce SMC, RL, or deep learning | Not introduced — LR/RF/XGB only |
| Do not tune models using the final test set | Not done — hyperparameter selection on validation only |
| Do not generate fabricated results | Not done — all results from actual execution |
| Do not modify original experiment outputs | Not modified — outputs/ directory untouched |

---

## 6. Prioritized Action Plan for Part 2

```
Phase 1 (Data & Baselines):
  1. Fetch us10y (^TNX), regenerate Experiment B features with all 5 external series
  2. Add simple information-available baselines (momentum, SMA direction)
  3. Clarify baseline reporting (full-sample 55.04% vs test-period 61.67%)

Phase 2 (Feature & Model Improvement):
  4. Apply leakage-safe advanced features (already implemented & validated)
  5. Tune classification threshold on validation fold only
  6. Regime-conditioned evaluation (volatility LOW/MEDIUM/HIGH)

Phase 3 (Evaluation):
  7. Re-run walk-forward with improved features and baselines
  8. Compare against original results (no test-set tuning)

Constraints for Part 2:
  - Do not change the target (y_t = Close(t+3) > Close(t))
  - Do not change D1 to H1 or intraday
  - Do not introduce SMC, RL, or deep learning
  - Do not tune on the final test set
  - Do not fabricate results
  - Do not modify original experiment outputs
```

---

## 7. Deliverables Created

| File | Path |
|------|------|
| Project inspection | `D:/FYP/model_improvement/audit/project_inspection.md` |
| Target verification | `D:/FYP/model_improvement/audit/target_verification.md` |
| Baseline discrepancy analysis | `D:/FYP/model_improvement/audit/baseline_discrepancy_analysis.md` |
| Leakage audit | `D:/FYP/model_improvement/audit/leakage_audit.md` |
| Data quality audit | `D:/FYP/model_improvement/audit/data_quality_audit.md` |
| Audit summary | `D:/FYP/model_improvement/audit/audit_summary.md` |

---

## 8. Bottom Line

**The existing pipeline is leakage-safe and the target is correctly implemented.** The low model performance is **not** due to data leakage, target errors, or baseline miscalculation. It reflects the inherent difficulty of predicting 3-day-ahead XAUUSD direction with the current feature set, compounded by a test period that falls in a strong bull market where always-UP achieves 61-63%.

The primary data gap is the missing us10y series for Experiment B. No files were modified during this audit. **Part 2 should not begin until this audit is approved.**
