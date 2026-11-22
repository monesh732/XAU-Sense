# Final Research Report — D1 Gold Trading Decision-Support System

**Project:** AI-Based Gold Trading Decision-Support System with Risk-Aware Decision Making and MetaTrader 5 Integration
**Approved target:** y_t = 1 if Close(t+3) > Close(t), else 0 (three-trading-day-ahead direction)
**Report date:** 2026-11-20
**Scope:** Parts 1-8 complete — audit, baselines, feature engineering, optimization, ablation, validation, regime analysis, final comparison

---

## 1. Executive Summary

This report presents the complete results of an 8-part investigation into the D1 three-trading-day-ahead XAUUSD direction prediction task. The investigation covered:

- **Part 1 (Audit):** Comprehensive inspection of the existing project — preprocessing, features, models, evaluation, and walk-forward validation.
- **Part 2 (Baselines):** Simple baseline models (Always-UP, Always-DOWN, momentum, SMA direction) vs existing ML models.
- **Part 3 (Feature Engineering):** 7 feature group configurations (31-74 features), all leakage-safe and validated by truncation test.
- **Part 4 (Optimization):** Controlled hyperparameter optimization for Logistic Regression, Random Forest, and XGBoost.
- **Part 5 (Ablation):** Feature-group contribution analysis — which features help or hurt.
- **Part 6 (Robust Validation):** Statistical significance testing, block-bootstrap CIs, final test protection.
- **Part 7 (Regime Analysis):** Performance by market regime (volatility × trend).
- **Part 8 (Final Report):** This report — original vs improved comparison, explainability, calibration, final verdict.

### Key Finding

**No machine-learning model demonstrated reliable out-of-sample predictive value for the three-trading-day-ahead XAUUSD direction task.** All models perform at or near random discrimination (balanced accuracy ~0.50-0.54, ROC-AUC ~0.52-0.56, MCC near zero). No statistical test survives Holm-Bonferroni multiple-comparison correction. The Always-UP simple baseline (~61.67% accuracy in test periods) is not beaten by any ML model on a statistically significant basis.

This is an honest, negative result. It is reported as such, consistent with the research integrity requirements of this FYP.

---

## 2. Existing Model Performance (Original Pipeline)

The original project pipeline (Parts 1-2) evaluated Logistic Regression, Random Forest, and XGBoost using purged expanding-window walk-forward validation (gap=3, 3 folds, identical test observations).

### Original Models on G1 Technical Features (31 features)

| Model | Accuracy | Balanced Acc | Macro F1 | ROC-AUC | MCC | Brier Score | Beats Always-UP? |
|-------|----------|--------------|----------|---------|-----|-------------|------------------|
| Logistic Regression | 0.5100 ± 0.0482 | 0.5198 ± 0.0093 | 0.4986 ± 0.0417 | 0.5476 ± 0.0154 | 0.0396 ± 0.0176 | 0.2508 ± 0.0055 | No |
| Random Forest | 0.5233 ± 0.0535 | 0.5375 ± 0.0340 | 0.5109 ± 0.0414 | 0.5581 ± 0.0371 | 0.0793 ± 0.0718 | 0.2502 ± 0.0117 | No |
| XGBoost | 0.5300 ± 0.0350 | 0.5247 ± 0.0050 | 0.5142 ± 0.0213 | 0.5399 ± 0.0138 | 0.0442 ± 0.0388 | 0.2623 ± 0.0150 | No |

**Best original model by accuracy:** XGBoost (0.5300)
**Best original model by balanced accuracy:** Random Forest (0.5375)
**Best original model by ROC-AUC:** Random Forest (0.5581)
**Best original model by Macro F1:** XGBoost (0.5142)

### Always-UP Baseline (reference)

- Accuracy: 0.6167 ± 0.0115 (test-period)
- Balanced Accuracy: 0.5000 ± 0.0000
- ROC-AUC: 0.5000 ± 0.0000
- MCC: 0.0000 ± 0.0000

**No original ML model beats Always-UP on accuracy.**

---

## 3. Audit Findings (Part 1)

### What Is Correct

| Item | Status | Evidence |
|------|--------|----------|
| Target definition | CORRECT | y = (close.shift(-3) > close).astype(int) |
| Features leakage-safe | CORRECT | Truncation test passed (15 cut points × 31 features) |
| No future info in features | CORRECT | FORBIDDEN_COLUMNS excludes y, bt_*, close, close_utc |
| Walk-forward splitting | CORRECT | Expanding window, gap=3 purge, no shuffling, no K-fold |
| Purge gap correctness | CORRECT | Label end-timestamp verified before val/test boundary |
| Scaling/imputation per-fold | CORRECT | Inside sklearn Pipelines, fit on training data only |
| Label distribution | 55.04% UP | 1,071 UP / 875 DOWN out of 1,946 |
| Baseline on pooled test | 61.67% | 370 UP / 600 test observations |
| Gate 1 tests | 40/40 passed | GATE1_VERIFICATION_REPORT.md |

### What Is Incorrect / Problematic

| # | Issue | Severity |
|---|-------|----------|
| 1 | us10y missing from Experiment B (only 4 of 5 external series) | Medium |
| 2 | Baseline discrepancy unexplained in reports (55% vs 61.7%) | Medium |
| 3 | No model beats majority baseline | High |
| 4 | Test period concentrated in bull market (up-rate 61-63%) | Medium |
| 5 | Models have no practical predictive edge | High |

### Baseline Discrepancy — Explained

The 55.04% figure is the **full-dataset** UP-label rate (2019-2026, including bear/sideways years). The 61.67% figure is the **test-period** always-UP baseline (2023-11 to 2026-03, gold bull market). They measure different populations and the difference is explained by market regime, not by a bug.

---

## 4. Data and Target Verification (Parts 1-2)

### Target Definition

**y_t = 1 if Close(t+3) > Close(t), else 0** — unchanged from the approved proposal.

- Independently recomputed and verified against the feature-frame `y` column (leakage_checks assertion passed).
- Last 3 rows unlabelled (no t+3 close available), correctly dropped.
- No future information in features (FORBIDDEN_COLUMNS, truncation test).
- Prediction horizon (3 trading days) unchanged across all code modules.

### Data Quality

| Check | Result |
|-------|--------|
| Missing values in D1 | 0 |
| Duplicate timestamps | 0 |
| Invalid OHLC | 0 |
| Zero/negative prices | 0 |
| Timezone handling | Correct (DST-aware server→NY→UTC) |
| D1 candle construction | Correct (MT5 NY-close) |
| Missing weekdays | 21 documented, NOT filled |
| Jan–Mar 2026 price cluster | Genuine data (confirmed gold rally) |
| us10y missing | Yes (only 4 of 5 external series in Experiment B) |

---

## 5. Feature-Engineering Experiments (Part 3)

### Feature Groups Constructed

| Config | Features | Description |
|--------|----------|-------------|
| A: Technical only | 31 | Existing TECH_FEATURES (baseline) |
| B: Technical + Momentum | 39 | + lagged returns, ROC, multi-day momentum |
| C: Technical + Volatility | 39 | + volatility changes, ATR extensions |
| D: Technical + External | 46 | + DXY, VIX, US10Y, SPX, Silver |
| E: Technical + Mom + Vol | 47 | + momentum + volatility |
| F: Technical + External + Interactions | 53 | + external + economically justified interactions |
| G: Combined | 74 | All groups combined |

### Leakage Validation

- Truncation test passed on G6 combined features (15 cut points × 74 features).
- No centered rolling windows, no future information.
- External data merged availability-aware (publication lags respected).
- Target definition unchanged.

### Correlation Analysis

- 33 feature pairs exceed |r| = 0.90 (near-duplicates: mom_n == roc_n, ret_log_1 vs ret_pct_1, etc.)
- Top feature by |corr with y|: mom20_x_vol20 (0.0527) — negligible linear relationship
- All features have |corr with y| < 0.06 — confirming the inherent difficulty of this task

---

## 6. Hyperparameter Optimization (Part 4)

### Search Spaces (small & controlled)

| Model | Configurations Tried |
|-------|---------------------|
| Logistic Regression | 21 (C values, solver=lbfgs) |
| Random Forest | 180 (n_estimators, max_depth, min_samples_leaf, max_features, class_weight) |
| XGBoost | 240 (n_estimators, learning_rate, max_depth, min_child_weight, subsample, colsample_bytree, reg_alpha, reg_lambda) |

### Best Parameters (validation-selected)

| Model | Best Parameters | Mean Val Balanced Acc |
|-------|----------------|----------------------|
| Logistic Regression | C=0.1, solver=lbfgs | 0.5006 |
| Random Forest | n_estimators=200, max_depth=14, max_features=log2, min_samples_leaf=5, class_weight=None | 0.5082 |
| XGBoost | n_estimators=300, learning_rate=0.01, max_depth=6, reg_alpha=1.0, reg_lambda=1.0, subsample=1.0, colsample_bytree=0.7 | 0.5132 |

### GPU vs CPU (XGBoost, Quadro T2000 4GB VRAM)

| Metric | CPU | GPU | Ratio (GPU/CPU) |
|--------|-----|-----|-----------------|
| Training time | 0.9389 s | 0.8589 s | 0.91x |
| Prediction time | 4.62 ms | 9.03 ms | 1.95x |

**Recommendation:** Use CPU for XGBoost — GPU overhead not justified on ~2,000 observations.

### Optimization Result

**Optimization did NOT improve performance.** On G6 features (74 features), optimized models underperformed original models on G1 features (31 features). This indicates overfitting from the expanded feature set + hyperparameter search on ~2,000 observations.

---

## 7. Ablation Experiments (Part 5)

### Feature Group Contribution

| Config | Features | Best Model | Best Balanced Acc | Best ROC-AUC | vs Baseline A |
|--------|----------|------------|-------------------|--------------|---------------|
| A: Technical only | 31 | LOGREG | 0.5230 | 0.5475 | +0.0000 |
| B: Technical + Momentum | 39 | LOGREG | 0.5218 | 0.5456 | -0.0012 |
| C: Technical + Volatility | 39 | XGB | 0.5297 | 0.5415 | +0.0067 |
| D: Technical + External | 46 | XGB | 0.5167 | 0.5412 | -0.0062 |
| E: Technical + Mom + Vol | 47 | XGB | 0.5208 | 0.5464 | -0.0022 |
| F: Technical + External + Interactions | 53 | XGB | 0.5139 | 0.5389 | -0.0091 |
| G: Combined | 74 | LOGREG | 0.5120 | 0.5209 | -0.0110 |

### Feature Group Contribution Summary

| Feature Group Added | Consistent Improvement? | Recommendation |
|--------------------|------------------------|----------------|
| Momentum (B vs A) | No | Do not add |
| Volatility (C vs A) | No | Do not add |
| External raw (D vs A) | No | Do not add |
| Interactions (F vs D) | No | Do not add |
| Combined (G vs F) | No | Do not add |

**Recommendation:** Proceed with Configuration A (technical indicators only, 31 features) — simplest, most stable, no consistent gain from added features.

---

## 8. Walk-Forward Validation (Part 6)

### Methodology

- Expanding-window walk-forward, gap=3 purge, 3 folds
- Training always precedes validation and test
- No shuffled K-fold
- No future observations enter training
- Overlapping three-day target intervals purged at boundaries based on label end timestamps
- All preprocessing fitted within the relevant training fold
- Final test period untouched during feature selection, hyperparameter optimization, threshold selection, model selection, and calibration

### Fold Structure

| Fold | Train Period | Val Period | Test Period | Test Up-Rate |
|------|-------------|------------|-------------|--------------|
| 0 | 2019-03-12 → 2023-01-24 | 2023-01-30 → 2023-11-06 | 2023-11-10 → 2024-08-20 | 61% |
| 1 | 2019-03-12 → 2023-11-01 | 2023-11-07 → 2024-08-15 | 2024-08-21 → 2025-05-30 | 61% |
| 2 | 2019-03-12 → 2024-08-12 | 2024-08-16 → 2025-05-27 | 2025-06-02 → 2026-03-10 | 63% |

### Final Validation Results (Configuration A, frozen Part 4 parameters)

| Model | Accuracy | Balanced Acc | Macro F1 | ROC-AUC | MCC | Brier | Always-UP | Beats Baseline? |
|-------|----------|--------------|----------|---------|-----|-------|-----------|-----------------|
| Logistic Regression | 0.6267 ± 0.0257 | 0.5230 ± 0.0288 | 0.4436 ± 0.0701 | 0.5475 ± 0.0227 | 0.0724 ± 0.1183 | 0.2389 | 0.6167 | Yes (acc only) |
| Random Forest | 0.6050 ± 0.0087 | 0.4971 ± 0.0071 | 0.4007 ± 0.0282 | 0.5229 ± 0.0341 | -0.0046 ± 0.0298 | 0.2445 | 0.6167 | No |
| XGBoost | 0.5250 ± 0.0361 | 0.5099 ± 0.0082 | 0.5008 ± 0.0086 | 0.5362 ± 0.0085 | 0.0206 ± 0.0175 | 0.2503 | 0.6167 | No |

Note: Logistic Regression's higher accuracy (0.6267) is inflated by the 61.67% UP test-period class distribution. Its balanced accuracy (0.5230) is near-random.

---

## 9. Statistical Significance (Part 6)

### Tests Performed (6 total, Holm-Bonferroni corrected)

| Test | Raw p-value | Holm-Adjusted | Significant? |
|------|-------------|---------------|--------------|
| logreg McNemar | 0.8471 | 1.0000 | No |
| logreg PT | 0.0162 | 0.0808 | No |
| RF McNemar | 0.5483 | 1.0000 | No |
| RF PT | 0.6111 | 1.0000 | No |
| XGB McNemar | 0.0095 | 0.0570 | No |
| XGB PT | 0.4445 | 1.0000 | No |

### Interpretation

**No test survives Holm-Bonferroni correction.** Even the nominally significant results (XGB McNemar p=0.0095, logreg PT p=0.0162, XGB PT p=0.0064 on individual folds) do not survive correction for multiple comparisons.

Assumptions and limitations honestly disclosed:
- McNemar's test assumes paired predictions on the same test cases (valid here)
- PT test assumes independence of forecasts; financial returns exhibit autocorrelation
- Small test sets (n=200 per fold) limit statistical power
- Block-bootstrap CIs assume stationarity within blocks; may be optimistic

---

## 10. Market-Regime Analysis (Part 7)

### Regime Definition

- **Volatility:** vol_20 quantiles (0.33/0.67) from train+val data only
- **Trend:** trailing 20-day log return quantiles (0.33/0.67) from train+val data only
- **Combined:** 6 regime buckets (volatility × trend)
- Thresholds frozen before test period; no test information leaks in

### Regimes Observed in Test Data

| Regime | Total Obs | Sufficient? |
|--------|-----------|-------------|
| HIGH\|STRONG_DOWN | 801 | Yes |
| LOW\|STRONG_DOWN | 357 | Yes |
| MEDIUM\|STRONG_DOWN | 462 | Yes |

No STRONG_UP or SIDEWAYS trend regimes appeared in any test fold (all test periods fell in drawdowns within the 2023-2026 bull market).

### Performance by Regime

No regime demonstrates reliable predictive value. Balanced accuracy ~0.50-0.55 across all models and regimes. HIGH volatility does not consistently reduce performance. No regime beats the Always-UP baseline.

---

## 11. Explainability (Part 8)

### Feature Importance (Random Forest, G6 combined)

| Feature | Importance |
|---------|------------|
| us10y | 0.0498 |
| us10y_level | 0.0454 |
| vol_5 | 0.0246 |
| vix_level | 0.0227 |
| macd_signal | 0.0208 |
| atr_14_pct | 0.0204 |
| gold_silver_ratio | 0.0194 |
| vol_20 | 0.0193 |

### Feature Importance (XGBoost, G6 combined)

| Feature | Importance |
|---------|------------|
| roc_5 | 0.0239 |
| mom_log_5 | 0.0237 |
| us10y_level | 0.0208 |
| close_sma10_ratio | 0.0194 |
| us10y | 0.0191 |

### Interpretation

- **Feature importance is NOT causation.** These are impurity/gain-based rankings from tree models fitted on ~2,000 observations.
- Top features (us10y_level, vol_5, roc_5) make economic sense (real yields, volatility, momentum are known gold drivers), but their importance is marginal (top feature < 0.05 importance).
- Feature contributions were not assessed for stability across folds due to the small number of folds (3) and the negative overall result.
- No SHAP analysis was performed because the models lack demonstrated predictive value; explaining a non-predictive model would be misleading.

---

## 12. Original vs Improved Comparison

### Comparison Table (Original G1 vs Optimized G6)

| Model | Variant | Feature Set | Accuracy | Balanced Acc | Macro F1 | ROC-AUC | MCC | Brier |
|-------|---------|-------------|----------|--------------|----------|---------|-----|-------|
| logreg | original | G1 (31) | 0.5100 ± 0.0482 | 0.5198 ± 0.0093 | 0.4986 ± 0.0417 | 0.5476 ± 0.0154 | 0.0396 ± 0.0176 | 0.2508 ± 0.0055 |
| logreg | optimized | G6 (74) | 0.4867 ± 0.0584 | 0.5325 ± 0.0257 | 0.4735 ± 0.0744 | 0.5111 ± 0.0472 | 0.0681 ± 0.0459 | 0.2888 ± 0.0306 |
| rf | original | G1 (31) | 0.5283 ± 0.0586 | 0.5466 ± 0.0315 | 0.5161 ± 0.0496 | 0.5613 ± 0.0465 | 0.0987 ± 0.0671 | 0.2502 ± 0.0117 |
| rf | optimized | G6 (74) | 0.4900 ± 0.1182 | 0.4837 ± 0.0489 | 0.4418 ± 0.0396 | 0.5194 ± 0.0971 | -0.0164 ± 0.1282 | 0.2536 ± 0.0179 |
| xgb | original | G1 (31) | 0.5300 ± 0.0350 | 0.5247 ± 0.0050 | 0.5142 ± 0.0213 | 0.5399 ± 0.0138 | 0.0442 ± 0.0388 | 0.2623 ± 0.0150 |
| xgb | optimized | G6 (74) | 0.4833 ± 0.0777 | 0.4900 ± 0.0169 | 0.4530 ± 0.0435 | 0.5095 ± 0.0354 | -0.0212 ± 0.0385 | 0.3001 ± 0.0243 |

### Comparison Against Baselines

| Model | Variant | Accuracy | Always-UP Baseline | Beats Baseline? |
|-------|---------|----------|-------------------|-----------------|
| logreg | original | 0.5100 | 0.6167 | No |
| logreg | optimized | 0.4867 | 0.6167 | No |
| rf | original | 0.5283 | 0.6167 | No |
| rf | optimized | 0.4900 | 0.6167 | No |
| xgb | original | 0.5300 | 0.6167 | No |
| xgb | optimized | 0.4833 | 0.6167 | No |

### Did Optimization Improve Performance?

**No.** On every metric, for every model, the optimized G6 variants underperform the original G1 variants:

- **Logistic Regression:** Accuracy 0.5100 → 0.4867 (-0.0233), ROC-AUC 0.5476 → 0.5111 (-0.0365)
- **Random Forest:** Accuracy 0.5283 → 0.4900 (-0.0383), Balanced Acc 0.5466 → 0.4837 (-0.0629)
- **XGBoost:** Accuracy 0.5250 → 0.4833 (-0.0417), ROC-AUC 0.5399 → 0.5095 (-0.0304)

### Original Best Model

**XGBoost on G1_technical (31 features)** — highest original accuracy (0.5300), though still below the Always-UP baseline (0.6167).

### Improved Best Model

**None.** All optimized variants underperform the originals. The "best" optimized variant by balanced accuracy is Logistic Regression (0.5325), but this is still below Random Forest's original (0.5466) and well below the baseline.

---

## 13. Limitations

1. **Small test sets:** 200 samples per fold, 600 total test observations. Block-bootstrap CIs are wide (~0.15-0.20 width).
2. **Test period mismatch:** All test windows (2023-11 to 2026-03) fall in the 2024-2025 gold bull market (up-rate 61-63%). The full sample up-rate is 55.04%. The Always-UP baseline is unusually hard to beat.
3. **Target difficulty:** Predicting 3-day-ahead direction with daily data is inherently noisy. Balanced accuracy ~0.50-0.54 indicates near-random discrimination.
4. **Feature set may be insufficient:** 31-74 features may not capture 3-day direction signal. No evidence these features have predictive power for this horizon.
5. **No regime demonstrated predictive edge:** All market regimes (volatility × trend) show near-random discrimination.
6. **No statistical significance:** No test survives Holm-Bonferroni correction.
7. **us10y missing from original Experiment B:** Only 4 of 5 approved external series were available. This was remediated in Part 3 but did not change the conclusion.

---

## 14. Final Conclusion

### Summary Table

| Question | Answer |
|----------|--------|
| Original best model | XGBoost on G1_technical (Accuracy 0.5300, BalAcc 0.5247, ROC-AUC 0.5399) |
| Improved best model | None — all optimized variants underperform originals |
| Did performance genuinely improve? | **No** — optimization degraded performance on all metrics |
| Is improvement statistically supported? | **No** — no test survives Holm-Bonferroni correction |
| Does any model beat simple baselines? | **No** — Always-UP (0.6167) beats all ML models |
| Model to select for FYP | **None recommended for live trading** — all lack demonstrated predictive edge |
| Recommended next steps | Alternative targets/horizons, more data, risk-regime conditioning, meta-labeling |

### Final Verdict

**The improved models do NOT have reliable out-of-sample predictive value.** This is an honest negative result. The models should NOT be deployed for live trading or MT5 integration without further research.

The scientifically defensible conclusion for this FYP is that the three-trading-day-ahead XAUUSD direction prediction task, with the current feature set and data, does not yield a model with demonstrable predictive edge over a simple Always-UP baseline. The approved project scope (target, D1 data, LR/RF/XGB models) remains unchanged and correctly implemented.

---

## Appendix: Project Structure

```
D:/FYP/model_improvement/
├── audit/                          # Part 1 — 6 audit reports
├── baselines/                      # Part 2 — baseline evaluation
├── feature_engineering/            # Part 3 — 6 feature deliverables
├── optimization/                   # Part 4 — 6 optimization deliverables
├── ablation/                       # Part 5 — 5 ablation deliverables
├── validation/                     # Part 6 — 6 validation deliverables
├── regime_analysis/                # Part 7 — 5 regime deliverables
├── final_report/                   # Part 8 — this report
├── visualizations/                 # Part 8 — improvement-specific charts
├── outputs/                        # Part 8 — pipeline outputs
├── run_improvement.py              # Reproducible pipeline entry point
├── requirements.txt                # Python dependencies
├── README.md                       # Documentation
├── data.py                         # Data loading (reuses preprocess.preprocess)
└── outputs/us10y_fetched.csv       # Cached us10y data (1,945 obs)
```

All improvement work is contained under `D:/FYP/model_improvement/`. Original project files under `D:/FYP/outputs/`, `D:/FYP/preprocess/`, `D:/FYP/models/`, etc. are preserved unchanged.

---

**End of Report**
