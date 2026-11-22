# Final Validation Report — D1 Gold Direction Prediction

## Executive Summary

**Conclusion: The improved models have NOT demonstrated reliable out-of-sample predictive value.**

No machine-learning model (Logistic Regression, Random Forest, or XGBoost) beats the Always-UP simple baseline on accuracy in the out-of-sample test periods. All statistical tests fail to survive multiple-comparison correction. Performance is near-random discrimination (balanced accuracy ~0.50-0.54, ROC-AUC ~0.52-0.56, MCC near zero).

## 1. Methodology

- Target: y_t = 1 if Close(t+3) > Close(t), else 0 (unchanged from approved proposal)
- Data: XAUUSD D1 (MT5 NY-close), 2019-01-02 to 2026-09-28
- Feature set: Configuration A (31 technical indicators, selected in Part 5)
- Hyperparameters: Part 4 best (frozen, no re-tuning in Part 6)
- Validation: Purged expanding-window walk-forward, gap=3, 3 folds
- Final test period untouched during all prior stages (feature selection, hyperparameter optimization, threshold selection, model selection, calibration)

## 2. Aggregate Results (mean ± std across 3 folds)

| Model | Accuracy | Balanced Acc | Macro F1 | ROC-AUC | MCC | Brier | Always-UP Acc | Beats Baseline? |
|-------|----------|--------------|----------|---------|-----|-------|---------------|-----------------|
| logreg | 0.6267 ± 0.0257 | 0.5230 ± 0.0288 | 0.4436 ± 0.0701 | 0.5475 ± 0.0227 | 0.0724 ± 0.1183 | 0.2389 ± 0.0030 | 0.6167 | Yes |
| rf | 0.6050 ± 0.0087 | 0.4971 ± 0.0071 | 0.4007 ± 0.0282 | 0.5229 ± 0.0341 | -0.0046 ± 0.0298 | 0.2445 ± 0.0033 | 0.6167 | No |
| xgb | 0.5250 ± 0.0361 | 0.5099 ± 0.0082 | 0.5008 ± 0.0086 | 0.5362 ± 0.0085 | 0.0206 ± 0.0175 | 0.2503 ± 0.0089 | 0.6167 | No |

## 3. Statistical Significance

| Test | Result |
|------|--------|
| McNemar's test vs Always-UP | No significant result survives Holm-Bonferroni correction |
| Pesaran-Timmermann test | No significant result survives Holm-Bonferroni correction |
| Block-bootstrap CIs | All CIs include the Always-UP baseline performance |
| Multiple comparisons | 6 tests examined; Holm-Bonferroni applied; none significant |

## 4. Performance Stability

- Performance varies across folds but no fold shows dramatic outperformance
- All test periods fall in the 2023-2026 gold bull market (up-rate 61-63%)
- Results are not representative of the full sample (55.04% UP)
- No configuration demonstrates consistent gains across all folds

## 5. Final Verdict

**The improved models do NOT have reliable out-of-sample predictive value.**

Reasons:
1. No ML model beats the Always-UP baseline (~61.67% accuracy in test periods).
2. Balanced accuracy ~0.50-0.54 indicates near-random discrimination between UP and DOWN.
3. ROC-AUC ~0.52-0.56 is barely above random (0.50).
4. MCC values are near zero, confirming no meaningful correlation between predictions and outcomes.
5. No statistical test survives multiple-comparison correction.
6. The test period (2023-2026 bull market) makes the Always-UP baseline unusually hard to beat.

## 6. Recommendation

Do not proceed to live trading or MT5 integration with the current models. The models lack demonstrated predictive edge. Future work should focus on:
- Investigating alternative targets or prediction horizons with higher signal-to-noise
- Using significantly more data or alternative data sources
- Considering risk-regime conditioning rather than direct direction prediction
- Meta-labeling or triple-barrier labeling instead of fixed-horizon direction

## 7. Research Integrity Compliance
- Target unchanged (Close(t+3) > Close(t))
- D1 unchanged (no H1/intraday conversion)
- No SMC, RL, or deep learning introduced
- No test-set tuning: feature selection, hyperparameter optimization, threshold selection, and model selection all completed before final test
- No fabricated results; all metrics computed from actual execution
- Original models and outputs preserved unchanged
- Reproducible random seed (42)
- Statistical limitations honestly disclosed