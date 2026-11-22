# Statistical Tests — D1 Gold Direction Prediction

**Target:** y_t = 1 if Close(t+3) > Close(t), else 0 (unchanged)
**Validation:** Purged expanding-window walk-forward, gap=3, 3 folds
**Feature set:** Configuration A (technical indicators only, 31 features)
**Hyperparameters:** Part 4 best (frozen, no re-tuning)

## 1. McNemar's Test vs Always-UP Baseline (per fold)

Null hypothesis: model and Always-UP baseline have the same error rate.

| Model | Fold | McNemar p-value | Significant (p<0.05) |
|-------|------|-----------------|----------------------|
| logreg | 0 | 1.000000 | No |
| logreg | 1 | 0.726562 | No |
| logreg | 2 | 0.359283 | No |
| rf | 0 | 0.500000 | No |
| rf | 1 | 1.000000 | No |
| rf | 2 | 0.167068 | No |
| xgb | 0 | 0.053003 | No |
| xgb | 1 | 0.280610 | No |
| xgb | 2 | 0.014087 | Yes |

## 2. Pesaran-Timmermann Test vs Always-UP Baseline (per fold)

Null hypothesis: forecasts are independent of outcomes.

| Model | Fold | PT p-value | Significant (p<0.05) |
|-------|------|------------|----------------------|
| logreg | 0 | 0.789188 | No |
| logreg | 1 | 0.081608 | No |
| logreg | 2 | 0.006411 | Yes |
| rf | 0 | 0.373972 | No |
| rf | 1 | nan | No |
| rf | 2 | 0.696991 | No |
| xgb | 0 | 0.491814 | No |
| xgb | 1 | 0.306950 | No |
| xgb | 2 | 0.362256 | No |

## 3. Combined Evidence (Fisher's method across folds)

| Model | McNemar Fisher p | PT Fisher p |
|-------|-----------------|-------------|
| logreg | 0.847081 | 0.016165 |
| rf | 0.548310 | 0.611121 |
| xgb | 0.009501 | 0.444546 |

## 4. Holm-Bonferroni Multiple-Testing Correction

Total tests: 6 (3 models × 2 tests = 6 combined p-values)

| Test | Raw p-value | Holm-adjusted | Significant (p<0.05) |
|------|-------------|---------------|----------------------|
| logreg_mcnemar | 0.847081 | 1.000000 | No |
| logreg_pt | 0.016165 | 0.080824 | No |
| rf_mcnemar | 0.548310 | 1.000000 | No |
| rf_pt | 0.611121 | 1.000000 | No |
| xgb_mcnemar | 0.009501 | 0.057008 | No |
| xgb_pt | 0.444546 | 1.000000 | No |

## 5. Interpretation

**No test survives Holm-Bonferroni correction.**

Assumptions and limitations:
- McNemar's test assumes paired predictions on the same test cases (valid here).
- PT test assumes independence of forecasts; financial returns exhibit autocorrelation.
- Fisher's method combines p-values across folds assuming fold independence.
- Small test sets (n=200 per fold) limit statistical power.
- Block-bootstrap CIs assume stationarity within blocks; may be optimistic for financial returns.
- Multiple comparisons: 6 tests examined; Holm-Bonferroni applied conservatively.