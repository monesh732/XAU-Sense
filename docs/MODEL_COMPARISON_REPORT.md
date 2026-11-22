# Model Comparison Report — AI Gold Trading FYP

**Project:** AI Gold Trading FYP | **Gate:** 2
**Status:** VERIFIED

## Summary

All six required model configurations (3 models × 2 experiments) trained and evaluated via purged expanding-window walk-forward. Validation-based model selection (Random Forest in both experiments). **No model beats the majority baseline (~60.1% up-rate).** External indicators add no consistent value.

## Model Configurations Evaluated

| # | Experiment | Model | Features |
|---|------------|-------|----------|
| 1 | A (technical) | Logistic Regression | 31 technical |
| 2 | A (technical) | Random Forest | 31 technical |
| 3 | A (technical) | XGBoost | 31 technical |
| 4 | B (+external) | Logistic Regression | 31 tech + 14 external |
| 5 | B (+external) | Random Forest | 31 tech + 14 external |
| 6 | B (+external) | XGBoost | 31 tech + 14 external |

## Model Specifications

### Logistic Regression
- Pipeline: SimpleImputer(median) + StandardScaler + LogisticRegression
- C=0.1, class_weight=balanced, solver=lbfgs, max_iter=2000, random_state=42
- Calibrated: CalibratedClassifierCV (isotonic, cv=3)

### Random Forest
- Pipeline: SimpleImputer(median) + RandomForestClassifier
- n_estimators=400, max_depth=8, min_samples_leaf=10, max_features=sqrt
- class_weight=balanced, random_state=42, n_jobs=-1
- Calibrated: CalibratedClassifierCV (isotonic, cv=3)

### XGBoost
- Pipeline: SimpleImputer(median) + XGBClassifier
- n_estimators=400, max_depth=4, learning_rate=0.03, subsample=0.8
- colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0
- eval_metric=logloss, random_state=42, n_jobs=-1, tree_method=hist
- NOT calibrated (native probability estimates)

## Results (OOS Test Folds, 582 samples, up-rate 60.1%)

| Experiment | Model | Accuracy | Bal. Acc. | ROC-AUC | F1 | Precision | Recall | Log Loss | Brier |
|------------|-------|----------|-----------|---------|-----|-----------|--------|----------|-------|
| A | Logistic Regression | 0.6065 | 0.5086 | 0.5231 | 0.7519 | 0.6056 | 0.9914 | 0.6784 | 0.2427 |
| A | Random Forest | 0.6048 | 0.5058 | 0.5151 | 0.7516 | 0.6042 | 0.9943 | 0.6775 | 0.2422 |
| A | XGBoost | 0.5395 | 0.5205 | 0.5366 | 0.6160 | 0.6178 | 0.6143 | 0.7220 | 0.2609 |
| B | Logistic Regression | 0.5533 | 0.4905 | 0.4941 | 0.6829 | 0.5957 | 0.8000 | 0.7069 | 0.2564 |
| B | Random Forest | 0.5997 | 0.4986 | 0.5100 | 0.7497 | 0.6007 | 0.9971 | 0.6790 | 0.2429 |
| B | XGBoost | 0.5206 | 0.5121 | 0.4969 | 0.5817 | 0.6120 | 0.5543 | 0.7444 | 0.2723 |

## Baseline Comparison

**Majority-class baseline (always-UP): 60.1% accuracy** (matches the 60.1% up-rate in test periods).

| Metric | Baseline | Best Model (RF, Exp A) | Difference |
|--------|----------|------------------------|------------|
| Accuracy | 60.1% | 60.5% | +0.4 pp |
| Balanced Accuracy | ~50% | 50.6% | +0.6 pp |
| ROC-AUC | 0.50 | 0.5151 | +0.015 |
| F1 | ~60% | 75.2% | +15 pp* |

\*F1 is inflated because the model almost always predicts UP (recall 99.4%, precision 60.4%) — not evidence of skill.

## Validation-Based Selection

Selection metric: validation ROC-AUC (mean across folds).

**Experiment A:** RF (0.5074) > XGB (0.4962) > LR (0.4612) → RF selected
**Experiment B:** RF (0.5125) > XGB (0.5065) > LR (0.4747) → RF selected

Selection made on validation data only; test results not examined before selection.

## External Indicator Impact

| Model | Metric | Exp A | Exp B | Change |
|-------|--------|-------|-------|--------|
| LR | Accuracy | 0.6065 | 0.5533 | -0.0532 |
| LR | ROC-AUC | 0.5231 | 0.4941 | -0.0290 |
| RF | Accuracy | 0.6048 | 0.5997 | -0.0051 |
| RF | ROC-AUC | 0.5151 | 0.5100 | -0.0051 |
| XGB | Accuracy | 0.5395 | 0.5206 | -0.0189 |
| XGB | ROC-AUC | 0.5366 | 0.4969 | -0.0397 |

**Finding:** External indicators (DXY, VIX, US10Y, S&P 500, Silver) reduce or have no effect on performance across all metrics and models. No consistent incremental value.

## Fresh Holdout (2026-01-02 → 2026-09-23, 188 samples, untouched by training)

| Experiment | Model | Accuracy | Bal. Acc. | ROC-AUC | F1 |
|------------|-------|----------|-----------|---------|-----|
| A | Logistic Regression | 0.463 | 0.462 | 0.458 | 0.423 |
| A | Random Forest | 0.447 | 0.448 | 0.446 | 0.495 |
| A | XGBoost | 0.452 | 0.454 | 0.429 | 0.521 |
| B | Logistic Regression | 0.500 | 0.497 | 0.449 | 0.329 |
| B | Random Forest | 0.452 | 0.454 | 0.429 | 0.516 |
| B | XGBoost | 0.420 | 0.422 | 0.391 | 0.516 |

**Finding:** All models perform at or below chance on fresh holdout data. Confirms no predictive edge.

## Training & Inference Time

Not explicitly measured per model, but all 6 configs trained within ~5 minutes total on CPU. Inference is near-instant (<1 second per prediction).

## Interpretability

- Random Forest: feature_importances_ available (top: atr_14_pct, mom_20, vol_5, vol_20)
- SHAP analysis: `out/shap/` — global importance, summary beeswarm, mean abs bar, waterfall plots
- Logistic Regression: coefficients available (extraction attempted; artifact format mismatch — see note)
- XGBoost: feature_importances_ available

## Conclusion

No model establishes a reliable predictive edge. Balanced accuracy ≈ 50%, ROC-AUC ≈ 0.50-0.54 on both OOS test folds and fresh holdout. Random Forest is the best-performing model by validation ROC-AUC but the difference is negligible. External indicators provide no consistent value.

**Model Comparison: VERIFIED** (all 6 configs trained, evaluated, documented honestly)
