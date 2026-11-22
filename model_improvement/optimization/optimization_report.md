# Controlled Model Optimization Report — D1 Gold Direction Prediction

**Target:** y_t = 1 if Close(t+3) > Close(t), else 0 (unchanged)
**Horizon:** 3 trading days
**Validation:** Purged expanding-window walk-forward, gap=3
**Feature set:** G6_combined (74 engineered features from Part 3)
**Random seed:** 42

## 1. Best Parameters per Model (validation-selected)

### LOGREG
- Parameters: `{"C": 0.1, "solver": "lbfgs"}`
- Mean validation balanced accuracy: 0.5006 ± 0.0901
- Configurations tried: 21 across 3 folds

### RF
- Parameters: `{"bootstrap": true, "class_weight": null, "max_depth": 14, "max_features": "log2", "min_samples_leaf": 5, "n_estimators": 200}`
- Mean validation balanced accuracy: 0.5082 ± 0.0643
- Configurations tried: 180 across 3 folds

### XGB
- Parameters: `{"colsample_bytree": 0.7, "learning_rate": 0.01, "max_depth": 6, "min_child_weight": 5, "n_estimators": 300, "reg_alpha": 1.0, "reg_lambda": 1.0, "subsample": 1.0}`
- Mean validation balanced accuracy: 0.5132 ± 0.0442
- Configurations tried: 240 across 3 folds

## 2. Optimized vs Original Model Comparison

| Model | Variant | Feature Set | Accuracy | Balanced Acc | Macro F1 | ROC-AUC | MCC | Brier |
|-------|---------|-------------|----------|--------------|----------|---------|-----|-------|
| logreg | optimized | G6_combined | 0.4867 ± 0.0584 | 0.5325 ± 0.0257 | 0.4735 ± 0.0744 | 0.5111 ± 0.0472 | 0.0681 ± 0.0459 | 0.2888 ± 0.0306 |
| logreg | original | G1_technical | 0.5100 ± 0.0482 | 0.5198 ± 0.0093 | 0.4986 ± 0.0417 | 0.5476 ± 0.0154 | 0.0396 ± 0.0176 | 0.2508 ± 0.0055 |
| rf | optimized | G6_combined | 0.4900 ± 0.1182 | 0.4837 ± 0.0489 | 0.4418 ± 0.0396 | 0.5194 ± 0.0971 | -0.0164 ± 0.1282 | 0.2536 ± 0.0179 |
| rf | original | G1_technical | 0.5283 ± 0.0586 | 0.5466 ± 0.0315 | 0.5161 ± 0.0496 | 0.5613 ± 0.0465 | 0.0987 ± 0.0671 | 0.2502 ± 0.0116 |
| xgb | optimized | G6_combined | 0.4833 ± 0.0777 | 0.4900 ± 0.0169 | 0.4530 ± 0.0435 | 0.5095 ± 0.0354 | -0.0212 ± 0.0385 | 0.3001 ± 0.0243 |
| xgb | original | G1_technical | 0.5250 ± 0.0436 | 0.5223 ± 0.0199 | 0.5103 ± 0.0339 | 0.5399 ± 0.0138 | 0.0442 ± 0.0388 | 0.2623 ± 0.0150 |

## 3. Best Model by Metric (optimized variants)

- **Best Accuracy:** rf (0.4900 ± 0.1182)
- **Best Balanced Accuracy:** logreg (0.5325 ± 0.0257)
- **Best Roc Auc:** rf (0.5194 ± 0.0971)
- **Best F1 Macro:** logreg (0.4735 ± 0.0744)

## 4. Does Optimization Improve Over Original?

- **LOGREG**:
  - Accuracy: 0.5100 -> 0.4867 (-0.0233)
  - Balanced Acc: 0.5198 -> 0.5325 (+0.0127)
  - ROC-AUC: 0.5476 -> 0.5111 (-0.0365)
- **RF**:
  - Accuracy: 0.5283 -> 0.4900 (-0.0383)
  - Balanced Acc: 0.5466 -> 0.4837 (-0.0629)
  - ROC-AUC: 0.5613 -> 0.5194 (-0.0419)
- **XGB**:
  - Accuracy: 0.5250 -> 0.4833 (-0.0417)
  - Balanced Acc: 0.5223 -> 0.4900 (-0.0323)
  - ROC-AUC: 0.5399 -> 0.5095 (-0.0304)

## 5. Research Integrity Notes
- Target unchanged (Close(t+3) > Close(t))
- Hyperparameter selection on validation data only
- No test-set tuning or model selection based on final test results
- All tried configurations recorded in optimization_configurations.csv
- Original models and outputs preserved unchanged
- Reproducible random seed (42)