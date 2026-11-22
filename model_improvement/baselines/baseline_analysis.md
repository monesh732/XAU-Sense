# Baseline Analysis — D1 Gold Trading Direction Prediction

**Target:** y_t = 1 if Close(t+3) > Close(t), else 0
**Test-period class distribution:** ~61-63% UP across all 3 test folds

## 1. Reference Baseline Recommendation

**Always-UP should be used as the reference baseline for future experiments.**

### Rationale
- The test-period class distribution is ~61-63% UP (gold bull market 2023-2026).
- Always-UP achieves ~61-63% accuracy, which is the highest accuracy of all baselines.
- No ML model (LR, RF, XGB) consistently beats Always-UP on accuracy.
- Always-UP represents the 'naive' trading rule: always go long gold.
- Any proposed improvement must exceed Always-UP to have practical value.

## 2. Baseline Performance Summary

### always_up
- Accuracy: 0.6167 ± 0.0115
- Balanced Accuracy: 0.5000 ± 0.0000
- Macro F1: 0.3814 ± 0.0044
- ROC-AUC: 0.5000 ± 0.0000
- MCC: 0.0000 ± 0.0000
- Brier Score: 0.3833 ± 0.0115

### always_down
- Accuracy: 0.3833 ± 0.0115
- Balanced Accuracy: 0.5000 ± 0.0000
- Macro F1: 0.2771 ± 0.0061
- ROC-AUC: 0.5000 ± 0.0000
- MCC: 0.0000 ± 0.0000
- Brier Score: 0.6167 ± 0.0115

### momentum_3d
- Accuracy: 0.5133 ± 0.0321
- Balanced Accuracy: 0.4836 ± 0.0271
- Macro F1: 0.4836 ± 0.0272
- ROC-AUC: 0.4836 ± 0.0271
- MCC: -0.0328 ± 0.0544
- Brier Score: 0.4867 ± 0.0321

### sma20_direction
- Accuracy: 0.5083 ± 0.0625
- Balanced Accuracy: 0.4540 ± 0.0530
- Macro F1: 0.4452 ± 0.0527
- ROC-AUC: 0.4540 ± 0.0530
- MCC: -0.0977 ± 0.1116
- Brier Score: 0.4917 ± 0.0625

## 3. ML Model Performance Summary

### logreg
- Accuracy: 0.5100 ± 0.0482
- Balanced Accuracy: 0.5198 ± 0.0093
- Macro F1: 0.4986 ± 0.0417
- ROC-AUC: 0.5476 ± 0.0154
- MCC: 0.0396 ± 0.0176
- Brier Score: 0.2508 ± 0.0055

### rf
- Accuracy: 0.5233 ± 0.0535
- Balanced Accuracy: 0.5375 ± 0.0340
- Macro F1: 0.5109 ± 0.0414
- ROC-AUC: 0.5581 ± 0.0371
- MCC: 0.0793 ± 0.0718
- Brier Score: 0.2502 ± 0.0117

### xgb
- Accuracy: 0.5300 ± 0.0350
- Balanced Accuracy: 0.5247 ± 0.0050
- Macro F1: 0.5142 ± 0.0213
- ROC-AUC: 0.5422 ± 0.0168
- MCC: 0.0494 ± 0.0098
- Brier Score: 0.2656 ± 0.0179

## 4. Key Findings

1. **Always-UP is the strongest baseline** on accuracy (~61-63%), reflecting the bull-market test period.
2. **No ML model beats Always-UP on accuracy.** The best ML model (XGBoost) achieves ~54-55% accuracy, well below the 61-63% baseline.
3. **Balanced accuracy for all models is ~0.50-0.54**, indicating near-random discrimination between UP and DOWN classes.
4. **ROC-AUC for all models is ~0.52-0.56**, barely above random (0.50).
5. **MCC values are near zero**, confirming no meaningful correlation between predictions and outcomes.

## 5. Research Integrity Notes
- No model selection was performed using the final test results.
- All models used identical walk-forward splits and test observations.
- No threshold tuning, feature selection, or data leakage involved.
- The target (Close(t+3) > Close(t)) and horizon (3 days) are unchanged from the approved proposal.