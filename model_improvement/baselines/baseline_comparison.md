# Baseline Model Comparison — D1 Gold Trading Direction Prediction

**Target:** y_t = 1 if Close(t+3) > Close(t), else 0 (three-trading-day horizon)
**Data:** XAUUSD D1 (Experiment A, technical features only)
**Walk-forward:** 3 folds, expanding window, gap=3 purge, train+val -> test
**Test periods:** Fold 0: 2023-11-10 to 2024-08-20; Fold 1: 2024-08-21 to 2025-05-30; Fold 2: 2025-06-02 to 2026-03-10

## 1. Aggregate Results (mean ± std across 3 folds)

| Model | Type | Accuracy | Balanced Acc | Precision | Recall | Macro F1 | ROC-AUC | MCC | Brier Score |
|-------|------|----------|--------------|-----------|--------|----------|---------|-----|-------------|
| always_up | Baseline | 0.6167 ± 0.0115 | 0.5000 ± 0.0000 | 0.6167 ± 0.0115 | 1.0000 ± 0.0000 | 0.3814 ± 0.0044 | 0.5000 ± 0.0000 | 0.0000 ± 0.0000 | 0.3833 ± 0.0115 |
| always_down | Baseline | 0.3833 ± 0.0115 | 0.5000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.2771 ± 0.0061 | 0.5000 ± 0.0000 | 0.0000 ± 0.0000 | 0.6167 ± 0.0115 |
| momentum_3d | Baseline | 0.5133 ± 0.0321 | 0.4836 ± 0.0271 | 0.6038 ± 0.0321 | 0.6104 ± 0.0360 | 0.4836 ± 0.0272 | 0.4836 ± 0.0271 | -0.0328 ± 0.0544 | 0.4867 ± 0.0321 |
| sma20_direction | Baseline | 0.5083 ± 0.0625 | 0.4540 ± 0.0530 | 0.5852 ± 0.0467 | 0.6857 ± 0.0743 | 0.4452 ± 0.0527 | 0.4540 ± 0.0530 | -0.0977 ± 0.1116 | 0.4917 ± 0.0625 |
| logreg | ML | 0.5100 ± 0.0482 | 0.5198 ± 0.0093 | 0.6363 ± 0.0121 | 0.4886 ± 0.1693 | 0.4986 ± 0.0417 | 0.5476 ± 0.0154 | 0.0396 ± 0.0176 | 0.2508 ± 0.0055 |
| rf | ML | 0.5233 ± 0.0535 | 0.5375 ± 0.0340 | 0.6642 ± 0.0620 | 0.4885 ± 0.1894 | 0.5109 ± 0.0414 | 0.5581 ± 0.0371 | 0.0793 ± 0.0718 | 0.2502 ± 0.0117 |
| xgb | ML | 0.5300 ± 0.0350 | 0.5247 ± 0.0050 | 0.6388 ± 0.0134 | 0.5557 ± 0.1348 | 0.5142 ± 0.0213 | 0.5422 ± 0.0168 | 0.0494 ± 0.0098 | 0.2656 ± 0.0179 |

## 2. Best Model by Metric

- **Best Accuracy:** always_up (0.6167)
- **Best Balanced Accuracy:** rf (0.5375)
- **Best Roc Auc:** rf (0.5581)
- **Best F1 Macro:** xgb (0.5142)

## 3. Does Any ML Model Beat the Simple Baselines?

- Best ML model by accuracy: xgb (0.5300)
- Best baseline by accuracy: always_up (0.6167)
- ML beats baseline on accuracy: False
- Best ML model by balanced accuracy: rf (0.5375)
- Best baseline by balanced accuracy: always_up (0.5000)
- ML beats baseline on balanced accuracy: True

## 4. Per-Fold Details

See `fold_level_metrics.csv` for per-fold metrics and `confusion_matrices/` for per-fold confusion matrices.