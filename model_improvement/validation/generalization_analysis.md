# Generalization Analysis — D1 Gold Direction Prediction

**Target:** y_t = 1 if Close(t+3) > Close(t), else 0 (unchanged)
**Horizon:** 3 trading days

## 1. Performance Across Individual Folds

| Model | Fold | Test Period | Accuracy | Balanced Acc | Macro F1 | ROC-AUC | MCC | Always-UP |
|-------|------|-------------|----------|--------------|----------|---------|-----|-----------|
| logreg | 0 | 2023-11-10 to 2024-08-20 | 0.6050 | 0.4959 | 0.3769 | 0.5636 | -0.0567 | 0.6100 |
| logreg | 1 | 2024-08-21 to 2025-05-30 | 0.6200 | 0.5198 | 0.4371 | 0.5215 | 0.0983 | 0.6100 |
| logreg | 2 | 2025-06-02 to 2026-03-10 | 0.6550 | 0.5533 | 0.5167 | 0.5573 | 0.1755 | 0.6300 |
| rf | 0 | 2023-11-10 to 2024-08-20 | 0.6100 | 0.5023 | 0.3906 | 0.4909 | 0.0227 | 0.6100 |
| rf | 1 | 2024-08-21 to 2025-05-30 | 0.6100 | 0.5000 | 0.3789 | 0.5587 | 0.0000 | 0.6100 |
| rf | 2 | 2025-06-02 to 2026-03-10 | 0.5950 | 0.4890 | 0.4326 | 0.5190 | -0.0364 | 0.6300 |
| xgb | 0 | 2023-11-10 to 2024-08-20 | 0.5150 | 0.5007 | 0.4997 | 0.5325 | 0.0014 | 0.6100 |
| xgb | 1 | 2024-08-21 to 2025-05-30 | 0.5650 | 0.5163 | 0.5100 | 0.5459 | 0.0356 | 0.6100 |
| xgb | 2 | 2025-06-02 to 2026-03-10 | 0.4950 | 0.5128 | 0.4929 | 0.5301 | 0.0249 | 0.6300 |

## 2. Performance Across Market Periods

The three test periods fall in the 2023-2026 gold bull market:
- Fold 0: 2023-11-10 to 2024-08-20 (up-rate: ~61%)
- Fold 1: 2024-08-21 to 2025-05-30 (up-rate: ~61%)
- Fold 2: 2025-06-02 to 2026-03-10 (up-rate: ~63%)

This is not representative of the full sample (55.04% UP, 2019-2026),
which includes bear/sideways years (2021: 50.0%, 2022: 49.6%, 2023: 47.9%).
The Always-UP baseline achieves 61-63% in all test folds, making it
difficult for any model to demonstrate genuine predictive value.

## 3. Stability of Gains

| Model | Metric | Fold 0 | Fold 1 | Fold 2 | Std Dev | Consistent? |
|-------|--------|--------|--------|--------|---------|-------------|
| logreg | accuracy | 0.6050 | 0.6200 | 0.6550 | 0.0209 | Yes |
| logreg | balanced_accuracy | 0.4959 | 0.5198 | 0.5533 | 0.0235 | Yes |
| logreg | roc_auc | 0.5636 | 0.5215 | 0.5573 | 0.0185 | Yes |
| rf | accuracy | 0.6100 | 0.6100 | 0.5950 | 0.0071 | Yes |
| rf | balanced_accuracy | 0.5023 | 0.5000 | 0.4890 | 0.0058 | Yes |
| rf | roc_auc | 0.4909 | 0.5587 | 0.5190 | 0.0278 | Yes |
| xgb | accuracy | 0.5150 | 0.5650 | 0.4950 | 0.0294 | Yes |
| xgb | balanced_accuracy | 0.5007 | 0.5163 | 0.5128 | 0.0067 | Yes |
| xgb | roc_auc | 0.5325 | 0.5459 | 0.5301 | 0.0070 | Yes |

## 4. Sensitivity to Validation Window

The validation window (200 samples) is fixed across all folds. Results are not re-tuned per fold (Part 4 hyperparameters are frozen),
so there is no sensitivity to validation-window tuning decisions.
However, the small validation size (n=200) means hyperparameter
selection has high variance, as demonstrated in Part 4 (validation overfitting for RF and XGB).

## 5. Comparison with Simple Baselines

| Model | Best Accuracy | Always-UP Baseline | Beats Baseline? |
|-------|--------------|-------------------|-----------------|
| logreg | 0.6267 | 0.6167 | Yes |
| rf | 0.6050 | 0.6167 | No |
| xgb | 0.5250 | 0.6167 | No |

**No ML model beats the Always-UP baseline on accuracy in any configuration.**