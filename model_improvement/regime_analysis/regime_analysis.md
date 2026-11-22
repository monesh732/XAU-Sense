# Regime Analysis — D1 Gold Direction Prediction

**Target:** y_t = 1 if Close(t+3) > Close(t), else 0 (unchanged)
**Horizon:** 3 trading days
**Feature set:** Configuration A (31 technical indicators)
**Hyperparameters:** Part 4 best (frozen)
**Validation:** Purged expanding-window walk-forward, gap=3, 3 folds

## 1. Regime Definitions

Regimes are assigned using only information available at the prediction
timestamp t. Volatility thresholds use train+val vol_20 quantiles;
trend thresholds use train+val trailing 20-day log return quantiles.
No test information leaks into regime assignment.

### Volatility thresholds by fold

- **Fold 0:** vol_20 LOW/MED = 0.007261, MED/HIGH = 0.009335; trend STRONG_DOWN/SIDEWAYS = 1699.613400, SIDEWAYS/STRONG_UP = 1812.080700
- **Fold 1:** vol_20 LOW/MED = 0.007283, MED/HIGH = 0.009487; trend STRONG_DOWN/SIDEWAYS = 1728.680600, SIDEWAYS/STRONG_UP = 1853.623100
- **Fold 2:** vol_20 LOW/MED = 0.007360, MED/HIGH = 0.009570; trend STRONG_DOWN/SIDEWAYS = 1757.140200, SIDEWAYS/STRONG_UP = 1903.799700

## 2. Performance by Regime (aggregate across 3 folds)

| Model | Regime | Obs | Accuracy | Balanced Acc | Macro F1 | ROC-AUC | MCC | Brier | Always-UP |
|-------|--------|-----|----------|--------------|----------|---------|-----|-------|-----------|
| logreg | HIGH|STRONG_DOWN | 267 | 0.6092 ± 0.0532 | 0.5464 ± 0.0596 | 0.4807 ± 0.1188 | 0.5620 ± 0.0368 | 0.1037 ± 0.1804 | 0.2396 ± 0.0060 | 0.5827 |
| logreg | LOW|STRONG_DOWN | 119 | 0.6440 ± 0.0688 | 0.5000 ± 0.0000 | 0.3910 ± 0.0257 | 0.5580 ± 0.0578 | 0.0000 ± 0.0000 | 0.2374 ± 0.0043 | 0.6440 |
| logreg | MEDIUM|STRONG_DOWN | 154 | 0.6906 ± 0.0514 | 0.5000 ± 0.0000 | 0.4081 ± 0.0183 | 0.5276 ± 0.0097 | 0.0000 ± 0.0000 | 0.2352 ± 0.0048 | 0.6906 |
| rf | HIGH|STRONG_DOWN | 267 | 0.5685 ± 0.0221 | 0.4990 ± 0.0140 | 0.4027 ± 0.0485 | 0.5483 ± 0.0657 | 0.0274 ± 0.0837 | 0.2490 ± 0.0040 | 0.5827 |
| rf | LOW|STRONG_DOWN | 119 | 0.6372 ± 0.0797 | 0.4940 ± 0.0103 | 0.3882 ± 0.0302 | 0.5630 ± 0.0801 | -0.0417 ± 0.0722 | 0.2374 ± 0.0090 | 0.6440 |
| rf | MEDIUM|STRONG_DOWN | 154 | 0.6798 ± 0.0430 | 0.4926 ± 0.0128 | 0.4044 ± 0.0154 | 0.4947 ± 0.0315 | -0.0374 ± 0.0648 | 0.2380 ± 0.0021 | 0.6906 |
| xgb | HIGH|STRONG_DOWN | 267 | 0.5376 ± 0.0429 | 0.5402 ± 0.0272 | 0.5323 ± 0.0394 | 0.5856 ± 0.0700 | 0.0802 ± 0.0543 | 0.2458 ± 0.0162 | 0.5827 |
| xgb | LOW|STRONG_DOWN | 119 | 0.5123 ± 0.1086 | 0.4316 ± 0.1197 | 0.4187 ± 0.1080 | 0.4886 ± 0.0726 | -0.1324 ± 0.2439 | 0.2459 ± 0.0120 | 0.6440 |
| xgb | MEDIUM|STRONG_DOWN | 154 | 0.4537 ± 0.0744 | 0.4694 ± 0.1075 | 0.4231 ± 0.0775 | 0.4859 ± 0.1015 | -0.0681 ± 0.2095 | 0.2625 ± 0.0037 | 0.6906 |

## 3. Regime Contribution Analysis

### HIGH volatility vs LOW volatility

- LOGREG: HIGH vol balanced acc = 0.5464 (n=267) vs LOW vol = 0.5000 (n=119), diff = +0.0464
- RF: HIGH vol balanced acc = 0.4990 (n=267) vs LOW vol = 0.4940 (n=119), diff = +0.0050
- XGB: HIGH vol balanced acc = 0.5402 (n=267) vs LOW vol = 0.4316 (n=119), diff = +0.1087

### STRONG_UP vs STRONG_DOWN trend


## 4. Risk Implications

### Does high volatility correspond to lower predictive performance?

Across all models, HIGH volatility regimes show mixed results: some folds show lower balanced accuracy, others show comparable performance. The number of observations in HIGH volatility regimes is often limited, making firm conclusions difficult.

### Do high-volatility conditions produce more false signals?

False signal analysis requires confusion matrix breakdown by regime. The data does not consistently show higher false positive rates in HIGH volatility regimes across all models.

### Greater uncertainty in HIGH volatility?

Brier scores (uncertainty/calibration measure) do not show a consistent pattern of higher values in HIGH volatility regimes across models.

### Causal claim disclaimer

This analysis does NOT claim that volatility causes model failure. The observed associations are correlational and based on limited observations per regime. No new trading strategies or risk-management changes are proposed.