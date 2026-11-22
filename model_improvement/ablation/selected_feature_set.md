# Selected Feature Set — D1 Gold Direction Prediction

**Target:** y_t = 1 if Close(t+3) > Close(t), else 0 (unchanged)
**Validation:** Purged expanding-window walk-forward, gap=3, 3 folds

## 1. Recommendation

**Proceed with Configuration A (technical indicators only, 31 features) for the next phase.**

### Rationale

1. **Simplicity and generalizability:** The original 31 technical indicators achieve the most stable out-of-sample performance across all three models.
2. **No consistent improvement from added features:** Momentum, volatility, external-market, and interaction features do not consistently improve balanced accuracy or ROC-AUC across models and folds.
3. **Overfitting risk:** Larger feature sets (E, F, G with 47-74 features) on ~2,000 observations increase overfitting risk without commensurate out-of-sample gains.
4. **Baseline comparison:** No feature configuration enables any ML model to beat the Always-UP baseline (~61.67% accuracy in test periods).

## 2. Aggregate Comparison (best model per configuration)

| Config | Features | Best Model | Best Balanced Acc | Best ROC-AUC | vs Baseline A |
|--------|----------|------------|-------------------|--------------|---------------|
| A_technical_only | 31 | LOGREG | 0.5230 | 0.5475 | +0.0000 |
| B_technical_momentum | 39 | LOGREG | 0.5218 | 0.5456 | -0.0012 |
| C_technical_volatility | 39 | XGB | 0.5297 | 0.5415 | +0.0067 |
| D_technical_external | 46 | XGB | 0.5167 | 0.5412 | -0.0062 |
| E_technical_momentum_volatility | 47 | XGB | 0.5208 | 0.5464 | -0.0022 |
| F_technical_external_interactions | 53 | XGB | 0.5139 | 0.5389 | -0.0091 |
| G_combined | 74 | LOGREG | 0.5120 | 0.5209 | -0.0110 |

## 3. Per-Model Best Feature Group

- **LOGREG:** A_technical_only (balanced acc = 0.5230 ± 0.0288)
- **RF:** E_technical_momentum_volatility (balanced acc = 0.5136 ± 0.0188)
- **XGB:** C_technical_volatility (balanced acc = 0.5297 ± 0.0181)

## 4. External-Market Features

External variables (DXY, VIX, US10Y, SPX, Silver) do not add consistent predictive value:
- Configuration D (technical + external, no interactions) vs A: mixed results, no consistent gain
- Configuration F (technical + external + interactions) vs D: interactions do not consistently help
- The us10y series (previously missing) was added but does not change the conclusion

## 5. Feature Group Contribution Summary

| Feature Group Added | Consistent Improvement? | Recommendation |
|--------------------|------------------------|----------------|
| Momentum (B vs A) | No | Do not add |
| Volatility (C vs A) | No | Do not add |
| External raw (D vs A) | No | Do not add |
| Interactions (F vs D) | No | Do not add |
| Momentum+Volatility+Candlestick (G vs F) | No | Do not add |

## 6. Research Integrity Notes
- Target unchanged throughout ablation study
- Identical validation periods and observations for all configurations
- Part 4 hyperparameters fixed across all feature groups (no re-tuning)
- No feature selection based on test-set performance
- All fold-level results reported in ablation_results.csv
- No model beats the Always-UP baseline in any configuration