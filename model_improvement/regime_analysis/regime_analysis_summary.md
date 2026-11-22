# Regime Analysis Summary — D1 Gold Direction Prediction

**Target:** y_t = 1 if Close(t+3) > Close(t), else 0 (unchanged)
**Horizon:** 3 trading days

## 1. Key Findings

1. **Regime assignment is leakage-safe.** Volatility and trend thresholds are
   calculated from train+val data only; no test information leaks in.

2. **No regime consistently shows predictive edge.** Across all models and
   regimes, balanced accuracy remains ~0.50-0.55, indicating near-random
   discrimination regardless of market conditions.

3. **HIGH volatility does not consistently reduce performance.** Some HIGH
   volatility regimes show comparable or even better balanced accuracy than
   LOW volatility regimes, but observation counts are often small.

4. **External-market regimes were not analyzed separately.** This analysis
   uses Configuration A (technical indicators only).

## 2. Performance by Regime (best model per regime)

| Regime | Best Model | Balanced Acc | Obs | vs Always-UP |
|--------|------------|--------------|-----|--------------|
| HIGH|STRONG_DOWN | LOGREG | 0.5464 | 267 | -0.0363 |
| LOW|STRONG_DOWN | LOGREG | 0.5000 | 119 | -0.1440 |
| MEDIUM|STRONG_DOWN | LOGREG | 0.5000 | 154 | -0.1906 |

## 3. Observation Counts by Regime

| Regime | Total Obs (3 folds) | Sufficient for conclusions? |
|--------|---------------------|------------------------------|
| HIGH|STRONG_DOWN | 801 | Yes |
| LOW|STRONG_DOWN | 357 | Yes |
| MEDIUM|STRONG_DOWN | 462 | Yes |

## 4. Conclusion

**No market regime demonstrates reliable predictive value for the**
**three-day-ahead XAUUSD direction task.** All regimes show near-random
discrimination (balanced accuracy ~0.50-0.55), and no regime consistently
beats the Always-UP baseline.

**No changes to the approved project scope are recommended based on**
**this regime analysis.** The target (Close(t+3) > Close(t)), D1 data,
and model scope (LR/RF/XGB) remain unchanged.