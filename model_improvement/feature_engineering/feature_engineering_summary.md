# Feature Engineering Summary — D1 Gold Direction Prediction

**Target:** y_t = 1 if Close(t+3) > Close(t), else 0 (unchanged)
**Horizon:** 3 trading days

## 1. Feature Groups Constructed

| Group | Features | Description |
|-------|----------|-------------|
| G1_technical | 31 | Existing 31 technical indicators (TECH_FEATURES) |
| G2_technical_momentum | 39 | Technical + lagged returns, ROC, multi-day momentum |
| G3_technical_volatility | 39 | Technical + volatility changes, ATR extensions |
| G4_technical_candlestick | 36 | Technical + candlestick geometry features |
| G5_technical_external | 53 | Technical + us10y + external-market interactions |
| G6_combined | 74 | All groups combined (economically justified) |

## 2. Leakage Validation

- Truncation test passed on G6 combined features (15 cut points).
- No centered rolling windows, no future information.
- External data merged availability-aware (publication lags respected).
- Target definition unchanged.

## 3. Feature Count Control

- Dataset has ~2,000 observations; feature count kept moderate.
- G6 combined set includes only economically justified interactions.
- No automatic feature selection on the complete dataset.

## 4. Next Steps (Part 4)

- Evaluate each feature group using purged walk-forward validation.
- Compare model performance across G1-G6.
- Select the feature group with best out-of-sample balanced accuracy / ROC-AUC.
- Do not select features using the final test set.