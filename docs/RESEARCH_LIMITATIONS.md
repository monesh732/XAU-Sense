# Research Limitations — AI Gold Trading FYP

**Project:** AI Gold Trading FYP
**Status:** Honest documentation of all known limitations

## 1. Predictive Performance (Primary Limitation)

**No reliable predictive edge was found.** This is the most important limitation:

- All models perform near the majority baseline (~60.1% up-rate accuracy)
- Balanced accuracy ≈ 50% across all models and experiments
- ROC-AUC ≈ 0.50-0.54 (no-skill is 0.50)
- Fresh holdout (2026 data, untouched by training): ~45-50% accuracy, AUC 0.39-0.46
- **Conclusion:** Technical features and external indicators do not provide reliable three-day-ahead directional prediction for XAUUSD

## 2. Classification vs Profitability

- Classification accuracy ≠ trading profitability
- Positive backtest returns can arise from a bull-market long bias (buy-and-hold-like behavior) without predictive skill
- The always-UP baseline (~60% accuracy) is difficult to beat because gold trended upward during 2023-2026
- A strategy can be unprofitable despite >50% accuracy if losses outweigh gains

## 3. Data Limitations

### US10Y Availability
- FRED DGS10 is published the next business day (48h lag assumed)
- Same-day availability cannot be verified for all historical dates
- Conservative lag used; point-in-time safety not guaranteed for all observations
- 83 business days missing (holidays), carried forward via as-of join

### XAUUSD Data
- Single broker's H1 export; symbol naming may differ across brokers
- MT5 NY-close convention assumed; broker-specific DST handling may vary
- No tick-level data; H1 aggregation used for D1 construction
- Data ends 2026-09-28 (incomplete final candle dropped)

### External Indicators
- DXY, VIX, S&P 500, Silver from Yahoo Finance (personal/non-commercial license)
- US10Y from FRED (public domain)
- Different release times across indicators handled via availability-aware merge
- No intraday or higher-frequency external data

## 4. Methodology Limitations

### Walk-Forward Validation
- Only 3 folds due to data length (1,946 labelled samples)
- Folds overlap in training data (expanding window)
- Test periods (2023-09 → 2025-12) overlap with previously examined periods in earlier project work
- Fresh holdout (2026 data) is genuinely untouched but only 188 samples

### Model Selection
- Selection based on validation ROC-AUC only
- No hyperparameter search (fixed configurations used)
- No ensemble methods, no LightGBM/LSTM (out of approved scope)
- Probability calibration (isotonic) used for LR/RF but not XGBoost

### Backtesting Assumptions
- Transaction costs are documented assumptions, not verified broker charges
- Spread/slippage/commission values are conservative but not broker-verified
- No overnight financing/swap (set to 0)
- Fixed-fraction position sizing compounds unrealistically (position size grows with equity)
- Overlapping positions permitted with aggregate exposure cap
- No stop-loss/take-profit (fixed t+3 exit only)

## 5. SHAP Explainability Limitations

- SHAP values explain individual predictions; do NOT establish causation
- TreeExplainer with tree_path_dependent perturbation approximates interventional SHAP
- Computed on historical OOS data; live explanations may differ
- Feature importance does not imply predictive edge (AUC ≈ 0.51 despite SHAP rankings)
- Logistic Regression coefficient extraction not completed (artifact format mismatch)

## 6. MT5 / Deployment Limitations

- MT5 terminal installed but not authorised (`mt5.initialize()` = False)
- Live demo testing requires human demo-account login
- EA compilation requires MetaEditor GUI (cannot compile headlessly)
- Broker gold symbol name may not be `XAUUSD` (needs verification)
- Contract specifications (lot min/max/step, tick value, margin) not verified with broker
- No real-money trading possible by design (demo-only enforcement)

## 7. Scope Limitations

- **Approved scope only:** XAUUSD, D1 timeframe, 3-day horizon, direction classification
- No regression, no next-day classification, no intraday forecasting
- No LightGBM, LSTM, or additional models (out of approved scope)
- No stop-loss/take-profit variants in primary research backtest
- Deployment limited to MT5 demo account only

## 8. General Limitations

- Past performance does not predict future results
- This is an academic Final Year Project research prototype
- Does not constitute financial advice or investment recommendation
- Not suitable for live trading without independent validation
- Single instrument (XAUUSD); results may not generalize to other assets

## 9. Mitigations

- All limitations documented honestly (this file)
- Negative findings reported without manipulation
- Fresh holdout used to confirm results on untouched data
- Risk layer reduces exposure but does not create an edge (honestly reported)
- Demo-only MT5 deployment with dry-run default
- Research-only dashboard warnings displayed
