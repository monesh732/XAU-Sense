# Feature Contribution Analysis — D1 Gold Direction Prediction

**Target:** y_t = 1 if Close(t+3) > Close(t), else 0 (unchanged)
**Horizon:** 3 trading days
**Validation:** Purged expanding-window walk-forward, gap=3, 3 folds
**Hyperparameters:** Part 4 best parameters (fixed across all feature groups)
**Total experiments:** 21 (7 feature groups × 3 models)

## 1. Feature Group Definitions

| Config | Feature Group | Features | Description |
|--------|--------------|----------|-------------|
| A_technical_only | Existing 31 technical indicators (baseline) | 31 | Existing 31 technical indicators (baseline) |
| B_technical_momentum | + lagged returns, ROC, multi-day momentum | 39 | + lagged returns, ROC, multi-day momentum |
| C_technical_volatility | + volatility changes, ATR extensions | 39 | + volatility changes, ATR extensions |
| D_technical_external | + DXY, VIX, US10Y, SPX, Silver (no interactions) | 46 | + DXY, VIX, US10Y, SPX, Silver (no interactions) |
| E_technical_momentum_volatility | + momentum + volatility features | 47 | + momentum + volatility features |
| F_technical_external_interactions | + external + economically justified interactions | 53 | + external + economically justified interactions |
| G_combined | All feature groups combined (74 features) | 74 | All feature groups combined (74 features) |

## 2. Aggregate Results by Model × Feature Group

| Model | Config | Accuracy | Balanced Acc | Macro F1 | ROC-AUC | MCC | Brier |
|-------|--------|----------|--------------|----------|---------|-----|-------|
| logreg | A_technical_only | 0.6267 ± 0.0257 | 0.5230 ± 0.0288 | 0.4436 ± 0.0701 | 0.5475 ± 0.0227 | 0.0724 ± 0.1183 | 0.2389 ± 0.0030 |
| logreg | B_technical_momentum | 0.6250 ± 0.0229 | 0.5218 ± 0.0284 | 0.4415 ± 0.0727 | 0.5456 ± 0.0259 | 0.0680 ± 0.1122 | 0.2399 ± 0.0023 |
| logreg | C_technical_volatility | 0.6233 ± 0.0231 | 0.5169 ± 0.0233 | 0.4302 ± 0.0592 | 0.5408 ± 0.0418 | 0.0702 ± 0.0742 | 0.2392 ± 0.0044 |
| logreg | D_technical_external | 0.5933 ± 0.0247 | 0.5037 ± 0.0092 | 0.4372 ± 0.0585 | 0.5184 ± 0.0324 | 0.0011 ± 0.0569 | 0.2465 ± 0.0080 |
| logreg | E_technical_momentum_volatility | 0.6250 ± 0.0265 | 0.5190 ± 0.0264 | 0.4344 ± 0.0628 | 0.5407 ± 0.0316 | 0.0630 ± 0.1160 | 0.2399 ± 0.0047 |
| logreg | F_technical_external_interactions | 0.5517 ± 0.0645 | 0.4926 ± 0.0162 | 0.4523 ± 0.0568 | 0.5204 ± 0.0176 | -0.0175 ± 0.0311 | 0.2602 ± 0.0167 |
| logreg | G_combined | 0.6050 ± 0.0100 | 0.5120 ± 0.0194 | 0.4328 ± 0.0835 | 0.5209 ± 0.0141 | 0.0354 ± 0.0801 | 0.2527 ± 0.0184 |
| rf | A_technical_only | 0.6050 ± 0.0087 | 0.4971 ± 0.0071 | 0.4007 ± 0.0282 | 0.5229 ± 0.0341 | -0.0046 ± 0.0298 | 0.2445 ± 0.0033 |
| rf | B_technical_momentum | 0.5983 ± 0.0202 | 0.4963 ± 0.0107 | 0.4106 ± 0.0369 | 0.5532 ± 0.0535 | -0.0033 ± 0.0373 | 0.2422 ± 0.0046 |
| rf | C_technical_volatility | 0.6033 ± 0.0115 | 0.5021 ± 0.0155 | 0.4249 ± 0.0410 | 0.5507 ± 0.0375 | 0.0096 ± 0.0528 | 0.2431 ± 0.0039 |
| rf | D_technical_external | 0.6033 ± 0.0076 | 0.4903 ± 0.0134 | 0.3800 ± 0.0038 | 0.5162 ± 0.0572 | -0.0577 ± 0.0582 | 0.2435 ± 0.0013 |
| rf | E_technical_momentum_volatility | 0.6117 ± 0.0126 | 0.5136 ± 0.0188 | 0.4413 ± 0.0656 | 0.5607 ± 0.0418 | 0.0393 ± 0.0504 | 0.2422 ± 0.0016 |
| rf | F_technical_external_interactions | 0.6100 ± 0.0200 | 0.4983 ± 0.0139 | 0.3941 ± 0.0334 | 0.5193 ± 0.0346 | -0.0198 ± 0.0863 | 0.2412 ± 0.0018 |
| rf | G_combined | 0.6183 ± 0.0144 | 0.5023 ± 0.0039 | 0.3863 ± 0.0128 | 0.5206 ± 0.0033 | 0.0308 ± 0.0534 | 0.2411 ± 0.0026 |
| xgb | A_technical_only | 0.5250 ± 0.0361 | 0.5099 ± 0.0082 | 0.5008 ± 0.0086 | 0.5362 ± 0.0085 | 0.0206 ± 0.0175 | 0.2503 ± 0.0089 |
| xgb | B_technical_momentum | 0.5283 ± 0.0252 | 0.5126 ± 0.0073 | 0.5048 ± 0.0023 | 0.5387 ± 0.0137 | 0.0252 ± 0.0138 | 0.2504 ± 0.0083 |
| xgb | C_technical_volatility | 0.5433 ± 0.0362 | 0.5297 ± 0.0181 | 0.5217 ± 0.0160 | 0.5415 ± 0.0275 | 0.0605 ± 0.0379 | 0.2491 ± 0.0043 |
| xgb | D_technical_external | 0.5200 ± 0.0958 | 0.5167 ± 0.0505 | 0.4888 ± 0.0621 | 0.5412 ± 0.0920 | 0.0444 ± 0.1143 | 0.2563 ± 0.0282 |
| xgb | E_technical_momentum_volatility | 0.5417 ± 0.0202 | 0.5208 ± 0.0147 | 0.5130 ± 0.0110 | 0.5464 ± 0.0321 | 0.0416 ± 0.0272 | 0.2489 ± 0.0029 |
| xgb | F_technical_external_interactions | 0.5133 ± 0.0929 | 0.5139 ± 0.0548 | 0.4803 ± 0.0701 | 0.5389 ± 0.0884 | 0.0381 ± 0.1176 | 0.2593 ± 0.0299 |
| xgb | G_combined | 0.5083 ± 0.0957 | 0.5016 ± 0.0307 | 0.4641 ± 0.0571 | 0.5258 ± 0.0698 | 0.0095 ± 0.0773 | 0.2597 ± 0.0288 |

## 3. Best Feature Group per Model (by balanced accuracy)

- **LOGREG:** A_technical_only (balanced acc = 0.5230 ± 0.0288)
- **RF:** E_technical_momentum_volatility (balanced acc = 0.5136 ± 0.0188)
- **XGB:** C_technical_volatility (balanced acc = 0.5297 ± 0.0181)

## 4. Feature Group Contribution Analysis

### A vs B: Momentum features
Comparing technical-only vs technical+momentum across models:
- LOGREG: balanced acc 0.5230 -> 0.5218 (-0.0012), AUC 0.5475 -> 0.5456 (-0.0018)
- RF: balanced acc 0.4971 -> 0.4963 (-0.0008), AUC 0.5229 -> 0.5532 (+0.0303)
- XGB: balanced acc 0.5099 -> 0.5126 (+0.0026), AUC 0.5362 -> 0.5387 (+0.0025)

### A vs C: Volatility features
- LOGREG: balanced acc 0.5230 -> 0.5169 (-0.0061), AUC 0.5475 -> 0.5408 (-0.0067)
- RF: balanced acc 0.4971 -> 0.5021 (+0.0050), AUC 0.5229 -> 0.5507 (+0.0278)
- XGB: balanced acc 0.5099 -> 0.5297 (+0.0198), AUC 0.5362 -> 0.5415 (+0.0053)

### A vs D: External-market features (no interactions)
- LOGREG: balanced acc 0.5230 -> 0.5037 (-0.0193), AUC 0.5475 -> 0.5184 (-0.0290)
- RF: balanced acc 0.4971 -> 0.4903 (-0.0068), AUC 0.5229 -> 0.5162 (-0.0067)
- XGB: balanced acc 0.5099 -> 0.5167 (+0.0068), AUC 0.5362 -> 0.5412 (+0.0051)

### D vs F: Interaction features
- LOGREG: balanced acc 0.5037 -> 0.4926 (-0.0111), AUC 0.5184 -> 0.5204 (+0.0020)
- RF: balanced acc 0.4903 -> 0.4983 (+0.0079), AUC 0.5162 -> 0.5193 (+0.0031)
- XGB: balanced acc 0.5167 -> 0.5139 (-0.0028), AUC 0.5412 -> 0.5389 (-0.0024)

### F vs G: Combined (adds momentum + volatility + candlestick)
- LOGREG: balanced acc 0.4926 -> 0.5120 (+0.0193), AUC 0.5204 -> 0.5209 (+0.0004)
- RF: balanced acc 0.4983 -> 0.5023 (+0.0040), AUC 0.5193 -> 0.5206 (+0.0013)
- XGB: balanced acc 0.5139 -> 0.5016 (-0.0123), AUC 0.5389 -> 0.5258 (-0.0131)

## 5. Feature Importance (tree-based models)

Feature importance from Random Forest and XGBoost on the combined feature set (G) is indicative only — not proof of causation.

### Random Forest feature importance (mean decrease in impurity)
| Feature | Importance |
|---------|------------|
| us10y | 0.0498 |
| us10y_level | 0.0454 |
| vol_5 | 0.0246 |
| vix_level | 0.0227 |
| macd_signal | 0.0208 |
| atr_14_pct | 0.0204 |
| gold_silver_ratio | 0.0194 |
| vol_20 | 0.0193 |
| sma20_sma50_ratio | 0.0187 |
| macd | 0.0186 |
| mom20_x_vol20 | 0.0169 |
| mom_log_20 | 0.0165 |
| roc_20 | 0.0162 |
| mom_20 | 0.0161 |
| sma5_sma20_ratio | 0.0160 |

### XGBoost feature importance (gain)
| Feature | Importance |
|---------|------------|
| roc_5 | 0.0239 |
| mom_log_5 | 0.0237 |
| us10y_level | 0.0208 |
| close_sma10_ratio | 0.0194 |
| us10y | 0.0191 |
| macd_signal | 0.0189 |
| close_sma50_ratio | 0.0187 |
| mom_20 | 0.0182 |
| atr_14_pct | 0.0172 |
| gold_silver_ratio | 0.0169 |
| vol_5 | 0.0168 |
| vix_level | 0.0163 |
| sma20_sma50_ratio | 0.0163 |
| us10y_chg5 | 0.0160 |
| rsi_14 | 0.0159 |

## 6. Consistency Across Folds

Performance gains/losses from adding feature groups are evaluated across all 3 folds. No configuration is selected based on a single unusually good fold. See ablation_results.csv for fold-level detail.

## 7. Multiple Comparisons Disclosure

- Total experiments: 21 (7 feature groups × 3 models × 3 folds)
- No statistical correction applied; results should be interpreted as exploratory, not confirmatory.
- Best feature group selection should be validated on held-out data before deployment.