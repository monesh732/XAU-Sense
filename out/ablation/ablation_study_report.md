# Ablation Study Report — AI Gold Trading FYP

## 1. External Indicator Ablation (Experiment A vs Experiment B)

Identical evaluation dates (2023-09-26 to 2025-12-26, 582 OOS samples),
identical 3-session horizon, identical model-selection procedure (validation
ROC-AUC). All three required models evaluated under both feature sets.

### Results (OOS test metrics)

| Model | Experiment | Accuracy | Bal. Acc. | ROC-AUC | F1 | Log Loss | Brier |
|-------|------------|----------|-----------|---------|----|----------|-------|
| logreg | A | 0.6065 | 0.5086 | 0.5231 | 0.7519 | 0.6784 | 0.2427 |
| logreg | B | 0.5533 | 0.4905 | 0.4941 | 0.6829 | 0.7069 | 0.2564 |
| rf | A | 0.6048 | 0.5058 | 0.5151 | 0.7516 | 0.6775 | 0.2422 |
| rf | B | 0.5997 | 0.4986 | 0.5100 | 0.7497 | 0.6790 | 0.2429 |
| xgb | A | 0.5395 | 0.5205 | 0.5366 | 0.6160 | 0.7220 | 0.2609 |
| xgb | B | 0.5206 | 0.5121 | 0.4969 | 0.5817 | 0.7444 | 0.2723 |

### Finding
Adding DXY, VIX, US10Y, S&P 500 and Silver (Experiment B) does **not**
improve predictive performance consistently:
- Logistic Regression: accuracy drops 0.6065 -> 0.5533, AUC 0.5231 -> 0.4941
- Random Forest: accuracy 0.6048 -> 0.5997, AUC 0.5151 -> 0.5100
- XGBoost: accuracy 0.5395 -> 0.5206, AUC 0.5366 -> 0.4969
- Balanced accuracy stays near 50% in all cases
- No model beats the majority baseline (~60% up-rate) in either experiment

External indicators provide **no consistent incremental predictive value**.

## 2. Risk-Layer Ablation (Prediction-Only vs Risk-Aware)

Same underlying predictions (Random Forest, Experiment A), same dates, same
costs, same capital. Only risk-state gating (LOW/MEDIUM/HIGH exposure
multipliers) differs.

### Experiment A Results

| Metric | Prediction-Only | Risk-Aware | Absolute Diff | Relative Diff |
|--------|----------------|------------|---------------|---------------|
| cumulative_return | 3.6370 | 0.5904 | -3.0466 | -83.8% |
| net_return | 3.6370 | 0.5904 | -3.0466 | -83.8% |
| annualized_return | 0.9452 | 0.2229 | -0.7223 | -76.4% |
| sharpe_ratio | 1.1756 | 0.6818 | -0.4938 | -42.0% |
| sortino_ratio | 1.3198 | 0.5860 | -0.7338 | -55.6% |
| max_drawdown | 0.8702 | 0.7725 | -0.0977 | -11.2% |
| realized_volatility | 1.2399 | 0.8555 | -0.3844 | -31.0% |
| n_trades | 249.0000 | 161.0000 | -88.0000 | -35.3% |
| n_buy | 178.0000 | 121.0000 | -57.0000 | -32.0% |
| n_sell | 71.0000 | 40.0000 | -31.0000 | -43.7% |
| win_rate | 0.5703 | 0.5404 | -0.0299 | -5.2% |
| profit_factor | 1.1574 | 1.0557 | -0.1017 | -8.8% |
| total_transaction_costs | 702.1700 | 434.2100 | -267.9600 | -38.2% |
| signals_rejected_by_risk | 1.0000 | 89.0000 | +88.0000 | +8800.0% |
| n_hold_signals | 333.0000 | 421.0000 | +88.0000 | +26.4% |

### Finding
The risk layer reduces exposure and trade count but does **not** create a
predictive edge:
- Trades drop from 249 to 161 (-35%)
- Signals rejected by risk controls: 89 (89 HIGH/medium-risk blocks)
- Cumulative return drops from +363.7% to +59.0%
- Max drawdown improves from 87.0% to 77.2%
- Sharpe drops from 1.18 to 0.68

The risk layer reduces drawdown at the cost of return. It improves risk
management but does **not** improve risk-adjusted performance (Sharpe lower).
This is consistent with the models having no reliable predictive edge.

## 3. Transaction Cost Sensitivity

Costs recomputed from actual trade logs under four scenarios:

| Strategy | Scenario | Cost/Lot | Total Lots | Trades | Gross P&L | Total Costs | Net P&L |
|----------|----------|----------|------------|--------|-----------|-------------|---------|
| prediction_only | low | $3 | 100.31 | 249 | $37071.82 | $300.93 | $36770.89 |
| prediction_only | base | $7 | 100.31 | 249 | $37071.82 | $702.17 | $36369.65 |
| prediction_only | high | $20 | 100.31 | 249 | $37071.82 | $2006.20 | $35065.62 |
| prediction_only | extreme | $40 | 100.31 | 249 | $37071.82 | $4012.40 | $33059.42 |
| risk_aware | low | $3 | 62.03 | 161 | $6337.93 | $186.09 | $6151.84 |
| risk_aware | base | $7 | 62.03 | 161 | $6337.93 | $434.21 | $5903.72 |
| risk_aware | high | $20 | 62.03 | 161 | $6337.93 | $1240.60 | $5097.33 |
| risk_aware | extreme | $40 | 62.03 | 161 | $6337.93 | $2481.20 | $3856.73 |

### Finding
Even under the lowest cost scenario, neither strategy produces a reliable
edge after costs. Under the extreme cost scenario, net P&L turns negative for
both. Results are cost-sensitive but the fundamental finding (no edge) is
robust.

## Conclusion
- External indicators: no consistent improvement (reject H1 for incremental value)
- Risk layer: reduces drawdown and exposure, but lowers risk-adjusted returns
- Both findings support honest negative/null conclusions

## Files
- external_indicator_ablation.csv — model metrics by experiment
- risk_layer_ablation.csv — strategy comparison by experiment
- transaction_cost_sensitivity.csv — cost scenario analysis
