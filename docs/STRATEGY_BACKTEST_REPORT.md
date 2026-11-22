# Strategy Backtest Report — AI Gold Trading FYP

**Project:** AI Gold Trading FYP | **Gate:** 3
**Status:** VERIFIED

## Summary

Prediction-only vs risk-aware backtests executed on identical evaluation periods (Experiment A, 582 days, 2023-09-26 → 2025-12-26). Same predictions, prices, dates, costs, capital — only risk-state gating differs. Risk layer reduces drawdown and trade count but lowers risk-adjusted returns. No edge created.

## Execution Timeline (verified)

For every signal at completed D1 candle of day t:
1. Observe only info available at close of day t
2. Generate prediction (p_up from fold-trained model)
3. Assign risk state (frozen thresholds)
4. Generate BUY/SELL/HOLD (shared decision engine)
5. Enter at next session open (t+1) — uses `bt_entry_open_t1`
6. Exit at t+3 close — uses `bt_exit_close_t3`
7. Apply spread + slippage + commission
8. Record trade; update account equity

**Verified:** No entry at signal close; no future prices at entry; classification label not used directly as return.

## Cost Model (documented assumptions)

| Component | Base Value | Notes |
|-----------|-----------|-------|
| Spread | $0.05/oz | Conservative documented assumption |
| Slippage | $0.02/oz | Conservative documented assumption |
| Commission | $0/lot | No commission assumed |
| Cost per lot (round-trip) | $7.00 | (0.05 + 0.02) × 100 oz |

Alternative scenarios: low ($3/lot), high ($20/lot), extreme ($40/lot).

## Position-Overlap Policy

Overlapping trades permitted (daily signals, 3-day holds). Aggregate exposure, capital, and margin constraints enforced. Identical for both strategies. No double-counting of capital; balance + mark-to-market equity tracked.

## Results — Experiment A

| Metric | Prediction-Only | Risk-Aware | Absolute Change |
|--------|----------------|------------|-----------------|
| Cumulative return | +363.7% | +59.0% | -304.7 pp |
| Annualized return | +94.5% | +22.3% | -72.2 pp |
| Sharpe ratio | 1.18 | 0.68 | -0.50 |
| Sortino ratio | 1.32 | 0.59 | -0.73 |
| Max drawdown | 87.0% | 77.2% | -9.8 pp |
| Realized volatility | 1.24 | 0.86 | -0.38 |
| Net return | +363.7% | +59.0% | -304.7 pp |
| Total trades | 249 | 161 | -88 |
| BUY trades | 178 | 121 | -57 |
| SELL trades | 71 | 40 | -31 |
| HOLD signals | 333 | 421 | +88 |
| Win rate | 57.0% | 54.0% | -3.0 pp |
| Profit factor | 1.16 | 1.06 | -0.09 |
| Avg trade return | 0.29% | 0.19% | -0.10 pp |
| Total transaction costs | $702.17 | $434.21 | -$267.96 |
| Signals rejected by risk | 1 | 89 | +88 |

## Results — Experiment B

| Metric | Prediction-Only | Risk-Aware | Absolute Change |
|--------|----------------|------------|-----------------|
| Cumulative return | -43.2% | -66.8% | -23.6 pp |
| Annualized return | -21.7% | -38.0% | -16.2 pp |
| Sharpe ratio | 0.28 | -0.20 | -0.48 |
| Sortino ratio | 0.36 | -0.21 | -0.57 |
| Max drawdown | 83.3% | 81.9% | -1.4 pp |
| Total trades | 221 | 150 | -71 |
| BUY trades | 109 | 73 | -36 |
| SELL trades | 112 | 77 | -35 |
| HOLD signals | 361 | 432 | +71 |
| Win rate | 48.9% | 46.7% | -2.2 pp |
| Profit factor | 0.91 | 0.83 | -0.08 |
| Total transaction costs | $172.90 | $169.96 | -$2.94 |

## Risk State Distribution (Experiment A, risk-aware)

| State | Days |
|-------|------|
| LOW | 155 |
| MEDIUM | 214 |
| HIGH | 213 |

89 signals rejected by risk controls (HIGH/MEDIUM exposure blocks).

## Cost Sensitivity (Experiment A, from actual trade logs)

| Strategy | Scenario | Cost/Lot | Total Lots | Gross P&L | Total Costs | Net P&L |
|----------|----------|----------|------------|-----------|-------------|---------|
| Prediction-only | low | $3 | 100.31 | $37,071.82 | $300.93 | $36,770.89 |
| Prediction-only | base | $7 | 100.31 | $37,071.82 | $702.17 | $36,369.65 |
| Prediction-only | high | $20 | 100.31 | $37,071.82 | $2,006.20 | $35,065.62 |
| Prediction-only | extreme | $40 | 100.31 | $37,071.82 | $4,012.40 | $33,059.42 |
| Risk-aware | low | $3 | 62.03 | $6,337.93 | $186.09 | $6,151.84 |
| Risk-aware | base | $7 | 62.03 | $6,337.93 | $434.21 | $5,903.72 |
| Risk-aware | high | $20 | 62.03 | $6,337.93 | $1,240.60 | $5,097.33 |
| Risk-aware | extreme | $40 | 62.03 | $6,337.93 | $2,481.20 | $3,856.73 |

## Key Findings

1. **Risk layer reduces drawdown at cost of return:** MDD 87.0% → 77.2%, but Sharpe drops 1.18 → 0.68
2. **Risk layer reduces trading:** 249 → 161 trades (-35%), 89 signals rejected
3. **No predictive edge created:** Both strategies show bull-market-driven returns; risk-aware underperforms on risk-adjusted metrics
4. **Costs are secondary:** Even at lowest costs, the fundamental finding (no reliable edge) is unchanged
5. **Experiment B underperforms:** Negative returns for both strategies — external indicators do not help

## Output Files

`out/backtest/`: trades_prediction_only.csv, trades_risk_aware.csv, equity_prediction_only.csv, equity_risk_aware.csv, strategy_comparison.csv, fold_metrics.csv, risk_state_analysis.csv, transaction_cost_analysis.csv, summary.json

`out/backtest_B/`: same for Experiment B

**Strategy Backtesting: VERIFIED** (both strategies executed, all metrics generated, identical comparison periods)
