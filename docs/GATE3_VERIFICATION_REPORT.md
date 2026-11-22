# Gate 3 Verification Report — Risk, Decision, Backtesting

**Project:** AI Gold Trading FYP | **Gate:** 3 (Risk + Decision + Backtest)
**Status:** VERIFIED

## Summary

Risk estimation layer, decision engine, and strategy backtesting fully implemented and executed. Both prediction-only and risk-aware strategies ran on identical evaluation periods. All acceptance criteria met.

## Layer 4 — Risk Estimation (`risk/risk_engine.py`)

### Implemented
- 20-day rolling realised volatility (`vol_20()`): `r_t = ln(C_t/C_{t-1})`, rolling std ddof=1, min_periods=20
- Frozen 33rd/67th percentile thresholds (`fit_risk_thresholds()`): fit on train+val only
- LOW/MEDIUM/HIGH classification (`assign_risk_state()`): vol <= lo → LOW; lo < vol <= hi → MEDIUM; vol > hi → HIGH; NaN → HIGH (fail-safe)
- Configuration-driven exposure multipliers: LOW=1.0, MEDIUM=0.5, HIGH=0.0
- Position sizing (`size_position()`): per-trade risk budget, max position exposure, max aggregate exposure, lot rounding down, margin check, min lot enforcement

### Frozen thresholds
- `threshold_lo = 0.00766`, `threshold_hi = 0.01028` (fit on 1,946 training vol observations)
- Stored in `artifacts/frozen/v1/manifest.json`

### Tests (16 passed)
- `test_risk.py`: vol_20 warmup, threshold fitting, risk state boundaries, exposure multiplier, position sizing (LOW/HIGH/aggregate cap/min lot/rounding), risk engine freeze

## Layer 5 — Decision Engine (`decision/decision_engine.py`)

### Implemented
- BUY when p_up > confidence threshold (0.55) and risk permits
- SELL when p_down > confidence threshold and risk permits
- HOLD otherwise (including LOW_CONFIDENCE, HIGH_VOLATILITY, EXPOSURE_LIMIT_REACHED, RISK_BUDGET_EXCEEDED, STALE_DATA, INVALID_INPUT, INSUFFICIENT_HISTORY, EXECUTION_DISABLED)
- Symmetric confidence threshold from validation-only search space (0.52/0.55/0.60/0.65)
- HIGH risk → HOLD (fail-safe, no new exposure)
- Structured output with 24 fields (signal_id, symbol, timeframe, timestamps, p_up/p_down, risk state, thresholds, position size, risk amount, reason code, entry/exit sessions, freshness, execution_authorized, execution_allowed)
- Research vs execution separation: `execution_authorized=False` by default

### Tests (15 passed)
- `test_decision.py`: BUY/SELL in LOW & MEDIUM risk, HIGH-risk HOLD, low-confidence HOLD, threshold boundary, invalid/stale inputs, insufficient history, output structure, research vs execution separation

## Layer 6 — Strategy Backtesting (`backtest/`)

### Implemented
- `backtest/engine.py` — execution engine (entry t+1 open, exit t+3 close)
- `backtest/strategies.py` — prediction-only vs risk-aware
- `backtest/metrics.py` — all required metrics (Sharpe, Sortino, MDD, win rate, profit factor, etc.)
- `backtest/cost_model.py` — spread/slippage/commission (base: $7/lot round-trip)
- `backtest/run_backtest.py` — CLI

### Execution timeline verified
1. Observe info at close of day t → 2. Prediction → 3. Risk state → 4. Decision → 5. Entry t+1 open → 6. Exit t+3 close → 7. Apply costs → 8. Record trade
- Overlapping positions permitted with aggregate exposure constraint
- No double-counting of capital; balance + mark-to-market equity

### Cost model (documented assumptions)
- Base: spread $0.05/oz + slippage $0.02/oz = $7/lot round-trip
- Sensitivity: low ($3/lot), high ($20/lot), extreme ($40/lot)

### Results (Experiment A)

| Metric | Prediction-Only | Risk-Aware |
|--------|----------------|------------|
| Cumulative return | +363.7% | +59.0% |
| Sharpe ratio | 1.18 | 0.68 |
| Max drawdown | 87.0% | 77.2% |
| Total trades | 249 | 161 |
| Signals rejected by risk | 1 | 89 |

## Output Files (all generated from actual backtests)

`out/backtest/`: trades_prediction_only.csv, trades_risk_aware.csv, equity_prediction_only.csv, equity_risk_aware.csv, strategy_comparison.csv, fold_metrics.csv, risk_state_analysis.csv, transaction_cost_analysis.csv, summary.json

## Acceptance Criteria

| Criterion | Status |
|-----------|--------|
| Complete risk module | VERIFIED |
| Complete decision engine | VERIFIED |
| Actual BUY/SELL/HOLD support | VERIFIED |
| Frozen parameters | VERIFIED |
| Both strategies executed | VERIFIED |
| Transaction costs + slippage applied | VERIFIED |
| Required trading metrics generated | VERIFIED |
| Ablation tests executed | VERIFIED |
| Reproducible research reports | VERIFIED |
| Historical evaluation integrity verified | VERIFIED |

**Gate 3: VERIFIED**
