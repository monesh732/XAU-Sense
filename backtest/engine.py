"""
Strategy backtesting engine — AI Gold Trading FYP (proposal Section 10 / Phase 6).

Execution timeline (per signal at completed D1 candle of day t):
  1. Observe only info available at close of day t  (features, p_up, vol_20)
  2. Generate prediction p_up  (from a fold-trained model - no refit on test)
  3. Assign risk state from frozen thresholds
  4. Generate BUY / SELL / HOLD via the shared decision engine
  5. Enter at next session open (t+1); exit at t+3 close
  6. Apply spread + slippage + commission
  7. Record trade; update account equity

Overlap policy: overlapping trades permitted (daily signals, 3-day holds), with
aggregate exposure, capital and margin constraints enforced. Identical for both
strategies so the risk-layer contribution is isolated.

All inputs are historical; no future prices are used at signal time.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import pandas as pd

from backtest.cost_model import CostModel
from backtest.metrics import Trade, compute_all_metrics
from decision.decision_engine import DecisionEngine, DecisionConfig, BUY, SELL, HOLD
from risk.risk_engine import RiskEngine, RiskConfig, assign_risk_state

CONTRACT_MULTIPLIER = 100.0  # 1.0 lot XAUUSD = 100 oz; $1/oz = $100/lot


@dataclass
class BacktestConfig:
    initial_capital: float = 10000.0
    risk_free_daily: float = 0.0
    cost_scenario: str = "base"
    overlap_policy: str = "overlapping"  # "overlapping" (only supported)
    data_freshness: str = "FRESH"


@dataclass
class ScheduledPosition:
    signal_date: str
    entry_date: str
    exit_date: str
    direction: str
    lots: float
    risk_state: str
    decision_reason: str
    entered: bool = False


def run_backtest(df: pd.DataFrame,
                 risk_engine: RiskEngine,
                 decision_config: DecisionConfig,
                 config: Optional[BacktestConfig] = None,
                 cost_model: Optional[CostModel] = None) -> dict:
    """
    Run a single backtest over `df` (index = date, sorted).

    df must contain columns: open, close, vol_20, p_up
    (p_up = model prediction probability of UP, generated from fold-trained model).

    Returns dict with trades, equity curve, daily records, and metrics.
    """
    config = config or BacktestConfig()
    cost_model = cost_model or CostModel()
    df = df.sort_index()
    dates = df.index
    n = len(dates)

    dec_engine = DecisionEngine(decision_config, risk_engine=risk_engine)

    # Pre-compute signals for every day (decision at close of day t).
    # Equity input = running account equity; aggregate notional = open positions.
    signals = {}
    equity = config.initial_capital
    balance = config.initial_capital
    open_positions: list[dict] = []   # {entry_date, exit_date, direction, lots,
                                       #  entry_price, signal_date, risk_state, active, exited}
    daily_records = []
    trades: list[Trade] = []
    hold_signals = 0
    rejected_signals = 0
    risk_state_counts = {"LOW": 0, "MEDIUM": 0, "HIGH": 0}
    use_bt = {"bt_entry_open_t1", "bt_exit_close_t3"} <= set(df.columns)

    for i, d in enumerate(dates):
        row = df.loc[d]
        close = float(row["close"])
        vol = float(row["vol_20"]) if pd.notna(row["vol_20"]) else None
        p_up = float(row["p_up"]) if "p_up" in df.columns and pd.notna(row["p_up"]) else 0.5

        # risk state from frozen thresholds
        state = assign_risk_state(vol, risk_engine.lo_threshold,
                                  risk_engine.hi_threshold) if vol is not None else "HIGH"
        risk_state_counts[state] = risk_state_counts.get(state, 0) + 1

        # 1) close positions whose exit_date is today
        for p in open_positions:
            if p["active"] and not p["exited"] and p["exit_date"] == d:
                exit_price = close  # close[t+3] == bt_exit_close_t3 at signal date
                if p["direction"] == BUY:
                    gross = (exit_price - p["entry_price"]) * p["lots"] * CONTRACT_MULTIPLIER
                else:
                    gross = (p["entry_price"] - exit_price) * p["lots"] * CONTRACT_MULTIPLIER
                cost = p["lots"] * cost_model.cost_per_lot_roundtrip()
                net = gross - cost
                balance += net
                trades.append(Trade(
                    signal_date=p["signal_date"], entry_date=str(p["entry_date"].date()),
                    exit_date=str(d.date()), direction=p["direction"],
                    lots=p["lots"], entry_price=p["entry_price"], exit_price=exit_price,
                    gross_pnl=gross, cost=cost, net_pnl=net,
                    pnl_pct=net / (p["entry_price"] * p["lots"] * CONTRACT_MULTIPLIER),
                    risk_state=p["risk_state"],
                ))
                p["exited"] = True

        # 2) activate positions whose entry_date is today (entry price already fixed)
        for p in open_positions:
            if not p["active"] and not p["exited"] and p["entry_date"] == d:
                p["active"] = True

        # recompute mtm after activations (entries don't generate P&L on entry day)
        mtm = 0.0
        active_count = 0
        for p in open_positions:
            if p["active"] and not p["exited"]:
                active_count += 1
                if p["direction"] == BUY:
                    mtm += (close - p["entry_price"]) * p["lots"] * CONTRACT_MULTIPLIER
                else:
                    mtm += (p["entry_price"] - close) * p["lots"] * CONTRACT_MULTIPLIER

        # current aggregate notional of active positions
        current_notional = sum(p["lots"] * p["entry_price"]
                               for p in open_positions if p["active"] and not p["exited"])

        # --- decision at close of day t ---
        sig = dec_engine.decide(
            p_up=p_up, price=close, vol_20_daily=vol, risk_state=state,
            equity=balance + mtm, current_aggregate_notional=current_notional,
            data_freshness=config.data_freshness,
            prediction_ts=datetime.combine(d, datetime.min.time(), tzinfo=timezone.utc),
        )
        signals[d] = sig

        executed = False
        if sig.final_decision in (BUY, SELL) and i + 3 < n:
            lots = sig.recommended_position_size
            if lots and lots > 0:
                entry_price = None
                if use_bt:
                    entry_price = row["bt_entry_open_t1"]
                    if pd.notna(entry_price):
                        entry_price = float(entry_price)
                if entry_price is not None:
                    open_positions.append({
                        "entry_date": dates[i + 1], "exit_date": dates[i + 3],
                        "direction": sig.final_decision, "lots": lots,
                        "entry_price": entry_price, "signal_date": d,
                        "risk_state": state, "active": False, "exited": False,
                    })
                    executed = True

        if not executed:
            hold_signals += 1
            if sig.final_decision != HOLD:
                rejected_signals += 1
            elif sig.decision_reason in ("HIGH_VOLATILITY", "EXPOSURE_LIMIT_REACHED",
                                         "RISK_BUDGET_EXCEEDED", "INSUFFICIENT_HISTORY",
                                         "STALE_DATA", "INVALID_INPUT"):
                rejected_signals += 1

        daily_equity = balance + mtm
        daily_records.append(_record(d, balance, daily_equity, active_count))
        equity = daily_equity

    # --- force-close any still-active positions at the last available close ---
    last_close = float(df.iloc[-1]["close"])
    last_date = dates[-1]
    for p in open_positions:
        if p["active"] and not p["exited"]:
            exit_price = last_close
            if p["direction"] == BUY:
                gross = (exit_price - p["entry_price"]) * p["lots"] * CONTRACT_MULTIPLIER
            else:
                gross = (p["entry_price"] - exit_price) * p["lots"] * CONTRACT_MULTIPLIER
            cost = p["lots"] * cost_model.cost_per_lot_roundtrip()
            net = gross - cost
            balance += net
            trades.append(Trade(
                signal_date=str(p["signal_date"].date()),
                entry_date=str(p["entry_date"].date()),
                exit_date=str(last_date.date()), direction=p["direction"],
                lots=p["lots"], entry_price=p["entry_price"], exit_price=exit_price,
                gross_pnl=gross, cost=cost, net_pnl=net,
                pnl_pct=net / (p["entry_price"] * p["lots"] * CONTRACT_MULTIPLIER),
                risk_state=p["risk_state"],
            ))
            p["exited"] = True


    equity_curve = pd.DataFrame(daily_records).set_index("date")["equity"]
    metrics = compute_all_metrics(
        equity_curve, trades, config.initial_capital,
        hold_signals=hold_signals,
        risk_state_counts=risk_state_counts,
        rejected_signals=rejected_signals,
        cost_model_name=config.cost_scenario,
        risk_free_daily=config.risk_free_daily,
    )
    metrics["total_transaction_costs"] = sum(t.cost for t in trades)

    return {
        "config": config,
        "trades": trades,
        "equity_curve": equity_curve,
        "daily_records": pd.DataFrame(daily_records),
        "metrics": metrics,
        "signals": signals,
        "hold_signals": hold_signals,
        "rejected_signals": rejected_signals,
    }


def _record(d, balance, equity, n_open):
    return {"date": d, "balance": balance, "equity": equity,
            "n_open_positions": n_open}


def run_strategy_comparison(df, risk_engine, decision_config,
                            config=None, cost_model=None):
    """Run prediction-only (risk gating disabled) and risk-aware backtests.

    The prediction-only strategy uses the SAME predictions, prices, dates, costs
    and capital; only the risk-state gating / exposure multipliers are removed
    (confidence-threshold decision still applies). This isolates the risk layer.
    """
    import copy

    # --- risk-aware: use decision_config as-is ---
    res_risk = run_backtest(df, risk_engine, decision_config, config, cost_model)

    # --- prediction-only: risk gating disabled (confidence threshold only) ---
    cfg_po = DecisionConfig(
        confidence_threshold=decision_config.confidence_threshold,
        symbol=decision_config.symbol,
        timeframe=decision_config.timeframe,
        holding_horizon_days=decision_config.holding_horizon_days,
        risk_config=RiskConfig(
            exposure_multipliers={"LOW": 1.0, "MEDIUM": 1.0, "HIGH": 1.0},
        ),
        execution_authorized=decision_config.execution_authorized,
        risk_gating_enabled=False,
        max_data_age_hours=decision_config.max_data_age_hours,
    )
    class _NoRiskEngine:
        def __init__(self, re):
            self.lo_threshold = re.lo_threshold
            self.hi_threshold = re.hi_threshold
            self._frozen = True
    res_po = run_backtest(df, _NoRiskEngine(risk_engine), cfg_po, config, cost_model)

    return {"prediction_only": res_po, "risk_aware": res_risk}
