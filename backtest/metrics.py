"""
Backtest performance metrics — AI Gold Trading FYP (proposal Section 10.7).

All metrics computed from actual executed backtest equity curves and trade logs.
Annualised risk-adjusted metrics use DAILY equity returns (not overlapping
3-day trade returns), as required by the proposal.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

TRADING_DAYS = 252


@dataclass
class Trade:
    signal_date: str
    entry_date: str
    exit_date: str
    direction: str   # "BUY" / "SELL"
    lots: float
    entry_price: float
    exit_price: float
    gross_pnl: float
    cost: float
    net_pnl: float
    pnl_pct: float   # net pnl / entry notional
    risk_state: str
    rejected: bool = False
    reject_reason: str = ""


def _annualized_return(total_return: float, days: int) -> float:
    if days <= 0:
        return 0.0
    return (1.0 + total_return) ** (TRADING_DAYS / days) - 1.0


def _max_drawdown(equity: np.ndarray) -> tuple[float, int]:
    """Returns (max_drawdown, drawdown_duration_days)."""
    if len(equity) == 0:
        return 0.0, 0
    running_max = np.maximum.accumulate(equity)
    dd = (running_max - equity) / running_max
    mdd = float(dd.max()) if len(dd) else 0.0
    # duration: longest stretch below running max
    dur = 0
    best = 0
    in_dd = False
    for v in dd:
        if v > 1e-12:
            in_dd = True
            dur += 1
            best = max(best, dur)
        else:
            dur = 0
            in_dd = False
    return mdd, best


def compute_trade_metrics(trades: list[Trade]) -> dict:
    """Aggregate trade-level metrics."""
    if not trades:
        return {
            "n_trades": 0, "n_buy": 0, "n_sell": 0, "n_hold": 0,
            "n_rejected": 0, "win_rate": 0.0, "profit_factor": 0.0,
            "avg_trade_return": 0.0, "avg_trade_pnl": 0.0,
            "gross_pnl": 0.0, "net_pnl": 0.0, "total_costs": 0.0,
            "gross_return": 0.0, "win_trades": 0, "loss_trades": 0,
        }
    wins = [t for t in trades if t.net_pnl > 0]
    losses = [t for t in trades if t.net_pnl < 0]
    gross_profit = sum(t.net_pnl for t in wins)
    gross_loss = abs(sum(t.net_pnl for t in losses))
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else (float("inf") if gross_profit > 0 else 0.0)
    total_costs = sum(t.cost for t in trades)
    returns = [t.pnl_pct for t in trades]
    return {
        "n_trades": len(trades),
        "n_buy": sum(1 for t in trades if t.direction == "BUY"),
        "n_sell": sum(1 for t in trades if t.direction == "SELL"),
        "win_rate": len(wins) / len(trades),
        "profit_factor": profit_factor,
        "avg_trade_return": float(np.mean(returns)),
        "avg_trade_pnl": float(np.mean([t.net_pnl for t in trades])),
        "gross_pnl": float(sum(t.gross_pnl for t in trades)),
        "net_pnl": float(sum(t.net_pnl for t in trades)),
        "total_costs": float(total_costs),
        "gross_return": float(np.sum(returns)),
        "win_trades": len(wins),
        "loss_trades": len(losses),
    }


def compute_equity_metrics(equity_curve: pd.Series,
                           trades: list[Trade],
                           initial_capital: float,
                           risk_free_daily: float = 0.0,
                           cost_model_name: str = "base") -> dict:
    """Account-level metrics from the daily equity curve."""
    equity = equity_curve.values.astype(float)
    if len(equity) < 2:
        return {}

    daily_ret = np.diff(equity) / equity[:-1]
    daily_ret = daily_ret[np.isfinite(daily_ret)]

    total_return = equity[-1] / equity[0] - 1.0
    n_days = len(equity) - 1
    ann_return = _annualized_return(total_return, n_days)

    vol_daily = float(np.std(daily_ret, ddof=1)) if len(daily_ret) > 1 else 0.0
    vol_annualized = vol_daily * math.sqrt(TRADING_DAYS)

    excess = daily_ret - risk_free_daily
    downside = excess[excess < 0]
    downside_std = float(np.std(downside, ddof=1)) if len(downside) > 1 else 0.0

    sharpe = (float(np.mean(excess)) / vol_daily * math.sqrt(TRADING_DAYS)) if vol_daily > 0 else 0.0
    sortino = (float(np.mean(excess)) / downside_std * math.sqrt(TRADING_DAYS)) if downside_std > 0 else 0.0

    mdd, mdd_duration = _max_drawdown(equity)

    # time in market: fraction of days with at least one open position (proxy via trades)
    net_return = total_return  # equity curve already net of costs

    return {
        "cumulative_return": float(total_return),
        "annualized_return": float(ann_return),
        "realized_volatility": float(vol_annualized),
        "sharpe_ratio": float(sharpe),
        "sortino_ratio": float(sortino),
        "max_drawdown": float(mdd),
        "max_drawdown_duration": int(mdd_duration),
        "net_return": float(net_return),
        "gross_return": float(total_return),  # equity curve is net; gross tracked separately
        "initial_capital": float(initial_capital),
        "final_equity": float(equity[-1]),
        "n_days": int(n_days),
    }


def compute_all_metrics(equity_curve: pd.Series,
                        trades: list[Trade],
                        initial_capital: float,
                        hold_signals: int = 0,
                        risk_state_counts: dict | None = None,
                        rejected_signals: int = 0,
                        cost_model_name: str = "base",
                        risk_free_daily: float = 0.0) -> dict:
    """Combined account + trade metrics."""
    m = compute_equity_metrics(equity_curve, trades, initial_capital,
                               risk_free_daily=risk_free_daily,
                               cost_model_name=cost_model_name)
    t = compute_trade_metrics(trades)
    m.update(t)
    m["n_hold_signals"] = int(hold_signals)
    m["signals_rejected_by_risk"] = int(rejected_signals)
    m["risk_state_distribution"] = risk_state_counts or {}
    m["cost_scenario"] = cost_model_name
    m["time_in_market_days"] = int(sum(1 for _ in equity_curve))  # placeholder; set by caller
    return m
