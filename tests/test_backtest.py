"""
Backtest unit tests — AI Gold Trading FYP (proposal Section 10 / Phase 13).
Synthetic inputs only; never represented as market predictions.
"""
import math

import pandas as pd
import numpy as np

from backtest.engine import run_backtest, CONTRACT_MULTIPLIER
from backtest.cost_model import CostModel
from decision.decision_engine import DecisionConfig
from risk.risk_engine import RiskEngine, RiskConfig, fit_risk_thresholds


def _df(n=12):
    dates = pd.bdate_range("2024-01-02", periods=n)
    close = pd.Series(2000 + np.arange(n) * 1.0, index=dates)
    open_ = close - 0.1
    df = pd.DataFrame({
        "open": open_, "high": close + 1, "low": close - 1, "close": close,
        "bt_entry_open_t1": open_.shift(-1), "bt_exit_close_t3": close.shift(-3),
        "vol_20": 0.01, "p_up": 0.9,
    })
    return df.dropna(subset=["bt_entry_open_t1", "bt_exit_close_t3"])


def _engine():
    eng = RiskEngine(RiskConfig())
    eng.fit_thresholds(pd.Series([0.01] * 100))
    eng.lo_threshold, eng.hi_threshold = 0.005, 0.02
    eng._frozen = True
    return eng


def test_backtest_executes_and_records_trades():
    df = _df()
    eng = _engine()
    cfg = DecisionConfig(confidence_threshold=0.5, risk_gating_enabled=True,
                         execution_authorized=False)
    res = run_backtest(df, eng, cfg)
    assert len(res["trades"]) > 0
    assert res["equity_curve"] is not None
    assert len(res["equity_curve"]) == len(df)
    for t in res["trades"]:
        assert t.direction in ("BUY", "SELL")
        assert t.entry_price > 0 and t.exit_price > 0
        assert math.isfinite(t.net_pnl)


def test_backtest_pnl_sign_correct():
    # price rises every day -> BUY trades profitable
    df = _df()
    eng = _engine()
    cfg = DecisionConfig(confidence_threshold=0.5, risk_gating_enabled=True,
                         execution_authorized=False)
    res = run_backtest(df, eng, cfg)
    for t in res["trades"]:
        assert t.gross_pnl > 0, f"expected profitable BUY in rising market, got {t.gross_pnl}"
        assert t.net_pnl == t.gross_pnl - t.cost


def test_backtest_holds_when_risk_blocks():
    df = _df()
    eng = _engine()
    eng.lo_threshold, eng.hi_threshold = 0.001, 0.002  # vol=0.01 -> HIGH
    eng._frozen = True
    cfg = DecisionConfig(confidence_threshold=0.5, risk_gating_enabled=True,
                         execution_authorized=False)
    res = run_backtest(df, eng, cfg)
    assert len(res["trades"]) == 0  # HIGH risk blocks all


def test_backtest_costs_deducted():
    df = _df()
    eng = _engine()
    cfg = DecisionConfig(confidence_threshold=0.5, risk_gating_enabled=True,
                         execution_authorized=False)
    cost = CostModel(spread_price=0.05, slippage_price=0.02, commission_per_lot=0.0)
    res = run_backtest(df, eng, cfg, cost_model=cost)
    for t in res["trades"]:
        assert t.cost > 0
    assert res["metrics"]["total_transaction_costs"] > 0


def test_backtest_metrics_keys():
    df = _df()
    eng = _engine()
    cfg = DecisionConfig(confidence_threshold=0.5, risk_gating_enabled=True,
                         execution_authorized=False)
    res = run_backtest(df, eng, cfg)
    m = res["metrics"]
    for key in ["cumulative_return", "sharpe_ratio", "sortino_ratio", "max_drawdown",
                "n_trades", "win_rate", "total_transaction_costs"]:
        assert key in m, f"missing metric {key}"


def test_backtest_no_trades_edge():
    # empty-ish df: no tradable signals -> no crash
    dates = pd.bdate_range("2024-01-02", periods=3)
    df = pd.DataFrame({
        "open": pd.Series([2000.0]*3, index=dates), "close": pd.Series([2000.0]*3, index=dates),
        "bt_entry_open_t1": pd.Series([np.nan]*3, index=dates),
        "bt_exit_close_t3": pd.Series([np.nan]*3, index=dates),
        "vol_20": pd.Series([0.01]*3, index=dates), "p_up": pd.Series([0.9]*3, index=dates),
    })
    eng = _engine()
    cfg = DecisionConfig(confidence_threshold=0.5, risk_gating_enabled=True,
                         execution_authorized=False)
    res = run_backtest(df, eng, cfg)
    assert len(res["trades"]) == 0
