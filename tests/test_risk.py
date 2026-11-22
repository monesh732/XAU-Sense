"""
Risk module unit tests — AI Gold Trading FYP (proposal Section 4.4 / Phase 13).
Synthetic inputs only; never represented as market predictions.
"""
import math

import numpy as np
import pandas as pd
import pytest

from risk.risk_engine import (
    RiskConfig, RiskEngine, vol_20, log_returns, fit_risk_thresholds,
    assign_risk_state, exposure_multiplier, size_position, annualize_vol,
)


# --------------------------------------------------------------------------- realised volatility
def test_log_returns_first_nan():
    close = pd.Series([100.0, 101.0, 102.0])
    lr = log_returns(close)
    assert pd.isna(lr.iloc[0])
    assert np.isclose(lr.iloc[1], math.log(101 / 100))


def test_vol_20_warmup():
    close = pd.Series(100 * np.exp(np.cumsum(np.random.default_rng(0).normal(0, 0.01, 50))))
    v = vol_20(close)
    assert v.isna().sum() == 20  # min_periods=20 -> first 19 NaN + index 0
    assert v.iloc[20] > 0


def test_annualize():
    assert np.isclose(annualize_vol(0.01, 252), 0.01 * math.sqrt(252))


# --------------------------------------------------------------------------- thresholds
def test_fit_thresholds_order_and_range():
    rng = np.random.default_rng(1)
    vol = pd.Series(rng.uniform(0.005, 0.04, 500))
    lo, hi = fit_risk_thresholds(vol)
    assert 0 < lo < hi
    assert 0.005 < lo < 0.04
    assert 0.005 < hi < 0.04


def test_fit_thresholds_insufficient_data():
    with pytest.raises(ValueError):
        fit_risk_thresholds(pd.Series([0.01, 0.02]))


# --------------------------------------------------------------------------- risk states
def test_risk_state_boundaries():
    lo, hi = 0.01, 0.02
    assert assign_risk_state(0.005, lo, hi) == "LOW"
    assert assign_risk_state(0.01, lo, hi) == "LOW"       # at-or-below lo -> LOW
    assert assign_risk_state(0.015, lo, hi) == "MEDIUM"
    assert assign_risk_state(0.02, lo, hi) == "MEDIUM"    # at-or-below hi -> MEDIUM
    assert assign_risk_state(0.025, lo, hi) == "HIGH"
    assert assign_risk_state(float("nan"), lo, hi) == "HIGH"   # fail-safe
    assert assign_risk_state(None, lo, hi) == "HIGH"          # fail-safe


def test_exposure_multiplier():
    m = {"LOW": 1.0, "MEDIUM": 0.5, "HIGH": 0.0}
    assert exposure_multiplier("LOW", m) == 1.0
    assert exposure_multiplier("MEDIUM", m) == 0.5
    assert exposure_multiplier("HIGH", m) == 0.0
    assert exposure_multiplier("UNKNOWN", m) == 0.0   # fail-safe


# --------------------------------------------------------------------------- position sizing
def test_size_position_low_risk_allowed():
    cfg = RiskConfig()
    eng = RiskEngine(cfg)
    eng.fit_thresholds(pd.Series(np.random.uniform(0.005, 0.03, 300)))
    res = size_position(equity=10000, price=2000, vol_20_daily=0.005,
                        risk_state="LOW", config=cfg)
    assert res.trade_allowed
    assert res.lots > 0
    assert res.risk_state == "LOW"


def test_size_position_high_risk_hold():
    cfg = RiskConfig()
    res = size_position(equity=10000, price=2000, vol_20_daily=0.05,
                        risk_state="HIGH", config=cfg)
    assert not res.trade_allowed
    assert res.lots == 0
    assert "HIGH_VOLATILITY" in res.reason or res.reason.startswith("state=HIGH")


def test_size_position_invalid_equity():
    cfg = RiskConfig()
    res = size_position(equity=0, price=2000, vol_20_daily=0.005,
                        risk_state="LOW", config=cfg)
    assert not res.trade_allowed
    assert res.lots == 0
    assert "INVALID_INPUT" in res.reason


def test_size_position_invalid_vol():
    cfg = RiskConfig()
    eng = RiskEngine(cfg)
    eng.fit_thresholds(pd.Series(np.random.uniform(0.005, 0.03, 300)))
    res = size_position(equity=10000, price=2000, vol_20_daily=float("nan"),
                        risk_state="LOW", config=cfg)
    assert not res.trade_allowed
    assert res.lots == 0


def test_size_position_aggregate_cap():
    cfg = RiskConfig(max_aggregate_exposure=0.10)  # $1,000 max on $10,000
    res = size_position(equity=10000, price=2000, vol_20_daily=0.005,
                        risk_state="LOW", config=cfg,
                        current_aggregate_notional=1000)  # already at cap
    assert not res.trade_allowed
    assert res.lots == 0


def test_size_position_rounds_down_to_step():
    cfg = RiskConfig(lot_step=0.01, min_lot=0.01, max_lot=100,
                     risk_budget_per_trade=0.5, max_position_exposure=1.0,
                     max_aggregate_exposure=1.0, margin_requirement=0.0)
    eng = RiskEngine(cfg)
    eng.fit_thresholds(pd.Series([0.005] * 300))
    res = size_position(equity=100000, price=2000, vol_20_daily=0.005,
                        risk_state="LOW", config=cfg)
    # lots rounded down to 0.01 step
    assert res.lots >= 0
    assert abs(res.lots * 100 - round(res.lots * 100)) < 1e-9


def test_risk_engine_require_frozen():
    eng = RiskEngine(RiskConfig())
    with pytest.raises(RuntimeError):
        eng.require_frozen()


def test_risk_engine_assess():
    eng = RiskEngine(RiskConfig())
    eng.fit_thresholds(pd.Series(np.random.uniform(0.005, 0.03, 300)))
    a = eng.assess(equity=10000, price=2000, vol_20_daily=0.005,
                   current_aggregate_notional=0)
    assert a.state in ("LOW", "MEDIUM", "HIGH")
    assert a.vol_annualized >= 0
