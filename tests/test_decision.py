"""
Decision engine unit tests — AI Gold Trading FYP (proposal Section 4.5 / Phase 13).
Synthetic inputs only; never represented as market predictions.
SELL branch is explicitly demonstrated with controlled inputs.
"""
import math

import numpy as np
import pandas as pd
import pytest

from decision.decision_engine import (
    DecisionEngine, DecisionConfig, BUY, SELL, HOLD, Reason,
)
from risk.risk_engine import RiskEngine, RiskConfig, fit_risk_thresholds


@pytest.fixture
def engine():
    train_vol = pd.Series(np.random.uniform(0.005, 0.03, 500))
    re = RiskEngine(RiskConfig())
    re.fit_thresholds(train_vol)
    cfg = DecisionConfig(confidence_threshold=0.55, execution_authorized=False)
    return DecisionEngine(cfg, risk_engine=re, model_version="v1", feature_experiment="A")


def _decide(engine, p_up, price=2000.0, vol=0.008, state="LOW", equity=10000.0,
            freshness="FRESH"):
    return engine.decide(p_up=p_up, price=price, vol_20_daily=vol, risk_state=state,
                         equity=equity, data_freshness=freshness)


# --------------------------------------------------------------------------- BUY / SELL branches
def test_buy_in_low_risk(engine):
    o = _decide(engine, p_up=0.80, state="LOW")
    assert o.final_decision == BUY
    assert o.decision_reason == Reason.BUY_CONFIDENCE_MET
    assert o.execution_allowed is False
    assert o.predicted_direction == "UP"


def test_sell_in_low_risk(engine):
    """SELL branch works with controlled synthetic input."""
    o = _decide(engine, p_up=0.15, state="LOW")
    assert o.final_decision == SELL
    assert o.decision_reason == Reason.SELL_CONFIDENCE_MET
    assert o.predicted_direction == "DOWN"
    assert o.p_down == 0.85


def test_buy_in_medium_risk(engine):
    o = _decide(engine, p_up=0.80, state="MEDIUM")
    assert o.final_decision == BUY


def test_sell_in_medium_risk(engine):
    o = _decide(engine, p_up=0.20, state="MEDIUM")
    assert o.final_decision == SELL


# --------------------------------------------------------------------------- HOLD branches
def test_high_risk_hold(engine):
    o = _decide(engine, p_up=0.90, state="HIGH")
    assert o.final_decision == HOLD
    assert o.decision_reason == Reason.HIGH_VOLATILITY
    assert o.recommended_position_size == 0


def test_low_confidence_hold(engine):
    o = _decide(engine, p_up=0.60, state="LOW")   # 0.60 > 0.55 -> BUY actually
    # 0.60 exceeds threshold so this is BUY; use 0.54 for low confidence
    o2 = _decide(engine, p_up=0.54, state="LOW")
    assert o2.final_decision == HOLD
    assert o2.decision_reason == Reason.LOW_CONFIDENCE


def test_confidence_threshold_boundary(engine):
    # p_up == threshold (0.55) -> not strictly greater -> HOLD
    o = _decide(engine, p_up=0.55, state="LOW")
    assert o.final_decision == HOLD
    assert o.decision_reason == Reason.LOW_CONFIDENCE


def test_exact_threshold_plus_epsilon_buy(engine):
    o = _decide(engine, p_up=0.550001, state="LOW")
    assert o.final_decision == BUY


# --------------------------------------------------------------------------- invalid / stale inputs
def test_stale_data(engine):
    o = _decide(engine, p_up=0.90, freshness="STALE")
    assert o.final_decision == HOLD
    assert o.decision_reason == Reason.STALE_DATA


def test_invalid_p_up(engine):
    o = _decide(engine, p_up=1.5)
    assert o.final_decision == HOLD
    assert o.decision_reason == Reason.INVALID_INPUT

    o2 = _decide(engine, p_up=-0.1)
    assert o2.final_decision == HOLD
    assert o2.decision_reason == Reason.INVALID_INPUT


def test_invalid_equity(engine):
    o = _decide(engine, p_up=0.90, equity=0)
    assert o.final_decision == HOLD
    assert o.decision_reason == Reason.INVALID_INPUT


def test_insufficient_history_no_risk_engine():
    cfg = DecisionConfig(confidence_threshold=0.55)
    eng = DecisionEngine(cfg, risk_engine=None)
    o = eng.decide(p_up=0.90, price=2000.0, vol_20_daily=0.008, risk_state="LOW",
                   equity=10000.0, data_freshness="FRESH")
    assert o.final_decision == HOLD
    assert o.decision_reason == Reason.INSUFFICIENT_HISTORY


# --------------------------------------------------------------------------- output structure
def test_output_structure(engine):
    o = _decide(engine, p_up=0.80, state="LOW")
    required = ["signal_id", "symbol", "timeframe", "prediction_timestamp_utc",
                "model_version", "feature_experiment", "p_up", "p_down",
                "predicted_direction", "current_realized_volatility", "risk_state",
                "confidence_threshold", "risk_threshold_lo", "risk_threshold_hi",
                "final_decision", "exposure_multiplier", "recommended_position_size",
                "estimated_risk_amount", "decision_reason", "expected_entry_session",
                "expected_exit_session", "data_freshness", "research_status",
                "execution_authorized", "execution_allowed"]
    d = o.to_dict()
    for k in required:
        assert k in d, f"missing field {k}"
    assert d["symbol"] == "XAUUSD"
    assert d["timeframe"] == "D1"
    assert abs(d["p_up"] + d["p_down"] - 1.0) < 1e-9


# --------------------------------------------------------------------------- execution authorization separation
def test_research_vs_execution(engine):
    o = _decide(engine, p_up=0.90, state="LOW")
    assert o.research_status == "research"
    assert o.execution_authorized is False
    assert o.execution_allowed is False

    cfg2 = DecisionConfig(confidence_threshold=0.55, execution_authorized=True)
    eng2 = DecisionEngine(cfg2, risk_engine=engine.risk_engine,
                          model_version="v1", feature_experiment="A")
    o2 = eng2.decide(p_up=0.90, price=2000.0, vol_20_daily=0.008, risk_state="LOW",
                     equity=10000.0, data_freshness="FRESH")
    assert o2.research_status == "deployment"
    assert o2.execution_authorized is True
    assert o2.execution_allowed is True
