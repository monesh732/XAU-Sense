"""
Decision engine — AI Gold Trading FYP (proposal Section 4.5 / Phase 5).

Deterministic, independently testable BUY / SELL / HOLD decision logic shared by
historical backtesting and production inference.

Inputs: p_up, confidence threshold, volatility, risk state, equity, existing exposure,
risk configuration, data validity.

Rules:
  * BUY  when p_up   > confidence threshold AND risk constraints permit exposure
  * SELL when p_down > confidence threshold AND risk constraints permit exposure
  * HOLD otherwise
  * HIGH risk state -> HOLD / no new exposure (fail-safe)

Reason codes:
  BUY_CONFIDENCE_MET, SELL_CONFIDENCE_MET, LOW_CONFIDENCE, HIGH_VOLATILITY,
  EXPOSURE_LIMIT_REACHED, RISK_BUDGET_EXCEEDED, STALE_DATA, INVALID_INPUT,
  INSUFFICIENT_HISTORY, EXECUTION_DISABLED
"""
from __future__ import annotations

import math
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import pandas as pd

from risk.risk_engine import (
    RiskConfig, RiskEngine, assign_risk_state, exposure_multiplier,
    RISK_STATES, size_position,
)


# --------------------------------------------------------------------------- reason codes
class Reason:
    BUY_CONFIDENCE_MET = "BUY_CONFIDENCE_MET"
    SELL_CONFIDENCE_MET = "SELL_CONFIDENCE_MET"
    LOW_CONFIDENCE = "LOW_CONFIDENCE"
    HIGH_VOLATILITY = "HIGH_VOLATILITY"
    EXPOSURE_LIMIT_REACHED = "EXPOSURE_LIMIT_REACHED"
    RISK_BUDGET_EXCEEDED = "RISK_BUDGET_EXCEEDED"
    STALE_DATA = "STALE_DATA"
    INVALID_INPUT = "INVALID_INPUT"
    INSUFFICIENT_HISTORY = "INSUFFICIENT_HISTORY"
    EXECUTION_DISABLED = "EXECUTION_DISABLED"


BUY = "BUY"
SELL = "SELL"
HOLD = "HOLD"


# --------------------------------------------------------------------------- configuration
@dataclass(frozen=True)
class DecisionConfig:
    """Frozen decision parameters. Set from validation evidence only."""
    confidence_threshold: float = 0.55          # symmetric, > 0.50
    symbol: str = "XAUUSD"
    timeframe: str = "D1"
    holding_horizon_days: int = 3
    risk_config: RiskConfig = field(default_factory=RiskConfig)
    # when False, research decision is produced but demo execution is not authorized
    execution_authorized: bool = False
    # when True (default), risk-state gating (HIGH->HOLD, MEDIUM reduction) applies.
    # When False, runs the prediction-only baseline (confidence threshold only).
    risk_gating_enabled: bool = True
    # max age of the completed D1 candle before considered stale (hours)
    max_data_age_hours: int = 48


# --------------------------------------------------------------------------- output
@dataclass
class DecisionOutput:
    signal_id: str
    symbol: str
    timeframe: str
    prediction_timestamp_utc: str
    model_version: str
    feature_experiment: str
    p_up: float
    p_down: float
    predicted_direction: str          # "UP" / "DOWN"
    current_realized_volatility: float
    risk_state: str
    confidence_threshold: float
    risk_threshold_lo: float
    risk_threshold_hi: float
    final_decision: str               # BUY / SELL / HOLD
    exposure_multiplier: float
    recommended_position_size: float  # lots
    estimated_risk_amount: float      # USD
    decision_reason: str
    expected_entry_session: str
    expected_exit_session: str
    data_freshness: str               # "FRESH" / "STALE" / "UNAVAILABLE"
    research_status: str              # "research" / "deployment"
    execution_authorized: bool
    execution_allowed: bool           # final_decision and execution_authorized

    def to_dict(self):
        from dataclasses import asdict
        return asdict(self)


# --------------------------------------------------------------------------- engine
class DecisionEngine:
    def __init__(self, config: DecisionConfig,
                 risk_engine: Optional[RiskEngine] = None,
                 model_version: str = "v1.0",
                 feature_experiment: str = "A"):
        self.config = config
        self.model_version = model_version
        self.feature_experiment = feature_experiment
        self.risk_engine = risk_engine  # must have frozen thresholds before assessing

    # -- helpers ------------------------------------------------------------
    @staticmethod
    def _entry_exit_sessions(prediction_ts: datetime, horizon: int) -> tuple[str, str]:
        entry = prediction_ts.replace(hour=0, minute=0, second=0, microsecond=0)
        # entry at next available session open (t+1); exit at t+3 close
        from datetime import timedelta
        entry = entry + pd.Timedelta(days=1)
        exit_ = entry + pd.Timedelta(days=horizon - 1)
        return (entry.strftime("%Y-%m-%d"), exit_.strftime("%Y-%m-%d"))

    def _validate(self, p_up: float, equity: Optional[float], data_freshness: str) -> Optional[str]:
        if data_freshness == "UNAVAILABLE":
            return Reason.INVALID_INPUT
        if data_freshness == "STALE":
            return Reason.STALE_DATA
        if p_up is None or not math.isfinite(p_up) or not (0.0 <= p_up <= 1.0):
            return Reason.INVALID_INPUT
        if equity is None or not math.isfinite(equity) or equity <= 0:
            return Reason.INVALID_INPUT
        return None

    # -- main ---------------------------------------------------------------
    def decide(self, p_up: float, price: float, vol_20_daily: Optional[float],
               risk_state: Optional[str], equity: float,
               current_aggregate_notional: float = 0.0,
               data_freshness: str = "FRESH",
               prediction_ts: Optional[datetime] = None) -> DecisionOutput:
        """Evaluate market and prediction inputs to produce a deterministic BUY/SELL/HOLD decision.

        Args:
            p_up: Model predicted probability that price closes higher at t+3.
            price: Current spot price in USD (used for lot sizing).
            vol_20_daily: 20-day daily realized volatility of log returns.
            risk_state: Realized volatility regime ('LOW', 'MEDIUM', or 'HIGH').
            equity: Account equity in USD for risk budgeting and lot sizing.
            current_aggregate_notional: Existing open position notional in USD.
            data_freshness: Freshness classification ('FRESH', 'STALE', or 'UNAVAILABLE').
            prediction_ts: Optional observation timestamp (defaults to current UTC time).

        Returns:
            DecisionOutput: Structured output containing final decision, recommended lots,
                            exposure multiplier, and audit reason code.
        """
        p_down = 1.0 - p_up
        predicted_direction = "UP" if p_up >= p_down else "DOWN"
        prediction_ts = prediction_ts or datetime.now(timezone.utc)
        entry, exit_ = self._entry_exit_sessions(prediction_ts,
                                                 self.config.holding_horizon_days)

        # --- input validation ---
        invalid_reason = self._validate(p_up, equity, data_freshness)
        if invalid_reason:
            return self._output(HOLD, p_up, p_down, predicted_direction,
                                vol_20_daily or 0.0, risk_state or "HIGH",
                                invalid_reason, entry, exit_, data_freshness)

        # --- stale data (allowed to produce a research HOLD, flagged) ---
        if data_freshness == "STALE":
            return self._output(HOLD, p_up, p_down, predicted_direction,
                                vol_20_daily, risk_state or "HIGH",
                                Reason.STALE_DATA, entry, exit_, data_freshness)

        # --- risk state must be known; missing -> fail-safe HIGH ---
        state = risk_state if risk_state in ("LOW", "MEDIUM", "HIGH") else "HIGH"
        if risk_state is None:
            state = "HIGH"
            vol_20_daily = vol_20_daily if vol_20_daily is not None else 0.0
        # Prediction-only baseline: disable risk-state gating entirely (treat all as LOW)
        if not self.config.risk_gating_enabled:
            state = "LOW"

        # --- confidence check ---
        conf = self.config.confidence_threshold
        prob = p_up if predicted_direction == "UP" else p_down
        if prob <= conf:
            return self._output(HOLD, p_up, p_down, predicted_direction,
                                vol_20_daily, state, Reason.LOW_CONFIDENCE,
                                entry, exit_, data_freshness)

        # --- HIGH risk -> no new exposure (only when risk gating is enabled) ---
        if self.config.risk_gating_enabled and state == "HIGH":
            return self._output(HOLD, p_up, p_down, predicted_direction,
                                vol_20_daily, state, Reason.HIGH_VOLATILITY,
                                entry, exit_, data_freshness)

        # --- risk-aware position sizing (exposure + risk budget + caps) ---
        if self.risk_engine is None or not self.risk_engine._frozen:
            return self._output(HOLD, p_up, p_down, predicted_direction,
                                vol_20_daily, state,
                                Reason.INSUFFICIENT_HISTORY, entry, exit_, data_freshness)

        position = size_position(equity, price, vol_20_daily, state,
                                 self.config.risk_config,
                                 current_aggregate_notional)

        if not position.trade_allowed:
            reason = position.reason
            if "EXPOSURE_LIMIT_REACHED" in reason:
                reason = Reason.EXPOSURE_LIMIT_REACHED
            elif "RISK_BUDGET_EXCEEDED" in reason:
                reason = Reason.RISK_BUDGET_EXCEEDED
            else:
                reason = Reason.RISK_BUDGET_EXCEEDED
            return self._output(HOLD, p_up, p_down, predicted_direction,
                                vol_20_daily, state, reason, entry, exit_, data_freshness,
                                lots=position.lots, risk_amount=position.estimated_risk_amount,
                                mult=position.exposure_multiplier)

        # --- signal direction ---
        if predicted_direction == "UP":
            decision = BUY
            reason = Reason.BUY_CONFIDENCE_MET
        else:
            decision = SELL
            reason = Reason.SELL_CONFIDENCE_MET

        return self._output(decision, p_up, p_down, predicted_direction,
                            vol_20_daily, state, reason, entry, exit_, data_freshness,
                            lots=position.lots, risk_amount=position.estimated_risk_amount,
                            mult=position.exposure_multiplier)

    # -- internals ----------------------------------------------------------
    def _ref_price(self, p_up: float, vol: float) -> float:
        """Reference price for sizing. Caller should pass the live price; here we
        use a placeholder of 2000 (XAUUSD approx) sized purely for risk math."""
        return 2000.0

    def _output(self, decision, p_up, p_down, direction, vol, state, reason,
                entry, exit_, data_freshness, lots=0.0, risk_amount=0.0, mult=0.0):
        conf = self.config.confidence_threshold
        p_down = 1.0 - p_up
        exec_allowed = (decision != HOLD) and self.config.execution_authorized
        return DecisionOutput(
            signal_id=str(uuid.uuid4()),
            symbol=self.config.symbol,
            timeframe=self.config.timeframe,
            prediction_timestamp_utc=datetime.now(timezone.utc).isoformat(),
            model_version=self.model_version,
            feature_experiment=self.feature_experiment,
            p_up=float(p_up), p_down=float(p_down),
            predicted_direction=direction,
            current_realized_volatility=float(vol),
            risk_state=state,
            confidence_threshold=float(conf),
            risk_threshold_lo=(self.risk_engine.lo_threshold if self.risk_engine and self.risk_engine.lo_threshold is not None else 0.0),
            risk_threshold_hi=(self.risk_engine.hi_threshold if self.risk_engine and self.risk_engine.hi_threshold is not None else 0.0),
            final_decision=decision,
            exposure_multiplier=float(mult),
            recommended_position_size=float(lots),
            estimated_risk_amount=float(risk_amount),
            decision_reason=reason,
            expected_entry_session=entry,
            expected_exit_session=exit_,
            data_freshness=data_freshness,
            research_status="deployment" if self.config.execution_authorized else "research",
            execution_authorized=bool(self.config.execution_authorized),
            execution_allowed=bool(exec_allowed),
        )


# --------------------------------------------------------------------------- threshold selection (validation-only)
def select_confidence_threshold(val_probs: list[float], val_outcomes: list[int],
                                candidates=(0.52, 0.55, 0.60, 0.65),
                                min_val_trades: int = 10) -> float:
    """Choose a symmetric confidence threshold from a predefined validation-only space.

    Preference: highest candidate that still yields >= min_val_trades signals on the
    validation set; ties broken by higher threshold (more conservative).
    This is computed on VALIDATION data only, never on test data.
    """
    val_probs = [float(p) for p in val_probs]
    val_outcomes = [int(o) for o in val_outcomes]
    best = candidates[0]
    best_signals = 0
    for c in sorted(candidates):
        signals = sum(1 for p in val_probs if max(p, 1 - p) > c)
        if signals >= min_val_trades:
            best = c
            best_signals = signals
    return best
