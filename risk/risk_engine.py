"""
Risk estimation layer — AI Gold Trading FYP (proposal Section 4.4 / Phase 4).

Provides:
  * realised volatility (20-day rolling std of daily log returns)
  * frozen 33rd/67th percentile risk thresholds (fit on train+val only)
  * LOW / MEDIUM / HIGH risk-state classification
  * configuration-driven exposure multipliers
  * volatility-based position sizing with per-trade risk budget,
    per-position and aggregate exposure caps, and MT5 lot constraints.

All functions are deterministic and side-effect free so they can be unit-tested
with synthetic inputs. Nothing here is fitted on live/incoming data — thresholds
are frozen before any test-block or deployment evaluation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- configuration
@dataclass(frozen=True)
class RiskConfig:
    """Frozen risk configuration. Set once from validation evidence, never refit on live data."""

    # --- realised volatility ---
    vol_lookback: int = 20              # rolling window for vol_20
    vol_min_periods: int = 20           # min observations for a valid vol
    vol_annualization: int = 252        # trading days per year
    vol_horizon_days: int = 3           # position holding horizon (t+1 -> t+3)

    # --- risk thresholds (33rd / 67th percentile of train+val vol_20) ---
    low_quantile: float = 0.33
    high_quantile: float = 0.67

    # --- exposure policy (configurable; frozen defaults below) ---
    exposure_multipliers: dict = field(default_factory=lambda: {"LOW": 1.0, "MEDIUM": 0.5, "HIGH": 0.0})

    # --- position sizing / risk budget ---
    risk_budget_per_trade: float = 0.01     # estimated ex-ante risk per trade as fraction of equity
    max_position_exposure: float = 0.10     # max notional of one position as fraction of equity
    max_aggregate_exposure: float = 0.20    # max aggregate notional as fraction of equity

    # --- MT5 contract specifications for XAUUSD (broker-specific; verify before demo use) ---
    min_lot: float = 0.01
    max_lot: float = 100.0
    lot_step: float = 0.01
    tick_size: float = 0.01                 # XAUUSD point = 0.01
    # Tick value per 1.0 lot per tick (USD). Set from broker contract spec before demo trading.
    tick_value_per_lot_per_tick: float = 1.0
    margin_requirement: float = 0.05        # initial margin as fraction of notional


# --------------------------------------------------------------------------- realised volatility
def log_returns(close: pd.Series) -> pd.Series:
    """r_t = ln(Close_t / Close_(t-1)). First value is NaN."""
    return np.log(close / close.shift(1))


def rolling_vol(returns: pd.Series, lookback: int = 20, min_periods: int = 20) -> pd.Series:
    """Rolling realised volatility (sample std, ddof=1) of log returns."""
    return returns.rolling(window=lookback, min_periods=min_periods).std(ddof=1)


def vol_20(close: pd.Series, lookback: int = 20, min_periods: int = 20) -> pd.Series:
    """20-day realised volatility of daily log returns (daily units)."""
    return rolling_vol(log_returns(close), lookback=lookback, min_periods=min_periods)


def annualize_vol(vol_daily: float | pd.Series, trading_days: int = 252) -> float | pd.Series:
    return vol_daily * math.sqrt(trading_days)


# --------------------------------------------------------------------------- risk thresholds
def fit_risk_thresholds(vol_train_val: pd.Series,
                        low_quantile: float = 0.33,
                        high_quantile: float = 0.67) -> tuple[float, float]:
    """33rd / 67th percentile of vol_20 from training(+validation) data ONLY.

    Returns (lo, hi). Raises ValueError if insufficient data.
    """
    v = vol_train_val.dropna()
    if len(v) < 10:
        raise ValueError(f"Insufficient volatility observations to fit thresholds: {len(v)}")
    lo = float(v.quantile(low_quantile))
    hi = float(v.quantile(high_quantile))
    # deterministic tie handling: ensure lo <= hi
    if hi < lo:
        lo, hi = hi, lo
    return lo, hi


# --------------------------------------------------------------------------- risk state
RISK_STATES = ("LOW", "MEDIUM", "HIGH")


def assign_risk_state(vol_value: float | pd.Series, lo: float, hi: float) -> str | pd.Series:
    """Classify volatility into LOW/MEDIUM/HIGH.

    LOW   : vol <= lo
    MEDIUM: lo < vol <= hi
    HIGH  : vol > hi
    Invalid / NaN volatility -> HIGH (fail-safe: no new exposure).
    """
    def _single(v: float) -> str:
        if v is None or (isinstance(v, float) and math.isnan(v)) or v < 0:
            return "HIGH"
        if v <= lo:
            return "LOW"
        if v <= hi:
            return "MEDIUM"
        return "HIGH"

    if isinstance(vol_value, pd.Series):
        return vol_value.map(lambda v: _single(v))
    return _single(vol_value)


def exposure_multiplier(state: str, multipliers: dict) -> float:
    """Return exposure multiplier for a risk state. UNKNOWN state -> 0.0 (fail-safe)."""
    return float(multipliers.get(state, 0.0))


# --------------------------------------------------------------------------- position sizing
@dataclass
class PositionSizeResult:
    lots: float
    notional: float               # lots * price (approx position value)
    estimated_risk_amount: float  # USD, ex-ante estimated adverse move over horizon
    exposure_used: float          # notional / equity
    risk_state: str
    exposure_multiplier: float
    reason: str
    trade_allowed: bool


def round_down_to_step(value: float, step: float) -> float:
    if step <= 0:
        return value
    return math.floor(value / step) * step


def size_position(
    equity: float,
    price: float,
    vol_20_daily: float,
    risk_state: str,
    config: RiskConfig,
    current_aggregate_notional: float = 0.0,
) -> PositionSizeResult:
    """Compute recommended lot size for a new position.

    Constraints applied (all must pass, lots rounded DOWN to lot_step):
      1. risk state multiplier (HIGH -> 0 lots)
      2. per-trade estimated risk budget: est_adverse_move * lots <= risk_budget * equity
      3. per-position exposure cap: lots * price <= max_position_exposure * equity
      4. aggregate exposure cap: current + new <= max_aggregate_exposure * equity
      5. broker min/max lot and lot step
      6. margin check: lots * price * margin_requirement <= equity

    If the minimum allowed lot exceeds any budget, returns lots=0 (HOLD).
    """
    multipliers = config.exposure_multipliers
    state = risk_state if risk_state in RISK_STATES else "HIGH"
    mult = exposure_multiplier(state, multipliers)

    reason_parts = [f"state={state}", f"multiplier={mult}"]

    # Fail-safe: invalid inputs
    if equity is None or equity <= 0 or not math.isfinite(equity):
        return PositionSizeResult(0.0, 0.0, 0.0, 0.0, "HIGH", 0.0,
                                  "INVALID_INPUT: equity invalid", False)
    if price is None or price <= 0 or not math.isfinite(price):
        return PositionSizeResult(0.0, 0.0, 0.0, 0.0, "HIGH", 0.0,
                                  "INVALID_INPUT: price invalid", False)
    vol = vol_20_daily if (vol_20_daily is not None and math.isfinite(vol_20_daily) and vol_20_daily >= 0) else None

    # HIGH risk -> no new exposure (fail-safe)
    if state == "HIGH" or mult <= 0:
        return PositionSizeResult(0.0, 0.0, 0.0, 0.0, state, mult,
                                  "HIGH_VOLATILITY: no new exposure", False)

    # --- estimated adverse move over holding horizon (ex-ante risk per lot) ---
    # price * vol_daily * sqrt(horizon) gives approx adverse move per unit over horizon
    if vol is None or vol <= 0:
        # insufficient volatility history -> fail-safe, no trade
        return PositionSizeResult(0.0, 0.0, 0.0, 0.0, state, mult,
                                  "INSUFFICIENT_HISTORY: volatility invalid", False)
    est_adverse_move_per_unit = price * vol * math.sqrt(config.vol_horizon_days)
    # per-lot estimated risk amount (USD) — treat 1 lot ≈ 1 unit notional for sizing;
    # the lot multiplier converts to contract notional via tick value below.
    est_risk_per_lot = est_adverse_move_per_unit * config.tick_value_per_lot_per_tick

    risk_budget_amount = config.risk_budget_per_trade * equity

    # candidate lots from risk budget
    if est_risk_per_lot <= 0:
        lots_by_risk = config.max_lot
    else:
        lots_by_risk = risk_budget_amount / est_risk_per_lot

    # candidate lots from per-position exposure cap
    max_position_notional = config.max_position_exposure * equity
    lots_by_position = max_position_notional / price

    # candidate lots from aggregate exposure cap
    max_aggregate_notional = config.max_aggregate_exposure * equity
    remaining_aggregate = max_aggregate_notional - current_aggregate_notional
    lots_by_aggregate = remaining_aggregate / price

    # candidate lots from margin
    lots_by_margin = equity * config.margin_requirement / price if config.margin_requirement > 0 else config.max_lot

    # apply exposure multiplier to the risk-based size (policy reduction)
    lots = lots_by_risk * mult
    lots = min(lots, lots_by_position, lots_by_aggregate, lots_by_margin, config.max_lot)
    lots = max(lots, 0.0)
    lots = round_down_to_step(lots, config.lot_step)

    # enforce minimum lot
    if lots < config.min_lot:
        return PositionSizeResult(0.0, 0.0, 0.0, 0.0, state, mult,
                                  "RISK_BUDGET_EXCEEDED: min lot > budget", False)

    notional = lots * price
    est_risk_amount = lots * est_risk_per_lot
    exposure_used = notional / equity

    # final margin / aggregate sanity
    if notional * config.margin_requirement > equity:
        return PositionSizeResult(0.0, 0.0, 0.0, 0.0, state, mult,
                                  "RISK_BUDGET_EXCEEDED: margin", False)
    if current_aggregate_notional + notional > max_aggregate_notional + 1e-9:
        return PositionSizeResult(0.0, 0.0, 0.0, 0.0, state, mult,
                                  "EXPOSURE_LIMIT_REACHED: aggregate", False)

    return PositionSizeResult(
        lots=lots, notional=notional, estimated_risk_amount=est_risk_amount,
        exposure_used=exposure_used, risk_state=state, exposure_multiplier=mult,
        reason="OK", trade_allowed=True,
    )


# --------------------------------------------------------------------------- convenience: end-to-end risk assessment
@dataclass
class RiskAssessment:
    state: str
    vol_20: float
    vol_annualized: float
    lo_threshold: float
    hi_threshold: float
    exposure_multiplier: float
    position: PositionSizeResult


class RiskEngine:
    """Holds frozen thresholds and config; assesses risk + sizes positions."""

    def __init__(self, config: RiskConfig,
                 lo_threshold: Optional[float] = None,
                 hi_threshold: Optional[float] = None):
        self.config = config
        self.lo_threshold = lo_threshold
        self.hi_threshold = hi_threshold
        self._frozen = lo_threshold is not None and hi_threshold is not None

    def fit_thresholds(self, vol_train_val: pd.Series) -> tuple[float, float]:
        lo, hi = fit_risk_thresholds(vol_train_val,
                                     self.config.low_quantile, self.config.high_quantile)
        self.lo_threshold, self.hi_threshold = lo, hi
        self._frozen = True
        return lo, hi

    def require_frozen(self) -> None:
        if not self._frozen or self.lo_threshold is None or self.hi_threshold is None:
            raise RuntimeError("Risk thresholds not fitted/frozen. Call fit_thresholds() on train+val data first.")

    def assess(self, equity: float, price: float, vol_20_daily: float,
               current_aggregate_notional: float = 0.0) -> RiskAssessment:
        self.require_frozen()
        state = assign_risk_state(vol_20_daily, self.lo_threshold, self.hi_threshold)
        mult = exposure_multiplier(state, self.config.exposure_multipliers)
        position = size_position(equity, price, vol_20_daily, state, self.config,
                                 current_aggregate_notional)
        vol_annualized = annualize_vol(vol_20_daily, self.config.vol_annualization) if vol_20_daily else 0.0
        return RiskAssessment(
            state=state, vol_20=vol_20_daily or 0.0, vol_annualized=vol_annualized,
            lo_threshold=self.lo_threshold, hi_threshold=self.hi_threshold,
            exposure_multiplier=mult, position=position,
        )
