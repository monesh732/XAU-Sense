"""
Inference request/response schemas — AI Gold Trading FYP (proposal Section 9 / Phase 9).

Plain dataclass schemas (no external validation library required) so the inference
package stays lightweight and dependency-free beyond numpy/pandas/scikit-learn.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional
from datetime import datetime


@dataclass
class InferenceInput:
    """Inputs needed to produce a fresh inference."""
    h1_csv_path: str
    ext_dir: Optional[str] = None
    as_of: Optional[datetime] = None  # "now" for freshness checks; None = use system time


@dataclass
class InferenceResponse:
    """Structured decision response (proposal Section 9.3 fields)."""
    signal_id: str
    symbol: str
    timeframe: str
    prediction_timestamp_utc: str
    model_version: str
    feature_experiment: str
    p_up: float
    p_down: float
    predicted_direction: str
    current_realized_volatility: float
    vol_annualized: float
    risk_state: str
    confidence_threshold: float
    risk_threshold_lo: float
    risk_threshold_hi: float
    final_decision: str
    exposure_multiplier: float
    recommended_position_size: float
    estimated_risk_amount: float
    decision_reason: str
    expected_entry_session: str
    expected_exit_session: str
    data_freshness: str
    research_status: str
    execution_authorized: bool
    execution_allowed: bool
    # additional inference metadata
    feature_count: int = 0
    feature_schema_hash: Optional[str] = None
    artifact_version: Optional[str] = None
    data_as_of: Optional[str] = None
    data_close_utc: Optional[str] = None
    logs: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        import json
        return json.dumps(self.to_dict(), indent=2, default=str)
