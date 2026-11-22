"""
Production-style frozen inference pipeline — AI Gold Trading FYP.
==================================================================
Loads a frozen model artifact, validates cryptographic SHA-256 integrity and version,
builds the latest feature vector from completed D1 candles only (strictly excluding the
incomplete current candle), calculates model prediction probability p_up/p_down, assigns
the frozen risk state, and runs the deterministic shared decision engine.

Invariants:
- No model retraining, refitting, or threshold recalibration occurs during inference.
- Missing data or data older than 48 hours is gracefully flagged.
- Fail-safe default returns a HOLD decision with an explicit audit reason.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "preprocess"))
sys.path.insert(0, str(_ROOT))

from preprocess import (
    load_h1, h1_to_d1, build_features,
    TECH_FEATURES, EXT_FEATURES, HORIZON,
)
from risk.risk_engine import RiskEngine, RiskConfig, assign_risk_state, annualize_vol
from decision.decision_engine import (
    DecisionEngine, DecisionConfig, BUY, SELL, HOLD,
)
from inference.schemas import InferenceResponse

ARTIFACT_SUBDIRS = ("model.joblib", "manifest.json", "feature_schema.json")


def _sha256_file(path: Path) -> str:
    """Compute cryptographic SHA-256 hex digest of a file.

    Args:
        path: Path to target file on disk.

    Returns:
        str: 64-character lowercase hexadecimal hash digest.
    """
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


class FrozenPredictor:
    """Production inference engine consuming versioned, immutable model artifacts.

    Ensures zero lookahead bias by consuming only completed D1 daily bars,
    validates artifact file hashes at startup, and coordinates risk classification
    with position sizing.

    Attributes:
        artifact_dir: Root directory of frozen model package (manifest, schema, joblib).
        manifest: Dictionary containing configuration metadata and validation hashes.
        feature_schema: Schema defining expected features and ordered columns.
        feature_cols: List of expected input features in exact model training order.
        model: Trained and frozen scikit-learn / XGBoost pipeline.
        risk_engine: Reconstructed RiskEngine using frozen quantile thresholds.
        decision_engine: Shared deterministic decision engine.
    """

    def __init__(self, artifact_dir: str | Path):
        """Initialize and verify the frozen predictor from an artifact bundle.

        Args:
            artifact_dir: Path to directory containing model.joblib, manifest.json,
                          and feature_schema.json.

        Raises:
            FileNotFoundError: If the artifact folder or required files are missing.
            ValueError: If SHA-256 file hashes do not match recorded values in manifest.
        """
        self.artifact_dir = Path(artifact_dir)
        if not self.artifact_dir.is_dir():
            raise FileNotFoundError(f"Artifact directory not found: {self.artifact_dir}")
        self.logs: list[str] = []
        self._validate_integrity()

        self.manifest = json.loads((self.artifact_dir / "manifest.json").read_text())
        self.feature_schema = json.loads((self.artifact_dir / "feature_schema.json").read_text())
        self.feature_cols = list(self.feature_schema["features"])
        self.experiment = self.manifest.get("feature_experiment", "A")
        self.model_version = self.manifest.get("model_version", "v1.0")
        self.artifact_version = self.manifest.get("artifact_version", "v1")

        # --- load model pipeline ---
        artifact = joblib.load(self.artifact_dir / "model.joblib")
        self.model = artifact["model"]

        # --- reconstruct frozen risk engine from manifest thresholds ---
        rc = self.manifest.get("risk_config", {})
        self.risk_config = RiskConfig(
            vol_lookback=rc.get("vol_lookback", 20),
            vol_horizon_days=rc.get("vol_horizon_days", 3),
            low_quantile=rc.get("low_quantile", 0.33),
            high_quantile=rc.get("high_quantile", 0.67),
            exposure_multipliers=rc.get("exposure_multipliers",
                                        {"LOW": 1.0, "MEDIUM": 0.5, "HIGH": 0.0}),
            risk_budget_per_trade=rc.get("risk_budget_per_trade", 0.01),
            max_position_exposure=rc.get("max_position_exposure", 0.10),
            max_aggregate_exposure=rc.get("max_aggregate_exposure", 0.20),
        )
        self.risk_engine = RiskEngine(self.risk_config)
        lo = rc.get("threshold_lo")
        hi = rc.get("threshold_hi")
        if lo is None or hi is None:
            raise ValueError("Manifest missing frozen risk thresholds (threshold_lo/hi).")
        self.risk_engine.lo_threshold = float(lo)
        self.risk_engine.hi_threshold = float(hi)
        self.risk_engine._frozen = True

        # --- decision engine (research mode by default: execution not authorized) ---
        dc = self.manifest.get("decision_config", {})
        self.decision_config = DecisionConfig(
            confidence_threshold=float(dc.get("confidence_threshold", 0.55)),
            symbol=dc.get("symbol", "XAUUSD"),
            timeframe=dc.get("timeframe", "D1"),
            holding_horizon_days=int(dc.get("holding_horizon_days", 3)),
            risk_config=self.risk_config,
            execution_authorized=bool(dc.get("execution_authorized", False)),
            risk_gating_enabled=bool(dc.get("risk_gating_enabled", True)),
            max_data_age_hours=int(dc.get("max_data_age_hours", 48)),
        )
        self.decision_engine = DecisionEngine(
            self.decision_config, risk_engine=self.risk_engine,
            model_version=self.model_version, feature_experiment=self.experiment,
        )
        self.logs: list[str] = []

    # ------------------------------------------------------------------ integrity
    def _validate_integrity(self) -> None:
        """Validate all required artifact files exist and match manifest hashes."""
        for name in ARTIFACT_SUBDIRS:
            p = self.artifact_dir / name
            if not p.exists():
                raise FileNotFoundError(f"Missing artifact: {p}")
        manifest = json.loads((self.artifact_dir / "manifest.json").read_text())
        recorded = manifest.get("file_hashes", {})
        for name in ARTIFACT_SUBDIRS:
            actual = _sha256_file(self.artifact_dir / name)
            if name in recorded and recorded[name] != actual:
                raise ValueError(
                    f"ARTIFACT INTEGRITY FAILURE: {name} hash mismatch "
                    f"(recorded {recorded.get(name)} != actual {actual})"
                )
        self.logs.append(f"[integrity] artifact {self.artifact_dir} validated")

    # ------------------------------------------------------------------ data prep
    def _latest_features(self, h1_csv_path: str | Path,
                         ext_dir: str | Path | None):
        """Construct feature vector from latest completed D1 candle.

        Args:
            h1_csv_path: Path to raw XAUUSD H1 bars CSV.
            ext_dir: Optional path to external indicators directory (Experiment B).

        Returns:
            tuple[pd.DataFrame, str]: Computed features DataFrame and freshness status string.
        """
        h1 = load_h1(h1_csv_path)
        d1 = h1_to_d1(h1)  # drops incomplete final candle
        self.logs.append(f"[data] D1 bars: {len(d1)}, {d1.index.min().date()} -> {d1.index.max().date()}")

        with_external = (self.experiment == "B")
        if with_external:
            if ext_dir is None:
                raise ValueError("Experiment B requires --ext-dir")
            from preprocess import load_external_csv, add_external
            from pathlib import Path as _P
            ext = {}
            for k in ("dxy", "vix", "us10y", "spx", "silver"):
                p = _P(ext_dir) / f"{k}.csv"
                if p.exists():
                    ext[k] = load_external_csv(p, k)
            d1 = add_external(d1, ext)
            self.logs.append(f"[data] external series merged: {sorted(ext.keys())}")

        features = build_features(d1, with_external=with_external)
        self.logs.append(f"[data] feature rows: {len(features)}, last bar {features.index[-1].date()}")

        # Data freshness: last completed D1 candle vs now
        now = datetime.now(timezone.utc)
        last_bar = features.index[-1]
        last_utc = features.loc[last_bar, "close_utc"]
        if last_utc.tzinfo is None:
            last_utc = last_utc.tz_localize("UTC")
        age_hours = (now - last_utc).total_seconds() / 3600.0
        if age_hours > self.decision_config.max_data_age_hours:
            freshness = "STALE"
        else:
            freshness = "FRESH"
        self.logs.append(f"[freshness] last bar {last_utc} age={age_hours:.1f}h -> {freshness}")

        return features, freshness

    # ------------------------------------------------------------------ predict
    def predict(self, h1_csv_path: str | Path,
                ext_dir: str | Path | None = None,
                equity: float = 10000.0,
                current_aggregate_notional: float = 0.0,
                price: Optional[float] = None) -> InferenceResponse:
        """Execute end-to-end inference on the most recent completed market candle.

        Args:
            h1_csv_path: Path to XAUUSD H1 bars export.
            ext_dir: Directory containing external indicator series (if Experiment B).
            equity: Current portfolio equity in USD for risk-based lot sizing.
            current_aggregate_notional: Existing open exposure notional in USD.
            price: Optional latest spot price for lot sizing (defaults to last close).

        Returns:
            InferenceResponse: Structured prediction response with direction, confidence,
                               realized volatility regime, position size, and execution flags.
        """
        self.logs = []
        features, freshness = self._latest_features(h1_csv_path, ext_dir)

        # Last COMPLETED D1 bar = inference input (never the incomplete current candle)
        last_row = features.iloc[[-1]].copy()
        pred_date = last_row.index[0]

        # --- feature vector in schema order; validate no missing / no future cols ---
        missing = [c for c in self.feature_cols if c not in last_row.columns]
        if missing:
            raise ValueError(f"Missing feature columns: {missing}")
        X = last_row[self.feature_cols].astype(float)
        if X.isna().any().any():
            # NaN features (e.g. insufficient lookback) -> fail-safe HOLD
            self.logs.append("[warn] NaN features in latest row; fail-safe HOLD")
            return self._hold_response(freshness, pred_date, reason="INSUFFICIENT_HISTORY")

        # --- probability ---
        prob_up = float(self.model.predict_proba(X)[0, 1])
        prob_down = 1.0 - prob_up
        direction = "UP" if prob_up >= prob_down else "DOWN"
        self.logs.append(f"[predict] p_up={prob_up:.4f} p_down={prob_down:.4f} dir={direction}")

        # --- realized volatility at the last bar ---
        vol_20 = float(last_row["vol_20"].iloc[0]) if "vol_20" in last_row.columns else float("nan")
        if math.isnan(vol_20):
            vol_20 = 0.0
        vol_annualized = annualize_vol(vol_20, self.risk_config.vol_annualization)

        # --- risk state from FROZEN thresholds ---
        state = assign_risk_state(vol_20, self.risk_engine.lo_threshold,
                                  self.risk_engine.hi_threshold)
        self.logs.append(f"[risk] vol_20={vol_20:.5f} state={state} "
                         f"(lo={self.risk_engine.lo_threshold:.5f}, hi={self.risk_engine.hi_threshold:.5f})")

        # --- price for sizing: use last close if not provided ---
        if price is None:
            price = float(last_row["close"].iloc[0]) if "close" in last_row.columns else 2000.0

        # --- decision engine ---
        decision = self.decision_engine.decide(
            p_up=prob_up, price=price, vol_20_daily=vol_20, risk_state=state,
            equity=equity, current_aggregate_notional=current_aggregate_notional,
            data_freshness=freshness,
            prediction_ts=datetime.combine(pred_date, datetime.min.time(), tzinfo=timezone.utc),
        )

        return InferenceResponse(
            signal_id=decision.signal_id,
            symbol=decision.symbol,
            timeframe=decision.timeframe,
            prediction_timestamp_utc=decision.prediction_timestamp_utc,
            model_version=self.model_version,
            feature_experiment=self.experiment,
            p_up=decision.p_up,
            p_down=decision.p_down,
            predicted_direction=decision.predicted_direction,
            current_realized_volatility=vol_20,
            vol_annualized=vol_annualized,
            risk_state=decision.risk_state,
            confidence_threshold=decision.confidence_threshold,
            risk_threshold_lo=decision.risk_threshold_lo,
            risk_threshold_hi=decision.risk_threshold_hi,
            final_decision=decision.final_decision,
            exposure_multiplier=decision.exposure_multiplier,
            recommended_position_size=decision.recommended_position_size,
            estimated_risk_amount=decision.estimated_risk_amount,
            decision_reason=decision.decision_reason,
            expected_entry_session=decision.expected_entry_session,
            expected_exit_session=decision.expected_exit_session,
            data_freshness=freshness,
            research_status=decision.research_status,
            execution_authorized=decision.execution_authorized,
            execution_allowed=decision.execution_allowed,
            feature_count=len(self.feature_cols),
            feature_schema_hash=_sha256_file(self.artifact_dir / "feature_schema.json"),
            artifact_version=self.artifact_version,
            data_as_of=str(pred_date.date()),
            logs=self.logs,
        )

    def _hold_response(self, freshness: str, pred_date: any, reason: str = "INSUFFICIENT_HISTORY") -> InferenceResponse:
        """Construct a safe HOLD response when input features cannot be evaluated."""
        return InferenceResponse(
            signal_id="fail-safe",
            symbol=self.decision_config.symbol,
            timeframe=self.decision_config.timeframe,
            prediction_timestamp_utc=datetime.now(timezone.utc).isoformat(),
            model_version=self.model_version,
            feature_experiment=self.experiment,
            p_up=0.5,
            p_down=0.5,
            predicted_direction="HOLD",
            current_realized_volatility=0.0,
            vol_annualized=0.0,
            risk_state="HIGH",
            confidence_threshold=self.decision_config.confidence_threshold,
            risk_threshold_lo=self.risk_engine.lo_threshold,
            risk_threshold_hi=self.risk_engine.hi_threshold,
            final_decision="HOLD",
            exposure_multiplier=0.0,
            recommended_position_size=0.0,
            estimated_risk_amount=0.0,
            decision_reason=reason,
            expected_entry_session=str(pred_date.date()),
            expected_exit_session=str(pred_date.date()),
            data_freshness=freshness,
            research_status="research",
            execution_authorized=False,
            execution_allowed=False,
            feature_count=len(self.feature_cols),
            feature_schema_hash=None,
            artifact_version=self.artifact_version,
            data_as_of=str(pred_date.date()),
            logs=self.logs,
        )
