"""
FastAPI inference and telemetry service — AI Gold Trading FYP.
==============================================================
Local HTTP API wrapping the frozen predictor and exposing research datasets,
walk-forward evaluation logs, SHAP artifacts, and backtest results.

Endpoints:
- /health: Service health and frozen artifact verification
- /model/info: Active model configuration, thresholds, and metadata
- /signal/latest: Live inference decision for the latest completed D1 bar
- /risk/status: Current risk engine threshold and exposure configuration
- /history/signals: Signal audit trail (ephemeral in research build)
- /research/metrics: Out-of-sample metrics across experiments
- /data/*: Historical OHLC, indicators, predictions, trades, and ablation data

Fail-safe design:
Returns HOLD when input data or model integrity is invalid.
Never triggers automated model retraining.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from inference.predictor import FrozenPredictor

ARTIFACT_DIR = ROOT / "artifacts" / "frozen" / "v1"

app = FastAPI(
    title="AI Gold Trading FYP — Inference API",
    description="Research and inference API for the AI-Based Gold Trading Decision-Support System",
    version="1.0.0",
)

# --- CORS (local development: React on :5173, FastAPI on :8000) ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- static SHAP images ---
SHAP_DIR = ROOT / "out" / "shap"
if SHAP_DIR.is_dir():
    app.mount("/shap", StaticFiles(directory=str(SHAP_DIR)), name="shap")

_predictor: FrozenPredictor | None = None


def _get_predictor() -> FrozenPredictor:
    """Lazy singleton loader for the FrozenPredictor instance.

    Returns:
        FrozenPredictor: Initialized and verified frozen predictor instance.
    """
    global _predictor
    if _predictor is None:
        _predictor = FrozenPredictor(ARTIFACT_DIR)
    return _predictor


@app.get("/health")
def health():
    """Health check endpoint verifying predictor integrity and artifact availability.

    Returns:
        JSON response with service status and artifact directory path.
    """
    try:
        _get_predictor()
        return {"status": "ok", "artifact_dir": str(ARTIFACT_DIR)}
    except Exception as e:
        return JSONResponse(status_code=503,
                            content={"status": "error", "error": str(e)})


@app.get("/model/info")
def model_info():
    """Retrieve metadata and frozen parameters of the active deployment model.

    Returns:
        Dict containing model version, feature experiment, feature count,
        confidence threshold, risk gating status, and frozen risk thresholds.
    """
    try:
        p = _get_predictor()
        return {
            "model_version": p.model_version,
            "artifact_version": p.artifact_version,
            "feature_experiment": p.experiment,
            "feature_count": len(p.feature_cols),
            "confidence_threshold": p.decision_config.confidence_threshold,
            "risk_gating_enabled": p.decision_config.risk_gating_enabled,
            "execution_authorized": p.decision_config.execution_authorized,
            "risk_threshold_lo": p.risk_engine.lo_threshold,
            "risk_threshold_hi": p.risk_engine.hi_threshold,
        }
    except Exception as e:
        return JSONResponse(status_code=503, content={"error": str(e)})


@app.get("/signal/latest")
def signal_latest(equity: float = 10000.0):
    """Generate latest frozen-inference decision for the most recent completed D1 candle.

    Args:
        equity: Account equity in USD for dynamic position sizing (default: 10,000.0).

    Returns:
        InferenceResponse serialized as dict with decision, probabilities, sizing, and audit logs.
        On error, fail-safe returns a HOLD decision with the error description.
    """
    try:
        p = _get_predictor()
        resp = p.predict(ROOT / "data" / "XAUUSD_H1.csv",
                         ext_dir=ROOT / "ext",
                         equity=equity)
        return resp.to_dict()
    except Exception as e:
        # Fail-safe HOLD
        return {"final_decision": "HOLD", "decision_reason": "INVALID_INPUT",
                "error": str(e), "execution_allowed": False}


@app.get("/risk/status")
def risk_status():
    """Retrieve frozen risk engine parameters, thresholds, and exposure policy.

    Returns:
        Dict with lower/upper realized volatility thresholds and exposure multipliers.
    """
    try:
        p = _get_predictor()
        return {
            "risk_state": None,  # computed per-signal; see /signal/latest
            "vol_20": None,
            "threshold_lo": p.risk_engine.lo_threshold,
            "threshold_hi": p.risk_engine.hi_threshold,
            "exposure_multipliers": p.risk_config.exposure_multipliers,
            "frozen": p.risk_engine._frozen,
        }
    except Exception as e:
        return JSONResponse(status_code=503, content={"error": str(e)})


@app.get("/history/signals")
def history_signals():
    """Retrieve historical signal logs.

    Returns:
        Dict with empty list (in research prototype, signals are stateless).
    """
    return {"signals": [], "note": "signal history not persisted in research build"}


@app.get("/research/metrics")
def research_metrics():
    """Retrieve consolidated out-of-sample (OOS) metrics from Experiment A and B.

    Returns:
        List of dicts containing accuracy, balanced accuracy, precision, recall,
        ROC-AUC, F1, and sample counts.
    """
    rows = []
    for exp, f in (("A", ROOT / "out" / "d1_train_A" / "oos_metrics.csv"),
                   ("B", ROOT / "out" / "d1_train_B" / "oos_metrics.csv")):
        if f.exists():
            df = pd.read_csv(f)
            df["experiment"] = exp
            rows.append(df)
    if rows:
        allm = pd.concat(rows, ignore_index=True)
        return allm[["experiment", "model", "accuracy", "balanced_accuracy",
                     "precision", "recall", "roc_auc", "f1", "n_samples"]].to_dict(orient="records")
    return {"metrics": [], "note": "no model metrics available"}


# --------------------------------------------------------------------------- helpers for CSV -> JSON
def _read_csv(path: Path, limit: int | None = None):
    """Safely read and format a CSV file for JSON serialization.

    Normalizes datetime columns and replaces NaN/infinite values with None.

    Args:
        path: Path to the CSV file.
        limit: Optional maximum number of recent rows to return.

    Returns:
        List of records (dicts), or None if file does not exist.
    """
    if not path.exists():
        return None
    df = pd.read_csv(path)
    # Normalize date columns if present
    for col in df.columns:
        if "date" in col.lower():
            try:
                df[col] = pd.to_datetime(df[col]).dt.strftime("%Y-%m-%d")
            except Exception:
                pass
    if limit is not None and limit > 0:
        df = df.tail(limit)
    # Replace NaN/NaT with None for valid JSON serialization
    df = df.where(pd.notna(df), None)
    records = df.to_dict(orient="records")
    # Recursively replace NaN (float) with None for JSON compatibility
    def clean(obj):
        if isinstance(obj, dict):
            return {k: clean(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [clean(v) for v in obj]
        if isinstance(obj, float) and (obj != obj):  # NaN check
            return None
        return obj
    return [clean(r) for r in records]


def _json_or_error(path: Path, note: str, limit: int | None = None):
    """Helper to return parsed CSV records or a structured 404 JSON response."""
    data = _read_csv(path, limit=limit)
    if data is None:
        return JSONResponse(status_code=404, content={"error": note})
    return data


# --------------------------------------------------------------------------- OHLC (gold price history)
@app.get("/data/ohlc")
def data_ohlc(limit: int = 500):
    """Retrieve historical cleaned D1 candles (OHLCV).

    Args:
        limit: Maximum number of recent candles to retrieve (default: 500).
    """
    path = ROOT / "out" / "xauusd_d1_clean.csv"
    return _json_or_error(path, "D1 OHLC data not found. Run preprocess first.", limit=limit)


# --------------------------------------------------------------------------- technical indicators
@app.get("/data/indicators")
def data_indicators(limit: int = 500):
    """Retrieve technical indicator values aligned to D1 candles (Experiment A).

    Args:
        limit: Maximum number of recent records to retrieve (default: 500).
    """
    path = ROOT / "out" / "features_experiment_A.csv"
    return _json_or_error(path, "Experiment A features not found.", limit=limit)


# --------------------------------------------------------------------------- external indicators
@app.get("/data/external")
def data_external(limit: int = 500):
    """Retrieve external macroeconomic indicators (DXY, VIX, US10Y, SPX, Silver).

    Args:
        limit: Maximum number of recent records to retrieve (default: 500).
    """
    path = ROOT / "out" / "features_experiment_B.csv"
    return _json_or_error(path, "Experiment B features not found.", limit=limit)


# --------------------------------------------------------------------------- historical predictions
@app.get("/data/predictions")
def data_predictions(experiment: str = "A", model: str = "rf"):
    """Retrieve out-of-sample predictions from walk-forward evaluation.

    Args:
        experiment: Feature experiment identifier ('A' or 'B').
        model: Model identifier ('rf', 'logreg', or 'xgb').
    """
    path = ROOT / "out" / f"d1_train_{experiment}" / "oos_predictions.csv"
    return _json_or_error(path, f"Predictions for {experiment}/{model} not found.")


# --------------------------------------------------------------------------- backtest trades
@app.get("/data/trades")
def data_trades(strategy: str = "risk_aware"):
    """Retrieve simulated backtest trade log.

    Args:
        strategy: Strategy identifier ('prediction_only' or 'risk_aware').
    """
    path = ROOT / "out" / "backtest" / f"trades_{strategy}.csv"
    return _json_or_error(path, f"Trades for {strategy} not found.")


# --------------------------------------------------------------------------- equity curves
@app.get("/data/equity")
def data_equity(strategy: str = "risk_aware"):
    """Retrieve daily cumulative equity curve for a strategy.

    Args:
        strategy: Strategy identifier ('prediction_only' or 'risk_aware').
    """
    path = ROOT / "out" / "backtest" / f"equity_{strategy}.csv"
    return _json_or_error(path, f"Equity curve for {strategy} not found.")


@app.get("/data/daily")
def data_daily(strategy: str = "risk_aware"):
    """Retrieve daily account balances, equity, and open positions.

    Args:
        strategy: Strategy identifier ('prediction_only' or 'risk_aware').
    """
    path = ROOT / "out" / "backtest" / f"daily_{strategy}.csv"
    return _json_or_error(path, f"Daily account for {strategy} not found.")


# --------------------------------------------------------------------------- backtest summary
@app.get("/data/backtest-summary")
def data_backtest_summary():
    """Retrieve comparative summary metrics between prediction-only and risk-aware strategies."""
    path = ROOT / "out" / "backtest" / "summary.json"
    if not path.exists():
        return JSONResponse(status_code=404, content={"error": "Backtest summary not found."})
    return json.loads(path.read_text())


# --------------------------------------------------------------------------- fold details (walk-forward)
@app.get("/data/fold-details")
def data_fold_details(experiment: str = "A"):
    """Retrieve walk-forward fold date boundaries, train/val/test splits, and sample counts.

    Args:
        experiment: Feature experiment identifier ('A' or 'B').
    """
    path = ROOT / "out" / f"d1_train_{experiment}" / "fold_details.csv"
    return _json_or_error(path, f"Fold details for {experiment} not found.")


# --------------------------------------------------------------------------- feature importance
@app.get("/data/feature-importance")
def data_feature_importance(experiment: str = "A"):
    """Retrieve Gini / permutation feature importance rankings from trained models.

    Args:
        experiment: Feature experiment identifier ('A' or 'B').
    """
    path = ROOT / "out" / f"d1_train_{experiment}" / "feature_importance.csv"
    return _json_or_error(path, f"Feature importance for {experiment} not found.")


# --------------------------------------------------------------------------- SHAP artifacts (metadata only; images served at /shap/)
@app.get("/data/shap")
def data_shap():
    """Retrieve list of generated SHAP interpretability CSV reports and plot image URLs."""
    files = {}
    for name in ["shap_global_importance.csv", "shap_report.md", "shap_tech_vs_ext.csv"]:
        p = SHAP_DIR / name
        if p.exists():
            files[name] = f"/shap/{name}"
    images = []
    if SHAP_DIR.is_dir():
        for img in sorted(SHAP_DIR.glob("*.png")):
            images.append(f"/shap/{img.name}")
    return {"csv": files, "images": images}


# --------------------------------------------------------------------------- fresh holdout
@app.get("/data/fresh-holdout")
def data_fresh_holdout():
    """Retrieve benchmark results from the untouched 2026 fresh holdout evaluation."""
    path = ROOT / "out" / "fresh_holdout" / "fresh_holdout_results.csv"
    return _json_or_error(path, "Fresh holdout results not found.")


# --------------------------------------------------------------------------- ablation
@app.get("/data/ablation")
def data_ablation():
    """Retrieve ablation experiment results across external indicators and risk-layer mechanics."""
    result = {}
    for name in ["external_indicator_ablation.csv", "risk_layer_ablation.csv",
                 "transaction_cost_sensitivity.csv"]:
        p = ROOT / "out" / "ablation" / name
        if p.exists():
            df = pd.read_csv(p)
            df = df.where(pd.notna(df), None)
            result[name] = df.to_dict(orient="records")
    if not result:
        return JSONResponse(status_code=404, content={"error": "Ablation results not found."})
    return result


# --------------------------------------------------------------------------- risk state distribution
@app.get("/data/risk-state")
def data_risk_state():
    """Retrieve realized volatility regime breakdown and distribution statistics."""
    path = ROOT / "out" / "backtest" / "risk_state_analysis.csv"
    return _json_or_error(path, "Risk state analysis not found.")


# --------------------------------------------------------------------------- cost sensitivity
@app.get("/data/cost-sensitivity")
def data_cost_sensitivity():
    """Retrieve transaction cost sensitivity matrix (slippage/spread multipliers)."""
    path = ROOT / "out" / "ablation" / "transaction_cost_sensitivity.csv"
    if not path.exists():
        path = ROOT / "out" / "backtest" / "transaction_cost_analysis.csv"
    return _json_or_error(path, "Transaction cost analysis not found.")


# --------------------------------------------------------------------------- root
@app.get("/")
def root():
    """Root endpoint providing service identification, docs URL, and frontend URL."""
    return {"name": "AI Gold Trading FYP API", "version": "1.0.0",
            "docs": "/docs", "frontend": "http://localhost:5173"}
