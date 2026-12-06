"""
API integration & serialization unit tests — DEXTER FastAPI Service.
Verifies all 20 API endpoints return valid data structures without serialization failures.
"""
from __future__ import annotations

import sys
from pathlib import Path
from fastapi.responses import JSONResponse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import api.main as api_module


def test_api_health_endpoint():
    res = api_module.health()
    assert isinstance(res, dict)
    assert res.get("status") == "ok"
    assert "artifact_dir" in res


def test_api_model_info_endpoint():
    res = api_module.model_info()
    assert isinstance(res, dict)
    assert "model_version" in res
    assert "feature_experiment" in res
    assert "feature_count" in res
    assert res["feature_count"] == 31


def test_api_signal_latest_endpoint(development_api):
    res = api_module.signal_latest(equity=10000.0)
    assert isinstance(res, dict)
    assert "final_decision" in res
    assert res["final_decision"] in ("BUY", "SELL", "HOLD")
    assert "p_up" in res
    assert "p_down" in res
    assert "risk_state" in res


def test_api_risk_status_endpoint():
    res = api_module.risk_status()
    assert isinstance(res, dict)
    assert "threshold_lo" in res
    assert "threshold_hi" in res
    assert res["threshold_lo"] < res["threshold_hi"]
    assert "exposure_multipliers" in res


def test_api_research_metrics_endpoint():
    res = api_module.research_metrics()
    assert isinstance(res, list)
    assert len(res) > 0
    for item in res:
        assert "experiment" in item
        assert "model" in item
        assert "accuracy" in item
        assert "precision" in item
        assert "recall" in item
        assert "f1" in item
        assert "roc_auc" in item


def test_api_ohlc_endpoint(development_api):
    res = api_module.data_ohlc(limit=50)
    assert not isinstance(res, JSONResponse)
    assert isinstance(res, list)
    assert len(res) <= 50
    assert len(res) > 0
    first = res[0]
    for key in ("date", "open", "high", "low", "close"):
        assert key in first


def test_api_indicators_endpoint(development_api):
    res = api_module.data_indicators(limit=50)
    assert not isinstance(res, JSONResponse)
    assert isinstance(res, list)
    assert len(res) > 0
    first = res[0]
    assert "rsi_14" in first
    assert "macd" in first
    assert "vol_20" in first


def test_api_external_endpoint(development_api):
    res = api_module.data_external(limit=50)
    assert not isinstance(res, JSONResponse)
    assert isinstance(res, list)
    assert len(res) > 0
    first = res[0]
    assert "dxy_ret1" in first
    assert "vix_level" in first


def test_api_predictions_endpoint():
    res = api_module.data_predictions(experiment="A", model="rf")
    assert not isinstance(res, JSONResponse)
    assert isinstance(res, list)
    assert len(res) > 0
    first = res[0]
    assert "y_true" in first
    assert "y_pred" in first
    assert "y_prob" in first


def test_api_trades_endpoint():
    res = api_module.data_trades(strategy="risk_aware")
    assert not isinstance(res, JSONResponse)
    assert isinstance(res, list)
    assert len(res) > 0
    first = res[0]
    assert "signal_date" in first
    assert "net_pnl" in first
    assert "risk_state" in first


def test_api_equity_endpoint():
    res = api_module.data_equity(strategy="risk_aware")
    assert not isinstance(res, JSONResponse)
    assert isinstance(res, list)
    assert len(res) > 0
    first = res[0]
    assert "date" in first
    assert "equity" in first


def test_api_backtest_summary_endpoint():
    res = api_module.data_backtest_summary()
    assert not isinstance(res, JSONResponse)
    assert isinstance(res, dict)
    assert "strategy_comparison" in res
    assert len(res["strategy_comparison"]) >= 2


def test_api_fold_details_endpoint():
    res = api_module.data_fold_details(experiment="A")
    assert not isinstance(res, JSONResponse)
    assert isinstance(res, list)
    assert len(res) > 0
    first = res[0]
    assert "test_accuracy" in first
    assert "test_roc_auc" in first


def test_api_feature_importance_endpoint():
    res = api_module.data_feature_importance(experiment="A")
    assert not isinstance(res, JSONResponse)
    assert isinstance(res, list)
    assert len(res) > 0
    first = res[0]
    assert "feature" in first
    assert "importance" in first


def test_api_shap_endpoint():
    res = api_module.data_shap()
    assert isinstance(res, dict)
    assert "csv" in res
    assert "images" in res
    assert len(res["images"]) > 0


def test_api_fresh_holdout_endpoint(monkeypatch, tmp_path):
    path = tmp_path / 'out' / 'fresh_holdout' / 'fresh_holdout_results.csv'
    path.parent.mkdir(parents=True)
    path.write_text('model,accuracy\nlogreg,0.5\n', encoding='utf-8')
    monkeypatch.setattr(api_module, 'ROOT', tmp_path)
    res = api_module.data_fresh_holdout()
    assert not isinstance(res, JSONResponse)
    assert isinstance(res, list)
    assert len(res) > 0
    first = res[0]
    assert "accuracy" in first
    assert "model" in first


def test_api_ablation_endpoint():
    res = api_module.data_ablation()
    assert not isinstance(res, JSONResponse)
    assert isinstance(res, dict)
    assert "external_indicator_ablation.csv" in res
    assert "risk_layer_ablation.csv" in res


def test_api_risk_state_endpoint():
    res = api_module.data_risk_state()
    assert not isinstance(res, JSONResponse)
    assert isinstance(res, list)
    assert len(res) > 0
    first = res[0]
    assert "LOW" in first
    assert "MEDIUM" in first
    assert "HIGH" in first


def test_api_cost_sensitivity_endpoint():
    res = api_module.data_cost_sensitivity()
    assert not isinstance(res, JSONResponse)
    assert isinstance(res, list)
    assert len(res) > 0
    first = res[0]
    assert "strategy" in first
    assert "cost_per_lot" in first
    assert "net_pnl" in first
