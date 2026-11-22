# Dashboard User Guide — AI Gold Trading FYP

**Project:** AI Gold Trading FYP
**Dashboard:** Streamlit experimental dashboard
**URL:** `http://localhost:8507` (when running)

## 1. How to Start

```powershell
# From D:/FYP with activated virtual environment
python run_project.py dashboard
```

Or directly:
```powershell
streamlit run dashboard/app.py --server.port 8507 --server.headless true
```

The dashboard binds to localhost by default.

## 2. Pages

### 2.1 Overview
- Instrument (XAUUSD), timeframe (D1), horizon (3 sessions)
- Latest completed candle, close price, realised volatility
- Selected model and feature experiment (from frozen artifact)
- Model performance snapshot (OOS walk-forward metrics)
- ⚠️ Honest display of weak performance (no model beats baseline)

### 2.2 Market Analysis
- XAUUSD price history (D1 close) line chart
- Realised volatility (vol_20) chart
- External indicators availability (DXY, VIX, SPX, Silver, US10Y)
- Latest data snapshot

### 2.3 Model Comparison
- Metrics table: accuracy, balanced accuracy, ROC-AUC, F1, precision, recall, log loss, brier
- All 3 models (LR, RF, XGB) under both Experiment A and Experiment B
- Bar charts: accuracy vs majority baseline (~60%), ROC-AUC vs no-skill (0.5)
- Fold-level performance detail

### 2.4 Risk Analysis
- Rolling 20-day realised volatility vs frozen thresholds (33rd/67th percentile)
- Historical risk-state distribution (LOW/MEDIUM/HIGH)
- Exposure policy: LOW=1.0x, MEDIUM=0.5x, HIGH=0.0x
- Threshold values from frozen manifest

### 2.5 Backtesting
- Strategy comparison: prediction-only vs risk-aware
- Equity curve comparison
- Trade logs (risk-aware trades)
- All required metrics: return, Sharpe, Sortino, MDD, win rate, profit factor, costs

### 2.6 Explainable AI (SHAP)
- Global feature importance (bar chart)
- SHAP summary plot (from `out/shap/`)
- Feature importance does NOT establish causation
- Model probability is NOT a guaranteed outcome

### 2.7 MT5 Integration
- Connection status, account type, demo authorization
- Safeguards list (dry-run default, demo-only, kill switch, etc.)
- Pending actions (human demo login, MetaEditor compilation)
- No passwords or secrets displayed

### 2.8 Research & Limitations
- FYP objectives and methodology
- Experimental conclusions (honest negative findings)
- Limitations (no predictive edge, US10Y availability, MT5 not live-tested, etc.)
- Gate completion status
- Academic/research disclaimer

## 3. Data Sources

All charts render actual recorded outputs from:
- `out/features_experiment_A.csv` / `out/features_experiment_B.csv`
- `out/d1_train_A/oos_metrics.csv` / `out/d1_train_B/oos_metrics.csv`
- `out/backtest/strategy_comparison.csv`, `equity_*.csv`, `trades_*.csv`
- `out/d1_train_A/feature_importance.csv`
- `out/shap/` (SHAP plots)
- `artifacts/frozen/v1/manifest.json`

No prices are simulated or fabricated.

## 4. CSV Export

The Research & Limitations page references export functionality. Actual CSV outputs are available in `out/backtest/`, `out/d1_train_A/`, `out/d1_train_B/`, `out/shap/`, and `out/ablation/`.

## 5. Research-Only Warning

⚠️ The dashboard displays actual research outputs. The models show **no reliable predictive edge** (balanced accuracy ≈ 50%, ROC-AUC ≈ 0.50-0.54). This is a decision-support research prototype, **not** a trading system. Do not use for live trading.

## 6. Troubleshooting

| Problem | Solution |
|---------|----------|
| Dashboard won't start | Check port 8507 is free; run `python run_project.py dashboard` |
| Missing data files | Run `python run_project.py preprocess` and `python run_project.py train` first |
| Empty charts | Verify output files exist in `out/` directory |
| Stale data warning | Data older than 48h; re-run preprocessing |
