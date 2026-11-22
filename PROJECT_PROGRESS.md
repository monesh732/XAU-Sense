# PROJECT_PROGRESS.md — AI Gold Trading FYP

## Status snapshot
- Repo: D:/FYP (NOT a git repo; no uncommitted changes to preserve)
- Venv: D:/FYP/.venv (python 3.14.0). sklearn, xgboost, pandas, numpy, yfinance, joblib, yaml, scipy, matplotlib installed. Installed: streamlit, plotly, fastapi, uvicorn, pytest.
- Existing: H1->D1 (done, 1,998 bars), Experiment A features (31 tech, done), Experiment B features (4 external, US10Y MISSING), models trained on Exp A only (LR/RF/XGB, walk-forward), risk funcs exist (fit_risk_thresholds/assign_risk_state) but NOT integrated, decision engine MISSING, backtest MISSING, dashboard MISSING, MT5 MISSING, tests: preprocess/test_gate1.py (40 tests).

## Phase status
| Phase | Status |
|-------|--------|
| 1. Data collection (US10Y) | DONE — ext/us10y.csv FRED DGS10 (1,938 rows, 2019-01-02 to 2026-09-30, % units) |
| 2. Preprocessing / features | DONE — Exp A 31 feats; Exp B 45 feats (31 tech + 14 ext incl us10y); leakage tests pass |
| 3. Models | DONE — LR/RF/XGB trained on Exp A & B, walk-forward, validation-based selection |
| 4. Risk module | DONE — risk/risk_engine.py (vol_20, 33/67 pct thresholds, exposure, position sizing) |
| 5. Decision engine | DONE — decision/decision_engine.py (BUY/SELL/HOLD, thresholds, all reason codes) |
| 6. Backtesting | DONE — backtest/ package (engine, metrics, cost model, run_backtest CLI). Exp A & B executed |
| 7. Freeze / inference | DONE — artifacts/frozen/v1/ + inference/predictor.py (frozen Exp A, rf) |
| 8. Dashboard | DONE — Streamlit (localhost:8507) & Premium React/Vite/Tailwind Web App (localhost:5173, 8 redesigned pages) |
| 9. MT5 / MQL5 | IMPLEMENTED (code written), LIVE TEST PENDING — MT5 terminal installed but not authorized (`mt5.initialize()` False). Demo testing requires human demo login. EA compilation requires MetaEditor GUI. |
| 10. CLI / config | DONE — run_project.py (with `web`), config/config.yaml, requirements.txt, .env.example, .gitignore, start_web.bat |
| 11. Tests | DONE — 101 passed (40 Gate 1 + 42 original unit + 19 FastAPI integration tests), 0 failed |
| 12. Docs | DONE — README, traceability matrix, gate reports G1-G4, leakage, model comparison, strategy backtest, model freeze, data spec, data quality, dashboard guide, system architecture, research limitations, demo guide, final verification report, WEB_UI_ENHANCEMENT_REPORT.md |

## Completion Summary
- All feasible mandatory requirements IMPLEMENTED and VERIFIED
- React + Vite Web UI completely redesigned with dark charcoal/gold luxury theme and 8 production pages
- TradingView Lightweight Charts v5 candlestick & line rendering repaired
- FastAPI backend repaired with limit-slicing and ablation endpoints
- MT5 live testing: BLOCKED (requires human demo login + MetaEditor compilation)
- Research finding: NO predictive edge (honest, evidence-based)
- 101 tests pass (including 19 new API integration tests), 0 failed

## Key decisions / notes
- FRED DGS10 daily CSV (observation_date,DGS10) downloadable without auth at fred.stlouisfed.org/graph/fredgraph.csv?id=DGS10. Values in percent units (e.g. 4.06 = 4.06%).
- EXT_AVAILABILITY_HOURS already has us10y=48h in preprocess.py — backward-compatible.
- Must NOT tune on final-test data; must not fabricate results; weak predictive edge is an acceptable honest outcome.

## Next actions
1. Phase 10: Streamlit dashboard (dashboard/app.py + pages)
2. Phase 12: CLI run_project.py + config (requirements.txt, .env.example, .gitignore, README.md)
3. Phase 11: MT5 bridge + MQL5 EA (BLOCKED pending MT5 install verification)
4. Phase 13: comprehensive test suite + run full suite
5. Phase 14: documentation + traceability matrix + final report

## Actual model results (OOS test folds, 582 samples, up-rate 60.14%)
| Experiment | model | acc | bal_acc | auc | f1 | best-by-val? |
|------------|-------|-----|---------|-----|-----|--------------|
| A (tech) | logreg | 0.6065 | 0.5086 | 0.5231 | 0.7519 | no |
| A (tech) | rf | 0.6048 | 0.5058 | 0.5151 | 0.7516 | YES (val_auc 0.5074) |
| A (tech) | xgb | 0.5395 | 0.5205 | 0.5366 | 0.6160 | no |
| B (+ext) | logreg | 0.5533 | 0.4905 | 0.4941 | 0.6829 | no |
| B (+ext) | rf | 0.5997 | 0.4986 | 0.5100 | 0.7497 | YES (val_auc 0.5125) |
| B (+ext) | xgb | 0.5206 | 0.5121 | 0.4969 | 0.5817 | no |

## Fresh holdout (2026-01-02 to 2026-09-23, 188 samples, up-rate 49.5%, untouched by training)
All models ~45-50% accuracy, AUC 0.39-0.46 — confirms NO predictive edge on fresh data.
