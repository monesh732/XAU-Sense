# FYP Demonstration Guide — AI Gold Trading FYP

**Project:** AI-Based Gold Trading Decision-Support System with Risk-Aware Decision Making and MetaTrader 5 Integration
**For:** Final supervisor demonstration

## 1. Before the Demo

```powershell
# 1. Activate the virtual environment
.venv\Scripts\Activate.ps1

# 2. Verify the environment
python run_project.py mt5-check

# 3. Run the full test suite
python run_project.py test
# Expected: 82 passed, 0 failed

# 4. Run the data pipeline
python run_project.py verify        # Gate 1 tests
python run_project.py preprocess    # Build features
python run_project.py train         # Train models (or skip if artifacts exist)
python run_project.py backtest      # Run backtest (or skip if outputs exist)
```

## 2. Suggested Presentation Sequence

| # | Demo Step | Command / Action | What to Show |
|---|-----------|-----------------|--------------|
| 1 | Project overview | Open `README.md` | Architecture, objectives, honest findings |
| 2 | Data pipeline | `python run_project.py verify` | Gate 1 tests pass (40/40) |
| 3 | Data verification | Show `ext/us10y.csv`, `out/xauusd_d1_clean.csv` | All 5 external indicators, D1 construction |
| 4 | Feature engineering | Show `out/features_experiment_A.csv` (31 cols) vs `_B.csv` (45 cols) | Experiment A vs B, US10Y now included |
| 5 | Model training | Show `out/d1_train_A/oos_metrics.csv` | All 6 model configs, validation-based selection |
| 6 | Model results | Dashboard → Model Comparison page | No model beats baseline; honest weak performance |
| 7 | Risk layer | Dashboard → Risk Analysis page | vol_20 chart, LOW/MEDIUM/HIGH thresholds |
| 8 | Decision engine | `python run_project.py predict` | Structured BUY/SELL/HOLD output (likely HOLD) |
| 9 | Backtesting | Dashboard → Backtesting page | PO vs RA equity curves, trade logs, metrics |
| 10 | Explainability | Dashboard → Explainable AI page OR `out/shap/` | SHAP feature importance, waterfall plots |
| 11 | Dashboard | `python run_project.py dashboard` | All 8 pages, localhost:8507 |
| 12 | MT5 integration | Show `mt5/GoldRiskAwareEA.mq5`, `mt5/bridge.py`, `mt5/SETUP.md` | Demo-only safeguards, bridge protocol |
| 13 | Limitations | Dashboard → Research & Limitations page | Honest negative findings, all limitations |
| 14 | Tests | `python run_project.py test` | 82 passed, 0 failed |

## 3. Explaining the Seven Layers

### Layer 1 — Data Collection
- XAUUSD H1 → D1 conversion (MT5 NY-close, UTC normalized)
- 5 external indicators: DXY, VIX, US10Y (FRED DGS10), S&P 500, Silver
- US10Y was previously missing; now collected (1,938 rows)
- Availability-aware merges (no future backfilling)

### Layer 2 — Feature Engineering
- Experiment A: 31 technical features (returns, momentum, MA ratios, RSI, MACD, ATR, volatility, candle shape, volume, DOW)
- Experiment B: +14 external features (45 total)
- Label: 3-session direction `y = 1[Close(t+3) > Close(t)]`
- Leakage-safe: truncation tests pass, no future columns

### Layer 3 — Prediction Models
- Logistic Regression, Random Forest, XGBoost
- Purged expanding-window walk-forward (3 folds, gap=3)
- Validation-based selection (Random Forest best in both experiments)
- **Key finding:** No model beats majority baseline (~60% up-rate)

### Layer 4 — Risk Estimation
- 20-day rolling realised volatility
- Frozen 33rd/67th percentile thresholds
- LOW/MEDIUM/HIGH risk states
- Exposure multipliers: 1.0 / 0.5 / 0.0

### Layer 5 — Decision Engine
- BUY when p_up > 0.55 and risk permits
- SELL when p_down > 0.55 and risk permits
- HOLD otherwise (including HIGH risk → HOLD)
- 10 reason codes, research/execution separation

### Layer 6 — Strategy Backtesting
- Entry t+1 open, exit t+3 close
- Spread + slippage + commission
- Prediction-only vs risk-aware (same predictions, only risk gating differs)
- Risk layer reduces drawdown but lowers Sharpe; no edge created

### Layer 7 — Deployment
- Frozen artifact (artifacts/frozen/v1/)
- Frozen inference (no auto-retraining)
- FastAPI API + Streamlit dashboard
- MT5 bridge + MQL5 EA (demo-only, dry-run default)

## 4. BUY / SELL / HOLD Demonstration

Run the frozen inference:
```powershell
python run_project.py predict
```

**Expected output:** A structured JSON decision. Given current market conditions and the model's weak predictive power, the decision is likely **HOLD** (low confidence or HIGH volatility).

To demonstrate BUY/SELL synthetically, use the unit tests:
```powershell
python -m pytest tests/test_decision.py -v -k "buy or sell"
```

This shows the engine correctly produces BUY (p_up=0.80) and SELL (p_up=0.15) decisions with controlled synthetic inputs — **clearly labeled as synthetic tests, not market predictions**.

## 5. Explaining Probability Outputs

- `p_up` = probability of price increase over 3 sessions
- `p_down = 1 - p_up`
- Confidence threshold = 0.55 (validation-based)
- A probability of 0.55 is NOT a strong signal — it's barely above random
- The model's ROC-AUC ≈ 0.51 means it performs barely better than chance
- **Key teaching point:** A model probability is not a guaranteed outcome

## 6. Explaining the Volatility-Risk Layer

- `vol_20` = 20-day rolling standard deviation of daily log returns
- Thresholds: 33rd percentile (LOW/MED boundary), 67th percentile (MED/HIGH boundary)
- Frozen from training data (not recalculated live)
- LOW → full exposure, MEDIUM → half exposure, HIGH → no new exposure
- Position sizing respects per-trade risk budget (1% of equity) and exposure caps

## 7. Explaining the Backtest

- Signal generated after day t closes
- Entry at t+1 open, exit at t+3 close
- Spread + slippage applied ($7/lot round-trip base)
- Prediction-only vs risk-aware use identical predictions; only risk gating differs
- **Key finding:** Risk layer reduces drawdown (87% → 77%) but lowers Sharpe (1.18 → 0.68)

## 8. Explaining Negative Model Findings

**Do not hide or spin these results:**

- Best model (RF, Exp A): accuracy 60.5%, balanced accuracy 50.6%, ROC-AUC 0.515
- Majority baseline: ~60.1% accuracy
- Fresh holdout (2026 data): ~45-50% accuracy, AUC 0.39-0.46
- External indicators add no consistent value
- **Honest conclusion:** No reliable predictive edge; suitable for research/demonstration only

## 9. MT5 Integration Demonstration

**Without live MT5 terminal:**
- Show `mt5/SETUP.md` — manual setup steps
- Show `mt5/bridge.py` — atomic signal/result protocol
- Show `mt5/GoldRiskAwareEA.mq5` — demo-only EA with safeguards
- Explain: dry-run default, demo-only validation, kill switch, no real-money trading

**With live MT5 (requires human login):**
1. Log into demo account in MT5 terminal
2. Compile EA in MetaEditor
3. Attach to gold D1 chart, enable Algo Trading
4. Run inference → write signal → EA reads and executes (dry-run first)

## 10. Common Supervisor Questions & Answers

**Q: Does the model make money?**
A: The research shows no reliable predictive edge. Backtest returns are driven by bull-market bias, not predictive skill. The system is a research prototype, not a trading system.

**Q: Why is accuracy ~60% but balanced accuracy ~50%?**
A: The model almost always predicts UP (the majority class). Accuracy is inflated by the upward trend; balanced accuracy (≈50%) shows no real skill in predicting DOWN moves.

**Q: Do external indicators help?**
A: No. Experiment B (with DXY/VIX/US10Y/SPX/Silver) performs no better than Experiment A across all metrics.

**Q: Is the system safe to deploy?**
A: It's designed for safety: demo-only, dry-run default, kill switch, exposure caps, fail-safe HOLD. But since there's no predictive edge, deployment for profit is not justified.

**Q: What's the fresh holdout result?**
A: 2026 data (untouched by training): all models ~45-50% accuracy, confirming the null result on genuinely unseen data.

**Q: Can I see the code?**
A: All code is in the repository. Core files: `preprocess/preprocess.py`, `models/train_experiments.py`, `risk/risk_engine.py`, `decision/decision_engine.py`, `backtest/engine.py`, `inference/predictor.py`, `dashboard/app.py`, `mt5/bridge.py`, `mt5/GoldRiskAwareEA.mq5`.

## 11. Known Issues / Workarounds

| Issue | Workaround |
|-------|------------|
| MT5 not connected | Show SETUP.md + bridge code; demo testing requires human login |
| EA not compiled | Show .mq5 source; compilation requires MetaEditor GUI |
| Weak model performance | Present honestly as a negative research finding |
| US10Y same-day availability unverified | Documented as limitation; conservative 48h lag used |
