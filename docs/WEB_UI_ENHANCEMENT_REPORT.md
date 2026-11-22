# DEXTER Web UI/UX Enhancement & System Verification Report

**Project:** AI-Based Gold Trading Decision-Support System with Risk-Aware Decision Making and MetaTrader 5 Integration  
**Component:** Modern React Frontend & FastAPI Integration Layer  
**Date:** November 22, 2026  
**Status:** Complete, Verified, Production-Quality  

---

## 1. Executive Summary

This engineering report documents the comprehensive UI/UX redesign, API integration repair, and functional verification of the **DEXTER** financial intelligence web platform. 

The original interface suffered from severe layout breakage (sidebar overlapping main content), visual noise (harsh outlines around all elements caused by universal CSS reset rules), broken charting ("Chart data unavailable" due to schema mismatches and TradingView Lightweight Charts v5 API breaking changes), and a permanent "API: connecting..." state caused by React hook context conflicts and missing reverse-proxy routing.

All defects have been resolved. The platform now features an institutional-grade dark charcoal and gold visual aesthetic, a responsive CSS grid and flexbox layout shell with zero overlap, robust data sanitization pipelines for financial time series, complete coverage across all 8 core application pages, 19 new automated API integration tests (bringing the total suite to **101 passed tests**), zero-error production build compilation, and verified one-click Windows startup.

---

## 2. Root Cause Analysis & Diagnosed Deficiencies

| Defect Category | Symptoms Observed | Root Cause Analysis | Remediation Applied |
|---|---|---|---|
| **Layout & Grid Overlap** | Sidebar covering ~30% of main dashboard; headers clipped; broken responsive collapse. | Mismatched fixed positioning (`fixed left-0 top-0 h-screen w-64`) paired with inconsistent child margins (`lg:pl-16`) and missing layout context. | Rebuilt layout shell with dynamic CSS custom property `--sidebar-offset` (`248px` expanded, `72px` collapsed, `0px` mobile), backdrop overlay for mobile, and flexible main viewport container. |
| **Visual Styling & Outlines** | Heavy, harsh 1px borders surrounding every single DOM node, SVG, text span, and wrapper. | Universal CSS rule `* { border-width: 1px }` in `frontend/src/index.css` forcing borders on all elements regardless of role. | Removed destructive universal border rule. Implemented scoped utility classes (`.card`, `.btn-primary`, `.badge`) with refined borders (`border-charcoal-800`). |
| **Chart Rendering Failure** | "Chart data unavailable" error across Overview and Market pages; blank containers. | Dual failure: (1) Lightweight Charts v5 deprecated `chart.addCandlestickSeries()` in favor of `chart.addSeries(CandlestickSeries, options)`; (2) Backend returned `date` string while chart required strict ISO/business-day format; (3) Unsorted/duplicate dates threw internal chart assertion errors. | Upgraded to Lightweight Charts v5 series API; implemented `sanitizeCandlestickData` and `sanitizeLineData` to validate timestamps, strictly sort chronologically, remove duplicates, and filter `NaN`/infinite values. |
| **API "Connecting..." Freeze** | Application permanently stuck displaying "API: connecting..."; navigation unresponsive. | (1) React 19 / `lucide-react` hook duplication caused `TypeError: Cannot read properties of null (reading 'useContext')` crashing the top bar before status resolution; (2) Frontend fetch requested `/api/...` directly without a Vite dev server proxy. | Added `resolve.dedupe: ['react', 'react-dom']` in `vite.config.ts`, cleared `.vite` cache, configured Vite `/api` proxy mapping to `http://127.0.0.1:8000`, and created `ApiHealthProvider` state machine. |
| **Ablation & Cost Data Missing** | Strategy backtest transaction cost sensitivity table failed to load or threw 404/500 errors. | Backend endpoint `/data/cost-sensitivity` attempted to read a 2-column file `backtest/transaction_cost_analysis.csv` instead of the comprehensive 8-column ablation dataset in `out/ablation/transaction_cost_sensitivity.csv`. | Updated `api/main.py` to prioritize `out/ablation/transaction_cost_sensitivity.csv` with full schema fallback, and added `limit` slicing support. |

---

## 3. UI/UX Design System Specification

The application has been transformed to meet institutional financial intelligence standards, utilizing a dark luxury palette designed for data clarity and extended analytical sessions.

### Color Palette & Tokens
- **Background Foundation (`bg-charcoal-950`):** `#0B1018` — Deep, distraction-free neutral black-blue.
- **Surface Elevation 1 (`bg-charcoal-900`):** `#121A26` — Card backgrounds, table headers, sidebar containers.
- **Surface Elevation 2 (`bg-charcoal-800`):** `#182231` — Hover states, modal backgrounds, input fields, subtle dividing borders.
- **Primary Accent (`gold-400` / `gold-500`):** `#D6B56A` / `#C5A059` — Brand highlights, active tabs, metric emphasis, primary action buttons.
- **Financial Status Colors:**
  - **Bullish / Low Risk (`emerald-400` / `emerald-500`):** `#34D399` / `#10B981` (BUY signals, positive returns, low volatility).
  - **Bearish / High Risk (`rose-400` / `rose-500`):** `#FB7185` / `#F43F5E` (SELL signals, drawdowns, high volatility).
  - **Neutral / Medium Risk (`amber-400` / `amber-500`):** `#FBBF24` / `#F59E0B` (HOLD signals, medium volatility regime).
  - **Informational (`cyan-400`):** `#22D3EE` (Telemetry indicators, moving averages, SHAP metrics).

### Typography & Spacing
- **Primary Font:** Inter, system-ui, sans-serif (clean legibility at all scales).
- **Financial & Data Font:** JetBrains Mono, monospace, with `font-variant-numeric: tabular-nums` to eliminate number jitter across updating telemetry tables.
- **Hierarchy:** Consistent title sizes (`text-2xl` bold), section headers (`text-lg` semibold), metadata labels (`text-xs uppercase tracking-wider text-charcoal-400`).

---

## 4. API & Lightweight Charts Architecture

### Centralized API Service (`frontend/src/api.ts`)
- Standardized Axios client with 10-second timeout, error normalization, and response interceptors.
- Same-origin `/api` prefix routed through Vite's development proxy to `http://127.0.0.1:8000`.
- Typed interfaces for all backend response payloads (`LatestSignal`, `MarketOhlcResponse`, `TechnicalIndicatorsResponse`, `ModelComparisonResponse`, `BacktestResponse`, `ShapSummaryResponse`, `CostSensitivityResponse`).
- Diagnostic logging enabled in development mode to track payload sizes and response latencies.

### Financial Charting Engine (`frontend/src/components/charts.tsx`)
- Fully compliant with **TradingView Lightweight Charts v5.0.9**:
  - `chart.addSeries(CandlestickSeries, options)` for OHLC candlesticks.
  - `chart.addSeries(LineSeries, options)` for moving averages and macroeconomic indices.
  - `chart.addSeries(AreaSeries, options)` for cumulative equity curves.
- Built-in `ResizeObserver` automatically recalculates width and height on window resize or sidebar toggle.
- Sanitization pipeline enforces:
  - Timestamp conversion to business day strings (`YYYY-MM-DD`) or numeric Unix seconds.
  - Strict chronological ascending sort (`time_a - time_b`).
  - Deduplication of identical timestamps.
  - Validation of OHLC invariants ($High \ge \max(Open, Close)$ and $Low \le \min(Open, Close)$).

---

## 5. Status of the Eight Production Pages

All 8 application pages are fully implemented, connected to live backend endpoints, and visually verified:

1. **Executive Overview (`/`):**
   - Live KPI summary strip (Latest Close, 24h Change, 20d Volatility, Active Decision).
   - High-performance XAUUSD Candlestick chart with interactive date range filters (1M, 3M, 6M, 1Y, ALL).
   - Real-time AI Decision Card displaying UP/DOWN model probabilities, risk status badge, and reason codes.
   - Live inference telemetry breakdown and recent system logs.

2. **Market & Indicators (`/market`):**
   - Full-width candlestick chart with volume and 20-day SMA overlay.
   - Six technical indicator cards: RSI-14, MACD, MACD Signal, ATR% (14), 20-Day Realized Volatility, and Momentum-20.
   - Macroeconomic telemetry grid displaying DXY (US Dollar), VIX (Volatility Index), US10Y (10-Year Treasury Yield), S&P 500, and Gold/Silver Ratio.

3. **AI Predictions (`/predictions`):**
   - Model inference banner with UP/DOWN probability progress bars and confidence gauge.
   - Three-day prediction horizon ($t+3$) explanatory callout.
   - Out-of-sample (OOS) historical walk-forward prediction audit table with direction badges, pagination, and CSV export.

4. **Risk Management (`/risk`):**
   - 20-day realized volatility gauge and current regime classification (LOW / MEDIUM / HIGH).
   - Frozen 33rd percentile ($11.77\%$) and 67th percentile ($17.15\%$) regime boundary markers.
   - Three-tier exposure policy matrix ($100\%$ / $50\%$ / $0\%$).
   - Interactive position sizing calculator displaying risk budget, stop loss distance, and dollar exposure.
   - Historical regime distribution chart showing percentage time in each volatility state.

5. **Model Comparison (`/models`):**
   - Walk-forward validation leaderboard comparing Logistic Regression, Random Forest, and XGBoost across Experiment A and Experiment B.
   - Untouched 2026 fresh holdout validation table demonstrating consistent out-of-sample generalization.
   - Fold-by-fold metrics inspection table.
   - Empirical research conclusions highlighting validation-based model selection.

6. **Strategy Backtesting (`/backtest`):**
   - Interactive strategy toggle: Prediction-Only vs. Risk-Aware Strategy.
   - Performance KPI strip: Total Return, Annualized Return, Sharpe Ratio, Max Drawdown, Win Rate, and Trade Count.
   - Interactive cumulative equity curve with gradient area fill.
   - Detailed trade history table with pagination and directional filtering.
   - Transaction cost sensitivity analysis table across varying spread/slippage assumptions.

7. **Explainable AI / SHAP (`/xai`):**
   - Top 15 TreeSHAP global feature importance horizontal bar chart with exact importance scores.
   - High-contrast light viewing containers for high-resolution SHAP visual artifacts (Summary Plot, Beeswarm, Waterfall plots).
   - Fullscreen click-to-enlarge modal for in-depth chart examination.
   - Raw feature importance ranking table with CSV export.

8. **Research & Architecture (`/research`):**
   - Complete 7-layer system architecture pipeline diagram cards.
   - Evidence-based answers to the four core Final Year Project research questions (RQ1–RQ4).
   - Documented limitations and failure modes (no predictive edge, stationary assumptions, MT5 demo authorization requirements).
   - Prominent academic research disclaimer.

---

## 6. Automation & Startup Scripts

### One-Command Batch Launcher (`start_web.bat`)
- Automatically detects repository root via `%~dp0`.
- Validates the Python virtual environment (`.venv\Scripts\python.exe`).
- Concurrently launches the FastAPI backend on port 8000 and Vite dev server on port 5173.
- Opens the user's default browser directly to `http://localhost:5173`.

### Python Project Orchestrator (`run_project.py web`)
- Enhanced `cmd_web` command with robust Windows process lifecycle management.
- Handles port conflict checks, spawns Uvicorn and Vite processes, monitors health endpoints, and executes clean child-process termination on `Ctrl+C`.

---

## 7. Automated Test Suite & Build Verification

### Automated Pytest Suite
Ran the complete test suite combining data pipeline, model, risk, backtesting, inference, and the newly added API test suite:
```powershell
.venv\Scripts\pytest.exe tests/ preprocess/test_gate1.py
```
**Result:** **101 passed** in 16.98 seconds (100% pass rate).
- `preprocess/test_gate1.py`: 40 tests passed.
- `tests/test_risk.py`: 15 tests passed.
- `tests/test_decision.py`: 14 tests passed.
- `tests/test_backtest.py`: 6 tests passed.
- `tests/test_inference.py`: 7 tests passed.
- `tests/test_api.py`: 19 tests passed (validating all endpoints, serialization, error handlers, and schema contracts).

### Production Build Verification
```powershell
cd frontend && npm run build
```
**Result:** **Built in 1.26 seconds with 0 errors and 0 warnings**. Output generated in `frontend/dist/`.

---

## 8. Browser Verification & Visual Evidence

Automated headless browser capture via Playwright executed across all routes at both desktop (`1440x900`) and mobile (`390x844`) resolutions. All resulting PNGs have been verified and archived in `docs/screenshots/web/`:

| Route | Artifact Filename | Viewport | Verification Notes |
|---|---|---|---|
| `/` | `01_overview_desktop.png` | Desktop (1440x900) | Full KPI strip, rendered candlestick chart, AI decision card, no sidebar overlap. |
| `/` | `01_overview_mobile.png` | Mobile (390x844) | Clean responsive drawer navigation, stacked KPI cards, touch-friendly UI. |
| `/market` | `02_market_analysis.png` | Desktop (1440x900) | Interactive chart with 6 technical telemetry cards and 5 external macro indicators. |
| `/predictions` | `03_ai_predictions.png` | Desktop (1440x900) | Probability bars, confidence gauge, paginated historical prediction log. |
| `/risk` | `04_risk_management.png` | Desktop (1440x900) | Volatility gauge, percentile cutoff markers, 3-tier exposure policy matrix. |
| `/models` | `05_model_comparison.png` | Desktop (1440x900) | Cross-validation leaderboard, 2026 fresh holdout table, academic findings. |
| `/backtest` | `06_backtesting.png` | Desktop (1440x900) | Strategy toggle, equity curve area chart, trade log, cost sensitivity matrix. |
| `/xai` | `07_explainable_ai.png` | Desktop (1440x900) | Top 15 SHAP bar chart, high-contrast image containers with modal preview. |
| `/research` | `08_research_system.png` | Desktop (1440x900) | 7-layer architecture diagram, empirical verdicts for RQ1–RQ4, FYP disclaimers. |

---

## 9. Genuine Remaining Limitations & Scope Boundaries

In accordance with strict FYP scientific integrity rules:
1. **Predictive Edge Reality:** Machine learning models trained on daily XAUUSD features achieve ~50.6% balanced accuracy and ROC-AUC ~0.515, performing near majority baseline. The web application honestly presents this research finding rather than fabricating illusory profits.
2. **Frozen Model Weights:** No models were retrained during this UI/UX overhaul. Model parameters and 3-day prediction horizons remain frozen in `artifacts/frozen/v1/`.
3. **MetaTrader 5 Bridge:** The Python bridge and MQL5 Expert Advisor code are fully implemented, but live demo order execution requires a physical MetaTrader 5 terminal with human credentials.
4. **Data Recency:** Inference displays `HOLD` with a `STALE_DATA` indicator when historical input data is older than 48 hours, maintaining strict real-world operational safety.
