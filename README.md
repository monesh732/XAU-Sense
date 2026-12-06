# DEXTER: AI-Based Gold Trading Decision-Support System

> **Final Year Project (FYP)**  
> *An Institutional-Grade Decision-Support and Risk Management Framework for Gold (XAUUSD) Direction Prediction and MetaTrader 5 Integration*

[![Python Version](https://img.shields.io/badge/Python-3.10%20%7C%203.14-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-1.0.0-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-19.3-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![TypeScript](https://img.shields.io/badge/TypeScript-7.0-3178C6?logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![Vite](https://img.shields.io/badge/Vite-8.3-646CFF?logo=vite&logoColor=white)](https://vitejs.dev/)
[![Tailwind CSS](https://img.shields.io/badge/Tailwind_CSS-3.4-38B2AC?logo=tailwind-css&logoColor=white)](https://tailwindcss.com/)
[![TradingView Charts](https://img.shields.io/badge/TradingView-Lightweight_Charts_v5-2962FF?logo=tradingview&logoColor=white)](https://www.tradingview.com/HTML5-stock-forex-bitcoin-charting-library/)
[![Tests Passing](https://img.shields.io/badge/Pytest-101%20Passed-success?logo=pytest&logoColor=white)](tests/)
[![Status](https://img.shields.io/badge/Status-Academic%20Research%20Prototype-orange)](#license--disclaimer)

---

## 1. Project Title & Introduction

**DEXTER** is an end-to-end financial machine learning and quantitative risk management decision-support system developed as a university Final Year Project (FYP). Built for the spot gold market (**XAUUSD**), the platform predicts the directional price movement 3 trading days ahead on daily bars ($D1$). 

The project bridges academic research integrity with production engineering by pairing a rigorous machine learning pipeline and a volatility-gated risk management engine with a high-performance **FastAPI** backend and an institutional **React + TypeScript** intelligence dashboard.

```
Instrument:      XAUUSD (Spot Gold / USD)
Timeframe:       Daily (D1, New York 17:00 Close)
Target Horizon:  3 Trading Sessions (t+3 Close vs t Close)
Deployment Mode: Research Decision-Support & MT5 Demo Integration
```

---

## 2. Project Overview & Problem Statement

### Problem Statement
Predicting spot commodity prices—specifically gold—is notoriously challenging due to market efficiency, non-stationarity, regime changes, and heavy autocorrelation. Many retail and commercial trading models fall victim to:
1. **Lookahead Bias & Data Leakage:** Imputing or scaling across entire datasets or merging external macroeconomic data without respecting publication delays.
2. **Overfitting to Bull Regimes:** Confusing market trend returns with genuine statistical predictive skill.
3. **Absence of Risk Gating:** Taking full exposure during high-volatility regimes without position sizing or volatility-aware risk budgets.

### System Solution
DEXTER evaluates whether machine learning models (Logistic Regression, Random Forest, and XGBoost) can achieve a statistical predictive edge using:
- **Experiment A:** 31 strictly historical technical features derived from 45,583 hourly bars converted into daily candles.
- **Experiment B:** 14 additional external macroeconomic indicators (DXY, VIX, US10Y, S&P 500, Silver) merged using availability-aware backward as-of joins.
- **Volatility Risk Layer:** A 20-day realized volatility estimator with frozen 33rd/67th percentile thresholds that dynamically scales or halts position exposure.
- **Deployment Architecture:** A cryptographically verified frozen model artifact consumed by an interactive web dashboard and a MetaTrader 5 Expert Advisor bridge.

### Honest Research Findings
| Research Question | Verified Empirical Finding |
|---|---|
| **RQ1: Can ML predict 3-day XAUUSD direction?** | The archived walk-forward runs showed weak discrimination. The corrected pre-2026 development rerun and the historical evaluation boundary issue are documented in [DATA_QUALITY_REPORT.md](DATA_QUALITY_REPORT.md). |
| **RQ2: Do external indicators improve predictive power?** | **No.** Experiment B (technical + macroeconomic features) showed no statistically significant improvement over Experiment A across any evaluation fold. |
| **RQ3: Does the volatility risk layer improve risk-adjusted performance?** | **Partially.** Volatility gating successfully curtailed maximum drawdown from 87.0% down to 77.2% and lowered trade frequency (249 to 161 trades), although Sharpe ratio moderated (1.18 to 0.68). The risk layer manages drawdown but cannot manufacture alpha from a null edge. |
| **RQ4: Which model family performs best?** | The archived ROC-AUC protocol selected Random Forest in both experiments. The corrected trainer ranks by mean validation balanced accuracy, then validation log loss and model simplicity. |

---

## 3. Key Features Verified from Codebase

- **Leakage-Safe Preprocessing Pipeline:**
  - Converts broker server time to New York wall-clock time and UTC.
  - Drops incomplete forming bars and flags holiday weekday gaps without synthetic interpolation.
  - Validated by temporal truncation invariance tests ($N=15$ random cut points).
- **Macroeconomic As-Of Merging:**
  - Enforces mandatory availability lag buffers (24h for DXY/VIX/SPX/Silver; 48h for FRED US 10-Year yield).
- **Purged Expanding-Window Walk-Forward CV:**
  - 3 expanding folds with an enforced 3-day purged gap preventing label contamination between train, validation, and test partitions.
  - Model selection uses mean validation balanced accuracy, then validation log loss and model simplicity.
- **Statistical Significance Testing:**
  - Moving-block bootstrap confidence intervals ($N=1000$ iterations) respecting financial autocorrelation.
  - Pesaran-Timmermann directional predictability test and Diebold-Mariano test with Harvey-Leybourne-Newbold small-sample correction.
- **Cryptographic Artifact Freezing:**
  - Packages trained models into `artifacts/frozen/v1/` with SHA-256 manifest verification, immutable feature schemas, and frozen risk thresholds.
- **Deterministic Decision Engine:**
  - Generates BUY, SELL, or HOLD signals with structured reason codes (`BUY_CONFIDENCE_MET`, `HIGH_VOLATILITY`, `STALE_DATA`, `LOW_CONFIDENCE`).
- **Institutional Web Intelligence Dashboard:**
  - React 19 + TypeScript single-page application with 8 dedicated views.
  - Real-time TradingView Lightweight Charts v5 candlestick rendering with date presets (1M, 3M, 6M, 1Y, ALL).
  - TreeSHAP feature attribution plots (beeswarm and waterfall decompositions) with modal zoom.
- **MetaTrader 5 Bridge & MQL5 Expert Advisor:**
  - File-based atomic JSON/CSV signal transmission to MT5 `Common/Files`.
  - MQL5 Expert Advisor (`GoldRiskAwareEA.mq5`) with demo-account enforcement and kill-switch safeguards.

---

## 4. Technologies Used

### Backend & Machine Learning
- **Python 3.10+ / 3.14:** Core runtime environment
- **FastAPI & Uvicorn:** Asynchronous high-throughput REST API
- **Scikit-Learn:** Preprocessing pipelines, SimpleImputer, StandardScaler, LogisticRegression, RandomForestClassifier
- **XGBoost:** Gradient boosted tree classification with histogram binning
- **Pandas & NumPy:** High-performance tabular data manipulation and vectorization
- **SciPy:** Statistical tests (Pesaran-Timmermann, Diebold-Mariano)
- **Joblib:** Atomic pipeline serialization and parallel execution
- **PyYAML & python-dotenv:** Configuration management and environment handling
- **Pytest:** Comprehensive 101-test verification suite

### Frontend & Visual Analytics
- **React 19:** Modern component-based UI framework
- **TypeScript 7.0:** Strict type safety and interface contracts
- **Vite 8.3:** Next-generation frontend build tooling and development server
- **Tailwind CSS 3.4:** Institutional styling and responsive dark theme
- **TradingView Lightweight Charts v5.3:** High-performance Canvas/WebGL financial candlestick charting
- **Lucide React:** Modern UI icon library
- **Axios:** REST API HTTP client with custom interceptors and error logging

### External Integrations
- **MetaTrader 5 (MT5):** Trade signal bridge and MQL5 algorithmic execution
- **Federal Reserve Economic Data (FRED):** Automated collection for US 10-Year Treasury Yield (DGS10)
- **Yahoo Finance:** Historical macroeconomic indicators (DXY, VIX, S&P 500, Silver)

---

## 5. System Architecture Diagram

```mermaid
flowchart TD
    subgraph DataIngestion["1. Data Ingestion & Storage"]
        H1["XAUUSD H1 Bars (MT5 Export)"]
        EXT["Macro Indicators (DXY, VIX, US10Y, SPX, Silver)"]
    end

    subgraph Preprocessing["2. Preprocessing & Feature Engineering"]
        D1["H1 to D1 NY-Close Rollover"]
        ASOF["Availability-Aware As-Of Merge"]
        FEATS["31 Tech Features (Exp A)<br/>+ 14 Macro Features (Exp B)"]
        LEAK["Truncation Invariance & Leakage Checks"]
    end

    subgraph MLPipeline["3. Machine Learning & Walk-Forward Validation"]
        WFCV["Purged Walk-Forward CV (3 Folds, Gap=3)"]
        MODELS["Logistic Regression | Random Forest | XGBoost"]
        SELECT["Validation Balanced Accuracy Selection"]
        FREEZE["Freeze Artifact (model.joblib + manifest.json)"]
    end

    subgraph RiskEngine["4. Volatility Risk Engine"]
        VOL["20-Day Realized Volatility"]
        QUANTILES["Frozen 33rd / 67th Percentiles"]
        REGIME["Regime State: LOW (1.0x) | MEDIUM (0.5x) | HIGH (0.0x / HOLD)"]
        SIZING["Dynamic Position Sizing (1% Risk Budget, Caps)"]
    end

    subgraph Decision["5. Shared Decision Engine"]
        RULES{"p_up / p_down > Confidence Threshold<br/>AND Risk State != HIGH?"}
        BUY["BUY Signal"]
        SELL["SELL Signal"]
        HOLD["HOLD Signal (Fail-Safe)"]
    end

    subgraph Delivery["6. Deployment & User Interfaces"]
        API["FastAPI Inference Service (:8000)"]
        WEB["React + TypeScript Intelligence Dashboard (:5173)"]
        BRIDGE["Python-MT5 Signal Bridge"]
        EA["MQL5 Expert Advisor (Demo Only)"]
    end

    H1 --> D1
    EXT --> ASOF
    D1 --> ASOF
    ASOF --> FEATS
    FEATS --> LEAK
    LEAK --> WFCV
    WFCV --> MODELS
    MODELS --> SELECT
    SELECT --> FREEZE

    FEATS --> VOL
    VOL --> QUANTILES
    QUANTILES --> REGIME
    REGIME --> SIZING

    FREEZE --> RULES
    SIZING --> RULES
    RULES -->|Yes & p_up| BUY
    RULES -->|Yes & p_down| SELL
    RULES -->|No / High Vol / Stale| HOLD

    FREEZE --> API
    RULES --> API
    API --> WEB
    API --> BRIDGE
    BRIDGE --> EA
```

---

## 6. Project Folder Structure

```
D:/FYP/
├── api/                                    # FastAPI backend service
│   ├── main.py                             # API routes, CORS, telemetry endpoints
│   └── __init__.py
├── artifacts/                              # Deployment artifacts
│   └── frozen/v1/                          # Cryptographically frozen model artifact
│       ├── feature_schema.json             # 31 feature schema and order
│       ├── manifest.json                   # SHA-256 hashes, thresholds, hyperparameters
│       └── model.joblib                    # Serialized scikit-learn pipeline (13.6 MB)
├── backtest/                               # Strategy backtesting engine
│   ├── cost_model.py                       # Spread, slippage, and commission modeling
│   ├── engine.py                           # Event-driven backtesting execution loop
│   ├── metrics.py                          # Sharpe, Sortino, Drawdown, Profit Factor
│   ├── run_backtest.py                     # Backtest CLI runner
│   └── strategies.py                       # Prediction-only vs Risk-aware strategies
├── config/                                 # Centralized configuration
│   └── config.yaml                         # Hyperparameters, risk caps, market configs
├── data/                                   # Source market datasets
│   └── XAUUSD_H1.csv                       # 45,583 cleaned H1 bars (2019–2026)
├── decision/                               # Deterministic decision logic
│   └── decision_engine.py                  # BUY/SELL/HOLD gating and reason codes
├── docs/                                   # Formal research reports and documentation
│   ├── screenshots/web/                    # High-resolution dashboard verification images
│   ├── SYSTEM_ARCHITECTURE.md              # Deep-dive architecture specification
│   ├── DATA_QUALITY_REPORT.md              # Missing bar and holiday audit
│   ├── LEAKAGE_VERIFICATION_REPORT.md      # Truncation tests and lookahead verification
│   ├── MODEL_COMPARISON_REPORT.md          # Multi-fold walk-forward validation audit
│   └── STRATEGY_BACKTEST_REPORT.md         # Full backtesting analysis and cost sensitivity
├── ext/                                    # Macroeconomic benchmark datasets
│   ├── dxy.csv, vix.csv, spx.csv, silver.csv
│   ├── us10y.csv                           # US 10-Year yield (FRED DGS10)
│   └── external_data_metadata.json         # Source and licensing metadata
├── frontend/                               # Production React web application
│   ├── public/                             # Favicons and static assets
│   ├── src/
│   │   ├── components/                     # Reusable UI cards, headers, layouts
│   │   │   ├── charts.tsx                  # TradingView Lightweight Charts integration
│   │   │   ├── layout.tsx                  # Responsive navigation and health polling
│   │   │   └── ui.tsx                      # KPI cards, badges, modal containers
│   │   ├── pages/                          # 8 Production Pages
│   │   │   ├── Dashboard.tsx               # Executive summary & live decision card
│   │   │   ├── MarketAnalysis.tsx          # Candlestick chart & indicator telemetry
│   │   │   ├── Predictions.tsx             # Out-of-sample predictions & direction log
│   │   │   ├── Risk.tsx                    # Volatility regime gauge & exposure policy
│   │   │   ├── ModelComparison.tsx         # Cross-validation leaderboard & holdout
│   │   │   ├── Backtest.tsx                # Cumulative equity curves & trade tables
│   │   │   ├── XAI.tsx                     # TreeSHAP feature importance & plots
│   │   │   └── Research.tsx                # Architecture, findings & limitations
│   │   ├── api.ts                          # Strongly-typed Axios backend client
│   │   ├── types.ts                        # TypeScript interfaces for API schemas
│   │   ├── lib/utils.ts                    # Formatting and styling utilities
│   │   ├── App.tsx                         # Router and navigation state
│   │   └── main.tsx                        # React application entry point
│   ├── package.json                        # Node dependencies (React 19, Tailwind, etc.)
│   ├── tailwind.config.js                  # Tailwind configuration
│   ├── tsconfig.json                       # TypeScript compiler configuration
│   └── vite.config.ts                      # Vite build configuration with /api proxy
├── inference/                              # Frozen inference pipeline
│   ├── predictor.py                        # FrozenPredictor implementation
│   ├── schemas.py                          # Request and response dataclasses
│   └── __init__.py
├── models/                                 # Model definition and training
│   ├── evaluate.py                         # Statistical hypothesis tests and CI
│   ├── model_factory.py                    # Pipeline definitions (LR, RF, XGB)
│   └── train_experiments.py                # Walk-forward training runner
├── mt5/                                    # MetaTrader 5 demo integration
│   ├── bridge.py                           # Python-MQL5 file bridge
│   ├── GoldRiskAwareEA.mq5                 # MQL5 Expert Advisor source
│   └── SETUP.md                            # MT5 terminal installation guide
├── out/                                    # Precomputed evaluation outputs & CSV reports
│   ├── xauusd_d1_clean.csv                 # Clean D1 candles for charting
│   ├── features_experiment_A.csv           # Experiment A technical feature matrix
│   ├── features_experiment_B.csv           # Experiment B combined feature matrix
│   ├── d1_train_A/, d1_train_B/            # OOS predictions, fold details, metrics
│   ├── backtest/                           # Trades, equity curves, summaries
│   ├── shap/                               # High-res beeswarm and waterfall plots
│   └── fresh_holdout/                      # 2026 untouched benchmark results
├── preprocess/                             # Data pipeline and cleaning
│   ├── preprocess.py                       # H1->D1 conversion, indicators, leakage checks
│   └── test_gate1.py                       # 40 Gate-1 verification tests
├── risk/                                   # Volatility estimation and sizing
│   └── risk_engine.py                      # Volatility quantiles, multipliers, lot sizing
├── scripts/                                # Maintenance and analysis automation
│   ├── ablation_analysis.py                # Indicator and risk ablation study
│   ├── freeze.py                           # Model freezing script
│   ├── fresh_holdout.py                    # Untouched holdout evaluation runner
│   └── shap_explain.py                     # TreeSHAP plot generator
├── tests/                                  # Pytest automated test suite
│   ├── test_api.py                         # 19 FastAPI endpoint contract tests
│   ├── test_backtest.py                    # Backtest engine verification
│   ├── test_decision.py                    # Decision gating and reason code tests
│   ├── test_inference.py                   # Frozen predictor tests
│   └── test_risk.py                        # Volatility and position sizing tests
├── .env.example                            # Safe environment variable template
├── .gitignore                              # Comprehensive multi-stack ignore rules
├── pyproject.toml                          # Python package manifest
├── requirements.txt                        # Python dependencies
├── run_project.py                          # Centralized CLI orchestrator (12 commands)
├── start_web.bat                           # Concurrent one-click Windows launcher
└── README.md                               # Project documentation
```

---

## 7. Prerequisites

Before installing the system, ensure your Windows workstation meets the following requirements:
- **Operating System:** Windows 10 or Windows 11 (64-bit)
- **Python:** Python 3.10 to 3.14 (Python 3.14.0/3.14.6 verified)
- **Node.js:** Node.js v18.0+ or v20.0+ with `npm`
- **Git:** Git for Windows (v2.40+)
- **MetaTrader 5 Terminal:** *(Optional)* Required only for live demo execution via MT5 bridge.

---

## 8. Installation & Setup Instructions (Windows)

Clone the repository to your local system:

```powershell
git clone https://github.com/monesh732/XAU-Sense.git
cd XAU-Sense
```

---

## 9. Backend Setup

Create and activate a Python virtual environment and install the required dependencies:

```powershell
# 1. Create a dedicated virtual environment
python -m venv .venv

# 2. Activate the virtual environment
.venv\Scripts\Activate.ps1

# 3. Upgrade pip and install wheel tooling
python -m pip install --upgrade pip setuptools wheel

# 4. Install all backend dependencies
pip install -r requirements.txt
```

---

## 10. Frontend Setup

Install the React and TypeScript dependencies using npm:

```powershell
# Navigate into the frontend folder
cd frontend

# Install all npm packages
npm install

# Return to repository root
cd ..
```

---

## 11. Environment Variable Configuration

Copy the `.env.example` template to `.env`:

```powershell
copy .env.example .env
```

Review and customize `.env` settings as needed (no passwords or secret keys are required for research):

```ini
# Copy to .env and fill in values. Never commit .env.
# FRED API key (optional — DGS10 CSV endpoint works without auth)
FRED_API_KEY=

# MT5 demo account (do not store passwords here; use terminal login)
MT5_LOGIN=
MT5_SERVER=
MT5_PATH=C:/Program Files/MetaTrader 5/terminal64.exe

# Project Environment
ENVIRONMENT=research
```

---

## 12. Instructions to Run Frontend & Backend

### Option A: One-Command Concurrent Launch (Recommended)
You can start both the FastAPI backend and the React frontend concurrently using the provided launcher:

```powershell
# Via PowerShell or Command Prompt
.\start_web.bat

# Or via the Python CLI orchestrator
python run_project.py web
```

This starts:
- **FastAPI Backend:** [http://127.0.0.1:8000](http://127.0.0.1:8000)
- **Interactive OpenAPI Documentation:** [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- **React Frontend Dashboard:** [http://127.0.0.1:5173](http://127.0.0.1:5173)

### Option B: Separate Terminal Launch

**Terminal 1 — FastAPI Backend:**
```powershell
.venv\Scripts\Activate.ps1
python run_project.py api
```

**Terminal 2 — React Frontend:**
```powershell
cd frontend
npm run dev
```

---

## 13. API Documentation with Real Endpoints

The FastAPI backend exposes the following REST endpoints:

| Endpoint | Method | Description | Sample Query / Output |
|---|---|---|---|
| `/health` | `GET` | Service health and frozen artifact integrity check | `{"status": "ok", "artifact_dir": "..."}` |
| `/model/info` | `GET` | Active model version, feature count, and frozen thresholds | `{"model_version": "v1.0", "feature_count": 31, ...}` |
| `/signal/latest` | `GET` | Live directional prediction & position sizing for latest D1 bar | `?equity=10000.0` → Returns full `InferenceResponse` |
| `/risk/status` | `GET` | Realized volatility thresholds and exposure multipliers | `{"threshold_lo": 0.00766, "threshold_hi": 0.01028}` |
| `/data/ohlc` | `GET` | Historical cleaned D1 OHLCV candlestick records | `?limit=500` → Array of `{time, open, high, low, close}` |
| `/data/indicators` | `GET` | Technical indicators aligned to daily bars (Experiment A) | `?limit=500` → Array of indicators (RSI, MACD, ATR, etc.) |
| `/data/external` | `GET` | Macroeconomic series (DXY, VIX, US10Y, SPX, Silver) | Array of macroeconomic rows |
| `/data/predictions` | `GET` | Out-of-sample prediction audit log | `?experiment=A&model=rf` → Direction and probability records |
| `/data/trades` | `GET` | Simulated trade logs for backtested strategies | `?strategy=risk_aware` → Individual trade records |
| `/data/equity` | `GET` | Daily cumulative portfolio equity curves | `?strategy=risk_aware` → Array of `{date, equity}` |
| `/data/backtest-summary` | `GET` | Comparative metrics (Sharpe, Drawdown, Profit Factor) | Comparative summary JSON |
| `/data/fold-details` | `GET` | Walk-forward cross-validation fold partitions & metrics | Fold dates and test metrics |
| `/data/feature-importance` | `GET` | Gini feature importance rankings | Ranked feature importance list |
| `/data/shap` | `GET` | Generated SHAP interpretability plot URLs and CSV paths | `{csv: {...}, images: [...]}` |
| `/data/fresh-holdout` | `GET` | 2026 untouched holdout benchmark results | Model performance on unseen 2026 data |
| `/data/cost-sensitivity`| `GET` | Transaction cost sensitivity analysis matrix | Returns, drawdowns across cost levels |

---

## 14. Machine Learning Model Overview

### 1. Target Definition
The predictive target is formulated as a binary classification problem:
$$y_t = \begin{cases} 1 & \text{if } \text{Close}_{t+3} > \text{Close}_t \\ 0 & \text{otherwise} \end{cases}$$

### 2. Evaluated Model Architectures
1. **Logistic Regression (`logreg`):**
   - Median imputation + StandardScaler inside Scikit-learn Pipeline.
   - $L_2$ regularization ($C=0.1$), balanced class weights, L-BFGS solver.
2. **Random Forest Classifier (`rf`):**
   - 500 decision trees, max depth of 10, minimum leaf samples of 10, square-root feature subsampling, balanced class weights.
3. **XGBoost Classifier (`xgb`):**
   - 500 gradient-boosted trees, max depth of 4, learning rate $\eta = 0.03$, subsample ratio 0.8, histogram-based tree method.

### 3. Leakage Prevention & Validation Mechanics
- **Expanding Walk-Forward Validation:** 3 expanding temporal folds where training data expands chronologically.
- **Purged Horizon Gap:** An enforced 3-day purged gap separates the training, validation, and test sets to eliminate label overlap.
- **Validation-Based Selection:** The development trainer ranks fixed models by mean validation balanced accuracy, then log loss and model simplicity. Fold boundaries and chronological calibration are checked against UTC label maturity.

---

## 15. Screenshots Section

High-resolution visual verification screenshots captured directly from the live React web application:

| Executive Overview (`/`) | Market & Technical Analysis (`/market`) |
|:---:|:---:|
| ![Executive Overview](docs/screenshots/web/01_overview_desktop.png) | ![Market Analysis](docs/screenshots/web/02_market_analysis.png) |

| AI Direction Predictions (`/predictions`) | Volatility Risk Management (`/risk`) |
|:---:|:---:|
| ![AI Predictions](docs/screenshots/web/03_ai_predictions.png) | ![Risk Management](docs/screenshots/web/04_risk_management.png) |

| Model Comparison Leaderboard (`/models`) | Strategy Backtesting (`/backtest`) |
|:---:|:---:|
| ![Model Comparison](docs/screenshots/web/05_model_comparison.png) | ![Backtesting](docs/screenshots/web/06_backtesting.png) |

| Explainable AI / TreeSHAP (`/xai`) | Research & Architecture (`/research`) |
|:---:|:---:|
| ![Explainable AI](docs/screenshots/web/07_explainable_ai.png) | ![Research System](docs/screenshots/web/08_research_system.png) |

*(Mobile responsive drawer verification is available at [docs/screenshots/web/01_overview_mobile.png](docs/screenshots/web/01_overview_mobile.png))*

---

## 16. Usage Instructions

The project provides a unified CLI orchestrator via `run_project.py`:

```powershell
# Run the complete controlled research pipeline step-by-step
python run_project.py verify      # Run Gate 1 on the development prefix
python run_project.py collect     # Locate or collect development-only ALFRED DGS10 vintages
python run_project.py preprocess  # Build matched A/B data under outputs/development
python run_project.py train       # Execute purged development walk-forward validation
python run_project.py features    # Generate candidate features and run matched development ablations
python run_project.py select-features  # Compare subsets with nested development validation
python run_project.py predict     # Generate a frozen prediction for the latest completed D1 candle
python run_project.py web         # Launch React and FastAPI
```

`python run_project.py evaluate --help` describes the separately supplied evaluation snapshots and preselected model artifacts required by the evaluation command. The archived dashboards and backtest files are retained for research provenance. See [DATA_QUALITY_REPORT.md](DATA_QUALITY_REPORT.md) for development coverage and reproducibility.

---

## 17. Testing & Troubleshooting

### Running the Test Suite
The project contains 101 unit and integration tests across data processing, risk calculations, decision rules, backtest execution, and API contracts:

```powershell
# Run all tests
python run_project.py test

# Or run pytest directly
pytest tests/ preprocess/test_gate1.py -v
```

**Verification Status:** All 101 tests pass cleanly ($101 \text{ passed}, 0 \text{ failed}$).

### Troubleshooting Common Issues
| Issue | Cause | Solution |
|---|---|---|
| `ModuleNotFoundError: No module named 'pandas'` | Virtual environment not activated or dependencies missing | Run `.venv\Scripts\Activate.ps1` and `pip install -r requirements.txt`. |
| `Port 8000 or 5173 is in use` | A previous instance of FastAPI or Vite is still running | Terminate existing processes via Task Manager or run `netstat -ano \| findstr :8000`. |
| `Prediction returns STALE_DATA` | The latest completed candle is older than 48 hours | Expected behavior during weekends or when data is static; system correctly outputs a safe HOLD signal. |
| `mt5.initialize() = False` | MT5 terminal installed but demo account not logged in | Launch MT5 desktop client, log in to an authorized demo account, and verify in Navigator. |
| `npm run build` memory error | Node.js out of memory on large bundles | Ensure Node.js 18+ is used; run `npm run build` with default Vite configuration. |

---

## 18. Future Improvements

1. **Intraday Market Regimes:** Extending the feature extraction pipeline from daily ($D1$) down to 4-hour ($H4$) or 1-hour ($H1$) intervals to model intraday momentum and session opens (London/NY overlap).
2. **Alternative Target Formulations:** Formulating targets as triple-barrier labeling (simultaneous take-profit, stop-loss, and time barriers) rather than fixed-time horizon returns.
3. **Deep Learning Architectures:** Benchmarking Temporal Fusion Transformers (TFT) and Recurrent Neural Networks (LSTM/GRU) with attention mechanisms.
4. **Order Execution Upgrades:** Extending the MetaTrader 5 Expert Advisor to support live WebSocket communication for real-time bid/ask slippage recording.

---

## 19. Author & Contributors

- **Project Type:** Academic Final Year Project (FYP)
- **Academic Proposal:** *AI-Based Gold Trading Decision-Support System with Risk-Aware Decision Making and MetaTrader 5 Integration*
- **Maintainer:** FYP Author / Student Researcher
- **Supervision:** Department of Computer Science / Software Engineering

---

## 20. License & Disclaimer

### Academic & Research Prototype
This project is an **academic Final Year Project research prototype**. It is published solely for educational, research, and scientific verification purposes.

### Financial Disclaimer
> [!WARNING]
> **NOT FINANCIAL OR INVESTMENT ADVICE.**
> 
> The software, models, and predictions provided in this repository are for academic research only. Past performance, backtest simulations, and model probabilities do not guarantee future market outcomes. Financial trading involves substantial risk of loss. The author and institution accept no liability for any financial losses incurred through the use of this software. Live trading on real financial accounts is strictly unsupported.
