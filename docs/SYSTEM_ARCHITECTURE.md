# System Architecture — AI Gold Trading FYP

## Overview

The system follows a layered architecture with seven research layers, strict separation between research/training and deployment/inference, and frozen parameters for production use.

```mermaid
flowchart TD
    %% Data Layer
    subgraph L1[Layer 1: Data Collection]
        H1[data/XAUUSD_H1.csv<br>45,583 H1 bars]
        DXY[ext/dxy.csv]
        VIX[ext/vix.csv]
        SPX[ext/spx.csv]
        SIL[ext/silver.csv]
        U10Y[ext/us10y.csv<br>FRED DGS10]
    end

    %% Preprocessing
    subgraph L2[Layer 2: Feature Engineering]
        PREP[preprocess/preprocess.py<br>H1→D1, features, label]
        EXPA[out/features_experiment_A.csv<br>31 technical]
        EXPB[out/features_experiment_B.csv<br>45 total]
    end

    %% Models
    subgraph L3[Layer 3: Prediction Models]
        TRAIN[models/train_experiments.py<br>Walk-forward CV]
        LR[Logistic Regression]
        RF[Random Forest<br>SELECTED]
        XGB[XGBoost]
        METRICS[models/evaluate.py<br>Metrics + tests]
    end

    %% Risk
    subgraph L4[Layer 4: Risk Estimation]
        RISK[risk/risk_engine.py<br>vol_20, thresholds, sizing]
    end

    %% Decision
    subgraph L5[Layer 5: Decision Engine]
        DEC[decision/decision_engine.py<br>BUY/SELL/HOLD]
    end

    %% Backtest
    subgraph L6[Layer 6: Backtesting]
        BT[backtest/engine.py<br>PO vs RA strategies]
    end

    %% Deployment
    subgraph L7[Layer 7: Deployment]
        FRZ[artifacts/frozen/v1/<br>Frozen artifact]
        INF[inference/predictor.py<br>Frozen inference]
        API[api/main.py<br>FastAPI service]
        DSH[dashboard/app.py<br>Streamlit dashboard]
        MT5[mt5/<br>Bridge + EA]
    end

    %% Data flow
    H1 --> PREP
    DXY & VIX & SPX & SIL & U10Y --> PREP
    PREP --> EXPA & EXPB
    EXPA & EXPB --> TRAIN
    TRAIN --> LR & RF & XGB
    LR & RF & XGB --> METRICS
    METRICS --> FRZ
    RISK --> DEC
    DEC --> BT
    FRZ --> INF
    INF --> API & DSH
    BT --> DSH
    INF --> MT5

    style L1 fill:#e1f5e1,stroke:#333
    style L2 fill:#e1e1f5,stroke:#333
    style L3 fill:#f5e1e1,stroke:#333
    style L4 fill:#f5f5e1,stroke:#333
    style L5 fill:#e1f5f5,stroke:#333
    style L6 fill:#f5e1f5,stroke:#333
    style L7 fill:#e1e1e1,stroke:#333
```

## Data Flow

```
H1 CSV + External CSVs
    ↓
preprocess.py (H1→D1, UTC normalize, availability-aware merge)
    ↓
features_experiment_A.csv (31 tech) / features_experiment_B.csv (45 total)
    ↓
train_experiments.py (purged walk-forward, validation-based selection)
    ↓
out/d1_train_{A,B}/ (model.joblib, oos_metrics.csv, config.json)
    ↓
scripts/freeze.py → artifacts/frozen/v1/ (frozen artifact)
    ↓
inference/predictor.py (frozen inference, no retraining)
    ↓
decision/decision_engine.py (BUY/SELL/HOLD)
    ↓
backtest/engine.py (strategy evaluation)  OR  api/main.py (inference API)
    ↓
dashboard/app.py (Streamlit)  OR  mt5/bridge.py → mt5/GoldRiskAwareEA.mq5
```

## Component Responsibilities

| Component | Responsibility |
|-----------|---------------|
| `preprocess/preprocess.py` | H1→D1 conversion, feature engineering, label generation, leakage checks |
| `models/train_experiments.py` | Walk-forward training, validation-based selection, artifact saving |
| `models/model_factory.py` | Model pipeline definitions (LR, RF, XGB) |
| `models/evaluate.py` | Classification metrics, statistical tests (PT, DM, bootstrap) |
| `risk/risk_engine.py` | Volatility, frozen thresholds, risk states, position sizing |
| `decision/decision_engine.py` | BUY/SELL/HOLD decision logic, reason codes |
| `backtest/engine.py` | Execution timeline, cost model, equity simulation, metrics |
| `inference/predictor.py` | Frozen inference (load artifact, predict, decide) |
| `api/main.py` | FastAPI inference service (localhost) |
| `dashboard/app.py` | Streamlit experimental dashboard (8 pages) |
| `mt5/bridge.py` | Python-MQL5 signal/result bridge (file-based) |
| `mt5/GoldRiskAwareEA.mq5` | MQL5 Expert Advisor (demo-only, dry-run default) |

## Security Boundaries

- No credentials stored in code (.env.example has empty placeholders)
- Artifact integrity verified via SHA-256 hashes on load
- MT5 EA: demo-only enforcement, dry-run default, kill switch
- API: binds to localhost by default, fail-safe HOLD on errors
- No auto-retraining in inference path

## Data Integrity

- All external merges use availability-aware as-of joins (no future backfilling)
- Walk-forward gap = 3 bars (prevents label leakage across folds)
- Thresholds fitted on train+val only, frozen before test
- Last 3 D1 rows unlabelled (no future data for inference)
