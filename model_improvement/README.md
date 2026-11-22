# Model Improvement — D1 Gold Trading Decision-Support System

## Overview

This directory contains all improvement work for the Final Year Project:
"AI-Based Gold Trading Decision-Support System with Risk-Aware Decision Making and MetaTrader 5 Integration."

All improvement work is contained under `D:/FYP/model_improvement/`. Original project files
under `D:/FYP/outputs/`, `D:/FYP/preprocess/`, `D:/FYP/models/`, etc. are preserved unchanged.

## Directory Structure

| Directory | Contents | Part |
|-----------|----------|------|
| `audit/` | 6 audit reports (inspection, target, baseline discrepancy, leakage, data quality, summary) | Part 1 |
| `baselines/` | baseline results, comparison, analysis, fold-level metrics, confusion matrices, visualizations | Part 2 |
| `feature_engineering/` | feature dictionary, engineered features, correlation analysis, quality report, group comparison, summary | Part 3 |
| `optimization/` | optimization configurations, results, best parameters, model comparison, optimization report, runtime comparison | Part 4 |
| `ablation/` | ablation results, fold-level metrics, contribution analysis, comparison graphs, selected feature set | Part 5 |
| `validation/` | walk-forward results, fold-level performance, confidence intervals, statistical tests, generalization analysis, final validation report | Part 6 |
| `regime_analysis/` | regime definitions, regime performance, comparison graphs, regime analysis, summary | Part 7 |
| `final_report/` | Final comprehensive research report | Part 8 |
| `visualizations/` | Improvement-specific comparison charts | Part 8 |
| `outputs/` | Pipeline outputs (us10y cache, etc.) | — |

## Key Files

| File | Description |
|------|-------------|
| `run_improvement.py` | Reproducible pipeline entry point (Parts 1-8) |
| `requirements.txt` | Python dependencies |
| `README.md` | This file |
| `data.py` | Data loading (reuses preprocess.preprocess from main project) |

## Part Summaries

### Part 1 — Audit
Comprehensive inspection of the existing project. Found that the pipeline is leakage-safe,
the target is correctly implemented, but no model beats the Always-UP baseline (61.67%).

### Part 2 — Baselines
Simple baselines (Always-UP, Always-DOWN, momentum, SMA direction) evaluated against
existing ML models. No ML model beats Always-UP on accuracy.

### Part 3 — Feature Engineering
7 feature group configurations (31-74 features), all leakage-safe. us10y (US 10Y yield)
was fetched and added to complete the 5 approved external series. No consistent improvement
from added features.

### Part 4 — Optimization
Controlled hyperparameter optimization for LR, RF, XGBoost. Optimization did NOT improve
performance — expanded feature set + hyperparameter search caused overfitting on ~2,000
observations. CPU recommended over GPU for XGBoost on this dataset size.

### Part 5 — Ablation
Feature-group contribution analysis. No feature group consistently improves performance.
Configuration A (technical indicators only, 31 features) recommended.

### Part 6 — Robust Validation
Statistical significance testing with Holm-Bonferroni correction. No test survives correction.
Models do not demonstrate reliable out-of-sample predictive value.

### Part 7 — Regime Analysis
Performance by market regime (volatility × trend). No regime demonstrates predictive edge.

### Part 8 — Final Report
Complete original vs improved comparison, explainability, calibration analysis, limitations,
and final verdict.

## Main Result

**No machine-learning model demonstrated reliable out-of-sample predictive value** for the
three-trading-day-ahead XAUUSD direction task. All models perform at or near random
discrimination (balanced accuracy ~0.50-0.54, ROC-AUC ~0.52-0.56, MCC near zero).

The Always-UP simple baseline (~61.67% accuracy in test periods) is not beaten by any ML
model on a statistically significant basis.

## Research Integrity

- Target unchanged: y_t = 1 if Close(t+3) > Close(t), else 0
- D1 unchanged (no H1/intraday conversion)
- No SMC, reinforcement learning, or deep learning
- No test-set tuning (feature selection, hyperparameter optimization, threshold selection,
  model selection, and calibration all completed before final test)
- No fabricated results; all metrics computed from actual execution
- Original models and outputs preserved unchanged
- Reproducible random seed (42)
- Statistical limitations honestly disclosed
- Negative results reported honestly

## Reproduction

```bash
# From D:/FYP/model_improvement/
python run_improvement.py

# Run only a specific part
python run_improvement.py --part 6

# Skip specific parts
python run_improvement.py --skip-parts 1,3,5
```

## Dependencies

Install with: `pip install -r requirements.txt`

Or use the project's existing virtual environment:
`D:/FYP/.venv/Scripts/python.exe -m pip install -r requirements.txt`

## Contact

Final Year Project — AI-Based Gold Trading Decision-Support System
