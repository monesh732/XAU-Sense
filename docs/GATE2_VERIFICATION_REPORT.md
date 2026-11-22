# Gate 2 Verification Report — Prediction Models

**Project:** AI Gold Trading FYP | **Gate:** 2 (Prediction Models)
**Status:** VERIFIED

## Summary

All three required models (Logistic Regression, Random Forest, XGBoost) trained and evaluated under both Experiment A (technical only) and Experiment B (technical + 5 external indicators) using purged expanding-window walk-forward validation. Model selection is validation-based (ROC-AUC), never test-based. No model beats the majority baseline.

## Implementation

- `models/train_experiments.py` — walk-forward training script
- `models/model_factory.py` — model definitions
- `models/evaluate.py` — metrics and statistical tests
- `preprocess/preprocess.py` — `walk_forward_splits()`, `make_model()`

## Methodology

- 3-fold purged expanding window (gap = 3 bars = 3-day horizon)
- Fold 1: train 2019-03→2022-12, val 2022-12→2023-09, test 2023-09→2024-06
- Fold 2: train 2019-03→2023-09, val 2023-09→2024-06, test 2024-06→2025-03
- Fold 3: train 2019-03→2024-06, val 2024-06→2025-03, test 2025-03→2025-12
- All preprocessing (imputation, scaling) inside sklearn pipelines, fitted per-fold only
- Random seed 42 for reproducibility

## Results (OOS Test Folds, 582 samples, up-rate 60.1%)

| Experiment | Model | Accuracy | Bal. Acc. | ROC-AUC | F1 | Precision | Recall | Log Loss | Brier |
|------------|-------|----------|-----------|---------|-----|-----------|--------|----------|-------|
| A | Logistic Regression | 0.6065 | 0.5086 | 0.5231 | 0.7519 | 0.6056 | 0.9914 | 0.6784 | 0.2427 |
| A | Random Forest | 0.6048 | 0.5058 | 0.5151 | 0.7516 | 0.6042 | 0.9943 | 0.6775 | 0.2422 |
| A | XGBoost | 0.5395 | 0.5205 | 0.5366 | 0.6160 | 0.6178 | 0.6143 | 0.7220 | 0.2609 |
| B | Logistic Regression | 0.5533 | 0.4905 | 0.4941 | 0.6829 | 0.5957 | 0.8000 | 0.7069 | 0.2564 |
| B | Random Forest | 0.5997 | 0.4986 | 0.5100 | 0.7497 | 0.6007 | 0.9971 | 0.6790 | 0.2429 |
| B | XGBoost | 0.5206 | 0.5121 | 0.4969 | 0.5817 | 0.6120 | 0.5543 | 0.7444 | 0.2723 |

**Majority baseline (always-UP): 60.1% accuracy.** No model meaningfully exceeds it.

## Model Selection (Validation-Based)

Selection metric: validation ROC-AUC (mean across folds).

**Experiment A:** RF (0.5074) > XGB (0.4962) > LR (0.4612) → **RF selected**
**Experiment B:** RF (0.5125) > XGB (0.5065) > LR (0.4747) → **RF selected**

Selection was made on validation data only; test results were not examined before selection.

## Baselines

- Majority-class baseline: ~60.1% accuracy (always-UP)
- All models below or equal to baseline on balanced accuracy (~50%) and ROC-AUC (~0.50-0.54)

## SHAP Explainability

- `scripts/shap_explain.py` — SHAP analysis for RF (Experiment A)
- Outputs: `out/shap/shap_global_importance.csv`, `shap_summary_beeswarm.png`, `shap_mean_abs_bar.png`, `shap_waterfall_0..4.png`
- Top feature: `close_sma50_ratio` (mean |SHAP| = 0.0214)

## Acceptance Criteria

| Criterion | Status |
|-----------|--------|
| All 3 models execute | VERIFIED |
| Both experiments completed | VERIFIED |
| Validation-based selection verified | VERIFIED |
| Purging + chronological evaluation tests pass | VERIFIED |
| Predictions contain probability outputs | VERIFIED |
| Baseline comparisons exist | VERIFIED |
| SHAP + interpretability outputs generated | VERIFIED |
| Actual results + limitations documented | VERIFIED |

**Gate 2: VERIFIED**
