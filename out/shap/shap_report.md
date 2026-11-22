# SHAP Explainability Report — AI Gold Trading FYP

## Model
- Selected model: Random Forest (Experiment A, technical features only)
- Horizon: 3 trading days
- Background data: earliest 70% of labelled history (training-period only)
- Background rows: 1362
- Individual explanations: 20 (OOS test-fold rows)

## Global Feature Importance (mean |SHAP|)
Top feature: close_sma50_ratio
Full ranking: out/shap/shap_global_importance.csv

## Interpretation Notes
- SHAP values explain individual model predictions; they do NOT establish causation.
- A model probability is not a guaranteed trading outcome.
- Experiment A uses technical features only (no external indicators), so the
  technical vs external split shows 100% technical contribution by design.
- Technical share of |SHAP|: 0.1577 / 0.1577 = 100.0%

## Files
- shap_global_importance.csv — mean |SHAP| per feature
- shap_summary_beeswarm.png — summary beeswarm plot
- shap_mean_abs_bar.png — mean absolute SHAP bar chart
- shap_waterfall_0..4.png — individual prediction waterfall plots
- shap_tech_vs_ext.csv — feature-group contribution split
- logreg_coefficients.csv — LR coefficients (reference)

## Limitations
- SHAP is computed on historical OOS data; live explanations may differ.
- TreeExplainer with tree_path_dependent perturbation approximates interventional SHAP.
- Feature importance does not imply predictive edge (see model results: AUC ≈ 0.51).
