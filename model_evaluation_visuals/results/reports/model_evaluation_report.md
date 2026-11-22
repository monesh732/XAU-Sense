# D1 Gold Trading FYP — Model Evaluation Report

Generated: 2026-11-20 02:23:16

## Executive Summary

This report summarizes the complete evaluation of three models — Logistic Regression (logreg), Random Forest (rf), and XGBoost (xgb) — across Experiment A and Experiment B, using the held-out walk-forward test sets. No models were trained or retrained; all metrics are computed from existing saved predictions and probabilities.

### Parts completed
- Part 2 — Confusion Matrix / Classification Metrics: OK
- Part 3 — ROC Curves / ROC-AUC: OK
- Part 4 — Confidence Score / Probability Calibration: OK
- Part 5 — Macro F1 / Model Comparison: OK
- Part 6 — Memory Consumption Monitoring: FAILED
- Part 7 — Inference Time Benchmarking: OK

### Consolidated performance summary (pooled A + B, n = 1200)
| model       | n_test      | accuracy | precision_up | recall_up | f1_up    | macro_precision | macro_recall | macro_f1 | weighted_f1 | roc_auc  | brier_score | mean_confidence |
|-------------|-------------|----------|--------------|-----------|----------|-----------------|--------------|----------|-------------|----------|-------------|-----------------|
| logreg      | 1200.000000 | 0.513333 | 0.629139     | 0.513514  | 0.565476 | 0.512556        | 0.513278     | 0.506223 | 0.520049    | 0.517970 | 0.257664    | 57.129894       |
| rf          | 1200.000000 | 0.522500 | 0.640809     | 0.513514  | 0.570143 | 0.523864        | 0.525235     | 0.516561 | 0.529064    | 0.548837 | 0.249318    | 55.666289       |
| xgb         | 1200.000000 | 0.550833 | 0.642150     | 0.613514  | 0.627505 | 0.531014        | 0.531757     | 0.530961 | 0.553488    | 0.537030 | 0.258443    | 62.289176       |
| always_up   | 1200.000000 | 0.616667 | 0.616667     | 1.000000  | 0.762887 | 0.308333        | 0.500000     | 0.381443 | 0.470447    | n/a      | n/a         | n/a             |
| always_down | 1200.000000 | 0.383333 | 0.000000     | 0.000000  | 0.000000 | 0.191667        | 0.500000     | 0.277108 | 0.212450    | n/a      | n/a         | n/a             |


### Baseline comparison
The dataset is approximately 55% UP-labelled. The always-UP baseline achieves accuracy ≈ 0.617; the always-DOWN baseline ≈ 0.383. No model exceeds the always-UP baseline on accuracy. This is reported honestly — the models are weakly predictive on this task and do not beat a trivial majority-class rule.

## Output locations
- Graphs: `results/{confusion_matrices,roc_auc,confidence,precision_recall,`
  `macro_f1,comparison,memory_usage,inference_time}/`
- Metrics CSV: `results/metrics/`
- Reports: `results/reports/`