# Confidence & Calibration Report

Generated: 2026-11-20 02:23:16

Confidence score = max(P(UP), P(DOWN)) × 100, range [50, 100]. Calibration diagnostics: Brier score and Expected Calibration Error (ECE, 10 equal-width P(UP) bins). Reliability diagrams and confidence-vs-correctness plots are generated from held-out test probabilities only.

### Confidence & calibration metrics
| experiment | model  | n_test      | mean_confidence | median_confidence | min_confidence | max_confidence | brier_score | ece      |
|------------|--------|-------------|-----------------|-------------------|----------------|----------------|-------------|----------|
| A          | logreg | 600.000000  | 55.902043       | 54.529640         | 50.012238      | 94.386262      | 0.252200    | 0.130949 |
| A          | rf     | 600.000000  | 56.133726       | 55.654462         | 50.055924      | 70.700696      | 0.250240    | 0.125995 |
| A          | xgb    | 600.000000  | 62.265705       | 60.903893         | 50.056037      | 89.087365      | 0.256659    | 0.120763 |
| B          | logreg | 600.000000  | 58.357745       | 56.231437         | 50.004080      | 97.145786      | 0.263128    | 0.131293 |
| B          | rf     | 600.000000  | 55.198853       | 54.275412         | 50.050805      | 70.811195      | 0.248396    | 0.108279 |
| B          | xgb    | 600.000000  | 62.312647       | 61.184002         | 50.098541      | 91.756070      | 0.260227    | 0.117617 |
| POOLED     | logreg | 1200.000000 | 57.129894       | 55.301753         | 50.004080      | 97.145786      | 0.257664    | 0.130424 |
| POOLED     | rf     | 1200.000000 | 55.666289       | 54.788797         | 50.050805      | 70.811195      | 0.249318    | 0.117137 |
| POOLED     | xgb    | 1200.000000 | 62.289176       | 61.103499         | 50.056037      | 91.756070      | 0.258443    | 0.113153 |


### Confidence is not accuracy
Confidence measures decision certainty (max class probability), not the probability of being correct. A 90%-confident prediction is not expected to be correct 90% of the time; empirical correctness rates by confidence bin are shown in the confidence vs correctness graph.

### Calibration method
No probability-calibration transform (Platt scaling / isotonic regression) was fitted or applied. Only held-out test probabilities are available, so fitting a calibration map here would leak test data. Brier score, reliability diagrams, and ECE are diagnostic summaries of the uncalibrated predictions.

### Graphs
- `results/confidence/logistic_regression_confidence.png`
- `results/confidence/random_forest_confidence.png`
- `results/confidence/xgboost_confidence.png`
- `results/confidence/combined_confidence_comparison.png`
- `results/confidence/confidence_vs_correctness.png`
- `results/confidence/reliability_diagrams.png`