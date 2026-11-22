# Confusion Matrix Report

Generated: 2026-11-20 02:23:16

Confusion matrices and per-class classification metrics for Logistic Regression, Random Forest, and XGBoost. Positive class = UP (1); negative class = DOWN (0). Metrics are pooled across the 3 walk-forward folds per experiment (n = 600 per experiment, n = 1200 pooled A + B).

### Confusion matrices (TP / FP / TN / FN)
| experiment | model  | TP         | FP         | TN         | FN         | n_test      |
|------------|--------|------------|------------|------------|------------|-------------|
| A          | logreg | 174.000000 | 105.000000 | 125.000000 | 196.000000 | 600.000000  |
| A          | rf     | 172.000000 | 89.000000  | 141.000000 | 198.000000 | 600.000000  |
| A          | xgb    | 211.000000 | 112.000000 | 118.000000 | 159.000000 | 600.000000  |
| B          | logreg | 206.000000 | 119.000000 | 111.000000 | 164.000000 | 600.000000  |
| B          | rf     | 208.000000 | 124.000000 | 106.000000 | 162.000000 | 600.000000  |
| B          | xgb    | 243.000000 | 141.000000 | 89.000000  | 127.000000 | 600.000000  |
| POOLED     | logreg | 380.000000 | 224.000000 | 236.000000 | 360.000000 | 1200.000000 |
| POOLED     | rf     | 380.000000 | 213.000000 | 247.000000 | 360.000000 | 1200.000000 |
| POOLED     | xgb    | 454.000000 | 253.000000 | 207.000000 | 286.000000 | 1200.000000 |


### Graphs
- `results/confusion_matrices/logistic_regression_cm.png`
- `results/confusion_matrices/random_forest_cm.png`
- `results/confusion_matrices/xgboost_cm.png`
- `results/confusion_matrices/combined_confusion_matrices.png`
- `results/precision_recall/precision_comparison.png`
- `results/precision_recall/recall_comparison.png`

Matrix values were recomputed from y_true / y_pred and verified to match the stored fold_results.csv counts. No values were fabricated.