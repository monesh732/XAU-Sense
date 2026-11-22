# Classification Metrics Report

Generated: 2026-11-20 02:23:16

Per-class (DOWN / UP) and macro-averaged precision, recall, and F1, plus accuracy and weighted F1. Macro F1 = arithmetic mean of the DOWN and UP per-class F1 scores, verified against scikit-learn's macro average.

### Full metrics table
| experiment | model  | accuracy | precision_up | recall_up | f1_up    | macro_precision | macro_recall | macro_f1 | weighted_f1 | precision_down | recall_down | f1_down  |
|------------|--------|----------|--------------|-----------|----------|-----------------|--------------|----------|-------------|----------------|-------------|----------|
| A          | logreg | 0.498333 | 0.623656     | 0.470270  | 0.536210 | 0.506532        | 0.506874     | 0.494965 | 0.504589    | 0.389408       | 0.543478    | 0.453721 |
| A          | rf     | 0.521667 | 0.659004     | 0.464865  | 0.545166 | 0.537467        | 0.538954     | 0.520386 | 0.526168    | 0.415929       | 0.613043    | 0.495606 |
| A          | xgb    | 0.548333 | 0.653251     | 0.570270  | 0.608947 | 0.539622        | 0.541657     | 0.537215 | 0.553952    | 0.425993       | 0.513043    | 0.465483 |
| B          | logreg | 0.528333 | 0.633846     | 0.556757  | 0.592806 | 0.518741        | 0.519683     | 0.516205 | 0.534078    | 0.403636       | 0.482609    | 0.439604 |
| B          | rf     | 0.523333 | 0.626506     | 0.562162  | 0.592593 | 0.511014        | 0.511516     | 0.509148 | 0.528618    | 0.395522       | 0.460870    | 0.425703 |
| B          | xgb    | 0.553333 | 0.632812     | 0.656757  | 0.644562 | 0.522425        | 0.521857     | 0.521833 | 0.550470    | 0.412037       | 0.386957    | 0.399103 |
| POOLED     | logreg | 0.513333 | 0.629139     | 0.513514  | 0.565476 | 0.512556        | 0.513278     | 0.506223 | 0.520049    | 0.395973       | 0.513043    | 0.446970 |
| POOLED     | rf     | 0.522500 | 0.640809     | 0.513514  | 0.570143 | 0.523864        | 0.525235     | 0.516561 | 0.529064    | 0.406919       | 0.536957    | 0.462980 |
| POOLED     | xgb    | 0.550833 | 0.642150     | 0.613514  | 0.627505 | 0.531014        | 0.531757     | 0.530961 | 0.553488    | 0.419878       | 0.450000    | 0.434418 |


### Macro F1 definition
Macro F1 = (F1_DOWN + F1_UP) / 2. It treats both classes equally regardless of class imbalance, unlike weighted F1 which weights by class support.

### Graphs
- `results/comparison/accuracy_comparison.png`
- `results/comparison/precision_comparison.png`
- `results/comparison/recall_comparison.png`
- `results/comparison/f1_comparison.png`
- `results/macro_f1/combined_macro_f1_comparison.png`