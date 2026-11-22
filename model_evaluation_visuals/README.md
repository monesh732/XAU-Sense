# D1 Gold Trading FYP — Model Evaluation & Visualization Module

A separate, read-only evaluation and visualization package for the D1
three-day-ahead gold direction prediction project at `D:/FYP/`.

It evaluates three trained models — **Logistic Regression**, **Random Forest**,
and **XGBoost** — across **Experiment A** and **Experiment B** using existing
saved predictions and probabilities. No models are trained, refit, or tuned.
No existing FYP file is modified.

## Contents

- [Installation](#installation)
- [Execution](#execution)
- [Folder structure](#folder-structure)
- [Metric definitions](#metric-definitions)
- [Graph descriptions](#graph-descriptions)
- [Hardware monitoring](#hardware-monitoring)
- [Output locations](#output-locations)
- [Reports](#reports)
- [Important cautions](#important-cautions)

## Installation

Use the existing project virtual environment. Core packages are already
installed (`numpy`, `pandas`, `scikit-learn`, `xgboost`, `scipy`, `joblib`,
`matplotlib`, `psutil`, `pynvml`).

```bat
cd D:\FYP
D:\FYP\.venv\Scripts\python.exe -m pip install -r model_evaluation_visuals\requirements.txt
```

`seaborn` is listed in `requirements.txt` but is **not** installed; all plots
use `matplotlib` only.

## Execution

From `D:/FYP/model_evaluation_visuals/`:

```bat
..\.venv\Scripts\python.exe run_evaluation.py
```

Or from the project root:

```bat
D:\FYP\.venv\Scripts\python.exe model_evaluation_visuals\run_evaluation.py
```

The script runs all six evaluation parts in sequence:

| Part | What it does |
|------|--------------|
| 2 | Confusion matrices, per-class & macro precision/recall/F1, accuracy, weighted F1 |
| 3 | ROC curves and ROC-AUC from held-out probabilities |
| 4 | Confidence scores, Brier score, ECE, reliability diagrams |
| 5 | Macro-F1 comparison and combined metric comparison graphs |
| 6 | CPU RAM and GPU VRAM monitoring during inference and training |
| 7 | Inference time benchmarking (warm-up, 100 repeats, ms/sample, throughput) |

After all parts, it generates six Markdown reports under `results/reports/`
and prints a file summary. Exit code `0` means all parts completed
successfully.

## Folder structure

```
model_evaluation_visuals/
├── evaluation/
│   ├── confusion_metrics.py        # Part 2: TP/FP/TN/FN, accuracy, precision, recall, F1, macro F1
│   ├── roc_auc_curves.py           # Part 3: ROC curves and ROC-AUC
│   ├── confidence_calibration.py   # Part 4: confidence scores, Brier, ECE, reliability
│   └── macro_f1_comparison.py      # Part 5: macro F1 + combined comparison graphs
├── monitoring/
│   ├── memory_monitor.py           # Part 6: CPU RAM + GPU VRAM monitoring
│   └── inference_time_monitor.py   # Part 7: inference time benchmarking
├── visualization/                  # reserved for future helpers
├── run_evaluation.py               # Part 8: single entry point (this file)
├── README.md
├── requirements.txt
└── results/
    ├── confusion_matrices/         # CM heatmaps (individual + combined)
    ├── roc_auc/                    # ROC curves + roc_auc_metrics.csv
    ├── confidence/                 # confidence histograms, vs-correctness, reliability
    ├── precision_recall/           # precision & recall comparison bars
    ├── macro_f1/                   # per-model macro F1 + combined comparison
    ├── comparison/                 # accuracy/precision/recall/F1/ROC-AUC/confidence bars
    ├── memory_usage/               # per-model memory + combined CPU/GPU comparisons
    ├── inference_time/             # per-model timing + combined + throughput
    ├── metrics/                    # all CSV metric tables
    └── reports/                    # six Markdown reports
```

Empty directories contain `.gitkeep` placeholders.

## Metric definitions

All metrics are computed from the real held-out test predictions
(`y_true`, `y_pred`, `y_prob`) in `outputs/results/pooled_predictions.joblib`.
Nothing is fabricated.

| Metric | Definition |
|--------|------------|
| TP / FP / TN / FN | Confusion counts; positive class = UP (1), negative = DOWN (0) |
| Accuracy | (TP + TN) / (TP + FP + TN + FN) |
| Precision (UP) | TP / (TP + FP) |
| Recall (UP) | TP / (TP + FN) |
| F1 (UP) | 2 · Precision · Recall / (Precision + Recall) |
| Macro Precision | mean of per-class precision (DOWN and UP) |
| Macro Recall | mean of per-class recall (DOWN and UP) |
| Macro F1 | arithmetic mean of per-class F1 (DOWN and UP) = sklearn `average='macro'` |
| Weighted F1 | F1 weighted by class support |
| ROC-AUC | area under the ROC curve using `y_prob` (not `y_pred`) |
| Brier score | mean squared error of `y_prob` vs `y_true` |
| ECE | Expected Calibration Error, 10 equal-width P(UP) bins, weighted by bin support |
| Confidence score | max(P(UP), P(DOWN)) × 100, range [50, 100] |
| Mean/median/min/max confidence | summary statistics of per-observation confidence |
| ms per sample | (mean batch inference time / n_test) × 1000 |
| Throughput | n_test / mean batch inference time (samples / second) |

Confidence is **not** accuracy. A 90%-confident prediction is not expected to
be correct 90% of the time; confidence measures decision certainty, while
accuracy measures correctness. Empirical correctness rates by confidence bin
are shown in the confidence vs correctness graph.

## Graph descriptions

### results/confusion_matrices/
- `logistic_regression_cm.png`, `random_forest_cm.png`, `xgboost_cm.png`
  — individual confusion matrix heatmaps with TP/FP/TN/FN values annotated.
- `combined_confusion_matrices.png` — all three matrices in one figure.

### results/roc_auc/
- `logistic_regression_roc.png`, `random_forest_roc.png`, `xgboost_roc.png`
  — individual ROC curves with AUC in the legend and a random-classifier diagonal.
- `combined_roc_comparison.png` — all three ROC curves overlaid.

### results/confidence/
- `logistic_regression_confidence.png`, `random_forest_confidence.png`, `xgboost_confidence.png`
  — per-model confidence histograms.
- `combined_confidence_comparison.png` — combined confidence comparison.
- `confidence_vs_correctness.png` — correctness rate by confidence bin.
- `reliability_diagrams.png` — predicted probability vs observed frequency.

### results/precision_recall/
- `precision_comparison.png`, `recall_comparison.png`
  — grouped bar comparisons across models and experiments.

### results/macro_f1/
- `logreg_macro_f1.png`, `rf_macro_f1.png`, `xgb_macro_f1.png`
  — per-model macro F1 with DOWN/UP per-class F1 breakdown.
- `combined_macro_f1_comparison.png` — macro F1 across models and experiments.

### results/comparison/
- `accuracy_comparison.png`, `precision_comparison.png`, `recall_comparison.png`,
  `f1_comparison.png`, `roc_auc_comparison.png`, `confidence_comparison.png`
  — grouped bar comparisons (consistent y-axis scales: 0–1 for rates, 50–100 for confidence).

### results/memory_usage/
- `logistic_regression_memory.png`, `random_forest_memory.png`, `xgboost_memory.png`
  — per-model CPU RAM before/peak/after for inference and training.
- `combined_cpu_ram_comparison.png` — peak CPU RAM across models/experiments.
- `combined_gpu_vram_comparison.png` — GPU VRAM comparison (N/A on CPU execution).

### results/inference_time/
- `logistic_regression_inference_time.png`, `random_forest_inference_time.png`, `xgboost_inference_time.png`
  — per-model inference time per fold with error bars.
- `combined_inference_time_comparison.png` — mean inference time comparison.
- `throughput_comparison.png` — samples/second comparison.

### results/metrics/
- `classification_metrics.csv`, `roc_auc_metrics.csv`, `confidence_metrics.csv`,
  `model_performance_summary.csv`, `memory_consumption.csv`, `inference_time_metrics.csv`

## Hardware monitoring

Measured during actual model evaluation (inference) and a measurement-only
training fit (discarded, not saved):

- **CPU RAM**: process RSS via `psutil`, recorded before / peak / after each call.
  Peak is sampled via a background polling thread (~2 ms interval); peaks are
  lower bounds for very short calls. This is process RSS including interpreter
  and libraries, not model-only consumption.
- **GPU VRAM**: via `pynvml`. Hardware detected: NVIDIA Quadro T2000, 4 GB VRAM.
  All models execute on CPU (scikit-learn LR/RF are CPU-only; XGBoost uses
  `tree_method='hist'`, `device=None` — no CUDA device is forced). Per-process
  GPU VRAM is not supported on the Windows WDDM driver, so GPU memory is
  reported as N/A for all records. No GPU memory values are fabricated.
- GPU inference timing was not measured; whether GPU would be faster than CPU
  for this dataset cannot be determined from this benchmark.

Measurement limitations: background processes and shared GPU memory affect
readings; allocator retention can raise 'before' across sequential measurements.

## Output locations

| Output | Path |
|--------|------|
| Graphs (all parts) | `results/{confusion_matrices,roc_auc,confidence,precision_recall,macro_f1,comparison,memory_usage,inference_time}/` |
| CSV metrics | `results/metrics/` |
| Markdown reports | `results/reports/` |

## Reports

Six Markdown reports under `results/reports/`:

1. `model_evaluation_report.md` — executive summary with consolidated performance table and baseline comparison.
2. `confusion_matrix_report.md` — confusion matrices (TP/FP/TN/FN) and per-class metrics.
3. `classification_metrics_report.md` — full precision/recall/F1 table with macro and weighted averages.
4. `resource_consumption_report.md` — CPU RAM and GPU VRAM measurements with hardware and limitations.
5. `inference_time_report.md` — inference timing (mean, median, std, ms/sample, throughput) and GPU note.
6. `confidence_calibration_report.md` — confidence scores, Brier score, ECE, and calibration methodology.

## Important cautions

- **No retraining.** This module reads existing saved artifacts only. It does not
  train, refit, tune, or modify any model, prediction, split, or existing FYP file.
- **No fabricated results.** All numbers come from real `y_true` / `y_pred` /
  `y_prob` measurements. Missing or unavailable measurements (e.g., GPU VRAM on
  CPU execution) are reported as N/A, not invented.
- **Confidence is not accuracy.** See metric definitions above.
- **`*_final.joblib` models** were refit on all labelled data through the latest
  date; they are production/refit artifacts, not out-of-sample test artifacts.
- **`*_fold*.joblib` models** were fit on training + validation folds. The
  canonical out-of-sample predictions are in `pooled_predictions.joblib` and
  `fold_results.csv`.
- **Baseline comparison:** the dataset is ~55% UP-labelled. The always-UP
  baseline accuracy is ≈ 0.617; no model exceeds it. This is reported honestly.
- **Experiment B** has stored feature metadata (45 columns) that differs from
  the fitted pipeline's actual inputs (42 columns); the pipeline's actual inputs
  are used and missing columns are handled by the fitted imputer. No values are
  fabricated.