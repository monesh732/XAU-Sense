# Project Inspection Report — D1 Gold Trading FYP

**Inspection date:** 2026-11-19  
**Project root:** `D:/FYP/`  
**Purpose:** Document the existing trained models, predictions, evaluation
scripts, splits, and results before building the separate
`model_evaluation_visuals` module.

**Scope note:** This report records file locations, schemas, and structural
facts only. Performance values are not copied here; they remain in the existing
CSV/JOBLIB files referenced below. No existing file was modified and no model
was retrained.

## Verdict

The existing project has a complete out-of-sample evaluation record for three
models (`logreg`, `rf`, `xgb`) across two experiments (`A`, `B`) and three
walk-forward folds. The saved test predictions, actual labels, probabilities,
metrics, and statistical tests are sufficient to build the Part 2 evaluation
visualizations without retraining. The three models were evaluated on
comparable test observations: the test dates, sample counts, and `y_true`
sequences are identical across all model/experiment runs for each fold.

---

## a. Saved trained models found

All saved model files are `.joblib` dictionaries. There are 12 files per
experiment (3 models × 3 folds + 3 final models), 24 files total.

### Experiment A — `outputs/experiment_A/models/`

```text
logreg_fold0.joblib
logreg_fold1.joblib
logreg_fold2.joblib
logreg_final.joblib
rf_fold0.joblib
rf_fold1.joblib
rf_fold2.joblib
rf_final.joblib
xgb_fold0.joblib
xgb_fold1.joblib
xgb_fold2.joblib
xgb_final.joblib
```

### Experiment B — `outputs/experiment_B/models/`

```text
logreg_fold0.joblib
logreg_fold1.joblib
logreg_fold2.joblib
logreg_final.joblib
rf_fold0.joblib
rf_fold1.joblib
rf_fold2.joblib
rf_final.joblib
xgb_fold0.joblib
xgb_fold1.joblib
xgb_fold2.joblib
xgb_final.joblib
```

### Saved dictionary contents

- Fold models (`*_fold{0,1,2}.joblib`) contain:
  - `pipeline` — fitted scikit-learn pipeline / XGBoost pipeline
  - `features` — ordered feature-column list
  - `fold` — fold index
  - `train_end_date` — last date used for fitting that fold model
  - `val_metrics` — validation metrics recorded by the training script
- Final models (`*_final.joblib`) contain:
  - `pipeline` — refitted pipeline
  - `features` — ordered feature-column list
  - `train_end_date` — last date in the full labelled dataset
  - `n_samples` — number of labelled samples used for the refit
  - `up_rate` — target base rate for the refit data

### Provenance and important distinction

- Fold and final models appear to have been produced by the existing training
  scripts: `models/train_d1.py` for Experiment A and
  `preprocess/experiment_b.py` for Experiment B. Both use
  `models/model_factory.py`.
- `models/evaluate_framework.py` does **not** persist fitted pipelines; it only
  saves metrics and pooled predictions.
- Per `models/train_d1.py`, saved fold models are fit on the training fold plus
  the validation fold. `models/evaluate_framework.py` evaluates models fit on
  the training fold only (with validation used for hyperparameter selection).
  The test periods are the same, but the training composition differs.
- `*_final.joblib` models are refit on all labelled data through the latest
  available date, so they are not out-of-sample artifacts and must not be used
  to claim test performance.

---

## b. Saved test predictions and actual test labels

### `outputs/results/pooled_predictions.joblib`

- Python type: `list`
- Length: 18 records (2 experiments × 3 models × 3 folds)
- Each record is a `dict` with these keys:
  - `experiment` (`str`, `"A"` or `"B"`)
  - `model` (`str`, `"logreg"`, `"rf"`, or `"xgb"`)
  - `fold` (`int`, `0`, `1`, or `2`)
  - `y_true` (`list` of actual binary labels)
  - `y_pred` (`list` of predicted binary labels)
  - `y_prob` (`list` of predicted probabilities for the positive class)
- There is **no per-observation date/timestamp key** in this file.
- The file stores the out-of-sample test predictions produced by
  `models/evaluate_framework.py`.

### `outputs/results/fold_results.csv`

- One row per experiment/model/fold (18 rows).
- Contains split dates (`train_start`, `train_end`, `val_start`, `val_end`,
  `test_start`, `test_end`), sample counts (`n_train`, `n_val`, `n_test`), and
  confusion counts (`tn`, `fp`, `fn`, `tp`).
- Actual test labels can be reconstructed from `tn + fp + fn + tp` and are
  available directly in `pooled_predictions.joblib`.
- `n_test` is 200 for each fold and each experiment.
- `outputs/results/fold_results_A.csv` and `fold_results_B.csv` contain the
  same fold/test period information plus timing columns.

### Experiment-specific result CSVs

- `outputs/experiment_A/results/experiment_A_results.csv`
- `outputs/experiment_B/results/experiment_B_results.csv`

These include `model`, `fold`, `period`, `n_samples`, `n_positive`,
`n_negative`, `up_rate`, metrics, confusion counts, baselines, and statistical
test columns for the scripts that generated the saved models.

---

## c. Existing evaluation scripts and metrics

| File | Role | Key outputs / metrics |
|---|---|---|
| `models/evaluate_framework.py` | Canonical statistically defensible evaluation framework. Expanding-window walk-forward, validation-only model selection, baselines, block-bootstrap CIs, Diebold–Mariano and Pesaran–Timmermann tests, Holm correction. | `fold_results.csv`, `fold_results_A.csv`, `fold_results_B.csv`, `aggregate_results_A.csv`, `aggregate_results_B.csv`, `model_comparison.csv`, `model_pairwise_comparison.csv`, `experiment_comparison.csv`, `training_time_comparison.csv`, `pooled_predictions.joblib` |
| `models/evaluate.py` | Lower-level metric and statistical helper module (metrics, block-bootstrap CI, Pesaran–Timmermann, Diebold–Mariano, result serialization). | Used by `models/train_d1.py` and `preprocess/experiment_b.py` |
| `models/train_d1.py` | Experiment A walk-forward training and evaluation; saves fold/final models and `experiment_A_results.csv`. | `outputs/experiment_A/models/*`, `outputs/experiment_A/results/experiment_A_results.csv`, `experiment_A_config.json` |
| `preprocess/experiment_b.py` | Experiment B feature construction, walk-forward training/evaluation, final refits, and B-vs-A comparison. | `out/features_experiment_B.csv`, `outputs/experiment_B/models/*`, `outputs/experiment_B/results/experiment_B_results.csv`, `experiment_B_config.json`, `experiment_B_vs_A_comparison.csv` |
| `models/generate_report.py` | Builds the existing markdown evaluation report from saved CSVs. | `outputs/results/model_evaluation_report.md` |
| `models/model_factory.py` | Leakage-safe model definitions and feature validation for Experiment A. | Model pipelines used by `models/train_d1.py` |
| `models/benchmark_gpu.py` / `models/model_factory_gpu.py` | XGBoost CPU vs GPU benchmarking and GPU model factory. | `outputs/results/benchmark_exp_a/*`, `outputs/results/benchmark_exp_b/*`, `gpu_benchmark.csv` |

### Metrics available in the saved result tables

- Classification: `accuracy`, `balanced_accuracy`, `precision`, `recall`,
  `f1_score`, `roc_auc`, `log_loss`, `brier_score`, `brier_skill`.
- Uncertainty: `acc_ci_lo/hi`, `bal_acc_ci_lo/hi`, `f1_ci_lo/hi`,
  `auc_ci_lo/hi` (fold-level and pooled variants).
- Baselines: `majority_accuracy`, `always_up_accuracy`,
  `always_down_accuracy`, majority-class variants in experiment-specific CSVs.
- Statistical tests: `pt_stat`, `pt_p_value`, `dm_stat`, `dm_p_two_sided`,
  `dm_p_model_better`, plus Holm-corrected columns in the comparison tables.
- Confusion counts: `tn`, `fp`, `fn`, `tp`.
- Timing: `train_time_s`, `val_time_s`, `test_pred_time_s` in
  `fold_results_A.csv`/`fold_results_B.csv`, and aggregate timing columns in
  `training_time_comparison.csv`.

---

## d. Existing walk-forward test splits

Both experiments use the same three-fold expanding-window walk-forward layout,
documented in `outputs/results/fold_results.csv` and in the experiment configs:

| Fold | Train | Validation | Test |
|---|---|---|---|
| 0 | 2019-03-12 → 2023-01-24 | 2023-01-30 → 2023-11-06 | 2023-11-10 → 2024-08-20 |
| 1 | 2019-03-12 → 2023-11-01 | 2023-11-07 → 2024-08-15 | 2024-08-21 → 2025-05-30 |
| 2 | 2019-03-12 → 2024-08-12 | 2024-08-16 → 2025-05-27 | 2025-06-02 → 2026-03-10 |

Structural split settings recorded in the configs:

- Initial training samples: 1000
- Validation samples per fold: 200
- Test samples per fold: 200
- Purge gap: 3 samples (the 3-day prediction horizon)
- Number of folds: 3
- Total labelled samples: 1946

Verification performed for this report: for each fold, the test dates and
`n_test` are identical in Experiments A and B, and the `y_true` sequence is
identical across all six model/experiment runs.

---

## e. Model probability outputs

- Positive-class probabilities are stored in
  `outputs/results/pooled_predictions.joblib` under the `y_prob` key for every
  experiment/model/fold record.
- The saved model dictionaries also expose fitted pipelines with
  `predict_proba`, so probabilities could be regenerated from the saved fold
  models without retraining if needed.
- Existing CSV metric tables store scores derived from probabilities
  (log-loss, Brier score, Brier skill, ROC-AUC) but do not store row-level
  probability vectors.
- No per-observation dates are stored alongside the probabilities. Dates must be
  reconstructed from the fold test ranges and the feature CSVs
  (`out/features_experiment_A.csv`, `out/features_experiment_B.csv`).

---

## f. Existing Experiment A and Experiment B results

### Configs

- `outputs/experiment_A/results/experiment_A_config.json`
  - `experiment`: `A`
  - `features_file`: `out/features_experiment_A.csv`
  - 31 technical feature columns
  - `horizon_days`: 3
  - `init_train`: 1000, `val_size`: 200, `test_size`: 200
  - `models`: `["logreg", "rf", "xgb"]`
  - `n_folds`: 3
  - `date_range`: `2019-03-12 -> 2026-09-23`
  - `n_samples_total`: 1946
- `outputs/experiment_B/results/experiment_B_config.json`
  - `experiment`: `B`
  - `h1_file`: `data/XAUUSD_H1.csv`
  - 42 feature columns (31 technical + 14 external; the config also separates
    `tech_features` and `ext_features`)
  - Same horizon, split sizes, models, fold count, date range, and sample total
    as Experiment A

### Result files

- `outputs/experiment_A/results/experiment_A_results.csv`
- `outputs/experiment_B/results/experiment_B_results.csv`
- `outputs/experiment_B/results/experiment_B_vs_A_comparison.csv`
- `outputs/results/fold_results.csv`, `fold_results_A.csv`, `fold_results_B.csv`
- `outputs/results/aggregate_results_A.csv`, `aggregate_results_B.csv`
- `outputs/results/model_comparison.csv`
- `outputs/results/model_pairwise_comparison.csv`
- `outputs/results/experiment_comparison.csv`
- `outputs/results/training_time_comparison.csv`
- `outputs/results/gpu_benchmark.csv`
- `outputs/results/benchmark_exp_a/gpu_benchmark.csv` and
  `gpu_benchmark_detailed.csv`
- `outputs/results/benchmark_exp_b/gpu_benchmark.csv` and
  `gpu_benchmark_detailed.csv`
- `outputs/results/model_evaluation_report.md`

All of the above are existing artifacts. The visualization module reads them; it
does not regenerate them.

---

## g. Were all three models evaluated on comparable test observations?

**Yes.**

Evidence:

1. `outputs/results/fold_results.csv` contains exactly one test period per fold
   shared by Experiments A and B.
2. For every fold, `n_test` is 200 for every experiment/model combination.
3. `pooled_predictions.joblib` contains 18 records covering every
   experiment/model/fold combination.
4. For each fold, the `y_true` sequences are element-for-element identical
   across all six model/experiment runs (verified by comparing the stored label
   lists).
5. The test periods do not overlap across folds and preserve chronological
   ordering.

Caveats:

- The comparable predictions are those in `pooled_predictions.joblib`, produced
  by `models/evaluate_framework.py`.
- Saved `*_fold*.joblib` models were fit on training + validation data by the
  training scripts. Their test periods match, but their training composition is
  not identical to the `evaluate_framework` runs. Do not mix prediction sources.
- Saved `*_final.joblib` models were refit through the end of the dataset and
  are not out-of-sample.

---

## h. Inputs available vs. missing

### Available

| Input | Location |
|---|---|
| Trained fold and final models | `outputs/experiment_A/models/*.joblib`, `outputs/experiment_B/models/*.joblib` |
| Out-of-sample predictions, labels, probabilities | `outputs/results/pooled_predictions.joblib` |
| Per-fold metrics, CIs, tests, confusion counts | `outputs/results/fold_results.csv`, `fold_results_A.csv`, `fold_results_B.csv` |
| Aggregate metrics | `outputs/results/aggregate_results_A.csv`, `aggregate_results_B.csv`, `model_comparison.csv` |
| A-vs-B comparisons | `outputs/results/experiment_comparison.csv`, `outputs/experiment_B/results/experiment_B_vs_A_comparison.csv` |
| Pairwise model tests | `outputs/results/model_pairwise_comparison.csv` |
| Timing data | `outputs/results/training_time_comparison.csv`, timing columns in fold result CSVs |
| XGBoost CPU/GPU benchmarks and memory columns | `outputs/results/benchmark_exp_a/*`, `benchmark_exp_b/*`, `gpu_benchmark.csv` |
| Feature matrices for date reconstruction | `out/features_experiment_A.csv`, `out/features_experiment_B.csv` |
| Experiment configs | `outputs/experiment_A/results/experiment_A_config.json`, `outputs/experiment_B/results/experiment_B_config.json` |
| Existing narrative report | `outputs/results/model_evaluation_report.md` |

### Missing / requires derivation (no retraining required)

| Missing artifact | How it can be obtained in Part 2 |
|---|---|
| Per-observation dates in `pooled_predictions.joblib` | Reconstruct from fold test ranges + feature CSV index/order |
| ROC curve coordinates/thresholds | Compute from saved `y_true` and `y_prob` |
| Precision-recall curve coordinates | Compute from saved `y_true` and `y_prob` |
| Confidence/reliability bins | Bin saved `y_prob` and compare with `y_true` |
| Macro-F1 column | Derive negative-class F1 from `tn`/`fp`/`fn`/`tp`, then average with positive F1 |
| Per-observation predictions from saved fold models | Load fold pipelines and call `predict_proba`; no training required |
| Per-model memory usage beyond XGBoost benchmark | Not stored; would require a controlled monitoring run (Part 2) |
| Saved figures/plots | None exist; output directories are empty placeholders |
| `seaborn` in the current venv | Listed in `requirements.txt`; not currently installed |
| Per-observation dates for saved fold-model predictions | Can be regenerated from fold test ranges + feature CSV index/order |

---

## Verification commands used

- Listed all files under `outputs/` and `outputs/experiment_*/models/`.
- Loaded the configs and result CSVs with `D:/FYP/.venv/Scripts/python.exe`.
- Loaded `pooled_predictions.joblib` and checked its structure, record count,
  keys, probability ranges, label values, and `y_true` equality across runs.
- Loaded representative `.joblib` model dictionaries to confirm their metadata
  keys and feature lists.
- Imported `models/evaluate_framework.py` via file path and confirmed its
  evaluation helpers are available.

`model_evaluation_visuals/run_evaluation.py` repeats these checks and reports
any missing or incompatible artifact without training anything.
