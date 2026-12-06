# XAU Sense hyperparameter optimization

**The shipped XGBoost configuration led both experiments.** Its mean outer balanced accuracy was **50.64% in A** and **52.59% in B**, or **51.62%** with equal weight for A and B. The best tuned policy was Random Forest in A at **48.39%** and XGBoost in B at **50.87%**. The results support keeping the shipped settings for fixed reuse. The tuned configurations below document the historical selections. The independent final holdout stayed sealed.

## Validation design

The study uses the completed point-in-time feature snapshots and the retained feature contract of 31 predictors in Experiment A and 45 in Experiment B. The target is UP when the XAUUSD daily close three trading sessions ahead exceeds the signal close. Both experiments use the three 175-session outer windows below. The source reader stops before 2026-01-01, and eligibility requires the outcome timestamp to precede that boundary. No independent holdout predictions or metrics were produced. [Feature selection](FEATURE_SELECTION_REPORT.md) · [SRS v1.1](srs/XAU_Sense_SRS_v1.1.docx)

| Outer fold | Training rows | Validation start | Validation end | Validation rows |
| --- | ---: | --- | --- | ---: |
| 1 | 866 | 2022-08-08 | 2023-04-12 | 175 |
| 2 | 1,041 | 2023-04-13 | 2023-12-13 | 175 |
| 3 | 1,216 | 2023-12-14 | 2024-08-19 | 175 |

Each outer training window contains two expanding inner splits. The existing three-session gap and the actual UTC label endpoint are enforced for training at every evaluation boundary. LR and RF use the same three-fold chronological isotonic calibration as the shipped defaults. Each LR scaler fits inside its estimator pipeline. For a tuned XGBoost candidate, the last 18% of the fit partition (minimum 40 rows) is reserved temporarily for log-loss early stopping with patience 25. The preceding core is purged before that tail. The estimator then refits on the full eligible fit partition using the selected round count. The outer validation block contributes only to comparison metrics.

The selection rule maximizes the unweighted mean of the two inner balanced accuracies, then minimizes mean inner log loss, then fitted complexity. Complexity counts nonzero coefficients across LR calibration members and fitted tree nodes for RF and XGBoost. Candidate and default probabilities use the same fixed UP decision rule of strictly greater than 0.5. Training accuracy and balanced accuracy are recorded for gap diagnostics. For model-family comparisons, equal-weight mean outer balanced accuracy comes first, then mean outer log loss, then the existing family order of LR, RF and XGBoost.

## Search domains and compute

Optuna was unavailable locally and the package registry connection was blocked. The runner used scikit-learn ParameterSampler with seed 42 and the same deterministic candidate list for A and B. Each study starts with ten sampled trials plus the shipped default. A family expands to 50 sampled trials per study if any study shows an inner ranking improvement and the pooled pilot projects at most 480 seconds of trial time for all six studies. One decision applies to all folds and both experiments. In the expanded phase, a trial may stop after its first inner split if its balanced accuracy trails the median of at least eight completed sampled trials by more than 4 percentage points. LR and XGBoost use two native threads. After checkpointing the first two RF pilots, the remaining RF pilots ran with up to four concurrent studies and one estimator job per study.

| Family | Search space |
| --- | --- |
| Logistic Regression | C from 0.001 to 10, L2 with LBFGS, liblinear and SAGA, L1 with liblinear and SAGA, Elastic Net with SAGA and L1 ratios 0.15, 0.50 and 0.85, unweighted or balanced classes, StandardScaler or RobustScaler, 1,000 to 5,000 iterations, tolerance 0.0001 to 0.001. All six solver and penalty pairs are seeded into the pilot. Fits emitting convergence warnings are ineligible. |
| Random Forest | 100 to 400 trees, depth 3 to 12 or unrestricted, split minimum 5 to 45, leaf minimum 5 to 35, square-root, log2 or fractional feature sampling, bootstrap off or on with 55%, 75% or all rows, unweighted, balanced or balanced-subsample classes, and pruning alpha 0 to 0.012. |
| XGBoost | 120 to 600 maximum rounds, learning rate 0.015 to 0.16, depth 1 to 5, child weight 2 to 24, gamma 0 to 3, row subsample 0.6 to 1, column subsample 0.55 to 1, L1 weight 0 to 4, L2 weight 0.5 to 25, positive class weight 0.7 to 1.35, and 64, 128 or 256 histogram bins. |

The default is the existing project configuration, including the fixed-round XGBoost default. Every study can keep that default if it wins the inner ranking. Search-time metrics and outer metrics carry their own fit times. Outer train scores describe the fitted model on its input window and serve only as diagnostics.

## Default versus nested optimization

Each cell lists the shipped default followed by the nested optimization result. Balanced accuracy, ordinary accuracy, standard deviation and gaps use percentage points where applicable. Standard deviation is the sample SD across the three outer folds. The gap is mean training minus outer validation balanced accuracy. Mean fit time includes calibration or early stopping as applicable.

| Experiment and family | Balanced accuracy | Change, pp | Accuracy | Balanced accuracy SD, pp | Balanced accuracy gap, pp | Log loss | Fit s/fold |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A Logistic Regression | 48.67% → 48.32% | −0.35 | 48.76% → 50.29% | 2.28 → 2.53 | 5.43 → 4.90 | 0.7140 → 0.7073 | 0.10 → 0.19 |
| A Random Forest | 48.56% → 48.39% | −0.17 | 46.67% → 47.62% | 7.55 → 9.85 | 12.62 → 10.29 | 0.7135 → 0.7158 | 6.59 → 6.78 |
| A XGBoost | 50.64% → 48.31% | −2.33 | 50.10% → 44.19% | 5.51 → 2.92 | 46.41 → 17.26 | 0.7729 → 0.7696 | 1.02 → 0.26 |
| B Logistic Regression | 46.18% → 49.57% | +3.39 | 46.86% → 54.10% | 8.31 → 0.71 | 8.91 → 6.32 | 0.7154 → 0.8047 | 0.12 → 1.04 |
| B Random Forest | 50.49% → 50.05% | −0.44 | 48.95% → 49.90% | 5.22 → 8.88 | 16.07 → 11.24 | 0.7230 → 0.7295 | 7.47 → 7.93 |
| B XGBoost | 52.59% → 50.87% | −1.72 | 50.48% → 46.10% | 2.96 → 0.78 | 46.09 → 16.22 | 0.8084 → 0.6967 | 0.75 → 0.15 |

The complete CSVs include ordinary accuracy gaps, UP precision, recall and F1, ROC-AUC, confusion counts, macro F1, average precision, PR-AUC, Brier score and MCC. These are means of fold-level results in the summary and individual values in the fold table. The prior feature-selection phase used the shipped XGBoost thread setting. This run bounded XGBoost to two jobs for both variants and directly refit the default on the matched folds. All comparisons in this report use those refits. [Aggregate metrics](optimized_model_metrics.csv) · [Fold-wise results](fold_wise_comparison.csv)

| Experiment and family | Fold 1 change, pp | Fold 2 change, pp | Fold 3 change, pp | Wins / ties / losses |
| --- | ---: | ---: | ---: | ---: |
| A Logistic Regression | −1.15 | −0.79 | +0.89 | 1 / 0 / 2 |
| A Random Forest | 0.00 | −2.69 | +2.19 | 1 / 1 / 1 |
| A XGBoost | −5.94 | 0.00 | −1.05 | 0 / 1 / 2 |
| B Logistic Regression | +11.00 | +3.53 | −4.37 | 2 / 0 / 1 |
| B Random Forest | −0.03 | −4.31 | +3.01 | 1 / 0 / 2 |
| B XGBoost | +2.12 | −2.09 | −5.20 | 1 / 0 / 2 |

B Logistic Regression improved in two folds, but the latest fit predicted UP for all 175 sessions and its mean log loss worsened by 0.0893. The same latest LR configuration also predicted UP for every session in A. XGBoost tuning narrowed the balanced-accuracy gap by about 29 pp in each experiment. In B it improved log loss and shortened fit time, while balanced accuracy declined and the latest fold predicted DOWN every day. Both forests improved in the third fold and became more variable across folds. The three windows provide limited evidence for generalizing to another period.

## Inner-selected settings

Each row describes the configuration chosen before the third outer fold, with exact parameters and all earlier fold selections in the linked configuration file. The two earlier selections are part of the comparison because nested evaluation allows parameters to vary as history expands.

| Family and experiment | Latest inner-selected parameters |
| --- | --- |
| Logistic Regression A and B, trial 15 | RobustScaler, SAGA Elastic Net, C 0.001, L1 ratio 0.15, balanced classes, 2,500 maximum iterations, tolerance 0.001. |
| Random Forest A, trial 3 | 300 trees, unrestricted depth, split minimum 12, leaf minimum 20, log2 features, bootstrap with 75% of rows, unweighted classes, pruning alpha 0.012. |
| Random Forest B, trial 10 | 180 trees, depth 8, split minimum 12, leaf minimum 10, 35% of features, bootstrap with all eligible rows, balanced classes, pruning alpha 0.002. |
| XGBoost A, trial 27 | 400-round cap, 1 round after stopping, learning rate 0.015, depth 3, child weight 12, gamma 1.5, subsample 1.0, column subsample 0.55, alpha 1, lambda 10, positive weight 0.85, 128 bins. |
| XGBoost B, trial 48 | 400-round cap, 1 round after stopping, learning rate 0.06, depth 5, child weight 2, gamma 3, subsample 0.8, column subsample 1.0, alpha 1, lambda 1, positive weight 0.85, 256 bins. |

B XGBoost selected trial 48 in all three folds and used 2, 2 and 1 rounds after historical early stopping. A selected tuned XGBoost in folds 1 and 3, used one round in each and kept the 400-round default in fold 2. All exported optimized LR fits converged. [Logistic Regression settings](best_lr_config.json) · [Random Forest settings](best_rf_config.json) · [XGBoost settings](best_xgboost_config.json)

## Trial counts and timing

| Family | Sampled trials per study | Complete including defaults | Pruned | Nonconverged | Summed trial time, s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 50 | 289 | 11 | 6 | 153.3 |
| Random Forest | 10 | 66 | 0 | 0 | 1,811.9 |
| XGBoost | 50 | 266 | 40 | 0 | 124.6 |

Each family has six studies, one for each experiment and outer fold. The 678 saved records include 18 defaults. The expansion estimates were 103 seconds for LR and 153 seconds for XGBoost. For RF, even the first two sequential pilots alone implied more than 480 seconds at the expansion ratio, so both experiments stayed at 10 trials. Summed trial time includes concurrent RF trials and is a measure of per-trial elapsed time, with overlapping intervals. It excludes the outer refits. [Trial records](hyperparameter_trials.csv) · [Study manifest and budget decisions](outputs/hyperparameter_optimization/optimization_run.json)

[Logistic Regression history](optimization_history_lr.png) · [Random Forest history](optimization_history_rf.png) · [XGBoost history](optimization_history_xgboost.png)

## Reproduction

Run from the repository root with the completed feature-selection snapshots in `outputs/feature_selection`. The manifest records input SHA-256 digests, seed, package versions and the actual family budgets. For a fresh replay, reuse the manifest and write to a new sibling output directory.

```powershell
$env:MPLCONFIGDIR = 'D:/FYP/outputs/hyperparameter_optimization/mpl_cache'
& .venv/Scripts/python.exe -m scripts.optimize_hyperparameters --rf-workers 4 --replay-run outputs/hyperparameter_optimization/optimization_run.json --out outputs/hyperparameter_replay
```

The saved JSON studies under `outputs/hyperparameter_optimization/optimization_studies` contain the complete trial states, settings, inner metrics, UTC outcome endpoints, stopping dates and outer selections. Graphify's update failed because its launcher points to a missing Python 3.10 executable. [Optimization runner](scripts/optimize_hyperparameters.py)

Twenty existing feature-selection and point-in-time regression tests passed. The audit matched all 18 baseline fold dates to the preceding phase, reproduced its LR and RF baseline metrics, and replayed all 18 selected outer fits plus all six two-job XGBoost defaults. It checked 565 early-stopping boundaries and reconciled all 678 trial records with the study budgets.
