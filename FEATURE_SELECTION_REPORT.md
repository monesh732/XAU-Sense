# XAU Sense nested feature selection

**Retain the existing XGBoost SRS configurations with 31 columns in A and 45 in B.** The 15-technical-feature Random Forest was the strongest common challenger on validation, then underperformed its same-family controls in both experiments on the later development period. The retained feature sets have zero additions or removals. [Decision and schemas](selected_features.json) · [Results](feature_selection_results.csv)

The study used the corrected XAUUSD D1 close clock, the three-trading-session direction label, and three required model families. All predictions and interpretations came from pre-2026 development data. The separate 20-session risk input and existing frozen model artifacts were preserved. [Data quality report](DATA_QUALITY_REPORT.md) · [Feature engineering report](FEATURE_ENGINEERING_REPORT.md)

## Candidate pool and nested design

The SRS controls start with **31 features in A and 45 in B**. The research selector considered **71 technical columns** shared by A and B, including 40 opt-in technical features from Part 3. Every B fit appended the complete 14-column SRS external block covering DXY, VIX, US10Y, S&P 500 and Silver. The 28 additional Part 3 external transformations were inspected for drift and coverage. They were outside the selection pool after the prior group comparison, so the study isolates technical feature selection while keeping the A/B difference fixed. [Feature formulas](feature_dictionary.csv) · [Ordered schema](selected_features.json)

The comparison reused all 1,744 Part 3 common finite dates. An 11-row technical warm-up had already removed the start of the training history. The three outer folds used 866, 1,041 and 1,216 training rows and 175 validation rows each. The outer validation windows were 2022-08-08 through 2023-04-12, 2023-04-13 through 2023-12-13, and 2023-12-14 through 2024-08-19. UTC outcome maturity was checked before each fit. Scaling and purged chronological probability calibration use the existing trainer. [Selection runner](scripts/feature_selection.py) · [Corrected trainer](models/train_experiments.py)

1. Inside each outer training window, run two chronological inner validation splits. Screen and rank technical features afresh using the earlier, mature training rows of each split. Score candidate subsets with fixed calibrated Logistic Regression on the later inner rows, averaging A and B equally. Keep one common technical recipe across both experiments.
2. For each shortlist size, pick the ranker by mean inner balanced accuracy and then log loss. Evaluate technical targets of 10, 15, 20, 30 and 50 columns, a screened-all policy, a raw-all policy, the SRS control, and an automatic policy that chooses among these candidates on inner validation. When fewer features survive screening, a top-K policy uses the entire available screened list. A recipe is refitted on each outer training partition and then scored on the held-out outer validation partition with Logistic Regression, Random Forest and XGBoost.
3. Compare matched outer balanced accuracy, accuracy, UP F1, ROC-AUC, log loss, stability, fit time and train–validation gaps. Compute paired moving-block intervals over the 48 candidate/model/experiment comparisons. The simultaneous bound uses 5,000 shared draws with 10-session blocks. The validation estimates share overlapping training windows, and the uncertainty is conditional on the fitted predictions.
4. Lock one common policy and model family using the strongest joint outer validation result before scoring any later dates. Test that policy on the 171 development sessions from 2025-05-01 through 2025-12-26 using training outcomes mature by the cutoff. Promotion requires a positive simultaneous lower bound, a positive paired forward gain, and at least the strongest SRS validation score in each experiment. This previously available development history is a transfer check. The independent holdout stayed sealed.

The Logistic Regression inner screen gives each shortlist an identical, inexpensive yardstick. It can favor features that suit a linear model and has limited power to choose tree-specific interactions. The three final classifiers use the unchanged Part 2 settings and a fixed `p_up > 0.5` decision rule.

## Screening, missingness and drift

The training-only screen flags features with over 25% nonfinite or missing values, constant values, or at least 99% of values identical. An absolute Pearson correlation of at least 0.98 triggers removal of the later member of a pair. The schema order prioritizes SRS columns where interchangeable encodings compete. Medians used by the screen and rankers come from the same training partition. The scored inputs are already finite. These rules govern only the experimental technical selector. The untouched SRS control and fixed B external columns remain available for comparison.

| Outer fold | Technical columns before screening | Correlated exclusions | Constant / near-constant / missing exclusions | Technical columns after screening | Largest train missing rate before common warm-up |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 71 | 4 | 0 / 0 / 0 | 67 | 1.25% |
| 2 | 71 | 5 | 0 / 0 / 0 | 66 | 1.05% |
| 3 | 71 | 5 | 0 / 0 / 0 | 66 | 0.90% |

The experimental screen consistently dropped `ret_pct_1` and `body_pct` against `ret_log_1`, `fe_realized_rms_10` against `vol_10`, and `fe_garman_klass_20` against `fe_parkinson_20`. `fe_close_ema10_distance` was also excluded where it crossed the threshold against `close_sma10_ratio`. Outer validation missingness was zero throughout the audit pool. The L1 fits had 30, 30 and 32 nonzero coefficients across the three outer training partitions. [Training screening and coverage](feature_importance.csv)

US10Y level had the highest average PSI (4.62). VIX level (1.91) and the gold/silver ratio (1.17) also shifted considerably across the validation windows. The most shifted SRS technical inputs included normalized ATR14 (0.75) and the SMA20/SMA50 ratio (0.65). The PSI values describe train-to-validation distribution changes under the study bins. They do not measure predictive utility. [Drift by feature and fold](feature_importance.csv)

The five rankers use three-neighbor mutual information with discrete state encoding, recursive elimination with scaled L2 Logistic Regression, scaled L1 Logistic Regression, shallow Random Forest impurity importance, and shallow XGBoost gain. Each ranker has fixed parameters. PSI uses training quintile bins with half-count smoothing and records a separate standardized mean shift. Drift, permutation importance and SHAP were logged as diagnostics. They did not select or tune the subsets. [Train-only ranking](models/feature_selection.py) · [Diagnostics](scripts/feature_selection_diagnostics.py) · [Recorded feature values](feature_importance.csv)

## Validation results

The table shows the best model at each policy under mean outer balanced accuracy. Sizes are total predictor counts for A/B, including B’s fixed 14 external columns.

| Policy | A/B feature counts | Best A balanced accuracy | Best B balanced accuracy |
| --- | --- | --- | --- |
| SRS | 31 / 45 | XGBoost 50.36% | XGBoost 52.25% |
| Top 10 technical | 10 / 24 | Logistic Regression 48.94% | Random Forest 47.97% |
| Top 15 technical | 15 / 29 | **Random Forest 53.37%** | Random Forest 51.62% |
| Top 20 technical | 20 / 34 | XGBoost 49.68% | XGBoost 50.54% |
| Top 30 technical | 30 / 44 | XGBoost 50.96% | Random Forest 50.09% |
| Top 50 technical | 50 / 64 | XGBoost 50.87% | XGBoost 49.56% |
| All screened | 66–67 / 80–81 | XGBoost 50.89% | XGBoost 50.95% |
| All raw | 71 / 85 | XGBoost 50.35% | **XGBoost 54.09%** |
| Nested automatic | 10–50 / 24–64 | XGBoost 47.28% | XGBoost 49.14% |

The automatic policy chose 15, 50 and 10 technical inputs in the three folds. The fixed top-15 policy used mutual information twice and L1 once. The top-15 Random Forest had the highest joint A/B validation score among challengers. Its mean balanced accuracy rose by **4.81 pp in A** and **1.13 pp in B** against the corresponding SRS Random Forest. Relative to the strongest SRS model in each experiment, the changes were **+3.02 pp** and **−0.63 pp**. The simultaneous lower bounds for the same-family gains were **−1.66 pp** and **−5.34 pp**. B’s all-raw XGBoost led B individually but its shared policy had a lower joint A/B validation score. [Outer and inner results](feature_selection_results.csv)

| Configuration | Mean val. balanced acc. ± SD | Val. accuracy | UP F1 | ROC-AUC | Log loss | Train–val. accuracy gap | Fit seconds/fold |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A SRS XGBoost, retained | 50.36% ± 2.92 pp | 49.52% | 0.556 | 0.528 | 0.7731 | 47.34 pp | 0.35 |
| A SRS Random Forest, paired control | 48.56% ± 7.55 pp | 46.67% | 0.540 | 0.508 | 0.7135 | 15.59 pp | 2.48 |
| A top-15 Random Forest | 53.37% ± 4.71 pp | 51.81% | 0.603 | 0.529 | 0.7383 | 15.37 pp | 1.78 |
| B SRS XGBoost, retained | 52.25% ± 2.70 pp | 49.71% | 0.329 | 0.532 | 0.8166 | 49.09 pp | 0.50 |
| B SRS Random Forest, paired control | 50.49% ± 5.22 pp | 48.95% | 0.571 | 0.499 | 0.7229 | 18.95 pp | 2.54 |
| B top-15 Random Forest | 51.62% ± 1.62 pp | 51.24% | 0.632 | 0.493 | 0.7235 | 19.84 pp | 1.98 |

The smaller forests fit faster on this run. Fit times include estimator fitting and chronological calibration and exclude the shared inner search and diagnostics. A’s apparent balanced-accuracy gain came with higher validation log loss, and B’s improvement in hard-class metrics did not carry to ROC-AUC. On the locked 171-date forward block, the top-15 Random Forest fell from **56.59% to 50.62% in A** and **52.37% to 49.02% in B** against its same-family controls. This yielded **−5.97 pp** and **−3.35 pp**. No narrowed schema met the promotion rule. [Validation and forward metrics](feature_selection_results.csv)

## Importance, stability and interpretation

The most recurring training-ranked candidates were `fe_sma20_slope_5` and `fe_adx_14`, appearing respectively in 12 and 9 of the 15 ranker/fold top-10 lists. Both appeared in all three top-15 Random Forest recipes. The mean pairwise Jaccard overlap of those top-15 feature sets was 0.24. Ranker top-10 overlap was 0.25 for mutual information, 0.34 for RFE, 0.48 for L1, 0.50 for RF impurity and 0.16 for XGBoost gain. Repeat selection of a feature provides a stronger diagnostic than a single-fold rank, while the overall subsets still changed substantially. [Rank and stability records](feature_importance.csv)

Across the fitted SRS controls, Random Forest assigned the largest average impurity importance to `mom_5` in both experiments. XGBoost gain ranked `close_sma10_ratio` highest in both. Held-out XGBoost perturbations pointed most strongly to `vol_10` in A (0.47 pp mean balanced-accuracy drop) and `us10y_level` in B (1.77 pp). TreeSHAP ranked `sma5_sma20_ratio`, `mom_5` and `atr_14_pct` highest in A. B’s `us10y_level` had mean absolute SHAP of 0.720 log-odds, followed by `sma20_sma50_ratio` at 0.224. The strong model reliance and large distribution drift make the yield level an important stability concern. [Fold-specific importance](feature_importance.csv)

Permutation importance measures the drop in held-out balanced accuracy when contiguous five-session blocks are shuffled within the validation fold. The SRS controls use four repeats per feature. Native XGBoost TreeSHAP describes each actual outer-fold control’s raw UP log-odds contributions. The verified contributions include an additive bias term, and the plotted feature effects sum with that bias to the model margin. Neither method establishes a causal relationship between a market variable and gold direction. Correlated inputs can share importance, and rankings can change with the model or regime. [Permutation importance reference](https://scikit-learn.org/stable/modules/permutation_importance.html) · [XGBoost prediction contributions](https://xgboost.readthedocs.io/en/stable/python/python_api.html#xgboost.Booster.predict)

[Experiment A TreeSHAP](shap_summary_A.png) · [Experiment B TreeSHAP](shap_summary_B.png)

## Verification and reproduction

**132 automated tests passed**, including nine new selection and schema regressions. These check deterministic train-only ranking, actual inner label maturity, invariance of selection to changes in future values and outcomes, retention of B’s external columns, schema fingerprints, drift, blocked permutation, and native TreeSHAP. The generated JSON passed both the formal schema and the ordered A/B contract. The repeat run reproduced all non-timing results, feature diagnostics, schema values and plot bytes. The SRS controls reproduced the Part 3 matched metrics. Graphify’s update command was attempted, and its launcher still points to a missing Python 3.10 executable.

```powershell
$env:LOKY_MAX_CPU_COUNT = '4'
$env:MPLCONFIGDIR = 'D:/FYP/outputs/feature_selection/mpl_cache'
& .venv/Scripts/python.exe run_project.py select-features
& .venv/Scripts/python.exe -m pytest -q -p no:cacheprovider --basetemp outputs/feature_selection/pytest_reproduction tests preprocess/test_gate1.py
```

The results CSV includes inner split scores, outer fold metrics, outer summaries and the locked forward block. For outer rows, `val_` denotes the 175-date held-out fold. For `late_development`, it denotes the 171-date forward block. The importance CSV includes train-only screens and ranks, coverage and drift, model importances, held-out permutations and native SHAP magnitudes, plus fold stability. The schema snapshot records the chosen model families, exact ordered columns, original counts, additions and removals, and per-experiment fingerprints. The production serving configuration and Part 3 opt-in features remain available. [Formal schema](models/selected_features.schema.json) · [Regression tests](tests/test_feature_selection.py)
