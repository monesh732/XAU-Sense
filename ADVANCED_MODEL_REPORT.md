# Advanced XAUUSD model experiments

**Decision: retain the shipped XGBoost configuration.** LightGBM improved mean development balanced accuracy by 1.72 percentage points (pp) in A and 1.60 pp in B, but lost in at least one fold in each experiment and its paired uncertainty bounds included no improvement. Sigmoid calibration improved Brier score and log loss, but moving decisions to the calibrated 0.50 cutoff materially reduced balanced accuracy. No weighting, threshold, calibrator, or optional model was promoted. The independent final holdout was not read for modeling, fitted on, or scored.

## Design

The three required families and retained 31-feature (A) and 45-feature (B) schemas come from the [preceding optimization](HYPERPARAMETER_OPTIMIZATION_REPORT.md). The strongest fixed model there, shipped XGBoost, remains the primary control. The latest inner-selected configurations were frozen before 2023-12-14; LR and RF optimized reference fits kept their existing purged chronological isotonic procedure, while XGBoost kept the saved historical stopping rounds. Advanced experiments on the optimized families use their uncalibrated full-window estimator at the same hyperparameters unless stated otherwise. This separates a weighting change from an accompanying calibration change.

The target was UP when the daily XAUUSD close three sessions ahead exceeded the signal close. The bounded feature reader excluded signal payloads from 2026-01-01 onward and required labels to mature before that date. All base fits used expanding windows with the actual UTC outcome endpoint strictly before the first scored close. A/B shared identical dates. The first three out-of-fold (OOF) blocks started on 2023-12-14, after the saved configurations were chosen. For each development evaluation block, the calibrator or policy could use only OOF predictions whose outcomes had matured by the new block's first close. Earlier evaluation blocks could become history only for later blocks; no current block was used to select or fit anything that scored it. The 2025 period had been examined during earlier feature research and is not a fresh independent test.

| Follow-on development block | Expanding train | Mature OOF history | Scored sessions | Train UP | Scored UP |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2024-08-20 to 2025-01-31 | 1,402 | 172 | 117 | 54.35% | 60.68% |
| 2025-02-03 to 2025-07-16 | 1,519 | 289 | 117 | 54.77% | 54.70% |
| 2025-07-17 to 2025-12-26 | 1,636 | 406 | 116 | 54.83% | 65.52% |

Tables use equal-weight outer-fold means unless marked pooled. A and B are parallel feature experiments, not independent market samples. The paired balanced-accuracy screen used 5,000 moving-block bootstrap draws (10 consecutive sessions within each fold) and a Bonferroni-adjusted one-sided 95% simultaneous lower bound across 44 comparisons. The intervals are approximate and conditional on these predictions, not on retraining under new regimes. A practical promotion would also need a gain of at least 1 pp in both A and B, with no observed fold regression. No challenger met those conditions. Only three development blocks are available; no inference on trading profitability is made.

## Class imbalance and recency

The UP share shifted from 62.68% in 2019 to 47.86% in 2023, then back to 62.35% in 2025. Annual UP counts from 2019 through 2025 were 131/209, 154/259, 129/258, 128/258, 123/257, 151/259 and 159/255. The direction of the imbalance was not stable.

The ablations tested no weighting, fixed inverse-frequency weights measured on the first OOF training window, and balanced weights re-estimated inside every fit. XGBoost also tested native scale_pos_weight = training DOWN count / training UP count, separately from mean-one sample weights, which differ in absolute scale under regularization. No oversampling was used. Recency used mean-one exponential weights with half-lives of 63, 126 and 252 sessions, while retaining all eligible history. The weighting and decay policies each chose from their own candidate grid plus the unchanged optimized estimator using prior OOF balanced accuracy, then log loss. They were tested separately; no rolling window was used.

| Experiment / family | Optimized reference BA | Raw optimized BA | OOF-selected imbalance BA | OOF-selected decay BA |
| --- | ---: | ---: | ---: | ---: |
| A Logistic Regression | 50.00% | 50.00% | 50.00% | 50.00% |
| A Random Forest | 52.26% | 50.00% | 50.00% | 52.23% |
| A XGBoost | 50.00% | 50.00% | 51.31% | 50.09% |
| B Logistic Regression | 50.00% | 50.00% | 50.00% | 50.00% |
| B Random Forest | 54.46% | 54.81% | 54.39% | 51.29% |
| B XGBoost | 53.92% | 53.92% | 49.12% | 52.68% |

In A, XGBoost's fold-balanced and native positive-weight variants reached 53.94% and 53.87% in the fixed ablations, but the forward selection rule reached 51.31%. In B, RF's fixed-weight ablation reached 55.69%, but this was an exploratory result identified on the scored blocks; the historical selection rule did not match it. A RF chose the 63-session half-life every time, but still fell short of the shipped XGBoost control (53.63%). B RF chose 126 sessions once and no decay twice. There is no robust case for changing the training weights.

## Probability calibration

Each sigmoid map is a regularized logistic fit on prior chronological OOF log-odds. The exploratory isotonic map required at least 200 OOF rows, 75 per class and 15 distinct scores; these are minimum feasibility checks, not evidence that an isotonic fit is stable. No separate isotonic map qualified for LR or for any model in block 1; tuned A XGBoost qualified only in block 3. The reliability diagrams show the actual sample size for each curve. Compare isotonic and raw metrics on matching folds only.

| Shipped XGBoost | Folds | Raw Brier / log loss | Sigmoid Brier / log loss | Isotonic Brier / log loss |
| --- | --- | --- | --- | --- |
| A | 1–3 | 0.2564 / 0.7103 | 0.2406 / 0.6746 | Not eligible in fold 1 |
| B | 1–3 | 0.2605 / 0.7201 | 0.2421 / 0.6775 | Not eligible in fold 1 |
| A | 2–3, matched | 0.2538 / 0.7034 | 0.2388 / 0.6702 | 0.2462 / 0.8339 |
| B | 2–3, matched | 0.2704 / 0.7408 | 0.2441 / 0.6813 | 0.2493 / 0.8350 |

Sigmoid was the better probability-mapping candidate but not a better directional classifier. On shipped XGBoost, replacing the raw 0.50 decision with a sigmoid-calibrated 0.50 decision changed full-sample accuracy from 55.14% to 59.44% in A and 55.12% to 59.73% in B, while balanced accuracy fell from 53.63% to 50.08% and from 53.17% to 50.21%. An always-UP rule scored about 60.30% ordinary accuracy but exactly 50% balanced accuracy. A constant forecast using each expanding training window's UP rate had mean Brier 0.2426 and log loss 0.6783, close to the shipped model's sigmoid results. Isotonic produced some harmful extreme predictions: A RF's mean log loss on the eligible folds was 9.3904 despite lower raw loss on the same folds. Do not substitute either map into the classifier or trading policy on this evidence.

[Calibration results](calibration_results.csv) · [Reliability diagrams](advanced_reliability_diagrams.png)

## Classifier threshold and confidence gate

The binary decision was UP if p(UP) exceeded 0.50, or a threshold selected on the historical OOF grid 0.25–0.75 in increments of 0.025. Selection maximized historical balanced accuracy; ties favored proximity to 0.50, then the lower cutoff. This threshold always produced a class, even for rows excluded by a trading-confidence gate.

For shipped XGBoost, tuned classifier thresholds were 0.65 / 0.575 / 0.575 in A and 0.50 / 0.45 / 0.50 in B. They reduced full-sample accuracy from 55.14% to 49.71% in A and 55.12% to 54.26% in B, and balanced accuracy from 53.63% to 52.81% and from 53.17% to 52.06%. No change to the 0.50 classifier rule is supported.

A separate confidence gate generated provisional Buy (UP), Sell (DOWN), or Hold if the assigned class probability did not exceed the gate. This is a confidence-only simulation, not the live decision engine: no risk, execution, sizing, costs, or return filters were applied. The historical rule chose the highest of 0.50, 0.52, 0.55, 0.60 and 0.65 allowing at least 30 and 20% of mature OOF rows, falling back to 0.50 if none passed. It chose 0.65 for all shipped XGBoost folds. Higher fixed gates were evaluated only to show the coverage trade-off.

| Shipped XGBoost with 0.50 classifier | Confidence gate | Full-sample accuracy (pooled) | Balanced accuracy (fold mean) | Eligible accuracy (pooled) | Coverage | Eligible | Buy | Sell | Hold |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 0.55 (configured) | 55.14% | 53.63% | 55.47% | 78.29% | 274 | 166 | 108 | 76 |
| A | 0.65 (OOF-selected) | 55.14% | 53.63% | 56.72% | 38.29% | 134 | 88 | 46 | 216 |
| A | 0.75 (exploratory) | 55.14% | 53.63% | 64.29% | 12.00% | 42 | 28 | 14 | 308 |
| B | 0.55 (configured) | 55.14% | 53.17% | 56.49% | 81.43% | 285 | 201 | 84 | 65 |
| B | 0.65 (OOF-selected) | 55.14% | 53.17% | 55.35% | 45.43% | 159 | 124 | 35 | 191 |
| B | 0.75 (exploratory) | 55.14% | 53.17% | 67.80% | 16.86% | 59 | 50 | 9 | 291 |

The OOF gate substantially reduced coverage without a consistent gain over 0.55. The higher 0.75 subset scores describe 42 and 59 eligible sessions, not better accuracy on all 350. Empty subsets are blank in the CSV. Coverage and eligible accuracy in the plot pool the counts, while its dotted full-sample reference is the mean across folds.

[Threshold results](threshold_analysis.csv) · [Accuracy versus coverage](accuracy_vs_coverage.png)

## Optional models and ensembles

After the mandatory-family runs, LightGBM was evaluated using shallow trees (depth 2 vs 3), 80 rounds, leaf regularization and historical OOF log-loss selection. A selected depth 2 in all three blocks; B selected depth 3.

| Experiment | Shipped XGBoost BA / accuracy | LightGBM BA / accuracy | LightGBM gain in BA | Adjusted lower bound |
| --- | --- | --- | ---: | ---: |
| A | 53.63% / 55.14% | 55.35% / 61.16% | +1.72 pp | −8.11 pp |
| B | 53.17% / 55.12% | 54.77% / 59.14% | +1.60 pp | −5.74 pp |

LightGBM had lower mean Brier and log loss than shipped XGBoost in both experiments but did not beat raw B RF's 54.81% balanced accuracy. The worst LightGBM fold difference versus shipped XGBoost was −6.50 pp in A and −2.30 pp in B. It remains a research candidate, not a replacement.

Regularized LSTM was not run: the first evaluation fit had only 1,402 daily rows, or at most about 467 non-overlapping three-session outcome intervals as a rough information-scale check, not an effective sample size estimate. Overlapping sequences would not create independent evidence, and a historical early-stopping block would further reduce the already limited regime coverage. Soft voting, weighted averaging and stacking were not run because project approval was not provided; no ensemble results file or deployment change was made.

[Optional model comparison](optional_model_comparison.csv) · [Weighting and recency results](model_improvement/advanced/advanced_model_results.csv) · [Paired comparisons](model_improvement/advanced/advanced_paired_comparison.csv)

## Reproduction and verification

Run from the repository root using the saved optimization configs and selected feature snapshots. The [manifest](model_improvement/advanced/advanced_run.json) records input-prefix hashes, package versions, seed and UTC boundaries; LightGBM 4.7.0 was used for the supplementary arm.

```powershell
$env:MPLCONFIGDIR = 'D:/FYP/outputs/hyperparameter_optimization/mpl_cache'
& .venv/Scripts/python.exe -m scripts.advanced_model --out outputs/advanced_model/replay
```

[Experiment runner](scripts/advanced_model.py). The final replay checked UTC label maturity, 432 threshold rows, 72 calibration rows and 44 paired comparisons; threshold counts reconciled with coverage and eligible accuracy. All 20 existing feature-selection and point-in-time tests passed. No inference, risk-gating, SRS comparison, or deployed model files were changed.
