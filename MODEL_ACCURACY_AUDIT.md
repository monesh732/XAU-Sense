# XAU Sense model accuracy audit

**Audit scope.** XAUUSD daily bars, three trading sessions ahead. The data boundary used for this audit is 2026-01-01, exclusive. Both the feature timestamps and all label endpoints used for training, validation, or development testing precede that boundary. The baseline used the current working tree at Git commit `58dc16867049b2bd3ffee24c9a6ef4c71973244b`, including the existing local edits. The audit added this report and [baseline_metrics.csv](baseline_metrics.csv). It left the project code, datasets, and existing model artifacts in place. No model search or feature optimization was performed.

## Findings

- **Validation favors XGBoost under the requested criterion, with little evidence of a transferable edge.** XGBoost led the required models at 51.20% mean validation balanced accuracy in A and 51.99% in B. It achieved 50.08% and 49.42% respectively on the later development test folds. The historical-probability rule had lower validation and development-test log loss in both experiments.
- **XGBoost shows the clearest overfitting.** Mean training accuracy was 97.00% in A and 98.91% in B, versus 50.29% and 50.10% in validation. Shipped B Random Forest classified every validation and development-test session as UP. Its validation AUC of 0.5208 indicates slight ranking variation despite the collapsed hard classifications.
- **Existing reports cannot establish independent 2026 performance.** The legacy holdout script splits on signal date after label construction, the shipped artifact records training through September 2026, and an older research track reports a test fold through March 2026. The 2026 observations and standalone holdout results were excluded from this audit. A later independent confirmation will require a newly quarantined period with access and experiment history documented.

## Architecture and research contract

| Layer | Current implementation |
| --- | --- |
| Data | MT5 XAUUSD H1 CSV, aggregated by broker calendar day to NY-close D1. Local files hold DXY, VIX, FRED US10Y, S&P 500 and Silver. [Preprocessor](preprocess/preprocess.py) · [Data source specification](docs/DATA_SOURCE_SPECIFICATION.md) |
| Research | `run_project.py preprocess` builds A/B and cached D1. `run_project.py train` invokes `models/train_experiments.py`. Its output includes fold details, dated test predictions, aggregate metrics and a refit for deployment. `train_d1.py`, the model registry and Experiment B utility, `model_improvement/`, and `model_evaluation_visuals/` are additional paths with materially different defaults or provenance. [CLI](run_project.py) · [Shipped trainer](models/train_experiments.py) · [Model registry](models/model_factory.py) |
| Decisions and backtesting | Probability and realized volatility feed a deterministic BUY/SELL/HOLD engine with confidence, freshness, volatility, risk-budget and exposure checks. The backtest simulates next-session entry, horizon exit and trading costs. Strategy outcomes are separate from classification scores. [Decision engine](decision/decision_engine.py) · [Risk engine](risk/risk_engine.py) · [Backtest engine](backtest/engine.py) |
| Serving and UI | The frozen v1 bundle holds the model, ordered feature schema, and risk and decision parameters. FastAPI and `run_project.py predict` use `FrozenPredictor`. The React/Vite dashboard and Streamlit dashboard show stored research and signals. The MT5 bridge/EA is a guarded demo integration. [Frozen manifest](artifacts/frozen/v1/manifest.json) · [Predictor](inference/predictor.py) · [API](api/main.py) · [MT5 setup](mt5/SETUP.md) |

The proposal v3 sections 4 and 7 and SRS v1.1 FR-007, FR-008, FR-013, FR-018, FR-021 and FR-022 specify post-close prediction, availability-aware features, fold-local learned transforms and validation-based selection. SRS v1.1’s recorded implementation notes explicitly call for a label-separation check at the independent cutoff. This audit uses the requested priority of mean validation balanced accuracy, then lower mean validation log loss, then model simplicity (LR, RF, XGBoost if needed). No ties required either tiebreaker. [Proposal v3](AI_Gold_Trading_FYP_Proposal_v3.docx) · [SRS v1.1](srs/XAU_Sense_SRS_v1.1.docx)

## Dataset, labels and features

| Stage | Development rows | Observed coverage |
| --- | ---: | --- |
| XAUUSD H1 | 41,323 | 2019-01-02 06:00 to 2025-12-31 23:00 broker time |
| Clean XAUUSD D1 | 1,807 | 2019-01-02 to 2025-12-31, last close 22:00 UTC |
| A and B after warm-up | 1,758 each | 2019-03-12 to 2025-12-31 |
| A and B with eligible labels | 1,755 each | 2019-03-12 to 2025-12-26 as signal dates, final target close 2025-12-31 |

The pre-cutoff H1 file had zero duplicate timestamps and zero rows removed by price validation. Every `real_volume` value was zero, so the activity feature uses broker tick volume. Daily sessions contained 14–23 hourly records, with zero sessions under the 12-bar flag. The preprocessor left the 19 missing weekdays absent. The archived Gate 1 report and frozen manifest describe the broader archive as 1,998 D1 bars from 2019-01-02 through 2026-09-28 and 1,946 labelled records from 2019-03-12 through 2026-09-23. Those are repository metadata. [Gate 1 tests and snapshot expectations](preprocess/test_gate1.py) · [Frozen manifest](artifacts/frozen/v1/manifest.json)

`y = 1[Close(t+3) > Close(t)]` uses the third subsequent D1 row and treats ties as 0. There were zero ties in the development D1 prefix. Label generation on the truncated raw data leaves the final three feature rows unlabelled. Model inputs exclude `y`, the future open/close/return helpers, current raw close, and `close_utc`. The regenerated feature and label values matched all 1,755 eligible cached rows in both experiments to numerical tolerance. A and B shared identical labels, dates, and all 31 technical values. Both passed the existing 15-cut feature truncation and label checks. B additionally passed the configured timestamp check. [Feature and label functions](preprocess/preprocess.py#L108) · [Model loader](models/train_experiments.py#L87)

| Group | Included inputs |
| --- | --- |
| A, 31 | Current log and percentage return, five lagged log returns, 3/5/10/20-session momentum, six SMA ratios, RSI14, normalized MACD/signal/histogram, ATR14 as a share of close, 5/10/20-session realized volatility, four candle-shape ratios, 20-session tick-volume z-score and weekday. |
| B, 45 | All A inputs plus DXY/S&P 500/Silver 1- and 5-session log returns, VIX level and 1-/5-session changes, US10Y level and 1-/5-session changes in basis points, and Gold/Silver ratio and 5-session change. |

Both modelling matrices were finite. A has numeric matrix rank 30 for 31 columns. `macd_hist = macd - macd_signal` gives an exact dependency up to floating-point rounding. Absolute Pearson correlations include 0.99994 between the two current return encodings, 0.98878 between current log return and candle body, 0.94916 between 3-session momentum and the close/SMA5 ratio, and 0.94125 between the SMA20/SMA50 ratio and MACD signal. Correlated windows reduce effective feature diversity and make feature importances harder to attribute. Rolling volatility and macro levels can change distribution across time. Weekday is passed as an integer. A flat rolling volume window or zero downside RSI denominator can yield a NaN in future data. The main trainer expects clean features and its default loader checks `y` alone. [Feature definitions](preprocess/preprocess.py#L142) · [Model loader](models/train_experiments.py#L87)

### External alignment

The repository records Yahoo Finance series for DXY (`DX-Y.NYB`), VIX (`^VIX`), S&P 500 (`^GSPC`) and Silver futures (`SI=F`), and FRED `DGS10` for US10Y. `add_external` derives `available_at` from observation date at UTC midnight plus 24 hours, or 48 hours for US10Y, and performs a backward as-of join to the gold candle close. All five source prefixes ran from 2019-01-02 through 2025-12-31. Under these timestamp assumptions the merge never used a future observation. [Source metadata](ext/external_data_metadata.json) · [As-of merge](preprocess/preprocess.py#L100)

| Series | Source observations | D1 rows without a prior match | Rows repeating preceding observed date | Median age in calendar days | Max age in calendar days | Rows older than 5 days |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DXY | 1,762 | 1 | 45 | 1.875 | 4.917 | 0 |
| VIX | 1,760 | 1 | 47 | 1.875 | 4.917 | 0 |
| US10Y | 1,750 | 2 | 414 | 2.917 | 5.917 | 56 |
| S&P 500 | 1,760 | 1 | 47 | 1.875 | 4.917 | 0 |
| Silver | 1,762 | 1 | 45 | 1.875 | 4.917 | 0 |

Age is gold close minus source observation date in UTC, computed over all 1,807 D1 rows. Fixed delays establish a conservative time policy but the supplied files lack historical release timestamps and vintage IDs. In particular, a 48-hour calendar delay is different from a business-day release schedule. Unlimited carry-forward creates stale repeated values, including flat changes on repeated rows and jumps when the source resumes. Current external returns compare past aligned gold-session rows, so their underlying source-session spacing varies. The gold/silver ratio mixes a current gold close and lagged continuous silver futures. Roll effects, mismatched market holidays and source revisions remain plausible data-quality issues. The checked-in `ext/us10y.csv` is present and usable for this run. Older four-series Experiment B results precede that coverage. [Source specification](docs/DATA_SOURCE_SPECIFICATION.md) · [Earlier reporting discrepancy](model_improvement/audit/baseline_discrepancy_analysis.md)

## Baseline protocol

I ran the shipped `run_walk_forward()` with its existing feature construction, estimators, seeds, calibration method and `p_up > 0.5` class rule. I set Random Forest tree averaging to one worker because the initial parallel repeat showed small ROC-AUC differences from tied predictions. For research ranking I used the full-precision mean of validation balanced accuracy, with the requested tiebreakers. The shipped second-stage selection uses ROC-AUC and would pick RF for A and XGBoost for B on these development folds. The audit wrapper records results without calling the CLI’s refit or writers. In the chronological calibration check, LR and RF use the same isotonic method with three expanding inner splits, a three-session gap and an ensemble of calibrated estimators. XGBoost uses its native probabilities in both runs. Outer folds, feature values and base model parameters are shared. [Shipped trainer](models/train_experiments.py#L120) · [Central configuration](config/config.yaml)

| Model | Active base parameters in the rerun | Shipped calibration |
| --- | --- | --- |
| Logistic Regression | StandardScaler inside the estimator pipeline, L2, `C=0.1`, `lbfgs`, `max_iter=2000`, balanced class weights, seed 42. `n_jobs=-1` has no effect for LR in the installed sklearn. | Isotonic, integer `cv=3` in folds and `cv=5` in the usual deployment refit. |
| Random Forest | 400 bootstrap trees, depth 8, minimum leaf 10, default minimum split 2, `max_features=sqrt`, balanced class weights, seed 42, `n_jobs=-1`. | Same as LR. |
| XGBoost | 400 trees, depth 4, learning rate 0.03, row and column subsampling 0.8, `min_child_weight=5`, L2 1, default L1 and class weighting, `hist`, `eval_metric=logloss`, default binary logistic objective, seed 42, `n_jobs=-1`. | Native probabilities, with no early stopping or separate calibration on this path. |

The active models have no imputer. The separate `models/model_factory.py` adds median imputation, uses 500 RF/XGB trees, and sets RF depth 10 and minimum split 20. `train_d1.py` has another CLI with pooled test-based selection. Older optimization reports record still other parameters and sometimes fit on train plus validation before testing. These results refer to different runs and estimators. [Active factories](models/train_experiments.py#L55) · [Alternate model registry](models/model_factory.py#L66) · [Legacy trainer](train_d1.py#L282) · [Research optimization](model_improvement/optimization/optimize.py)

| Fold | Train, from 2019-03-12 | Validation | Development test | Train UP / DOWN | Validation UP / DOWN | Dev test UP / DOWN |
| --- | --- | --- | --- | ---: | ---: | ---: |
| 1 | through 2022-08-02 | 2022-08-08 to 2023-04-12 | 2023-04-18 to 2023-12-18 | 490 / 387 | 88 / 87 | 79 / 96 |
| 2 | through 2023-04-06 | 2023-04-13 to 2023-12-13 | 2023-12-19 to 2024-08-22 | 579 / 473 | 77 / 98 | 105 / 70 |
| 3 | through 2023-12-08 | 2023-12-14 to 2024-08-19 | 2024-08-23 to 2025-04-29 | 656 / 571 | 106 / 69 | 106 / 69 |

The fractions 50%/10%/10% on 1,755 eligible rows produce 877/1,052/1,227 training rows and 175 validation and test rows per fold. The scheduler limits reporting to the first three folds. The remaining eligible observations through December are retained as available development history outside these three folds. Each fold has a three-row purge between train and validation and between validation and test. I asserted that the last actual label date of each earlier partition precedes the following partition’s first prediction date. The audit’s `dev_test` predictions are out of sample for their producing fold. Adjacent folds reuse dates across validation and test roles, and the training windows expand over earlier dates. The development-test scores therefore give a historical check of each fixed model, with limited independence for evaluating a model chosen across all three validation folds. Overlapping three-session targets add serial dependence within windows. Training accuracy describes the fitted estimator’s predictions on its outer training window. [Split function](preprocess/preprocess.py#L244) · [Outer loop](models/train_experiments.py#L123)

The training prior was 53.46%–55.87% UP across folds. Validation shifted from 50.29% to 44.00% to 60.57% UP. The full eligible development set was 55.56% UP (975 UP and 780 DOWN). The 525 validation rows included 271 UP and 254 DOWN. The 525 development-test rows included 290 UP and 235 DOWN. This moderate imbalance and changing prevalence explain why headline accuracy and UP F1 can look substantially better than balanced accuracy or macro F1.

### Reference rules

| Rule | Class decision | Probability for scoring |
| --- | --- | --- |
| Majority class | Training fold’s majority class | Hard 0 or 1. Log loss uses the trainer’s clipping. |
| Historical probability | Threshold the fold’s training prevalence at 0.5 | Training UP rate, held constant within the fold. |
| Previous-direction persistence | `Close(t) > Close(t-1)` | Training estimate of `P(UP at t+3 | signal bit)` with Laplace smoothing. |
| Simple momentum | `Close(t) > Close(t-3)` | Training estimate of `P(UP at t+3 | signal bit)` with Laplace smoothing. |

The two direction rules have fixed hard predictions and separate probabilistic versions for the probability metrics. Their signals come from raw development D1 history, including enough history to compute the signal at the first row of every fold. Every comparator uses the same dates and no evaluation outcomes to choose a class or fit a probability. Both experiments consequently have the same four rule results.

## Measured results

Means over three folds. The value in parentheses after validation balanced accuracy is the sample standard deviation.

| Experiment | Calibration | Model | Train acc. | Val. acc. | Val. bal. acc. (SD) | Val. ROC-AUC | Val. log loss | Dev test bal. acc. | Dev test log loss | Fit s/fold |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | shipped | Logistic Regression | 0.5612 | 0.5124 | 0.4967 (0.0028) | 0.4852 | 0.6998 | 0.4778 | 0.6948 | 0.096 |
| A | shipped | Random Forest | 0.5955 | 0.5200 | 0.5027 (0.0135) | 0.5362 | 0.6995 | 0.5000 | 0.6941 | 1.937 |
| A | shipped | XGBoost | 0.9700 | 0.5029 | 0.5120 (0.0491) | 0.5268 | 0.7753 | 0.5008 | 0.7604 | 0.309 |
| A and B | rule | Majority class | 0.5479 | 0.5162 | 0.5000 (0.0000) | 0.5000 | 6.6841 | 0.5000 | 6.1841 | N/A |
| A and B | rule | Historical probability | 0.5479 | 0.5162 | 0.5000 (0.0000) | 0.5000 | 0.6969 | 0.5000 | 0.6902 | N/A |
| A and B | rule | Previous direction | 0.5038 | 0.4876 | 0.4813 (0.0302) | 0.4718 | 0.6970 | 0.4742 | 0.6902 | N/A |
| A and B | rule | 3-session momentum | 0.5072 | 0.5181 | 0.5076 (0.0516) | 0.4752 | 0.6978 | 0.4886 | 0.6912 | N/A |
| A | temporal | Logistic Regression | 0.5688 | 0.4990 | 0.4915 (0.0292) | 0.4684 | 0.7201 | 0.5069 | 0.7049 | 0.075 |
| A | temporal | Random Forest | 0.6459 | 0.4724 | 0.4680 (0.0573) | 0.4960 | 0.7168 | 0.5077 | 0.7059 | 1.947 |
| A | temporal | XGBoost | 0.9700 | 0.5029 | 0.5120 (0.0491) | 0.5268 | 0.7753 | 0.5008 | 0.7604 | 0.307 |
| B | shipped | Logistic Regression | 0.5585 | 0.4971 | 0.4621 (0.0423) | 0.4378 | 0.7171 | 0.4625 | 0.7084 | 0.090 |
| B | shipped | Random Forest | 0.5615 | 0.5162 | 0.5000 (0.0000) | 0.5208 | 0.6945 | 0.5000 | 0.6867 | 2.189 |
| B | shipped | XGBoost | 0.9891 | 0.5010 | 0.5199 (0.0205) | 0.5367 | 0.7786 | 0.4942 | 0.7561 | 0.399 |
| B | temporal | Logistic Regression | 0.5634 | 0.4781 | 0.4749 (0.0487) | 0.4498 | 0.7158 | 0.5256 | 0.6950 | 0.079 |
| B | temporal | Random Forest | 0.6535 | 0.4895 | 0.5013 (0.0618) | 0.4823 | 0.7255 | 0.4924 | 0.7042 | 2.006 |
| B | temporal | XGBoost | 0.9891 | 0.5010 | 0.5199 (0.0205) | 0.5367 | 0.7786 | 0.4942 | 0.7561 | 0.373 |

### Shipped validation metrics and confusion matrices

Precision, recall and F1 refer to UP. Confusion matrices sum the three validation folds, with actual class on rows and predicted class on columns in DOWN, UP order.

| Experiment | Model | Precision | Recall | F1 | Macro F1 | PR-AUC | Avg. precision | Brier | MCC | Validation confusion |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| A | Logistic Regression | 0.5145 | 0.9590 | 0.6668 | 0.3617 | 0.5027 | 0.5116 | 0.2533 | -0.0258 | `[[9, 245], [11, 260]]` |
| A | Random Forest | 0.5175 | 0.9870 | 0.6769 | 0.3560 | 0.5732 | 0.5397 | 0.2529 | 0.0258 | `[[5, 249], [3, 268]]` |
| A | XGBoost | 0.5280 | 0.6250 | 0.5601 | 0.4929 | 0.5561 | 0.5612 | 0.2823 | 0.0241 | `[[97, 157], [104, 167]]` |
| B | Logistic Regression | 0.4836 | 0.6677 | 0.5573 | 0.4183 | 0.5427 | 0.4926 | 0.2614 | -0.0769 | `[[72, 182], [82, 189]]` |
| B | Random Forest | 0.5162 | 1.0000 | 0.6783 | 0.3391 | 0.6241 | 0.5316 | 0.2507 | 0.0000 | `[[0, 254], [0, 271]]` |
| B | XGBoost | 0.5598 | 0.3541 | 0.3934 | 0.4743 | 0.5363 | 0.5432 | 0.2850 | 0.0470 | `[[170, 84], [178, 93]]` |

The shipped B forest predicted UP on all 525 validation sessions and all 525 later development test sessions. In A, the shipped LR and RF each correctly classified just two of the 235 DOWN development-test outcomes. Their small train-to-validation gaps coexist with weak discrimination and a threshold that rarely yields DOWN. This is compatible with low signal or underfitting at the decision threshold. The data do not establish that stronger capacity would help. The purged internal calibration produced far more DOWN forecasts, with weaker probability scores than the historical prior and mixed balanced-accuracy changes.

On the fixed XGBoost comparison, B improved mean validation balanced accuracy by 0.79 percentage points over A and worsened mean development-test balanced accuracy by 0.66 points. Under the class rule, simple momentum reached 50.76% mean validation balanced accuracy and 48.86% on development test. The small XGBoost validation margin over momentum sits within the observed fold variability. Model rankings should be treated as provisional. There are three dependent folds and no reported significance claim.

The older `out/d1_train_A` and `out/d1_train_B` scores cover 582 pooled development test rows and were generated on a different split schedule. The archived A RF was 60.48% accurate and 50.58% balanced accurate with 4 true negatives among 232 DOWN observations. The archived B RF had zero true negatives. With 350 UP and 232 DOWN outcomes an always-UP rule has F1 of 0.7511. The archived comparison table lists roughly 60% for that F1 and overstates the forest’s improvement. Earlier `outputs/results` and `model_improvement` reports use 1,000/200/200 splits, different configurations, and a third test window that crosses the declared independent boundary. Their performance summaries lack independence for confirming the current baseline. `model_evaluation_visuals` combines existing predictions and optional fold-fit reconstructions, so verify the provenance of each chart before citing it. The locally supplied Masoumian and Shafaei PDF studies an hourly forecasting horizon on 5-minute XAUUSD bars with price regression and a separate trading strategy. Its error measures and trading returns are distinct research outcomes. [Archived A metrics](out/d1_train_A/oos_metrics.csv) · [Archived B metrics](out/d1_train_B/oos_metrics.csv) · [Archived comparison](docs/MODEL_COMPARISON_REPORT.md) · [Earlier research report](model_improvement/final_report/final_report.md) · [Visual evaluation entry point](model_evaluation_visuals/run_evaluation.py) · [Local research PDF](ssrn-7279718.pdf)

## Issues ranked by severity and expected impact

| Rank | Severity and impact | Evidence and consequence | Recommended next action |
| ---: | --- | --- | --- |
| 1 | **Critical. Independent validation is compromised historically.** | `fresh_holdout.py` filters precomputed labels using only `index < CUTOFF`. The last three pre-boundary D1 signals after 2025-12-26 require post-boundary closes in the full feature tables. The frozen v1 manifest records a 2026 training cutoff, and the older research reports show 2026 test reuse. This undermines historical claims of isolation. The audit excluded all that data. [Holdout splitter](scripts/fresh_holdout.py#L85) · [Frozen manifest](artifacts/frozen/v1/manifest.json) · [Walk-forward research report](model_improvement/final_report/final_report.md) | Agree and lock a new prospective independent window outside disclosed prior access. Split raw snapshots before target construction, assert actual label endpoints, and isolate holdout files from all development commands and dashboards. |
| 2 | **High. Selection and experiment provenance differ across paths.** | The shipped trainer and YAML use validation ROC-AUC. The legacy trainer chooses from pooled test scores. The prior ablation report identifies best configurations using test balanced accuracy, so reuse of those recommendations requires caution. The existing trainer refits on all selected input rows and the CLI writes one comparison to a fixed default output even with custom output flags. `--n-splits` is parsed but unused. [Shipped selection and CLI](models/train_experiments.py#L184) · [Legacy selection](train_d1.py#L282) · [Ablation selection export](model_improvement/ablation/ablation_study.py#L642) | Establish one canonical configuration and route ranking, evaluation and refit through it. Record exact dates, feature list, data checksums, code version and provenance in metrics and artifacts. Separate fold metrics, deployment refits and independent evaluations at their entry points. |
| 3 | **High. Weak and unstable model generalization.** | XGBoost’s 46.71 and 48.81 percentage-point train–validation accuracy gaps, weak validation ROC-AUC, and loss above the prevalence baseline are consistent with a high-variance fit. The shipped calibrated models show extreme UP bias in several folds. Three test regimes and overlapping labels give limited power to distinguish a small edge. [Current metrics](baseline_metrics.csv) | Lock the evaluation first. Then try a small, predeclared set of lower-capacity or stronger-regularized candidates within the required model families. Judge paired fold changes against the same-date benchmarks and report block-aware uncertainty. |
| 4 | **High. Internal calibration violates chronology.** | Integer `cv=3` and `cv=5` choose stratified splits. Base fits can use dates after or adjacent to their own calibration rows, including target-window overlap. Fits remain inside the outer training block, so the mechanism affects the realism of internal probability estimates while the outer validation remains chronologically held out per fold. The temporal check materially changes direction counts and sometimes rankings. [Calibration calls](models/train_experiments.py#L145) · [Refit](models/train_experiments.py#L201) | Require purged chronological calibration and verify label endpoints inside it. Compare prespecified sigmoid, isotonic or native probabilities on development validation only. |
| 5 | **High for B. Availability depends on date proxies and staleness.** | Backward as-of is correctly implemented for its input timestamps. Missing first-release and revision metadata, possible market-close and roll differences, an unlimited carry-forward rule, and recent-versus-stale mixing are unresolved. [Alignment implementation](preprocess/preprocess.py#L99) | Establish per-series point-in-time availability and a documented freshness policy. Run paired A/B tests on identical dates and report age and coverage alongside metrics. |
| 6 | **Medium high. Offline and served predictions can diverge.** | `predict_d1.py` chooses the last labelled row, three sessions behind the latest complete bar, and generates A features only. `FrozenPredictor` uses the newest feature row, passes a synthetic midnight timestamp to the decision engine, and assigns UP at a 0.5 tie where evaluation assigns DOWN. The API uses a local H1 snapshot and freshness gating. The frozen RF uses stored decision thresholds and its training vintage differs from this audit. [Legacy inference](predict_d1.py#L32) · [Frozen inference](inference/predictor.py#L228) · [Latest API signal](api/main.py#L113) | Standardize serving on the frozen path, use the actual UTC information cutoff, and test parity for schema order, feature values, probability and exact ties for A and B. Keep classification and BUY/SELL/HOLD thresholds explicit. |
| 7 | **Medium. Feature and missing-data contracts are weak.** | The active loader accepts any extra column outside its denylist and the docs describe an imputer that this path lacks. Feature building can omit missing B series while warming up on the columns that exist. Frozen inference raises on missing required columns and handles NaNs separately. Close completeness for internal days relies on a flag, and the last-day decision relies on the last H1 hour heuristic. [Loader](models/train_experiments.py#L87) · [Feature validation](preprocess/preprocess.py#L197) · [Frozen schema check](inference/predictor.py#L238) | Enforce allowlisted, ordered A/B schemas and a shared finite/missing/availability policy. Test dates, timezone normalization, session exceptions and boundary labels. Use fold-local ablation to test redundant feature groups. |
| 8 | **Medium for strategy and explanations. Historical diagnostics use different information sets.** | The backtest CLI picks one duplicate prediction per date without an explicit model filter, fits risk cutoffs on the earliest 60% of its joined OOS table and applies those cutoffs across the same table. Legacy regime analysis fits on test volatility. SHAP explains a single base estimator unwrapped from a full-data calibrated ensemble, uses a 70% background that can overlap early OOS periods and has a full-table median fallback. These affect strategy or explanation claims separately from the new classification scores. [Backtest CLI](backtest/run_backtest.py#L36) · [Legacy regime diagnostics](train_d1.py#L185) · [SHAP script](scripts/shap_explain.py#L48) | Bind each historical signal to the model and risk fit actually available at its forecast time. Explain matching fold estimators or clearly identify post-fit deployment explanations. |

## Test and verification results

**92 passed, 9 deselected** in 51.18 seconds using pytest 9.2.0. Ran `tests/` and `preprocess/test_gate1.py` with a workspace-local pytest temporary directory and development-only input fixtures. Coverage included decision and position sizing, synthetic strategy backtests, frozen-artifact integrity and structured prediction, API serialization, OHLC/volume/spread aggregation, feature and label invariants, and stored development snapshot parity. Inference smoke tests used only the pre-cutoff candles. The frozen artifact was instantiated for interface coverage.

Deselected the holdout endpoint test and eight Gate 1 assertions tied to the full snapshot date range, dataset dimensions, exact holiday list or partial final candle. The raw export test, API market-data tests, and inference fixtures were redirected before data loading. The baseline independently exercised 15 truncation points for each feature set, timestamp assertions for five external series, exact A/B date parity, and the three purged outer folds.

Repeated the fixed baseline end to end and reconciled all non-timing CSV fields, fold summaries and confusion counts. RF tree-level execution was set to one worker to stabilize probability averaging. The shipped factories ordinarily use `n_jobs=-1`. Infra timings are specific to this audit.

## Priority for the next phase

1. Fix the experiment boundary and metric contract, including label-end assertions, explicit model identities, chronological calibration and identical A/B dates. Preserve this baseline as a reference configuration.
2. Validate source availability and serving parity. Re-run the same fixed candidates after each correction so changes in balanced accuracy and log loss have attributable causes.
3. Run a bounded development-only comparison for regularization, feature redundancy, and probability calibration. Use training-fold prevalence and fixed market rules on every comparison. Track balanced accuracy, log loss, DOWN recall, macro F1 and uncertainty by fold. Consider optional model families only after these steps.
4. Freeze the final candidate, all transformations and decision thresholds before a single evaluation on a newly independent period. Keep strategy selection and net performance measurements distinct from classifier selection.

## Scope and outstanding evidence

Sources reviewed include the proposal and current SRS, README and AGENTS instructions, Python pipeline and auxiliary experiment paths, configs and dependency declarations, datasets and cached lineage at the permitted dates, test suite, frontend and dashboard integration, deployment scripts, and previous experiment reports and development outputs. All 64 versioned Python files present in the worktree parsed successfully. The worktree had no current `graphify-out/graph.json` or wiki and no visible notebooks. The old SRS v1.0 was reviewed from its committed copy while preserving the local deletion. Historical result files with ambiguous or mixed holdout dates were assessed through file provenance, source code, and existing documentation. Open evidence gaps are independently verified external release/vintage data, a newly quarantined final window, and MT5 demo authorization. The audit reads existing model metadata and uses the frozen artifact only for interface smoke testing on development data.

## Reproduce the baseline

Run from the repository root with Python 3.12.13, pandas 3.0.6, NumPy 2.5.4, scikit-learn 1.9.1, XGBoost 3.4.1, and joblib 1.6.0. The timed run used Windows CPU execution, the local joblib threading backend, and four workers available to joblib. Times measure the `fit()` call including calibration, exclude inference and metric calculation, and are machine- and load-dependent. The runner emits the SHA-256 digest of each consumed development prefix and checks that eligible cached feature rows match regenerated values.

The CSV includes 60 fold rows and 60 aggregate rows. `record=mean` contains unweighted fold means, `record=std` uses sample standard deviation (`ddof=1`), and `record=sum` contains summed confusion/class counts and fit time. Expanding train rows recur across folds, so summed train counts are fold exposures. `train_`, `val_` and `dev_test_` each have class counts, positive prediction counts, balanced accuracy, accuracy, UP precision/recall/F1, macro F1, ROC-AUC, trapezoidal PR-AUC plus average precision, log loss, Brier score, MCC and confusion entries in `[[TN, FP], [FN, TP]]` order. Trapezoidal PR-AUC can look generous for tied scores. Average precision gives the no-skill class prevalence for a constant forecast. Log loss clips to `[1e-6, 1-1e-6]`, matching the trainer. Rule fit times are blank. Model times are seconds. `shipped` and `temporal` denote calibration policies, with native XGBoost repeated as a consistency check.

Save the Python block below to a local scratch script and run it with an output path of your choice. The command writes the CSV at that path. Timing is expected to vary.

```powershell
& .venv/Scripts/python.exe -u path/to/audit_baseline.py path/to/baseline_metrics.csv
```

<details>
<summary>Development-only baseline runner</summary>

```python
import hashlib
import io
import os
import platform
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

os.environ.setdefault('LOKY_MAX_CPU_COUNT', '4')
sys.path.insert(0, str(Path.cwd()))

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.metrics import average_precision_score, auc, f1_score, matthews_corrcoef, precision_recall_curve
from sklearn.model_selection import TimeSeriesSplit

from preprocess import preprocess as prep
from models import train_experiments as trainer

CUTOFF = b'2026-01-01'
HORIZON = prep.HORIZON
OUTPUT = Path(sys.argv[1] if len(sys.argv) > 1 else 'baseline_metrics.csv')


def development_prefix(path, stop=CUTOFF):
    """Read ISO-date-sorted data values only before stop, exclusive."""
    result = io.BytesIO()
    previous = b''
    with Path(path).open('rb', buffering=0) as source:
        result.write(source.readline())
        while day := source.read(10):
            assert len(day) == 10 and day[4:5] == b'-' and day[7:8] == b'-', path
            assert day >= previous, path
            if day >= stop:
                break
            next_line = source.readline()
            result.write(day + next_line)
            previous = day
    print(f'{path} prefix sha256={hashlib.sha256(result.getvalue()).hexdigest()}', flush=True)
    result.seek(0)
    return result


def build_development(work):
    h1_prefix = development_prefix('data/XAUUSD_H1.csv')
    raw = pd.read_csv(h1_prefix)
    print(f'Raw H1: {len(raw)} | {raw.time.iloc[0]} -> {raw.time.iloc[-1]} | '
          f'duplicates={raw.time.duplicated().sum()} | real_volume_zero={(raw.real_volume == 0).sum()}')
    h1_prefix.seek(0)
    h1 = prep.load_h1(h1_prefix)
    d1 = prep.h1_to_d1(h1)
    print(f'D1: {len(d1)} | {d1.index.min()} -> {d1.index.max()} | '
          f'close UTC={d1.close_utc.iloc[-1]} | min/max H1={d1.n_bars.min()}/{d1.n_bars.max()} | '
          f'nonweekdays={sum(d1.index.dayofweek > 4)} | ties={sum(d1.close.eq(d1.close.shift(-HORIZON)))}')
    missing = prep.missing_report(d1)
    print('Short dates:', d1.index[d1.short_session.eq(1)].strftime('%Y-%m-%d').tolist())
    ext = {name: prep.load_external_csv(development_prefix(f'ext/{name}.csv'), name)
           for name in prep.EXT_AVAILABILITY_HOURS}
    full = prep.add_external(d1, ext)
    for name, source in ext.items():
        obs = full[f'{name}_obs_date']
        age = (full.close_utc - obs.dt.tz_localize('UTC')).dt.total_seconds() / 86400
        print(f'{name}: {len(source)} | {source.obs_date.min().date()} -> {source.obs_date.max().date()} | '
              f'no-match={obs.isna().sum()} | repeats={obs.eq(obs.shift()).sum()} | '
              f'age-days median={age.median():.3f}, max={age.max():.3f}, >5 days={age.gt(5).sum()}')
    for experiment, frame in [('A', d1), ('B', full)]:
        has_external = experiment == 'B'
        prep.leakage_checks(frame, has_external)
        features = prep.build_features(frame, has_external)
        expected = prep.TECH_FEATURES + (prep.EXT_FEATURES if has_external else [])
        assert features.tail(HORIZON).y.isna().all()
        features_path = work / f'features_experiment_{experiment}.csv'
        features.to_csv(features_path)
        X, y, columns = trainer.load_features(features_path)
        assert set(columns) == set(expected) and X.index.is_monotonic_increasing and X.index.is_unique
        assert np.isfinite(X).all().all() and y.nunique() == 2
        endpoint = d1.index.to_series().shift(-HORIZON).loc[y.index]
        assert endpoint.notna().all() and endpoint.max() < pd.Timestamp(CUTOFF.decode())
        untouched = pd.read_csv(development_prefix(f'out/features_experiment_{experiment}.csv',
                                                 (X.index[-1] + pd.Timedelta(days=1)).strftime('%Y-%m-%d').encode()),
                                parse_dates=['date'], index_col='date')
        cached = untouched[columns + ['y']]
        regenerated = features.loc[y.index, columns + ['y']]
        common = cached.index.intersection(regenerated.index)
        differences = ~np.isclose(cached.loc[common], regenerated.loc[common], rtol=1e-9, atol=1e-12, equal_nan=True)
        print(f'{experiment}: usable {X.shape}, {X.index[0].date()} -> {X.index[-1].date()}, '
              f'classes {y.value_counts().sort_index().to_dict()}, last target close {endpoint.max().date()}, '
              f'cache rows/shared={len(cached)}/{len(common)}, differences='
              f'{dict(zip(cached.columns, differences.sum(axis=0))) if differences.any() else 0}')
        if experiment == 'A':
            corr = X.corr().abs()
            upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), 1)).stack().sort_values(ascending=False)
            print('Technical correlations >= .9:', upper[upper.ge(.9)].round(5).to_dict())
            print('Technical matrix rank:', np.linalg.matrix_rank(X.to_numpy()))
            tech = X
            target = y
        else:
            pd.testing.assert_frame_equal(X[tech.columns], tech)
            pd.testing.assert_series_equal(y, target)
        yield experiment, X, y, endpoint, d1


class TimedEstimator:
    def __init__(self, estimator, fits):
        self.estimator = estimator
        self.fits = fits

    def fit(self, X, y):
        start = perf_counter()
        self.estimator.fit(X, y)
        self.fits.append((self.estimator, perf_counter() - start))
        return self

    def predict_proba(self, X):
        return self.estimator.predict_proba(X)


def metric_row(y, pred, prob):
    result = trainer._binary_clf_metrics(y.to_numpy(), pred, prob)
    precision, recall, _ = precision_recall_curve(y, prob)
    result.update(macro_f1=f1_score(y, pred, average='macro', zero_division=0),
                  average_precision=average_precision_score(y, prob), pr_auc=auc(recall, precision),
                  mcc=matthews_corrcoef(y, pred), n_down=int(y.eq(0).sum()),
                  n_up=int(y.eq(1).sum()), up_rate=y.mean(), n_pred_up=int(np.sum(pred)))
    return result


def benchmark(name, y_train, signals, index):
    if name in ('majority_class', 'historical_probability'):
        rate = float(y_train.mean())
        hard = int(rate > 0.5)
        value = hard if name == 'majority_class' else rate
        return np.full(len(index), hard), np.full(len(index), value, dtype=float)
    hard = signals[name].loc[index].to_numpy()
    groups = y_train.groupby(signals[name].loc[y_train.index]).agg(['sum', 'count'])
    probabilities = (groups['sum'] + 1) / (groups['count'] + 2)
    return hard, pd.Series(hard).map(probabilities).fillna(y_train.mean()).to_numpy()


def run(experiment, X, y, endpoint, d1, calibration):
    fits = {name: [] for name in trainer.MODEL_NAMES}
    factory = trainer.CalibratedClassifierCV
    original_rf = trainer.MODEL_FACTORIES['rf']
    original_xgb = trainer.MODEL_FACTORIES['xgb']

    def tracked_calibrator(base, **kwargs):
        name = 'logreg' if 'logisticregression' in base.named_steps else 'rf'
        if calibration == 'temporal':
            kwargs.update(cv=TimeSeriesSplit(n_splits=3, gap=HORIZON), ensemble=True)
        return TimedEstimator(factory(base, **kwargs), fits[name])

    factories = {
        'rf': lambda: original_rf().set_params(randomforestclassifier__n_jobs=1),
        'xgb': lambda: TimedEstimator(original_xgb(), fits['xgb']),
    }
    with (patch.object(trainer, 'CalibratedClassifierCV', tracked_calibrator),
          patch.dict(trainer.MODEL_FACTORIES, factories),
          joblib.parallel_backend('threading')):
        splits, records, oos = trainer.run_walk_forward(X, y, list(X.columns))

    signals = {'previous_direction': d1.close.diff().gt(0).astype(int),
               'momentum_3d': d1.close.diff(HORIZON).gt(0).astype(int)}
    benchmarks = ['majority_class', 'historical_probability', *signals] if calibration == 'shipped' else []
    rows = []
    for fold, (tr, va, te) in enumerate(splits):
        assert endpoint.iloc[tr[-1]] < X.index[va[0]] and endpoint.iloc[va[-1]] < X.index[te[0]]
        for model in trainer.MODEL_NAMES + benchmarks:
            if model in fits:
                estimator, seconds = fits[model][fold]
                n_features = X.shape[1]
            else:
                seconds = None
                n_features = int(model in signals)
            row = dict(experiment=experiment, calibration=calibration if model in fits else 'rule',
                       model=model, record='fold', fold=fold + 1, n_features=n_features, fit_seconds=seconds)
            for split, ids in [('train', tr), ('val', va), ('dev_test', te)]:
                actual = y.iloc[ids]
                if model in fits:
                    prob = estimator.predict_proba(X.iloc[ids])[:, 1]
                    pred = (prob > 0.5).astype(int)
                    if split == 'val':
                        assert np.isclose((pred == actual).mean(), records[model][fold]['val_accuracy'])
                    if split == 'dev_test':
                        np.testing.assert_allclose(prob, oos[model]['prob'][fold])
                else:
                    pred, prob = benchmark(model, y.iloc[tr], signals, actual.index)
                for key, value in metric_row(actual, pred, prob).items():
                    row[f'{split}_{key}'] = value
                row.update({f'{split}_start': str(actual.index[0].date()),
                            f'{split}_end': str(actual.index[-1].date()),
                            f'{split}_last_label_end': str(endpoint.iloc[ids[-1]].date())})
            rows.append(row)
    return rows


def summarize(rows):
    folds = pd.DataFrame(rows)
    summary = []
    for (exp, cal, model), group in folds.groupby(['experiment', 'calibration', 'model'], sort=False):
        details = group.select_dtypes('number').drop(columns=['fold', 'n_features'])
        row = dict(experiment=exp, calibration=cal, model=model, n_features=group.n_features.iloc[0])
        summary.append({**row, 'record': 'mean', **details.mean().to_dict()})
        summary.append({**row, 'record': 'std', **details.std(ddof=1).to_dict()})
        count_cols = [c for c in details if c.endswith(('_tn', '_fp', '_fn', '_tp', '_n_down', '_n_up', '_n_pred_up'))]
        summary.append({**row, 'record': 'sum', **details[count_cols + ['fit_seconds']].sum(min_count=1).to_dict()})
    return pd.concat([folds, pd.DataFrame(summary)], ignore_index=True)


def main():
    print(platform.python_version(), pd.__version__, np.__version__, sklearn.__version__,
          xgboost.__version__, joblib.__version__, joblib.cpu_count(), platform.system())
    rows = []
    with TemporaryDirectory(dir=OUTPUT.resolve().parent) as temp:
        for exp, X, y, endpoint, d1 in build_development(Path(temp)):
            for mode in ('shipped', 'temporal'):
                rows.extend(run(exp, X, y, endpoint, d1, mode))
    summarize(rows).to_csv(OUTPUT, index=False, float_format='%.12g')


if __name__ == '__main__':
    main()
```

</details>
