# XAU Sense model robustness and leakage audit

**Freeze the two-thread, seed-42 baseline XGBoost recipe for prospective research, not the legacy deployment artifact.** Keep the original 31-feature A specification as the primary standalone candidate and the 45-feature B specification as a prespecified secondary comparison. B has the higher historical balanced-accuracy estimate, but its paired advantage over A is uncertain and its external data introduce a measurable failure mode. Continue to report all mandatory SRS models. No additional model, threshold, feature removal, or calibrator earns promotion.

**The development reconstruction passed the leakage checks; the apparent directional edge remains unconfirmed.** The legacy 2026 result cannot be treated as independent. This audit did not open or score an independent holdout or load any frozen model binary.

## Scope and method

The evaluation replays the three original optimization blocks (525 predictions per experiment) and three follow-on blocks (350), totaling 875 matched dates from 2022-08-08 to 2025-12-26. These were all development dates, including the later period previously examined during feature research. The original timeline has 1,755 eligible development sessions; early training observations are not mislabeled as evaluated years. UP is a strictly higher close three broker sessions later. Direction uses raw probability strictly above 0.50.

The 95% intervals below use 3,000 paired, 10-session moving-block draws within each fold. For regime estimates, complete time blocks are drawn before subgroup rows are selected. Subgroups need at least 40 rows and 10 examples of each actual class for intervals. A 20-session sensitivity check checks the effect of longer dependence. Intervals are conditional on the observed market sequence and fitted predictions, and exploratory slices and perturbations are not corrected for multiple comparisons. A and B use the same labels and are not independent replications.

## Errors and regime sensitivity

| Experiment | Accuracy | Balanced accuracy (95% block CI) | FP | FN | Accuracy when predicting UP | Accuracy when predicting DOWN | UP / DOWN recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 51.20% | 50.33% (46.40–54.51%) | 229 | 198 | 55.36% | 45.30% | 58.92% / 41.73% |
| B | 52.46% | 52.97% (48.05–56.53%) | 165 | 251 | 58.33% | 47.60% | 47.93% / 58.02% |

UP and DOWN prediction accuracy in this table are conditional precision, not class recall. The expanding training-majority baseline chose UP in all six blocks and achieved 55.09% ordinary accuracy and 50.00% balanced accuracy. Neither XGBoost experiment beat its ordinary accuracy. B's pooled balanced-accuracy advantage over A was +2.64 percentage points (pp), with a paired 95% interval of −2.78 to +7.08 pp; the all-sample intervals with 20-session blocks also included 50%. Leaving out one fold at a time gave A 48.98–52.36% and B 52.08–53.83% pooled balanced accuracy. B's positive point estimate does not depend on one fold, but that does not establish a reliable edge.

| Development slice | n per experiment | A balanced accuracy | B balanced accuracy |
| --- | ---: | ---: | ---: |
| Low volatility | 263 | 46.89% | 52.86% |
| Middle volatility | 257 | 45.56% | 52.03% |
| High volatility | 355 | 56.28% | 53.35% |
| Trending | 316 | 50.65% | 52.07% |
| Ranging | 559 | 50.11% | 53.59% |
| Large realized move | 107 | 57.59% | 59.47% |
| Ordinary realized move | 768 | 49.87% | 52.58% |

Volatility buckets use each fold's training terciles of trailing 20-session log-return volatility. Trending means that 20-session absolute displacement divided by total absolute daily movement is at or above the training two-thirds quantile; the rest is the lower-efficiency comparison group. Large moves are at or above the training 90th percentile of absolute signal-to-outcome return. That label is an ex-post diagnostic, not a trading filter. A's failures concentrate in lower and middle volatility; B's performance is more even but lacks decisive evidence in any broad regime. The large-move intervals are wide and cross 50% in both experiments.

A accuracy rose from 47.67% at confidence at most 0.55 (172 predictions) to 55.48% at confidence above 0.75 (146). B moved in the opposite direction: 54.48% (145) to 52.68% (205). These are disjoint bins, not overall accuracies or a basis for an additional gate. The high-confidence result from a particular period did not carry across development history.

| Scored year | n (each) | A accuracy / balanced accuracy | B accuracy / balanced accuracy |
| --- | ---: | --- | --- |
| 2022 (from August) | 104 | 58.65% / 59.46% | 50.96% / 48.85% |
| 2023 | 257 | 46.30% / 46.97% | 52.14% / 51.74% |
| 2024 | 259 | 52.90% / 51.30% | 50.19% / 51.22% |
| 2025 | 255 | 51.37% / 51.93% | 55.69% / 52.29% |

A's strongest annual estimate came from the shortest year slice; B's worst individual fold was the last follow-on block (47.30% balanced accuracy, 65.52% actual UP). A's worst fold was the second original block (44.94% balanced accuracy, 44.00% actual UP). In A, false positives outweighed false negatives; B reversed that trade-off and missed 251 of 482 actual UP sessions.

[Row-level errors](error_analysis.csv) · [Regime data and intervals](regime_performance.csv) · [Yearly data](yearly_performance.csv) · [Confusion matrices](robustness_confusion_matrices.png)

## Overfitting and sensitivity

Original three-block results below are mean ordinary accuracies from the saved nested optimization: fitted training, historical inner validation, and subsequent outer validation. The inner optimized numbers are selection scores, not an independent estimate. LR and RF in that study used their historical three-fold isotonic ensembles; the XGBoost reference did not.

| Experiment / model | Default: train / inner / outer | Optimized: train / inner / outer |
| --- | --- | --- |
| A LR | 56.95% / 47.99% / 48.76% | 56.58% / 50.22% / 50.29% |
| A RF | 62.26% / 46.59% / 46.67% | 60.54% / 48.74% / 47.62% |
| A XGBoost | 97.15% / 49.45% / 50.10% | 66.41% / 50.44% / 44.19% |
| B LR | 57.46% / 45.52% / 46.86% | 57.52% / 50.85% / 54.10% |
| B RF | 67.91% / 45.72% / 48.95% | 62.86% / 47.85% / 49.90% |
| B XGBoost | 98.75% / 48.39% / 50.48% | 68.35% / 51.76% / 46.10% |

The original XGBoost search reduced average tree nodes from 7,320 to 2,444 in A and from 7,541 to 56 in B, but reduced outer balanced accuracy from 50.64% to 48.31% and from 52.59% to 50.87%. LR complexity is nonzero coefficients across calibrated estimators; RF and XGBoost complexity is tree nodes, so these counts are not directly comparable across families. Across all six replay folds, the learning curves compare the most recent 25%, 50%, 75%, and 100% of each eligible training window on the same later block. Full training balanced accuracy averaged 95.86% in A and 98.07% in B, against outer averages of 51.25% and 52.71%. The gap remained at every training size and validation gains were not monotonic. These are diagnostics; the primary baseline still uses all expanding history.

The depth and round validation curves varied one setting at a time. A depth 5 (+2.05 pp) and 500 rounds (+1.13 pp) had positive nominal paired intervals on the pooled development dates, but were identified among many exploratory perturbations and did not replicate with positive bounds in B. Seeds 7, 19, 73 and 101 moved balanced accuracy by −0.29 to +1.55 pp in A and −0.85 to −0.28 pp in B; all intervals covered zero. Removing the largest training gain feature in each fold changed A by −0.14 pp and B by −1.22 pp, with both intervals covering zero. Top-gain features were generally close/SMA ratios; only 2.9–4.4% of the sum of mean booster feature gains belonged to the leader. That importance statistic is not a causal contribution. Removing entire momentum/trend, volatility, or candle/activity groups revealed no repeatable gain.

**Compute configuration mattered.** The 1-thread restart exactly reproduced the reference metrics from the preceding advanced study on the three follow-on folds. It changed 34 A and 27 B directions relative to the 2-thread replay on those 350 dates per experiment. A's second follow-on fold moved from 60.17% BA (one thread) to 53.76% (two threads). This is a reproducibility sensitivity, not an improvement or evidence of leakage. Thread count must be fixed along with the seed and software environment.

[Fold stability](fold_stability.csv) · [Learning curves](robustness_learning_curves.png) · [Validation curves](robustness_validation_curves.png) · [Robustness comparisons](robustness_comparison.png)

## Distribution drift, external feeds, and controlled improvements

- Fold UP rates ranged from 44.00% to 65.52% while training rates remained in the narrower 53.37–55.77% range. Training-decile PSI identified persistent distribution drift in the US10Y level (2.97–5.12 in B), plus periods of strong drift in the gold/silver ratio, VIX, and technical trend ratios. PSI is a distribution-change diagnostic, not a p-value.
- Refitting B without its external group reduced pooled balanced accuracy by 2.64 pp (paired interval −7.08 to +2.78 pp). US10Y was the largest individual removal loss at 2.11 pp, with uncertainty crossing zero. This does not justify relying on that input without monitoring its availability.
- When at least one release was over three calendar days old, B lost accuracy (31.25% vs. 53.26% in fresher rows), but only 32 dates qualified. A supplies a negative control: its accuracy on the same stale-date group was 46.88%. A simulated three-session delay in all five market series left their feature values finite, but lowered B balanced accuracy by 1.07 pp (interval −3.51 to +1.79 pp). The US10Y outage simulation withheld its joined value for the final ten scored sessions per fold. Missing values propagated through lags: 85/875 rows would fail the finite-feature gate, leaving 90.29% coverage and 52.55% balanced accuracy on eligible rows. Native XGBoost's raw missing-value results are separate stress results, not a proposed live fallback.
- The limited promotion comparison was depth 3 or 300 rounds versus the original capacity, motivated by the large generalization gap. Selection used 522 mature initial-block outcomes; the last three initial dates were purged before the follow-on blocks. These already-used blocks served as a transfer check, not a fresh test. Neither proposed change was selected in either experiment. B depth 3 ranked below the baseline on the selection period and gained +3.46 pp on the later blocks; choosing it after that result would be favorable-period selection. No additional tuning rounds were run.

[Drift details](model_improvement/robustness/robustness_drift.csv) · [Outage counts](model_improvement/robustness/robustness_outages.csv) · [Paired perturbations](model_improvement/robustness/robustness_perturbations.csv) · [Controlled candidates](model_improvement/robustness/robustness_controlled.csv) · [Thread replay](model_improvement/robustness/robustness_threads.csv)

## Leakage and production consistency

| Check | Result |
| --- | --- |
| Target and timing | Rebuilt labels from original broker D1 closes and matched all 1,755 signs and actual three-session UTC endpoints before external eligibility filtering. All six train/evaluation boundaries were purged and all outcomes matured before 2026-01-01. |
| External availability | Rebuilt five series and checked 8,775 joined availability timestamps against decision closes; zero were after the close. US10Y uses ALFRED vintage timing; other feeds use conservative next-New-York-day availability, not independently verified publication logs. |
| Scaling and feature selection | LR scaling occurs in the estimator pipeline; screening and rankers use the associated training rows only. This audit reuses the fixed SRS schemas and does not reselect features on evaluation labels. The earlier study's choice among policies makes those blocks development data. |
| Calibration and stopping | Rechecked 1,293 saved inner evaluations, 565 early-stopping boundaries and 27 representative chronological calibration boundaries. The advanced OOF calibrators used matured past rows, not the block being scored. Retained XGBoost does not use a calibrator or early stopping. |
| Research and inference | Rebuilt both feature matrices and three truncated live-style latest rows per experiment. Model probabilities were identical on rebuilt vs. saved input matrices on all 875 scored dates per experiment. Production ties are UP at exactly 0.50 while research ties are DOWN; there were no exact ties in this replay. The production path checks gold freshness, not per-feed availability age. The legacy manifest identifies a different model, RF, trained into September 2026. The legacy artifact is not a verified copy of this research recipe. |
| Independent holdout | Historical reports and manifest metadata show legacy 2026 data access and evaluation reuse. That historical window is not independent. No independent snapshot or holdout results were opened or scored in this audit. |

The machine-readable [leakage audit](final_leakage_audit.json) distinguishes checks on this bounded replay from unresolved legacy or operational issues. Both data snapshots matched the preceding study's bounded prefix hashes. All 31 targeted point-in-time, feature-selection, and causality tests passed.

## Freeze and prospective evaluation

Record XGBoost 3.4.1, scikit-learn 1.9.1, CPU histogram training, two native threads, seed 42, 400 trees, depth 4, learning rate 0.03, row and column subsampling 0.80, minimum child weight 5, L2 penalty 1, and the exact [feature contracts](selected_features.json). Use unweighted expanding training, no recalibration, and the strict 0.50 research classifier rule. Do not promote the 0.65 confidence gate or alter existing risk settings. The preference for A as the primary candidate is based on lower external dependency, not a claimed statistical advantage; retain B as the fixed secondary candidate and retain the LR/RF SRS comparisons.

Register the first eligible broker session strictly after model/package registration and the latest independently documented prior access. Quarantine the next **252 broker sessions**, plus the three outcome-maturity sessions, outside the training and dashboard paths. Lock the start rule, artifact hashes, primary balanced-accuracy analysis, benchmark and block-inference protocol before any labels are opened. Score once; a subsequent redesign requires another prospective window. Before any production switch, resolve the tie-rule mismatch, verify B's external freshness behavior, and prove parity using a newly frozen development artifact. No deployment files or binaries were changed.

Reproduce from the repository root with the [robustness runner](scripts/model_robustness.py):

```powershell
$env:MPLCONFIGDIR = 'D:/FYP/outputs/hyperparameter_optimization/mpl_cache'
& .venv/Scripts/python.exe -m scripts.model_robustness --out outputs/model_robustness_replay
```
