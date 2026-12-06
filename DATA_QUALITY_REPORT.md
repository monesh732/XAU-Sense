# XAU Sense data quality and leakage audit

The corrected pipeline retained **1,755 eligible XAUUSD sessions** in each experiment, on exactly the same dates and folds as Part 1. It now uses UTC broker rollover and label-maturity timestamps, derives labels on the original gold session sequence, and selects external observations by availability. The ALFRED archive exposed two DGS10 revisions and changed which Treasury observation was selected on 430 D1 sessions. Both experiments were trained only on the development prefix ending before **2026-01-01 UTC**. [Part 1 audit](MODEL_ACCURACY_AUDIT.md) · [Audit measurements](data_audit.csv) · [Leakage evidence](leakage_audit.json)

## Data quality before and after

| Check | Part 1 / legacy data | Corrected development data |
| --- | ---: | ---: |
| Raw H1 rows read | 41,323 | 41,323 |
| H1 missing cells / duplicate timestamps / invalid OHLC / infinite numeric values | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| H1 coverage, broker time | 2019-01-02 06:00 to 2025-12-31 23:00 | Same |
| D1 sessions | 1,807 | 1,807 |
| D1 missing weekdays / sessions with fewer than 12 H1 bars | 19 / 0 | 19 / 0 |
| Eligible A / B feature rows | 1,755 / 1,755 | 1,755 / 1,755 |
| A / B predictor columns | 31 / 45 | 31 / 45 |
| Missing or infinite predictor values on eligible rows | 0 | 0 |
| Direction distribution | 975 UP / 780 DOWN | 975 UP / 780 DOWN |
| Signals with unknown outcomes at the end of the snapshot | 3 | 3, with both `y` and `label_end_utc` empty |

Coverage begins 2019-01-02 at 22:00 UTC and ends 2025-12-31 at 22:00 UTC at the D1 level. Indicative rows start 2019-03-12 after warm-up, and the last eligible signal is 2025-12-26. The 19 missing weekdays remain gaps. All 41,323 H1 records carry zero real volume, so the activity feature still uses broker tick volume. The audit flagged five daily moves of at least 4% absolute magnitude and retained all five. The largest gain was +4.70% on 2020-03-24 and the largest decline was −5.67% on 2020-08-11. There were no H1 removals on this development prefix. The loader now rejects impossible OHLC and nonfinite prices, drops exact duplicate rows, and stops on conflicting valid bars at the same timestamp. [Preprocessing](preprocess/preprocess.py) · [Measured quality checks](data_audit.csv)

The broker export is in server time, New York plus seven hours. The configured D1 rollover is 17:00 New York, which maps to 21:00 UTC in daylight time and 22:00 UTC in standard time. The preprocessor keeps `last_h1_close_utc` separately, and uses the actual configured daily rollover for features and label maturity. The two timestamps differ on 183 sessions. H1 OHLC and calendar dates are unchanged. The source does not provide a separate D1 close-time ledger for session exceptions. A last H1 timestamp establishes when the final available hourly bar ended, while the scheduled rollover remains the conservative information cutoff. [Broker data convention](docs/DATA_SOURCE_SPECIFICATION.md) · [Data preparation code](preprocess/preprocess.py)

## External series availability and revisions

The join uses `available_at <= close_utc` and retains observation dates and availability provenance. An explicit offset-bearing release time can support same-day use. The four date-only market files instead make a session observation eligible from the following New York midnight. This preserves the previously selected observation on every development row for those four series. Their source files contain no as-published timestamps or revision history. DGS10 uses an archived real-time release history. A vintage dated on a given day becomes usable at the following New York midnight when the exact time is unavailable. The backward join carries the prior known observation across gaps. Older-date corrections cannot displace a newer observation that was already available. [Availability implementation](preprocess/point_in_time.py) · [ALFRED download formats](https://alfred.stlouisfed.org/help/downloaddata)

| Series | Corrected event count | Observation date range | Unmatched D1 rows | Changed observation date vs. legacy |
| --- | ---: | --- | ---: | ---: |
| DXY | 1,762 | 2019-01-02 to 2025-12-31 | 1 | 0 |
| VIX | 1,760 | 2019-01-02 to 2025-12-31 | 1 | 0 |
| US10Y | 1,751 events for 1,749 dates | 2019-01-02 to 2025-12-30 | 2 | 430 |
| S&P 500 | 1,760 | 2019-01-02 to 2025-12-31 | 1 | 0 |
| Silver | 1,762 | 2019-01-02 to 2025-12-31 | 1 | 0 |

The latest DGS10 vintage in the collected development archive is 2025-12-31. The April 1, 2022 observation changed from 2.38% (April 4 vintage) to 2.39% (April 6 vintage). The May 18, 2022 observation changed from 2.88% (May 19 vintage) to 2.89% (May 20 vintage). The original date-only FRED files remain intact. The corrected pipeline uses the separate ALFRED archive and rejects an undated US10Y vintage. The Federal Reserve also documents historical Treasury-rate corrections. ALFRED's real-time period identifies when a value could be known, which a latest-value export cannot reconstruct by itself. [Development vintage archive](ext/us10y_vintages.csv) · [ALFRED DGS10](https://alfred.stlouisfed.org/series/downloaddata?seid=DGS10) · [FRED real-time periods](https://fred.stlouisfed.org/docs/api/fred/realtime_period.html) · [H.15 notices](https://www.federalreserve.gov/feeds/h15.html)

The legacy join selected a DGS10 observation on **45 sessions before its first recorded ALFRED vintage day**. On 430 sessions the legacy selection preceded the new conservative availability boundary. Among legacy selections with a version available by that boundary, two stored rate values differed from the version available at the old prediction time. In the 1,755 eligible B rows the correction changed 386 US10Y levels, 683 one-session changes and 477 five-session changes. The other 42 predictors and all target values matched the old cache within the audit tolerance. [Measured differences](data_audit.csv) · [Revision and boundary evidence](leakage_audit.json)

With the provenance-aware rule, DGS10 observations older than five calendar days at the gold close increased from 56 to 131, and the maximum age increased from 5.92 to 7.92 days. These are auditable stale observations carried forward from known releases. The audit found zero aligned values with an assigned availability time later than their prediction cutoff. More precise intraday vintage timestamps could reduce the conservative lag where source evidence supports it.

## Target and evaluation controls

- The target is `1` when `Close(t+3) > Close(t)` and `0` otherwise, including ties. The preprocessor shifts the original, sorted XAUUSD D1 sequence by three rows and records that session’s true UTC outcome timestamp before the external join or finite-feature eligibility check. Late or missing releases can affect which signal rows are eligible without moving their label endpoints. The final three rows remain available as unlabelled features.
- The bounded reader stops at the date prefix before loading the first excluded row’s market payload. The main trainer allowlists model columns and checks that A and B share the exact same eligible dates, labels, UTC times and technical inputs. Future close, future return and maturity metadata stay outside the predictor matrix.
- The walk-forward periods keep Part 1’s geometry. Training labels must mature strictly before the first validation close, validation labels before the first development test close, and development test labels before the development cutoff. The same timestamp check applies to the inner expanding calibration fits and any development refit. The run recorded all 18 experiment/fold/partition boundary checks in the JSON.
- Logistic Regression scales within each fitted training pipeline. LR and RF use three purged inner calibration folds. XGBoost uses its native probabilities. No imputation, feature selection or new hyperparameter search was required for these complete rows. Tests check the fitted scaler means against the actual inner training subsets.
- The independent evaluation entry point requires two explicitly supplied snapshots, preselected development models, and a finite outcome cutoff. It verifies training maturity and matched evaluation dates before scoring. The existing 2026 result set is historical evidence. Part 1 explains why a new sealed window is needed for independent confirmation. [Feature builder](preprocess/preprocess.py) · [Trainer](models/train_experiments.py) · [Evaluation entry point](scripts/fresh_holdout.py)

## Corrected model results

I reran all three required models with the same base parameters as Part 1 and retained all three matching folds per experiment. Part 1’s chronological-calibration variant is the cleanest comparison for the data change. Validation and development-test metrics below are unweighted fold means. SD is sample standard deviation, and the deltas are percentage points.

| Exp. | Model | Train acc. | Val. acc. | Val. bal. acc. ± SD | Val. ROC-AUC | Val. log loss | Dev test bal. acc. | Δ vs. Part 1 shipped | Δ vs. Part 1 temporal |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | Logistic Regression | 56.88% | 49.90% | 49.15% ± 2.92 pp | 0.4684 | 0.7201 | 50.69% | −0.53 pp | 0.00 pp |
| A | Random Forest | 64.59% | 47.24% | 46.80% ± 5.73 pp | 0.4960 | 0.7168 | 50.77% | −3.47 pp | 0.00 pp |
| A | XGBoost | 97.00% | 50.29% | 51.20% ± 4.91 pp | 0.5268 | 0.7753 | 50.08% | 0.00 pp | 0.00 pp |
| B | Logistic Regression | 57.38% | 48.76% | 48.38% ± 4.60 pp | 0.4375 | 0.7208 | 47.98% | +2.17 pp | +0.90 pp |
| B | Random Forest | 67.86% | 47.24% | 49.32% ± 3.09 pp | 0.4913 | 0.7213 | 50.18% | −0.68 pp | −0.80 pp |
| B | XGBoost | 98.83% | 48.76% | 50.67% ± 0.92 pp | 0.5209 | 0.8008 | 49.19% | −1.32 pp | −1.32 pp |

XGBoost still ranked first within each experiment, and B trailed A by 0.53 percentage points on the primary metric. All A models reproduced Part 1’s temporal-calibration metrics on the matched dates. B’s XGBoost validation balanced accuracy fell from 51.99% to 50.67% after the alignment correction. The same-date historical-probability rule retained validation log loss of 0.6969, lower than all corrected models. The gap between XGBoost’s training accuracy and forward results remains substantial. [Part 1 metrics](baseline_metrics.csv) · [Corrected metrics and deltas](data_audit.csv)

## Verification and reproduction

The complete automated suite passed **112 tests** with bounded development inputs and synthetic fixtures. The API holdout-route test uses an invented local CSV solely to exercise serialization. Leakage tests cover DST rollover, delayed and exact-time releases, revisions, unknown labels, missing-session alignment, maturity at exact boundaries, feature allowlisting and fold-local scaling. The audit also perturbed future gold bars and external release values at three real development dates and compared every earlier feature cell. The 15 truncation samples per experiment passed. [Leakage tests](tests/test_point_in_time.py) · [Machine-readable evidence](leakage_audit.json)

```powershell
& .venv/Scripts/python.exe run_project.py preprocess
& .venv/Scripts/python.exe -m models.train_experiments --no-refit
& .venv/Scripts/python.exe -m scripts.audit_data_quality
& .venv/Scripts/python.exe -m pytest -q -p no:cacheprovider --basetemp outputs/development/pytest_part2_rerun tests preprocess/test_gate1.py
```

The rerun writes feature and fold outputs under the ignored `outputs/development` directory. It leaves the original raw files, Part 1 metrics, and frozen v1 artifacts in place. The archive collector writes only to a newly named path. [Archive collector](scripts/collect_us10y_vintages.py) · [Audit runner](scripts/audit_data_quality.py)

| Files | Change |
| --- | --- |
| `preprocess/preprocess.py`, `preprocess/point_in_time.py`, `preprocess/__init__.py` | Validated H1 ingestion, broker closes, external point-in-time alignment, original-sequence labels and matched A/B construction. |
| `models/train_experiments.py`, `scripts/fresh_holdout.py`, `run_project.py`, `config/config.yaml`, `README.md` | Bounded development entry points, label maturity, chronological calibration and separate evaluation inputs. |
| `inference/predictor.py`, `inference/schemas.py` | Shared alignment and scheduled close logic, with the UTC data close in the response. |
| `ext/us10y_vintages.csv`, `scripts/collect_us10y_vintages.py`, `scripts/audit_data_quality.py` | Development-only release archive, reproducible collection, audit evidence generation. |
| `tests/test_point_in_time.py`, `tests/conftest.py`, `preprocess/test_gate1.py`, `tests/test_api.py`, `tests/test_inference.py` | Leakage regression tests and development-safe fixtures. |

Remaining evidence gaps are verified per-session broker exceptions, original publication times and historical corrections for the four market series, and a newly sealed evaluation window. This correction covers the canonical preprocessing, training and evaluation commands. Older one-off research and strategy scripts remain archival and need the same boundary contract before reuse for further model selection. `graphify update .` was attempted. The installed launcher points to a missing Python 3.10 executable, so the repository graph could not be refreshed.
