# XAU Sense feature engineering and ablation

**No feature group met the evidence threshold for promotion.** A’s trend addition and B’s oscillator addition improved mean validation balanced accuracy against their matched same-model controls, then both lost ground on the later development block. B’s external addition showed the opposite pattern with Random Forest. All seven groups remain available for research, and the SRS feature set remains the default.

The experiment kept XAUUSD D1, the close-to-close direction target `1[Close(t+3) > Close(t)]`, the three required model families, and the corrected Part 2 inputs. A starts with 31 SRS technical columns. B starts with the same 31 plus 14 features from DXY, VIX, US10Y, S&P 500 and Silver. All derived external inputs use the same Part 2 point-in-time join and DGS10 release vintages. The separate 20-session volatility risk calculation and frozen serving path stayed in place. No 2026 holdout observations were loaded or scored. [Part 2 data report](DATA_QUALITY_REPORT.md) · [Feature dictionary](feature_dictionary.csv) · [Ablation metrics](feature_ablation_results.csv)

## Features investigated

| Addition | Candidates | Representation |
| --- | ---: | --- |
| Returns and momentum | 9 | Two-session percentage ROC and its one-session lag, cumulative log returns over 14/30/60 sessions, change between adjacent nonoverlapping three-session returns, signed close-to-close streak length, 10-transition sign persistence and 10-session direction balance. The SRS control already contains daily log and percentage returns, five lags and 3/5/10/20-session momentum. |
| Trend | 8 | The distance to EMA10 and EMA30, normalized changes in SMA20 and EMA20 over five sessions, SMA5/SMA20 crossover events, ADX14 and signed-direction components DI+ and DI−. Normalized MACD, signal and histogram remain in the SRS control. |
| Volatility | 8 | ATR5 relative to close, 10-session root mean square of log returns, 20-session Parkinson and Garman–Klass range volatility, Bollinger width, the 5-to-20-session volatility ratio, its five-session change, and the rank of 10-session volatility in its trailing 50 values. The SRS ATR14 and rolling log-return SDs remain in the control. |
| Candlesticks | 6 | Fractional close position and body size within the daily range, opening gap versus the prior close, fractional distance to trailing 20-session support and resistance, and signed close-breakout strength in ATR units. Support and resistance exclude the current session. The SRS control contains the body, wicks and range scaled by price. |
| Oscillators | 5 | Centered RSI5, fractional stochastic %K14 and its three-session %D, CCI20 scaled by 100, and 20-session Bollinger position. Williams %R is an affine transformation of the same stochastic %K and is documented as an equivalent representation. RSI14 remains in the SRS control. |
| Market regimes | 4 | Bullish/bearish trend ordering, trending/ranging state using fixed ADX cutoffs, current 20-session volatility compared with quantiles of its prior 30 values, and 14-session directional efficiency as a measure of momentum strength. Quantiles are recomputed using only the history before each signal. These inputs have no role in sizing or risk gating. |
| External transformations (B only) | 28 | For each series, a lagged aligned move, 20-session variability, 10-session momentum or relative return versus gold, 20-session correlation with gold and observation age. DXY and US10Y also get a 10-versus-30-session correlation difference. A 20-session gold/silver log-ratio distance complements the SRS gold/silver inputs. Treasury changes use basis points and VIX changes use index points. |

The 68 candidates are exported for research. A model received only its SRS columns plus one group. The largest fit used 73 inputs in B. Relative ratios, past changes and trailing ranks avoid introducing raw technical price levels. External lags use the series value that was actually available at each earlier gold close, with carry-forward days preserved. Formula references informed the implementation and supplied no additional predictor data. [Range-volatility formulas](https://www.math.kth.se/matstat/seminarier/reports/M-exjobb14/140616b.pdf#page=33) · [ADX and directional movement](https://chartschool.stockcharts.com/table-of-contents/technical-indicators-and-overlays/technical-indicators/average-directional-index-adx) · [Implementation](preprocess/feature_engineering.py)

## Matched development design

The first 11 eligible training rows lack a full 60-session return. A single finite-feature mask removed them from every feature configuration and both SRS controls. This left 1,744 of the 1,755 Part 2 dates. Fold positions were established using the original Part 2 geometry before filtering. Training counts became 866, 1,041 and 1,216. Every fold retained all 175 validation dates and 175 development-test dates. A/B labels, technical definitions and timestamps were equal on the shared dates. A refitted SRS control on the same trimmed dates isolates the effect of adding features from the effect of changing training rows.

Each of the 15 configurations used the same Logistic Regression, Random Forest and XGBoost parameters as Part 2. That produced 39 single-group comparisons against the corresponding experiment and model’s SRS control, plus six fitted controls. Each configuration was evaluated over three expanding folds. UTC label maturity, train-only scaling and purged chronological calibration were inherited from the corrected trainer. Classification used the fixed probability cutoff `p_up > 0.5`. No window, model parameter, regime cutoff or class threshold was searched after observing validation results. [Corrected trainer](models/train_experiments.py) · [Ablation runner](scripts/feature_ablation.py)

Candidate ranking used mean validation balanced accuracy, then validation log loss and model simplicity, with fewer predictors resolving any remaining ties. I measured paired uncertainty over 5,000 shared moving-block draws of 10 sessions within each validation fold. The CSV includes ordinary 95% intervals and a one-sided simultaneous 95% lower bound across the 39 comparisons. The bootstrap is conditional on the fitted predictions, accounts approximately for overlapping three-session outcomes, and has limited power with three folds. A group required a positive simultaneous lower bound and a positive paired gain on the forward development check to merit follow-up. Shared technical groups also required support in both A and B for the same model family.

The forward check fit the locked candidates on labels mature before 2025-05-01 and scored them from that date through 2025-12-26. The candidates were the validation leaders from A and B, their cross-experiment counterparts for shared technical groups, and B’s best external addition. Their paired controls used the same model family, fit cutoff and dates. This check comes after the three validation windows and the Part 2 baseline rerun’s test forecasts. It remains previously available development history and provides no independent holdout evidence.

## Validation results

The table shows the highest mean validation balanced accuracy within each group and experiment. Parentheses give the paired change against the SRS control for that model family, in percentage points.

| Addition | Experiment A leader | Experiment B leader |
| --- | --- | --- |
| Matched SRS control | XGBoost 50.36% | XGBoost 52.25% |
| Returns and momentum | XGBoost 50.42% (+0.06 pp) | XGBoost 51.54% (−0.71 pp) |
| Trend | **XGBoost 51.51% (+1.16 pp)** | XGBoost 52.11% (−0.15 pp) |
| Volatility | XGBoost 51.13% (+0.77 pp) | XGBoost 52.16% (−0.10 pp) |
| Candlesticks | Random Forest 49.47% (+0.91 pp) | XGBoost 50.57% (−1.68 pp) |
| Oscillators | XGBoost 50.52% (+0.16 pp) | **Random Forest 52.29% (+1.80 pp)** |
| Market regimes | XGBoost 50.88% (+0.52 pp) | XGBoost 51.46% (−0.79 pp) |
| External transformations | B only | Random Forest 50.08% (−0.41 pp) |

- **Comparison with Part 2.** The full-training SRS XGBoost scored 51.20% for A and 50.67% for B. With the common warm-up applied, the rerun SRS scores were 50.36% and 52.25%. This sensitivity to 11 training rows makes the matched refits the appropriate controls. B’s oscillator leader exceeded the highest matched SRS score by only **0.04 pp**. [Part 2 metrics](data_audit.csv) · [Matched results](feature_ablation_results.csv)
- **Largest paired gain.** B’s Logistic Regression gained 2.82 pp with external transformations, reaching 49.00%. Its unadjusted 95% interval for the gain was −2.24 to +6.55 pp. B’s regime and momentum additions also improved this weak Logistic Regression control without reaching 50% balanced accuracy. [Paired validation results](feature_ablation_results.csv)
- **Probability quality.** A’s trend-leading XGBoost increased log loss from 0.7731 to 0.7926. B’s leading oscillator Random Forest reduced log loss from 0.7229 to 0.7106. Every comparison’s paired 95% interval included zero, and every simultaneous lower bound was below zero. The leaderboard therefore describes candidate performance on these folds. [Loss and uncertainty](feature_ablation_results.csv)

## Forward development check

Each row scores the same 171 dates. The models fit on 1,570 dated examples from 2019-03-27 through 2025-04-25, with label outcomes mature before 2025-05-01. Only the locked candidates and their same-model controls were scored on this block.

| Experiment | Locked addition | SRS control | Addition | Paired change |
| --- | --- | ---: | ---: | ---: |
| A | XGBoost + trend | 52.56% | 49.42% | −3.13 pp |
| B | XGBoost + trend | 49.21% | 50.70% | +1.49 pp |
| A | Random Forest + oscillators | 56.59% | 53.37% | −3.22 pp |
| B | Random Forest + oscillators | 52.37% | 49.89% | −2.47 pp |
| B | Random Forest + external transformations | 52.37% | 59.48% | +7.12 pp |

B’s external Random Forest improved on the forward block but had already lost 0.41 pp on validation. The trend result changed sign between validation and the forward check in both experiments. Oscillators lowered forward balanced accuracy in both experiments under the locked Random Forest. These outcomes leave the apparent gains sensitive to the period and model family. [Forward development results](feature_ablation_results.csv)

## Reproduction and checks

The research pipeline is opt-in. `features --features-only` writes matched A/B candidate feature files under `outputs/feature_engineering`, while `features` also writes the requested dictionary and ablation CSV. The SRS production feature builder and Part 2 results remain usable. All training and candidate generation use the previously approved development prefix.

```powershell
$env:LOKY_MAX_CPU_COUNT = '4'
& .venv/Scripts/python.exe run_project.py features
& .venv/Scripts/python.exe -m pytest -q -p no:cacheprovider --basetemp outputs/feature_engineering/pytest_reproduction tests preprocess/test_gate1.py
```

The ablation CSV contains per-fold scores, fold-mean summaries, paired deltas, uncertainty and the locked forward check. Its development-test columns are descriptive. Validation controls selection. Fit times depend on machine load. The dictionary identifies each column’s group, availability in A/B, formula, lookback, units and status.

**123 automated tests passed.** The 11 new cases cover historical truncation at four cutoffs, mutations to later gold prices and external releases, incorrect availability rejection, shared A/B definitions, independent SRS and label columns, price-scale invariance, formula checks, warm-up matching and paired bootstrap arithmetic. Graphify’s `update .` command was attempted and its launcher still points to a missing Python 3.10 executable.

Implementation files are [feature_engineering.py](preprocess/feature_engineering.py), [feature_ablation.py](scripts/feature_ablation.py), [test_feature_causality.py](tests/test_feature_causality.py) and [run_project.py](run_project.py). The [README](README.md) exposes the new command.
