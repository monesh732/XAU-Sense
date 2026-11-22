# Baseline Discrepancy Analysis — 55% vs 61.7% Always-UP

**Project:** AI-Based Gold Trading Decision-Support System (D1 Three-Day-Ahead Direction Prediction)
**Audit date:** 2026-11-20
**Status:** Verified against actual data and result artifacts. No files modified.

---

## 1. The Two Figures in Question

| Figure | Value | Source | Description |
|--------|-------|--------|-------------|
| Full-dataset UP-label rate | ~55.0% | `out/features_experiment_A.csv`, `outputs/experiment_A/results/experiment_A_config.json` | Up-rate across all 1,946 labelled samples (2019-03-12 to 2026-09-23) |
| Always-UP baseline accuracy | ~61.7% | `outputs/results/aggregate_results_A.csv`, `outputs/results/experiment_comparison.csv` | Always-UP accuracy on the pooled out-of-sample test set (600 observations across 3 folds) |

The discrepancy is **6.6 percentage points** (61.7% - 55.0%). This analysis investigates why.

---

## 2. Label Distribution in the Complete Dataset

**Verified from `out/features_experiment_A.csv`:**

- Total labelled samples: 1,946
- UP (y=1): 1,071 (55.04%)
- DOWN (y=0): 875 (44.96%)
- Date range: 2026-03-10 (data ends 2026-09-28 but labels only to 2026-09-23 due to horizon)
- Config `up_rate`: 0.5503597122302158

**Label distribution by year:**

| Year | N | UP-rate |
|------|---|---------|
| 2019 | 209 | 62.7% |
| 2020 | 259 | 59.5% |
| 2021 | 258 | 50.0% |
| 2022 | 258 | 49.6% |
| 2023 | 257 | 47.9% |
| 2024 | 259 | 58.3% |
| 2025 | 258 | 62.8% |
| 2026 | 188 | 49.5% |

The full-sample up-rate of 55.0% reflects a mix of bull (2019-2020, 2024-2025) and bear/sideways (2021-2023, 2026) periods.

---

## 3. Label Distribution in Each Chronological Split

**Walk-forward configuration:** init_train=1,000, val=200, test=200, gap=3, 3 folds.

| Fold | Train period | Train up-rate | Val period | Val up-rate | Test period | Test up-rate |
|------|-------------|---------------|------------|-------------|-------------|--------------|
| 0 | 2019-03-12 -> 2023-01-24 | 55.5% | 2023-01-30 -> 2023-11-06 | 42.5% | 2023-11-10 -> 2024-08-20 | 61.0% |
| 1 | 2019-03-12 -> 2023-11-01 | 53.4% | 2023-11-07 -> 2024-08-15 | 61.0% | 2024-08-21 -> 2025-05-30 | 61.0% |
| 2 | 2019-03-12 -> 2024-08-12 | 54.3% | 2024-08-16 -> 2025-05-27 | 60.0% | 2025-06-02 -> 2026-03-10 | 63.0% |

---

## 4. Label Distribution in Every Walk-Forward Fold (Test Only)

| Fold | Test N | UP count | DOWN count | Test up-rate | Always-UP accuracy |
|------|--------|----------|------------|--------------|-------------------|
| 0 | 200 | 122 | 78 | 61.0% | 61.0% |
| 1 | 200 | 122 | 78 | 61.0% | 61.0% |
| 2 | 200 | 126 | 74 | 63.0% | 63.0% |

**Pooled test (all 3 folds):**
- Total test observations: 600
- UP count: 370
- DOWN count: 230
- **Pooled test up-rate: 61.67%**
- **Always-UP accuracy on pooled test: 61.67%**

This matches the `majority_accuracy` = 0.6167 in `aggregate_results_A.csv` and `always_up_accuracy` = 0.6166666666666667 in `experiment_comparison.csv`.

---

## 5. Whether the Baseline Was Calculated on the Same Test Observations as the Models

**YES.** Verified:

- All 3 folds' test sets are identical for all models (LogReg, RF, XGB) in both experiments.
- Test fold dates: Fold 0 (2023-11-10 -> 2024-08-20), Fold 1 (2024-08-21 -> 2025-05-30), Fold 2 (2025-06-02 -> 2026-03-10).
- The `majority_accuracy` / `always_up_accuracy` in every result row is computed on exactly those same test observations.
- No test observation is counted twice across folds (600 unique indices, confirmed by set intersection check).
- Results were **not** pooled or duplicated — each fold's 200 test observations appear exactly once.

**Baseline calculation method:** `compute_baseline_metrics()` (models/evaluate.py:205-216) and `evaluate_fold()` (models/evaluate_framework.py:593-596) compute `majority_class = int(y_test.mean() >= 0.5)` on the test period only, then `accuracy_score(y_test, np.full_like(y_test, majority_class))`. Since all test folds have up-rate > 50%, majority class = 1 (UP), and accuracy = test up-rate.

---

## 6. Experiment A vs B Observation Counts

| Experiment | Total rows | Labelled rows | UP-rate | Date range | External series |
|------------|-----------|---------------|---------|------------|-----------------|
| A | 1,949 | 1,946 | 55.04% | 2019-03-12 -> 2026-09-23 | None (technical only) |
| B | 1,949 | 1,946 | 55.04% | 2019-03-12 -> 2026-09-23 | 4 of 5 (us10y missing) |

**Experiment A and B have identical observation counts and identical labels.** The only difference is the feature set (B adds external indicators). Both use the same walk-forward splits and the same 600 test observations.

**us10y gap:** `ext/us10y.csv` does not exist. Experiment B config lists `us10y_level`, `us10y_chg1`, `us10y_chg5` as features, but those columns are absent from `out/features_experiment_B.csv` (verified: no columns contain "us10y"). Experiment B effectively uses 4 external series, not 5.

---

## 7. Root Cause of the Discrepancy

The discrepancy is **not a bug** and **not** due to pooling, duplication, or different evaluation folds. It is explained entirely by **different class distributions between the full sample and the test period**:

1. **Full sample (2019-2026):** Up-rate = 55.04%. Includes bear/sideways years (2021: 50.0%, 2022: 49.6%, 2023: 47.9%, 2026: 49.5%).

2. **Test period (2023-11 to 2026-03):** Up-rate = 61.67%. Falls almost entirely inside the 2024-2025 gold bull market (2024: 58.3%, 2025: 62.8%).

The always-UP baseline of ~61.7% is **correct for the actual test period**. It is not a different evaluation fold, not pooled incorrectly, and not duplicated. The 55% figure describes the full sample, which includes earlier years with lower up-rates.

**Key insight:** The walk-forward test windows are not a random sample of the full dataset — they are the most recent 18 months (Nov 2023 - Mar 2026), which coincided with a strong gold bull market. This makes the always-UP baseline unusually high (61-63%) compared to the full-sample rate (55%).

---

## 8. Is This a Problem?

**For baseline reporting:** Yes, if reports imply that 61.7% is the full-dataset up-rate. `generate_report.py:30` states "Up-rate (majority class): ~61.7% (Always-UP baseline accuracy)" which conflates the two. The full-dataset up-rate is 55.04%; the test-period always-up baseline is 61.67%.

**For model evaluation:** No. Baselines must be computed per test period (as the framework does). The fact that the test period is a bull market is a property of the chronological split, not a calculation error. Models must beat 61-63% in the test period to be useful — and none do.

**For the research question:** The low model performance (all accuracies < 55.3%, all balanced accuracies ~0.50-0.54) is real and is not explained by the baseline discrepancy. The baseline discrepancy is a reporting clarity issue, not a performance issue.

---

## 9. Conclusion

| Question | Answer |
|----------|--------|
| Is 55.04% correct for the full dataset? | **Yes** — verified from data (1,071 UP / 1,946 labelled) |
| Is 61.67% correct for the pooled test set? | **Yes** — verified from data (370 UP / 600 test observations) |
| Are they on the same observations? | **No** — full dataset = all 1,946 labelled; test set = 600 observations from 3 folds |
| Was the baseline calculated on the same test observations as models? | **Yes** — identical test folds for all models |
| Were results pooled or duplicated? | **No** — 600 unique test observations, each counted once |
| Do Experiment A and B have different observation counts? | **No** — both 1,946 labelled, identical labels |
| Is the discrepancy a bug? | **No** — different market regimes (full sample vs bull-market test period) |
| Does it explain low model performance? | **No** — models fail to beat the 61.7% baseline regardless |

**Recommended fix:** Update all reports to clearly distinguish:
- Full-dataset UP-label rate: **55.04%**
- Test-period always-UP baseline: **61.67%** (varies 61-63% by fold)
