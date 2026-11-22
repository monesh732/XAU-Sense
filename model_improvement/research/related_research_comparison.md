# Related Research Comparison — D1 Gold Price Direction Prediction

Prepared for: Final Year Project — "AI-Based Gold Trading Decision-Support System with Risk-Aware Decision Making and MetaTrader 5 Integration"

Approved research objective: Predict whether XAUUSD (gold) closing price will be higher or lower after **three trading days** (D1 data), using machine learning. Binary classification target: y_t = 1 if Close(t+3) > Close(t), else 0.

This document reviews four studies, verifies publication details/methodology where possible, and states explicitly whether each is directly comparable to this project's three-day direction prediction.

---

## Research 1 — Dael, Fares (2026)

**Citation (verified from article page):**
Dael, F. (2026). "Gold Price Direction Prediction Using Machine Learning with Walk-Forward Validation." *Sakarya University Journal of Computer and Information Sciences (SAUCIS)*, 9(4), 1209–1219. DOI: 10.35377/saucis.1834952. Published September 1, 2026.

Source inspected: https://dergipark.org.tr/en/pub/saucis/article/1834952

**Verified publication details:** Journal article, SAUCIS vol 9 no 4, pp. 1209–1219, DOI confirmed on the article page.

**Reported results (from abstract):**
- Average accuracy approximately 69%.
- Balanced accuracy above 70%.
- Random Forest AUC of 0.786.
- Technical indicators: RSI, MACD, Bollinger Bands.
- Models evaluated: Logistic Regression, Random Forest, Support Vector Machines.
- Baseline: persistence-based baseline; all ML models reportedly outperform it.
- Validation: non-overlapping time-series observations + walk-forward (rolling) validation.
- Framing: explicitly critiques prior studies for "overly optimistic results due to temporal leakage and overlapping samples."

**Items extracted from abstract:**
| Item | Value |
|------|-------|
| Prediction horizon | Not stated in abstract (direction prediction; frame implies next-period / short-term) |
| Dataset period | Not stated in abstract |
| Target definition | Binary price direction (not stated whether 1-day or multi-day) |
| Validation | Walk-forward / rolling, non-overlapping observations |
| Baseline | Persistence-based |
| Metrics | Accuracy, balanced accuracy, AUC |

**Directly comparable to this project's three-day target?** **No — not clearly.**
- The horizon is not stated in the abstract; the phrasing ("direction prediction") is consistent with a one-day-ahead direction task, which is the convention in most of this literature (see Research 2 and 3). A three-day-ahead horizon is materially harder because the outcome window is longer and noisier.
- Even if comparable in spirit, the reported ~69% accuracy comes from a study that self-describes as correcting leakage — but without the full dataset period and horizon, the numbers cannot be transplanted as an expectation for this project.
- This project's D1 test periods (2023-11 to 2026-03) show an always-UP baseline of ~61.7% because gold was in a bull market; a 69% figure from an undisclosed period/horizon is not an applicable benchmark here.

---

## Research 2 — Pooja & Shakhzod Tulkinov (2026)

**Citation:** "Forecasting Gold Price Direction: Machine Learning versus Technical Indicators." Zenodo record 21208574.

Source inspected: https://zenodo.org/records/21208574

**Verified publication details:** Zenodo preprint/record; companion PDF (45-58.pdf) linked from the record.

**Reported findings (from description):**
- Random Forest accuracy: 59.47%.
- Gradient Boosting accuracy: 55.94%.
- XGBoost accuracy: 54.55%.
- Bollinger Bands baseline (technical-only): 57.53%.
- Daily XAU/USD direction prediction.
- Features: RSI, MACD, MACD Signal, Bollinger Bands, calendar features.
- Dataset period: July 2023 to March 2026.
- Validation: five-fold TimeSeriesSplit + independent test dataset.
- Conclusion: ensemble ML generally outperforms standalone technical indicators.

**Items extracted:**
| Item | Value |
|------|-------|
| Prediction horizon | Daily direction (one-day ahead) |
| Dataset period | July 2023 – March 2026 |
| Target definition | Daily XAU/USD direction (up/down close-to-close) |
| Validation | 5-fold TimeSeriesSplit + independent test set |
| Baseline | Technical-indicator rules (Bollinger Bands 57.53%) |
| Metrics | Classification accuracy |

**Directly comparable to this project's three-day target?** **No.**
- Horizon mismatch: one-day-ahead direction vs this project's three-trading-day-ahead direction. Direction predictability decays with horizon; a 59% one-day figure is not an applicable target for a 3-day task.
- The dataset period (Jul 2023–Mar 2026) overlaps this project's test windows, but the horizon difference dominates comparability.

---

## Research 3 — Kartikey Yadav (2026)

**Citation:** "Comparative Evaluation of Machine Learning Classifiers for Short-Term Gold Price Direction: Statistical and Economic Evidence." SSRN 6323238. DOI: 10.2139/ssrn.6323238.

Source inspected: https://doi.org/10.2139/ssrn.6323238

**Verified publication details:** SSRN working paper, DOI 10.2139/ssrn.6323238.

**Reported findings (from abstract):**
- Daily XAU/USD data spanning 2000 to 2025.
- **One-day-ahead** price movement, binary classification.
- Models: Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, SVM.
- Time-series out-of-sample evaluation.
- Some models report accuracy just above 50%.
- **Statistically, performance was NOT significantly different from random classification** (confidence intervals + McNemar's test vs naive benchmark).
- Economic back-test: model-based strategy underperforms buy-and-hold, negative risk-adjusted returns.
- Conclusion: limited exploitable predictability for short-term gold moves using only technical indicators; consistent with weak-form market efficiency.

**Items extracted:**
| Item | Value |
|------|-------|
| Prediction horizon | One-day ahead |
| Dataset period | 2000 – 2025 (daily XAU/USD) |
| Target definition | Next-day up/down movement |
| Validation | Time-series out-of-sample |
| Baseline | Naive / random classification |
| Metrics | Accuracy, McNemar's test, confidence intervals, economic back-test |

**Directly comparable to this project's three-day target?** **No.**
- Horizon mismatch: one-day-ahead vs three-trading-day-ahead.
- Most importantly, this study's central statistical finding — that short-term gold direction predictability is not significantly different from random — is a relevant caution for this project, but it applies to a one-day horizon. It does not establish whether a three-day horizon is predictable, and it must not be used to claim this project's models "should" or "should not" beat a baseline.

---

## Research 4 — Foroutan & Lahmiri (2024)

**Citation:** "Deep learning systems for forecasting the prices of crude oil and precious metals." DOI: 10.1186/s40854-024-00637-z.

Source inspected: https://doi.org/10.1186/s40854-024-00637-z

**Verified publication details:** Journal article, DOI confirmed.

**Reported findings (from abstract):**
- Daily price forecasting of WTI, Brent, gold, silver.
- 16 deep-learning + traditional ML models (LSTM, BiLSTM, GRU, BiGRU, TCN variants, Random Forest, LightGBM, SVR, k-NN).
- **BiGRU achieved the best gold price regression result** (MAE 15.188, 30-day input sequence).
- LightGBM strongest among traditional ML models.
- Evaluation criteria: MAE, MAPE, RMSE (regression error metrics).
- Sliding-window input sequences.

**Items extracted:**
| Item | Value |
|------|-------|
| Prediction task | Price-level **regression**, not direction classification |
| Horizon | Multi-step input sequences (30-day) |
| Metrics | MAE, MAPE, RMSE |
| Gold result | BiGRU MAE 15.188 |

**Directly comparable to this project's three-day target?** **No — explicitly not comparable.**
- This is a **regression** task (price level) evaluated with MAE/RMSE. This project is **classification** (direction) evaluated with accuracy, F1, ROC-AUC, MCC.
- Per the project's research-integrity rules, regression MAE/RMSE must not be compared against classification accuracy.
- LightGBM's strong traditional-ML result is noted as context only; it does not provide a classification benchmark for the 3-day horizon.

---

## Summary of Comparability

| Study | Horizon | Task | Metrics | Comparable to 3-day direction? |
|-------|---------|------|---------|-------------------------------|
| Dael (2026) | Not stated (likely 1-day) | Classification | Acc, BalAcc, AUC | No (horizon/period unstated) |
| Pooja & Tulkinov (2026) | 1-day ahead | Classification | Accuracy | No (horizon mismatch) |
| Yadav (2026) | 1-day ahead | Classification | Accuracy, McNemar | No (horizon mismatch) |
| Foroutan & Lahmiri (2024) | Regression seq. | Regression | MAE/RMSE | No (task/metric mismatch) |

**Conclusion:** None of the four reviewed studies evaluates the same prediction target (three-trading-day-ahead XAUUSD direction) as this project. Their reported accuracies (54%–69%) and AUCs cannot be used as expected performance benchmarks, and no study may be treated as "the best" merely because it reports the highest number. Research 3's caution — that short-term gold direction predictability may not exceed random — is the most relevant finding: it supports treating any reported improvement with statistical testing (McNemar, block bootstrap, Holm correction) rather than claiming superiority on average accuracy alone.
