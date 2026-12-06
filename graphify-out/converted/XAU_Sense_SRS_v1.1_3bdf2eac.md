<!-- converted from XAU_Sense_SRS_v1.1.docx -->




SOFTWARE REQUIREMENTS
SPECIFICATION

XAU Sense
AI-Based Gold Trading Decision-Support System



Document version: 1.1 – Implementation and interface revision
Prepared by: Monesh Kumar (2312119)  |  Mahaindar Kumar (2312118)
Supervisor: Mr. Ayan Ali
Institution: SZABIST University Hyderabad
Department: Department of Computer Science
Document date: 29 November 2026


FYP research prototype  •  XAUUSD Daily (D1)  •  Demo-account deployment only

# Table of Contents
Revision History	3
1. Introduction	3
1.1 Purpose	3
1.2 Document Conventions	3
1.3 Intended Audience and Reading Suggestions	3
1.4 Product Scope	3
1.5 References	4
2. Overall Description	4
2.1 Product Perspective	4
2.2 Product Functions	4
2.3 User Classes and Characteristics	5
2.4 Operating Environment	5
2.5 Design and Implementation Constraints	5
2.6 User Documentation	6
2.7 Assumptions and Dependencies	6
3. External Interface Requirements	6
3.1 User Interfaces	6
3.2 Hardware Interfaces	7
3.3 Software Interfaces	7
3.4 Communications Interfaces	7
4. System Features	7
4.1 Market Data Acquisition and Source Verification	7
4.2 Data Cleaning, Alignment and Leakage Prevention	8
4.3 Technical Feature Generation and Feature Experiments	9
4.4 Three-Day Direction Prediction and Model Selection	9
4.5 Volatility Risk Estimation	10
4.6 Risk-Aware Trading Decision Engine	10
4.7 Walk-Forward Backtesting and Strategy Evaluation	11
4.8 Dashboard, Explanations and Experiment Reporting	12
4.9 Frozen Inference and MT5 Demo Integration	12
5. Other Nonfunctional Requirements	13
5.1 Performance Requirements	13
5.2 Safety Requirements	13
5.3 Security Requirements	14
5.4 Software Quality Attributes	14
5.5 Business Rules	14
6. Other Requirements	15
Appendix A: Glossary	17
Appendix B: Analysis Models	18
Appendix C: To Be Determined List	21
Appendix D: Implementation Contracts and Traceability	22
Page references are generated from the finalized document layout. The detailed feature subheadings follow the original SRS template.

# Revision History
| Version | Date | Author(s) | Reason for change |
| --- | --- | --- | --- |
| 1.0 | 21-Nov-2026 | Monesh Kumar; Mahaindar Kumar | Initial SRS based on the approved FYP proposal and provided Karl E. Wiegers SRS template; academic project name updated to XAU Sense. |
| 1.1 | 29 Nov 2026 | Monesh Kumar; Mahaindar Kumar | Codebase audit reconciled. Added delivery, operational and interface contracts, holdout evidence and demo validation gaps. |

Document status: Requirements baseline for supervisor review. Items explicitly marked “Proposed — Requires Validation” or identified in Appendix C must be resolved before the applicable implementation gate.
# 1. Introduction
## 1.1 Purpose
This Software Requirements Specification (SRS) defines the functional behavior, external interfaces, operating constraints, measurable quality expectations and validation boundaries of XAU Sense, version 1.1. XAU Sense is a student-scale AI-based gold trading decision-support prototype intended to analyze XAUUSD on the Daily (D1) timeframe. It predicts the direction of the XAUUSD close three trading days ahead, evaluates a separate volatility risk state and produces transparent Buy, Sell or Hold recommendations. The SRS covers the research pipeline, comparative backtesting, experimental dashboard, frozen Python inference workflow and controlled MetaTrader 5 (MT5) demo integration.
This specification does not cover production financial advisory services, guaranteed profits, intraday or high-frequency trading, complex multi-asset optimization, or unsupervised real-money execution. The title XAU Sense is a naming update; it does not change the methodology, technical scope or research objectives in the source proposal.
## 1.2 Document Conventions
“The system shall” identifies a mandatory and verifiable requirement. Each functional requirement has a unique FR-### identifier; quality and safety requirements use NFR-### and SR-###, respectively. High, Medium and Low priorities indicate relative delivery criticality; the requirement text takes precedence over priority labels. “Confirmed” means directly specified in the proposal, “Derived” is a necessary operational consequence, and “Proposed — Requires Validation” identifies a reasonable but unapproved design or target. The phrase “test block” means a chronologically later, unseen evaluation period; “demo” means an MT5 account explicitly identified as non-live.
## 1.3 Intended Audience and Reading Suggestions
The intended readers are the FYP supervisor and academic evaluators, the student development team, software testers, and students or researchers who will operate the dashboard. Reviewers should read Sections 1-2 for the purpose and boundaries, Sections 3-4 for interface and testable functional behavior, Section 5 for nonfunctional controls, Section 6 for research and data rules, and Appendices A-C for terminology, analysis models and pending decisions. Developers and testers can trace the named features to FR identifiers and the use-case catalog in Appendix B.
## 1.4 Product Scope
XAU Sense investigates whether machine-learning models can classify XAUUSD three-trading-day direction and whether market-context features and a separate volatility-aware decision layer improve out-of-sample trading robustness. The primary target is y(t) = 1 when Close(t+3) > Close(t), otherwise 0; this is directional classification, not a promised price forecast. Experiment A uses XAUUSD-derived technical features. Experiment B augments the same technical feature group with DXY, VIX, the US 10-Year Treasury yield, the S&P 500 and Silver. Logistic Regression, Random Forest and XGBoost are compared under time-ordered validation. A rule-based engine maps a probability and a risk state to Buy, Sell or Hold under exposure and per-trade budget constraints. Prediction-only and risk-aware strategies are evaluated on the same unseen walk-forward periods with documented transaction costs and slippage.
After model and strategy parameters are frozen, a lightweight dashboard will communicate results and a Python-to-MQL5 workflow will demonstrate the validated decisions on an MT5 demo account. The system is educational and analytical; it does not provide regulated investment advice or guarantee favorable financial results.
## 1.5 References
| Ref. | Source | Role |
| --- | --- | --- |
| R1 | AI-Based Gold Trading Decision-Support System with Risk-Aware Decision Making and MetaTrader 5 Integration, Final Year Project Proposal, SZABIST University Hyderabad, 11-Sep-2026. | Primary source for project scope, methods, technologies, evaluation protocol and milestones. |
| R2 | Karl E. Wiegers, Software Requirements Specification template, © 1999; supplied as “srs_template (3).doc”. | Authoritative document organization and feature subsection format. |
| R3 | Cohen and Aiche, “Forecasting gold price using machine learning methodologies,” Chaos, Solitons & Fractals, 2023, doi:10.1016/j.chaos.2023.114079. | Background motivation for gold and exogenous market features; cited in R1. |
| R4 | Dakalbab et al., “Artificial intelligence techniques in financial trading: A systematic literature review,” Journal of King Saud University - Computer and Information Sciences, 2024, doi:10.1016/j.jksuci.2024.102015. | Background on prediction versus full automation; cited in R1. |
| R5 | Song et al., “Gold Futures Volatility Forecasting Based on HAR-QR and Machine Learning Model,” 2025, doi:10.3233/FAIA250131. | Research motivation for a separate volatility component; cited in R1. |
| R6 | Černevičienė and Kabašinskas, “Explainable AI in finance,” systematic review (bibliographic details in R1). | Rationale for explainability; cited in R1. |

# 2. Overall Description
## 2.1 Product Perspective
XAU Sense is a new, self-contained research prototype rather than a replacement for a broker platform. It sits between market-data sources and human research users. It consumes historical XAUUSD D1 data and selected external indicators, produces leakage-safe model inputs, performs reproducible model comparison, calculates realized-volatility risk states and offers historical and post-close research signals. A demo-only integration boundary connects a frozen Python inference component to MQL5/MT5 after all research experiments have been completed.
A central design principle is separation of data preparation, prediction, risk assessment, rule-based decisions, evaluation, presentation and demo deployment. This permits component-level tests and controlled ablation experiments. See Figure B-1 for the source-to-signal architecture.
## 2.2 Product Functions
- Acquire and record historical XAUUSD D1 and the defined five external market indicators, with source and timestamp metadata.
- Normalize timestamps to UTC, align data by actual availability and validate that no later information leaks into a prior signal.
- Generate returns, lagged returns, moving averages, momentum, RSI, MACD, ATR and rolling-volatility features.
- Build Experiment A (technical only) and Experiment B (technical plus the fixed five-indicator group).
- Train/validate Logistic Regression, Random Forest and XGBoost classifiers for the fixed three-day-up label.
- Estimate 20-day historical realized volatility and assign LOW, MEDIUM or HIGH risk states using preselected percentile thresholds.
- Apply confidence, risk-state, exposure and risk-budget constraints to output Buy, Sell or Hold with reasons.
- Compare prediction-only versus risk-aware strategies with expanding-window walk-forward backtests and cost-adjusted performance measures.
- Present signals, risk indicators, explanations and evaluation results in a research dashboard; demo the frozen system through MT5/MQL5.
## 2.3 User Classes and Characteristics
| User class | Characteristics / main use | Access expectations |
| --- | --- | --- |
| Research operator (primary) | FYP team member or trained user who collects data, runs experiments, reviews metrics and freezes approved configurations. | Controls research workflows and performs demo connection checks. |
| Research viewer (primary) | Supervisor, assessor, student or analyst who examines the dashboard, model comparisons and risk explanations. | Reads analyses, reported assumptions and simulated signals; no live-trading permission. |
| Demo operator (limited) | Technical team member who validates a frozen model through the MQL5/MT5 demonstration interface. | Controls only the explicitly selected demo account and can stop testing. |

These are conceptual usage classes, not a requirement to implement multi-user accounts or a role-based authentication module. Whether a shared dashboard needs login is Proposed — Requires Validation, not an established FYP feature.
## 2.4 Operating Environment
The research system shall run with Python 3.x on a student laptop/PC; the proposal estimates 8-16 GB RAM as a practical baseline and treats a GPU as optional. Data science and training use pandas, NumPy, scikit-learn and XGBoost, with SHAP or feature importance for explanations, Jupyter/VS Code for development, and Matplotlib/Plotly plus Streamlit for presentation; the primary customer-facing dashboard is React 19 + TypeScript + Tailwind served via Vite on :5173, consuming a FastAPI backend on :8000. Files may be stored as CSV/Parquet; SQLite/PostgreSQL are optional only if structured storage is justified. The final deployment demonstration requires a compatible MT5 desktop terminal, broker demo feed, and MQL5 bridge. OS version, broker details and package versions are to be fixed during implementation and recorded in the reproducibility manifest.
## 2.5 Design and Implementation Constraints
- The sole primary instrument is XAUUSD; the sole primary timeframe is Daily (D1). Signals are generated after the relevant daily candle closes.
- The target is exactly three trading days ahead; simulated entry occurs at the next available open (t+1) and primary exit at the t+3 close.
- The required comparison models are Logistic Regression, Random Forest and XGBoost; optional deep or additional boosting models cannot displace the required experiment.
- All five external indicators are the defined Experiment B feature group; source availability and academic-use rights must be verified before Gate 1.
- Features, preprocessing, thresholds, tuning and training cannot use final unseen test data or later-to-be-released values.
- The risk layer uses a 20-trading-day rolling realized-volatility baseline with LOW/MEDIUM/HIGH states derived from 33rd/67th training-validation percentiles.
- Only demo-account MT5 testing is in the baseline deployment scope; no uncontrolled real-money execution is permitted.
## 2.6 User Documentation
The project deliverables shall include a setup/readme guide; a data-source and availability specification; a reproducible experiment/configuration guide; a dashboard user guide explaining probabilities, risk states and assumptions; a backtesting methodology and metric-definition appendix; and a demo integration/safety checklist. Exact file formats may be Markdown or PDF supplied alongside the source repository (Derived; Proposed — Requires Validation for final delivery packaging).
## 2.7 Assumptions and Dependencies
| ID | Assumption or dependency | Effect if invalid / response |
| --- | --- | --- |
| AD-01 | The selected MT5 broker offers a sufficiently complete historical XAUUSD D1 feed. | Gate 1 is not passed until record counts and gaps are documented; an alternative verified broker feed may be required. |
| AD-02 | Selected Yahoo Finance identifiers and FRED DGS10 data are available and permitted for academic use. | Use a documented equivalent only after source approval and repeat consistency checks. |
| AD-03 | Historical external release/availability timestamps can be established conservatively. | If an observation is not known available at t, use the previous known observation; never use future backfill. |
| AD-04 | Costs and slippage may need approximations. | Disclose frozen assumptions and show both gross and net performance. |
| AD-05 | Python packages, MT5 terminal and demo-account connection can be provisioned. | The research evaluation remains independently usable if MT5 demo integration is delayed. |

# 3. External Interface Requirements
## 3.1 User Interfaces
FR-065  The primary React and TypeScript interface shall provide Dashboard, Market Analysis, Predictions, Risk, Model Comparison, Backtest, XAI and Research pages. Tailwind styles the views, Lightweight Charts renders market charts and Axios retrieves API data. Streamlit remains a secondary research interface.
| View / interface | Minimum visible elements | Usability/error behavior |
| --- | --- | --- |
| Signal overview | XAUUSD D1 close timestamp; p(up); recommended action; risk label; permitted exposure/hold reason. | Show the origin and age of the signal; never label stale or incomplete data as current. |
| Model and feature comparison | Experiment A/B; LR/RF/XGBoost; accuracy, precision, recall, F1, ROC-AUC; model version. | Show out-of-sample versus training/validation context explicitly. |
| Strategy evaluation | Prediction-only and risk-aware metrics on identical walk-forward periods; gross and net results. | Clearly disclose spread, commission/slippage assumptions and data periods. |
| Explainers / export | Feature importances/SHAP where supported; config/run identifier; results export. | Explain that feature attribution is descriptive, not a causal reason for future gains. |
| Demo status (if connected) | Account type demo, connection status, last action, any rejection/error. | No hidden live account path; stop or reject if validation fails. |

## 3.2 Hardware Interfaces
No custom sensors, brokers’ physical interfaces or specialized accelerator hardware are required. Standard CPU, RAM, storage and a network interface suffice for data preparation and model inference. GPU use is optional and outside the required model baseline. The MT5 demo terminal interfaces through installed software APIs/MQL5 rather than dedicated hardware. Actual available RAM, disk and model run-time capacity shall be recorded in the test environment.
## 3.3 Software Interfaces
| Interface | Input / output | Constraints |
| --- | --- | --- |
| MetaTrader 5 broker feed | Historical XAUUSD D1 OHLC data (and broker-specific timestamp/volume where available). | Broker symbol mapping and time-zone conversion documented; missing days handled explicitly. |
| Yahoo Finance historical market data | DXY (DX-Y.NYB), VIX (^VIX), S&P 500 (^GSPC), Silver futures (SI=F). | Availability and licensing verification at Gate 1; conservative as-of alignment. |
| FRED / documented equivalent | Daily US 10-year Treasury yield (DGS10). | Known publication/availability time enforced; revisions cannot leak backward. |
| Python ML/analytics stack | Dataframes, transformations, serialized selected model and threshold configuration. | Compatible, pinned dependency versions and matching feature schema for training/inference. |
| React web client and secondary Streamlit dashboard | Read-only signal records, experiment metrics, charts and methodology metadata. | No silent transformation of research evaluations into advice. |
| MQL5 to frozen Python inference | Signal timestamp, instrument/timeframe, probability, risk state, action and exposure envelope. | Demo-account validation, timestamp and configuration integrity are mandatory. |

## 3.4 Communications Interfaces
FR-066  The FastAPI service shall expose the GET routes in Appendix D. Vite shall serve the web client on port 5173 and forward /api requests to 127.0.0.1:8000 after stripping /api. Local CORS origins include localhost:5173 and 127.0.0.1:5173 over HTTP. MT5 exchanges versioned files with Python. Connection secrets shall stay outside source files and dashboards.
Proposed — Requires Validation: For any network-accessible inference interface, use transport encryption and restrict endpoints to authorized local/demo clients. Failed or malformed messages must not trigger new demo orders.
# 4. System Features
The feature sections use the original template sequence: Description and Priority, Stimulus/Response Sequences, and Functional Requirements. These are software behavior requirements; research conclusions remain empirical questions, not pre-guaranteed outcomes.
## 4.1 Market Data Acquisition and Source Verification
### 4.1.1 Description and Priority
Collect and document the frozen historical source set for XAUUSD Daily and the five approved external indicators. Record actual source identifiers and data-availability metadata before downstream analysis.
Priority: High.
### 4.1.2 Stimulus/Response Sequences
1. Stimulus: A research operator starts a data refresh.  Response: The system retrieves the selected feeds or reports a source-specific failure.
2. Stimulus: The operator requests a data audit.  Response: The system reports source, first/last date, row count, missing observations, duplicate count and timestamp convention.
### 4.1.3 Functional Requirements
FR-001  The system shall obtain historical XAUUSD OHLC data at Daily (D1) frequency from a selected and documented MT5 broker source.
FR-002  The system shall obtain the five Experiment B indicators DXY, VIX, US 10-Year Treasury yield, S&P 500 and Silver using the specified preferred or approved equivalent sources.
FR-003  The system shall preserve provider identifiers, retrieval date, timestamp origin, dataset coverage, observed gaps and data-use verification status in a data-source manifest.
FR-004  The system shall reject or flag missing, corrupt or unsupported source records and shall not silently replace a failed feed with an unapproved substitute.
FR-005  The system shall prevent Gate 1 approval until required datasets, selected broker symbol and academic-use conditions have been documented.
## 4.2 Data Cleaning, Alignment and Leakage Prevention
### 4.2.1 Description and Priority
Create an as-of-safe daily analysis table, respecting the actual information available after the XAUUSD day-t close. This feature is a critical scientific validity control.
Priority: High.
### 4.2.2 Stimulus/Response Sequences
1. Stimulus: A dataset is ingested.  Response: The system removes or flags duplicates, normalizes times to UTC and reports missing values.
2. Stimulus: An external observation would only be published after signal time t.  Response: The system replaces it with a previous known-available value or flags the feature as unavailable.
### 4.2.3 Functional Requirements
FR-006  The system shall normalize all source timestamps to UTC and retain source-time metadata sufficient to reproduce the transformation.
FR-007  The system shall align XAUUSD D1 observations and external market calendars by available-as-of timestamps, not by calendar date alone.
FR-008  The system shall use only the latest external observation demonstrably available by signal timestamp t and shall use the prior known observation when same-day release timing is unverified.
FR-009  The system shall prohibit future-value backfilling, future close/return/volatility inputs and cross-fold fitting of preprocessing transformations.
FR-010  The system shall document duplicate removal, gap handling, non-overlapping holidays and unavailable observations for each constructed dataset.
FR-011  The system shall execute automated look-ahead/leakage checks before experiment approval and before freezing the final model.
FR-012  The system shall mark any sample with insufficient historically available features as ineligible for prediction rather than synthesizing unavailable future data.
## 4.3 Technical Feature Generation and Feature Experiments
### 4.3.1 Description and Priority
Produce historically valid engineered predictors and two controlled input groups without allowing feature choice to be influenced by final-test outcomes.
Priority: High.
### 4.3.2 Stimulus/Response Sequences
1. Stimulus: An operator selects Experiment A.  Response: Only XAUUSD technical features are used.
2. Stimulus: An operator selects Experiment B.  Response: The same technical features plus the fixed five-indicator group are prepared using matched valid observations.
### 4.3.3 Functional Requirements
FR-013  The system shall derive historical log/percentage returns, lagged returns, moving averages, momentum, RSI, MACD, ATR and rolling volatility from information known by t. Experiment A shall use the ordered v1 schema in Appendix D. Experiment B adds the external columns listed there.
FR-014  The system shall construct target y(t) as 1 if Close(t+3) > Close(t), otherwise 0, using future values solely for label creation after those values become known.
FR-015  The system shall build Experiment A with XAUUSD technical features only.
FR-016  The system shall build Experiment B by adding DXY, VIX, US 10-Year Treasury yield, S&P 500 and Silver to the same technical feature group.
FR-017  The system shall use a consistent and documented sample-alignment policy for valid A/B comparisons and report any difference in usable sample count.
FR-018  The system shall fit imputation, scaling, feature selection or other learned preprocessing only on the applicable training portion of each walk-forward fold.
## 4.4 Three-Day Direction Prediction and Model Selection
### 4.4.1 Description and Priority
Train the three mandatory binary classification approaches, compare their out-of-sample evidence and freeze the selected model before the final unseen test and demo.
Priority: High.
### 4.4.2 Stimulus/Response Sequences
1. Stimulus: An operator starts model comparison.  Response: The system trains Logistic Regression, Random Forest and XGBoost on eligible historical training data.
2. Stimulus: A closed D1 candle provides approved features.  Response: The frozen model returns a three-day upward-direction probability or a validation error.
### 4.4.3 Functional Requirements
FR-019  The system shall implement Logistic Regression, Random Forest and XGBoost as separate supervised binary classifiers for y(t).
FR-020  The system shall create chronological train/validation/test divisions and an expanding-window walk-forward comparison that never uses later observations to fit an earlier fold.
FR-021  The system shall record accuracy, precision, recall, F1-score and ROC-AUC for the eligible unseen predictions of each required model.
FR-022  The system shall compare candidate models by validation-based prediction quality, interpretability and computational cost; final-test scores shall not determine model selection.
FR-023  The system shall output a valid P(y(t)=1) in [0,1] together with instrument, as-of candle time, model version and input-data status.
FR-024  The system shall freeze and version the selected estimator, feature schema, fitted preprocessing and decision thresholds before final unseen evaluation. The freeze shall preserve the artifact layout and integrity records in Appendix D.
FR-025  The system shall return an explicit error/no-prediction status if a feature schema, model artifact or as-of validity check fails.
## 4.5 Volatility Risk Estimation
### 4.5.1 Description and Priority
Compute a separate market-risk state independently of the direction classifier. The baseline uses trailing realized volatility and validated historical percentile thresholds.
Priority: High.
### 4.5.2 Stimulus/Response Sequences
1. Stimulus: A valid XAUUSD daily observation is available.  Response: The risk module calculates rolling realized volatility from the historical return series.
2. Stimulus: The current risk value is classified.  Response: The module returns LOW/MEDIUM/HIGH, the percentile threshold version and a reason if classification is not possible.
### 4.5.3 Functional Requirements
FR-026  The system shall compute XAUUSD log returns r(t)=ln(C(t)/C(t-1)) and baseline realized volatility from a trailing 20-trading-day window.
FR-027  The system shall derive LOW/MEDIUM/HIGH cutoffs from the 33rd and 67th percentiles of the relevant training/validation volatility distribution only.
FR-028  The system shall freeze these risk cutoffs before each corresponding unseen test block and shall not recalibrate them from test-period values.
FR-029  The system shall classify volatility into LOW, MEDIUM or HIGH and return the historical window and cutoff configuration used.
FR-030  The system shall suppress eligibility for a new recommendation when the 20-day risk history or threshold configuration is invalid or insufficient.
FR-031  The system shall treat alternative volatility windows or risk-threshold schemes as validation-only sensitivity analyses, clearly separated from the required baseline.
## 4.6 Risk-Aware Trading Decision Engine
### 4.6.1 Description and Priority
Convert a direction probability and risk state into transparent Buy/Sell/Hold actions, applying risk constraints before allowing any new exposure. This module supports controlled research and the MT5 demo, not guaranteed-profit trading.
Priority: High.
### 4.6.2 Stimulus/Response Sequences
1. Stimulus: A valid probability and risk estimate arrive.  Response: The engine evaluates confidence, direction, risk state, maximum exposure and per-trade risk budget.
2. Stimulus: Risk is HIGH, confidence is insufficient, or a limit fails.  Response: The engine outputs Hold/no new exposure with an explanatory code.
### 4.6.3 Functional Requirements
FR-032  The system shall generate a candidate Buy only when upward-direction probability exceeds the frozen confidence threshold and all risk constraints are acceptable.
FR-033  The system shall generate a candidate Sell only when downward-direction probability (1 - P(up)) exceeds the frozen confidence threshold and all risk constraints are acceptable.
FR-034  The system shall issue Hold when neither eligible directional signal qualifies or when required inputs are invalid.
FR-035  The system shall permit full configured exposure in LOW volatility, reduce permitted exposure in MEDIUM volatility and reject new exposure in HIGH volatility.
FR-036  The system shall enforce a configured maximum position exposure and per-trade risk budget before approving a new demo action. Apply the risk, exposure, margin and rounding rules in Appendix D before issuing a positive size.
FR-037  The system shall record the signal timestamp, probability, risk state, action, approved exposure and any rule that forced Hold or exposure reduction.
FR-038  The system shall determine confidence cutoffs, exposure reductions and budget parameters from training/validation research and freeze them before final unseen tests.
FR-039  The system shall not interpret a Hold decision as an instruction to force-close an existing position unless a separately validated exit rule explicitly requires that action.
## 4.7 Walk-Forward Backtesting and Strategy Evaluation
### 4.7.1 Description and Priority
Evaluate the fixed methodological questions using identical unseen historical periods and a realistic, disclosed accounting of execution assumptions.
Priority: High.
### 4.7.2 Stimulus/Response Sequences
1. Stimulus: The operator starts approved walk-forward evaluation.  Response: The system trains on past data, applies frozen fold parameters and scores the next unseen test block once.
2. Stimulus: The operator compares strategies.  Response: The system reports prediction-only and risk-aware performance on the same test timestamps, with gross and cost-adjusted outcomes.
### 4.7.3 Functional Requirements
FR-040  The system shall run chronological expanding-window walk-forward testing using predetermined training, validation and unseen test block lengths.
FR-041  The system shall generate each D1 signal only after the day-t candle close and simulate baseline entry at the next available session/open t+1 and exit at the t+3 close.
FR-042  The system shall apply the same unseen test periods, execution timing and documented cost/slippage assumptions to the prediction-only and risk-aware strategy comparisons.
FR-043  The system shall apply documented spread and/or commission plus conservative slippage without double-counting the same cost element. Use the four round-trip scenarios in Appendix D and record the scenario with net results.
FR-044  The system shall report cumulative return, annualized return, Sharpe ratio, Sortino ratio, maximum drawdown, realized volatility, win rate, profit factor and transaction-cost-adjusted return.
FR-045  The system shall report predictive classification scores and strategy-level scores separately and distinguish gross from net performance.
FR-046  The system shall conduct the feature-group ablation (A vs B) and risk-layer ablation (prediction-only vs risk-aware) without tuning on the final unseen test.
FR-047  The system shall preserve fold boundaries, selected parameters, run identifiers, metric conventions and evaluation outputs in a reproducible experiment record.
FR-048  The system shall report overlapping-horizon or concurrent-signal handling and use a consistent, documented position accounting convention across compared strategies.
FR-049  The system shall restrict stop-loss/take-profit variants to separate sensitivity analyses whose parameters were selected from training/validation data only.
## 4.8 Dashboard, Explanations and Experiment Reporting
### 4.8.1 Description and Priority
Present model outcomes, as-of risk-aware recommendations, controlled comparison results and clear caveats for students, supervisors and analysts.
Priority: Medium.
### 4.8.2 Stimulus/Response Sequences
1. Stimulus: A viewer opens the research dashboard.  Response: The system displays the latest eligible dated signal and associated model/risk context, or reports the absence of a valid signal.
2. Stimulus: The viewer opens the experiment comparison.  Response: The system displays model metrics, A/B comparison, ablation outcomes and transaction-cost assumptions.
### 4.8.3 Functional Requirements
FR-050  The system shall display an XAUUSD D1 signal as-of timestamp, 3-day-up probability, action, volatility/risk state and rule-based reason.
FR-051  The system shall display model and experiment comparison tables with the required classification and backtesting metrics.
FR-052  The system shall provide model explanation through feature importance and/or SHAP output when supported by the selected trained model.
FR-053  The system shall label data periods, data providers, experiment configuration, model version, trading cost assumptions and test-vs-validation context.
FR-054  The system shall identify the dashboard as a research decision-support prototype, not guaranteed-profit financial advice.
FR-055  The system shall provide reproducible experiment summaries in a portable human-readable or tabular format.
FR-056  The system shall display an explicit data/model error or stale-status indicator instead of manufacturing a current valid trading recommendation.
## 4.9 Frozen Inference and MT5 Demo Integration
### 4.9.1 Description and Priority
After research completion, reuse only frozen model/feature/risk configuration in a separate Python inference path and perform controlled MT5 demo-account testing through MQL5.
Priority: High.
### 4.9.2 Stimulus/Response Sequences
1. Stimulus: An approved daily signal is sent for demonstration.  Response: The bridge checks demo-account status, model/config versions and action constraints before accepting a new test instruction.
2. Stimulus: An account is live, an artifact mismatches or communication fails.  Response: The bridge refuses to submit a new order and records the reason.
### 4.9.3 Functional Requirements
FR-057  The system shall expose the frozen Python feature/prediction/risk/decision workflow separately from training and hyperparameter-search code.
FR-058  The system shall validate the instrument, Daily timeframe, closed-candle timestamp, complete inputs and model/config versions before returning a demo-eligible action.
FR-059  The system shall integrate the frozen inference output with an MQL5 component for controlled MetaTrader 5 demo-account testing after Gate 4 eligibility is established.
FR-060  The system shall refuse automated execution through the project bridge unless the connected MT5 account is positively identified as a demo account.
FR-061  The system shall reject duplicate, out-of-sequence, stale, malformed or unvalidated new demo-order messages rather than defaulting to an order.
FR-062  The system shall record demo signal decisions, dispatch status, MT5 feedback and errors for review without exposing credentials.
FR-063  The system shall support a positive operator stop/disable mechanism for the controlled demo integration.
FR-064  The system shall keep any possible future real-account experiment outside the baseline implementation unless separately approved by the supervisor/university with additional controls.
# 5. Other Nonfunctional Requirements
## 5.1 Performance Requirements
Performance benchmarks are research-prototype goals rather than fixed broker latency service-level guarantees. Proposed values must be validated on the selected 8-16 GB RAM test computer; deviations must be documented, not concealed.
| ID / status | Requirement and acceptance condition |
| --- | --- |
| NFR-001 Proposed — Requires Validation | A single eligible D1 inference including feature preparation, prediction, risk classification and rule evaluation should complete within 30 seconds on the target CPU machine, excluding remote provider download. |
| NFR-002 Proposed — Requires Validation | The dashboard should load a previously computed experiment summary within 5 seconds for a typical local research run; charts may load progressively. |
| NFR-003 Confirmed principle | The implementation shall not require intraday or low-latency streaming; it operates after the D1 candle closes and respects t+1 entry in simulation. |
| NFR-004 Derived | The experiment runner shall record per-fold training time and basic resource usage for fair computational-cost comparison. |

## 5.2 Safety Requirements
| ID | Requirement |
| --- | --- |
| SR-001 | The system shall present all research signals as decision support, not assured profit or financial advice. |
| SR-002 | The project MT5 bridge shall reject orders when connected to a real-money account. |
| SR-003 | No new demo exposure is permitted with HIGH volatility, failed as-of checks, invalid thresholds, corrupt artifacts or exceeded exposure/risk budget. |
| SR-004 | Unapproved or missing external observations shall not be silently treated as current; invalid required features cause no new signal. |
| SR-005 | Frozen model and strategy parameters shall be used for the final unseen evaluation and demo; no online adaptation may occur from demo outcomes without a separately approved experiment. |
| SR-006 Proposed — Requires Validation | The demo bridge should offer a readily accessible disable/stop setting and report that setting with every dispatch attempt. |

## 5.3 Security Requirements
| ID / status | Requirement |
| --- | --- |
| NFR-005 Derived | The system shall store broker credentials, API tokens and account-specific secrets outside source code and exclude them from publicly committed Git history. |
| NFR-006 Derived | The application shall avoid writing credentials or complete secrets to logs, dashboard widgets or exported reports. |
| NFR-007 Derived | The demo interface shall validate each message’s source/configuration identity and reject missing or invalid authentication material if the chosen transport exposes an authentication mechanism. |
| NFR-008 Proposed — Requires Validation | If a remotely accessible inference endpoint is used, the endpoint shall require restricted access and encrypted transit; local-only communications may be sufficient for the baseline. |
| NFR-009 Derived | The project shall store only financial research data and minimal technical audit metadata by default; additional personal-data collection requires explicit justification. |

## 5.4 Software Quality Attributes
| Attribute | ID / requirement and evidence |
| --- | --- |
| Correctness | NFR-010 Derived - Unit tests shall cover three-day label formation, UTC/alignment policy, volatility windows, percentile boundaries and decision-rule branches. |
| Reproducibility | NFR-011 Derived - Given the same data snapshots, dependency versions, random seeds and frozen configuration, the system shall reproduce fold partitions and comparable results (subject to documented library nondeterminism). |
| Reliability | NFR-012 Derived - Failed data downloads, mismatched feature schema and unavailable demo integration shall return explicit error states and shall not create unintended new exposure. |
| Maintainability | NFR-013 Proposed — Requires Validation - Data, features, models, risk, strategies, dashboard and MT5 bridge should remain separate testable modules with README and configuration documentation. |
| Usability | NFR-014 Proposed — Requires Validation - An evaluator familiar with the guide should be able to open the dashboard and locate the latest timestamped signal, risk state, model version and net backtest result without code editing. |
| Interoperability | NFR-015 Derived - The frozen inference bridge shall use a versioned message schema and preserve UTC timestamps and XAUUSD D1 identity across Python/MQL5. |
| Data integrity | NFR-016 Derived - Data and run records shall include stable identifiers and enough metadata to detect unexpected mismatches between training and inference features. |
| Test coverage | NFR-017 Derived - The automated test suite (pytest tests/ plus preprocess/test_gate1.py) shall comprise 101 tests with zero failures and shall run cleanly via `python run_project.py test`. |
| Dependency management | NFR-018 Derived - Dependency versions shall be pinned in pyproject.toml, requirements.txt and uv.lock; the project shall install and run from a clean virtual environment without manual package resolution. |

## 5.5 Business Rules
| Rule | Operating principle and linked FR |
| --- | --- |
| BR-01 | The prototype supports XAUUSD D1 only, with primary 3-day direction and no guarantee of profit (FR-001, FR-014, FR-054). |
| BR-02 | Experiments A and B differ only by the approved five-indicator external group and corresponding required data-alignment effects (FR-015 to FR-018). |
| BR-03 | No final-test data may select the model, feature cutoff, confidence threshold or risk parameter (FR-018, FR-020, FR-024, FR-028, FR-038). |
| BR-04 | Risk is LOW/full allowed exposure, MEDIUM/reduced, HIGH/Hold; overall exposure and risk budget still apply (FR-032 to FR-038). |
| BR-05 | A signal follows the D1 close, baseline simulation enters t+1 open and exits t+3 close (FR-041). |
| BR-06 | Demo integration is available only after research/model freeze; real-money automation is outside the approved baseline (FR-057 to FR-064). |

# 6. Other Requirements
## 6.1 Data Management and Integrity
Every dataset and result artifact shall identify: source/provider and provider-specific instrument code; UTC time convention; coverage and missing-data details; data cleaning/availability rules; feature-set definition; code/config/model versions; experiment/fold identifiers; and run date. Raw inputs and final results may be stored as CSV/Parquet with optional structured storage; no particular database engine is mandatory. Test periods and cost assumptions must be traceable independently from plotted dashboard figures. Retention duration and repository visibility are Proposed — Requires Validation (Appendix C).
## 6.2 Research Methodology and Decision Traceability
The execution order is Gate 1 (source audit and leakage checks), Gate 2 (three mandatory predictors and A/B feature comparison), Gate 3 (risk states, decision engine, walk-forward trading evaluation and ablations), then Gate 4 (model/config freeze, Python inference and MT5 demo). The baseline trade uses the next available opening price after t and exits at the t+3 close. For repeated adjacent daily signals, the treatment of overlapping three-day holdings and capital allocation must be explicitly frozen before strategy tests; the proposal does not define that accounting convention. Metric annualization and risk-free-rate conventions must likewise be documented rather than assumed.
| Gate | Mandatory exit evidence |
| --- | --- |
| Gate 1 - Data | Provider identifiers, coverage/missing counts, UTC normalization, timestamp/availability policy, permitted data-use confirmation and leakage tests. |
| Gate 2 - Prediction | A/B datasets, LR/RF/XGBoost results on chronological folds, validation-based selection and explanation evidence. |
| Gate 3 - Strategy | Risk-state cutoffs, decision parameter freeze, identical unseen test periods, gross/net metrics, costs/slippage and feature/risk ablations. Include independent holdout results and check label separation at the cutoff (FR-069). |
| Gate 4 - Demo | Frozen model/config and reproducible inference, demo-account verification, MQL5 bridge checks and error/stop tests. |

## 6.3 Acceptance Criteria and Validation Strategy
| Validation group | Minimum acceptance evidence |
| --- | --- |
| Source integrity | Manifest complete; all required sources audited; no future backfill; known unavailability yields prior value or an error. |
| Model and labeling | Correct t+3 target; three mandatory predictors trained; metrics for A and B obtained from time-ordered folds. |
| Risk and decisions | 20-day trailing volatility; 33rd/67th thresholds from eligible historical data; Buy/Sell/Hold branches and exposure limits unit-tested. |
| Backtesting | Signals after D1 close, t+1 entry, t+3 exit; same test period; both gross/net metrics; no test-set tuning. |
| Dashboard | Timestamp, probability, risk, action, explanations, and comparison results available with caveats. |
| Demo | Frozen Python artifact; MQL5/MT5 demo check; malformed/mismatched/live-account tests result in no new order. |

## 6.4 Out-of-Scope Clarification
XAU Sense will not implement a general multi-asset trading platform, production-grade brokerage service, guaranteed-return estimator, automated live-account trading bot, low-latency intraday engine or reinforcement-learning agent as part of the required FYP scope. Optional LightGBM/LSTM, alternative exit variants and any limited real-account validation remain strictly secondary and contingent on completion and approval of the mandatory project.

# Appendix A: Glossary
| Term | Definition |
| --- | --- |
| XAU Sense | Short official project name for the AI-based XAUUSD trading decision-support prototype. |
| XAUUSD | Market quotation of gold against the US dollar; sole primary instrument in this research. |
| D1 | Daily timeframe; a signal is formed only after its daily candle closes. |
| t, t+1, t+3 | Prediction time after the close of day t; next available session/open; close after three trading days. |
| Three-day direction label | Binary outcome y(t)=1 if Close(t+3) > Close(t), otherwise 0. |
| P(up) | Estimated probability that the target is 1, conditional on information available at time t. |
| DXY | US Dollar Index; one member of the fixed external indicator group. |
| VIX | CBOE volatility index; one member of the fixed external indicator group. |
| US 10-Year yield / DGS10 | 10-year US Treasury yield daily series from FRED or an approved equivalent. |
| S&P 500 | US equity index; one member of the fixed external indicator group. |
| Silver / SI=F | Silver futures data; one member of the fixed external indicator group. |
| RSI / MACD / ATR | Relative Strength Index; Moving Average Convergence Divergence; Average True Range. |
| Logistic Regression / RF / XGBoost | Required linear probability model, nonlinear bagged-tree model and gradient-boosted tree model. |
| Realized volatility | Volatility calculated from historic XAUUSD returns, using a trailing 20-trading-day window in the baseline. |
| LOW / MEDIUM / HIGH | Historical realized-volatility risk bands defined by training/validation-based 33rd/67th percentiles. |
| Walk-forward evaluation | Repeated chronological training/validation and later unseen testing, with the historical window expanding over time. |
| Data leakage / look-ahead bias | Use of information that was not legitimately available at the prediction time or was part of unseen evaluation data. |
| Ablation | Controlled experiment that removes or adds one component to test its incremental effect. |
| Sharpe / Sortino / drawdown | Risk-adjusted return measures and peak-to-trough loss metric reported for strategy comparison. |
| SHAP | SHapley Additive exPlanations, a feature-attribution method used to support model interpretability. |
| MT5 / MQL5 | MetaTrader 5 trading terminal and its associated automation/integration programming language. |
| Frozen configuration | Model artifact, features, thresholds and risk rules that are fixed before final unseen evaluation and demo. |
| TBD | To Be Determined: a tracked unconfirmed detail listed in Appendix C. |


# Appendix B: Analysis Models
## B.1 System Context Diagram
Figure B-1 identifies the external market-data sources, the research user and the separately guarded MT5 demonstration boundary. The diagram is conceptual; detailed connectivity is implementation-specific.

Figure B-1. XAU Sense context and external interfaces.
## B.2 System Architecture and Data Flow
Figure B-2 shows the research pipeline. Both direction prediction and volatility risk assessment consume aligned historic features but remain separate decision inputs; the dashboard and MT5 demo consume outputs only after the appropriate validation steps.

Figure B-2. Conceptual XAU Sense component/data-flow architecture.
## B.3 Risk-Aware Decision Flow
Figure B-3 summarizes the branch logic. The selected confidence cutoff, permitted exposure and risk budget are configuration values frozen through historical training/validation; HIGH risk and invalid input suppress new exposure.

Figure B-3. Risk-aware Buy/Sell/Hold decision activity model.
## B.4 Use-Case Catalog
| ID / use case | Actor | Precondition and normal/alternative result | Related requirements |
| --- | --- | --- | --- |
| UC-01 Audit market data | Research operator | Provider settings exist. Request collection, verify coverage and source metadata. Result: Accepted source manifest or source-specific failure. | FR-001-FR-005 |
| UC-02 Prepare leakage-safe dataset | Research operator | Raw sources have timestamps. Normalize to UTC, align as-of, validate gaps and prohibit look-ahead. Result: Validated experiment dataset or ineligible samples. | FR-006-FR-012 |
| UC-03 Run A/B feature experiments | Research operator | Eligible aligned history exists. Build technical feature set; augment all five external features; compare sample coverage. Result: Documented A/B datasets. | FR-013-FR-018 |
| UC-04 Compare prediction models | Research operator | Training/validation protocol frozen. Train LR/RF/XGBoost; score chronological folds; choose on validation. Result: Frozen selected predictor and metrics. | FR-019-FR-025 |
| UC-05 Determine risk state | Research operator | 20 valid historical returns, approved thresholds. Compute 20-day realized volatility and assign band. Result: LOW/MEDIUM/HIGH or unavailable status. | FR-026-FR-031 |
| UC-06 Generate post-close decision | Research operator / viewer | Valid model output and risk inputs. Check probabilities, risk band and limits; return action with reason. Result: Buy/Sell/Hold record. | FR-032-FR-039 |
| UC-07 Compare walk-forward strategies | Research operator | Frozen settings and chronological periods. Backtest both strategies with same dates, fees and slippage. Result: Net/gross metrics, ablations and audit record. | FR-040-FR-049 |
| UC-08 Review dashboard results | Research viewer | Experiment/signal records exist. Open latest signal, inspect model/strategy comparisons and explanation. Result: Labeled analysis or clear error status. | FR-050-FR-056 |
| UC-09 Run MT5 demo test | Demo operator | Gate 4 frozen configuration; MT5 demo available. Check account type and message validity; dispatch eligible demo action. Result: Demo feedback or no-order rejection. | FR-057-FR-064 |

## B.5 Expanded Critical Use Cases
UC-04 — Compare prediction models
Primary actor: Research operator. Preconditions: Training/validation protocol frozen.
Main success: Train LR/RF/XGBoost; score chronological folds; choose on validation. The system records the configuration, timestamp and outputs to permit repeat evaluation.
Alternative/exception: missing fold history, an invalid model configuration or failed metric calculation stops selection; final-test results must never be used to choose a model.
Postcondition: Frozen selected predictor and metrics. Traceability: FR-019-FR-025.
UC-06 — Generate post-close decision
Primary actor: Research operator / viewer. Preconditions: Valid model output and risk inputs.
Main success: Check probabilities, risk band and limits; return action with reason. The system records the configuration, timestamp and outputs to permit repeat evaluation.
Alternative/exception: HIGH risk, insufficient confidence, missing history or an exposure/budget breach produces Hold/no new exposure with a reason; Hold does not automatically mean force-close.
Postcondition: Buy/Sell/Hold record. Traceability: FR-032-FR-039.
UC-07 — Compare walk-forward strategies
Primary actor: Research operator. Preconditions: Frozen settings and chronological periods.
Main success: Backtest both strategies with same dates, fees and slippage. The system records the configuration, timestamp and outputs to permit repeat evaluation.
Alternative/exception: unavailable cost assumptions, unapproved block lengths or inconsistent execution dates prevent a final strategy claim; sensitivity results are labeled separately.
Postcondition: Net/gross metrics, ablations and audit record. Traceability: FR-040-FR-049.
UC-09 — Run MT5 demo test
Primary actor: Demo operator. Preconditions: Gate 4 frozen configuration; MT5 demo available.
Main success: Check account type and message validity; dispatch eligible demo action. The system records the configuration, timestamp and outputs to permit repeat evaluation.
Alternative/exception: non-demo account, stale/malformed message, version mismatch or unavailable connection results in no new order, an error state and a logged event.
Postcondition: Demo feedback or no-order rejection. Traceability: FR-057-FR-064.

# Appendix C: To Be Determined List
The following unresolved details are deliberately tracked instead of being presented as established project facts. They must be confirmed by the named gate or prior to testing the affected requirement.
| TBD ID | Open decision / evidence | Target resolution | Impact |
| --- | --- | --- | --- |
| TBD-01 | Selected MT5 broker, exact XAUUSD symbol/code, data rights and verified D1 history period | Gate 1 | FR-001 to FR-005 |
| TBD-02 | Final Yahoo/FRED source identifiers, provider usage permissions, release-time/availability handling exceptions | Gate 1 | FR-002, FR-008 |
| TBD-03 | Dataset start/end dates, valid observation counts and complete missing-day report | Gate 1 | FR-003, FR-010 |
| TBD-04 | Exact initial train/validation periods, fold/test-block sizes, spacing/purging if needed for overlapping labels | Gate 2 before tests | FR-020, FR-040 |
| TBD-05 | Model selection weighting, hyperparameter search bounds, experiment seed and computational-cost reporting | Gate 2 | FR-022, FR-024 |
| TBD-06 | Baseline confidence 0.55 and exposure multipliers 1/0.5/0. Confirm suitability before demo. | Gate 3 before final test | FR-032 to FR-038 |
| TBD-07 | Scenario defaults specified in Appendix D. Confirm broker costs and financing assumptions. | Gate 3 before final test | FR-041 to FR-049 |
| TBD-08 | Return annualization, risk-free-rate treatment, trade count conventions and selected benchmark for strategy metrics | Gate 3 before final test | FR-044, FR-045 |
| TBD-09 | File contract specified in Appendix D. Verify broker lot conversion and terminal interoperability. | Gate 4 | FR-057 to FR-063 |
| TBD-10 | Target workstation/OS/package versions, actual performance and user documentation delivery formats | Final validation | NFR-001, NFR-002, NFR-013 |
| TBD-11 | Research data retention/repository access policy; any optional dashboard authentication requirement | Final validation | Section 6.1; NFR-005 to NFR-009 |

Approval note: Every Proposed — Requires Validation item should be either accepted as a formal requirement with a test method, revised to a verified alternative, or excluded without changing the proposal’s mandatory scope.
## Appendix D: Implementation Contracts and Traceability
### D.1 Delivery and operator commands
The browser calls FastAPI through Vite. FastAPI reads research outputs for historical views and invokes the frozen predictor for current decisions. The CLI starts these services and runs the data, training and evaluation workflows. The Python bridge passes approved demo signals to the MT5 Expert Advisor.
FR-067  The operator shall be able to select each command below with python run_project.py. Acceptance requires the command dispatcher to recognize all twelve names and reject an unknown command.
| Command | Operator action |
| --- | --- |
| verify | Run data pipeline tests (Gate 1) |
| collect | Download US10Y (FRED DGS10) into ext/us10y.csv |
| preprocess | Build H1->D1 + Experiment A/B features |
| train | Walk-forward training for Experiments A & B |
| backtest | Run prediction-only vs risk-aware backtest |
| evaluate | Fresh holdout evaluation on untouched 2026 data |
| predict | Frozen inference (CLI decision for latest data) |
| dashboard | Launch Streamlit dashboard |
| api | Launch FastAPI inference service (localhost:8000) |
| web | Launch FastAPI backend + React frontend (localhost:8000 + :5173) |
| mt5-check | Verify MT5 installation / environment |
| test | Run the full pytest suite |
### Evidence for FR-065 through FR-067
Compare the eight views under frontend/src/pages with the web navigation. Check that /api/health reaches /health using frontend/vite.config.ts and that the origins in api/main.py match §3.4. Inspect COMMANDS in run_project.py for the CLI contract.
## D.2 Local HTTP interface
FR-066 · api/main.py defines 22 explicit GET routes. Paths below are relative to the backend. Query arguments show their defaults. The browser adds /api to each path.
| Path | Query | Response or purpose |
| --- | --- | --- |
| /health | — | Health check endpoint verifying predictor integrity and artifact availability. |
| /model/info | — | Metadata and frozen parameters of the active deployment model. |
| /signal/latest | equity=10000.0 | Generate latest frozen-inference decision for the most recent completed d1 candle. |
| /risk/status | — | Frozen risk engine parameters, thresholds, and exposure policy. |
| /history/signals | — | Historical signal logs. |
| /research/metrics | — | Consolidated out-of-sample (oos) metrics from experiment a and b. |
| /data/ohlc | limit=500 | Historical cleaned d1 candles (ohlcv). |
| /data/indicators | limit=500 | Technical indicator values aligned to d1 candles (experiment a). |
| /data/external | limit=500 | External macroeconomic indicators (dxy, vix, us10y, spx, silver). |
| /data/predictions | experiment='A', model='rf' | Out-of-sample predictions from walk-forward evaluation. |
| /data/trades | strategy='risk_aware' | Simulated backtest trade log. |
| /data/equity | strategy='risk_aware' | Daily cumulative equity curve for a strategy. |
| /data/daily | strategy='risk_aware' | Daily account balances, equity, and open positions. |
| /data/backtest-summary | — | Comparative summary metrics between prediction-only and risk-aware strategies. |
| /data/fold-details | experiment='A' | Walk-forward fold date boundaries, train/val/test splits, and sample counts. |
| /data/feature-importance | experiment='A' | Gini / permutation feature importance rankings from trained models. |
| /data/shap | — | List of generated shap interpretability csv reports and plot image urls. |
| /data/fresh-holdout | — | Benchmark results from the untouched 2026 fresh holdout evaluation. |
| /data/ablation | — | Ablation experiment results across external indicators and risk-layer mechanics. |
| /data/risk-state | — | Realized volatility regime breakdown and distribution statistics. |
| /data/cost-sensitivity | — | Transaction cost sensitivity matrix (slippage/spread multipliers). |
| / | — | Root endpoint providing service identification, docs url, and frontend url. |
Unavailable predictor: health, model info and risk status return 503. A latest-signal exception returns a reduced HOLD object with INVALID_INPUT, error and execution_allowed=false. Missing file-backed datasets generally return 404 with error. Signal history returns an empty list inside an object. Predictions accepts model but reads the experiment-level file without filtering by model.
## D.3 Features, model provenance and integrity
### FR-013 · Ordered model inputs
Frozen v1 uses Experiment A. Preserve the following order when constructing an inference row (artifacts/frozen/v1/feature_schema.json).
1–8     ret_log_1, ret_pct_1, ret_log_lag1, ret_log_lag2, ret_log_lag3, ret_log_lag4, ret_log_lag5, mom_3
9–16     mom_5, mom_10, mom_20, close_sma5_ratio, close_sma10_ratio, close_sma20_ratio, close_sma50_ratio, sma5_sma20_ratio
17–24     sma20_sma50_ratio, rsi_14, macd, macd_signal, macd_hist, atr_14_pct, vol_5, vol_10
25–31     vol_20, range_pct, body_pct, upper_wick_pct, lower_wick_pct, tickvol_z20, dow
Experiment B appends these 14 columns in preprocess/preprocess.py: dxy_ret1, dxy_ret5, vix_level, vix_chg1, vix_chg5, us10y_level, us10y_chg1, us10y_chg5, spx_ret1, spx_ret5, silver_ret1, silver_ret5, gold_silver_ratio, gold_silver_ratio_chg5. Verify column order and exclude forward-return and backtest columns from model inputs.
### FR-024 · Training and freeze
models/train_experiments.py trains the research candidates. Its random forest has 400 trees and depth 8. XGBoost has 400 estimators, depth 4 and learning rate 0.03. The alternative defaults in models/model_factory.py do not define this training run. scripts/freeze.py packages the selected model. The current manifest records Experiment A, random forest and a training cutoff of 23 September 2026.
The release shall contain model.joblib, feature_schema.json and manifest.json under artifacts/frozen/v1/. The manifest records version, feature order, training_data_cutoff, best_model, risk and decision configuration, dataset_hashes and file_hashes. inference/predictor.py requires all three files and compares SHA-256 where a digest is recorded. The current manifest records the model and schema digests only. A missing digest bypasses comparison. Acceptance: remove a required file or change a hashed file and confirm loading fails. Manifest authentication requires separate evidence.
### FR-069 · Independent evaluation at Gate 3
scripts/fresh_holdout.py fits separate A/B models on labelled rows dated before 1 January 2026. The reported 2 January–23 September window contains 188 test samples per model. Retain out/fresh_holdout/fresh_holdout_results.csv alongside walk-forward evidence. Verify that each training label’s three-day outcome ends before the first test session. The script splits by row date alone. The production artifact includes 2026 data and cannot itself establish independence for this window.
## D.4 Risk, freshness and research authorization
### FR-036 · Position size
risk/risk_engine.py estimates adverse movement per unit as price × daily 20-session volatility × √3. It multiplies this by configured tick value to estimate risk per lot. Divide 1% of equity by risk per lot and scale by 1.0 for LOW, 0.5 for MEDIUM or 0 for HIGH.
Cap the candidate by 10% of equity / price, remaining aggregate allowance / price, 5% of equity / price and 100 lots. Remaining allowance equals 20% of equity less existing aggregate notional. Floor to a 0.01-lot step. A result below 0.01 produces zero lots. Check the final margin and aggregate limits. Acceptance cases include HIGH risk, exhausted exposure and a subminimum size.
Demo validation gap: the implementation computes notional as lots × price. The cost model assumes 100 oz per lot. Default tick size is 0.01 and tick value is USD 1 per lot per tick. Gate 4 requires reconciliation of these units, margin and broker contract specifications before authorizing demo orders.
### FR-043 · Round-trip cost assumptions
| Scenario | Spread USD/oz | Slippage USD/oz | Fee USD/lot | Total USD/lot |
| --- | --- | --- | --- | --- |
| Low | 0.02 | 0.01 | 0 | 3 |
| Base | 0.05 | 0.02 | 0 | 7 |
| High | 0.10 | 0.05 | 5 | 20 |
| Extreme | 0.20 | 0.10 | 10 | 40 |
backtest/cost_model.py charges (spread + slippage) × 100 + commission once per completed lot at exit. Swap defaults to zero. Verify USD 20 for one high-cost round trip before financing.
### FR-068 · Freshness and execution permission
Compare the UTC close of the latest completed D1 bar with current UTC time. Exactly 48 hours passes the age check. An older bar shall produce HOLD with STALE_DATA and execution_allowed=false. Test both sides of the threshold in inference/predictor.py and decision/decision_engine.py.
execution_authorized defaults to false, producing research status. Authorization sets status to deployment. Only an authorized non-HOLD decision sets execution_allowed=true. Verify that a research BUY stays advisory and that an authorized HOLD still blocks execution. Project execution scope remains MT5 demo accounts.
## D.5 Inference and MT5 contracts
### FR-059 and NFR-015 · Python response
inference/schemas.py defines InferenceResponse. /signal/latest serializes this record on success. The field groups below preserve the declared types.
| Python type | Fields |
| --- | --- |
| str | signal_id, symbol, timeframe, prediction_timestamp_utc, model_version, feature_experiment, predicted_direction, risk_state, final_decision, decision_reason, expected_entry_session, expected_exit_session, data_freshness, research_status |
| float | p_up, p_down, current_realized_volatility, vol_annualized, confidence_threshold, risk_threshold_lo, risk_threshold_hi, exposure_multiplier, recommended_position_size, estimated_risk_amount |
| bool | execution_authorized, execution_allowed |
| int | feature_count |
| Optional[str] | feature_schema_hash, artifact_version, data_as_of |
| list[str] | logs |
### MT5 file exchange
mt5/bridge.py writes schema 1.0 as newline-delimited key=value records via atomic replacement in the MT5 common files directory. The Expert Advisor reads dexter_signal.txt and returns dexter_result.txt. Match the response to the originating signal_id.
SignalPayload fields: schema_version, signal_id, timestamp_utc, symbol, timeframe, decision, p_up, p_down, recommended_volume, entry_session, exit_session, expiration, research_status, validation_status, execution_authorized.
ExecutionResult fields: schema_version, signal_id, timestamp_utc, symbol, decision, executed, order_ticket, fill_price, fill_volume, error_code, error_message, demo_account.
Gate 4 acceptance: compare the Python decision, recommended lot size and session dates with decision, recommended_volume, entry_session and exit_session in the bridge payload. Confirm rejected or expired signals do not create a demo order. Record the returned signal ID, execution status, fill or rejection and demo-account flag. The Python feature schema hash belongs to the inference record.