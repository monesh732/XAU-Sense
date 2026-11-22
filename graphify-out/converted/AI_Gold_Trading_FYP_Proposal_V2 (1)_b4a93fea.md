<!-- converted from AI_Gold_Trading_FYP_Proposal_V2 (1).docx -->

FINAL YEAR PROJECT TITLE

AI-Based Gold Trading Decision-Support System with Risk-Aware Prediction and MetaTrader 5 Integration

Final Year Project Proposal

Supervisor

Mr. Zahid Yousif

Submitted by

Monesh Kumar

2312119

Mahaindar Kumar

2312118

Date of Submission: 11-Sep-2026

Department of Computer Science

2026



1. Introduction

1.1 Background and Proposed System

Gold is a widely monitored financial asset whose short-term behaviour is influenced by price momentum, volatility, currency movements, interest-rate conditions, equity-market conditions and commodity relationships. Recent research demonstrates that machine-learning models can use historical gold prices and external market or macroeconomic variables to forecast gold prices, while separate studies have shown that machine-learning models can forecast gold-futures volatility. [1], [3], [4]

The proposed project is an AI-based gold trading decision-support system rather than a guaranteed-profit trading bot. The study is restricted to XAUUSD on the Daily (D1) timeframe. Its primary prediction target is 3-day future direction: at the end of day t, the system predicts whether the XAUUSD closing price after three trading days will be higher than the closing price at t. The prediction module therefore performs binary direction classification rather than unrestricted price or return forecasting.

The system combines the market prediction probability with a separate volatility-based risk estimate. These outputs are passed to a transparent decision engine that generates Buy, Sell or Hold recommendations subject to prediction-confidence thresholds, volatility conditions, maximum exposure and a per-trade risk budget. The core research is evaluated through two controlled comparisons: (A) XAUUSD technical features only and (B) XAUUSD technical features plus selected external market indicators. A second comparison evaluates a prediction-only strategy against the proposed risk-aware strategy using chronological walk-forward backtesting, transaction-cost assumptions and strategy-level metrics such as Sharpe ratio, Sortino ratio and maximum drawdown.

1.2 Research Questions

Can machine-learning models predict the 3-day-ahead direction of XAUUSD on the Daily (D1) timeframe using XAUUSD technical features?

Do selected external market indicators (DXY, VIX, US 10-Year Treasury yield, S&P 500 and Silver) improve 3-day-ahead XAUUSD direction prediction compared with XAUUSD technical features alone?

Does a separate volatility-based risk layer reduce maximum drawdown and improve risk-adjusted performance compared with prediction-only trading decisions under walk-forward backtesting?

Which required model—Logistic Regression, Random Forest or XGBoost—provides the best balance of predictive performance, interpretability and computational cost for the proposed decision-support system?

1.3 Literature Review and Research Gap

The selected literature falls into four closely related groups. First, gold-specific prediction studies use tree-based models, LSTM variants and hybrid deep networks to forecast prices. Cohen and Aiche found that lagged global equity indices, VIX, commodity futures and bond yields can contribute to gold-price prediction, with GBRT and XGBoost providing useful performance. [1] Other gold studies report strong results from LSTM, Bi-LSTM, GRU and hybrid CNN-LSTM architectures, showing that nonlinear and sequential models can capture patterns in gold prices. [5]-[8] More recent work continues to improve gold forecasting through feature selection and hyperparameter optimization. [9], [10]

Second, gold-volatility research treats volatility as a separate forecasting problem. Song et al. found that adding HAR-QR information to technical indicators improved gold-futures volatility forecasting and that LightGBM performed best among the tested machine-learning models. [3] Feng et al. similarly reported strong out-of-sample performance from GBDT models for Chinese precious-metals futures and used XGBoost with SHAP to explain feature contributions. [4] These studies motivate a separate risk layer rather than treating price prediction as a complete trading solution.

Third, broader financial-trading studies show that forecasting and actual decision automation are not identical tasks. A systematic review of 143 AI-financial-trading studies found that only 16% of the selected studies fully automated the trading process. [2] Deep reinforcement-learning studies demonstrate that an integrated decision engine can produce Buy/Sell/Hold actions, but such systems can be substantially more complex than a transparent student-scale rules-based risk layer. [14] Fourth, explainability studies emphasize that SHAP, feature importance and related XAI techniques are valuable when financial models are used for decision support and risk-sensitive applications. [15]

The selected literature therefore leaves a focused technical opportunity for this FYP. Gold-price studies generally optimize prediction accuracy, volatility studies generally forecast risk as a separate target, and automated trading studies often use complex reinforcement learning. The 2026 study by Velez Flores et al. is particularly informative because its sales-timing backtest found that calibrated price information alone did not produce a reliable trading edge. [11] This project will address the gap by experimentally testing whether a transparent volatility-based risk layer adds value to a gold direction predictor. The contribution is the controlled comparison of technical-only versus technical-plus-external features and prediction-only versus risk-aware decisions under strict time-ordered out-of-sample evaluation, not merely another gold-price predictor.



Literature Comparison Table

The following table compares 15 relevant research papers selected for this proposal. The final column is framed as the limitation or open gap relevant to the proposed FYP, based on what each study actually evaluates.

Author/Year

Problem

Dataset

Method/Model

Results

Limitations / Research Gap

Cohen & Aiche (2023) [1]

Gold-price forecasting

Gold price plus global stock indices, VIX, commodities and 10-year bond yields

GBRT, XGBoost and related ML models

GBRT/XGBoost useful for gold prediction; lagged market variables matter

Focuses on price prediction; does not evaluate a separate risk-aware Buy/Sell/Hold layer with strategy-level risk metrics.

Dakalbab et al. (2024) [2]

AI in financial trading

143 reviewed studies (2015-2023)

Systematic literature review of 40 AI techniques

Technical analysis more common; only 16% fully automate trading

Shows the gap between AI prediction/research and complete trading automation; does not provide a gold-specific integrated solution.

Song et al. (2025) [3]

Gold-futures volatility forecasting

Gold futures

HAR-QR inputs + technical indicators + ML incl. LightGBM

Adding HAR-QR improved forecasting; LightGBM performed best

Addresses volatility forecasting, not the downstream comparison of risk-aware versus prediction-only trading decisions.

Feng, Huang & Zheng (2025) [4]

Precious-metals futures volatility

Shanghai gold and silver futures

GBDT family, XGBoost, forward rolling, TreeSHAP

GBDT models strong; XGBoost + SHAP used for interpretation

Focuses on volatility forecasting and feature contributions; no explicit risk-constrained trading decision engine.

Yurtsever (2021) [5]

Gold-price forecasting

Gold, crude oil, exchange-rate, stock index and interest indicators (2001-2021)

LSTM, Bi-LSTM, GRU

LSTM reported best error metrics among tested deep models

Prediction accuracy is the main focus; no integrated trading-risk evaluation.

Santika, Sa'adah & Yunanto (2021) [6]

Gold-price prediction

Gold-price time series

CNN-LSTM

Hybrid CNN-LSTM used for gold-price prediction

Primarily a forecasting model; does not test whether risk controls improve strategy-level outcomes.

Hansun & Suryadibrata (2021) [7]

Gold price during COVID-19

4,219 training and 1,055 test records

Three-layer LSTM

LSTM used to predict gold price during COVID-19; RMSE/MAPE reported

Single deep-learning approach and event-specific setting; no risk-aware trading module or broad model comparison.

Synthesis: The first seven studies demonstrate that gold-price prediction can benefit from both tree-based and recurrent deep-learning models, but their evaluation is mainly prediction-centric. They provide strong evidence for using market indicators, lagged variables and sequence models, while leaving the practical question of how prediction uncertainty should affect exposure and trading decisions largely open. [1], [5]-[8]



Literature Comparison Table (continued)

Author/Year

Problem

Dataset

Method/Model

Results

Limitations / Research Gap

Zhang et al. (2022) [8]

Gold and Bitcoin price prediction

Daily gold and Bitcoin prices, 2016-2021

Wavelet denoising + optimized LSTM-P

LSTM-P outperformed conventional LSTM/time-series baselines

Improves forecasting accuracy but does not explicitly translate uncertainty into exposure limits or risk-adjusted strategy performance.

Li (2024) [9]

Gold-price forecasting

Historical gold data with market/economic factors

XGBoost

Assesses predictive power and stability of XGBoost

Strong single-model baseline, but no separate volatility layer or prediction-only versus risk-aware trading experiment.

Amini & Kalantari (2024) [10]

Gold closing-price prediction

Daily gold prices from 1978-2021

CNN, LSTM, Bi-LSTM and hybrid CNN-Bi-LSTM + grid search

CNN-Bi-LSTM achieved strong test performance and captured extreme values

Complex hybrid deep model optimizes price forecasting rather than a transparent risk-aware trading policy.

Panahi & Lahmiri (2026) [11]

Gold-price forecasting for mining planning

Historical gold-price series

BPNN, CNN, LSTM, Bi-LSTM, GRU, Bi-GRU + RFE + Optuna

BPNN performed best on reported RMSE/MAE/MAPE; Optuna improved most models

Targets mining resource planning, not trading strategy robustness or risk-aware position control.

Suan, Anbananthen & Kanan (2026) [12]

Gold-price forecasting / inflation hedging

Monthly Malaysian gold-price and macroeconomic data, 2009-2024

RF, XGBoost, GBM, LightGBM, LSTM, GRU + Optuna

Optimized GBM achieved best reported RMSE/R² on complete features

Monthly/static setting limits direct transfer to short-horizon trading; no risk-layer comparison.

Velez Flores et al. (2026) [13]

Gold-price forecasting and sales timing

Monthly gold and macro-financial data; 2015-2026 source period

Ridge, Elastic Net, Bayesian Ridge, PCA factors + temporal validation; sales-timing backtest

Best model had low test MAPE, but sales-timing backtest showed calibrated price information alone did not yield a reliable trading edge

Very close to decision support, but the study does not isolate a separate volatility-driven risk-control layer as the core intervention tested here.

Ansari et al. (2022) [14]

Automated stock-market trading

Multiple stock/market datasets including Tesla, IBM, Amazon, CSCO, SSE, NIFTY 50 and a commodity fund

Deep reinforcement learning; GRU forecasting network + DRL trading agent

Combines forecasting and automated Buy/Sell/Hold decisions; evaluates through backtesting

Provides an end-to-end automated trading framework, but uses a more complex DRL architecture and targets stocks/indices rather than a transparent gold-specific volatility-risk layer.

Černevičienė & Kabašinskas (2024) [15]

Explainable AI in finance

138 reviewed articles

Systematic review of XAI, SHAP, feature importance and rule-based methods

Shows explainability is important for trustworthy financial AI; SHAP widely used

General finance review rather than a gold-specific prediction-to-trading pipeline.

Research-gap synthesis

Research-gap synthesis: Gold-volatility studies provide evidence that volatility can be forecast separately [3], [4]; broader trading studies show that end-to-end automation often relies on more complex reinforcement-learning frameworks [14]; and XAI reviews show the importance of transparent feature-level explanations in finance [15]. The 2026 gold study by Velez Flores et al. also reports that calibrated price information alone did not create a reliable trading edge in its sales-timing experiment [11]. Taken together, the literature supports testing a simpler, transparent alternative: a 3-day XAUUSD direction predictor, a separate volatility-risk layer, explicit Buy/Sell/Hold rules, and a direct prediction-only versus risk-aware comparison under walk-forward backtesting.



2. Objectives

2.1 Project-Specific Objectives

To develop and compare Logistic Regression, Random Forest and XGBoost models for predicting 3-day-ahead XAUUSD direction on the Daily (D1) timeframe.

To conduct a controlled feature experiment comparing XAUUSD technical features alone with XAUUSD technical features plus selected external indicators: DXY, VIX, US 10-Year Treasury yield, S&P 500 and Silver.

To develop a transparent volatility-based risk assessment module that estimates the current risk state and controls trade exposure through explicit risk constraints.

To integrate prediction probability and risk state into a transparent Buy/Sell/Hold decision engine and evaluate prediction-only versus risk-aware strategies using walk-forward backtesting, transaction costs, maximum drawdown and risk-adjusted performance metrics.

2.2 Objective-SDG/Industry 5.0 Alignment

Project Specific Objective

Primary UN SDG

Alignment

Industry 5.0 Dimension

Mechanism & Expected Impact

Objective 1: Develop short-horizon gold prediction models.

SDG 9: Industry, Innovation & Infrastructure (Target 9.5)

Innovation and technological capability through applied AI experimentation.

Human-centricity

Converts complex time-series information into understandable predictive evidence that can support a human decision maker.

Objective 2: Conduct a controlled feature experiment comparing XAUUSD technical features with technical features plus selected external market indicators.

SDG 9: Industry, Innovation & Infrastructure (Target 9.5)

Supports technological innovation by experimentally evaluating whether additional market information improves AI-based prediction.

Innovation

Tests whether DXY, VIX, US 10-Year Treasury yield, S&P 500 and Silver provide measurable incremental predictive value beyond XAUUSD technical features alone.

Objective 3: Build a transparent volatility-based risk-aware decision engine.

SDG 8: Decent Work & Economic Growth (Target 8.2)

Supports technology-assisted financial analysis through explicit risk assessment and disciplined decision rules.

Resilience

Introduces volatility-aware exposure controls and explicit risk constraints so the system is less dependent on a single prediction signal during unstable market conditions.

Objective 4: Evaluate prediction-only versus risk-aware strategies.

SDG 12: Responsible Consumption & Production (Target 12.5)

Encourages disciplined, evidence-based evaluation and reduces methodological waste caused by misleading backtests.

Sustainability

Promotes responsible experimentation by evaluating risk-adjusted performance, drawdown and transaction costs instead of relying only on raw predictive accuracy.

3. Problem Description

Machine-learning systems for financial markets often focus on predicting future price or market direction, but a useful trading decision depends on more than prediction accuracy. Gold prices can move under changing volatility, macroeconomic conditions and market relationships, so a signal that is statistically accurate can still lead to excessive exposure, large drawdowns or poor net performance after transaction costs. Gold-specific studies demonstrate useful price and volatility forecasting capabilities, while broader AI-trading research shows that prediction and complete trading automation are separate research problems. [1]-[4]

The proposed FYP addresses this problem for one fixed setting: XAUUSD on the Daily timeframe, with a 3-day future-direction target. It will test whether selected external market indicators add predictive value beyond XAUUSD technical features and whether a separate volatility-based risk layer improves strategy robustness. The system therefore does not attempt to guarantee profitability; instead, it measures whether risk-aware decisions reduce drawdown and improve risk-adjusted performance compared with prediction-only signals on unseen historical periods.

4. Methodology

4.1 Proposed Method

The project will follow an experimental quantitative workflow centered on XAUUSD at the Daily (D1) timeframe. The primary prediction target is defined as y_t = 1 if Close_(t+3) > Close_t, and y_t = 0 otherwise. The model uses only information available at or before the prediction timestamp t. A daily signal is generated only after the D1 candle for day t has closed; any simulated position is entered at the next available trading session/open (t+1), with documented transaction costs and conservative slippage. The study will use chronological train/validation/test partitions and expanding or rolling walk-forward evaluation so that future observations are never used during feature construction, preprocessing, model fitting, hyperparameter selection or decision generation.

4.2 Data Source Specification

4.3 Data Processing and Feature Engineering

The following data hierarchy is frozen for implementation. Exact provider identifiers will be recorded in the project repository before Gate 1. All timestamps will be normalized to UTC, and every variable will be checked for information availability at the prediction timestamp.

XAUUSD — Source: selected MetaTrader 5 broker historical feed; Frequency: Daily (D1); Timezone: broker timestamps normalized to UTC; Missing-data rule: duplicates removed and missing observations documented before Gate 1.

DXY — Source: Yahoo Finance historical market data (ticker: DX-Y.NYB), subject to final availability and academic-use verification before Gate 1; Frequency: Daily; Timezone: UTC/aligned by market date; Missing-data rule: mandatory feature, no future-value backfilling.

VIX — Source: Yahoo Finance historical market data (ticker: ^VIX), subject to final availability and academic-use verification before Gate 1; Frequency: Daily; Timezone: UTC/aligned by market date; Missing-data rule: mandatory feature, availability timestamp checked before use.

US 10-Year Treasury yield — Source: FRED DGS10 or documented equivalent; Frequency: Daily; Timezone: UTC/observation date; Missing-data rule: mandatory feature with documented missing-date treatment.

S&P 500 — Source: Yahoo Finance historical market data (ticker: ^GSPC), subject to final availability and academic-use verification before Gate 1; Frequency: Daily; Timezone: UTC/aligned by market date; Missing-data rule: recommended feature, availability checked at prediction time.

Silver — Source: Yahoo Finance historical market data (ticker: SI=F), subject to final availability and academic-use verification before Gate 1; Frequency: Daily; Timezone: UTC/aligned by market date; Missing-data rule: recommended feature, availability checked at prediction time.

Align timestamps and market calendars; remove duplicates and handle missing values consistently.

Create leakage-safe technical features including log/percentage returns, lagged returns, moving averages, momentum, RSI, MACD, ATR and rolling volatility.

Run Experiment A using XAUUSD technical features only, then Experiment B by adding DXY, VIX, US 10-Year Treasury yield, S&P 500 and Silver.

Apply missing-data rules consistently and document the treatment of non-overlapping market holidays or unavailable observations; no future value will be backfilled into an earlier prediction timestamp.

Perform explicit leakage checks to verify that every input feature at time t is derived only from information available at or before t.

4.4 Algorithms and Models

4.5 Data Leakage Prevention

At prediction time t, every feature must represent information that was actually available at or before t. Future gold prices, future external indicators, future returns and future volatility are prohibited from feature construction, normalization, model fitting, hyperparameter selection and decision generation. The 3-day future close is used only to construct the training label. Leakage checks will be implemented at Gate 1 and repeated before final model freezing.

Required baseline: Logistic Regression for binary direction classification.

Required nonlinear baseline: Random Forest.

Primary nonlinear model: XGBoost. Optional extensions are LightGBM and LSTM only if all required experiments are complete; they will not expand the approved project scope.

Risk model: transparent rolling/realized volatility as the baseline risk estimator. A separate machine-learning volatility model is optional only if data quality and schedule permit.

4.6 Risk-Aware Decision Engine

The prediction output and risk estimate will be combined using explicit, transparent rules. Signals are generated after the D1 candle closes, and simulated trades are entered at the next available trading session/open so that the execution price is not taken from information unavailable at decision time. A Buy decision requires the probability of an upward 3-day move to exceed the selected confidence threshold and the risk state to be acceptable. A Sell decision requires the probability of a downward 3-day move to exceed the selected confidence threshold and the risk state to be acceptable. Otherwise the engine issues Hold. High volatility can reduce exposure or force Hold. The engine also enforces maximum position exposure and a per-trade risk budget. Stop-loss/take-profit rules will be evaluated consistently as configurable strategy components. Thresholds will be determined using training/validation data and frozen before final test/deployment.

4.7 Evaluation and Backtesting

Use expanding or rolling walk-forward evaluation with chronological training, validation and unseen test windows.

Compare a prediction-only strategy against the proposed risk-aware strategy on exactly the same unseen test periods.

Include documented transaction-cost assumptions and, where feasible, a conservative slippage assumption.

Report predictive metrics for the 3-day direction classifier: accuracy, precision, recall, F1-score and ROC-AUC.

Report trading metrics: cumulative return, annualized return, Sharpe ratio, Sortino ratio, maximum drawdown, realized volatility, win rate, profit factor and transaction-cost-adjusted return.

Conduct ablation tests for the external-indicator group and the risk layer to determine whether each component provides measurable incremental value.

4.8 Proposed System Workflow / Architecture

4.9 Implementation Gates

Gate 1 — Data: XAUUSD and external datasets verified; timestamps and market calendars aligned; missing-data rules documented; leakage checks passed. Gate 2 — Prediction: Logistic Regression, Random Forest and XGBoost completed; walk-forward validation established; technical-only versus technical-plus-external experiment completed. Gate 3 — Strategy: prediction-only and risk-aware backtests completed on the same unseen periods; costs, drawdown, risk-adjusted metrics and ablations reported. Gate 4 — Deployment: only after research results are frozen will the project implement Python inference, MQL5 integration and MT5 demo-account testing.



Figure 1. Proposed end-to-end workflow from XAUUSD D1 data collection through leakage-safe preprocessing, prediction, risk-aware decision making, walk-forward evaluation and final MT5 demo deployment.

5. Project Scope

5.1 Included

The primary instrument is fixed as XAUUSD and the primary timeframe is fixed as Daily (D1).

The prediction target is fixed as 3-day future direction: 1 when Close_(t+3) > Close_t and 0 otherwise.

Experiment A uses XAUUSD technical features only; Experiment B adds DXY, VIX, US 10-Year Treasury yield, S&P 500 and Silver.

The system includes a separate volatility-based risk layer, transparent Buy/Sell/Hold decision rules, historical walk-forward backtesting and an experimental dashboard.

MT5 integration is included as a deployment demonstration on a demo account after the research model and strategy have been frozen.

5.2 Excluded

High-frequency, intraday or ultra-low-latency trading; the research timeframe remains XAUUSD D1.

Uncontrolled or unsupervised real-money trading. The formal deployment test will use an MT5 demo account; after successful demo validation, limited real-account validation may be considered only with supervisor/university approval and appropriate financial-risk controls.

Guaranteed-profit claims, regulated investment-advisory functionality or recommendations presented as financial advice.

Proprietary institutional datasets, complex multi-asset portfolio optimization, large-scale reinforcement-learning agents and uncontrolled feature expansion unless explicitly approved as future work.

5.3 Assumptions and Limitations

Historical data is sufficiently complete and the selected providers allow academic use.

Transaction costs and slippage can only be approximated unless reliable market-specific cost data are available.

Past backtest performance does not guarantee future profitability.

The project is limited to a student-scale research prototype and will report uncertainty and limitations rather than presenting results as financial advice.

6. Feasibility Study

6.1 Project Schedule

The project is feasible within a 16-week FYP schedule because the core methodology prioritizes classical machine learning and gradient boosting, while deep learning is optional. The development plan is staged so that a working baseline and complete backtesting pipeline exist before dashboard polishing.

Period

Major Task

Main Activities / Deliverable

W1-2

Gate 0: Scope & literature

Freeze XAUUSD D1, 3-day direction target, research questions and boundaries; finalize literature review and gap.

W3-4

Gate 1: Data

Acquire XAUUSD and external data; complete Data Source Specification; align timestamps/calendars; verify missing-data and leakage controls.

W5-6

Gate 2: Prediction baseline

Implement Logistic Regression, Random Forest and XGBoost; establish walk-forward validation; complete Experiment A.

W7-8

Gate 2: Feature experiment

Complete Experiment B with DXY, VIX, US10Y, S&P500 and Silver; tune required models using validation data; perform SHAP analysis.

W9-10

Gate 3: Risk layer

Implement rolling/realized volatility risk estimator; determine validation-based thresholds; implement exposure and risk-budget rules.

W11-12

Gate 3: Strategy evaluation

Run prediction-only vs risk-aware walk-forward backtests; include costs/slippage; calculate trading metrics and ablations.

W13

Gate 4: Model freeze

Finalize research results; freeze model, thresholds and risk rules; document limitations; prepare deployment package.

W14

Gate 4: Python inference

Separate research code from production inference; implement feature generation, prediction, risk calculation and decision API.

W15

Gate 4: MQL5/MT5 demo

Integrate Python outputs with MQL5; execute controlled MT5 demo-account tests; verify safeguards. Any limited real-account validation remains optional and requires supervisor/university approval.

W16

Final validation & report

End-to-end validation, error analysis, documentation, final demo and FYP report refinement.

6.2 Major Risks and Mitigation

Risk

Level

Mitigation Strategy

Data leakage / look-ahead bias

High

Chronological preprocessing, timestamp checks, feature-availability tests, walk-forward evaluation and code review.

Data source / timestamp mismatch

High

Freeze source specification, normalize timestamps to UTC, document calendars and missing-data rules before Gate 1.

Overfitting

High

Simple baselines, limited feature groups, validation-only tuning, walk-forward testing and ablation analysis.

Non-stationary market behaviour

High

Expanding/rolling evaluation and performance reporting across multiple unseen market periods.

Backtest optimism

High

Transaction costs, conservative slippage, same test periods for both strategies and explicit limitations.

Strategy-rule overfitting

High

Set confidence/risk thresholds using training/validation data only; freeze all parameters before final test/deployment.

Computation/time constraints

Medium

Prioritize Logistic Regression, Random Forest and XGBoost; keep LightGBM/LSTM optional.

MT5 integration delay

Medium

Complete research and freeze model before deployment; use a separate Python inference layer and MQL5 integration test.

6.3 Resource Requirements

Hardware: laptop/PC with at least 8-16 GB RAM; the required models are CPU-friendly. A GPU is optional and may only be useful for the optional LSTM extension.

Software: Python 3.x, Jupyter Notebook or VS Code, Git/GitHub.

Core libraries: pandas, NumPy, scikit-learn, XGBoost, optional LightGBM, Matplotlib/Plotly; SHAP for model explanation; PyTorch or TensorFlow/Keras only if the optional LSTM baseline is implemented.

Storage: CSV/Parquet files and optionally SQLite/PostgreSQL for structured experiment data.

7. Solution Application Areas

FinTech and financial analytics: a prototype decision-support tool for evaluating gold-market signals and risk states.

Retail-investor education: a research-oriented dashboard that demonstrates why a market prediction should be combined with risk controls.

Academic research: a reproducible environment for comparing prediction models, risk rules and time-series backtesting choices.

Bullion and commodity-analysis prototypes: scenario analysis and historical evaluation of gold-market signals without direct real-money execution.

Potential users include students, researchers, financial analysts and developers of educational or experimental FinTech tools. The proposed system is intentionally framed as decision support, not regulated investment advice or an autonomous real-money trading service.

8. Tools / Technology

Category

Planned Tool / Technology

Programming Language

Python

Data Processing

pandas, NumPy

Machine Learning

scikit-learn, XGBoost, LightGBM

Deep Learning (Optional)

PyTorch or TensorFlow/Keras

Explainability

SHAP and built-in feature importance

Visualization

Matplotlib, Plotly

Research / Experimentation

Jupyter Notebook for exploration, training, backtesting and visualization; Python modules/scripts for reproducible experiments.

Backend / Dashboard

Streamlit for lightweight prototype; FastAPI only if needed for the frozen Python inference service.

Storage

CSV/Parquet; optional SQLite/PostgreSQL

Version Control

Git and GitHub

Data Sources

Primary: MetaTrader 5 broker historical XAUUSD D1 feed. External: Yahoo Finance historical market data for DXY, VIX, S&P 500 and Silver, with FRED DGS10 for the US 10-Year Treasury yield; final availability and academic-use verification will be completed before Gate 1.

Deployment

MetaTrader 5 + MQL5 demo-account integration after model freeze

9. Expertise of the Team Members

9.1 Monesh Kumar (2312119)

Relevant knowledge: Data Science, Machine Learning / Artificial Intelligence, Python programming, data analysis and software development.

Technical skills: Python, pandas, NumPy, scikit-learn, data preprocessing, model evaluation and visualization.

Previous/project experience: academic work involving Python-based data analysis and machine-learning experimentation.

Primary responsibility: data acquisition and preprocessing, feature engineering, prediction-model development, evaluation and literature-based experimental analysis.

Project interest: machine learning, data science and AI applications to real-world prediction problems.

9.2 Mahaindar Kumar (2312118)

Relevant knowledge: Artificial Intelligence, database concepts, software engineering and web development.

Technical skills: Python, SQL/database handling, API integration, dashboard development, Git/GitHub and software testing.

Previous/project experience: academic software and web-development tasks with interest in intelligent systems.

Primary responsibility: back-end/API integration, dashboard, data presentation, system integration, testing and experiment logging.

Project interest: AI-enabled applications, web systems and practical deployment of data-driven decision-support tools.

Both team members will jointly review the research questions, model assumptions, experiment results and limitations so that either member can explain the complete methodology during supervision meetings and final evaluation.

10. Milestones

Milestone

Major Task

Sub-tasks / Deliverable

M1

Scope & research definition

Freeze title, XAUUSD D1, 3-day direction target, research questions, objectives and boundaries.

M2

Literature and gap

Finalize literature comparison and focused research-gap statement.

M3

Gate 1: Data pipeline

Freeze Data Source Specification; collect, clean, align data; verify leakage controls.

M4

Gate 2: Prediction baselines

Implement Logistic Regression, Random Forest and XGBoost; establish walk-forward validation.

M5

Feature experiment

Complete technical-only vs technical-plus-external experiments; select/finalize predictor and SHAP analysis.

M6

Gate 3: Risk module

Implement rolling/realized volatility risk estimator, thresholds and exposure rules.

M7

Decision engine

Integrate prediction probability + risk state into Buy/Sell/Hold rules.

M8

Gate 3: Backtesting & ablation

Compare prediction-only vs risk-aware strategies with costs, slippage and ablations.

M9

Gate 4: Model freeze & Python inference

Freeze model and strategy parameters; separate research code from inference/API code.

M10

Gate 4: MQL5/MT5 demo & final validation

Integrate with MQL5/MT5 demo, test safeguards, validate the end-to-end workflow and prepare final report/demo. Any limited real-account validation is optional and subject to supervisor/university approval.

11. Project Contribution

11.1 Society / Target Users

The project provides a transparent educational example of how AI predictions should be combined with risk considerations rather than interpreted as guaranteed trading advice. It can help students and non-specialist users understand the difference between predictive accuracy and actual strategy performance.

11.2 Industry

For FinTech and commodity-analysis prototypes, the project demonstrates an interpretable architecture in which prediction, volatility assessment and decision rules are separate components. This separation can make experiments easier to audit, compare and modify.

11.3 Academic / Research Field

The main academic contribution is an experimental comparison of prediction-only and risk-aware XAUUSD strategies under strict time-series evaluation. The study will separately test whether selected external indicators improve 3-day direction prediction and whether the volatility-based risk layer improves strategy robustness through lower drawdown or better risk-adjusted performance. The evaluation will use out-of-sample metrics, transaction costs, maximum drawdown, risk-adjusted returns and ablation tests.

11.4 Technical Contribution

The final prototype will combine: (1) leakage-safe XAUUSD D1 data processing, (2) 3-day direction prediction, (3) a controlled technical-only versus external-indicator feature experiment, (4) a separate volatility/risk state, (5) transparent Buy/Sell/Hold rules, (6) walk-forward backtesting, (7) interpretable model outputs, and (8) deployment through a frozen Python inference layer and MQL5/MT5 demo integration. The contribution is not a promise of profit; it is a measurable test of whether risk-aware integration improves robustness compared with prediction-only signals.

12. References

[1] G. Cohen and A. Aiche, “Forecasting gold price using machine learning methodologies,” Chaos, Solitons & Fractals, vol. 175, part 2, 114079, 2023. DOI: 10.1016/j.chaos.2023.114079. [DOI / Source]

[2] F. Dakalbab, M. Abu Talib, Q. Nasir, and T. Saroufil, “Artificial intelligence techniques in financial trading: A systematic literature review,” Journal of King Saud University - Computer and Information Sciences, vol. 36, art. 102015, 2024. DOI: 10.1016/j.jksuci.2024.102015. [DOI / Source]

[3] Y. Song, J. Pei, Y. Li, and Y. Song, “Gold Futures Volatility Forecasting Based on HAR-QR and Machine Learning Model,” in Artificial Intelligence and Human-Computer Interaction: Proceedings of ArtInHCI 2024, 2025. DOI: 10.3233/FAIA250131. [DOI / So1urce]

[4] L. Feng, D. Huang, and Y. Zheng, “Forecasting Volatility in China’s Precious Metals Futures: Integrating Gradient Boosting Decision Trees with Interpretability Tools,” China Journal of Econometrics, vol. 5, no. 2, pp. 584-614, 2025. DOI: 10.12012/CJoE2024-0156. [DOI / Source]

[5] M. Yurtsever, “Gold Price Forecasting Using LSTM, Bi-LSTM and GRU,” Avrupa Bilim ve Teknoloji Dergisi, no. 31, pp. 341-347, 2021. DOI: 10.31590/ejosat.959405. [DOI / Source]

[6] I. W. K. G. Santika, S. Sa’adah, and P. E. Yunanto, “Gold price prediction using Convolutional Neural Network-Long Short-Term Memory (CNN-LSTM),” Kinetik, vol. 6, no. 3, 2021. DOI: 10.22219/kinetik.v6i3.1253. [DOI / Source]

[7] S. Hansun and A. Suryadibrata, “Gold Price Prediction in COVID-19 Era,” International Journal of Computational Intelligence in Control, vol. 13, no. 2, 2021. [DOI / Source]

[8] X. Zhang, L. Zhang, Q. Zhou, and X. Jin, “A Novel Bitcoin and Gold Prices Prediction Method Using an LSTM-P Neural Network Model,” Computational Intelligence and Neuroscience, vol. 2022, art. 1643413, 2022. DOI: 10.1155/2022/1643413. [DOI / Source]

[9] Y. Li, “Predicting the Gold Price Based on XGBoost,” in Proceedings of the 1st International Conference on E-commerce and Artificial Intelligence (ECAI), vol. 1, pp. 355-359, 2024. DOI: 10.5220/0013230700004568. [DOI / Source]

[10] A. Amini and R. Kalantari, “Gold price prediction by a CNN-Bi-LSTM model along with automatic parameter tuning,” PLOS ONE, vol. 19, no. 3, e0298426, 2024. DOI: 10.1371/journal.pone.0298426. [DOI / Source]

[11] A. Panahi and S. Lahmiri, “Neural-Networks-Based Gold Price Forecasting with Recursive Feature Elimination and Optuna Tuning,” Algorithms, vol. 19, no. 7, 547, 2026. DOI: 10.3390/a19070547. [DOI / Source]

[12] J. S. P. Suan, K. S. M. Anbananthen, and R. K. Kanan, “Gold Price Forecasting Using Machine Learning Models with Hyperparameter Optimization for Inflation Hedging,” Emerging Science Journal, vol. 10, no. 3, pp. 1473-1490, 2026. DOI: 10.28991/ESJ-2026-010-03-016. [DOI / Source]

[13] A. V. Velez Flores et al., “Predictive Model Based on Machine Learning to Determine Gold Price Fluctuation and Improve Trading Decisions,” Journal of Risk and Financial Management, vol. 19, no. 7, 533, 2026. DOI: 10.3390/jrfm19070533. [DOI / Source]

[14] Y. Ansari, S. Yasmin, S. Naz, H. Zaffar, Z. Ali, J. Moon, and S. Rho, “A Deep Reinforcement Learning-Based Decision Support System for Automated Stock Market Trading,” IEEE Access, vol. 10, pp. 127469-127501, 2022. DOI: 10.1109/ACCESS.2022.3226629. [DOI / Source]

[15] J. Černevičienė and A. Kabašinskas, “Explainable artificial intelligence (XAI) in finance: a systematic literature review,” Artificial Intelligence Review, vol. 57, art. 216, 2024. DOI: 10.1007/s10462-024-10854-8. [DOI / Source]

Signal timing and simulated execution rule: The model generates the D1 signal only after day t closes. Backtested positions are entered at the next available trading session/open (t+1), with transaction costs and conservative slippage applied consistently.