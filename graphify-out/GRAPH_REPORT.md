# Graph Report - FYP  (2026-11-21)

## Corpus Check
- 80 files · ~100,309 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 133 file(s) not represented in the graph (top: .csv 93, .joblib 26, (none) 13)
- WARNING: 133 of 284 files seen (47%) have no supported extractor and are missing from this graph entirely. It may look complete while representing only part of the codebase.

## Summary
- 2362 nodes · 3650 edges · 200 communities (168 shown, 32 thin omitted)
- Extraction: 99% EXTRACTED · 1% INFERRED · 0% AMBIGUOUS · INFERRED: 42 edges (avg confidence: 0.85)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- numpy
- macro_f1_comparison.py
- robust_validation.py
- optimize.py
- baseline_evaluation.py
- ROC and Inference Monitoring
- Data Loading
- preprocess.py
- Research Integrity Audit
- Feature Importance
- Temporal Data Integrity
- Memory Monitoring
- Leakage Audit
- Feature Outliers
- Evaluation Inventory
- Feature Correlations
- Baseline Discrepancies
- h1_to_d1
- Landing Page Copy
- Final Research Report
- Market Regime Evaluation
- External Data Downloads
- Model Improvement Overview
- evaluate.py
- Feature Dictionary
- External Feature Engineering
- models.py
- outputs/results/fold_results.csv
- run_evaluation.py
- Metrics available in the saved result tables
- model_evaluation.py
- 1. Missing Values per Feature
- Metric definitions
- Project Inspection Report — D1 Gold Trading FYP
- create_charts.py
- 2. Aggregate Comparison (best model per configuration)
- D1 Three-Day-Ahead Direction Prediction — Model Evaluation Report
- Experiment B (External Indicators)
- Project Inspection — D1 Gold Trading Decision-Support System
- Feature list (TECH_FEATURES, 31 columns)
- TestFeatureEngineering
- feature_validation.py
- Configs
- 2.2 Baseline Comparison
- Graphs
- Graphs
- Regime Analysis — D1 Gold Direction Prediction
- Final Validation Report — D1 Gold Direction Prediction
- 4. Holm-Bonferroni Multiple-Testing Correction
- run_walk_forward_experiment_b()
- Experiment-specific result CSVs
- Data Quality Audit — D1 Gold Trading Decision-Support System
- Baseline Analysis — D1 Gold Trading Direction Prediction
- 1. Aggregate Results (mean ± std across 3 folds)
- TestOHLCAggregation
- TestDataDimensions
- Installation
- Graphs
- Graphs
- Graphs
- Consolidated performance summary (pooled A + B, n = 1200)
- 10. Summary Table
- Pipeline stages
- Feature Importance (Random Forest, G6 combined)
- D1 Gold Trading FYP — Model Evaluation & Visualization Module
- outputs/results/pooled_predictions.joblib
- Feature files (features_experiment_A.csv, features_experiment_B.csv)
- 10. Output Files
- TestPipelineIntegration
- 1. Data Sources
- 6. Missing External-Market Observations
- 1. Feature Groups Constructed
- E. Data quality
- Experiment B (Technical + External)
- What Is Correct
- Data Quality
- A. Target correctness
- Research 1 — Dael, Fares (2026)
- TestTargetGeneration
- TestTimestampHandling
- TestLeakagePrevention
- Software dependencies
- Jan–Mar 2026 Price Cluster (the "unusual" cluster)
- External features (EXT_FEATURES, 14 columns — us10y absent in practice)
- Controlled Model Optimization Report — D1 Gold Direction Prediction
- 2. Performance by Regime (best model per regime)
- Software dependencies
- Technical Audit Report — D1 Gold Price Direction Prediction System
- Generalization Analysis — D1 Gold Direction Prediction
- results/comparison/
- F. Reported numbers — verified against artifacts
- Data Preprocessing Pipeline
- results/metrics/
- Reports
- results/confidence/
- 9. What Is Incorrect / Problematic
- Walk-forward configuration (evaluate_framework.py / models/train_d1.py)
- Best Parameters (validation-selected)
- Feature Group Contribution Summary
- Tests Performed (6 total, Holm-Bonferroni corrected)
- results/memory_usage/
- results/inference_time/
- Summary Table
- TestMissingWeekdays
- inference_time_monitor.py
- results/confusion_matrices/
- results/macro_f1/
- results/roc_auc/
- Experiment A (aggregate_results_A.csv) — mean across 3 folds
- Comparison Against Baselines
- XGBoost Runtime Comparison — CPU vs GPU
- Regime Definitions — D1 Gold Direction Prediction
- Accuracy comparison across experiments
- Pooled confusion matrices for 1,200 observations per model
- GPU VRAM comparison on CPU
- Mean CPU inference time per test batch
- Pooled ROC curves for 1,200 observations per model
- Pooled reliability diagrams with 10 equal-width probability bins
- Accuracy comparison across experiments
- Pooled confusion matrices for 1,200 observations per model
- GPU VRAM comparison on CPU
- Mean CPU inference time per test batch
- Pooled ROC curves for 1,200 observations per model
- Pooled reliability diagrams with 10 equal-width probability bins
- Accuracy comparison across experiments
- Mean prediction confidence across experiments
- UP-class F1 comparison
- UP-class precision across experiments
- UP-class recall across experiments
- ROC AUC across experiments
- Pooled confidence distributions across 1,200 held-out observations per model
- Pooled correctness within confidence bins from confidence_metrics.csv
- Pooled reliability diagrams with 10 equal-width probability bins
- Pooled confusion matrices for 1,200 observations per model
- Mean CPU inference time per test batch
- Inference throughput on CPU
- Macro F1 across experiments
- Logistic Regression macro F1 evaluation
- Random Forest macro F1 evaluation
- XGBoost macro F1 evaluation
- GPU VRAM comparison
- UP class precision
- UP class recall
- Pooled ROC comparison on 1200 observations per model
- Feature group ablation by balanced accuracy
- Best configuration balanced accuracy by fold
- Feature group ablation by ROC AUC
- Aggregate confusion matrices for seven models
- Six evaluation metrics across seven models
- Summary of Comparability
- Research 4 — Foroutan & Lahmiri (2024)
- Original versus G6 accuracy
- Original versus G6 balanced accuracy
- Original versus G6 Brier score
- Original versus G6 macro F1
- Original versus G6 MCC
- Original versus G6 ROC AUC
- Logistic Regression process memory
- Random Forest process memory
- XGBoost process memory
- Logistic Regression pooled ROC
- Random Forest pooled ROC
- XGBoost pooled ROC
- 10. What Needs Fixing (Prioritized)
- SplitInfo
- Accuracy by fold for seven models
- Balanced accuracy by fold for seven models
- confusion_metrics.py
- Feature Quality Report — D1 Gold Direction Prediction
- GPU vs CPU (XGBoost, Quadro T2000 4GB VRAM)
- Balanced accuracy by regime
- Observations by regime for pooled Logistic Regression folds
- ROC AUC by regime for three models
- Original versus G6 on six test metrics
- Tree model feature importance
- Fold level metrics across three classifiers
- Regime performance by balanced accuracy
- Logistic Regression
- Random Forest
- XGBoost
- Logistic Regression
- Random Forest
- XGBoost
- Logistic Regression
- Random Forest
- XGBoost
- Evaluation and training RSS plots contain no measured bars
- Fold Structure
- Regimes Observed in Test Data
- graphify
- sys
- fyp-1

## God Nodes (most connected - your core abstractions)
1. `2. Extreme Values (|z| > 4)` - 63 edges
2. `Final Research Report — D1 Gold Trading Decision-Support System` - 49 edges
3. `D1 Three-Day-Ahead Direction Prediction — Model Evaluation Report` - 33 edges
4. `QuantGold AI · D1 Gold Direction Decision Support System` - 32 edges
5. `Metrics available in the saved result tables` - 32 edges
6. `Available` - 28 edges
7. `prepare_data()` - 27 edges
8. `purged_walk_forward_splits()` - 27 edges
9. `Project Inspection — D1 Gold Trading Decision-Support System` - 27 edges
10. `1. Missing Values per Feature` - 25 edges

## Surprising Connections (you probably didn't know these)
- `compare_experiments()` --uses--> `EvaluationResult`  [INFERRED]
  preprocess/experiment_b.py → models/evaluate.py
- `run_walk_forward_experiment_b()` --uses--> `EvaluationResult`  [INFERRED]
  preprocess/experiment_b.py → models/evaluate.py
- `prepare_latest_features()` --calls--> `build_features()`  [INFERRED]
  predict_d1.py → preprocess/preprocess.py
- `prepare_latest_features()` --calls--> `h1_to_d1()`  [INFERRED]
  predict_d1.py → preprocess/preprocess.py
- `prepare_latest_features()` --calls--> `load_h1()`  [INFERRED]
  predict_d1.py → preprocess/preprocess.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **External Indicators Experiment B** — experiment_b_verification_report_experiment_b, experiment_b_verification_report_dxy, experiment_b_verification_report_vix, experiment_b_verification_report_spx, experiment_b_verification_report_silver, experiment_b_verification_report_us10y [EXTRACTED 0.95]

## Communities (200 total, 32 thin omitted)

### Community 0 - "numpy"
Cohesion: 0.18
Nodes (21): as_arrays(), brier_score(), build_metric_row(), build_metrics_df(), collect_split(), confidence_bin_indices(), confidence_bin_stats(), confidence_scores() (+13 more)

### Community 1 - "macro_f1_comparison.py"
Cohesion: 0.23
Nodes (16): _annotate_bars(), as_arrays(), build_summary(), collect_split(), collect_truth(), compute_metrics(), _grouped_comparison(), load_predictions() (+8 more)

### Community 2 - "robust_validation.py"
Cohesion: 0.16
Nodes (13): _balanced_acc_pooled(), evaluate_fold_robust(), _fmt_p(), _fmt_val(), load_selected_features(), main(), _roc_auc(), run_statistical_tests() (+5 more)

### Community 4 - "optimize.py"
Cohesion: 0.13
Nodes (12): evaluate_config_on_val(), load_feature_sets(), main(), make_xgb_pipeline(), measure_runtime(), optimize_model(), random_search_configs(), run_optimization() (+4 more)

### Community 5 - "baseline_evaluation.py"
Cohesion: 0.12
Nodes (14): baseline_always_down(), baseline_always_up(), baseline_momentum_3d(), baseline_sma20_direction(), compute_metrics(), _create_visualizations(), evaluate_ml_model(), generate_splits() (+6 more)

### Community 6 - "ROC and Inference Monitoring"
Cohesion: 0.19
Nodes (15): as_arrays(), compute_curves(), cross_check_fold_results(), _draw_roc(), ensure_probabilities(), load_experiment_features(), load_predictions(), main() (+7 more)

### Community 7 - "Data Loading"
Cohesion: 0.09
Nodes (16): main(), regime_for_fold(), prepare_data(), run_baselines(), main(), main(), aggregate(), make_splits() (+8 more)

### Community 8 - "preprocess.py"
Cohesion: 0.11
Nodes (19): assign_risk_state(), atr(), build_features(), fit_risk_thresholds(), h1_to_d1(), leakage_checks(), load_external_csv(), load_h1() (+11 more)

### Community 9 - "Research Integrity Audit"
Cohesion: 0.04
Nodes (48): 1. What Is Correct, 2. What Is Incorrect / Problematic, 3. What Needs Fixing (Prioritized), 4. Issues That Could Explain Low Performance, 5. Research Integrity Compliance, 6. Prioritized Action Plan for Part 2, 7. Deliverables Created, 8. Bottom Line (+40 more)

### Community 10 - "Feature Importance"
Cohesion: 0.05
Nodes (47): 1. Feature Group Definitions, 2. Aggregate Results by Model × Feature Group, 3. Best Feature Group per Model (by balanced accuracy), 4. Feature Group Contribution Analysis, 5. Feature Importance (tree-based models), 6. Consistency Across Folds, 7. Multiple Comparisons Disclosure, A_technical_only (+39 more)

### Community 11 - "Temporal Data Integrity"
Cohesion: 0.06
Nodes (38): 1. Target Definition in Code, 2. Features Use Only Information Available at or Before Time t, 3. Signal Generated After Candle t Closes, 4. Entry at Next Daily Open, Exit at Close of t+3, 5. No Future Information in the Feature Set, 6. Prediction Horizon Not Changed, 7. Data Integrity Summary, 8. Conclusion (+30 more)

### Community 12 - "Memory Monitoring"
Cohesion: 0.09
Nodes (19): aggregate_rows(), build_splits(), collect_records(), gpu_label_for(), GpuContext, load_experiment(), main(), _mean() (+11 more)

### Community 13 - "Leakage Audit"
Cohesion: 0.06
Nodes (35): 10. Label Definition Verification, 11. Residual Caveats, 12. Conclusion, 1. Overlapping Target Windows (Inherent to the Approved Horizon), 2. Walk-Forward Split Design and Purge Gap, 4. Global Imputation Before Splitting, 5. Feature Selection Using Test Data, 6. Threshold Selection Using Test Data (+27 more)

### Community 14 - "Feature Outliers"
Cohesion: 0.05
Nodes (39): 2. Extreme Values (|z| > 4), atr_14_pct, body_pct, close_sma10_ratio, close_sma20_ratio, close_sma50_ratio, close_sma5_ratio, daily_range_pct (+31 more)

### Community 15 - "Evaluation Inventory"
Cohesion: 0.07
Nodes (38): A-vs-B comparisons, Aggregate metrics, aggregate_results_A.csv, aggregate_results_B.csv, Available, c. Existing evaluation scripts and metrics, Existing narrative report, experiment_A_config.json (+30 more)

### Community 16 - "Feature Correlations"
Cohesion: 0.07
Nodes (37): 1. Highly Correlated Feature Pairs (|r| > 0.90), 2. Top 20 Features by |Correlation with Target|, 3. Correlation Distribution, 4. Redundancy Recommendations, atr_14_pct, atr_14_pct_chg5, close_sma10_ratio, close_sma20_ratio (+29 more)

### Community 17 - "Baseline Discrepancies"
Cohesion: 0.06
Nodes (33): 1. The Two Figures in Question, 2. Label Distribution in the Complete Dataset, 3. Label Distribution in Each Chronological Split, 4. Label Distribution in Every Walk-Forward Fold (Test Only), 5. Whether the Baseline Was Calculated on the Same Test Observations as the Models, 6. Experiment A vs B Observation Counts, 7. Root Cause of the Discrepancy, 8. Is This a Problem? (+25 more)

### Community 18 - "h1_to_d1"
Cohesion: 0.36
Nodes (4): build_d1(), fetch_us10y(), _fetch(), load_external()

### Community 19 - "Landing Page Copy"
Cohesion: 0.06
Nodes (33): Built for empirical reliability, Custom 404 handler, Decent Work & Economic Growth, Department of Computer Science, Financial markets punish naive machine learning models. We engineer leak free signals built for institutional discipline., Frequently asked questions, GPU VRAM footprint & inference throughput, Indicator parameters (+25 more)

### Community 20 - "Final Research Report"
Cohesion: 0.06
Nodes (32): 10. Market-Regime Analysis (Part 7), 11. Explainability (Part 8), 12. Original vs Improved Comparison, 13. Limitations, 14. Final Conclusion, 1. Executive Summary, 2. Existing Model Performance (Original Pipeline), 3. Audit Findings (Part 1) (+24 more)

### Community 21 - "Market Regime Evaluation"
Cohesion: 0.06
Nodes (25): _create_graphs(), evaluate_config_on_feature_group(), load_engineered_features(), main(), run_ablation(), save_outputs(), _write_contribution_analysis(), _write_rf_importance() (+17 more)

### Community 22 - "External Data Downloads"
Cohesion: 0.12
Nodes (13): build_external_features(), check_external_coverage(), download_all_external(), download_dxy(), _download_fred(), download_silver(), download_spx(), download_us10y() (+5 more)

### Community 23 - "Model Improvement Overview"
Cohesion: 0.06
Nodes (33): ablation/, audit/, baselines/, Contact, Dependencies, Directory, Directory Structure, feature_engineering/ (+25 more)

### Community 24 - "evaluate.py"
Cohesion: 0.09
Nodes (12): EvaluationResult, _balanced_acc(), balanced_accuracy_score(), block_bootstrap_ci(), compute_baseline_metrics(), diebold_mariano_test(), evaluate_predictions(), EvaluationResult (+4 more)

### Community 25 - "Feature Dictionary"
Cohesion: 0.07
Nodes (29): atr_14_pct, body_to_range, close_loc, close_sma5/10/20/50_ratio, daily_range_pct, dow, Feature Dictionary — D1 Gold Direction Prediction, G1 — Existing Technical Indicators (31 features) (+21 more)

### Community 27 - "External Feature Engineering"
Cohesion: 0.10
Nodes (16): build_group1_technical(), build_group2_momentum(), build_group3_volatility(), build_group4_candlestick(), build_group5_external(), build_group6_combined(), _group_description(), run_feature_engineering() (+8 more)

### Community 28 - "models.py"
Cohesion: 0.05
Nodes (28): 3. Global Scaling Before Splitting, SimpleImputer, SimpleImputer(median), make_logreg(), make_logreg_original(), make_rf(), make_rf_original(), make_xgb() (+20 more)

### Community 30 - "outputs/results/fold_results.csv"
Cohesion: 0.09
Nodes (26): Confidence/reliability bins, fn, fp, Macro-F1 column, Missing artifact, Missing / requires derivation (no retraining required), n_train, n_val (+18 more)

### Community 31 - "run_evaluation.py"
Cohesion: 0.18
Nodes (16): _fmt(), generate_classification_metrics_report(), generate_confidence_calibration_report(), generate_confusion_matrix_report(), generate_inference_time_report(), generate_model_evaluation_report(), generate_reports(), generate_resource_consumption_report() (+8 more)

### Community 32 - "Metrics available in the saved result tables"
Cohesion: 0.08
Nodes (25): acc_ci_lo/hi, accuracy, always_down_accuracy, always_up_accuracy, auc_ci_lo/hi, bal_acc_ci_lo/hi, balanced_accuracy, brier_score (+17 more)

### Community 33 - "model_evaluation.py"
Cohesion: 0.12
Nodes (9): baseline_predictions(), block_bootstrap_ci(), evaluate_fold(), FoldResult, holm_correction(), mcnemar_test(), _pt_test(), select_params() (+1 more)

### Community 34 - "1. Missing Values per Feature"
Cohesion: 0.08
Nodes (25): 1. Missing Values per Feature, atr_14_pct_chg1, atr_14_pct_chg5, mom_log_10, mom_log_20, mom_log_3, mom_log_5, ret1_x_dxy_ret1 (+17 more)

### Community 35 - "Metric definitions"
Cohesion: 0.09
Nodes (24): Accuracy, Brier score, Confidence score, ECE, F1 (UP), fold_results.csv, Important cautions, Macro F1 (+16 more)

### Community 36 - "Project Inspection Report — D1 Gold Trading FYP"
Cohesion: 0.10
Nodes (24): a. Saved trained models found, b. Saved test predictions and actual test labels, d. Existing walk-forward test splits, evaluate_framework, Experiment A — outputs/experiment_A/models/, Experiment B — outputs/experiment_B/models/, f. Existing Experiment A and Experiment B results, fold (+16 more)

### Community 37 - "create_charts.py"
Cohesion: 0.14
Nodes (11): load_ablation_results(), load_optimization_results(), load_regime_performance(), load_walk_forward_results(), main(), plot_all_comparison(), plot_feature_importance(), plot_fold_level_performance() (+3 more)

### Community 38 - "2. Aggregate Comparison (best model per configuration)"
Cohesion: 0.09
Nodes (22): 1. Recommendation, 2. Aggregate Comparison (best model per configuration), 3. Per-Model Best Feature Group, 4. External-Market Features, 5. Feature Group Contribution Summary, 6. Research Integrity Notes, A_technical_only, B_technical_momentum (+14 more)

### Community 39 - "D1 Three-Day-Ahead Direction Prediction — Model Evaluation Report"
Cohesion: 0.09
Nodes (22): outputs/results/model_evaluation_report.md, 1.1 Dataset, 1.2 Experiments, 1.3 Walk-Forward Validation Methodology, 1.4 Models Evaluated, 1.5 GPU Configuration, 1. Overview, 2.1 Aggregate Metrics by Experiment and Model (+14 more)

### Community 40 - "Experiment B (External Indicators)"
Cohesion: 0.13
Nodes (20): Experiment B Artifacts, H1 to D1 Resampling (MT5 NY-Close), Experiment B Verification Report, DXY (US Dollar Index), Experiment A (Technical-Only), Experiment B (External Indicators), FRED API (St. Louis Fed), Leakage Prevention (+12 more)

### Community 41 - "Project Inspection — D1 Gold Trading Decision-Support System"
Cohesion: 0.11
Nodes (19): 11. Issues That Could Explain Low Performance, 12. Prioritized Action Plan for Part 2, 1. Repository Layout, 2. Preprocessing and Feature-Engineering Logic, 4. Train/Validation/Test Splitting, 5. Model Implementations, 6. Existing Experiment Results, 7. Evaluation and Visualization Modules (+11 more)

### Community 42 - "Feature list (TECH_FEATURES, 31 columns)"
Cohesion: 0.10
Nodes (20): atr_14_pct, body_pct, close_sma5/10/20/50_ratio, dow, Feature list (TECH_FEATURES, 31 columns), lower_wick_pct, macd, macd_hist (+12 more)

### Community 45 - "feature_validation.py"
Cohesion: 0.16
Nodes (7): advanced_feature_columns(), compute_advanced_features(), build_full_features(), feature_columns(), label_definition_check(), run_truncation_test(), add_external()

### Community 46 - "Configs"
Cohesion: 0.12
Nodes (16): Configs, data/XAUUSD_H1.csv, date_range, ext_features, features_file, h1_file, horizon_days, init_train (+8 more)

### Community 47 - "2.2 Baseline Comparison"
Cohesion: 0.22
Nodes (16): 2.2 Baseline Comparison, 4. Per-Fold Results, 5.1 Training Time Comparison, 5.2 Prediction Time Comparison, 5.3 Performance Consistency, 6. Training Time Comparison (All Models), 7.3 Block Bootstrap Confidence Intervals (95%), A (+8 more)

### Community 48 - "Graphs"
Cohesion: 0.13
Nodes (15): A, B, Calibration method, Confidence & calibration metrics, Confidence & Calibration Report, Confidence is not accuracy, experiment, Graphs (+7 more)

### Community 49 - "Graphs"
Cohesion: 0.13
Nodes (15): A, B, CPU RAM (process RSS, MB), experiment, GPU VRAM, Graphs, Hardware, Limitations (+7 more)

### Community 50 - "Regime Analysis — D1 Gold Direction Prediction"
Cohesion: 0.13
Nodes (15): 1. Regime Definitions, 2. Performance by Regime (aggregate across 3 folds), 3. Regime Contribution Analysis, 4. Risk Implications, Causal claim disclaimer, Do high-volatility conditions produce more false signals?, Does high volatility correspond to lower predictive performance?, Greater uncertainty in HIGH volatility? (+7 more)

### Community 51 - "Final Validation Report — D1 Gold Direction Prediction"
Cohesion: 0.13
Nodes (15): 1. Methodology, 2. Aggregate Results (mean ± std across 3 folds), 3. Statistical Significance, 4. Performance Stability, 5. Final Verdict, 6. Recommendation, 7. Research Integrity Compliance, Block-bootstrap CIs (+7 more)

### Community 52 - "4. Holm-Bonferroni Multiple-Testing Correction"
Cohesion: 0.19
Nodes (15): 1. McNemar's Test vs Always-UP Baseline (per fold), 2. Pesaran-Timmermann Test vs Always-UP Baseline (per fold), 3. Combined Evidence (Fisher's method across folds), 4. Holm-Bonferroni Multiple-Testing Correction, 5. Interpretation, logreg, logreg_mcnemar, logreg_pt (+7 more)

### Community 53 - "run_walk_forward_experiment_b()"
Cohesion: 0.11
Nodes (12): get_all_models(), load_model(), main(), predict(), prepare_latest_features(), compare_experiments(), load_experiment_a_results(), main() (+4 more)

### Community 54 - "Experiment-specific result CSVs"
Cohesion: 0.15
Nodes (14): Experiment-specific result CSVs, features, model, n_negative, n_positive, n_samples, outputs/experiment_A/results/experiment_A_results.csv, outputs/experiment_B/results/experiment_B_results.csv (+6 more)

### Community 55 - "Data Quality Audit — D1 Gold Trading Decision-Support System"
Cohesion: 0.15
Nodes (13): 11. Conclusion, 2. Missing Values, 3. Duplicate Timestamps, 4. Daily Candle Construction, 5. Timezone Handling, 7. Forward Filling Beyond Legitimate Availability, 8. Extreme Price Movements, add_external (+5 more)

### Community 56 - "Baseline Analysis — D1 Gold Trading Direction Prediction"
Cohesion: 0.14
Nodes (14): 1. Reference Baseline Recommendation, 2. Baseline Performance Summary, 3. ML Model Performance Summary, 4. Key Findings, 5. Research Integrity Notes, always_down, always_up, Baseline Analysis — D1 Gold Trading Direction Prediction (+6 more)

### Community 57 - "1. Aggregate Results (mean ± std across 3 folds)"
Cohesion: 0.14
Nodes (14): 1. Aggregate Results (mean ± std across 3 folds), 2. Best Model by Metric, 3. Does Any ML Model Beat the Simple Baselines?, 4. Per-Fold Details, always_down, always_up, Baseline Model Comparison — D1 Gold Trading Direction Prediction, confusion_matrices/ (+6 more)

### Community 60 - "Installation"
Cohesion: 0.17
Nodes (13): Hardware monitoring, Installation, joblib, matplotlib, numpy, pandas, psutil, pynvml (+5 more)

### Community 61 - "Graphs"
Cohesion: 0.15
Nodes (13): A, B, Classification Metrics Report, experiment, Full metrics table, Graphs, Macro F1 definition, POOLED (+5 more)

### Community 62 - "Graphs"
Cohesion: 0.15
Nodes (13): A, B, Confusion matrices (TP / FP / TN / FN), Confusion Matrix Report, experiment, Graphs, POOLED, results/confusion_matrices/combined_confusion_matrices.png (+5 more)

### Community 63 - "Graphs"
Cohesion: 0.15
Nodes (13): Aggregated results (pooled A + B, n = 1200), GPU inference, Graphs, Inference Time Report, logreg, pipeline.predict(X_test), results/inference_time/combined_inference_time_comparison.png, results/inference_time/logistic_regression_inference_time.png (+5 more)

### Community 64 - "Consolidated performance summary (pooled A + B, n = 1200)"
Cohesion: 0.15
Nodes (13): always_down, always_up, Baseline comparison, Consolidated performance summary (pooled A + B, n = 1200), D1 Gold Trading FYP — Model Evaluation Report, Executive Summary, logreg, Output locations (+5 more)

### Community 65 - "10. Summary Table"
Cohesion: 0.15
Nodes (13): 10. Summary Table, Check, D1 candle construction, Duplicate timestamps, External data coverage, Extreme price movements, Forward filling, Invalid OHLC (+5 more)

### Community 66 - "Pipeline stages"
Cohesion: 0.15
Nodes (7): 3. Target-Label Generation, America/New_York, bt_entry_open_t1, bt_exit_close_t3, bt_fwd_ret_t1_t3, leakage_checks(), Pipeline stages

### Community 67 - "Feature Importance (Random Forest, G6 combined)"
Cohesion: 0.17
Nodes (13): atr_14_pct, close_sma10_ratio, Feature Importance (Random Forest, G6 combined), Feature Importance (XGBoost, G6 combined), gold_silver_ratio, macd_signal, mom_log_5, roc_5 (+5 more)

### Community 69 - "D1 Gold Trading FYP — Model Evaluation & Visualization Module"
Cohesion: 0.18
Nodes (12): Contents, CSV metrics, D1 Gold Trading FYP — Model Evaluation & Visualization Module, Execution, Folder structure, Graph descriptions, Graphs (all parts), Markdown reports (+4 more)

### Community 70 - "outputs/results/pooled_predictions.joblib"
Cohesion: 0.18
Nodes (12): dict, e. Model probability outputs, experiment, int, list, out/features_experiment_A.csv, out/features_experiment_B.csv, outputs/results/pooled_predictions.joblib (+4 more)

### Community 71 - "Feature files (features_experiment_A.csv, features_experiment_B.csv)"
Cohesion: 0.17
Nodes (12): 9. Missing Labels, All external features (present), All technical features, bt_entry_open_t1, bt_exit_close_t3, bt_fwd_ret_t1_t3, Column, Feature files (features_experiment_A.csv, features_experiment_B.csv) (+4 more)

### Community 72 - "10. Output Files"
Cohesion: 0.15
Nodes (12): 10. Output Files, outputs/results/aggregate_results_A.csv, outputs/results/aggregate_results_B.csv, outputs/results/experiment_comparison.csv, outputs/results/fold_results_A.csv, outputs/results/fold_results_B.csv, outputs/results/fold_results.csv, outputs/results/gpu_benchmark.csv (+4 more)

### Community 75 - "1. Data Sources"
Cohesion: 0.18
Nodes (11): 1. Data Sources, D1 clean (out/xauusd_d1_clean.csv), data/XAUUSD_H1.csv, ext/dxy.csv, ext/silver.csv, ext/spx.csv, ext/us10y.csv, ext/vix.csv (+3 more)

### Community 76 - "6. Missing External-Market Observations"
Cohesion: 0.18
Nodes (11): 6. Missing External-Market Observations, DXY, Indicator, preprocess/, Silver, SPX, US10Y, us10y_chg1 (+3 more)

### Community 77 - "1. Feature Groups Constructed"
Cohesion: 0.18
Nodes (11): 1. Feature Groups Constructed, 2. Leakage Validation, 3. Feature Count Control, 4. Next Steps (Part 4), Feature Engineering Summary — D1 Gold Direction Prediction, G1_technical, G2_technical_momentum, G3_technical_volatility (+3 more)

### Community 78 - "E. Data quality"
Cohesion: 0.18
Nodes (11): Check, Duplicate timestamps, E. Data quality, ext/, external_data_metadata.json, Extreme anomalies, Invalid OHLC, Missing candles (+3 more)

### Community 79 - "Experiment B (Technical + External)"
Cohesion: 0.38
Nodes (10): 3.1 Mean Metric Differences (B - A), Experiment A (Technical Only), Experiment B (Technical + External), logreg, logreg vs rf, logreg vs xgb, Pair (a vs b), rf (+2 more)

### Community 80 - "What Is Correct"
Cohesion: 0.20
Nodes (10): Baseline on pooled test, Features leakage-safe, Gate 1 tests, Label distribution, No future info in features, Purge gap correctness, Scaling/imputation per-fold, Target Definition (+2 more)

### Community 81 - "Data Quality"
Cohesion: 0.20
Nodes (10): Check, D1 candle construction, Data Quality, Duplicate timestamps, Invalid OHLC, Missing values in D1, Missing weekdays, Timezone handling (+2 more)

### Community 82 - "A. Target correctness"
Cohesion: 0.22
Nodes (9): A. Target correctness, B. Feature leakage, bt_fwd_ret_t1_t3, build_features, close, close_utc, leakage_checks, lr.shift(k) (+1 more)

### Community 83 - "Research 1 — Dael, Fares (2026)"
Cohesion: 0.47
Nodes (10): Baseline, Dataset period, Metrics, Prediction horizon, Related Research Comparison — D1 Gold Price Direction Prediction, Research 1 — Dael, Fares (2026), Research 2 — Pooja & Shakhzod Tulkinov (2026), Research 3 — Kartikey Yadav (2026) (+2 more)

### Community 87 - "Software dependencies"
Cohesion: 0.22
Nodes (9): joblib, matplotlib, numpy, pandas, scikit-learn, scipy, seaborn, Software dependencies (+1 more)

### Community 88 - "Jan–Mar 2026 Price Cluster (the "unusual" cluster)"
Cohesion: 0.22
Nodes (9): Close end (Mar 31), Close max, Close min, Close start (Jan 2), Daily returns std, Date range, Jan–Mar 2026 Price Cluster (the "unusual" cluster), Largest single-day move (+1 more)

### Community 89 - "External features (EXT_FEATURES, 14 columns — us10y absent in practice)"
Cohesion: 0.22
Nodes (9): dxy_ret1/5, External features (EXT_FEATURES, 14 columns — us10y absent in practice), gold_silver_ratio, gold_silver_ratio_chg5, silver_ret1/5, spx_ret1/5, us10y_level/chg1/5, vix_chg1/5 (+1 more)

### Community 90 - "Controlled Model Optimization Report — D1 Gold Direction Prediction"
Cohesion: 0.31
Nodes (9): 1. Best Parameters per Model (validation-selected), 2. Optimized vs Original Model Comparison, 3. Best Model by Metric (optimized variants), 4. Does Optimization Improve Over Original?, 5. Research Integrity Notes, Controlled Model Optimization Report — D1 Gold Direction Prediction, LOGREG, RF (+1 more)

### Community 91 - "2. Performance by Regime (best model per regime)"
Cohesion: 0.33
Nodes (9): 1. Key Findings, 2. Performance by Regime (best model per regime), 3. Observation Counts by Regime, 4. Conclusion, HIGH, LOW, MEDIUM, Regime (+1 more)

### Community 92 - "Software dependencies"
Cohesion: 0.22
Nodes (9): joblib, matplotlib, numpy, pandas, scikit-learn, scipy, Software dependencies, xgboost (+1 more)

### Community 93 - "Technical Audit Report — D1 Gold Price Direction Prediction System"
Cohesion: 0.22
Nodes (9): C. Walk-forward leakage, D. Experiment A vs B comparability, evaluate_framework.main, G. Remediation required before improvement work, generate_splits, H. Research context, research/related_research_comparison.md, Technical Audit Report — D1 Gold Price Direction Prediction System (+1 more)

### Community 94 - "Generalization Analysis — D1 Gold Direction Prediction"
Cohesion: 0.39
Nodes (9): 1. Performance Across Individual Folds, 2. Performance Across Market Periods, 3. Stability of Gains, 4. Sensitivity to Validation Window, 5. Comparison with Simple Baselines, Generalization Analysis — D1 Gold Direction Prediction, logreg, rf (+1 more)

### Community 95 - "results/comparison/"
Cohesion: 0.29
Nodes (8): accuracy_comparison.png, confidence_comparison.png, f1_comparison.png, precision_comparison.png, recall_comparison.png, results/comparison/, results/precision_recall/, roc_auc_comparison.png

### Community 96 - "F. Reported numbers — verified against artifacts"
Cohesion: 0.25
Nodes (8): All CPU, always_up_accuracy, Always-UP baseline, Claim, F. Reported numbers — verified against artifacts, No model beats always-UP baseline, Overall UP-label rate, RF highest ROC-AUC

### Community 97 - "Data Preprocessing Pipeline"
Cohesion: 0.29
Nodes (7): 31 Technical Features, Data Preprocessing Pipeline, Gate 1 Verification Report, features_experiment_A.csv, pyproject.toml, vol_20 Volatility Threshold, xauusd_d1_clean.csv

### Community 98 - "results/metrics/"
Cohesion: 0.29
Nodes (7): classification_metrics.csv, confidence_metrics.csv, inference_time_metrics.csv, memory_consumption.csv, model_performance_summary.csv, results/metrics/, roc_auc_metrics.csv

### Community 99 - "Reports"
Cohesion: 0.29
Nodes (7): classification_metrics_report.md, confidence_calibration_report.md, confusion_matrix_report.md, inference_time_report.md, model_evaluation_report.md, Reports, resource_consumption_report.md

### Community 100 - "results/confidence/"
Cohesion: 0.29
Nodes (7): combined_confidence_comparison.png, confidence_vs_correctness.png, logistic_regression_confidence.png, random_forest_confidence.png, reliability_diagrams.png, results/confidence/, xgboost_confidence.png

### Community 101 - "9. What Is Incorrect / Problematic"
Cohesion: 0.29
Nodes (7): 9. What Is Incorrect / Problematic, Baseline discrepancy not explained in reports, ext/us10y.csv, external_data_metadata.json, Issue, out/features_experiment_B.csv, outputs/experiment_B/results/experiment_B_config.json

### Community 102 - "Walk-forward configuration (evaluate_framework.py / models/train_d1.py)"
Cohesion: 0.29
Nodes (7): Gap (purge), Initial train, Number of folds, Split type, Test per fold, Validation per fold, Walk-forward configuration (evaluate_framework.py / models/train_d1.py)

### Community 103 - "Best Parameters (validation-selected)"
Cohesion: 0.57
Nodes (7): Best Parameters (validation-selected), Final Validation Results (Configuration A, frozen Part 4 parameters), Logistic Regression, Original Models on G1 Technical Features (31 features), Random Forest, Search Spaces (small & controlled), XGBoost

### Community 104 - "Feature Group Contribution Summary"
Cohesion: 0.29
Nodes (7): Combined (G vs F), External raw (D vs A), Feature Group Added, Feature Group Contribution Summary, Interactions (F vs D), Momentum (B vs A), Volatility (C vs A)

### Community 105 - "Tests Performed (6 total, Holm-Bonferroni corrected)"
Cohesion: 0.29
Nodes (7): logreg McNemar, logreg PT, RF McNemar, RF PT, Tests Performed (6 total, Holm-Bonferroni corrected), XGB McNemar, XGB PT

### Community 107 - "results/memory_usage/"
Cohesion: 0.33
Nodes (6): combined_cpu_ram_comparison.png, combined_gpu_vram_comparison.png, logistic_regression_memory.png, random_forest_memory.png, results/memory_usage/, xgboost_memory.png

### Community 108 - "results/inference_time/"
Cohesion: 0.33
Nodes (6): combined_inference_time_comparison.png, logistic_regression_inference_time.png, random_forest_inference_time.png, results/inference_time/, throughput_comparison.png, xgboost_inference_time.png

### Community 109 - "Summary Table"
Cohesion: 0.33
Nodes (6): Improved Best Model, Model to select for FYP, Original Best Model, Question, Recommended next steps, Summary Table

### Community 111 - "inference_time_monitor.py"
Cohesion: 0.16
Nodes (14): aggregate_records(), _aggregate_value(), build_splits(), collect_records(), gpu_name(), load_experiment(), load_pipeline(), main() (+6 more)

### Community 112 - "results/confusion_matrices/"
Cohesion: 0.40
Nodes (5): combined_confusion_matrices.png, logistic_regression_cm.png, random_forest_cm.png, results/confusion_matrices/, xgboost_cm.png

### Community 113 - "results/macro_f1/"
Cohesion: 0.40
Nodes (5): combined_macro_f1_comparison.png, logreg_macro_f1.png, results/macro_f1/, rf_macro_f1.png, xgb_macro_f1.png

### Community 114 - "results/roc_auc/"
Cohesion: 0.40
Nodes (5): combined_roc_comparison.png, logistic_regression_roc.png, random_forest_roc.png, results/roc_auc/, xgboost_roc.png

### Community 115 - "Experiment A (aggregate_results_A.csv) — mean across 3 folds"
Cohesion: 0.60
Nodes (5): Experiment A (aggregate_results_A.csv) — mean across 3 folds, Experiment B (aggregate_results_B.csv) — mean across 3 folds, logreg, rf, xgb

### Community 116 - "Comparison Against Baselines"
Cohesion: 0.60
Nodes (5): Comparison Against Baselines, Comparison Table (Original G1 vs Optimized G6), logreg, rf, xgb

### Community 117 - "XGBoost Runtime Comparison — CPU vs GPU"
Cohesion: 0.40
Nodes (5): Comparison, CPU Runtime, GPU Runtime (CUDA), Recommendation, XGBoost Runtime Comparison — CPU vs GPU

### Community 118 - "Regime Definitions — D1 Gold Direction Prediction"
Cohesion: 0.50
Nodes (5): 1. Volatility Regimes, 2. Trend Regimes, 3. Combined Regimes (6 buckets), Fold, Regime Definitions — D1 Gold Direction Prediction

### Community 119 - "Accuracy comparison across experiments"
Cohesion: 0.50
Nodes (4): Accuracy comparison across experiments, Logistic Regression, Random Forest, XGBoost

### Community 120 - "Pooled confusion matrices for 1,200 observations per model"
Cohesion: 0.50
Nodes (4): Logistic Regression, Pooled confusion matrices for 1,200 observations per model, Random Forest, XGBoost

### Community 121 - "GPU VRAM comparison on CPU"
Cohesion: 0.50
Nodes (4): GPU VRAM comparison on CPU, Logistic Regression, Random Forest, XGBoost

### Community 122 - "Mean CPU inference time per test batch"
Cohesion: 0.50
Nodes (4): Logistic Regression, Mean CPU inference time per test batch, Random Forest, XGBoost

### Community 123 - "Pooled ROC curves for 1,200 observations per model"
Cohesion: 0.50
Nodes (4): Logistic Regression, Pooled ROC curves for 1,200 observations per model, Random Forest, XGBoost

### Community 124 - "Pooled reliability diagrams with 10 equal-width probability bins"
Cohesion: 0.50
Nodes (4): Logistic Regression, Pooled reliability diagrams with 10 equal-width probability bins, Random Forest, XGBoost

### Community 125 - "Accuracy comparison across experiments"
Cohesion: 0.50
Nodes (4): Accuracy comparison across experiments, Logistic Regression, Random Forest, XGBoost

### Community 126 - "Pooled confusion matrices for 1,200 observations per model"
Cohesion: 0.50
Nodes (4): Logistic Regression, Pooled confusion matrices for 1,200 observations per model, Random Forest, XGBoost

### Community 127 - "GPU VRAM comparison on CPU"
Cohesion: 0.50
Nodes (4): GPU VRAM comparison on CPU, Logistic Regression, Random Forest, XGBoost

### Community 128 - "Mean CPU inference time per test batch"
Cohesion: 0.50
Nodes (4): Logistic Regression, Mean CPU inference time per test batch, Random Forest, XGBoost

### Community 129 - "Pooled ROC curves for 1,200 observations per model"
Cohesion: 0.50
Nodes (4): Logistic Regression, Pooled ROC curves for 1,200 observations per model, Random Forest, XGBoost

### Community 130 - "Pooled reliability diagrams with 10 equal-width probability bins"
Cohesion: 0.50
Nodes (4): Logistic Regression, Pooled reliability diagrams with 10 equal-width probability bins, Random Forest, XGBoost

### Community 131 - "Accuracy comparison across experiments"
Cohesion: 0.50
Nodes (4): Accuracy comparison across experiments, Logistic Regression, Random Forest, XGBoost

### Community 132 - "Mean prediction confidence across experiments"
Cohesion: 0.50
Nodes (4): Logistic Regression, Mean prediction confidence across experiments, Random Forest, XGBoost

### Community 133 - "UP-class F1 comparison"
Cohesion: 0.50
Nodes (4): Logistic Regression, Random Forest, UP-class F1 comparison, XGBoost

### Community 134 - "UP-class precision across experiments"
Cohesion: 0.50
Nodes (4): Logistic Regression, Random Forest, UP-class precision across experiments, XGBoost

### Community 135 - "UP-class recall across experiments"
Cohesion: 0.50
Nodes (4): Logistic Regression, Random Forest, UP-class recall across experiments, XGBoost

### Community 136 - "ROC AUC across experiments"
Cohesion: 0.50
Nodes (4): Logistic Regression, Random Forest, ROC AUC across experiments, XGBoost

### Community 137 - "Pooled confidence distributions across 1,200 held-out observations per model"
Cohesion: 0.50
Nodes (4): Logistic Regression, Pooled confidence distributions across 1,200 held-out observations per model, Random Forest, XGBoost

### Community 138 - "Pooled correctness within confidence bins from confidence_metrics.csv"
Cohesion: 0.50
Nodes (4): Logistic Regression, Pooled correctness within confidence bins from confidence_metrics.csv, Random Forest, XGBoost

### Community 139 - "Pooled reliability diagrams with 10 equal-width probability bins"
Cohesion: 0.50
Nodes (4): Logistic Regression, Pooled reliability diagrams with 10 equal-width probability bins, Random Forest, XGBoost

### Community 140 - "Pooled confusion matrices for 1,200 observations per model"
Cohesion: 0.50
Nodes (4): Logistic Regression, Pooled confusion matrices for 1,200 observations per model, Random Forest, XGBoost

### Community 141 - "Mean CPU inference time per test batch"
Cohesion: 0.50
Nodes (4): Logistic Regression, Mean CPU inference time per test batch, Random Forest, XGBoost

### Community 142 - "Inference throughput on CPU"
Cohesion: 0.50
Nodes (4): Inference throughput on CPU, Logistic Regression, Random Forest, XGBoost

### Community 143 - "Macro F1 across experiments"
Cohesion: 0.50
Nodes (4): Logistic Regression, Macro F1 across experiments, Random Forest, XGBoost

### Community 144 - "Logistic Regression macro F1 evaluation"
Cohesion: 0.50
Nodes (4): DOWN F1 0.447, Logistic Regression macro F1 evaluation, Pooled A+B macro F1 0.506, UP F1 0.565

### Community 145 - "Random Forest macro F1 evaluation"
Cohesion: 0.50
Nodes (4): DOWN F1 0.463, Pooled A+B macro F1 0.517, Random Forest macro F1 evaluation, UP F1 0.570

### Community 146 - "XGBoost macro F1 evaluation"
Cohesion: 0.50
Nodes (4): DOWN F1 0.434, Pooled A+B macro F1 0.531, UP F1 0.628, XGBoost macro F1 evaluation

### Community 147 - "GPU VRAM comparison"
Cohesion: 0.50
Nodes (4): All models executed on CPU, GPU VRAM comparison, Per-process VRAM unavailable, XGBoost histogram tree method

### Community 148 - "UP class precision"
Cohesion: 0.50
Nodes (4): Pooled Logistic Regression 0.629, Pooled Random Forest 0.641, Pooled XGBoost 0.642, UP class precision

### Community 149 - "UP class recall"
Cohesion: 0.50
Nodes (4): Pooled Logistic Regression 0.514, Pooled Random Forest 0.514, Pooled XGBoost 0.614, UP class recall

### Community 150 - "Pooled ROC comparison on 1200 observations per model"
Cohesion: 0.50
Nodes (4): Logistic Regression AUC 0.5180, Pooled ROC comparison on 1200 observations per model, Random Forest AUC 0.5488, XGBoost AUC 0.5370

### Community 151 - "Feature group ablation by balanced accuracy"
Cohesion: 0.50
Nodes (4): Feature group ablation by balanced accuracy, Random reference 0.5, Seven feature configurations for three classifiers, Technical-only reference

### Community 152 - "Best configuration balanced accuracy by fold"
Cohesion: 0.50
Nodes (4): Best configuration balanced accuracy by fold, Logistic Regression technical only leads fold 2, Random Forest technical momentum volatility, XGBoost technical volatility leads fold 1

### Community 153 - "Feature group ablation by ROC AUC"
Cohesion: 0.50
Nodes (4): Feature group ablation by ROC AUC, Random reference 0.5, Seven feature configurations for three classifiers, Technical-only reference

### Community 154 - "Aggregate confusion matrices for seven models"
Cohesion: 0.50
Nodes (4): Aggregate confusion matrices for seven models, Always UP predicts 370 true positives and 230 false positives, Random Forest predicts 134 true negatives and 180 true positives, XGBoost predicts 113 true negatives and 205 true positives

### Community 155 - "Six evaluation metrics across seven models"
Cohesion: 0.50
Nodes (4): Always UP leads raw accuracy, Random Forest leads balanced accuracy, Random Forest leads ROC AUC, Six evaluation metrics across seven models

### Community 156 - "Summary of Comparability"
Cohesion: 0.50
Nodes (4): Dael (2026), Study, Summary of Comparability, Yadav (2026)

### Community 157 - "Research 4 — Foroutan & Lahmiri (2024)"
Cohesion: 0.50
Nodes (4): Gold result, Horizon, Prediction task, Research 4 — Foroutan & Lahmiri (2024)

### Community 158 - "Original versus G6 accuracy"
Cohesion: 0.50
Nodes (4): Logistic Regression 0.510 to 0.487, Original versus G6 accuracy, Random Forest 0.528 to 0.490, XGBoost 0.525 to 0.483

### Community 159 - "Original versus G6 balanced accuracy"
Cohesion: 0.50
Nodes (4): Logistic Regression 0.520 to 0.533, Original versus G6 balanced accuracy, Random Forest 0.547 to 0.484, XGBoost 0.522 to 0.490

### Community 160 - "Original versus G6 Brier score"
Cohesion: 0.50
Nodes (4): Logistic Regression 0.251 to 0.289, Original versus G6 Brier score, Random Forest 0.250 to 0.254, XGBoost 0.262 to 0.300

### Community 161 - "Original versus G6 macro F1"
Cohesion: 0.50
Nodes (4): Logistic Regression 0.499 to 0.474, Original versus G6 macro F1, Random Forest 0.516 to 0.442, XGBoost 0.510 to 0.453

### Community 162 - "Original versus G6 MCC"
Cohesion: 0.50
Nodes (4): Logistic Regression 0.040 to 0.068, Original versus G6 MCC, Random Forest 0.099 to minus 0.016, XGBoost 0.044 to minus 0.021

### Community 163 - "Original versus G6 ROC AUC"
Cohesion: 0.50
Nodes (4): Logistic Regression 0.548 to 0.511, Original versus G6 ROC AUC, Random Forest 0.561 to 0.519, XGBoost 0.540 to about 0.505

### Community 165 - "Logistic Regression process memory"
Cohesion: 0.67
Nodes (3): Evaluation and training means over zero folds, GPU VRAM inapplicable for CPU model, Logistic Regression process memory

### Community 166 - "Random Forest process memory"
Cohesion: 0.67
Nodes (3): Evaluation and training means over zero folds, GPU VRAM inapplicable for CPU model, Random Forest process memory

### Community 167 - "XGBoost process memory"
Cohesion: 0.67
Nodes (3): Evaluation and training means over zero folds, GPU VRAM inapplicable for CPU execution, XGBoost process memory

### Community 168 - "Logistic Regression pooled ROC"
Cohesion: 0.67
Nodes (3): AUC 0.5180 on 1200 observations, Logistic Regression pooled ROC, Random classifier reference

### Community 169 - "Random Forest pooled ROC"
Cohesion: 0.67
Nodes (3): AUC 0.5488 on 1200 observations, Random classifier reference, Random Forest pooled ROC

### Community 170 - "XGBoost pooled ROC"
Cohesion: 0.67
Nodes (3): AUC 0.5370 on 1200 observations, Random classifier reference, XGBoost pooled ROC

### Community 171 - "10. What Needs Fixing (Prioritized)"
Cohesion: 0.67
Nodes (3): 10. What Needs Fixing (Prioritized), experiment_B_config.json, preprocess/

### Community 173 - "Accuracy by fold for seven models"
Cohesion: 0.67
Nodes (3): Accuracy by fold for seven models, Always DOWN lowest on all three folds, Always UP leads on all three folds

### Community 174 - "Balanced accuracy by fold for seven models"
Cohesion: 0.67
Nodes (3): Always UP and always DOWN both score 0.5 across folds, Balanced accuracy by fold for seven models, Random Forest leads folds 1 and 2

### Community 175 - "confusion_metrics.py"
Cohesion: 0.27
Nodes (12): as_int_arrays(), build_metric_rows(), compute_metrics(), _draw_cm(), _grouped_bar(), load_predictions(), main(), plot_combined_confusion_matrices() (+4 more)

### Community 176 - "Feature Quality Report — D1 Gold Direction Prediction"
Cohesion: 0.67
Nodes (3): 3. Zero-Variance / Near-Constant Features, 4. Data Quality Notes, Feature Quality Report — D1 Gold Direction Prediction

### Community 177 - "GPU vs CPU (XGBoost, Quadro T2000 4GB VRAM)"
Cohesion: 0.67
Nodes (3): GPU vs CPU (XGBoost, Quadro T2000 4GB VRAM), Prediction time, Training time

### Community 178 - "Balanced accuracy by regime"
Cohesion: 0.67
Nodes (3): Balanced accuracy by regime, Logistic Regression strongest in HIGH STRONG_DOWN, XGBoost weakest in LOW STRONG_DOWN

### Community 179 - "Observations by regime for pooled Logistic Regression folds"
Cohesion: 0.67
Nodes (3): HIGH STRONG_DOWN most frequent, LOW STRONG_DOWN least frequent, Observations by regime for pooled Logistic Regression folds

### Community 180 - "ROC AUC by regime for three models"
Cohesion: 0.67
Nodes (3): Random Forest highest in LOW STRONG_DOWN, ROC AUC by regime for three models, XGBoost highest in HIGH STRONG_DOWN

### Community 181 - "Original versus G6 on six test metrics"
Cohesion: 0.67
Nodes (3): All three models lose accuracy and ROC AUC, Logistic Regression gains balanced accuracy and MCC, Original versus G6 on six test metrics

### Community 182 - "Tree model feature importance"
Cohesion: 0.67
Nodes (3): ROC 5 and log momentum 5 lead XGBoost gain, Tree model feature importance, US10Y leads Random Forest impurity importance

### Community 183 - "Fold level metrics across three classifiers"
Cohesion: 0.67
Nodes (3): Fold level metrics across three classifiers, Logistic Regression balanced accuracy rises across folds, Random Forest ROC AUC peaks in fold 1

### Community 184 - "Regime performance by balanced accuracy"
Cohesion: 0.67
Nodes (3): Logistic Regression and XGBoost strongest in HIGH STRONG_DOWN, Random Forest near 0.5 across regimes, Regime performance by balanced accuracy

## Ambiguous Edges - Review These
- `Experiment B (External Indicators)` → `FRED API (St. Louis Fed)`  [AMBIGUOUS]
  EXPERIMENT_B_VERIFICATION_REPORT.md · relation: shares_data_with
- `Experiment B (External Indicators)` → `US10Y (10-Year Treasury Yield)`  [AMBIGUOUS]
  EXPERIMENT_B_VERIFICATION_REPORT.md · relation: shares_data_with

## Knowledge Gaps
- **1109 isolated node(s):** `fyp-1`, `3. Best Feature Group per Model (by balanced accuracy)`, `4. Feature Group Contribution Analysis`, `5. Feature Importance (tree-based models)`, `6. Consistency Across Folds` (+1104 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 1431 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **32 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `c. Existing evaluation scripts and metrics` connect `Evaluation Inventory` to `Project Inspection Report — D1 Gold Trading FYP`, `outputs/results/pooled_predictions.joblib`, `run_walk_forward_experiment_b()`, `Experiment-specific result CSVs`, `evaluate.py`, `models.py`?**
  _High betweenness centrality (0.060) - this node is a cross-community bridge._
- **What connects `fyp-1`, `3. Best Feature Group per Model (by balanced accuracy)`, `4. Feature Group Contribution Analysis` to the rest of the system?**
  _1109 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `optimize.py` be split into smaller, more focused modules?**
  _Cohesion score 0.12962962962962962 - nodes in this community are weakly interconnected._
- **Why does `Project Inspection — D1 Gold Trading Decision-Support System` connect `Project Inspection — D1 Gold Trading Decision-Support System` to `Pipeline stages`, `9. What Is Incorrect / Problematic`, `Walk-forward configuration (evaluate_framework.py / models/train_d1.py)`, `Feature list (TECH_FEATURES, 31 columns)`, `10. What Needs Fixing (Prioritized)`, `Experiment A (aggregate_results_A.csv) — mean across 3 folds`, `evaluate.py`, `External features (EXT_FEATURES, 14 columns — us10y absent in practice)`, `run_evaluation.py`?**
  _High betweenness centrality (0.045) - this node is a cross-community bridge._
- **Should `baseline_evaluation.py` be split into smaller, more focused modules?**
  _Cohesion score 0.11612903225806452 - nodes in this community are weakly interconnected._

### Low-confidence Hints
_AMBIGUOUS edges — the extractor was unsure. Verify before acting on these._

- **What is the exact relationship between `Experiment B (External Indicators)` and `FRED API (St. Louis Fed)`?**
  _Edge tagged AMBIGUOUS (relation: shares_data_with) - confidence is low._
- **What is the exact relationship between `Experiment B (External Indicators)` and `US10Y (10-Year Treasury Yield)`?**
  _Edge tagged AMBIGUOUS (relation: shares_data_with) - confidence is low._