# Inference Time Report

Generated: 2026-11-20 02:23:16

Inference benchmarking for Logistic Regression, Random Forest, and XGBoost. Each timed call is `pipeline.predict(X_test)` on n = 200 test rows per fold. Warm-up runs (5) are excluded; 100 timed repeats are recorded per fold. Data loading and preprocessing occur outside the timed region.

### Aggregated results (pooled A + B, n = 1200)
| model  | mean_inference_s | median_inference_s | std_inference_s | min_inference_s | max_inference_s | ms_per_sample | samples_per_sec |
|--------|------------------|--------------------|-----------------|-----------------|-----------------|---------------|-----------------|
| logreg | 0.002200         | 0.001756           | 0.000961        | 0.001433        | 0.013610        | 0.011000      | 90906.873336    |
| rf     | 0.105833         | 0.102789           | 0.019281        | 0.085807        | 0.699901        | 0.529164      | 1889.775026     |
| xgb    | 0.005630         | 0.004445           | 0.002648        | 0.003237        | 0.059633        | 0.028150      | 35524.063868    |


### GPU inference
All models ran on CPU. GPU inference was not measured and no GPU synchronization is required. Whether GPU inference would be faster than CPU for this dataset cannot be determined from this benchmark.

### Graphs
- `results/inference_time/logistic_regression_inference_time.png`
- `results/inference_time/random_forest_inference_time.png`
- `results/inference_time/xgboost_inference_time.png`
- `results/inference_time/combined_inference_time_comparison.png`
- `results/inference_time/throughput_comparison.png`