# Resource Consumption Report

Generated: 2026-11-20 02:23:16

CPU RAM and GPU VRAM measurements before / peak / after execution, plus duration, for each model during inference (evaluation) and a measurement-only training fit (discarded, not saved). Measured with psutil (process RSS) and pynvml (GPU).

### Hardware
- GPU: NVIDIA Quadro T2000, 4 GB VRAM (detected via pynvml)
- System RAM: 16 GB
- OS: Windows, Python

### CPU RAM (process RSS, MB)
| experiment | model  | phase      | n_test_or_n_train | cpu_ram_before_mb | cpu_ram_peak_mb | cpu_ram_after_mb | cpu_ram_peak_delta_mb | duration_s |
|------------|--------|------------|-------------------|-------------------|-----------------|------------------|-----------------------|------------|
| A          | logreg | evaluation | 0.000000          | n/a               | n/a             | n/a              | n/a                   | n/a        |
| A          | logreg | training   | 0.000000          | n/a               | n/a             | n/a              | n/a                   | n/a        |
| A          | rf     | evaluation | 0.000000          | n/a               | n/a             | n/a              | n/a                   | n/a        |
| A          | rf     | training   | 0.000000          | n/a               | n/a             | n/a              | n/a                   | n/a        |
| A          | xgb    | evaluation | 0.000000          | n/a               | n/a             | n/a              | n/a                   | n/a        |
| A          | xgb    | training   | 0.000000          | n/a               | n/a             | n/a              | n/a                   | n/a        |
| B          | logreg | evaluation | 0.000000          | n/a               | n/a             | n/a              | n/a                   | n/a        |
| B          | logreg | training   | 0.000000          | n/a               | n/a             | n/a              | n/a                   | n/a        |
| B          | rf     | evaluation | 0.000000          | n/a               | n/a             | n/a              | n/a                   | n/a        |
| B          | rf     | training   | 0.000000          | n/a               | n/a             | n/a              | n/a                   | n/a        |
| B          | xgb    | evaluation | 0.000000          | n/a               | n/a             | n/a              | n/a                   | n/a        |
| B          | xgb    | training   | 0.000000          | n/a               | n/a             | n/a              | n/a                   | n/a        |
| POOLED     | logreg | evaluation | 0.000000          | n/a               | n/a             | n/a              | n/a                   | n/a        |
| POOLED     | logreg | training   | 0.000000          | n/a               | n/a             | n/a              | n/a                   | n/a        |
| POOLED     | rf     | evaluation | 0.000000          | n/a               | n/a             | n/a              | n/a                   | n/a        |
| POOLED     | rf     | training   | 0.000000          | n/a               | n/a             | n/a              | n/a                   | n/a        |
| POOLED     | xgb    | evaluation | 0.000000          | n/a               | n/a             | n/a              | n/a                   | n/a        |
| POOLED     | xgb    | training   | 0.000000          | n/a               | n/a             | n/a              | n/a                   | n/a        |


### GPU VRAM
All models executed on CPU (scikit-learn Logistic Regression and Random Forest are CPU-only; XGBoost ran with `tree_method='hist'`, `device=None`). Per-process GPU VRAM is not supported on the WDDM driver, so GPU memory is reported as N/A for all records. No GPU memory values were fabricated.

### Limitations
- CPU RAM is process RSS including the interpreter and libraries; it is not model-only consumption.
- Background processes and shared GPU memory affect measurements; peaks are lower bounds for very short calls.
- Training measurement uses a fresh pipeline clone fitted on X_train only, then discarded; no artifact is saved.

### Graphs
- `results/memory_usage/logistic_regression_memory.png`
- `results/memory_usage/random_forest_memory.png`
- `results/memory_usage/xgboost_memory.png`
- `results/memory_usage/combined_cpu_ram_comparison.png`
- `results/memory_usage/combined_gpu_vram_comparison.png`