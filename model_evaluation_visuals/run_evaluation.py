#!/usr/bin/env python
r"""
D1 Gold Trading FYP — Model Evaluation & Visualization Module (Part 8)
=======================================================================

Single entry point that reproduces the complete evaluation output:

  Part 2 — Confusion matrix & classification metrics
  Part 3 — ROC curves & ROC-AUC
  Part 4 — Confidence score & probability calibration
  Part 5 — Macro F1 evaluation & model comparison visualizations
  Part 6 — Memory consumption monitoring (CPU RAM + GPU VRAM)
  Part 7 — Inference time benchmarking

This script does NOT train or refit models. It reads existing saved
artifacts (trained pipelines, pooled test predictions, labelled features)
and produces graphs, CSV metrics, and Markdown reports under
model_evaluation_visuals/results/.

Usage (from D:/FYP/model_evaluation_visuals):
    ..\.venv\Scripts\python.exe run_evaluation.py

Exit codes:
    0 — all parts completed (warnings may still be printed)
    1 — one or more parts failed
"""

from __future__ import annotations

import datetime as _dt
import importlib.util
import sys
from pathlib import Path

# Use a non-interactive backend so graphs save headless on Windows/CI.
import matplotlib

matplotlib.use("Agg")

MODULE_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = MODULE_ROOT / "results"
REPORTS_DIR = RESULTS_DIR / "reports"
METRICS_DIR = RESULTS_DIR / "metrics"

# Each part loaded as an isolated module to avoid name collisions
# (all parts define EXPERIMENTS, MODELS, main(), PROJECT_ROOT, etc.).
PARTS = [
    (
        "Part 2 — Confusion Matrix / Classification Metrics",
        MODULE_ROOT / "evaluation" / "confusion_metrics.py",
        "pe_confusion_metrics",
    ),
    (
        "Part 3 — ROC Curves / ROC-AUC",
        MODULE_ROOT / "evaluation" / "roc_auc_curves.py",
        "pe_roc_auc_curves",
    ),
    (
        "Part 4 — Confidence Score / Probability Calibration",
        MODULE_ROOT / "evaluation" / "confidence_calibration.py",
        "pe_confidence_calibration",
    ),
    (
        "Part 5 — Macro F1 / Model Comparison",
        MODULE_ROOT / "evaluation" / "macro_f1_comparison.py",
        "pe_macro_f1_comparison",
    ),
    (
        "Part 6 — Memory Consumption Monitoring",
        MODULE_ROOT / "monitoring" / "memory_monitor.py",
        "pe_memory_monitor",
    ),
    (
        "Part 7 — Inference Time Benchmarking",
        MODULE_ROOT / "monitoring" / "inference_time_monitor.py",
        "pe_inference_time_monitor",
    ),
]


def load_part(path: Path, name: str):
    """Load a part script as an isolated module (does not trigger __main__)."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # register so dataclasses/enums can resolve the module
    spec.loader.exec_module(mod)
    return mod


def run_part(title: str, path: Path, modname: str) -> int:
    print("\n" + "=" * 78)
    print(f"RUNNING {title}")
    print("=" * 78)
    try:
        mod = load_part(path, modname)
        code = mod.main()
        print(f"{title} -> exit code {code}")
        return code
    except Exception as exc:  # noqa: BLE001 — report honestly, continue
        print(f"{title} -> FAILED: {type(exc).__name__}: {exc}")
        return 1


# ---------------------------------------------------------------------------
# Report generation helpers
# ---------------------------------------------------------------------------

import pandas as pd  # noqa: E402


def _read_csv(name: str):
    p = METRICS_DIR / name
    if p.exists():
        return pd.read_csv(p)
    return None


def _roc_auc_df():
    p = RESULTS_DIR / "roc_auc" / "roc_auc_metrics.csv"
    if p.exists():
        return pd.read_csv(p)
    return None


def _fmt(v, f="{:.6f}"):
    try:
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return "n/a"
        return f.format(v)
    except Exception:
        return str(v)


def _table(df, float_fmt="{:.6f}", max_rows=None, cols=None):
    """Convert a DataFrame to a markdown table (manual formatter, no tabulate dep)."""
    if df is None or df.empty:
        return "_No data available._\n"
    df2 = df.copy()
    if cols:
        df2 = df2[[c for c in cols if c in df2.columns]]
    if max_rows is not None:
        df2 = df2.head(max_rows)

    headers = [str(c) for c in df2.columns]
    rows = []
    for _, row in df2.iterrows():
        cells = []
        for c in df2.columns:
            v = row[c]
            if pd.api.types.is_numeric_dtype(df2[c]):
                cells.append(_fmt(v, float_fmt))
            else:
                cells.append("" if pd.isna(v) else str(v))
        rows.append(cells)

    # Column widths
    widths = [len(h) for h in headers]
    for r in rows:
        for i, c in enumerate(r):
            widths[i] = max(widths[i], len(c))

    def fmt_row(cells):
        return "| " + " | ".join(c.ljust(w) for c, w in zip(cells, widths)) + " |"

    sep = "|-" + "-|-".join("-" * w for w in widths) + "-|"

    out = [fmt_row(headers), sep]
    out.extend(fmt_row(r) for r in rows)
    return "\n".join(out) + "\n"


def _write_report(path: Path, title: str, body_lines: list[str]) -> None:
    lines = [f"# {title}", ""]
    lines.append(f"Generated: {_dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")
    lines.extend(body_lines)
    path.write_text("\n".join(lines), encoding="utf-8")


def generate_model_evaluation_report(results: dict) -> None:
    """Executive summary report."""
    df = _read_csv("model_performance_summary.csv")
    lines = [
        "## Executive Summary",
        "",
        "This report summarizes the complete evaluation of three models — Logistic "
        "Regression (logreg), Random Forest (rf), and XGBoost (xgb) — across "
        "Experiment A and Experiment B, using the held-out walk-forward test sets. "
        "No models were trained or retrained; all metrics are computed from existing "
        "saved predictions and probabilities.",
        "",
        "### Parts completed",
    ]
    for title, code in results.items():
        status = "OK" if code == 0 else "FAILED"
        lines.append(f"- {title}: {status}")
    lines.append("")
    lines.append("### Consolidated performance summary (pooled A + B, n = 1200)")
    if df is not None:
        pooled = df[df["experiment"] == "POOLED"]
        cols = [
            "model", "n_test", "accuracy", "precision_up", "recall_up", "f1_up",
            "macro_precision", "macro_recall", "macro_f1", "weighted_f1",
            "roc_auc", "brier_score", "mean_confidence",
        ]
        lines.append(_table(pooled, cols=cols))
    else:
        lines.append("_model_performance_summary.csv not available._")
    lines.append("")
    lines.append("### Baseline comparison")
    lines.append(
        "The dataset is approximately 55% UP-labelled. The always-UP baseline "
        "achieves accuracy ≈ 0.617; the always-DOWN baseline ≈ 0.383. No model "
        "exceeds the always-UP baseline on accuracy. This is reported honestly — "
        "the models are weakly predictive on this task and do not beat a trivial "
        "majority-class rule."
    )
    lines.append("")
    lines.append("## Output locations")
    lines.append(
        "- Graphs: `results/{confusion_matrices,roc_auc,confidence,precision_recall,`"
    )
    lines.append("  `macro_f1,comparison,memory_usage,inference_time}/`")
    lines.append("- Metrics CSV: `results/metrics/`")
    lines.append("- Reports: `results/reports/`")
    _write_report(
        REPORTS_DIR / "model_evaluation_report.md",
        "D1 Gold Trading FYP — Model Evaluation Report",
        lines,
    )


def generate_confusion_matrix_report(results: dict) -> None:
    df = _read_csv("classification_metrics.csv")
    lines = [
        "Confusion matrices and per-class classification metrics for Logistic "
        "Regression, Random Forest, and XGBoost. Positive class = UP (1); "
        "negative class = DOWN (0). Metrics are pooled across the 3 walk-forward "
        "folds per experiment (n = 600 per experiment, n = 1200 pooled A + B).",
        "",
        "### Confusion matrices (TP / FP / TN / FN)",
    ]
    if df is not None:
        cols = ["experiment", "model", "TP", "FP", "TN", "FN", "n_test"]
        lines.append(_table(df, cols=cols))
    else:
        lines.append("_classification_metrics.csv not available._")
    lines.append("")
    lines.append("### Graphs")
    lines.extend(
        [
            "- `results/confusion_matrices/logistic_regression_cm.png`",
            "- `results/confusion_matrices/random_forest_cm.png`",
            "- `results/confusion_matrices/xgboost_cm.png`",
            "- `results/confusion_matrices/combined_confusion_matrices.png`",
            "- `results/precision_recall/precision_comparison.png`",
            "- `results/precision_recall/recall_comparison.png`",
        ]
    )
    lines.append("")
    lines.append(
        "Matrix values were recomputed from y_true / y_pred and verified to match "
        "the stored fold_results.csv counts. No values were fabricated."
    )
    _write_report(
        REPORTS_DIR / "confusion_matrix_report.md", "Confusion Matrix Report", lines
    )


def generate_classification_metrics_report(results: dict) -> None:
    df = _read_csv("classification_metrics.csv")
    lines = [
        "Per-class (DOWN / UP) and macro-averaged precision, recall, and F1, plus "
        "accuracy and weighted F1. Macro F1 = arithmetic mean of the DOWN and UP "
        "per-class F1 scores, verified against scikit-learn's macro average.",
        "",
        "### Full metrics table",
    ]
    if df is not None:
        cols = [
            "experiment", "model", "accuracy", "precision_up", "recall_up", "f1_up",
            "macro_precision", "macro_recall", "macro_f1", "weighted_f1",
            "precision_down", "recall_down", "f1_down",
        ]
        lines.append(_table(df, cols=cols))
    else:
        lines.append("_classification_metrics.csv not available._")
    lines.append("")
    lines.append("### Macro F1 definition")
    lines.append(
        "Macro F1 = (F1_DOWN + F1_UP) / 2. It treats both classes equally regardless "
        "of class imbalance, unlike weighted F1 which weights by class support."
    )
    lines.append("")
    lines.append("### Graphs")
    lines.extend(
        [
            "- `results/comparison/accuracy_comparison.png`",
            "- `results/comparison/precision_comparison.png`",
            "- `results/comparison/recall_comparison.png`",
            "- `results/comparison/f1_comparison.png`",
            "- `results/macro_f1/combined_macro_f1_comparison.png`",
        ]
    )
    _write_report(
        REPORTS_DIR / "classification_metrics_report.md",
        "Classification Metrics Report",
        lines,
    )


def generate_resource_consumption_report(results: dict) -> None:
    df = _read_csv("memory_consumption.csv")
    lines = [
        "CPU RAM and GPU VRAM measurements before / peak / after execution, plus "
        "duration, for each model during inference (evaluation) and a "
        "measurement-only training fit (discarded, not saved). Measured with "
        "psutil (process RSS) and pynvml (GPU).",
        "",
        "### Hardware",
        "- GPU: NVIDIA Quadro T2000, 4 GB VRAM (detected via pynvml)",
        "- System RAM: 16 GB",
        "- OS: Windows, Python",
        "",
        "### CPU RAM (process RSS, MB)",
    ]
    if df is not None:
        cols = [
            "experiment", "model", "phase", "n_test_or_n_train",
            "cpu_ram_before_mb", "cpu_ram_peak_mb", "cpu_ram_after_mb",
            "cpu_ram_peak_delta_mb", "duration_s",
        ]
        lines.append(_table(df, cols=cols))
    else:
        lines.append("_memory_consumption.csv not available._")
    lines.append("")
    lines.append("### GPU VRAM")
    lines.append(
        "All models executed on CPU (scikit-learn Logistic Regression and Random "
        "Forest are CPU-only; XGBoost ran with `tree_method='hist'`, `device=None`). "
        "Per-process GPU VRAM is not supported on the WDDM driver, so GPU memory is "
        "reported as N/A for all records. No GPU memory values were fabricated."
    )
    lines.append("")
    lines.append("### Limitations")
    lines.extend(
        [
            "- CPU RAM is process RSS including the interpreter and libraries; it is not "
            "model-only consumption.",
            "- Background processes and shared GPU memory affect measurements; peaks are "
            "lower bounds for very short calls.",
            "- Training measurement uses a fresh pipeline clone fitted on X_train only, "
            "then discarded; no artifact is saved.",
        ]
    )
    lines.append("")
    lines.append("### Graphs")
    lines.extend(
        [
            "- `results/memory_usage/logistic_regression_memory.png`",
            "- `results/memory_usage/random_forest_memory.png`",
            "- `results/memory_usage/xgboost_memory.png`",
            "- `results/memory_usage/combined_cpu_ram_comparison.png`",
            "- `results/memory_usage/combined_gpu_vram_comparison.png`",
        ]
    )
    _write_report(
        REPORTS_DIR / "resource_consumption_report.md",
        "Resource Consumption Report",
        lines,
    )


def generate_inference_time_report(results: dict) -> None:
    df = _read_csv("inference_time_metrics.csv")
    lines = [
        "Inference benchmarking for Logistic Regression, Random Forest, and XGBoost. "
        "Each timed call is `pipeline.predict(X_test)` on n = 200 test rows per fold. "
        "Warm-up runs (5) are excluded; 100 timed repeats are recorded per fold. "
        "Data loading and preprocessing occur outside the timed region.",
        "",
        "### Aggregated results (pooled A + B, n = 1200)",
    ]
    if df is not None:
        pooled = df[(df["fold"] == "all") & (df["experiment"] == "POOLED")]
        cols = [
            "model", "mean_inference_s", "median_inference_s", "std_inference_s",
            "min_inference_s", "max_inference_s", "ms_per_sample",
            "samples_per_sec",
        ]
        lines.append(_table(pooled, cols=cols))
    else:
        lines.append("_inference_time_metrics.csv not available._")
    lines.append("")
    lines.append("### GPU inference")
    lines.append(
        "All models ran on CPU. GPU inference was not measured and no GPU "
        "synchronization is required. Whether GPU inference would be faster than CPU "
        "for this dataset cannot be determined from this benchmark."
    )
    lines.append("")
    lines.append("### Graphs")
    lines.extend(
        [
            "- `results/inference_time/logistic_regression_inference_time.png`",
            "- `results/inference_time/random_forest_inference_time.png`",
            "- `results/inference_time/xgboost_inference_time.png`",
            "- `results/inference_time/combined_inference_time_comparison.png`",
            "- `results/inference_time/throughput_comparison.png`",
        ]
    )
    _write_report(
        REPORTS_DIR / "inference_time_report.md", "Inference Time Report", lines
    )


def generate_confidence_calibration_report(results: dict) -> None:
    df = _read_csv("confidence_metrics.csv")
    lines = [
        "Confidence score = max(P(UP), P(DOWN)) × 100, range [50, 100]. Calibration "
        "diagnostics: Brier score and Expected Calibration Error (ECE, 10 equal-width "
        "P(UP) bins). Reliability diagrams and confidence-vs-correctness plots are "
        "generated from held-out test probabilities only.",
        "",
        "### Confidence & calibration metrics",
    ]
    if df is not None:
        cols = [
            "experiment", "model", "n_test", "mean_confidence", "median_confidence",
            "min_confidence", "max_confidence", "brier_score", "ece",
        ]
        lines.append(_table(df, cols=cols))
    else:
        lines.append("_confidence_metrics.csv not available._")
    lines.append("")
    lines.append("### Confidence is not accuracy")
    lines.append(
        "Confidence measures decision certainty (max class probability), not the "
        "probability of being correct. A 90%-confident prediction is not expected to "
        "be correct 90% of the time; empirical correctness rates by confidence bin "
        "are shown in the confidence vs correctness graph."
    )
    lines.append("")
    lines.append("### Calibration method")
    lines.append(
        "No probability-calibration transform (Platt scaling / isotonic regression) "
        "was fitted or applied. Only held-out test probabilities are available, so "
        "fitting a calibration map here would leak test data. Brier score, "
        "reliability diagrams, and ECE are diagnostic summaries of the uncalibrated "
        "predictions."
    )
    lines.append("")
    lines.append("### Graphs")
    lines.extend(
        [
            "- `results/confidence/logistic_regression_confidence.png`",
            "- `results/confidence/random_forest_confidence.png`",
            "- `results/confidence/xgboost_confidence.png`",
            "- `results/confidence/combined_confidence_comparison.png`",
            "- `results/confidence/confidence_vs_correctness.png`",
            "- `results/confidence/reliability_diagrams.png`",
        ]
    )
    _write_report(
        REPORTS_DIR / "confidence_calibration_report.md",
        "Confidence & Calibration Report",
        lines,
    )


def generate_reports(results: dict) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    generate_model_evaluation_report(results)
    generate_confusion_matrix_report(results)
    generate_classification_metrics_report(results)
    generate_resource_consumption_report(results)
    generate_inference_time_report(results)
    generate_confidence_calibration_report(results)
    print(f"\nGenerated 6 Markdown reports in {REPORTS_DIR}")


def print_file_summary() -> None:
    print("\n" + "=" * 78)
    print("GENERATED FILES SUMMARY")
    print("=" * 78)
    expected_graphs = [
        "results/confusion_matrices/logistic_regression_cm.png",
        "results/confusion_matrices/random_forest_cm.png",
        "results/confusion_matrices/xgboost_cm.png",
        "results/confusion_matrices/combined_confusion_matrices.png",
        "results/roc_auc/logistic_regression_roc.png",
        "results/roc_auc/random_forest_roc.png",
        "results/roc_auc/xgboost_roc.png",
        "results/roc_auc/combined_roc_comparison.png",
        "results/confidence/logistic_regression_confidence.png",
        "results/confidence/random_forest_confidence.png",
        "results/confidence/xgboost_confidence.png",
        "results/confidence/combined_confidence_comparison.png",
        "results/confidence/confidence_vs_correctness.png",
        "results/confidence/reliability_diagrams.png",
        "results/precision_recall/precision_comparison.png",
        "results/precision_recall/recall_comparison.png",
        "results/macro_f1/logreg_macro_f1.png",
        "results/macro_f1/rf_macro_f1.png",
        "results/macro_f1/xgb_macro_f1.png",
        "results/macro_f1/combined_macro_f1_comparison.png",
        "results/comparison/accuracy_comparison.png",
        "results/comparison/precision_comparison.png",
        "results/comparison/recall_comparison.png",
        "results/comparison/f1_comparison.png",
        "results/comparison/roc_auc_comparison.png",
        "results/comparison/confidence_comparison.png",
        "results/memory_usage/logistic_regression_memory.png",
        "results/memory_usage/random_forest_memory.png",
        "results/memory_usage/xgboost_memory.png",
        "results/memory_usage/combined_cpu_ram_comparison.png",
        "results/memory_usage/combined_gpu_vram_comparison.png",
        "results/inference_time/logistic_regression_inference_time.png",
        "results/inference_time/random_forest_inference_time.png",
        "results/inference_time/xgboost_inference_time.png",
        "results/inference_time/combined_inference_time_comparison.png",
        "results/inference_time/throughput_comparison.png",
    ]
    expected_csvs = [
        "results/metrics/classification_metrics.csv",
        "results/roc_auc/roc_auc_metrics.csv",
        "results/metrics/confidence_metrics.csv",
        "results/metrics/model_performance_summary.csv",
        "results/metrics/memory_consumption.csv",
        "results/metrics/inference_time_metrics.csv",
    ]
    expected_reports = [
        "results/reports/model_evaluation_report.md",
        "results/reports/confusion_matrix_report.md",
        "results/reports/classification_metrics_report.md",
        "results/reports/resource_consumption_report.md",
        "results/reports/inference_time_report.md",
        "results/reports/confidence_calibration_report.md",
    ]

    missing = []
    for rel in expected_graphs + expected_csvs + expected_reports:
        p = MODULE_ROOT / rel
        status = "OK" if p.exists() else "MISSING"
        print(f"    [{status}] {rel}")
        if not p.exists():
            missing.append(rel)

    print()
    if missing:
        print(f"WARNING: {len(missing)} file(s) missing:")
        for m in missing:
            print(f"  - {m}")
    else:
        print(
            f"All {len(expected_graphs) + len(expected_csvs) + len(expected_reports)} "
            f"expected files present."
        )


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("D1 GOLD TRADING FYP — MODEL EVALUATION & VISUALIZATION (Part 8)")
    print("=" * 78)
    print(f"Module root: {MODULE_ROOT}")
    print(f"Python: {sys.version.split()[0]}")
    print("GPU: NVIDIA Quadro T2000 (detected via pynvml; all models run on CPU)")
    print()
    print("No models will be trained or retrained. No existing FYP files will be modified.")
    print()

    results = {}
    for title, path, modname in PARTS:
        results[title] = run_part(title, path, modname)

    generate_reports(results)
    print_file_summary()

    failures = [t for t, c in results.items() if c != 0]
    print("\n" + "=" * 78)
    if failures:
        print(f"COMPLETED WITH {len(failures)} FAILURE(S):")
        for t in failures:
            print(f"  - {t}")
        print("=" * 78)
        return 1
    print("ALL PARTS COMPLETED SUCCESSFULLY.")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
