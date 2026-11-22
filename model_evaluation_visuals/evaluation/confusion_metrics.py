"""Confusion matrices and classification metrics for the D1 gold FYP.

Part 2 (confusion matrix / classification metrics) only. This script consumes
the existing out-of-sample predictions stored in
``outputs/results/pooled_predictions.joblib`` and the stored confusion counts in
``outputs/results/fold_results.csv``. It never trains, refits, tunes, or
modifies any model, split, prediction, or existing FYP artifact.

Positive class = UP (1). Negative class = DOWN (0).

Run with the project venv:

    D:/FYP/.venv/Scripts/python.exe model_evaluation_visuals/evaluation/confusion_metrics.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

HERE = Path(__file__).resolve()
MODULE_ROOT = HERE.parents[1]
PROJECT_ROOT = HERE.parents[2]
RESULTS_SRC = PROJECT_ROOT / "outputs" / "results"
POOLED_PATH = RESULTS_SRC / "pooled_predictions.joblib"
FOLD_RESULTS_PATH = RESULTS_SRC / "fold_results.csv"

OUT_ROOT = MODULE_ROOT / "results"
CM_DIR = OUT_ROOT / "confusion_matrices"
PR_DIR = OUT_ROOT / "precision_recall"
METRICS_DIR = OUT_ROOT / "metrics"

EXPERIMENTS = ["A", "B"]
MODELS = ["logreg", "rf", "xgb"]
MODEL_LABELS = {
    "logreg": "Logistic Regression",
    "rf": "Random Forest",
    "xgb": "XGBoost",
}
CLASS_TICKS = ["DOWN (0)", "UP (1)"]
LABELS = [0, 1]


def load_predictions() -> list[dict]:
    if not POOLED_PATH.exists():
        raise FileNotFoundError(f"Missing pooled predictions: {POOLED_PATH}")
    records = joblib.load(POOLED_PATH)
    if not isinstance(records, list):
        raise TypeError(f"Expected a list of records, got {type(records)}")
    return records


def as_int_arrays(record: dict) -> tuple[np.ndarray, np.ndarray]:
    y_true = np.asarray(record["y_true"], dtype=int)
    y_pred = np.asarray(record["y_pred"], dtype=int)
    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"Shape mismatch for {record['experiment']}/{record['model']}/"
            f"fold {record['fold']}: {y_true.shape} vs {y_pred.shape}"
        )
    return y_true, y_pred


def verify_records(records: list[dict]) -> None:
    print("=" * 78)
    print("VERIFICATION")
    print("=" * 78)

    print(f"[1] Loaded pooled_predictions.joblib: {len(records)} records")
    if len(records) != 18:
        raise AssertionError(f"Expected 18 records, found {len(records)}")
    expected = {(e, m, f) for e in EXPERIMENTS for m in MODELS for f in range(3)}
    found = {(r["experiment"], r["model"], r["fold"]) for r in records}
    if found != expected:
        raise AssertionError(
            f"Unexpected (experiment, model, fold) coverage.\n"
            f"Missing: {sorted(expected - found)}\n"
            f"Extra: {sorted(found - expected)}"
        )
    print("    Coverage OK: 2 experiments x 3 models x 3 folds = 18 records")

    print("[2] Checking y_true is identical across models within (experiment, fold)")
    by_pair: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    for r in records:
        key = (r["experiment"], r["fold"])
        by_pair.setdefault(key, {})[r["model"]] = as_int_arrays(r)[0]
    for (experiment, fold), per_model in sorted(by_pair.items()):
        ref_model = MODELS[0]
        ref = per_model[ref_model]
        for model in MODELS[1:]:
            if not np.array_equal(ref, per_model[model]):
                raise AssertionError(
                    f"y_true mismatch for experiment {experiment}, fold {fold}: "
                    f"{ref_model} vs {model}"
                )
        print(
            f"    exp {experiment} fold {fold}: y_true identical across "
            f"{', '.join(MODELS)} (n={len(ref)})"
        )

    print("[3] Recomputing TP/FP/TN/FN and comparing to fold_results.csv")
    fold_df = pd.read_csv(FOLD_RESULTS_PATH)
    stored = {
        (str(row.experiment), str(row.model), int(row.fold)): row
        for row in fold_df.itertuples(index=False)
    }
    mismatches = 0
    for r in records:
        y_true, y_pred = as_int_arrays(r)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=LABELS).ravel()
        key = (str(r["experiment"]), str(r["model"]), int(r["fold"]))
        if key not in stored:
            raise AssertionError(f"No stored row in fold_results.csv for {key}")
        row = stored[key]
        recomputed = (int(tn), int(fp), int(fn), int(tp))
        saved = (int(row.tn), int(row.fp), int(row.fn), int(row.tp))
        if recomputed != saved:
            mismatches += 1
            print(f"    MISMATCH {key}: recomputed={recomputed} stored={saved}")
        else:
            print(f"    match {key}: tn={tn} fp={fp} fn={fn} tp={tp}")
    if mismatches:
        raise AssertionError(f"{mismatches} fold confusion-count mismatches")
    print("    All 18 fold confusion counts match fold_results.csv")
    print()


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=LABELS).ravel()
    per_class_precision = precision_score(
        y_true, y_pred, labels=LABELS, average=None, zero_division=0
    )
    per_class_recall = recall_score(
        y_true, y_pred, labels=LABELS, average=None, zero_division=0
    )
    per_class_f1 = f1_score(
        y_true, y_pred, labels=LABELS, average=None, zero_division=0
    )
    return {
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_up": float(per_class_precision[1]),
        "recall_up": float(per_class_recall[1]),
        "f1_up": float(per_class_f1[1]),
        "macro_precision": float(
            precision_score(
                y_true, y_pred, labels=LABELS, average="macro", zero_division=0
            )
        ),
        "macro_recall": float(
            recall_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)
        ),
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(y_true, y_pred, labels=LABELS, average="weighted", zero_division=0)
        ),
        "precision_down": float(per_class_precision[0]),
        "recall_down": float(per_class_recall[0]),
        "f1_down": float(per_class_f1[0]),
        "n_test": int(len(y_true)),
    }


def build_metric_rows(records: list[dict]) -> pd.DataFrame:
    rows: list[dict] = []
    for experiment in EXPERIMENTS:
        for model in MODELS:
            y_true = np.concatenate(
                [
                    as_int_arrays(r)[0]
                    for r in records
                    if r["experiment"] == experiment and r["model"] == model
                ]
            )
            y_pred = np.concatenate(
                [
                    as_int_arrays(r)[1]
                    for r in records
                    if r["experiment"] == experiment and r["model"] == model
                ]
            )
            metrics = compute_metrics(y_true, y_pred)
            rows.append({"experiment": experiment, "model": model, **metrics})

    for model in MODELS:
        y_true = np.concatenate(
            [as_int_arrays(r)[0] for r in records if r["model"] == model]
        )
        y_pred = np.concatenate(
            [as_int_arrays(r)[1] for r in records if r["model"] == model]
        )
        metrics = compute_metrics(y_true, y_pred)
        rows.append({"experiment": "POOLED", "model": model, **metrics})

    columns = [
        "experiment",
        "model",
        "TP",
        "FP",
        "TN",
        "FN",
        "accuracy",
        "precision_up",
        "recall_up",
        "f1_up",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1",
        "precision_down",
        "recall_down",
        "f1_down",
        "n_test",
    ]
    return pd.DataFrame(rows)[columns]


def _draw_cm(ax, matrix: np.ndarray, title: str, cmap: str = "Blues") -> None:
    im = ax.imshow(matrix, interpolation="nearest", cmap=cmap)
    tags = np.array([["TN", "FP"], ["FN", "TP"]])
    total = matrix.sum()
    vmax = matrix.max() if matrix.max() > 0 else 1
    for i in range(2):
        for j in range(2):
            value = int(matrix[i, j])
            pct = 100.0 * value / total if total else 0.0
            color = "white" if value > 0.6 * vmax else "black"
            ax.text(
                j,
                i,
                f"{tags[i, j]}\n{value}\n({pct:.1f}%)",
                ha="center",
                va="center",
                color=color,
                fontsize=11,
                fontweight="bold",
            )
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_ylabel("Actual (0=DOWN, 1=UP)")
    ax.set_xlabel("Predicted (0=DOWN, 1=UP)")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(CLASS_TICKS)
    ax.set_yticklabels(CLASS_TICKS)
    return im


def plot_individual_confusion_matrices(pooled_mats: dict[str, np.ndarray]) -> None:
    for model in MODELS:
        matrix = pooled_mats[model]
        fig, ax = plt.subplots(figsize=(6.4, 5.4))
        im = _draw_cm(
            ax,
            matrix,
            f"{MODEL_LABELS[model]} — Pooled Confusion Matrix\n"
            f"(Experiments A+B, n={int(matrix.sum())})",
        )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Count")
        fig.tight_layout()
        out = CM_DIR / f"{MODEL_LABELS[model].lower().replace(' ', '_')}_cm.png"
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print(f"    wrote {out.relative_to(MODULE_ROOT)}")


def plot_combined_confusion_matrices(pooled_mats: dict[str, np.ndarray]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
    vmax = max(int(m.max()) for m in pooled_mats.values()) or 1
    for ax, model in zip(axes, MODELS):
        matrix = pooled_mats[model]
        im = _draw_cm(
            ax,
            matrix,
            f"{MODEL_LABELS[model]}\n(n={int(matrix.sum())})",
        )
        im.set_clim(0, vmax)
    fig.suptitle(
        "Confusion Matrices — Pooled Across Experiments A+B (n=1200 per model)",
        fontsize=14,
        fontweight="bold",
    )
    fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02, label="Count")
    fig.subplots_adjust(top=0.82, bottom=0.12, left=0.05, right=0.90, wspace=0.28)
    out = CM_DIR / "combined_confusion_matrices.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"    wrote {out.relative_to(MODULE_ROOT)}")


def _grouped_bar(metric: str, ylabel: str, title: str, out_path: Path, df: pd.DataFrame) -> None:
    x = np.arange(len(MODELS))
    width = 0.26
    series = [
        ("A", "Experiment A", "#4C72B0"),
        ("B", "Experiment B", "#DD8452"),
        ("POOLED", "Pooled A+B", "#55A868"),
    ]
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    for idx, (key, label, color) in enumerate(series):
        values = [
            float(
                df[(df["experiment"] == key) & (df["model"] == model)][metric].iloc[0]
            )
            for model in MODELS
        ]
        offset = (idx - 1) * width
        bars = ax.bar(x + offset, values, width, label=label, color=color)
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.008,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
                rotation=0,
            )
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[m] for m in MODELS])
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontweight="bold")
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(title="Evaluation set", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"    wrote {out_path.relative_to(MODULE_ROOT)}")


def plot_precision_recall_bars(df: pd.DataFrame) -> None:
    _grouped_bar(
        "precision_up",
        "Precision (UP class)",
        "Precision (UP class) by Model and Experiment",
        PR_DIR / "precision_comparison.png",
        df,
    )
    _grouped_bar(
        "recall_up",
        "Recall (UP class)",
        "Recall (UP class) by Model and Experiment",
        PR_DIR / "recall_comparison.png",
        df,
    )


def print_metrics(df: pd.DataFrame) -> None:
    print("=" * 78)
    print("COMPUTED CLASSIFICATION METRICS")
    print("=" * 78)
    show_cols = [
        "experiment",
        "model",
        "TP",
        "FP",
        "TN",
        "FN",
        "accuracy",
        "precision_up",
        "recall_up",
        "f1_up",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1",
        "precision_down",
        "recall_down",
        "f1_down",
        "n_test",
    ]
    with pd.option_context(
        "display.max_columns", None,
        "display.width", 240,
        "display.float_format", lambda v: f"{v:.4f}",
    ):
        print(df[show_cols].to_string(index=False))
    print()


def main() -> int:
    for directory in (CM_DIR, PR_DIR, METRICS_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    records = load_predictions()
    verify_records(records)

    metrics_df = build_metric_rows(records)

    csv_path = METRICS_DIR / "classification_metrics.csv"
    metrics_df.to_csv(csv_path, index=False, float_format="%.6f")
    print(f"    wrote {csv_path.relative_to(MODULE_ROOT)}")

    pooled_mats: dict[str, np.ndarray] = {}
    for model in MODELS:
        y_true = np.concatenate(
            [as_int_arrays(r)[0] for r in records if r["model"] == model]
        )
        y_pred = np.concatenate(
            [as_int_arrays(r)[1] for r in records if r["model"] == model]
        )
        pooled_mats[model] = confusion_matrix(y_true, y_pred, labels=LABELS)

    print()
    print("=" * 78)
    print("WRITING FIGURES")
    print("=" * 78)
    plot_individual_confusion_matrices(pooled_mats)
    plot_combined_confusion_matrices(pooled_mats)
    plot_precision_recall_bars(metrics_df)
    print()

    print_metrics(metrics_df)

    expected_outputs = [
        CM_DIR / "logistic_regression_cm.png",
        CM_DIR / "random_forest_cm.png",
        CM_DIR / "xgboost_cm.png",
        CM_DIR / "combined_confusion_matrices.png",
        PR_DIR / "precision_comparison.png",
        PR_DIR / "recall_comparison.png",
        csv_path,
    ]
    missing = [p for p in expected_outputs if not p.exists()]
    if missing:
        print("ERROR: missing outputs:")
        for p in missing:
            print(f"    {p}")
        return 1

    print("=" * 78)
    print(f"SUCCESS: all {len(expected_outputs)} output files exist")
    print("=" * 78)
    for p in expected_outputs:
        print(f"    {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
