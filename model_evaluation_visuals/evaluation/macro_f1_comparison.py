"""Macro-F1 evaluation and model-comparison visualisations (Part 5).

This script consumes the existing held-out test predictions and probabilities in
``outputs/results/pooled_predictions.joblib`` (18 records: 2 experiments x
3 models x 3 folds) and cross-checks the stored confusion counts in
``outputs/results/fold_results.csv``. It never trains, refits, tunes, or
modifies any model, split, prediction, or existing FYP artifact.

Positive class = UP (1). Negative class = DOWN (0). ``y_prob`` is P(UP).

Macro F1 is computed explicitly as the arithmetic mean of the DOWN and UP
per-class F1 scores, then checked against scikit-learn's macro average.

Run with the project venv:

    D:/FYP/.venv/Scripts/python.exe model_evaluation_visuals/evaluation/macro_f1_comparison.py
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
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

HERE = Path(__file__).resolve()
MODULE_ROOT = HERE.parents[1]
PROJECT_ROOT = HERE.parents[2]
RESULTS_SRC = PROJECT_ROOT / "outputs" / "results"
POOLED_PATH = RESULTS_SRC / "pooled_predictions.joblib"
FOLD_RESULTS_PATH = RESULTS_SRC / "fold_results.csv"

OUT_ROOT = MODULE_ROOT / "results"
MACRO_F1_DIR = OUT_ROOT / "macro_f1"
COMPARISON_DIR = OUT_ROOT / "comparison"
METRICS_DIR = OUT_ROOT / "metrics"
SUMMARY_CSV = METRICS_DIR / "model_performance_summary.csv"

EXPERIMENTS = ["A", "B"]
EXPERIMENT_GROUPS = ["A", "B", "POOLED"]
MODELS = ["logreg", "rf", "xgb"]
MODEL_LABELS = {
    "logreg": "Logistic Regression",
    "rf": "Random Forest",
    "xgb": "XGBoost",
}
MODEL_COLORS = {
    "logreg": "#4C72B0",
    "rf": "#DD8452",
    "xgb": "#55A868",
}
EXPERIMENT_LABELS = {
    "A": "Experiment A",
    "B": "Experiment B",
    "POOLED": "Pooled A+B",
}
MODEL_FILENAMES = {
    "logreg": "logreg_macro_f1.png",
    "rf": "rf_macro_f1.png",
    "xgb": "xgb_macro_f1.png",
}
LABELS = [0, 1]
N_FOLDS = 3
TEST_SIZE = 200
N_PER_EXPERIMENT = N_FOLDS * TEST_SIZE
N_POOLED = len(EXPERIMENTS) * N_PER_EXPERIMENT

BASELINE_NOTE = (
    "Baselines (always-UP / always-DOWN) emit deterministic labels and have no "
    "probability output, so roc_auc, brier_score, and mean_confidence are "
    "reported as n/a. Macro F1 is still computed as mean(F1_DOWN, F1_UP)."
)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10.5,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
        "legend.frameon": True,
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
    }
)


def load_predictions() -> list[dict]:
    if not POOLED_PATH.exists():
        raise FileNotFoundError(f"Missing pooled predictions: {POOLED_PATH}")
    records = joblib.load(POOLED_PATH)
    if not isinstance(records, list):
        raise TypeError(f"Expected a list of records, got {type(records)}")
    return records


def as_arrays(record: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y_true = np.asarray(record["y_true"], dtype=int)
    y_pred = np.asarray(record["y_pred"], dtype=int)
    y_prob = np.asarray(record["y_prob"], dtype=float)
    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"Shape mismatch (y_true vs y_pred) for "
            f"{record['experiment']}/{record['model']}/fold {record['fold']}: "
            f"{y_true.shape} vs {y_pred.shape}"
        )
    if y_prob.shape != y_true.shape:
        raise ValueError(
            f"Shape mismatch (y_true vs y_prob) for "
            f"{record['experiment']}/{record['model']}/fold {record['fold']}: "
            f"{y_true.shape} vs {y_prob.shape}"
        )
    return y_true, y_pred, y_prob


def verify_records(records: list[dict]) -> None:
    print("=" * 78)
    print("VERIFICATION")
    print("=" * 78)

    print(f"[1] Loaded pooled_predictions.joblib: {len(records)} records")
    if len(records) != 18:
        raise AssertionError(f"Expected 18 records, found {len(records)}")
    expected = {(e, m, f) for e in EXPERIMENTS for m in MODELS for f in range(N_FOLDS)}
    found = {(r["experiment"], r["model"], int(r["fold"])) for r in records}
    if found != expected:
        raise AssertionError(
            f"Unexpected (experiment, model, fold) coverage.\n"
            f"Missing: {sorted(expected - found)}\n"
            f"Extra: {sorted(found - expected)}"
        )
    print("    Coverage OK: 2 experiments x 3 models x 3 folds = 18 records")

    print("[2] Checking y_prob are probabilities in [0, 1] and non-binary")
    global_min = np.inf
    global_max = -np.inf
    unique_counts: list[int] = []
    for record in records:
        y_true, y_pred, y_prob = as_arrays(record)
        if not np.all(np.isfinite(y_prob)):
            raise AssertionError(
                f"Non-finite probability for {record['experiment']}/"
                f"{record['model']}/fold {record['fold']}"
            )
        if np.any(y_prob < 0.0) or np.any(y_prob > 1.0):
            raise AssertionError(
                f"Probability outside [0, 1] for {record['experiment']}/"
                f"{record['model']}/fold {record['fold']}"
            )
        if not set(np.unique(y_true)).issubset({0, 1}):
            raise AssertionError(
                f"y_true is not binary for {record['experiment']}/"
                f"{record['model']}/fold {record['fold']}"
            )
        if not set(np.unique(y_pred)).issubset({0, 1}):
            raise AssertionError(
                f"y_pred is not binary for {record['experiment']}/"
                f"{record['model']}/fold {record['fold']}"
            )
        n_unique = int(np.unique(y_prob).size)
        if n_unique <= 2:
            raise AssertionError(
                f"y_prob looks binary (only {n_unique} unique values) for "
                f"{record['experiment']}/{record['model']}/fold {record['fold']}"
            )
        unique_counts.append(n_unique)
        global_min = min(global_min, float(y_prob.min()))
        global_max = max(global_max, float(y_prob.max()))
    print("    All 18 y_prob vectors finite and within [0, 1]")
    print(f"    Global P(UP) range: [{global_min:.6f}, {global_max:.6f}]")
    print(
        f"    Unique-probability counts per record: min={min(unique_counts)}, "
        f"max={max(unique_counts)} (all > 2, so not hard 0/1 labels)"
    )

    print("[3] Checking y_true is identical across models within (experiment, fold)")
    by_pair: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    for record in records:
        key = (record["experiment"], int(record["fold"]))
        by_pair.setdefault(key, {})[record["model"]] = as_arrays(record)[0]
    for (experiment, fold), per_model in sorted(by_pair.items()):
        reference_model = MODELS[0]
        reference = per_model[reference_model]
        for model in MODELS[1:]:
            if not np.array_equal(reference, per_model[model]):
                raise AssertionError(
                    f"y_true mismatch for experiment {experiment}, fold {fold}: "
                    f"{reference_model} vs {model}"
                )
        print(
            f"    exp {experiment} fold {fold}: y_true identical across "
            f"{', '.join(MODELS)} (n={len(reference)})"
        )

    print("[4] Recomputing TP/FP/TN/FN and comparing to fold_results.csv")
    fold_df = pd.read_csv(FOLD_RESULTS_PATH)
    stored = {
        (str(row.experiment), str(row.model), int(row.fold)): row
        for row in fold_df.itertuples(index=False)
    }
    mismatches = 0
    for record in records:
        y_true, y_pred, _ = as_arrays(record)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=LABELS).ravel()
        key = (str(record["experiment"]), str(record["model"]), int(record["fold"]))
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

    print("[5] Cross-checking pooled confusion counts against fold sums")
    for experiment in EXPERIMENT_GROUPS:
        for model in MODELS:
            selected = [
                r
                for r in records
                if r["model"] == model
                and (experiment == "POOLED" or r["experiment"] == experiment)
            ]
            y_true = np.concatenate([as_arrays(r)[0] for r in selected])
            y_pred = np.concatenate([as_arrays(r)[1] for r in selected])
            pooled_counts = confusion_matrix(y_true, y_pred, labels=LABELS).ravel()
            fold_sum = np.zeros(4, dtype=int)
            for record in selected:
                row = stored[
                    (
                        str(record["experiment"]),
                        str(record["model"]),
                        int(record["fold"]),
                    )
                ]
                fold_sum += np.array(
                    [int(row.tn), int(row.fp), int(row.fn), int(row.tp)]
                )
            if not np.array_equal(pooled_counts, fold_sum):
                raise AssertionError(
                    f"Pooled confusion mismatch for {experiment}/{model}: "
                    f"{pooled_counts.tolist()} vs {fold_sum.tolist()}"
                )
    print("    All pooled confusion counts equal the sum of their fold counts")
    print()


def collect_split(
    records: list[dict], model: str, experiment: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if experiment == "POOLED":
        selected = [r for r in records if r["model"] == model]
        expected_n = N_POOLED
    else:
        selected = [
            r for r in records if r["model"] == model and r["experiment"] == experiment
        ]
        expected_n = N_PER_EXPERIMENT
    selected.sort(key=lambda r: (str(r["experiment"]), int(r["fold"])))
    if not selected:
        raise ValueError(f"No records for model={model}, experiment={experiment}")
    arrays = [as_arrays(r) for r in selected]
    y_true = np.concatenate([a[0] for a in arrays])
    y_pred = np.concatenate([a[1] for a in arrays])
    y_prob = np.concatenate([a[2] for a in arrays])
    if y_true.size != expected_n:
        raise AssertionError(
            f"Unexpected n for model={model}, experiment={experiment}: "
            f"{y_true.size} (expected {expected_n})"
        )
    return y_true, y_pred, y_prob


def collect_truth(records: list[dict], experiment: str) -> np.ndarray:
    if experiment == "POOLED":
        selected = [r for r in records if r["model"] == MODELS[0]]
    else:
        selected = [
            r
            for r in records
            if r["model"] == MODELS[0] and r["experiment"] == experiment
        ]
    selected.sort(key=lambda r: (str(r["experiment"]), int(r["fold"])))
    return np.concatenate([as_arrays(r)[0] for r in selected])


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
) -> dict[str, float | int]:
    per_class_precision = precision_score(
        y_true, y_pred, labels=LABELS, average=None, zero_division=0
    )
    per_class_recall = recall_score(
        y_true, y_pred, labels=LABELS, average=None, zero_division=0
    )
    per_class_f1 = f1_score(
        y_true, y_pred, labels=LABELS, average=None, zero_division=0
    )
    macro_f1_explicit = float(np.mean(per_class_f1))
    macro_f1_sklearn = float(
        f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)
    )
    if not np.isclose(macro_f1_explicit, macro_f1_sklearn, atol=1e-12):
        raise AssertionError(
            f"Macro F1 mismatch: explicit={macro_f1_explicit} "
            f"sklearn={macro_f1_sklearn}"
        )

    if y_prob is None:
        roc_auc = float("nan")
        brier = float("nan")
        mean_confidence = float("nan")
    else:
        roc_auc = float(roc_auc_score(y_true, y_prob))
        brier = float(brier_score_loss(y_true, y_prob))
        mean_confidence = float(
            np.mean(np.maximum(y_prob, 1.0 - y_prob) * 100.0)
        )

    return {
        "n_test": int(y_true.size),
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
            recall_score(
                y_true, y_pred, labels=LABELS, average="macro", zero_division=0
            )
        ),
        "macro_f1": macro_f1_explicit,
        "weighted_f1": float(
            f1_score(
                y_true, y_pred, labels=LABELS, average="weighted", zero_division=0
            )
        ),
        "roc_auc": roc_auc,
        "brier_score": brier,
        "mean_confidence": mean_confidence,
        "f1_down": float(per_class_f1[0]),
    }


def build_summary(records: list[dict]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    for experiment in EXPERIMENT_GROUPS:
        for model in MODELS:
            y_true, y_pred, y_prob = collect_split(records, model, experiment)
            metrics = compute_metrics(y_true, y_pred, y_prob)
            rows.append(
                {
                    "experiment": experiment,
                    "model": model,
                    "baseline": "none",
                    **metrics,
                }
            )

    for experiment in EXPERIMENT_GROUPS:
        y_true = collect_truth(records, experiment)
        for baseline, label in (("always_up", "always_up"), ("always_down", "always_down")):
            y_pred = (
                np.ones_like(y_true) if baseline == "always_up" else np.zeros_like(y_true)
            )
            metrics = compute_metrics(y_true, y_pred, y_prob=None)
            rows.append(
                {
                    "experiment": experiment,
                    "model": label,
                    "baseline": label,
                    **metrics,
                }
            )

    columns = [
        "experiment",
        "model",
        "n_test",
        "accuracy",
        "precision_up",
        "recall_up",
        "f1_up",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1",
        "roc_auc",
        "brier_score",
        "mean_confidence",
        "f1_down",
        "baseline",
    ]
    return pd.DataFrame(rows)[columns]


def _save(fig, path: Path) -> None:
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"    wrote {path.relative_to(MODULE_ROOT)}")


def _annotate_bars(
    ax, bars, fmt: str = "{:.3f}", offset: float = 0.012
) -> None:
    for bar in bars:
        height = bar.get_height()
        if not np.isfinite(height):
            continue
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + offset,
            fmt.format(height),
            ha="center",
            va="bottom",
            fontsize=8.5,
        )


def plot_individual_macro_f1(model: str, summary: pd.DataFrame) -> None:
    row = summary[
        (summary["experiment"] == "POOLED") & (summary["model"] == model)
    ].iloc[0]
    color = MODEL_COLORS[model]

    fig, (ax_left, ax_right) = plt.subplots(
        1,
        2,
        figsize=(11.4, 5.0),
        gridspec_kw={"width_ratios": [1.0, 1.35]},
    )

    bars = ax_left.bar(
        [0],
        [row["macro_f1"]],
        width=0.5,
        color=color,
        alpha=0.9,
        edgecolor="black",
        linewidth=0.7,
    )
    _annotate_bars(ax_left, bars)
    ax_left.set_xlim(-0.8, 0.8)
    ax_left.set_ylim(0.0, 1.0)
    ax_left.set_xticks([0])
    ax_left.set_xticklabels(["Macro F1"])
    ax_left.set_ylabel("Score")
    ax_left.set_title(
        f"{MODEL_LABELS[model]} — Macro F1\n(pooled A+B, n={int(row['n_test'])})"
    )
    ax_left.grid(axis="y")
    ax_left.text(
        0.5,
        0.92,
        "Macro F1 = mean(F1_DOWN, F1_UP)",
        ha="center",
        va="top",
        fontsize=9,
        transform=ax_left.transAxes,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85},
    )

    class_positions = [0, 1]
    class_values = [row["f1_down"], row["f1_up"]]
    class_colors = ["#8172B2", color]
    class_bars = ax_right.bar(
        class_positions,
        class_values,
        width=0.55,
        color=class_colors,
        alpha=0.9,
        edgecolor="black",
        linewidth=0.7,
        label=["F1 DOWN (0)", "F1 UP (1)"],
    )
    _annotate_bars(ax_right, class_bars)
    ax_right.axhline(
        row["macro_f1"],
        color="#B22222",
        linestyle="--",
        linewidth=1.5,
        label=f"Macro F1 = {row['macro_f1']:.3f}",
    )
    ax_right.set_xlim(-0.7, 1.7)
    ax_right.set_ylim(0.0, 1.0)
    ax_right.set_xticks(class_positions)
    ax_right.set_xticklabels(["F1 DOWN (0)", "F1 UP (1)"])
    ax_right.set_ylabel("F1 score")
    ax_right.set_title("Per-class F1 breakdown (pooled A+B)")
    ax_right.grid(axis="y")
    ax_right.legend(loc="upper left", fontsize=9)

    fig.suptitle(
        f"{MODEL_LABELS[model]} — Macro-F1 evaluation",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save(fig, MACRO_F1_DIR / MODEL_FILENAMES[model])


def _grouped_comparison(
    summary: pd.DataFrame,
    metric: str,
    title: str,
    ylabel: str,
    ylim: tuple[float, float],
    filename: str,
    reference: float | None = None,
    value_format: str = "{:.3f}",
    footnote: str | None = None,
    output_dir: Path = COMPARISON_DIR,
) -> None:
    fig, ax = plt.subplots(figsize=(10.4, 5.6))
    x = np.arange(len(EXPERIMENT_GROUPS))
    width = 0.8 / len(MODELS)
    label_offset = (ylim[1] - ylim[0]) * 0.012

    for index, model in enumerate(MODELS):
        values = []
        for experiment in EXPERIMENT_GROUPS:
            match = summary[
                (summary["experiment"] == experiment)
                & (summary["model"] == model)
                & (summary["baseline"] == "none")
            ]
            values.append(float(match.iloc[0][metric]))
        offset = (index - (len(MODELS) - 1) / 2.0) * width
        bars = ax.bar(
            x + offset,
            values,
            width=width,
            color=MODEL_COLORS[model],
            alpha=0.9,
            edgecolor="black",
            linewidth=0.6,
            label=MODEL_LABELS[model],
        )
        _annotate_bars(ax, bars, value_format, offset=label_offset)

    if reference is not None:
        ax.axhline(
            reference,
            color="#555555",
            linestyle=":",
            linewidth=1.4,
            label=f"Reference = {reference:.2f}",
        )

    ax.set_xticks(x)
    ax.set_xticklabels([EXPERIMENT_LABELS[e] for e in EXPERIMENT_GROUPS])
    ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontweight="bold")
    ax.grid(axis="y")
    ax.legend(loc="upper right", fontsize=9, ncol=1)
    if footnote:
        fig.text(0.01, 0.01, footnote, fontsize=8.5, ha="left", va="bottom")
        fig.tight_layout(rect=(0, 0.04, 1, 1))
    else:
        fig.tight_layout()
    _save(fig, output_dir / filename)


def plot_combined_macro_f1(summary: pd.DataFrame) -> None:
    _grouped_comparison(
        summary=summary,
        metric="macro_f1",
        title="Macro F1 comparison: models across experiments",
        ylabel="Macro F1 score",
        ylim=(0.0, 1.0),
        filename="combined_macro_f1_comparison.png",
        value_format="{:.3f}",
        footnote=(
            "Macro F1 = arithmetic mean of the DOWN (0) and UP (1) per-class F1 "
            "scores. n=600 per experiment, n=1200 pooled A+B."
        ),
        output_dir=MACRO_F1_DIR,
    )


def plot_metric_comparisons(summary: pd.DataFrame) -> None:
    _grouped_comparison(
        summary,
        "accuracy",
        "Accuracy comparison: models across experiments",
        "Accuracy",
        (0.0, 1.0),
        "accuracy_comparison.png",
    )
    _grouped_comparison(
        summary,
        "precision_up",
        "Precision comparison (UP class): models across experiments",
        "Precision (UP)",
        (0.0, 1.0),
        "precision_comparison.png",
    )
    _grouped_comparison(
        summary,
        "recall_up",
        "Recall comparison (UP class): models across experiments",
        "Recall (UP)",
        (0.0, 1.0),
        "recall_comparison.png",
    )
    _grouped_comparison(
        summary,
        "f1_up",
        "F1 comparison (UP class): models across experiments",
        "F1 score (UP)",
        (0.0, 1.0),
        "f1_comparison.png",
    )
    _grouped_comparison(
        summary,
        "roc_auc",
        "ROC-AUC comparison: models across experiments",
        "ROC-AUC",
        (0.0, 1.0),
        "roc_auc_comparison.png",
        reference=0.5,
        footnote=(
            "ROC-AUC uses P(UP). A value of 0.5 corresponds to no ranking "
            "discrimination."
        ),
    )
    _grouped_comparison(
        summary,
        "mean_confidence",
        "Mean prediction confidence: models across experiments",
        "Mean confidence (%)",
        (50.0, 100.0),
        "confidence_comparison.png",
        reference=50.0,
        value_format="{:.1f}",
        footnote=(
            "Confidence = mean(max(P(UP), P(DOWN)) × 100). Confidence is not "
            "accuracy; a confident prediction is not necessarily correct."
        ),
    )


def print_metrics(summary: pd.DataFrame) -> None:
    display = summary.copy()
    display["experiment"] = display["experiment"].map(EXPERIMENT_LABELS)
    display["model"] = display.apply(
        lambda row: (
            MODEL_LABELS[row["model"]]
            if row["baseline"] == "none"
            else row["model"]
        ),
        axis=1,
    )
    columns = [
        "experiment",
        "model",
        "n_test",
        "accuracy",
        "precision_up",
        "recall_up",
        "f1_up",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1",
        "roc_auc",
        "brier_score",
        "mean_confidence",
        "f1_down",
    ]
    print("=" * 78)
    print("COMPUTED METRICS (all values from real y_true / y_pred / y_prob)")
    print("=" * 78)
    print(display[columns].to_string(index=False, na_rep="n/a", float_format=lambda v: f"{v:.6f}"))
    print()
    print(BASELINE_NOTE)
    print()


def print_constraints_note() -> None:
    print("=" * 78)
    print("NOTES")
    print("=" * 78)
    print("1. No model was trained, refit, or tuned. Only stored held-out test")
    print("   predictions and probabilities were read.")
    print("2. Macro F1 is the arithmetic mean of the DOWN and UP per-class F1")
    print("   scores; it was checked against scikit-learn's macro average.")
    print("3. Baseline rows are deterministic label rules. Probability-based")
    print("   metrics are n/a because no baseline probability output exists.")
    print("4. Comparison charts use a shared 0-1 axis for rate/probability")
    print("   metrics and a shared 50-100 axis for mean confidence.")
    print()


def main() -> int:
    for directory in (MACRO_F1_DIR, COMPARISON_DIR, METRICS_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    records = load_predictions()
    verify_records(records)

    summary = build_summary(records)
    summary.to_csv(SUMMARY_CSV, index=False, float_format="%.6f", na_rep="n/a")
    print(f"    wrote {SUMMARY_CSV.relative_to(MODULE_ROOT)}")
    print()

    print("=" * 78)
    print("WRITING FIGURES")
    print("=" * 78)
    for model in MODELS:
        plot_individual_macro_f1(model, summary)
    plot_combined_macro_f1(summary)
    plot_metric_comparisons(summary)
    print()

    print_metrics(summary)
    print_constraints_note()

    generated_outputs = [
        MACRO_F1_DIR / MODEL_FILENAMES["logreg"],
        MACRO_F1_DIR / MODEL_FILENAMES["rf"],
        MACRO_F1_DIR / MODEL_FILENAMES["xgb"],
        MACRO_F1_DIR / "combined_macro_f1_comparison.png",
        COMPARISON_DIR / "accuracy_comparison.png",
        COMPARISON_DIR / "precision_comparison.png",
        COMPARISON_DIR / "recall_comparison.png",
        COMPARISON_DIR / "f1_comparison.png",
        COMPARISON_DIR / "roc_auc_comparison.png",
        COMPARISON_DIR / "confidence_comparison.png",
        SUMMARY_CSV,
    ]
    deliverables = [HERE, *generated_outputs]
    missing = [path for path in deliverables if not path.exists()]
    if missing:
        print("ERROR: missing outputs:")
        for path in missing:
            print(f"    {path}")
        return 1

    print("=" * 78)
    print(f"SUCCESS: all {len(deliverables)} deliverables exist")
    print("=" * 78)
    for path in deliverables:
        print(f"    {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
