"""Prediction confidence scores and probability-calibration diagnostics (Part 4).

This script consumes the existing held-out test probabilities stored in
``outputs/results/pooled_predictions.joblib``. It never trains, refits, tunes,
or modifies any model, split, prediction, or existing FYP artifact.

Confidence is NOT accuracy
--------------------------
The confidence score is ``max(P(UP), P(DOWN)) * 100``. It describes how
decisive a model is, not whether the prediction is correct. A prediction made
with 90% confidence is not correct 90% of the time; calibration diagnostics
must be inspected separately.

No probability-calibration transform is fitted or applied
----------------------------------------------------------
Only test-set probabilities are available (no train/validation prediction
artifacts), and retraining is prohibited. Fitting a calibration map on the test
set would leak the evaluation set into the transform. Therefore the Brier score,
reliability diagrams, and ECE below are reported strictly as *diagnostics* on
the held-out test data. No calibration map is estimated or applied.

Positive class = UP (1). Negative class = DOWN (0).
``y_prob`` is P(UP); P(DOWN) = 1 - P(UP).

Run with the project venv:

    D:/FYP/.venv/Scripts/python.exe model_evaluation_visuals/evaluation/confidence_calibration.py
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

HERE = Path(__file__).resolve()
MODULE_ROOT = HERE.parents[1]
PROJECT_ROOT = HERE.parents[2]
POOLED_PATH = PROJECT_ROOT / "outputs" / "results" / "pooled_predictions.joblib"

OUT_DIR = MODULE_ROOT / "results" / "confidence"
METRICS_DIR = MODULE_ROOT / "results" / "metrics"

EXPERIMENTS = ["A", "B"]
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
MODEL_FILENAMES = {
    "logreg": "logistic_regression_confidence.png",
    "rf": "random_forest_confidence.png",
    "xgb": "xgboost_confidence.png",
}

CONF_EDGES = np.array([50.0, 60.0, 70.0, 80.0, 90.0, 100.0])
CONF_CENTERS = (CONF_EDGES[:-1] + CONF_EDGES[1:]) / 2.0
CONF_LABELS = ["50-60", "60-70", "70-80", "80-90", "90-100"]
CONF_COLUMN_STEMS = ["50_60", "60_70", "70_80", "80_90", "90_100"]

N_FOLDS = 3
TEST_SIZE = 200
N_PER_EXPERIMENT = N_FOLDS * TEST_SIZE
N_POOLED = len(EXPERIMENTS) * N_PER_EXPERIMENT
N_RELIABILITY_BINS = 10

FOOTNOTE = (
    "Confidence = max(P(UP), P(DOWN)) × 100. Confidence is NOT accuracy.\n"
    "A high-confidence prediction is not necessarily a correct one."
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


# --------------------------------------------------------------------------- verification
def verify_records(records: list[dict]) -> None:
    print("=" * 78)
    print("VERIFICATION")
    print("=" * 78)

    print(f"[1] Loaded pooled_predictions.joblib: {len(records)} records")
    if len(records) != 18:
        raise AssertionError(f"Expected 18 records, found {len(records)}")
    expected = {
        (e, m, f) for e in EXPERIMENTS for m in MODELS for f in range(N_FOLDS)
    }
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
    print(f"    All 18 y_prob vectors finite and within [0, 1]")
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

    print("[4] Confirming confidence scores are within [50, 100]")
    all_conf = np.concatenate(
        [confidence_scores(as_arrays(record)[2]) for record in records]
    )
    if np.any(all_conf < 50.0 - 1e-9) or np.any(all_conf > 100.0 + 1e-9):
        raise AssertionError(
            f"Confidence outside [50, 100]: "
            f"[{all_conf.min()}, {all_conf.max()}]"
        )
    print(
        f"    All {all_conf.size} observation-level confidence scores in "
        f"[{all_conf.min():.4f}, {all_conf.max():.4f}]"
    )
    print()


# --------------------------------------------------------------------------- data collection
def collect_split(
    records: list[dict], model: str, experiment: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if experiment == "POOLED":
        selected = [r for r in records if r["model"] == model]
        expected_n = N_POOLED
    else:
        selected = [
            r
            for r in records
            if r["model"] == model and r["experiment"] == experiment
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


# --------------------------------------------------------------------------- metrics
def confidence_scores(y_prob: np.ndarray) -> np.ndarray:
    """conf_i = max(P(UP), P(DOWN)) x 100, in [50, 100]."""
    return np.maximum(y_prob, 1.0 - y_prob) * 100.0


def confidence_bin_indices(conf: np.ndarray) -> np.ndarray:
    """Map confidence values to bins [50,60), [60,70), ..., [90,100]."""
    indices = np.digitize(conf, CONF_EDGES[1:-1], right=False)
    return np.clip(indices, 0, len(CONF_LABELS) - 1)


def confidence_bin_stats(
    conf: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    indices = confidence_bin_indices(conf)
    counts = np.bincount(indices, minlength=len(CONF_LABELS))
    correct = y_true == y_pred
    pct = np.full(len(CONF_LABELS), np.nan, dtype=float)
    for index in range(len(CONF_LABELS)):
        mask = indices == index
        if counts[index] > 0:
            pct[index] = 100.0 * float(correct[mask].mean())
    return counts, pct


def brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    return float(np.mean((y_prob - y_true.astype(float)) ** 2))


def reliability_stats(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = N_RELIABILITY_BINS
) -> dict[str, np.ndarray | float]:
    """Equal-width P(UP) bins; ECE is weighted by bin support."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    indices = np.digitize(y_prob, edges[1:-1], right=False)
    indices = np.clip(indices, 0, n_bins - 1)
    counts = np.bincount(indices, minlength=n_bins).astype(int)

    mean_pred = np.full(n_bins, np.nan, dtype=float)
    observed = np.full(n_bins, np.nan, dtype=float)
    for index in range(n_bins):
        mask = indices == index
        if counts[index] > 0:
            mean_pred[index] = float(y_prob[mask].mean())
            observed[index] = float(y_true[mask].mean())

    support = counts > 0
    weights = counts[support] / float(len(y_true))
    ece = float(
        np.sum(weights * np.abs(mean_pred[support] - observed[support]))
    )
    return {
        "edges": edges,
        "counts": counts,
        "mean_pred": mean_pred,
        "observed": observed,
        "ece": ece,
    }


def build_metric_row(
    experiment: str, model: str, y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray
) -> dict:
    conf = confidence_scores(y_prob)
    counts, pct = confidence_bin_stats(conf, y_true, y_pred)
    reliability = reliability_stats(y_true, y_prob)

    row: dict[str, object] = {
        "experiment": experiment,
        "model": model,
        "n_test": int(y_true.size),
        "mean_confidence": float(conf.mean()),
        "median_confidence": float(np.median(conf)),
        "min_confidence": float(conf.min()),
        "max_confidence": float(conf.max()),
        "brier_score": brier_score(y_true, y_prob),
        "ece": float(reliability["ece"]),
    }
    for stem, value in zip(CONF_COLUMN_STEMS, pct):
        row[f"conf_bin_{stem}_correct_pct"] = float(value)
    for stem, value in zip(CONF_COLUMN_STEMS, counts):
        row[f"conf_bin_{stem}_n"] = int(value)
    return row


def build_metrics_df(records: list[dict]) -> pd.DataFrame:
    rows: list[dict] = []
    for experiment in EXPERIMENTS:
        for model in MODELS:
            y_true, y_pred, y_prob = collect_split(records, model, experiment)
            rows.append(build_metric_row(experiment, model, y_true, y_pred, y_prob))
    for model in MODELS:
        y_true, y_pred, y_prob = collect_split(records, model, "POOLED")
        rows.append(build_metric_row("POOLED", model, y_true, y_pred, y_prob))

    columns = [
        "experiment",
        "model",
        "n_test",
        "mean_confidence",
        "median_confidence",
        "min_confidence",
        "max_confidence",
        "brier_score",
        "ece",
    ]
    for stem in CONF_COLUMN_STEMS:
        columns.append(f"conf_bin_{stem}_correct_pct")
    for stem in CONF_COLUMN_STEMS:
        columns.append(f"conf_bin_{stem}_n")
    return pd.DataFrame(rows)[columns]


# --------------------------------------------------------------------------- figures
def _save(fig, path: Path) -> None:
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"    wrote {path.relative_to(MODULE_ROOT)}")


def plot_individual_confidence(model: str, conf: np.ndarray) -> None:
    counts = np.histogram(conf, bins=CONF_EDGES)[0]
    color = MODEL_COLORS[model]

    fig, ax = plt.subplots(figsize=(7.4, 5.2))
    bars = ax.bar(
        CONF_CENTERS,
        counts,
        width=9.2,
        color=color,
        alpha=0.85,
        edgecolor="black",
        linewidth=0.6,
    )
    for bar, count in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(counts) * 0.01,
            f"{int(count)}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    mean_conf = float(conf.mean())
    median_conf = float(np.median(conf))
    ax.axvline(
        mean_conf,
        color="#B22222",
        linestyle="-",
        linewidth=1.4,
        label=f"Mean = {mean_conf:.2f}",
    )
    ax.axvline(
        median_conf,
        color="#333333",
        linestyle="--",
        linewidth=1.4,
        label=f"Median = {median_conf:.2f}",
    )
    ax.set_xlim(48, 102)
    ax.set_xticks(np.arange(50, 101, 10))
    ax.set_xlabel("Prediction confidence = max(P(UP), P(DOWN)) × 100")
    ax.set_ylabel("Number of held-out test observations")
    ax.set_title(
        f"{MODEL_LABELS[model]} — Confidence Distribution\n"
        f"Pooled experiments A+B (n={conf.size})",
        fontweight="bold",
    )
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=True, loc="upper right")
    fig.text(
        0.5, 0.02, FOOTNOTE, ha="center", va="bottom", fontsize=8, color="#444444"
    )
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    _save(fig, OUT_DIR / MODEL_FILENAMES[model])


def plot_combined_confidence(conf_by_model: dict[str, np.ndarray]) -> None:
    fig, ax = plt.subplots(figsize=(8.8, 5.4))
    for model in MODELS:
        counts = np.histogram(conf_by_model[model], bins=CONF_EDGES)[0]
        ax.bar(
            CONF_CENTERS,
            counts,
            width=9.2,
            color=MODEL_COLORS[model],
            alpha=0.45,
            edgecolor=MODEL_COLORS[model],
            linewidth=1.1,
            label=f"{MODEL_LABELS[model]} (n={conf_by_model[model].size})",
        )
    ax.set_xlim(48, 102)
    ax.set_xticks(np.arange(50, 101, 10))
    ax.set_xlabel("Prediction confidence = max(P(UP), P(DOWN)) × 100")
    ax.set_ylabel("Number of held-out test observations")
    ax.set_title(
        "Confidence Distributions — All Models, Pooled Experiments A+B",
        fontweight="bold",
    )
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=True)
    fig.text(
        0.5, 0.02, FOOTNOTE, ha="center", va="bottom", fontsize=8, color="#444444"
    )
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    _save(fig, OUT_DIR / "combined_confidence_comparison.png")


def plot_confidence_vs_correctness(df: pd.DataFrame) -> None:
    pooled = df[df["experiment"] == "POOLED"].set_index("model")
    x = np.arange(len(CONF_LABELS))
    width = 0.26

    fig, ax = plt.subplots(figsize=(9.6, 5.6))
    for offset_index, model in enumerate(MODELS):
        values = np.array(
            [
                pooled.loc[model, f"conf_bin_{stem}_correct_pct"]
                for stem in CONF_COLUMN_STEMS
            ],
            dtype=float,
        )
        counts = [
            int(pooled.loc[model, f"conf_bin_{stem}_n"])
            for stem in CONF_COLUMN_STEMS
        ]
        positions = x + (offset_index - 1) * width
        ax.bar(
            positions,
            values,
            width,
            color=MODEL_COLORS[model],
            label=MODEL_LABELS[model],
        )
        for position, value, count in zip(positions, values, counts):
            if np.isnan(value):
                if count == 0:
                    ax.text(
                        position,
                        1.5,
                        "n=0",
                        ha="center",
                        va="bottom",
                        fontsize=7,
                        rotation=90,
                        color="#555555",
                    )
                continue
            ax.text(
                position,
                value + 1.0,
                f"{value:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([f"[{label})" if label != "90-100" else "[90-100]" for label in CONF_LABELS])
    ax.set_xlabel("Confidence range (%)")
    ax.set_ylabel("Correct predictions within bin (%)")
    ax.set_ylim(0, 106)
    ax.set_title(
        "Correct Prediction Percentage by Confidence Range\n"
        "Pooled experiments A+B (bin counts in confidence_metrics.csv)",
        fontweight="bold",
    )
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=True, loc="upper left")
    fig.text(
        0.5, 0.02, FOOTNOTE, ha="center", va="bottom", fontsize=8, color="#444444"
    )
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    _save(fig, OUT_DIR / "confidence_vs_correctness.png")


def plot_reliability_diagrams(
    reliability_by_model: dict[str, dict],
    pooled: pd.DataFrame,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.4), sharex=True, sharey=True)
    for ax, model in zip(axes, MODELS):
        stats = reliability_by_model[model]
        counts = np.asarray(stats["counts"])
        mean_pred = np.asarray(stats["mean_pred"], dtype=float)
        observed = np.asarray(stats["observed"], dtype=float)
        support = counts > 0

        ax.plot([0, 1], [0, 1], linestyle="--", color="#777777", linewidth=1.2,
                label="Perfect calibration")
        ax.plot(
            mean_pred[support],
            observed[support],
            marker="o",
            markersize=6,
            linewidth=1.8,
            color=MODEL_COLORS[model],
            label=MODEL_LABELS[model],
        )
        for x_value, y_value, count in zip(
            mean_pred[support], observed[support], counts[support]
        ):
            ax.annotate(
                f"n={int(count)}",
                xy=(x_value, y_value),
                xytext=(4, 5),
                textcoords="offset points",
                fontsize=7,
                color="#333333",
            )

        row = pooled.loc[model]
        ax.set_title(
            f"{MODEL_LABELS[model]}\n"
            f"ECE = {float(row['ece']):.4f} | "
            f"Brier = {float(row['brier_score']):.4f} | n={int(row['n_test'])}",
            fontweight="bold",
        )
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xticks(np.arange(0, 1.01, 0.2))
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.set_xlabel("Mean predicted P(UP) in bin")
        ax.set_ylabel("Observed fraction of UP in bin")
        ax.grid(alpha=0.3)
        ax.legend(frameon=True, loc="upper left", fontsize=8)

    fig.suptitle(
        "Reliability Diagrams — Pooled Experiments A+B "
        f"({N_RELIABILITY_BINS} equal-width P(UP) bins; n={N_POOLED} per model)",
        fontsize=14,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.015,
        "Diagnostic only. No calibration transform was fitted or applied "
        "(test-set probabilities cannot be used for fitting).",
        ha="center",
        fontsize=8,
        color="#444444",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    _save(fig, OUT_DIR / "reliability_diagrams.png")


# --------------------------------------------------------------------------- reporting
def print_metrics(df: pd.DataFrame) -> None:
    print("=" * 78)
    print("COMPUTED CONFIDENCE AND CALIBRATION METRICS")
    print("=" * 78)
    main_cols = [
        "experiment",
        "model",
        "n_test",
        "mean_confidence",
        "median_confidence",
        "min_confidence",
        "max_confidence",
        "brier_score",
        "ece",
    ]
    with pd.option_context(
        "display.max_columns",
        None,
        "display.width",
        240,
        "display.float_format",
        lambda value: f"{value:.4f}",
    ):
        print("Summary metrics:")
        print(df[main_cols].to_string(index=False))
        print()
        print("Correct-prediction percentage within each confidence bin:")
        correctness_cols = ["experiment", "model"] + [
            f"conf_bin_{stem}_correct_pct" for stem in CONF_COLUMN_STEMS
        ]
        print(df[correctness_cols].to_string(index=False, na_rep="n/a"))
        print()
        print("Observation counts within each confidence bin:")
        count_cols = ["experiment", "model"] + [
            f"conf_bin_{stem}_n" for stem in CONF_COLUMN_STEMS
        ]
        print(df[count_cols].to_string(index=False))
    print()


def print_reliability_data(
    reliability_by_model: dict[str, dict], pooled: pd.DataFrame
) -> None:
    print("=" * 78)
    print(f"RELIABILITY DIAGRAM DATA ({N_RELIABILITY_BINS} equal-width P(UP) bins)")
    print("=" * 78)
    for model in MODELS:
        stats = reliability_by_model[model]
        edges = np.asarray(stats["edges"])
        table = pd.DataFrame(
            {
                "bin": [
                    f"[{edges[i]:.1f},{edges[i + 1]:.1f})"
                    if i < N_RELIABILITY_BINS - 1
                    else f"[{edges[i]:.1f},{edges[i + 1]:.1f}]"
                    for i in range(N_RELIABILITY_BINS)
                ],
                "n": np.asarray(stats["counts"]),
                "mean_pred_p_up": np.asarray(stats["mean_pred"], dtype=float),
                "observed_up_fraction": np.asarray(stats["observed"], dtype=float),
            }
        )
        row = pooled.loc[model]
        print(
            f"{MODEL_LABELS[model]} (pooled A+B, n={int(row['n_test'])}): "
            f"ECE={float(row['ece']):.6f}, "
            f"Brier={float(row['brier_score']):.6f}"
        )
        with pd.option_context(
            "display.width", 160, "display.float_format", lambda v: f"{v:.4f}"
        ):
            print(table.to_string(index=False, na_rep="n/a"))
        print()


def print_constraints_note() -> None:
    print("=" * 78)
    print("INTERPRETATION NOTES")
    print("=" * 78)
    print(
        "1. Confidence is NOT accuracy. Confidence = max(P(UP), P(DOWN)) * 100\n"
        "   measures decision certainty, not the probability of being correct.\n"
        "   A 90%-confident prediction is not expected to be correct 90% of\n"
        "   the time; the empirical correctness rates are in the bin tables."
    )
    print(
        "2. No probability-calibration transform was fitted or applied. Only\n"
        "   held-out test probabilities are available, so fitting a calibration\n"
        "   map here would leak test data. Brier score, reliability diagrams,\n"
        "   and ECE are diagnostic summaries of the uncalibrated predictions."
    )
    print(
        "3. ECE uses 10 equal-width P(UP) bins and is weighted by bin support."
    )
    print(
        "4. Empty confidence bins are reported as n/a; they are not assigned\n"
        "   an artificial correctness value."
    )
    print()


def main() -> int:
    for directory in (OUT_DIR, METRICS_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    records = load_predictions()
    verify_records(records)

    metrics_df = build_metrics_df(records)
    csv_path = METRICS_DIR / "confidence_metrics.csv"
    metrics_df.to_csv(csv_path, index=False, float_format="%.6f")
    print(f"    wrote {csv_path.relative_to(MODULE_ROOT)}")
    print()

    conf_by_model: dict[str, np.ndarray] = {}
    reliability_by_model: dict[str, dict] = {}
    for model in MODELS:
        y_true, _, y_prob = collect_split(records, model, "POOLED")
        conf_by_model[model] = confidence_scores(y_prob)
        reliability_by_model[model] = reliability_stats(y_true, y_prob)

    pooled = metrics_df[metrics_df["experiment"] == "POOLED"].set_index("model")

    print("=" * 78)
    print("WRITING FIGURES")
    print("=" * 78)
    for model in MODELS:
        plot_individual_confidence(model, conf_by_model[model])
    plot_combined_confidence(conf_by_model)
    plot_confidence_vs_correctness(metrics_df)
    plot_reliability_diagrams(reliability_by_model, pooled)
    print()

    print_metrics(metrics_df)
    print_reliability_data(reliability_by_model, pooled)
    print_constraints_note()

    generated_outputs = [
        OUT_DIR / "logistic_regression_confidence.png",
        OUT_DIR / "random_forest_confidence.png",
        OUT_DIR / "xgboost_confidence.png",
        OUT_DIR / "combined_confidence_comparison.png",
        OUT_DIR / "confidence_vs_correctness.png",
        OUT_DIR / "reliability_diagrams.png",
        csv_path,
    ]
    deliverables = [HERE, *generated_outputs]
    missing = [path for path in deliverables if not path.exists()]
    if missing:
        print("ERROR: missing outputs:")
        for path in missing:
            print(f"    {path}")
        return 1

    print("=" * 78)
    print(f"SUCCESS: all {len(deliverables)} output files exist")
    print("=" * 78)
    for path in deliverables:
        print(f"    {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
