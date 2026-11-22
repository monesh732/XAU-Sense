"""ROC curves and ROC-AUC visualisations for the D1 gold FYP.

Part 3 (ROC / ROC-AUC) only. This script consumes the existing out-of-sample
predictions stored in ``outputs/results/pooled_predictions.joblib`` and the
stored per-fold AUCs in ``outputs/results/fold_results.csv``. It never trains,
refits, tunes, or modifies any model, split, prediction, or existing FYP
artifact.

If a probability vector is missing for a given (experiment, model, fold), the
saved fold pipeline is loaded and only ``predict_proba`` is called on the
reconstructed held-out test rows. The original expanding-window split geometry
(``init_train=1000``, ``val=200``, ``test=200``, ``gap=3``) is reproduced
exactly. No model is retrained.

Positive class = UP (1). Negative class = DOWN (0).

Run with the project venv:

    D:/FYP/.venv/Scripts/python.exe model_evaluation_visuals/evaluation/roc_auc_curves.py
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
from sklearn.metrics import roc_auc_score, roc_curve

HERE = Path(__file__).resolve()
MODULE_ROOT = HERE.parents[1]
PROJECT_ROOT = HERE.parents[2]
OUTPUTS_ROOT = PROJECT_ROOT / "outputs"
RESULTS_SRC = OUTPUTS_ROOT / "results"
POOLED_PATH = RESULTS_SRC / "pooled_predictions.joblib"
FOLD_RESULTS_PATH = RESULTS_SRC / "fold_results.csv"
FEATURES_PATHS = {
    "A": PROJECT_ROOT / "out" / "features_experiment_A.csv",
    "B": PROJECT_ROOT / "out" / "features_experiment_B.csv",
}
MODELS_DIRS = {
    "A": OUTPUTS_ROOT / "experiment_A" / "models",
    "B": OUTPUTS_ROOT / "experiment_B" / "models",
}

OUT_DIR = MODULE_ROOT / "results" / "roc_auc"

EXPERIMENTS = ["A", "B"]
MODELS = ["logreg", "rf", "xgb"]
MODEL_LABELS = {
    "logreg": "Logistic Regression",
    "rf": "Random Forest",
    "xgb": "XGBoost",
}
MODEL_FILENAMES = {
    "logreg": "logistic_regression_roc.png",
    "rf": "random_forest_roc.png",
    "xgb": "xgboost_roc.png",
}
MODEL_COLORS = {
    "logreg": "#4C72B0",
    "rf": "#DD8452",
    "xgb": "#55A868",
}
NON_FEATURE_COLUMNS = [
    "y",
    "bt_entry_open_t1",
    "bt_exit_close_t3",
    "bt_fwd_ret_t1_t3",
    "close",
    "close_utc",
]

INIT_TRAIN = 1000
VAL_SIZE = 200
TEST_SIZE = 200
GAP = 3
N_FOLDS = 3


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
    y_prob = np.asarray(record.get("y_prob", []), dtype=float)
    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"Shape mismatch (y_true vs y_pred) for "
            f"{record['experiment']}/{record['model']}/fold {record['fold']}: "
            f"{y_true.shape} vs {y_pred.shape}"
        )
    if y_prob.size and y_prob.shape != y_true.shape:
        raise ValueError(
            f"Shape mismatch (y_true vs y_prob) for "
            f"{record['experiment']}/{record['model']}/fold {record['fold']}: "
            f"{y_true.shape} vs {y_prob.shape}"
        )
    return y_true, y_pred, y_prob


# --------------------------------------------------------------------------- fallback
def load_experiment_features(experiment: str) -> tuple[pd.DataFrame, list[str]]:
    path = FEATURES_PATHS[experiment]
    if not path.exists():
        raise FileNotFoundError(f"Missing features file: {path}")
    df = pd.read_csv(path, index_col="date", parse_dates=True)
    df = df.dropna(subset=["y"])
    feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLUMNS]
    return df, feature_cols


def reconstruct_test_indices(n_samples: int) -> list[np.ndarray]:
    """Reproduce evaluate_framework.generate_splits exactly for n_samples rows."""
    splits: list[np.ndarray] = []
    train_end = INIT_TRAIN
    while train_end + GAP + VAL_SIZE + GAP + TEST_SIZE <= n_samples:
        va_start = train_end + GAP
        va_end = va_start + VAL_SIZE
        te_start = va_end + GAP
        te_end = te_start + TEST_SIZE
        splits.append(np.arange(te_start, te_end))
        train_end += TEST_SIZE
    return splits


def recover_probabilities(
    experiment: str,
    model: str,
    fold: int,
    cache: dict[str, tuple[pd.DataFrame, list[str]]],
    n_samples: int,
) -> np.ndarray:
    """Call predict_proba on the saved fold pipeline for the held-out test rows."""
    if experiment not in cache:
        cache[experiment] = load_experiment_features(experiment)
    df, feature_cols = cache[experiment]
    splits = reconstruct_test_indices(n_samples)
    if fold >= len(splits):
        raise IndexError(
            f"Fold {fold} out of range for experiment {experiment} "
            f"({len(splits)} reconstructed splits)"
        )
    te_idx = splits[fold]
    model_path = MODELS_DIRS[experiment] / f"{model}_fold{fold}.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Missing saved fold model: {model_path}")
    pipeline = joblib.load(model_path)
    X_test = df.iloc[te_idx][feature_cols]
    return np.asarray(pipeline.predict_proba(X_test)[:, 1], dtype=float)


def ensure_probabilities(records: list[dict]) -> int:
    """Fill missing/invalid y_prob vectors without retraining any model."""
    cache: dict[str, tuple[pd.DataFrame, list[str]]] = {}
    n_samples = min(
        len(load_experiment_features(experiment)[0]) for experiment in EXPERIMENTS
    )
    recovered = 0
    for record in records:
        y_true, _, y_prob = as_arrays(record)
        valid = (
            y_prob.size == y_true.size
            and np.all(np.isfinite(y_prob))
            and np.all((y_prob >= 0.0) & (y_prob <= 1.0))
        )
        if valid:
            continue
        print(
            f"    [fallback] recovering probabilities for "
            f"exp {record['experiment']} / {record['model']} / "
            f"fold {record['fold']}"
        )
        y_prob = recover_probabilities(
            record["experiment"], record["model"], int(record["fold"]), cache, n_samples
        )
        if y_prob.shape != y_true.shape:
            raise AssertionError(
                f"Recovered probability shape mismatch for "
                f"{record['experiment']}/{record['model']}/fold {record['fold']}: "
                f"{y_prob.shape} vs {y_true.shape}"
            )
        record["y_prob"] = y_prob.tolist()
        recovered += 1
    return recovered


# --------------------------------------------------------------------------- verification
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

    print("[2] Checking y_prob are probabilities in [0, 1] (not binary predictions)")
    for record in records:
        y_true, y_pred, y_prob = as_arrays(record)
        label = (
            f"{record['experiment']}/{record['model']}/fold {record['fold']}"
        )
        if y_true.size != y_prob.size:
            raise AssertionError(f"y_true/y_prob length mismatch for {label}")
        if not np.all(np.isfinite(y_prob)):
            raise AssertionError(f"Non-finite y_prob for {label}")
        if np.any((y_prob < 0.0) | (y_prob > 1.0)):
            raise AssertionError(
                f"y_prob outside [0, 1] for {label}: "
                f"min={y_prob.min()} max={y_prob.max()}"
            )
        unique = np.unique(y_prob)
        if unique.size <= 2 and set(unique.tolist()).issubset({0.0, 1.0}):
            raise AssertionError(
                f"y_prob for {label} looks binary {unique.tolist()}, not probabilities"
            )
        print(
            f"    {label}: n={y_prob.size} min={y_prob.min():.4f} "
            f"max={y_prob.max():.4f} unique={unique.size}"
        )

    print("[3] Checking y_true is identical across models within (experiment, fold)")
    by_pair: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    for record in records:
        key = (record["experiment"], int(record["fold"]))
        by_pair.setdefault(key, {})[record["model"]] = as_arrays(record)[0]
    for (experiment, fold), per_model in sorted(by_pair.items()):
        ref = per_model[MODELS[0]]
        for model in MODELS[1:]:
            if not np.array_equal(ref, per_model[model]):
                raise AssertionError(
                    f"y_true mismatch for experiment {experiment}, fold {fold}: "
                    f"{MODELS[0]} vs {model}"
                )
        print(
            f"    exp {experiment} fold {fold}: y_true identical across "
            f"{', '.join(MODELS)} (n={len(ref)})"
        )
    print()


def cross_check_fold_results(
    pooled_aucs: dict[tuple[str, str], float]
) -> pd.DataFrame:
    print("=" * 78)
    print("[4] Cross-check pooled ROC-AUC against mean roc_auc in fold_results.csv")
    print("=" * 78)
    fold_df = pd.read_csv(FOLD_RESULTS_PATH)
    rows = []
    for experiment in EXPERIMENTS:
        for model in MODELS:
            stored = fold_df[
                (fold_df["experiment"].astype(str) == experiment)
                & (fold_df["model"].astype(str) == model)
            ]["roc_auc"]
            mean_stored = float(stored.mean())
            pooled = pooled_aucs[(experiment, model)]
            diff = pooled - mean_stored
            if abs(diff) > 0.05:
                raise AssertionError(
                    f"Pooled AUC cross-check failed for {experiment}/{model}: "
                    f"pooled={pooled:.6f} mean_fold={mean_stored:.6f} diff={diff:+.6f}"
                )
            print(
                f"    {experiment}/{model}: pooled={pooled:.6f} "
                f"mean_fold={mean_stored:.6f} diff={diff:+.6f} OK"
            )
            rows.append(
                {
                    "experiment": experiment,
                    "model": model,
                    "pooled_roc_auc": pooled,
                    "mean_fold_roc_auc": mean_stored,
                    "difference": diff,
                }
            )
    print()
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- metrics
def youden_threshold(fpr: np.ndarray, tpr: np.ndarray, thresholds: np.ndarray) -> tuple[float, float, float]:
    j = tpr - fpr
    idx = int(np.argmax(j))
    return float(thresholds[idx]), float(fpr[idx]), float(tpr[idx])


def compute_curves(
    records: list[dict]
) -> tuple[pd.DataFrame, dict[str, dict], dict[tuple[str, str], dict]]:
    """Return scalar metric rows, pooled-both-experiment curves, per-experiment curves."""
    fold_rows: list[dict] = []
    per_experiment: dict[tuple[str, str], dict] = {}
    pooled_both: dict[str, dict] = {}

    for experiment in EXPERIMENTS:
        for model in MODELS:
            matched = sorted(
                (
                    r
                    for r in records
                    if r["experiment"] == experiment and r["model"] == model
                ),
                key=lambda r: int(r["fold"]),
            )
            y_true = np.concatenate([as_arrays(r)[0] for r in matched])
            y_prob = np.concatenate([as_arrays(r)[2] for r in matched])
            fpr, tpr, thresholds = roc_curve(y_true, y_prob, pos_label=1)
            auc = float(roc_auc_score(y_true, y_prob))
            opt_thr, opt_fpr, opt_tpr = youden_threshold(fpr, tpr, thresholds)
            per_experiment[(experiment, model)] = {
                "y_true": y_true,
                "y_prob": y_prob,
                "fpr": fpr,
                "tpr": tpr,
                "auc": auc,
                "n_test": int(len(y_true)),
                "optimal_threshold": opt_thr,
                "optimal_fpr": opt_fpr,
                "optimal_tpr": opt_tpr,
            }
            for record in matched:
                fold_true, _, fold_prob = as_arrays(record)
                fold_rows.append(
                    {
                        "experiment": experiment,
                        "model": model,
                        "fold": int(record["fold"]),
                        "n_test": int(len(fold_true)),
                        "roc_auc": float(roc_auc_score(fold_true, fold_prob)),
                    }
                )

    for model in MODELS:
        matched = [
            r
            for experiment in EXPERIMENTS
            for r in sorted(
                (
                    rec
                    for rec in records
                    if rec["experiment"] == experiment and rec["model"] == model
                ),
                key=lambda rec: int(rec["fold"]),
            )
        ]
        y_true = np.concatenate([as_arrays(r)[0] for r in matched])
        y_prob = np.concatenate([as_arrays(r)[2] for r in matched])
        fpr, tpr, thresholds = roc_curve(y_true, y_prob, pos_label=1)
        auc = float(roc_auc_score(y_true, y_prob))
        opt_thr, opt_fpr, opt_tpr = youden_threshold(fpr, tpr, thresholds)
        pooled_both[model] = {
            "y_true": y_true,
            "y_prob": y_prob,
            "fpr": fpr,
            "tpr": tpr,
            "auc": auc,
            "n_test": int(len(y_true)),
            "optimal_threshold": opt_thr,
            "optimal_fpr": opt_fpr,
            "optimal_tpr": opt_tpr,
        }

    fold_df = pd.DataFrame(fold_rows)
    rows: list[dict] = []
    for experiment in EXPERIMENTS:
        for model in MODELS:
            curve = per_experiment[(experiment, model)]
            fold_aucs = fold_df[
                (fold_df["experiment"] == experiment) & (fold_df["model"] == model)
            ]["roc_auc"]
            rows.append(
                {
                    "experiment": experiment,
                    "model": model,
                    "n_test": curve["n_test"],
                    "roc_auc": curve["auc"],
                    "roc_auc_fold_mean": float(fold_aucs.mean()),
                    "roc_auc_fold_std": float(fold_aucs.std(ddof=1)),
                    "n_folds": int(len(fold_aucs)),
                    "optimal_threshold_youden": curve["optimal_threshold"],
                    "tpr_at_optimal": curve["optimal_tpr"],
                    "fpr_at_optimal": curve["optimal_fpr"],
                }
            )

    for model in MODELS:
        curve = pooled_both[model]
        fold_aucs = fold_df[fold_df["model"] == model]["roc_auc"]
        rows.append(
            {
                "experiment": "POOLED",
                "model": model,
                "n_test": curve["n_test"],
                "roc_auc": curve["auc"],
                "roc_auc_fold_mean": float(fold_aucs.mean()),
                "roc_auc_fold_std": float(fold_aucs.std(ddof=1)),
                "n_folds": int(len(fold_aucs)),
                "optimal_threshold_youden": curve["optimal_threshold"],
                "tpr_at_optimal": curve["optimal_tpr"],
                "fpr_at_optimal": curve["optimal_fpr"],
            }
        )

    columns = [
        "experiment",
        "model",
        "n_test",
        "roc_auc",
        "roc_auc_fold_mean",
        "roc_auc_fold_std",
        "n_folds",
        "optimal_threshold_youden",
        "tpr_at_optimal",
        "fpr_at_optimal",
    ]
    return pd.DataFrame(rows)[columns], pooled_both, per_experiment


# --------------------------------------------------------------------------- plotting
def _draw_roc(ax, curve: dict, label: str, color: str) -> None:
    ax.plot(
        curve["fpr"],
        curve["tpr"],
        color=color,
        linewidth=2.2,
        label=f"{label} (AUC = {curve['auc']:.4f})",
    )
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1.2, label="Random classifier")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.grid(alpha=0.3)
    ax.set_aspect("equal", adjustable="box")


def plot_individual(pooled_both: dict[str, dict]) -> None:
    for model in MODELS:
        curve = pooled_both[model]
        fig, ax = plt.subplots(figsize=(7.0, 6.0))
        _draw_roc(ax, curve, MODEL_LABELS[model], MODEL_COLORS[model])
        ax.set_title(
            f"{MODEL_LABELS[model]} — ROC Curve\n"
            f"(Pooled Experiments A+B, n={curve['n_test']})",
            fontsize=13,
            fontweight="bold",
        )
        ax.legend(loc="lower right", frameon=True)
        fig.tight_layout()
        out = OUT_DIR / MODEL_FILENAMES[model]
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print(f"    wrote {out.relative_to(MODULE_ROOT)}")


def plot_combined(pooled_both: dict[str, dict]) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 6.4))
    for model in MODELS:
        curve = pooled_both[model]
        ax.plot(
            curve["fpr"],
            curve["tpr"],
            color=MODEL_COLORS[model],
            linewidth=2.2,
            label=f"{MODEL_LABELS[model]} (AUC = {curve['auc']:.4f})",
        )
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1.2, label="Random classifier")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(
        "ROC Curve Comparison — Pooled Experiments A+B\n"
        "(n=1200 per model)",
        fontsize=13,
        fontweight="bold",
    )
    ax.grid(alpha=0.3)
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    out = OUT_DIR / "combined_roc_comparison.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"    wrote {out.relative_to(MODULE_ROOT)}")


def print_metrics(df: pd.DataFrame) -> None:
    print("=" * 78)
    print("COMPUTED ROC-AUC VALUES")
    print("=" * 78)
    with pd.option_context(
        "display.max_columns", None,
        "display.width", 220,
        "display.float_format", lambda v: f"{v:.6f}",
    ):
        print(df.to_string(index=False))
    print()


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    records = load_predictions()
    recovered = ensure_probabilities(records)
    if recovered:
        print(f"    Recovered {recovered} probability vector(s) via predict_proba")

    verify_records(records)

    metrics_df, pooled_both, per_experiment = compute_curves(records)
    pooled_aucs = {
        (experiment, model): per_experiment[(experiment, model)]["auc"]
        for experiment in EXPERIMENTS
        for model in MODELS
    }
    cross_check_df = cross_check_fold_results(pooled_aucs)

    count_binary = 0
    for record in records:
        _, _, y_prob = as_arrays(record)
        if np.array_equal(np.unique(y_prob), np.array([0.0, 1.0])):
            count_binary += 1
    if count_binary:
        raise AssertionError(f"{count_binary} y_prob vectors are binary, not probabilities")
    print(
        f"[5] All {len(records)} y_prob vectors contain non-binary probabilities in [0, 1]"
    )
    print()

    print("=" * 78)
    print("WRITING FIGURES")
    print("=" * 78)
    plot_individual(pooled_both)
    plot_combined(pooled_both)
    print()

    csv_path = OUT_DIR / "roc_auc_metrics.csv"
    metrics_df.to_csv(csv_path, index=False, float_format="%.6f")
    print(f"    wrote {csv_path.relative_to(MODULE_ROOT)}")
    print()

    print_metrics(metrics_df)

    print("=" * 78)
    print("PER-FOLD ROC-AUC (mean ± std on experiment rows, 6 folds on POOLED rows)")
    print("=" * 78)
    for row in metrics_df.itertuples(index=False):
        print(
            f"    {row.experiment:6s} {row.model:6s} "
            f"pooled={row.roc_auc:.6f}  "
            f"fold mean±std={row.roc_auc_fold_mean:.4f} ± "
            f"{row.roc_auc_fold_std:.4f} (n_folds={row.n_folds})"
        )
    print()

    expected_outputs = [
        OUT_DIR / "logistic_regression_roc.png",
        OUT_DIR / "random_forest_roc.png",
        OUT_DIR / "xgboost_roc.png",
        OUT_DIR / "combined_roc_comparison.png",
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
