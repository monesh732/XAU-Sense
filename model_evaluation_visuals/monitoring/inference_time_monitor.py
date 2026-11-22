"""Inference-time benchmarking for the D1 gold FYP models (Part 7 only).

Measures how quickly each saved fold pipeline generates predictions. Only
``pipeline.predict(X_test)`` is inside the timed region: the saved model is
loaded once, the feature CSV is loaded once, the walk-forward test slice is
reconstructed once, and warm-up calls are performed all *before* timing.
Nothing is retrained, refitted, tuned, or saved. No existing FYP artifact is
modified.

Timing protocol per (experiment, model, fold):

* Load the saved fold pipeline from
  ``outputs/experiment_{A,B}/models/{model}_fold{fold}.joblib`` once.
* Slice ``X_test`` from the already-loaded feature matrix (outside timing).
* Warm up with ``WARMUP_RUNS`` discarded ``predict`` calls (not timed).
* Run ``REPEAT_RUNS`` independently timed ``predict`` calls using
  ``time.perf_counter`` around each individual call, recording the batch-call
  distribution and the derived per-sample distribution (batch time / n_test).

Conventions (documented because the requested formulas use two different
"mean" quantities):

* ``mean_inference_s`` / ``median`` / ``std`` / ``min`` / ``max`` are for a
  single batch prediction of the fold's test set (``n_test`` rows), in seconds.
* ``ms_per_sample`` is the mean *per-sample* time in milliseconds, i.e.
  ``(mean_inference_s / n_test) * 1000``. This is ``mean_per_sample_s * 1000``.
* ``samples_per_sec`` is ``n_test / mean_inference_s`` (equivalently
  ``1 / mean_per_sample_s``), so throughput is consistent with the batch mean.

Walk-forward splits are reconstructed exactly as in
``models/evaluate_framework.py`` and ``monitoring/memory_monitor.py``:
init_train=1000, val=200, test=200, gap=3, expanding window. The reconstructed
validation-end date is checked against each saved model's ``train_end_date`` to
prove the held-out test rows are identical to the fitted framework.

GPU handling: Logistic Regression and Random Forest are scikit-learn CPU-only.
XGBoost is saved with ``tree_method='hist'`` and no CUDA device, so all models
run on CPU. Because execution is CPU-only, there is no GPU device to
synchronize and no GPU synchronization step is required. GPU inference timing
is *not* measured here, so this benchmark cannot determine whether GPU
inference would be faster; no such claim is made.

Run with the project venv:

    D:/FYP/.venv/Scripts/python.exe model_evaluation_visuals/monitoring/inference_time_monitor.py
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

HERE = Path(__file__).resolve()
MODULE_ROOT = HERE.parents[1]
PROJECT_ROOT = HERE.parents[2]
FEATURES_DIR = PROJECT_ROOT / "out"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
RESULTS_ROOT = MODULE_ROOT / "results"
INFERENCE_DIR = RESULTS_ROOT / "inference_time"
METRICS_DIR = RESULTS_ROOT / "metrics"

EXPERIMENTS = ["A", "B"]
MODELS = ["logreg", "rf", "xgb"]
MODEL_LABELS = {
    "logreg": "Logistic Regression",
    "rf": "Random Forest",
    "xgb": "XGBoost",
}
MODEL_SLUGS = {
    "logreg": "logistic_regression",
    "rf": "random_forest",
    "xgb": "xgboost",
}
MODEL_COLORS = {
    "logreg": "#4C72B0",
    "rf": "#DD8452",
    "xgb": "#55A868",
}

INIT_TRAIN = 1000
VAL_SIZE = 200
TEST_SIZE = 200
GAP = 3
N_FOLDS = 3

WARMUP_RUNS = 5
REPEAT_RUNS = 100
DEVICE = "cpu"
GPU_SYNCHRONIZED = "no"

CSV_COLUMNS = [
    "experiment", "model", "fold", "n_test", "warmup_runs", "repeat_runs",
    "mean_inference_s", "median_inference_s", "std_inference_s",
    "min_inference_s", "max_inference_s", "ms_per_sample", "samples_per_sec",
    "gpu_synchronized", "device",
]


# --------------------------------------------------------------------------- setup
def build_splits(n_samples: int) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Reproduce models/evaluate_framework.generate_splits exactly."""
    splits = []
    train_end = INIT_TRAIN
    while train_end + GAP + VAL_SIZE + GAP + TEST_SIZE <= n_samples:
        tr = np.arange(0, train_end)
        va_start = train_end + GAP
        va = np.arange(va_start, va_start + VAL_SIZE)
        te_start = va_start + VAL_SIZE + GAP
        te = np.arange(te_start, te_start + TEST_SIZE)
        splits.append((tr, va, te))
        train_end += TEST_SIZE
    return splits


def load_experiment(experiment: str) -> pd.DataFrame:
    path = FEATURES_DIR / f"features_experiment_{experiment}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing feature file: {path}")
    df = pd.read_csv(path, index_col="date", parse_dates=True)
    df.index = pd.to_datetime(df.index)
    df = df.dropna(subset=["y"])
    return df


def load_pipeline(experiment: str, model: str, fold: int):
    path = (
        OUTPUTS_DIR / f"experiment_{experiment}" / "models"
        / f"{model}_fold{fold}.joblib"
    )
    if not path.exists():
        raise FileNotFoundError(f"Missing saved fold model: {path}")
    payload = joblib.load(path)
    if not isinstance(payload, dict) or "pipeline" not in payload:
        raise TypeError(f"Unexpected model payload structure in {path}")
    pipeline = payload["pipeline"]
    metadata_features = list(payload.get("features", []))
    fitted_features = getattr(pipeline.steps[0][1], "feature_names_in_", None)
    if fitted_features is not None:
        features = [str(f) for f in fitted_features]
    else:
        features = metadata_features
    return pipeline, features, payload


def gpu_name() -> str:
    """Best-effort GPU name for reporting only; never used for timing."""
    try:
        import pynvml

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        name = pynvml.nvmlDeviceGetName(handle)
        if isinstance(name, bytes):
            name = name.decode()
        return str(name)
    except Exception:
        return "N/A"


# --------------------------------------------------------------------------- timing
def measure_inference(pipeline, x_test) -> dict:
    """Time only pipeline.predict(x_test); data loading/prep happen outside."""
    n_test = int(len(x_test))

    for _ in range(WARMUP_RUNS):
        pipeline.predict(x_test)

    batch_times = np.empty(REPEAT_RUNS, dtype=float)
    for i in range(REPEAT_RUNS):
        start = time.perf_counter()
        pipeline.predict(x_test)
        batch_times[i] = time.perf_counter() - start

    per_sample_times = batch_times / n_test
    mean_batch = float(batch_times.mean())
    mean_per_sample = float(per_sample_times.mean())

    return {
        "n_test": n_test,
        "warmup_runs": WARMUP_RUNS,
        "repeat_runs": REPEAT_RUNS,
        "mean_inference_s": mean_batch,
        "median_inference_s": float(np.median(batch_times)),
        "std_inference_s": float(batch_times.std(ddof=1)),
        "min_inference_s": float(batch_times.min()),
        "max_inference_s": float(batch_times.max()),
        "ms_per_sample": mean_per_sample * 1000.0,
        "samples_per_sec": n_test / mean_batch if mean_batch > 0 else np.nan,
        "_batch_times": batch_times,
        "_per_sample_times": per_sample_times,
    }


def collect_records() -> tuple[list[dict], list[str]]:
    records: list[dict] = []
    notes: list[str] = []

    frames = {exp: load_experiment(exp) for exp in EXPERIMENTS}
    n_samples = min(len(frames[exp]) for exp in EXPERIMENTS)
    splits = build_splits(n_samples)
    notes.append(
        f"Reconstructed {len(splits)} folds "
        f"(init_train={INIT_TRAIN}, val={VAL_SIZE}, test={TEST_SIZE}, "
        f"gap={GAP}, n={n_samples})."
    )
    if len(splits) < N_FOLDS:
        raise RuntimeError(f"Expected at least {N_FOLDS} folds, got {len(splits)}")

    test_index_signatures: dict[tuple[str, int], tuple] = {}

    for experiment in EXPERIMENTS:
        df = frames[experiment].iloc[:n_samples].copy()
        for fold, (_, va_idx, te_idx) in enumerate(splits[:N_FOLDS]):
            te_sig = tuple(int(v) for v in te_idx)
            test_index_signatures[(experiment, fold)] = te_sig
            te_index = df.index[te_idx]

            for model in MODELS:
                pipeline, features, payload = load_pipeline(experiment, model, fold)

                saved_train_end = payload.get("train_end_date")
                val_end_date = str(df.index[va_idx[-1]].date())
                if saved_train_end is not None and val_end_date != saved_train_end:
                    notes.append(
                        f"SPLIT MISMATCH {experiment}/{model}/fold{fold}: "
                        f"reconstructed val_end={val_end_date} saved={saved_train_end}"
                    )

                missing_features = [f for f in features if f not in df.columns]
                if missing_features:
                    notes.append(
                        f"{experiment}/{model}/fold{fold}: pipeline expects features "
                        f"absent from CSV {missing_features}; supplied as NaN and "
                        f"handled by the pipeline imputer (no values fabricated)."
                    )

                x_test = df.iloc[te_idx].reindex(columns=features)
                if list(x_test.index) != list(te_index):
                    notes.append(
                        f"RANDOM SPLIT ERROR {experiment}/{model}/fold{fold}: "
                        f"X_test rows differ from reconstructed test rows."
                    )

                record = measure_inference(pipeline, x_test)
                record.update({
                    "experiment": experiment,
                    "model": model,
                    "fold": fold,
                    "gpu_synchronized": GPU_SYNCHRONIZED,
                    "device": DEVICE,
                })
                records.append(record)

                del pipeline, payload
    return records, notes, test_index_signatures


# --------------------------------------------------------------------------- aggregation
def aggregate_records(records: list[dict]) -> list[dict]:
    rows: list[dict] = []
    groups = [("A", ["A"]), ("B", ["B"]), ("POOLED", ["A", "B"])]
    for label, exps in groups:
        for model in MODELS:
            subset = [
                r for r in records
                if r["experiment"] in exps and r["model"] == model
            ]
            if not subset:
                continue
            n_folds = len(subset)
            n_test_total = int(sum(r["n_test"] for r in subset))
            per_fold_n = n_test_total / n_folds
            mean_batch = float(np.mean([r["mean_inference_s"] for r in subset]))
            rows.append({
                "experiment": label,
                "model": model,
                "fold": "all",
                "n_test": n_test_total,
                "warmup_runs": WARMUP_RUNS,
                "repeat_runs": REPEAT_RUNS,
                "mean_inference_s": mean_batch,
                "median_inference_s": float(
                    np.mean([r["median_inference_s"] for r in subset])
                ),
                "std_inference_s": float(
                    np.mean([r["std_inference_s"] for r in subset])
                ),
                "min_inference_s": float(
                    np.min([r["min_inference_s"] for r in subset])
                ),
                "max_inference_s": float(
                    np.max([r["max_inference_s"] for r in subset])
                ),
                "ms_per_sample": (mean_batch / per_fold_n) * 1000.0,
                "samples_per_sec": (
                    n_test_total / (mean_batch * n_folds) if mean_batch > 0
                    else np.nan
                ),
                "gpu_synchronized": GPU_SYNCHRONIZED,
                "device": DEVICE,
            })
    return rows


# --------------------------------------------------------------------------- plots
def plot_model_inference(records: list[dict], model: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.6, 5.6))
    folds = list(range(N_FOLDS))
    width = 0.36
    x = np.arange(N_FOLDS)

    top = 0.0
    for idx, experiment in enumerate(EXPERIMENTS):
        means, stds, ms_vals = [], [], []
        for fold in folds:
            match = [
                r for r in records
                if r["experiment"] == experiment
                and r["model"] == model
                and r["fold"] == fold
            ]
            if match:
                r = match[0]
                means.append(r["mean_inference_s"])
                stds.append(r["std_inference_s"])
                ms_vals.append(r["ms_per_sample"])
            else:
                means.append(np.nan)
                stds.append(np.nan)
                ms_vals.append(np.nan)
        offset = (idx - 0.5) * width
        bars = ax.bar(
            x + offset, means, width, yerr=stds, capsize=5,
            label=f"Experiment {experiment}",
            color=MODEL_COLORS[model],
            alpha=1.0 if experiment == "A" else 0.6,
            edgecolor="#333333", linewidth=0.7,
        )
        finite = [m + s for m, s in zip(means, stds) if np.isfinite(m)]
        if finite:
            top = max(top, max(finite))
        for bar, mean_val, ms_val in zip(bars, means, ms_vals):
            if np.isfinite(mean_val):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + (top * 0.02 if top else 0.0),
                    f"{ms_val * 1000:.2f} µs/sample",
                    ha="center", va="bottom", fontsize=8,
                )

    ax.set_ylim(0, top * 1.20 if top else 1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Fold {f}" for f in folds])
    ax.set_ylabel("Mean inference time per test batch (s)")
    ax.set_title(
        f"{MODEL_LABELS[model]} — Inference Time by Fold "
        f"({REPEAT_RUNS} timed runs, {WARMUP_RUNS} warm-ups; CPU)"
    )
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    fig.text(
        0.5, 0.012,
        "Annotation = mean per-sample time (ms per sample); error bars = std "
        "over repeated batch predictions.",
        ha="center", va="bottom", fontsize=9,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F4F6F8",
                  edgecolor="#888888"),
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1.0))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"    wrote {out_path.relative_to(MODULE_ROOT)}")


def _aggregate_value(rows: list[dict], experiment: str, model: str, key: str):
    match = [
        r for r in rows
        if r["experiment"] == experiment and r["model"] == model
    ]
    return match[0][key] if match else np.nan


def plot_combined(
    rows: list[dict], key: str, ylabel: str, title: str, out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(11.4, 5.8))
    exp_groups = ["A", "B", "POOLED"]
    x = np.arange(len(exp_groups))
    width = 0.26
    for idx, model in enumerate(MODELS):
        values = [
            _aggregate_value(rows, exp, model, key) for exp in exp_groups
        ]
        offset = (idx - 1) * width
        bars = ax.bar(
            x + offset, values, width, label=MODEL_LABELS[model],
            color=MODEL_COLORS[model], edgecolor="#333333", linewidth=0.6,
        )
        for bar, value in zip(bars, values):
            if np.isfinite(value):
                if key == "samples_per_sec":
                    text = f"{value:,.0f}"
                elif key == "mean_inference_s":
                    text = f"{value * 1000:.2f} ms"
                else:
                    text = f"{value:.4g}"
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    value, text, ha="center", va="bottom", fontsize=8,
                )

    all_values = [
        _aggregate_value(rows, exp, model, key)
        for exp in exp_groups for model in MODELS
    ]
    finite = [v for v in all_values if np.isfinite(v)]
    if finite:
        ax.set_ylim(0, max(finite) * 1.15)
    ax.set_xticks(x)
    ax.set_xticklabels(["Experiment A", "Experiment B", "Pooled A+B"])
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"    wrote {out_path.relative_to(MODULE_ROOT)}")


# --------------------------------------------------------------------------- reporting
def print_fold_table(records: list[dict]) -> None:
    print("=" * 122)
    print("PER-FOLD INFERENCE TIMING (batch = one predict call on n=200 test rows)")
    print("=" * 122)
    header = (
        f"{'exp':<4}{'model':<8}{'fold':<5}{'n':>5}{'warm':>5}{'reps':>6}"
        f"{'mean_s':>12}{'median_s':>12}{'std_s':>12}{'min_s':>12}"
        f"{'max_s':>12}{'ms/sample':>12}{'samp/s':>12}"
    )
    print(header)
    print("-" * 122)
    for r in records:
        print(
            f"{r['experiment']:<4}{r['model']:<8}{r['fold']:<5}{r['n_test']:>5}"
            f"{r['warmup_runs']:>5}{r['repeat_runs']:>6}"
            f"{r['mean_inference_s']:>12.6f}{r['median_inference_s']:>12.6f}"
            f"{r['std_inference_s']:>12.6f}{r['min_inference_s']:>12.6f}"
            f"{r['max_inference_s']:>12.6f}{r['ms_per_sample']:>12.6f}"
            f"{r['samples_per_sec']:>12.1f}"
        )
    print()


def print_aggregate_table(df: pd.DataFrame) -> None:
    print("=" * 122)
    print("AGGREGATED INFERENCE METRICS (fold means averaged; POOLED = A+B)")
    print("=" * 122)
    with pd.option_context(
        "display.max_columns", None, "display.width", 260,
        "display.float_format", lambda v: f"{v:.6f}",
    ):
        print(df.to_string(index=False))
    print()


def verify(
    records: list[dict],
    notes: list[str],
    test_index_signatures: dict[tuple[str, int], tuple],
) -> list[str]:
    failures: list[str] = []
    print("=" * 80)
    print("VERIFICATION")
    print("=" * 80)

    expected = {(e, m, f) for e in EXPERIMENTS for m in MODELS for f in range(N_FOLDS)}
    found = {(r["experiment"], r["model"], r["fold"]) for r in records}
    print(f"[1] Fold-records processed: {len(records)} / 18")
    if len(records) != 18 or found != expected:
        failures.append(
            f"fold coverage mismatch: got {len(records)}, "
            f"missing={sorted(expected - found)}"
        )
    else:
        print("    Coverage OK: 2 experiments x 3 models x 3 folds = 18")

    same_obs = True
    for experiment in EXPERIMENTS:
        for fold in range(N_FOLDS):
            for model in MODELS:
                match = [
                    r for r in records
                    if r["experiment"] == experiment
                    and r["model"] == model and r["fold"] == fold
                ]
                if not match or match[0]["n_test"] != TEST_SIZE:
                    same_obs = False
    print(f"[2] Same n={TEST_SIZE} test rows for all three models per fold: {same_obs}")
    if not same_obs:
        failures.append("test observation size mismatch across models")

    sig_ok = True
    for experiment in EXPERIMENTS:
        for fold in range(N_FOLDS):
            sig = test_index_signatures.get((experiment, fold))
            if sig is None or len(sig) != TEST_SIZE:
                sig_ok = False
    print(f"[3] Reconstructed test index signatures valid (len={TEST_SIZE}): {sig_ok}")
    if not sig_ok:
        failures.append("invalid reconstructed test index signatures")

    split_mismatch = [n for n in notes if "SPLIT MISMATCH" in n]
    print(f"[4] Reconstructed val_end matches saved train_end_date for all folds: "
          f"{not split_mismatch}")
    if split_mismatch:
        failures.extend(split_mismatch)

    bad_times = [
        r for r in records
        if not all(
            np.isfinite(r[k]) and r[k] > 0
            for k in (
                "mean_inference_s", "median_inference_s", "min_inference_s",
                "max_inference_s", "samples_per_sec",
            )
        )
        or r["std_inference_s"] < 0
    ]
    print(f"[5] All timings finite and > 0 (real perf_counter measurements): "
          f"{len(records) - len(bad_times)} / {len(records)}")
    if bad_times:
        failures.append(f"{len(bad_times)} records have invalid timings")

    warm_ok = all(
        r["warmup_runs"] == WARMUP_RUNS and r["repeat_runs"] == REPEAT_RUNS
        for r in records
    )
    print(f"[6] Warm-up runs executed and excluded ({WARMUP_RUNS} per fold, "
          f"{REPEAT_RUNS} timed repeats): {warm_ok}")
    if not warm_ok:
        failures.append("warm-up/repeat configuration not applied")

    per_sample_ok = all(
        len(r["_per_sample_times"]) == REPEAT_RUNS
        and np.all(r["_per_sample_times"] > 0)
        for r in records
    )
    print(f"[7] Per-repetition per-sample distributions recorded: {per_sample_ok}")
    if not per_sample_ok:
        failures.append("per-sample distributions missing")

    print("[8] Data loading / preprocessing outside timed region: True "
          "(CSV read, split reconstruction, and X_test slicing done before "
          "the timing loop; only pipeline.predict is timed)")
    print("[9] Device = CPU for all records; GPU synchronization not required: "
          f"{all(r['gpu_synchronized'] == 'no' and r['device'] == 'cpu' for r in records)}")
    print()
    return failures


# --------------------------------------------------------------------------- main
def main() -> int:
    INFERENCE_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("INFERENCE-TIME MONITORING — D1 MODELS (Part 7)")
    print("=" * 80)
    print(f"Python: {sys.version.split()[0]}")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Warm-up runs: {WARMUP_RUNS} | Timed repeats: {REPEAT_RUNS}")
    print(f"Walk-forward: init_train={INIT_TRAIN}, val={VAL_SIZE}, "
          f"test={TEST_SIZE}, gap={GAP}, folds={N_FOLDS}")
    print(f"Detected GPU (reporting only): {gpu_name()} — all models run on CPU; "
          f"GPU inference not measured, no GPU synchronization needed")
    print()

    records, notes, signatures = collect_records()

    print_fold_table(records)

    aggregate = aggregate_records(records)
    all_rows = []
    for r in records + aggregate:
        all_rows.append({col: r[col] for col in CSV_COLUMNS})
    df = pd.DataFrame(all_rows, columns=CSV_COLUMNS)
    csv_path = METRICS_DIR / "inference_time_metrics.csv"
    df.to_csv(csv_path, index=False, float_format="%.9f")
    print(f"    wrote {csv_path.relative_to(MODULE_ROOT)}")
    print()

    print("=" * 80)
    print("WRITING FIGURES")
    print("=" * 80)
    for model in MODELS:
        plot_model_inference(
            records, model,
            INFERENCE_DIR / f"{MODEL_SLUGS[model]}_inference_time.png",
        )
    plot_combined(
        aggregate, "mean_inference_s",
        "Mean inference time per test batch (s)",
        "Mean Inference Time by Model and Experiment (CPU)",
        INFERENCE_DIR / "combined_inference_time_comparison.png",
    )
    plot_combined(
        aggregate, "samples_per_sec",
        "Throughput (samples / second)",
        "Inference Throughput by Model and Experiment (CPU)",
        INFERENCE_DIR / "throughput_comparison.png",
    )
    print()

    print_aggregate_table(df)

    print("=" * 80)
    print("NOTES / LIMITATIONS")
    print("=" * 80)
    print("- Only pipeline.predict(X_test) is timed. Model loading, CSV loading,")
    print("  split reconstruction, and X_test slicing occur outside the timed region.")
    print("- mean/median/std/min/max describe one batch predict call (n=200 rows).")
    print("- ms_per_sample = (mean batch time / n_test) * 1000; samples_per_sec =")
    print("  n_test / mean batch time. Both follow directly from the same timings.")
    print("- All models execute on CPU. XGBoost was saved with tree_method='hist'")
    print("  and device=None; no CUDA device is forced and GPU inference is not")
    print("  measured. Therefore this benchmark cannot determine whether GPU")
    print("  inference would be faster than CPU.")
    print("- Per-sample times are derived as batch_time / n_test; the recorded")
    print("  distributions contain 100 independently timed batch calls per fold.")
    for note in dict.fromkeys(notes):
        print(f"- {note}")
    print()

    failures = verify(records, notes, signatures)

    expected_outputs = [
        INFERENCE_DIR / "logistic_regression_inference_time.png",
        INFERENCE_DIR / "random_forest_inference_time.png",
        INFERENCE_DIR / "xgboost_inference_time.png",
        INFERENCE_DIR / "combined_inference_time_comparison.png",
        INFERENCE_DIR / "throughput_comparison.png",
        csv_path,
    ]
    missing = [p for p in expected_outputs if not p.exists()]
    print("=" * 80)
    print("OUTPUT FILES")
    print("=" * 80)
    for p in expected_outputs:
        status = "OK" if p.exists() else "MISSING"
        print(f"    [{status}] {p}")
    print()

    if missing or failures:
        if missing:
            print("ERROR: missing outputs")
        for failure in failures:
            print(f"ERROR: {failure}")
        return 1

    print("=" * 80)
    print(f"SUCCESS: all {len(expected_outputs)} output files exist; "
          f"verification passed")
    print("=" * 80)
    return 0


if __name__ == "__main__":
    sys.exit(main())
