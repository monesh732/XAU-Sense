"""Memory consumption monitoring for the D1 gold FYP models (Part 6 only).

Measures process CPU RAM (RSS via psutil) and, where applicable, process GPU
VRAM (via pynvml) before / peak / after:

* Evaluation (inference) using the saved fold pipelines in
  ``outputs/experiment_{A,B}/models/{model}_fold{fold}.joblib``.
* Training with a measurement-only fresh clone of the same pipeline. The
  fitted clone is discarded immediately and is never saved. This is NOT a
  retrain of any saved artifact.

Peak memory is sampled by a background thread (``threading.Event``) that
starts before the timed call and stops after it. Durations use
``time.perf_counter``.

Walk-forward splits are reconstructed exactly as in
``models/evaluate_framework.py``: init_train=1000, val=200, test=200, gap=3,
expanding window. The reconstructed validation-end dates are checked against
each saved model's ``train_end_date`` to prove the split is identical.

GPU policy:
* Logistic Regression and Random Forest are scikit-learn CPU-only models and
  are reported as "N/A — CPU-only model".
* XGBoost runs on CPU with ``tree_method='hist'`` and no CUDA device, exactly
  as saved. It is reported as "N/A — CPU execution" unless pynvml exposes
  actual per-process GPU memory. On Windows, NVML returns ``None`` for
  ``usedGpuMemory`` so per-process VRAM cannot be attributed; system-wide GPU
  usage is shared and is therefore not reported as model consumption.

Measurement limitations:
* RSS includes the Python interpreter, loaded libraries, and any background
  allocations. It is not an isolated model footprint.
* Peak sampling is periodic (~2 ms); very short calls may not be sampled at
  their true instantaneous peak, so peaks are lower bounds.
* The allocator may not return freed memory to the OS between measurements,
  so ``before`` values can drift upward. This is documented, not corrected.
* System-wide GPU memory is shared with other processes; no per-process VRAM
  is fabricated.

Run with the project venv:

    D:/FYP/.venv/Scripts/python.exe model_evaluation_visuals/monitoring/memory_monitor.py
"""

from __future__ import annotations

import gc
import sys
import threading
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

HERE = Path(__file__).resolve()
MODULE_ROOT = HERE.parents[1]
PROJECT_ROOT = HERE.parents[2]
FEATURES_DIR = PROJECT_ROOT / "out"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
RESULTS_ROOT = MODULE_ROOT / "results"
MEMORY_DIR = RESULTS_ROOT / "memory_usage"
METRICS_DIR = RESULTS_ROOT / "metrics"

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
PHASES = ["evaluation", "training"]

INIT_TRAIN = 1000
VAL_SIZE = 200
TEST_SIZE = 200
GAP = 3

SAMPLE_INTERVAL_S = 0.002
MB = 1024.0 ** 2

try:
    import psutil

    PSUTIL_AVAILABLE = True
    PSUTIL_VERSION = getattr(psutil, "__version__", "unknown")
except Exception:  # pragma: no cover - graceful degradation
    psutil = None
    PSUTIL_AVAILABLE = False
    PSUTIL_VERSION = "N/A"


class GpuContext:
    """Detect the GPU once and expose process-level VRAM only if supported."""

    def __init__(self) -> None:
        self.available = False
        self.name = "N/A"
        self.total_mb: float | None = None
        self.process_memory_supported = False
        self.error: str | None = None
        self._nvml = None
        self._handles: list = []
        self._pid = None
        try:
            import pynvml

            warnings.filterwarnings("ignore", category=FutureWarning)
            self._nvml = pynvml
            pynvml.nvmlInit()
            count = pynvml.nvmlDeviceGetCount()
            if count <= 0:
                self.error = "pynvml initialized but reported zero devices"
                return
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            self._handles = [handle]
            name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode()
            self.name = str(name)
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            self.total_mb = float(mem.total) / MB
            self.available = True
            self._detect_process_support()
        except Exception as exc:  # pragma: no cover - hardware dependent
            self.error = f"{type(exc).__name__}: {exc}"

    def _detect_process_support(self) -> None:
        supported = False
        for handle in self._handles:
            for fn_name in (
                "nvmlDeviceGetComputeRunningProcesses",
                "nvmlDeviceGetGraphicsRunningProcesses",
            ):
                fn = getattr(self._nvml, fn_name, None)
                if fn is None:
                    continue
                try:
                    for proc in fn(handle):
                        if getattr(proc, "usedGpuMemory", None) is not None:
                            supported = True
                            break
                except Exception:
                    continue
        self.process_memory_supported = supported

    def process_memory_mb(self) -> float | None:
        """Return this process's VRAM in MB, or None when unavailable."""
        if not self.available or not self.process_memory_supported:
            return None
        if self._pid is None:
            import os

            self._pid = os.getpid()
        total = 0.0
        found = False
        for handle in self._handles:
            for fn_name in (
                "nvmlDeviceGetComputeRunningProcesses",
                "nvmlDeviceGetGraphicsRunningProcesses",
            ):
                fn = getattr(self._nvml, fn_name, None)
                if fn is None:
                    continue
                try:
                    for proc in fn(handle):
                        if proc.pid != self._pid:
                            continue
                        used = getattr(proc, "usedGpuMemory", None)
                        if used is not None:
                            total += float(used) / MB
                            found = True
                except Exception:
                    continue
        return total if found else None

    def shutdown(self) -> None:
        if self.available and self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass


@dataclass
class SampleResult:
    before_mb: float | None
    peak_mb: float | None
    after_mb: float | None
    delta_mb: float | None
    duration_s: float


class MemorySampler:
    """Poll RSS and (optionally) process VRAM in a background thread."""

    def __init__(self, gpu: GpuContext, interval: float = SAMPLE_INTERVAL_S) -> None:
        self.gpu = gpu
        self.interval = interval
        self._proc = psutil.Process() if PSUTIL_AVAILABLE else None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._before_cpu = None
        self._peak_cpu = None
        self._after_cpu = None
        self._before_gpu = None
        self._peak_gpu = None
        self._after_gpu = None
        self._track_gpu = False

    def _rss_mb(self) -> float | None:
        if self._proc is None:
            return None
        return self._proc.memory_info().rss / MB

    def _sample(self) -> None:
        cpu = self._rss_mb()
        if cpu is not None:
            self._peak_cpu = cpu if self._peak_cpu is None else max(self._peak_cpu, cpu)
        if self._track_gpu:
            gpu = self.gpu.process_memory_mb()
            if gpu is not None:
                self._peak_gpu = gpu if self._peak_gpu is None else max(self._peak_gpu, gpu)

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            self._sample()

    def begin(self, track_gpu: bool) -> None:
        self._track_gpu = track_gpu
        self._before_cpu = self._rss_mb()
        self._peak_cpu = self._before_cpu
        self._before_gpu = self.gpu.process_memory_mb() if track_gpu else None
        self._peak_gpu = self._before_gpu
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def end(self) -> tuple:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        self._after_cpu = self._rss_mb()
        self._after_gpu = self.gpu.process_memory_mb() if self._track_gpu else None
        cpu_delta = None
        if self._peak_cpu is not None and self._before_cpu is not None:
            cpu_delta = self._peak_cpu - self._before_cpu
        gpu_delta = None
        if self._peak_gpu is not None and self._before_gpu is not None:
            gpu_delta = self._peak_gpu - self._before_gpu
        return (
            SampleResult(self._before_cpu, self._peak_cpu, self._after_cpu, cpu_delta, 0.0),
            SampleResult(self._before_gpu, self._peak_gpu, self._after_gpu, gpu_delta, 0.0),
        )


def measure_call(fn, sampler: MemorySampler, track_gpu: bool):
    sampler.begin(track_gpu)
    start = time.perf_counter()
    result = fn()
    duration = time.perf_counter() - start
    cpu, gpu = sampler.end()
    cpu.duration_s = duration
    gpu.duration_s = duration
    return result, cpu, gpu


def build_splits(n_samples: int) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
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


def gpu_label_for(model: str, gpu_applicable: bool) -> str:
    if gpu_applicable:
        return "measured"
    if model == "xgb":
        return "N/A — CPU execution"
    return "N/A — CPU-only model"


def collect_records(gpu: GpuContext) -> tuple[list[dict], list[str]]:
    records: list[dict] = []
    notes: list[str] = []

    frames = {exp: load_experiment(exp) for exp in EXPERIMENTS}
    n_samples = min(len(frames[exp]) for exp in EXPERIMENTS)
    splits = build_splits(n_samples)
    notes.append(f"Reconstructed {len(splits)} folds (init_train={INIT_TRAIN}, "
                 f"val={VAL_SIZE}, test={TEST_SIZE}, gap={GAP}, n={n_samples})")

    for experiment in EXPERIMENTS:
        df = frames[experiment].iloc[:n_samples]
        for model in MODELS:
            for fold, (tr_idx, va_idx, te_idx) in enumerate(splits):
                model_path = (
                    OUTPUTS_DIR / f"experiment_{experiment}" / "models"
                    / f"{model}_fold{fold}.joblib"
                )
                if not model_path.exists():
                    notes.append(f"MISSING {model_path}")
                    continue
                payload = joblib.load(model_path)
                pipeline = payload["pipeline"]
                metadata_features = list(payload["features"])
                fitted_features = getattr(
                    pipeline.steps[0][1], "feature_names_in_", None
                )
                if fitted_features is not None:
                    features = [str(f) for f in fitted_features]
                    if set(features) != set(metadata_features):
                        notes.append(
                            f"{experiment}/{model}: stored 'features' metadata "
                            f"({len(metadata_features)}) differs from the fitted "
                            f"pipeline feature_names_in_ ({len(features)}); using the "
                            f"fitted pipeline's actual inputs."
                        )
                else:
                    features = metadata_features
                saved_train_end = payload.get("train_end_date")

                val_end_date = str(df.index[va_idx[-1]].date())
                if saved_train_end is not None and val_end_date != saved_train_end:
                    notes.append(
                        f"SPLIT MISMATCH {experiment}/{model}/fold{fold}: "
                        f"reconstructed val_end={val_end_date} saved={saved_train_end}"
                    )

                xgb_cpu = False
                if model == "xgb":
                    est = pipeline.steps[-1][1]
                    params = est.get_params()
                    xgb_cpu = params.get("tree_method") == "hist" and params.get("device") in (None, "cpu")

                fresh = clone(pipeline)

                missing_features = [f for f in features if f not in df.columns]
                if missing_features:
                    notes.append(
                        f"{experiment}/{model}: saved pipeline expects features absent "
                        f"from the current CSV: {missing_features}. They are supplied as "
                        f"NaN and handled by the pipeline's median imputer (no values "
                        f"fabricated)."
                    )
                x_test = df.iloc[te_idx].reindex(columns=features)
                x_train = df.iloc[tr_idx].reindex(columns=features)
                y_train = df.iloc[tr_idx]["y"].astype(int)

                track_gpu = model == "xgb"
                sampler = MemorySampler(gpu)
                gc.collect()
                result = None
                try:
                    result, cpu_m, gpu_m = measure_call(
                        lambda: (pipeline.predict_proba(x_test), pipeline.predict(x_test)),
                        sampler,
                        track_gpu,
                    )
                    proba, pred = result
                    if proba.shape[0] != len(x_test) or pred.shape[0] != len(x_test):
                        notes.append(
                            f"Unexpected prediction shape {experiment}/{model}/fold{fold}: "
                            f"proba={proba.shape} pred={pred.shape}"
                        )
                    gpu_ok = gpu_m.before_mb is not None
                    records.append({
                        "experiment": experiment,
                        "model": model,
                        "fold": fold,
                        "phase": "evaluation",
                        "n": int(len(x_test)),
                        "before": cpu_m.before_mb,
                        "peak": cpu_m.peak_mb,
                        "after": cpu_m.after_mb,
                        "delta": cpu_m.delta_mb,
                        "gpu_before": gpu_m.before_mb,
                        "gpu_peak": gpu_m.peak_mb,
                        "gpu_after": gpu_m.after_mb,
                        "gpu_delta": gpu_m.delta_mb,
                        "gpu_applicable": "yes" if gpu_ok else "no",
                        "duration": cpu_m.duration_s,
                    })
                    if model == "xgb":
                        notes.append(
                            f"XGB {experiment}/fold{fold} evaluation ran on CPU "
                            f"(tree_method='hist', device=None): {xgb_cpu}"
                        )
                except Exception as exc:
                    notes.append(
                        f"EVAL FAILED {experiment}/{model}/fold{fold}: "
                        f"{type(exc).__name__}: {exc}"
                    )
                    records.append({
                        "experiment": experiment, "model": model, "fold": fold,
                        "phase": "evaluation", "n": int(len(x_test)),
                        "before": None, "peak": None, "after": None, "delta": None,
                        "gpu_before": None, "gpu_peak": None, "gpu_after": None,
                        "gpu_delta": None, "gpu_applicable": "no", "duration": None,
                    })
                finally:
                    del pipeline, payload
                    if result is not None:
                        del result
                    gc.collect()

                sampler = MemorySampler(gpu)
                gc.collect()
                try:
                    _, cpu_m, gpu_m = measure_call(
                        lambda: fresh.fit(x_train, y_train), sampler, track_gpu
                    )
                    gpu_ok = gpu_m.before_mb is not None
                    records.append({
                        "experiment": experiment,
                        "model": model,
                        "fold": fold,
                        "phase": "training",
                        "n": int(len(x_train)),
                        "before": cpu_m.before_mb,
                        "peak": cpu_m.peak_mb,
                        "after": cpu_m.after_mb,
                        "delta": cpu_m.delta_mb,
                        "gpu_before": gpu_m.before_mb,
                        "gpu_peak": gpu_m.peak_mb,
                        "gpu_after": gpu_m.after_mb,
                        "gpu_delta": gpu_m.delta_mb,
                        "gpu_applicable": "yes" if gpu_ok else "no",
                        "duration": cpu_m.duration_s,
                    })
                except Exception as exc:
                    notes.append(
                        f"TRAIN FAILED {experiment}/{model}/fold{fold}: "
                        f"{type(exc).__name__}: {exc}"
                    )
                    records.append({
                        "experiment": experiment, "model": model, "fold": fold,
                        "phase": "training", "n": int(len(x_train)),
                        "before": None, "peak": None, "after": None, "delta": None,
                        "gpu_before": None, "gpu_peak": None, "gpu_after": None,
                        "gpu_delta": None, "gpu_applicable": "no", "duration": None,
                    })
                finally:
                    del fresh
                    gc.collect()

    return records, notes


def _mean(values: list) -> float | None:
    clean = [v for v in values if v is not None]
    if not clean:
        return None
    return float(np.mean(clean))


def _sum_n(values: list) -> int:
    return int(sum(v for v in values if v is not None))


def aggregate_rows(records: list[dict]) -> list[dict]:
    rows: list[dict] = []
    groups = [("A", ["A"]), ("B", ["B"]), ("POOLED", ["A", "B"])]
    for label, exps in groups:
        for model in MODELS:
            for phase in PHASES:
                subset = [
                    r for r in records
                    if r["experiment"] in exps and r["model"] == model
                    and r["phase"] == phase and r["peak"] is not None
                ]
                if not subset:
                    rows.append({
                        "experiment": label, "model": model, "phase": phase,
                        "n_test_or_n_train": 0,
                        "cpu_ram_before_mb": None, "cpu_ram_peak_mb": None,
                        "cpu_ram_after_mb": None, "cpu_ram_peak_delta_mb": None,
                        "gpu_vram_before_mb": None, "gpu_vram_peak_mb": None,
                        "gpu_vram_after_mb": None, "gpu_vram_peak_delta_mb": None,
                        "gpu_applicable": "no", "duration_s": None,
                    })
                    continue
                gpu_subset = [r for r in subset if r["gpu_applicable"] == "yes"]
                gpu_applicable = "yes" if gpu_subset else "no"
                rows.append({
                    "experiment": label,
                    "model": model,
                    "phase": phase,
                    "n_test_or_n_train": _sum_n([r["n"] for r in subset]),
                    "cpu_ram_before_mb": _mean([r["before"] for r in subset]),
                    "cpu_ram_peak_mb": _mean([r["peak"] for r in subset]),
                    "cpu_ram_after_mb": _mean([r["after"] for r in subset]),
                    "cpu_ram_peak_delta_mb": _mean([r["delta"] for r in subset]),
                    "gpu_vram_before_mb": _mean([r["gpu_before"] for r in gpu_subset]),
                    "gpu_vram_peak_mb": _mean([r["gpu_peak"] for r in gpu_subset]),
                    "gpu_vram_after_mb": _mean([r["gpu_after"] for r in gpu_subset]),
                    "gpu_vram_peak_delta_mb": _mean([r["gpu_delta"] for r in gpu_subset]),
                    "gpu_applicable": gpu_applicable,
                    "duration_s": _mean([r["duration"] for r in subset]),
                })
    return rows


def _phase_values(records: list[dict], model: str, phase: str, key: str) -> np.ndarray:
    return np.array(
        [
            r[key] for r in records
            if r["model"] == model and r["phase"] == phase and r[key] is not None
        ],
        dtype=float,
    )


def plot_model_memory(records: list[dict], model: str, out_path: Path) -> None:
    labels = ["Before", "Peak", "After"]
    keys = ["before", "peak", "after"]
    colors = ["#8FB1D9", "#2E5C8A", "#B7D3A8"]
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.2), sharey=True)
    for ax, phase in zip(axes, PHASES):
        means = []
        stds = []
        for key in keys:
            vals = _phase_values(records, model, phase, key)
            means.append(vals.mean() if len(vals) else np.nan)
            stds.append(vals.std(ddof=0) if len(vals) else np.nan)
        x = np.arange(len(labels))
        bars = ax.bar(
            x, means, yerr=stds, capsize=5, color=colors, edgecolor="#333333",
            linewidth=0.7,
        )
        top = np.nanmax(np.array(means) + np.array(stds))
        ax.set_ylim(0, top * 1.12 if np.isfinite(top) else 1.0)
        for bar, value in zip(bars, means):
            if np.isfinite(value):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    value + (top * 0.02 if np.isfinite(top) else 0.2),
                    f"{value:.1f}",
                    ha="center", va="bottom", fontsize=9,
                )
        n_folds = len(_phase_values(records, model, phase, "peak"))
        delta_vals = [
            r["delta"] for r in records
            if r["model"] == model and r["phase"] == phase and r["delta"] is not None
        ]
        if delta_vals:
            ax.text(
                0.98, 0.97, f"Mean peak Δ vs before: {np.mean(delta_vals):+.2f} MB",
                transform=ax.transAxes, ha="right", va="top", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85),
            )
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_title(f"{phase.capitalize()} — mean of {n_folds} folds (A+B)")
        ax.set_ylabel("Process CPU RAM (MB RSS)")
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
    gpu_applicable = any(
        r["gpu_applicable"] == "yes" for r in records if r["model"] == model
    )
    fig.text(
        0.5, 0.012, f"GPU VRAM: {gpu_label_for(model, gpu_applicable)}",
        ha="center", va="bottom", fontsize=10,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F4F6F8", edgecolor="#888888"),
    )
    fig.suptitle(
        f"{MODEL_LABELS[model]} — Process Memory (Pooled Experiments A+B)",
        fontsize=14, fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.94))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"    wrote {out_path.relative_to(MODULE_ROOT)}")


def plot_combined_cpu(rows: list[dict], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.6), sharey=True)
    exp_groups = ["A", "B", "POOLED"]
    width = 0.26
    handles = None
    for ax, phase in zip(axes, PHASES):
        x = np.arange(len(exp_groups))
        phase_values = []
        for idx, model in enumerate(MODELS):
            values = []
            for exp_label in exp_groups:
                match = [
                    r for r in rows
                    if r["experiment"] == exp_label and r["model"] == model
                    and r["phase"] == phase
                ]
                value = match[0]["cpu_ram_peak_mb"] if match else None
                values.append(np.nan if value is None else value)
            phase_values.extend([v for v in values if np.isfinite(v)])
            offset = (idx - 1) * width
            bars = ax.bar(
                x + offset, values, width, label=MODEL_LABELS[model],
                color=MODEL_COLORS[model], edgecolor="#333333", linewidth=0.6,
            )
            for bar, value in zip(bars, values):
                if np.isfinite(value):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        value + 0.5,
                        f"{value:.0f}",
                        ha="center", va="bottom", fontsize=8,
                    )
        if phase_values:
            ax.set_ylim(0, max(phase_values) * 1.12)
        ax.set_xticks(x)
        ax.set_xticklabels(["Experiment A", "Experiment B", "Pooled A+B"])
        ax.set_ylabel("Peak CPU RAM (MB RSS)")
        ax.set_title(f"{phase.capitalize()} peak memory")
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
        handles = ax.get_legend_handles_labels()
    fig.legend(
        *handles, loc="lower center", ncol=3, frameon=False, fontsize=10,
        bbox_to_anchor=(0.5, 0.005),
    )
    fig.suptitle(
        "Peak CPU RAM by Model and Experiment", fontsize=14, fontweight="bold"
    )
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"    wrote {out_path.relative_to(MODULE_ROOT)}")


def plot_gpu(gpu: GpuContext, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.0, 5.6))
    ax.axis("off")
    lines = [
        "GPU VRAM: N/A — all models executed on CPU",
        "",
        f"Detected GPU: {gpu.name}" + (
            f" ({gpu.total_mb:.0f} MB)" if gpu.total_mb is not None else ""
        ),
        "Logistic Regression: N/A — CPU-only model",
        "Random Forest: N/A — CPU-only model",
        "XGBoost: N/A — CPU execution (tree_method='hist', device=None)",
        "",
        "Per-process VRAM attribution: "
        + ("available" if gpu.process_memory_supported else "unavailable"),
    ]
    if not gpu.process_memory_supported:
        lines.append(
            "NVML reports usedGpuMemory=None on this Windows driver, and "
            "system-wide GPU memory is shared,"
        )
        lines.append("so no model-specific GPU VRAM is reported (not fabricated).")
    if gpu.error:
        lines.append(f"pynvml note: {gpu.error}")
    ax.text(
        0.5, 0.5, "\n".join(lines), ha="center", va="center", fontsize=12,
        family="DejaVu Sans",
        bbox=dict(boxstyle="round,pad=0.8", facecolor="#F4F6F8", edgecolor="#888888"),
    )
    ax.set_title("GPU VRAM Comparison — Not Applicable", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"    wrote {out_path.relative_to(MODULE_ROOT)}")


def print_fold_table(records: list[dict]) -> None:
    print("=" * 112)
    print("PER-FOLD MEASUREMENTS (process RSS; GPU only where applicable)")
    print("=" * 112)
    header = (
        f"{'exp':<4}{'model':<8}{'fold':<5}{'phase':<11}{'n':>5}"
        f"{'cpu_before':>12}{'cpu_peak':>10}{'cpu_after':>11}"
        f"{'cpu_delta':>10}{'gpu_app':>9}{'dur_s':>9}"
    )
    print(header)
    print("-" * 112)
    for r in records:
        def fmt(value, width=12, decimals=1):
            return f"{value:>{width}.{decimals}f}" if value is not None else f"{'N/A':>{width}}"
        print(
            f"{r['experiment']:<4}{r['model']:<8}{r['fold']:<5}{r['phase']:<11}"
            f"{r['n']:>5}{fmt(r['before'])}{fmt(r['peak'],10)}{fmt(r['after'],11)}"
            f"{fmt(r['delta'],10)}{r['gpu_applicable']:>9}{fmt(r['duration'],9,4)}"
        )
    print()


def print_aggregate_table(df: pd.DataFrame) -> None:
    print("=" * 112)
    print("AGGREGATED MEMORY METRICS (mean across folds; n is summed)")
    print("=" * 112)
    cols = [
        "experiment", "model", "phase", "n_test_or_n_train",
        "cpu_ram_before_mb", "cpu_ram_peak_mb", "cpu_ram_after_mb",
        "cpu_ram_peak_delta_mb", "gpu_applicable", "duration_s",
    ]
    with pd.option_context(
        "display.max_columns", None, "display.width", 240,
        "display.float_format", lambda v: f"{v:.3f}",
    ):
        print(df[cols].to_string(index=False))
    print()


def verify(records: list[dict], notes: list[str], gpu: GpuContext) -> list[str]:
    failures: list[str] = []
    print("=" * 78)
    print("VERIFICATION")
    print("=" * 78)
    print(f"[1] psutil availability: {'YES' if PSUTIL_AVAILABLE else 'NO'} "
          f"(version {PSUTIL_VERSION})")
    if not PSUTIL_AVAILABLE:
        failures.append("psutil unavailable")

    print(f"[2] pynvml availability: {'YES' if gpu.available else 'NO'}")
    if gpu.available:
        print(f"    GPU detected: {gpu.name} "
              f"({gpu.total_mb:.0f} MB total)")
        print(f"    Per-process VRAM supported: {gpu.process_memory_supported}")
    else:
        print(f"    GPU detection failed: {gpu.error}")

    eval_records = [r for r in records if r["phase"] == "evaluation"]
    expected = {(e, m, f) for e in EXPERIMENTS for m in MODELS for f in range(3)}
    found = {(r["experiment"], r["model"], r["fold"]) for r in eval_records}
    print(f"[3] Evaluation fold-records: {len(eval_records)} / 18")
    if len(eval_records) != 18:
        failures.append(f"expected 18 evaluation records, got {len(eval_records)}")
    if found != expected:
        failures.append(f"evaluation coverage mismatch missing={sorted(expected - found)}")
    else:
        print("    Coverage OK: 2 experiments x 3 models x 3 folds = 18")

    bad_duration = [r for r in records if r["duration"] is None or r["duration"] <= 0]
    print(f"[4] Durations > 0: {len(records) - len(bad_duration)} / {len(records)}")
    if bad_duration:
        failures.append(f"{len(bad_duration)} non-positive/None durations")

    bad_cpu = [
        r for r in records
        if None in (r["before"], r["peak"], r["after"], r["delta"])
    ]
    print(f"[5] Real CPU measurements present: {len(records) - len(bad_cpu)} / {len(records)}")
    if bad_cpu:
        failures.append(f"{len(bad_cpu)} records missing CPU measurements")
    peak_ok = all(r["peak"] >= r["before"] for r in records if r["peak"] is not None)
    print(f"[6] Peak >= before for every record: {peak_ok}")

    gpu_applicable = [r for r in records if r["gpu_applicable"] == "yes"]
    print(f"[7] GPU-applicable records: {len(gpu_applicable)} (expected 0 on CPU execution)")

    mismatches = [n for n in notes if "SPLIT MISMATCH" in n or "FAILED" in n]
    print(f"[8] Split reconstruction / execution errors: {len(mismatches)}")
    if mismatches:
        failures.extend(mismatches)

    print(f"[9] Split verification note: "
          f"{'reconstructed val_end matches saved train_end_date' if not any('SPLIT MISMATCH' in n for n in notes) else 'MISMATCH FOUND'}")
    print()
    return failures


def main() -> int:
    MEMORY_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    gpu = GpuContext()
    print("=" * 78)
    print("MEMORY MONITORING — D1 MODELS (Part 6)")
    print("=" * 78)
    print(f"Python: {sys.version.split()[0]}")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"psutil: {PSUTIL_VERSION}")
    print(f"pynvml GPU: {gpu.name if gpu.available else 'N/A'} "
          f"(per-process VRAM supported: {gpu.process_memory_supported})")
    print()

    try:
        records, notes = collect_records(gpu)
    finally:
        gpu.shutdown()

    print_fold_table(records)
    rows = aggregate_rows(records)
    df = pd.DataFrame(rows, columns=[
        "experiment", "model", "phase", "n_test_or_n_train",
        "cpu_ram_before_mb", "cpu_ram_peak_mb", "cpu_ram_after_mb",
        "cpu_ram_peak_delta_mb",
        "gpu_vram_before_mb", "gpu_vram_peak_mb", "gpu_vram_after_mb",
        "gpu_vram_peak_delta_mb", "gpu_applicable", "duration_s",
    ])
    csv_path = METRICS_DIR / "memory_consumption.csv"
    df.to_csv(csv_path, index=False, float_format="%.4f")
    print(f"    wrote {csv_path.relative_to(MODULE_ROOT)}")
    print()

    print("=" * 78)
    print("WRITING FIGURES")
    print("=" * 78)
    for model in MODELS:
        plot_model_memory(
            records, model, MEMORY_DIR / f"{MODEL_LABELS[model].lower().replace(' ', '_')}_memory.png"
        )
    plot_combined_cpu(rows, MEMORY_DIR / "combined_cpu_ram_comparison.png")
    plot_gpu(gpu, MEMORY_DIR / "combined_gpu_vram_comparison.png")
    print()

    print_aggregate_table(df)

    print("=" * 78)
    print("NOTES / LIMITATIONS")
    print("=" * 78)
    print("- CPU RAM is process RSS (psutil), including interpreter and libraries.")
    print("- Training uses a fresh clone of the saved pipeline (same hyperparameters)")
    print("  fitted on the fold's X_train only, then discarded. No artifact is saved.")
    print("- Saved fold pipelines were trained on train+val; this measurement-only")
    print("  fit uses X_train as specified and does not replace them.")
    print("- Peak sampling interval ~2 ms; peaks are lower bounds for very short calls.")
    print("- Allocator retention can raise 'before' across sequential measurements.")
    print("- GPU VRAM is N/A for CPU execution; per-process VRAM is not fabricated.")
    for note in dict.fromkeys(notes):
        print(f"- {note}")
    print()

    failures = verify(records, notes, gpu)

    expected_outputs = [
        MEMORY_DIR / "logistic_regression_memory.png",
        MEMORY_DIR / "random_forest_memory.png",
        MEMORY_DIR / "xgboost_memory.png",
        MEMORY_DIR / "combined_cpu_ram_comparison.png",
        MEMORY_DIR / "combined_gpu_vram_comparison.png",
        csv_path,
    ]
    missing = [p for p in expected_outputs if not p.exists()]
    print("=" * 78)
    print("OUTPUT FILES")
    print("=" * 78)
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

    print("=" * 78)
    print(f"SUCCESS: all {len(expected_outputs)} output files exist; verification passed")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
