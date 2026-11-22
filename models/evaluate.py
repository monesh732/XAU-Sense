"""
Evaluation Metrics — Comprehensive classification metrics with confidence intervals.
===================================================================================
All metrics are computed on OUT-OF-SAMPLE predictions only.
Baseline comparisons use majority-class (always-UP for 55% up-rate).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, log_loss, brier_score_loss
)


# --------------------------------------------------------------------------- Statistical Tests
def block_bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn: callable,
    n_blocks: int = 24,
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    """
    Moving-block bootstrap confidence interval for any metric.
    Respects temporal autocorrelation in financial data.
    """
    n = len(y_true)
    if n < 2 * n_blocks:
        return np.nan, np.nan

    rng = np.random.default_rng(seed)
    block_size = max(1, n // n_blocks)
    n_blocks_actual = n // block_size

    # Create block indices
    block_starts = np.arange(0, n_blocks_actual * block_size, block_size)

    bootstrap_scores = []
    for _ in range(n_bootstrap):
        # Sample blocks with replacement
        sampled_blocks = rng.choice(block_starts, size=n_blocks_actual, replace=True)
        indices = np.concatenate([
            np.arange(s, min(s + block_size, n)) for s in sampled_blocks
        ])
        indices = indices[:n]  # ensure exact length

        score = metric_fn(y_true[indices], y_pred[indices])
        bootstrap_scores.append(score)

    alpha = (1 - confidence) / 2
    lo = np.percentile(bootstrap_scores, alpha * 100)
    hi = np.percentile(bootstrap_scores, (1 - alpha) * 100)
    return float(lo), float(hi)


def pesaran_timmermann_test(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    """
    Pesaran-Timmermann test for directional predictability.
    H0: Forecasts are independent of outcomes.
    Returns (statistic, p-value one-sided).
    """
    n = len(y_true)
    if n < 30:
        return np.nan, np.nan

    py = y_true.mean()
    px = y_pred.mean()
    p_hat = (y_true == y_pred).mean()
    p_star = py * px + (1 - py) * (1 - px)

    v_hat = p_star * (1 - p_star) / n
    v_star = (
        (2 * py - 1) ** 2 * px * (1 - px) / n +
        (2 * px - 1) ** 2 * py * (1 - py) / n +
        4 * py * px * (1 - py) * (1 - px) / n ** 2
    )
    denom = v_hat - v_star
    if denom <= 0:
        return np.nan, np.nan

    stat = (p_hat - p_star) / np.sqrt(denom)
    p_val = stats.norm.sf(stat)  # one-sided
    return float(stat), float(p_val)


def diebold_mariano_test(
    y_true: np.ndarray,
    y_pred_model: np.ndarray,
    y_pred_bench: np.ndarray,
    loss: str = "brier",
) -> tuple[float, float, float]:
    """
    Diebold-Mariano test with Harvey-Leybourne-Newbold correction.
    Compares model vs benchmark (e.g., majority class).
    Returns (DM statistic, p-value two-sided, p-value model better).
    """
    if loss == "brier":
        loss_model = (y_pred_model - y_true) ** 2
        loss_bench = (y_pred_bench - y_true) ** 2
    elif loss == "logloss":
        eps = 1e-15
        loss_model = -(y_true * np.log(np.clip(y_pred_model, eps, 1-eps)) +
                       (1 - y_true) * np.log(np.clip(1 - y_pred_model, eps, 1-eps)))
        loss_bench = -(y_true * np.log(np.clip(y_pred_bench, eps, 1-eps)) +
                       (1 - y_true) * np.log(np.clip(1 - y_pred_bench, eps, 1-eps)))
    else:
        raise ValueError(f"Unknown loss: {loss}")

    d = loss_model - loss_bench
    n = len(d)
    if n < 30 or np.allclose(d, 0):
        return np.nan, np.nan, np.nan

    # Newey-West variance
    lag = int(np.floor(n ** (1/3)))
    d_mean = d.mean()
    v = d @ d / n
    for k in range(1, lag + 1):
        w = 1 - k / (lag + 1)
        v += 2 * w * (d[k:] @ d[:-k]) / n
    v = max(v, 1e-300)

    dm = d_mean / np.sqrt(v / n)
    hln = np.sqrt((n + 1 - 2 * 1 + 1 * (1 - 1) / n) / n)  # h=1
    stat = dm * hln

    p_two = 2 * stats.t.sf(abs(stat), df=n - 1)
    p_one = stats.t.cdf(stat, df=n - 1)  # model better if stat < 0
    return float(stat), float(p_two), float(p_one)


# --------------------------------------------------------------------------- Metrics Dataclass
@dataclass
class EvaluationResult:
    """Container for all evaluation metrics."""
    model: str
    fold: int | None = None
    period: str = "test"  # "train", "val", "test", "oos"

    # Sample info
    n_samples: int = 0
    n_positive: int = 0
    n_negative: int = 0
    up_rate: float = 0.0

    # Core metrics
    accuracy: float = 0.0
    balanced_accuracy: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    f1_score: float = 0.0
    roc_auc: float = 0.0
    log_loss: float = 0.0
    brier_score: float = 0.0

    # Confusion matrix
    tn: int = 0
    fp: int = 0
    fn: int = 0
    tp: int = 0

    # Baseline comparisons
    majority_class: int = 1  # 0 or 1
    majority_accuracy: float = 0.0
    majority_precision: float = 0.0
    majority_recall: float = 0.0
    majority_f1: float = 0.0

    # Statistical tests
    pt_stat: float = np.nan
    pt_p_value: float = np.nan
    dm_stat: float = np.nan
    dm_p_two_sided: float = np.nan
    dm_p_model_better: float = np.nan

    # Confidence intervals (block bootstrap)
    acc_ci_lo: float = np.nan
    acc_ci_hi: float = np.nan
    auc_ci_lo: float = np.nan
    auc_ci_hi: float = np.nan
    f1_ci_lo: float = np.nan
    f1_ci_hi: float = np.nan

    # Brier skill score (relative to majority class)
    brier_skill: float = np.nan

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)


# --------------------------------------------------------------------------- Evaluation Functions
def compute_baseline_metrics(y_true: np.ndarray) -> dict:
    """Compute metrics for majority-class baseline."""
    majority = int(y_true.mean() >= 0.5)
    y_pred_base = np.full_like(y_true, majority)

    return {
        "majority_class": majority,
        "majority_accuracy": accuracy_score(y_true, y_pred_base),
        "majority_precision": precision_score(y_true, y_pred_base, zero_division=0),
        "majority_recall": recall_score(y_true, y_pred_base, zero_division=0),
        "majority_f1": f1_score(y_true, y_pred_base, zero_division=0),
    }


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    model_name: str,
    fold: int | None = None,
    period: str = "test",
    n_blocks: int = 24,
    n_bootstrap: int = 1000,
) -> EvaluationResult:
    """
    Compute comprehensive evaluation metrics for a model's predictions.
    """
    # Baseline
    baseline = compute_baseline_metrics(y_true)
    majority_class = baseline["majority_class"]
    y_prob_base = np.full_like(y_true, float(majority_class))

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)

    # Core metrics
    result = EvaluationResult(
        model=model_name,
        fold=fold,
        period=period,
        n_samples=len(y_true),
        n_positive=int(y_true.sum()),
        n_negative=int((1 - y_true).sum()),
        up_rate=float(y_true.mean()),
        accuracy=accuracy_score(y_true, y_pred),
        balanced_accuracy=balanced_accuracy_score(y_true, y_pred),
        precision=precision_score(y_true, y_pred, zero_division=0),
        recall=recall_score(y_true, y_pred, zero_division=0),
        f1_score=f1_score(y_true, y_pred, zero_division=0),
        roc_auc=roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else 0.5,
        log_loss=log_loss(y_true, np.clip(y_prob, 1e-15, 1 - 1e-15)),
        brier_score=brier_score_loss(y_true, y_prob),
        tn=tn, fp=fp, fn=fn, tp=tp,
        majority_class=majority_class,
        majority_accuracy=baseline["majority_accuracy"],
        majority_precision=baseline["majority_precision"],
        majority_recall=baseline["majority_recall"],
        majority_f1=baseline["majority_f1"],
    )

    # Brier skill score
    result.brier_skill = 1 - result.brier_score / brier_score_loss(y_true, y_prob_base)

    # Statistical tests
    result.pt_stat, result.pt_p_value = pesaran_timmermann_test(y_true, y_pred)
    result.dm_stat, result.dm_p_two_sided, result.dm_p_model_better = diebold_mariano_test(
        y_true, y_prob, y_prob_base, loss="brier"
    )

    # Block bootstrap CIs
    result.acc_ci_lo, result.acc_ci_hi = block_bootstrap_ci(
        y_true, y_pred, lambda yt, yp: accuracy_score(yt, yp),
        n_blocks=n_blocks, n_bootstrap=n_bootstrap
    )
    if len(np.unique(y_true)) > 1:
        result.auc_ci_lo, result.auc_ci_hi = block_bootstrap_ci(
            y_true, y_prob, lambda yt, yp: roc_auc_score(yt, yp),
            n_blocks=n_blocks, n_bootstrap=n_bootstrap
        )
        result.f1_ci_lo, result.f1_ci_hi = block_bootstrap_ci(
            y_true, y_pred, lambda yt, yp: f1_score(yt, yp, zero_division=0),
            n_blocks=n_blocks, n_bootstrap=n_bootstrap
        )

    return result


def balanced_accuracy_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Balanced accuracy = (TPR + TNR) / 2."""
    cm = confusion_matrix(y_true, y_pred)
    if cm.size != 4:
        return 0.0
    tn, fp, fn, tp = cm.ravel()
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
    tnr = tn / (tn + fp) if (tn + fp) > 0 else 0
    return (tpr + tnr) / 2


def save_results(results: list[EvaluationResult], path: str) -> None:
    """Save evaluation results to CSV."""
    df = pd.DataFrame([r.to_dict() for r in results])
    df.to_csv(path, index=False)
    print(f"[save] Results saved to {path} ({len(df)} rows)")


def load_results(path: str) -> list[EvaluationResult]:
    """Load evaluation results from CSV."""
    df = pd.read_csv(path)
    return [EvaluationResult(**row.to_dict()) for _, row in df.iterrows()]


def print_summary(results: list[EvaluationResult]) -> None:
    """Print formatted summary table."""
    df = pd.DataFrame([r.to_dict() for r in results])
    if df.empty:
        print("No results to display.")
        return

    cols = [
        "model", "fold", "period", "n_samples", "up_rate",
        "accuracy", "majority_accuracy", "balanced_accuracy",
        "precision", "recall", "f1_score", "roc_auc",
        "log_loss", "brier_score", "brier_skill",
        "pt_p_value", "dm_p_model_better",
        "acc_ci_lo", "acc_ci_hi",
    ]
    cols = [c for c in cols if c in df.columns]

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", lambda x: f"{x:.4f}" if isinstance(x, float) else x)
    print(df[cols].to_string(index=False))