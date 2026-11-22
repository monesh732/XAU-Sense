"""
model_improvement/validation/model_evaluation.py
------------------------------------------------
Metrics, baselines and statistical tests for the D1 three-day direction
prediction study.  All statistics are computed on OUT-OF-SAMPLE (test)
predictions only.  Nothing here touches the training or validation data.

Implements (Phase 2, 6):
* Always-UP / Always-DOWN / majority-class (test-period) baselines
* Three-day momentum baseline (information available at prediction time only)
* Simple moving-average direction baseline
* Accuracy, balanced accuracy, precision, recall, macro F1, weighted F1,
  ROC-AUC, PR-AUC, MCC, Brier score, confusion matrix
* Block-bootstrap confidence intervals
* McNemar's test for paired predictions
* Holm-Bonferroni multiple-comparison correction
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    log_loss,
    brier_score_loss,
    matthews_corrcoef,
)

HORIZON = 3


# --------------------------------------------------------------------------- metrics


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict:
    """Full metric suite for one set of out-of-sample predictions."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    y_prob = np.asarray(y_prob).astype(float)

    classes = np.unique(y_true)
    multi = len(classes) > 1

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)

    m = {}
    m["n"] = int(len(y_true))
    m["n_positive"] = int(y_true.sum())
    m["n_negative"] = int((1 - y_true).sum())
    m["up_rate"] = float(y_true.mean())

    m["accuracy"] = float(accuracy_score(y_true, y_pred))
    m["balanced_accuracy"] = float(balanced_accuracy_score(y_true, y_pred))
    m["precision"] = float(precision_score(y_true, y_pred, zero_division=0))
    m["recall"] = float(recall_score(y_true, y_pred, zero_division=0))
    m["f1"] = float(f1_score(y_true, y_pred, zero_division=0))
    m["f1_macro"] = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    m["f1_weighted"] = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    m["roc_auc"] = float(roc_auc_score(y_true, y_prob)) if multi else 0.5
    m["pr_auc"] = float(average_precision_score(y_true, y_prob)) if multi else float(y_true.mean())

    m["log_loss"] = float(log_loss(y_true, np.clip(y_prob, 1e-15, 1 - 1e-15)))
    m["brier"] = float(brier_score_loss(y_true, y_prob))
    m["mcc"] = float(matthews_corrcoef(y_true, y_pred)) if multi else 0.0

    m["tn"], m["fp"], m["fn"], m["tp"] = int(tn), int(fp), int(fn), int(tp)
    return m


# --------------------------------------------------------------------------- baselines


def baseline_predictions(
    y_test: np.ndarray,
    close_test: pd.Series,
    close_train: pd.Series | None = None,
) -> dict[str, np.ndarray]:
    """Out-of-sample baseline predictions (information at prediction time only).

    Returns dict name -> y_pred (0/1 array aligned with y_test).
    """
    y_test = np.asarray(y_test).astype(int)
    n = len(y_test)

    baselines = {}

    # Always-UP
    baselines["always_up"] = np.ones(n, dtype=int)
    # Always-DOWN
    baselines["always_down"] = np.zeros(n, dtype=int)
    # Majority class computed on the TEST period only (not the full dataset).
    majority = int(y_test.mean() >= 0.5)
    baselines["majority"] = np.full(n, majority, dtype=int)

    # Three-day momentum baseline: predict UP if close(t) > close(t-1)
    # (1-day trailing momentum known at t). Uses only past prices.
    if close_test is not None:
        ct = close_test.reindex-like if False else close_test
        mom = (ct.values > np.roll(ct.values, 1))  # close(t) > close(t-1)
        mom[0] = False  # first row has no t-1 -> fall back to majority
        mom_pred = np.where(mom, 1, 0)
        baselines["momentum_1d"] = mom_pred
        # 3-day trailing momentum: close(t) > close(t-3)
        mom3 = (ct.values > np.roll(ct.values, HORIZON))
        mom3[:HORIZON] = False
        baselines["momentum_3d"] = np.where(mom3, 1, 0)

    # SMA direction baseline: predict UP if close(t) > trailing SMA(20)(t)
    if close_test is not None:
        sma20 = pd.Series(ct.values, index=ct.index).rolling(20, min_periods=1).mean().values
        sma_pred = (ct.values > sma20).astype(int)
        baselines["sma20_direction"] = sma_pred

    return baselines


# --------------------------------------------------------------------------- statistical tests


def block_bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn: Callable,
    n_blocks: int = 24,
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    """Moving-block bootstrap CI for any metric (respects autocorrelation)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)
    if n < 2 * n_blocks:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    block_size = max(1, n // n_blocks)
    n_blocks_actual = n // block_size
    block_starts = np.arange(0, n_blocks_actual * block_size, block_size)
    scores = []
    for _ in range(n_bootstrap):
        starts = rng.choice(block_starts, size=n_blocks_actual, replace=True)
        idx = np.concatenate([np.arange(s, min(s + block_size, n)) for s in starts])[:n]
        scores.append(metric_fn(y_true[idx], y_pred[idx]))
    alpha = (1 - confidence) / 2
    return float(np.percentile(scores, alpha * 100)), float(np.percentile(scores, (1 - alpha) * 100))


def mcnemar_test(y_true: np.ndarray, y_pred_a: np.ndarray, y_pred_b: np.ndarray) -> tuple[float, float]:
    """McNemar's test for two paired classifiers on the same cases.

    Returns (statistic, p-value).  Null: both classifiers have the same
    error rate.  Appropriate when the same test set is used for both models.
    """
    y_true = np.asarray(y_true)
    y_pred_a = np.asarray(y_pred_a)
    y_pred_b = np.asarray(y_pred_b)
    correct_a = (y_pred_a == y_true)
    correct_b = (y_pred_b == y_true)
    n01 = int((~correct_a & correct_b).sum())  # a wrong, b right
    n10 = int((correct_a & ~correct_b).sum())  # a right, b wrong
    total = n01 + n10
    if total == 0:
        return 0.0, 1.0
    # Exact binomial version of McNemar (conservative, valid for small n)
    p = 2 * min(stats.binom.cdf(min(n01, n10), total, 0.5), 1 - stats.binom.cdf(min(n01, n10), total, 0.5))
    p = min(p, 1.0)
    stat = (abs(n01 - n10) - 1) ** 2 / total if total > 0 else 0.0  # continuity-corrected chi2
    return float(stat), float(p)


def holm_correction(p_values: np.ndarray) -> np.ndarray:
    p = np.array(p_values, dtype=float)
    n = len(p)
    order = np.argsort(p)
    adjusted = np.zeros_like(p)
    for i, idx in enumerate(order):
        adjusted[idx] = min(1.0, (n - i) * p[idx])
    for i in range(1, n):
        if adjusted[order[i]] < adjusted[order[i - 1]]:
            adjusted[order[i]] = adjusted[order[i - 1]]
    return adjusted


def _pt_test(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    """Pesaran-Timmermann directional predictability (one-sided p-value)."""
    n = len(y_true)
    if n < 30:
        return np.nan, np.nan
    py, px = float(y_true.mean()), float(y_pred.mean())
    p_hat = float((y_true == y_pred).mean())
    p_star = py * px + (1 - py) * (1 - px)
    v_hat = p_star * (1 - p_star) / n
    v_star = ((2 * py - 1) ** 2 * px * (1 - px) / n +
              (2 * px - 1) ** 2 * py * (1 - py) / n +
              4 * py * px * (1 - py) * (1 - px) / n ** 2)
    denom = v_hat - v_star
    if denom <= 0:
        return np.nan, np.nan
    stat = (p_hat - p_star) / np.sqrt(denom)
    return float(stat), float(stats.norm.sf(stat))


# --------------------------------------------------------------------------- fold result container


@dataclass
class FoldResult:
    experiment: str
    model: str
    fold: int
    train_start: str
    train_end: str
    val_start: str
    val_end: str
    test_start: str
    test_end: str
    n_train: int
    n_val: int
    n_test: int
    train_time_s: float
    test_pred_time_s: float
    # Test metrics (model)
    accuracy: float
    balanced_accuracy: float
    precision: float
    recall: float
    f1: float
    f1_macro: float
    f1_weighted: float
    roc_auc: float
    pr_auc: float
    log_loss: float
    brier: float
    mcc: float
    tn: int
    fp: int
    fn: int
    tp: int
    # Baselines (test period)
    baseline_accuracy: dict  # name -> accuracy
    baseline_brier: dict     # name -> brier
    # Statistical
    pt_stat: float
    pt_p_value: float
    mcnemar_vs_baseline_p: float  # vs always-up baseline
    # CIs
    acc_ci_lo: float
    acc_ci_hi: float
    mcc_ci_lo: float
    mcc_ci_hi: float
    brier_ci_lo: float
    brier_ci_hi: float
    # Calibration / skill
    brier_skill_vs_baseline: float

    def to_dict(self) -> dict:
        d = {
            "experiment": self.experiment,
            "model": self.model,
            "fold": self.fold,
            "train_start": self.train_start,
            "train_end": self.train_end,
            "val_start": self.val_start,
            "val_end": self.val_end,
            "test_start": self.test_start,
            "test_end": self.test_end,
            "n_train": self.n_train,
            "n_val": self.n_val,
            "n_test": self.n_test,
            "train_time_s": self.train_time_s,
            "test_pred_time_s": self.test_pred_time_s,
        }
        for k, v in self.__dict__.items():
            if k in ("experiment", "model", "fold", "train_start", "train_end", "val_start",
                     "val_end", "test_start", "test_end", "n_train", "n_val", "n_test",
                     "train_time_s", "test_pred_time_s"):
                continue
            d[k] = v
        # flatten baseline dicts
        for name, acc in self.baseline_accuracy.items():
            d[f"baseline_{name}_accuracy"] = acc
        for name, brier in self.baseline_brier.items():
            d[f"baseline_{name}_brier"] = brier
        return d


# --------------------------------------------------------------------------- fold-level evaluation


def _val_score(y_true, y_prob):
    """Balanced accuracy of probability thresholded at 0.5 (robust selection)."""
    return balanced_accuracy_score(y_true, (y_prob >= 0.5).astype(int))


def select_params(model_fn, param_grid, X_train, y_train, X_val, y_val, random_state=42):
    """Validation-only hyperparameter selection.

    model_fn(params) -> unfitted estimator/pipeline.
    Searches the grid (exhaustive if small, randomized if large) using
    balanced accuracy on the validation fold only.  Never touches the test
    fold.
    """
    import itertools

    keys = list(param_grid.keys())
    values = [param_grid[k] for k in keys]
    combos = list(itertools.product(*values))
    max_combos = 60
    if len(combos) > max_combos:
        rng = np.random.default_rng(random_state)
        sel = rng.choice(len(combos), size=max_combos, replace=False)
        combos = [combos[i] for i in sorted(sel)]

    best_params, best_score = None, -np.inf
    for combo in combos:
        params = dict(zip(keys, combo))
        try:
            pipe = model_fn(params)
            pipe.fit(X_train, y_train)
            if hasattr(pipe, "predict_proba"):
                va_prob = pipe.predict_proba(X_val)[:, 1]
            else:
                va_dec = pipe.decision_function(X_val)
                va_prob = 1 / (1 + np.exp(-va_dec))
            score = _val_score(y_val, va_prob)
        except Exception:
            continue
        if score > best_score:
            best_score, best_params = score, params
    return best_params


def evaluate_fold(
    experiment: str,
    model_name: str,
    model_fn,
    param_grid: dict,
    X_train, y_train,
    X_val, y_val,
    X_test, y_test,
    split_info,
    close_test: pd.Series,
    close_train: pd.Series | None = None,
    n_blocks: int = 24,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> FoldResult:
    """Train (with validation-only tuning), predict on test, return FoldResult."""
    import time as _time

    # 1. Validation-only hyperparameter selection.
    t0 = _time.perf_counter()
    best_params = select_params(model_fn, param_grid, X_train, y_train, X_val, y_val,
                                random_state=seed)

    # 2. Refit on train + validation with best params.
    final_pipe = model_fn(best_params if best_params else {})
    X_tr_full = pd.concat([X_train, X_val])
    y_tr_full = pd.concat([y_train, y_val])
    final_pipe.fit(X_tr_full, y_tr_full)
    train_time_s = _time.perf_counter() - t0

    # 3. Test predictions.
    t0 = _time.perf_counter()
    if hasattr(final_pipe, "predict_proba"):
        te_prob = final_pipe.predict_proba(X_test)[:, 1]
    else:
        te_dec = final_pipe.decision_function(X_test)
        te_prob = 1 / (1 + np.exp(-te_dec))
    te_pred = (te_prob >= 0.5).astype(int)
    test_pred_time_s = _time.perf_counter() - t0

    # 4. Metrics.
    m = compute_metrics(y_test, te_pred, te_prob)

    # 5. Baselines on the test period (test-period class distribution).
    base_preds = baseline_predictions(y_test, close_test, close_train)
    baseline_accuracy = {}
    baseline_brier = {}
    for name, bp in base_preds.items():
        baseline_accuracy[name] = float(accuracy_score(y_test, bp))
        if name == "always_up":
            bp_prob = np.ones_like(y_test, dtype=float)
        elif name == "always_down":
            bp_prob = np.zeros_like(y_test, dtype=float)
        else:
            bp_prob = bp.astype(float)
        baseline_brier[name] = float(brier_score_loss(y_test, bp_prob))

    # 6. Statistical tests vs always-up baseline.
    pt_stat, pt_p = _pt_test(y_test, te_pred)
    _, mc_p = mcnemar_test(y_test, te_pred, base_preds["always_up"])

    # 7. Block-bootstrap CIs (accuracy, MCC, Brier).
    acc_lo, acc_hi = block_bootstrap_ci(
        y_test, te_pred, lambda yt, yp: accuracy_score(yt, yp),
        n_blocks, n_bootstrap, seed=seed)
    mcc_lo, mcc_hi = block_bootstrap_ci(
        y_test, te_pred, lambda yt, yp: matthews_corrcoef(yt, yp),
        n_blocks, n_bootstrap, seed=seed)
    brier_lo, brier_hi = block_bootstrap_ci(
        y_test, te_prob, lambda yt, yp: brier_score_loss(yt, yp),
        n_blocks, n_bootstrap, seed=seed)

    brier_bench = brier_score_loss(y_test, np.full_like(y_test, y_test.mean()))
    brier_skill = 1 - m["brier"] / brier_bench if brier_bench > 0 else np.nan

    return FoldResult(
        experiment=experiment,
        model=model_name,
        fold=split_info.fold,
        train_start=split_info.train_start,
        train_end=split_info.train_end,
        val_start=split_info.val_start,
        val_end=split_info.val_end,
        test_start=split_info.test_start,
        test_end=split_info.test_end,
        n_train=split_info.n_train,
        n_val=split_info.n_val,
        n_test=split_info.n_test,
        train_time_s=train_time_s,
        test_pred_time_s=test_pred_time_s,
        accuracy=m["accuracy"],
        balanced_accuracy=m["balanced_accuracy"],
        precision=m["precision"],
        recall=m["recall"],
        f1=m["f1"],
        f1_macro=m["f1_macro"],
        f1_weighted=m["f1_weighted"],
        roc_auc=m["roc_auc"],
        pr_auc=m["pr_auc"],
        log_loss=m["log_loss"],
        brier=m["brier"],
        mcc=m["mcc"],
        tn=m["tn"], fp=m["fp"], fn=m["fn"], tp=m["tp"],
        baseline_accuracy=baseline_accuracy,
        baseline_brier=baseline_brier,
        pt_stat=pt_stat,
        pt_p_value=pt_p,
        mcnemar_vs_baseline_p=mc_p,
        acc_ci_lo=acc_lo,
        acc_ci_hi=acc_hi,
        mcc_ci_lo=mcc_lo,
        mcc_ci_hi=mcc_hi,
        brier_ci_lo=brier_lo,
        brier_ci_hi=brier_hi,
        brier_skill_vs_baseline=brier_skill,
    )
