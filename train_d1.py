#!/usr/bin/env python
"""
D1 Three-Day-Ahead Direction Prediction — Training & Evaluation
================================================================
Trains Logistic Regression, Random Forest, and XGBoost on Experiment A features
using purged walk-forward CV. Outputs OOS predictions, metrics, and best model.

Usage:
    python train_d1.py --features out/features_experiment_A.csv --out out/d1_train/
    python train_d1.py --features out/features_experiment_A.csv --out out/d1_train/ --models logreg,rf,xgb --n-splits 5
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, roc_auc_score, log_loss, brier_score_loss
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

# Local imports
sys.path.insert(0, str(Path(__file__).parent / "preprocess"))
from preprocess import (
    TECH_FEATURES, BACKTEST_COLS, HORIZON,
    walk_forward_splits, fit_risk_thresholds, assign_risk_state, make_model
)

# --------------------------------------------------------------------------- Constants
MODEL_FACTORIES = {
    "logreg": lambda: make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, C=0.1, class_weight="balanced", random_state=42, solver="lbfgs")
    ),
    "rf": lambda: RandomForestClassifier(
        n_estimators=400, max_depth=8, min_samples_leaf=10,
        max_features="sqrt", class_weight="balanced", n_jobs=-1, random_state=42
    ),
    "xgb": lambda: XGBClassifier(
        n_estimators=400, max_depth=4, learning_rate=0.03,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
        eval_metric="logloss", random_state=42, n_jobs=-1, tree_method="hist"
    ),
}

CALIBRATE = True  # Use CalibratedClassifierCV for better probability estimates


# --------------------------------------------------------------------------- Helpers
def load_features(path: Path) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Load Experiment A features, return (X, y, feature_cols)."""
    df = pd.read_csv(path, parse_dates=["date"], index_col="date")
    df.index = pd.to_datetime(df.index)

    # Drop non-feature columns
    drop_cols = [c for c in df.columns if c.startswith("bt_")] + ["close", "close_utc"]
    feature_cols = [c for c in df.columns if c not in drop_cols + ["y"]]

    # Only rows with labels (last HORIZON rows have no label)
    labelled = df.dropna(subset=["y"]).copy()
    X = labelled[feature_cols]
    y = labelled["y"].astype(int)

    print(f"[load] {len(X)} samples, {len(feature_cols)} features, up-rate={y.mean():.3f}")
    print(f"[load] Date range: {X.index.min().date()} -> {X.index.max().date()}")
    return X, y, feature_cols


def pesaran_timmermann(actual_up: np.ndarray, pred_up: np.ndarray) -> tuple[float, float]:
    """Test of directional predictability. Returns (stat, p_one_sided)."""
    from scipy import stats
    n = len(actual_up)
    if n < 30:
        return np.nan, np.nan
    py, px = actual_up.mean(), pred_up.mean()
    p_hat = (actual_up == pred_up).mean()
    p_star = py * px + (1 - py) * (1 - px)
    v_hat = p_star * (1 - p_star) / n
    v_star = ((2 * py - 1) ** 2 * px * (1 - px) / n +
              (2 * px - 1) ** 2 * py * (1 - py) / n +
              4 * py * px * (1 - py) * (1 - px) / n ** 2)
    denom = v_hat - v_star
    if denom <= 0:
        return np.nan, np.nan
    s = (p_hat - p_star) / np.sqrt(denom)
    return float(s), float(stats.norm.sf(s))


def newey_west_var(d: np.ndarray, lag: int | None = None) -> float:
    d = d - d.mean()
    n = len(d)
    lag = int(np.floor(n ** (1 / 3))) if lag is None else lag
    v = d @ d / n
    for k in range(1, lag + 1):
        w = 1 - k / (lag + 1)
        v += 2 * w * (d[k:] @ d[:-k]) / n
    return max(v, 1e-300)


def diebold_mariano(e_model: np.ndarray, e_bench: np.ndarray, h: int = 1) -> tuple[float, float, float]:
    """DM test with HLN correction on squared-error loss.
    Returns (stat, p_two_sided, p_model_better). stat < 0 => model has lower loss."""
    from scipy import stats
    d = e_model ** 2 - e_bench ** 2
    n = len(d)
    if n < 30 or np.allclose(d, 0):
        return np.nan, np.nan, np.nan
    dm = d.mean() / np.sqrt(newey_west_var(d) / n)
    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    s = dm * hln
    p2 = 2 * stats.t.sf(abs(s), df=n - 1)
    p1 = stats.t.cdf(s, df=n - 1)
    return float(s), float(p2), float(p1)


def block_bootstrap_mean(x: np.ndarray, block: int, B: int, seed: int = 0) -> tuple[float, float, float]:
    """Moving-block bootstrap: 95% CI of the mean and P(mean <= 0)."""
    x = np.asarray(x, float)
    n = len(x)
    if n < 2 * block or n < 30:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(B, nb))
    offs = np.arange(block)
    means = np.empty(B)
    for b in range(B):
        idx = (starts[b][:, None] + offs[None, :]).ravel()[:n]
        means[b] = x[idx].mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi), float((means <= 0).mean())


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray,
                    benchmark_prob: np.ndarray | None = None) -> dict:
    """Comprehensive classification metrics."""
    from scipy import stats
    m = {}
    m["n"] = int(len(y_true))
    m["accuracy"] = float(accuracy_score(y_true, y_pred))
    m["balanced_accuracy"] = float(balanced_accuracy_score(y_true, y_pred))
    m["auc"] = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.5
    m["log_loss"] = float(log_loss(y_true, np.clip(y_prob, 1e-6, 1 - 1e-6)))
    m["brier"] = float(brier_score_loss(y_true, y_prob))

    # Directional accuracy (Pesaran-Timmermann)
    m["pt_stat"], m["pt_p"] = pesaran_timmermann(y_true, y_pred)

    # Block bootstrap CI for accuracy
    hits = (y_pred == y_true).astype(float)
    lo, hi, p_le0 = block_bootstrap_mean(hits - 0.5, block=24, B=1000)
    m["acc_ci_lo"] = float(lo + 0.5) if np.isfinite(lo) else np.nan
    m["acc_ci_hi"] = float(hi + 0.5) if np.isfinite(hi) else np.nan

    # Benchmark comparison (majority class / naive)
    if benchmark_prob is not None:
        bench_pred = (benchmark_prob > 0.5).astype(int)
        m["bench_accuracy"] = float(accuracy_score(y_true, bench_pred))
        # DM test on Brier score difference
        m["dm_stat"], m["dm_p2"], m["dm_p_better"] = diebold_mariano(
            (y_prob - y_true) ** 2, (benchmark_prob - y_true) ** 2
        )
        m["brier_skill"] = 1 - m["brier"] / brier_score_loss(y_true, benchmark_prob)
    else:
        m["bench_accuracy"] = m["dm_stat"] = m["dm_p2"] = m["dm_p_better"] = m["brier_skill"] = np.nan

    return m


def evaluate_by_risk_regime(X_test: pd.DataFrame, y_test: np.ndarray,
                            y_pred: np.ndarray, y_prob: np.ndarray,
                            vol_col: str = "vol_20") -> pd.DataFrame:
    """Evaluate metrics split by LOW/MEDIUM/HIGH volatility regime."""
    if vol_col not in X_test.columns:
        return pd.DataFrame()

    vol = X_test[vol_col].values
    lo, hi = fit_risk_thresholds(pd.Series(vol, index=X_test.index))
    regimes = assign_risk_state(pd.Series(vol, index=X_test.index), lo, hi)

    rows = []
    for regime in ["LOW", "MEDIUM", "HIGH"]:
        mask = (regimes == regime).values
        if mask.sum() < 30:
            continue
        m = compute_metrics(y_test[mask], y_pred[mask], y_prob[mask])
        m["regime"] = regime
        m["n"] = int(mask.sum())
        m["vol_lo"] = lo
        m["vol_hi"] = hi
        rows.append(m)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- Main training loop
def train_walk_forward(X: pd.DataFrame, y: pd.Series, feature_cols: list[str],
                       model_names: list[str], n_splits: int = 5,
                       init_train_frac: float = 0.5, val_frac: float = 0.1, test_frac: float = 0.1) -> dict:
    """Run purged walk-forward CV. Returns dict with OOS predictions and fitted models."""
    n = len(X)
    init_train = int(n * init_train_frac)
    val_size = int(n * val_frac)
    test_size = int(n * test_frac)

    # Generate splits
    splits = list(walk_forward_splits(n, init_train=init_train, val=val_size, test=test_size, gap=HORIZON))
    if n_splits:
        splits = splits[:n_splits]
    print(f"[CV] {len(splits)} folds, init_train={init_train}, val={val_size}, test={test_size}, gap={HORIZON}")

    results = {name: {"preds": [], "probs": [], "indices": [], "models": [], "val_scores": []}
               for name in model_names}

    for fold_idx, (tr_idx, va_idx, te_idx) in enumerate(splits):
        t0 = time.time()
        X_tr, X_va, X_te = X.iloc[tr_idx], X.iloc[va_idx], X.iloc[te_idx]
        y_tr, y_va, y_te = y.iloc[tr_idx], y.iloc[va_idx], y.iloc[te_idx]

        print(f"  Fold {fold_idx + 1}/{len(splits)}: train={len(tr_idx)}, val={len(va_idx)}, test={len(te_idx)} "
              f"({X.index[te_idx[0]].date()} -> {X.index[te_idx[-1]].date()})")

        for name in model_names:
            factory = MODEL_FACTORIES[name]
            base_model = factory()

            if CALIBRATE and name != "xgb":  # XGB has native probability calibration via eval_metric
                model = CalibratedClassifierCV(base_model, cv=3, method="isotonic", n_jobs=-1)
                model.fit(X_tr, y_tr)
            else:
                model = base_model.fit(X_tr, y_tr)

            # Validation score (for model selection if needed)
            if hasattr(model, "predict_proba"):
                va_prob = model.predict_proba(X_va)[:, 1]
            else:
                va_prob = model.decision_function(X_va)
                va_prob = 1 / (1 + np.exp(-va_prob))  # sigmoid
            va_pred = (va_prob > 0.5).astype(int)
            val_acc = accuracy_score(y_va, va_pred)

            # Test predictions
            if hasattr(model, "predict_proba"):
                te_prob = model.predict_proba(X_te)[:, 1]
            else:
                te_prob = model.decision_function(X_te)
                te_prob = 1 / (1 + np.exp(-te_prob))
            te_pred = (te_prob > 0.5).astype(int)

            results[name]["preds"].append(te_pred)
            results[name]["probs"].append(te_prob)
            results[name]["indices"].append(te_idx)
            results[name]["models"].append(model)
            results[name]["val_scores"].append(val_acc)

            print(f"    {name}: val_acc={val_acc:.4f}, test_acc={accuracy_score(y_te, te_pred):.4f}")

        print(f"    ({time.time() - t0:.1f}s)")

    # Concatenate OOS predictions
    for name in model_names:
        results[name]["oos_pred"] = np.concatenate(results[name]["preds"])
        results[name]["oos_prob"] = np.concatenate(results[name]["probs"])
        results[name]["oos_idx"] = np.concatenate(results[name]["indices"])
        # Align with original index
        results[name]["oos_index"] = X.index[results[name]["oos_idx"]]

    return results, splits


def select_best_model(results: dict, y: pd.Series, metric: str = "accuracy") -> str:
    """Select best model by OOS metric."""
    best_name, best_score = None, -np.inf
    for name, r in results.items():
        y_oos = y.iloc[r["oos_idx"]].values
        if metric == "accuracy":
            score = accuracy_score(y_oos, r["oos_pred"])
        elif metric == "auc":
            score = roc_auc_score(y_oos, r["oos_prob"])
        elif metric == "log_loss":
            score = -log_loss(y_oos, np.clip(r["oos_prob"], 1e-6, 1 - 1e-6))
        else:
            score = accuracy_score(y_oos, r["oos_pred"])
        print(f"[Selection] {name}: OOS {metric} = {score:.4f}")
        if score > best_score:
            best_score, best_name = score, name
    print(f"[Selection] Best model: {best_name} ({metric}={best_score:.4f})")
    return best_name


def refit_on_all(model_name: str, X: pd.DataFrame, y: pd.Series) -> object:
    """Refit selected model on all data for production use."""
    factory = MODEL_FACTORIES[model_name]
    model = factory()
    if CALIBRATE and model_name != "xgb":
        model = CalibratedClassifierCV(model, cv=5, method="isotonic", n_jobs=-1)
    model.fit(X, y)
    return model


def save_artifacts(model: object, feature_cols: list[str], results: dict,
                   best_name: str, out_dir: Path, splits: list, X: pd.DataFrame, y: pd.Series) -> None:
    """Save model, predictions, metrics, and config."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Model
    joblib.dump({"model": model, "features": feature_cols, "best_model": best_name},
                out_dir / "model.joblib")

    # 2. OOS predictions (all models)
    oos_rows = []
    for name, r in results.items():
        y_true = pd.Series(r["oos_prob"]).index  # dummy to get length
        for idx, pred, prob in zip(r["oos_idx"], r["oos_pred"], r["oos_prob"]):
            oos_rows.append({
                "date": X.index[idx],
                "model": name,
                "y_true": int(y.iloc[idx]),
                "y_pred": int(pred),
                "y_prob": float(prob),
            })
    pd.DataFrame(oos_rows).to_csv(out_dir / "oos_predictions.csv", index=False)

    # 3. Metrics summary
    metric_rows = []
    for name, r in results.items():
        y_oos = y.iloc[r["oos_idx"]].values
        bench_prob = np.full(len(y_oos), y_oos.mean())
        m = compute_metrics(y_oos, r["oos_pred"], r["oos_prob"], bench_prob)
        m["model"] = name
        m["val_acc_mean"] = np.mean(r["val_scores"])
        m["val_acc_std"] = np.std(r["val_scores"])
        metric_rows.append(m)
    metrics_df = pd.DataFrame(metric_rows)
    metrics_df.to_csv(out_dir / "metrics_summary.csv", index=False)

    # 4. By-regime metrics for best model
    best_r = results[best_name]
    X_oos = X.iloc[best_r["oos_idx"]]
    regime_df = evaluate_by_risk_regime(X_oos, y.iloc[best_r["oos_idx"]].values,
                                         best_r["oos_pred"], best_r["oos_prob"])
    if not regime_df.empty:
        regime_df.to_csv(out_dir / "metrics_by_regime.csv", index=False)

    # 5. Feature importance (for tree models)
    base_model = model
    if hasattr(model, "calibrated_classifiers_"):  # CalibratedClassifierCV
        base_model = model.calibrated_classifiers_[0].estimator
        if hasattr(base_model, "steps"):  # Pipeline
            base_model = base_model.steps[-1][1]
    elif hasattr(model, "steps"):  # Pipeline
        base_model = model.steps[-1][1]

    if hasattr(base_model, "feature_importances_"):
        imp = pd.DataFrame({
            "feature": feature_cols,
            "importance": base_model.feature_importances_
        }).sort_values("importance", ascending=False)
        imp.to_csv(out_dir / "feature_importance.csv", index=False)
    elif hasattr(base_model, "coef_"):
        coef = np.ravel(base_model.coef_)
        imp = pd.DataFrame({
            "feature": feature_cols,
            "coefficient": coef
        }).sort_values("coefficient", key=abs, ascending=False)
        imp.to_csv(out_dir / "feature_importance.csv", index=False)

    # 6. Config
    config = {
        "horizon_days": HORIZON,
        "best_model": best_name,
        "feature_count": len(feature_cols),
        "n_splits": len(splits),
        "split_details": [
            {
                "fold": i,
                "train_start": str(X.index[tr[0]].date()),
                "train_end": str(X.index[tr[-1]].date()),
                "val_start": str(X.index[va[0]].date()),
                "val_end": str(X.index[va[-1]].date()),
                "test_start": str(X.index[te[0]].date()),
                "test_end": str(X.index[te[-1]].date()),
            }
            for i, (tr, va, te) in enumerate(splits)
        ],
        "train_date_range": f"{X.index[0].date()} -> {X.index[-1].date()}",
    }
    with open(out_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    print(f"\n[Saved] Artifacts to {out_dir}/")
    print(f"  model.joblib, oos_predictions.csv, metrics_summary.csv, config.json")
    if not regime_df.empty:
        print(f"  metrics_by_regime.csv, feature_importance.csv")


# --------------------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description="D1 Three-Day-Ahead Direction Prediction Training")
    ap.add_argument("--features", required=True, help="Path to features_experiment_A.csv")
    ap.add_argument("--out", required=True, help="Output directory for artifacts")
    ap.add_argument("--models", default="logreg,rf,xgb", help="Comma-separated model names")
    ap.add_argument("--n-splits", type=int, default=5, help="Number of walk-forward folds (0 = all)")
    ap.add_argument("--init-train-frac", type=float, default=0.5, help="Initial training fraction")
    ap.add_argument("--val-frac", type=float, default=0.1, help="Validation fraction per fold")
    ap.add_argument("--test-frac", type=float, default=0.1, help="Test fraction per fold")
    ap.add_argument("--selection-metric", default="accuracy",
                    choices=["accuracy", "auc", "log_loss"], help="Metric for best model selection")
    args = ap.parse_args()

    model_names = [m.strip() for m in args.models.split(",")]
    for m in model_names:
        if m not in MODEL_FACTORIES:
            raise ValueError(f"Unknown model: {m}. Available: {list(MODEL_FACTORIES.keys())}")

    # Load data
    X, y, feature_cols = load_features(Path(args.features))

    # Walk-forward training
    print(f"\n[Training] Models: {model_names}")
    results, splits = train_walk_forward(
        X, y, feature_cols, model_names,
        n_splits=args.n_splits,
        init_train_frac=args.init_train_frac,
        val_frac=args.val_frac,
        test_frac=args.test_frac,
    )

    # Model selection
    best_name = select_best_model(results, y, metric=args.selection_metric)

    # Refit best model on all data
    print(f"\n[Refit] Training {best_name} on full dataset ({len(X)} samples)...")
    final_model = refit_on_all(best_name, X, y)

    # Save artifacts
    save_artifacts(final_model, feature_cols, results, best_name, Path(args.out), splits, X, y)

    # Print final summary
    print("\n=== FINAL SUMMARY ===")
    for name, r in results.items():
        y_oos = y.iloc[r["oos_idx"]].values
        bench_prob = np.full(len(y_oos), y_oos.mean())
        m = compute_metrics(y_oos, r["oos_pred"], r["oos_prob"], bench_prob)
        tag = " ← BEST" if name == best_name else ""
        print(f"  {name:6s}: Acc={m['accuracy']:.4f}  BalAcc={m['balanced_accuracy']:.4f}  "
              f"AUC={m['auc']:.4f}  LL={m['log_loss']:.4f}  Brier={m['brier']:.4f}  "
              f"PT_p={m['pt_p']:.4f}  DM_p={m['dm_p_better']:.4f}{tag}")


if __name__ == "__main__":
    main()