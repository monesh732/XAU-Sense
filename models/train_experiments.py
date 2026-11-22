#!/usr/bin/env python
"""
D1 Three-Day-Ahead Direction Prediction — Walk-Forward Training (Experiments A & B).

Trains Logistic Regression, Random Forest and XGBoost on Experiment A and Experiment B
features using a purged expanding-window walk-forward CV.

Key design (research integrity):
- Model selection is VALIDATION-based (mean validation metric across folds), never
  based on final-test / OOS performance.
- All preprocessing (imputation, scaling) lives INSIDE the pipeline and is fitted on
  the training fold only.
- Purged gap = HORIZON (3) rows between train->val and val->test so no label uses a
  future price belonging to the subsequently evaluated partition.
- OOS (test-fold) predictions are recorded for honest retrospective reporting only.

Outputs:
  out/d1_train_<exp>/  per-experiment OOS predictions, metrics, config
  artifacts/research/  per-fold models + evaluation config (research artifacts)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, roc_auc_score, log_loss, brier_score_loss
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "preprocess"))
from preprocess import (
    TECH_FEATURES, EXT_FEATURES, BACKTEST_COLS, HORIZON,
    walk_forward_splits,
)

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# Primary selection criterion (defined BEFORE examining test results).
# Validation ROC-AUC is threshold-independent and appropriate for probability models.
SELECTION_METRIC = "val_roc_auc"

CALIBRATE = True  # isotonic calibration for logreg/rf on training data only


# --------------------------------------------------------------------------- model factories
def _logreg_pipeline():
    from sklearn.linear_model import LogisticRegression
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, C=0.1, class_weight="balanced",
                           random_state=RANDOM_SEED, solver="lbfgs", n_jobs=-1),
    )


def _rf_pipeline():
    from sklearn.ensemble import RandomForestClassifier
    return make_pipeline(
        RandomForestClassifier(n_estimators=400, max_depth=8, min_samples_leaf=10,
                               max_features="sqrt", class_weight="balanced",
                               random_state=RANDOM_SEED, n_jobs=-1),
    )


def _xgb_pipeline():
    return make_pipeline(
        XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.03,
                      subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                      reg_lambda=1.0, eval_metric="logloss",
                      random_state=RANDOM_SEED, n_jobs=-1, tree_method="hist"),
    )


MODEL_FACTORIES = {
    "logreg": _logreg_pipeline,
    "rf": _rf_pipeline,
    "xgb": _xgb_pipeline,
}
MODEL_NAMES = list(MODEL_FACTORIES.keys())


# --------------------------------------------------------------------------- data loading
def load_features(path: Path) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    df = pd.read_csv(path, parse_dates=["date"], index_col="date")
    df.index = pd.to_datetime(df.index)
    drop_cols = [c for c in df.columns if c.startswith("bt_")] + ["close", "close_utc"]
    feature_cols = [c for c in df.columns if c not in drop_cols + ["y"]]
    labelled = df.dropna(subset=["y"]).copy()
    X = labelled[feature_cols]
    y = labelled["y"].astype(int)
    return X, y, feature_cols


# --------------------------------------------------------------------------- metrics
def _binary_clf_metrics(y_true, y_pred, y_prob):
    m = {}
    m["accuracy"] = float(accuracy_score(y_true, y_pred))
    m["balanced_accuracy"] = float(balanced_accuracy_score(y_true, y_pred))
    try:
        m["roc_auc"] = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        m["roc_auc"] = 0.5
    m["log_loss"] = float(log_loss(y_true, np.clip(y_prob, 1e-6, 1 - 1e-6)))
    m["brier"] = float(brier_score_loss(y_true, y_prob))
    cm = __import__("sklearn.metrics", fromlist=["confusion_matrix"]).confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
    m.update(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))
    m["precision"] = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    m["recall"] = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    m["f1"] = 2 * m["precision"] * m["recall"] / (m["precision"] + m["recall"]) if (m["precision"] + m["recall"]) > 0 else 0.0
    return m


# --------------------------------------------------------------------------- walk-forward
def run_walk_forward(X, y, feature_cols, n_splits=3, init_train_frac=0.5,
                     val_frac=0.1, test_frac=0.1):
    n = len(X)
    init_train = int(n * init_train_frac)
    val_size = int(n * val_frac)
    test_size = int(n * test_frac)
    splits = list(walk_forward_splits(n, init_train=init_train, val=val_size,
                                      test=test_size, gap=HORIZON))[:n_splits]

    # per model: list of fold records
    fold_records = {name: [] for name in MODEL_NAMES}
    oos = {name: {"pred": [], "prob": [], "idx": []} for name in MODEL_NAMES}

    for fold_idx, (tr_idx, va_idx, te_idx) in enumerate(splits):
        X_tr, X_va, X_te = X.iloc[tr_idx], X.iloc[va_idx], X.iloc[te_idx]
        y_tr, y_va, y_te = y.iloc[tr_idx], y.iloc[va_idx], y.iloc[te_idx]
        print(f"  Fold {fold_idx+1}/{len(splits)}: train={len(tr_idx)} "
              f"({X.index[tr_idx[0]].date()} -> {X.index[tr_idx[-1]].date()}), "
              f"val={len(va_idx)} ({X.index[va_idx[0]].date()} -> {X.index[va_idx[-1]].date()}), "
              f"test={len(te_idx)} ({X.index[te_idx[0]].date()} -> {X.index[te_idx[-1]].date()})")

        for name in MODEL_NAMES:
            base = MODEL_FACTORIES[name]()
            if CALIBRATE and name != "xgb":
                model = CalibratedClassifierCV(base, cv=3, method="isotonic", n_jobs=-1)
            else:
                model = base
            model.fit(X_tr, y_tr)

            va_prob = model.predict_proba(X_va)[:, 1]
            va_pred = (va_prob > 0.5).astype(int)
            te_prob = model.predict_proba(X_te)[:, 1]
            te_pred = (te_prob > 0.5).astype(int)

            va_m = _binary_clf_metrics(y_va.values, va_pred, va_prob)
            te_m = _binary_clf_metrics(y_te.values, te_pred, te_prob)

            fold_records[name].append({
                "fold": fold_idx,
                "n_train": len(tr_idx), "n_val": len(va_idx), "n_test": len(te_idx),
                "train_start": str(X.index[tr_idx[0]].date()),
                "train_end": str(X.index[tr_idx[-1]].date()),
                "val_start": str(X.index[va_idx[0]].date()),
                "val_end": str(X.index[va_idx[-1]].date()),
                "test_start": str(X.index[te_idx[0]].date()),
                "test_end": str(X.index[te_idx[-1]].date()),
                **{f"val_{k}": v for k, v in va_m.items()},
                **{f"test_{k}": v for k, v in te_m.items()},
            })

            oos[name]["pred"].append(te_pred)
            oos[name]["prob"].append(te_prob)
            oos[name]["idx"].append(te_idx)

            print(f"    {name}: val_acc={va_m['accuracy']:.4f} val_auc={va_m['roc_auc']:.4f} | "
                  f"test_acc={te_m['accuracy']:.4f} test_auc={te_m['roc_auc']:.4f}")

    return splits, fold_records, oos


def select_best_model(fold_records):
    """Validation-based selection: mean of SELECTION_METRIC across folds."""
    scores = {}
    for name, records in fold_records.items():
        scores[name] = float(np.mean([r[SELECTION_METRIC] for r in records]))
    best_name = max(scores, key=scores.get)
    print(f"[Selection] {SELECTION_METRIC} (validation, mean across folds):")
    for name, s in sorted(scores.items(), key=lambda kv: -kv[1]):
        print(f"    {name}: {s:.4f}  {'<-- BEST' if name == best_name else ''}")
    return best_name, scores


# --------------------------------------------------------------------------- refit on all (deployment artifact only)
def refit_on_all(model_name, X, y):
    base = MODEL_FACTORIES[model_name]()
    if CALIBRATE and model_name != "xgb":
        model = CalibratedClassifierCV(base, cv=5, method="isotonic", n_jobs=-1)
    else:
        model = base
    model.fit(X, y)
    return model


# --------------------------------------------------------------------------- main
def train_experiment(exp_label, features_path, out_dir):
    print(f"\n=== Experiment {exp_label}: {features_path} ===")
    X, y, feature_cols = load_features(Path(features_path))
    print(f"[load] {len(X)} samples, {len(feature_cols)} features, up-rate={y.mean():.3f}")
    print(f"[load] {X.index.min().date()} -> {X.index.max().date()}")

    splits, fold_records, oos = run_walk_forward(X, y, feature_cols)
    best_name, sel_scores = select_best_model(fold_records)

    # OOS metrics per model (honest retrospective reporting on test folds)
    oos_rows = []
    oos_metrics = []
    for name in MODEL_NAMES:
        pred = np.concatenate(oos[name]["pred"])
        prob = np.concatenate(oos[name]["prob"])
        idx = np.concatenate(oos[name]["idx"])
        y_true = y.iloc[idx].values
        m = _binary_clf_metrics(y_true, pred, prob)
        m.update(model=name, experiment=exp_label, n_samples=len(y_true),
                 up_rate=float(y_true.mean()))
        oos_metrics.append(m)
        for i, (p, pr, ii) in enumerate(zip(pred, prob, idx)):
            oos_rows.append({
                "date": str(X.index[ii].date()), "experiment": exp_label, "model": name,
                "y_true": int(y_true[i]), "y_pred": int(p), "y_prob": float(pr),
            })

    # Refit best model on ALL data -> deployment artifact (distinct from OOS eval)
    final_model = refit_on_all(best_name, X, y)

    # Save
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(oos_rows).to_csv(out_dir / "oos_predictions.csv", index=False)
    pd.DataFrame(oos_metrics).to_csv(out_dir / "oos_metrics.csv", index=False)
    pd.DataFrame(fold_records["logreg"] + fold_records["rf"] + fold_records["xgb"]).to_csv(
        out_dir / "fold_details.csv", index=False)

    joblib.dump({
        "model": final_model, "features": feature_cols, "best_model": best_name,
        "experiment": exp_label, "horizon": HORIZON, "seed": RANDOM_SEED,
        "selection_metric": SELECTION_METRIC, "selection_scores": sel_scores,
        "n_samples": len(X), "up_rate": float(y.mean()),
        "date_range": f"{X.index.min().date()} -> {X.index.max().date()}",
    }, out_dir / "model.joblib")

    config = {
        "experiment": exp_label, "best_model": best_name, "feature_count": len(feature_cols),
        "features": feature_cols, "horizon_days": HORIZON, "seed": RANDOM_SEED,
        "selection_metric": SELECTION_METRIC, "selection_scores": sel_scores,
        "folds": [
            {"fold": i, "train_start": r["train_start"], "train_end": r["train_end"],
             "val_start": r["val_start"], "val_end": r["val_end"],
             "test_start": r["test_start"], "test_end": r["test_end"]}
            for i, r in enumerate(fold_records[MODEL_NAMES[0]])
        ],
        "train_date_range": f"{X.index[0].date()} -> {X.index[-1].date()}",
        "n_samples": int(len(X)), "up_rate": float(y.mean()),
    }
    with open(out_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    print(f"\n=== Experiment {exp_label} complete. Best model: {best_name} ===")
    print(pd.DataFrame(oos_metrics)[
        ["model", "accuracy", "balanced_accuracy", "roc_auc", "f1", "precision", "recall",
         "log_loss", "brier", "n_samples", "up_rate"]].to_string(index=False))
    return best_name, sel_scores, oos_metrics, config


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--features-a", default="out/features_experiment_A.csv")
    ap.add_argument("--features-b", default="out/features_experiment_B.csv")
    ap.add_argument("--out-a", default="out/d1_train_A")
    ap.add_argument("--out-b", default="out/d1_train_B")
    ap.add_argument("--n-splits", type=int, default=3)
    args = ap.parse_args()

    results = {}
    for exp, feat, outd in (("A", args.features_a, args.out_a),
                            ("B", args.features_b, args.out_b)):
        best, scores, metrics, config = train_experiment(exp, feat, outd)
        results[exp] = {"best": best, "scores": scores, "metrics": metrics, "config": config}

    # Side-by-side comparison
    rows = []
    for exp, r in results.items():
        for m in r["metrics"]:
            rows.append({"experiment": exp, **m})
    comp = pd.DataFrame(rows)
    comp.to_csv("out/d1_train_A/experiment_comparison.csv", index=False)
    print("\n=== Experiment A vs B (OOS test metrics) ===")
    print(comp[["experiment", "model", "accuracy", "balanced_accuracy", "roc_auc",
                "f1", "log_loss", "brier"]].to_string(index=False))


if __name__ == "__main__":
    main()
