#!/usr/bin/env python
"""
Fresh holdout evaluation — AI Gold Trading FYP (proposal Section 7.3).

The walk-forward OOS test folds (2023-09 to 2025-12) overlap previously-examined
periods. The period 2026-01-01 to 2026-09-23 was NOT used in any fold, so we
train models exclusively on data BEFORE 2026-01-01 and evaluate on this genuinely
untouched holdout. This is a fresh confirmation, NOT a relabelled retest.

Usage:
  python scripts/fresh_holdout.py --features-a out/features_experiment_A.csv
                                  --features-b out/features_experiment_B.csv
                                  --out out/fresh_holdout
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, roc_auc_score,
                             f1_score, log_loss, brier_score_loss)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "preprocess"))
from preprocess import HORIZON

CUTOFF = "2026-01-01"  # train strictly before this; test on/after this


def _model(kind):
    if kind == "logreg":
        return make_pipeline(StandardScaler(),
                             LogisticRegression(max_iter=2000, C=0.1, class_weight="balanced",
                                                random_state=42, solver="lbfgs"))
    if kind == "rf":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=400, max_depth=8, min_samples_leaf=10,
                                      max_features="sqrt", class_weight="balanced",
                                      random_state=42, n_jobs=-1)
    if kind == "xgb":
        return XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.03,
                             subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                             eval_metric="logloss", random_state=42, n_jobs=-1, tree_method="hist")


def metrics(y_true, y_pred, y_prob):
    cm = __import__("sklearn.metrics", fromlist=["confusion_matrix"]).confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return dict(accuracy=float(accuracy_score(y_true, y_pred)),
                balanced_accuracy=float(balanced_accuracy_score(y_true, y_pred)),
                roc_auc=float(roc_auc_score(y_true, y_prob)) if len(set(y_true)) > 1 else 0.5,
                f1=float(f1), log_loss=float(log_loss(y_true, np.clip(y_prob, 1e-6, 1 - 1e-6))),
                brier=float(brier_score_loss(y_true, y_prob)),
                tp=int(tp), tn=int(tn), fp=int(fp), fn=int(fn))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--features-a", default="out/features_experiment_A.csv")
    ap.add_argument("--features-b", default="out/features_experiment_B.csv")
    ap.add_argument("--out", default="out/fresh_holdout")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for exp, feat_path in (("A", args.features_a), ("B", args.features_b)):
        df = pd.read_csv(feat_path, parse_dates=["date"], index_col="date")
        df.index = pd.to_datetime(df.index)
        drop_cols = [c for c in df.columns if c.startswith("bt_")] + ["close", "close_utc"]
        feature_cols = [c for c in df.columns if c not in drop_cols + ["y"]]
        labelled = df.dropna(subset=["y"])
        train = labelled[labelled.index < CUTOFF]
        test = labelled[labelled.index >= CUTOFF]
        if len(test) == 0:
            print(f"[holdout] {exp}: no test data after {CUTOFF}")
            continue
        X_tr, y_tr = train[feature_cols], train["y"].astype(int)
        X_te, y_te = test[feature_cols], test["y"].astype(int)
        print(f"[holdout] {exp}: train={len(X_tr)} ({train.index.min().date()}->{train.index.max().date()}), "
              f"test={len(X_te)} ({test.index.min().date()}->{test.index.max().date()}), "
              f"test up-rate={y_te.mean():.3f}")

        for kind in ("logreg", "rf", "xgb"):
            model = _model(kind)
            model.fit(X_tr, y_tr)
            p = model.predict_proba(X_te)[:, 1]
            pred = (p > 0.5).astype(int)
            m = metrics(y_te.values, pred, p)
            m.update(model=kind, experiment=exp, n_test=len(X_te), test_up_rate=float(y_te.mean()))
            rows.append(m)
            # persist the holdout-trained model
            joblib.dump({"model": model, "features": feature_cols, "experiment": exp,
                         "cutoff": CUTOFF},
                        out / f"holdout_{exp}_{kind}.joblib")
            print(f"    {kind}: acc={m['accuracy']:.3f} balacc={m['balanced_accuracy']:.3f} "
                  f"auc={m['roc_auc']:.3f} f1={m['f1']:.3f}")

    res = pd.DataFrame(rows)
    res.to_csv(out / "fresh_holdout_results.csv", index=False)
    print("\n=== FRESH HOLDOUT (2026-01-01 to 2026-09-23), untouched by training ===")
    print(res[["experiment", "model", "accuracy", "balanced_accuracy", "roc_auc", "f1", "n_test"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
