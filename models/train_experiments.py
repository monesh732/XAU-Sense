#!/usr/bin/env python
"""
D1 Three-Day-Ahead Direction Prediction — Walk-Forward Training (Experiments A & B).

Trains Logistic Regression, Random Forest and XGBoost on Experiment A and Experiment B
features using a purged expanding-window walk-forward CV.

Key design (research integrity):
- Model selection is VALIDATION-based (mean validation metric across folds), never
  based on final-test / OOS performance.
- Learned preprocessing is fitted inside each chronological training pipeline.
- Three-row gaps preserve the research schedule. Real UTC label endpoints also
  enforce training, validation and test boundaries.
- OOS (test-fold) predictions are recorded for honest retrospective reporting only.

Outputs:
  out/d1_train_<exp>/  per-experiment OOS predictions, metrics, config
  artifacts/research/  per-fold models + evaluation config (research artifacts)
"""
from __future__ import annotations

import json
import sys
from time import perf_counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score, brier_score_loss,
    confusion_matrix, f1_score, log_loss, matthews_corrcoef, roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from preprocess import TECH_FEATURES, EXT_FEATURES, HORIZON, walk_forward_splits
from preprocess.point_in_time import DEVELOPMENT_CUTOFF, csv_prefix, mature_before, validate_timing

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

SELECTION_METRIC = "val_balanced_accuracy"

CALIBRATE = True  # isotonic calibration for logreg/rf on training data only


# --------------------------------------------------------------------------- model factories
def _logreg_pipeline():
    from sklearn.linear_model import LogisticRegression
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, C=0.1, class_weight="balanced",
                           random_state=RANDOM_SEED, solver="lbfgs"),
    )


def _rf_pipeline():
    from sklearn.ensemble import RandomForestClassifier
    return make_pipeline(
        RandomForestClassifier(n_estimators=400, max_depth=8, min_samples_leaf=10,
                               max_features="sqrt", class_weight="balanced",
                               random_state=RANDOM_SEED, n_jobs=1),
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
def prepare_features(df: pd.DataFrame, experiment: str, *, cutoff, lower_bound=None):
    if experiment not in {'A', 'B'}:
        raise ValueError(f'Unknown experiment: {experiment}')
    feature_cols = TECH_FEATURES + (EXT_FEATURES if experiment == 'B' else [])
    required = set(feature_cols) | {'y', 'close_utc', 'label_end_utc'}
    if missing := required.difference(df.columns):
        raise ValueError(f"Missing Experiment {experiment} fields: {sorted(missing)}. Regenerate point-in-time features.")
    timing = validate_timing(df[['close_utc', 'label_end_utc']])
    if not df.y.dropna().isin([0, 1]).all() or not df.y.notna().equals(timing.label_end_utc.notna()):
        raise ValueError('Binary labels must have a recorded outcome timestamp and vice versa')
    inputs = df[feature_cols].apply(pd.to_numeric, errors='raise')
    keep = mature_before(timing, cutoff) & np.isfinite(inputs).all(axis=1)
    if lower_bound is not None:
        lower = pd.to_datetime(lower_bound, utc=True)
        keep &= timing.close_utc.ge(lower)
    return inputs.loc[keep], df.y.loc[keep].astype(int), timing.loc[keep]


def load_features(path: Path, experiment: str, *, cutoff=DEVELOPMENT_CUTOFF):
    if pd.to_datetime(cutoff, utc=True) > pd.to_datetime(DEVELOPMENT_CUTOFF, utc=True):
        raise ValueError(f'Development training cannot read dates on or after {DEVELOPMENT_CUTOFF}')
    frame = pd.read_csv(csv_prefix(path, cutoff), parse_dates=['date'], index_col='date')
    return prepare_features(frame, experiment, cutoff=cutoff)


def require_matched_dates(a, b):
    X_a, y_a, timing_a = a
    X_b, y_b, timing_b = b
    if not (y_a.equals(y_b) and timing_a.equals(timing_b) and X_a.equals(X_b[TECH_FEATURES])):
        raise ValueError('Experiments A and B must share dates, labels, label times and technical inputs')


def mature_splits(timing, cutoff, *, n_splits=3, init_train_frac=.5, val_frac=.1, test_frac=.1):
    n = len(timing)
    counts = [int(n * fraction) for fraction in (init_train_frac, val_frac, test_frac)]
    if min(counts) <= 0 or n_splits <= 0:
        raise ValueError('Walk-forward requires positive train, validation, test and fold sizes')
    # Keep the established fold geometry and also enforce actual timestamps.
    candidates = walk_forward_splits(n, *counts, gap=HORIZON)
    result = []
    for tr, va, te in candidates:
        tr = tr[mature_before(timing.iloc[tr], timing.close_utc.iloc[va[0]]).to_numpy()]
        va = va[mature_before(timing.iloc[va], timing.close_utc.iloc[te[0]]).to_numpy()]
        te = te[mature_before(timing.iloc[te], cutoff).to_numpy()]
        if not all(len(ids) for ids in (tr, va, te)):
            raise ValueError('An outer split has no mature samples in one of its partitions')
        result.append((tr, va, te))
        if len(result) == n_splits:
            break
    if not result:
        raise ValueError('Insufficient mature observations for walk-forward evaluation')
    return result


def calibration_splits(timing, n_splits):
    cv = []
    for train, calibration in TimeSeriesSplit(n_splits=n_splits, gap=HORIZON).split(timing):
        mature = mature_before(timing.iloc[train], timing.close_utc.iloc[calibration[0]])
        train = train[mature.to_numpy()]
        if not len(train):
            raise ValueError('A calibration split has no mature training labels')
        cv.append((train, calibration))
    return cv


def fit_model(name, X, y, timing, *, cutoff, calibration_folds=3):
    timing = validate_timing(timing)
    if not X.index.equals(y.index) or not X.index.equals(timing.index):
        raise ValueError('Fit features, labels and timestamps must share dates')
    keep = mature_before(timing, cutoff)
    X, y, timing = X.loc[keep], y.loc[keep], timing.loc[keep]
    if y.nunique() != 2:
        raise ValueError('Fitting requires both classes among mature training labels')
    base = MODEL_FACTORIES[name]()
    if CALIBRATE and name != 'xgb':
        cv = calibration_splits(timing, calibration_folds)
        if any(y.iloc[tr].nunique() != 2 or y.iloc[ca].nunique() != 2 for tr, ca in cv):
            raise ValueError('Chronological calibration requires both classes in each inner partition')
        base = CalibratedClassifierCV(base, method='isotonic', cv=cv, ensemble=True, n_jobs=1)
    return base.fit(X, y)


# --------------------------------------------------------------------------- metrics
def _binary_clf_metrics(y_true, y_pred, y_prob):
    m = {}
    m["accuracy"] = float(accuracy_score(y_true, y_pred))
    m["balanced_accuracy"] = float(balanced_accuracy_score(y_true, y_pred))
    m["roc_auc"] = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else np.nan
    m["log_loss"] = float(log_loss(y_true, np.clip(y_prob, 1e-6, 1 - 1e-6), labels=[0, 1]))
    m["brier"] = float(brier_score_loss(y_true, y_prob))
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    m.update(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))
    m["precision"] = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    m["recall"] = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    m["f1"] = 2 * m["precision"] * m["recall"] / (m["precision"] + m["recall"]) if (m["precision"] + m["recall"]) > 0 else 0.0
    m["macro_f1"] = float(f1_score(y_true, y_pred, average='macro', labels=[0, 1], zero_division=0))
    m["average_precision"] = float(average_precision_score(y_true, y_prob))
    m["mcc"] = float(matthews_corrcoef(y_true, y_pred))
    return m


# --------------------------------------------------------------------------- walk-forward
def run_walk_forward(X, y, timing, *, cutoff=DEVELOPMENT_CUTOFF, n_splits=3, init_train_frac=0.5,
                     val_frac=0.1, test_frac=0.1):
    timing = validate_timing(timing)
    if not X.index.equals(y.index) or not X.index.equals(timing.index):
        raise ValueError('Features, labels and timestamps must share dates')
    valid = mature_before(timing, cutoff)
    X, y, timing = X.loc[valid], y.loc[valid], timing.loc[valid]
    splits = mature_splits(timing, cutoff, n_splits=n_splits, init_train_frac=init_train_frac,
                           val_frac=val_frac, test_frac=test_frac)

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
            start = perf_counter()
            model = fit_model(name, X_tr, y_tr, timing.iloc[tr_idx], cutoff=timing.close_utc.iloc[va_idx[0]])
            fit_seconds = perf_counter() - start

            va_prob = model.predict_proba(X_va)[:, 1]
            va_pred = (va_prob > 0.5).astype(int)
            te_prob = model.predict_proba(X_te)[:, 1]
            te_pred = (te_prob > 0.5).astype(int)
            tr_pred = (model.predict_proba(X_tr)[:, 1] > 0.5).astype(int)

            va_m = _binary_clf_metrics(y_va.values, va_pred, va_prob)
            te_m = _binary_clf_metrics(y_te.values, te_pred, te_prob)

            fold_records[name].append({
                "fold": fold_idx,
                "train_accuracy": float(accuracy_score(y_tr, tr_pred)),
                "fit_seconds": fit_seconds,
                "train_label_end_utc": timing.label_end_utc.iloc[tr_idx[-1]].isoformat(),
                "val_label_end_utc": timing.label_end_utc.iloc[va_idx[-1]].isoformat(),
                "test_label_end_utc": timing.label_end_utc.iloc[te_idx[-1]].isoformat(),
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
    best_name = min(scores, key=lambda name: (-scores[name],
                    np.mean([r['val_log_loss'] for r in fold_records[name]]), MODEL_NAMES.index(name)))
    print(f"[Selection] {SELECTION_METRIC} (validation, mean across folds):")
    for name, s in sorted(scores.items(), key=lambda kv: -kv[1]):
        print(f"    {name}: {s:.4f}  {'<-- BEST' if name == best_name else ''}")
    return best_name, scores


# --------------------------------------------------------------------------- refit on all (deployment artifact only)
def refit_on_all(model_name, X, y, timing, *, cutoff):
    return fit_model(model_name, X, y, timing, cutoff=cutoff, calibration_folds=5)


# --------------------------------------------------------------------------- main
def train_experiment(exp_label, data, out_dir, *, cutoff=DEVELOPMENT_CUTOFF, n_splits=3, refit=True):
    print(f"\n=== Experiment {exp_label} ===")
    X, y, timing = data
    feature_cols = list(X.columns)
    print(f"[load] {len(X)} samples, {len(feature_cols)} features, up-rate={y.mean():.3f}")
    print(f"[load] {X.index.min().date()} -> {X.index.max().date()}")

    splits, fold_records, oos = run_walk_forward(X, y, timing, n_splits=n_splits, cutoff=cutoff)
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

    # Save
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(oos_rows).to_csv(out_dir / "oos_predictions.csv", index=False)
    pd.DataFrame(oos_metrics).to_csv(out_dir / "oos_metrics.csv", index=False)
    pd.DataFrame([{'model': name, **row} for name, records in fold_records.items() for row in records]).to_csv(
        out_dir / "fold_details.csv", index=False)

    if refit:
        final_model = refit_on_all(best_name, X, y, timing, cutoff=cutoff)
        joblib.dump({
            "model": final_model, "features": feature_cols, "best_model": best_name,
            "experiment": exp_label, "horizon": HORIZON, "seed": RANDOM_SEED,
            "selection_metric": SELECTION_METRIC, "selection_scores": sel_scores,
            "n_samples": len(X), "up_rate": float(y.mean()), "cutoff": str(cutoff),
            "last_label_end_utc": timing.label_end_utc.iloc[-1].isoformat(),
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
    ap.add_argument("--features-a", default="outputs/development/features_experiment_A.csv")
    ap.add_argument("--features-b", default="outputs/development/features_experiment_B.csv")
    ap.add_argument("--out-a", default="outputs/development/d1_train_A")
    ap.add_argument("--out-b", default="outputs/development/d1_train_B")
    ap.add_argument("--n-splits", type=int, default=3)
    ap.add_argument("--cutoff", default=DEVELOPMENT_CUTOFF)
    ap.add_argument("--no-refit", action="store_true")
    args = ap.parse_args()

    results = {}
    a = load_features(Path(args.features_a), 'A', cutoff=args.cutoff)
    b = load_features(Path(args.features_b), 'B', cutoff=args.cutoff)
    require_matched_dates(a, b)
    for exp, data, outd in (("A", a, args.out_a), ("B", b, args.out_b)):
        best, scores, metrics, config = train_experiment(exp, data, outd, n_splits=args.n_splits,
                                                        cutoff=args.cutoff, refit=not args.no_refit)
        results[exp] = {"best": best, "scores": scores, "metrics": metrics, "config": config}

    # Side-by-side comparison
    rows = []
    for exp, r in results.items():
        for m in r["metrics"]:
            rows.append({"experiment": exp, **m})
    comp = pd.DataFrame(rows)
    comp.to_csv(Path(args.out_a) / "experiment_comparison.csv", index=False)
    print("\n=== Experiment A vs B (OOS test metrics) ===")
    print(comp[["experiment", "model", "accuracy", "balanced_accuracy", "roc_auc",
                "f1", "log_loss", "brier"]].to_string(index=False))


if __name__ == "__main__":
    main()
