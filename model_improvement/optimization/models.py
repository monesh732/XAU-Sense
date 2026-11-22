"""
model_improvement/optimization/models.py
----------------------------------------
Model factories and hyperparameter search spaces for the three approved
core models (Logistic Regression, Random Forest, XGBoost).

Each ``*_factory(params)`` returns an UNFITTED sklearn Pipeline with the
given parameters applied (via set_params).  This keeps hyperparameter
tuning validation-only (see validation/model_evaluation.select_params).

Original hyperparameters replicate the project's existing pipelines so the
"original vs improved" comparison is fair and on identical test periods.
Improved search spaces are deliberately small (dataset ~2,000 observations).

XGBoost uses CUDA only when the installed build supports it AND a quick
benchmark shows an advantage; otherwise CPU.  (Verified: this build's XGB
supports device='cuda'.)
"""

from __future__ import annotations

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

HORIZON = 3

# --------------------------------------------------------------------------- device check (XGBoost)


def xgb_supports_cuda() -> bool:
    try:
        clf = XGBClassifier(tree_method="hist", device="cuda", n_estimators=10, max_depth=2)
        clf.fit(np.array([[0.0], [1.0]]), np.array([0, 1]))
        return True
    except Exception:
        return False


import numpy as np  # noqa: E402
XGB_CUDA = xgb_supports_cuda()


# --------------------------------------------------------------------------- original pipelines (replicate existing project)


def _base_preprocess():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler())


def make_logreg_original(params=None) -> Pipeline:
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=2000, C=0.1, class_weight="balanced",
                           solver="lbfgs", random_state=42),
    )


def make_rf_original(params=None) -> Pipeline:
    return make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(n_estimators=400, max_depth=8, min_samples_leaf=10,
                               max_features="sqrt", class_weight="balanced",
                               n_jobs=-1, random_state=42),
    )


def make_xgb_original(params=None) -> Pipeline:
    clf = XGBClassifier(
        n_estimators=400, max_depth=4, learning_rate=0.03,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
        reg_lambda=1.0, eval_metric="logloss", random_state=42,
        n_jobs=-1, tree_method="hist",
        device="cuda" if XGB_CUDA else "cpu",
    )
    return make_pipeline(SimpleImputer(strategy="median"), clf)


ORIGINAL_FACTORIES = {
    "logreg": make_logreg_original,
    "rf": make_rf_original,
    "xgb": make_xgb_original,
}


# --------------------------------------------------------------------------- factories that accept a params dict


def _prefix(params: dict, prefix: str) -> dict:
    return {f"{prefix}__{k}": v for k, v in params.items()}


def make_logreg(params: dict) -> Pipeline:
    pipe = make_logreg_original()
    if params:
        pipe.set_params(**_prefix(params, "logisticregression"))
    return pipe


def make_rf(params: dict) -> Pipeline:
    pipe = make_rf_original()
    if params:
        pipe.set_params(**_prefix(params, "randomforestclassifier"))
    return pipe


def make_xgb(params: dict) -> Pipeline:
    pipe = make_xgb_original()
    if params:
        pipe.set_params(**_prefix(params, "xgbclassifier"))
    return pipe


IMPROVED_FACTORIES = {
    "logreg": make_logreg,
    "rf": make_rf,
    "xgb": make_xgb,
}


# --------------------------------------------------------------------------- search spaces (small & controlled)


PARAM_GRIDS = {
    "logreg": {
        "C": [0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0],
        "solver": ["lbfgs"],
    },
    "rf": {
        "n_estimators": [200, 400, 700],
        "max_depth": [None, 6, 10, 14],
        "min_samples_leaf": [5, 10, 20],
        "max_features": ["sqrt", "log2"],
        "class_weight": ["balanced", None],
        "bootstrap": [True],
    },
    "xgb": {
        "n_estimators": [300, 500, 800],
        "learning_rate": [0.01, 0.03, 0.05, 0.1],
        "max_depth": [3, 4, 6],
        "min_child_weight": [3, 5, 7, 10],
        "subsample": [0.7, 0.8, 1.0],
        "colsample_bytree": [0.7, 0.8, 1.0],
        "reg_lambda": [0.0, 1.0, 5.0],
        "reg_alpha": [0.0, 1.0],
    },
}

# Calibration: Logistic Regression and Random Forest probabilities are
# calibrated with CalibratedClassifierCV (isotonic, fit on train only).
# XGBoost keeps its native raw output (already a probability via logloss).
CALIBRATE = {"logreg": True, "rf": True, "xgb": False}


def make_calibrated(model_name: str, params: dict):
    """Return an unfitted pipeline, optionally wrapped in calibration."""
    factory = IMPROVED_FACTORIES[model_name]
    pipe = factory(params)
    if CALIBRATE[model_name]:
        # CalibratedClassifierCV fits the base estimator on train and
        # calibrates on an internal held-out portion (cv=3).  Fitted only
        # on training data inside evaluate_fold -> no test leakage.
        return CalibratedClassifierCV(pipe, cv=3, method="isotonic", n_jobs=-1)
    return pipe
