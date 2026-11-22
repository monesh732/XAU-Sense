"""
Model Factory — Leakage-safe model definitions for D1 Experiment A.
===================================================================
All preprocessing (scaling, imputation) lives INSIDE pipelines so it is
fitted on the training fold only. No data leakage across folds.

Models implemented:
- Logistic Regression (L2 regularization, balanced class weights, StandardScaler)
- Random Forest Classifier (500 estimators, max depth 10, balanced class weights)
- XGBoost Classifier (500 estimators, max depth 4, learning rate 0.03, histogram tree method)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


# --------------------------------------------------------------------------- Constants
# These match preprocess.TECH_FEATURES exactly
TECH_FEATURES: list[str] = [
    "ret_log_1", "ret_pct_1",
    "ret_log_lag1", "ret_log_lag2", "ret_log_lag3", "ret_log_lag4", "ret_log_lag5",
    "mom_3", "mom_5", "mom_10", "mom_20",
    "close_sma5_ratio", "close_sma10_ratio", "close_sma20_ratio", "close_sma50_ratio",
    "sma5_sma20_ratio", "sma20_sma50_ratio",
    "rsi_14", "macd", "macd_signal", "macd_hist",
    "atr_14_pct",
    "vol_5", "vol_10", "vol_20",
    "range_pct", "body_pct", "upper_wick_pct", "lower_wick_pct",
    "tickvol_z20", "dow",
]

# Columns that MUST NEVER be used as features (leakage / target helpers)
FORBIDDEN_COLUMNS: set[str] = {
    "y",                          # target
    "bt_entry_open_t1",           # backtest helper (uses future open)
    "bt_exit_close_t3",           # backtest helper (uses future close)
    "bt_fwd_ret_t1_t3",           # backtest helper (uses future return)
    "close",                      # raw price level (non-stationary)
    "close_utc",                  # timestamp
}


# --------------------------------------------------------------------------- Model Configs
@dataclass(frozen=True)
class ModelConfig:
    """Configuration wrapper for a single machine learning model pipeline.

    Attributes:
        name: Short identifier string for the model (e.g., 'logreg', 'rf', 'xgb').
        pipeline: Scikit-learn Pipeline instance encapsulating imputation, scaling, and estimator.
        param_grid: Optional hyperparameter tuning grid for search cross-validation.
        requires_scaling: Boolean flag indicating if standard scaling was applied.
    """
    name: str
    pipeline: Any
    param_grid: dict | None = None
    requires_scaling: bool = False


def _logreg_pipeline() -> Any:
    """Build a leakage-safe Logistic Regression pipeline with median imputation and standard scaling.

    Returns:
        make_pipeline: Scikit-learn Pipeline containing SimpleImputer, StandardScaler, and LogisticRegression.
    """
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(
            max_iter=2000,
            C=0.1,
            class_weight="balanced",
            random_state=42,
            solver="lbfgs",
            n_jobs=-1,
        ),
    )


def _rf_pipeline() -> Any:
    """Build a leakage-safe Random Forest pipeline with median imputation.

    Returns:
        make_pipeline: Scikit-learn Pipeline containing SimpleImputer and RandomForestClassifier.
    """
    return make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(
            n_estimators=500,
            max_depth=10,
            min_samples_leaf=10,
            min_samples_split=20,
            max_features="sqrt",
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
    )


def _xgb_pipeline() -> Any:
    """Build a leakage-safe XGBoost pipeline with median imputation.

    Returns:
        make_pipeline: Scikit-learn Pipeline containing SimpleImputer and XGBClassifier.
    """
    return make_pipeline(
        SimpleImputer(strategy="median"),
        XGBClassifier(
            n_estimators=500,
            max_depth=4,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=5,
            reg_lambda=1.0,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
            tree_method="hist",
        ),
    )


# --------------------------------------------------------------------------- Registry
MODEL_REGISTRY: dict[str, ModelConfig] = {
    "logreg": ModelConfig(
        name="logreg",
        pipeline=_logreg_pipeline(),
        requires_scaling=True,
    ),
    "rf": ModelConfig(
        name="rf",
        pipeline=_rf_pipeline(),
        requires_scaling=False,
    ),
    "xgb": ModelConfig(
        name="xgb",
        pipeline=_xgb_pipeline(),
        requires_scaling=False,
    ),
}


def get_model(name: str) -> ModelConfig:
    """Retrieve model configuration by registry key name.

    Args:
        name: Name of the model ('logreg', 'rf', or 'xgb').

    Returns:
        ModelConfig: Corresponding model configuration dataclass.

    Raises:
        ValueError: If model name is not found in the registry.
    """
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {name}. Available: {list(MODEL_REGISTRY.keys())}")
    return MODEL_REGISTRY[name]


def get_all_models() -> list[ModelConfig]:
    """Retrieve all configured model configurations.

    Returns:
        list[ModelConfig]: List of all registered ModelConfig instances.
    """
    return list(MODEL_REGISTRY.values())


def validate_features(df: pd.DataFrame) -> list[str]:
    """Validate and return feature column names for model training/inference.

    Verifies that all required technical features are present and none of the
    forbidden leakage columns are included.

    Args:
        df: DataFrame containing input features.

    Returns:
        list[str]: Verified technical feature names in deterministic order.

    Raises:
        ValueError: If any required technical features are missing from df.
    """
    cols = set(df.columns)
    missing = set(TECH_FEATURES) - cols
    if missing:
        raise ValueError(f"Missing required features: {missing}")

    # Return in consistent order - these are the only columns we use as features
    return TECH_FEATURES
