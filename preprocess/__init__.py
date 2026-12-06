"""Preprocessing package — re-exports from preprocess.preprocess module.

This __init__.py allows both import styles:
    from preprocess import TECH_FEATURES, build_features, ...
    from preprocess.preprocess import load_h1, h1_to_d1, ...

without namespace conflicts between the preprocess/ directory and
preprocess/preprocess.py module.
"""
from .preprocess import (  # noqa: F401
    load_h1,
    h1_to_d1,
    missing_report,
    load_external_csv,
    load_external_directory,
    add_external,
    build_experiments,
    build_labels,
    build_features,
    model_ready,
    leakage_checks,
    walk_forward_splits,
    fit_risk_thresholds,
    assign_risk_state,
    make_model,
    TECH_FEATURES,
    EXT_FEATURES,
    BACKTEST_COLS,
    HORIZON,
    EXT_AVAILABILITY_HOURS,
)
