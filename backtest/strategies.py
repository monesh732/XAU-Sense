"""
Strategy helpers — prediction-only vs risk-aware (proposal Section 10.2-10.3).

Both strategies share identical predictions, prices, dates, costs, capital and
overlap assumptions; only risk-state gating / exposure multipliers differ.
"""
from __future__ import annotations

import copy

from backtest.engine import run_backtest, run_strategy_comparison


def prediction_only_config(decision_config):
    """Return a decision config with risk gating disabled (all exposure x1.0)."""
    cfg = copy.deepcopy(decision_config)
    cfg.risk_config.exposure_multipliers = {"LOW": 1.0, "MEDIUM": 1.0, "HIGH": 1.0}
    return cfg
