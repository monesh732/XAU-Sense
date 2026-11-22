#!/usr/bin/env python
"""
CLI: run prediction-only vs risk-aware backtest on walk-forward OOS predictions.

Usage:
  python backtest/run_backtest.py \
    --features out/features_experiment_A.csv \
    --predictions out/d1_train_A/oos_predictions.csv \
    --out out/backtest \
    --initial-capital 10000 --confidence 0.55

The predictions file must have columns: date, model, y_true, y_pred, y_prob
(p_up = y_prob). We aggregate across models or pick a single model.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backtest.cost_model import CostModel
from backtest.engine import BacktestConfig, run_strategy_comparison
from decision.decision_engine import DecisionConfig
from risk.risk_engine import RiskConfig, RiskEngine, fit_risk_thresholds


def load_model_predictions(pred_path: str, model_name: str | None = None) -> pd.DataFrame:
    df = pd.read_csv(pred_path, parse_dates=["date"])
    df["date"] = pd.to_datetime(df["date"])
    if model_name:
        df = df[df["model"] == model_name].copy()
    df = df.sort_values("date").drop_duplicates("date", keep="last")
    df = df.set_index("date")
    return df[["y_true", "y_prob"]].rename(columns={"y_prob": "p_up"})


def main():
    ap = argparse.ArgumentParser(description="Run prediction-only vs risk-aware backtest")
    ap.add_argument("--features", required=True, help="features CSV (must have open, close, vol_20)")
    ap.add_argument("--predictions", required=True, help="OOS predictions CSV (date, y_prob)")
    ap.add_argument("--out", default="out/backtest", help="output directory")
    ap.add_argument("--initial-capital", type=float, default=10000.0)
    ap.add_argument("--confidence", type=float, default=0.55)
    ap.add_argument("--cost-scenario", default="base", choices=["low", "base", "high", "extreme"])
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    features = pd.read_csv(args.features, parse_dates=["date"], index_col="date")
    preds = load_model_predictions(args.predictions)

    # Align features and predictions on common dates
    df = features.join(preds[["p_up", "y_true"]], how="inner")
    df = df.dropna(subset=["p_up", "close", "vol_20"])
    # require a valid execution price for entry (bt_entry_open_t1) where present
    if "bt_entry_open_t1" in df.columns:
        df = df[df["bt_entry_open_t1"].notna()]
    print(f"[backtest] aligned {len(df)} days, "
          f"{df.index.min().date()} -> {df.index.max().date()}")

    # Frozen risk thresholds: fit on the EARLIEST 60% (train-like), freeze for the rest.
    # For a true walk-forward this is done per-fold; here we demonstrate on the full OOS set.
    cut = int(len(df) * 0.6)
    train_vol = df["vol_20"].iloc[:cut]
    lo, hi = fit_risk_thresholds(train_vol)
    print(f"[risk] frozen thresholds lo={lo:.5f} hi={hi:.5f} (fit on first {cut} days)")

    risk_engine = RiskEngine(RiskConfig(), lo_threshold=lo, hi_threshold=hi)
    decision_config = DecisionConfig(confidence_threshold=args.confidence,
                                     execution_authorized=False)
    config = BacktestConfig(initial_capital=args.initial_capital,
                            cost_scenario=args.cost_scenario)
    from backtest.cost_model import COST_SCENARIOS
    cost_model = COST_SCENARIOS[args.cost_scenario]

    result = run_strategy_comparison(df, risk_engine, decision_config, config, cost_model)

    # Save outputs
    for name, res in (("prediction_only", result["prediction_only"]),
                      ("risk_aware", result["risk_aware"])):
        pd.DataFrame([t.__dict__ for t in res["trades"]]).to_csv(
            out / f"trades_{name}.csv", index=False)
        res["equity_curve"].to_csv(out / f"equity_{name}.csv", header=True)
        res["daily_records"].to_csv(out / f"daily_{name}.csv", index=False)

    # Comparison summary
    comp_rows = []
    for name, res in (("prediction_only", result["prediction_only"]),
                      ("risk_aware", result["risk_aware"])):
        m = res["metrics"]
        comp_rows.append({
            "strategy": name,
            **{k: m.get(k) for k in [
                "cumulative_return", "annualized_return", "sharpe_ratio", "sortino_ratio",
                "max_drawdown", "realized_volatility", "net_return", "n_trades",
                "n_buy", "n_sell", "win_rate", "profit_factor", "avg_trade_return",
                "total_transaction_costs", "signals_rejected_by_risk",
                "n_hold_signals",
            ]},
        })
    comp = pd.DataFrame(comp_rows)
    comp.to_csv(out / "strategy_comparison.csv", index=False)

    fold_metrics = pd.DataFrame([comp.iloc[0], comp.iloc[1]])
    fold_metrics.to_csv(out / "fold_metrics.csv", index=False)

    risk_state_analysis = pd.DataFrame([
        {"strategy": "risk_aware",
         **result["risk_aware"]["metrics"].get("risk_state_distribution", {})},
    ])
    risk_state_analysis.to_csv(out / "risk_state_analysis.csv", index=False)

    cost_analysis = pd.DataFrame([
        {"scenario": args.cost_scenario, "total_costs": comp.iloc[0].get("total_transaction_costs", 0)}
    ])
    cost_analysis.to_csv(out / "transaction_cost_analysis.csv", index=False)

    summary = {
        "strategy_comparison": comp.to_dict(orient="records"),
        "risk_thresholds": {"lo": lo, "hi": hi},
        "config": {
            "initial_capital": args.initial_capital,
            "confidence_threshold": args.confidence,
            "cost_scenario": args.cost_scenario,
            "n_days": int(len(df)),
        },
    }
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print("\n=== Strategy comparison ===")
    print(comp.to_string(index=False))
    print(f"\n[Saved] outputs to {out}/")


if __name__ == "__main__":
    main()
