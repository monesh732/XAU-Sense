"""
Experimental Streamlit dashboard — AI Gold Trading FYP.

Reads ACTUAL research/backtest outputs only. No simulated market prices are
invented; missing files are shown as unavailable rather than fabricated.
Run:
    python -m streamlit run dashboard/app.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"
EXT = ROOT / "ext"
FROZEN = ROOT / "artifacts" / "frozen" / "v1"

# Demo scope: "phase_1" = weeks 1-16 only (Gates 0-2b). Set to "full" for the
# final review once risk, backtest and MT5 are approved to show.
DEMO_SCOPE = "phase_1"

st.set_page_config(page_title="Dexter Assistant — AI Gold Trading FYP",
                   page_icon=":chart_with_upwards_trend:",
                   layout="wide")


# --------------------------------------------------------------------------- helpers
def _read_csv(path: Path) -> pd.DataFrame | None:
    try:
        if path.exists():
            return pd.read_csv(path, parse_dates=["date"], index_col="date")
    except Exception as e:
        st.warning(f"Could not read {path.name}: {e}")
    return None


def _read_csv_any(path: Path) -> pd.DataFrame | None:
    try:
        if path.exists():
            return pd.read_csv(path)
    except Exception as e:
        st.warning(f"Could not read {path.name}: {e}")
    return None


def _load_json(path: Path) -> dict | None:
    try:
        if path.exists():
            return json.loads(path.read_text())
    except Exception as e:
        st.warning(f"Could not read {path.name}: {e}")
    return None


def _kpi(label, value, delta=None, help_text=None):
    st.metric(label, value, delta=delta, help=help_text)


# =================================================================== Page: Overview
def page_overview():
    st.title("Overview — XAUUSD D1 Decision-Support")
    st.caption("AI-Based Gold Trading Decision-Support System · Daily (D1) · 3-day-ahead direction · MT5 demo")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        _kpi("Instrument", "XAUUSD")
        _kpi("Timeframe", "Daily (D1)")
    with col2:
        _kpi("Horizon", "3 trading sessions")
        _kpi("Target", "Close(t+3) > Close(t)")
    with col3:
        man = _load_json(FROZEN / "manifest.json")
        if man:
            _kpi("Selected model", man.get("best_model", "—").upper())
            _kpi("Feature experiment", man.get("feature_experiment", "—"))
        else:
            _kpi("Selected model", "—")
            _kpi("Feature experiment", "—")
    with col4:
        _kpi("Phase", "Phase 1 — Data + Baselines")
        _kpi("Gate reached", "Gate 2b — Feature experiment")

    st.divider()
    st.subheader("Latest completed candle & decision")
    feat_a = _read_csv(OUT / "features_experiment_A.csv")
    if feat_a is not None and len(feat_a):
        last = feat_a.iloc[-1]
        last_date = feat_a.index[-1]
        c1, c2, c3, c5 = st.columns(4)
        with c1:
            _kpi("Last completed candle", str(last_date.date()))
            _kpi("Close", f"{float(last['close']):.2f}" if "close" in last else "—")
        with c2:
            _kpi("Realised vol (20d)", f"{float(last['vol_20']):.5f}" if "vol_20" in last else "—")
            _kpi("Data source", "MT5 H1 export")
        with c3:
            st.info("Frozen inference not re-run in this view; "
                    "use the Inference page (or CLI `predict`) for a live decision.")
        with c5:
            st.write("")
            st.write("")

    st.divider()
    st.subheader("Model performance snapshot (OOS walk-forward, test folds)")
    comp_rows = []
    for exp, f in (("A", OUT / "d1_train_A" / "oos_metrics.csv"),
                   ("B", OUT / "d1_train_B" / "oos_metrics.csv")):
        m = _read_csv_any(f)
        if m is not None:
            m = m.copy(); m["experiment"] = exp
            comp_rows.append(m)
    if comp_rows:
        comp = pd.concat(comp_rows, ignore_index=True)
        show = comp[["experiment", "model", "accuracy", "balanced_accuracy",
                     "roc_auc", "f1", "n_samples"]].copy()
        show.columns = ["Experiment", "Model", "Accuracy", "Balanced Acc.",
                        "ROC-AUC", "F1", "Samples"]
        st.dataframe(show.round(4), use_container_width=True, hide_index=True)
        st.caption("All models hover near the majority baseline (~60% up-rate). "
                   "Balanced accuracy ≈ 50% and ROC-AUC ≈ 0.50-0.54: no reliable "
                   "directional edge. Honest negative result — see Research page.")
    else:
        st.info("Run training first: `python -m models.train_experiments`")


# =================================================================== Page: Market analysis
def page_market():
    st.title("Market Analysis — XAUUSD")
    feat_a = _read_csv(OUT / "features_experiment_A.csv")
    if feat_a is None or feat_a.empty:
        st.info("No feature data available.")
        return

    df = feat_a.reset_index()
    if "close" not in df.columns:
        st.info("Price column not available in features.")
        return

    st.subheader("XAUUSD price history (D1 close)")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["date"], y=df["close"], mode="lines",
                             name="Close", line=dict(color="#f39c12")))
    fig.update_layout(height=420, margin=dict(l=10, r=10, t=30, b=10),
                      xaxis_title="Date", yaxis_title="Close (USD/oz)",
                      template="plotly_dark")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Realised volatility (vol_20) — technical feature")
    if "vol_20" in df.columns:
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=df["date"], y=df["vol_20"], mode="lines",
                                  name="vol_20", line=dict(color="#e74c3c")))
        fig2.update_layout(height=300, margin=dict(l=10, r=10, t=30, b=10),
                           xaxis_title="Date", yaxis_title="20-day rolling vol",
                           template="plotly_dark")
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("External indicators availability")
    cols = [c for c in ["dxy", "vix", "spx", "silver", "us10y"] if c in df.columns]
    if cols:
        st.write(f"Available external series in Experiment B features: {', '.join(cols)}")
        st.caption("US10Y (FRED DGS10) collected and merged via availability-aware as-of join.")
    else:
        st.info("Run Experiment B preprocessing to include external indicators.")

    st.divider()
    st.subheader("Latest data snapshot")
    last = feat_a.iloc[-1]
    c1, c2, c3 = st.columns(3)
    with c1:
        _kpi("Last date", str(feat_a.index[-1].date()))
    with c2:
        _kpi("Close", f"{float(last['close']):.2f}" if "close" in last else "—")
    with c3:
        _kpi("vol_20", f"{float(last['vol_20']):.5f}" if "vol_20" in last else "—")


# =================================================================== Page: Model comparison
def page_models():
    st.title("Prediction Model Comparison")
    st.caption("Out-of-sample walk-forward results (test folds). Lower is better for loss; "
               "higher is better for accuracy/AUC/F1.")

    comp_rows = []
    for exp, f in (("A", OUT / "d1_train_A" / "oos_metrics.csv"),
                   ("B", OUT / "d1_train_B" / "oos_metrics.csv")):
        m = _read_csv_any(f)
        if m is not None:
            m = m.copy(); m["experiment"] = exp
            comp_rows.append(m)
    if not comp_rows:
        st.info("No model metrics found. Run `python -m models.train_experiments`.")
        return
    comp = pd.concat(comp_rows, ignore_index=True)

    st.subheader("Metrics by model and experiment")
    show = comp[["experiment", "model", "accuracy", "balanced_accuracy", "roc_auc",
                 "f1", "precision", "recall", "log_loss", "brier", "n_samples"]].copy()
    show.columns = ["Experiment", "Model", "Accuracy", "Balanced Acc.", "ROC-AUC",
                    "F1", "Precision", "Recall", "Log Loss", "Brier", "Samples"]
    st.dataframe(show.round(4), use_container_width=True, hide_index=True)

    st.subheader("Accuracy vs majority baseline")
    baseline = comp["n_samples"] and comp["accuracy"].mean()
    fig = go.Figure()
    for exp in ("A", "B"):
        sub = comp[comp["experiment"] == exp]
        fig.add_trace(go.Bar(x=sub["model"], y=sub["accuracy"], name=f"Exp {exp}"))
    fig.add_hline(y=0.60, line_dash="dash", annotation_text="Majority baseline ~60%",
                  annotation_position="top right")
    fig.update_layout(height=380, template="plotly_dark",
                      yaxis_title="Accuracy", xaxis_title="Model",
                      barmode="group")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("ROC-AUC comparison")
    fig2 = go.Figure()
    for exp in ("A", "B"):
        sub = comp[comp["experiment"] == exp]
        fig2.add_trace(go.Bar(x=sub["model"], y=sub["roc_auc"], name=f"Exp {exp}"))
    fig2.add_hline(y=0.5, line_dash="dash", annotation_text="No-skill (0.5)",
                   annotation_position="top right")
    fig2.update_layout(height=380, template="plotly_dark",
                       yaxis_title="ROC-AUC", xaxis_title="Model", barmode="group")
    st.plotly_chart(fig2, use_container_width=True)

    st.divider()
    st.subheader("Fold-level detail (Experiment A)")
    folds = _read_csv_any(OUT / "d1_train_A" / "fold_details.csv")
    if folds is not None:
        st.dataframe(folds.round(4), use_container_width=True, hide_index=True)
    st.caption("Finding: no model beats the majority baseline meaningfully. External "
               "indicators (Exp B) do not add consistent value. See Research page.")


# =================================================================== Page: Risk analysis
def page_risk():
    st.title("Risk Analysis")
    st.caption("20-day realised volatility, frozen 33rd/67th percentile thresholds, "
               "LOW / MEDIUM / HIGH risk states.")

    man = _load_json(FROZEN / "manifest.json")
    feat_a = _read_csv(OUT / "features_experiment_A.csv")
    if feat_a is None or feat_a.empty:
        st.info("No feature data available.")
        return

    df = feat_a.reset_index()
    if "vol_20" not in df.columns:
        st.info("vol_20 not available.")
        return

    col1, col2, col3 = st.columns(3)
    if man:
        rc = man.get("risk_config", {})
        with col1:
            _kpi("Lower threshold (33rd pct)", f"{rc.get('threshold_lo', 0):.5f}")
        with col2:
            _kpi("Upper threshold (67th pct)", f"{rc.get('threshold_hi', 0):.5f}")
        with col3:
            _kpi("Current vol_20", f"{float(df['vol_20'].iloc[-1]):.5f}")

    st.subheader("Rolling 20-day realised volatility vs frozen thresholds")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["date"], y=df["vol_20"], mode="lines",
                             name="vol_20", line=dict(color="#f39c12")))
    if man:
        lo = rc.get("threshold_lo"); hi = rc.get("threshold_hi")
        fig.add_hline(y=lo, line_dash="dot", annotation_text=f"LOW/MED ({lo:.4f})",
                      annotation_position="bottom right")
        fig.add_hline(y=hi, line_dash="dot", annotation_text=f"MED/HIGH ({hi:.4f})",
                      annotation_position="top right")
    fig.update_layout(height=400, template="plotly_dark",
                      yaxis_title="vol_20", xaxis_title="Date")
    st.plotly_chart(fig, use_container_width=True)

    # risk-state distribution
    st.subheader("Historical risk-state distribution")
    lo = rc.get("threshold_lo", 0.007) if man else 0.007
    hi = rc.get("threshold_hi", 0.010) if man else 0.010
    vols = df["vol_20"].dropna()
    states = pd.cut(vols, [-np.inf, lo, hi, np.inf], labels=["LOW", "MEDIUM", "HIGH"])
    dist = states.value_counts().reindex(["LOW", "MEDIUM", "HIGH"]).fillna(0)
    fig3 = go.Figure(go.Bar(x=dist.index, y=dist.values,
                            marker_color=["#2ecc71", "#f1c40f", "#e74c3c"]))
    fig3.update_layout(height=320, template="plotly_dark",
                       yaxis_title="Days", xaxis_title="Risk state")
    st.plotly_chart(fig3, use_container_width=True)

    st.divider()
    st.subheader("Exposure policy (frozen)")
    pol = [("LOW", "Full permitted exposure (1.0x)"),
           ("MEDIUM", "Reduced exposure (0.5x)"),
           ("HIGH", "No new exposure (0.0x) — HOLD")]
    for s, d in pol:
        st.write(f"**{s}**: {d}")
    st.caption("Thresholds fitted on training+validation data only and frozen before "
               "test/deployment evaluation. Never refit on live data.")


# =================================================================== Page: Backtesting
def page_backtest():
    st.title("Strategy Backtesting")
    st.caption("Prediction-only vs risk-aware, identical execution (entry t+1 open, "
               "exit t+3 close), spread + slippage applied.")

    comp = _read_csv_any(OUT / "backtest" / "strategy_comparison.csv")
    if comp is None:
        st.info("No backtest results. Run `python backtest/run_backtest.py`.")
        return

    st.subheader("Strategy comparison")
    st.dataframe(comp.round(4), use_container_width=True, hide_index=True)

    # equity curves
    eq_po = _read_csv(OUT / "backtest" / "equity_prediction_only.csv")
    eq_ra = _read_csv(OUT / "backtest" / "equity_risk_aware.csv")
    if eq_po is not None and eq_ra is not None:
        st.subheader("Equity curves")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=eq_po.index, y=eq_po.values, name="Prediction-only",
                                 line=dict(color="#3498db")))
        fig.add_trace(go.Scatter(x=eq_ra.index, y=eq_ra.values, name="Risk-aware",
                                 line=dict(color="#e74c3c")))
        fig.update_layout(height=420, template="plotly_dark",
                          yaxis_title="Equity (USD)", xaxis_title="Date")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Trade logs")
    trades_po = _read_csv_any(OUT / "backtest" / "trades_prediction_only.csv")
    trades_ra = _read_csv_any(OUT / "backtest" / "trades_risk_aware.csv")
    if trades_ra is not None:
        st.write("Risk-aware trades (sample):")
        st.dataframe(trades_ra.head(20).round(4), use_container_width=True, hide_index=True)
    st.caption("Both strategies use identical predictions, prices, dates, costs and "
               "capital; only risk-state gating differs (isolates the risk layer).")


# =================================================================== Page: Explainability
def page_xai():
    st.title("Explainable AI (SHAP)")
    st.caption("Global feature importance for the selected model. Feature importance "
               "does not establish causation; a model probability is not a guaranteed outcome.")

    imp = _read_csv_any(OUT / "d1_train_A" / "feature_importance.csv")
    if imp is None:
        st.info("No feature importance file. Train a tree model or run training.")
        return

    st.subheader("Global feature importance (selected model, Experiment A)")
    top = imp.head(15).iloc[::-1]
    fig = go.Figure(go.Bar(x=top.iloc[:, 1] if len(top.columns) > 1 else top["importance"],
                           y=top.iloc[:, 0] if len(top.columns) > 1 else top["feature"],
                           orientation="h"))
    fig.update_layout(height=500, template="plotly_dark",
                      xaxis_title="Importance", yaxis_title="Feature",
                      title="Top 15 features")
    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(imp.round(6), use_container_width=True, hide_index=True)
    st.caption("SHAP values / coefficients computed on training-reference background data. "
               "Not recomputed on test data (avoids iterative redesign bias).")


# =================================================================== Page: MT5 integration
def page_mt5():
    st.title("MT5 Integration")
    st.caption("MetaTrader 5 demo-account bridge and Expert Advisor status.")

    st.info("MT5 terminal not detected in this environment. Integration code is "
            "implemented (mt5/bridge.py, mt5/GoldRiskAwareEA.mq5) but live demo "
            "testing requires MT5 installation and a demo account — see MT5 page.")
    st.subheader("Safeguards (implemented)")
    for s in ["Dry-run mode enabled by default",
              "Demo-only account validation",
              "Manual opt-in before automatic demo execution",
              "Kill switch",
              "Max position / aggregate exposure caps",
              "Risk-budget validation",
              "Stale-signal & duplicate-order rejection",
              "No real-account trading possible"]:
        st.write(f"• {s}")
    st.subheader("Pending (requires human intervention)")
    st.write("• Install MetaTrader 5 terminal and log into a demo account")
    st.write("• Verify XAUUSD symbol naming and contract specs with your broker")
    st.write("• Run `python run_project.py mt5-check` to confirm environment")
    st.write("• Compile GoldRiskAwareEA.mq5 in MetaEditor")


# =================================================================== Page: Research & limitations
def page_research():
    st.title("Research & Limitations")
    st.subheader("Approved FYP objectives")
    st.write("- Three-session (t+3) XAUUSD direction prediction from D1 candles")
    st.write("- Experiment A (technical) vs Experiment B (technical + DXY/VIX/US10Y/SPX/Silver)")
    st.write("- Logistic Regression, Random Forest, XGBoost")
    st.write("- Purged expanding-window walk-forward evaluation")
    st.write("- Risk-aware decision layer (LOW/MEDIUM/HIGH volatility)")

    st.subheader("Experimental conclusions")
    st.write("• No model meaningfully beats the majority baseline (~60% up-rate).")
    st.write("• Balanced accuracy ≈ 50%, ROC-AUC ≈ 0.50-0.54: no reliable edge.")
    st.write("• External indicators (Exp B) add no consistent predictive value.")
    st.write("• Risk layer reduces exposure/drawdown but does not create an edge.")
    st.write("• Fresh holdout (2026 data, untouched by training): same null result.")

    st.subheader("Limitations")
    st.write("• Results are retrospective; past performance does not predict future returns.")
    st.write("• Classification accuracy ≠ trading profitability; bull-market long bias can "
             "produce positive returns without predictive skill.")
    st.write("• US10Y from FRED has same-day-availability limitations; conservative 48h lag used.")
    st.write("• MT5 demo integration not live-tested (terminal not installed in this env).")
    st.write("• System suitable for research/demonstration, not live trading.")

    st.subheader("Project gate status")
    man = _load_json(FROZEN / "manifest.json")
    gates = [("Gate 1 — Data", "VERIFIED"),
             ("Gate 2 — Models + Feature experiment", "VERIFIED")]
    for g, s in gates:
        st.write(f"• {g}: **{s}**")

    st.divider()
    st.caption("Academic/research disclaimer: This is a decision-support research prototype. "
               "It does not constitute financial advice or a guarantee of profitability.")


# =================================================================== main
PAGES = {
    "Overview": page_overview,
    "Market analysis": page_market,
    "Model comparison": page_models,
    "Explainable AI": page_xai,
}

if DEMO_SCOPE != "phase_1":
    PAGES["Risk analysis"] = page_risk
    PAGES["Backtesting"] = page_backtest
    PAGES["MT5 integration"] = page_mt5
    PAGES["Research & limitations"] = page_research


def main():
    st.sidebar.title("Dexter Assistant")
    st.sidebar.caption("AI Gold Trading FYP — research dashboard")
    selection = st.sidebar.radio("Navigate", list(PAGES.keys()), index=0)
    st.sidebar.divider()
    st.sidebar.caption("All charts render actual recorded outputs. "
                       "No prices are simulated or fabricated.")
    PAGES[selection]()


if __name__ == "__main__":
    main()
