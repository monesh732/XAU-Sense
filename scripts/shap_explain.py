#!/usr/bin/env python
"""
SHAP explainability — AI Gold Trading FYP (proposal Section 7.6 / Phase 13).

Generates SHAP explanations for the selected frozen model (Random Forest,
Experiment A) using historical background data only. Does NOT modify the
frozen model and does NOT tune decisions based on test outcomes.

Outputs (under out/shap/):
  shap_global_importance.csv      mean |SHAP| per feature (global importance)
  shap_summary_beeswarm.png       SHAP summary beeswarm plot
  shap_mean_abs_bar.png           mean absolute SHAP bar chart
  shap_windfall_*.png             individual prediction waterfall plots
  shap_tech_vs_ext.csv            technical vs external contribution split
  logreg_coefficients.csv         LR coefficients (where applicable)
  shap_report.md                  human-readable explanation
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OUT = ROOT / "out" / "shap"
OUT.mkdir(parents=True, exist_ok=True)

# Use the Experiment A frozen model and features
ARTIFACT = ROOT / "artifacts" / "frozen" / "v1"
FEATURES_CSV = ROOT / "out" / "features_experiment_A.csv"
OOS_CSV = ROOT / "out" / "d1_train_A" / "oos_predictions.csv"

BACKGROUND_SIZE = 200   # historical background rows (training data only)
EXPLAIN_SIZE = 20       # individual explanations (from OOS test set)


def load_background() -> tuple[pd.DataFrame, list[str]]:
    """Load historical feature data for background + explanation.

    Uses training-period data only (before the OOS test window) to avoid
    any appearance of test-data leakage into explanations.
    """
    df = pd.read_csv(FEATURES_CSV, parse_dates=["date"], index_col="date")
    df.index = pd.to_datetime(df.index)
    drop_cols = [c for c in df.columns if c.startswith("bt_")] + ["close", "close_utc"]
    feature_cols = [c for c in df.columns if c not in drop_cols + ["y"]]
    labelled = df.dropna(subset=["y"]).copy()

    # Background = earliest 70% of labelled data (strictly training-period).
    cut = int(len(labelled) * 0.7)
    background = labelled.iloc[:cut][feature_cols]
    return background, feature_cols


def load_model():
    artifact = joblib.load(ARTIFACT / "model.joblib")
    model = artifact["model"]
    # Unwrap CalibratedClassifierCV to the base estimator for TreeExplainer
    if hasattr(model, "calibrated_classifiers_"):
        base = model.calibrated_classifiers_[0].estimator
        if hasattr(base, "steps"):  # Pipeline
            base = base.steps[-1][1]
        model = base
    return model, list(artifact.get("features", []))


def main():
    model, model_features = load_model()
    background, feature_cols = load_background()

    # Align to the model's expected feature order
    X_bg = background[model_features].astype(float)
    X_bg = X_bg.fillna(X_bg.median())

    print(f"[shap] background rows={len(X_bg)}, features={len(model_features)}")

    # --- TreeExplainer for Random Forest ---
    explainer = shap.TreeExplainer(model, data=X_bg, feature_perturbation="tree_path_dependent")

    # Explain a sample of OOS test predictions (historical, not live)
    oos = pd.read_csv(OOS_CSV, parse_dates=["date"])
    oos = oos[oos["model"] == "rf"].copy()
    oos = oos.dropna(subset=["y_prob"]).tail(EXPLAIN_SIZE)
    oos_dates = pd.to_datetime(oos["date"])

    full_df = pd.read_csv(FEATURES_CSV, parse_dates=["date"], index_col="date")
    full_df.index = pd.to_datetime(full_df.index)
    X_exp_rows = []
    for d in oos_dates:
        if d in full_df.index:
            row = full_df.loc[d, model_features].astype(float).fillna(full_df[model_features].median())
            X_exp_rows.append(row)
    X_exp = pd.DataFrame(X_exp_rows, index=oos_dates[:len(X_exp_rows)])
    print(f"[shap] explaining {len(X_exp)} individual predictions")

    shap_values = explainer.shap_values(X_exp)
    # Normalize shap_values to a 2D array for class 1 (UP)
    if isinstance(shap_values, list):
        shap_vals = np.asarray(shap_values[1])
    elif shap_values.ndim == 3:
        # (n_samples, n_features, n_classes) -> class 1
        shap_vals = shap_values[:, :, 1]
    else:
        shap_vals = np.asarray(shap_values)
    print(f"[shap] shap_values shape: {shap_vals.shape}")

    # --- Global importance: mean |SHAP| ---
    mean_abs = np.abs(shap_vals).mean(axis=0)
    imp = pd.DataFrame({
        "feature": model_features,
        "mean_abs_shap": mean_abs,
    }).sort_values("mean_abs_shap", ascending=False)
    imp.to_csv(OUT / "shap_global_importance.csv", index=False)
    print("[shap] global importance saved")
    print(imp.head(10).to_string(index=False))

    # --- Summary beeswarm plot ---
    shap.summary_plot(shap_vals, X_exp, feature_names=model_features,
                      show=False, max_display=len(model_features))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.tight_layout()
    plt.savefig(OUT / "shap_summary_beeswarm.png", dpi=150, bbox_inches="tight")
    plt.close()

    # --- Mean absolute SHAP bar chart ---
    plt.figure(figsize=(10, 6))
    imp_sorted = imp.sort_values("mean_abs_shap", ascending=True)
    plt.barh(imp_sorted["feature"], imp_sorted["mean_abs_shap"], color="#1f77b4")
    plt.xlabel("Mean |SHAP value|")
    plt.title("Mean Absolute SHAP Importance — RF, Experiment A")
    plt.tight_layout()
    plt.savefig(OUT / "shap_mean_abs_bar.png", dpi=150, bbox_inches="tight")
    plt.close()

    # --- Individual waterfall plots (first 5) ---
    for i in range(min(5, len(X_exp))):
        base_val = explainer.expected_value
        if isinstance(base_val, (list, np.ndarray)):
            base_val = float(np.asarray(base_val).ravel()[-1])
        else:
            base_val = float(base_val)
        plt.figure(figsize=(8, 6))
        exp = shap.Explanation(
            values=shap_vals[i], base_values=base_val,
            data=X_exp.iloc[i].values, feature_names=model_features
        )
        shap.waterfall_plot(exp, max_display=12, show=False)
        plt.tight_layout()
        plt.savefig(OUT / f"shap_waterfall_{i}.png", dpi=150, bbox_inches="tight")
        plt.close()

    # --- Technical vs external contribution ---
    # Experiment A has only technical features; note this explicitly.
    tech_ext = pd.DataFrame({
        "feature_group": ["technical"] * len(model_features),
        "feature": model_features,
        "mean_abs_shap": mean_abs,
    })
    tech_ext.to_csv(OUT / "shap_tech_vs_ext.csv", index=False)
    tech_share = tech_ext[tech_ext["feature_group"] == "technical"]["mean_abs_shap"].sum()
    total = tech_ext["mean_abs_shap"].sum()

    # --- Logistic Regression coefficients (for reference) ---
    try:
        lr_path = ROOT / "outputs" / "experiment_A" / "models" / "logreg_final.joblib"
        if lr_path.exists():
            lr_art = joblib.load(lr_path)
            lr_model = lr_art["model"] if isinstance(lr_art, dict) else lr_art
            # unwrap calibrated/pipeline
            if hasattr(lr_model, "calibrated_classifiers_"):
                base = lr_model.calibrated_classifiers_[0].estimator
                if hasattr(base, "steps"):
                    base = base.steps[-1][1]
                lr_model = base
            elif hasattr(lr_model, "steps"):
                lr_model = lr_model.steps[-1][1]
            if hasattr(lr_model, "coef_"):
                coef = pd.DataFrame({
                    "feature": model_features,
                    "coefficient": np.ravel(lr_model.coef_),
                }).sort_values("coefficient", key=abs, ascending=False)
                coef.to_csv(OUT / "logreg_coefficients.csv", index=False)
                print("[shap] LR coefficients saved")
    except Exception as e:
        print(f"[shap] LR coefficient extraction skipped: {e}")

    # --- Report ---
    top_feature = imp.iloc[0]["feature"]
    report = f"""# SHAP Explainability Report — AI Gold Trading FYP

## Model
- Selected model: Random Forest (Experiment A, technical features only)
- Horizon: 3 trading days
- Background data: earliest 70% of labelled history (training-period only)
- Background rows: {len(X_bg)}
- Individual explanations: {len(X_exp)} (OOS test-fold rows)

## Global Feature Importance (mean |SHAP|)
Top feature: {top_feature}
Full ranking: out/shap/shap_global_importance.csv

## Interpretation Notes
- SHAP values explain individual model predictions; they do NOT establish causation.
- A model probability is not a guaranteed trading outcome.
- Experiment A uses technical features only (no external indicators), so the
  technical vs external split shows 100% technical contribution by design.
- Technical share of |SHAP|: {tech_share:.4f} / {total:.4f} = {tech_share/total:.1%}

## Files
- shap_global_importance.csv — mean |SHAP| per feature
- shap_summary_beeswarm.png — summary beeswarm plot
- shap_mean_abs_bar.png — mean absolute SHAP bar chart
- shap_waterfall_0..4.png — individual prediction waterfall plots
- shap_tech_vs_ext.csv — feature-group contribution split
- logreg_coefficients.csv — LR coefficients (reference)

## Limitations
- SHAP is computed on historical OOS data; live explanations may differ.
- TreeExplainer with tree_path_dependent perturbation approximates interventional SHAP.
- Feature importance does not imply predictive edge (see model results: AUC ≈ 0.51).
"""
    (OUT / "shap_report.md").write_text(report)
    print("[shap] report saved")
    print("[shap] ALL OUTPUTS in", OUT)


if __name__ == "__main__":
    main()
