#!/usr/bin/env python
"""
D1 Three-Day-Ahead Direction Prediction — Live Inference
=========================================================
Loads trained model and predicts on latest available data.

Usage:
    python predict_d1.py --model out/d1_train/model.joblib --h1 data/XAUUSD_H1.csv
    python predict_d1.py --model out/d1_train/model.joblib --h1 data/XAUUSD_H1.csv --json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# Local imports
sys.path.insert(0, str(Path(__file__).parent / "preprocess"))
from preprocess import load_h1, h1_to_d1, build_features, TECH_FEATURES, HORIZON


def load_model(model_path: Path) -> dict:
    """Load model artifact."""
    artifact = joblib.load(model_path)
    return artifact


def prepare_latest_features(h1_path: Path) -> pd.DataFrame:
    """Prepare features for the most recent completed D1 bar."""
    # Load and process H1 data
    h1 = load_h1(h1_path)
    d1 = h1_to_d1(h1)

    # Build features (Experiment A - no external data)
    features = build_features(d1, with_external=False)

    # Return the last row (most recent completed bar with label)
    # Note: The last HORIZON rows have no label, so we take the last labelled row
    labelled = features.dropna(subset=["y"])
    if len(labelled) == 0:
        raise ValueError("No labelled rows available for prediction")

    last_row = labelled.iloc[[-1]].copy()
    return last_row


def predict(model_artifact: dict, features_row: pd.DataFrame) -> dict:
    """Make prediction using loaded model."""
    model = model_artifact["model"]
    feature_cols = model_artifact["features"]
    best_model_name = model_artifact.get("best_model", "unknown")

    # Ensure feature order matches training
    X = features_row[feature_cols]

    # Predict
    prob = model.predict_proba(X)[0, 1]
    pred = int(prob > 0.5)

    # Get the date of the prediction bar
    pred_date = features_row.index[0]

    # Compute target date (3 trading days ahead)
    # Note: This is approximate - actual trading days depend on holidays
    target_date = pred_date + pd.Timedelta(days=HORIZON + 2)  # ~3 trading days

    return {
        "model": best_model_name,
        "prediction_date": str(pred_date.date()),
        "target_date_approx": str(target_date.date()),
        "direction": "UP" if pred == 1 else "DOWN",
        "probability_up": float(prob),
        "probability_down": float(1 - prob),
        "confidence": float(abs(prob - 0.5) * 2),  # 0 to 1
    }


def main():
    ap = argparse.ArgumentParser(description="D1 Three-Day-Ahead Direction Prediction Inference")
    ap.add_argument("--model", required=True, help="Path to model.joblib")
    ap.add_argument("--h1", required=True, help="Path to XAUUSD_H1.csv")
    ap.add_argument("--json", action="store_true", help="Output as JSON")
    args = ap.parse_args()

    # Load model
    print(f"[load] Loading model from {args.model}...")
    model_artifact = load_model(Path(args.model))
    print(f"[load] Model: {model_artifact.get('best_model', 'unknown')}")
    print(f"[load] Features: {len(model_artifact['features'])}")

    # Prepare features
    print(f"[data] Loading H1 data from {args.h1}...")
    latest_features = prepare_latest_features(Path(args.h1))
    print(f"[data] Latest bar: {latest_features.index[0].date()}")

    # Predict
    result = predict(model_artifact, latest_features)

    # Output
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print("\n=== PREDICTION ===")
        print(f"Model:          {result['model']}")
        print(f"Bar date:       {result['prediction_date']}")
        print(f"Target (~3d):   {result['target_date_approx']}")
        print(f"Direction:      {result['direction']}")
        print(f"P(UP):          {result['probability_up']:.4f}")
        print(f"P(DOWN):        {result['probability_down']:.4f}")
        print(f"Confidence:     {result['confidence']:.4f}")


if __name__ == "__main__":
    main()