#!/usr/bin/env python
"""
Freeze a trained model into a deployment artifact — AI Gold Trading FYP (Phase 8).

Creates:
  artifacts/frozen/<version>/
    model.joblib      serialized preprocessing + model pipeline
    manifest.json     metadata, frozen config, thresholds, hashes
    feature_schema.json ordered feature schema

No retraining happens here — it packages an already-trained model.
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from preprocess.preprocess import TECH_FEATURES, EXT_FEATURES, HORIZON
from risk.risk_engine import fit_risk_thresholds

ARTIFACT_VERSION = "v1"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def freeze(model_joblib: str,
           features_csv: str,
           out_dir: str = "artifacts/frozen/v1",
           experiment: str = "A",
           confidence_threshold: float = 0.55,
           model_version: str = "v1.0"):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # --- load trained model ---
    artifact = joblib.load(model_joblib)
    model = artifact["model"]
    trained_features = list(artifact.get("features", []))

    # --- load features for threshold fitting + schema ---
    df = pd.read_csv(features_csv, parse_dates=["date"], index_col="date")
    df.index = pd.to_datetime(df.index)
    drop_cols = [c for c in df.columns if c.startswith("bt_")] + ["close", "close_utc"]
    feature_cols = [c for c in df.columns if c not in drop_cols + ["y"]]
    # use the trained model's feature list if available, else schema
    if trained_features:
        feature_cols = trained_features
    labelled = df.dropna(subset=["y"])
    X = labelled[feature_cols]
    y = labelled["y"].astype(int)

    # --- freeze risk thresholds on training data (all of it) ---
    vol_series = labelled["vol_20"].dropna() if "vol_20" in labelled.columns else pd.Series(dtype=float)
    lo, hi = fit_risk_thresholds(vol_series)
    print(f"[freeze] frozen risk thresholds lo={lo:.5f} hi={hi:.5f} "
          f"(fit on {len(vol_series)} vol observations)")

    # --- file hashes ---
    model_path = out / "model.joblib"
    joblib.dump({"model": model, "features": feature_cols, "best_model": artifact.get("best_model", "unknown")},
                model_path)

    manifest = {
        "artifact_version": ARTIFACT_VERSION,
        "model_version": model_version,
        "feature_experiment": experiment,
        "horizon_days": int(HORIZON),
        "feature_count": len(feature_cols),
        "features": feature_cols,
        "training_data_cutoff": str(X.index.max().date()),
        "training_data_range": f"{X.index.min().date()} -> {X.index.max().date()}",
        "n_training_samples": int(len(X)),
        "up_rate": float(y.mean()),
        "selection_metric": "val_roc_auc",
        "best_model": artifact.get("best_model", "unknown"),
        "risk_config": {
            "vol_lookback": 20,
            "vol_horizon_days": int(HORIZON),
            "low_quantile": 0.33,
            "high_quantile": 0.67,
            "threshold_lo": lo,
            "threshold_hi": hi,
            "exposure_multipliers": {"LOW": 1.0, "MEDIUM": 0.5, "HIGH": 0.0},
            "risk_budget_per_trade": 0.01,
            "max_position_exposure": 0.10,
            "max_aggregate_exposure": 0.20,
        },
        "decision_config": {
            "confidence_threshold": confidence_threshold,
            "symbol": "XAUUSD",
            "timeframe": "D1",
            "holding_horizon_days": int(HORIZON),
            "risk_gating_enabled": True,
            "execution_authorized": False,
            "max_data_age_hours": 48,
        },
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version,
    }
    # dataset hashes
    manifest["dataset_hashes"] = {
        "features_csv": _sha256_file(Path(features_csv)),
        "model_joblib_source": _sha256_file(Path(model_joblib)),
    }

    # write manifest + schema BEFORE hashing them
    schema = {"feature_experiment": experiment, "features": feature_cols,
              "horizon_days": int(HORIZON)}
    (out / "feature_schema.json").write_text(json.dumps(schema, indent=2))
    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))

    # record hashes of the payload files (manifest cannot meaningfully hash itself)
    file_hashes = {name: _sha256_file(out / name) for name in
                   ("model.joblib", "feature_schema.json")}
    manifest["file_hashes"] = file_hashes
    manifest_path.write_text(json.dumps(manifest, indent=2))

    print(f"[freeze] artifact written to {out}/")
    print(f"[freeze] files: model.joblib, manifest.json, feature_schema.json")
    return manifest


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="out/d1_train_A/model.joblib")
    ap.add_argument("--features", default="out/features_experiment_A.csv")
    ap.add_argument("--out", default="artifacts/frozen/v1")
    ap.add_argument("--experiment", default="A")
    ap.add_argument("--confidence", type=float, default=0.55)
    args = ap.parse_args()
    freeze(args.model, args.features, args.out, args.experiment,
           args.confidence, model_version="v1.0")


if __name__ == "__main__":
    main()
