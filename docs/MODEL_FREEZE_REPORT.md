# Model Freeze Report — AI Gold Trading FYP

**Project:** AI Gold Trading FYP | **Gate:** 3/7
**Status:** VERIFIED

## Summary

The selected model (Random Forest, Experiment A) has been frozen into a deployment artifact. No retraining occurs during inference. All frozen parameters are recorded in the manifest with integrity hashes.

## Frozen Artifact (`artifacts/frozen/v1/`)

| File | Purpose |
|------|---------|
| `model.joblib` | Serialized preprocessing + model pipeline |
| `manifest.json` | Metadata, frozen config, thresholds, hashes |
| `feature_schema.json` | Ordered 31-feature schema |

## Manifest Contents

| Field | Value |
|-------|-------|
| artifact_version | v1 |
| model_version | v1.0 |
| feature_experiment | A |
| horizon_days | 3 |
| feature_count | 31 |
| training_data_cutoff | 2026-09-23 |
| training_data_range | 2019-03-12 → 2026-09-23 |
| n_training_samples | 1,946 |
| up_rate | 0.5504 |
| selection_metric | val_roc_auc |
| best_model | random_forest |

## Frozen Risk Configuration

| Parameter | Value |
|-----------|-------|
| vol_lookback | 20 |
| vol_horizon_days | 3 |
| low_quantile | 0.33 |
| high_quantile | 0.67 |
| threshold_lo | 0.00766 |
| threshold_hi | 0.01028 |
| exposure_multipliers | LOW=1.0, MEDIUM=0.5, HIGH=0.0 |
| risk_budget_per_trade | 0.01 |
| max_position_exposure | 0.10 |
| max_aggregate_exposure | 0.20 |

## Frozen Decision Configuration

| Parameter | Value |
|-----------|-------|
| confidence_threshold | 0.55 |
| symbol | XAUUSD |
| timeframe | D1 |
| holding_horizon_days | 3 |
| risk_gating_enabled | true |
| execution_authorized | false |
| max_data_age_hours | 48 |

## Integrity

- SHA-256 hashes recorded for `model.joblib` and `feature_schema.json`
- `inference/predictor.py::_validate_integrity()` verifies hashes on load
- Manifest cannot meaningfully hash itself (self-referential)

## Inference Safeguards

- No automatic retraining, preprocessing refit, or threshold recalculation
- Loads latest completed D1 candle only (excludes incomplete current candle)
- Validates feature names and order against frozen schema
- Fail-safe HOLD on invalid/missing/stale data
- Research mode by default (execution_authorized=False)
- Logs model version, inputs, output, decision reason

## Training Cutoff vs Holdout

- Training cutoff: 2026-09-23 (all available data up to this date)
- Fresh holdout test: 2026-01-02 → 2026-09-23 (188 samples)
- **Note:** The fresh holdout period (2026-01 onwards) falls within the training data range but was NOT used for the walk-forward OOS evaluation (folds end 2025-12-26). The holdout-trained models in `out/fresh_holdout/` are separate from the frozen artifact.

## What Is NOT Frozen (separate versioned operations)

- Retraining (would produce a new versioned artifact)
- Threshold recalculation (would produce new thresholds)
- Confidence threshold changes (would require validation re-selection)

## Acceptance Criteria

| Criterion | Status |
|-----------|--------|
| Frozen artifact integrity | VERIFIED |
| Model version recorded | VERIFIED |
| Ordered feature schema | VERIFIED |
| Confidence thresholds frozen | VERIFIED |
| Risk thresholds frozen | VERIFIED |
| Training cutoff recorded | VERIFIED |
| Model metadata complete | VERIFIED |
| No auto-retraining during inference | VERIFIED |
| Research/inference parity | VERIFIED |
| Configuration hashes recorded | VERIFIED |

**Model Freeze: VERIFIED**
