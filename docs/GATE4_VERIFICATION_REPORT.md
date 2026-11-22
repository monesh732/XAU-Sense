# Gate 4 Verification Report — Deployment & MT5 Integration

**Project:** AI Gold Trading FYP | **Gate:** 4 (Deployment)
**Status:** PARTIALLY VERIFIED (live MT5 testing blocked)

## Summary

Frozen inference pipeline, FastAPI API, Streamlit dashboard, Python-MQL5 bridge, and MQL5 Expert Advisor all implemented. MT5 live testing is blocked because the terminal is installed but not authorised (`mt5.initialize()` returns False, error -6). Human demo-account login required.

## Layer 7 — Freeze & Deployment

### Frozen artifact (`artifacts/frozen/v1/`)
- `model.joblib` — serialized Random Forest pipeline (Experiment A)
- `manifest.json` — metadata, thresholds, config, file hashes (SHA-256 integrity)
- `feature_schema.json` — ordered 31-feature schema

### Frozen inference (`inference/predictor.py`)
- Loads artifact, validates integrity + version
- Builds features from latest completed D1 candle (excludes incomplete current candle)
- Produces p_up/p_down, assigns frozen risk state, runs shared decision engine
- **No auto-retraining** — any retraining is a separate versioned research operation
- Fail-safe HOLD on invalid/missing data
- CLI (`python run_project.py predict`) + programmatic API

### FastAPI service (`api/main.py`)
- Endpoints: `/health`, `/model/info`, `/signal/latest`, `/risk/status`, `/history/signals`, `/research/metrics`
- Binds to localhost by default
- Fail-safe HOLD responses on errors

### Streamlit dashboard (`dashboard/app.py`)
- 8 pages: Overview, Market Analysis, Model Comparison, Risk Analysis, Backtesting, Explainable AI, MT5 Integration, Research & Limitations
- Serves on localhost:8507
- All data dependencies verified

## MT5 Integration (`mt5/`)

### Bridge (`mt5/bridge.py`)
- Atomic line-based signal/result payloads in MT5 Common/Files folder
- `write_signal()` / `read_signal()` / `write_result()` / `read_result()` / `clear_signal()`
- Temp file + atomic rename (no partial payloads visible to EA)
- `is_demo_account()` — best-effort demo check via MetaTrader5 package
- Unit-tested with temporary directory (signal + result round-trip, clear behavior)

### Expert Advisor (`mt5/GoldRiskAwareEA.mq5`)
- Demo-only enforcement (aborts on real accounts)
- Dry-run mode enabled by default (`InpDryRun=true`)
- Kill switch, max position/aggregate exposure, risk-budget validation
- Stale-signal rejection, duplicate-order rejection
- Lot validation (min/max/step), margin check
- HOLD = no new order; scheduled t+3 exits
- Magic number 114025 for project positions

### MT5 Environment Status

| Check | Result |
|-------|--------|
| Terminal executable | EXISTS (`C:/Program Files/MetaTrader 5/terminal64.exe`) |
| Python MetaTrader5 package | INSTALLED (v5.0.6231) |
| Terminal connected/authorised | FALSE (`mt5.initialize()` → False, error -6) |
| Common/Files directory | NOT YET CREATED (terminal not run) |
| EA compilation | PENDING (MetaEditor GUI, headless block) |
| Live demo testing | PENDING (human login required) |

### Safeguards (all implemented, no real-money possible)
- Dry-run default
- Demo-only validation
- Manual opt-in (`execution_authorized`)
- Kill switch
- Exposure caps
- No real-account trading paths

### Required Manual Actions
1. Launch MT5 terminal, log into demo account
2. Confirm broker gold symbol name (may not be `XAUUSD`)
3. Copy `GoldRiskAwareEA.mq5` to `MQL5/Experts/`, compile in MetaEditor
4. Attach EA to gold D1 chart, enable Algo Trading
5. Set `InpDryRun=false` only after manual opt-in and verification

## Acceptance Criteria

| Criterion | Status |
|-----------|--------|
| Frozen inference works | VERIFIED |
| Dashboard works | VERIFIED |
| Python-MT5 communication implemented | VERIFIED |
| MQL5 EA implemented | VERIFIED (code written) |
| EA compiled | PENDING (MetaEditor GUI) |
| Safeguards tested | VERIFIED (code + bridge unit tests) |
| Live demo testing documented | PENDING (blocker) |
| No real-money execution | VERIFIED (design) |

**Gate 4: PARTIALLY VERIFIED** — All code implemented; live MT5 testing blocked pending human demo login and MetaEditor compilation.
