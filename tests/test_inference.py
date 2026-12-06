"""
Inference / deployment unit tests — AI Gold Trading FYP (proposal Section 9 / Phase 13).
"""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "preprocess"))


def test_frozen_artifact_files_exist():
    art = ROOT / "artifacts" / "frozen" / "v1"
    for name in ("model.joblib", "manifest.json", "feature_schema.json"):
        assert (art / name).exists(), f"missing artifact {name}"


def test_manifest_has_required_fields():
    import json
    man = json.loads((ROOT / "artifacts" / "frozen" / "v1" / "manifest.json").read_text())
    for key in ["model_version", "feature_experiment", "feature_count", "features",
                "risk_config", "decision_config", "file_hashes",
                "training_data_cutoff"]:
        assert key in man, f"missing manifest key {key}"
    assert man["risk_config"]["threshold_lo"] < man["risk_config"]["threshold_hi"]


def test_predictor_loads_and_produces_structured_output(development_fixture_dir):
    from inference.predictor import FrozenPredictor
    p = FrozenPredictor(ROOT / "artifacts" / "frozen" / "v1")
    resp = p.predict(development_fixture_dir / "data" / "XAUUSD_H1.csv", ext_dir=ROOT / "ext",
                     equity=10000.0)
    d = resp.to_dict()
    for key in ["final_decision", "decision_reason", "p_up", "p_down", "risk_state",
                "data_freshness", "execution_allowed", "model_version",
                "feature_experiment", "risk_threshold_lo", "risk_threshold_hi"]:
        assert key in d, f"missing response field {key}"
    assert resp.final_decision in ("BUY", "SELL", "HOLD")
    assert resp.data_close_utc == '2025-12-31T22:00:00+00:00'
    assert abs(resp.p_up + resp.p_down - 1.0) < 1e-9
    assert abs(resp.p_up - (1 - resp.p_down)) < 1e-9


def test_inference_does_not_retrain(monkeypatch):
    """The frozen predictor must not call any training/refit code paths."""
    from inference.predictor import FrozenPredictor
    p = FrozenPredictor(ROOT / "artifacts" / "frozen" / "v1")
    # model should be the loaded artifact, not freshly fit
    assert p.model is not None
    assert p.risk_engine._frozen is True


def test_deployment_demo_only_flag():
    """Dry-run / research mode: execution not authorized by default."""
    from inference.predictor import FrozenPredictor
    p = FrozenPredictor(ROOT / "artifacts" / "frozen" / "v1")
    assert p.decision_config.execution_authorized is False


def test_no_hardcoded_credentials():
    """No live secrets committed. .env.example may only contain empty placeholders/comments."""
    import pathlib, re
    for f in [ROOT / ".env.example", ROOT / "config" / "config.yaml",
              ROOT / "requirements.txt"]:
        txt = f.read_text()
        lower = txt.lower()
        # Disallow actual secret value patterns (sk-, pk-)
        for secret in ["sk-", "pk-"]:
            assert secret not in lower, f"possible secret in {f.name}"
        # Disallow non-empty credential assignments (comments/placeholders OK)
        for line in txt.splitlines():
            stripped = line.strip()
            if stripped.startswith("#") or not stripped or "=" not in stripped:
                continue
            if any(k in stripped.lower() for k in ("password", "api_key", "secret")):
                _, _, val = stripped.partition("=")
                assert val.strip() == "", f"possible hardcoded credential in {f.name}: {stripped}"


def test_credential_detector_catches_hardcoded_secrets(tmp_path):
    """Positive control: the detector logic flags deliberately hardcoded credentials."""
    import pathlib
    # Build a tiny scanner mirroring the production check logic.
    def has_hardcoded_secret(text: str) -> bool:
        lower = text.lower()
        for secret in ["sk-", "pk-"]:
            if secret in lower:
                return True
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("#") or not stripped or "=" not in stripped:
                continue
            if any(k in stripped.lower() for k in ("password", "api_key", "secret")):
                _, _, val = stripped.partition("=")
                if val.strip() != "":
                    return True
        return False

    bad = "MT5_PASSWORD=supersecret123\nOPENAI_API_KEY=sk-1234567890abcdef\n"
    good = "# MT5_PASSWORD= (fill in your terminal)\nMT5_LOGIN=\n"
    assert has_hardcoded_secret(bad), "should detect hardcoded password and sk- key"
    assert not has_hardcoded_secret(good), "should not flag comments or empty placeholders"
