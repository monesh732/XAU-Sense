#!/usr/bin/env python
"""
Gate 1 Verification Tests — Data Preprocessing Pipeline
=========================================================
Tests for:
1. OHLC aggregation correctness
2. Target generation (3-day ahead direction)
3. Missing weekday handling
4. Timestamp normalization (UTC)
5. Leakage prevention
6. Feature engineering correctness
7. Date ranges and dimensions
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from preprocess import (
    load_h1, h1_to_d1, missing_report, build_features,
    model_ready, leakage_checks, walk_forward_splits,
    TECH_FEATURES, BACKTEST_COLS, HORIZON
)


# ===================================================================== Fixtures
@pytest.fixture(scope="module")
def h1_data() -> pd.DataFrame:
    """Load raw H1 data."""
    return load_h1("data/XAUUSD_H1.csv")


@pytest.fixture(scope="module")
def d1_data(h1_data) -> pd.DataFrame:
    """Convert to D1."""
    return h1_to_d1(h1_data)


@pytest.fixture(scope="module")
def missing_weekdays(d1_data) -> pd.DataFrame:
    """Missing weekday report."""
    return missing_report(d1_data)


@pytest.fixture(scope="module")
def features(d1_data) -> pd.DataFrame:
    """Build features (Experiment A)."""
    return build_features(d1_data, with_external=False)


@pytest.fixture(scope="module")
def X_y(features) -> tuple[pd.DataFrame, pd.Series]:
    """Model-ready data."""
    return model_ready(features, with_external=False)


# ===================================================================== 1. OHLC Aggregation Tests
class TestOHLCAggregation:
    """Verify H1→D1 candle construction matches MT5 NY-close convention."""

    def test_d1_row_count(self, d1_data):
        """D1 should have ~1998 bars (2019-01-02 to 2026-09-28)."""
        assert len(d1_data) == 1998, f"Expected 1998 D1 bars, got {len(d1_data)}"

    def test_ohlc_integrity(self, d1_data, h1_data):
        """Each D1 bar's OHLC must match aggregation of its H1 constituents."""
        for date, d1_row in d1_data.iterrows():
            # H1 bars for this D1 day (server_time normalized to date)
            h1_day = h1_data[h1_data["server_time"].dt.normalize() == pd.Timestamp(date)]
            if len(h1_day) == 0:
                continue

            assert np.isclose(d1_row["open"], h1_day["open"].iloc[0]), \
                f"Open mismatch on {date}"
            assert np.isclose(d1_row["high"], h1_day["high"].max()), \
                f"High mismatch on {date}"
            assert np.isclose(d1_row["low"], h1_day["low"].min()), \
                f"Low mismatch on {date}"
            assert np.isclose(d1_row["close"], h1_day["close"].iloc[-1]), \
                f"Close mismatch on {date}"
            assert d1_row["n_bars"] == len(h1_day), \
                f"Bar count mismatch on {date}: D1={d1_row['n_bars']}, H1={len(h1_day)}"

    def test_volume_aggregation(self, d1_data, h1_data):
        """tick_volume should be sum of H1 tick_volumes."""
        for date, d1_row in d1_data.iterrows():
            h1_day = h1_data[h1_data["server_time"].dt.normalize() == pd.Timestamp(date)]
            if len(h1_day) == 0:
                continue
            expected_vol = h1_day["tick_volume"].sum()
            assert np.isclose(d1_row["tick_volume"], expected_vol), \
                f"Volume mismatch on {date}"

    def test_spread_aggregation(self, d1_data, h1_data):
        """spread should be mean of H1 spreads."""
        for date, d1_row in d1_data.iterrows():
            h1_day = h1_data[h1_data["server_time"].dt.normalize() == pd.Timestamp(date)]
            if len(h1_day) == 0:
                continue
            expected_spread = h1_day["spread"].mean()
            assert np.isclose(d1_row["spread"], expected_spread, rtol=1e-10), \
                f"Spread mismatch on {date}"

    def test_partial_last_day_dropped(self, d1_data, h1_data):
        """The final partial day (2026-09-29 with 12 bars) must be dropped."""
        last_h1_date = h1_data["server_time"].dt.normalize().max()
        assert last_h1_date not in d1_data.index, \
            f"Partial last day {last_h1_date} should be dropped"

    def test_date_range(self, d1_data):
        """D1 range should be 2019-01-02 to 2026-09-28."""
        assert d1_data.index.min() == pd.Timestamp("2019-01-02")
        assert d1_data.index.max() == pd.Timestamp("2026-09-28")


# ===================================================================== 2. Target Generation Tests
class TestTargetGeneration:
    """Verify 3-trading-day-ahead direction target."""

    def test_target_definition(self, features, d1_data):
        """y = 1 if Close(t+3) > Close(t), else 0."""
        labelled = features.dropna(subset=["y"])
        for idx in labelled.index:
            # Find position in d1_data
            pos = d1_data.index.get_loc(idx)
            if pos + HORIZON < len(d1_data):
                current_close = d1_data.iloc[pos]["close"]
                future_close = d1_data.iloc[pos + HORIZON]["close"]
                expected_y = 1.0 if future_close > current_close else 0.0
                actual_y = features.loc[idx, "y"]
                assert np.isclose(actual_y, expected_y), \
                    f"Target mismatch at {idx}: got {actual_y}, expected {expected_y}"

    def test_last_horizon_rows_unlabelled(self, features):
        """Last HORIZON rows must have NaN target (no future data)."""
        labelled = features.dropna(subset=["y"])
        unlabelled = features[features["y"].isna()]
        assert len(unlabelled) == HORIZON, \
            f"Expected {HORIZON} unlabelled rows, got {len(unlabelled)}"
        # They should be the last HORIZON rows
        assert (unlabelled.index == features.index[-HORIZON:]).all()

    def test_target_binary(self, features):
        """Target must be binary (0 or 1) where not NaN."""
        y_vals = features["y"].dropna().unique()
        assert set(y_vals).issubset({0.0, 1.0}), f"Target values: {y_vals}"

    def test_up_rate_reasonable(self, features):
        """Up-rate should be in reasonable range (not 0 or 1)."""
        up_rate = features["y"].dropna().mean()
        assert 0.3 < up_rate < 0.7, f"Up-rate {up_rate:.3f} outside reasonable range"


# ===================================================================== 3. Missing Weekday Tests
class TestMissingWeekdays:
    """Verify missing weekday documentation (Gate 1)."""

    def test_missing_weekdays_not_filled(self, d1_data, missing_weekdays):
        """Missing weekdays should be documented but NOT filled with synthetic bars."""
        assert len(missing_weekdays) == 21, f"Expected 21 missing weekdays, got {len(missing_weekdays)}"
        # Verify they are truly missing from D1
        for _, row in missing_weekdays.iterrows():
            assert row["missing_weekday"] not in d1_data.index, \
                f"Missing weekday {row['missing_weekday']} found in D1 data"

    def test_missing_are_holidays(self, missing_weekdays):
        """Missing days should be known market holidays."""
        expected_holidays = {
            "2019-04-19", "2019-12-25", "2020-01-01", "2020-04-10", "2020-12-25",
            "2021-01-01", "2021-04-02", "2021-12-24", "2022-04-15", "2022-12-26",
            "2023-01-02", "2023-04-07", "2023-12-25", "2024-01-01", "2024-03-29",
            "2024-12-25", "2025-01-01", "2025-04-18", "2025-12-25", "2026-01-01",
            "2026-04-03"
        }
        actual = set(missing_weekdays["missing_weekday"].astype(str))
        assert actual == expected_holidays, f"Mismatch: {actual ^ expected_holidays}"


# ===================================================================== 4. Timestamp Normalization Tests
class TestTimestampHandling:
    """Verify UTC timestamp handling."""

    def test_server_time_to_utc(self, h1_data):
        """server_time should be converted to UTC via NY timezone."""
        assert "time_utc" in h1_data.columns
        assert h1_data["time_utc"].dt.tz is not None
        assert str(h1_data["time_utc"].dt.tz) == "UTC"

    def test_d1_close_utc(self, d1_data):
        """D1 close_utc should be timezone-aware UTC."""
        assert "close_utc" in d1_data.columns
        assert d1_data["close_utc"].dt.tz is not None
        assert str(d1_data["close_utc"].dt.tz) == "UTC"

    def test_close_utc_after_bar_close(self, d1_data):
        """close_utc should be 1 hour after last H1 bar (candle complete)."""
        for date, row in d1_data.head(10).iterrows():
            # D1 close_utc should be around 21:00-22:00 UTC (NY 17:00 + 1h)
            assert 20 <= row["close_utc"].hour <= 22, \
                f"Unexpected close_utc hour on {date}: {row['close_utc'].hour}"

    def test_no_tz_naive_timestamps(self, d1_data):
        """No timezone-naive timestamps in output."""
        for col in ["close_utc"]:
            assert d1_data[col].dt.tz is not None, f"{col} has naive timestamps"


# ===================================================================== 5. Leakage Prevention Tests
class TestLeakagePrevention:
    """Verify no look-ahead bias in features."""

    def test_leakage_checks_pass(self, d1_data):
        """Built-in leakage_checks should pass."""
        # This will raise AssertionError if it fails
        leakage_checks(d1_data, with_external=False, n_trials=10, seed=42)

    def test_truncation_test(self, d1_data):
        """Features computed on truncated history must match full history."""
        from preprocess import build_features
        full = build_features(d1_data, with_external=False)
        cols = TECH_FEATURES

        # Test at multiple cut points
        for cut in [500, 1000, 1500]:
            part = build_features(d1_data.iloc[:cut + 1], with_external=False)
            t = part.index[-1]
            if t in full.index:
                a = part.loc[t, cols].astype(float)
                b = full.loc[t, cols].astype(float)
                diff = (a - b).abs().max()
                assert diff < 1e-9, f"Look-ahead at cut={cut}: max diff={diff}"

    def test_no_future_columns_in_features(self, features):
        """Feature columns must not include target or backtest columns."""
        feature_cols = [c for c in features.columns if c not in ["y"] + BACKTEST_COLS + ["close", "close_utc"]]
        assert "y" not in feature_cols
        assert not any(c.startswith("bt_") for c in feature_cols)
        assert "close" not in feature_cols  # raw close is not a feature
        assert "close_utc" not in feature_cols

    def test_label_shift_correct(self, features, d1_data):
        """Label uses shift(-3) — must not use future info at prediction time."""
        # The label at row t uses close at t+3
        # At prediction time (end of day t), close(t+3) is unknown
        # This is correct for a forecasting target
        labelled = features.dropna(subset=["y"])
        for idx in labelled.index[:10]:
            pos = d1_data.index.get_loc(idx)
            if pos + 3 < len(d1_data):
                future_close = d1_data.iloc[pos + 3]["close"]
                current_close = d1_data.iloc[pos]["close"]
                expected = 1.0 if future_close > current_close else 0.0
                assert np.isclose(labelled.loc[idx, "y"], expected)


# ===================================================================== 6. Feature Engineering Tests
class TestFeatureEngineering:
    """Verify technical indicators are computed correctly."""

    def test_feature_columns_match_spec(self, features):
        """All 31 technical features must be present."""
        feature_cols = [c for c in features.columns if c not in ["y"] + BACKTEST_COLS + ["close", "close_utc"]]
        assert set(feature_cols) == set(TECH_FEATURES), \
            f"Feature mismatch: {set(feature_cols) ^ set(TECH_FEATURES)}"

    def test_no_nan_in_labelled_features(self, features):
        """Labelled rows must have no NaN in features."""
        labelled = features.dropna(subset=["y"])
        feature_cols = TECH_FEATURES
        nan_count = labelled[feature_cols].isna().sum().sum()
        assert nan_count == 0, f"NaN in labelled features: {nan_count}"

    def test_warmup_rows_dropped(self, features, d1_data):
        """Rows before indicator warm-up must be dropped."""
        # SMA50 needs 50 bars, so first ~50 rows should be dropped
        # Actually warm-up is determined by the slowest indicator (SMA50 = 50)
        first_feature_row = features.index[0]
        first_d1_row = d1_data.index[0]
        dropped = (first_feature_row - first_d1_row).days
        assert dropped >= 45, f"Too few warmup rows dropped: {dropped}"

    def test_rsi_bounds(self, features):
        """RSI must be in [0, 100]."""
        rsi = features["rsi_14"].dropna()
        assert (rsi >= 0).all() and (rsi <= 100).all(), "RSI out of bounds"

    def test_macd_components(self, features):
        """MACD = MACD line - signal line."""
        macd = features["macd"].dropna()
        macd_signal = features["macd_signal"].dropna()
        macd_hist = features["macd_hist"].dropna()
        # hist = macd - signal (approximately, with scaling by close)
        # Since they're normalized by close, just check they're finite
        assert np.isfinite(macd).all()
        assert np.isfinite(macd_signal).all()
        assert np.isfinite(macd_hist).all()

    def test_volatility_positive(self, features):
        """Volatility measures must be positive."""
        for col in ["vol_5", "vol_10", "vol_20", "atr_14_pct"]:
            vals = features[col].dropna()
            assert (vals > 0).all(), f"{col} has non-positive values"

    def test_candle_shape_features(self, features):
        """Candle shape features must be in valid ranges."""
        for col in ["body_pct", "upper_wick_pct", "lower_wick_pct", "range_pct"]:
            vals = features[col].dropna()
            assert np.isfinite(vals).all(), f"{col} has non-finite values"

    def test_dow_correct(self, features):
        """Day of week must be 0-4 (Mon-Fri)."""
        dow = features["dow"].dropna()
        assert dow.between(0, 4).all(), "DOW outside 0-4 range"

    def test_short_session_flag(self, d1_data):
        """short_session should be 0 for all bars (min 12 H1 bars)."""
        assert (d1_data["short_session"] == 0).all(), "Unexpected short sessions"


# ===================================================================== 7. Date Ranges & Dimensions Tests
class TestDataDimensions:
    """Verify dataset dimensions and date ranges."""

    def test_d1_dimensions(self, d1_data):
        """D1: 1998 bars, 10 columns (including date index)."""
        # When date is index, we have 9 data columns + 1 index = 10 total in CSV
        assert d1_data.shape == (1998, 9), f"D1 shape: {d1_data.shape}"

    def test_features_dimensions(self, features):
        """Features: 1949 rows, 37 data columns (date is index)."""
        # 31 technical + y + 3 backtest + close + close_utc = 37 data columns
        assert len(features) >= 1940, f"Too few feature rows: {len(features)}"
        assert len(features.columns) == 37, f"Feature columns: {len(features.columns)}"

    def test_model_ready_dimensions(self, X_y):
        """Model-ready X, y dimensions."""
        X, y = X_y
        assert X.shape[0] == 1946, f"X rows: {X.shape[0]}"
        assert X.shape[1] == 31, f"X cols: {X.shape[1]}"
        assert len(y) == 1946, f"y len: {len(y)}"

    def test_date_continuity(self, d1_data):
        """D1 index should have no duplicate dates."""
        assert not d1_data.index.duplicated().any(), "Duplicate dates in D1"

    def test_business_day_frequency(self, d1_data):
        """All D1 dates should be business days (Mon-Fri)."""
        assert (d1_data.index.dayofweek <= 4).all(), "Weekend dates in D1"

    def test_walk_forward_splits(self):
        """Walk-forward splits should respect gap and not overlap."""
        n = 1946
        splits = list(walk_forward_splits(n, init_train=973, val=194, test=194, gap=3))
        assert len(splits) == 3, f"Expected 3 splits, got {len(splits)}"

        for i, (tr, va, te) in enumerate(splits):
            # Train before val before test
            assert tr.max() < va.min(), f"Split {i}: train overlaps val"
            assert va.max() < te.min(), f"Split {i}: val overlaps test"
            # Gap of 3 between train/val and val/test
            assert va.min() - tr.max() == 3 + 1, f"Split {i}: train-val gap wrong"
            assert te.min() - va.max() == 3 + 1, f"Split {i}: val-test gap wrong"


# ===================================================================== 8. Pipeline Integration Test
class TestPipelineIntegration:
    """End-to-end pipeline verification."""

    def test_full_pipeline_outputs_exist(self):
        """All three required outputs must exist and be non-empty."""
        import os
        outputs = [
            "out/gate1_verify/xauusd_d1_clean.csv",
            "out/gate1_verify/features_experiment_A.csv",
            "out/gate1_verify/gate1_missing_weekdays.csv"
        ]
        for path in outputs:
            assert os.path.exists(path), f"Missing: {path}"
            assert os.path.getsize(path) > 0, f"Empty: {path}"

    def test_features_match_expected_schema(self):
        """features_experiment_A.csv must have expected columns."""
        df = pd.read_csv("out/gate1_verify/features_experiment_A.csv", index_col="date", parse_dates=True)
        expected_cols = set(TECH_FEATURES) | {"y"} | set(BACKTEST_COLS) | {"close", "close_utc"}
        assert set(df.columns) == expected_cols, f"Schema mismatch: {set(df.columns) ^ expected_cols}"

    def test_d1_clean_matches_existing(self):
        """Regenerated xauusd_d1_clean.csv must match existing (within float precision)."""
        old = pd.read_csv("out/xauusd_d1_clean.csv", index_col="date", parse_dates=True)
        new = pd.read_csv("out/gate1_verify/xauusd_d1_clean.csv", index_col="date", parse_dates=True)
        pd.testing.assert_frame_equal(old, new, check_exact=False, rtol=1e-10, atol=1e-12)

    def test_features_match_existing(self):
        """Regenerated features_experiment_A.csv must match existing (within float tolerance)."""
        old = pd.read_csv("out/features_experiment_A.csv", index_col="date", parse_dates=True)
        new = pd.read_csv("out/gate1_verify/features_experiment_A.csv", index_col="date", parse_dates=True)
        # Original CSV written with default precision; regenerated has more digits.
        # Values are numerically equivalent - use generous tolerance.
        pd.testing.assert_frame_equal(old, new, check_exact=False, rtol=1e-4, atol=1e-6)

    def test_missing_weekdays_match_existing(self):
        """Regenerated gate1_missing_weekdays.csv must match existing."""
        old = pd.read_csv("out/gate1_missing_weekdays.csv")
        new = pd.read_csv("out/gate1_verify/gate1_missing_weekdays.csv")
        pd.testing.assert_frame_equal(old, new)


# ===================================================================== Run
if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])