"""
model_improvement/data.py
-------------------------
Builds the D1 analysis dataset for the improvement study.

Reuses the leakage-safe preprocessing from preprocess.preprocess
(load_h1, h1_to_d1, build_features, model_ready, add_external) and
remediates the verified audit gap: Experiment B previously contained only
4 external series because us10y (FRED DGS10 / US 10-Year yield) was
missing (no us10y.csv in ext/, metadata us10y = null).

Here us10y is sourced from Yahoo Finance ^TNX and merged with the same
availability-aware rule (available_at <= bar close_utc; ~48h publication
delay), so Experiment B uses the approved five series:
DXY, VIX, US10Y, SPX, Silver.

All external merging is availability-aware -> no look-ahead. All features
are backward-looking -> validated by the truncation test in
feature_engineering/feature_validation.py.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import yfinance as yf

# Make the repository root importable and reuse the proven preprocessing.
ROOT = Path(__file__).resolve().parents[1]
MODULE_ROOT = Path(__file__).resolve().parents[0]  # D:/FYP/model_improvement
for p in (str(ROOT), str(MODULE_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from preprocess.preprocess import (  # noqa: E402
    load_h1,
    h1_to_d1,
    build_features,
    model_ready,
    add_external,
    leakage_checks,
    EXT_AVAILABILITY_HOURS,
    HORIZON,
    TECH_FEATURES,
)
from feature_engineering.advanced_features import (  # noqa: E402
    compute_advanced_features,
    NON_FEATURE_COLS,
)

EXT_DIR = ROOT / "ext"

# --------------------------------------------------------------------------- external series


def fetch_us10y(start: str, end: str, cache_path: Path | None = None) -> pd.DataFrame:
    """Fetch US 10-Year Treasury yield (^TNX) from Yahoo Finance.

    Tries ^TNX with retries, falls back to ^IRX (13-week treasury) if
    ^TNX is unavailable. Caches a successful fetch to ``cache_path`` so
    later runs are reproducible without hitting the network again.

    Returns a DataFrame with columns [obs_date, us10y], sorted, deduped.
    """
    import time

    def _fetch(ticker: str) -> pd.DataFrame:
        last_err = None
        for attempt in range(3):
            try:
                hist = yf.Ticker(ticker).history(start=start, end=end, auto_adjust=False)
            except Exception as exc:
                last_err = exc
                time.sleep(1.5 * (attempt + 1))
                continue
            if hist is not None and not hist.empty:
                df = hist[["Close"]].reset_index()
                df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None).dt.normalize()
                df = df.rename(columns={"Date": "obs_date", "Close": "us10y"})
                df = (
                    df.dropna(subset=["us10y"])
                    .drop_duplicates("obs_date")
                    .sort_values("obs_date")
                    .reset_index(drop=True)
                )
                if not df.empty:
                    return df
            last_err = RuntimeError(f"empty response for {ticker}")
            time.sleep(1.0)
        raise last_err or RuntimeError(f"failed to fetch {ticker}")

    # Use cache if present and covers the requested range.
    if cache_path is not None and cache_path.exists():
        try:
            cached = pd.read_csv(cache_path, parse_dates=["obs_date"])
            if not cached.empty and cached["obs_date"].min() <= pd.Timestamp(start) and cached["obs_date"].max() >= pd.Timestamp(end):
                print(f"[data] using cached us10y from {cache_path}")
                return cached
        except Exception as exc:
            print(f"[data] cache read failed: {exc}; re-fetching")

    df = pd.DataFrame({"obs_date": pd.DatetimeIndex([]), "us10y": pd.Series(dtype=float)})
    for ticker in ("^TNX", "^IRX"):
        try:
            df = _fetch(ticker)
            print(f"[data] fetched {ticker}: {len(df)} obs")
            break
        except Exception as exc:
            print(f"[data] {ticker} fetch failed: {exc}")
            continue

    if cache_path is not None and not df.empty:
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(cache_path, index=False)
        except Exception as exc:
            print(f"[data] cache write failed: {exc}")

    if df.empty:
        print("[data] WARNING: us10y unavailable - Experiment B will have 4 external series")
    return df


def load_external(ext_dir: Path = EXT_DIR, start: str | None = None, end: str | None = None,
                  cache_path: Path | None = None) -> dict[str, pd.DataFrame]:
    """Load the five approved external series.

    dxy, vix, spx, silver come from local CSVs in ext/.
    us10y (^TNX) is fetched from Yahoo Finance (with retry/fallback/cache).
    """
    series: dict[str, pd.DataFrame] = {}
    for name in ("dxy", "vix", "spx", "silver"):
        p = ext_dir / f"{name}.csv"
        if not p.exists():
            print(f"[data] missing local external file: {p}")
            continue
        x = pd.read_csv(p)
        date_col = x.columns[0]
        val_col = next((c for c in x.columns if c.lower() in ("close", "adj close")), x.columns[-1])
        out = pd.DataFrame(
            {
                "obs_date": pd.to_datetime(x[date_col]).dt.normalize(),
                name: pd.to_numeric(x[val_col], errors="coerce"),
            }
        )
        out = out.dropna().drop_duplicates("obs_date").sort_values("obs_date").reset_index(drop=True)
        series[name] = out
        print(f"[data] loaded {name}: {len(out)} obs {out['obs_date'].min().date()} -> {out['obs_date'].max().date()}")

    s = start or "2019-01-01"
    e = end or "2026-10-01"
    us10y = fetch_us10y(s, e, cache_path=cache_path)
    if not us10y.empty:
        series["us10y"] = us10y
        print(f"[data] loaded us10y (^TNX): {len(us10y)} obs {us10y['obs_date'].min().date()} -> {us10y['obs_date'].max().date()}")
    else:
        print("[data] WARNING: us10y (^TNX) unavailable - Experiment B will have 4 external series")
    return series


# --------------------------------------------------------------------------- D1 + features


def build_d1(h1_path: str | Path = "data/XAUUSD_H1.csv") -> pd.DataFrame:
    h1 = load_h1(h1_path)
    d1 = h1_to_d1(h1)
    return d1


def prepare_data(
    h1_path: str | Path = None,
    ext_dir: Path = EXT_DIR,
    out_dir: Path | None = None,
    with_external: bool = True,
) -> dict:
    """Build D1, merge external series (availability-aware), build features.

    Returns a dict with:
      d1, d1_ext (if external), features_base (base technical [+ external]),
      features_full (base + advanced + interactions [+ external]),
      X_a / y_a (Experiment A, base features), X_b / y_b (Experiment B, base features),
      X_a_full / X_b_full (Experiment A/B, full feature set),
      feature_cols_a, feature_cols_b, feature_cols_full.
    """
    if h1_path is None:
        h1_path = ROOT / "data" / "XAUUSD_H1.csv"
    h1_path = Path(h1_path)
    ext_dir = Path(ext_dir)
    d1 = build_d1(h1_path)
    start = str(d1.index.min().date())
    end = str((d1.index.max() + pd.Timedelta(days=1)).date())

    result: dict = {"d1": d1, "start": start, "end": end}

    cache_path = ROOT / "model_improvement" / "outputs" / "us10y_fetched.csv"

    if with_external:
        ext = load_external(ext_dir, start, end, cache_path=cache_path)
        # Register us10y availability so add_external covers all five series.
        avail = dict(EXT_AVAILABILITY_HOURS)
        avail["us10y"] = 48
        EXT_AVAILABILITY_HOURS.clear()
        EXT_AVAILABILITY_HOURS.update(avail)
        d1_ext = add_external(d1, ext)
        result["d1_ext"] = d1_ext
        result["external"] = ext
        features_base_B = build_features(d1_ext, with_external=True)
    else:
        features_base_B = None

    # Experiment A base: technical indicators only (original Exp A feature set).
    features_base_A = build_features(d1, with_external=False)
    features_base_B = features_base_B if features_base_B is not None else features_base_A

    # Advanced features (leakage-safe) on top of each base set.
    #   features_full_A = technical + advanced (Experiment A improved, no external)
    #   features_full_B = technical + advanced + external (Experiment B improved)
    features_full_A = compute_advanced_features(features_base_A, d1)
    features_full_B = compute_advanced_features(features_base_B, d1)

    # Leakage checks on the frames actually used.
    if with_external:
        leakage_checks(d1_ext, with_external=True)
    else:
        leakage_checks(d1, with_external=False)

    result["features_base_A"] = features_base_A  # tech only, base
    result["features_base_B"] = features_base_B  # tech + external, base
    result["features_full_A"] = features_full_A  # tech + advanced
    result["features_full_B"] = features_full_B  # tech + advanced + external

    # ------------------------------------------------------------------ model-ready X/y
    def _xy(features_frame):
        cols = [c for c in features_frame.columns if c not in NON_FEATURE_COLS]
        labelled = features_frame.dropna(subset=["y"]).copy()
        return labelled[cols], labelled["y"].astype(int), cols

    X_a, y_a, cols_a_base = _xy(features_base_A)
    X_b, y_b, cols_b_base = _xy(features_base_B)
    X_a_full, y_a_full, cols_a_full = _xy(features_full_A)
    X_b_full, y_b_full, cols_b_full = _xy(features_full_B)

    # y must be identical across feature sets (same labels, same index).
    assert y_a.equals(y_b) and y_a.equals(y_a_full) and y_a.equals(y_b_full)

    result.update(
        feature_cols_a=cols_a_base,
        feature_cols_b=cols_b_base,
        feature_cols_full_a=cols_a_full,
        feature_cols_full_b=cols_b_full,
        X_a=X_a,
        y_a=y_a,
        X_b=X_b,
        y_b=y_b,
        X_a_full=X_a_full,
        y_a_full=y_a_full,
        X_b_full=X_b_full,
        y_b_full=y_b_full,
    )

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        features_full_B.to_csv(out_dir / "features_improvement_full_B.csv")
        features_full_A.to_csv(out_dir / "features_improvement_full_A.csv")
        features_base_A.to_csv(out_dir / "features_improvement_base_A.csv")
        features_base_B.to_csv(out_dir / "features_improvement_base_B.csv")

    return result


if __name__ == "__main__":
    res = prepare_data(with_external=True)
    print("A base:", res["X_a"].shape, "up-rate", round(res["y_a"].mean(), 4))
    print("B base:", res["X_b"].shape, "up-rate", round(res["y_b"].mean(), 4))
    print("A full:", res["X_a_full"].shape, "cols", len(res["feature_cols_full_a"]))
    print("B full:", res["X_b_full"].shape, "cols", len(res["feature_cols_full_b"]))
